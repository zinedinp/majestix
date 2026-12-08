//! The generation table: which handles of a device are live.
//!
//! Every handle the layer hands out names a slot here and the slot's
//! generation at the time. Retiring bumps the generation, so a stale copy
//! of the handle (retired, or from another device) no longer matches.
//! Checking is one atomic load, without a lock: the slots live in chunks
//! that never move once allocated.
//!
//! A generation is odd while its slot is live and even while it is free.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock, PoisonError};

/// What kind of object a slot holds, as a backend counts them: stored as a
/// byte, read back to know how to destroy it.
pub trait Kind: Copy + Eq + std::fmt::Debug {
    /// The byte stored in the slot; never 0.
    fn tag(self) -> u8;
    /// The kind of a byte [`tag`](Self::tag) gave.
    fn from_tag(tag: u8) -> Self;
}

const CHUNK_BITS: u32 = 10;
const CHUNK: usize = 1 << CHUNK_BITS;
/// 4096 chunks of 1024: four million live handles per device.
const CHUNKS: usize = 1 << 12;

/// Which slot of which device's table, at which generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id {
    device: u32,
    slot: u32,
    generation: u32,
}

impl Id {
    /// An id from its parts, for a backend's tests: a live one only comes
    /// from [`Registry::insert`].
    #[must_use]
    pub const fn from_parts(device: u32, slot: u32, generation: u32) -> Self {
        Self {
            device,
            slot,
            generation,
        }
    }

    /// The slot in its device's table.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.slot
    }
}

/// What destroying a handle takes: its kind, the raw handle, and what it
/// owns (the backend's meaning: a buffer's memory block and offset, a
/// descriptor set's pool). `owner` 0: nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dead<K> {
    pub kind: K,
    pub raw: u64,
    pub owner: u64,
    pub offset: u64,
}

struct Entry {
    generation: AtomicU32,
    kind: AtomicU8,
    raw: AtomicU64,
    owner: AtomicU64,
    offset: AtomicU64,
}

impl Entry {
    const fn new() -> Self {
        Self {
            generation: AtomicU32::new(0),
            kind: AtomicU8::new(0),
            raw: AtomicU64::new(0),
            owner: AtomicU64::new(0),
            offset: AtomicU64::new(0),
        }
    }
}

struct Free {
    list: Vec<u32>,
    next: u32,
}

/// The generation table of one device.
pub struct Registry<K> {
    device: u32,
    chunks: Box<[OnceLock<Box<[Entry]>>]>,
    free: Mutex<Free>,
    kind: PhantomData<K>,
}

impl<K: Kind> Registry<K> {
    /// The table of device number `device`, a number unique among the
    /// process's devices.
    #[must_use]
    pub fn new(device: u32) -> Self {
        Self {
            device,
            chunks: (0..CHUNKS).map(|_| OnceLock::new()).collect(),
            free: Mutex::new(Free {
                list: Vec::new(),
                next: 0,
            }),
            kind: PhantomData,
        }
    }

    fn entry(&self, slot: u32) -> Option<&Entry> {
        let chunk = self.chunks.get((slot >> CHUNK_BITS) as usize)?.get()?;
        chunk.get(slot as usize & (CHUNK - 1))
    }

    /// Files a live handle and returns its id.
    ///
    /// # Panics
    ///
    /// With four million handles of the device live.
    pub fn insert(&self, kind: K, raw: u64, owner: u64, offset: u64) -> Id {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = if let Some(slot) = free.list.pop() {
            slot
        } else {
            let slot = free.next;
            assert!(
                (slot as usize) < CHUNK * CHUNKS,
                "more than {} live handles on one device",
                CHUNK * CHUNKS
            );
            free.next += 1;
            slot
        };
        drop(free);
        let chunk = self.chunks[(slot >> CHUNK_BITS) as usize]
            .get_or_init(|| (0..CHUNK).map(|_| Entry::new()).collect());
        let entry = &chunk[slot as usize & (CHUNK - 1)];
        entry.kind.store(kind.tag(), SeqCst);
        entry.raw.store(raw, SeqCst);
        entry.owner.store(owner, SeqCst);
        entry.offset.store(offset, SeqCst);
        // Even (free) to odd (live).
        let generation = entry.generation.fetch_add(1, SeqCst).wrapping_add(1);
        debug_assert_eq!(generation % 2, 1);
        Id {
            device: self.device,
            slot,
            generation,
        }
    }

    /// Whether `id` names a live handle of this device.
    #[must_use]
    pub fn is_live(&self, id: Id) -> bool {
        id.device == self.device
            && self
                .entry(id.slot)
                .is_some_and(|e| e.generation.load(SeqCst) == id.generation)
    }

    /// What the slot of a live `id` holds: its kind, raw handle and what it
    /// owns (`Dead`'s fields, read without marking it dead). `None` when
    /// `id` is not live. Read between two looks at the generation, so a
    /// slot retired and filled again meanwhile is never mixed up.
    #[must_use]
    pub fn get(&self, id: Id) -> Option<Dead<K>> {
        if id.device != self.device {
            return None;
        }
        let entry = self.entry(id.slot)?;
        if entry.generation.load(SeqCst) != id.generation {
            return None;
        }
        let held = Dead {
            kind: K::from_tag(entry.kind.load(SeqCst)),
            raw: entry.raw.load(SeqCst),
            owner: entry.owner.load(SeqCst),
            offset: entry.offset.load(SeqCst),
        };
        // The fields are written only while the slot is free (an even
        // generation): the same generation after means they were ours.
        (entry.generation.load(SeqCst) == id.generation).then_some(held)
    }

    /// Marks `id` dead and frees its slot. `None` when it was not live
    /// (retired before, or from another device): exactly one caller gets
    /// the handle to destroy.
    pub fn remove(&self, id: Id) -> Option<Dead<K>> {
        if id.device != self.device {
            return None;
        }
        let entry = self.entry(id.slot)?;
        entry
            .generation
            .compare_exchange(id.generation, id.generation.wrapping_add(1), SeqCst, SeqCst)
            .ok()?;
        let dead = Dead {
            kind: K::from_tag(entry.kind.load(SeqCst)),
            raw: entry.raw.load(SeqCst),
            owner: entry.owner.load(SeqCst),
            offset: entry.offset.load(SeqCst),
        };
        self.free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .list
            .push(id.slot);
        Some(dead)
    }

    /// Every handle still live, marked dead: what the device destroys when
    /// it goes.
    pub fn drain(&mut self) -> Vec<Dead<K>> {
        let next = self
            .free
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .next;
        let mut dead = Vec::new();
        for slot in 0..next {
            let Some(entry) = self.entry(slot) else {
                continue;
            };
            let generation = entry.generation.load(SeqCst);
            if generation % 2 == 1 {
                entry.generation.store(generation.wrapping_add(1), SeqCst);
                dead.push(Dead {
                    kind: K::from_tag(entry.kind.load(SeqCst)),
                    raw: entry.raw.load(SeqCst),
                    owner: entry.owner.load(SeqCst),
                    offset: entry.offset.load(SeqCst),
                });
            }
        }
        dead
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Buffer = 1,
        Image,
        Sampler,
        Semaphore,
    }

    impl super::Kind for Kind {
        fn tag(self) -> u8 {
            self as u8
        }
        fn from_tag(tag: u8) -> Self {
            [Self::Buffer, Self::Image, Self::Sampler, Self::Semaphore][usize::from(tag) - 1]
        }
    }

    type Registry = super::Registry<Kind>;
    type Dead = super::Dead<Kind>;

    #[test]
    fn retire_makes_copies_stale() {
        let registry = Registry::new(7);
        let a = registry.insert(Kind::Buffer, 0x10, 0x20, 0);
        let copy = a;
        assert!(registry.is_live(copy));
        let dead = registry.remove(a).unwrap();
        assert_eq!(
            dead,
            Dead {
                kind: Kind::Buffer,
                raw: 0x10,
                owner: 0x20,
                offset: 0
            }
        );
        assert!(!registry.is_live(copy));
        assert_eq!(registry.remove(copy), None, "retired twice");
    }

    #[test]
    fn get_reads_live_slots_only() {
        let registry = Registry::new(7);
        let a = registry.insert(Kind::Buffer, 0x10, 0x20, 0x30);
        let held = registry.get(a).unwrap();
        assert_eq!(
            (held.kind, held.raw, held.owner, held.offset),
            (Kind::Buffer, 0x10, 0x20, 0x30)
        );
        assert!(registry.is_live(a), "get doesn't retire");
        registry.remove(a).unwrap();
        assert_eq!(registry.get(a), None);
        // The slot again, for another handle: the old id still reads nothing.
        let b = registry.insert(Kind::Image, 0x11, 0, 0);
        assert_eq!(a.slot(), b.slot());
        assert_eq!(registry.get(a), None);
        assert_eq!(registry.get(b).map(|d| d.raw), Some(0x11));
        assert_eq!(Registry::new(8).get(b), None, "another device's id");
    }

    #[test]
    fn reused_slot_has_new_generation() {
        let registry = Registry::new(1);
        let a = registry.insert(Kind::Image, 1, 0, 0);
        registry.remove(a).unwrap();
        let b = registry.insert(Kind::Image, 2, 0, 0);
        assert_eq!(a.slot, b.slot);
        assert_ne!(a.generation, b.generation);
        assert!(!registry.is_live(a));
        assert!(registry.is_live(b));
    }

    #[test]
    fn other_device() {
        let one = Registry::new(1);
        let two = Registry::new(2);
        let a = one.insert(Kind::Sampler, 1, 0, 0);
        let b = two.insert(Kind::Sampler, 1, 0, 0);
        assert_eq!(a.slot, b.slot);
        assert!(!two.is_live(a));
        assert_eq!(two.remove(a), None);
        assert!(two.is_live(b));
    }

    #[test]
    fn unknown_slot_is_not_live() {
        let registry = Registry::new(1);
        let forged = Id::from_parts(1, 5000, 1);
        assert!(!registry.is_live(forged));
        assert_eq!(registry.remove(forged), None);
    }

    #[test]
    fn drain_takes_the_live_ones() {
        let mut registry = Registry::new(1);
        let a = registry.insert(Kind::Buffer, 1, 0, 0);
        let _b = registry.insert(Kind::Image, 2, 3, 0);
        let c = registry.insert(Kind::Semaphore, 4, 0, 0);
        registry.remove(a).unwrap();
        let raws: Vec<u64> = registry.drain().iter().map(|d| d.raw).collect();
        assert_eq!(raws, [2, 4]);
        assert!(!registry.is_live(c));
    }

    #[test]
    fn crosses_chunks() {
        let registry = Registry::new(1);
        let ids: Vec<Id> = (0..(CHUNK as u64 + 10))
            .map(|i| registry.insert(Kind::Buffer, i, 0, 0))
            .collect();
        assert!(ids.iter().all(|&id| registry.is_live(id)));
        assert_eq!(ids.last().unwrap().slot as usize, CHUNK + 9);
    }

    #[test]
    fn one_remover_wins() {
        let registry = Registry::new(1);
        for _ in 0..100 {
            let id = registry.insert(Kind::Buffer, 1, 0, 0);
            let wins: usize = std::thread::scope(|s| {
                let handles: Vec<_> = (0..4)
                    .map(|_| s.spawn(|| usize::from(registry.remove(id).is_some())))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            assert_eq!(wins, 1);
        }
    }
}
