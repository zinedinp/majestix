//! The live blocks, in one pool per kind of memory, and the ranges
//! resources take of them.

use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard, PoisonError};

use numerobis::suballoc::{self, Tiling};

/// One allocation of the API, `M` its handle.
#[derive(Debug)]
pub struct Block<M> {
    pub memory: M,
    pub size: u64,
    /// The block's mapping, for memory the CPU maps.
    pub mapped: Option<NonNull<u8>>,
    /// Made for one resource: freed with it, never shared.
    pub dedicated: bool,
    ranges: suballoc::Block,
}

// SAFETY: the mapping is a plain address; who writes through it is the
// owner of the range.
unsafe impl<M: Send> Send for Block<M> {}

impl<M> Block<M> {
    /// An empty block. `granularity`: the spacing linear and optimal
    /// resources keep (`bufferImageGranularity`), 1 for none.
    #[must_use]
    pub fn new(
        memory: M,
        size: u64,
        granularity: u64,
        mapped: Option<NonNull<u8>>,
        dedicated: bool,
    ) -> Self {
        Self {
            memory,
            size,
            mapped,
            dedicated,
            ranges: suballoc::Block::new(size, granularity.max(1)),
        }
    }
}

/// What a range has to fit.
#[derive(Debug, Clone, Copy)]
pub struct Place {
    pub size: u64,
    pub align: u64,
    pub tiling: Tiling,
}

/// A range of a block.
#[derive(Debug, Clone, Copy)]
pub struct Range<M> {
    pub memory: M,
    pub offset: u64,
    /// The range's mapping, for memory the CPU maps.
    pub mapped: Option<NonNull<u8>>,
    /// The size of the block it lies in.
    pub block: u64,
    /// The pool and block, for [`Pools::free`]; never 0.
    pub key: u64,
}

struct Pool<M> {
    blocks: Vec<Option<Block<M>>>,
    free: Vec<u32>,
    /// The shared blocks' indices: where a range is looked for (dedicated
    /// ones never have room).
    shared: Vec<u32>,
    /// An empty shared block kept for the next allocation, so a resource
    /// made and retired over and over doesn't allocate and free a block
    /// each time.
    spare: Option<u32>,
}

impl<M> Default for Pool<M> {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            free: Vec::new(),
            shared: Vec::new(),
            spare: None,
        }
    }
}

impl<M> Pool<M> {
    /// Files `block` under a free index.
    fn insert(&mut self, block: Block<M>) -> u32 {
        let dedicated = block.dedicated;
        let index = self.free.pop().unwrap_or_else(|| {
            self.blocks.push(None);
            u32::try_from(self.blocks.len() - 1).expect("fewer than 2^32 blocks")
        });
        self.blocks[index as usize] = Some(block);
        if !dedicated {
            self.shared.push(index);
        }
        index
    }

    /// Takes the block at `index` out.
    fn remove(&mut self, index: u32) -> Option<Block<M>> {
        let block = self.blocks.get_mut(index as usize)?.take()?;
        if let Some(at) = self.shared.iter().position(|&i| i == index) {
            self.shared.swap_remove(at);
        }
        if self.spare == Some(index) {
            self.spare = None;
        }
        self.free.push(index);
        Some(block)
    }
}

/// Every live block, in a pool per kind of memory (a type, a heap, a
/// priority: the backend numbers them). A pool's lock is held only to look
/// for room and to file a block, never while the driver works.
pub struct Pools<M>(Vec<Mutex<Pool<M>>>);

fn lock<M>(pool: &Mutex<Pool<M>>) -> MutexGuard<'_, Pool<M>> {
    pool.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<M: Clone> Pools<M> {
    #[must_use]
    pub fn new(pools: usize) -> Self {
        Self((0..pools).map(|_| Mutex::default()).collect())
    }

    /// The pool `key`'s range lies in.
    ///
    /// # Panics
    ///
    /// For 0, which is no key.
    #[must_use]
    pub fn pool_of(key: u64) -> usize {
        unkey(key).0
    }

    /// A range in one of `pool`'s shared blocks, if one has room.
    #[must_use]
    pub fn place(&self, pool: usize, place: Place) -> Option<Range<M>> {
        let mut p = lock(&self.0[pool]);
        let p = &mut *p;
        for &index in &p.shared {
            let Some(block) = p.blocks[index as usize].as_mut() else {
                continue;
            };
            if let Some(offset) = block
                .ranges
                .alloc(place.size, place.align.max(1), place.tiling)
            {
                if p.spare == Some(index) {
                    p.spare = None;
                }
                return Some(range(pool, index, block, offset));
            }
        }
        None
    }

    /// Files a fresh block with the range it was made for.
    ///
    /// # Errors
    ///
    /// The block back, when `place` doesn't fit it.
    pub fn file(
        &self,
        pool: usize,
        mut block: Block<M>,
        place: Place,
    ) -> Result<Range<M>, Block<M>> {
        let Some(offset) = block
            .ranges
            .alloc(place.size, place.align.max(1), place.tiling)
        else {
            return Err(block);
        };
        let mut out = range(pool, 0, &block, offset);
        out.key = key(pool, lock(&self.0[pool]).insert(block));
        Ok(out)
    }

    /// Frees the range at `offset` of the block `key` names. Gives the
    /// block once it is empty, for the backend to free: but for one empty
    /// shared block per pool, kept for the next allocation while
    /// `keep_spare`.
    #[must_use]
    pub fn free(&self, key: u64, offset: u64, keep_spare: bool) -> Option<Block<M>> {
        let (pool, index) = unkey(key);
        let mut p = lock(&self.0[pool]);
        let block = p.blocks.get_mut(index as usize)?.as_mut()?;
        block.ranges.free(offset);
        if !block.ranges.is_empty() {
            return None;
        }
        if keep_spare && !block.dedicated && p.spare.is_none() {
            p.spare = Some(index);
            return None;
        }
        p.remove(index)
    }

    /// Takes out the empty block `pool` keeps, for the backend to free.
    #[must_use]
    pub fn take_spare(&self, pool: usize) -> Option<Block<M>> {
        let mut p = lock(&self.0[pool]);
        let index = p.spare.take()?;
        let empty = p.blocks[index as usize]
            .as_ref()
            .is_some_and(|b| b.ranges.is_empty());
        empty.then(|| p.remove(index)).flatten()
    }

    /// The range at `offset` of the block `key` names; `None` for 0 or a
    /// key of no live block.
    #[must_use]
    pub fn get(&self, key: u64, offset: u64) -> Option<Range<M>> {
        if key == 0 {
            return None;
        }
        let (pool, index) = unkey(key);
        let p = lock(self.0.get(pool)?);
        let block = p.blocks.get(index as usize)?.as_ref()?;
        (offset < block.size).then(|| range(pool, index, block, offset))
    }

    /// Takes every block out, for a device that goes.
    pub fn drain(&mut self) -> Vec<Block<M>> {
        self.0
            .iter_mut()
            .flat_map(|p| {
                let p = std::mem::take(p.get_mut().unwrap_or_else(PoisonError::into_inner));
                p.blocks.into_iter().flatten()
            })
            .collect()
    }

    /// The live blocks: (shared, dedicated).
    #[must_use]
    pub fn count(&self) -> (usize, usize) {
        let (mut shared, mut dedicated) = (0, 0);
        for pool in &self.0 {
            for b in lock(pool).blocks.iter().flatten() {
                if b.dedicated {
                    dedicated += 1;
                } else {
                    shared += 1;
                }
            }
        }
        (shared, dedicated)
    }
}

impl<M> Pools<M> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn range<M: Clone>(pool: usize, index: u32, block: &Block<M>, offset: u64) -> Range<M> {
    Range {
        memory: block.memory.clone(),
        offset,
        mapped: block.mapped.and_then(|p| {
            let at = usize::try_from(offset).ok()?;
            // SAFETY: inside the block's mapping, which fits the address
            // space.
            Some(unsafe { p.add(at) })
        }),
        block: block.size,
        key: key(pool, index),
    }
}

/// Pool and block index, never 0 (which means "no allocation").
const fn key(pool: usize, index: u32) -> u64 {
    (pool as u64 + 1) << 32 | index as u64
}

const fn unkey(key: u64) -> (usize, u32) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "built from a pool index and a u32"
    )]
    (((key >> 32) - 1) as usize, (key & 0xFFFF_FFFF) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(size: u64) -> Place {
        Place {
            size,
            align: 16,
            tiling: Tiling::Linear,
        }
    }

    #[test]
    fn keys_round_trip() {
        assert_eq!(unkey(key(0, 0)), (0, 0));
        assert_eq!(unkey(key(31, 77)), (31, 77));
        assert_ne!(key(0, 0), 0);
    }

    #[test]
    fn a_block_goes_with_its_last_range_but_one_spare_stays() {
        let pools = Pools::<u32>::new(2);
        assert!(pools.place(1, place(64)).is_none());
        let file = |id| {
            pools
                .file(1, Block::new(id, 256, 1, None, false), place(64))
                .unwrap()
        };
        let a = file(7);
        let b = pools.place(1, place(64)).expect("room beside it");
        assert_eq!((b.memory, b.offset, b.key), (7, 64, a.key));
        assert_eq!(Pools::<u32>::pool_of(b.key), 1);
        assert!(pools.free(a.key, a.offset, true).is_none());
        assert!(pools.free(b.key, b.offset, true).is_none(), "kept");
        assert_eq!(pools.count(), (1, 0));
        assert_eq!(pools.take_spare(1).map(|b| b.memory), Some(7));
        assert!(pools.take_spare(1).is_none());
        let c = file(8);
        assert_eq!(pools.free(c.key, 0, false).map(|b| b.memory), Some(8));
        assert_eq!(pools.count(), (0, 0));
        assert!(pools.get(c.key, 0).is_none());
    }

    #[test]
    fn a_dedicated_block_is_never_shared_or_kept() {
        let mut pools = Pools::<u32>::new(1);
        let own = Block::new(1, 256, 1, None, true);
        let a = pools.file(0, own, place(16)).unwrap();
        assert!(pools.place(0, place(16)).is_none());
        assert!(pools.free(a.key, 0, true).is_some());
        let small = Block::new(2, 16, 1, None, false);
        assert!(pools.file(0, small, place(32)).is_err());
        let b = Block::new(3, 64, 1, None, false);
        assert!(pools.file(0, b, place(32)).is_ok());
        assert_eq!(pools.drain().len(), 1);
        assert_eq!(pools.count(), (0, 0));
    }
}
