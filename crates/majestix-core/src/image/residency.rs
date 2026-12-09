//! Which mips of which textures stay in GPU memory: policy only, it never
//! calls the GPU. The host registers textures, says each frame which mip
//! it would like of those it draws ([`Residency::touch`]), and gets back
//! what to load and what to drop ([`Residency::plan`]) to stay under a
//! limit; it does that work ([`resize`](super::stream::resize), or
//! retiring the texture) and reports it done.
//!
//! A texture's resident mips are always a run down to its smallest
//! (`top..mips`), so growing reads one run of its file and shrinking drops
//! the largest. Over the limit, the textures longest unused give up their
//! largest mip first (three quarters of their bytes), round after round,
//! then whatever is left above their minimum; under it, what was asked for
//! is loaded by priority and recency, within an upload budget per frame.
//! Between 95 % and 100 % of the limit nothing moves, so a scene at the
//! edge doesn't load and drop the same mip every frame.

use std::collections::HashMap;
use std::hash::Hash;

use super::layout::Layout;
use crate::backend::Budget;
use crate::desc::Priority;

/// What [`Residency::plan`] asks of the host for one texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Action<K> {
    /// Make mips `top..` resident: grow the texture from `from` (its
    /// resident top now, the mip count for none) up to `top`.
    Load { key: K, top: u32, from: u32 },
    /// Keep mips `top..` only: shrink the texture from `from` down to
    /// `top`.
    Shrink { key: K, top: u32, from: u32 },
    /// Drop it all: it has no minimum mips and is wanted least.
    Evict { key: K, from: u32 },
}

#[derive(Debug, Clone)]
struct Entry {
    /// Bytes of each mip, all layers.
    level_bytes: Vec<u64>,
    /// The mips that always stay, counted from the smallest.
    min_mips: u32,
    priority: Priority,
    /// The largest mip resident (as planned): `mips` for none.
    top: u32,
    /// The largest mip asked for, this frame or before.
    wanted: u32,
    last_used: u64,
    pinned: bool,
    /// An action planned and not yet reported: `top` before it.
    pending: Option<u32>,
}

impl Entry {
    fn mips(&self) -> u32 {
        u32::try_from(self.level_bytes.len()).unwrap_or(u32::MAX)
    }

    /// The largest mip of the minimum.
    fn floor(&self) -> u32 {
        self.mips() - self.min_mips.min(self.mips())
    }

    /// Bytes of mips `top..`.
    fn bytes_from(&self, top: u32) -> u64 {
        self.level_bytes[top as usize..].iter().sum()
    }
}

/// The resident mips of a set of textures, keyed by `K`, under a limit.
#[derive(Debug, Clone)]
pub struct Residency<K> {
    entries: HashMap<K, Entry>,
    /// Bytes of every resident mip, as planned (pending loads counted,
    /// pending drops not).
    resident: u64,
}

impl<K> Default for Residency<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            resident: 0,
        }
    }
}

/// What a frame may have resident: at most `cap`, and at most what the
/// device has left beyond what is resident now, with a tenth spare for
/// everything else (`resident + 0.9 × available`). Without a budget,
/// `cap`.
#[must_use]
pub fn limit(budget: Option<Budget>, cap: u64, resident: u64) -> u64 {
    budget.map_or(cap, |b| {
        let spare = b.available - b.available / 10;
        cap.min(resident.saturating_add(spare))
    })
}

impl<K: Copy + Eq + Hash> Residency<K> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a texture of `layout` with nothing resident; the next
    /// [`plan`](Self::plan) loads its `min_mips` smallest mips whatever
    /// the limit. `false` (and nothing changed) for a key already in.
    pub fn insert(&mut self, key: K, layout: &Layout, min_mips: u32, priority: Priority) -> bool {
        let level_bytes: Vec<u64> = (0..layout.mips())
            .map(|m| layout.level(m).map_or(0, |l| l.size))
            .collect();
        self.insert_levels(key, &level_bytes, min_mips, priority)
    }

    /// [`insert`](Self::insert) by the bytes of each mip, largest first:
    /// for what isn't a texture of its own (a tile of a virtual texture is
    /// one "mip" of its page's bytes). `false` for a key already in, or
    /// no mips.
    pub fn insert_levels(
        &mut self,
        key: K,
        level_bytes: &[u64],
        min_mips: u32,
        priority: Priority,
    ) -> bool {
        if level_bytes.is_empty() || self.entries.contains_key(&key) {
            return false;
        }
        let mips = u32::try_from(level_bytes.len()).unwrap_or(u32::MAX);
        let entry = Entry {
            level_bytes: level_bytes.to_vec(),
            min_mips: min_mips.min(mips),
            priority,
            top: mips,
            wanted: mips - min_mips.min(mips),
            last_used: 0,
            pinned: false,
            pending: None,
        };
        self.entries.insert(key, entry);
        true
    }

    /// Whether `key` is in.
    #[must_use]
    pub fn contains(&self, key: K) -> bool {
        self.entries.contains_key(&key)
    }

    /// Forgets `key` (its texture is the host's to retire); `false` for
    /// one not in.
    pub fn remove(&mut self, key: K) -> bool {
        let Some(entry) = self.entries.remove(&key) else {
            return false;
        };
        self.resident -= entry.bytes_from(entry.top);
        true
    }

    /// `key` is drawn in `frame`, and would look best with mip `wanted`
    /// (0 for the largest). `false` for one not in.
    pub fn touch(&mut self, key: K, frame: u64, wanted: u32) -> bool {
        let Some(entry) = self.entries.get_mut(&key) else {
            return false;
        };
        if entry.last_used < frame {
            // A new frame: what it asks for replaces what an older one
            // did.
            entry.wanted = entry.floor();
            entry.last_used = frame;
        }
        entry.wanted = entry.wanted.min(wanted.min(entry.mips().saturating_sub(1)));
        true
    }

    /// Keeps `key`'s mips (`true`) or lets them go again (`false`).
    pub fn pin(&mut self, key: K, pinned: bool) -> bool {
        self.entries
            .get_mut(&key)
            .map(|e| e.pinned = pinned)
            .is_some()
    }

    /// The largest mip `key` has resident (as planned); its mip count for
    /// none. `None` for one not in.
    #[must_use]
    pub fn resident_top(&self, key: K) -> Option<u32> {
        self.entries.get(&key).map(|e| e.top)
    }

    /// Bytes resident, as planned.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident
    }

    /// The action planned for `key` is done (or failed: `false`, which
    /// puts back what it had).
    pub fn done(&mut self, key: K, succeeded: bool) -> bool {
        let Some(entry) = self.entries.get_mut(&key) else {
            return false;
        };
        let Some(before) = entry.pending.take() else {
            return false;
        };
        if !succeeded {
            self.resident = self.resident - entry.bytes_from(entry.top) + entry.bytes_from(before);
            entry.top = before;
        }
        true
    }

    /// What to do in `frame` to keep under `limit` bytes, loading at most
    /// `upload` bytes (at least one load, if any is due): appended to
    /// `out`. Each planned action waits for [`done`](Self::done) before
    /// its texture is planned again.
    pub fn plan(&mut self, frame: u64, limit: u64, upload: u64, out: &mut Vec<Action<K>>) {
        // The minimums first, whatever the limit.
        for (&key, e) in &mut self.entries {
            if e.pending.is_none() && e.top > e.floor() {
                let (from, top) = (e.top, e.floor());
                self.resident += e.bytes_from(top) - e.bytes_from(from);
                e.pending = Some(from);
                e.top = top;
                out.push(Action::Load { key, top, from });
            }
        }
        if self.resident > limit {
            self.shrink_to(frame, limit - limit / 20, out);
        } else {
            self.load_within(limit - limit / 20, upload, out);
        }
    }

    /// Drops mips, least recently used first, until `target`.
    fn shrink_to(&mut self, frame: u64, target: u64, out: &mut Vec<Action<K>>) {
        let mut order: Vec<(u64, u8, K)> = self
            .entries
            .iter()
            .filter(|(_, e)| !e.pinned && e.pending.is_none() && e.top < e.mips())
            .map(|(&k, e)| (e.last_used, e.priority as u8, k))
            .collect();
        // Oldest first; among the same age, the least important.
        order.sort_by_key(|&(used, priority, _)| (used, priority));
        // Textures drawn this frame give up mips only when the others
        // can't make room.
        let mut planned: HashMap<K, u32> = HashMap::new();
        for spare_current in [true, false] {
            loop {
                let mut dropped = false;
                for &(used, _, key) in &order {
                    if self.resident <= target {
                        break;
                    }
                    if spare_current && used >= frame {
                        continue;
                    }
                    let e = self.entries.get_mut(&key).expect("listed");
                    if e.top >= e.floor() {
                        continue;
                    }
                    planned.entry(key).or_insert(e.top);
                    self.resident -= e.level_bytes[e.top as usize];
                    e.top += 1;
                    dropped = true;
                }
                if !dropped || self.resident <= target {
                    break;
                }
            }
        }
        for (key, from) in planned {
            let e = self.entries.get_mut(&key).expect("listed");
            e.pending = Some(from);
            e.wanted = e.wanted.max(e.top);
            out.push(if e.top == e.mips() {
                Action::Evict { key, from }
            } else {
                Action::Shrink {
                    key,
                    top: e.top,
                    from,
                }
            });
        }
    }

    /// Loads what was asked for, by priority and recency, while it stays
    /// under `target` and within `upload` bytes.
    fn load_within(&mut self, target: u64, upload: u64, out: &mut Vec<Action<K>>) {
        let mut order: Vec<(u8, u64, u64, K)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.pending.is_none() && e.wanted < e.top)
            .map(|(&k, e)| {
                let next = e.level_bytes[e.top as usize - 1];
                (e.priority as u8, e.last_used, next, k)
            })
            .collect();
        // Most important, then most recent, then cheapest first.
        order.sort_by_key(|&(priority, used, next, _)| {
            (std::cmp::Reverse(priority), std::cmp::Reverse(used), next)
        });
        let mut sent = 0u64;
        for (_, _, _, key) in order {
            let e = self.entries.get_mut(&key).expect("listed");
            let from = e.top;
            let mut top = from;
            while top > e.wanted {
                let more = e.level_bytes[top as usize - 1];
                let first = sent == 0 && top == from;
                if self.resident + more > target || (!first && sent + more > upload) {
                    break;
                }
                self.resident += more;
                sent += more;
                top -= 1;
            }
            if top < from {
                e.top = top;
                e.pending = Some(from);
                out.push(Action::Load { key, top, from });
            }
            if sent >= upload {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::Format;

    /// 256² RGBA8, 9 mips: 262144, 65536, 16384, ... bytes.
    fn layout() -> Layout {
        Layout::d2(Format::Rgba8Unorm, 256, 256, 9).unwrap()
    }

    /// Applies `actions` as a host would, each done at once.
    fn apply(r: &mut Residency<u32>, actions: &mut Vec<Action<u32>>) {
        for a in actions.drain(..) {
            let key = match a {
                Action::Load { key, .. }
                | Action::Shrink { key, .. }
                | Action::Evict { key, .. } => key,
            };
            assert!(r.done(key, true));
        }
    }

    /// Bytes of every mip of [`layout`], without the alignment between.
    fn all() -> u64 {
        let l = layout();
        (0..l.mips()).map(|m| l.level(m).unwrap().size).sum()
    }

    fn total(r: &Residency<u32>, keys: impl Iterator<Item = u32>) -> u64 {
        let l = layout();
        keys.map(|k| {
            let top = r.resident_top(k).unwrap();
            (top..l.mips())
                .map(|m| l.level(m).unwrap().size)
                .sum::<u64>()
        })
        .sum()
    }

    #[test]
    fn minimums_load_first_then_what_is_asked() {
        let mut r = Residency::new();
        assert!(r.insert(1, &layout(), 3, Priority::Normal));
        assert!(!r.insert(1, &layout(), 3, Priority::Normal));
        let mut out = Vec::new();
        r.plan(1, 0, 0, &mut out);
        assert_eq!(
            out,
            [Action::Load {
                key: 1,
                top: 6,
                from: 9
            }],
            "even at a limit of 0"
        );
        r.plan(2, u64::MAX, u64::MAX, &mut out);
        assert_eq!(out.len(), 1, "nothing while one is pending");
        apply(&mut r, &mut out);
        r.touch(1, 3, 0);
        r.plan(3, u64::MAX, u64::MAX, &mut out);
        assert_eq!(
            out,
            [Action::Load {
                key: 1,
                top: 0,
                from: 6
            }]
        );
        apply(&mut r, &mut out);
        assert_eq!(r.resident_top(1), Some(0));
        assert_eq!(r.resident_bytes(), total(&r, [1].into_iter()));
    }

    #[test]
    fn uploads_per_frame_are_bounded() {
        let mut r = Residency::new();
        for k in 0..4 {
            r.insert(k, &layout(), 1, Priority::Normal);
        }
        let mut out = Vec::new();
        r.plan(1, u64::MAX, 0, &mut out);
        apply(&mut r, &mut out);
        for k in 0..4 {
            r.touch(k, 2, 0);
        }
        // 100 KiB a frame: one texture's mips 1.. (87 KiB), then the next
        // frames the rest.
        r.plan(2, u64::MAX, 100 << 10, &mut out);
        let sent: u64 = out.len() as u64;
        assert!(sent >= 1);
        let mut frames = 2;
        while r.entries.values().any(|e| e.top > 0) {
            apply(&mut r, &mut out);
            frames += 1;
            for k in 0..4 {
                r.touch(k, frames, 0);
            }
            let before = r.resident_bytes();
            r.plan(frames, u64::MAX, 100 << 10, &mut out);
            let loaded = r.resident_bytes() - before;
            // One load may pass the budget alone (a 256 KiB mip).
            assert!(loaded <= 100 << 10 || out.len() == 1, "{loaded} in a frame");
            assert!(frames < 50);
        }
        assert_eq!(r.resident_bytes(), 4 * all());
    }

    #[test]
    fn over_the_limit_the_oldest_give_up_their_top_mips() {
        let mut r = Residency::new();
        let mut out = Vec::new();
        for k in 0..8 {
            r.insert(
                k,
                &layout(),
                2,
                if k == 7 {
                    Priority::High
                } else {
                    Priority::Normal
                },
            );
            r.touch(k, 1, 0);
        }
        r.plan(1, u64::MAX, u64::MAX, &mut out);
        apply(&mut r, &mut out);
        r.plan(1, u64::MAX, u64::MAX, &mut out);
        apply(&mut r, &mut out);
        assert_eq!(r.resident_bytes(), 8 * all());
        // Textures 0..4 last drawn in frame 1, 4..8 in frame 10.
        for k in 4..8 {
            r.touch(k, 10, 0);
        }
        r.pin(5, true);
        let limit = 6 * all();
        r.plan(10, limit, u64::MAX, &mut out);
        assert!(r.resident_bytes() <= limit - limit / 20);
        for a in &out {
            let Action::Shrink { key, top, from } = *a else {
                panic!("{a:?}");
            };
            assert!(key < 4, "only the old ones: {a:?}");
            assert_eq!((from, top), (0, 1), "the top mip alone suffices");
        }
        apply(&mut r, &mut out);
        assert_eq!(r.resident_bytes(), total(&r, 0..8));
        // Far under: drawn ones load back; between 95 % and 100 % nothing.
        for k in 0..8 {
            r.touch(k, 11, 0);
        }
        r.plan(11, r.resident_bytes() + 1000, u64::MAX, &mut out);
        assert!(out.is_empty(), "inside the band");
        r.plan(11, u64::MAX, u64::MAX, &mut out);
        assert_eq!(out.len(), 4);
        apply(&mut r, &mut out);
        // Squeezed hard: minimums stay, the pinned one keeps all, and
        // textures without a minimum go.
        r.insert(100, &layout(), 0, Priority::Low);
        r.touch(100, 12, 0);
        r.plan(12, u64::MAX, u64::MAX, &mut out);
        apply(&mut r, &mut out);
        r.plan(13, 0, u64::MAX, &mut out);
        assert!(out.contains(&Action::Evict { key: 100, from: 0 }));
        apply(&mut r, &mut out);
        for k in 0..8 {
            let want = if k == 5 { 0 } else { 7 };
            assert_eq!(r.resident_top(k), Some(want), "{k}");
        }
        assert_eq!(r.resident_bytes(), total(&r, (0..8).chain([100])));
    }

    #[test]
    fn failures_put_back_what_was_there() {
        let mut r = Residency::new();
        let mut out = Vec::new();
        r.insert(1, &layout(), 1, Priority::Normal);
        r.plan(1, u64::MAX, u64::MAX, &mut out);
        apply(&mut r, &mut out);
        r.touch(1, 2, 0);
        r.plan(2, u64::MAX, u64::MAX, &mut out);
        let before = layout().level(8).unwrap().size;
        assert!(r.done(1, false));
        assert!(!r.done(1, false), "nothing pending");
        assert_eq!((r.resident_top(1), r.resident_bytes()), (Some(8), before));
        assert!(r.remove(1));
        assert_eq!(r.resident_bytes(), 0);
    }

    #[test]
    fn limits_from_budgets() {
        let b = Budget {
            available: 1000,
            used: Some(5000),
        };
        assert_eq!(limit(Some(b), u64::MAX, 400), 1300);
        assert_eq!(limit(Some(b), 800, 400), 800);
        assert_eq!(limit(None, 800, 400), 800);
    }
}
