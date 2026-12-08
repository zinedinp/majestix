//! The bookkeeping of an arena, a long-lived buffer handed out in ranges:
//! which space is free, which waits for the frames that read it, and which
//! bytes still have to be copied in. The buffer itself is the backend's.

use std::collections::VecDeque;

/// Where a range sits, in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Range {
    pub offset: u32,
    pub len: u32,
}

/// The space of an arena of `capacity` elements: first fit, merged with
/// its neighbours on release. A freed range is filed under the epoch it was
/// freed in and only handed out again once that epoch has finished, so a
/// write never reaches what a frame in flight reads.
#[derive(Debug, Clone)]
pub struct Ranges {
    capacity: u32,
    /// Free `(offset, len)` regions, sorted by offset, never adjacent.
    free: Vec<(u32, u32)>,
    /// Freed ranges with the epoch they were freed in.
    retired: VecDeque<(u64, Range)>,
}

impl Ranges {
    /// All of `capacity` free.
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            free: vec![(0, capacity)],
            retired: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Elements free now, not counting what waits for its epoch.
    #[must_use]
    pub fn free_len(&self) -> u32 {
        self.free.iter().map(|&(_, len)| len).sum()
    }

    /// `len` elements, first fit, after taking back what epochs that have
    /// `finished` freed; `None` without room.
    pub fn take(&mut self, len: u32, finished: impl Fn(u64) -> bool) -> Option<Range> {
        self.reclaim(finished);
        let i = self.free.iter().position(|&(_, l)| l >= len)?;
        let (offset, l) = self.free[i];
        if l == len {
            self.free.remove(i);
        } else {
            self.free[i] = (offset + len, l - len);
        }
        Some(Range { offset, len })
    }

    /// Files `range` under `epoch`, to be free once it has finished.
    ///
    /// # Panics
    ///
    /// When the range lies past the arena.
    pub fn retire(&mut self, epoch: u64, range: Range) {
        assert!(
            range
                .offset
                .checked_add(range.len)
                .is_some_and(|end| end <= self.capacity),
            "range {range:?} past an arena of {}",
            self.capacity
        );
        if range.len > 0 {
            self.retired.push_back((epoch, range));
        }
    }

    /// No range is in use or waiting for its epoch.
    pub fn is_unused(&mut self, finished: impl Fn(u64) -> bool) -> bool {
        self.reclaim(finished);
        self.retired.is_empty() && self.free == [(0, self.capacity)]
    }

    /// Gives back what was freed in epochs that have finished.
    fn reclaim(&mut self, finished: impl Fn(u64) -> bool) {
        while let Some(&(epoch, range)) = self.retired.front() {
            if !finished(epoch) {
                break;
            }
            self.retired.pop_front();
            self.release(range);
        }
    }

    /// Back into the free list, merged with its neighbours.
    fn release(&mut self, range: Range) {
        let at = self.free.partition_point(|&(o, _)| o < range.offset);
        self.free.insert(at, (range.offset, range.len));
        if at + 1 < self.free.len() {
            let (o, l) = self.free[at];
            let (next, next_len) = self.free[at + 1];
            if o + l == next {
                self.free[at].1 += next_len;
                self.free.remove(at + 1);
            }
        }
        if at > 0 {
            let (prev, prev_len) = self.free[at - 1];
            let (o, l) = self.free[at];
            if prev + prev_len == o {
                self.free[at - 1].1 += l;
                self.free.remove(at);
            }
        }
    }
}

/// One queued copy: `size` bytes from `src` in the pending bytes, to byte
/// `dst` of the arena.
#[derive(Debug, Clone, Copy)]
struct Copy {
    src: usize,
    dst: u64,
    size: usize,
}

/// Bytes waiting to be copied into an arena that is not written in place.
/// They stay queued until the frame that recorded their copies was
/// submitted, so a frame that fails after recording leaves no range unfilled.
#[derive(Debug, Default, Clone)]
pub struct Pending {
    copies: Vec<Copy>,
    bytes: Vec<u8>,
    /// The queued copies are in the frame being recorded.
    recorded: bool,
}

/// Where each copy starts in a staging buffer.
const COPY_ALIGN: usize = 4;
/// Past this the pending buffer is given back instead of kept.
const KEEP: usize = 64 << 20;

impl Pending {
    /// Queues `bytes` for byte `dst` of the arena.
    pub fn push(&mut self, dst: u64, bytes: &[u8]) {
        self.copies.push(Copy {
            src: self.bytes.len(),
            dst,
            size: bytes.len(),
        });
        self.bytes.extend_from_slice(bytes);
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.copies.is_empty()
    }

    /// Staging bytes the copies take, each starting at a 4-byte boundary.
    #[must_use]
    pub fn staging_bytes(&self) -> usize {
        self.copies
            .iter()
            .map(|c| c.size.next_multiple_of(COPY_ALIGN))
            .sum()
    }

    /// The alignment each copy's source needs in staging.
    #[must_use]
    pub const fn align() -> usize {
        COPY_ALIGN
    }

    /// The copies: their bytes and destination offset.
    pub fn copies(&self) -> impl Iterator<Item = (&[u8], u64)> {
        self.copies
            .iter()
            .map(|c| (&self.bytes[c.src..c.src + c.size], c.dst))
    }

    /// The copies were recorded into the frame being recorded.
    pub fn recorded(&mut self) {
        self.recorded = true;
    }

    /// That frame was submitted: the recorded copies are done with.
    pub fn submitted(&mut self) {
        if std::mem::take(&mut self.recorded) {
            self.copies.clear();
            self.bytes.clear();
            if self.bytes.capacity() > KEEP {
                self.bytes = Vec::new();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freed_ranges_wait_for_their_epoch() {
        let mut r = Ranges::new(10);
        let a = r.take(4, |_| true).unwrap();
        let b = r.take(6, |_| true).unwrap();
        assert_eq!((a.offset, b.offset), (0, 4));
        assert!(r.take(1, |_| true).is_none());
        r.retire(7, a);
        assert!(r.take(4, |e| e < 7).is_none(), "epoch 7 still in flight");
        assert_eq!(r.take(4, |e| e <= 7), Some(a));
    }

    #[test]
    fn neighbours_merge() {
        let mut r = Ranges::new(9);
        let ranges: Vec<Range> = (0..3).map(|_| r.take(3, |_| true).unwrap()).collect();
        r.retire(1, ranges[0]);
        r.retire(1, ranges[2]);
        r.retire(1, ranges[1]);
        assert!(r.is_unused(|_| true));
        assert_eq!(r.free_len(), 9);
        assert_eq!(r.take(9, |_| true), Some(Range { offset: 0, len: 9 }));
    }

    #[test]
    #[should_panic(expected = "past an arena")]
    fn ranges_past_the_end_panic() {
        Ranges::new(4).retire(0, Range { offset: 3, len: 2 });
    }

    #[test]
    fn pending_copies_stay_until_submitted() {
        let mut p = Pending::default();
        p.push(16, &[1, 2, 3]);
        p.push(64, &[4; 8]);
        assert_eq!(p.staging_bytes(), 4 + 8);
        let copies: Vec<_> = p.copies().map(|(b, d)| (b.to_vec(), d)).collect();
        assert_eq!(copies, [(vec![1, 2, 3], 16), (vec![4; 8], 64)]);
        p.submitted();
        assert!(!p.is_empty(), "not recorded yet");
        p.recorded();
        p.submitted();
        assert!(p.is_empty());
    }
}
