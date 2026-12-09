//! Rectangles packed into a texture, given out and taken back: glyphs,
//! icons, sprites.
//!
//! [`Shelves`] packs rows (shelves) of one height class each, left to
//! right in free spans: few heights (glyphs of a font, icons of a size)
//! pack tight, and freeing is a span merged back. A freed rectangle waits
//! for the epoch it was freed in to finish (the GPU may still sample it),
//! as [`arena::Ranges`](crate::arena::Ranges) does; a shelf that empties
//! gives its rows back. [`Atlas`] spans pages of them.

use std::collections::VecDeque;

/// A rectangle of an atlas, in texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl AtlasRect {
    /// Whether it and `other` share a texel.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.x < other.x + other.width
            && other.x < self.x + self.width
            && self.y < other.y + other.height
            && other.y < self.y + self.height
    }
}

/// A rectangle given out by [`Shelves::alloc`]: stale once freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocId {
    index: u32,
    generation: u32,
}

/// One row of rectangles of a height class.
#[derive(Debug)]
struct Shelf {
    y: u32,
    height: u32,
    /// Free spans `(x, width)`, by `x`, never touching.
    free: Vec<(u32, u32)>,
    /// Rectangles on it, given out or waiting for their epoch.
    held: u32,
}

impl Shelf {
    /// The first span `width` fits in, taken from its left.
    fn take(&mut self, width: u32) -> Option<u32> {
        let i = self.free.iter().position(|&(_, w)| w >= width)?;
        let (x, w) = self.free[i];
        if w == width {
            self.free.remove(i);
        } else {
            self.free[i] = (x + width, w - width);
        }
        self.held += 1;
        Some(x)
    }

    /// Puts `(x, width)` back, merged with the spans beside it.
    fn give(&mut self, x: u32, width: u32) {
        let i = self.free.partition_point(|&(fx, _)| fx < x);
        let joins_left = i > 0 && {
            let (lx, lw) = self.free[i - 1];
            lx + lw == x
        };
        let joins_right = i < self.free.len() && self.free[i].0 == x + width;
        match (joins_left, joins_right) {
            (true, true) => {
                let right = self.free.remove(i).1;
                self.free[i - 1].1 += width + right;
            }
            (true, false) => self.free[i - 1].1 += width,
            (false, true) => self.free[i] = (x, width + self.free[i].1),
            (false, false) => self.free.insert(i, (x, width)),
        }
        self.held -= 1;
    }
}

#[derive(Debug, Clone, Copy)]
struct Alloc {
    /// The shelf's `y` (shelves move in the list, not on the page).
    shelf: u32,
    /// The padded span on it.
    x: u32,
    width: u32,
    rect: AtlasRect,
}

#[derive(Debug)]
struct Slot {
    generation: u32,
    alloc: Option<Alloc>,
}

/// A page of shelves: rectangles given out, freed by epoch.
#[derive(Debug)]
pub struct Shelves {
    width: u32,
    height: u32,
    align: u32,
    padding: u32,
    /// Shelves of height classes (else of exact heights, for [`pack`]).
    classes: bool,
    /// By `y`, never overlapping; the rows between them are free.
    rows: Vec<Shelf>,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    /// Spans freed, with the epoch they were freed in: `(epoch, shelf y,
    /// x, width)`.
    retired: VecDeque<(u64, u32, u32, u32)>,
    /// Texels given out (without padding).
    used: u64,
}

/// The height class of a rectangle `height` tall: fewer distinct shelf
/// heights pack tighter.
const fn class(height: u32) -> u32 {
    let step = if height <= 32 {
        4
    } else if height <= 128 {
        8
    } else {
        16
    };
    height.div_ceil(step) * step
}

impl Shelves {
    /// A page `width × height`; every rectangle starts at a multiple of
    /// `align` (a power of two: what keeps a sprite's mips its own) and
    /// keeps `padding` texels clear around it (for filtering).
    ///
    /// # Panics
    ///
    /// For an `align` not a power of two.
    #[must_use]
    pub fn new(width: u32, height: u32, align: u32, padding: u32) -> Self {
        assert!(align.is_power_of_two(), "an align of {align}");
        Self {
            width,
            height,
            align,
            padding,
            classes: true,
            rows: Vec::new(),
            slots: Vec::new(),
            free_slots: Vec::new(),
            retired: VecDeque::new(),
            used: 0,
        }
    }

    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Texels given out, padding not counted.
    #[must_use]
    pub const fn used(&self) -> u64 {
        self.used
    }

    /// A rectangle `width × height`, after taking back what epochs that
    /// have `finished` freed; `None` without room.
    pub fn alloc(
        &mut self,
        width: u32,
        height: u32,
        finished: impl Fn(u64) -> bool,
    ) -> Option<(AllocId, AtlasRect)> {
        self.reclaim(finished);
        if width == 0 || height == 0 {
            return None;
        }
        let padded = |side: u32| {
            side.checked_add(2 * self.padding)?
                .checked_next_multiple_of(self.align)
        };
        let span = padded(width)?;
        let row = padded(height)?;
        let row = if self.classes {
            class(row).next_multiple_of(self.align)
        } else {
            row
        };
        if span > self.width || row > self.height {
            return None;
        }
        let index = match self.free_slots.last() {
            Some(&index) => index,
            None => u32::try_from(self.slots.len()).ok()?,
        };
        let (shelf_y, x) = self.place(span, row)?;
        let rect = AtlasRect {
            x: x + self.padding,
            y: shelf_y + self.padding,
            width,
            height,
        };
        let alloc = Alloc {
            shelf: shelf_y,
            x,
            width: span,
            rect,
        };
        if self.free_slots.pop().is_some() {
            self.slots[index as usize].alloc = Some(alloc);
        } else {
            self.slots.push(Slot {
                generation: 0,
                alloc: Some(alloc),
            });
        }
        self.used += u64::from(width) * u64::from(height);
        let generation = self.slots[index as usize].generation;
        Some((AllocId { index, generation }, rect))
    }

    /// A span `span` wide on a shelf `row` tall: its class's first, one up
    /// to a quarter taller, or a new shelf in the first rows free.
    fn place(&mut self, span: u32, row: u32) -> Option<(u32, u32)> {
        let roomy = |s: &Shelf| s.height >= row && s.height - row <= row / 4;
        for exact in [true, false] {
            for shelf in &mut self.rows {
                let fits = if exact {
                    shelf.height == row
                } else {
                    roomy(shelf)
                };
                if fits && let Some(x) = shelf.take(span) {
                    return Some((shelf.y, x));
                }
            }
        }
        // The first gap between shelves (or after the last) `row` tall.
        let mut top = 0;
        let mut at = self.rows.len();
        for (i, shelf) in self.rows.iter().enumerate() {
            if shelf.y - top >= row {
                at = i;
                break;
            }
            top = shelf.y + shelf.height;
        }
        if at == self.rows.len() && self.height - top < row {
            return None;
        }
        let mut fresh = Shelf {
            y: top,
            height: row,
            free: vec![(0, self.width)],
            held: 0,
        };
        let x = fresh.take(span)?;
        self.rows.insert(at, fresh);
        Some((top, x))
    }

    /// Frees `id` in `epoch`: its texels are given out again once that
    /// epoch has finished. `false` for an id already freed (or of another
    /// page).
    pub fn free(&mut self, id: AllocId, epoch: u64) -> bool {
        let Some(slot) = self.slots.get_mut(id.index as usize) else {
            return false;
        };
        if slot.generation != id.generation {
            return false;
        }
        let Some(alloc) = slot.alloc.take() else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1);
        self.free_slots.push(id.index);
        self.used -= u64::from(alloc.rect.width) * u64::from(alloc.rect.height);
        self.retired
            .push_back((epoch, alloc.shelf, alloc.x, alloc.width));
        true
    }

    /// Where `id` lies; `None` once freed.
    #[must_use]
    pub fn get(&self, id: AllocId) -> Option<AtlasRect> {
        let slot = self.slots.get(id.index as usize)?;
        (slot.generation == id.generation)
            .then_some(slot.alloc?)
            .map(|a| a.rect)
    }

    /// Takes back every rectangle at once, ids and all: the caller knows
    /// the GPU is done with the page (or will overwrite it).
    pub fn clear(&mut self) {
        self.rows.clear();
        self.retired.clear();
        self.free_slots.clear();
        // `alloc` keeps the slots' indices within `u32`.
        for (i, slot) in (0u32..).zip(&mut self.slots) {
            if slot.alloc.take().is_some() {
                slot.generation = slot.generation.wrapping_add(1);
            }
            self.free_slots.push(i);
        }
        self.used = 0;
    }

    /// No rectangle is given out or waiting for its epoch.
    pub fn is_unused(&mut self, finished: impl Fn(u64) -> bool) -> bool {
        self.reclaim(finished);
        self.rows.is_empty()
    }

    /// Gives back what was freed in epochs that have finished, and the
    /// rows of shelves left empty.
    fn reclaim(&mut self, finished: impl Fn(u64) -> bool) {
        while let Some(&(epoch, y, x, width)) = self.retired.front() {
            if !finished(epoch) {
                break;
            }
            self.retired.pop_front();
            let i = self
                .rows
                .binary_search_by_key(&y, |s| s.y)
                .expect("a shelf holding a rectangle stays");
            self.rows[i].give(x, width);
            if self.rows[i].held == 0 {
                self.rows.remove(i);
            }
        }
    }
}

/// Packs rectangles of `sizes` once (a static atlas), tallest first; their
/// places in the order given. `None` if they don't all fit.
#[must_use]
pub fn pack(
    sizes: &[(u32, u32)],
    width: u32,
    height: u32,
    align: u32,
    padding: u32,
) -> Option<Vec<AtlasRect>> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].1), std::cmp::Reverse(sizes[i].0)));
    let mut shelves = Shelves::new(width, height, align, padding);
    // Tallest first: each shelf as tall as its first, no classes needed.
    shelves.classes = false;
    let mut out = vec![
        AtlasRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0
        };
        sizes.len()
    ];
    for i in order {
        let (w, h) = sizes[i];
        out[i] = shelves.alloc(w, h, |_| true)?.1;
    }
    Some(out)
}

/// A rectangle of an [`Atlas`]: its page and its id there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtlasId {
    pub page: u32,
    id: AllocId,
}

/// Where [`Atlas::alloc`] put a rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Placement {
    pub id: AtlasId,
    pub rect: AtlasRect,
    /// The page is new: make its texture (or layer) before drawing to it.
    pub new_page: bool,
}

/// Shelves over pages of one size, a new page when the others are full.
#[derive(Debug)]
pub struct Atlas {
    page: (u32, u32),
    align: u32,
    padding: u32,
    max_pages: u32,
    pages: Vec<Shelves>,
}

impl Atlas {
    /// Pages `width × height`, at most `max_pages`; `align` and `padding`
    /// as [`Shelves::new`].
    ///
    /// # Panics
    ///
    /// As [`Shelves::new`].
    #[must_use]
    pub fn new(width: u32, height: u32, align: u32, padding: u32, max_pages: u32) -> Self {
        assert!(align.is_power_of_two(), "an align of {align}");
        Self {
            page: (width, height),
            align,
            padding,
            max_pages,
            pages: Vec::new(),
        }
    }

    /// Pages so far.
    #[must_use]
    pub fn pages(&self) -> u32 {
        // At most `max_pages`.
        u32::try_from(self.pages.len()).unwrap_or(u32::MAX)
    }

    /// One page's shelves.
    #[must_use]
    pub fn page(&self, page: u32) -> Option<&Shelves> {
        self.pages.get(page as usize)
    }

    /// A rectangle on the first page with room, or a new page; `None`
    /// when it is larger than a page or all `max_pages` are full.
    pub fn alloc(
        &mut self,
        width: u32,
        height: u32,
        finished: impl Fn(u64) -> bool,
    ) -> Option<Placement> {
        for (page, shelves) in (0u32..).zip(&mut self.pages) {
            if let Some((id, rect)) = shelves.alloc(width, height, &finished) {
                return Some(Placement {
                    id: AtlasId { page, id },
                    rect,
                    new_page: false,
                });
            }
        }
        if self.pages() >= self.max_pages {
            return None;
        }
        let mut shelves = Shelves::new(self.page.0, self.page.1, self.align, self.padding);
        let (id, rect) = shelves.alloc(width, height, &finished)?;
        self.pages.push(shelves);
        Some(Placement {
            id: AtlasId {
                page: self.pages() - 1,
                id,
            },
            rect,
            new_page: true,
        })
    }

    /// As [`Shelves::free`].
    pub fn free(&mut self, id: AtlasId, epoch: u64) -> bool {
        self.pages
            .get_mut(id.page as usize)
            .is_some_and(|p| p.free(id.id, epoch))
    }

    /// As [`Shelves::get`].
    #[must_use]
    pub fn get(&self, id: AtlasId) -> Option<AtlasRect> {
        self.pages.get(id.page as usize)?.get(id.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    #[test]
    fn classes_round_up() {
        assert_eq!((class(1), class(4), class(5), class(32)), (4, 4, 8, 32));
        assert_eq!((class(33), class(128), class(129)), (40, 128, 144));
    }

    #[test]
    fn padding_and_align() {
        let mut s = Shelves::new(64, 64, 8, 1);
        let (a, ra) = s.alloc(10, 10, |_| true).unwrap();
        let (_, rb) = s.alloc(5, 10, |_| true).unwrap();
        assert_eq!(
            ra,
            AtlasRect {
                x: 1,
                y: 1,
                width: 10,
                height: 10
            }
        );
        assert_eq!((rb.x, rb.y), (17, 1), "the span 12 rounds to 16");
        assert_eq!(s.get(a), Some(ra));
        assert_eq!(s.used(), 150);
        assert!(s.alloc(65, 1, |_| true).is_none());
        assert!(s.alloc(0, 1, |_| true).is_none());
    }

    #[test]
    fn frees_wait_for_their_epoch() {
        let mut s = Shelves::new(16, 16, 1, 0);
        let (a, ra) = s.alloc(16, 16, |_| true).unwrap();
        assert!(s.alloc(1, 1, |_| true).is_none());
        assert!(s.free(a, 5));
        assert!(!s.free(a, 5), "twice");
        assert_eq!(s.get(a), None);
        assert!(s.alloc(1, 1, |e| e < 5).is_none(), "epoch 5 in flight");
        let (b, rb) = s.alloc(16, 16, |e| e <= 5).unwrap();
        assert_eq!(ra, rb);
        assert!(!s.free(a, 6), "a stale id doesn't free the new one");
        assert_eq!(s.get(b), Some(rb));
    }

    #[test]
    fn empty_shelves_give_their_rows_back() {
        let mut s = Shelves::new(32, 32, 1, 0);
        let (a, _) = s.alloc(32, 8, |_| true).unwrap();
        let (_, b) = s.alloc(32, 24, |_| true).unwrap();
        assert_eq!(b.y, 8);
        s.free(a, 0);
        // The 8 rows come back for a shelf of another class.
        let (_, c) = s.alloc(10, 6, |_| true).unwrap();
        assert_eq!(c.y, 0);
        assert!(!s.is_unused(|_| true));
    }

    #[test]
    fn many_glyphs_pack_tight() {
        // Glyph-like sizes: a few heights, widths spread.
        let mut rng = Rng(3);
        let sizes: Vec<_> = (0..300)
            .map(|_| (4 + rng.below(13), [11, 14, 17][rng.below(3) as usize]))
            .collect();
        let rects = pack(&sizes, 256, 256, 1, 0).unwrap();
        for (i, a) in rects.iter().enumerate() {
            assert_eq!((a.width, a.height), sizes[i]);
            assert!(a.x + a.width <= 256 && a.y + a.height <= 256);
            for b in &rects[i + 1..] {
                assert!(!a.overlaps(b), "{a:?} {b:?}");
            }
        }
        let area: u32 = sizes.iter().map(|(w, h)| w * h).sum();
        let bottom = rects.iter().map(|r| r.y + r.height).max().unwrap();
        let fill = f64::from(area) / f64::from(256 * bottom);
        assert!(fill > 0.9, "{fill}");
        // The same, given out one by one in their order: classes cost
        // some rows.
        let mut s = Shelves::new(256, 256, 1, 0);
        for &(w, h) in &sizes {
            s.alloc(w, h, |_| true).unwrap();
        }
        let bottom = s.rows.iter().map(|s| s.y + s.height).max().unwrap();
        let fill = f64::from(area) / f64::from(256 * bottom);
        assert!(fill > 0.8, "{fill}");
    }

    #[test]
    fn stress_never_hands_out_what_is_held() {
        let mut rng = Rng(0x5eed);
        let mut s = Shelves::new(512, 512, 4, 1);
        let mut live: Vec<(AllocId, AtlasRect)> = Vec::new();
        // Freed rectangles with their epoch, padded as allocated.
        let mut waiting: Vec<(u64, AtlasRect)> = Vec::new();
        let mut stale = Vec::new();
        let mut epoch = 0u64;
        let mut finished = 0u64;
        let grow = |r: AtlasRect| AtlasRect {
            x: r.x - 1,
            y: r.y - 1,
            width: r.width + 2,
            height: r.height + 2,
        };
        for step in 0..20_000 {
            if step % 50 == 0 {
                epoch += 1;
                finished = epoch.saturating_sub(2);
                waiting.retain(|&(e, _)| e > finished);
            }
            if rng.below(3) == 0 && !live.is_empty() {
                let i = rng.below(u32::try_from(live.len()).unwrap()) as usize;
                let (id, rect) = live.swap_remove(i);
                assert!(s.free(id, epoch));
                stale.push(id);
                waiting.push((epoch, grow(rect)));
            } else {
                let (w, h) = (1 + rng.below(40), 1 + rng.below(40));
                let Some((id, rect)) = s.alloc(w, h, |e| e <= finished) else {
                    continue;
                };
                let padded = grow(rect);
                assert!(padded.x + padded.width <= 512 + 3 && padded.y + padded.height <= 512 + 3);
                for (_, other) in &live {
                    assert!(!padded.overlaps(&grow(*other)), "{rect:?} {other:?}");
                }
                for (e, other) in &waiting {
                    assert!(!padded.overlaps(other), "reused before epoch {e}");
                }
                live.push((id, rect));
            }
        }
        for id in stale {
            assert!(!s.free(id, epoch), "stale ids free nothing");
        }
        let used: u64 = live
            .iter()
            .map(|(_, r)| u64::from(r.width * r.height))
            .sum();
        assert_eq!(s.used(), used);
        for (id, _) in live {
            assert!(s.free(id, epoch));
        }
        assert!(s.is_unused(|_| true));
    }

    #[test]
    fn atlases_grow_pages() {
        let mut atlas = Atlas::new(32, 32, 1, 0, 2);
        let a = atlas.alloc(32, 32, |_| true).unwrap();
        assert!(a.new_page && a.id.page == 0);
        let b = atlas.alloc(16, 16, |_| true).unwrap();
        assert!(b.new_page && b.id.page == 1);
        let c = atlas.alloc(16, 16, |_| true).unwrap();
        assert!(!c.new_page && c.id.page == 1);
        assert!(atlas.alloc(32, 32, |_| true).is_none(), "both pages full");
        assert!(atlas.free(a.id, 0));
        let d = atlas.alloc(32, 32, |_| true).unwrap();
        assert_eq!((d.id.page, d.rect), (0, a.rect));
        assert_eq!(atlas.get(a.id), None);
        assert_eq!(atlas.get(d.id), Some(d.rect));
    }
}
