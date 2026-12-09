//! An image's bytes in the canonical order of its [`Layout`]: borrowed
//! ([`ImageData`]), owned ([`ImageBuf`]), or on their way into mapped
//! staging memory ([`Sink`]).

use std::io::{self, Read};
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;

use super::layout::{Layout, LayoutError};
use crate::desc::{PixelFormat, Region};

/// An image's bytes, borrowed, checked against their layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageData<'a> {
    layout: Layout,
    bytes: &'a [u8],
}

/// `range` as `usize`, which [`Layout::new`] made sure it fits.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a layout's bytes fit in usize"
)]
const fn span(range: Range<u64>) -> Range<usize> {
    range.start as usize..range.end as usize
}

impl<'a> ImageData<'a> {
    /// `bytes` as an image of `layout`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::Length`] unless they are exactly
    /// [`Layout::size`] bytes.
    pub const fn new(layout: Layout, bytes: &'a [u8]) -> Result<Self, LayoutError> {
        if bytes.len() as u64 != layout.size() {
            return Err(LayoutError::Length {
                expected: layout.size(),
                got: bytes.len() as u64,
            });
        }
        Ok(Self { layout, bytes })
    }

    /// One 2D level of tight rows, as a decoder gives it.
    ///
    /// # Errors
    ///
    /// As [`Layout::d2`] and [`new`](Self::new).
    pub fn tight(
        format: impl Into<PixelFormat>,
        width: u32,
        height: u32,
        bytes: &'a [u8],
    ) -> Result<Self, LayoutError> {
        Self::new(Layout::d2(format, width, height, 1)?, bytes)
    }

    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// All its bytes.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Layer `layer` of mip `mip`; `None` past the image.
    #[must_use]
    pub fn subresource(&self, mip: u32, layer: u32) -> Option<&'a [u8]> {
        let sub = self.layout.subresource(mip, layer)?;
        Some(&self.bytes[span(sub.range())])
    }

    /// The bytes of mips `mips`, one run (smaller ones first).
    ///
    /// # Panics
    ///
    /// As [`Layout::mips_bytes`].
    #[must_use]
    pub fn mips(&self, mips: Range<u32>) -> &'a [u8] {
        &self.bytes[span(self.layout.mips_bytes(mips))]
    }

    /// Copies the box `region` out to `dst`, rows of whole blocks `pitch`
    /// bytes apart (slices `pitch × rows` apart). Its bytes.
    ///
    /// # Errors
    ///
    /// As [`Layout::check_update`], [`LayoutError::Pitch`] for a pitch
    /// short of a row, and [`LayoutError::Length`] for a `dst` too short.
    pub fn read_rect(
        &self,
        region: Region,
        dst: &mut [u8],
        pitch: usize,
    ) -> Result<u64, LayoutError> {
        let rect = Rect::of(&self.layout, region, pitch, dst.len())?;
        for (image, other) in rect.rows() {
            dst[other..other + rect.row].copy_from_slice(&self.bytes[image..image + rect.row]);
        }
        Ok(rect.bytes)
    }

    /// An owned copy.
    #[must_use]
    pub fn to_buf(&self) -> ImageBuf {
        ImageBuf {
            layout: self.layout,
            bytes: self.bytes.to_vec(),
        }
    }
}

/// Where a box of an image and its rows elsewhere lie.
struct Rect {
    /// Bytes of one row of blocks of the box.
    row: usize,
    /// Rows of blocks per slice, slices.
    rows: usize,
    depth: usize,
    /// The box's first byte in the image, and its row and slice pitch
    /// there.
    start: usize,
    row_pitch: usize,
    slice_pitch: usize,
    /// The other side's row pitch.
    pitch: usize,
    /// Tight bytes of the box.
    bytes: u64,
}

impl Rect {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "offsets inside a layout fit in usize"
    )]
    fn of(layout: &Layout, region: Region, pitch: usize, len: usize) -> Result<Self, LayoutError> {
        let bytes = layout.check_update(region)?;
        let sub = layout
            .subresource(region.mip, region.layer)
            .ok_or(LayoutError::OutOfRange)?;
        let block = layout.block();
        let (bx, by) = block.count(region.extent.width, region.extent.height);
        let row = bx as usize * block.bytes as usize;
        let rows = by as usize;
        let depth = region.extent.depth as usize;
        if pitch < row {
            return Err(LayoutError::Pitch {
                row: row as u64,
                pitch: pitch as u64,
            });
        }
        // The last row ends `row` past its start: no pitch after it.
        let needed = (rows * depth - 1)
            .checked_mul(pitch)
            .and_then(|n| n.checked_add(row))
            .ok_or(LayoutError::TooLarge)?;
        if len < needed {
            return Err(LayoutError::Length {
                expected: needed as u64,
                got: len as u64,
            });
        }
        let row_pitch = sub.row_pitch as usize;
        let slice_pitch = row_pitch * sub.rows as usize;
        let start = sub.offset as usize
            + region.z as usize * slice_pitch
            + (region.y / block.height) as usize * row_pitch
            + (region.x / block.width) as usize * block.bytes as usize;
        Ok(Self {
            row,
            rows,
            depth,
            start,
            row_pitch,
            slice_pitch,
            pitch,
            bytes,
        })
    }

    /// Each row's start in the image and on the other side.
    fn rows(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.depth).flat_map(move |z| {
            (0..self.rows).map(move |y| {
                (
                    self.start + z * self.slice_pitch + y * self.row_pitch,
                    (z * self.rows + y) * self.pitch,
                )
            })
        })
    }
}

/// An image's bytes, owned: a CPU copy to update in parts, make mips in
/// or load a file into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageBuf {
    layout: Layout,
    bytes: Vec<u8>,
}

impl ImageBuf {
    /// An image of `layout`, all zero.
    #[must_use]
    pub fn zeroed(layout: Layout) -> Self {
        Self {
            layout,
            bytes: vec![0; span(0..layout.size()).end],
        }
    }

    /// `bytes` as an image of `layout`.
    ///
    /// # Errors
    ///
    /// As [`ImageData::new`].
    pub fn from_vec(layout: Layout, bytes: Vec<u8>) -> Result<Self, LayoutError> {
        ImageData::new(layout, &bytes)?;
        Ok(Self { layout, bytes })
    }

    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// It borrowed.
    #[must_use]
    pub fn data(&self) -> ImageData<'_> {
        ImageData {
            layout: self.layout,
            bytes: &self.bytes,
        }
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// All its bytes, to write (the padding between subresources is never
    /// read).
    #[must_use]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.bytes
    }

    /// Layer `layer` of mip `mip`; `None` past the image.
    #[must_use]
    pub fn subresource(&self, mip: u32, layer: u32) -> Option<&[u8]> {
        let sub = self.layout.subresource(mip, layer)?;
        Some(&self.bytes[span(sub.range())])
    }

    /// Layer `layer` of mip `mip`, to write; `None` past the image.
    #[must_use]
    pub fn subresource_mut(&mut self, mip: u32, layer: u32) -> Option<&mut [u8]> {
        let sub = self.layout.subresource(mip, layer)?;
        Some(&mut self.bytes[span(sub.range())])
    }

    /// Two subresources at once, `a` to read and `b` to write: a mip and
    /// the one made from it.
    ///
    /// # Panics
    ///
    /// When they are the same or past the image.
    #[must_use]
    pub fn subresource_pair(&mut self, a: (u32, u32), b: (u32, u32)) -> (&[u8], &mut [u8]) {
        assert_ne!(a, b, "one subresource twice");
        let ra = span(
            self.layout
                .subresource(a.0, a.1)
                .expect("past the image")
                .range(),
        );
        let rb = span(
            self.layout
                .subresource(b.0, b.1)
                .expect("past the image")
                .range(),
        );
        if ra.start < rb.start {
            let (low, high) = self.bytes.split_at_mut(rb.start);
            (&low[ra], &mut high[..rb.len()])
        } else {
            let (low, high) = self.bytes.split_at_mut(ra.start);
            (&high[..ra.len()], &mut low[rb])
        }
    }

    /// Copies `src`, rows of whole blocks `pitch` bytes apart (slices
    /// `pitch × rows` apart), into the box `region`. Its bytes.
    ///
    /// # Errors
    ///
    /// As [`ImageData::read_rect`].
    pub fn write_rect(
        &mut self,
        region: Region,
        src: &[u8],
        pitch: usize,
    ) -> Result<u64, LayoutError> {
        let rect = Rect::of(&self.layout, region, pitch, src.len())?;
        for (image, other) in rect.rows() {
            self.bytes[image..image + rect.row].copy_from_slice(&src[other..other + rect.row]);
        }
        Ok(rect.bytes)
    }
}

/// The bytes of [`Sink::read_from`]'s bounce buffer for mapped memory.
const BOUNCE: usize = 16 << 10;

/// A range of bytes to write an image (or anything) into: mapped staging
/// memory or a plain slice. Written only by bounds-checked copies, never
/// read: mapped memory can be write-combined, where reads crawl, and no
/// reference to it is ever made.
pub struct Sink<'a> {
    ptr: NonNull<u8>,
    len: usize,
    /// Ordinary memory, which `read_from` reads into directly.
    plain: bool,
    _borrow: PhantomData<&'a mut [u8]>,
}

impl std::fmt::Debug for Sink<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sink")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<'a> Sink<'a> {
    /// Over a slice.
    #[must_use]
    pub fn new(bytes: &'a mut [u8]) -> Self {
        Self {
            ptr: NonNull::from(&mut *bytes).cast(),
            len: bytes.len(),
            plain: true,
            _borrow: PhantomData,
        }
    }

    /// Over `len` bytes at `ptr`, which may be mapped device memory.
    ///
    /// # Safety
    ///
    /// They must be writable, and nothing else may touch them, for `'a`.
    #[must_use]
    pub const unsafe fn from_raw(ptr: NonNull<u8>, len: usize) -> Self {
        Self {
            ptr,
            len,
            plain: false,
            _borrow: PhantomData,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `at..at + len`, checked.
    fn range(&self, at: usize, len: usize) -> *mut u8 {
        let end = at.checked_add(len).expect("past the address space");
        assert!(end <= self.len, "{end} bytes into a sink of {}", self.len);
        // SAFETY: `at` is inside the range (checked).
        unsafe { self.ptr.as_ptr().add(at) }
    }

    /// Copies `bytes` to `at`.
    ///
    /// # Panics
    ///
    /// When they run past it.
    pub fn put(&mut self, at: usize, bytes: &[u8]) {
        let dst = self.range(at, bytes.len());
        // SAFETY: inside the range (checked), which this sink holds alone;
        // `bytes` is a borrow elsewhere.
        unsafe { dst.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    }

    /// Sets `len` bytes from `at` to `byte`.
    ///
    /// # Panics
    ///
    /// When they run past it.
    pub fn fill(&mut self, at: usize, len: usize, byte: u8) {
        let dst = self.range(at, len);
        // SAFETY: as in `put`.
        unsafe { dst.write_bytes(byte, len) };
    }

    /// Copies `rows` rows of `row` bytes, `src_pitch` apart in `src`, to
    /// `at`, `pitch` apart: part of a larger image without gathering it
    /// first.
    ///
    /// # Panics
    ///
    /// When a pitch is short of `row`, `src` short of the rows, or they
    /// run past the sink.
    pub fn put_rows(
        &mut self,
        at: usize,
        pitch: usize,
        src: &[u8],
        src_pitch: usize,
        row: usize,
        rows: usize,
    ) {
        if rows == 0 || row == 0 {
            return;
        }
        assert!(
            pitch >= row && src_pitch >= row,
            "pitches {pitch} and {src_pitch} for rows of {row}"
        );
        let last = (rows - 1) * src_pitch;
        assert!(
            last + row <= src.len(),
            "{rows} rows of {row} bytes, {src_pitch} apart, from {} bytes",
            src.len()
        );
        if pitch == row && src_pitch == row {
            self.put(at, &src[..rows * row]);
            return;
        }
        let end = (rows - 1)
            .checked_mul(pitch)
            .and_then(|n| n.checked_add(row))
            .expect("past the address space");
        let base = self.range(at, end);
        for y in 0..rows {
            // SAFETY: row `y` ends at `y × pitch + row ≤ end`, inside the
            // range (checked); its source inside `src` (checked).
            unsafe {
                base.add(y * pitch)
                    .copy_from_nonoverlapping(src.as_ptr().add(y * src_pitch), row);
            }
        }
    }

    /// Reads `len` bytes from `reader` to `at`: straight in for ordinary
    /// memory, through a stack buffer for mapped.
    ///
    /// # Errors
    ///
    /// What `reader` gives, `UnexpectedEof` among it.
    ///
    /// # Panics
    ///
    /// When they run past the sink.
    pub fn read_from(&mut self, at: usize, len: usize, reader: &mut dyn Read) -> io::Result<()> {
        self.read_from_with(at, len, reader, |_| {})
    }

    /// As [`read_from`](Self::read_from), showing `see` the bytes in
    /// order as they pass (to check them without reading the sink back).
    ///
    /// # Errors
    ///
    /// As [`read_from`](Self::read_from).
    ///
    /// # Panics
    ///
    /// As [`read_from`](Self::read_from).
    pub fn read_from_with(
        &mut self,
        at: usize,
        len: usize,
        reader: &mut dyn Read,
        mut see: impl FnMut(&[u8]),
    ) -> io::Result<()> {
        let dst = self.range(at, len);
        if self.plain {
            // SAFETY: ordinary memory, inside the range (checked), which
            // this sink holds alone.
            let slice = unsafe { std::slice::from_raw_parts_mut(dst, len) };
            reader.read_exact(slice)?;
            see(slice);
            return Ok(());
        }
        let mut bounce = [0u8; BOUNCE];
        let mut done = 0;
        while done < len {
            let n = (len - done).min(BOUNCE);
            reader.read_exact(&mut bounce[..n])?;
            see(&bounce[..n]);
            // SAFETY: `done + n ≤ len`, inside the range (checked).
            unsafe { dst.add(done).copy_from_nonoverlapping(bounce.as_ptr(), n) };
            done += n;
        }
        Ok(())
    }

    /// `len` bytes from `at` as a sink of their own.
    ///
    /// # Panics
    ///
    /// When they run past it.
    #[must_use]
    pub fn sub(&mut self, at: usize, len: usize) -> Sink<'_> {
        let ptr = self.range(at, len);
        Sink {
            // SAFETY: inside the range, from a non-null pointer.
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len,
            plain: self.plain,
            _borrow: PhantomData,
        }
    }

    /// Writes mips `mips` of `image` to `at` (one copy: they are one run).
    ///
    /// # Panics
    ///
    /// As [`Layout::mips_bytes`] and [`put`](Self::put).
    pub fn put_mips(&mut self, at: usize, image: &ImageData<'_>, mips: Range<u32>) {
        self.put(at, image.mips(mips));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{BlockFormat, Dimension, Extent, Format};

    fn region(mip: u32, x: u32, y: u32, w: u32, h: u32) -> Region {
        Region {
            mip,
            layer: 0,
            x,
            y,
            z: 0,
            extent: Extent::new(w, h),
        }
    }

    #[test]
    fn data_checks_its_length() {
        let bytes = [7u8; 16];
        assert!(ImageData::tight(Format::Rgba8Unorm, 2, 2, &bytes).is_ok());
        assert_eq!(
            ImageData::tight(Format::Rgba8Unorm, 2, 3, &bytes),
            Err(LayoutError::Length {
                expected: 24,
                got: 16
            })
        );
        let l = Layout::d2(Format::Rgba8Unorm, 4, 4, 3).unwrap();
        let buf = ImageBuf::zeroed(l);
        assert_eq!(buf.bytes().len() as u64, l.size());
        assert_eq!(buf.data().subresource(0, 0).unwrap().len(), 64);
        assert_eq!(buf.data().mips(1..3).len(), 32);
        assert!(buf.data().subresource(3, 0).is_none());
    }

    #[test]
    fn rects_go_in_and_out() {
        let l = Layout::d2(Format::Rgba8Unorm, 8, 4, 2).unwrap();
        let mut buf = ImageBuf::zeroed(l);
        // A 3×2 box at (2, 1), source rows 16 bytes apart (4 bytes spare).
        let src: Vec<u8> = (0..28).collect();
        assert_eq!(buf.write_rect(region(0, 2, 1, 3, 2), &src, 16), Ok(24));
        let m0 = buf.subresource(0, 0).unwrap();
        assert_eq!(&m0[32 + 8..32 + 20], &src[..12]);
        assert_eq!(&m0[64 + 8..64 + 20], &src[16..28]);
        assert!(m0[..40].iter().all(|&b| b == 0));
        let mut back = [0u8; 24];
        assert_eq!(
            buf.data().read_rect(region(0, 2, 1, 3, 2), &mut back, 12),
            Ok(24)
        );
        assert_eq!(&back[..12], &src[..12]);
        assert_eq!(&back[12..], &src[16..28]);
        assert_eq!(
            buf.write_rect(region(0, 2, 1, 3, 2), &src, 8),
            Err(LayoutError::Pitch { row: 12, pitch: 8 })
        );
        assert_eq!(
            buf.write_rect(region(0, 2, 1, 3, 2), &src[..27], 16),
            Err(LayoutError::Length {
                expected: 28,
                got: 27
            })
        );
    }

    #[test]
    fn block_rects_and_volumes() {
        // BC1 12×8: 3×2 blocks. Write the right column of blocks.
        let l = Layout::d2(BlockFormat::Bc1RgbaUnorm, 12, 8, 1).unwrap();
        let mut buf = ImageBuf::zeroed(l);
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_eq!(buf.write_rect(region(0, 8, 0, 4, 8), &src, 8), Ok(16));
        let m = buf.subresource(0, 0).unwrap();
        assert_eq!(&m[16..24], &src[..8]);
        assert_eq!(&m[40..48], &src[8..]);
        assert_eq!(
            buf.write_rect(region(0, 6, 0, 4, 4), &src, 8),
            Err(LayoutError::Unaligned)
        );
        // A 4×2×3 volume: the middle slice's middle 2×1.
        let v = Layout::new(
            Format::R8Unorm,
            Extent {
                width: 4,
                height: 2,
                depth: 3,
            },
            1,
            1,
            Dimension::D3,
        )
        .unwrap();
        let mut vol = ImageBuf::zeroed(v);
        let r = Region {
            mip: 0,
            layer: 0,
            x: 1,
            y: 1,
            z: 1,
            extent: Extent {
                width: 2,
                height: 1,
                depth: 2,
            },
        };
        assert_eq!(vol.write_rect(r, &[9, 9, 8, 8], 2), Ok(4));
        assert_eq!(
            vol.bytes(),
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 0, 0, 8, 8, 0
            ]
        );
    }

    #[test]
    fn pairs_split_the_buffer() {
        let l = Layout::new(Format::R8Unorm, Extent::new(4, 4), 3, 2, Dimension::D2Array).unwrap();
        let mut buf = ImageBuf::zeroed(l);
        buf.subresource_mut(0, 1).unwrap().fill(5);
        let (src, dst) = buf.subresource_pair((0, 1), (1, 1));
        assert_eq!((src.len(), dst.len()), (16, 4));
        assert!(src.iter().all(|&b| b == 5));
        dst.fill(6);
        let (src, dst) = buf.subresource_pair((1, 1), (0, 0));
        assert!(src.iter().all(|&b| b == 6));
        assert_eq!(dst.len(), 16);
    }

    #[test]
    fn sinks_write_inside_only() {
        let mut mem = vec![0u8; 32];
        {
            let mut sink = Sink::new(&mut mem);
            sink.put(2, &[1, 2]);
            sink.fill(30, 2, 9);
            // Two rows of 3 from a pitch of 4, to a pitch of 5.
            sink.put_rows(8, 5, &[1, 2, 3, 0, 4, 5, 6], 4, 3, 2);
            let mut sub = sink.sub(20, 8);
            sub.read_from(1, 3, &mut &[7u8, 7, 7][..]).unwrap();
            assert!(sub.read_from(0, 4, &mut &[1u8][..]).is_err());
        }
        assert_eq!(&mem[..4], &[0, 0, 1, 2]);
        assert_eq!(&mem[8..16], &[1, 2, 3, 0, 0, 4, 5, 6]);
        assert_eq!(&mem[21..24], &[7, 7, 7]);
        assert_eq!(&mem[30..], &[9, 9]);
    }

    #[test]
    fn mapped_sinks_read_through_the_bounce() {
        let mut mem = vec![0u8; BOUNCE * 2 + 100];
        let src: Vec<u8> = (0..mem.len())
            .map(|i| u8::try_from(i * 7 % 251).unwrap())
            .collect();
        let ptr = NonNull::new(mem.as_mut_ptr()).unwrap();
        // SAFETY: `mem`, alone, for the sink's life.
        let mut sink = unsafe { Sink::from_raw(ptr, BOUNCE * 2 + 100) };
        sink.read_from(10, src.len() - 10, &mut &src[..]).unwrap();
        assert_eq!(&mem[10..], &src[..src.len() - 10]);
    }

    #[test]
    #[should_panic(expected = "bytes into a sink of 4")]
    fn sinks_refuse_past_their_end() {
        let mut mem = [0u8; 4];
        Sink::new(&mut mem).put(3, &[1, 2]);
    }
}
