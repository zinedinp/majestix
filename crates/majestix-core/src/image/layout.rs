//! Where each mip level and layer of an image lies in its bytes: the one
//! order every image of the crate is kept in, in memory, in files and in
//! staging.
//!
//! The canonical order runs from the smallest mip to the largest, each
//! level's layers one after the other; rows are tight (whole blocks, no
//! padding), and each subresource starts at a multiple of
//! `lcm(block bytes, 16)`, which a copy from a buffer needs (Vulkan: a
//! multiple of the block size and of 4) and SIMD likes. Smallest first,
//! so the levels from any mip down are one run of bytes: what streaming
//! loads.

use std::ops::Range;

use crate::desc::{Block, Dimension, Extent, PixelFormat, Region, TextureDesc, TextureUsage};

/// Why a layout, its bytes or a region of it were refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// A side, the mip count or the layer count is 0.
    Empty,
    /// More mips than the largest side halves down to.
    TooManyMips,
    /// A cube without 6 layers, a volume with layers or a block format, a
    /// 2D image with depth.
    Dimension,
    /// The bytes don't fit in memory (or a `u64`).
    TooLarge,
    /// The bytes given aren't as many as the layout (or a box of it)
    /// takes.
    Length { expected: u64, got: u64 },
    /// Rows given closer together than a row is long.
    Pitch { row: u64, pitch: u64 },
    /// A mip or layer past the image, or a region past its level.
    OutOfRange,
    /// A region of a block format that doesn't start on a block, or ends
    /// within one short of the level's edge.
    Unaligned,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("an empty image"),
            Self::TooManyMips => f.write_str("more mips than the size halves down to"),
            Self::Dimension => f.write_str("layers or depth that don't fit the dimension"),
            Self::TooLarge => f.write_str("an image too large for memory"),
            Self::Length { expected, got } => write!(f, "{got} bytes for an image of {expected}"),
            Self::Pitch { row, pitch } => write!(f, "rows of {row} bytes {pitch} apart"),
            Self::OutOfRange => f.write_str("a mip, layer or region past the image"),
            Self::Unaligned => f.write_str("a region not on the format's blocks"),
        }
    }
}

impl std::error::Error for LayoutError {}

/// An image's shape: its format, size, mips and layers, checked once, and
/// from them where every subresource lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    format: PixelFormat,
    extent: Extent,
    mips: u32,
    layers: u32,
    dimension: Dimension,
    /// Every subresource starts at a multiple of it.
    align: u64,
    size: u64,
}

/// One mip level: its size, and where its layers lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Level {
    pub mip: u32,
    pub extent: Extent,
    /// Blocks across and down (texels, for a texel format).
    pub blocks_x: u32,
    pub blocks_y: u32,
    /// Bytes per row of blocks, tight.
    pub row_pitch: u64,
    /// Bytes per depth slice.
    pub slice_pitch: u64,
    /// Bytes of one layer's subresource: `slice_pitch × depth`.
    pub layer_size: u64,
    /// From one layer's start to the next's.
    pub layer_stride: u64,
    /// Where its first layer starts.
    pub offset: u64,
    /// From its first layer's start to its last layer's end.
    pub size: u64,
}

/// One mip level of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Subresource {
    pub mip: u32,
    pub layer: u32,
    pub extent: Extent,
    pub offset: u64,
    pub size: u64,
    pub row_pitch: u64,
    /// Rows of blocks per slice.
    pub rows: u32,
}

impl Subresource {
    /// Its bytes as a range.
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.size
    }
}

const fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Layout {
    /// A layout, checked: no empty side, at most
    /// [`full_mips`](Self::full_mips), 6 layers for a cube, one for a
    /// volume (which no block format has), depth 1 but for a volume, and
    /// bytes that fit in memory.
    ///
    /// # Errors
    ///
    /// What is wrong with it.
    pub fn new(
        format: impl Into<PixelFormat>,
        extent: Extent,
        mips: u32,
        layers: u32,
        dimension: Dimension,
    ) -> Result<Self, LayoutError> {
        let format = format.into();
        if extent.width == 0 || extent.height == 0 || extent.depth == 0 || mips == 0 || layers == 0
        {
            return Err(LayoutError::Empty);
        }
        let shape_ok = match dimension {
            Dimension::D2 => extent.depth == 1 && layers == 1,
            Dimension::D2Array => extent.depth == 1,
            Dimension::Cube => {
                extent.depth == 1 && layers.is_multiple_of(6) && extent.width == extent.height
            }
            Dimension::D3 => layers == 1 && matches!(format, PixelFormat::Texel(_)),
        };
        if !shape_ok {
            return Err(LayoutError::Dimension);
        }
        if mips > Self::full_mips(extent) {
            return Err(LayoutError::TooManyMips);
        }
        let bytes = u64::from(format.block().bytes);
        let align = bytes / gcd(bytes, 16) * 16;
        let mut layout = Self {
            format,
            extent,
            mips,
            layers,
            dimension,
            align,
            size: 0,
        };
        let mut cursor = 0u64;
        for mip in (0..mips).rev() {
            let (_, _, size) = layout.span(mip).ok_or(LayoutError::TooLarge)?;
            cursor = cursor
                .checked_next_multiple_of(align)
                .and_then(|at| at.checked_add(size))
                .ok_or(LayoutError::TooLarge)?;
        }
        usize::try_from(cursor).map_err(|_| LayoutError::TooLarge)?;
        layout.size = cursor;
        Ok(layout)
    }

    /// A 2D image of `mips` levels.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn d2(
        format: impl Into<PixelFormat>,
        width: u32,
        height: u32,
        mips: u32,
    ) -> Result<Self, LayoutError> {
        Self::new(format, Extent::new(width, height), mips, 1, Dimension::D2)
    }

    /// Mips `top..` alone, as a texture holding only them has them: its
    /// mip 0 is this one's mip `top`. Its bytes are the start of this
    /// layout's, in the same order, since the smallest mips come first:
    /// `self.mips_bytes(top..self.mips())` is `0..from_mip(top).size()`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::OutOfRange`] for `top` past the last mip.
    pub fn from_mip(&self, top: u32) -> Result<Self, LayoutError> {
        if top >= self.mips {
            return Err(LayoutError::OutOfRange);
        }
        Self::new(
            self.format,
            self.extent.mip(top),
            self.mips - top,
            self.layers,
            self.dimension,
        )
    }

    /// The levels a full chain of `extent` has, down to 1×1(×1).
    #[must_use]
    pub const fn full_mips(extent: Extent) -> u32 {
        let mut side = extent.width;
        if extent.height > side {
            side = extent.height;
        }
        if extent.depth > side {
            side = extent.depth;
        }
        if side == 0 {
            0
        } else {
            32 - side.leading_zeros()
        }
    }

    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    #[must_use]
    pub const fn extent(&self) -> Extent {
        self.extent
    }

    #[must_use]
    pub const fn mips(&self) -> u32 {
        self.mips
    }

    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.layers
    }

    #[must_use]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// What every subresource's offset is a multiple of.
    #[must_use]
    pub const fn align(&self) -> u64 {
        self.align
    }

    /// The bytes of the whole image.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub const fn block(&self) -> Block {
        self.format.block()
    }

    /// One layer's bytes at `mip`, the stride from layer to layer and the
    /// level's bytes from its first layer's start to its last's end;
    /// `None` past `u64`.
    fn span(&self, mip: u32) -> Option<(u64, u64, u64)> {
        let e = self.extent.mip(mip);
        let block = self.block();
        let (bx, by) = block.count(e.width, e.height);
        let one = u64::from(bx)
            .checked_mul(u64::from(block.bytes))?
            .checked_mul(u64::from(by))?
            .checked_mul(u64::from(e.depth))?;
        let stride = one.checked_next_multiple_of(self.align)?;
        let size = stride
            .checked_mul(u64::from(self.layers - 1))?
            .checked_add(one)?;
        Some((one, stride, size))
    }

    /// Mip `mip`'s size and place; `None` past the image.
    #[must_use]
    pub fn level(&self, mip: u32) -> Option<Level> {
        if mip >= self.mips {
            return None;
        }
        // The levels below it (smaller mips) come first; `new` checked
        // the sums.
        let mut offset = 0u64;
        for smaller in (mip + 1..self.mips).rev() {
            offset = offset.next_multiple_of(self.align) + self.span(smaller)?.2;
        }
        let offset = offset.next_multiple_of(self.align);
        let (layer_size, layer_stride, size) = self.span(mip)?;
        let extent = self.extent.mip(mip);
        let block = self.block();
        let (blocks_x, blocks_y) = block.count(extent.width, extent.height);
        let row_pitch = u64::from(blocks_x) * u64::from(block.bytes);
        let slice_pitch = row_pitch * u64::from(blocks_y);
        Some(Level {
            mip,
            extent,
            blocks_x,
            blocks_y,
            row_pitch,
            slice_pitch,
            layer_size,
            layer_stride,
            offset,
            size,
        })
    }

    /// Layer `layer` of mip `mip`; `None` past the image.
    #[must_use]
    pub fn subresource(&self, mip: u32, layer: u32) -> Option<Subresource> {
        if layer >= self.layers {
            return None;
        }
        let level = self.level(mip)?;
        Some(Subresource {
            mip,
            layer,
            extent: level.extent,
            offset: level.offset + level.layer_stride * u64::from(layer),
            size: level.layer_size,
            row_pitch: level.row_pitch,
            rows: level.blocks_y,
        })
    }

    /// The bytes of mips `mips` (smaller ones first, so one run).
    ///
    /// # Panics
    ///
    /// For an empty range or one past the image.
    #[must_use]
    pub fn mips_bytes(&self, mips: Range<u32>) -> Range<u64> {
        assert!(
            mips.start < mips.end && mips.end <= self.mips,
            "mips {mips:?} of {}",
            self.mips
        );
        let smallest = self.level(mips.end - 1).expect("checked");
        let largest = self.level(mips.start).expect("checked");
        smallest.offset..largest.offset + largest.size
    }

    /// The copies that put mips `mips`, staged in canonical order from
    /// byte `base` of a buffer, into a texture: an offset and the
    /// subresource's whole region each.
    ///
    /// # Panics
    ///
    /// As [`mips_bytes`](Self::mips_bytes).
    pub fn copies(&self, base: u64, mips: Range<u32>) -> impl Iterator<Item = (u64, Region)> + '_ {
        let start = self.mips_bytes(mips.clone()).start;
        let layers = self.layers;
        mips.rev().flat_map(move |mip| {
            (0..layers).map(move |layer| {
                let sub = self.subresource(mip, layer).expect("in range");
                let region = Region {
                    mip,
                    layer,
                    x: 0,
                    y: 0,
                    z: 0,
                    extent: sub.extent,
                };
                (base + sub.offset - start, region)
            })
        })
    }

    /// Checks `region` for an update of part of the image: inside its
    /// level and layer and, for a block format, on whole blocks (or up to
    /// the level's edge). Its bytes, tight.
    ///
    /// # Errors
    ///
    /// [`LayoutError::OutOfRange`] or [`LayoutError::Unaligned`].
    pub fn check_update(&self, region: Region) -> Result<u64, LayoutError> {
        let level = self.level(region.mip).ok_or(LayoutError::OutOfRange)?;
        let e = region.extent;
        let inside = |at: u32, len: u32, side: u32| {
            len > 0 && at.checked_add(len).is_some_and(|end| end <= side)
        };
        let layer_ok = if self.dimension == Dimension::D3 {
            region.layer == 0 && inside(region.z, e.depth, level.extent.depth)
        } else {
            region.layer < self.layers && region.z == 0 && e.depth == 1
        };
        if !layer_ok
            || !inside(region.x, e.width, level.extent.width)
            || !inside(region.y, e.height, level.extent.height)
        {
            return Err(LayoutError::OutOfRange);
        }
        let block = self.block();
        let fits = |at: u32, len: u32, side: u32, step: u32| {
            at.is_multiple_of(step) && (len.is_multiple_of(step) || at + len == side)
        };
        if !fits(region.x, e.width, level.extent.width, block.width)
            || !fits(region.y, e.height, level.extent.height, block.height)
        {
            return Err(LayoutError::Unaligned);
        }
        let (bx, by) = block.count(e.width, e.height);
        Ok(u64::from(bx) * u64::from(block.bytes) * u64::from(by) * u64::from(e.depth))
    }

    /// The rectangle `(x, y, width, height)` of mip 0 as it lies in mip
    /// `mip`: what an atlas sprite placed at multiples of `2^mip` covers
    /// there.
    #[must_use]
    pub const fn mip_rect(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        mip: u32,
    ) -> (u32, u32, u32, u32) {
        const fn side(v: u32, mip: u32) -> u32 {
            let s = v >> mip;
            if s == 0 { 1 } else { s }
        }
        (x >> mip, y >> mip, side(width, mip), side(height, mip))
    }

    /// The texture to make for it; `None` for a block format, made with
    /// the backends' `create_texture_for`.
    #[must_use]
    pub const fn texture_desc(&self, usage: TextureUsage) -> Option<TextureDesc> {
        match self.format {
            PixelFormat::Texel(format) => Some(TextureDesc {
                format,
                extent: self.extent,
                mips: self.mips,
                layers: self.layers,
                dimension: self.dimension,
                usage,
                priority: crate::desc::Priority::Normal,
            }),
            PixelFormat::Block(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{BlockFormat, Format};

    #[test]
    fn full_chains_and_checks() {
        assert_eq!(Layout::full_mips(Extent::new(1, 1)), 1);
        assert_eq!(Layout::full_mips(Extent::new(256, 3)), 9);
        assert_eq!(Layout::full_mips(Extent::new(300, 200)), 9);
        let e = Extent::new(16, 16);
        assert_eq!(
            Layout::new(Format::Rgba8Unorm, e, 6, 1, Dimension::D2),
            Err(LayoutError::TooManyMips)
        );
        assert_eq!(
            Layout::new(Format::Rgba8Unorm, e, 1, 5, Dimension::Cube),
            Err(LayoutError::Dimension)
        );
        assert_eq!(
            Layout::new(Format::Rgba8Unorm, e, 1, 2, Dimension::D2),
            Err(LayoutError::Dimension)
        );
        assert_eq!(
            Layout::new(
                BlockFormat::Bc1RgbaUnorm,
                Extent { depth: 4, ..e },
                1,
                1,
                Dimension::D3
            ),
            Err(LayoutError::Dimension)
        );
        assert_eq!(
            Layout::d2(Format::R8Unorm, 0, 4, 1),
            Err(LayoutError::Empty)
        );
        assert_eq!(
            Layout::new(
                Format::Rgba32Sfloat,
                Extent {
                    width: u32::MAX,
                    height: u32::MAX,
                    depth: 1
                },
                1,
                2048,
                Dimension::D2Array
            ),
            Err(LayoutError::TooLarge)
        );
    }

    #[test]
    fn levels_go_smallest_first_aligned() {
        // 5×3 RGBA8, 3 mips, 2 layers: 5×3, 2×1, 1×1.
        let l = Layout::new(
            Format::Rgba8Unorm,
            Extent::new(5, 3),
            3,
            2,
            Dimension::D2Array,
        )
        .unwrap();
        assert_eq!(l.align(), 16);
        let m2 = l.level(2).unwrap();
        let m1 = l.level(1).unwrap();
        let m0 = l.level(0).unwrap();
        assert_eq!((m2.offset, m2.layer_size, m2.layer_stride), (0, 4, 16));
        assert_eq!(m2.size, 20);
        assert_eq!((m1.offset, m1.layer_size, m1.size), (32, 8, 24));
        assert_eq!((m0.offset, m0.row_pitch, m0.layer_size), (64, 20, 60));
        assert_eq!(m0.layer_stride, 64);
        assert_eq!(l.size(), 64 + 64 + 60, "no padding after the last");
        assert_eq!(l.subresource(0, 1).unwrap().offset, 128);
        assert_eq!(l.mips_bytes(0..3), 0..188);
        assert_eq!(l.mips_bytes(1..3), 0..56);
        assert_eq!(l.mips_bytes(0..1), 64..188);
        assert!(l.level(3).is_none() && l.subresource(0, 2).is_none());
        // Every subresource aligned, none overlapping, all within size.
        let mut subs: Vec<_> = (0..3)
            .flat_map(|m| (0..2).map(move |y| (m, y)))
            .map(|(m, y)| l.subresource(m, y).unwrap().range())
            .collect();
        subs.sort_by_key(|r| r.start);
        for w in subs.windows(2) {
            assert!(w[0].end <= w[1].start);
        }
        assert!(subs.iter().all(|r| r.start % 16 == 0 && r.end <= l.size()));
    }

    #[test]
    fn blocks_count_partial_edges() {
        // BC1 10×6: 3×2 blocks of 8 bytes; mip 1 5×3: 2×1; mip 2 2×1: 1×1.
        let l = Layout::d2(BlockFormat::Bc1RgbaUnorm, 10, 6, 3).unwrap();
        let m0 = l.level(0).unwrap();
        assert_eq!((m0.blocks_x, m0.blocks_y, m0.row_pitch), (3, 2, 24));
        assert_eq!(m0.layer_size, 48);
        assert_eq!(l.level(1).unwrap().layer_size, 16);
        assert_eq!(l.level(2).unwrap().layer_size, 8);
        assert_eq!(l.size(), 16 + 16 + 48);
        // RGB8: lcm(3, 16).
        let rgb = Layout::d2(Format::Rgb8Unorm, 3, 3, 2).unwrap();
        assert_eq!(rgb.align(), 48);
        assert_eq!(rgb.level(0).unwrap().offset, 48);
    }

    #[test]
    fn copies_cover_the_staged_range() {
        let l = Layout::new(
            Format::Rgba8Unorm,
            Extent::new(8, 8),
            4,
            2,
            Dimension::D2Array,
        )
        .unwrap();
        let all: Vec<_> = l.copies(1000, 0..4).collect();
        assert_eq!(all.len(), 8);
        assert_eq!(
            all[0],
            (
                1000,
                Region {
                    mip: 3,
                    layer: 0,
                    x: 0,
                    y: 0,
                    z: 0,
                    extent: Extent::new(1, 1)
                }
            )
        );
        let top: Vec<_> = l.copies(0, 0..2).collect();
        let start = l.mips_bytes(0..2).start;
        for (offset, region) in top {
            let sub = l.subresource(region.mip, region.layer).unwrap();
            assert_eq!(offset, sub.offset - start);
        }
    }

    #[test]
    fn updates_lie_on_blocks() {
        let l = Layout::d2(BlockFormat::Bc7Unorm, 10, 10, 2).unwrap();
        let r = |x, y, w, h, mip| Region {
            mip,
            layer: 0,
            x,
            y,
            z: 0,
            extent: Extent::new(w, h),
        };
        assert_eq!(l.check_update(r(4, 4, 4, 4, 0)), Ok(16));
        assert_eq!(l.check_update(r(8, 8, 2, 2, 0)), Ok(16), "to the edge");
        assert_eq!(
            l.check_update(r(2, 0, 4, 4, 0)),
            Err(LayoutError::Unaligned)
        );
        assert_eq!(
            l.check_update(r(0, 0, 3, 4, 0)),
            Err(LayoutError::Unaligned)
        );
        assert_eq!(l.check_update(r(0, 0, 5, 5, 1)), Ok(64));
        assert_eq!(
            l.check_update(r(8, 8, 4, 4, 0)),
            Err(LayoutError::OutOfRange)
        );
        assert_eq!(
            l.check_update(r(0, 0, 1, 1, 2)),
            Err(LayoutError::OutOfRange)
        );
        let t = Layout::d2(Format::Rgba8Unorm, 10, 10, 1).unwrap();
        assert_eq!(t.check_update(r(3, 7, 2, 3, 0)), Ok(24));
        assert_eq!(
            t.check_update(r(3, 7, 0, 3, 0)),
            Err(LayoutError::OutOfRange)
        );
        assert_eq!(Layout::mip_rect(32, 48, 16, 16, 2), (8, 12, 4, 4));
        assert_eq!(Layout::mip_rect(32, 48, 16, 16, 5), (1, 1, 1, 1));
    }

    #[test]
    fn tails_are_the_start_of_the_bytes() {
        let shapes = [
            Layout::d2(Format::Rgb8Unorm, 37, 21, 6).unwrap(),
            Layout::new(
                BlockFormat::Bc1RgbaUnorm,
                Extent::new(64, 64),
                7,
                12,
                Dimension::Cube,
            )
            .unwrap(),
            Layout::new(
                Format::R8Unorm,
                Extent {
                    width: 16,
                    height: 8,
                    depth: 4,
                },
                5,
                1,
                Dimension::D3,
            )
            .unwrap(),
        ];
        for l in shapes {
            for top in 0..l.mips() {
                let tail = l.from_mip(top).unwrap();
                assert_eq!(tail.mips(), l.mips() - top);
                assert_eq!(l.mips_bytes(top..l.mips()), 0..tail.size());
                for m in 0..tail.mips() {
                    for layer in 0..l.layers() {
                        let (a, b) = (
                            l.subresource(m + top, layer).unwrap(),
                            tail.subresource(m, layer).unwrap(),
                        );
                        assert_eq!((a.offset, a.size, a.extent), (b.offset, b.size, b.extent));
                    }
                }
            }
            assert_eq!(l.from_mip(l.mips()), Err(LayoutError::OutOfRange));
        }
    }
}
