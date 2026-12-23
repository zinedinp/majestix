//! Copies, clears and small writes.

use std::mem::ManuallyDrop;

use majestix_core::desc::{
    Access, Block, BufferCopy, Class, ClearValue, Dimension, Format, Region,
};
use numerobis::directx::modern::barrier::state;
use numerobis::directx::modern::format::{PLACEMENT_ALIGNMENT, ROW_PITCH_ALIGNMENT, dxgi};
use windows::Win32::Graphics::Direct3D12::*;

use super::Recording;
use super::barrier::Part;
use super::recorder::CHUNK;
use crate::convert;
use crate::device::{color_view, depth_view};
use crate::handle::{Buffer, Raw, Texture};

/// A copy's end in a texture.
fn subresource(t: &Texture, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrow(t.raw),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

/// A copy's end in a buffer.
fn placed(
    buffer: &Buffer,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrow(buffer.raw),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

fn borrow(raw: Raw) -> ManuallyDrop<Option<ID3D12Resource>> {
    super::barrier::wrap(raw)
}

/// A texture's unit of storage and the format its rows have in a buffer.
fn storage(t: &Texture) -> (Block, u32) {
    if let Some(block) = t.block {
        return (block.block(), t.view);
    }
    let texel = |bytes| Block {
        bytes,
        width: 1,
        height: 1,
    };
    match t.format {
        Format::D16Unorm => (texel(2), dxgi::R16_TYPELESS),
        // Depth alone, the first plane.
        f if f.is_depth() => (texel(4), dxgi::R32_TYPELESS),
        f => (texel(f.bytes()), t.view),
    }
}

/// One copy between a buffer and a box of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    /// Where the piece's image starts in the buffer's resource.
    offset: u64,
    pitch: u32,
    /// Texels to skip at the start of its rows.
    left: u32,
    /// The box in the texture.
    y: u32,
    z: u32,
    height: u32,
    depth: u32,
}

/// Splits the copy of tightly packed `region` at `offset` into what
/// Direct3D copies: all at once where rows and start are aligned (or
/// `tight`: need not be), else row by row, each inside an aligned image of
/// one row.
fn pieces(block: Block, region: &Region, offset: u64, tight: bool, mut each: impl FnMut(Piece)) {
    let (columns, rows) = block.count(region.extent.width, region.extent.height);
    let row = columns * block.bytes;
    let whole = Piece {
        offset,
        pitch: row,
        left: 0,
        y: region.y,
        z: region.z,
        height: region.extent.height,
        depth: region.extent.depth,
    };
    if tight
        || row.is_multiple_of(ROW_PITCH_ALIGNMENT) && offset.is_multiple_of(PLACEMENT_ALIGNMENT)
    {
        each(whole);
        return;
    }
    for z in 0..region.extent.depth {
        for y in 0..rows {
            let line = u64::from(z) * u64::from(rows) + u64::from(y);
            let at = offset + line * u64::from(row);
            // The aligned start before it that is whole blocks away: the
            // first but for blocks of 12 bytes.
            let bytes = u64::from(block.bytes);
            let start = (0..bytes)
                .filter_map(|k| {
                    (at / PLACEMENT_ALIGNMENT * PLACEMENT_ALIGNMENT)
                        .checked_sub(k * PLACEMENT_ALIGNMENT)
                })
                .find(|start| (at - start).is_multiple_of(bytes))
                .expect("an offset of whole texels");
            let skipped = u32::try_from((at - start) / bytes).unwrap_or(0);
            each(Piece {
                offset: start,
                pitch: (skipped * block.bytes + row).next_multiple_of(ROW_PITCH_ALIGNMENT),
                left: skipped * block.width,
                y: region.y + y * block.height,
                z: region.z + z,
                height: block.height.min(region.extent.height - y * block.height),
                depth: 1,
            });
        }
    }
}

impl Recording<'_> {
    fn check_region(t: &Texture, region: &Region) {
        let mip = t.extent.mip(region.mip);
        let layers = if t.dimension == Dimension::D3 {
            1
        } else {
            t.layers
        };
        let e = region.extent;
        assert!(
            region.mip < t.mips
                && region.layer < layers
                && region.x + e.width <= mip.width
                && region.y + e.height <= mip.height
                && region.z + e.depth <= mip.depth,
            "{region:?} past a texture of {:?}",
            t.extent
        );
        if let Some(block) = t.block {
            let b = block.block();
            let whole = |at: u32, len: u32, side: u32, of: u32| {
                at.is_multiple_of(side) && (len.is_multiple_of(side) || at + len == of)
            };
            assert!(
                whole(region.x, e.width, b.width, mip.width)
                    && whole(region.y, e.height, b.height, mip.height),
                "{region:?} splits blocks"
            );
        }
    }

    pub(super) fn copy_buffers(&mut self, src: &Buffer, dst: &Buffer, regions: &[BufferCopy]) {
        self.s.check(src.id, "buffer");
        self.s.check(dst.id, "buffer");
        assert!(
            self.touched.is_none() || src.raw != dst.raw,
            "a copy inside one buffer needs enhanced barriers"
        );
        self.touch(src, state::COPY_SOURCE);
        self.touch(dst, state::COPY_DEST);
        for r in regions {
            assert!(
                r.src_offset + r.size <= src.size && r.dst_offset + r.size <= dst.size,
                "{r:?} past its buffers"
            );
            // SAFETY: ranges of live buffers.
            unsafe {
                self.list.CopyBufferRegion(
                    dst.raw.get(),
                    dst.offset + r.dst_offset,
                    src.raw.get(),
                    src.offset + r.src_offset,
                    r.size,
                );
            }
        }
    }

    pub(super) fn update(&mut self, dst: &Buffer, offset: u64, bytes: &[u8]) {
        assert!(
            offset.is_multiple_of(4) && bytes.len().is_multiple_of(4),
            "{} bytes at {offset}: not multiples of 4",
            bytes.len()
        );
        if bytes.is_empty() {
            return;
        }
        let Some((src, src_offset, to)) = self.scratch(bytes.len() as u64, 4) else {
            return;
        };
        // SAFETY: as many bytes of upload memory, this recording's alone.
        unsafe { to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        let region = BufferCopy {
            src_offset,
            dst_offset: offset,
            size: bytes.len() as u64,
        };
        self.copy_buffers(&src, dst, &[region]);
    }

    pub(super) fn fill(&mut self, dst: &Buffer, offset: u64, size: u64, value: u32) {
        assert!(
            offset.is_multiple_of(4) && size.is_multiple_of(4),
            "{size} bytes at {offset}: not multiples of 4"
        );
        if size == 0 {
            return;
        }
        let part = size.min(CHUNK);
        let Some((src, src_offset, to)) = self.scratch(part, 4) else {
            return;
        };
        for i in 0..usize::try_from(part / 4).unwrap_or(0) {
            // SAFETY: inside `part` bytes of upload memory.
            unsafe { to.add(i * 4).cast::<[u8; 4]>().write(value.to_ne_bytes()) };
        }
        let regions: Vec<_> = (0..size.div_ceil(part))
            .map(|i| BufferCopy {
                src_offset,
                dst_offset: offset + i * part,
                size: part.min(size - i * part),
            })
            .collect();
        self.copy_buffers(&src, dst, &regions);
    }

    /// The image a piece is, `width` texels wide.
    fn footprint(
        t: &Texture,
        piece: &Piece,
        width: u32,
        format: u32,
    ) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        // A block format's image is whole blocks.
        let block = t
            .block
            .map_or((1, 1), |b| (b.block().width, b.block().height));
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: piece.offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: convert::dxgi(format),
                Width: (piece.left + width).next_multiple_of(block.0),
                Height: piece.height.next_multiple_of(block.1),
                Depth: piece.depth,
                RowPitch: piece.pitch,
            },
        }
    }

    pub(super) fn copy_to_texture(
        &mut self,
        src: &Buffer,
        dst: &Texture,
        regions: &[(u64, Region)],
    ) {
        self.s.check(src.id, "buffer");
        self.s.check(dst.id, "texture");
        self.touch(src, state::COPY_SOURCE);
        let (block, format) = storage(dst);
        for (offset, region) in regions {
            Self::check_region(dst, region);
            let to = subresource(dst, region.mip + region.layer * dst.mips);
            let width = region.extent.width;
            let tight = self.s.paths.tight_copies;
            pieces(block, region, src.offset + offset, tight, |p| {
                let from = placed(src, Self::footprint(dst, &p, width, format));
                let all = D3D12_BOX {
                    left: p.left,
                    top: 0,
                    front: 0,
                    right: p.left + width.next_multiple_of(block.width),
                    bottom: p.height.next_multiple_of(block.height),
                    back: p.depth,
                };
                // SAFETY: live resources; the box is inside the image, the
                // image inside the buffer (its rows are the region's).
                unsafe {
                    self.list.CopyTextureRegion(
                        &raw const to,
                        region.x,
                        p.y,
                        p.z,
                        &raw const from,
                        Some(&raw const all),
                    );
                }
            });
        }
    }

    pub(super) fn copy_from_texture(
        &mut self,
        src: &Texture,
        region: Region,
        dst: &Buffer,
        offset: u64,
    ) {
        self.s.check(src.id, "texture");
        self.s.check(dst.id, "buffer");
        Self::check_region(src, &region);
        self.touch(dst, state::COPY_DEST);
        let (block, format) = storage(src);
        let from = subresource(src, region.mip + region.layer * src.mips);
        let width = region.extent.width;
        let tight = self.s.paths.tight_copies;
        pieces(block, &region, dst.offset + offset, tight, |p| {
            let to = placed(dst, Self::footprint(src, &p, width, format));
            let all = D3D12_BOX {
                left: region.x,
                top: p.y,
                front: p.z,
                right: region.x + width.next_multiple_of(block.width),
                bottom: p.y + p.height.next_multiple_of(block.height),
                back: p.z + p.depth,
            };
            // SAFETY: as above, the other way.
            unsafe {
                self.list.CopyTextureRegion(
                    &raw const to,
                    p.left,
                    0,
                    0,
                    &raw const from,
                    Some(&raw const all),
                );
            }
        });
    }

    pub(super) fn copy_textures(&mut self, src: &Texture, from: Region, dst: &Texture, to: Region) {
        self.s.check(src.id, "texture");
        self.s.check(dst.id, "texture");
        Self::check_region(src, &from);
        Self::check_region(dst, &to);
        assert_eq!(from.extent, to.extent, "a copy between different sizes");
        let source = subresource(src, from.mip + from.layer * src.mips);
        let target = subresource(dst, to.mip + to.layer * dst.mips);
        let block = src
            .block
            .map_or((1, 1), |b| (b.block().width, b.block().height));
        let part = D3D12_BOX {
            left: from.x,
            top: from.y,
            front: from.z,
            right: from.x + from.extent.width.next_multiple_of(block.0),
            bottom: from.y + from.extent.height.next_multiple_of(block.1),
            back: from.z + from.extent.depth,
        };
        // Depth is copied by whole subresources, which no box says.
        let whole = from.extent == src.extent.mip(from.mip);
        // SAFETY: live textures, boxes inside them.
        unsafe {
            self.list.CopyTextureRegion(
                &raw const target,
                to.x,
                to.y,
                to.z,
                &raw const source,
                (!whole).then_some(&raw const part),
            );
        }
    }

    pub(super) fn clear(&mut self, t: &Texture, value: ClearValue) {
        self.s.check(t.id, "texture");
        assert!(t.drawable, "a clear of a texture made without COPY_DST");
        let written = match value {
            ClearValue::Color(_) => Access::COLOR_WRITE,
            ClearValue::Depth(_) => Access::DEPTH_WRITE,
        };
        self.part(t, Part::Whole, Access::COPY_WRITE, written);
        for mip in 0..t.mips {
            match value {
                ClearValue::Color(color) => {
                    let desc = color_view(t, mip, None);
                    self.with_color_view(t, &desc, |rec, view| {
                        // SAFETY: a view of a live texture in its state.
                        unsafe { rec.list.ClearRenderTargetView(view, &color, None) };
                    });
                }
                ClearValue::Depth(depth) => {
                    let Ok(range) = self.s.depth_views.take(1) else {
                        self.failed
                            .get_or_insert(crate::Error::Descriptors("depth-stencil"));
                        return;
                    };
                    let view = self.s.depth_views.cpu(range.offset);
                    let desc = depth_view(t, mip, None);
                    let mut flags = D3D12_CLEAR_FLAG_DEPTH;
                    if t.format.class() == Class::DepthStencil {
                        flags |= D3D12_CLEAR_FLAG_STENCIL;
                    }
                    // SAFETY: as for colours; the list reads the view as
                    // the clear is recorded.
                    unsafe {
                        self.s
                            .raw
                            .CreateDepthStencilView(t.raw.get(), Some(&raw const desc), view);
                        self.list.ClearDepthStencilView(view, flags, depth, 0, None);
                    }
                    self.s.depth_views.give(range);
                }
            }
        }
        self.part(t, Part::Whole, written, Access::COPY_WRITE);
    }

    /// Makes a render target view for one command, which reads it as it is
    /// recorded.
    pub(super) fn with_color_view(
        &mut self,
        t: &Texture,
        desc: &D3D12_RENDER_TARGET_VIEW_DESC,
        record: impl FnOnce(&mut Self, D3D12_CPU_DESCRIPTOR_HANDLE),
    ) {
        let Ok(range) = self.s.color_views.take(1) else {
            self.failed
                .get_or_insert(crate::Error::Descriptors("render target"));
            return;
        };
        let view = self.s.color_views.cpu(range.offset);
        // SAFETY: a live texture made to be drawn into, a descriptor of
        // ours.
        unsafe {
            self.s
                .raw
                .CreateRenderTargetView(t.raw.get(), Some(std::ptr::from_ref(desc)), view);
        }
        record(self, view);
        self.s.color_views.give(range);
    }
}

#[cfg(test)]
mod tests {
    use majestix_core::desc::Extent;

    use super::*;

    fn split(bytes: u32, region: Region, offset: u64, tight: bool) -> Vec<Piece> {
        let block = Block {
            bytes,
            width: 1,
            height: 1,
        };
        let mut out = Vec::new();
        pieces(block, &region, offset, tight, |p| out.push(p));
        out
    }

    #[test]
    fn unaligned_copies_go_row_by_row() {
        let region = Region {
            y: 4,
            ..Region::whole(Extent::new(13, 7))
        };
        assert_eq!(split(4, region, 52, true).len(), 1);
        assert_eq!(
            split(4, Region::whole(Extent::new(64, 7)), 512, false).len(),
            1
        );
        let rows = split(4, region, 1000, false);
        assert_eq!(rows.len(), 7);
        for (i, p) in (0..).zip(&rows) {
            assert_eq!(p.offset % PLACEMENT_ALIGNMENT, 0);
            assert_eq!(p.pitch % ROW_PITCH_ALIGNMENT, 0);
            assert_eq!(p.offset + u64::from(p.left) * 4, 1000 + u64::from(i) * 52);
            assert_eq!((p.y, p.height), (4 + i, 1));
        }
    }

    #[test]
    fn texels_of_twelve_bytes_find_their_start() {
        for p in split(12, Region::whole(Extent::new(5, 9)), 12 * 100, false) {
            assert_eq!(p.offset % PLACEMENT_ALIGNMENT, 0);
        }
    }
}
