//! Copies, clears and small writes.

use majestix_core::desc::{
    Block, BufferCopy, BufferUsage, ClearValue, Dimension, Extent, Format, Region,
};
use numerobis::directx::modern::format as facts;
use windows::Win32::Graphics::Direct3D11::*;

use super::Recording;
use crate::device::{Shared, has_stencil};
use crate::error::{Error, Result};
use crate::handle::{Buffer, Home, Texture};
use crate::memory::readback::{Part, Rows, Shape, Staged, Texels};

/// Bytes written at once by a fill.
const CHUNK: u64 = 64 << 10;

/// A texture's unit of storage in a buffer, the format of a plain texture
/// that takes its copies, and how that one's texels become the buffer's.
fn storage(t: &Texture) -> (Block, u32, Texels) {
    if let Some(block) = t.block {
        return (block.block(), t.view, Texels::Same);
    }
    let texel = |bytes| Block {
        bytes,
        width: 1,
        height: 1,
    };
    let Some(depth) = facts::depth(t.view) else {
        return (texel(t.format.bytes()), t.view, Texels::Same);
    };
    match t.format {
        Format::D16Unorm => (texel(2), depth.resource, Texels::Same),
        Format::D32Sfloat => (texel(4), depth.resource, Texels::Same),
        Format::D32SfloatS8Uint => (texel(4), depth.resource, Texels::Depth32),
        _ => (texel(4), depth.resource, Texels::Depth24),
    }
}

/// `region` of a texture whose storage is `block`, as copies take it.
fn boxed(block: Block, region: &Region) -> D3D11_BOX {
    D3D11_BOX {
        left: region.x,
        top: region.y,
        front: region.z,
        right: region.x + region.extent.width.next_multiple_of(block.width),
        bottom: region.y + region.extent.height.next_multiple_of(block.height),
        back: region.z + region.extent.depth,
    }
}

const fn subresource(t: &Texture, region: &Region) -> u32 {
    region.mip + region.layer * t.mips
}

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
    assert!(
        !t.format.is_depth() || e == mip,
        "Direct3D 11 copies depth by whole mips"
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

fn check_range(buffer: &Buffer, offset: u64, size: u64) {
    let end = offset.checked_add(size);
    assert!(
        end.is_some_and(|end| end <= buffer.size),
        "{size} bytes at {offset} past a buffer of {}",
        buffer.size
    );
}

/// The rows `region` has in a buffer.
fn rows(block: Block, region: &Region, texels: Texels) -> Rows {
    let (columns, lines) = block.count(region.extent.width, region.extent.height);
    Rows {
        bytes: columns * block.bytes,
        lines,
        slices: region.extent.depth,
        texels,
    }
}

impl Shared {
    fn copy_range(&self, src: &Buffer, dst: &Buffer, r: &BufferCopy) -> Result<()> {
        let (from, to) = (src.data(), dst.data());
        let BufferCopy {
            src_offset,
            dst_offset,
            size,
        } = *r;
        if size == 0 {
            return Ok(());
        }
        if from.is_on_cpu() {
            let bytes = self.bytes(from, src_offset, size)?;
            if src.id == dst.id {
                let len = usize::try_from(size).map_err(|_| Error::OutOfMemory)?;
                // SAFETY: as many bytes of the buffer's memory, copied as
                // the ranges may overlap.
                let held = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), len) }.to_vec();
                // SAFETY: ranges inside the buffer (checked).
                return unsafe { self.put(to, dst_offset, held.as_ptr(), size) };
            }
            // SAFETY: ranges inside both buffers (checked).
            return unsafe { self.put(to, dst_offset, bytes.as_ptr(), size) };
        }
        let raw = from.raw.as_ref().ok_or(Error::Stale)?;
        to.wrote();
        match (to.home, &to.raw) {
            (Home::Device, Some(target)) => {
                let same = target == raw;
                if Self::by_constants(to, dst_offset, size) {
                    return self.through_window(target, dst_offset, size, |window, at| {
                        self.copy_raw((window, at), (raw, src_offset), size);
                    });
                }
                if same && !self.paths.overlap {
                    let between = self.plain_buffer(size)?;
                    self.copy_raw((&between, 0), (raw, src_offset), size);
                    self.copy_raw((target, dst_offset), (&between, 0), size);
                } else {
                    self.copy_raw((target, dst_offset), (raw, src_offset), size);
                }
                Ok(())
            }
            (Home::Readback, _) => {
                let staging = self.staging_buffer(size)?;
                self.copy_raw((&staging, 0), (raw, src_offset), size);
                self.file_part(
                    to,
                    Part {
                        at: dst_offset,
                        size,
                        staged: Staged::Buffer(staging),
                    },
                );
                Ok(())
            }
            _ => Err(Error::Invalid("a copy on the GPU into upload memory")),
        }
    }

    /// `from`, tightly packed `rows`, into `region` of `dst`.
    ///
    /// # Safety
    ///
    /// `from` has the rows' size.
    unsafe fn write_texels(
        &self,
        dst: &Texture,
        region: &Region,
        (block, format): (Block, u32),
        rows: &Rows,
        from: *const u8,
    ) -> Result<()> {
        let index = subresource(dst, region);
        let to = &dst.data().raw;
        if !dst.format.is_depth() || dst.block.is_some() {
            let part = boxed(block, region);
            let whole = region.extent == dst.extent.mip(region.mip);
            // SAFETY: a box inside a live texture (checked), the caller's
            // bytes, which the call copies.
            unsafe {
                self.context.UpdateSubresource(
                    to,
                    index,
                    (!whole).then_some(&raw const part),
                    from.cast(),
                    rows.bytes,
                    rows.bytes * rows.lines,
                );
            }
            return Ok(());
        }
        // Depth textures aren't written but copied into, whole.
        let Extent { width, height, .. } = region.extent;
        let between = self.raw_image(
            &Shape {
                format,
                width,
                height,
                depth: 1,
                volume: false,
            },
            D3D11_USAGE_DEFAULT,
            0,
        )?;
        let wide: Vec<[u32; 2]>;
        let (from, pitch) = if rows.texels == Texels::Depth32 {
            let texels = width as usize * height as usize;
            // SAFETY: 4 bytes a texel of the caller's.
            wide = (0..texels)
                .map(|i| {
                    [
                        u32::from_ne_bytes(unsafe { from.add(4 * i).cast::<[u8; 4]>().read() }),
                        0,
                    ]
                })
                .collect();
            (wide.as_ptr().cast(), rows.bytes * 2)
        } else {
            (from, rows.bytes)
        };
        // SAFETY: all of a new texture from as many bytes; then two live
        // textures of one size and family of formats.
        unsafe {
            self.context
                .UpdateSubresource(&between, 0, None, from.cast(), pitch, 0);
            self.context
                .CopySubresourceRegion(to, index, 0, 0, 0, &between, 0, None);
        }
        Ok(())
    }
}

impl Recording<'_> {
    /// `t` was written: a copy of it that shaders sample is out of date.
    pub(super) fn changed(t: &Texture) {
        t.data().stale.set(true);
    }

    pub(super) fn copy_buffers(&mut self, src: &Buffer, dst: &Buffer, regions: &[BufferCopy]) {
        self.s.check(src.id, "buffer");
        self.s.check(dst.id, "buffer");
        for r in regions {
            check_range(src, r.src_offset, r.size);
            check_range(dst, r.dst_offset, r.size);
            let copied = self.s.copy_range(src, dst, r);
            self.went(copied);
        }
    }

    pub(super) fn update(&mut self, dst: &Buffer, offset: u64, bytes: &[u8]) {
        self.s.check(dst.id, "buffer");
        assert!(
            offset.is_multiple_of(4) && bytes.len().is_multiple_of(4),
            "{} bytes at {offset}: not multiples of 4",
            bytes.len()
        );
        let size = bytes.len() as u64;
        check_range(dst, offset, size);
        // SAFETY: inside the buffer, from the caller's bytes.
        let put = unsafe { self.s.put(dst.data(), offset, bytes.as_ptr(), size) };
        self.went(put);
    }

    pub(super) fn fill(&mut self, dst: &Buffer, offset: u64, size: u64, value: u32) {
        self.s.check(dst.id, "buffer");
        assert!(
            offset.is_multiple_of(4) && size.is_multiple_of(4),
            "{size} bytes at {offset}: not multiples of 4"
        );
        check_range(dst, offset, size);
        if size == 0 {
            return;
        }
        let data = dst.data();
        let clears = data.home == Home::Device
            && dst.usage.contains(BufferUsage::STORAGE)
            && offset.is_multiple_of(16)
            && size >= CHUNK;
        let filled = if clears {
            data.wrote();
            self.s.clear_words(dst, offset, size, value)
        } else {
            let bytes = usize::try_from(size.min(CHUNK) / 4).unwrap_or(0);
            let words = vec![value; bytes];
            (0..size.div_ceil(CHUNK)).try_for_each(|i| {
                let at = i * CHUNK;
                let from = words.as_ptr().cast();
                // SAFETY: inside the buffer, from as many words.
                unsafe { self.s.put(data, offset + at, from, CHUNK.min(size - at)) }
            })
        };
        self.went(filled);
    }

    pub(super) fn copy_to_texture(
        &mut self,
        src: &Buffer,
        dst: &Texture,
        regions: &[(u64, Region)],
    ) {
        self.s.check(src.id, "buffer");
        self.s.check(dst.id, "texture");
        let (block, format, texels) = storage(dst);
        for (offset, region) in regions {
            check_region(dst, region);
            let rows = rows(block, region, texels);
            check_range(src, *offset, rows.size());
            if rows.size() == 0 {
                continue;
            }
            let written = self
                .s
                .bytes(src.data(), *offset, rows.size())
                .and_then(|bytes| {
                    let from = bytes.as_ptr();
                    // SAFETY: as many bytes as the rows have.
                    unsafe {
                        self.s
                            .write_texels(dst, region, (block, format), &rows, from)
                    }
                });
            self.went(written);
        }
        Self::changed(dst);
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
        check_region(src, &region);
        let (block, format, texels) = storage(src);
        let rows = rows(block, &region, texels);
        check_range(dst, offset, rows.size());
        if rows.size() == 0 {
            return;
        }
        let shape = Shape {
            format,
            width: region.extent.width.next_multiple_of(block.width),
            height: region.extent.height.next_multiple_of(block.height),
            depth: region.extent.depth,
            volume: src.dimension == Dimension::D3,
        };
        let copied = self
            .s
            .texels_out(src, &region, block, (shape, rows), dst, offset);
        self.went(copied);
    }

    pub(super) fn copy_textures(&mut self, src: &Texture, from: Region, dst: &Texture, to: Region) {
        self.s.check(src.id, "texture");
        self.s.check(dst.id, "texture");
        check_region(src, &from);
        check_region(dst, &to);
        assert_eq!(from.extent, to.extent, "a copy between different sizes");
        let block = storage(src).0;
        let part = boxed(block, &from);
        // Depth is copied by whole subresources, which no box says.
        let whole = from.extent == src.extent.mip(from.mip);
        // SAFETY: live textures, boxes inside them.
        unsafe {
            self.s.context.CopySubresourceRegion(
                &dst.data().raw,
                subresource(dst, &to),
                to.x,
                to.y,
                to.z,
                &src.data().raw,
                subresource(src, &from),
                (!whole).then_some(&raw const part),
            );
        }
        Self::changed(dst);
    }

    pub(super) fn clear(&mut self, t: &Texture, value: ClearValue) {
        self.s.check(t.id, "texture");
        assert!(t.drawable, "a clear of a texture made without COPY_DST");
        for mip in 0..t.mips {
            let cleared = match value {
                ClearValue::Color(color) => self.s.color_part(t, (mip, None)).map(|view| {
                    // SAFETY: a view of a live texture.
                    unsafe { self.s.context.ClearRenderTargetView(&view, &color) };
                }),
                ClearValue::Depth(depth) => self
                    .s
                    .depth_part(t, (mip, None))
                    .map(|view| self.clear_depth(&view, has_stencil(t.format), depth)),
            };
            self.went(cleared);
        }
        Self::changed(t);
    }
}

impl Shared {
    /// `size` bytes at `offset` of a storage buffer set to `value`.
    fn clear_words(&self, dst: &Buffer, offset: u64, size: u64, value: u32) -> Result<()> {
        let words = |bytes: u64| u32::try_from(bytes / 4).map_err(|_| Error::OutOfMemory);
        let view = self.raw_write(dst, words(offset)?, words(size)?)?;
        // SAFETY: a view of a live buffer.
        unsafe {
            self.context
                .ClearUnorderedAccessViewUint(&view, &[value; 4]);
        }
        Ok(())
    }

    fn texels_out(
        &self,
        src: &Texture,
        region: &Region,
        block: Block,
        (shape, rows): (Shape, Rows),
        dst: &Buffer,
        offset: u64,
    ) -> Result<()> {
        let to = dst.data();
        if to.home == Home::Upload {
            return Err(Error::Invalid("a copy on the GPU into upload memory"));
        }
        let staging = self.staging_texture(shape)?;
        let part = boxed(block, region);
        let whole = region.extent == src.extent.mip(region.mip);
        // SAFETY: a box inside a live texture (checked), a staging texture
        // of its size.
        unsafe {
            self.context.CopySubresourceRegion(
                &staging,
                0,
                0,
                0,
                0,
                &src.data().raw,
                subresource(src, region),
                (!whole).then_some(&raw const part),
            );
        }
        let staged = Staged::Texture(staging, shape, rows);
        let size = rows.size();
        if to.home == Home::Readback {
            to.wrote();
            self.file_part(
                to,
                Part {
                    at: offset,
                    size,
                    staged,
                },
            );
            return Ok(());
        }
        let mut bytes = vec![0u8; usize::try_from(size).map_err(|_| Error::OutOfMemory)?];
        let into = std::ptr::NonNull::from(&mut bytes[..]).cast();
        self.unload(&staged, into, size)?;
        self.keep_staging(staged);
        // SAFETY: inside the buffer (checked), from as many bytes.
        unsafe { self.put(to, offset, bytes.as_ptr(), size) }
    }
}
