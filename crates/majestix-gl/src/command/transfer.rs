//! Copies and fills, run in order with the frame's other commands.

use glow::HasContext;
use majestix_core::desc::{BufferCopy, BufferUsage, Region, TextureUsage};
use numerobis::elem::{Pod, as_bytes};

use super::Recording;
use crate::convert::int;
use crate::handle::{Buffer, Texture};
use crate::resource::texture;

impl Recording<'_> {
    /// Copies `regions` from `src` to `dst`.
    ///
    /// # Panics
    ///
    /// For stale buffers, missing copy usages, or ranges past either end.
    pub fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        let device = self.0.device;
        device.check(src.id, "buffer");
        device.check(dst.id, "buffer");
        src.require(BufferUsage::COPY_SRC, "copy from");
        dst.require(BufferUsage::COPY_DST, "copy to");
        let gl = device.gl();
        // SAFETY: live buffers, every range checked.
        unsafe {
            gl.bind_buffer(glow::COPY_READ_BUFFER, Some(src.raw));
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(dst.raw));
            for r in regions {
                src.check_range(r.src_offset, r.size, "copy from");
                dst.check_range(r.dst_offset, r.size, "copy to");
                gl.copy_buffer_sub_data(
                    glow::COPY_READ_BUFFER,
                    glow::COPY_WRITE_BUFFER,
                    int(r.src_offset),
                    int(r.dst_offset),
                    int(r.size),
                );
            }
            gl.bind_buffer(glow::COPY_READ_BUFFER, None);
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
        }
    }

    /// Writes `data` at `offset` of `dst`.
    ///
    /// # Panics
    ///
    /// For a stale buffer, one without [`BufferUsage::COPY_DST`], or a
    /// range past its end.
    pub fn update_buffer<T: Pod>(&mut self, dst: Buffer, offset: u64, data: &[T]) {
        dst.require(BufferUsage::COPY_DST, "update");
        self.0.device.write_buffer(dst, offset, as_bytes(data));
    }

    /// Fills `size` bytes from `offset` with the `u32` `value`.
    ///
    /// # Panics
    ///
    /// For a stale buffer, one without [`BufferUsage::COPY_DST`], a range
    /// past its end, or an offset or size not a multiple of 4.
    pub fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, value: u32) {
        let device = self.0.device;
        device.check(dst.id, "buffer");
        dst.require(BufferUsage::COPY_DST, "fill");
        dst.check_range(offset, size, "fill");
        assert!(offset.is_multiple_of(4) && size.is_multiple_of(4), "fills go in whole u32s");
        if let Some(clear) = device.extra().clear_buffer_sub_data {
            let gl = device.gl();
            // SAFETY: a live buffer, in range; the value outlives the call.
            unsafe {
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(dst.raw));
                clear(
                    glow::COPY_WRITE_BUFFER,
                    glow::R32UI,
                    isize::try_from(offset).expect("offsets fit isize"),
                    isize::try_from(size).expect("sizes fit isize"),
                    glow::RED_INTEGER,
                    glow::UNSIGNED_INT,
                    (&raw const value).cast(),
                );
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            }
        } else {
            let words = vec![value; usize::try_from(size / 4).expect("2 GiB fits usize")];
            device.write_buffer(dst, offset, as_bytes(&words));
        }
    }

    /// Copies tightly packed texels from `offset` of `src` into `region`.
    ///
    /// # Panics
    ///
    /// For stale handles, missing copy usages, or ranges outside either.
    pub fn copy_buffer_to_texture(&mut self, src: Buffer, offset: u64, dst: Texture, region: Region) {
        let device = self.0.device;
        device.check(src.id, "buffer");
        device.check(dst.id, "texture");
        src.require(BufferUsage::COPY_SRC, "copy from");
        assert!(dst.usage.contains(TextureUsage::COPY_DST), "copy to a texture without COPY_DST");
        texture::check_region(dst, region);
        src.check_range(offset, texture::texel_bytes(dst.format, region.extent), "copy from");
        let gl = device.gl();
        let at = u32::try_from(offset).expect("offsets fit u32");
        // SAFETY: live objects, the ranges checked.
        unsafe {
            gl.bind_buffer(glow::PIXEL_UNPACK_BUFFER, Some(src.raw));
            texture::sub_image(gl, dst, region, glow::PixelUnpackData::BufferOffset(at));
            gl.bind_buffer(glow::PIXEL_UNPACK_BUFFER, None);
        }
    }
    /// Reads `region` (one layer) of `src` into `dst` at `offset`,
    /// tightly packed.
    ///
    /// # Panics
    ///
    /// When a handle is stale or lacks its copy usage, the region lies
    /// outside the texture, the bytes run past the buffer, or `src` is a
    /// depth texture.
    pub fn copy_texture_to_buffer(&mut self, src: Texture, region: Region, dst: Buffer, offset: u64) {
        let device = self.0.device;
        device.check(src.id, "texture");
        device.check(dst.id, "buffer");
        assert!(src.usage.contains(TextureUsage::COPY_SRC), "copy from a texture without COPY_SRC");
        dst.require(BufferUsage::COPY_DST, "copy to");
        assert!(!src.format.is_depth(), "depth textures aren't read back");
        assert!(region.extent.depth == 1, "one layer at a time");
        texture::check_region(src, region);
        dst.check_range(offset, texture::texel_bytes(src.format, region.extent), "copy to");
        let gl = device.gl();
        let at = u32::try_from(offset).expect("offsets fit u32");
        // SAFETY: live objects, the ranges checked; the pack buffer is
        // bound for the read alone.
        unsafe {
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(dst.raw));
            texture::read_pixels(gl, src, region, glow::PixelPackData::BufferOffset(at));
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
        }
    }


    /// Fills mips 1.. of `texture` from mip 0, filtered.
    ///
    /// # Panics
    ///
    /// For a stale texture.
    pub fn generate_mips(&mut self, texture: Texture) {
        self.0.device.check(texture.id, "texture");
        let gl = self.0.device.gl();
        let target = crate::handle::target(texture.dimension);
        // SAFETY: a live texture.
        unsafe {
            gl.bind_texture(target, Some(texture.raw));
            gl.generate_mipmap(target);
            gl.bind_texture(target, None);
        }
    }
}
