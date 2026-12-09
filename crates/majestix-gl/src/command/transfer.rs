//! Copies and fills, run in order with the frame's other commands.

use glow::HasContext;
use majestix_core::desc::{
    BufferCopy, BufferUsage, Class, ClearValue, Dimension, Filter, Format, Region, TextureUsage,
};
use numerobis::elem::{Pod, as_bytes};

use super::Recording;
use crate::convert::{self, int, int32};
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
        assert!(
            offset.is_multiple_of(4) && size.is_multiple_of(4),
            "fills go in whole u32s"
        );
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
    pub fn copy_buffer_to_texture(
        &mut self,
        src: Buffer,
        offset: u64,
        dst: Texture,
        region: Region,
    ) {
        let device = self.0.device;
        device.check(src.id, "buffer");
        device.check(dst.id, "texture");
        src.require(BufferUsage::COPY_SRC, "copy from");
        assert!(
            dst.usage.contains(TextureUsage::COPY_DST),
            "copy to a texture without COPY_DST"
        );
        texture::check_region(dst, region);
        src.check_range(
            offset,
            texture::region_bytes(dst, region.extent),
            "copy from",
        );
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
    pub fn copy_texture_to_buffer(
        &mut self,
        src: Texture,
        region: Region,
        dst: Buffer,
        offset: u64,
    ) {
        let device = self.0.device;
        device.check(src.id, "texture");
        device.check(dst.id, "buffer");
        assert!(
            src.usage.contains(TextureUsage::COPY_SRC),
            "copy from a texture without COPY_SRC"
        );
        dst.require(BufferUsage::COPY_DST, "copy to");
        assert!(!src.format.is_depth(), "depth textures aren't read back");
        assert!(region.extent.depth == 1, "one layer at a time");
        texture::check_region(src, region);
        dst.check_range(
            offset,
            texture::texel_bytes(src.format, region.extent),
            "copy to",
        );
        let gl = device.gl();
        let at = u32::try_from(offset).expect("offsets fit u32");
        // SAFETY: live objects, the ranges checked; the pack buffer is
        // bound for the read alone.
        unsafe {
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(dst.raw));
            texture::read_pixels(device, src, region, glow::PixelPackData::BufferOffset(at));
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
        }
    }

    /// `src_region` of `src` into `dst_region` of `dst` at the same size,
    /// texel for texel.
    ///
    /// # Panics
    ///
    /// As [`blit_texture`](Self::blit_texture), and for regions of
    /// different extents.
    pub fn copy_texture(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
    ) {
        assert_eq!(
            src_region.extent, dst_region.extent,
            "a copy keeps its extent"
        );
        self.blit(src, src_region, dst, dst_region, glow::NEAREST);
    }

    /// `src_region` of `src` scaled into `dst_region` of `dst`
    /// (`glBlitFramebuffer`).
    ///
    /// # Panics
    ///
    /// When a texture is stale or lacks its copy usage, a region lies
    /// outside its texture, one is depth and the other isn't, or depth is
    /// filtered linearly.
    pub fn blit_texture(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
        filter: Filter,
    ) {
        self.blit(src, src_region, dst, dst_region, convert::filter(filter));
    }

    fn blit(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
        filter: u32,
    ) {
        let device = self.0.device;
        device.check(src.id, "texture");
        device.check(dst.id, "texture");
        assert!(
            src.block.is_none() && dst.block.is_none(),
            "a copy or blit of a compressed texture: GL takes them through no framebuffer"
        );
        assert!(
            src.usage.contains(TextureUsage::COPY_SRC),
            "copy from a texture without COPY_SRC"
        );
        assert!(
            dst.usage.contains(TextureUsage::COPY_DST),
            "copy to a texture without COPY_DST"
        );
        texture::check_region(src, src_region);
        texture::check_region(dst, dst_region);
        let depth = src.format.is_depth();
        assert_eq!(
            depth,
            dst.format.is_depth(),
            "a copy between depth and colour"
        );
        assert!(!depth || filter == glow::NEAREST, "depth filtered linearly");
        let (mask, point) = match src.format.class() {
            Class::DepthStencil => (
                glow::DEPTH_BUFFER_BIT | glow::STENCIL_BUFFER_BIT,
                glow::DEPTH_STENCIL_ATTACHMENT,
            ),
            Class::Depth => (glow::DEPTH_BUFFER_BIT, glow::DEPTH_ATTACHMENT),
            Class::Float | Class::Uint | Class::Sint => {
                (glow::COLOR_BUFFER_BIT, glow::COLOR_ATTACHMENT0)
            }
        };
        let gl = device.gl();
        let desktop = device.plan().offer.info.version.api == numerobis::gl::Api::Gl;
        let corners = |r: Region| {
            let (x, y) = (int32(r.x), int32(r.y));
            (x, y, x + int32(r.extent.width), y + int32(r.extent.height))
        };
        let (sx0, sy0, sx1, sy1) = corners(src_region);
        let (dx0, dy0, dx1, dy1) = corners(dst_region);
        let [read, draw] = device.scratch_framebuffers();
        // SAFETY: the device's framebuffers over live textures, taken off
        // after; a raw copy (no scissor, no sRGB encoding).
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(read));
            attach(gl, glow::READ_FRAMEBUFFER, point, src, src_region);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(draw));
            attach(gl, glow::DRAW_FRAMEBUFFER, point, dst, dst_region);
            if mask == glow::COLOR_BUFFER_BIT {
                gl.read_buffer(glow::COLOR_ATTACHMENT0);
                gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            }
            gl.disable(glow::SCISSOR_TEST);
            if desktop {
                gl.disable(glow::FRAMEBUFFER_SRGB);
            }
            gl.blit_framebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
            if desktop {
                gl.enable(glow::FRAMEBUFFER_SRGB);
            }
            crate::device::detach(gl, glow::READ_FRAMEBUFFER, point);
            crate::device::detach(gl, glow::DRAW_FRAMEBUFFER, point);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
        }
    }

    /// Every mip and layer (or slice) of `texture` set to `value`, through
    /// a framebuffer of its own.
    ///
    /// # Panics
    ///
    /// For a stale texture, one without `COPY_DST`, or a colour for depth
    /// and the other way round.
    pub fn clear_texture(&mut self, texture: Texture, value: ClearValue) {
        let device = self.0.device;
        device.check(texture.id, "texture");
        assert!(
            texture.block.is_none(),
            "clearing a {:?} texture: compressed textures take copies only",
            texture.block
        );
        assert!(
            texture.usage.contains(TextureUsage::COPY_DST),
            "a clear of a texture without COPY_DST"
        );
        let class = texture.format.class();
        assert_eq!(
            matches!(value, ClearValue::Depth(_)),
            texture.format.is_depth(),
            "a depth clear for depth alone"
        );
        let point = match class {
            Class::DepthStencil => glow::DEPTH_STENCIL_ATTACHMENT,
            Class::Depth => glow::DEPTH_ATTACHMENT,
            Class::Float | Class::Uint | Class::Sint => glow::COLOR_ATTACHMENT0,
        };
        let gl = device.gl();
        let [_, fbo] = device.scratch_framebuffers();
        // SAFETY: the device's draw framebuffer over a live texture, taken
        // off after; the write masks opened and no scissor, which passes
        // and pipelines set again.
        unsafe {
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(fbo));
            if point == glow::COLOR_ATTACHMENT0 {
                gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            }
            gl.disable(glow::SCISSOR_TEST);
            gl.color_mask(true, true, true, true);
            gl.depth_mask(true);
            for mip in 0..texture.mips {
                let layers = if texture.dimension == Dimension::D3 {
                    (texture.extent.depth >> mip).max(1)
                } else {
                    texture.layers
                };
                for layer in 0..layers {
                    let region = Region {
                        mip,
                        layer,
                        z: layer,
                        ..Region::whole(texture.extent)
                    };
                    attach(gl, glow::DRAW_FRAMEBUFFER, point, texture, region);
                    match value {
                        ClearValue::Color(c) => clear_color(gl, 0, c, texture.format),
                        ClearValue::Depth(d) if class == Class::DepthStencil => {
                            gl.clear_buffer_depth_stencil(glow::DEPTH_STENCIL, 0, d, 0);
                        }
                        ClearValue::Depth(d) => gl.clear_buffer_f32_slice(glow::DEPTH, 0, &[d]),
                    }
                }
            }
            crate::device::detach(gl, glow::DRAW_FRAMEBUFFER, point);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
        }
    }

    /// Fills mips 1.. of `texture` from mip 0, filtered.
    ///
    /// # Panics
    ///
    /// For a stale texture.
    pub fn generate_mips(&mut self, texture: Texture) {
        self.0.device.check(texture.id, "texture");
        assert!(
            texture.block.is_none(),
            "mips of a {:?} texture made on the GPU: make them before compressing",
            texture.block
        );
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

/// Clears colour attachment `index` of the bound draw framebuffer to `c`,
/// as `format`'s class takes it: integers saturating.
///
/// # Safety
///
/// A draw framebuffer with that attachment is bound.
pub(crate) unsafe fn clear_color(gl: &glow::Context, index: u32, c: [f32; 4], format: Format) {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "integer clear values, saturating"
    )]
    // SAFETY: the caller's promise.
    unsafe {
        match format.class() {
            Class::Uint => gl.clear_buffer_u32_slice(glow::COLOR, index, &c.map(|v| v as u32)),
            Class::Sint => gl.clear_buffer_i32_slice(glow::COLOR, index, &c.map(|v| v as i32)),
            Class::Float | Class::Depth | Class::DepthStencil => {
                gl.clear_buffer_f32_slice(glow::COLOR, index, &c);
            }
        }
    }
}

/// Attaches `region`'s mip and layer (or slice) of `texture` at `point` of
/// the framebuffer bound to `target`.
///
/// # Safety
///
/// A framebuffer is bound to `target`; `texture` is live.
unsafe fn attach(gl: &glow::Context, target: u32, point: u32, texture: Texture, region: Region) {
    let mip = int32(region.mip);
    // SAFETY: the caller's promise.
    unsafe {
        match texture.dimension {
            Dimension::D2 => {
                gl.framebuffer_texture_2d(target, point, glow::TEXTURE_2D, Some(texture.raw), mip);
            }
            Dimension::Cube => gl.framebuffer_texture_2d(
                target,
                point,
                glow::TEXTURE_CUBE_MAP_POSITIVE_X + region.layer,
                Some(texture.raw),
                mip,
            ),
            Dimension::D2Array => {
                gl.framebuffer_texture_layer(
                    target,
                    point,
                    Some(texture.raw),
                    mip,
                    int32(region.layer),
                );
            }
            Dimension::D3 => {
                gl.framebuffer_texture_layer(
                    target,
                    point,
                    Some(texture.raw),
                    mip,
                    int32(region.z),
                );
            }
        }
    }
}
