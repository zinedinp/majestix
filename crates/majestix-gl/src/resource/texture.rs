//! Textures and samplers: made, filled and read back.

use glow::HasContext;
use majestix_core::desc::{
    BlockFormat, Dimension, Extent, Format, PixelFormat, Priority, Region, SamplerDesc,
    TextureDesc, TextureUsage,
};
use majestix_core::image::Layout;
use numerobis::gl::Capability;

use crate::convert::{self, int32};
use crate::handle::{self, Buffer, Kind, Sampler, TexelView, Texture};
use crate::{Device, Error, Result};

impl Device {
    /// A texture, undefined until written.
    ///
    /// # Errors
    ///
    /// [`Error::Create`] when the driver gives no name.
    ///
    /// # Panics
    ///
    /// With a zero side, level or layer count, or a cube without six
    /// layers.
    pub fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        self.make_texture(desc, None)
    }

    /// Whether textures of the block-compressed `format` can be made for
    /// `usage`: the context samples it (by version and extensions), has
    /// immutable storage (`glTexStorage`), and `usage` asks for no more
    /// than sampling and copies into it (GL reads compressed textures
    /// back through no framebuffer).
    #[must_use]
    pub fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        (TextureUsage::SAMPLED | TextureUsage::COPY_DST).contains(usage)
            && self.has(Capability::TextureStorage)
            && self.compression().takes(format)
            && crate::convert::compressed(format).is_some()
    }

    /// A texture for images of `layout`, of a texel or a block-compressed
    /// format; `Ok(None)` where the context doesn't take the format for
    /// `usage` ([`supports`](Self::supports),
    /// [`supports_block`](Self::supports_block)). The priority is a hint
    /// GL has no use for.
    ///
    /// # Errors
    ///
    /// As [`create_texture`](Self::create_texture).
    pub fn create_texture_for(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> Result<Option<Texture>> {
        let (format, block) = match layout.format() {
            PixelFormat::Texel(f) if self.supports(f, usage) => (f, None),
            PixelFormat::Block(b) if self.supports_block(b, usage) => (b.decoded(), Some(b)),
            _ => return Ok(None),
        };
        let desc = TextureDesc {
            format,
            extent: layout.extent(),
            mips: layout.mips(),
            layers: layout.layers(),
            dimension: layout.dimension(),
            usage,
            priority,
        };
        self.make_texture(&desc, block).map(Some)
    }

    /// A texture of `desc`, holding `block` where given (which then needs
    /// immutable storage: `supports_block` checked it).
    fn make_texture(&self, desc: &TextureDesc, block: Option<BlockFormat>) -> Result<Texture> {
        let e = desc.extent;
        assert!(
            e.width > 0 && e.height > 0 && e.depth > 0 && desc.mips > 0 && desc.layers > 0,
            "a texture with a zero side, level or layer count"
        );
        assert!(
            desc.dimension != Dimension::Cube || desc.layers == 6,
            "a cube texture needs six layers"
        );
        let target = handle::target(desc.dimension);
        let t = convert::texel(desc.format);
        let internal = block.and_then(convert::compressed).unwrap_or(t.internal);
        // SAFETY: a fresh name, its storage defined level by level.
        let raw = unsafe {
            let raw = self.gl().create_texture().map_err(Error::Create)?;
            self.gl().bind_texture(target, Some(raw));
            let (w, h) = (int32(e.width), int32(e.height));
            let levels = int32(desc.mips);
            let storage = self.has(Capability::TextureStorage);
            match desc.dimension {
                Dimension::D2 | Dimension::Cube if storage => {
                    self.gl().tex_storage_2d(target, levels, internal, w, h);
                }
                Dimension::D2Array | Dimension::D3 if storage => {
                    let depth = if desc.dimension == Dimension::D3 {
                        e.depth
                    } else {
                        desc.layers
                    };
                    self.gl()
                        .tex_storage_3d(target, levels, internal, w, h, int32(depth));
                }
                _ => self.define_levels(desc, &t),
            }
            self.gl()
                .tex_parameter_i32(target, glow::TEXTURE_MAX_LEVEL, levels - 1);
            self.gl().bind_texture(target, None);
            raw
        };
        Ok(Texture {
            raw,
            id: self.insert(Kind::Texture, raw.0),
            format: desc.format,
            block,
            extent: e,
            mips: desc.mips,
            layers: desc.layers,
            dimension: desc.dimension,
            usage: desc.usage,
        })
    }

    /// Mutable storage, level by level, where `glTexStorage` is missing.
    unsafe fn define_levels(&self, desc: &TextureDesc, t: &convert::TexelFormat) {
        let internal = t.internal.cast_signed();
        for level in 0..desc.mips {
            let m = desc.extent.mip(level);
            let (w, h, lv) = (int32(m.width), int32(m.height), int32(level));
            // SAFETY: the texture is bound to its target by the caller.
            unsafe {
                match desc.dimension {
                    Dimension::D2 => self.gl().tex_image_2d(
                        glow::TEXTURE_2D,
                        lv,
                        internal,
                        w,
                        h,
                        0,
                        t.format,
                        t.ty,
                        glow::PixelUnpackData::Slice(None),
                    ),
                    Dimension::Cube => {
                        for face in 0..6 {
                            self.gl().tex_image_2d(
                                glow::TEXTURE_CUBE_MAP_POSITIVE_X + face,
                                lv,
                                internal,
                                w,
                                h,
                                0,
                                t.format,
                                t.ty,
                                glow::PixelUnpackData::Slice(None),
                            );
                        }
                    }
                    Dimension::D2Array | Dimension::D3 => {
                        let depth = if desc.dimension == Dimension::D3 {
                            int32(m.depth)
                        } else {
                            int32(desc.layers)
                        };
                        self.gl().tex_image_3d(
                            handle::target(desc.dimension),
                            lv,
                            internal,
                            w,
                            h,
                            depth,
                            0,
                            t.format,
                            t.ty,
                            glow::PixelUnpackData::Slice(None),
                        );
                    }
                }
            }
        }
    }

    /// `buffer`'s bytes read as texels of `format` (`samplerBuffer`), for
    /// vertex pulling below storage buffers.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without [`Capability::TextureBuffer`],
    /// [`Error::Create`] when the driver gives no name.
    ///
    /// # Panics
    ///
    /// When the buffer is stale or not made for [`BufferUsage::TEXEL`](majestix_core::desc::BufferUsage::TEXEL).
    pub fn create_texel_view(&self, buffer: Buffer, format: Format) -> Result<TexelView> {
        if !self.has(Capability::TextureBuffer) {
            return Err(Error::Unsupported("texture buffers".into()));
        }
        self.check(buffer.id, "buffer");
        buffer.require(majestix_core::desc::BufferUsage::TEXEL, "view as texels");
        // SAFETY: a fresh name over a live buffer.
        let raw = unsafe {
            let raw = self.gl().create_texture().map_err(Error::Create)?;
            self.gl().bind_texture(glow::TEXTURE_BUFFER, Some(raw));
            self.gl().tex_buffer(
                glow::TEXTURE_BUFFER,
                convert::texel(format).internal,
                Some(buffer.raw),
            );
            self.gl().bind_texture(glow::TEXTURE_BUFFER, None);
            raw
        };
        Ok(TexelView {
            raw,
            id: self.insert(Kind::Texture, raw.0),
            format,
            buffer,
        })
    }

    /// Writes `bytes`, tightly packed texels of the texture's format, into
    /// `region` now.
    ///
    /// # Panics
    ///
    /// When the region lies outside the texture, `bytes` is not its size,
    /// or the handle is stale.
    pub fn write_texture(&self, texture: Texture, region: Region, bytes: &[u8]) {
        self.check(texture.id, "texture");
        check_region(texture, region);
        let expected = region_bytes(texture, region.extent);
        assert_eq!(bytes.len() as u64, expected, "texel bytes for {region:?}");
        // SAFETY: a live texture, the region checked against it.
        unsafe {
            sub_image(
                self.gl(),
                texture,
                region,
                glow::PixelUnpackData::Slice(Some(bytes)),
            );
        };
    }

    /// Reads `region` (one layer of a colour texture) into `out`, tightly
    /// packed, waiting for the GPU.
    ///
    /// # Panics
    ///
    /// For depth formats, a region outside the texture, `out` not its
    /// size, or a stale handle.
    pub fn read_texture(&self, texture: Texture, region: Region, out: &mut [u8]) {
        self.check(texture.id, "texture");
        check_region(texture, region);
        assert!(
            !texture.format.is_depth(),
            "depth textures aren't read back"
        );
        let extent = region.extent;
        assert!(extent.depth == 1, "one layer at a time");
        let expected = texel_bytes(texture.format, extent);
        assert_eq!(out.len() as u64, expected, "texel bytes for {region:?}");
        // SAFETY: a live texture, the region checked against it.
        unsafe {
            read_pixels(self, texture, region, glow::PixelPackData::Slice(Some(out)));
        };
    }

    /// A sampler.
    ///
    /// # Errors
    ///
    /// [`Error::Create`] when the driver gives no name.
    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        // SAFETY: a fresh sampler name, set up with valid enums.
        let raw = unsafe {
            let s = self.gl().create_sampler().map_err(Error::Create)?;
            let int_param =
                |name: u32, v: u32| self.gl().sampler_parameter_i32(s, name, v.cast_signed());
            int_param(glow::TEXTURE_MAG_FILTER, convert::filter(desc.mag));
            int_param(
                glow::TEXTURE_MIN_FILTER,
                convert::min_filter(desc.min, desc.mipmap),
            );
            int_param(glow::TEXTURE_WRAP_S, convert::address(desc.address[0]));
            int_param(glow::TEXTURE_WRAP_T, convert::address(desc.address[1]));
            int_param(glow::TEXTURE_WRAP_R, convert::address(desc.address[2]));
            self.gl()
                .sampler_parameter_f32(s, glow::TEXTURE_MIN_LOD, desc.min_lod);
            self.gl()
                .sampler_parameter_f32(s, glow::TEXTURE_MAX_LOD, desc.max_lod);
            if let Some(max) = desc.anisotropy
                && self.has(Capability::Anisotropy)
            {
                self.gl()
                    .sampler_parameter_f32(s, glow::TEXTURE_MAX_ANISOTROPY, max);
            }
            if let Some(compare) = desc.compare {
                int_param(glow::TEXTURE_COMPARE_MODE, glow::COMPARE_REF_TO_TEXTURE);
                int_param(glow::TEXTURE_COMPARE_FUNC, convert::compare(compare));
            }
            s
        };
        Ok(Sampler {
            raw,
            id: self.insert(Kind::Sampler, raw.0),
        })
    }
}

/// Reads `region` (one layer, colour) of `texture` through the device's
/// read framebuffer into `data`: a slice, or an offset into the bound pixel pack
/// buffer.
///
/// # Safety
///
/// `texture` is live and the region lies in it; with an offset, a pack
/// buffer is bound with room for it.
pub(crate) unsafe fn read_pixels(
    device: &Device,
    texture: Texture,
    region: Region,
    data: glow::PixelPackData<'_>,
) {
    assert!(
        texture.block.is_none(),
        "reading back a {:?} texture: GL reads compressed textures through no framebuffer",
        texture.block
    );
    let t = convert::texel(texture.format);
    let layer = if texture.dimension == Dimension::D3 {
        region.z
    } else {
        region.layer
    };
    let gl = device.gl();
    let [fbo, _] = device.scratch_framebuffers();
    // SAFETY: the caller's promise; the texture is taken off after.
    unsafe {
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(fbo));
        match texture.dimension {
            Dimension::D2 => gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture.raw),
                int32(region.mip),
            ),
            Dimension::Cube => gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_CUBE_MAP_POSITIVE_X + region.layer,
                Some(texture.raw),
                int32(region.mip),
            ),
            Dimension::D2Array | Dimension::D3 => gl.framebuffer_texture_layer(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                Some(texture.raw),
                int32(region.mip),
                int32(layer),
            ),
        }
        gl.read_buffer(glow::COLOR_ATTACHMENT0);
        gl.read_pixels(
            int32(region.x),
            int32(region.y),
            int32(region.extent.width),
            int32(region.extent.height),
            t.format,
            t.ty,
            data,
        );
        crate::device::detach(gl, glow::READ_FRAMEBUFFER, glow::COLOR_ATTACHMENT0);
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None);
    }
}

/// The bytes of a box of `extent` texels of `texture`, tightly packed:
/// whole blocks of a compressed one.
pub(crate) fn region_bytes(texture: Texture, extent: Extent) -> u64 {
    match texture.block {
        Some(b) => {
            let block = b.block();
            let (x, y) = block.count(extent.width, extent.height);
            u64::from(x) * u64::from(y) * u64::from(block.bytes) * u64::from(extent.depth)
        }
        None => texel_bytes(texture.format, extent),
    }
}

/// The bytes of `extent` texels of `format`, tightly packed.
pub(crate) fn texel_bytes(format: majestix_core::desc::Format, extent: Extent) -> u64 {
    u64::from(format.bytes())
        * u64::from(extent.width)
        * u64::from(extent.height)
        * u64::from(extent.depth)
}

/// `glTexSubImage` of `region` from `data` (client memory, or an offset
/// into the bound pixel unpack buffer).
///
/// # Safety
///
/// `texture` is live and `region` checked against it; `data` holds the
/// region's texels.
pub(crate) unsafe fn sub_image(
    gl: &glow::Context,
    texture: Texture,
    region: Region,
    data: glow::PixelUnpackData<'_>,
) {
    if let Some(internal) = texture.block.and_then(convert::compressed) {
        // SAFETY: as the caller vouches.
        unsafe { compressed_sub_image(gl, texture, region, internal, &data) };
        return;
    }
    let t = convert::texel(texture.format);
    let target = handle::target(texture.dimension);
    let extent = region.extent;
    let (x, y) = (int32(region.x), int32(region.y));
    let (width, height) = (int32(extent.width), int32(extent.height));
    let level = int32(region.mip);
    // SAFETY: as the caller vouches.
    unsafe {
        gl.bind_texture(target, Some(texture.raw));
        match texture.dimension {
            Dimension::D2 => {
                gl.tex_sub_image_2d(target, level, x, y, width, height, t.format, t.ty, data);
            }
            Dimension::Cube => gl.tex_sub_image_2d(
                glow::TEXTURE_CUBE_MAP_POSITIVE_X + region.layer,
                level,
                x,
                y,
                width,
                height,
                t.format,
                t.ty,
                data,
            ),
            Dimension::D2Array | Dimension::D3 => {
                let (z, depth) = if texture.dimension == Dimension::D3 {
                    (int32(region.z), int32(extent.depth))
                } else {
                    (int32(region.layer), 1)
                };
                gl.tex_sub_image_3d(
                    target, level, x, y, z, width, height, depth, t.format, t.ty, data,
                );
            }
        }
        gl.bind_texture(target, None);
    }
}

/// `glCompressedTexSubImage` of `region` (on whole blocks: checked) of a
/// compressed texture, its blocks tight in `data`.
///
/// # Safety
///
/// As [`sub_image`].
unsafe fn compressed_sub_image(
    gl: &glow::Context,
    texture: Texture,
    region: Region,
    internal: u32,
    data: &glow::PixelUnpackData<'_>,
) {
    let bytes = u32::try_from(region_bytes(texture, region.extent)).expect("a region under 4 GiB");
    let pixels = match data {
        &glow::PixelUnpackData::BufferOffset(at) => {
            glow::CompressedPixelUnpackData::BufferRange(at..at + bytes)
        }
        &glow::PixelUnpackData::Slice(Some(slice)) => glow::CompressedPixelUnpackData::Slice(slice),
        glow::PixelUnpackData::Slice(None) => return,
    };
    let target = handle::target(texture.dimension);
    let extent = region.extent;
    let (x, y) = (int32(region.x), int32(region.y));
    let (width, height) = (int32(extent.width), int32(extent.height));
    let level = int32(region.mip);
    // SAFETY: as the caller vouches.
    unsafe {
        gl.bind_texture(target, Some(texture.raw));
        match texture.dimension {
            Dimension::D2 => {
                gl.compressed_tex_sub_image_2d(
                    target, level, x, y, width, height, internal, pixels,
                );
            }
            Dimension::Cube => gl.compressed_tex_sub_image_2d(
                glow::TEXTURE_CUBE_MAP_POSITIVE_X + region.layer,
                level,
                x,
                y,
                width,
                height,
                internal,
                pixels,
            ),
            Dimension::D2Array | Dimension::D3 => {
                let (z, depth) = if texture.dimension == Dimension::D3 {
                    (int32(region.z), int32(extent.depth))
                } else {
                    (int32(region.layer), 1)
                };
                gl.compressed_tex_sub_image_3d(
                    target, level, x, y, z, width, height, depth, internal, pixels,
                );
            }
        }
        gl.bind_texture(target, None);
    }
}

/// Panics unless `region` lies in `texture`.
pub(crate) fn check_region(texture: Texture, region: Region) {
    assert!(
        region.mip < texture.mips,
        "mip {} of {}",
        region.mip,
        texture.mips
    );
    assert!(
        region.layer < texture.layers,
        "layer {} of {}",
        region.layer,
        texture.layers
    );
    let m = texture.extent.mip(region.mip);
    let e = region.extent;
    let fits = |at: u32, len: u32, side: u32| at.checked_add(len).is_some_and(|end| end <= side);
    assert!(
        fits(region.x, e.width, m.width)
            && fits(region.y, e.height, m.height)
            && fits(region.z, e.depth, m.depth),
        "{region:?} outside mip {} of {m:?}",
        region.mip
    );
    if let Some(block) = texture.block {
        let b = block.block();
        let on = |at: u32, len: u32, side: u32, step: u32| {
            at.is_multiple_of(step) && (len.is_multiple_of(step) || at + len == side)
        };
        assert!(
            on(region.x, e.width, m.width, b.width) && on(region.y, e.height, m.height, b.height),
            "{region:?} of a {block:?} texture not on whole blocks"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majestix_core::desc::TextureUsage;

    fn tex(extent: Extent, mips: u32) -> Texture {
        Texture {
            raw: glow::NativeTexture(std::num::NonZeroU32::MIN),
            id: majestix_core::Id::from_parts(0, 0, 1),
            format: Format::Rgba8Unorm,
            block: None,
            extent,
            mips,
            layers: 1,
            dimension: Dimension::D2,
            usage: TextureUsage::SAMPLED,
        }
    }

    #[test]
    fn regions_inside_pass() {
        let t = tex(Extent::new(16, 8), 2);
        check_region(t, Region::whole(Extent::new(16, 8)));
        check_region(
            t,
            Region {
                mip: 1,
                ..Region::whole(Extent::new(8, 4))
            },
        );
    }

    #[test]
    #[should_panic(expected = "outside mip")]
    fn regions_past_the_mip_panic() {
        let t = tex(Extent::new(16, 8), 2);
        check_region(
            t,
            Region {
                mip: 1,
                ..Region::whole(Extent::new(16, 8))
            },
        );
    }
}
