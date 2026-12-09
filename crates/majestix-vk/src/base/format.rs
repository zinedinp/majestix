//! What the copies need to know about a format: its aspects, and the bytes
//! and texels of one block of an aspect in a buffer.

use ash::vk;
use majestix_core::desc::{BlockFormat, Format};
use numerobis::vulkan::format as nf;

pub use nf::Block;

/// Every aspect of `format`: colour, or its depth and stencil.
#[must_use]
pub fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    vk::ImageAspectFlags::from_raw(nf::aspect_mask(format.as_raw().cast_unsigned()))
}

/// One block of `aspect` (a single aspect) of `format` as a buffer holds
/// it, by numerobis's table. `None` for formats the table doesn't know
/// (multi-planar, `_422`, the extensions' packed ones), whose copies go
/// through the raw command buffer.
#[must_use]
pub fn block(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<Block> {
    nf::block(format.as_raw().cast_unsigned(), aspect.as_raw())
}

/// The end (one past the last byte) a buffer-image copy touches in the
/// buffer; `None` for an unknown format or on overflow.
#[must_use]
pub fn copy_end(format: vk::Format, region: &vk::BufferImageCopy) -> Option<u64> {
    let Block {
        bytes,
        width: bw,
        height: bh,
    } = block(format, region.image_subresource.aspect_mask)?;
    let bytes = u64::from(bytes);
    let e = region.image_extent;
    if e.width == 0 || e.height == 0 || e.depth == 0 || region.image_subresource.layer_count == 0 {
        return None;
    }
    let row_len = if region.buffer_row_length == 0 {
        e.width
    } else {
        region.buffer_row_length
    };
    let height = if region.buffer_image_height == 0 {
        e.height
    } else {
        region.buffer_image_height
    };
    if row_len < e.width || height < e.height {
        return None;
    }
    let row_pitch = u64::from(row_len.div_ceil(bw)) * bytes;
    let slice_pitch = u64::from(height.div_ceil(bh)) * row_pitch;
    let slices = u64::from(e.depth) * u64::from(region.image_subresource.layer_count);
    let last_row = u64::from(e.height.div_ceil(bh)) - 1;
    let tail = u64::from(e.width.div_ceil(bw)) * bytes;
    region
        .buffer_offset
        .checked_add((slices - 1).checked_mul(slice_pitch)?)?
        .checked_add(last_row.checked_mul(row_pitch)?)?
        .checked_add(tail)
}

/// The `VkFormat` of a neutral [`Format`].
#[must_use]
pub const fn from_desc(format: Format) -> vk::Format {
    match format {
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8Snorm => vk::Format::R8_SNORM,
        Format::R8Uint => vk::Format::R8_UINT,
        Format::R8Sint => vk::Format::R8_SINT,
        Format::Rg8Unorm => vk::Format::R8G8_UNORM,
        Format::Rg8Snorm => vk::Format::R8G8_SNORM,
        Format::Rg8Uint => vk::Format::R8G8_UINT,
        Format::Rg8Sint => vk::Format::R8G8_SINT,
        Format::Rgb8Unorm => vk::Format::R8G8B8_UNORM,
        Format::Rgb8Snorm => vk::Format::R8G8B8_SNORM,
        Format::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::Rgba8Snorm => vk::Format::R8G8B8A8_SNORM,
        Format::Rgba8Uint => vk::Format::R8G8B8A8_UINT,
        Format::Rgba8Sint => vk::Format::R8G8B8A8_SINT,
        Format::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        Format::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        Format::A8b8g8r8Unorm => vk::Format::A8B8G8R8_UNORM_PACK32,
        Format::A8b8g8r8Srgb => vk::Format::A8B8G8R8_SRGB_PACK32,
        Format::R5g6b5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        Format::A1r5g5b5Unorm => vk::Format::A1R5G5B5_UNORM_PACK16,
        Format::R4g4b4a4Unorm => vk::Format::R4G4B4A4_UNORM_PACK16,
        Format::A2r10g10b10Unorm => vk::Format::A2R10G10B10_UNORM_PACK32,
        Format::A2b10g10r10Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        Format::A2b10g10r10Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        Format::B10g11r11Ufloat => vk::Format::B10G11R11_UFLOAT_PACK32,
        Format::E5b9g9r9Ufloat => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        Format::R16Unorm => vk::Format::R16_UNORM,
        Format::R16Snorm => vk::Format::R16_SNORM,
        Format::R16Uint => vk::Format::R16_UINT,
        Format::R16Sint => vk::Format::R16_SINT,
        Format::R16Sfloat => vk::Format::R16_SFLOAT,
        Format::Rg16Unorm => vk::Format::R16G16_UNORM,
        Format::Rg16Snorm => vk::Format::R16G16_SNORM,
        Format::Rg16Uint => vk::Format::R16G16_UINT,
        Format::Rg16Sint => vk::Format::R16G16_SINT,
        Format::Rg16Sfloat => vk::Format::R16G16_SFLOAT,
        Format::Rgb16Unorm => vk::Format::R16G16B16_UNORM,
        Format::Rgb16Snorm => vk::Format::R16G16B16_SNORM,
        Format::Rgb16Sfloat => vk::Format::R16G16B16_SFLOAT,
        Format::Rgba16Unorm => vk::Format::R16G16B16A16_UNORM,
        Format::Rgba16Snorm => vk::Format::R16G16B16A16_SNORM,
        Format::Rgba16Uint => vk::Format::R16G16B16A16_UINT,
        Format::Rgba16Sint => vk::Format::R16G16B16A16_SINT,
        Format::Rgba16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R32Sint => vk::Format::R32_SINT,
        Format::R32Sfloat => vk::Format::R32_SFLOAT,
        Format::Rg32Uint => vk::Format::R32G32_UINT,
        Format::Rg32Sint => vk::Format::R32G32_SINT,
        Format::Rg32Sfloat => vk::Format::R32G32_SFLOAT,
        Format::Rgb32Uint => vk::Format::R32G32B32_UINT,
        Format::Rgb32Sint => vk::Format::R32G32B32_SINT,
        Format::Rgb32Sfloat => vk::Format::R32G32B32_SFLOAT,
        Format::Rgba32Uint => vk::Format::R32G32B32A32_UINT,
        Format::Rgba32Sint => vk::Format::R32G32B32A32_SINT,
        Format::Rgba32Sfloat => vk::Format::R32G32B32A32_SFLOAT,
        Format::D16Unorm => vk::Format::D16_UNORM,
        Format::D32Sfloat => vk::Format::D32_SFLOAT,
        Format::X8D24Unorm => vk::Format::X8_D24_UNORM_PACK32,
        Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::D32SfloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

/// The neutral [`Format`] of a `VkFormat`, if it is one of them.
#[must_use]
pub fn to_desc(format: vk::Format) -> Option<Format> {
    Format::ALL.into_iter().find(|&f| from_desc(f) == format)
}

/// The `VkFormat` of a block-compressed format: its code is one.
#[must_use]
pub const fn from_block(format: BlockFormat) -> vk::Format {
    vk::Format::from_raw(format.vk_code().cast_signed())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(width: u32, height: u32, row_length: u32, layers: u32) -> vk::BufferImageCopy {
        vk::BufferImageCopy {
            buffer_offset: 16,
            buffer_row_length: row_length,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        }
    }

    /// Whatever numerobis may pick for a swapchain or a depth buffer has a
    /// neutral name, or generic renderers fail on the devices it picks it on.
    #[test]
    fn what_numerobis_picks_has_a_name() {
        use numerobis::vulkan::format as f;
        let raw = |v: u32| vk::Format::from_raw(v.cast_signed());
        for &v in f::Depth::default().candidates() {
            assert!(to_desc(raw(v)).is_some(), "{:?}", raw(v));
        }
        for v in [
            f::B8G8R8A8_UNORM,
            f::R8G8B8A8_UNORM,
            f::A8B8G8R8_UNORM_PACK32,
            f::B8G8R8A8_SRGB,
            f::R8G8B8A8_SRGB,
            f::A8B8G8R8_SRGB_PACK32,
        ] {
            assert!(to_desc(raw(v)).is_some(), "{:?}", raw(v));
        }
    }

    #[test]
    fn tight_and_pitched() {
        let f = vk::Format::R8G8B8A8_UNORM;
        assert_eq!(copy_end(f, &region(16, 4, 0, 1)), Some(16 + 16 * 4 * 4));
        // Rows 32 texels apart: three full rows and the last one's 16 texels.
        assert_eq!(copy_end(f, &region(16, 4, 32, 1)), Some(16 + 3 * 128 + 64));
        assert_eq!(copy_end(f, &region(16, 4, 0, 2)), Some(16 + 2 * 256));
        assert_eq!(
            copy_end(f, &region(16, 4, 8, 1)),
            None,
            "row shorter than the extent"
        );
    }

    #[test]
    fn compressed_blocks() {
        let f = vk::Format::BC1_RGBA_UNORM_BLOCK;
        // 10x6 texels: 3x2 blocks of 8 bytes.
        assert_eq!(copy_end(f, &region(10, 6, 0, 1)), Some(16 + 6 * 8));
        // ASTC 8x5: 10x6 texels are 2x2 blocks of 16 bytes.
        let f = vk::Format::ASTC_8X5_SRGB_BLOCK;
        assert_eq!(copy_end(f, &region(10, 6, 0, 1)), Some(16 + 4 * 16));
        let multi_planar = vk::Format::G8_B8_R8_3PLANE_420_UNORM;
        assert_eq!(copy_end(multi_planar, &region(16, 4, 0, 1)), None);
    }

    #[test]
    fn depth_stencil_by_aspect() {
        let f = vk::Format::D24_UNORM_S8_UINT;
        let bytes = |aspect| block(f, aspect).map(|b| (b.bytes, b.width, b.height));
        assert_eq!(bytes(vk::ImageAspectFlags::DEPTH), Some((4, 1, 1)));
        assert_eq!(bytes(vk::ImageAspectFlags::STENCIL), Some((1, 1, 1)));
        assert_eq!(block(f, vk::ImageAspectFlags::COLOR), None);
        assert_eq!(
            block(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::STENCIL),
            None
        );
        assert_eq!(
            aspect(f),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
    }

    #[test]
    fn neutral_formats_are_their_vk_formats() {
        use majestix_core::desc::Format as F;
        for f in F::ALL {
            assert_eq!(to_desc(from_desc(f)), Some(f), "{f:?}");
        }
        assert_eq!(to_desc(vk::Format::UNDEFINED), None);
        // Every neutral format's texel size agrees with numerobis's table.
        for f in F::ALL {
            let aspect = aspect(from_desc(f));
            if aspect == vk::ImageAspectFlags::COLOR {
                assert_eq!(
                    block(from_desc(f), aspect).map(|b| b.bytes),
                    Some(f.bytes()),
                    "{f:?}"
                );
            }
        }
    }

    #[test]
    fn codes_are_the_vk_formats() {
        use majestix_core::desc::{Family, Format as F};
        for f in F::ALL {
            assert_eq!(f.vk_code().cast_signed(), from_desc(f).as_raw(), "{f:?}");
        }
        for &b in BlockFormat::ALL {
            let vk = from_block(b);
            let name = format!("{vk:?}");
            assert!(name.ends_with("_BLOCK"), "{b:?} is {name}");
            let prefix = match b.family() {
                Family::Bc => "BC",
                Family::Etc2 => {
                    if name.starts_with("EAC") {
                        "EAC"
                    } else {
                        "ETC2"
                    }
                }
                Family::AstcLdr => "ASTC",
                _ => unreachable!(),
            };
            assert!(name.starts_with(prefix), "{b:?} is {name}");
            assert_eq!(b.is_srgb(), name.contains("SRGB"), "{b:?} is {name}");
            let block = block(vk, vk::ImageAspectFlags::COLOR).expect("in the table");
            let ours = b.block();
            assert_eq!(
                (block.bytes, block.width, block.height),
                (ours.bytes, ours.width, ours.height),
                "{b:?}"
            );
            assert_eq!(aspect(vk), vk::ImageAspectFlags::COLOR);
        }
    }
}
