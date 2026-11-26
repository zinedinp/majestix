//! What the copies need to know about a format: its aspects, and the bytes
//! and texels of one block of an aspect in a buffer.

use ash::vk;
use numerobis::vulkan::format as nf;

/// Every aspect of `format`: colour, or its depth and stencil.
#[must_use]
pub fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    #[expect(clippy::cast_sign_loss, reason = "VkFormat values are positive")]
    vk::ImageAspectFlags::from_raw(nf::aspect_mask(format.as_raw() as u32))
}

/// One block of `aspect` of `format` as a buffer holds it: bytes, width
/// and height in texels. `None` for formats the table doesn't know (ETC2,
/// ASTC, multi-planar, packed 4-bit and others), whose copies go through
/// the raw command buffer.
#[must_use]
#[expect(clippy::too_many_lines, reason = "one table")]
pub fn block(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<(u64, u32, u32)> {
    use vk::Format as F;
    let depth = aspect == vk::ImageAspectFlags::DEPTH;
    let stencil = aspect == vk::ImageAspectFlags::STENCIL;
    // Depth and stencil: one aspect per copy, each tightly packed.
    let ds = match format {
        F::D16_UNORM => Some((2, 0)),
        F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => Some((4, 0)),
        F::S8_UINT => Some((0, 1)),
        F::D16_UNORM_S8_UINT => Some((2, 1)),
        F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => Some((4, 1)),
        _ => None,
    };
    if let Some((d, s)) = ds {
        return match () {
            () if depth && d > 0 => Some((d, 1, 1)),
            () if stencil && s > 0 => Some((s, 1, 1)),
            () => None,
        };
    }
    if aspect != vk::ImageAspectFlags::COLOR {
        return None;
    }
    let texel = |bytes| Some((bytes, 1, 1));
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::R8_SRGB => texel(1),
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R8G8_SRGB
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::R5G6B5_UNORM_PACK16
        | F::B5G6R5_UNORM_PACK16
        | F::R4G4B4A4_UNORM_PACK16
        | F::B4G4R4A4_UNORM_PACK16
        | F::R5G5B5A1_UNORM_PACK16
        | F::B5G5R5A1_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16 => texel(2),
        F::R8G8B8_UNORM | F::R8G8B8_SRGB | F::B8G8R8_UNORM | F::B8G8R8_SRGB => texel(3),
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SNORM
        | F::B8G8R8A8_UINT
        | F::B8G8R8A8_SINT
        | F::B8G8R8A8_SRGB
        | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SRGB_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT => texel(4),
        F::R16G16B16_UNORM | F::R16G16B16_SFLOAT => texel(6),
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT
        | F::R64_UINT
        | F::R64_SINT
        | F::R64_SFLOAT => texel(8),
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => texel(12),
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT | F::R64G64_SFLOAT => {
            texel(16)
        }
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => Some((8, 4, 4)),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => Some((16, 4, 4)),
        _ => None,
    }
}

/// The end (one past the last byte) a buffer-image copy touches in the
/// buffer; `None` for an unknown format or on overflow.
#[must_use]
pub fn copy_end(format: vk::Format, region: &vk::BufferImageCopy) -> Option<u64> {
    let (bytes, bw, bh) = block(format, region.image_subresource.aspect_mask)?;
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
    }

    #[test]
    fn depth_stencil_by_aspect() {
        let f = vk::Format::D24_UNORM_S8_UINT;
        assert_eq!(block(f, vk::ImageAspectFlags::DEPTH), Some((4, 1, 1)));
        assert_eq!(block(f, vk::ImageAspectFlags::STENCIL), Some((1, 1, 1)));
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
}
