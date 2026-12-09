//! The range checks the commands share.

use ash::vk;

use crate::base::handle::{Buffer, Image};
use crate::device::Shared;

/// `count` indirect commands of `size` bytes, `stride` apart from `offset`,
/// lie in `buffer`.
pub(super) fn check_indirect(
    shared: &Shared,
    buffer: Buffer,
    offset: u64,
    count: u32,
    stride: u32,
    size: u32,
) {
    shared.check(&buffer);
    buffer.require(
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        "indirect commands in",
    );
    assert!(
        indirect_fits(buffer.size, offset, count, stride, size),
        "indirect commands past the buffer or unaligned"
    );
}

pub(crate) fn indirect_fits(buffer: u64, offset: u64, count: u32, stride: u32, size: u32) -> bool {
    if !offset.is_multiple_of(4) {
        return false;
    }
    if count == 0 {
        return true;
    }
    if count > 1 && (stride < size || !stride.is_multiple_of(4)) {
        return false;
    }
    u64::from(count - 1)
        .checked_mul(u64::from(stride))
        .and_then(|v| v.checked_add(offset))
        .and_then(|v| v.checked_add(u64::from(size)))
        .is_some_and(|end| end <= buffer)
}

/// Whether every region of a copy between `buffer` and `image` lies in
/// both: what [`check_image_copy`] asserts.
pub(super) fn image_copy_fits(
    buffer: Buffer,
    image: Image,
    regions: &[vk::BufferImageCopy],
) -> bool {
    regions.iter().all(|r| {
        let layers = r.image_subresource;
        image.contains_layers(layers)
            && image.contains_region(layers.mip_level, r.image_offset, r.image_extent)
            && crate::base::format::copy_end(image.format, r).is_some_and(|end| end <= buffer.size)
    })
}

/// Every region of a copy between `buffer` and `image` lies in both.
pub(super) fn check_image_copy(buffer: Buffer, image: Image, regions: &[vk::BufferImageCopy]) {
    for r in regions {
        let layers = r.image_subresource;
        assert!(
            image.contains_layers(layers),
            "copy region {r:?} names mips or layers the image lacks"
        );
        assert!(
            image.contains_region(layers.mip_level, r.image_offset, r.image_extent),
            "copy region {r:?} runs past the image"
        );
        assert!(
            image.on_blocks(layers.mip_level, r.image_offset, r.image_extent),
            "copy region {r:?} of {:?} not on whole blocks",
            image.format
        );
        let end = crate::base::format::copy_end(image.format, r).unwrap_or_else(|| {
            panic!(
                "copy region {r:?} of {:?}: unknown block size or empty",
                image.format
            )
        });
        assert!(
            end <= buffer.size,
            "copy region {r:?} runs past the buffer's {} bytes",
            buffer.size
        );
    }
}

#[cfg(test)]
mod tests {
    use super::indirect_fits;

    #[test]
    fn indirect_ranges() {
        assert!(indirect_fits(64, 0, 4, 16, 16));
        assert!(!indirect_fits(64, 4, 4, 16, 16), "one past");
        assert!(
            indirect_fits(64, 44, 1, 0, 20),
            "a single command needs no stride"
        );
        assert!(!indirect_fits(64, 0, 2, 12, 16), "stride below the command");
        assert!(!indirect_fits(64, 2, 1, 16, 16), "unaligned");
        assert!(indirect_fits(0, 0, 0, 0, 16), "no commands");
        assert!(
            !indirect_fits(u64::MAX, 0, u32::MAX, u32::MAX, 16),
            "overflow"
        );
    }
}
