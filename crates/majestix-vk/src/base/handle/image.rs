//! Images and their views.

use ash::vk;

use super::{Handle, Id, sealed};

/// `VkImage`, with what copies, views and barriers are checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Image {
    pub(crate) raw: vk::Image,
    pub(crate) id: Id,
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent3D,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) usage: vk::ImageUsageFlags,
}
handle!(Image);

impl Image {
    #[must_use]
    pub fn raw(&self) -> vk::Image {
        self.raw
    }

    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    #[must_use]
    pub fn mips(&self) -> u32 {
        self.mips
    }

    #[must_use]
    pub fn layers(&self) -> u32 {
        self.layers
    }

    #[must_use]
    pub fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    #[must_use]
    pub fn usage(&self) -> vk::ImageUsageFlags {
        self.usage
    }

    /// Panics unless the image was made with `usage`: `what` is the
    /// command, as in "copy from".
    pub(crate) fn require(&self, usage: vk::ImageUsageFlags, what: &str) {
        assert!(
            self.usage.contains(usage),
            "{what} an image without {usage:?}"
        );
    }

    /// Every aspect the format has (colour, or depth and stencil).
    #[must_use]
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        crate::base::format::aspect(self.format)
    }

    /// The extent of mip `level`.
    pub fn mip_extent(&self, level: u32) -> vk::Extent3D {
        let at = |v: u32| v.checked_shr(level).unwrap_or(0).max(1);
        vk::Extent3D {
            width: at(self.extent.width),
            height: at(self.extent.height),
            depth: at(self.extent.depth),
        }
    }

    /// The whole image, every aspect.
    pub fn whole(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect(),
            base_mip_level: 0,
            level_count: self.mips,
            base_array_layer: 0,
            layer_count: self.layers,
        }
    }

    /// `range` lies in the image, `REMAINING_*` resolved; `None` when it
    /// doesn't, or names an aspect the format lacks.
    pub(crate) fn resolve(
        &self,
        range: vk::ImageSubresourceRange,
    ) -> Option<vk::ImageSubresourceRange> {
        let levels = resolve(
            range.base_mip_level,
            range.level_count,
            self.mips,
            vk::REMAINING_MIP_LEVELS,
        )?;
        let layers = resolve(
            range.base_array_layer,
            range.layer_count,
            self.layers,
            vk::REMAINING_ARRAY_LAYERS,
        )?;
        let ok = !range.aspect_mask.is_empty() && self.aspect().contains(range.aspect_mask);
        ok.then_some(vk::ImageSubresourceRange {
            level_count: levels,
            layer_count: layers,
            ..range
        })
    }

    /// One mip and layers of it, for a copy.
    pub(crate) fn contains_layers(&self, layers: vk::ImageSubresourceLayers) -> bool {
        layers.mip_level < self.mips
            && resolve(
                layers.base_array_layer,
                layers.layer_count,
                self.layers,
                vk::REMAINING_ARRAY_LAYERS,
            )
            .is_some()
            && !layers.aspect_mask.is_empty()
            && self.aspect().contains(layers.aspect_mask)
    }

    /// `offset + extent` lies in mip `level`.
    pub(crate) fn contains_region(
        &self,
        level: u32,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
    ) -> bool {
        let mip = self.mip_extent(level);
        let fits = |o: i32, e: u32, size: u32| {
            u32::try_from(o).is_ok_and(|o| o.checked_add(e).is_some_and(|end| end <= size))
        };
        fits(offset.x, extent.width, mip.width)
            && fits(offset.y, extent.height, mip.height)
            && fits(offset.z, extent.depth, mip.depth)
    }
}

impl Image {
    /// `offset + extent` in mip `level` lies on whole blocks of the
    /// image's format (or reaches the mip's edge): what a copy of a
    /// compressed image needs. Always for a format of single texels.
    pub(crate) fn on_blocks(&self, level: u32, offset: vk::Offset3D, extent: vk::Extent3D) -> bool {
        let Some(block) = crate::base::format::block(self.format, vk::ImageAspectFlags::COLOR)
            .filter(|b| b.width > 1 || b.height > 1)
        else {
            return true;
        };
        let mip = self.mip_extent(level);
        let fits = |o: i32, e: u32, size: u32, step: u32| {
            u32::try_from(o).is_ok_and(|o| {
                o.is_multiple_of(step) && (e.is_multiple_of(step) || o.checked_add(e) == Some(size))
            })
        };
        fits(offset.x, extent.width, mip.width, block.width)
            && fits(offset.y, extent.height, mip.height, block.height)
    }

    /// A blit corner: `0..=size` on each axis of mip `level`.
    pub(crate) fn contains_corner(&self, level: u32, at: vk::Offset3D) -> bool {
        let mip = self.mip_extent(level);
        let fits = |o: i32, size: u32| u32::try_from(o).is_ok_and(|o| o <= size);
        fits(at.x, mip.width) && fits(at.y, mip.height) && fits(at.z, mip.depth)
    }
}

/// `count` items from `base` in `0..total`, `remaining` meaning the rest;
/// the count, or `None` when it runs past or is empty.
fn resolve(base: u32, count: u32, total: u32, remaining: u32) -> Option<u32> {
    let count = if count == remaining {
        total.checked_sub(base)?
    } else {
        count
    };
    (count > 0 && base.checked_add(count)? <= total).then_some(count)
}

/// `VkImageView`, with the image it views (also checked when it is used:
/// a view whose image was retired is stale too). Equal when it is the
/// same handle.
#[derive(Debug, Clone, Copy)]
pub struct ImageView {
    pub(crate) raw: vk::ImageView,
    pub(crate) id: Id,
    pub(crate) image: Id,
    pub(crate) format: vk::Format,
    /// Of its base mip.
    pub(crate) extent: vk::Extent3D,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) range: vk::ImageSubresourceRange,
    /// Its image's.
    pub(crate) usage: vk::ImageUsageFlags,
}
handle!(ImageView);

impl PartialEq for ImageView {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for ImageView {}

impl std::hash::Hash for ImageView {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl ImageView {
    #[must_use]
    pub fn raw(&self) -> vk::ImageView {
        self.raw
    }

    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// The extent of its base mip.
    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    pub fn range(&self) -> vk::ImageSubresourceRange {
        self.range
    }
}
