//! The handles: `Copy`, each carrying the device it came from and the
//! generation it was created at ([`Id`]), plus what the commands check
//! against (a buffer's size, an image's mips).

use ash::vk;

pub use crate::registry::Id;

mod sealed {
    pub trait Sealed {}
}

/// What kind of Vulkan object a registry slot holds, so the device knows
/// how to destroy it.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Buffer = 1,
    Image,
    /// Owned by its swapchain: never destroyed on its own.
    SwapchainImage,
    ImageView,
    Sampler,
    ShaderModule,
    PipelineLayout,
    Pipeline,
    PipelineCache,
    DescriptorSetLayout,
    DescriptorPool,
    RenderPass,
    Framebuffer,
    Semaphore,
    Fence,
    Event,
    QueryPool,
    Swapchain,
    /// A `VkDeviceMemory` of the layer's own (a mapped ring), never in the
    /// registry.
    Memory,
}

impl Kind {
    pub(crate) fn from_u8(v: u8) -> Self {
        const ALL: [Kind; 19] = [
            Kind::Buffer,
            Kind::Image,
            Kind::SwapchainImage,
            Kind::ImageView,
            Kind::Sampler,
            Kind::ShaderModule,
            Kind::PipelineLayout,
            Kind::Pipeline,
            Kind::PipelineCache,
            Kind::DescriptorSetLayout,
            Kind::DescriptorPool,
            Kind::RenderPass,
            Kind::Framebuffer,
            Kind::Semaphore,
            Kind::Fence,
            Kind::Event,
            Kind::QueryPool,
            Kind::Swapchain,
            Kind::Memory,
        ];
        ALL[usize::from(v) - 1]
    }

    /// When the device destroys what is left: users before what they use
    /// (framebuffers before views before images), memory last.
    pub(crate) const fn order(self) -> u8 {
        match self {
            Self::Framebuffer | Self::Pipeline => 0,
            Self::ImageView | Self::PipelineCache | Self::DescriptorPool => 1,
            Self::PipelineLayout | Self::RenderPass | Self::ShaderModule => 2,
            Self::DescriptorSetLayout | Self::Sampler => 3,
            Self::SwapchainImage | Self::Image | Self::Buffer => 4,
            Self::Swapchain => 5,
            Self::Semaphore | Self::Fence | Self::Event | Self::QueryPool => 6,
            Self::Memory => 7,
        }
    }
}

/// A handle of the layer: `Copy`, with the device and generation it was
/// created at. Every command checks it is still live on its device, so a
/// handle used after [`Device::retire`](crate::Device::retire), or on
/// another device, panics instead of reaching the driver.
pub trait Handle: Copy + sealed::Sealed {
    #[doc(hidden)]
    const NAME: &'static str;
    #[doc(hidden)]
    fn id(&self) -> Id;
}

/// A handle with nothing but its raw handle to check against: what
/// [`Device::adopt_handle`](crate::Device::adopt_handle) takes from the host.
pub trait Simple: Handle {
    /// The ash handle.
    type Raw: vk::Handle + Copy;
    #[doc(hidden)]
    const KIND: Kind;
    #[doc(hidden)]
    fn from_parts(raw: Self::Raw, id: Id) -> Self;
    /// The raw handle, for calls the layer doesn't wrap.
    fn raw(&self) -> Self::Raw;
}

macro_rules! simple {
    ($($(#[$doc:meta])* $name:ident($vk:ident);)*) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name {
            pub(crate) raw: vk::$vk,
            pub(crate) id: Id,
        }

        impl sealed::Sealed for $name {}

        impl Handle for $name {
            const NAME: &'static str = stringify!($name);
            fn id(&self) -> Id {
                self.id
            }
        }

        impl Simple for $name {
            type Raw = vk::$vk;
            const KIND: Kind = Kind::$name;
            fn from_parts(raw: vk::$vk, id: Id) -> Self {
                Self { raw, id }
            }
            fn raw(&self) -> vk::$vk {
                self.raw
            }
        }
    )*};
}

simple! {
    /// `VkSampler`.
    Sampler(Sampler);
    /// `VkShaderModule`.
    ShaderModule(ShaderModule);
    /// `VkPipelineCache`.
    PipelineCache(PipelineCache);
    /// `VkDescriptorSetLayout`.
    DescriptorSetLayout(DescriptorSetLayout);
    /// `VkDescriptorPool`. Retiring it frees its sets.
    DescriptorPool(DescriptorPool);
    /// `VkRenderPass`. [`Pass`](crate::Pass) makes the ones it needs.
    RenderPass(RenderPass);
    /// `VkFramebuffer`. [`Target`](crate::Target) makes the ones it needs.
    Framebuffer(Framebuffer);
    /// `VkSemaphore`.
    Semaphore(Semaphore);
    /// `VkFence`.
    Fence(Fence);
    /// `VkEvent`.
    Event(Event);
    /// `VkQueryPool`.
    QueryPool(QueryPool);
    /// `VkSwapchainKHR`.
    Swapchain(SwapchainKHR);
}

macro_rules! handle {
    ($name:ident) => {
        impl sealed::Sealed for $name {}

        impl Handle for $name {
            const NAME: &'static str = stringify!($name);
            fn id(&self) -> Id {
                self.id
            }
        }
    };
}

/// `VkBuffer`, with its size and usage, which copies and binds are checked
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) raw: vk::Buffer,
    pub(crate) id: Id,
    pub(crate) size: u64,
    pub(crate) usage: vk::BufferUsageFlags,
}
handle!(Buffer);

impl Buffer {
    #[must_use]
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    /// `offset..offset + size` lies in the buffer (`WHOLE_SIZE` for the
    /// rest from `offset`).
    pub(crate) fn contains(&self, offset: u64, size: u64) -> bool {
        if size == vk::WHOLE_SIZE {
            return offset < self.size;
        }
        offset.checked_add(size).is_some_and(|end| end <= self.size)
    }
}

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

    /// Every aspect the format has (colour, or depth and stencil).
    #[must_use]
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        crate::format::aspect(self.format)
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

/// `VkPipelineLayout`, with the bytes of push constants it declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineLayout {
    pub(crate) raw: vk::PipelineLayout,
    pub(crate) id: Id,
    pub(crate) push: u32,
}
handle!(PipelineLayout);

impl PipelineLayout {
    #[must_use]
    pub fn raw(&self) -> vk::PipelineLayout {
        self.raw
    }

    /// The end of its last push constant range.
    #[must_use]
    pub fn push_constant_size(&self) -> u32 {
        self.push
    }
}

/// `VkPipeline`, with its bind point: graphics pipelines are bound inside a
/// pass, compute pipelines outside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    pub(crate) raw: vk::Pipeline,
    pub(crate) id: Id,
    pub(crate) bind_point: vk::PipelineBindPoint,
}
handle!(Pipeline);

impl Pipeline {
    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }

    #[must_use]
    pub fn bind_point(&self) -> vk::PipelineBindPoint {
        self.bind_point
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Image {
        Image {
            raw: vk::Image::null(),
            id: Id {
                device: 0,
                slot: 0,
                generation: 1,
            },
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D {
                width: 64,
                height: 16,
                depth: 1,
            },
            mips: 7,
            layers: 2,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
        }
    }

    #[test]
    fn mip_extents() {
        let i = image();
        assert_eq!(
            i.mip_extent(2),
            vk::Extent3D {
                width: 16,
                height: 4,
                depth: 1
            }
        );
        assert_eq!(
            i.mip_extent(6),
            vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1
            }
        );
        assert_eq!(
            i.mip_extent(40),
            vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1
            }
        );
    }

    #[test]
    fn ranges() {
        let i = image();
        let whole = i.whole();
        assert_eq!(
            i.resolve(whole).map(|r| (r.level_count, r.layer_count)),
            Some((7, 2))
        );
        let rest = vk::ImageSubresourceRange {
            base_mip_level: 3,
            level_count: vk::REMAINING_MIP_LEVELS,
            ..whole
        };
        assert_eq!(i.resolve(rest).unwrap().level_count, 4);
        let past = vk::ImageSubresourceRange {
            base_array_layer: 1,
            layer_count: 2,
            ..whole
        };
        assert!(i.resolve(past).is_none());
        let depth = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            ..whole
        };
        assert!(i.resolve(depth).is_none(), "colour image");
    }

    #[test]
    fn regions() {
        let i = image();
        let at = |x, y| vk::Offset3D { x, y, z: 0 };
        let e = |width, height| vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        assert!(i.contains_region(0, at(0, 0), e(64, 16)));
        assert!(!i.contains_region(0, at(1, 0), e(64, 16)));
        assert!(i.contains_region(1, at(16, 0), e(16, 8)));
        assert!(!i.contains_region(0, at(-1, 0), e(1, 1)));
    }

    #[test]
    fn buffer_ranges() {
        let b = Buffer {
            raw: vk::Buffer::null(),
            id: image().id,
            size: 100,
            usage: vk::BufferUsageFlags::empty(),
        };
        assert!(b.contains(0, 100));
        assert!(!b.contains(1, 100));
        assert!(b.contains(99, vk::WHOLE_SIZE));
        assert!(!b.contains(100, vk::WHOLE_SIZE));
        assert!(!b.contains(u64::MAX, 2));
    }
}
