//! The handles: `Copy`, each carrying the device it came from and the
//! generation it was created at ([`Id`]), plus what the commands check
//! against (a buffer's size, an image's mips).
//!
//! - [`buffer`]: buffers and their ranges.
//! - [`image`]: images and their views.
//! - [`pipeline`]: pipelines, their layouts, descriptor sets.
//! - [`query`]: query pools.
//!
//! The handles with nothing to check but their raw handle are made by
//! `simple!` here.

use ash::vk;

pub use majestix_core::Id;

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
    /// Freed to its pool (the slot's `owner`).
    DescriptorSet,
    BufferView,
    /// A range of device memory of its own (sparse pages): nothing to
    /// destroy, the range freed to its block (the slot's `owner`).
    Memory,
}

impl majestix_core::Kind for Kind {
    fn tag(self) -> u8 {
        self as u8
    }

    fn from_tag(tag: u8) -> Self {
        Self::from_u8(tag)
    }
}

impl Kind {
    pub(crate) fn from_u8(v: u8) -> Self {
        const ALL: [Kind; 21] = [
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
            Kind::DescriptorSet,
            Kind::BufferView,
            Kind::Memory,
        ];
        ALL[usize::from(v) - 1]
    }

    /// When the device destroys what is left: users before what they use
    /// (sets and framebuffers before views before images).
    pub(crate) const fn order(self) -> u8 {
        match self {
            Self::DescriptorSet | Self::Framebuffer | Self::Pipeline => 0,
            Self::ImageView | Self::BufferView | Self::PipelineCache | Self::DescriptorPool => 1,
            Self::PipelineLayout | Self::RenderPass | Self::ShaderModule => 2,
            Self::DescriptorSetLayout | Self::Sampler => 3,
            Self::SwapchainImage | Self::Image | Self::Buffer => 4,
            // Memory after what may be bound to it.
            Self::Swapchain | Self::Memory => 5,
            Self::Semaphore | Self::Fence | Self::Event | Self::QueryPool => 6,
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
    /// The object type and raw handle, for `VK_EXT_debug_utils`.
    #[doc(hidden)]
    fn object(&self) -> (vk::ObjectType, u64);
}

/// `raw`'s object type and value.
fn object_of<T: vk::Handle>(raw: T) -> (vk::ObjectType, u64) {
    (T::TYPE, raw.as_raw())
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
            fn object(&self) -> (vk::ObjectType, u64) {
                object_of(self.raw)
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
            fn object(&self) -> (ash::vk::ObjectType, u64) {
                $crate::base::handle::object_of(self.raw)
            }
        }
    };
}

mod buffer;
mod image;
mod pipeline;
mod query;

pub use buffer::{Buffer, TexelView};
pub use image::{Image, ImageView};
pub(crate) use pipeline::MAX_DYNAMIC;
pub use pipeline::{DescriptorSet, Pipeline, PipelineLayout};
pub use query::QueryPool;

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Image {
        Image {
            raw: vk::Image::null(),
            id: Id::from_parts(0, 0, 1),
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
