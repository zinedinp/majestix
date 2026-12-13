//! The handles the layer makes, and those it adopts from the host.

use ash::vk::{self, Handle as _};
use numerobis::vulkan::alloc::Tiling;

use super::{Device, Shared, lock};
use crate::base::Dead;
use crate::base::handle::{
    Buffer, DescriptorSetLayout, Handle, Image, ImageView, Kind, Pipeline, PipelineCache,
    PipelineLayout, QueryPool, Sampler, Semaphore, ShaderModule, Simple, Swapchain, TexelView,
};
use crate::error::{Error, Result};
use crate::memory::{Allocation, MemoryUse, Owner, Priority, Request};
use majestix_core::Spirv;

/// What [`Device::create_buffer`] makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub memory: MemoryUse,
    pub priority: Priority,
}

impl BufferDesc {
    /// A buffer of [`Priority::Normal`].
    #[must_use]
    pub fn new(size: u64, usage: vk::BufferUsageFlags, memory: MemoryUse) -> Self {
        Self {
            size,
            usage,
            memory,
            priority: Priority::Normal,
        }
    }
}

/// What [`Device::create_image`] makes: 2D (3D with `depth > 1`), optimal
/// tiling, exclusive to one queue family, `UNDEFINED` at first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDesc {
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    /// `CUBE_COMPATIBLE` and the like.
    pub flags: vk::ImageCreateFlags,
    pub memory: MemoryUse,
    pub priority: Priority,
}

impl ImageDesc {
    /// One mip, one layer, one sample, in VRAM, of [`Priority::Normal`].
    #[must_use]
    pub fn d2(format: vk::Format, width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            format,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mips: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            memory: MemoryUse::Device,
            priority: Priority::Normal,
        }
    }
}

/// What [`Device::create_image_view`] makes. `format: None` is the
/// image's, `range: None` the whole image.
#[derive(Debug, Clone, Copy)]
pub struct ViewDesc {
    pub image: Image,
    pub ty: vk::ImageViewType,
    pub format: Option<vk::Format>,
    pub range: Option<vk::ImageSubresourceRange>,
}

impl ViewDesc {
    /// The whole 2D image as it is.
    #[must_use]
    pub fn d2(image: Image) -> Self {
        Self {
            image,
            ty: vk::ImageViewType::TYPE_2D,
            format: None,
            range: None,
        }
    }
}

/// One binding of a descriptor set layout (no immutable samplers yet).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
}

impl Device {
    /// A buffer, in a range of a shared memory block (one of its own when
    /// large).
    ///
    /// # Errors
    ///
    /// Out of memory, no memory type fits, [`Error::OverBudget`]
    /// under the device's [`MemoryPolicy`](crate::MemoryPolicy), or
    /// [`Error::DeviceLost`];
    /// [`Error::Invalid`] with `size` 0 or past the
    /// device's [`max_buffer_size`](Self::max_buffer_size) or
    /// [`max_allocation_size`](Self::max_allocation_size).
    ///
    /// Its contents are undefined until written:
    /// [`create_buffer_zeroed`](Self::create_buffer_zeroed), or
    /// `fill_buffer` in the first submission that uses it.
    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.create_buffer_at(desc).map(|(buffer, _)| buffer)
    }

    /// [`create_buffer`](Self::create_buffer), with the range it got.
    pub(crate) fn create_buffer_at(&self, desc: &BufferDesc) -> Result<(Buffer, Allocation)> {
        let (raw, at) =
            self.shared
                .buffer(desc.size, desc.usage, desc.memory, desc.priority, 0, 1)?;
        let id = self
            .shared
            .registry
            .insert(Kind::Buffer, raw.as_raw(), at.key, at.offset);
        let buffer = Buffer {
            raw,
            id,
            size: desc.size,
            usage: desc.usage,
        };
        Ok((buffer, at))
    }

    /// An image, in a range of a shared memory block (one of its own when
    /// large).
    ///
    /// # Errors
    ///
    /// As [`create_buffer`](Self::create_buffer).
    ///
    /// # Panics
    ///
    /// With an empty extent, no mips or no layers.
    pub fn create_image(&self, desc: &ImageDesc) -> Result<Image> {
        let e = desc.extent;
        assert!(
            e.width > 0 && e.height > 0 && e.depth > 0 && desc.mips > 0 && desc.layers > 0,
            "empty image"
        );
        let info = vk::ImageCreateInfo::default()
            .flags(desc.flags)
            .image_type(if e.depth > 1 {
                vk::ImageType::TYPE_3D
            } else {
                vk::ImageType::TYPE_2D
            })
            .format(desc.format)
            .extent(e)
            .mip_levels(desc.mips)
            .array_layers(desc.layers)
            .samples(desc.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(desc.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let s = &*self.shared;
        s.alive()?;
        // SAFETY: a valid create info without pointers.
        let raw = s.vk(unsafe { s.raw.create_image(&info, None) })?;
        let (req, dedicated) = s.image_requirements(raw);
        let request = Request {
            req,
            wanted: desc.memory,
            tiling: Tiling::Optimal,
            required: 0,
            priority: desc.priority,
            dedicated,
            owner: Owner::Image(raw),
        };
        let at = match s.allocate(&request) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused, unbound.
                unsafe { s.raw.destroy_image(raw, None) };
                return Err(e);
            }
        };
        // SAFETY: a free range of a type the image allows, of its size
        // and alignment.
        if let Err(e) = unsafe { s.raw.bind_image_memory(raw, at.memory, at.offset) } {
            // SAFETY: unused.
            unsafe {
                s.destroy(Dead {
                    kind: Kind::Image,
                    raw: raw.as_raw(),
                    owner: at.key,
                    offset: at.offset,
                });
            };
            return Err(e.into());
        }
        let id = s
            .registry
            .insert(Kind::Image, raw.as_raw(), at.key, at.offset);
        Ok(Image {
            raw,
            id,
            format: desc.format,
            extent: e,
            mips: desc.mips,
            layers: desc.layers,
            samples: desc.samples,
            usage: desc.usage,
        })
    }

    /// A view of a live image. It goes stale (and is destroyed) with the
    /// image: retiring the image retires the view.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`] when the image
    /// was retired (before or while the view was made); the device is
    /// lost.
    ///
    /// # Panics
    ///
    /// When the range runs past the image.
    pub fn create_image_view(&self, desc: &ViewDesc) -> Result<ImageView> {
        self.shared.alive()?;
        let s = &*self.shared;
        let image = desc.image;
        s.try_check(&image)?;
        let range = desc.range.unwrap_or_else(|| image.whole());
        let range = image
            .resolve(range)
            .unwrap_or_else(|| panic!("view range {range:?} runs past the image"));
        let format = desc.format.unwrap_or(image.format);
        let info = vk::ImageViewCreateInfo::default()
            .image(image.raw)
            .view_type(desc.ty)
            .format(format)
            .subresource_range(range);
        // SAFETY: a live image of this device, a range inside it.
        let raw = s.vk(unsafe { s.raw.create_image_view(&info, None) })?;
        let id = s.registry.insert(Kind::ImageView, raw.as_raw(), 0, 0);
        // Retiring the image retires the view with it, so a texture goes
        // whole with one retire (and the descriptor sets naming the view).
        if !s.depend(id, &[image.id]) {
            // The image was retired meanwhile: the view goes now as well.
            s.retire_id(id);
            return Err(crate::Error::Stale("Image"));
        }
        Ok(ImageView {
            raw,
            id,
            image: image.id,
            format,
            extent: image.mip_extent(range.base_mip_level),
            samples: image.samples,
            range,
            usage: image.usage,
        })
    }

    /// `range` bytes of `buffer` from `offset` (`WHOLE_SIZE` for the
    /// rest) read as texels of `format`.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`] when the buffer was retired; the device
    /// is lost.
    ///
    /// # Panics
    ///
    /// When the buffer lacks `UNIFORM_TEXEL_BUFFER`, or the range
    /// runs past it or is unaligned to the device's texel alignment.
    pub fn create_texel_view(
        &self,
        buffer: Buffer,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> Result<TexelView> {
        self.shared.alive()?;
        let s = &*self.shared;
        s.try_check(&buffer)?;
        buffer.require(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER, "view as texels");
        let len = if range == vk::WHOLE_SIZE {
            buffer.size.saturating_sub(offset)
        } else {
            range
        };
        assert!(
            len > 0
                && buffer.contains(offset, len)
                && offset.is_multiple_of(s.limits.texel_align.max(1)),
            "texel view {offset}+{len} past a buffer of {} or unaligned to {}",
            buffer.size,
            s.limits.texel_align
        );
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer.raw)
            .format(format)
            .offset(offset)
            .range(range);
        // SAFETY: a live buffer of this device, a range inside it.
        let raw = s.vk(unsafe { s.raw.create_buffer_view(&info, None) })?;
        let id = s.registry.insert(Kind::BufferView, raw.as_raw(), 0, 0);
        Ok(TexelView {
            raw,
            id,
            buffer: buffer.id,
            format,
        })
    }

    /// A sampler.
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// With a `p_next` chain (a YCbCr conversion), which only
    /// [`adopt_handle`](Self::adopt_handle) takes.
    pub fn create_sampler(&self, info: &vk::SamplerCreateInfo<'_>) -> Result<Sampler> {
        self.shared.alive()?;
        assert!(
            info.p_next.is_null(),
            "sampler with a pNext chain: create it raw and adopt it"
        );
        // SAFETY: a create info without pointers.
        let raw = self
            .shared
            .vk(unsafe { self.shared.raw.create_sampler(info, None) })?;
        Ok(self.register(raw))
    }

    /// A binary semaphore.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_semaphore(&self) -> Result<Semaphore> {
        self.shared.alive()?;
        // SAFETY: an empty create info.
        let raw = unsafe {
            self.shared
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
        };
        Ok(self.register(raw))
    }

    /// A pool of `count` queries of `ty` (timestamps, occlusion; pipeline
    /// statistics come from
    /// [`create_statistics_pool`](Self::create_statistics_pool)).
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// With `count` 0 or pipeline statistics.
    pub fn create_query_pool(&self, ty: vk::QueryType, count: u32) -> Result<QueryPool> {
        self.shared.alive()?;
        assert!(
            count > 0 && ty != vk::QueryType::PIPELINE_STATISTICS,
            "an empty query pool, or pipeline statistics"
        );
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(ty)
            .query_count(count);
        // SAFETY: a valid create info without pointers.
        let raw = self
            .shared
            .vk(unsafe { self.shared.raw.create_query_pool(&info, None) })?;
        let id = self
            .shared
            .registry
            .insert(Kind::QueryPool, raw.as_raw(), 0, 0);
        Ok(QueryPool {
            raw,
            id,
            ty,
            count,
            values: 1,
        })
    }

    /// A pool of `count` pipeline statistics queries, each counting
    /// `statistics` (the `pipelineStatisticsQuery` feature).
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// With `count` 0 or no statistics.
    pub fn create_statistics_pool(
        &self,
        statistics: vk::QueryPipelineStatisticFlags,
        count: u32,
    ) -> Result<QueryPool> {
        self.shared.alive()?;
        assert!(
            count > 0 && !statistics.is_empty(),
            "an empty statistics pool"
        );
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .query_count(count)
            .pipeline_statistics(statistics);
        // SAFETY: a valid create info without pointers.
        let raw = self
            .shared
            .vk(unsafe { self.shared.raw.create_query_pool(&info, None) })?;
        let id = self
            .shared
            .registry
            .insert(Kind::QueryPool, raw.as_raw(), 0, 0);
        Ok(QueryPool {
            raw,
            id,
            ty: vk::QueryType::PIPELINE_STATISTICS,
            count,
            values: statistics.as_raw().count_ones(),
        })
    }

    /// A descriptor set layout.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_descriptor_set_layout(
        &self,
        bindings: &[Binding],
    ) -> Result<DescriptorSetLayout> {
        self.shared.alive()?;
        let raw: Vec<_> = bindings
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(b.count)
                    .stage_flags(b.stages)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&raw);
        // SAFETY: the bindings outlive the call and name no handles.
        let raw = self
            .shared
            .vk(unsafe { self.shared.raw.create_descriptor_set_layout(&info, None) })?;
        let layout: DescriptorSetLayout = self.register(raw);
        lock(&self.shared.layouts).insert(layout.id(), bindings.into());
        Ok(layout)
    }

    /// A pipeline layout over live set layouts.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`] when a set layout was retired; the
    /// device is lost.
    ///
    /// # Panics
    ///
    /// When the push constants exceed the
    /// device's `maxPushConstantsSize`.
    pub fn create_pipeline_layout(
        &self,
        sets: &[DescriptorSetLayout],
        push: &[vk::PushConstantRange],
    ) -> Result<PipelineLayout> {
        self.shared.alive()?;
        let s = &*self.shared;
        for set in sets {
            s.try_check(set)?;
        }
        let end = push
            .iter()
            .map(|r| r.offset.saturating_add(r.size))
            .max()
            .unwrap_or(0);
        assert!(
            end <= s.limits.push_constants,
            "push constants end at {end} bytes, past the device's limit"
        );
        let raw_sets: Vec<_> = sets.iter().map(|l| l.raw).collect();
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&raw_sets)
            .push_constant_ranges(push);
        // SAFETY: live set layouts of this device.
        let raw = s.vk(unsafe { s.raw.create_pipeline_layout(&info, None) })?;
        let id = s.registry.insert(Kind::PipelineLayout, raw.as_raw(), 0, 0);
        Ok(PipelineLayout { raw, id, push: end })
    }

    /// A shader module.
    ///
    /// # Errors
    ///
    /// Out of memory, or an invalid shader the driver reports.
    ///
    /// # Safety
    ///
    /// `spirv` is valid SPIR-V for the device's version and enabled
    /// features, which the layer can't check (the output of `glslc` or
    /// shaderc for the right target is).
    ///
    /// # Panics
    ///
    /// When `spirv` doesn't start with the SPIR-V magic number.
    pub unsafe fn create_shader_module(&self, spirv: &[u32]) -> Result<ShaderModule> {
        self.shared.alive()?;
        assert_eq!(spirv.first(), Some(&0x0723_0203), "not SPIR-V");
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: valid SPIR-V (the caller's promise).
        let raw = self
            .shared
            .vk(unsafe { self.shared.raw.create_shader_module(&info, None) })?;
        Ok(self.register(raw))
    }

    /// A shader module from code vouched for where it was made.
    ///
    /// # Errors
    ///
    /// Out of memory, or an invalid shader the driver reports.
    pub fn create_shader(&self, spirv: &Spirv) -> Result<ShaderModule> {
        // SAFETY: valid SPIR-V for the device (`Spirv`'s promise).
        unsafe { self.create_shader_module(&spirv.words()) }
    }

    /// Takes over a handle the host created: from now on only
    /// [`retire`](Self::retire) destroys it.
    ///
    /// # Safety
    ///
    /// `raw` is a live handle of this device that nothing else destroys.
    pub unsafe fn adopt_handle<H: Simple>(&self, raw: H::Raw) -> H {
        if H::KIND == Kind::Swapchain {
            self.shared.swapchain_fns();
        }
        self.register(raw)
    }

    /// Takes over a pipeline the host created (from a [`Pass`](crate::Pass)'s
    /// [`pipeline_target`](crate::Pass::pipeline_target) for graphics).
    ///
    /// # Safety
    ///
    /// As for [`adopt_handle`](Self::adopt_handle); `bind_point` is the pipeline's.
    #[must_use]
    pub unsafe fn adopt_pipeline(
        &self,
        raw: vk::Pipeline,
        bind_point: vk::PipelineBindPoint,
    ) -> Pipeline {
        let id = self
            .shared
            .registry
            .insert(Kind::Pipeline, raw.as_raw(), 0, 0);
        Pipeline {
            raw,
            id,
            bind_point,
            layout: None,
        }
    }

    /// The images of an adopted swapchain, as `vkGetSwapchainImagesKHR`
    /// lists them. They go stale with the swapchain (retiring one destroys
    /// nothing: the swapchain owns them).
    ///
    /// # Errors
    ///
    /// When the driver fails to list them; [`Error::Stale`] when `swapchain`
    /// was retired (before or while they were listed).
    ///
    /// # Safety
    ///
    /// `format`, `extent` and `usage` are what the swapchain was created
    /// with.
    pub unsafe fn swapchain_images(
        &self,
        swapchain: Swapchain,
        format: vk::Format,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
    ) -> Result<Vec<Image>> {
        let s = &*self.shared;
        s.try_check(&swapchain)?;
        let fns = s.swapchain_fns();
        // SAFETY: a live swapchain of this device.
        let raws = s.vk(unsafe { fns.get_swapchain_images(swapchain.raw) })?;
        let images: Vec<Image> = raws
            .into_iter()
            .map(|raw| Image {
                raw,
                id: s.registry.insert(Kind::SwapchainImage, raw.as_raw(), 0, 0),
                format,
                extent: vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                },
                mips: 1,
                layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                usage,
            })
            .collect();
        if !images
            .iter()
            .all(|image| s.depend(image.id, &[swapchain.id]))
        {
            // The swapchain was retired while they were listed.
            for image in &images {
                s.retire_id(image.id);
            }
            return Err(Error::Stale("Swapchain"));
        }
        Ok(images)
    }

    /// A pipeline cache seeded with `data`, what
    /// [`pipeline_cache_data`](Self::pipeline_cache_data) gave in an earlier
    /// run. It starts empty when `data` is empty, not whole (cut short, run
    /// on, damaged: its envelope's length and checksum tell), from before
    /// the envelope, or from another device or driver, so a stale file costs
    /// nothing but the compiles and never reaches the driver.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_pipeline_cache(&self, data: &[u8]) -> Result<PipelineCache> {
        self.shared.alive()?;
        let s = &*self.shared;
        let seed = super::envelope::open(data)
            .filter(|vk_data| s.cache_id.matches(vk_data))
            .unwrap_or(&[]);
        let info = vk::PipelineCacheCreateInfo::default().initial_data(seed);
        // SAFETY: `seed` is empty or whole data with this device's own header.
        let raw = match unsafe { s.raw.create_pipeline_cache(&info, None) } {
            Ok(raw) => raw,
            // A driver that refuses its own data gets to start over.
            // SAFETY: an empty create info.
            Err(_) if !seed.is_empty() => unsafe {
                s.raw
                    .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?
            },
            Err(e) => return Err(e.into()),
        };
        Ok(self.register(raw))
    }

    /// What `cache` holds, to seed
    /// [`create_pipeline_cache`](Self::create_pipeline_cache) next run: the
    /// driver's data in an envelope that says how long it is and checks it.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`] when `cache` was retired; the device is
    /// lost.
    pub fn pipeline_cache_data(&self, cache: PipelineCache) -> Result<Vec<u8>> {
        self.shared.alive()?;
        self.shared.try_check(&cache)?;
        // SAFETY: a live cache of this device; reading it needs no lock.
        let data = self
            .shared
            .vk(unsafe { self.shared.raw.get_pipeline_cache_data(cache.raw) })?;
        Ok(super::envelope::seal(&data))
    }

    fn register<H: Simple>(&self, raw: H::Raw) -> H {
        let id = self.shared.registry.insert(H::KIND, raw.as_raw(), 0, 0);
        H::from_parts(raw, id)
    }
}

impl Shared {
    /// A range for `request`, in the first memory type of its waterfall
    /// with the required flags and room.
    pub fn allocate(&self, request: &Request) -> Result<Allocation> {
        self.alive()?;
        self.allocator
            .allocate(&self.raw, &self.instance, self.physical, request)
    }

    /// An image's requirements and the driver's (prefers, requires) for an
    /// allocation of its own; (false, false) before 1.1.
    fn image_requirements(&self, raw: vk::Image) -> (vk::MemoryRequirements, (bool, bool)) {
        if !self.allocator.dedicated_info {
            // SAFETY: `raw` is a live image of this device.
            return (
                unsafe { self.raw.get_image_memory_requirements(raw) },
                (false, false),
            );
        }
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut req = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::ImageMemoryRequirementsInfo2::default().image(raw);
        // SAFETY: a live image of this device, a 1.1 device; the chain
        // lives across the call.
        unsafe { self.raw.get_image_memory_requirements2(&info, &mut req) };
        let req = req.memory_requirements;
        (
            req,
            (
                dedicated.prefers_dedicated_allocation != 0,
                dedicated.requires_dedicated_allocation != 0,
            ),
        )
    }

    /// As [`image_requirements`](Self::image_requirements), for a buffer.
    fn buffer_requirements(&self, raw: vk::Buffer) -> (vk::MemoryRequirements, (bool, bool)) {
        if !self.allocator.dedicated_info {
            // SAFETY: `raw` is a live buffer of this device.
            return (
                unsafe { self.raw.get_buffer_memory_requirements(raw) },
                (false, false),
            );
        }
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut req = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::BufferMemoryRequirementsInfo2::default().buffer(raw);
        // SAFETY: a live buffer of this device, a 1.1 device; the chain
        // lives across the call.
        unsafe { self.raw.get_buffer_memory_requirements2(&info, &mut req) };
        let req = req.memory_requirements;
        (
            req,
            (
                dedicated.prefers_dedicated_allocation != 0,
                dedicated.requires_dedicated_allocation != 0,
            ),
        )
    }

    /// A buffer with memory bound, not yet registered.
    pub fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
        priority: Priority,
        required: u32,
        align: u64,
    ) -> Result<(vk::Buffer, Allocation)> {
        self.alive()?;
        if size == 0 {
            return Err(Error::Invalid("an empty buffer"));
        }
        if size > self.limits.max_buffer {
            return Err(Error::Invalid("a buffer past maxBufferSize"));
        }
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            && !self.allocator.device_address
        {
            // Its memory would need VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            // which only the feature allows.
            return Err(Error::Invalid(
                "SHADER_DEVICE_ADDRESS without Capability::BufferDeviceAddress",
            ));
        }
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid create info without pointers.
        let raw = self.vk(unsafe { self.raw.create_buffer(&info, None) })?;
        let (mut req, dedicated) = self.buffer_requirements(raw);
        // A mapped range is handed out as `&mut [T]`: aligned for `T` too.
        req.alignment = req.alignment.max(align).max(1);
        let request = Request {
            req,
            wanted: memory,
            tiling: Tiling::Linear,
            required,
            priority,
            dedicated,
            owner: Owner::Buffer(raw),
        };
        let at = match self.allocate(&request) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused, unbound.
                unsafe { self.raw.destroy_buffer(raw, None) };
                return Err(e);
            }
        };
        // SAFETY: a free range of a type the buffer allows, of its size and
        // alignment.
        if let Err(e) = unsafe { self.raw.bind_buffer_memory(raw, at.memory, at.offset) } {
            // SAFETY: unused.
            unsafe {
                self.destroy(Dead {
                    kind: Kind::Buffer,
                    raw: raw.as_raw(),
                    owner: at.key,
                    offset: at.offset,
                });
            };
            return Err(e.into());
        }
        Ok((raw, at))
    }
}
