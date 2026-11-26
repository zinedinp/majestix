//! The device: its handles, the retire queue, memory, queues.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk::{self, Handle as _};
use numerobis::vulkan::alloc::{AllocationCount, Usage};
use numerobis::vulkan::{Capability, Memory, Plan, Route};

use crate::command::Recording;
use crate::error::{Error, Result};
use crate::handle::{
    Buffer, DescriptorSetLayout, Handle, Image, ImageView, Kind, Pipeline, PipelineLayout, Sampler,
    Semaphore, ShaderModule, Simple, Swapchain,
};
use crate::registry::{Dead, Registry};
use crate::retire::Retired;

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// The epoch of command buffers recorded by [`Device::run_now`]: never a
/// frame's, so they can't be handed to [`Frame::submit`](crate::Frame::submit).
pub(crate) const IMMEDIATE: u64 = u64::MAX;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How `vkCmdPipelineBarrier2` is reached, if the plan granted it.
pub(crate) enum Sync2 {
    Core,
    Khr(ash::khr::synchronization2::Device),
}

/// How `vkCmdBeginRendering` is reached, if the plan granted it.
pub(crate) enum Rendering {
    Core,
    Khr(ash::khr::dynamic_rendering::Device),
}

/// The limits the layer checks against or aligns to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub uniform_align: u64,
    pub storage_align: u64,
    pub texel_align: u64,
    pub push_constants: u32,
}

struct QueueSlot {
    family: u32,
    index: u32,
    raw: Mutex<vk::Queue>,
}

/// The command pool and fence [`Device::run_now`] records and waits with,
/// one per queue family.
struct Immediate {
    family: u32,
    pool: vk::CommandPool,
    fence: vk::Fence,
}

pub(crate) struct Shared {
    pub id: u32,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub plan: Plan,
    pub sync2: Option<Sync2>,
    pub rendering: Option<Rendering>,
    swapchain: OnceLock<ash::khr::swapchain::Device>,
    pub memory: Memory,
    pub allocations: AllocationCount,
    pub limits: Limits,
    pub registry: Registry,
    retired: Mutex<Retired>,
    /// The epoch (frame) being recorded, or the next one between frames.
    /// Starts at 1.
    pub epoch: AtomicU64,
    /// The frame ring's slot count, 0 while there is none.
    pub frames: AtomicU32,
    /// For [`Pass`](crate::Pass) and [`Target`](crate::Target) matching.
    pub next_pass: AtomicU64,
    queues: Vec<QueueSlot>,
    immediate: Mutex<Vec<Immediate>>,
}

/// A logical device the layer owns: creates, checks and destroys its
/// handles. Cheap to clone (an `Arc`); the `VkDevice` is destroyed with
/// the last clone, its queues and frames, after waiting for it to go idle
/// and destroying every handle still live.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
}

/// A queue the device was created with. Submissions lock it, as Vulkan
/// requires (`vkQueueSubmit` and `vkQueuePresentKHR` are externally
/// synchronized on the queue).
#[derive(Clone)]
pub struct Queue {
    pub(crate) shared: Arc<Shared>,
    pub(crate) index: usize,
}

/// What [`Device::create_buffer`] makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub memory: Usage,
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
    pub memory: Usage,
}

impl ImageDesc {
    /// One mip, one layer, one sample, in VRAM.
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
            memory: Usage::Device,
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
    /// Takes over a device the host created from `plan`.
    ///
    /// # Errors
    ///
    /// When the device lacks a queue in `queues`.
    ///
    /// # Safety
    ///
    /// - `device` was created on `physical` of `instance`, with the
    ///   extensions and feature bits of `plan` ([`Plan::extensions`],
    ///   [`Plan::device_chain`]), and the queues `queues` lists as
    ///   `(family, count)`.
    /// - `instance` outlives the returned device and every clone, queue
    ///   and frame ring of it.
    /// - The host destroys neither `device` nor any handle it hands to the
    ///   layer, and every command buffer it records and submits itself
    ///   (through [`raw`](Self::raw)) has completed before a handle it
    ///   names is retired.
    pub unsafe fn adopt(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: ash::Device,
        plan: Plan,
        queues: &[(u32, u32)],
    ) -> Result<Self> {
        // SAFETY: `physical` belongs to `instance` (the caller's promise).
        let (properties, memory) = unsafe {
            (
                instance.get_physical_device_properties(physical),
                instance.get_physical_device_memory_properties(physical),
            )
        };
        // SAFETY: ash's struct is the C `VkPhysicalDeviceMemoryProperties`,
        // filled by the driver.
        let memory = unsafe { Memory::from_properties(std::ptr::from_ref(&memory).cast()) }
            .ok_or(Error::NoMemoryType)?;
        let families = {
            // SAFETY: as above.
            unsafe { instance.get_physical_device_queue_family_properties(physical) }
        };
        let mut slots = Vec::new();
        for &(family, count) in queues {
            let offered = families.get(family as usize).map_or(0, |f| f.queue_count);
            if count > offered {
                return Err(Error::NoQueue {
                    family,
                    index: count - 1,
                });
            }
            for index in 0..count {
                // SAFETY: the device was created with this queue.
                let raw = unsafe { device.get_device_queue(family, index) };
                slots.push(QueueSlot {
                    family,
                    index,
                    raw: Mutex::new(raw),
                });
            }
        }
        let core = |cap| {
            plan.route(cap)
                .map(|r| !matches!(r, Route::Extension { .. }))
        };
        let sync2 = core(Capability::Synchronization2).map(|core| {
            if core {
                Sync2::Core
            } else {
                Sync2::Khr(ash::khr::synchronization2::Device::new(instance, &device))
            }
        });
        let rendering = core(Capability::DynamicRendering).map(|core| {
            if core {
                Rendering::Core
            } else {
                Rendering::Khr(ash::khr::dynamic_rendering::Device::new(instance, &device))
            }
        });
        let l = &properties.limits;
        let allocations = AllocationCount::new(AllocationCount::DEFAULT_LIMIT);
        allocations.set_limit(l.max_memory_allocation_count);
        let id = NEXT_DEVICE.fetch_add(1, SeqCst);
        Ok(Self {
            shared: Arc::new(Shared {
                id,
                instance: instance.clone(),
                physical,
                raw: device,
                plan,
                sync2,
                rendering,
                swapchain: OnceLock::new(),
                memory,
                allocations,
                limits: Limits {
                    uniform_align: l.min_uniform_buffer_offset_alignment,
                    storage_align: l.min_storage_buffer_offset_alignment,
                    texel_align: l.min_texel_buffer_offset_alignment,
                    push_constants: l.max_push_constants_size,
                },
                registry: Registry::new(id),
                retired: Mutex::new(Retired::default()),
                epoch: AtomicU64::new(1),
                frames: AtomicU32::new(0),
                next_pass: AtomicU64::new(1),
                queues: slots,
                immediate: Mutex::new(Vec::new()),
            }),
        })
    }

    /// The ash device, for calls the layer doesn't wrap. Every one of them
    /// is `unsafe`, and the three rules are the caller's there: handles
    /// alive, nothing in flight changed, one thread per command buffer.
    #[must_use]
    pub fn raw(&self) -> &ash::Device {
        &self.shared.raw
    }

    #[must_use]
    pub fn instance(&self) -> &ash::Instance {
        &self.shared.instance
    }

    #[must_use]
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.shared.physical
    }

    /// The plan the device was created from.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.shared.plan
    }

    /// The device's heaps and memory types.
    #[must_use]
    pub fn memory(&self) -> &Memory {
        &self.shared.memory
    }

    /// The live `vkAllocateMemory` count against the device's limit.
    #[must_use]
    pub fn allocations(&self) -> &AllocationCount {
        &self.shared.allocations
    }

    /// Whether barriers go through `vkCmdPipelineBarrier2`.
    #[must_use]
    pub fn has_synchronization2(&self) -> bool {
        self.shared.sync2.is_some()
    }

    /// Whether passes go through `vkCmdBeginRendering` instead of render
    /// pass objects.
    #[must_use]
    pub fn has_dynamic_rendering(&self) -> bool {
        self.shared.rendering.is_some()
    }

    /// The layout to write wherever Vulkan takes one (descriptors, a
    /// pipeline's attachments): `layout` itself with `synchronization2`,
    /// else the 1.0 layout for `aspect` (see [`barrier`](crate::barrier)).
    #[must_use]
    pub fn layout(&self, layout: vk::ImageLayout, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
        self.shared.layout(layout, aspect)
    }

    /// Whether `handle` is live on this device.
    #[must_use]
    pub fn is_live(&self, handle: &impl Handle) -> bool {
        self.shared.registry.is_live(handle.id())
    }

    /// The queue `index` of `family`, as [`adopt`](Self::adopt) was told.
    ///
    /// # Errors
    ///
    /// When the device has no such queue.
    pub fn queue(&self, family: u32, index: u32) -> Result<Queue> {
        self.shared
            .queues
            .iter()
            .position(|q| q.family == family && q.index == index)
            .map(|index| Queue {
                shared: self.shared.clone(),
                index,
            })
            .ok_or(Error::NoQueue { family, index })
    }

    /// Destroys `handle` once the GPU is done with it: filed under the
    /// frame being recorded (the next one between frames), destroyed when
    /// that frame's fence has signalled. Every copy of it is stale from
    /// now on.
    ///
    /// # Panics
    ///
    /// When `handle` is not live on this device (retired before).
    pub fn retire<H: Handle>(&self, handle: H) {
        let dead = self
            .shared
            .registry
            .remove(handle.id())
            .unwrap_or_else(|| panic!("{} retired twice, or from another device", H::NAME));
        self.shared.file(dead);
    }

    /// `vkDeviceWaitIdle`, then destroys what was retired before the frame
    /// being recorded.
    ///
    /// # Errors
    ///
    /// When the device is lost.
    pub fn wait_idle(&self) -> Result<()> {
        let s = &*self.shared;
        let queues: Vec<_> = s.queues.iter().map(|q| lock(&q.raw)).collect();
        // SAFETY: every queue is locked, as vkDeviceWaitIdle requires.
        let waited = unsafe { s.raw.device_wait_idle() };
        drop(queues);
        waited?;
        // Without a frame ring nothing is being recorded but `run_now`'s,
        // which pins its epoch.
        let completed = if s.frames.load(SeqCst) == 0 {
            u64::MAX
        } else {
            s.epoch.load(SeqCst) - 1
        };
        s.collect(completed);
        Ok(())
    }

    /// A buffer with memory of its own.
    ///
    /// # Errors
    ///
    /// Out of memory, or no memory type fits.
    ///
    /// # Panics
    ///
    /// With `size` 0.
    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        let (raw, memory) = self.shared.buffer(desc.size, desc.usage, desc.memory, 0)?;
        let id = self
            .shared
            .registry
            .insert(Kind::Buffer, raw.as_raw(), memory.as_raw());
        Ok(Buffer {
            raw,
            id,
            size: desc.size,
            usage: desc.usage,
        })
    }

    /// An image with memory of its own.
    ///
    /// # Errors
    ///
    /// Out of memory, or no memory type fits.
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
        // SAFETY: a valid create info without pointers.
        let raw = unsafe { s.raw.create_image(&info, None)? };
        // SAFETY: `raw` was just created on this device.
        let req = unsafe { s.raw.get_image_memory_requirements(raw) };
        let memory = match s.allocate(req, desc.memory, 0) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused, unbound.
                unsafe { s.raw.destroy_image(raw, None) };
                return Err(e);
            }
        };
        // SAFETY: fresh memory of a type the image allows, of its size.
        if let Err(e) = unsafe { s.raw.bind_image_memory(raw, memory, 0) } {
            // SAFETY: unused.
            unsafe {
                s.destroy(Dead {
                    kind: Kind::Image,
                    raw: raw.as_raw(),
                    memory: memory.as_raw(),
                });
            };
            return Err(e.into());
        }
        let id = s
            .registry
            .insert(Kind::Image, raw.as_raw(), memory.as_raw());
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

    /// A view of a live image.
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// When the image is stale or the range runs past it.
    pub fn create_image_view(&self, desc: &ViewDesc) -> Result<ImageView> {
        let s = &*self.shared;
        let image = desc.image;
        s.check(&image);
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
        let raw = unsafe { s.raw.create_image_view(&info, None)? };
        let id = s.registry.insert(Kind::ImageView, raw.as_raw(), 0);
        Ok(ImageView {
            raw,
            id,
            image: image.id,
            format,
            extent: image.mip_extent(range.base_mip_level),
            samples: image.samples,
            range,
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
        assert!(
            info.p_next.is_null(),
            "sampler with a pNext chain: create it raw and adopt it"
        );
        // SAFETY: a create info without pointers.
        let raw = unsafe { self.shared.raw.create_sampler(info, None)? };
        Ok(self.register(raw))
    }

    /// A binary semaphore.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_semaphore(&self) -> Result<Semaphore> {
        // SAFETY: an empty create info.
        let raw = unsafe {
            self.shared
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
        };
        Ok(self.register(raw))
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
        let raw = unsafe { self.shared.raw.create_descriptor_set_layout(&info, None)? };
        Ok(self.register(raw))
    }

    /// A pipeline layout over live set layouts.
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// When a set layout is stale, or the push constants exceed the
    /// device's `maxPushConstantsSize`.
    pub fn create_pipeline_layout(
        &self,
        sets: &[DescriptorSetLayout],
        push: &[vk::PushConstantRange],
    ) -> Result<PipelineLayout> {
        let s = &*self.shared;
        for set in sets {
            s.check(set);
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
        let raw = unsafe { s.raw.create_pipeline_layout(&info, None)? };
        let id = s.registry.insert(Kind::PipelineLayout, raw.as_raw(), 0);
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
        assert_eq!(spirv.first(), Some(&0x0723_0203), "not SPIR-V");
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: valid SPIR-V (the caller's promise).
        let raw = unsafe { self.shared.raw.create_shader_module(&info, None)? };
        Ok(self.register(raw))
    }

    /// Takes over a handle the host created: from now on only
    /// [`retire`](Self::retire) destroys it.
    ///
    /// # Safety
    ///
    /// `raw` is a live handle of this device that nothing else destroys.
    pub unsafe fn adopt_handle<H: Simple>(&self, raw: H::Raw) -> H {
        if H::KIND == Kind::Swapchain {
            self.shared.swapchain.get_or_init(|| {
                ash::khr::swapchain::Device::new(&self.shared.instance, &self.shared.raw)
            });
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
        let id = self.shared.registry.insert(Kind::Pipeline, raw.as_raw(), 0);
        Pipeline {
            raw,
            id,
            bind_point,
        }
    }

    /// The images of an adopted swapchain, as `vkGetSwapchainImagesKHR`
    /// lists them. Retiring them destroys nothing (the swapchain owns
    /// them), but makes them stale: retire them with the swapchain.
    ///
    /// # Errors
    ///
    /// When the driver fails to list them.
    ///
    /// # Safety
    ///
    /// `format`, `extent` and `usage` are what the swapchain was created
    /// with.
    ///
    /// # Panics
    ///
    /// When `swapchain` is stale.
    pub unsafe fn swapchain_images(
        &self,
        swapchain: Swapchain,
        format: vk::Format,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
    ) -> Result<Vec<Image>> {
        let s = &*self.shared;
        s.check(&swapchain);
        let fns = s
            .swapchain
            .get()
            .expect("adopted swapchain without its loader");
        // SAFETY: a live swapchain of this device.
        let raws = unsafe { fns.get_swapchain_images(swapchain.raw)? };
        Ok(raws
            .into_iter()
            .map(|raw| Image {
                raw,
                id: s.registry.insert(Kind::SwapchainImage, raw.as_raw(), 0),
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
            .collect())
    }

    /// Records with `record`, submits to `queue` and waits: for uploads at
    /// load time, outside the frames. Handles retired meanwhile stay until
    /// it has finished.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub fn run_now<R>(
        &self,
        queue: &Queue,
        record: impl FnOnce(&mut Recording<'_>) -> R,
    ) -> Result<R> {
        let s = &*self.shared;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        let family = s.queues[queue.index].family;
        let mut immediate = lock(&s.immediate);
        let at = if let Some(at) = immediate.iter().position(|i| i.family == family) {
            at
        } else {
            immediate.push(s.immediate(family)?);
            immediate.len() - 1
        };
        let Immediate { pool, fence, .. } = immediate[at];
        // SAFETY: the pool is ours and locked; its last buffer completed
        // (waited below), or was never submitted.
        unsafe {
            s.raw
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        };
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: as above.
        let cmd = unsafe { s.raw.allocate_command_buffers(&info)?[0] };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a fresh buffer of the locked pool.
        unsafe { s.raw.begin_command_buffer(cmd, &begin)? };
        let pin = Pin::new(s);
        let mut recording = Recording::new(s, cmd, IMMEDIATE, None);
        let out = record(&mut recording);
        let cmd = recording.finish()?.raw;
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: the fence is ours, not in use (waited below every time).
        unsafe { s.raw.reset_fences(&[fence])? };
        {
            let q = lock(&s.queues[queue.index].raw);
            // SAFETY: a recorded buffer of this device, its queue locked.
            unsafe { s.raw.queue_submit(*q, &[submit], fence)? };
        }
        // SAFETY: the fence was just submitted.
        unsafe { s.raw.wait_for_fences(&[fence], true, u64::MAX)? };
        drop(pin);
        Ok(out)
    }

    fn register<H: Simple>(&self, raw: H::Raw) -> H {
        let id = self.shared.registry.insert(H::KIND, raw.as_raw(), 0);
        H::from_parts(raw, id)
    }
}

/// Holds back the retire queue from the epoch [`Device::run_now`] started
/// in until its submission has finished.
struct Pin<'a> {
    shared: &'a Shared,
    epoch: u64,
}

impl<'a> Pin<'a> {
    fn new(shared: &'a Shared) -> Self {
        let mut retired = lock(&shared.retired);
        let epoch = shared.epoch.load(SeqCst);
        retired.pin(epoch);
        Self { shared, epoch }
    }
}

impl Drop for Pin<'_> {
    fn drop(&mut self) {
        lock(&self.shared.retired).unpin(self.epoch);
    }
}

impl Queue {
    #[must_use]
    pub fn family(&self) -> u32 {
        self.shared.queues[self.index].family
    }

    /// Runs `f` with the raw queue locked, for calls the layer doesn't wrap
    /// (`vkQueuePresentKHR`).
    pub fn with_raw<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        f(*lock(&self.shared.queues[self.index].raw))
    }
}

impl Shared {
    /// Panics unless `handle` is live on this device.
    pub fn check<H: Handle>(&self, handle: &H) {
        assert!(
            self.registry.is_live(handle.id()),
            "{} used after it was retired, or on another device",
            H::NAME
        );
    }

    pub fn layout(&self, layout: vk::ImageLayout, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
        if self.sync2.is_some() {
            layout
        } else {
            crate::barrier::legacy_layout(layout, aspect)
        }
    }

    /// Files `dead` under the epoch being recorded. Read after it was
    /// marked dead: a recording that saw it live belongs to this epoch or
    /// an earlier one.
    pub fn file(&self, dead: Dead) {
        let mut retired = lock(&self.retired);
        let epoch = self.epoch.load(SeqCst);
        retired.push(epoch, dead);
    }

    /// Destroys what every epoch up to `completed` has finished with.
    pub fn collect(&self, completed: u64) {
        let dead = lock(&self.retired).take(completed);
        for d in dead {
            // SAFETY: retired, and its epoch has completed.
            unsafe { self.destroy(d) };
        }
    }

    /// # Safety
    ///
    /// Nothing on the GPU uses `dead` any more, and it is not destroyed
    /// otherwise.
    pub unsafe fn destroy(&self, dead: Dead) {
        let d = &self.raw;
        let raw = dead.raw;
        // SAFETY: the caller's promise; each raw value is of its kind.
        unsafe {
            match dead.kind {
                Kind::Buffer => d.destroy_buffer(vk::Buffer::from_raw(raw), None),
                Kind::Image => d.destroy_image(vk::Image::from_raw(raw), None),
                Kind::SwapchainImage => {}
                Kind::ImageView => d.destroy_image_view(vk::ImageView::from_raw(raw), None),
                Kind::Sampler => d.destroy_sampler(vk::Sampler::from_raw(raw), None),
                Kind::ShaderModule => {
                    d.destroy_shader_module(vk::ShaderModule::from_raw(raw), None);
                }
                Kind::PipelineLayout => {
                    d.destroy_pipeline_layout(vk::PipelineLayout::from_raw(raw), None);
                }
                Kind::Pipeline => d.destroy_pipeline(vk::Pipeline::from_raw(raw), None),
                Kind::PipelineCache => {
                    d.destroy_pipeline_cache(vk::PipelineCache::from_raw(raw), None);
                }
                Kind::DescriptorSetLayout => {
                    d.destroy_descriptor_set_layout(vk::DescriptorSetLayout::from_raw(raw), None);
                }
                Kind::DescriptorPool => {
                    d.destroy_descriptor_pool(vk::DescriptorPool::from_raw(raw), None);
                }
                Kind::RenderPass => d.destroy_render_pass(vk::RenderPass::from_raw(raw), None),
                Kind::Framebuffer => d.destroy_framebuffer(vk::Framebuffer::from_raw(raw), None),
                Kind::Semaphore => d.destroy_semaphore(vk::Semaphore::from_raw(raw), None),
                Kind::Fence => d.destroy_fence(vk::Fence::from_raw(raw), None),
                Kind::Event => d.destroy_event(vk::Event::from_raw(raw), None),
                Kind::QueryPool => d.destroy_query_pool(vk::QueryPool::from_raw(raw), None),
                Kind::Swapchain => {
                    let fns = self
                        .swapchain
                        .get()
                        .expect("adopted swapchain without its loader");
                    fns.destroy_swapchain(vk::SwapchainKHR::from_raw(raw), None);
                }
                Kind::Memory => {
                    d.free_memory(vk::DeviceMemory::from_raw(raw), None);
                    self.allocations.freed();
                }
            }
            if dead.memory != 0 {
                d.free_memory(vk::DeviceMemory::from_raw(dead.memory), None);
                self.allocations.freed();
            }
        }
    }

    /// `vkAllocateMemory` for `req`, trying the memory types for `usage`
    /// in order until one has room.
    /// `required`: memory property flags every type tried must have.
    pub fn allocate(
        &self,
        req: vk::MemoryRequirements,
        usage: Usage,
        required: u32,
    ) -> Result<vk::DeviceMemory> {
        let mut types = self.memory.types_for(req.memory_type_bits, usage, false);
        types.retain(|&t| self.memory.types[t as usize].has(required));
        if types.is_empty() {
            return Err(Error::NoMemoryType);
        }
        let mut last = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        for ty in types {
            if !self.allocations.has_room() {
                return Err(Error::AllocationLimit);
            }
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            // SAFETY: a type the resource allows, a valid size.
            match unsafe { self.raw.allocate_memory(&info, None) } {
                Ok(memory) => {
                    let _near_limit = self.allocations.allocated();
                    return Ok(memory);
                }
                Err(
                    e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                ) => last = e,
                Err(e) => return Err(e.into()),
            }
        }
        Err(last.into())
    }

    /// A buffer with its own memory bound, not yet registered.
    pub fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory: Usage,
        required: u32,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        assert!(size > 0, "empty buffer");
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid create info without pointers.
        let raw = unsafe { self.raw.create_buffer(&info, None)? };
        // SAFETY: `raw` was just created on this device.
        let req = unsafe { self.raw.get_buffer_memory_requirements(raw) };
        let mem = match self.allocate(req, memory, required) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused, unbound.
                unsafe { self.raw.destroy_buffer(raw, None) };
                return Err(e);
            }
        };
        // SAFETY: fresh memory of a type the buffer allows, of its size.
        if let Err(e) = unsafe { self.raw.bind_buffer_memory(raw, mem, 0) } {
            // SAFETY: unused.
            unsafe {
                self.destroy(Dead {
                    kind: Kind::Buffer,
                    raw: raw.as_raw(),
                    memory: mem.as_raw(),
                });
            };
            return Err(e.into());
        }
        Ok((raw, mem))
    }

    fn immediate(&self, family: u32) -> Result<Immediate> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(family);
        // SAFETY: a family the device has a queue of.
        let pool = unsafe { self.raw.create_command_pool(&info, None)? };
        // SAFETY: an empty create info.
        let fence = match unsafe { self.raw.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: unused.
                unsafe { self.raw.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        Ok(Immediate {
            family,
            pool,
            fence,
        })
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the last owner: no queue, frame ring or recording is
        // left, so after the wait nothing is in use.
        unsafe {
            let _ = self.raw.device_wait_idle();
            let mut dead = self
                .retired
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .drain();
            dead.extend(self.registry.drain());
            dead.sort_by_key(|d| d.kind.order());
            for d in dead {
                self.destroy(d);
            }
            for i in self
                .immediate
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .drain(..)
            {
                self.raw.destroy_command_pool(i.pool, None);
                self.raw.destroy_fence(i.fence, None);
            }
            self.raw.destroy_device(None);
        }
    }
}
