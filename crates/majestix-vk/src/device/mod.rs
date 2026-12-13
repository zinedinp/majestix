//! The device: its handles, the retire queue, memory, queues.
//!
//! - `create.rs`: the handles the layer makes and adopts.
//! - `submit.rs`: submissions outside the frames, waited for each on its
//!   own ([`Submission`]); what [`run_now`](Device::run_now) rests on.
//! - `immediate.rs`: blocking uploads at load time, through `run_now`.
//! - `host.rs`: the CPU reading and writing mapped buffers outside the
//!   frames.
//! - `route.rs`: how a command the plan granted is reached.
//! - `deps.rs`: which handles go stale with which.
//! - `debug.rs`: names for handles (`VK_EXT_debug_utils`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use ash::vk::{self, Handle as _};
use numerobis::vulkan::alloc::AllocationCount;
use numerobis::vulkan::{Capability, Memory, Plan};

use crate::base::Retired;
use crate::base::handle::{Handle, Id, Kind};
use crate::base::{Dead, Registry};
use crate::error::{Error, Result};
use crate::memory::{Allocator, Warning};

mod create;
pub(crate) mod debug;
mod host;
mod immediate;
mod query;
pub(crate) mod route;
mod submit;
mod upload;

use majestix_core::Deps;
pub(crate) use route::{Address, DrawCount, HostReset, Rendering, Sync2, Via};

pub use create::{Binding, BufferDesc, ImageDesc, ViewDesc};
pub(crate) use submit::{Batch, Wait};
pub use submit::{Submission, SubmitSync};
pub use upload::Uploads;
pub(crate) use upload::{check_image_upload, image_align};

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// The epoch of command buffers recorded outside the frames
/// ([`Device::submit`], [`Device::run_now`]): never a frame's, so they
/// can't be handed to [`Frame::submit`](crate::Frame::submit).
pub(crate) const IMMEDIATE: u64 = u64::MAX;

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The device a pipeline cache was made for, as its header names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheId {
    pub vendor: u32,
    pub device: u32,
    pub uuid: [u8; vk::UUID_SIZE],
}

impl CacheId {
    /// Whether `data` starts with a version-one header naming this device
    /// (fields least significant byte first, whatever the host's order).
    pub fn matches(&self, data: &[u8]) -> bool {
        let word = |at: usize| {
            data.get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let size = word(0).map_or(0, |s| s as usize);
        size >= 32
            && data.len() >= size
            && word(4) == u32::try_from(vk::PipelineCacheHeaderVersion::ONE.as_raw()).ok()
            && word(8) == Some(self.vendor)
            && word(12) == Some(self.device)
            && data.get(16..32) == Some(&self.uuid[..])
    }
}

/// The envelope a pipeline cache's data travels to the host and back in.
/// Vulkan's header gives its own length only, not the driver's part after
/// it: a file cut short, run on, or damaged on disk would reach the driver
/// as it is. The envelope's length and checksum keep it out.
///
/// `MXVC`, the version, the length of what follows, its FNV-1a (64 bits),
/// then Vulkan's data; numbers least significant byte first.
pub(crate) mod envelope {
    const MAGIC: &[u8; 4] = b"MXVC";
    const VERSION: u32 = 1;
    /// The bytes before Vulkan's data.
    pub const HEAD: usize = 24;

    /// `data` in its envelope.
    pub fn seal(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEAD + data.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&fnv(data).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    /// What `sealed` carries, when it is whole; `None` for anything else.
    pub fn open(sealed: &[u8]) -> Option<&[u8]> {
        let (head, data) = sealed.split_at_checked(HEAD)?;
        let word = |at: usize| -> Option<u64> {
            Some(u64::from_le_bytes(head.get(at..at + 8)?.try_into().ok()?))
        };
        let version = u32::from_le_bytes(head.get(4..8)?.try_into().ok()?);
        (head.get(..4)? == MAGIC
            && version == VERSION
            && word(8)? == data.len() as u64
            && word(16)? == fnv(data))
        .then_some(data)
    }

    fn fnv(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }
}

/// The limits the layer checks against or aligns to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub uniform_align: u64,
    pub storage_align: u64,
    pub texel_align: u64,
    pub push_constants: u32,
    pub uniform_range: u32,
    pub storage_range: u32,
    pub timestamp_period: f32,
    /// `nonCoherentAtomSize`: what flushes and invalidates align to.
    pub atom: u64,
    /// `maxMemoryAllocationSize` (Vulkan 1.1): the largest single
    /// `vkAllocateMemory`; `u64::MAX` where the device doesn't say.
    pub max_allocation: u64,
    /// `maxBufferSize` (Vulkan 1.3); `u64::MAX` where the device doesn't
    /// say.
    pub max_buffer: u64,
    /// `maxImageDimension2D`.
    pub max_image_2d: u32,
}

impl Limits {
    fn new(l: &vk::PhysicalDeviceLimits, max_allocation: u64, max_buffer: u64) -> Self {
        Self {
            uniform_align: l.min_uniform_buffer_offset_alignment,
            storage_align: l.min_storage_buffer_offset_alignment,
            texel_align: l.min_texel_buffer_offset_alignment,
            push_constants: l.max_push_constants_size,
            uniform_range: l.max_uniform_buffer_range,
            storage_range: l.max_storage_buffer_range,
            timestamp_period: l.timestamp_period,
            atom: l.non_coherent_atom_size.max(1),
            max_allocation,
            max_buffer,
            max_image_2d: l.max_image_dimension2_d,
        }
    }
}

/// `maxMemoryAllocationSize` and `maxBufferSize`, `u64::MAX` for each the
/// device doesn't report (`vkGetPhysicalDeviceProperties2` is core 1.1,
/// its entry point null on a 1.0 instance; `maxBufferSize` came in 1.3).
///
/// # Safety
///
/// `physical` belongs to `instance`.
unsafe fn size_limits(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    plan: &Plan,
) -> (u64, u64) {
    use numerobis::vulkan::ApiVersion;
    if plan.app < ApiVersion::V1_1 || plan.api < ApiVersion::V1_1 {
        return (u64::MAX, u64::MAX);
    }
    let four = plan.app >= ApiVersion::V1_3 && plan.api >= ApiVersion::V1_3;
    let mut three = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut three);
    if four {
        props = props.push_next(&mut m4);
    }
    // SAFETY: a 1.1 instance and device (checked above), `physical` of it
    // (the caller's promise); the chain holds only core structs of the
    // versions both speak.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    let known = |v: u64| if v == 0 { u64::MAX } else { v };
    let max_buffer = if four {
        known(m4.max_buffer_size)
    } else {
        u64::MAX
    };
    (known(three.max_memory_allocation_size), max_buffer)
}

struct QueueSlot {
    family: u32,
    index: u32,
    raw: Mutex<vk::Queue>,
    /// `timestampValidBits` of its family.
    timestamp_bits: u32,
}

pub(crate) struct Shared {
    pub id: u32,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub plan: Plan,
    pub sync2: Option<Sync2>,
    pub rendering: Option<Rendering>,
    pub draw_count: Option<DrawCount>,
    pub host_reset: Option<HostReset>,
    /// `vkGetBufferDeviceAddress`, where `bufferDeviceAddress` is on.
    pub address: Option<Address>,
    swapchain: OnceLock<Arc<ash::khr::swapchain::Device>>,
    /// `VK_EXT_debug_utils`, once the host turns it on.
    pub debug: OnceLock<ash::ext::debug_utils::Device>,
    /// Held across the host calls externally synchronized on a handle
    /// the layer has handed out: naming one, and acquire and present on
    /// the semaphores [`Acquired`](crate::Acquired) shows.
    pub external: Mutex<()>,
    pub allocator: Allocator,
    /// The staging ring uploads inside recordings and batches bump into.
    pub scratch: Mutex<crate::memory::Scratch>,
    pub limits: Limits,
    /// What a pipeline cache's header has to name to be this device's.
    pub cache_id: CacheId,
    pub registry: Registry,
    retired: Mutex<Retired>,
    deps: Mutex<Deps>,
    any_deps: AtomicBool,
    /// The bindings of the set layouts the layer made.
    pub layouts: Mutex<HashMap<Id, Arc<[Binding]>>>,
    /// The pools descriptor sets come from, newest last.
    pub descriptor_pools: Mutex<Vec<crate::render::descriptor::PoolState>>,
    /// The epoch (frame) being recorded, or the next one between frames.
    /// Starts at 1.
    pub epoch: AtomicU64,
    /// Every epoch up to this one has finished on the GPU (0 before the
    /// first): what the last collect could free.
    pub completed: AtomicU64,
    /// The frame ring's slot count, 0 while there is none.
    pub frames: AtomicU32,
    /// For [`Pass`](crate::Pass) and [`Target`](crate::Target) matching.
    pub next_pass: AtomicU64,
    /// What the backend traits made once and reuse.
    pub neutral: crate::backend::Caches,
    queues: Vec<QueueSlot>,
    /// Submissions outside the frames, in flight or done, and the command
    /// pools and fences they recycle.
    pub submissions: Mutex<submit::Submissions>,
    /// The device is lost: every call that reaches the GPU fails.
    lost: AtomicBool,
    /// How long the layer's own waits take at most, in nanoseconds
    /// (`u64::MAX`: for ever); [`Device::set_wait_timeout`].
    wait_ns: AtomicU64,
    /// The global priority `vkCreateDevice` took, where one was asked for.
    priority: OnceLock<numerobis::vulkan::GlobalPriority>,
    /// What has to outlive the device (its instance, the surfaces it
    /// presents to): dropped after it is destroyed.
    owners: Mutex<Vec<Owner>>,
    /// What has to outlive the handles retired up to an epoch (a surface
    /// whose last swapchain was retired): dropped once that epoch's
    /// handles are destroyed.
    parked: Mutex<Vec<(u64, Owner)>>,
}

/// Something a device keeps alive for its handles.
type Owner = Arc<dyn std::any::Any + Send + Sync>;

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

impl Device {
    /// Keeps `owner` alive until the device is destroyed: its instance, a
    /// surface its swapchains present to.
    pub(crate) fn keep(&self, owner: Owner) {
        lock(&self.shared.owners).push(owner);
    }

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
        let (properties, memory, families) = unsafe {
            (
                instance.get_physical_device_properties(physical),
                instance.get_physical_device_memory_properties(physical),
                instance.get_physical_device_queue_family_properties(physical),
            )
        };
        // SAFETY: ash's struct is the C `VkPhysicalDeviceMemoryProperties`,
        // filled by the driver.
        let memory = unsafe { Memory::from_properties(std::ptr::from_ref(&memory).cast()) }
            .ok_or(Error::NoMemoryType)?;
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
                    timestamp_bits: families[family as usize].timestamp_valid_bits,
                });
            }
        }
        let sync2 = Via::of(&plan, Capability::Synchronization2, || {
            ash::khr::synchronization2::Device::new(instance, &device)
        });
        let rendering = Via::of(&plan, Capability::DynamicRendering, || {
            ash::khr::dynamic_rendering::Device::new(instance, &device)
        });
        let draw_count = Via::of(&plan, Capability::DrawIndirectCount, || {
            ash::khr::draw_indirect_count::Device::new(instance, &device)
        });
        let host_reset = Via::of(&plan, Capability::HostQueryReset, || {
            ash::ext::host_query_reset::Device::new(instance, &device)
        });
        let address = Via::of(&plan, Capability::BufferDeviceAddress, || {
            ash::khr::buffer_device_address::Device::new(instance, &device)
        });
        let l = &properties.limits;
        // SAFETY: `physical` belongs to `instance` (the caller's promise).
        let (max_allocation, max_buffer) = unsafe { size_limits(instance, physical, &plan) };
        let allocator = Allocator::new(
            memory,
            &plan,
            l.max_memory_allocation_count,
            l.buffer_image_granularity,
            max_allocation,
        );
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
                draw_count,
                host_reset,
                address,
                swapchain: OnceLock::new(),
                debug: OnceLock::new(),
                external: Mutex::new(()),
                allocator,
                scratch: Mutex::new(crate::memory::Scratch::default()),
                limits: Limits::new(l, max_allocation, max_buffer),
                cache_id: CacheId {
                    vendor: properties.vendor_id,
                    device: properties.device_id,
                    uuid: properties.pipeline_cache_uuid,
                },
                registry: Registry::new(id),
                retired: Mutex::new(Retired::default()),
                deps: Mutex::new(Deps::default()),
                any_deps: AtomicBool::new(false),
                layouts: Mutex::new(HashMap::new()),
                descriptor_pools: Mutex::new(Vec::new()),
                epoch: AtomicU64::new(1),
                completed: AtomicU64::new(0),
                frames: AtomicU32::new(0),
                next_pass: AtomicU64::new(1),
                neutral: crate::backend::Caches::default(),
                queues: slots,
                submissions: Mutex::new(submit::Submissions::default()),
                lost: AtomicBool::new(false),
                wait_ns: AtomicU64::new(u64::MAX),
                priority: OnceLock::new(),
                owners: Mutex::new(Vec::new()),
                parked: Mutex::new(Vec::new()),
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

    /// What the device does with `format` (`vkGetPhysicalDeviceFormatProperties`).
    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        let s = &*self.shared;
        // SAFETY: the instance's own physical device (`adopt`'s promise).
        unsafe {
            s.instance
                .get_physical_device_format_properties(s.physical, format)
        }
    }

    /// The first of numerobis's depth formats for `wish` the device
    /// attaches (and samples, where asked) with optimal tiling, by
    /// majestix-core's name.
    #[must_use]
    pub fn depth_format(
        &self,
        wish: numerobis::vulkan::format::Depth,
    ) -> Option<majestix_core::desc::Format> {
        let optimal = |raw: u32| {
            i32::try_from(raw).map_or(0, |raw| {
                self.format_properties(vk::Format::from_raw(raw))
                    .optimal_tiling_features
                    .as_raw()
            })
        };
        let raw = numerobis::vulkan::format::depth(wish, optimal)?;
        crate::format::to_desc(vk::Format::from_raw(i32::try_from(raw).ok()?))
    }

    /// The plan the device was created from.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.shared.plan
    }

    /// The device's heaps and memory types.
    #[must_use]
    pub fn memory(&self) -> &Memory {
        self.shared.allocator.memory()
    }

    /// How uploads reach the device's memory, decided once: zero-copy on a
    /// GPU that shares system RAM, straight into VRAM the CPU maps whole,
    /// or through a staging copy.
    #[must_use]
    pub fn upload_path(&self) -> numerobis::pci::bar::UploadPath {
        self.shared.allocator.path
    }

    /// The live `vkAllocateMemory` count against the device's limit.
    #[must_use]
    pub fn allocations(&self) -> &AllocationCount {
        &self.shared.allocator.count
    }

    /// The memory blocks live: shared ones, and dedicated ones (a resource
    /// of more than half a block).
    #[must_use]
    pub fn memory_blocks(&self) -> (usize, usize) {
        self.shared.allocator.blocks()
    }

    /// Frees the empty blocks kept for the next allocation (one per
    /// memory type at most, and none under a policy with a cap or past a
    /// heap's budget): after a level is unloaded, say, to give the memory
    /// back now.
    pub fn trim_memory(&self) {
        // The staging chunks nothing uses go to the retire queue, their
        // memory with them once collected.
        self.shared.trim_scratch();
        self.shared.collect_done();
        self.shared.allocator.release_spares(&self.shared.raw, None);
    }

    /// The staging chunks live (uploads inside recordings), for tests.
    #[doc(hidden)]
    #[must_use]
    pub fn staging_chunks(&self) -> usize {
        self.shared.scratch_chunks()
    }

    /// The GPU address of `buffer` (`vkGetBufferDeviceAddress`), for a
    /// shader to reach it through a pointer: `None` unless it was made
    /// with `SHADER_DEVICE_ADDRESS`, which needs
    /// [`Capability::BufferDeviceAddress`].
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] when `buffer` was retired.
    pub fn buffer_address(&self, buffer: crate::Buffer) -> crate::Result<Option<u64>> {
        let s = &*self.shared;
        s.try_check(&buffer)?;
        let Some(via) = &s.address else {
            return Ok(None);
        };
        if !s.allocator.device_address
            || !buffer
                .usage
                .contains(ash::vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        {
            return Ok(None);
        }
        let info = ash::vk::BufferDeviceAddressInfo::default().buffer(buffer.raw);
        // SAFETY: a live buffer of this device with the usage, whose memory
        // was allocated with DEVICE_ADDRESS; the entry point of the route
        // the plan granted.
        Ok(Some(unsafe {
            match via {
                Via::Core => s.raw.get_buffer_device_address(&info),
                Via::Ext(f) => f.get_buffer_device_address(&info),
            }
        }))
    }

    /// What the process may still allocate in the device's own memory,
    /// and has allocated there: the device-local heaps' budgets summed
    /// (`VK_EXT_memory_budget`, read again when a second old, this
    /// device's allocations since counted in). `None` without it.
    #[must_use]
    pub fn memory_budget(&self) -> Option<majestix_core::backend::Budget> {
        let s = &*self.shared;
        let (available, used) = s.allocator.device_budget(&s.instance, s.physical)?;
        Some(majestix_core::backend::Budget {
            available,
            used: Some(used),
        })
    }

    /// The heaps with what the process may allocate and has allocated
    /// in each (`VK_EXT_memory_budget`, read again when a second old;
    /// `None` without it), for an F3 line or a log.
    #[must_use]
    pub fn heaps(&self) -> Vec<numerobis::vulkan::memory::Heap> {
        let s = &*self.shared;
        s.allocator.heaps(&s.instance, s.physical)
    }

    /// The global priority its queues got on the GPU
    /// ([`DeviceDesc::global_priority`](crate::instance::DeviceDesc::global_priority));
    /// `None` for the driver's default.
    #[must_use]
    pub fn global_priority(&self) -> Option<numerobis::vulkan::GlobalPriority> {
        self.shared.priority.get().copied()
    }

    pub(crate) fn set_granted_priority(&self, granted: Option<numerobis::vulkan::GlobalPriority>) {
        if let Some(p) = granted {
            let _ = self.shared.priority.set(p);
        }
    }

    /// `maxBufferSize` (Vulkan 1.3): no buffer is larger. `None` where the
    /// device doesn't say.
    #[must_use]
    pub fn max_buffer_size(&self) -> Option<u64> {
        Some(self.shared.limits.max_buffer).filter(|&m| m != u64::MAX)
    }

    /// `maxMemoryAllocationSize` (Vulkan 1.1): no buffer or image is
    /// larger, and no memory block. `None` where the device doesn't say.
    #[must_use]
    pub fn max_allocation_size(&self) -> Option<u64> {
        Some(self.shared.limits.max_allocation).filter(|&m| m != u64::MAX)
    }

    /// How long the waits the layer makes itself may take: those of
    /// [`run_now`](Self::run_now) (and so of `create_buffer_zeroed`,
    /// `create_buffer_init`, `upload_image(s)` and `update_image`), and a
    /// submission's wait on an earlier one it can't order on the GPU.
    /// Past it they fail with [`Error::Timeout`] (the work may still
    /// finish). `None`, the default, waits for ever.
    pub fn set_wait_timeout(&self, timeout: Option<Duration>) {
        let ns = timeout.map_or(u64::MAX, |t| {
            u64::try_from(t.as_nanos()).unwrap_or(u64::MAX)
        });
        self.shared.wait_ns.store(ns, SeqCst);
    }

    /// What [`set_wait_timeout`](Self::set_wait_timeout) set.
    #[must_use]
    pub fn wait_timeout(&self) -> Option<Duration> {
        self.shared.wait_timeout()
    }

    /// How much device-local memory the device may take, and what an
    /// allocation past that does; for allocations from now on.
    pub fn set_memory_policy(&self, policy: crate::memory::MemoryPolicy) {
        self.shared.allocator.set_policy(policy);
    }

    #[must_use]
    pub fn memory_policy(&self) -> crate::memory::MemoryPolicy {
        self.shared.allocator.policy()
    }

    /// The bytes this device holds in `vkAllocateMemory` blocks, per heap
    /// (index as in [`memory`](Self::memory)): what a cap without
    /// `VK_EXT_memory_budget` counts.
    #[must_use]
    pub fn memory_used(&self) -> Vec<u64> {
        self.shared.allocator.used()
    }

    /// The descriptor pools live: they grow by one when the others are
    /// full, and go once their sets are freed (but for the newest).
    #[must_use]
    pub fn descriptor_pools(&self) -> usize {
        lock(&self.shared.descriptor_pools).len()
    }

    /// Where [`Warning`]s go (to stderr until this is called): nearing
    /// `maxMemoryAllocationCount`, VRAM past its budget. Each is said once
    /// until its cause went away.
    pub fn on_warning(&self, hook: impl Fn(Warning) + Send + Sync + 'static) {
        self.shared.allocator.set_hook(Box::new(hook));
    }

    /// Nanoseconds per timestamp tick (`timestampPeriod`).
    #[must_use]
    pub fn timestamp_period(&self) -> f32 {
        self.shared.limits.timestamp_period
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

    /// Whether draws can take their count from a buffer
    /// ([`InPass::draw_indexed_indirect_count`](crate::InPass::draw_indexed_indirect_count)).
    #[must_use]
    pub fn has_draw_indirect_count(&self) -> bool {
        self.shared.draw_count.is_some()
    }

    /// The layout to write wherever Vulkan takes one (descriptors, a
    /// pipeline's attachments): `layout` itself with `synchronization2`,
    /// else the 1.0 layout for `aspect` (see [`barrier`](crate::sync::barrier)).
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
    /// now on, and so is what depends on it: a swapchain's images, the
    /// descriptor sets that name it.
    ///
    /// `false` when it was stale already (retired before, with something
    /// it depends on, or of another device): nothing happens then.
    pub fn retire<H: Handle>(&self, handle: H) -> bool {
        self.shared.retire_id(handle.id())
    }

    /// The epoch being recorded (the frame number), or the next one
    /// between frames: what a [`retire`](Self::retire) now is filed under.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.shared.epoch.load(SeqCst)
    }

    /// Every epoch up to this one has finished on the GPU. Moves on when a
    /// frame begins and at [`wait_idle`](Self::wait_idle).
    #[must_use]
    pub fn completed(&self) -> u64 {
        self.shared.completed.load(SeqCst)
    }

    /// Whether the GPU is done with what was in use at `epoch`: what the
    /// host filed under it (a range it freed, a list of its own) may be
    /// reused. Without a frame ring only [`run_now`](Self::run_now)
    /// records, which waits, so only a recording still running holds an
    /// epoch back.
    #[must_use]
    pub fn finished(&self, epoch: u64) -> bool {
        self.shared.finished(epoch)
    }

    /// `vkDeviceWaitIdle`, then destroys what was retired before the frame
    /// being recorded.
    ///
    /// # Errors
    ///
    /// When the device is lost.
    pub fn wait_idle(&self) -> Result<()> {
        let s = &*self.shared;
        s.alive()?;
        let queues: Vec<_> = s.queues.iter().map(|q| lock(&q.raw)).collect();
        // SAFETY: every queue is locked, as vkDeviceWaitIdle requires.
        let waited = unsafe { s.raw.device_wait_idle() };
        drop(queues);
        waited.map_err(|e| s.note(e))?;
        // Every submission has finished: their pins go.
        s.poll_submissions();
        // Without a frame ring nothing is being recorded but submissions,
        // which pin their epoch while they are.
        let completed = if s.frames.load(SeqCst) == 0 {
            u64::MAX
        } else {
            s.epoch.load(SeqCst) - 1
        };
        s.collect(completed);
        Ok(())
    }

    /// Destroys what the GPU is done with, without waiting: looks at every
    /// [`Submission`] in flight (a fence status each), then frees what was
    /// retired before those that finished, and before the last finished
    /// frame. The frame ring does this in [`Frames::begin`](crate::Frames::begin)
    /// already; a device that only submits calls it now and then (each
    /// [`Submission::wait`] does too).
    pub fn collect(&self) {
        let s = &*self.shared;
        s.poll_submissions();
        s.collect_done();
    }

    /// Whether the device is lost: every call that reaches the GPU fails
    /// with [`Error::DeviceLost`] from now on. Drop every clone (and its
    /// frames, presenters, mapped buffers) and make a new device; see
    /// [`strong_count`](Self::strong_count).
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.shared.lost.load(SeqCst)
    }

    /// Treats the device as lost from now on, as if the driver had said so:
    /// for a host that learnt of the loss another way (a watchdog, another
    /// API on the same GPU), and to test the way back without crashing a
    /// GPU. Nothing is destroyed until the last clone goes.
    pub fn mark_lost(&self) {
        self.shared.lost.store(true, SeqCst);
    }

    /// How many owners keep the `VkDevice` alive: its clones, and the
    /// queues, frame rings, presenters, mapped buffers and submissions made
    /// from it. The `VkDevice` goes when this reaches 0, so after a loss a
    /// count above 1 names something the host still holds.
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.shared)
    }
}

/// Holds back the retire queue from the epoch it was made in: what is
/// retired from then on stays until it is dropped.
pub(crate) struct Pin<'a> {
    shared: &'a Shared,
    epoch: u64,
}

impl<'a> Pin<'a> {
    pub fn new(shared: &'a Shared) -> Self {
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

impl Device {
    /// The first queue the device was made with: where neutral code's
    /// submissions go.
    pub(crate) fn first_queue(&self) -> Option<Queue> {
        (!self.shared.queues.is_empty()).then(|| Queue {
            shared: self.shared.clone(),
            index: 0,
        })
    }
}

impl Queue {
    #[must_use]
    pub fn family(&self) -> u32 {
        self.shared.queues[self.index].family
    }

    /// Runs `f` with the raw queue locked, for calls the layer doesn't wrap.
    pub fn with_raw<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        f(*lock(&self.shared.queues[self.index].raw))
    }
}

impl Shared {
    /// Panics unless `handle` is live on this device.
    pub fn check<H: Handle>(&self, handle: &H) {
        assert!(
            self.registry.is_live(handle.id()),
            "{} used after it (or a handle it names) was retired, or on another device",
            H::NAME
        );
    }

    /// [`check`](Self::check) as an error.
    pub fn try_check<H: Handle>(&self, handle: &H) -> Result<()> {
        if self.registry.is_live(handle.id()) {
            Ok(())
        } else {
            Err(Error::Stale(H::NAME))
        }
    }

    /// [`Error::DeviceLost`] once the device is lost.
    pub fn alive(&self) -> Result<()> {
        if self.lost.load(SeqCst) {
            Err(Error::DeviceLost)
        } else {
            Ok(())
        }
    }

    /// [`Device::set_wait_timeout`]'s bound; `None` for ever.
    pub fn wait_timeout(&self) -> Option<Duration> {
        match self.wait_ns.load(SeqCst) {
            u64::MAX => None,
            ns => Some(Duration::from_nanos(ns)),
        }
    }

    /// A wait as long as [`wait_timeout`](Self::wait_timeout) allows.
    pub fn wait_bound(&self) -> Duration {
        self.wait_timeout().unwrap_or(Duration::MAX)
    }

    /// The layer's error for `e`, marking the device lost on
    /// `ERROR_DEVICE_LOST`.
    pub fn note(&self, e: vk::Result) -> Error {
        let e = Error::from(e);
        if e == Error::DeviceLost {
            self.lost.store(true, SeqCst);
        }
        e
    }

    /// `r` in the layer's error, through [`note`](Self::note): every
    /// Vulkan call goes through here, so a lost device is never missed.
    pub fn vk<T>(&self, r: ash::prelude::VkResult<T>) -> Result<T> {
        r.map_err(|e| self.note(e))
    }

    /// Makes this device's frame ring one of `count` slots. Under the
    /// retire queue's lock, as submissions read whether there is a ring
    /// (and move the epoch on when there isn't) under it.
    pub fn claim_frames(&self, count: u32) -> Result<()> {
        let _retired = lock(&self.retired);
        self.frames
            .compare_exchange(0, count, SeqCst, SeqCst)
            .map(|_| ())
            .map_err(|_| Error::FramesTaken)
    }

    /// The frame ring is gone.
    pub fn release_frames(&self) {
        let _retired = lock(&self.retired);
        self.frames.store(0, SeqCst);
    }

    /// Pins the epoch being recorded for a submission, and returns it:
    /// what is retired from now on stays until [`unpin`](Self::unpin).
    /// Without a frame ring nothing else moves the epoch on, so this does:
    /// what is retired after the submission began is filed under the next
    /// epoch, which the submissions after it pin, and goes as soon as those
    /// before have finished.
    pub fn pin_submission(&self) -> u64 {
        let mut retired = lock(&self.retired);
        let epoch = self.epoch.load(SeqCst);
        retired.pin(epoch);
        if self.frames.load(SeqCst) == 0 {
            self.epoch.store(epoch + 1, SeqCst);
        }
        epoch
    }

    /// Releases a pin of [`pin_submission`](Self::pin_submission).
    pub fn unpin(&self, epoch: u64) {
        lock(&self.retired).unpin(epoch);
    }

    /// Keeps `owner` alive until what was retired up to now is destroyed.
    pub fn park(&self, owner: Owner) {
        let epoch = self.epoch.load(SeqCst);
        lock(&self.parked).push((epoch, owner));
    }

    pub fn layout(&self, layout: vk::ImageLayout, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
        if self.sync2.is_some() {
            layout
        } else {
            crate::sync::barrier::legacy_layout(layout, aspect)
        }
    }

    /// The swapchain functions, loaded the first time.
    pub fn swapchain_fns(&self) -> Arc<ash::khr::swapchain::Device> {
        self.swapchain
            .get_or_init(|| Arc::new(ash::khr::swapchain::Device::new(&self.instance, &self.raw)))
            .clone()
    }

    /// Files `dead` under the epoch being recorded. Read after it was
    /// marked dead: a recording that saw it live belongs to this epoch or
    /// an earlier one.
    pub fn file(&self, dead: Dead) {
        let mut retired = lock(&self.retired);
        let epoch = self.epoch.load(SeqCst);
        retired.push(epoch, dead);
    }

    /// Marks `id` dead and files it, with everything that depends on it;
    /// `false` when it was stale already.
    pub fn retire_id(&self, id: Id) -> bool {
        let Some(dead) = self.registry.remove(id) else {
            return false;
        };
        if dead.kind == Kind::DescriptorSetLayout {
            lock(&self.layouts).remove(&id);
        }
        self.file(dead);
        if self.any_deps.load(SeqCst) {
            let mut deps = lock(&self.deps);
            deps.detach(id);
            let mut stack = deps.children.remove(&id).unwrap_or_default();
            while let Some(child) = stack.pop() {
                deps.detach(child);
                if let Some(dead) = self.registry.remove(child) {
                    self.file(dead);
                }
                stack.extend(deps.children.remove(&child).unwrap_or_default());
            }
        }
        true
    }

    /// Makes `child` go stale with each of `parents`. `false` when one of
    /// them is stale already (nothing is recorded then). Checked under the
    /// same lock retiring takes, so a parent retired meanwhile takes the
    /// child with it.
    pub fn depend(&self, child: Id, parents: &[Id]) -> bool {
        let mut deps = lock(&self.deps);
        if !parents.iter().all(|&p| self.registry.is_live(p)) {
            return false;
        }
        self.any_deps.store(true, SeqCst);
        for &p in parents {
            deps.children.entry(p).or_default().push(child);
        }
        deps.parents
            .entry(child)
            .or_default()
            .extend_from_slice(parents);
        true
    }

    /// Destroys what every epoch up to `completed` has finished with.
    pub fn collect(&self, completed: u64) {
        self.collect_with(|_| completed);
    }

    /// Destroys what has finished by what is known now: without a frame
    /// ring everything no submission pins, with one what its last begun
    /// frame found finished. Whether there is a ring is read under the
    /// retire queue's lock, which a new ring takes too.
    pub fn collect_done(&self) {
        self.collect_with(|frames| {
            if frames == 0 {
                u64::MAX
            } else {
                self.completed.load(SeqCst)
            }
        });
    }

    fn collect_with(&self, completed: impl FnOnce(u32) -> u64) {
        let (dead, taken) = {
            let mut retired = lock(&self.retired);
            let completed = completed(self.frames.load(SeqCst));
            (retired.take(completed), retired.limit(completed))
        };
        // Past the epoch being recorded is nothing finished.
        let limit = taken.min(self.epoch.load(SeqCst).saturating_sub(1));
        self.completed.fetch_max(limit, SeqCst);
        for d in dead {
            // SAFETY: retired, and its epoch has completed.
            unsafe { self.destroy(d) };
        }
        // What the destroyed handles needed (a surface) goes after them.
        let released: Vec<Owner> = {
            let mut parked = lock(&self.parked);
            if parked.is_empty() {
                return;
            }
            let (go, stay) = std::mem::take(&mut *parked)
                .into_iter()
                .partition(|&(epoch, _)| epoch <= taken);
            *parked = stay;
            go.into_iter().map(|(_, owner)| owner).collect()
        };
        drop(released);
    }

    /// See [`Device::finished`].
    /// Whether what used something at `epoch` is done, submissions that
    /// pin it included: what the retire queue would collect now.
    pub fn released(&self, epoch: u64) -> bool {
        let retired = lock(&self.retired);
        let completed = if self.frames.load(SeqCst) == 0 {
            u64::MAX
        } else {
            self.completed.load(SeqCst)
        };
        retired.limit(completed) >= epoch
    }

    pub fn finished(&self, epoch: u64) -> bool {
        if self.frames.load(SeqCst) == 0 {
            lock(&self.retired).limit(u64::MAX) >= epoch
        } else {
            epoch <= self.completed.load(SeqCst)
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
                // A swapchain's; memory the owner below frees.
                Kind::SwapchainImage | Kind::Memory => {}
                Kind::ImageView => d.destroy_image_view(vk::ImageView::from_raw(raw), None),
                Kind::BufferView => d.destroy_buffer_view(vk::BufferView::from_raw(raw), None),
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
                Kind::DescriptorSet => {
                    // The pool is externally synchronized: freed under the
                    // lock that allocates from it.
                    let mut pools = lock(&self.descriptor_pools);
                    crate::render::descriptor::free_set(
                        d,
                        &mut pools,
                        vk::DescriptorPool::from_raw(dead.owner),
                        vk::DescriptorSet::from_raw(raw),
                    );
                    return;
                }
                Kind::RenderPass => d.destroy_render_pass(vk::RenderPass::from_raw(raw), None),
                Kind::Framebuffer => d.destroy_framebuffer(vk::Framebuffer::from_raw(raw), None),
                Kind::Semaphore => d.destroy_semaphore(vk::Semaphore::from_raw(raw), None),
                Kind::Fence => d.destroy_fence(vk::Fence::from_raw(raw), None),
                Kind::Event => d.destroy_event(vk::Event::from_raw(raw), None),
                Kind::QueryPool => d.destroy_query_pool(vk::QueryPool::from_raw(raw), None),
                Kind::Swapchain => {
                    self.swapchain_fns()
                        .destroy_swapchain(vk::SwapchainKHR::from_raw(raw), None);
                }
            }
            if dead.owner != 0 {
                self.allocator.free(d, dead.owner, dead.offset);
            }
        }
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
            let submissions = self
                .submissions
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            submissions.destroy(&self.raw);
            for pool in self
                .descriptor_pools
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .drain(..)
            {
                self.raw.destroy_descriptor_pool(pool.raw, None);
            }
            let raw = self.raw.clone();
            self.allocator.drain(&raw);
            self.raw.destroy_device(None);
        }
        // Surfaces after the swapchains on them, which went with the device.
        self.parked
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheId, envelope};

    #[test]
    fn the_envelope_keeps_out_what_isnt_whole() {
        let data: Vec<u8> = (0..=255).collect();
        let sealed = envelope::seal(&data);
        assert_eq!(sealed.len(), envelope::HEAD + data.len());
        assert_eq!(envelope::open(&sealed), Some(&data[..]));
        assert_eq!(envelope::open(&envelope::seal(&[])), Some(&[][..]));

        assert_eq!(envelope::open(&[]), None);
        assert_eq!(
            envelope::open(&sealed[..sealed.len() - 1]),
            None,
            "cut short"
        );
        let mut longer = sealed.clone();
        longer.push(0);
        assert_eq!(envelope::open(&longer), None, "run on");
        let mut flipped = sealed.clone();
        flipped[envelope::HEAD + 100] ^= 1;
        assert_eq!(envelope::open(&flipped), None, "damaged");
        assert_eq!(envelope::open(&data), None, "Vulkan's data alone");
        let mut version = sealed;
        version[4] = 2;
        assert_eq!(envelope::open(&version), None, "another version");
    }

    const ID: CacheId = CacheId {
        vendor: 0x1002,
        device: 0x744c,
        uuid: [7; 16],
    };

    fn header(size: u32, version: u32, vendor: u32, device: u32) -> Vec<u8> {
        let mut h = Vec::new();
        for w in [size, version, vendor, device] {
            h.extend_from_slice(&w.to_le_bytes());
        }
        h.extend_from_slice(&[7; 16]);
        h
    }

    #[test]
    fn cache_header() {
        assert!(ID.matches(&header(32, 1, 0x1002, 0x744c)));
        let mut more = header(32, 1, 0x1002, 0x744c);
        more.extend_from_slice(&[0; 64]);
        assert!(ID.matches(&more), "data after the header");
        assert!(!ID.matches(&[]));
        assert!(
            !ID.matches(&header(32, 1, 0x1002, 0x744c)[..31]),
            "cut short"
        );
        assert!(
            !ID.matches(&header(48, 1, 0x1002, 0x744c)),
            "size past the data"
        );
        assert!(!ID.matches(&header(16, 1, 0x1002, 0x744c)), "size under 32");
        assert!(
            !ID.matches(&header(32, 2, 0x1002, 0x744c)),
            "unknown version"
        );
        assert!(!ID.matches(&header(32, 1, 0x10de, 0x744c)), "other vendor");
        assert!(!ID.matches(&header(32, 1, 0x1002, 0x7480)), "other device");
        let mut uuid = header(32, 1, 0x1002, 0x744c);
        uuid[31] = 0;
        assert!(!ID.matches(&uuid), "other driver build");
    }
}
