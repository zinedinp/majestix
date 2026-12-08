//! HDR10 through a DXGI swapchain, for what Vulkan cannot send: HDR10+'s
//! dynamic metadata (`IDXGISwapChain4::SetHDRMetaData`, per frame).
//!
//! Vulkan draws into images whose memory is a D3D12 texture's (shared
//! handles, `VK_KHR_external_memory_win32`); a D3D12 queue on the same
//! adapter copies each into the DXGI swapchain's back buffer and presents.
//! Two shared D3D12 fences, imported as timeline semaphores, order the
//! APIs: `drawn` (Vulkan done with an image) and `copied` (D3D12 done
//! reading it).

use std::mem::ManuallyDrop;

use ash::vk::{self, Handle as _};
use numerobis::keinbonus::hdr::formats::Hdr10;
use numerobis::vulkan::swapchain::{Output, Pacing, Precision, PresentMode};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, HWND, LUID};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_SHARED,
    D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12CreateDevice,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_FEATURE_PRESENT_ALLOW_TEARING,
    DXGI_HDR_METADATA_HDR10, DXGI_HDR_METADATA_HDR10PLUS, DXGI_HDR_METADATA_TYPE_HDR10,
    DXGI_HDR_METADATA_TYPE_HDR10PLUS, DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT,
    DXGI_PRESENT_ALLOW_TEARING, DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIFactory4, IDXGIFactory5, IDXGIOutput,
    IDXGISwapChain4,
};
use windows::Win32::System::Threading::{
    CreateEventW, INFINITE, WaitForSingleObject, WaitForSingleObjectEx,
};
use windows::core::Interface as _;

use crate::base::handle::{Image, ImageView, Kind, Semaphore};
use crate::device::{Device, Queue};

/// The format both APIs share: `A2B10G10R10_UNORM` is DXGI's `R10G10B10A2_UNORM`.
pub const FORMAT: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
/// The output a DXGI chain gives.
pub const OUTPUT: Output = Output::Hdr10(Precision::Bits10);
/// The longest wait for DXGI's frame latency object, ms: a hung present
/// shows as a slow frame, not a frozen game.
const LATENCY_WAIT_MS: u32 = 1000;

/// The window and queue a DXGI chain presents for.
#[derive(Clone)]
pub(super) struct Target {
    pub hwnd: isize,
    /// The queue the frames are submitted on (the chain's own small
    /// submits go there too).
    pub queue: Queue,
}

/// What failed making or using a DXGI chain, for the host to show.
fn fail(what: &str, e: impl std::fmt::Display) -> String {
    format!("{what}: {e}")
}

struct D3d {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    swapchain: IDXGISwapChain4,
    back_buffers: Vec<ID3D12Resource>,
    /// The textures Vulkan draws into.
    shared: Vec<ID3D12Resource>,
    allocators: Vec<ID3D12CommandAllocator>,
    /// `copied`'s value when each allocator's list was last submitted.
    allocator_values: Vec<u64>,
    list: ID3D12GraphicsCommandList,
    drawn: ID3D12Fence,
    copied: ID3D12Fence,
    event: HANDLE,
    waitable: HANDLE,
    tearing: bool,
}

/// A DXGI swapchain with the Vulkan images that feed it.
pub(super) struct Chain {
    d3d: D3d,
    device: Device,
    queue: Queue,
    pub images: Vec<Image>,
    pub views: Vec<ImageView>,
    memory: Vec<vk::DeviceMemory>,
    /// Signalled by the frame that draws image `i`.
    pub ready: Vec<Semaphore>,
    /// Timeline semaphores on the shared fences.
    drawn: vk::Semaphore,
    copied: vk::Semaphore,
    pool: vk::CommandPool,
    /// Per image: from the external queue family, and back to it.
    take: Vec<vk::CommandBuffer>,
    give: Vec<vk::CommandBuffer>,
    /// `copied`'s value once D3D12 is done reading each image.
    free_at: Vec<u64>,
    value: u64,
    next: usize,
    pub extent: vk::Extent2D,
    pub mode: PresentMode,
    sync_interval: u32,
    /// HDR10+ to send with the next present.
    pub dynamic: Option<[u8; 72]>,
}

/// Whether `device` has what a DXGI chain needs: Vulkan 1.1 (device LUIDs,
/// dedicated allocations), timeline semaphores and the Win32 handle routes.
pub(super) fn supported(device: &Device) -> bool {
    use numerobis::vulkan::{ApiVersion, Capability};
    let plan = &device.shared.plan;
    plan.api >= ApiVersion::V1_1
        && plan.has(Capability::TimelineSemaphore)
        && plan.has(Capability::ExternalMemoryWin32)
        && plan.has(Capability::ExternalSemaphoreWin32)
}

impl Chain {
    /// A chain of `count` images for `target`'s window at `extent`.
    ///
    /// # Safety
    ///
    /// No Vulkan swapchain is on the window, the device is idle, and
    /// [`supported`] holds.
    pub unsafe fn new(
        device: &Device,
        target: &Target,
        extent: vk::Extent2D,
        count: u32,
        latency: u32,
        pacing: (Pacing, Option<PresentMode>),
        usage: vk::ImageUsageFlags,
    ) -> Result<Self, String> {
        // SAFETY: the caller's promise; every call below is on live handles
        // made here, released in `Drop` after both queues are done.
        unsafe {
            let d3d = D3d::new(device, target.hwnd, extent, count, latency, pacing)?;
            let mut chain = Self {
                d3d,
                device: device.clone(),
                queue: target.queue.clone(),
                images: Vec::new(),
                views: Vec::new(),
                memory: Vec::new(),
                ready: Vec::new(),
                drawn: vk::Semaphore::null(),
                copied: vk::Semaphore::null(),
                pool: vk::CommandPool::null(),
                take: Vec::new(),
                give: Vec::new(),
                free_at: vec![0; count as usize],
                value: 0,
                next: 0,
                extent,
                mode: PresentMode::Fifo,
                sync_interval: 1,
                dynamic: None,
            };
            (chain.mode, chain.sync_interval) = present_mode(pacing, chain.d3d.tearing);
            chain.import(usage)?;
            Ok(chain)
        }
    }

    /// The Vulkan side: images on the shared textures, semaphores on the
    /// fences, the ownership barriers.
    unsafe fn import(&mut self, usage: vk::ImageUsageFlags) -> Result<(), String> {
        let s = &*self.device.shared;
        let memory_fns = ash::khr::external_memory_win32::Device::new(&s.instance, &s.raw);
        let semaphore_fns = ash::khr::external_semaphore_win32::Device::new(&s.instance, &s.raw);
        // SAFETY: the instance and physical device are live.
        let types = unsafe { s.instance.get_physical_device_memory_properties(s.physical) };
        let usage = usage | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        for texture in &self.d3d.shared {
            // SAFETY: a live shared texture of the D3D12 device.
            let handle = unsafe {
                self.d3d
                    .device
                    .CreateSharedHandle(texture, None, GENERIC_ALL.0, None)
            }
            .map_err(|e| fail("CreateSharedHandle", e))?;
            // SAFETY: the image matches the texture (format, extent, one
            // mip and layer), its memory is the texture's, dedicated.
            let imported = unsafe { self.import_image(&memory_fns, &types, handle, usage) };
            // SAFETY: Vulkan holds its own reference once imported.
            let _ = unsafe { CloseHandle(handle) };
            let (raw, memory) = imported?;
            let image = Image {
                raw,
                id: s.registry.insert(Kind::SwapchainImage, raw.as_raw(), 0, 0),
                format: FORMAT,
                extent: vk::Extent3D {
                    width: self.extent.width,
                    height: self.extent.height,
                    depth: 1,
                },
                mips: 1,
                layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                usage,
            };
            self.memory.push(memory);
            self.images.push(image);
            let view = self.device.create_image_view(&crate::ViewDesc::d2(image));
            self.views
                .push(view.map_err(|e| fail("vkCreateImageView", e))?);
            let ready = self.device.create_semaphore();
            self.ready
                .push(ready.map_err(|e| fail("vkCreateSemaphore", e))?);
        }
        for fence in [self.d3d.drawn.clone(), self.d3d.copied.clone()] {
            // SAFETY: a live fence made shared.
            let handle = unsafe {
                self.d3d
                    .device
                    .CreateSharedHandle(&fence, None, GENERIC_ALL.0, None)
            }
            .map_err(|e| fail("CreateSharedHandle (fence)", e))?;
            // SAFETY: a timeline semaphore of this device, the handle a D3D12 fence's.
            let semaphore = unsafe { import_fence(&s.raw, &semaphore_fns, handle) };
            // SAFETY: as above, the import took its own reference.
            let _ = unsafe { CloseHandle(handle) };
            let semaphore = semaphore?;
            if self.drawn.is_null() {
                self.drawn = semaphore;
            } else {
                self.copied = semaphore;
            }
        }
        // SAFETY: images of this device, recorded once and only submitted.
        unsafe { self.record_ownership() }
    }

    unsafe fn import_image(
        &self,
        fns: &ash::khr::external_memory_win32::Device,
        types: &vk::PhysicalDeviceMemoryProperties,
        handle: HANDLE,
        usage: vk::ImageUsageFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory), String> {
        let d = &self.device.shared.raw;
        let kind = vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE;
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(kind);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        // SAFETY: the caller's promise (the texture's description).
        unsafe {
            let image = d
                .create_image(&info, None)
                .map_err(|e| fail("vkCreateImage (shared)", e))?;
            let destroy = |e: String| {
                d.destroy_image(image, None);
                e
            };
            let req = d.get_image_memory_requirements(image);
            let mut props = vk::MemoryWin32HandlePropertiesKHR::default();
            fns.get_memory_win32_handle_properties(kind, handle.0 as vk::HANDLE, &mut props)
                .map_err(|e| destroy(fail("vkGetMemoryWin32HandlePropertiesKHR", e)))?;
            let bits = req.memory_type_bits & props.memory_type_bits;
            let index = (0..types.memory_type_count)
                .filter(|&i| bits & (1 << i) != 0)
                .max_by_key(|&i| {
                    types.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .ok_or_else(|| destroy("no memory type for the shared texture".to_owned()))?;
            let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(kind)
                .handle(handle.0 as vk::HANDLE);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index)
                .push_next(&mut import)
                .push_next(&mut dedicated);
            let memory = d
                .allocate_memory(&alloc, None)
                .map_err(|e| destroy(fail("vkAllocateMemory (import)", e)))?;
            if let Err(e) = d.bind_image_memory(image, memory, 0) {
                d.free_memory(memory, None);
                return Err(destroy(fail("vkBindImageMemory", e)));
            }
            Ok((image, memory))
        }
    }

    /// The barriers that hand each image between the queue and D3D12.
    unsafe fn record_ownership(&mut self) -> Result<(), String> {
        let d = &self.device.shared.raw;
        let family = self.queue.family();
        let n = u32::try_from(self.images.len()).unwrap_or(0);
        // SAFETY: a pool and buffers of this device, freed in `Drop`.
        unsafe {
            self.pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )
                .map_err(|e| fail("vkCreateCommandPool", e))?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(n * 2);
            let buffers = d
                .allocate_command_buffers(&alloc)
                .map_err(|e| fail("vkAllocateCommandBuffers", e))?;
            let (take, give) = buffers.split_at(n as usize);
            for (i, image) in self.images.iter().enumerate() {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1);
                let barrier = |from: u32, to: u32, access: vk::AccessFlags| {
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(access)
                        .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                        .src_queue_family_index(from)
                        .dst_queue_family_index(to)
                        .image(image.raw)
                        .subresource_range(range)
                };
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
                for (cb, b) in [
                    (
                        take[i],
                        barrier(vk::QUEUE_FAMILY_EXTERNAL, family, vk::AccessFlags::empty()),
                    ),
                    (
                        give[i],
                        barrier(
                            family,
                            vk::QUEUE_FAMILY_EXTERNAL,
                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                                | vk::AccessFlags::TRANSFER_WRITE,
                        ),
                    ),
                ] {
                    d.begin_command_buffer(cb, &begin)
                        .map_err(|e| fail("vkBeginCommandBuffer", e))?;
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[b],
                    );
                    d.end_command_buffer(cb)
                        .map_err(|e| fail("vkEndCommandBuffer", e))?;
                }
            }
            self.take = take.to_vec();
            self.give = give.to_vec();
        }
        Ok(())
    }

    /// The next image: waits for DXGI's latency object, then submits the
    /// wait for D3D12's copy of it and its hand-back, signalling `acquire`.
    pub fn acquire(&mut self, acquire: vk::Semaphore) -> crate::Result<usize> {
        let i = self.next;
        self.next = (i + 1) % self.images.len();
        if !self.d3d.waitable.is_invalid() {
            // SAFETY: the swapchain's own waitable object.
            unsafe { WaitForSingleObjectEx(self.d3d.waitable, LATENCY_WAIT_MS, true) };
        }
        let waits = [self.copied];
        let values = [self.free_at[i]];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let signals = [acquire];
        let signal_values = [0];
        let buffers = [self.take[i]];
        self.submit(&waits, &values, &stages, &buffers, &signals, &signal_values)?;
        Ok(i)
    }

    /// After the frame that drew image `i` (signalling `ready[i]`): hands
    /// the image to D3D12, which copies it to the back buffer and presents.
    /// The inner error is D3D12's or DXGI's: the chain is no use any more.
    pub fn present(&mut self, i: usize, hdr: Option<&Hdr10>) -> crate::Result<Result<(), String>> {
        self.value += 1;
        let v = self.value;
        let waits = [self.ready[i].raw];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let buffers = [self.give[i]];
        let signals = [self.drawn];
        self.submit(&waits, &[0], &stages, &buffers, &signals, &[v])?;
        // SAFETY: D3D12 calls on this chain's live objects; the allocator is
        // reused only once `copied` passed its last submit.
        let presented = unsafe {
            self.d3d
                .copy_and_present(i, v, self.sync_interval, hdr, self.dynamic.take())
        };
        self.free_at[i] = v;
        Ok(presented)
    }

    fn submit(
        &self,
        waits: &[vk::Semaphore],
        wait_values: &[u64],
        stages: &[vk::PipelineStageFlags],
        buffers: &[vk::CommandBuffer],
        signals: &[vk::Semaphore],
        signal_values: &[u64],
    ) -> crate::Result<()> {
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(wait_values)
            .signal_semaphore_values(signal_values);
        let info = vk::SubmitInfo::default()
            .wait_semaphores(waits)
            .wait_dst_stage_mask(stages)
            .command_buffers(buffers)
            .signal_semaphores(signals)
            .push_next(&mut timeline);
        let s = &*self.device.shared;
        let _external = crate::device::lock(&s.external);
        self.queue.with_raw(|q| {
            // SAFETY: live semaphores and recorded buffers of this device;
            // the queue is locked, the shown semaphores too.
            unsafe { s.raw.queue_submit(q, &[info], vk::Fence::null()) }
        })?;
        Ok(())
    }
}

/// The present mode and sync interval for `pacing` (tearing only where
/// DXGI allows it).
fn present_mode(
    (pacing, requested): (Pacing, Option<PresentMode>),
    tearing: bool,
) -> (PresentMode, u32) {
    let immediate = if tearing {
        PresentMode::Immediate
    } else {
        PresentMode::Mailbox
    };
    match (requested, pacing) {
        (Some(PresentMode::Immediate), _) | (None, Pacing::Uncapped) => (immediate, 0),
        (Some(PresentMode::Mailbox), _) | (None, Pacing::LowLatency) => (PresentMode::Mailbox, 0),
        _ => (PresentMode::Fifo, 1),
    }
}

/// A timeline semaphore on the D3D12 fence `handle`.
unsafe fn import_fence(
    d: &ash::Device,
    fns: &ash::khr::external_semaphore_win32::Device,
    handle: HANDLE,
) -> Result<vk::Semaphore, String> {
    let mut timeline =
        vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline);
    // SAFETY: the caller's promise; the semaphore is destroyed on failure.
    unsafe {
        let semaphore = d
            .create_semaphore(&info, None)
            .map_err(|e| fail("vkCreateSemaphore (timeline)", e))?;
        let import = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(semaphore)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
            .handle(handle.0 as vk::HANDLE);
        if let Err(e) = fns.import_semaphore_win32_handle(&import) {
            d.destroy_semaphore(semaphore, None);
            return Err(fail("vkImportSemaphoreWin32HandleKHR", e));
        }
        Ok(semaphore)
    }
}

/// The LUID of the device's GPU, to open the same adapter in DXGI.
fn luid(device: &Device) -> Option<LUID> {
    let s = &*device.shared;
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: a live physical device of an instance of 1.1 or later (`supported`).
    unsafe {
        s.instance
            .get_physical_device_properties2(s.physical, &mut props);
    }
    (id.device_luid_valid == vk::TRUE).then(|| LUID {
        LowPart: u32::from_le_bytes([
            id.device_luid[0],
            id.device_luid[1],
            id.device_luid[2],
            id.device_luid[3],
        ]),
        HighPart: i32::from_le_bytes([
            id.device_luid[4],
            id.device_luid[5],
            id.device_luid[6],
            id.device_luid[7],
        ]),
    })
}

impl D3d {
    unsafe fn new(
        device: &Device,
        hwnd: isize,
        extent: vk::Extent2D,
        count: u32,
        latency: u32,
        pacing: (Pacing, Option<PresentMode>),
    ) -> Result<Self, String> {
        let luid = luid(device).ok_or("the Vulkan device has no LUID")?;
        // SAFETY: plain COM and D3D12 calls; every object is released when
        // dropped, the handles in `Drop`.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .map_err(|e| fail("CreateDXGIFactory2", e))?;
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByLuid(luid)
                .map_err(|e| fail("EnumAdapterByLuid", e))?;
            let mut d3d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &raw mut d3d)
                .map_err(|e| fail("D3D12CreateDevice", e))?;
            let d3d = d3d.ok_or("D3D12CreateDevice gave no device")?;
            let queue: ID3D12CommandQueue = d3d
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| fail("CreateCommandQueue", e))?;
            let tearing =
                allows_tearing(&factory) && present_mode(pacing, true).0 == PresentMode::Immediate;
            let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
            if tearing {
                flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
            }
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: extent.width,
                Height: extent.height,
                Format: DXGI_FORMAT_R10G10B10A2_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: count.max(2),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED,
                Flags: flags.cast_unsigned(),
                ..Default::default()
            };
            let window = HWND(hwnd as *mut core::ffi::c_void);
            let swapchain: IDXGISwapChain4 = factory
                .CreateSwapChainForHwnd(&queue, window, &raw const desc, None, None::<&IDXGIOutput>)
                .map_err(|e| fail("CreateSwapChainForHwnd", e))?
                .cast()
                .map_err(|e| fail("IDXGISwapChain4", e))?;
            let _ = factory.MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER);
            set_hdr10(&swapchain)?;
            let _ = swapchain.SetMaximumFrameLatency(latency.max(1));
            let waitable = swapchain.GetFrameLatencyWaitableObject();
            let back_buffers = (0..desc.BufferCount)
                .map(|i| swapchain.GetBuffer::<ID3D12Resource>(i))
                .collect::<windows::core::Result<Vec<_>>>()
                .map_err(|e| fail("GetBuffer", e))?;
            let shared = shared_textures(&d3d, extent, count)?;
            let allocators = (0..desc.BufferCount)
                .map(|_| {
                    d3d.CreateCommandAllocator::<ID3D12CommandAllocator>(
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                    )
                })
                .collect::<windows::core::Result<Vec<_>>>()
                .map_err(|e| fail("CreateCommandAllocator", e))?;
            let list: ID3D12GraphicsCommandList = d3d
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocators[0], None)
                .map_err(|e| fail("CreateCommandList", e))?;
            list.Close().map_err(|e| fail("Close", e))?;
            let drawn: ID3D12Fence = d3d
                .CreateFence(0, D3D12_FENCE_FLAG_SHARED)
                .map_err(|e| fail("CreateFence", e))?;
            let copied: ID3D12Fence = d3d
                .CreateFence(0, D3D12_FENCE_FLAG_SHARED)
                .map_err(|e| fail("CreateFence", e))?;
            let event =
                CreateEventW(None, false, false, None).map_err(|e| fail("CreateEventW", e))?;
            Ok(Self {
                allocator_values: vec![0; allocators.len()],
                device: d3d,
                queue,
                swapchain,
                back_buffers,
                shared,
                allocators,
                list,
                drawn,
                copied,
                event,
                waitable,
                tearing,
            })
        }
    }

    /// Waits on the CPU until `copied` reaches `value`.
    unsafe fn wait_copied(&self, value: u64) {
        // SAFETY: a live fence and event.
        unsafe {
            if self.copied.GetCompletedValue() < value
                && self.copied.SetEventOnCompletion(value, self.event).is_ok()
            {
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    unsafe fn copy_and_present(
        &mut self,
        image: usize,
        value: u64,
        sync_interval: u32,
        hdr: Option<&Hdr10>,
        dynamic: Option<[u8; 72]>,
    ) -> Result<(), String> {
        // SAFETY: the caller's promise (see `Chain::present`).
        unsafe {
            let back = self.swapchain.GetCurrentBackBufferIndex() as usize;
            let k = back % self.allocators.len();
            self.wait_copied(self.allocator_values[k]);
            let allocator = &self.allocators[k];
            allocator.Reset().map_err(|e| fail("allocator Reset", e))?;
            self.list
                .Reset(allocator, None)
                .map_err(|e| fail("list Reset", e))?;
            let target = &self.back_buffers[back];
            self.list.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            // The shared texture is simultaneous-access: promoted to a copy
            // source from COMMON, and back after.
            self.list.CopyResource(target, &self.shared[image]);
            self.list.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
            self.list.Close().map_err(|e| fail("list Close", e))?;
            self.queue
                .Wait(&self.drawn, value)
                .map_err(|e| fail("queue Wait", e))?;
            self.queue.ExecuteCommandLists(&[Some(
                self.list
                    .cast::<ID3D12CommandList>()
                    .map_err(|e| fail("cast", e))?,
            )]);
            if let Some(hdr) = hdr {
                let metadata = hdr10(hdr);
                let bytes = std::slice::from_raw_parts(
                    std::ptr::from_ref(&metadata).cast::<u8>(),
                    size_of::<DXGI_HDR_METADATA_HDR10>(),
                );
                let _ = self
                    .swapchain
                    .SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes));
            }
            if let Some(data) = dynamic {
                let metadata = DXGI_HDR_METADATA_HDR10PLUS { Data: data };
                let _ = self
                    .swapchain
                    .SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10PLUS, Some(&metadata.Data));
            }
            let flags = if sync_interval == 0 && self.tearing {
                DXGI_PRESENT_ALLOW_TEARING
            } else {
                DXGI_PRESENT(0)
            };
            let presented = self.swapchain.Present(sync_interval, flags);
            self.queue
                .Signal(&self.copied, value)
                .map_err(|e| fail("queue Signal", e))?;
            self.allocator_values[k] = value;
            presented.ok().map_err(|e| fail("Present", e))
        }
    }
}

/// Puts `swapchain` in HDR10's colour space (PQ, BT.2020).
unsafe fn set_hdr10(swapchain: &IDXGISwapChain4) -> Result<(), String> {
    let space = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    // SAFETY: a live swapchain.
    let support = unsafe { swapchain.CheckColorSpaceSupport(space) }.unwrap_or(0);
    if support
        & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT
            .0
            .cast_unsigned()
        == 0
    {
        return Err("the swapchain can't present HDR10 (is Windows HDR on?)".to_owned());
    }
    // SAFETY: as above, a space it presents.
    unsafe { swapchain.SetColorSpace1(space) }.map_err(|e| fail("SetColorSpace1", e))
}

/// `count` textures in `extent` that Vulkan can import.
unsafe fn shared_textures(
    d3d: &ID3D12Device,
    extent: vk::Extent2D,
    count: u32,
) -> Result<Vec<ID3D12Resource>, String> {
    let texture = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(extent.width),
        Height: extent.height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R10G10B10A2_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        // Both APIs read and write it without layouts in common.
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    (0..count)
        .map(|_| {
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: a live device; the descriptions are complete.
            unsafe {
                d3d.CreateCommittedResource(
                    &raw const heap,
                    D3D12_HEAP_FLAG_SHARED,
                    &raw const texture,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &raw mut resource,
                )
            }
            .map_err(|e| fail("CreateCommittedResource", e))?;
            resource.ok_or_else(|| "CreateCommittedResource gave none".to_owned())
        })
        .collect()
}

/// `DXGI_HDR_METADATA_HDR10` from the HDR10 metadata: chromaticities in
/// 0.000 02, the mastering peak in cd/m² and its black in 0.0001.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to the fields' ranges first"
)]
fn hdr10(hdr: &Hdr10) -> DXGI_HDR_METADATA_HDR10 {
    let m = &hdr.mastering;
    let c = |v: f64| (v * 50_000.0).round().clamp(0.0, 50_000.0) as u16;
    let xy = |p: numerobis::keinbonus::primaries::Xy| [c(p.x), c(p.y)];
    DXGI_HDR_METADATA_HDR10 {
        RedPrimary: xy(m.primaries.red),
        GreenPrimary: xy(m.primaries.green),
        BluePrimary: xy(m.primaries.blue),
        WhitePoint: xy(m.primaries.white),
        MaxMasteringLuminance: m.max_luminance.round().clamp(0.0, f64::from(u32::MAX)) as u32,
        MinMasteringLuminance: (m.min_luminance * 10_000.0)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32,
        MaxContentLightLevel: hdr.content.max_cll,
        MaxFrameAverageLightLevel: hdr.content.max_fall,
    }
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer, neither added to nor released
                // (`ManuallyDrop`); the barrier is used while `resource` lives.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Whether DXGI lets a windowed swapchain tear (variable refresh).
fn allows_tearing(factory: &IDXGIFactory4) -> bool {
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else {
        return false;
    };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized buffer for this feature.
    let checked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            std::ptr::from_mut(&mut allowed).cast(),
            u32::try_from(size_of::<windows::core::BOOL>()).unwrap_or(4),
        )
    };
    checked.is_ok() && allowed.as_bool()
}

impl Drop for Chain {
    fn drop(&mut self) {
        // D3D12 done reading, then Vulkan idle: nothing uses either side.
        // SAFETY: a live fence and event.
        unsafe { self.d3d.wait_copied(self.value) };
        let _ = self.device.wait_idle();
        let s = &*self.device.shared;
        for view in self.views.drain(..) {
            self.device.retire(view);
        }
        for semaphore in self.ready.drain(..) {
            self.device.retire(semaphore);
        }
        // SAFETY: the device is idle; the images were never the registry's
        // to destroy (`SwapchainImage`), their memory and the rest are ours.
        unsafe {
            for image in self.images.drain(..) {
                self.device.retire(image);
                s.raw.destroy_image(image.raw, None);
            }
            for memory in self.memory.drain(..) {
                s.raw.free_memory(memory, None);
            }
            s.raw.destroy_semaphore(self.drawn, None);
            s.raw.destroy_semaphore(self.copied, None);
            s.raw.destroy_command_pool(self.pool, None);
            let _ = CloseHandle(self.d3d.event);
            if !self.d3d.waitable.is_invalid() {
                let _ = CloseHandle(self.d3d.waitable);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_maps_to_sync_intervals() {
        assert_eq!(
            present_mode((Pacing::Vsync, None), true),
            (PresentMode::Fifo, 1)
        );
        assert_eq!(
            present_mode((Pacing::Uncapped, None), true),
            (PresentMode::Immediate, 0)
        );
        assert_eq!(
            present_mode((Pacing::Uncapped, None), false),
            (PresentMode::Mailbox, 0)
        );
        assert_eq!(
            present_mode((Pacing::Vsync, Some(PresentMode::Mailbox)), true),
            (PresentMode::Mailbox, 0)
        );
    }

    #[test]
    fn hdr10_metadata_is_in_dxgi_units() {
        let hdr = Hdr10 {
            mastering: numerobis::keinbonus::hdr::formats::MasteringDisplay {
                primaries: numerobis::keinbonus::cicp::ColourPrimaries::Bt2020
                    .chromaticities()
                    .expect("named"),
                max_luminance: 1000.0,
                min_luminance: 0.005,
            },
            content: numerobis::keinbonus::hdr::formats::ContentLight {
                max_cll: 1000,
                max_fall: 400,
            },
        };
        let m = hdr10(&hdr);
        assert_eq!(m.RedPrimary, [35_400, 14_600]);
        assert_eq!(m.WhitePoint, [15_635, 16_450]);
        assert_eq!(
            (m.MaxMasteringLuminance, m.MinMasteringLuminance),
            (1000, 50)
        );
        assert_eq!(
            (m.MaxContentLightLevel, m.MaxFrameAverageLightLevel),
            (1000, 400)
        );
    }
}
