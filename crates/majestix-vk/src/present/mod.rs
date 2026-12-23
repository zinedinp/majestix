//! Swapchains: created, acquired from, presented and recreated by the
//! policy in [`numerobis::vulkan::swapchain`].
//!
//! [`Presenter`] owns the swapchain of one surface, its images and views,
//! a semaphore and a fence per frame slot for acquiring and a semaphore
//! per image for presenting. It recreates the swapchain when the surface
//! says so (`OUT_OF_DATE`, or `SUBOPTIMAL` with a changed size) and keeps
//! the old one while the window has no pixels.
//!
//! A recreate never idles the device: work on other queues (compute
//! beside the window) goes on. With swapchain maintenance
//! ([`Capability::SwapchainMaintenance1`], in [`CAPABILITIES`]) every
//! present gets a fence, and an old swapchain goes once the fences of its
//! presents signalled; an image acquired and dropped is released, and a
//! new pacing switches the present mode, both without a new swapchain.
//! Without it the presenter waits for its present queue alone before an
//! old swapchain goes, as a present then has no fence to say when the
//! presentation engine is done with its semaphores.

#[cfg(all(windows, feature = "dxgi"))]
mod dxgi;

/// What the monitor, the OS and the compositor say about the display.
#[cfg(feature = "display")]
pub use majestix_display as display;

use std::sync::Arc;

use ash::vk::{self, Handle as _};
use numerobis::keinbonus::hdr::formats::Hdr10;
use numerobis::vulkan::Capability;
use numerobis::vulkan::color_space::HdrMetadata;
use numerobis::vulkan::swapchain::{
    self as policy, Extent, Output, Pacing, PresentMode, SurfaceCapabilities, SurfaceFormat,
};

use crate::base::handle::{Image, ImageView, Kind, Semaphore, Swapchain};
use crate::device::{Device, Queue};
use crate::error::{Error, Result};
use crate::sync::frame::{Frame, Frames};

/// How long [`Presenter::acquire`] waits for an image, in ns: past a frame at
/// any refresh rate, short enough that a window the compositor stopped
/// showing still gets its events handled (FIFO on Wayland then blocks
/// without end, holding the device's naming lock with it).
pub const ACQUIRE_TIMEOUT_NS: u64 = 100_000_000;

/// The capabilities a presenter makes use of where granted: hosts add them
/// to what they ask [`Instance::gpus`](crate::Instance::gpus) for. Swapchain
/// maintenance (no idle device on a resize, present modes switched in
/// place, scaling while a resize settles), present ids and waits
/// ([`PresentConfig::max_queued`]), and `FIFO_LATEST_READY`
/// ([`Pacing::LowLatency`]).
pub const CAPABILITIES: &[Capability] = &[
    Capability::SwapchainMaintenance1,
    Capability::PresentId,
    Capability::PresentWait,
    Capability::FifoLatestReady,
];

/// A window-sized surface's `SUBOPTIMAL` (Wayland), answered by one new chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Suboptimal {
    /// None answered: the next one makes a new chain.
    Settled,
    /// The next chain answers one.
    Remaking,
    /// This chain answered one: another keeps it.
    Remade,
}

/// numerobis's [`SurfaceCapabilities`] from ash's struct (the same layout).
#[must_use]
pub fn surface_capabilities(caps: &vk::SurfaceCapabilitiesKHR) -> SurfaceCapabilities {
    // SAFETY: a filled `VkSurfaceCapabilitiesKHR`, which ash's struct is.
    unsafe { SurfaceCapabilities::from_raw(std::ptr::from_ref(caps).cast()) }
}

/// What a [`Presenter`] makes its swapchains with.
#[derive(Debug, Clone)]
pub struct PresentConfig {
    /// How frames meet the display.
    pub pacing: Pacing,
    /// A present mode asked for (a setting), taken when offered.
    pub requested: Option<PresentMode>,
    /// The outputs the renderer can write, best first
    /// ([`policy::output_format`]).
    pub outputs: Vec<Output>,
    /// Usage of the images besides `COLOR_ATTACHMENT` (`TRANSFER_SRC` for
    /// screenshots and the menu blur), taken where the surface allows it.
    pub usage: vk::ImageUsageFlags,
    /// Local dimming for [`Output::DisplayNative`] (AMD `FreeSync` 2),
    /// where the display has it.
    pub local_dimming: bool,
    /// HDR10 through a DXGI swapchain where the host gave the window
    /// (`Presenter::set_dxgi_window`, Windows): only DXGI takes HDR10+'s
    /// dynamic metadata ([`Presenter::set_hdr10_plus`]).
    pub dynamic_hdr: bool,
    /// At most this many presents on their way to the screen when the next
    /// image is acquired: `acquire` first waits (up to
    /// [`ACQUIRE_TIMEOUT_NS`]) until the present this many before the last
    /// reached it. `Some(1)` keeps input latency to about a frame under
    /// FIFO. Needs [`Capability::PresentWait`]
    /// ([`Presenter::paced`]); `None`, the default, doesn't wait.
    pub max_queued: Option<u32>,
}

impl Default for PresentConfig {
    fn default() -> Self {
        Self {
            pacing: Pacing::Vsync,
            requested: None,
            outputs: vec![Output::Sdr(policy::Encoding::Srgb)],
            usage: vk::ImageUsageFlags::empty(),
            local_dimming: true,
            dynamic_hdr: false,
            max_queued: None,
        }
    }
}

struct Chain {
    handle: Swapchain,
    images: Vec<Image>,
    views: Vec<ImageView>,
    /// Signalled by the frame that draws image `i`, waited by its present.
    ready: Vec<Semaphore>,
    format: SurfaceFormat,
    output: Output,
    mode: PresentMode,
    extent: vk::Extent2D,
    usage: vk::ImageUsageFlags,
    /// The window it was made for, where the surface leaves the size to the
    /// window (`currentExtent` 0xFFFFFFFF, as on Wayland): such a driver never
    /// reports the chain out of date, so a new window size must replace it.
    window: Option<(u32, u32)>,
    /// The present modes the surface offered when it was made, raw.
    offered: Vec<u32>,
    /// The modes a present switches between without a new chain
    /// (`VkSwapchainPresentModesCreateInfoEXT`); empty without swapchain
    /// maintenance.
    modes: Vec<PresentMode>,
    /// Its presents whose fences haven't signalled.
    presenting: u32,
    /// Tells it from the others in [`Presenter::fences`].
    generation: u64,
    /// The id of its last present (`VK_KHR_present_id`), 0 before the first.
    last_id: u64,
}

/// What a fence of the presenter's says when it signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Signals {
    /// A present to the chain of this generation finished with its
    /// semaphore and image.
    Present(u64),
}

/// `VK_EXT_swapchain_maintenance1` (or KHR, the same entry points) and
/// the surface queries it goes with.
struct Maintenance {
    /// `vkReleaseSwapchainImagesKHR` or `…EXT`, by the route granted.
    release: vk::PFN_vkReleaseSwapchainImagesEXT,
    caps2: ash::khr::get_surface_capabilities2::Instance,
}

/// [`Maintenance`] for the route `plan` granted; `None` without it, or
/// where the driver doesn't give the entry point.
fn maintenance(entry: &ash::Entry, s: &crate::device::Shared) -> Option<Maintenance> {
    let route = s.plan.route(Capability::SwapchainMaintenance1)?;
    let khr = matches!(route, numerobis::vulkan::Route::Extension { name, .. }
        if name.to_bytes().starts_with(b"VK_KHR"));
    let name = if khr {
        c"vkReleaseSwapchainImagesKHR"
    } else {
        c"vkReleaseSwapchainImagesEXT"
    };
    // SAFETY: a live device of the instance; the name is NUL-terminated.
    let raw = unsafe {
        s.instance
            .get_device_proc_addr(s.raw.handle(), name.as_ptr())
    }?;
    Some(Maintenance {
        // SAFETY: the entry point of that name, whose signature the KHR and
        // EXT commands share.
        release: unsafe {
            std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkReleaseSwapchainImagesEXT>(
                raw,
            )
        },
        caps2: ash::khr::get_surface_capabilities2::Instance::new(entry, &s.instance),
    })
}

/// One acquired swapchain image: draw into it in the frame it was acquired
/// for, wait on [`wait`](Self::wait) and signal [`signal`](Self::signal)
/// in that frame's submit, then hand it to [`Presenter::present`].
#[derive(Debug)]
pub struct Acquired {
    /// The image's index in the swapchain.
    pub index: u32,
    pub image: Image,
    pub view: ImageView,
    /// Signalled when the image may be written: the frame's submit waits
    /// on it (at `COLOR_ATTACHMENT_OUTPUT`, or `TRANSFER` for copies).
    pub wait: Semaphore,
    /// For the frame's submit to signal: the present waits on it.
    pub signal: Semaphore,
    pub extent: vk::Extent2D,
    /// `None` for a DXGI chain's image.
    swapchain: Option<Swapchain>,
    slot: usize,
}

/// The swapchain of one surface.
pub struct Presenter {
    device: Device,
    /// The frames' queue, which the backend traits present on.
    pub(crate) queue: Queue,
    surface_fns: ash::khr::surface::Instance,
    fns: Arc<ash::khr::swapchain::Device>,
    surface: vk::SurfaceKHR,
    config: PresentConfig,
    latest_ready: bool,
    /// `VK_EXT_hdr_metadata`, when the plan has it.
    hdr_fns: Option<ash::ext::hdr_metadata::Device>,
    /// The metadata each new swapchain is given.
    hdr: Option<Hdr10>,
    /// `vkGetPhysicalDeviceSurfaceCapabilities2KHR`, when the plan has
    /// [`Capability::DisplayNativeHdr`] (which needs it).
    native_caps: Option<ash::khr::get_surface_capabilities2::Instance>,
    chain: Option<Chain>,
    /// Per frame slot.
    acquire: Vec<Semaphore>,
    /// Per frame slot: signalled with the acquire's semaphore, so a slot
    /// whose image was dropped knows when its semaphore has no signal
    /// pending; `true` while an acquire may still signal it.
    acquire_fences: Vec<(vk::Fence, bool)>,
    /// Per frame slot: acquired and not yet presented, from the chain of
    /// this generation, at this index. The semaphore is signalled with
    /// nothing to wait on it, and the image stays acquired.
    outstanding: Vec<Option<(u64, u32)>>,
    /// Swapchain maintenance, where the plan has it.
    maintenance: Option<Maintenance>,
    /// `vkWaitForPresentKHR`, where the plan has present ids and waits.
    present_wait: Option<ash::khr::present_wait::Device>,
    /// Fences of presents in flight, and what each signals.
    fences: Vec<(vk::Fence, Signals)>,
    /// Unsignalled fences to use again.
    spare_fences: Vec<vk::Fence>,
    /// Old chains waiting for the fences of their presents.
    old: Vec<Chain>,
    /// The queue of the last present: what an old chain waits for without
    /// present fences.
    present_queue: Option<Queue>,
    /// A present failed in a way that may leave its fence unsignalled: old
    /// chains wait for the queue instead.
    fences_doubtful: bool,
    /// The next chain's generation.
    generation: u64,
    /// Swapchains made, for tests.
    recreations: u64,
    /// The surface asked for a new swapchain.
    stale: bool,
    /// The output the last rebuild changed to, until taken
    /// ([`take_output_change`](Self::take_output_change)).
    output_change: Option<Output>,
    /// Where a `SUBOPTIMAL` from a window-sized surface stands.
    suboptimal: Suboptimal,
    /// The surface of [`on_surface`](Self::on_surface): handed to the
    /// device when the presenter goes, to be dropped once the swapchains
    /// on it are destroyed (not kept until the device goes).
    owned_surface: Option<crate::Surface>,
    #[cfg(all(windows, feature = "dxgi"))]
    dxgi: Dxgi,
}

/// The DXGI side of a presenter (Windows).
#[cfg(all(windows, feature = "dxgi"))]
#[derive(Default)]
struct Dxgi {
    target: Option<dxgi::Target>,
    chain: Option<dxgi::Chain>,
    /// Why the last chain failed; no new try until the config or window changes.
    error: Option<String>,
    /// The HDR10 metadata is to go with the next present.
    hdr_pending: bool,
    /// The window size the chain was made for.
    window: (u32, u32),
}

impl Presenter {
    /// A presenter for `surface`, which it keeps alive, and the device
    /// after it until every swapchain made on it is destroyed: dropping the
    /// presenter and the host's clones of the surface frees it once the
    /// frames in flight are done, while the device lives on (a window
    /// closed and opened again). No swapchain until the first
    /// [`acquire`](Self::acquire).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn on_surface(
        device: &Device,
        instance: &crate::Instance,
        surface: &crate::Surface,
        frames: &Frames,
        config: PresentConfig,
    ) -> Result<Self> {
        // SAFETY: the surface is the instance's; the presenter holds it, and
        // hands it to the device when it goes, which drops it only after the
        // swapchains on it are destroyed.
        let mut presenter =
            unsafe { Self::new(device, instance.entry(), surface.raw(), frames, config) }?;
        presenter.owned_surface = Some(surface.clone());
        Ok(presenter)
    }

    /// A presenter for `surface`, with no swapchain until the first
    /// [`acquire`](Self::acquire).
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Safety
    ///
    /// - `surface` was created on the device's instance and outlives the
    ///   presenter, and the device's queue family that presents supports
    ///   it (`vkGetPhysicalDeviceSurfaceSupportKHR`).
    /// - The device was created with `VK_KHR_swapchain`.
    pub unsafe fn new(
        device: &Device,
        entry: &ash::Entry,
        surface: vk::SurfaceKHR,
        frames: &Frames,
        config: PresentConfig,
    ) -> Result<Self> {
        let s = &*device.shared;
        let fns = s.swapchain_fns();
        let acquire = (0..frames.count())
            .map(|_| device.create_semaphore())
            .collect::<Result<Vec<_>>>()?;
        let mut acquire_fences = Vec::with_capacity(acquire.len());
        for _ in 0..acquire.len() {
            // SAFETY: an empty create info.
            let fence = s.vk(unsafe { s.raw.create_fence(&vk::FenceCreateInfo::default(), None) });
            match fence {
                Ok(f) => acquire_fences.push((f, false)),
                Err(e) => {
                    for (f, _) in acquire_fences {
                        // SAFETY: unused.
                        unsafe { s.raw.destroy_fence(f, None) };
                    }
                    return Err(e);
                }
            }
        }
        let maintenance = maintenance(entry, s);
        Ok(Self {
            device: device.clone(),
            queue: frames.queue.clone(),
            surface_fns: ash::khr::surface::Instance::new(entry, &s.instance),
            fns,
            surface,
            config,
            latest_ready: s.plan.has(Capability::FifoLatestReady),
            hdr_fns: s
                .plan
                .has(Capability::HdrMetadata)
                .then(|| ash::ext::hdr_metadata::Device::new(&s.instance, &s.raw)),
            hdr: None,
            native_caps: s
                .plan
                .has(Capability::DisplayNativeHdr)
                .then(|| ash::khr::get_surface_capabilities2::Instance::new(entry, &s.instance)),
            chain: None,
            outstanding: vec![None; acquire.len()],
            acquire,
            acquire_fences,
            maintenance,
            present_wait: (s.plan.has(Capability::PresentId)
                && s.plan.has(Capability::PresentWait))
            .then(|| ash::khr::present_wait::Device::new(&s.instance, &s.raw)),
            fences: Vec::new(),
            spare_fences: Vec::new(),
            old: Vec::new(),
            present_queue: None,
            fences_doubtful: false,
            generation: 0,
            recreations: 0,
            stale: false,
            output_change: None,
            suboptimal: Suboptimal::Settled,
            owned_surface: None,
            #[cfg(all(windows, feature = "dxgi"))]
            dxgi: Dxgi::default(),
        })
    }

    /// The surface's capabilities now.
    ///
    /// # Errors
    ///
    /// The surface is lost.
    pub fn capabilities(&self) -> Result<SurfaceCapabilities> {
        let s = &*self.device.shared;
        // SAFETY: a live surface of the instance (`new`'s promise).
        let caps = unsafe {
            self.surface_fns
                .get_physical_device_surface_capabilities(s.physical, self.surface)?
        };
        Ok(surface_capabilities(&caps))
    }

    /// The formats and colour spaces the surface offers now.
    ///
    /// # Errors
    ///
    /// The surface is lost.
    pub fn surface_formats(&self) -> Result<Vec<vk::SurfaceFormatKHR>> {
        let s = &*self.device.shared;
        // SAFETY: a live surface of the instance (`new`'s promise).
        Ok(unsafe {
            self.surface_fns
                .get_physical_device_surface_formats(s.physical, self.surface)?
        })
    }

    /// The surface's format for `encoding` by numerobis's order
    /// ([`surface_format`](policy::surface_format)), by majestix-core's
    /// name; `None` when it offers none or none majestix-core names.
    ///
    /// # Errors
    ///
    /// The surface is lost.
    pub fn surface_format(
        &self,
        encoding: policy::Encoding,
    ) -> Result<Option<majestix_core::desc::Format>> {
        let chosen = policy::surface_format(&offered(&self.surface_formats()?), encoding);
        Ok(chosen.and_then(|f| {
            crate::format::to_desc(vk::Format::from_raw(i32::try_from(f.format).ok()?))
        }))
    }

    /// The swapchain's extent, format, output and mode, if there is one.
    #[must_use]
    pub fn current(&self) -> Option<(vk::Extent2D, vk::Format, Output, PresentMode)> {
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(c) = &self.dxgi.chain {
            return Some((c.extent, dxgi::FORMAT, dxgi::OUTPUT, c.mode));
        }
        self.chain.as_ref().map(|c| {
            (
                c.extent,
                vk::Format::from_raw(i32::try_from(c.format.format).unwrap_or(0)),
                c.output,
                c.mode,
            )
        })
    }

    /// The output the swapchain changed to since this was last asked, once:
    /// for the first swapchain when it isn't the first of
    /// [`PresentConfig::outputs`] (the surface lacks it, so the presenter
    /// fell back, down to sRGB), later when a rebuild picked another (the
    /// window moved to a monitor with or without HDR). The renderer then
    /// rebuilds what depends on the output (pipelines for the format, its
    /// tone mapping).
    pub fn take_output_change(&mut self) -> Option<Output> {
        self.output_change.take()
    }

    /// The swapchain's images, for views or framebuffers of the host's
    /// own. Stale after the next recreate.
    #[must_use]
    pub fn images(&self) -> &[Image] {
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(c) = &self.dxgi.chain {
            return &c.images;
        }
        self.chain.as_ref().map_or(&[], |c| &c.images)
    }

    /// [`images`](Self::images)' views, the presenter's own.
    #[must_use]
    pub fn views(&self) -> &[ImageView] {
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(c) = &self.dxgi.chain {
            return &c.views;
        }
        self.chain.as_ref().map_or(&[], |c| &c.views)
    }

    /// Lets [`PresentConfig::dynamic_hdr`] present through DXGI on window
    /// `hwnd`, submitting the chain's own hand-overs on `queue` (the
    /// frames'). Takes effect at the next swapchain.
    ///
    /// # Safety
    ///
    /// `hwnd` is the window of the presenter's surface and outlives the
    /// presenter.
    #[cfg(all(windows, feature = "dxgi"))]
    pub unsafe fn set_dxgi_window(&mut self, hwnd: isize, queue: &Queue) {
        self.dxgi.target = Some(dxgi::Target {
            hwnd,
            queue: queue.clone(),
        });
        self.dxgi.error = None;
        self.stale = true;
    }

    /// Whether frames go through DXGI now, so HDR10+ reaches the display.
    #[must_use]
    pub fn dynamic_hdr(&self) -> bool {
        #[cfg(all(windows, feature = "dxgi"))]
        return self.dxgi.chain.is_some();
        #[cfg(not(all(windows, feature = "dxgi")))]
        false
    }

    /// Why frames don't go through DXGI though asked to, if a chain failed.
    #[must_use]
    pub fn dynamic_hdr_error(&self) -> Option<&str> {
        #[cfg(all(windows, feature = "dxgi"))]
        return self.dxgi.error.as_deref();
        #[cfg(not(all(windows, feature = "dxgi")))]
        None
    }

    /// HDR10+ (an ITU-T T.35 ST 2094-40 payload, at most 72 bytes) for the
    /// next present. Returns whether it will reach the display: only
    /// through DXGI ([`dynamic_hdr`](Self::dynamic_hdr)).
    pub fn set_hdr10_plus(&mut self, payload: &[u8]) -> bool {
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(chain) = &mut self.dxgi.chain
            && payload.len() <= 72
        {
            let mut data = [0; 72];
            data[..payload.len()].copy_from_slice(payload);
            chain.dynamic = Some(data);
            return true;
        }
        let _ = payload;
        false
    }

    /// Asks for a new swapchain at the next acquire (a setting changed).
    pub fn invalidate(&mut self) {
        self.stale = true;
    }

    /// Whether the device can give swapchains HDR metadata
    /// ([`Capability::HdrMetadata`]).
    #[must_use]
    pub fn hdr_metadata_supported(&self) -> bool {
        self.hdr_fns.is_some()
    }

    /// Whether the display dims locally in [`Output::DisplayNative`]
    /// (`VkDisplayNativeHdrSurfaceCapabilitiesAMD`); `None` without
    /// [`Capability::DisplayNativeHdr`].
    #[must_use]
    pub fn local_dimming_supported(&self) -> Option<bool> {
        let fns = self.native_caps.as_ref()?;
        let mut native = vk::DisplayNativeHdrSurfaceCapabilitiesAMD::default();
        let mut caps = vk::SurfaceCapabilities2KHR::default().push_next(&mut native);
        let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(self.surface);
        // SAFETY: a live surface of the instance, which has the extension
        // (the capability's dependency).
        unsafe {
            fns.get_physical_device_surface_capabilities2(
                self.device.shared.physical,
                &info,
                &mut caps,
            )
        }
        .ok()?;
        Some(native.local_dimming_support == vk::TRUE)
    }

    /// The HDR metadata (`vkSetHdrMetadataEXT`) for the swapchain now and
    /// every one made after it; `None` gives the next ones none. Returns
    /// whether it reached a swapchain: not without the capability or
    /// before the first acquire.
    pub fn set_hdr_metadata(&mut self, metadata: Option<Hdr10>) -> bool {
        self.hdr = metadata;
        #[cfg(all(windows, feature = "dxgi"))]
        if self.dxgi.chain.is_some() {
            self.dxgi.hdr_pending = self.hdr.is_some();
            return self.dxgi.hdr_pending;
        }
        self.send_hdr()
    }

    /// Hands [`Self::hdr`] to the current swapchain.
    fn send_hdr(&self) -> bool {
        let (Some(fns), Some(hdr), Some(chain)) = (&self.hdr_fns, &self.hdr, &self.chain) else {
            return false;
        };
        let m = HdrMetadata::from(hdr);
        let xy = |c: numerobis::vulkan::color_space::XyColor| vk::XYColorEXT { x: c.x, y: c.y };
        let metadata = vk::HdrMetadataEXT::default()
            .display_primary_red(xy(m.display_primary_red))
            .display_primary_green(xy(m.display_primary_green))
            .display_primary_blue(xy(m.display_primary_blue))
            .white_point(xy(m.white_point))
            .max_luminance(m.max_luminance)
            .min_luminance(m.min_luminance)
            .max_content_light_level(m.max_content_light_level)
            .max_frame_average_light_level(m.max_frame_average_light_level);
        // SAFETY: a live swapchain of this device, which has the extension.
        unsafe { fns.set_hdr_metadata(&[chain.handle.raw], &[metadata]) };
        true
    }

    /// Changes the config; the next acquire makes a swapchain with it.
    /// Where only the pacing, the mode asked for or
    /// [`max_queued`](PresentConfig::max_queued) changed, the swapchain
    /// keeps going if it can switch its present mode
    /// ([`set_pacing`](Self::set_pacing)).
    pub fn set_config(&mut self, config: PresentConfig) {
        let same_chain = config.outputs == self.config.outputs
            && config.usage == self.config.usage
            && config.local_dimming == self.config.local_dimming
            && config.dynamic_hdr == self.config.dynamic_hdr;
        let (pacing, requested) = (config.pacing, config.requested);
        self.config = config;
        if same_chain {
            self.switch_mode(pacing, requested);
            return;
        }
        self.stale = true;
        #[cfg(all(windows, feature = "dxgi"))]
        {
            self.dxgi.error = None;
        }
    }

    /// Changes how frames meet the display (vsync on or off). Returns
    /// whether the swapchain switched its present mode in place (swapchain
    /// maintenance, the mode among those it was made able to switch to);
    /// otherwise the next acquire makes a new swapchain.
    pub fn set_pacing(&mut self, pacing: Pacing) -> bool {
        self.switch_mode(pacing, self.config.requested)
    }

    fn switch_mode(&mut self, pacing: Pacing, requested: Option<PresentMode>) -> bool {
        self.config.pacing = pacing;
        self.config.requested = requested;
        #[cfg(all(windows, feature = "dxgi"))]
        if self.dxgi.chain.is_some() {
            self.stale = true;
            return false;
        }
        let Some(chain) = &mut self.chain else {
            return false;
        };
        let mode = policy::present_mode(&chain.offered, pacing, requested, self.latest_ready);
        if mode == chain.mode {
            return true;
        }
        if chain.modes.contains(&mode) {
            chain.mode = mode;
            return true;
        }
        self.stale = true;
        false
    }

    /// Whether [`PresentConfig::max_queued`] can hold frames back: the
    /// device has present ids and waits.
    #[must_use]
    pub fn paced(&self) -> bool {
        self.present_wait.is_some()
    }

    /// Whether old swapchains go by present fences and acquired images can
    /// be given back ([`Capability::SwapchainMaintenance1`]).
    #[must_use]
    pub fn has_maintenance(&self) -> bool {
        self.maintenance.is_some()
    }

    /// Swapchains made so far (for tests).
    #[doc(hidden)]
    #[must_use]
    pub fn recreations(&self) -> u64 {
        self.recreations
    }

    /// The next image for `frame`, the window being `window` pixels;
    /// `None` while the window has none (minimized) or no image came within
    /// [`ACQUIRE_TIMEOUT_NS`] (a hidden window under FIFO): skip drawing to
    /// the screen.
    ///
    /// # Errors
    ///
    /// The surface or device is lost, or out of memory.
    ///
    /// # Panics
    ///
    /// When `frame` is of another device's ring.
    pub fn acquire(&mut self, frame: &Frame<'_>, window: Extent) -> Result<Option<Acquired>> {
        let slot = frame.slot();
        assert_eq!(
            slot.device, self.device.shared.id,
            "frame of another device"
        );
        let slot = slot.index as usize;
        self.reap()?;
        if let Some(held) = self.outstanding[slot] {
            self.give_back(slot, held)?;
        }
        self.pace()?;
        for _ in 0..2 {
            if (!self.has_chain()
                || self.stale
                || self.dxgi_resized(window)
                || self.window_resized(window)
                || self.surface_resized(window))
                && !self.recreate(window)?
            {
                return Ok(None);
            }
            #[cfg(all(windows, feature = "dxgi"))]
            if let Some(chain) = &mut self.dxgi.chain {
                let semaphore = self.acquire[slot];
                let index = chain.acquire(semaphore.raw)?;
                self.outstanding[slot] = Some((u64::MAX, u32::try_from(index).unwrap_or(0)));
                return Ok(Some(Acquired {
                    index: u32::try_from(index).unwrap_or(0),
                    image: chain.images[index],
                    view: chain.views[index],
                    wait: semaphore,
                    signal: chain.ready[index],
                    extent: chain.extent,
                    swapchain: None,
                    slot,
                }));
            }
            let fence = self.arm_acquire_fence(slot)?;
            let chain = self.chain.as_ref().expect("made above");
            let semaphore = self.acquire[slot];
            // The semaphore is shown in `Acquired`: not named meanwhile.
            let external = crate::device::lock(&self.device.shared.external);
            // SAFETY: a live swapchain, semaphore and fence of this device;
            // the semaphore has no signal pending (its last acquire was
            // waited by its frame, whose fence `Frames::begin` waited, or
            // dropped and replaced by `give_back`), the fence is unsignalled.
            let acquired = unsafe {
                self.fns.acquire_next_image(
                    chain.handle.raw,
                    ACQUIRE_TIMEOUT_NS,
                    semaphore.raw,
                    fence,
                )
            };
            drop(external);
            // Only an acquired image signals the fence.
            self.acquire_fences[slot].1 = acquired.is_ok();
            let chain = self.chain.as_ref().expect("made above");
            match acquired {
                Ok((index, suboptimal)) => {
                    if suboptimal {
                        let extent = Extent::new(chain.extent.width, chain.extent.height);
                        let current = self.capabilities().ok().and_then(|c| c.current());
                        self.stale =
                            policy::recreate(policy::result::SUBOPTIMAL, extent, || current)
                                .unwrap_or(true);
                        // Where the window sets the size (Wayland) there is no size to
                        // compare: SUBOPTIMAL asks for other buffers (Mesa, when the
                        // compositor's feedback offers better modifiers, as for direct
                        // scanout). One new chain answers it; a chain that is itself
                        // suboptimal stays, so a driver that always says it can't loop.
                        if !self.stale
                            && current.is_none()
                            && self.suboptimal == Suboptimal::Settled
                        {
                            self.stale = true;
                            self.suboptimal = Suboptimal::Remaking;
                        }
                    }
                    let i = index as usize;
                    self.outstanding[slot] = Some((chain.generation, index));
                    return Ok(Some(Acquired {
                        index,
                        image: chain.images[i],
                        view: chain.views[i],
                        wait: semaphore,
                        signal: chain.ready[i],
                        extent: chain.extent,
                        swapchain: Some(chain.handle),
                        slot,
                    }));
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
                // No image in time: the compositor holds them (a hidden window on
                // Wayland under FIFO). The semaphore stayed unsignalled; skip the frame.
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(None),
                Err(e) => return Err(self.device.shared.note(e)),
            }
        }
        Ok(None)
    }

    /// The image slot `slot` acquired and dropped, and its semaphore,
    /// which is signalled with no wait to come. With swapchain maintenance
    /// the image goes back to the swapchain; without, a new swapchain gives
    /// every image back. The frame that held it finished (its slot's fence
    /// was waited for this frame), so the device doesn't use it.
    fn give_back(&mut self, slot: usize, (generation, index): (u64, u32)) -> Result<()> {
        self.outstanding[slot] = None;
        let old = std::mem::replace(&mut self.acquire[slot], self.device.create_semaphore()?);
        let (fence, armed) = self.acquire_fences[slot];
        if armed {
            // Signalled with the semaphore: once it is, the semaphore has
            // no signal pending, and may go.
            let s = &*self.device.shared;
            // SAFETY: a fence of this device an acquire signals.
            match unsafe { s.raw.wait_for_fences(&[fence], true, fence_ns(s)) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => return Err(Error::Timeout),
                Err(e) => return Err(s.note(e)),
            }
        } else {
            // A DXGI chain's: its own submit signals it.
            self.device.wait_idle()?;
        }
        self.device.retire(old);
        let released = match (&self.maintenance, &self.chain) {
            (Some(m), Some(chain)) if chain.generation == generation => {
                let indices = [index];
                let info = vk::ReleaseSwapchainImagesInfoEXT::default()
                    .swapchain(chain.handle.raw)
                    .image_indices(&indices);
                let s = &*self.device.shared;
                // SAFETY: an image acquired from this live swapchain and
                // never presented, which the device no longer uses.
                let r = unsafe { (m.release)(s.raw.handle(), &raw const info) };
                if r != vk::Result::SUCCESS {
                    return Err(s.note(r));
                }
                true
            }
            // An old chain's image goes with that chain.
            (Some(_), _) => generation != u64::MAX,
            (None, _) => false,
        };
        if !released {
            self.stale = true;
        }
        Ok(())
    }

    /// The acquire fence of `slot`, unsignalled, for the next acquire.
    fn arm_acquire_fence(&mut self, slot: usize) -> Result<vk::Fence> {
        let s = &*self.device.shared;
        let (fence, armed) = self.acquire_fences[slot];
        if armed {
            // Signalled when the image came, which the frame waited for.
            // SAFETY: a fence of this device.
            match unsafe { s.raw.wait_for_fences(&[fence], true, fence_ns(s)) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => return Err(Error::Timeout),
                Err(e) => return Err(s.note(e)),
            }
            // SAFETY: signalled, no acquire pending on it.
            s.vk(unsafe { s.raw.reset_fences(&[fence]) })?;
            self.acquire_fences[slot].1 = false;
        }
        Ok(fence)
    }

    /// Waits until at most [`PresentConfig::max_queued`] presents are on
    /// their way, where the device has present waits.
    fn pace(&mut self) -> Result<()> {
        let (Some(wait), Some(queued), Some(chain)) =
            (&self.present_wait, self.config.max_queued, &self.chain)
        else {
            return Ok(());
        };
        let Some(id) = chain
            .last_id
            .checked_sub(u64::from(queued))
            .filter(|&id| id > 0)
        else {
            return Ok(());
        };
        // SAFETY: a live swapchain of this device, presented with ids up
        // to `last_id`; only this presenter touches it.
        match unsafe { wait.wait_for_present(chain.handle.raw, id, ACQUIRE_TIMEOUT_NS) } {
            // Late or not shown (a hidden window): acquire all the same.
            Ok(()) | Err(vk::Result::TIMEOUT) => Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                Ok(())
            }
            Err(e) => Err(self.device.shared.note(e)),
        }
    }

    /// A fence for a present: a spare one, else a new one.
    fn take_fence(&mut self) -> Result<vk::Fence> {
        if let Some(f) = self.spare_fences.pop() {
            return Ok(f);
        }
        let s = &*self.device.shared;
        // SAFETY: an empty create info.
        s.vk(unsafe { s.raw.create_fence(&vk::FenceCreateInfo::default(), None) })
    }

    /// Takes in the present fences that signalled: their chains' counts go
    /// down, and old chains with none left go to the device's retire queue.
    fn reap(&mut self) -> Result<()> {
        let s = &*self.device.shared;
        let mut i = 0;
        while i < self.fences.len() {
            let (fence, signals) = self.fences[i];
            // SAFETY: a fence of this device.
            let done = s.vk(unsafe { s.raw.get_fence_status(fence) })?;
            if !done {
                i += 1;
                continue;
            }
            self.fences.swap_remove(i);
            // SAFETY: signalled, nothing pending on it.
            s.vk(unsafe { s.raw.reset_fences(&[fence]) })?;
            self.spare_fences.push(fence);
            let Signals::Present(generation) = signals;
            if let Some(c) = self
                .chain
                .iter_mut()
                .chain(self.old.iter_mut())
                .find(|c| c.generation == generation)
            {
                c.presenting = c.presenting.saturating_sub(1);
            }
        }
        let mut k = 0;
        while k < self.old.len() {
            if self.old[k].presenting == 0 {
                let chain = self.old.swap_remove(k);
                self.retire(chain);
            } else {
                k += 1;
            }
        }
        Ok(())
    }

    /// Waits until the presentation engine is done with every present so
    /// far: through their fences, else the present queue.
    fn wait_presents(&mut self) -> Result<()> {
        let s = &*self.device.shared;
        if self.maintenance.is_some() && !self.fences_doubtful {
            let pending: Vec<vk::Fence> = self.fences.iter().map(|&(f, _)| f).collect();
            if !pending.is_empty() {
                // SAFETY: fences of this device.
                match unsafe { s.raw.wait_for_fences(&pending, true, fence_ns(s)) } {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => return Err(Error::Timeout),
                    Err(e) => return Err(s.note(e)),
                }
            }
            return self.reap();
        }
        if let Some(queue) = &self.present_queue {
            // SAFETY: a queue of this device, locked for the call.
            queue.with_raw(|q| s.vk(unsafe { s.raw.queue_wait_idle(q) }))?;
        }
        Ok(())
    }

    /// Presents `acquired` on `queue`, after its frame was submitted.
    ///
    /// # Errors
    ///
    /// The surface or device is lost.
    ///
    /// # Panics
    ///
    /// When `acquired` is of another swapchain (one recreated since).
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taken, so an image is presented once"
    )]
    pub fn present(&mut self, queue: &Queue, acquired: Acquired) -> Result<()> {
        self.outstanding[acquired.slot] = None;
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(chain) = &mut self.dxgi.chain {
            assert!(acquired.swapchain.is_none(), "image of an old swapchain");
            let hdr = std::mem::take(&mut self.dxgi.hdr_pending)
                .then_some(self.hdr.as_ref())
                .flatten();
            if let Err(e) = chain.present(acquired.index as usize, hdr)? {
                // Back to Vulkan's swapchain at the next acquire.
                self.dxgi.error = Some(e);
                self.stale = true;
            }
            return Ok(());
        }
        let chain = self.chain.as_ref().expect("present without a swapchain");
        assert_eq!(
            acquired.swapchain,
            Some(chain.handle),
            "image of an old swapchain"
        );
        let fence = if self.maintenance.is_some() {
            Some(self.take_fence()?)
        } else {
            None
        };
        let chain = self.chain.as_mut().expect("present without a swapchain");
        let waits = [acquired.signal.raw];
        let swapchains = [chain.handle.raw];
        let indices = [acquired.index];
        let fences = [fence.unwrap_or_default()];
        let modes = [vk::PresentModeKHR::from_raw(
            i32::try_from(chain.mode.raw()).unwrap_or(2),
        )];
        let ids = [chain.last_id + 1];
        let mut fence_info = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut mode_info = vk::SwapchainPresentModeInfoEXT::default().present_modes(&modes);
        let mut id_info = vk::PresentIdKHR::default().present_ids(&ids);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if fence.is_some() {
            info = info.push_next(&mut fence_info);
        }
        // The mode `set_pacing` switched to, for this present and on.
        if chain.modes.len() > 1 {
            info = info.push_next(&mut mode_info);
        }
        if self.present_wait.is_some() {
            info = info.push_next(&mut id_info);
            chain.last_id += 1;
        }
        let generation = chain.generation;
        self.present_queue = Some(queue.clone());
        let presented = queue.with_raw(|q| {
            let _external = crate::device::lock(&self.device.shared.external);
            // SAFETY: a live swapchain, an image acquired from it, the
            // semaphore its frame signals (not named meanwhile); the queue
            // is locked.
            unsafe { self.fns.queue_present(q, &info) }
        });
        let result = match presented {
            Ok(false) => vk::Result::SUCCESS,
            Ok(true) => vk::Result::SUBOPTIMAL_KHR,
            Err(e) => e,
        };
        if let Some(fence) = fence {
            // Out of date still runs the present's waits and signals the
            // fence; past other errors it may never signal.
            if matches!(
                result,
                vk::Result::SUCCESS
                    | vk::Result::SUBOPTIMAL_KHR
                    | vk::Result::ERROR_OUT_OF_DATE_KHR
            ) {
                self.fences.push((fence, Signals::Present(generation)));
                if let Some(c) = &mut self.chain {
                    c.presenting += 1;
                }
            } else {
                self.fences_doubtful = true;
            }
        }
        let chain = self.chain.as_ref().expect("present without a swapchain");
        let extent = Extent::new(chain.extent.width, chain.extent.height);
        match policy::recreate(result.as_raw(), extent, || {
            self.capabilities().ok().and_then(|c| c.current())
        }) {
            Ok(again) => {
                self.stale |= again;
                Ok(())
            }
            Err(e) => Err(self.device.shared.note(vk::Result::from_raw(e))),
        }
    }

    /// A new swapchain for a window of `window` pixels; `false` when it
    /// has none (the old one, if any, stays).
    #[expect(
        clippy::too_many_lines,
        reason = "query, choose, create, list: one recreate"
    )]
    fn recreate(&mut self, window: Extent) -> Result<bool> {
        let device = self.device.clone();
        let s = &*device.shared;
        let caps = self.capabilities()?;
        // A window of no size where the window sets the size: minimized,
        // not a 1x1 chain (numerobis 0.9.1 clamps it to the minimum).
        if caps.current().is_none() && window.width == 0 && window.height == 0 {
            return Ok(false);
        }
        let Some(extent) = caps.extent(window) else {
            return Ok(false);
        };
        let sized_by_window = caps
            .current()
            .is_none()
            .then_some((window.width, window.height));
        // SAFETY: a live surface of the instance.
        let (formats, modes) = unsafe {
            (
                self.surface_fns
                    .get_physical_device_surface_formats(s.physical, self.surface)?,
                self.surface_fns
                    .get_physical_device_surface_present_modes(s.physical, self.surface)?,
            )
        };
        let offered = offered(&formats);
        #[expect(
            clippy::cast_sign_loss,
            reason = "VkPresentModeKHR values are positive"
        )]
        let modes: Vec<u32> = modes.iter().map(|m| m.as_raw() as u32).collect();
        let (output, format) = policy::output_format(&offered, &self.config.outputs)
            .or_else(|| {
                policy::surface_format(&offered, policy::Encoding::Srgb)
                    .map(|f| (Output::Sdr(policy::Encoding::Srgb), f))
            })
            .ok_or(Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED))?;
        // What was shown before (or wanted, for the first chain): a
        // different output now is said once.
        let before = self
            .current()
            .map(|(_, _, o, _)| o)
            .or_else(|| self.config.outputs.first().copied());
        #[cfg(all(windows, feature = "dxgi"))]
        if self.recreate_dxgi(output, &caps, window, extent)? {
            if before != Some(dxgi::OUTPUT) {
                self.output_change = Some(dxgi::OUTPUT);
            }
            return Ok(true);
        }
        if before != Some(output) {
            self.output_change = Some(output);
        }
        let mode = policy::present_mode(
            &modes,
            self.config.pacing,
            self.config.requested,
            self.latest_ready,
        );
        // The modes to switch between in place, and how a frame of the old
        // size is shown while a resize settles.
        let (switchable, scaling) = self.maintenance_info(mode, &modes);
        let wanted = self.config.usage.as_raw();
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::from_raw(wanted & caps.supported_usage_flags);
        let count = caps.image_count(u32::try_from(self.acquire.len()).unwrap_or(2) + 1);
        let raw_format = vk::Format::from_raw(i32::try_from(format.format).unwrap_or(0));
        let extent = vk::Extent2D {
            width: extent.width,
            height: extent.height,
        };
        // A DXGI chain leaves the window before Vulkan's comes.
        #[cfg(all(windows, feature = "dxgi"))]
        drop(self.dxgi.chain.take());
        let old = self.chain.take();
        // FreeSync 2's local dimming, only where the display has it.
        let mut native = vk::SwapchainDisplayNativeHdrCreateInfoAMD::default()
            .local_dimming_enable(
                self.config.local_dimming && self.local_dimming_supported() == Some(true),
            );
        let native_hdr = output == Output::DisplayNative && self.native_caps.is_some();
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(raw_format)
            .image_color_space(vk::ColorSpaceKHR::from_raw(
                i32::try_from(format.color_space).unwrap_or(0),
            ))
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::from_raw(
                caps.current_transform,
            ))
            .composite_alpha(vk::CompositeAlphaFlagsKHR::from_raw(caps.composite_alpha()))
            .present_mode(vk::PresentModeKHR::from_raw(
                i32::try_from(mode.raw()).unwrap_or(2),
            ))
            .clipped(true)
            .old_swapchain(
                old.as_ref()
                    .map_or(vk::SwapchainKHR::null(), |c| c.handle.raw),
            );
        if native_hdr {
            info = info.push_next(&mut native);
        }
        let raw_modes: Vec<vk::PresentModeKHR> = switchable
            .iter()
            .map(|m| vk::PresentModeKHR::from_raw(i32::try_from(m.raw()).unwrap_or(2)))
            .collect();
        let mut modes_info =
            vk::SwapchainPresentModesCreateInfoEXT::default().present_modes(&raw_modes);
        if switchable.len() > 1 {
            info = info.push_next(&mut modes_info);
        }
        let mut scaling_info = scaling;
        if let Some(scaling) = &mut scaling_info {
            info = info.push_next(scaling);
        }
        // SAFETY: a live surface; the old swapchain is live and goes below.
        let created = unsafe { self.fns.create_swapchain(&info, None) };
        if let Some(old) = old {
            self.let_go(old)?;
        }
        let raw = s.vk(created)?;
        self.recreations += 1;
        let handle = Swapchain {
            raw,
            id: s.registry.insert(Kind::Swapchain, raw.as_raw(), 0, 0),
        };
        // SAFETY: created with this format, extent and usage just now.
        let images = unsafe {
            self.device
                .swapchain_images(handle, raw_format, extent, usage)?
        };
        let mut views = Vec::with_capacity(images.len());
        let mut ready = Vec::with_capacity(images.len());
        for &image in &images {
            views.push(self.device.create_image_view(&crate::ViewDesc::d2(image))?);
            ready.push(self.device.create_semaphore()?);
        }
        self.chain = Some(Chain {
            handle,
            images,
            views,
            ready,
            format,
            output,
            mode,
            extent,
            usage,
            window: sized_by_window,
            offered: modes,
            modes: switchable,
            presenting: 0,
            generation: self.generation,
            last_id: 0,
        });
        self.generation += 1;
        self.stale = false;
        self.suboptimal = match self.suboptimal {
            Suboptimal::Remaking => Suboptimal::Remade,
            Suboptimal::Settled | Suboptimal::Remade => Suboptimal::Settled,
        };
        self.send_hdr();
        Ok(true)
    }

    /// Whether there is a swapchain (Vulkan's or DXGI's).
    fn has_chain(&self) -> bool {
        #[cfg(all(windows, feature = "dxgi"))]
        if self.dxgi.chain.is_some() {
            return true;
        }
        self.chain.is_some()
    }

    /// Whether the window's size left the DXGI chain's (DXGI says nothing
    /// as Vulkan's `OUT_OF_DATE` does).
    #[cfg(all(windows, feature = "dxgi"))]
    fn dxgi_resized(&self, window: Extent) -> bool {
        self.dxgi.chain.is_some() && self.dxgi.window != (window.width, window.height)
    }

    #[cfg(not(all(windows, feature = "dxgi")))]
    #[expect(clippy::unused_self, reason = "the Windows one reads the DXGI chain")]
    fn dxgi_resized(&self, _window: Extent) -> bool {
        false
    }

    /// The surface's size left the chain's while the driver said nothing:
    /// not every driver reports `OUT_OF_DATE` or `SUBOPTIMAL` on a resize
    /// (some scale the old size). Asked only when the window's size differs
    /// from the chain's, and decided by the surface's own size, so a host
    /// passing another size than the surface's costs a query, never a new
    /// chain per frame.
    fn surface_resized(&self, window: Extent) -> bool {
        let Some(chain) = self.chain.as_ref().filter(|c| c.window.is_none()) else {
            return false;
        };
        if (window.width, window.height) == (chain.extent.width, chain.extent.height) {
            return false;
        }
        self.capabilities()
            .ok()
            .and_then(|c| c.current())
            .is_some_and(|now| (now.width, now.height) != (chain.extent.width, chain.extent.height))
    }

    /// The window changed size under a chain whose surface leaves the size
    /// to the window (Wayland): nothing else would tell.
    fn window_resized(&self, window: Extent) -> bool {
        self.chain
            .as_ref()
            .and_then(|c| c.window)
            .is_some_and(|made| made != (window.width, window.height))
    }

    /// A DXGI chain instead of Vulkan's, when the config asks for one, the
    /// output is HDR10 and the window and device allow it; `false` (and
    /// the reason kept) otherwise.
    #[cfg(all(windows, feature = "dxgi"))]
    fn recreate_dxgi(
        &mut self,
        output: Output,
        caps: &SurfaceCapabilities,
        window: Extent,
        extent: Extent,
    ) -> Result<bool> {
        let wanted = self.config.dynamic_hdr
            && matches!(output, Output::Hdr10(_))
            && self.dxgi.error.is_none();
        let Some(target) = self.dxgi.target.clone().filter(|_| wanted) else {
            return Ok(false);
        };
        if !dxgi::supported(&self.device) {
            self.dxgi.error = Some(
                "the device lacks Vulkan 1.1, timeline semaphores or Win32 handles".to_owned(),
            );
            return Ok(false);
        }
        self.device.wait_idle()?;
        drop(self.dxgi.chain.take());
        // DXGI takes the window only once Vulkan's swapchain is gone.
        if let Some(old) = self.chain.take() {
            // SAFETY: the device is idle, and nothing recorded in this frame
            // names the old images yet (they are acquired first).
            unsafe { self.destroy_now(old) };
        }
        let count = caps.image_count(u32::try_from(self.acquire.len()).unwrap_or(2) + 1);
        let frames = u32::try_from(self.acquire.len()).unwrap_or(2);
        let extent = vk::Extent2D {
            width: extent.width,
            height: extent.height,
        };
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | self.config.usage;
        // SAFETY: no Vulkan swapchain is on the window, the device is idle
        // and `supported` holds.
        let made = unsafe {
            dxgi::Chain::new(
                &self.device,
                &target,
                extent,
                count,
                frames,
                (self.config.pacing, self.config.requested),
                usage,
            )
        };
        match made {
            Ok(chain) => {
                self.dxgi.chain = Some(chain);
                self.dxgi.window = (window.width, window.height);
                self.dxgi.hdr_pending = self.hdr.is_some();
                self.stale = false;
                Ok(true)
            }
            Err(e) => {
                self.dxgi.error = Some(e);
                Ok(false)
            }
        }
    }

    /// Destroys `chain` at once instead of after the frame, so another
    /// API or presenter can take the window now.
    ///
    /// # Safety
    ///
    /// The device no longer uses the chain: its presents finished (the
    /// device is idle, or [`wait_presents`](Self::wait_presents) returned
    /// with no image acquired and unpresented), and nothing recorded since
    /// names its images.
    unsafe fn destroy_now(&self, chain: Chain) {
        let s = &*self.device.shared;
        let Chain {
            handle,
            images,
            views,
            ready,
            ..
        } = chain;
        for image in images {
            self.device.retire(image);
        }
        for view in views {
            self.device.retire(view);
        }
        for semaphore in ready {
            self.device.retire(semaphore);
        }
        if let Some(dead) = s.registry.remove(handle.id) {
            // SAFETY: the caller's promise.
            unsafe { s.destroy(dead) };
        }
    }

    /// An old chain, which its successor replaced: it goes once the
    /// presentation engine is done with it, by its present fences, else
    /// after the present queue is idle (not the device: other queues go
    /// on). The frames that drew into its images signalled what its
    /// presents waited for, so they are done by then too.
    fn let_go(&mut self, old: Chain) -> Result<()> {
        if self.maintenance.is_some() && !self.fences_doubtful {
            if old.presenting == 0 {
                self.retire(old);
            } else {
                self.old.push(old);
            }
            return Ok(());
        }
        self.wait_presents()?;
        self.retire(old);
        Ok(())
    }

    /// With swapchain maintenance: the modes a chain presenting with
    /// `mode` can switch to in place (with `mode` first), of those
    /// `offered`, and the scaling of a frame of the old size while a
    /// resize settles, where every one of them has it.
    fn maintenance_info(
        &self,
        mode: PresentMode,
        offered: &[u32],
    ) -> (
        Vec<PresentMode>,
        Option<vk::SwapchainPresentScalingCreateInfoEXT<'static>>,
    ) {
        let Some(m) = &self.maintenance else {
            return (Vec::new(), None);
        };
        let physical = self.device.shared.physical;
        let raw =
            |m: PresentMode| vk::PresentModeKHR::from_raw(i32::try_from(m.raw()).unwrap_or(2));
        // What the surface says for one present mode.
        let query = |mode: PresentMode, room: &mut [vk::PresentModeKHR]| {
            let mut present_mode = vk::SurfacePresentModeEXT::default().present_mode(raw(mode));
            let info = vk::PhysicalDeviceSurfaceInfo2KHR::default()
                .surface(self.surface)
                .push_next(&mut present_mode);
            let mut compatible = vk::SurfacePresentModeCompatibilityEXT {
                present_mode_count: u32::try_from(room.len()).unwrap_or(0),
                p_present_modes: if room.is_empty() {
                    std::ptr::null_mut()
                } else {
                    room.as_mut_ptr()
                },
                ..Default::default()
            };
            let mut scaling = vk::SurfacePresentScalingCapabilitiesEXT::default();
            let mut caps = vk::SurfaceCapabilities2KHR::default()
                .push_next(&mut compatible)
                .push_next(&mut scaling);
            // SAFETY: a live surface of the instance, which has
            // VK_*_surface_maintenance1 (the capability's dependency); the
            // chains live across the call.
            unsafe {
                m.caps2
                    .get_physical_device_surface_capabilities2(physical, &info, &mut caps)
            }
            .ok()?;
            Some((compatible.present_mode_count, scaling))
        };
        let Some((count, _)) = query(mode, &mut []) else {
            return (Vec::new(), None);
        };
        let mut room = vec![vk::PresentModeKHR::default(); count as usize];
        let Some((count, _)) = query(mode, &mut room) else {
            return (Vec::new(), None);
        };
        room.truncate(count as usize);
        let mut modes = vec![mode];
        for &r in &room {
            #[expect(
                clippy::cast_sign_loss,
                reason = "VkPresentModeKHR values are positive"
            )]
            let r = r.as_raw() as u32;
            if let Some(other) = PresentMode::from_raw(r)
                && other != mode
                && offered.contains(&r)
            {
                modes.push(other);
            }
        }
        // Scaling every mode has: centred, keeping the aspect ratio, else
        // one to one.
        let mut behaviour = vk::PresentScalingFlagsEXT::ASPECT_RATIO_STRETCH
            | vk::PresentScalingFlagsEXT::ONE_TO_ONE;
        let mut gravity_x = vk::PresentGravityFlagsEXT::CENTERED;
        let mut gravity_y = vk::PresentGravityFlagsEXT::CENTERED;
        for &each in &modes {
            let Some((_, scaling)) = query(each, &mut []) else {
                return (modes, None);
            };
            behaviour &= scaling.supported_present_scaling;
            gravity_x &= scaling.supported_present_gravity_x;
            gravity_y &= scaling.supported_present_gravity_y;
        }
        let scaling = [
            vk::PresentScalingFlagsEXT::ASPECT_RATIO_STRETCH,
            vk::PresentScalingFlagsEXT::ONE_TO_ONE,
        ]
        .into_iter()
        .find(|&b| behaviour.contains(b))
        .filter(|_| !gravity_x.is_empty() && !gravity_y.is_empty())
        .map(|b| {
            vk::SwapchainPresentScalingCreateInfoEXT::default()
                .scaling_behavior(b)
                .present_gravity_x(gravity_x)
                .present_gravity_y(gravity_y)
        });
        (modes, scaling)
    }

    fn retire(&self, chain: Chain) {
        for view in chain.views {
            self.device.retire(view);
        }
        for semaphore in chain.ready {
            self.device.retire(semaphore);
        }
        // Retires its images with it.
        self.device.retire(chain.handle);
        let _ = (
            chain.format,
            chain.output,
            chain.mode,
            chain.usage,
            chain.offered,
            chain.modes,
        );
    }

    /// The image usage the swapchain was made with.
    #[must_use]
    pub fn usage(&self) -> vk::ImageUsageFlags {
        #[cfg(all(windows, feature = "dxgi"))]
        if let Some(c) = &self.dxgi.chain {
            return c
                .images
                .first()
                .map_or(vk::ImageUsageFlags::empty(), |i| i.usage);
        }
        self.chain
            .as_ref()
            .map_or(vk::ImageUsageFlags::empty(), |c| c.usage)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        #[cfg(all(windows, feature = "dxgi"))]
        drop(self.dxgi.chain.take());
        // The surface must outlive the swapchain, and the host destroys it
        // or makes the next presenter on it right after: the chains go now.
        // Retired, they waited for the next frame's collection, and a
        // second presenter on the surface failed: NVIDIA on Wayland with a
        // protocol error (`wp_surface_tearing_control_v1` twice), which
        // ends the connection.
        //
        // An image acquired and never presented may still be drawn into
        // by a frame in flight, which no present waited for: then only an
        // idle device says the chain is unused. Otherwise its presents.
        let held = self.outstanding.iter().any(Option::is_some);
        let unused = if held {
            self.device.wait_idle().is_ok()
        } else {
            self.wait_presents().is_ok()
        };
        let chains: Vec<Chain> = self
            .chain
            .take()
            .into_iter()
            .chain(self.old.drain(..))
            .collect();
        for chain in chains {
            if unused {
                // SAFETY: unused (above), and a presenter is dropped
                // between frames: nothing recorded names its images.
                unsafe { self.destroy_now(chain) };
            } else {
                self.retire(chain);
            }
        }
        for semaphore in self.acquire.drain(..) {
            self.device.retire(semaphore);
        }
        let s = &*self.device.shared;
        // Fences an acquire or present may still signal wait for them.
        let pending: Vec<vk::Fence> = self
            .acquire_fences
            .iter()
            .filter(|&&(_, armed)| armed)
            .map(|&(f, _)| f)
            .chain(self.fences.iter().map(|&(f, _)| f))
            .collect();
        // SAFETY: fences of this device.
        let settled = pending.is_empty()
            || unsafe { s.raw.wait_for_fences(&pending, true, fence_ns(s)) }.is_ok()
            || self.device.wait_idle().is_ok();
        if settled {
            let all = self
                .acquire_fences
                .drain(..)
                .map(|(f, _)| f)
                .chain(self.fences.drain(..).map(|(f, _)| f))
                .chain(self.spare_fences.drain(..));
            for fence in all {
                // SAFETY: nothing signals it any more.
                unsafe { s.raw.destroy_fence(fence, None) };
            }
        }
        // After every swapchain on it (destroyed above, or retired before
        // now): the device drops it once those are destroyed.
        if let Some(surface) = self.owned_surface.take() {
            self.device.shared.park(std::sync::Arc::new(surface));
        }
    }
}

/// The device's wait bound in nanoseconds, for `vkWaitForFences`.
fn fence_ns(s: &crate::device::Shared) -> u64 {
    u64::try_from(s.wait_bound().as_nanos()).unwrap_or(u64::MAX)
}

/// The surface's formats as numerobis reads them.
#[expect(
    clippy::cast_sign_loss,
    reason = "VkFormat and VkColorSpaceKHR values are positive"
)]
fn offered(formats: &[vk::SurfaceFormatKHR]) -> Vec<SurfaceFormat> {
    formats
        .iter()
        .map(|f| SurfaceFormat {
            format: f.format.as_raw() as u32,
            color_space: f.color_space.as_raw() as u32,
        })
        .collect()
}
