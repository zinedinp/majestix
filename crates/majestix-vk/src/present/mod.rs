//! Swapchains: created, acquired from, presented and recreated by the
//! policy in [`numerobis::vulkan::swapchain`].
//!
//! [`Presenter`] owns the swapchain of one surface, its images and views,
//! a semaphore per frame slot for acquiring and one per image for
//! presenting. It recreates the swapchain when the surface says so
//! (`OUT_OF_DATE`, or `SUBOPTIMAL` with a changed size), keeps the old one
//! while the window has no pixels, and waits for the device to go idle
//! before a recreate, as a present has no fence to say when the
//! presentation engine is done with its semaphore.

#[cfg(feature = "display")]
pub mod display;
#[cfg(all(windows, feature = "dxgi"))]
mod dxgi;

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
    /// Per frame slot: acquired and not yet presented. The semaphore is
    /// signalled with nothing to wait on it, and the image stays acquired.
    outstanding: Vec<bool>,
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
            outstanding: vec![false; acquire.len()],
            acquire,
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
    pub fn set_config(&mut self, config: PresentConfig) {
        self.config = config;
        self.stale = true;
        #[cfg(all(windows, feature = "dxgi"))]
        {
            self.dxgi.error = None;
        }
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
        if self.outstanding[slot] {
            // Acquired and dropped: its semaphore is signalled with no
            // wait to come, and the image is held. A new swapchain gives
            // every image back.
            let old = std::mem::replace(&mut self.acquire[slot], self.device.create_semaphore()?);
            self.device.wait_idle()?;
            self.device.retire(old);
            self.outstanding[slot] = false;
            self.stale = true;
        }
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
                self.outstanding[slot] = true;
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
            let chain = self.chain.as_ref().expect("made above");
            let semaphore = self.acquire[slot];
            // The semaphore is shown in `Acquired`: not named meanwhile.
            let external = crate::device::lock(&self.device.shared.external);
            // SAFETY: a live swapchain and semaphore of this device; the
            // semaphore has no signal pending (its last acquire was waited
            // by its frame, whose fence `Frames::begin` waited).
            let acquired = unsafe {
                self.fns.acquire_next_image(
                    chain.handle.raw,
                    ACQUIRE_TIMEOUT_NS,
                    semaphore.raw,
                    vk::Fence::null(),
                )
            };
            drop(external);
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
                    self.outstanding[slot] = true;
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
        self.outstanding[acquired.slot] = false;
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
        let waits = [acquired.signal.raw];
        let swapchains = [chain.handle.raw];
        let indices = [acquired.index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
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
        let wanted = self.config.usage.as_raw();
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::from_raw(wanted & caps.supported_usage_flags);
        let count = caps.image_count(u32::try_from(self.acquire.len()).unwrap_or(2) + 1);
        let raw_format = vk::Format::from_raw(i32::try_from(format.format).unwrap_or(0));
        let extent = vk::Extent2D {
            width: extent.width,
            height: extent.height,
        };
        // The presentation engine may still wait on the old swapchain's
        // semaphores, and nothing says when it is done but an idle device.
        self.device.wait_idle()?;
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
        // SAFETY: a live surface; the old swapchain is live and retired below.
        let created = unsafe { self.fns.create_swapchain(&info, None) };
        if let Some(old) = old {
            self.retire(old);
        }
        let raw = s.vk(created)?;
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
        });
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
    /// The device is idle and nothing recorded since names the chain's images.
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

    fn retire(&self, chain: Chain) {
        for view in chain.views {
            self.device.retire(view);
        }
        for semaphore in chain.ready {
            self.device.retire(semaphore);
        }
        // Retires its images with it.
        self.device.retire(chain.handle);
        let _ = (chain.format, chain.output, chain.mode, chain.usage);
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
        let idle = self.device.wait_idle().is_ok();
        #[cfg(all(windows, feature = "dxgi"))]
        drop(self.dxgi.chain.take());
        // The surface must outlive the swapchain, and the host destroys it
        // or makes the next presenter on it right after: the chain goes now.
        // Retired, it waited for the next frame's collection (`wait_idle`
        // collects only up to the epoch before), and a second presenter on
        // the surface failed: NVIDIA on Wayland with a protocol error
        // (`wp_surface_tearing_control_v1` twice), which ends the connection.
        if let Some(chain) = self.chain.take() {
            if idle {
                // SAFETY: the device is idle, and a presenter is dropped
                // between frames: nothing recorded names its images.
                unsafe { self.destroy_now(chain) };
            } else {
                self.retire(chain);
            }
        }
        for semaphore in self.acquire.drain(..) {
            self.device.retire(semaphore);
        }
        let _ = self.device.wait_idle();
        // After every swapchain on it (destroyed above, or retired before
        // now): the device drops it once those are destroyed.
        if let Some(surface) = self.owned_surface.take() {
            self.device.shared.park(std::sync::Arc::new(surface));
        }
    }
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
