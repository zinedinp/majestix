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

pub mod display;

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
}

impl Default for PresentConfig {
    fn default() -> Self {
        Self {
            pacing: Pacing::Vsync,
            requested: None,
            outputs: vec![Output::Sdr(policy::Encoding::Srgb)],
            usage: vk::ImageUsageFlags::empty(),
            local_dimming: true,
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
    swapchain: Swapchain,
    slot: usize,
}

/// The swapchain of one surface.
pub struct Presenter {
    device: Device,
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
}

impl Presenter {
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

    /// The swapchain's extent, format, output and mode, if there is one.
    #[must_use]
    pub fn current(&self) -> Option<(vk::Extent2D, vk::Format, Output, PresentMode)> {
        self.chain.as_ref().map(|c| {
            (
                c.extent,
                vk::Format::from_raw(i32::try_from(c.format.format).unwrap_or(0)),
                c.output,
                c.mode,
            )
        })
    }

    /// The swapchain's images, for views or framebuffers of the host's
    /// own. Stale after the next recreate.
    #[must_use]
    pub fn images(&self) -> &[Image] {
        self.chain.as_ref().map_or(&[], |c| &c.images)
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
    }

    /// The next image for `frame`, the window being `window` pixels;
    /// `None` while the window has none (minimized): skip drawing to the
    /// screen.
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
            if (self.chain.is_none() || self.stale) && !self.recreate(window)? {
                return Ok(None);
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
                    u64::MAX,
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
                        swapchain: chain.handle,
                        slot,
                    }));
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
                Err(e) => return Err(e.into()),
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
        let chain = self.chain.as_ref().expect("present without a swapchain");
        assert_eq!(
            acquired.swapchain, chain.handle,
            "image of an old swapchain"
        );
        self.outstanding[acquired.slot] = false;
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
            Err(e) => Err(Error::Vulkan(vk::Result::from_raw(e))),
        }
    }

    /// A new swapchain for a window of `window` pixels; `false` when it
    /// has none (the old one, if any, stays).
    #[expect(
        clippy::too_many_lines,
        reason = "query, choose, create, list: one recreate"
    )]
    fn recreate(&mut self, window: Extent) -> Result<bool> {
        let s = &*self.device.shared;
        let caps = self.capabilities()?;
        let Some(extent) = caps.extent(window) else {
            return Ok(false);
        };
        // SAFETY: a live surface of the instance.
        let (formats, modes) = unsafe {
            (
                self.surface_fns
                    .get_physical_device_surface_formats(s.physical, self.surface)?,
                self.surface_fns
                    .get_physical_device_surface_present_modes(s.physical, self.surface)?,
            )
        };
        #[expect(
            clippy::cast_sign_loss,
            reason = "VkFormat and VkColorSpaceKHR values are positive"
        )]
        let offered: Vec<SurfaceFormat> = formats
            .iter()
            .map(|f| SurfaceFormat {
                format: f.format.as_raw() as u32,
                color_space: f.color_space.as_raw() as u32,
            })
            .collect();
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
        let old = self.chain.take();
        // FreeSync 2's local dimming, only where the display has it.
        let mut native = vk::SwapchainDisplayNativeHdrCreateInfoAMD::default().local_dimming_enable(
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
        let raw = created?;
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
        });
        self.stale = false;
        self.send_hdr();
        Ok(true)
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
        self.chain
            .as_ref()
            .map_or(vk::ImageUsageFlags::empty(), |c| c.usage)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
        if let Some(chain) = self.chain.take() {
            self.retire(chain);
        }
        for semaphore in self.acquire.drain(..) {
            self.device.retire(semaphore);
        }
        // The surface must outlive the swapchain: destroy it now rather
        // than after a frame, as the host destroys the surface next.
        let _ = self.device.wait_idle();
    }
}
