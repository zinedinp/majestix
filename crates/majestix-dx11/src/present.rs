//! A window's images, through majestix-dxgi's flip-model swap chain.
//!
//! Frames draw into the chain's first buffer: Direct3D 11 shows whichever is
//! due by that name.

use std::time::Duration;

use majestix_core::backend::{self, Pacing};
use majestix_core::desc::{Extent, Format};
use majestix_dxgi::{After, Desc, Factory, SwapFormat, Swapchain, candidates, display_hdr};
use numerobis::directx::vulkan::format::to_vk;
use numerobis::keinbonus::hdr::formats::Hdr10;
use numerobis::present as facts;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::core::Interface as _;

use crate::Direct3D11;
use crate::command::Recorded;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::handle::Texture;

/// How long a frame waits for the display to take another one.
const PATIENCE: Duration = Duration::from_secs(1);

/// What a [`Presenter`] shows, and how.
#[derive(Debug, Clone, Copy)]
pub struct Window<'a> {
    /// The window's handle.
    pub hwnd: isize,
    /// The outputs to try in order, the first one the display takes.
    pub outputs: &'a [facts::Output],
    pub pacing: Pacing,
    /// The frame ring's slots.
    pub frames: u32,
}

/// A window's swap chain.
pub struct Presenter {
    device: Device,
    factory: Factory,
    hwnd: isize,
    outputs: Vec<(facts::Output, SwapFormat)>,
    pacing: facts::Pacing,
    /// Instead of `pacing`'s order.
    mode: Option<facts::PresentMode>,
    frames: u32,
    chain: Option<Swapchain>,
    /// The swap chain's buffer.
    image: Option<Texture>,
    /// How the content was mastered, for this swap chain and the next.
    hdr10: Option<Hdr10>,
    /// The next acquire makes new images.
    stale: bool,
}

/// An image to draw this frame into.
#[derive(Debug, Clone, Copy)]
pub struct Acquired {
    texture: Texture,
}

const fn pacing(p: Pacing) -> Option<facts::Pacing> {
    Some(match p {
        Pacing::Vsync => facts::Pacing::Vsync,
        Pacing::LowLatency => facts::Pacing::LowLatency,
        Pacing::Uncapped => facts::Pacing::Uncapped,
        _ => return None,
    })
}

/// The core's name of what `format`'s images are drawn as.
fn neutral(format: SwapFormat) -> Option<Format> {
    let vk = to_vk(format.view)?;
    Format::ALL.into_iter().find(|f| f.vk_code() == vk)
}

impl Presenter {
    /// Presents to `window`; the swap chain is made with the first
    /// acquire.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] without an output.
    ///
    /// # Safety
    ///
    /// The window is a live one of this process that outlives the
    /// presenter and is presented to by nothing else.
    pub unsafe fn new(device: &Device, factory: &Factory, window: &Window<'_>) -> Result<Self> {
        let outputs = candidates(window.outputs);
        if outputs.is_empty() {
            return Err(Error::Invalid("no output to present"));
        }
        Ok(Self {
            device: device.clone(),
            factory: factory.clone(),
            hwnd: window.hwnd,
            outputs,
            pacing: pacing(window.pacing).unwrap_or(facts::Pacing::Vsync),
            mode: None,
            frames: window.frames,
            chain: None,
            image: None,
            hdr10: None,
            stale: true,
        })
    }

    /// What the shaders write, once there are images.
    #[must_use]
    pub fn output(&self) -> Option<facts::Output> {
        self.chain.as_ref().map(|c| c.output().0)
    }

    /// The format of the images; before there are any, the one tried first.
    #[must_use]
    pub fn format(&self) -> Option<Format> {
        let first = || self.outputs.first().map(|(_, format)| *format);
        neutral(self.chain.as_ref().map(|c| c.output().1).or_else(first)?)
    }

    /// How frames meet the display, once there are images.
    #[must_use]
    pub fn present_mode(&self) -> Option<facts::PresentMode> {
        self.chain.as_ref().map(Swapchain::mode)
    }

    /// Presents with `mode` where DXGI has it, whatever the pacing; `None`
    /// goes by the pacing again. From the next present on.
    pub fn set_present_mode(&mut self, mode: Option<facts::PresentMode>) {
        self.mode = mode;
        if let Some(chain) = &mut self.chain {
            chain.set_pacing(self.pacing, mode);
        }
    }

    /// Other outputs to try from the next acquire on: HDR was switched.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] without an output.
    pub fn set_outputs(&mut self, outputs: &[facts::Output]) -> Result<()> {
        let outputs = candidates(outputs);
        if outputs.is_empty() {
            return Err(Error::Invalid("no output to present"));
        }
        if outputs != self.outputs {
            self.outputs = outputs;
            self.stale = true;
        }
        Ok(())
    }

    /// Whether Windows shows the window's monitor in HDR now; `None` where
    /// it doesn't say.
    #[must_use]
    pub fn display_hdr(&self) -> Option<bool> {
        display_hdr(self.hwnd)
    }

    /// Tells the display how the content was mastered (HDR10), from now on.
    ///
    /// # Errors
    ///
    /// When Windows refuses it.
    pub fn set_hdr10(&mut self, hdr: Option<&Hdr10>) -> Result<()> {
        self.hdr10 = hdr.copied();
        match &self.chain {
            Some(chain) => Ok(chain.set_hdr10(hdr)?),
            // With the images.
            None => Ok(()),
        }
    }

    /// HDR10+'s metadata for the next frame shown.
    ///
    /// # Errors
    ///
    /// Before the first acquire, or when Windows refuses it.
    pub fn set_hdr10_plus(&self, data: &[u8; 72]) -> Result<()> {
        Ok(self.chain()?.set_hdr10_plus(data)?)
    }

    fn chain(&self) -> Result<&Swapchain> {
        self.chain
            .as_ref()
            .ok_or(Error::Invalid("nothing was acquired yet"))
    }

    /// Lets go of the image: Windows makes new ones only once nobody holds
    /// the old.
    fn drop_image(&mut self) -> Result<()> {
        let Some(image) = self.image else {
            return Ok(());
        };
        let s = &*self.device.shared;
        s.release(image.id)?;
        self.image = None;
        // SAFETY: a live context, which lets go of what it still holds; no
        // recording's state is on it that isn't set again.
        unsafe { s.context.ClearState() };
        s.owner.set(0);
        s.flush();
        s.alive()
    }

    fn make_images(&mut self, extent: Extent) -> Result<()> {
        self.drop_image()?;
        let size = facts::Extent {
            width: extent.width,
            height: extent.height,
        };
        let s = &*self.device.shared;
        if let Some(chain) = &mut self.chain {
            chain
                .resize(size, &self.outputs)
                .map_err(|e| s.note(e.into()))?;
        } else {
            let desc = Desc {
                outputs: &self.outputs,
                extent: size,
                in_flight: self.frames,
                pacing: self.pacing,
                mode: self.mode,
                latency: self.frames,
            };
            let device = s.raw.cast().map_err(Error::of("IUnknown"))?;
            // SAFETY: the window is the caller's promise.
            let chain = unsafe { Swapchain::new(&self.factory, &device, self.hwnd, &desc) };
            self.chain = Some(chain.map_err(|e| s.note(e.into()))?);
        }
        let chain = self.chain()?;
        if self.hdr10.is_some() {
            // Without it the display maps by its own guess.
            let _ = chain.set_hdr10(self.hdr10.as_ref());
        }
        let (_, format) = chain.output();
        let neutral = neutral(format).ok_or(Error::Invalid(
            "a swap chain format majestix has no name for",
        ))?;
        let raw: ID3D11Texture2D = chain.buffer(0)?;
        let raw = raw.cast().map_err(Error::of("a texture"))?;
        self.image = Some(s.adopt_texture(raw, neutral, format.view, extent));
        self.stale = false;
        Ok(())
    }
}

impl backend::Presenter<Direct3D11> for Presenter {
    fn acquire(&mut self, frame: &Frame<'_>, window: Extent) -> Result<Option<Acquired>> {
        assert!(frame.is_of(&self.device), "a frame of another device");
        if window.width == 0 || window.height == 0 {
            return Ok(None);
        }
        let current = self.image.map(|t| (t.extent.width, t.extent.height));
        if self.stale || current != Some((window.width, window.height)) {
            self.make_images(Extent::new(window.width, window.height))?;
        }
        let chain = self.chain()?;
        // Out of time, the present itself waits.
        let _ = chain.wait(PATIENCE);
        Ok(self.image.map(|texture| Acquired { texture }))
    }

    fn textures(&self) -> Vec<Texture> {
        self.image.into_iter().collect()
    }

    fn submit(&mut self, frame: Frame<'_>, recorded: Recorded, _: &Acquired) -> Result<()> {
        frame.run(&recorded)
    }

    fn show(&mut self, _: Acquired) -> Result<()> {
        let after = self.chain()?.present();
        self.device.shared.presented();
        match after {
            After::DeviceLost => Err(self.device.shared.note(Error::DeviceLost)),
            // Out of date, or refused: new images next time.
            After::Failed(_) => {
                self.stale = true;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn invalidate(&mut self) {
        self.stale = true;
    }

    fn set_pacing(&mut self, wish: Pacing) -> Result<bool> {
        let Some(wish) = pacing(wish) else {
            return Ok(false);
        };
        self.pacing = wish;
        if let Some(chain) = &mut self.chain {
            chain.set_pacing(wish, self.mode);
        }
        Ok(true)
    }
}

impl backend::Acquired<Direct3D11> for Acquired {
    fn texture(&self) -> Texture {
        self.texture
    }

    fn extent(&self) -> Extent {
        self.texture.extent
    }

    fn index(&self) -> u32 {
        // The one there is.
        0
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if self.drop_image().is_err()
            && let Some(image) = self.image
        {
            // A recording is open, whose end lets go of it.
            self.device.shared.retire(image.id);
        }
    }
}
