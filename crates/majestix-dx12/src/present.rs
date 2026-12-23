//! A window's images, through majestix-dxgi's flip-model swap chain.
//!
//! Frames draw into the chain's buffers, or into a texture beside them that
//! is copied over last ([`Images`]).

use std::time::Duration;

use majestix_core::backend::{self, Pacing};
use majestix_core::desc::{Dimension, Extent, Format, Priority, TextureDesc, TextureUsage};
use majestix_dxgi::{After, Desc, Factory, SwapFormat, Swapchain, candidates, display_hdr};
use numerobis::directx::vulkan::format::to_vk;
use numerobis::keinbonus::hdr::formats::Hdr10;
use numerobis::present as facts;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface as _;

use crate::Direct3D12;
use crate::command::Recorded;
use crate::device::{Device, lock};
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::handle::Texture;

/// How long a frame waits for the display to take another one.
const PATIENCE: Duration = Duration::from_secs(1);

/// NVIDIA's PCI vendor id.
const NVIDIA: u32 = 0x10DE;

/// What frames draw into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Images {
    /// [`Copied`](Self::Copied) for SDR on NVIDIA's GPUs, else
    /// [`Direct`](Self::Direct). An HDR image is mostly written by one
    /// pass, which the copy would only add to.
    #[default]
    Auto,
    /// The swap chain's buffers.
    Direct,
    /// One texture, copied to the swap chain's buffer by the barrier that
    /// readies it to be shown.
    /// NVIDIA draws into DXGI's buffers a good deal slower than into
    /// textures (a scene at 4K on a Turing GPU: half as long again), which
    /// outweighs the copy.
    Copied,
}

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
    pub images: Images,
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
    images: Images,
    /// The swap chain's buffers.
    buffers: Vec<Texture>,
    /// What frames draw into instead.
    beside: Option<Texture>,
    /// How the content was mastered, for this swap chain and the next.
    hdr10: Option<Hdr10>,
    /// The next acquire makes new images.
    stale: bool,
}

/// An image to draw this frame into.
#[derive(Debug, Clone, Copy)]
pub struct Acquired {
    texture: Texture,
    index: u32,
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
            images: window.images,
            buffers: Vec::new(),
            beside: None,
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

    /// Lets go of the images: the GPU is done with them, and Windows makes
    /// new ones only once nobody holds the old.
    fn drop_images(&mut self) -> Result<()> {
        if self.buffers.is_empty() {
            return Ok(());
        }
        let s = &*self.device.shared;
        s.drain()?;
        if let Some(t) = &self.beside {
            lock(&s.shown).remove(&t.id);
        }
        for t in self.buffers.drain(..).chain(self.beside.take()) {
            s.release_now(t.id);
        }
        Ok(())
    }

    /// Whether `output` is drawn beside the swap chain's buffers.
    fn copies(&self, output: facts::Output) -> bool {
        match self.images {
            Images::Direct => false,
            Images::Copied => true,
            Images::Auto => {
                let vendor = self.device.adapter().info().vendor_id;
                vendor == NVIDIA && matches!(output, facts::Output::Sdr(_))
            }
        }
    }

    fn make_images(&mut self, extent: Extent) -> Result<()> {
        self.drop_images()?;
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
            let queue = s.queue().cast().map_err(Error::of("IUnknown"))?;
            // SAFETY: a direct queue of the device; the window is the
            // caller's promise.
            let chain = unsafe { Swapchain::new(&self.factory, &queue, self.hwnd, &desc) };
            self.chain = Some(chain.map_err(|e| s.note(e.into()))?);
        }
        let chain = self.chain()?;
        if self.hdr10.is_some() {
            // Without it the display maps by its own guess.
            let _ = chain.set_hdr10(self.hdr10.as_ref());
        }
        let (output, format) = chain.output();
        let neutral = neutral(format).ok_or(Error::Invalid(
            "a swap chain format majestix has no name for",
        ))?;
        let images = (0..chain.len())
            .map(|i| {
                let raw: ID3D12Resource = chain.buffer(i)?;
                Ok(s.adopt_texture(raw, neutral, format.view, extent))
            })
            .collect::<Result<Vec<_>>>()?;
        self.buffers = images;
        if self.copies(output) {
            self.beside = Some(self.device.make_texture(&TextureDesc {
                extent,
                mips: 1,
                layers: 1,
                dimension: Dimension::D2,
                format: neutral,
                usage: TextureUsage::COLOR_TARGET | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
                priority: Priority::High,
            })?);
        }
        self.stale = false;
        Ok(())
    }
}

impl backend::Presenter<Direct3D12> for Presenter {
    fn acquire(&mut self, frame: &Frame<'_>, window: Extent) -> Result<Option<Acquired>> {
        assert!(frame.is_of(&self.device), "a frame of another device");
        if window.width == 0 || window.height == 0 {
            return Ok(None);
        }
        let current = self
            .buffers
            .first()
            .map(|t| (t.extent.width, t.extent.height));
        if self.stale || current != Some((window.width, window.height)) {
            self.make_images(Extent::new(window.width, window.height))?;
        }
        let chain = self.chain()?;
        // Out of time, the present itself waits.
        let _ = chain.wait(PATIENCE);
        let index = chain.current();
        let buffer = self.buffers[index as usize];
        Ok(Some(match self.beside {
            Some(texture) => {
                lock(&self.device.shared.shown).insert(texture.id, buffer);
                Acquired { texture, index: 0 }
            }
            None => Acquired {
                texture: buffer,
                index,
            },
        }))
    }

    fn textures(&self) -> Vec<Texture> {
        match self.beside {
            Some(texture) => vec![texture],
            None => self.buffers.clone(),
        }
    }

    fn submit(&mut self, frame: Frame<'_>, recorded: Recorded, _: &Acquired) -> Result<()> {
        frame.run(recorded)
    }

    fn show(&mut self, _: Acquired) -> Result<()> {
        match self.chain()?.present() {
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

impl backend::Acquired<Direct3D12> for Acquired {
    fn texture(&self) -> Texture {
        self.texture
    }

    fn extent(&self) -> Extent {
        self.texture.extent
    }

    fn index(&self) -> u32 {
        self.index
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        // On a lost device nothing runs any more.
        if self.drop_images().is_err() {
            for t in self.buffers.drain(..).chain(self.beside.take()) {
                self.device.shared.release_now(t.id);
            }
        }
    }
}
