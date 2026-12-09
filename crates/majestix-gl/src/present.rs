//! Showing frames in a window: frames draw into a texture of the window's
//! size, laid out as Vulkan's swapchain images are; presenting blits it
//! into the window's framebuffer, flipped, and calls the host's swap
//! (glutin's `swap_buffers`, which owns the surface).

use majestix_core::backend::Pacing;
use majestix_core::desc::{Extent, Format, TextureDesc, TextureUsage};

use crate::command::Recorded;
use crate::command::pass::blit_to_window;
use crate::handle::Texture;
use crate::sync::Frame;
use crate::{Device, Result};

/// The window's image of one frame.
#[derive(Debug)]
pub struct Acquired {
    texture: Texture,
    extent: Extent,
}

impl Acquired {
    /// The texture to draw into: never retired by the host.
    #[must_use]
    pub fn texture(&self) -> Texture {
        self.texture
    }

    #[must_use]
    pub fn extent(&self) -> Extent {
        self.extent
    }
}

/// The host's setter of its surface's swap interval: `true` when it set
/// one for the pacing.
type Interval = Box<dyn FnMut(Pacing) -> Result<bool>>;

/// What shows frames in a window.
pub struct Presenter {
    device: Device,
    format: Format,
    texture: Option<Texture>,
    swap: Box<dyn FnMut() -> Result<()>>,
    interval: Option<Interval>,
}

impl Presenter {
    /// Frames drawn in `format`, shown by `swap` once blitted. The swap
    /// interval (vsync) is the host's to set on its surface.
    #[must_use]
    pub fn new(
        device: &Device,
        format: Format,
        swap: impl FnMut() -> Result<()> + 'static,
    ) -> Self {
        Self {
            device: device.clone(),
            format,
            texture: None,
            swap: Box::new(swap),
            interval: None,
        }
    }

    /// Lets [`set_pacing`](Self::set_pacing) reach the host's surface:
    /// `interval` sets its swap interval for the pacing (with glutin,
    /// `set_swap_interval`: [`Vsync`](Pacing::Vsync) a wait of 1,
    /// [`Uncapped`](Pacing::Uncapped) no wait) and says whether it did.
    #[must_use]
    pub fn with_interval(mut self, interval: impl FnMut(Pacing) -> Result<bool> + 'static) -> Self {
        self.interval = Some(Box::new(interval));
        self
    }

    /// Paces the frames as `pacing` through the host's
    /// [`with_interval`](Self::with_interval): whether it took it; `false`
    /// without one, the swap interval being the host's.
    ///
    /// # Errors
    ///
    /// What the host's setter returns.
    pub fn set_pacing(&mut self, pacing: Pacing) -> Result<bool> {
        match &mut self.interval {
            Some(interval) => interval(pacing),
            None => Ok(false),
        }
    }

    /// The texture for this frame, the window being `window` pixels;
    /// `None` while it has none (minimized). A new size makes a new
    /// texture.
    ///
    /// # Errors
    ///
    /// When the driver gives no texture.
    pub fn acquire(&mut self, _frame: &Frame<'_>, window: Extent) -> Result<Option<Acquired>> {
        if window.width == 0 || window.height == 0 {
            return Ok(None);
        }
        let extent = Extent::new(window.width, window.height);
        let texture = match self.texture {
            Some(t) if t.extent == extent => t,
            old => {
                if let Some(old) = old {
                    self.device.retire(old);
                }
                let usage = TextureUsage::COLOR_TARGET
                    .with(TextureUsage::COPY_SRC)
                    .with(TextureUsage::COPY_DST);
                let t = self.device.create_texture(&TextureDesc::d2(
                    self.format,
                    extent.width,
                    extent.height,
                    usage,
                ))?;
                self.texture = Some(t);
                t
            }
        };
        Ok(Some(Acquired { texture, extent }))
    }

    /// The texture frames draw into; none before the first
    /// [`acquire`](Self::acquire).
    #[must_use]
    pub fn texture(&self) -> Option<Texture> {
        self.texture
    }

    /// Blits `acquired` into the window's framebuffer and submits `frame`
    /// with `recorded`; [`show`](Self::show) swaps it in. Its fence comes
    /// before the swap: [`present`](Self::present) puts it after.
    ///
    /// # Errors
    ///
    /// When the frame can't be fenced.
    pub fn submit(
        &mut self,
        frame: Frame<'_>,
        recorded: Recorded,
        acquired: &Acquired,
    ) -> Result<()> {
        blit_to_window(
            &self.device,
            acquired.texture,
            acquired.extent.width,
            acquired.extent.height,
        );
        frame.submit(recorded)
    }

    /// Swaps the window's buffers, showing `acquired`.
    ///
    /// # Errors
    ///
    /// When the swap fails.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taken, so an image is presented once"
    )]
    pub fn show(&mut self, acquired: Acquired) -> Result<()> {
        let _ = acquired;
        (self.swap)()
    }

    /// Blits `acquired`, swaps, and submits `frame` with `recorded`: its
    /// fence after the swap, so the slot's next frame waits for the swap
    /// as well, and the CPU runs no further ahead of the display than the
    /// frame ring allows. Submitted even when the swap fails.
    ///
    /// # Errors
    ///
    /// When the swap fails, or the frame can't be fenced.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taken, so an image is presented once"
    )]
    pub fn present(
        &mut self,
        frame: Frame<'_>,
        recorded: Recorded,
        acquired: Acquired,
    ) -> Result<()> {
        blit_to_window(
            &self.device,
            acquired.texture,
            acquired.extent.width,
            acquired.extent.height,
        );
        let swapped = (self.swap)();
        let fenced = frame.submit(recorded);
        swapped.and(fenced)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if let Some(t) = self.texture.take() {
            self.device.retire(t);
        }
    }
}
