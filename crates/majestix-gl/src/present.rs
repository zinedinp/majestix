//! Showing frames in a window: frames draw into a texture of the window's
//! size, laid out as Vulkan's swapchain images are; presenting blits it
//! into the window's framebuffer, flipped, and calls the host's swap
//! (glutin's `swap_buffers`, which owns the surface).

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

/// What shows frames in a window.
pub struct Presenter {
    device: Device,
    format: Format,
    texture: Option<Texture>,
    swap: Box<dyn FnMut() -> Result<()>>,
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
    /// with `recorded`; [`show`](Self::show) swaps it in.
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

    /// [`submit`](Self::submit), then [`show`](Self::show).
    ///
    /// # Errors
    ///
    /// As theirs.
    pub fn present(
        &mut self,
        frame: Frame<'_>,
        recorded: Recorded,
        acquired: Acquired,
    ) -> Result<()> {
        self.submit(frame, recorded, &acquired)?;
        self.show(acquired)
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if let Some(t) = self.texture.take() {
            self.device.retire(t);
        }
    }
}
