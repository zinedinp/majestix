//! The window's images.

use super::{Backend, Result};
use crate::desc::Extent;

/// An image to draw this frame into and present.
pub trait Acquired<B: Backend> {
    /// It as a texture: usable as a colour attachment and copy target,
    /// never retired by the host. A new texture means the old ones are
    /// gone.
    fn texture(&self) -> B::Texture;
    fn extent(&self) -> Extent;
    /// Which of the window's images it is, from 0: what to keep a target
    /// per image by.
    fn index(&self) -> u32;
}

/// How frames are paced against the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Pacing {
    /// Every frame shown, one per refresh: no tearing; frames queue up.
    Vsync,
    /// At most one per refresh, the newest finished frame shown: no
    /// tearing, less latency than [`Vsync`](Self::Vsync); frames are
    /// dropped.
    LowLatency,
    /// Shown as soon as finished: the least latency; may tear.
    Uncapped,
}

/// What shows frames in a window.
pub trait Presenter<B: Backend> {
    /// The next image for `frame`, the window being `window` pixels;
    /// `None` while there is nothing to draw into (minimized).
    ///
    /// # Errors
    ///
    /// The window or device was lost.
    fn acquire(&mut self, frame: &B::Frame<'_>, window: Extent) -> Result<Option<B::Acquired>, B>;

    /// The window's images, by [`Acquired::index`]; none before the first
    /// [`acquire`](Self::acquire).
    fn textures(&self) -> Vec<B::Texture>;

    /// Submits `frame` with `recorded`, which leaves the image in
    /// [`Access::PRESENT`](crate::desc::Access::PRESENT);
    /// [`show`](Self::show) comes next.
    ///
    /// # Errors
    ///
    /// The device was lost; the image isn't to be shown then.
    fn submit(
        &mut self,
        frame: B::Frame<'_>,
        recorded: B::Recorded,
        acquired: &B::Acquired,
    ) -> Result<(), B>;

    /// Shows `acquired`, whose frame was [submitted](Self::submit).
    ///
    /// # Errors
    ///
    /// The window or device was lost.
    fn show(&mut self, acquired: B::Acquired) -> Result<(), B>;

    /// [`submit`](Self::submit), then [`show`](Self::show).
    ///
    /// # Errors
    ///
    /// As theirs.
    fn present(
        &mut self,
        frame: B::Frame<'_>,
        recorded: B::Recorded,
        acquired: B::Acquired,
    ) -> Result<(), B> {
        self.submit(frame, recorded, &acquired)?;
        self.show(acquired)
    }

    /// The next acquire makes new images (the window changed).
    fn invalidate(&mut self);

    /// Paces the frames from the next one on as `pacing`: `true` when the
    /// presenter took it, `false` when it can't (the window doesn't offer
    /// it, or the host owns the swap interval) and the pacing stays.
    ///
    /// # Errors
    ///
    /// The window or device was lost.
    fn set_pacing(&mut self, pacing: Pacing) -> Result<bool, B> {
        let _ = pacing;
        Ok(false)
    }
}
