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

/// What shows frames in a window.
pub trait Presenter<B: Backend> {
    /// The next image for `frame`, the window being `window` pixels;
    /// `None` while there is nothing to draw into (minimized).
    ///
    /// # Errors
    ///
    /// The window or device was lost.
    fn acquire(&mut self, frame: &B::Frame<'_>, window: Extent) -> Result<Option<B::Acquired>, B>;

    /// Submits `frame` with `recorded`, which leaves the image in
    /// [`Access::PRESENT`](crate::desc::Access::PRESENT), and shows it.
    ///
    /// # Errors
    ///
    /// The window or device was lost.
    fn present(&mut self, frame: B::Frame<'_>, recorded: B::Recorded, acquired: B::Acquired) -> Result<(), B>;

    /// The next acquire makes new images (the window changed).
    fn invalidate(&mut self);
}
