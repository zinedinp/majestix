//! Work outside the frame ring: [`Device::submit`](super::Device::submit)
//! records one batch and hands back a [`Submission`] to wait for or poll,
//! a compute job beside (or without) a renderer.
//!
//! - What a submission wrote is read with
//!   [`Device::read`](super::Device::read) once it has finished, what the
//!   CPU wrote for it with [`Device::write`](super::Device::write) before.
//! - A submission or frame that reads what an earlier submission wrote
//!   names it (`after`): the backend orders the two and makes the writes
//!   visible (a semaphore or barrier in Vulkan; GL runs its commands in
//!   order and only needs a memory barrier).
//! - Resources a submission uses are retired as usual: they go once every
//!   submission and frame that may use them has finished.

use std::time::Duration;

use super::{Backend, Result};

/// Work submitted outside the frames.
pub trait Submission<B: Backend> {
    /// Waits up to `timeout` for the GPU to finish it: `true` once it
    /// has, `false` when the time ran out first (it may still).
    ///
    /// # Errors
    ///
    /// The device was lost.
    fn wait(&self, timeout: Duration) -> Result<bool, B>;

    /// Whether the GPU has finished it, without waiting.
    ///
    /// # Errors
    ///
    /// The device was lost.
    fn is_done(&self) -> Result<bool, B>;
}
