//! Frames in flight, and what the CPU writes for each.

use std::ops::{Deref, DerefMut};

use numerobis::elem::Pod;

use super::{Backend, Result};

/// Which slot of the ring a frame uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Slot {
    pub index: u32,
    /// The ring's slot count.
    pub count: u32,
}

/// The ring of frames in flight.
pub trait Frames<B: Backend> {
    fn count(&self) -> u32;

    /// Waits for the next slot's last frame and ends what finished frames
    /// retired.
    ///
    /// # Errors
    ///
    /// The device was lost.
    fn begin(&mut self) -> Result<B::Frame<'_>, B>;
}

/// One frame: recorded, then submitted. Dropping it skips the frame.
pub trait Frame<'a, B: Backend>: Sized {
    /// Counting from 1.
    fn number(&self) -> u64;
    fn slot(&self) -> Slot;

    /// One recording at a time.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn record(&self) -> Result<B::Recording<'_>, B>;

    /// # Errors
    ///
    /// The device was lost.
    fn submit(self, recorded: B::Recorded) -> Result<(), B>;

    /// Makes the frame's commands wait for `earlier` and see its writes:
    /// a frame that draws what a compute job made. Called before
    /// [`submit`](Self::submit); a backend that can't order them on the
    /// GPU waits on the CPU here.
    ///
    /// # Errors
    ///
    /// The device was lost.
    fn after(&self, earlier: &B::Submission) -> Result<(), B>;
}

/// A ring of `len` `T`s per frame slot: written by the CPU each frame, or
/// (made by [`Device::create_readback`](super::Device::create_readback))
/// written by the GPU and read back.
pub trait Mapped<T: Pod, B: Backend> {
    type Write<'f>: DerefMut<Target = [T]>
    where
        Self: 'f;
    type Read<'f>: Deref<Target = [T]>
    where
        Self: 'f;

    /// `frame`'s region. Backends that copy it up do so when the result
    /// drops: write it before recording what reads it.
    fn write<'f>(&'f mut self, frame: &'f B::Frame<'_>) -> Self::Write<'f>;

    /// What the GPU wrote into `frame`'s region in the slot's previous
    /// frame, which has finished. Only for readback rings.
    fn read<'f>(&'f mut self, frame: &'f B::Frame<'_>) -> Self::Read<'f>;

    fn buffer(&self) -> B::Buffer;

    /// Where `slot`'s region starts in the buffer.
    fn offset(&self, slot: Slot) -> u64;

    /// Elements per slot.
    fn len(&self) -> usize;

    /// Never: a ring holds at least one element per slot.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Upload space per frame slot, for copies into buffers and textures.
pub trait Staging<B: Backend> {
    /// Room for `bytes` more in `frame`'s space.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn prepare(&mut self, frame: &B::Frame<'_>, bytes: usize) -> Result<(), B>;

    /// Bytes `frame` can still push.
    fn remaining(&self, frame: &B::Frame<'_>) -> usize;

    /// `bytes` copied in at a multiple of `align`; `None` when they don't fit.
    fn push(
        &mut self,
        frame: &B::Frame<'_>,
        bytes: &[u8],
        align: usize,
    ) -> Option<(B::Buffer, u64)>;
}
