//! Long-lived buffers handed out in ranges: meshes, written once when
//! placed, their space reused once the frames that drew them are done.

use numerobis::elem::Pod;

use super::Backend;
use crate::arena::Range;

/// A buffer of `T`s that hands out ranges, each written once as it is
/// placed ([`alloc`](Self::alloc)) and never changed after.
///
/// A freed range is reused only once the frames that may read it have
/// finished, so a write never reaches what a frame in flight reads. Where
/// the backend maps the memory, [`alloc`](Self::alloc) writes the range
/// there and then; elsewhere it queues the bytes, which
/// [`record`](Self::record) copies from staging. Dropping it retires its
/// buffer.
pub trait Arena<T: Pod, B: Backend> {
    fn buffer(&self) -> B::Buffer;

    /// In `T`s.
    fn capacity(&self) -> u32;

    /// Whether ranges are written straight into the buffer.
    fn is_mapped(&self) -> bool;

    /// `T`s free now, not counting what waits for its frames.
    fn free_len(&self) -> u32;

    /// No range is in use or waiting for its frames: the arena can go.
    fn is_unused(&mut self) -> bool;

    /// Places `data` and writes it, or queues its copy: `None` without room.
    fn alloc(&mut self, data: &[T]) -> Option<Range>;

    /// Gives `range` back once the frame being recorded (or, between
    /// frames, the next) has finished.
    fn free(&mut self, range: Range);

    /// Bytes the next [`record`](Self::record) copies, for
    /// [`Staging::prepare`](super::Staging::prepare).
    fn pending_bytes(&self) -> usize;

    /// Records the copies of what [`alloc`](Self::alloc) queued, from
    /// `staging`; `false` when there were none or `staging` lacked room
    /// (they stay queued then). The barriers around them are the caller's.
    fn record(
        &mut self,
        frame: &B::Frame<'_>,
        rec: &mut B::Recording<'_>,
        staging: &mut B::Staging,
    ) -> bool;

    /// The frame [`record`](Self::record) recorded into was submitted: its
    /// copies are done with.
    fn submitted(&mut self);
}
