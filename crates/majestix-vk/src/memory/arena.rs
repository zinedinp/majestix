//! Ranges of one long-lived buffer: meshes, written once when placed,
//! their space reused once the frames that drew them are done.

use std::marker::PhantomData;
use std::ptr::NonNull;

use ash::vk::{self, Handle as _};
use majestix_core::arena::{Pending, Ranges};
use numerobis::elem::{Pod, as_bytes};

use crate::base::handle::{Buffer, Kind};
use crate::command::Recording;
use crate::device::Device;
use crate::error::Result;
use crate::memory::{MemoryUse, Priority, Staging};
use crate::sync::frame::Frame;

pub use majestix_core::arena::Range;

/// A buffer of `T`s that hands out ranges, each written once as it is
/// placed ([`alloc`](Self::alloc)) and never changed after.
///
/// A freed range ([`free`](Self::free)) is filed under the epoch being
/// recorded and only handed out again once that epoch has finished
/// ([`Device::finished`]), so a write never reaches what a frame in flight
/// reads. Where the memory is mapped and coherent (VRAM with resizable BAR,
/// unified or host memory), [`alloc`](Self::alloc) writes the range there
/// and then; elsewhere it queues the bytes, which [`record`](Self::record)
/// copies from a [`Staging`] buffer.
///
/// Dropping it retires its buffer.
pub struct Arena<T: Pod> {
    device: Device,
    buffer: Buffer,
    /// The buffer's mapping, where it is mapped and coherent.
    mapped: Option<NonNull<u8>>,
    ranges: Ranges,
    pending: Pending,
    _t: PhantomData<T>,
}

// SAFETY: the mapping is reached only through `&mut self`, and `T: Pod`
// is `Send + Sync`.
unsafe impl<T: Pod> Send for Arena<T> {}
// SAFETY: as above; `&self` reads nothing through the mapping.
unsafe impl<T: Pod> Sync for Arena<T> {}

impl<T: Pod> Arena<T> {
    /// An arena of `capacity` `T`s in `memory`, usable as `usage` (and as
    /// the source and destination of copies).
    ///
    /// # Errors
    ///
    /// Out of memory, or no memory type fits.
    ///
    /// # Panics
    ///
    /// With `capacity` 0 or a zero-sized `T`.
    pub fn new(
        device: &Device,
        capacity: u32,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
        priority: Priority,
    ) -> Result<Self> {
        assert!(capacity > 0 && size_of::<T>() > 0, "empty arena");
        let size = size_of::<T>() as u64 * u64::from(capacity);
        let usage =
            usage | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let s = &*device.shared;
        let (raw, at) = s.buffer(size, usage, memory, priority, 0, align_of::<T>() as u64)?;
        let id = s
            .registry
            .insert(Kind::Buffer, raw.as_raw(), at.key, at.offset);
        Ok(Self {
            device: device.clone(),
            buffer: Buffer {
                raw,
                id,
                size,
                usage,
            },
            mapped: at.mapped.filter(|_| at.coherent),
            ranges: Ranges::new(capacity),
            pending: Pending::default(),
            _t: PhantomData,
        })
    }

    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// In `T`s.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.ranges.capacity()
    }

    /// Whether ranges are written straight into the buffer.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        self.mapped.is_some()
    }

    /// `T`s free now, not counting what waits for its epoch.
    #[must_use]
    pub fn free_len(&self) -> u32 {
        self.ranges.free_len()
    }

    /// No range is in use or waiting for its epoch: the arena can go.
    pub fn is_unused(&mut self) -> bool {
        let device = &self.device;
        self.ranges.is_unused(|epoch| device.finished(epoch))
    }

    /// Places `data` and writes it, or queues its copy: `None` without room.
    ///
    /// # Panics
    ///
    /// With empty `data`, or when the arena's buffer was retired.
    pub fn alloc(&mut self, data: &[T]) -> Option<Range> {
        assert!(!data.is_empty(), "an empty range");
        self.device.shared.check(&self.buffer);
        let len = u32::try_from(data.len()).ok()?;
        let device = &self.device;
        let range = self.ranges.take(len, |epoch| device.finished(epoch))?;
        let bytes = as_bytes(data);
        let at = size_of::<T>() * range.offset as usize;
        if let Some(base) = self.mapped {
            // SAFETY: the range lies in the mapping (it came from the free
            // list of the capacity), is coherent, and no frame in flight
            // reads it: it was never handed out, or its epoch has finished.
            // Written in order, as the memory may be write-combined.
            unsafe {
                base.as_ptr()
                    .add(at)
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
        } else {
            self.pending.push(at as u64, bytes);
        }
        Some(range)
    }

    /// Gives `range` back once the frame being recorded (or, between
    /// frames, the next) has finished.
    ///
    /// # Panics
    ///
    /// When the range lies past the arena.
    pub fn free(&mut self, range: Range) {
        self.ranges.retire(self.device.epoch(), range);
    }

    /// Bytes the next [`record`](Self::record) copies, for
    /// [`Staging::prepare`].
    #[must_use]
    pub fn pending_bytes(&self) -> usize {
        self.pending.staging_bytes()
    }

    /// Records the copies of what [`alloc`](Self::alloc) queued, from
    /// `staging`; `false` when there were none or `staging` lacked room
    /// (they stay queued then). Barriers around them are the host's: one
    /// before the first arena's copies and one after the last.
    ///
    /// # Panics
    ///
    /// When the arena's buffer was retired.
    pub fn record(
        &mut self,
        frame: &Frame<'_>,
        rec: &mut Recording<'_>,
        staging: &mut Staging,
    ) -> bool {
        if self.pending.is_empty() || staging.remaining(frame) < self.pending_bytes() {
            return false;
        }
        let mut regions = Vec::new();
        let mut src = None;
        for (bytes, dst) in self.pending.copies() {
            let (buffer, offset) = staging
                .push(frame, bytes, Pending::align())
                .expect("checked the room above");
            src = Some(buffer);
            regions.push(vk::BufferCopy {
                src_offset: offset,
                dst_offset: dst,
                size: bytes.len() as u64,
            });
        }
        if let Some(src) = src {
            rec.copy_buffer(src, self.buffer, &regions);
        }
        self.pending.recorded();
        true
    }

    /// The frame [`record`](Self::record) recorded into was submitted: its
    /// copies are done with. Until then they stay queued, so a frame that
    /// fails after recording doesn't leave ranges that were never filled.
    pub fn submitted(&mut self) {
        self.pending.submitted();
    }
}

impl<T: Pod> Drop for Arena<T> {
    fn drop(&mut self) {
        self.device.retire(self.buffer);
    }
}
