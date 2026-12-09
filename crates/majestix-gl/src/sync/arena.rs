//! Ranges of one long-lived buffer: meshes, written once when placed,
//! their space reused once the frames that drew them are done.

use std::marker::PhantomData;

use majestix_core::arena::{Range, Ranges};
use majestix_core::desc::{BufferDesc, BufferUsage, Memory, Priority};
use numerobis::elem::{Pod, as_bytes};

use crate::device::Device;
use crate::error::Result;
use crate::handle::Buffer;

/// A buffer of `T`s that hands out ranges, each written as it is placed
/// ([`alloc`](Self::alloc)): mapped unsynchronized where the buffer maps
/// for writes, as a freed range is handed out again only once its frame
/// has finished; else with `glBufferSubData`. Nothing is staged or
/// copied.
///
/// Dropping it retires its buffer.
pub struct Arena<T: Pod> {
    device: Device,
    buffer: Buffer,
    ranges: Ranges,
    /// The buffer maps for writes.
    mappable: bool,
    _t: PhantomData<T>,
}

impl<T: Pod> Arena<T> {
    /// An arena of `capacity` `T`s, usable as `usage` (and as the source
    /// and destination of copies). `memory` and `priority` are hints GL
    /// gives no more than a usage for.
    ///
    /// # Errors
    ///
    /// When the driver gives no buffer.
    ///
    /// # Panics
    ///
    /// With `capacity` 0 or a zero-sized `T`, or past 2 GiB.
    pub fn new(
        device: &Device,
        capacity: u32,
        usage: BufferUsage,
        memory: Memory,
        priority: Priority,
    ) -> Result<Self> {
        assert!(capacity > 0 && size_of::<T>() > 0, "empty arena");
        let buffer = device.create_buffer(&BufferDesc {
            size: size_of::<T>() as u64 * u64::from(capacity),
            usage: usage | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory,
            priority,
        })?;
        Ok(Self {
            device: device.clone(),
            buffer,
            ranges: Ranges::new(capacity),
            mappable: Device::maps_for_writes(memory),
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

    /// `T`s free now, not counting what waits for its frame.
    #[must_use]
    pub fn free_len(&self) -> u32 {
        self.ranges.free_len()
    }

    /// No range is in use or waiting for its frame: the arena can go.
    pub fn is_unused(&mut self) -> bool {
        let device = &self.device;
        self.ranges.is_unused(|epoch| device.finished(epoch))
    }

    /// Places `data` and writes it: `None` without room.
    ///
    /// # Panics
    ///
    /// With empty `data`, or when the arena's buffer was retired.
    pub fn alloc(&mut self, data: &[T]) -> Option<Range> {
        assert!(!data.is_empty(), "an empty range");
        let len = u32::try_from(data.len()).ok()?;
        let device = &self.device;
        let range = self.ranges.take(len, |epoch| device.finished(epoch))?;
        let at = size_of::<T>() as u64 * u64::from(range.offset);
        if self.mappable {
            // SAFETY: a range no frame in flight uses (taken only once
            // the frame that freed it finished), of a buffer that maps.
            unsafe { device.write_unsynchronized(self.buffer, at, as_bytes(data)) };
        } else {
            device.write_buffer(self.buffer, at, as_bytes(data));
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
}

impl<T: Pod> Drop for Arena<T> {
    fn drop(&mut self) {
        self.device.retire(self.buffer);
    }
}
