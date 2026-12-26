//! Ranges of one long-lived buffer: meshes, written once when placed,
//! their space reused once the frames that drew them are done.

use std::marker::PhantomData;

use majestix_core::arena::{Range, Ranges};
use majestix_core::backend;
use majestix_core::desc::{BufferDesc, BufferUsage, Memory, Priority};
use numerobis::elem::{Pod, as_bytes};

use super::Staging;
use crate::Direct3D11;
use crate::command::Recording;
use crate::device::Device;
use crate::error::Result;
use crate::frame::Frame;
use crate::handle::Buffer;

/// A buffer of `T`s that hands out ranges. Dropping it retires the buffer.
///
/// Every range is written as it is placed: the runtime keeps the bytes and
/// the write its place among the commands, so nothing waits for a copy.
pub struct Arena<T: Pod> {
    device: Device,
    buffer: Buffer,
    ranges: Ranges,
    _t: PhantomData<T>,
}

impl<T: Pod> Arena<T> {
    pub(crate) fn new(
        device: &Device,
        capacity: u32,
        usage: BufferUsage,
        memory: Memory,
        priority: Priority,
    ) -> Result<Self> {
        assert!(capacity > 0 && size_of::<T>() > 0, "empty arena");
        let buffer = device.shared.make_buffer(&BufferDesc {
            size: size_of::<T>() as u64 * u64::from(capacity),
            usage: usage | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory,
            priority,
        })?;
        Ok(Self {
            device: device.clone(),
            buffer,
            ranges: Ranges::new(capacity),
            _t: PhantomData,
        })
    }
}

impl<T: Pod> backend::Arena<T, Direct3D11> for Arena<T> {
    fn buffer(&self) -> Buffer {
        self.buffer
    }

    fn capacity(&self) -> u32 {
        self.ranges.capacity()
    }

    fn is_mapped(&self) -> bool {
        true
    }

    fn free_len(&self) -> u32 {
        self.ranges.free_len()
    }

    fn is_unused(&mut self) -> bool {
        let device = &self.device;
        self.ranges.is_unused(|epoch| device.finished(epoch))
    }

    fn alloc(&mut self, data: &[T]) -> Option<Range> {
        assert!(!data.is_empty(), "an empty range");
        let s = &self.device.shared;
        s.check(self.buffer.id, "arena");
        let len = u32::try_from(data.len()).ok()?;
        let range = self.ranges.take(len, |epoch| s.finished(epoch))?;
        let bytes = as_bytes(data);
        let at = size_of::<T>() as u64 * u64::from(range.offset);
        // SAFETY: a range of the capacity's, which no frame in flight
        // reads: it was never handed out, or its epoch has finished.
        let put = unsafe { s.put(self.buffer.data(), at, bytes.as_ptr(), bytes.len() as u64) };
        if put.is_err() {
            // A lost device, which the frame's submit tells.
            self.ranges.retire(self.device.epoch(), range);
            return None;
        }
        Some(range)
    }

    fn free(&mut self, range: Range) {
        self.ranges.retire(self.device.epoch(), range);
    }

    fn pending_bytes(&self) -> usize {
        0
    }

    fn record(&mut self, _: &Frame<'_>, _: &mut Recording<'_>, _: &mut Staging) -> bool {
        false
    }

    fn submitted(&mut self) {}
}

impl<T: Pod> Drop for Arena<T> {
    fn drop(&mut self) {
        self.device.shared.retire(self.buffer.id);
    }
}
