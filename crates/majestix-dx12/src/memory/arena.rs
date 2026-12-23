//! Ranges of one long-lived buffer: meshes, written once when placed,
//! their space reused once the frames that drew them are done.

use std::marker::PhantomData;

use majestix_core::arena::{Pending, Range, Ranges};
use majestix_core::backend::{self, Recording as _, Staging as _};
use majestix_core::desc::{BufferCopy, BufferDesc, BufferUsage, Memory, Priority};
use numerobis::elem::{Pod, as_bytes};

use super::Staging;
use crate::Direct3D12;
use crate::command::Recording;
use crate::device::Device;
use crate::error::Result;
use crate::frame::Frame;
use crate::handle::Buffer;

/// A buffer of `T`s that hands out ranges. Dropping it retires the buffer.
pub struct Arena<T: Pod> {
    device: Device,
    buffer: Buffer,
    ranges: Ranges,
    pending: Pending,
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
        let buffer = device.make_buffer(&BufferDesc {
            size: size_of::<T>() as u64 * u64::from(capacity),
            usage: usage | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory,
            priority,
        })?;
        Ok(Self {
            device: device.clone(),
            buffer,
            ranges: Ranges::new(capacity),
            pending: Pending::default(),
            _t: PhantomData,
        })
    }
}

impl<T: Pod> backend::Arena<T, Direct3D12> for Arena<T> {
    fn buffer(&self) -> Buffer {
        self.buffer
    }

    fn capacity(&self) -> u32 {
        self.ranges.capacity()
    }

    fn is_mapped(&self) -> bool {
        self.buffer.mapped != 0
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
        self.device.shared.check(self.buffer.id, "arena");
        let len = u32::try_from(data.len()).ok()?;
        let device = &self.device;
        let range = self.ranges.take(len, |epoch| device.finished(epoch))?;
        let bytes = as_bytes(data);
        let at = size_of::<T>() * range.offset as usize;
        if self.is_mapped() {
            let base = std::ptr::with_exposed_provenance_mut::<u8>(self.buffer.mapped);
            // SAFETY: the range lies in the mapping (it came from the free
            // list of the capacity), and no frame in flight reads it: it
            // was never handed out, or its epoch has finished. Written in
            // order, as the memory may be write-combined.
            unsafe {
                base.add(at)
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
        } else {
            self.pending.push(at as u64, bytes);
        }
        Some(range)
    }

    fn free(&mut self, range: Range) {
        self.ranges.retire(self.device.epoch(), range);
    }

    fn pending_bytes(&self) -> usize {
        self.pending.staging_bytes()
    }

    fn record(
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
        for (bytes, dst_offset) in self.pending.copies() {
            let (buffer, src_offset) = staging
                .push(frame, bytes, Pending::align())
                .expect("checked the room above");
            src = Some(buffer);
            regions.push(BufferCopy {
                src_offset,
                dst_offset,
                size: bytes.len() as u64,
            });
        }
        if let Some(src) = src {
            rec.copy_buffer(src, self.buffer, &regions);
        }
        self.pending.recorded();
        true
    }

    fn submitted(&mut self) {
        self.pending.submitted();
    }
}

impl<T: Pod> Drop for Arena<T> {
    fn drop(&mut self) {
        self.device.shared.retire(self.buffer.id);
    }
}
