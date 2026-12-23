//! Mapped memory as slices, handed out only for the frame that owns them:
//! a ring of one range per frame slot, or one range of a single slot.

use std::marker::PhantomData;
use std::ptr::NonNull;

use majestix_core::backend::{self, Slot};
use majestix_core::desc::{BufferDesc, BufferUsage, Memory, Priority};
use majestix_core::image::Sink;
use numerobis::directx::modern::memory::CONSTANT_ALIGNMENT;
use numerobis::elem::Pod;

use crate::Direct3D12;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::frame::{Frame, Frames};
use crate::handle::Buffer;

/// `len` `T`s per frame slot in memory the CPU maps. Dropping it retires
/// its buffer.
pub struct Mapped<T: Pod> {
    device: Device,
    buffer: Buffer,
    ptr: NonNull<u8>,
    len: usize,
    /// Bytes from one slot's range to the next's.
    stride: u64,
    count: u32,
    /// The one slot it belongs to.
    only: Option<u32>,
    _t: PhantomData<T>,
}

// SAFETY: the mapping is reached only through `&self` / `&mut self` (as a
// `Vec<T>` would be), and `T: Pod` is `Send + Sync`.
unsafe impl<T: Pod> Send for Mapped<T> {}
// SAFETY: as above.
unsafe impl<T: Pod> Sync for Mapped<T> {}

impl<T: Pod> Mapped<T> {
    pub(crate) fn ring(
        device: &Device,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
        memory: Memory,
    ) -> Result<Self> {
        let count = backend::Frames::count(frames);
        Self::make(device, count, None, len, usage, memory, true)
    }

    pub(crate) fn for_slot(
        device: &Device,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
        memory: Memory,
    ) -> Result<Self> {
        Self::make(
            device,
            slot.count,
            Some(slot.index),
            len,
            usage,
            memory,
            true,
        )
    }

    /// As [`for_slot`](Self::for_slot), holding anything at first.
    pub(super) fn unzeroed(
        device: &Device,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Self> {
        let only = Some(slot.index);
        Self::make(device, slot.count, only, len, usage, Memory::Upload, false)
    }

    fn make(
        device: &Device,
        count: u32,
        only: Option<u32>,
        len: usize,
        usage: BufferUsage,
        memory: Memory,
        zeroed: bool,
    ) -> Result<Self> {
        assert!(len > 0 && size_of::<T>() > 0, "empty mapped buffer");
        let bytes = (size_of::<T>() as u64)
            .checked_mul(len as u64)
            .expect("too large");
        // Every view's alignment.
        let stride = bytes.next_multiple_of(CONSTANT_ALIGNMENT);
        let size = stride * only.map_or(u64::from(count), |_| 1);
        // Staging, which is copied from once, may leave the GPU's memory
        // first; the rest is read every frame.
        let priority = if zeroed {
            Priority::Normal
        } else {
            Priority::Low
        };
        let buffer = device.make_buffer(&BufferDesc {
            size,
            usage,
            memory,
            priority,
        })?;
        let ptr = NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(buffer.mapped));
        let Some(ptr) = ptr else {
            // Upload and readback memory always is.
            device.shared.retire(buffer.id);
            return Err(Error::Invalid("a buffer the CPU doesn't map"));
        };
        if zeroed {
            let size = usize::try_from(size).expect("mapped, so it fits");
            // SAFETY: the buffer's whole mapping, new.
            unsafe { ptr.write_bytes(0, size) };
        }
        Ok(Self {
            device: device.clone(),
            buffer,
            ptr,
            len,
            stride,
            count,
            only,
            _t: PhantomData,
        })
    }

    fn range_of(&self, slot: Slot) -> u64 {
        assert_eq!(slot.count, self.count, "slot of another ring");
        match self.only {
            None => slot.index.into(),
            Some(only) => {
                assert_eq!(
                    slot.index, only,
                    "a mapped buffer of slot {only} reached from slot {}",
                    slot.index
                );
                0
            }
        }
    }

    /// Where `frame`'s range is mapped.
    fn start(&self, frame: &Frame<'_>) -> NonNull<u8> {
        assert!(
            frame.is_of(&self.device),
            "a mapped buffer of another device"
        );
        self.device.shared.check(self.buffer.id, "mapped buffer");
        let at = self.stride * self.range_of(backend::Frame::slot(frame));
        let at = usize::try_from(at).expect("mapped, so it fits");
        // SAFETY: a range's start, inside the mapping.
        unsafe { self.ptr.add(at) }
    }
}

impl<T: Pod> backend::Mapped<T, Direct3D12> for Mapped<T> {
    type Write<'f> = &'f mut [T];
    type Read<'f> = &'f [T];

    fn write<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f mut [T] {
        let at = self.start(frame).cast::<T>();
        // SAFETY: `len` `T`s of the frame's range, aligned (ranges start at
        // 256 bytes), which the GPU is done with (`Frames::begin` waited);
        // `&mut self` makes it the only reference, and it ends with the
        // frame's borrow.
        unsafe { std::slice::from_raw_parts_mut(at.as_ptr(), self.len) }
    }

    fn read<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f [T] {
        self.write(frame)
    }

    fn buffer(&self) -> Buffer {
        self.buffer
    }

    fn offset(&self, slot: Slot) -> u64 {
        self.stride * self.range_of(slot)
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl Mapped<u8> {
    /// `len` bytes at `offset` of `frame`'s range, for `fill` to write.
    pub(super) fn fill<R>(
        &mut self,
        frame: &Frame<'_>,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> R,
    ) -> R {
        let start = self.start(frame);
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.len),
            "{len} bytes at {offset} past a range of {}",
            self.len
        );
        // SAFETY: bytes of the frame's range (checked), which the GPU is
        // done with; `&mut self` keeps every other access out meanwhile.
        fill(&mut unsafe { Sink::from_raw(start.add(offset), len) })
    }
}

impl<T: Pod> Drop for Mapped<T> {
    fn drop(&mut self) {
        self.device.shared.retire(self.buffer.id);
    }
}
