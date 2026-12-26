//! What the CPU writes or reads per frame, as slices handed out only for
//! the frame that owns them: a ring of one range per frame slot, or one
//! range of a single slot.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use majestix_core::backend::{self, Slot};
use majestix_core::desc::{BufferDesc, BufferUsage, Memory};
use numerobis::elem::Pod;

use super::constants::STEP;
use crate::Direct3D11;
use crate::device::Device;
use crate::error::Result;
use crate::frame::{Frame, Frames};
use crate::handle::Buffer;

/// `len` `T`s per frame slot. Dropping it retires its buffer.
pub struct Mapped<T: Pod> {
    device: Device,
    buffer: Buffer,
    len: usize,
    /// Bytes from one slot's range to the next's.
    stride: u64,
    count: u32,
    /// The one slot it belongs to.
    only: Option<u32>,
    _t: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    pub(crate) fn ring(
        device: &Device,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
        memory: Memory,
    ) -> Result<Self> {
        let count = backend::Frames::count(frames);
        Self::make(device, (count, None), len, usage, memory)
    }

    pub(crate) fn for_slot(
        device: &Device,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
        memory: Memory,
    ) -> Result<Self> {
        Self::make(device, (slot.count, Some(slot.index)), len, usage, memory)
    }

    fn make(
        device: &Device,
        (count, only): (u32, Option<u32>),
        len: usize,
        usage: BufferUsage,
        memory: Memory,
    ) -> Result<Self> {
        assert!(len > 0 && size_of::<T>() > 0, "empty mapped buffer");
        let bytes = (size_of::<T>() as u64)
            .checked_mul(len as u64)
            .expect("too large");
        // Every view's alignment.
        let stride = bytes.next_multiple_of(STEP.into());
        let buffer = device.shared.make_buffer(&BufferDesc {
            memory,
            ..BufferDesc::new(stride * only.map_or(u64::from(count), |_| 1), usage)
        })?;
        Ok(Self {
            device: device.clone(),
            buffer,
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

    /// Where `frame`'s range starts in the buffer.
    fn start(&self, frame: &Frame<'_>) -> u64 {
        assert!(
            frame.is_of(&self.device),
            "a mapped buffer of another device"
        );
        self.device.shared.check(self.buffer.id, "mapped buffer");
        self.stride * self.range_of(backend::Frame::slot(frame))
    }

    const fn bytes(&self) -> u64 {
        (size_of::<T>() * self.len) as u64
    }
}

/// A frame's range to write, handed to the GPU as this drops: before then
/// nothing may draw from or copy the buffer.
pub struct Write<'f, T: Pod> {
    device: &'f Device,
    buffer: Buffer,
    /// Where it lies in the buffer.
    at: u64,
    slice: &'f mut [T],
}

impl<T: Pod> Deref for Write<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.slice
    }
}

impl<T: Pod> DerefMut for Write<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.slice
    }
}

impl<T: Pod> Drop for Write<'_, T> {
    fn drop(&mut self) {
        let s = &self.device.shared;
        let data = self.buffer.data();
        if data.host.is_some() {
            let size = size_of_val(self.slice) as u64;
            // A failed map means a lost device, which the frame's submit
            // tells.
            let _ = s.load(data, self.at, size);
        } else {
            data.wrote();
            s.unmap(data);
        }
    }
}

/// What a frame's range held when its slot's last frame was done.
pub struct Read<'f, T: Pod>(&'f [T]);

impl<T: Pod> Deref for Read<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.0
    }
}

impl<T: Pod> backend::Mapped<T, Direct3D11> for Mapped<T> {
    type Write<'f> = Write<'f, T>;
    type Read<'f> = Read<'f, T>;

    /// # Panics
    ///
    /// When the device is lost and the range not in CPU memory.
    fn write<'f>(&'f mut self, frame: &'f Frame<'_>) -> Write<'f, T> {
        let at = self.start(frame);
        let data = self.buffer.data();
        let to: NonNull<u8> = match &data.host {
            Some(host) => host.range(at, self.bytes()),
            None => match self.device.shared.map(data, at) {
                Ok((to, _)) => to,
                Err(e) => panic!("a frame's range to write: {e}"),
            },
        };
        assert!(to.cast::<T>().is_aligned(), "elements aligned past 16");
        // SAFETY: `len` `T`s of the frame's range, which the GPU is done
        // with (`Frames::begin` waited); any bytes are a `T`. `&mut self`
        // makes it the only reference until the guard drops.
        let slice = unsafe { std::slice::from_raw_parts_mut(to.cast().as_ptr(), self.len) };
        Write {
            device: &self.device,
            buffer: self.buffer,
            at,
            slice,
        }
    }

    /// # Panics
    ///
    /// For a ring that isn't read back, or when the device is lost.
    fn read<'f>(&'f mut self, frame: &'f Frame<'_>) -> Read<'f, T> {
        let at = self.start(frame);
        let data = self.buffer.data();
        let host = data.host.as_ref().expect("a readback ring");
        if let Err(e) = self.device.shared.fetch(data, at, self.bytes()) {
            panic!("a frame's range to read: {e}");
        }
        let from = host.range(at, self.bytes()).cast::<T>();
        // SAFETY: `len` `T`s of CPU memory aligned to 256; any bytes are a
        // `T`. Copies into it wait in staging until the next fetch, which
        // takes `&mut self`.
        Read(unsafe { std::slice::from_raw_parts(from.as_ptr(), self.len) })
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

impl<T: Pod> Drop for Mapped<T> {
    fn drop(&mut self) {
        self.device.shared.retire(self.buffer.id);
    }
}
