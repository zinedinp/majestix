//! Mapped rings: a buffer with one region per frame slot that the CPU
//! writes every frame, or reads back what the GPU wrote. Persistently
//! mapped where buffer storage is granted (the frame reaches it straight,
//! from any code holding the slice); otherwise a CPU copy, uploaded when
//! the write ends or downloaded when the read begins.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use glow::HasContext;
use majestix_core::desc::BufferUsage;
use numerobis::elem::{Pod, as_bytes};
use numerobis::gl::Capability;

use super::frame::{Frame, Frames, Slot};
use crate::convert::int;
use crate::handle::{Buffer, Kind};
use crate::{Device, Error, Result};

/// Every slot's region starts at this alignment: enough for uniform and
/// storage bindings on every driver.
const ALIGN: u64 = 256;

/// `len` elements of `T` per frame slot.
pub struct Mapped<T: Pod> {
    device: Device,
    buffer: Buffer,
    len: usize,
    stride: u64,
    slots: u32,
    /// The one slot whose frames reach it, at offset 0; every slot's
    /// otherwise.
    only: Option<u32>,
    /// The persistent mapping.
    mapping: Option<NonNull<u8>>,
    /// The CPU copy where nothing is mapped.
    shadow: Vec<T>,
    /// Written by the GPU, read by the CPU.
    readback: bool,
    _t: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    /// A ring of `len` elements per slot of `frames`, used as `usage`.
    ///
    /// # Errors
    ///
    /// [`Error::Create`] when the driver gives no buffer or mapping.
    ///
    /// # Panics
    ///
    /// For `len` zero, an alignment of `T` above 64, or past 2 GiB.
    pub fn new(device: &Device, frames: &Frames, len: usize, usage: BufferUsage) -> Result<Self> {
        Self::make(device, (frames.count(), None), len, usage, false)
    }

    /// One region of `len` elements that only frames of `slot` reach.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    pub fn for_slot(device: &Device, slot: Slot, len: usize, usage: BufferUsage) -> Result<Self> {
        Self::make(device, (slot.count, Some(slot.index)), len, usage, false)
    }

    /// A ring of `len` elements per slot of `frames` that the GPU writes
    /// and [`read`](Self::read) reads back.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    pub fn readback(
        device: &Device,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Self> {
        Self::make(device, (frames.count(), None), len, usage, true)
    }

    /// One region of `len` elements that only frames of `slot` reach,
    /// written by the GPU and [read](Self::read) back.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    pub fn readback_for_slot(
        device: &Device,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Self> {
        Self::make(device, (slot.count, Some(slot.index)), len, usage, true)
    }

    fn make(
        device: &Device,
        (slots, only): (u32, Option<u32>),
        len: usize,
        usage: BufferUsage,
        readback: bool,
    ) -> Result<Self> {
        assert!(len > 0, "an empty mapped ring");
        assert!(align_of::<T>() <= 64, "mapped elements align to at most 64");
        let stride = (size_of::<T>() as u64 * len as u64).next_multiple_of(ALIGN);
        let size = stride * u64::from(if only.is_some() { 1 } else { slots });
        let gl = device.gl();
        let persistent = device.has(Capability::BufferStorage);
        // SAFETY: a fresh buffer; the mapping lives until the ring drops.
        let (raw, mapped) = unsafe {
            let raw = gl.create_buffer().map_err(Error::Create)?;
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(raw));
            let mapped = if persistent {
                let access = if readback {
                    glow::MAP_READ_BIT
                } else {
                    glow::MAP_WRITE_BIT
                };
                let flags = access | glow::MAP_PERSISTENT_BIT | glow::MAP_COHERENT_BIT;
                gl.buffer_storage(glow::COPY_WRITE_BUFFER, int(size), None, flags);
                let p = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, 0, int(size), flags);
                Some(NonNull::new(p).ok_or_else(|| Error::Create("a persistent mapping".into()))?)
            } else {
                let hint = if readback {
                    glow::STREAM_READ
                } else {
                    glow::DYNAMIC_DRAW
                };
                gl.buffer_data_size(glow::COPY_WRITE_BUFFER, int(size), hint);
                None
            };
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            (raw, mapped)
        };
        Ok(Self {
            device: device.clone(),
            buffer: Buffer {
                raw,
                id: device.insert(Kind::Buffer, raw.0),
                size,
                usage,
            },
            len,
            stride,
            slots,
            only,
            mapping: mapped,
            shadow: if mapped.is_none() {
                vec![zeroed(); len]
            } else {
                Vec::new()
            },
            readback,
            _t: PhantomData,
        })
    }

    /// The frame's region to write. Without a persistent mapping it is
    /// uploaded when the returned guard drops, so write it before the
    /// commands that read it.
    ///
    /// # Panics
    ///
    /// For a frame of another ring size, or a readback ring.
    pub fn write<'f>(&'f mut self, frame: &Frame<'_>) -> Write<'f, T> {
        assert!(!self.readback, "writing a readback ring");
        let offset = self.slot_offset(frame);
        let upload = self
            .mapping
            .is_none()
            .then(|| (self.device.clone(), self.buffer, offset));
        Write {
            slice: self.slice(offset),
            upload,
        }
    }

    /// What the GPU wrote into the frame's region in the slot's previous
    /// frame, which has finished.
    ///
    /// # Panics
    ///
    /// For a frame of another ring size, or a ring not made for reading.
    pub fn read<'f>(&'f mut self, frame: &Frame<'_>) -> &'f [T] {
        assert!(self.readback, "reading a ring not made by `readback`");
        let offset = self.slot_offset(frame);
        if self.mapping.is_none() {
            let bytes = size_of_val(self.shadow.as_slice());
            // SAFETY: the shadow's own bytes; `Pod` takes any bit pattern.
            let out = unsafe {
                std::slice::from_raw_parts_mut(self.shadow.as_mut_ptr().cast::<u8>(), bytes)
            };
            self.device.read_buffer(self.buffer, offset, out);
        }
        self.slice(offset)
    }

    fn slot_offset(&self, frame: &Frame<'_>) -> u64 {
        let slot = frame.slot();
        assert_eq!(slot.count, self.slots, "a frame of another ring size");
        self.offset(slot)
    }

    /// The region at `offset`: the mapping's, or the CPU copy.
    fn slice(&mut self, offset: u64) -> &mut [T] {
        match self.mapping {
            // SAFETY: the slot's region of a live persistent mapping;
            // aligned (`ALIGN` past a mapping aligned to at least 64), and
            // the slot's previous frame has finished.
            Some(base) => unsafe {
                std::slice::from_raw_parts_mut(
                    base.as_ptr()
                        .add(usize::try_from(offset).expect("2 GiB fits usize"))
                        .cast::<T>(),
                    self.len,
                )
            },
            None => &mut self.shadow,
        }
    }

    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Where `slot`'s region starts in the buffer.
    ///
    /// # Panics
    ///
    /// For another slot than the one a [`for_slot`](Self::for_slot) region is of.
    #[must_use]
    pub fn offset(&self, slot: Slot) -> u64 {
        match self.only {
            None => self.stride * u64::from(slot.index),
            Some(only) => {
                assert_eq!(
                    slot.index, only,
                    "a region of slot {only} reached from slot {}",
                    slot.index
                );
                0
            }
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether writes go straight into a persistent mapping.
    #[must_use]
    pub fn is_persistent(&self) -> bool {
        self.mapping.is_some()
    }
}

impl<T: Pod> Drop for Mapped<T> {
    fn drop(&mut self) {
        if self.mapping.is_some() {
            let gl = self.device.gl();
            // SAFETY: the ring's own mapping, unmapped once before deletion.
            unsafe {
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(self.buffer.raw));
                gl.unmap_buffer(glow::COPY_WRITE_BUFFER);
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            }
        }
        self.device.retire(self.buffer);
    }
}

/// A zeroed `T`.
fn zeroed<T: Pod>() -> T {
    // SAFETY: `Pod` types are plain data, valid as all zero bytes.
    unsafe { std::mem::zeroed() }
}

/// A frame's region of a [`Mapped`] ring, being written.
pub struct Write<'f, T: Pod> {
    slice: &'f mut [T],
    upload: Option<(Device, Buffer, u64)>,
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
        if let Some((device, buffer, offset)) = &self.upload {
            device.write_buffer(*buffer, *offset, as_bytes(self.slice));
        }
    }
}
