//! Mapped rings: a buffer with one region per frame slot that the CPU
//! writes every frame. Persistently mapped where buffer storage is granted
//! (the frame writes straight into it, from any code holding the slice);
//! otherwise a CPU copy uploaded when the write ends.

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
    /// The persistent mapping.
    mapping: Option<NonNull<u8>>,
    /// The CPU copy where nothing is mapped.
    shadow: Vec<T>,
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
        assert!(len > 0, "an empty mapped ring");
        assert!(align_of::<T>() <= 64, "mapped elements align to at most 64");
        let stride = (size_of::<T>() as u64 * len as u64).next_multiple_of(ALIGN);
        let slots = frames.count();
        let size = stride * u64::from(slots);
        let gl = device.gl();
        let persistent = device.has(Capability::BufferStorage);
        // SAFETY: a fresh buffer; the mapping lives until the ring drops.
        let (raw, mapped) = unsafe {
            let raw = gl.create_buffer().map_err(Error::Create)?;
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(raw));
            let mapped = if persistent {
                let flags = glow::MAP_WRITE_BIT | glow::MAP_PERSISTENT_BIT | glow::MAP_COHERENT_BIT;
                gl.buffer_storage(glow::COPY_WRITE_BUFFER, int(size), None, flags);
                let p = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, 0, int(size), flags);
                Some(NonNull::new(p).ok_or_else(|| Error::Create("a persistent mapping".into()))?)
            } else {
                gl.buffer_data_size(glow::COPY_WRITE_BUFFER, int(size), glow::DYNAMIC_DRAW);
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
            mapping: mapped,
            shadow: if mapped.is_none() { vec![zeroed(); len] } else { Vec::new() },
            _t: PhantomData,
        })
    }

    /// The frame's region to write. Without a persistent mapping it is
    /// uploaded when the returned guard drops, so write it before the
    /// commands that read it.
    ///
    /// # Panics
    ///
    /// For a frame of another ring size.
    pub fn write<'f>(&'f mut self, frame: &Frame<'_>) -> Write<'f, T> {
        let slot = frame.slot();
        assert_eq!(slot.count(), self.slots, "a frame of another ring size");
        let offset = self.offset(slot);
        let slice = match self.mapping {
            // SAFETY: the slot's region of a live persistent mapping;
            // aligned (`ALIGN` past a mapping aligned to at least 64), and
            // the slot's previous frame has finished.
            Some(base) => unsafe {
                std::slice::from_raw_parts_mut(
                    base.as_ptr().add(usize::try_from(offset).expect("2 GiB fits usize")).cast::<T>(),
                    self.len,
                )
            },
            None => &mut self.shadow,
        };
        Write {
            slice,
            upload: self.mapping.is_none().then(|| (self.device.clone(), self.buffer, offset)),
        }
    }

    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Where `slot`'s region starts in the buffer.
    #[must_use]
    pub fn offset(&self, slot: Slot) -> u64 {
        self.stride * u64::from(slot.index())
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
