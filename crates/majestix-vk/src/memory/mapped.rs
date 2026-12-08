//! Mapped memory as slices, handed out only for the frame that owns them:
//! a ring of one range per frame slot ([`Mapped::new`]), or one range that
//! a single slot owns ([`Mapped::for_slot`]).

use std::marker::PhantomData;
use std::ptr::NonNull;

use ash::vk::{self, Handle as _};
use numerobis::elem::{Pod, as_bytes};
use numerobis::vulkan::memory::flags;

use crate::base::handle::{Buffer, Kind};
use crate::device::{Device, Limits};
use crate::error::Result;
use crate::memory::{MemoryUse, Priority};
use crate::sync::frame::{Frame, Frames, Slot};

/// A buffer of `len` `T`s per frame slot it serves, in persistently
/// mapped, `HOST_COHERENT` memory (nothing is flushed): uniforms,
/// per-frame instances, staging, readback.
///
/// [`get_mut`](Self::get_mut) hands out the slice of the frame being
/// recorded. The GPU reads a slot's range only in frames of that slot,
/// and [`Frames::begin`] has waited for the last one, so a write can
/// neither run past the mapping nor reach a range the GPU still reads.
/// For readback, the slot holds what the GPU wrote into it the last time
/// the slot was recorded, `count` frames ago.
///
/// A ring ([`new`](Self::new)) has a range for every slot; one made
/// [`for_slot`](Self::for_slot) has a range only that slot's frames reach
/// (a staging buffer that grows and shrinks, a screenshot read back in the
/// slot's next frame).
///
/// Dropping it retires its buffer (unless that was retired already).
pub struct Mapped<T: Pod> {
    device: Device,
    buffer: Buffer,
    ptr: NonNull<u8>,
    len: usize,
    stride: u64,
    /// The ring's slot count.
    count: u32,
    /// `Some` for one slot's range only.
    only: Option<u32>,
    _t: PhantomData<T>,
}

// SAFETY: the mapping is reached only through `&self` / `&mut self` (as a
// `Vec<T>` would be), and `T: Pod` is `Send + Sync`.
unsafe impl<T: Pod> Send for Mapped<T> {}
// SAFETY: as above.
unsafe impl<T: Pod> Sync for Mapped<T> {}

/// `n` rounded up to `align`, a power of two.
const fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

/// The bytes between slots: `len` `T`s, aligned for `T` and for every
/// binding `usage` allows.
pub(crate) fn stride_for(bytes: u64, align_t: u64, usage: vk::BufferUsageFlags, s: &Limits) -> u64 {
    let mut align = align_t.max(4);
    if usage.contains(vk::BufferUsageFlags::UNIFORM_BUFFER) {
        align = align.max(s.uniform_align);
    }
    if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
        align = align.max(s.storage_align);
    }
    if usage.intersects(
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
    ) {
        align = align.max(s.texel_align);
    }
    align_up(bytes, align.next_power_of_two())
}

impl<T: Pod> Mapped<T> {
    /// A ring: `len` `T`s for each slot of `frames`, zeroed, in `memory`
    /// ([`MemoryUse::Upload`] for what the CPU writes,
    /// [`MemoryUse::Readback`] for what it reads), usable as `usage`.
    ///
    /// # Errors
    ///
    /// Out of memory, or no host-visible memory type fits.
    ///
    /// # Panics
    ///
    /// With `len` 0, a zero-sized `T`, or memory that isn't mapped.
    pub fn new(
        device: &Device,
        frames: &Frames,
        len: usize,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
    ) -> Result<Self> {
        assert_eq!(
            frames.device_id(),
            device.shared.id,
            "frames of another device"
        );
        Self::make(device, frames.count(), None, len, usage, memory)
    }

    /// One range of `len` `T`s that only frames of `slot` reach.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and with a slot of another device.
    pub fn for_slot(
        device: &Device,
        slot: Slot,
        len: usize,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
    ) -> Result<Self> {
        assert_eq!(slot.device, device.shared.id, "slot of another device");
        Self::make(device, slot.count, Some(slot.index), len, usage, memory)
    }

    fn make(
        device: &Device,
        count: u32,
        only: Option<u32>,
        len: usize,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
    ) -> Result<Self> {
        assert!(len > 0 && size_of::<T>() > 0, "empty mapped buffer");
        assert!(memory.is_mapped(), "{memory:?} memory isn't mapped");
        let s = &*device.shared;
        let bytes = (size_of::<T>() as u64)
            .checked_mul(len as u64)
            .expect("too large");
        let stride = stride_for(bytes, align_of::<T>() as u64, usage, &s.limits);
        let ranges = if only.is_some() { 1 } else { u64::from(count) };
        let size = stride * ranges;
        usize::try_from(size).expect("larger than the address space");
        // Staging is copied from once; the rest is read every frame.
        let priority = if memory == MemoryUse::Staging {
            Priority::Low
        } else {
            Priority::Normal
        };
        let (raw, at) = s.buffer(
            size,
            usage,
            memory,
            priority,
            flags::HOST_VISIBLE | flags::HOST_COHERENT,
            align_of::<T>() as u64,
        )?;
        let ptr = at.mapped.expect("host-visible blocks are mapped");
        #[expect(clippy::cast_possible_truncation, reason = "checked to fit above")]
        // SAFETY: the range is `size` bytes of the block's mapping, fresh,
        // which nothing else reaches.
        unsafe {
            ptr.as_ptr().write_bytes(0, size as usize);
        }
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
            ptr,
            len,
            stride,
            count,
            only,
            _t: PhantomData,
        })
    }

    /// The index of `slot`'s range.
    /// Slot `index` of a ring of `count` on its device.
    pub(crate) fn slot_of(&self, index: u32, count: u32) -> Slot {
        Slot {
            device: self.device.shared.id,
            index,
            count,
        }
    }

    fn range_of(&self, slot: Slot) -> u64 {
        assert!(
            slot.device == self.device.shared.id && slot.count == self.count,
            "slot of another ring"
        );
        match self.only {
            None => u64::from(slot.index),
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

    fn at(&self, slot: Slot) -> *mut T {
        let range = self.range_of(slot);
        // Retired by the host: its range is freed once its frame is done,
        // so no frame after may reach it.
        self.device.shared.check(&self.buffer);
        let offset = usize::try_from(self.stride * range).expect("checked at creation");
        // SAFETY: inside the mapping; aligned for `T` (blocks map at 64
        // bytes or more, ranges and strides are aligned to `T`).
        unsafe { self.ptr.as_ptr().add(offset).cast() }
    }

    /// The frame's range, to write (or read back).
    ///
    /// # Panics
    ///
    /// When the frame's slot has no range here, or the buffer was retired.
    pub fn get_mut<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f mut [T] {
        let p = self.at(frame.slot());
        // SAFETY: `len` `T`s of the frame's range, which the GPU is done
        // with (`Frames::begin` waited); `&mut self` makes it the only
        // reference, and it ends with the frame's borrow.
        unsafe { std::slice::from_raw_parts_mut(p, self.len) }
    }

    /// The frame's range, to read back.
    ///
    /// # Panics
    ///
    /// As [`get_mut`](Self::get_mut).
    #[must_use]
    pub fn get<'f>(&'f self, frame: &'f Frame<'_>) -> &'f [T] {
        let p = self.at(frame.slot());
        // SAFETY: as for `get_mut`, shared.
        unsafe { std::slice::from_raw_parts(p, self.len) }
    }

    /// The whole buffer, every range.
    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Where `slot`'s range starts in [`buffer`](Self::buffer), in bytes.
    ///
    /// # Panics
    ///
    /// When `slot` has no range here.
    #[must_use]
    pub fn offset(&self, slot: Slot) -> u64 {
        self.stride * self.range_of(slot)
    }

    /// The `T`s per range.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: a range holds at least one `T`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The bytes of one range (`len` `T`s).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (size_of::<T>() * self.len) as u64
    }
}

impl Mapped<u8> {
    /// Writes `value` at byte `offset` of the frame's range: a uniform
    /// block in a buffer of several (`std140` blocks at 256-byte strides),
    /// whatever its alignment.
    ///
    /// # Panics
    ///
    /// When it runs past the range, or as [`get_mut`](Self::get_mut).
    pub fn write<V: Pod>(&mut self, frame: &Frame<'_>, offset: usize, value: &V) {
        self.write_slice(frame, offset, std::slice::from_ref(value));
    }

    /// Writes `values` at byte `offset` of the frame's range.
    ///
    /// # Panics
    ///
    /// As [`write`](Self::write).
    pub fn write_slice<V: Pod>(&mut self, frame: &Frame<'_>, offset: usize, values: &[V]) {
        let bytes = as_bytes(values);
        let range = self.get_mut(frame);
        let end = offset
            .checked_add(bytes.len())
            .filter(|&e| e <= range.len());
        let end = end.unwrap_or_else(|| {
            panic!(
                "{} bytes at {offset} past a range of {}",
                bytes.len(),
                range.len()
            )
        });
        range[offset..end].copy_from_slice(bytes);
    }
}

impl<T: Pod> Drop for Mapped<T> {
    fn drop(&mut self) {
        // Freed once the frame being recorded is done.
        self.device.retire(self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides() {
        let limits = Limits {
            uniform_align: 256,
            storage_align: 64,
            texel_align: 16,
            push_constants: 128,
            uniform_range: 65536,
            storage_range: u32::MAX,
            timestamp_period: 1.0,
            atom: 64,
        };
        let v = vk::BufferUsageFlags::VERTEX_BUFFER;
        assert_eq!(stride_for(12 * 10, 4, v, &limits), 120);
        assert_eq!(stride_for(10, 1, v, &limits), 12, "at least 4-byte aligned");
        assert_eq!(
            stride_for(100, 4, vk::BufferUsageFlags::UNIFORM_BUFFER, &limits),
            256
        );
        assert_eq!(
            stride_for(100, 4, vk::BufferUsageFlags::STORAGE_BUFFER | v, &limits),
            128
        );
        assert_eq!(
            stride_for(8, 8, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER, &limits),
            16
        );
    }
}
