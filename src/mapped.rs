//! Mapped memory as slices: one range per frame slot, handed out only for
//! the frame that owns it.

use std::marker::PhantomData;
use std::ptr::NonNull;

use ash::vk::{self, Handle as _};
use numerobis::elem::Pod;
use numerobis::vulkan::alloc::Usage;
use numerobis::vulkan::memory::flags;

use crate::device::{Device, Shared};
use crate::error::Result;
use crate::frame::{Frame, Frames, Slot};
use crate::handle::{Buffer, Kind};
use crate::registry::Dead;

/// A buffer of `len` `T`s per frame slot, persistently mapped
/// (`HOST_COHERENT`, so nothing is flushed): uniforms, per-frame
/// instances, staging, readback.
///
/// [`get_mut`](Self::get_mut) hands out the slice of the frame being
/// recorded. The GPU reads that slot only in frames of the same slot, and
/// [`Frames::begin`] has waited for the last one, so a write can neither
/// run past the mapping nor reach a range the GPU still reads. For
/// readback, the slot holds what the GPU wrote into it the last time the
/// slot was recorded, `count` frames ago.
///
/// Dropping it retires its buffer (unless that was retired already) and
/// memory.
pub struct Mapped<T: Pod> {
    device: Device,
    buffer: Buffer,
    memory: vk::DeviceMemory,
    ptr: NonNull<u8>,
    len: usize,
    stride: u64,
    slots: u32,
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
pub(crate) fn stride_for(
    bytes: u64,
    align_t: u64,
    usage: vk::BufferUsageFlags,
    s: &crate::device::Limits,
) -> u64 {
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
    /// `len` `T`s for each slot of `frames`, zeroed, in memory for `memory`
    /// ([`Usage::Upload`] for what the CPU writes, [`Usage::Readback`] for
    /// what it reads), usable as `usage`.
    ///
    /// # Errors
    ///
    /// Out of memory, or no host-visible memory type fits.
    ///
    /// # Panics
    ///
    /// With `len` 0 or a zero-sized `T`.
    pub fn new(
        device: &Device,
        frames: &Frames,
        len: usize,
        usage: vk::BufferUsageFlags,
        memory: Usage,
    ) -> Result<Self> {
        assert!(len > 0 && size_of::<T>() > 0, "empty mapped ring");
        assert_eq!(
            frames.device_id(),
            device.shared.id,
            "frames of another device"
        );
        let s: &Shared = &device.shared;
        let slots = frames.count();
        let bytes = (size_of::<T>() as u64)
            .checked_mul(len as u64)
            .expect("ring too large");
        let stride = stride_for(bytes, align_of::<T>() as u64, usage, &s.limits);
        let size = stride * u64::from(slots);
        let (raw, mem) = s.buffer(
            size,
            usage,
            memory,
            flags::HOST_VISIBLE | flags::HOST_COHERENT,
        )?;
        // SAFETY: fresh host-visible memory, mapped once for its lifetime.
        let mapped = unsafe {
            s.raw
                .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        };
        let mapped = mapped
            .and_then(|p| NonNull::new(p.cast::<u8>()).ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED));
        let ptr = match mapped {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: unused.
                unsafe {
                    s.destroy(Dead {
                        kind: Kind::Buffer,
                        raw: raw.as_raw(),
                        memory: mem.as_raw(),
                    });
                }
                return Err(e.into());
            }
        };
        let size_bytes = usize::try_from(size).expect("ring larger than the address space");
        // SAFETY: the mapping spans `size` bytes; no GPU work uses it yet.
        unsafe { ptr.as_ptr().write_bytes(0, size_bytes) };
        let id = s.registry.insert(Kind::Buffer, raw.as_raw(), 0);
        Ok(Self {
            device: device.clone(),
            buffer: Buffer {
                raw,
                id,
                size,
                usage,
            },
            memory: mem,
            ptr,
            len,
            stride,
            slots,
            _t: PhantomData,
        })
    }

    fn at(&self, slot: Slot) -> *mut T {
        assert!(
            slot.device == self.device.shared.id && slot.count == self.slots,
            "slot of another ring"
        );
        let offset =
            usize::try_from(self.stride * u64::from(slot.index)).expect("checked at creation");
        // SAFETY: inside the mapping (`index < slots`), aligned for `T`
        // (the mapping is aligned to at least 64 bytes, the stride to
        // `align_of::<T>()`).
        unsafe { self.ptr.as_ptr().add(offset).cast() }
    }

    /// The frame's slot, to write (or read back).
    pub fn get_mut<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f mut [T] {
        let p = self.at(frame.slot());
        // SAFETY: `len` `T`s of the frame's slot, which the GPU is done
        // with (`Frames::begin` waited); `&mut self` makes it the only
        // reference, and it ends with the frame's borrow.
        unsafe { std::slice::from_raw_parts_mut(p, self.len) }
    }

    /// The frame's slot, to read back.
    #[must_use]
    pub fn get<'f>(&'f self, frame: &'f Frame<'_>) -> &'f [T] {
        let p = self.at(frame.slot());
        // SAFETY: as for `get_mut`, shared.
        unsafe { std::slice::from_raw_parts(p, self.len) }
    }

    /// The whole buffer, every slot.
    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Where `slot`'s range starts in [`buffer`](Self::buffer), in bytes.
    ///
    /// # Panics
    ///
    /// When `slot` is of another ring.
    #[must_use]
    pub fn offset(&self, slot: Slot) -> u64 {
        assert!(
            slot.device == self.device.shared.id && slot.count == self.slots,
            "slot of another ring"
        );
        self.stride * u64::from(slot.index)
    }

    /// The `T`s per slot.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: a ring holds at least one `T` per slot.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The bytes of one slot's range (`len` `T`s).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (size_of::<T>() * self.len) as u64
    }
}

impl<T: Pod> Drop for Mapped<T> {
    fn drop(&mut self) {
        let s = &*self.device.shared;
        if let Some(dead) = s.registry.remove(self.buffer.id) {
            s.file(dead);
        }
        // Freed (and so unmapped) once the frame being recorded is done.
        s.file(Dead {
            kind: Kind::Memory,
            raw: self.memory.as_raw(),
            memory: 0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Limits;

    #[test]
    fn strides() {
        let limits = Limits {
            uniform_align: 256,
            storage_align: 64,
            texel_align: 16,
            push_constants: 128,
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
