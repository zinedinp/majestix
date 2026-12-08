//! The CPU reading and writing buffers in mapped memory outside the frame
//! ring: [`Device::read`] after a [`Submission`] that wrote them, and
//! [`Device::write`] before one that reads them.
//!
//! Unlike [`Mapped`](crate::Mapped), which hands out the range of the frame
//! being recorded, these copy, and take any host-visible buffer
//! ([`MemoryUse::Readback`](crate::MemoryUse::Readback),
//! [`Upload`](crate::MemoryUse::Upload), …), coherent or not: memory that
//! isn't coherent is invalidated before a read and flushed after a write,
//! in whole `nonCoherentAtomSize` blocks.

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use super::{Device, Submission};
use crate::base::handle::Buffer;
use crate::error::{Error, Result};
use crate::memory::Mapping;

impl Device {
    /// Copies `out.len()` `T`s from byte `offset` of `buffer` into `out`, as
    /// the GPU left them once `after` finished. The submission makes its
    /// writes visible to the host with a barrier to
    /// [`Scope::HOST_READ`](crate::sync::barrier::Scope::HOST_READ) after
    /// them (a fence alone doesn't).
    ///
    /// # Errors
    ///
    /// [`Error::NotReady`] while `after` hasn't finished (wait for it
    /// first), [`Error::Stale`] for a retired buffer, [`Error::Invalid`]
    /// when the range runs past it, `after` is of another device, or its
    /// memory isn't mapped; [`Error::DeviceLost`].
    pub fn read<T: Pod>(
        &self,
        after: &Submission,
        buffer: Buffer,
        offset: u64,
        out: &mut [T],
    ) -> Result<()> {
        let s = &*self.shared;
        if after.device_id() != s.id {
            return Err(Error::Invalid("read after a submission of another device"));
        }
        if !after.seen_done() && !after.is_done()? {
            return Err(Error::NotReady);
        }
        let len = std::mem::size_of_val(out);
        let map = self.mapping(buffer, offset, len)?;
        if !map.coherent {
            let range = atoms(&map, len as u64, s.limits.atom);
            // SAFETY: a live mapped range of this device's memory, inside
            // its block, aligned to the atom size.
            unsafe { s.raw.invalidate_mapped_memory_ranges(&[range]) }.map_err(|e| s.note(e))?;
        }
        // SAFETY: `len` bytes of the live buffer's mapping (checked against
        // its size) into `out`'s own bytes; any bit pattern is a `T`. The
        // GPU is done writing (`after` finished); a later submission that
        // writes the same range is the host's to keep apart, as for a
        // frame's `Mapped` range.
        unsafe {
            map.ptr
                .as_ptr()
                .copy_to_nonoverlapping(out.as_mut_ptr().cast::<u8>(), len);
        }
        Ok(())
    }

    /// Copies `data` to byte `offset` of `buffer`, for submissions made
    /// after: what a submission still in flight reads of the range is the
    /// host's to keep apart (write it before submitting, or wait first).
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a retired buffer, [`Error::Invalid`] when the
    /// range runs past it or its memory isn't mapped;
    /// [`Error::DeviceLost`].
    pub fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) -> Result<()> {
        let s = &*self.shared;
        s.alive()?;
        let bytes = as_bytes(data);
        let map = self.mapping(buffer, offset, bytes.len())?;
        // SAFETY: `bytes` into the live buffer's mapping, inside its size.
        unsafe {
            map.ptr
                .as_ptr()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        if !map.coherent {
            let range = atoms(&map, bytes.len() as u64, s.limits.atom);
            // SAFETY: as in `read`.
            unsafe { s.raw.flush_mapped_memory_ranges(&[range]) }.map_err(|e| s.note(e))?;
        }
        Ok(())
    }

    /// Where `len` bytes at `offset` of `buffer` are mapped.
    fn mapping(&self, buffer: Buffer, offset: u64, len: usize) -> Result<Mapping> {
        let s = &*self.shared;
        s.try_check(&buffer)?;
        let len = len as u64;
        if len > 0 && !buffer.contains(offset, len) {
            return Err(Error::Invalid("host access past the end of the buffer"));
        }
        let held = s.registry.get(buffer.id).ok_or(Error::Stale("Buffer"))?;
        let at = s
            .allocator
            .mapping(held.owner, held.offset)
            .ok_or(Error::Invalid("the buffer's memory isn't host-visible"))?;
        let skip =
            usize::try_from(offset).map_err(|_| Error::Invalid("offset past the address space"))?;
        Ok(Mapping {
            // SAFETY: inside the buffer's range of the mapping (checked
            // against its size above).
            ptr: unsafe { at.ptr.add(skip) },
            offset: at.offset + offset,
            ..at
        })
    }
}

/// The atom-aligned range of `memory` covering `len` bytes at `map`,
/// inside its block.
fn atoms(map: &Mapping, len: u64, atom: u64) -> vk::MappedMemoryRange<'static> {
    let (offset, size) = atom_range(map.offset, len, atom, map.block);
    vk::MappedMemoryRange::default()
        .memory(map.memory)
        .offset(offset)
        .size(size)
}

/// `[at, at + len)` widened to `atom` boundaries, the end capped at `block`
/// (a range that ends the block needn't be aligned).
fn atom_range(at: u64, len: u64, atom: u64, block: u64) -> (u64, u64) {
    let atom = atom.max(1);
    let start = at - at % atom;
    let end = (at + len).next_multiple_of(atom).min(block);
    (start, end.saturating_sub(start))
}

#[cfg(test)]
mod tests {
    use super::atom_range;

    #[test]
    fn ranges_widen_to_atoms_inside_the_block() {
        assert_eq!(atom_range(0, 4, 64, 1024), (0, 64));
        assert_eq!(atom_range(70, 10, 64, 1024), (64, 64));
        assert_eq!(atom_range(60, 10, 64, 1024), (0, 128));
        assert_eq!(
            atom_range(1000, 24, 64, 1024),
            (960, 64),
            "capped at the block"
        );
        assert_eq!(atom_range(5, 3, 1, 1024), (5, 3), "coherent-sized atoms");
    }
}
