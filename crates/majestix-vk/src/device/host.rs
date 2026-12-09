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
        s.alive()?;
        if !after.seen_done() && !after.is_done()? {
            return Err(Error::NotReady);
        }
        let len = std::mem::size_of_val(out);
        let map = self.mapping(buffer, offset, len)?;
        s.invalidate(&map, len as u64)?;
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
        s.flush(&map, bytes.len() as u64)
    }

    /// From now on treats host-visible memory as if it weren't coherent:
    /// what is made after flushes and invalidates on every host access
    /// ([`Mapped`](crate::Mapped), [`read`](Self::read),
    /// [`write`](Self::write)), which Vulkan allows on coherent memory
    /// too. For tests of that path on GPUs whose host-visible memory is
    /// all coherent; it only costs time.
    #[doc(hidden)]
    pub fn assume_non_coherent(&self, on: bool) {
        self.shared.allocator.set_flush_always(on);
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
        // SAFETY: inside the buffer's range of the mapping (checked against
        // its size above).
        Ok(unsafe { at.at(skip) })
    }
}
