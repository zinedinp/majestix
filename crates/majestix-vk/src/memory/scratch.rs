//! The device's staging ring for uploads recorded into a frame or
//! submission ([`Recording::write_image`](crate::Recording::write_image),
//! [`write_buffer`](crate::Recording::write_buffer)) and for batches of
//! [`Uploads`](crate::device::Uploads): chunks of host memory, mapped once,
//! that bytes are bumped into instead of a `vkCreateBuffer` and an
//! allocation per call.
//!
//! A chunk is used again once everything that used it is done: the epoch
//! of its last use is one the retire queue would collect now (frames
//! finished, no submission pinning it), the same rule that freed the
//! staging buffer of a call before. An upload larger than a chunk gets a
//! buffer of its own, retired after its copy is recorded.

use std::ptr::NonNull;
use std::sync::atomic::Ordering::SeqCst;

use ash::vk::{self, Handle as _};
use numerobis::vulkan::memory::flags;

use super::{MemoryUse, Priority};
use crate::base::handle::{Buffer, Kind};
use crate::device::{Shared, lock};
use crate::error::{Error, Result};

/// Bytes per chunk.
const CHUNK: u64 = 4 << 20;
/// Larger uploads get a buffer of their own.
const LARGEST: u64 = 16 << 20;

struct Chunk {
    buffer: Buffer,
    ptr: NonNull<u8>,
    size: u64,
    used: u64,
    /// The epoch of its newest use.
    epoch: u64,
}

/// The chunks; the first with room is bumped into.
#[derive(Default)]
pub(crate) struct Scratch {
    chunks: Vec<Chunk>,
    current: usize,
}

// SAFETY: the mappings are plain addresses into memory the chunks' buffers
// own; a range is written only by the call that took it.
unsafe impl Send for Scratch {}

/// Bytes put where a copy reads them: `buffer` from `offset`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Staged {
    pub buffer: Buffer,
    pub offset: u64,
    /// A buffer of its own: retire it once the copy is recorded.
    pub own: bool,
}

impl Shared {
    /// `bytes` in host memory for a copy to read, at an offset that is a
    /// multiple of `align`.
    pub(crate) fn stage(&self, bytes: &[u8], align: u64) -> Result<Staged> {
        self.stage_with(bytes.len() as u64, align, |w| w.put(0, bytes))
    }

    /// `len` bytes in host memory for a copy to read, at a multiple of
    /// `align`, which `fill` writes through a [`Writer`].
    pub(crate) fn stage_with(
        &self,
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Writer),
    ) -> Result<Staged> {
        self.alive()?;
        let size =
            usize::try_from(len).map_err(|_| Error::Invalid("upload past the address space"))?;
        if len > LARGEST {
            let (buffer, ptr) = self.own_staging(len)?;
            fill(&mut Writer { ptr, len: size });
            return Ok(Staged {
                buffer,
                offset: 0,
                own: true,
            });
        }
        let align = align.max(1);
        let (ptr, staged) = {
            let mut scratch = lock(&self.scratch);
            let epoch = self.epoch.load(SeqCst);
            let index = self.room(&mut scratch, len, align)?;
            let chunk = &mut scratch.chunks[index];
            let offset = chunk.used.next_multiple_of(align);
            chunk.used = offset + len;
            chunk.epoch = chunk.epoch.max(epoch);
            let (buffer, base) = (chunk.buffer, chunk.ptr);
            scratch.current = index;
            let at = usize::try_from(offset)
                .map_err(|_| Error::Invalid("offset past the address space"))?;
            // SAFETY: inside the chunk's mapping (`offset + len <= size`).
            let ptr = unsafe { base.add(at) };
            (
                ptr,
                Staged {
                    buffer,
                    offset,
                    own: false,
                },
            )
        };
        // Outside the lock: the range is this call's alone.
        fill(&mut Writer { ptr, len: size });
        Ok(staged)
    }

    /// A registered staging buffer of `len` bytes of its own, and its
    /// mapping; retired by the caller once its copy is recorded.
    fn own_staging(&self, len: u64) -> Result<(Buffer, NonNull<u8>)> {
        let (raw, at) = self.buffer(
            len.max(4),
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Staging,
            Priority::Low,
            flags::HOST_VISIBLE | flags::HOST_COHERENT,
            1,
        )?;
        let id = self
            .registry
            .insert(Kind::Buffer, raw.as_raw(), at.key, at.offset);
        let Some(ptr) = at.mapped else {
            // Asked host-visible: always mapped. Not worth a panic.
            self.retire_id(id);
            return Err(Error::NoMemoryType);
        };
        let buffer = Buffer {
            raw,
            id,
            size: len.max(4),
            usage: vk::BufferUsageFlags::TRANSFER_SRC,
        };
        Ok((buffer, ptr))
    }

    /// A chunk with `len` bytes free at `align`: the current one, one done
    /// with (emptied), or a new one.
    fn room(&self, scratch: &mut Scratch, len: u64, align: u64) -> Result<usize> {
        let fits = |c: &Chunk| c.used.next_multiple_of(align) + len <= c.size;
        if scratch.chunks.get(scratch.current).is_some_and(fits) {
            return Ok(scratch.current);
        }
        for (i, chunk) in scratch.chunks.iter_mut().enumerate() {
            if self.released(chunk.epoch) {
                chunk.used = 0;
            }
            if fits(chunk) {
                return Ok(i);
            }
        }
        let size = CHUNK.max(len);
        let (buffer, ptr) = self.own_staging(size)?;
        scratch.chunks.push(Chunk {
            buffer,
            ptr,
            size,
            used: 0,
            epoch: 0,
        });
        Ok(scratch.chunks.len() - 1)
    }

    /// Lets go of the chunks nothing uses any more.
    pub(crate) fn trim_scratch(&self) {
        let mut scratch = lock(&self.scratch);
        let mut i = 0;
        while i < scratch.chunks.len() {
            if self.released(scratch.chunks[i].epoch) {
                let chunk = scratch.chunks.swap_remove(i);
                self.retire_id(chunk.buffer.id);
            } else {
                i += 1;
            }
        }
        scratch.current = 0;
    }

    /// The staging chunks live, for tests.
    pub(crate) fn scratch_chunks(&self) -> usize {
        lock(&self.scratch).chunks.len()
    }
}

/// Where [`Shared::stage_with`]'s caller writes its bytes: a range of
/// mapped memory, written only through bounds-checked copies (no reference
/// to the mapping is made).
pub(crate) struct Writer {
    ptr: NonNull<u8>,
    len: usize,
}

impl Writer {
    /// Copies `bytes` to `at` of the range.
    ///
    /// # Panics
    ///
    /// When they run past it.
    pub fn put(&mut self, at: usize, bytes: &[u8]) {
        let end = at.checked_add(bytes.len()).expect("past the address space");
        assert!(
            end <= self.len,
            "{end} bytes into a staging range of {}",
            self.len
        );
        // SAFETY: inside the range (checked), which this writer's call
        // took alone; the mapping is coherent host memory.
        unsafe {
            self.ptr
                .as_ptr()
                .add(at)
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
    }
}
