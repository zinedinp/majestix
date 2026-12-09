//! Buffers: made, written and read back.

use glow::HasContext;
use majestix_core::desc::{BufferDesc, Memory};
use majestix_core::image::Sink;
use numerobis::gl::Capability;

use crate::convert::int;
use crate::handle::{Buffer, Kind};
use crate::{Device, Error, Result};

impl Device {
    /// A buffer of `desc.size` bytes, undefined until written (as in Vulkan).
    ///
    /// # Errors
    ///
    /// [`Error::Create`] when the driver gives no name.
    ///
    /// # Panics
    ///
    /// Past 2 GiB, or with a size of zero.
    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        assert!(desc.size > 0, "a buffer of zero bytes");
        let size = int(desc.size);
        // SAFETY: a fresh name, bound to the copy target only here.
        let raw = unsafe {
            let raw = self.gl().create_buffer().map_err(Error::Create)?;
            self.gl().bind_buffer(glow::COPY_WRITE_BUFFER, Some(raw));
            if self.has(Capability::BufferStorage)
                && matches!(desc.memory, Memory::Device | Memory::DeviceMapped)
            {
                self.gl().buffer_storage(
                    glow::COPY_WRITE_BUFFER,
                    size,
                    None,
                    glow::DYNAMIC_STORAGE_BIT | glow::MAP_READ_BIT,
                );
            } else {
                let hint = match desc.memory {
                    Memory::Device | Memory::DeviceMapped => glow::STATIC_DRAW,
                    Memory::Upload => glow::DYNAMIC_DRAW,
                    Memory::Readback => glow::STREAM_READ,
                };
                self.gl()
                    .buffer_data_size(glow::COPY_WRITE_BUFFER, size, hint);
            }
            self.gl().bind_buffer(glow::COPY_WRITE_BUFFER, None);
            raw
        };
        Ok(Buffer {
            raw,
            id: self.insert(Kind::Buffer, raw.0),
            size: desc.size,
            usage: desc.usage,
        })
    }

    /// Writes `bytes` at `offset` now. GL orders it before every command
    /// issued after it and after every one before.
    ///
    /// # Panics
    ///
    /// When the range lies past the buffer, or the handle is stale.
    pub fn write_buffer(&self, buffer: Buffer, offset: u64, bytes: &[u8]) {
        self.check(buffer.id, "buffer");
        buffer.check_range(offset, bytes.len() as u64, "write");
        if bytes.is_empty() {
            return;
        }
        // SAFETY: a live buffer, in range.
        unsafe {
            self.gl()
                .bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer.raw));
            self.gl()
                .buffer_sub_data_u8_slice(glow::COPY_WRITE_BUFFER, int(offset), bytes);
            self.gl().bind_buffer(glow::COPY_WRITE_BUFFER, None);
        }
    }

    /// Whether a buffer of `memory` takes a write mapping: not one in
    /// device memory. In immutable storage (buffer storage) it isn't made
    /// mappable for writes; without, it is `STATIC_DRAW`, and a driver
    /// that sees it mapped moves it to host memory (NVIDIA's "copied/moved
    /// from VIDEO memory to HOST memory"), where every draw then reads it.
    pub(crate) const fn maps_for_writes(memory: Memory) -> bool {
        !matches!(memory, Memory::Device | Memory::DeviceMapped)
    }

    /// [`write_buffer`](Self::write_buffer) without GL's implicit wait:
    /// the range mapped unsynchronized (and its old bytes invalidated),
    /// `glBufferSubData` where the driver maps nothing. A driver can't
    /// tell which part of a buffer the GPU still reads, so a plain write
    /// to a busy buffer waits or copies.
    ///
    /// # Safety
    ///
    /// No command the GPU may still run reads or writes the range: its
    /// frame finished (a slot's fence, an arena's epoch). `buffer` maps
    /// for writes ([`maps_for_writes`](Self::maps_for_writes)).
    ///
    /// # Panics
    ///
    /// As [`write_buffer`](Self::write_buffer).
    pub(crate) unsafe fn write_unsynchronized(&self, buffer: Buffer, offset: u64, bytes: &[u8]) {
        // SAFETY: the caller's promise, passed on.
        unsafe {
            self.write_unsynchronized_with(buffer, offset, bytes.len(), |sink| sink.put(0, bytes));
        }
    }

    /// [`write_unsynchronized`](Self::write_unsynchronized) of `len` bytes
    /// that `fill` writes straight into the mapped range through a
    /// [`Sink`] (through a `Vec` where the driver maps nothing). `fill`
    /// must not call GL: the buffer is mapped meanwhile.
    ///
    /// # Safety
    ///
    /// As [`write_unsynchronized`](Self::write_unsynchronized).
    ///
    /// # Panics
    ///
    /// As [`write_buffer`](Self::write_buffer).
    pub(crate) unsafe fn write_unsynchronized_with<R>(
        &self,
        buffer: Buffer,
        offset: u64,
        len: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> R,
    ) -> R {
        /// Unmaps the buffer bound for the write, also when `fill`
        /// panics.
        struct Unmap<'a>(&'a glow::Context, glow::NativeBuffer);
        impl Drop for Unmap<'_> {
            fn drop(&mut self) {
                // SAFETY: the buffer mapped below, bound again in case
                // `fill` moved the binding.
                unsafe {
                    self.0.bind_buffer(glow::COPY_WRITE_BUFFER, Some(self.1));
                    self.0.unmap_buffer(glow::COPY_WRITE_BUFFER);
                    self.0.bind_buffer(glow::COPY_WRITE_BUFFER, None);
                }
            }
        }
        self.check(buffer.id, "buffer");
        buffer.check_range(offset, len as u64, "write");
        if len == 0 {
            return fill(&mut Sink::new(&mut []));
        }
        let gl = self.gl();
        let flags =
            glow::MAP_WRITE_BIT | glow::MAP_UNSYNCHRONIZED_BIT | glow::MAP_INVALIDATE_RANGE_BIT;
        // SAFETY: a live buffer, in range; the caller's promise that the
        // GPU is done with the range, so writing it without a wait races
        // nothing; unmapped (by the guard) before anything else touches
        // the buffer.
        unsafe {
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer.raw));
            let p =
                gl.map_buffer_range(glow::COPY_WRITE_BUFFER, int(offset), int(len as u64), flags);
            if let Some(p) = std::ptr::NonNull::new(p) {
                let _unmap = Unmap(gl, buffer.raw);
                // `len` writable bytes of the mapping, which nothing else
                // touches while it lives.
                fill(&mut Sink::from_raw(p, len))
            } else {
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
                let mut bytes = vec![0; len];
                let r = fill(&mut Sink::new(&mut bytes));
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer.raw));
                gl.buffer_sub_data_u8_slice(glow::COPY_WRITE_BUFFER, int(offset), &bytes);
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
                r
            }
        }
    }

    /// Reads `out.len()` bytes from `offset`, waiting for the GPU.
    ///
    /// # Panics
    ///
    /// When the range lies past the buffer, the handle is stale, or the
    /// driver refuses to map it.
    pub fn read_buffer(&self, buffer: Buffer, offset: u64, out: &mut [u8]) {
        self.check(buffer.id, "buffer");
        buffer.check_range(offset, out.len() as u64, "read");
        if out.is_empty() {
            return;
        }
        // SAFETY: a live buffer, mapped for reading in range and unmapped
        // before anything else touches it.
        unsafe {
            self.gl()
                .bind_buffer(glow::COPY_READ_BUFFER, Some(buffer.raw));
            let p = self.gl().map_buffer_range(
                glow::COPY_READ_BUFFER,
                int(offset),
                int(out.len() as u64),
                glow::MAP_READ_BIT,
            );
            assert!(
                !p.is_null(),
                "the driver refused to map a buffer for reading"
            );
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len());
            self.gl().unmap_buffer(glow::COPY_READ_BUFFER);
            self.gl().bind_buffer(glow::COPY_READ_BUFFER, None);
        }
    }
}
