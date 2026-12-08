//! Buffers: made, written and read back.

use glow::HasContext;
use majestix_core::desc::{BufferDesc, Memory};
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
