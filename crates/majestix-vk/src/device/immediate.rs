//! Recording outside the frames and waiting: [`Device::run_now`], and the
//! uploads written once at creation that go through it.

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use super::{Device, Queue};
use crate::BufferDesc;
use crate::base::handle::{Buffer, Image};
use crate::command::Recording;
use crate::error::{Error, Result};
use crate::memory::MemoryUse;
use crate::sync::barrier::{Barriers, MemoryBarrier, Scope};

/// After an upload: its writes before everything later on the queue.
const UPLOADED: MemoryBarrier = MemoryBarrier {
    src: Scope::new(
        vk::PipelineStageFlags2::ALL_TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
    ),
    dst: Scope::new(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::from_raw(
            vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
        ),
    ),
};

impl Device {
    /// `desc` for a buffer written once at creation: where the CPU maps all
    /// of VRAM (resizable BAR), in VRAM it maps, so the bytes go straight
    /// in without a staging copy or a wait. Elsewhere as asked (unified
    /// memory maps device buffers anyway).
    fn written_at_creation(&self, desc: &BufferDesc) -> BufferDesc {
        let direct = self.shared.allocator.path == numerobis::pci::bar::UploadPath::DirectVram;
        BufferDesc {
            usage: desc.usage | vk::BufferUsageFlags::TRANSFER_DST,
            memory: if direct && desc.memory == MemoryUse::Device {
                MemoryUse::DeviceMapped
            } else {
                desc.memory
            },
            ..*desc
        }
    }

    /// Records with `record`, submits to `queue` and waits: for uploads at
    /// load time, outside the frames. Handles retired meanwhile stay until
    /// it has finished. [`submit`](Self::submit) without the wait; this
    /// takes no lock while recording or waiting either, so threads may
    /// call it at once. The wait is bounded by
    /// [`set_wait_timeout`](Self::set_wait_timeout).
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost;
    /// [`Error::Timeout`] past the wait timeout (the
    /// work may still finish).
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub fn run_now<R>(
        &self,
        queue: &Queue,
        record: impl FnOnce(&mut Recording<'_>) -> R,
    ) -> Result<R> {
        let (submission, out) =
            self.submit_with(queue, &super::SubmitSync::default(), |rec| Ok(record(rec)))?;
        submission.wait(self.shared.wait_bound())?;
        Ok(out)
    }

    /// A buffer as [`create_buffer`](Self::create_buffer) makes it, with
    /// every byte 0: a new buffer's contents are undefined otherwise (wgpu
    /// zeroes them, Vulkan doesn't). Mapped coherent memory is cleared by
    /// the CPU; any other through `vkCmdFillBuffer` on `queue`, visible to
    /// everything submitted after. `desc.usage` gets `TRANSFER_DST`.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    pub fn create_buffer_zeroed(&self, queue: &Queue, desc: &BufferDesc) -> Result<Buffer> {
        let (buffer, at) = self.create_buffer_at(&self.written_at_creation(desc))?;
        if let Some(base) = at.mapped.filter(|_| at.coherent) {
            let len = usize::try_from(desc.size)
                .map_err(|_| Error::Invalid("buffer larger than the address space"))?;
            // SAFETY: a fresh range of `desc.size` bytes that nothing else
            // reaches.
            unsafe { base.as_ptr().write_bytes(0, len) };
            return Ok(buffer);
        }
        let filled = self.run_now(queue, |rec| {
            rec.fill_buffer(buffer, 0, vk::WHOLE_SIZE, 0);
            rec.barrier(&Barriers {
                memory: &[UPLOADED],
                ..Barriers::default()
            });
        });
        if let Err(e) = filled {
            self.retire(buffer);
            return Err(e);
        }
        Ok(buffer)
    }

    /// A buffer filled with `data` through a staging copy on `queue`, for
    /// what is written once (index patterns, a sky mesh). `desc.usage`
    /// gets `TRANSFER_DST`; the copy is visible to everything submitted
    /// after it.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    ///
    /// # Panics
    ///
    /// When `data` is larger than `desc.size`.
    pub fn create_buffer_init<T: Pod>(
        &self,
        queue: &Queue,
        desc: &BufferDesc,
        data: &[T],
    ) -> Result<Buffer> {
        let bytes = as_bytes(data);
        assert!(
            bytes.len() as u64 <= desc.size,
            "{} bytes into a buffer of {}",
            bytes.len(),
            desc.size
        );
        let (buffer, at) = self.create_buffer_at(&self.written_at_creation(desc))?;
        if bytes.is_empty() {
            return Ok(buffer);
        }
        // Mapped and coherent (unified memory, resizable BAR): written in
        // place, visible to what is submitted after.
        if let Some(base) = at.mapped.filter(|_| at.coherent) {
            // SAFETY: a fresh range of `desc.size >= bytes.len()` bytes that
            // nothing else reaches.
            unsafe {
                base.as_ptr()
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            return Ok(buffer);
        }
        let mut uploads = self.uploads();
        let copied = match uploads.buffer(buffer, 0, bytes) {
            Ok(_) => self.finish(queue, uploads),
            Err(e) => Err(e),
        };
        if let Err(e) = copied {
            self.retire(buffer);
            return Err(e);
        }
        Ok(buffer)
    }

    /// Writes `bytes` into `image` on `queue`: each region's
    /// `buffer_offset` is into `bytes`. The image goes from `UNDEFINED`
    /// (its old contents dropped) to `TRANSFER_DST_OPTIMAL`, then to
    /// `layout`, visible to everything submitted after it.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost; [`Error::Stale`] when `image` was
    /// retired; [`Error::Timeout`] past
    /// [`set_wait_timeout`](Self::set_wait_timeout).
    ///
    /// # Panics
    ///
    /// As [`Recording::copy_buffer_to_image`], and when `image` lacks
    /// `TRANSFER_DST`.
    pub fn upload_image(
        &self,
        queue: &Queue,
        image: Image,
        bytes: &[u8],
        regions: &[vk::BufferImageCopy],
        layout: vk::ImageLayout,
    ) -> Result<()> {
        let mut uploads = self.uploads();
        uploads.image(image, bytes, regions, layout)?;
        self.finish(queue, uploads)
    }

    /// Writes `bytes` into `regions` of `image` on `queue`, keeping the
    /// rest: the image goes from `from` (the layout it is in, whose
    /// contents stay) to `TRANSFER_DST_OPTIMAL` and on to `to`. For a
    /// texture changed in part (a glyph atlas); inside a frame or
    /// submission the same is [`Recording::write_image`].
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    ///
    /// # Panics
    ///
    /// As [`upload_image`](Self::upload_image).
    pub fn update_image(
        &self,
        queue: &Queue,
        image: Image,
        bytes: &[u8],
        regions: &[vk::BufferImageCopy],
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) -> Result<()> {
        let mut uploads = self.uploads();
        uploads.update_image(image, bytes, regions, from, to)?;
        self.finish(queue, uploads)
    }

    /// [`upload_image`](Self::upload_image) for many images in one
    /// submission and one staging buffer: a burst of new textures. Each
    /// upload's regions take their `buffer_offset` into its own bytes.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    ///
    /// # Panics
    ///
    /// As [`upload_image`](Self::upload_image).
    pub fn upload_images(
        &self,
        queue: &Queue,
        uploads: &[(Image, &[u8], &[vk::BufferImageCopy])],
        layout: vk::ImageLayout,
    ) -> Result<()> {
        let mut batch = self.uploads();
        for &(image, data, regions) in uploads {
            batch.image(image, data, regions, layout)?;
        }
        if batch.is_empty() {
            return Ok(());
        }
        self.finish(queue, batch)
    }

    /// Submits `uploads` and waits, bounded by the wait timeout.
    fn finish(&self, queue: &Queue, uploads: super::Uploads<'_>) -> Result<()> {
        uploads.submit(queue)?.wait(self.shared.wait_bound())
    }
}
