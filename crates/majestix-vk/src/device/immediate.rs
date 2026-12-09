//! Recording outside the frames and waiting: [`Device::run_now`], and the
//! uploads written once at creation that go through it.

use ash::vk::{self, Handle as _};
use numerobis::elem::{Pod, as_bytes};

use super::{Device, Queue, Shared};
use crate::BufferDesc;
use crate::base::handle::{Buffer, Image, Kind};
use crate::command::Recording;
use crate::error::{Error, Result};
use crate::memory::MemoryUse;
use crate::sync::barrier::{Barriers, ImageBarrier, MemoryBarrier, Scope};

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

    /// A staging buffer holding `bytes`, retired when `use_it` returns
    /// (after its `run_now`).
    fn staged<R>(&self, bytes: &[u8], use_it: impl FnOnce(Buffer) -> Result<R>) -> Result<R> {
        let staging = self.shared.staging_buffer(bytes)?;
        let out = use_it(staging);
        self.retire(staging);
        out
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
        let (buffer, at) = self.create_buffer_at(&BufferDesc {
            usage: desc.usage | vk::BufferUsageFlags::TRANSFER_DST,
            ..*desc
        })?;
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
        let (buffer, at) = self.create_buffer_at(&BufferDesc {
            usage: desc.usage | vk::BufferUsageFlags::TRANSFER_DST,
            ..*desc
        })?;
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
        let copied = self.staged(bytes, |staging| {
            self.run_now(queue, |rec| {
                let region = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes.len() as u64,
                };
                rec.copy_buffer(staging, buffer, &[region]);
                rec.barrier(&Barriers {
                    memory: &[UPLOADED],
                    ..Barriers::default()
                });
            })
        });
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
        self.shared.try_check(&image)?;
        self.staged(bytes, |staging| {
            self.run_now(queue, |rec| {
                let write = Scope::new(
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        Scope::NONE,
                        write,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )],
                    ..Barriers::default()
                });
                rec.copy_buffer_to_image(
                    staging,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regions,
                );
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        write,
                        UPLOADED.dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        layout,
                    )],
                    ..Barriers::default()
                });
            })
        })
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
        self.shared.try_check(&image)?;
        self.staged(bytes, |staging| {
            self.run_now(queue, |rec| {
                rec.copy_into_image(staging, image, regions, from, to);
            })
        })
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
        if uploads.is_empty() {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(uploads.iter().map(|u| u.1.len()).sum());
        let mut regions = Vec::with_capacity(uploads.len());
        for &(image, data, rs) in uploads {
            self.shared.try_check(&image)?;
            // A copy from a buffer starts at a multiple of the texel size.
            bytes.resize(bytes.len().next_multiple_of(16), 0);
            let base = bytes.len() as u64;
            bytes.extend_from_slice(data);
            regions.push(
                rs.iter()
                    .map(|r| vk::BufferImageCopy {
                        buffer_offset: base + r.buffer_offset,
                        ..*r
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let write = Scope::new(
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let barriers = |src, dst, old, new| -> Vec<ImageBarrier> {
            uploads
                .iter()
                .map(|&(image, ..)| ImageBarrier::whole(image, src, dst, old, new))
                .collect()
        };
        self.staged(&bytes, |staging| {
            self.run_now(queue, |rec| {
                rec.barrier(&Barriers {
                    images: &barriers(
                        Scope::NONE,
                        write,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ),
                    ..Barriers::default()
                });
                for (&(image, ..), regions) in uploads.iter().zip(&regions) {
                    rec.copy_buffer_to_image(
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        regions,
                    );
                }
                rec.barrier(&Barriers {
                    images: &barriers(
                        write,
                        UPLOADED.dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        layout,
                    ),
                    ..Barriers::default()
                });
            })
        })
    }
}

impl Shared {
    /// A registered `TRANSFER_SRC` buffer in host memory holding `bytes`,
    /// for a copy to read; the caller retires it once the copy is recorded.
    pub(crate) fn staging_buffer(&self, bytes: &[u8]) -> Result<Buffer> {
        self.alive()?;
        let size = (bytes.len() as u64).max(4);
        let (raw, at) = self.buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Staging,
            crate::memory::Priority::Low,
            numerobis::vulkan::memory::flags::HOST_VISIBLE
                | numerobis::vulkan::memory::flags::HOST_COHERENT,
            1,
        )?;
        let id = self
            .registry
            .insert(Kind::Buffer, raw.as_raw(), at.key, at.offset);
        let staging = Buffer {
            raw,
            id,
            size,
            usage: vk::BufferUsageFlags::TRANSFER_SRC,
        };
        let Some(mapped) = at.mapped else {
            // Asked host-visible: always mapped. Not worth a panic.
            self.retire_id(id);
            return Err(Error::NoMemoryType);
        };
        // SAFETY: the range is `size >= bytes.len()` bytes of a fresh,
        // coherent mapping that nothing else reaches.
        unsafe {
            mapped
                .as_ptr()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        };
        Ok(staging)
    }
}
