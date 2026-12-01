//! Recording outside the frames: [`Device::run_now`], and the uploads
//! written once at creation that go through it.

use std::sync::Arc;

use ash::vk::{self, Handle as _};
use numerobis::elem::{Pod, as_bytes};

use super::{Device, IMMEDIATE, Immediate, Pin, Queue, lock};
use crate::BufferDesc;
use crate::base::handle::{Buffer, Image, Kind};
use crate::command::Recording;
use crate::error::Result;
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
    /// it has finished.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost.
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub fn run_now<R>(
        &self,
        queue: &Queue,
        record: impl FnOnce(&mut Recording<'_>) -> R,
    ) -> Result<R> {
        let s = &*self.shared;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        let family = s.queues[queue.index].family;
        let mut immediate = lock(&s.immediate);
        let at = if let Some(at) = immediate.iter().position(|i| i.family == family) {
            at
        } else {
            immediate.push(s.immediate(family)?);
            immediate.len() - 1
        };
        let Immediate { pool, fence, .. } = immediate[at];
        // SAFETY: the pool is ours and locked; its last buffer completed
        // (waited below), or was never submitted.
        unsafe {
            s.raw
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        };
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: as above.
        let cmd = unsafe { s.raw.allocate_command_buffers(&info)?[0] };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a fresh buffer of the locked pool.
        unsafe { s.raw.begin_command_buffer(cmd, &begin)? };
        let pin = Pin::new(s);
        let mut recording = Recording::new(s, cmd, IMMEDIATE, None);
        let out = record(&mut recording);
        let cmd = recording.finish()?.raw;
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: the fence is ours, not in use (waited below every time).
        unsafe { s.raw.reset_fences(&[fence])? };
        {
            let q = lock(&s.queues[queue.index].raw);
            // SAFETY: a recorded buffer of this device, its queue locked.
            unsafe { s.raw.queue_submit(*q, &[submit], fence)? };
        }
        // SAFETY: the fence was just submitted.
        unsafe { s.raw.wait_for_fences(&[fence], true, u64::MAX)? };
        drop(pin);
        Ok(out)
    }

    /// A staging buffer holding `bytes`, retired when `use_it` returns
    /// (after its `run_now`).
    fn staged<R>(&self, bytes: &[u8], use_it: impl FnOnce(Buffer) -> Result<R>) -> Result<R> {
        let s = &*self.shared;
        let size = (bytes.len() as u64).max(4);
        let (raw, at) = s.buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Staging,
            crate::memory::Priority::Low,
            numerobis::vulkan::memory::flags::HOST_VISIBLE
                | numerobis::vulkan::memory::flags::HOST_COHERENT,
            1,
        )?;
        let mapped = at.mapped.expect("staging memory is host-visible");
        // SAFETY: the range is `size >= bytes.len()` bytes of a fresh,
        // coherent mapping that nothing else reaches.
        unsafe {
            mapped
                .as_ptr()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        };
        let id = s
            .registry
            .insert(Kind::Buffer, raw.as_raw(), at.key, at.offset);
        let staging = Buffer {
            raw,
            id,
            size,
            usage: vk::BufferUsageFlags::TRANSFER_SRC,
        };
        let out = use_it(staging);
        self.retire(staging);
        out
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
    /// Out of memory, or the device is lost.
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
        self.shared.check(&image);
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
            self.shared.check(&image);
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
