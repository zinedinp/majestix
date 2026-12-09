//! Uploads recorded into a frame or submission: the bytes go into the
//! device's staging ring (a buffer of their own past 16 MiB), which takes
//! a range back once the frame or submission that copied from it is done.
//!
//! [`Recording::write_image`] changes part of an image and keeps the rest
//! (the image goes from the layout it is in, not from `UNDEFINED`): a glyph
//! atlas that grows, a texture updated in place.

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use super::Recording;
use crate::base::handle::{Buffer, Image};
use crate::error::{Error, Result};
use crate::sync::barrier::{Barriers, ImageBarrier, Scope};
use majestix_core::small::Small;

/// Every access of everything recorded or submitted before.
const ANYTHING: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_COMMANDS,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
);

const TRANSFER_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);

impl Recording<'_> {
    /// Writes `bytes` into `regions` of `image` (each region's
    /// `buffer_offset` is into `bytes`), keeping the rest of it: the image
    /// goes from `from`, the layout it is in (whose contents stay; pass
    /// `UNDEFINED` only to drop them), to `TRANSFER_DST_OPTIMAL` for the
    /// copy and on to `to`, visible to everything recorded after.
    ///
    /// # Errors
    ///
    /// Out of memory for the staging range, [`Error::DeviceLost`],
    /// [`Error::Stale`] for a retired image, [`Error::Invalid`] when the
    /// image lacks `TRANSFER_DST` or a region runs past the image or
    /// `bytes`.
    pub fn write_image(
        &mut self,
        image: Image,
        bytes: &[u8],
        regions: &[vk::BufferImageCopy],
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) -> Result<()> {
        let s = self.shared;
        s.try_check(&image)?;
        // Each region against its own bytes: the staging ring holds others'
        // next to them.
        crate::device::check_image_upload(image, bytes, regions)?;
        let staged = s.stage(bytes, crate::device::image_align(image, regions))?;
        let moved: Small<vk::BufferImageCopy, 4> =
            Small::collect(regions.iter().map(|r| vk::BufferImageCopy {
                buffer_offset: staged.offset + r.buffer_offset,
                ..*r
            }));
        self.copy_into_image(staged.buffer, image, &moved, from, to);
        if staged.own {
            // Destroyed once this recording's frame or submission is done.
            s.retire_id(staged.buffer.id);
        }
        Ok(())
    }

    /// Copies `data` to byte `offset` of `dst` through a staging buffer of
    /// its own: an upload of any size inside a frame or submission
    /// ([`update_buffer`](Self::update_buffer) takes 64 KiB at most).
    /// Barriers around it are the host's, as for any copy.
    ///
    /// # Errors
    ///
    /// Out of memory for the staging buffer, [`Error::DeviceLost`],
    /// [`Error::Stale`] for a retired buffer, [`Error::Invalid`] when it
    /// lacks `TRANSFER_DST` or the range runs past it.
    pub fn write_buffer<T: Pod>(&mut self, dst: Buffer, offset: u64, data: &[T]) -> Result<()> {
        let s = self.shared;
        let bytes = as_bytes(data);
        if bytes.is_empty() {
            return Ok(());
        }
        s.try_check(&dst)?;
        if !dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
            return Err(Error::Invalid("write into a buffer without TRANSFER_DST"));
        }
        if !dst.contains(offset, bytes.len() as u64) {
            return Err(Error::Invalid("write past the end of the buffer"));
        }
        let staged = s.stage(bytes, 4)?;
        let region = vk::BufferCopy {
            src_offset: staged.offset,
            dst_offset: offset,
            size: bytes.len() as u64,
        };
        self.copy_buffer(staged.buffer, dst, &[region]);
        if staged.own {
            s.retire_id(staged.buffer.id);
        }
        Ok(())
    }

    /// The layout changes and copy of an image upload from `staging`.
    pub(crate) fn copy_into_image(
        &mut self,
        staging: Buffer,
        image: Image,
        regions: &[vk::BufferImageCopy],
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        // What used the old contents (a draw sampling them) is done first;
        // contents in no layout need nothing to wait for.
        let before = if from == vk::ImageLayout::UNDEFINED {
            Scope::NONE
        } else {
            ANYTHING
        };
        self.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                image,
                before,
                TRANSFER_WRITE,
                from,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )],
            ..Barriers::default()
        });
        self.copy_buffer_to_image(
            staging,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            regions,
        );
        self.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                image,
                TRANSFER_WRITE,
                ANYTHING,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                to,
            )],
            ..Barriers::default()
        });
    }
}
