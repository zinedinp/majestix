//! `try_*` forms of the commands whose arguments come from outside the
//! renderer's own code (sizes computed from data, handles that may have
//! gone stale across a rebuild): the same checks as the panicking forms,
//! as [`Error::Stale`] and [`Error::Invalid`], nothing recorded on an
//! error. The panicking forms stay for what is a bug in the caller.
//!
//! Each checks first and then records through its panicking form, whose
//! checks then hold, so both forms keep one meaning.

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use super::{Commands, Recording};
use crate::base::handle::{Buffer, DescriptorSet, Image, Pipeline, PipelineLayout};
use crate::error::{Error, Result};

/// `Err(Error::Invalid(what))` unless `ok`.
fn ensure(ok: bool, what: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Invalid(what))
    }
}

impl Commands<'_> {
    fn try_outside(&self) -> Result<()> {
        ensure(
            !self.in_pass(),
            "command outside a pass recorded inside one",
        )
    }

    /// [`bind_descriptor_sets`](Self::bind_descriptor_sets), refusing
    /// instead of panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] when `layout` or a set is stale (a set goes stale
    /// with every handle it names); [`Error::Invalid`] when the offsets
    /// don't match the sets' dynamic buffers, or one is unaligned or moves
    /// its range past its buffer.
    pub fn try_bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: PipelineLayout,
        first: u32,
        sets: &[DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> Result<()> {
        let s = self.shared;
        s.try_check(&layout)?;
        let mut offsets = dynamic_offsets.iter();
        for set in sets {
            s.try_check(set)?;
            for &limit in &set.dynamic[..set.dynamic_count()] {
                let offset = offsets.next().ok_or(Error::Invalid(
                    "fewer dynamic offsets than the sets' dynamic buffers",
                ))?;
                ensure(
                    u64::from(*offset) <= limit && offset.is_multiple_of(set.dynamic_align),
                    "dynamic offset past its buffer or unaligned",
                )?;
            }
        }
        ensure(
            offsets.next().is_none(),
            "more dynamic offsets than the sets' dynamic buffers",
        )?;
        self.bind_descriptor_sets(bind_point, layout, first, sets, dynamic_offsets);
        Ok(())
    }

    /// [`push_constants`](Self::push_constants), refusing instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale layout, [`Error::Invalid`] when the
    /// range is unaligned or runs past the layout's push constants.
    pub fn try_push_constants<T: Pod>(
        &mut self,
        layout: PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[T],
    ) -> Result<()> {
        self.shared.try_check(&layout)?;
        let bytes = as_bytes(data);
        let end = u32::try_from(bytes.len())
            .ok()
            .and_then(|n| offset.checked_add(n));
        ensure(
            offset.is_multiple_of(4)
                && bytes.len().is_multiple_of(4)
                && end.is_some_and(|e| e <= layout.push),
            "push constants past the layout's range, or unaligned",
        )?;
        self.push_constants(layout, stages, offset, data);
        Ok(())
    }
}

impl Recording<'_> {
    /// [`bind_compute_pipeline`](Self::bind_compute_pipeline), refusing
    /// instead of panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale pipeline, [`Error::Invalid`] for a
    /// graphics one.
    pub fn try_bind_compute_pipeline(&mut self, pipeline: Pipeline) -> Result<()> {
        self.try_outside()?;
        self.shared.try_check(&pipeline)?;
        ensure(
            pipeline.bind_point == vk::PipelineBindPoint::COMPUTE,
            "not a compute pipeline",
        )?;
        self.bind_compute_pipeline(pipeline);
        Ok(())
    }

    /// [`copy_buffer`](Self::copy_buffer), refusing instead of panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale buffer, [`Error::Invalid`] when one
    /// lacks the transfer usage or a region is empty or runs past it.
    pub fn try_copy_buffer(
        &mut self,
        src: Buffer,
        dst: Buffer,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        self.try_outside()?;
        let s = self.shared;
        s.try_check(&src)?;
        s.try_check(&dst)?;
        ensure(
            src.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC)
                && dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "copy between buffers without TRANSFER_SRC / TRANSFER_DST",
        )?;
        ensure(
            regions.iter().all(|r| {
                r.size > 0
                    && src.contains(r.src_offset, r.size)
                    && dst.contains(r.dst_offset, r.size)
            }),
            "copy region empty or past a buffer",
        )?;
        self.copy_buffer(src, dst, regions);
        Ok(())
    }

    /// [`fill_buffer`](Self::fill_buffer), refusing instead of panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale buffer, [`Error::Invalid`] when it
    /// lacks `TRANSFER_DST`, or the range runs past it or isn't 4-byte
    /// aligned.
    pub fn try_fill_buffer(
        &mut self,
        dst: Buffer,
        offset: u64,
        size: u64,
        data: u32,
    ) -> Result<()> {
        self.try_outside()?;
        self.shared.try_check(&dst)?;
        ensure(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "fill of a buffer without TRANSFER_DST",
        )?;
        ensure(
            dst.contains(offset, size)
                && offset.is_multiple_of(4)
                && (size == vk::WHOLE_SIZE || size.is_multiple_of(4)),
            "fill past the buffer or unaligned",
        )?;
        self.fill_buffer(dst, offset, size, data);
        Ok(())
    }

    /// [`update_buffer`](Self::update_buffer), refusing instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale buffer, [`Error::Invalid`] when it
    /// lacks `TRANSFER_DST`, or the range runs past it, is empty, longer
    /// than 65536 bytes or unaligned.
    pub fn try_update_buffer<T: Pod>(
        &mut self,
        dst: Buffer,
        offset: u64,
        data: &[T],
    ) -> Result<()> {
        self.try_outside()?;
        self.shared.try_check(&dst)?;
        let len = as_bytes(data).len() as u64;
        ensure(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "update of a buffer without TRANSFER_DST",
        )?;
        ensure(
            len > 0
                && len <= 65536
                && len.is_multiple_of(4)
                && offset.is_multiple_of(4)
                && dst.contains(offset, len),
            "update past the buffer, empty, too long or unaligned",
        )?;
        self.update_buffer(dst, offset, data);
        Ok(())
    }

    /// [`copy_buffer_to_image`](Self::copy_buffer_to_image), refusing
    /// instead of panicking.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a stale handle, [`Error::Invalid`] when one
    /// lacks the transfer usage, or a region runs past the buffer or image
    /// or its format's block size is unknown.
    pub fn try_copy_buffer_to_image(
        &mut self,
        src: Buffer,
        dst: Image,
        layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        self.try_outside()?;
        let s = self.shared;
        s.try_check(&src)?;
        s.try_check(&dst)?;
        ensure(
            src.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC)
                && dst.usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
            "copy from a buffer without TRANSFER_SRC or to an image without TRANSFER_DST",
        )?;
        ensure(
            super::check::image_copy_fits(src, dst, regions),
            "copy region past the buffer or image",
        )?;
        self.copy_buffer_to_image(src, dst, layout, regions);
        Ok(())
    }

    /// [`copy_image_to_buffer`](Self::copy_image_to_buffer), refusing
    /// instead of panicking.
    ///
    /// # Errors
    ///
    /// As [`try_copy_buffer_to_image`](Self::try_copy_buffer_to_image).
    pub fn try_copy_image_to_buffer(
        &mut self,
        src: Image,
        layout: vk::ImageLayout,
        dst: Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<()> {
        self.try_outside()?;
        let s = self.shared;
        s.try_check(&src)?;
        s.try_check(&dst)?;
        ensure(
            src.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
                && dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "copy from an image without TRANSFER_SRC or to a buffer without TRANSFER_DST",
        )?;
        ensure(
            super::check::image_copy_fits(dst, src, regions),
            "copy region past the buffer or image",
        )?;
        self.copy_image_to_buffer(src, layout, dst, regions);
        Ok(())
    }
}
