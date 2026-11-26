//! Command buffers as typestate: a [`Recording`] outside a pass takes
//! copies, barriers and dispatches; [`Recording::begin_pass`] turns it into
//! an [`InPass`], which takes draws, until it is dropped. Every handle a
//! command names is checked live on the device, and every range against
//! the buffer or image it lies in.

use std::cell::Cell;

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use crate::barrier::{self, Barriers};
use crate::device::{Rendering, Shared, Sync2};
use crate::frame::Slot;
use crate::handle::{Buffer, Image, Pipeline, PipelineLayout};
use crate::pass::Target;

/// Which call ends the open pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassEnd {
    RenderPass,
    Rendering,
}

/// A command buffer being recorded, outside a pass.
pub struct Recording<'a> {
    shared: &'a Shared,
    raw: vk::CommandBuffer,
    epoch: u64,
    /// The frame's "a recording is open" flag and slot; `None` for
    /// [`Device::run_now`](crate::Device::run_now).
    frame: Option<(&'a Cell<bool>, Slot)>,
    pass: Option<PassEnd>,
}

/// A finished command buffer of a frame, for
/// [`Frame::submit`](crate::Frame::submit).
#[derive(Debug)]
pub struct Recorded {
    pub(crate) raw: vk::CommandBuffer,
    pub(crate) epoch: u64,
    pub(crate) device: u32,
}

/// A recording inside a pass (render pass or dynamic rendering, whichever
/// the plan granted). Dropping it ends the pass.
pub struct InPass<'r, 'a> {
    rec: &'r mut Recording<'a>,
}

/// Commands both inside and outside a pass.
macro_rules! common {
    () => {
        /// `vkCmdPushConstants` of `data` at `offset` bytes.
        ///
        /// # Panics
        ///
        /// When `layout` is stale, or the range is not 4-byte aligned or
        /// runs past the layout's push constants.
        pub fn push_constants<T: Pod>(
            &mut self,
            layout: PipelineLayout,
            stages: vk::ShaderStageFlags,
            offset: u32,
            data: &[T],
        ) {
            let rec = self.rec();
            rec.shared.check(&layout);
            let bytes = as_bytes(data);
            let end = u32::try_from(bytes.len())
                .ok()
                .and_then(|n| offset.checked_add(n));
            assert!(
                offset % 4 == 0 && bytes.len() % 4 == 0 && end.is_some_and(|e| e <= layout.push),
                "push constants {offset}+{} past the layout's {} bytes, or unaligned",
                bytes.len(),
                layout.push
            );
            // SAFETY: a live layout, a range inside its push constants.
            unsafe {
                rec.shared
                    .raw
                    .cmd_push_constants(rec.raw, layout.raw, stages, offset, bytes)
            };
        }

        /// `vkCmdSetViewport`.
        pub fn set_viewport(&mut self, first: u32, viewports: &[vk::Viewport]) {
            let rec = self.rec();
            // SAFETY: plain data.
            unsafe { rec.shared.raw.cmd_set_viewport(rec.raw, first, viewports) };
        }

        /// `vkCmdSetScissor`.
        pub fn set_scissor(&mut self, first: u32, scissors: &[vk::Rect2D]) {
            let rec = self.rec();
            // SAFETY: plain data.
            unsafe { rec.shared.raw.cmd_set_scissor(rec.raw, first, scissors) };
        }

        /// `vkCmdBindDescriptorSets` with raw sets: descriptor sets aren't
        /// wrapped yet.
        ///
        /// # Safety
        ///
        /// The sets are live, of `layout`'s set layouts, and every
        /// descriptor in them names a live handle until this frame has
        /// finished (retire a handle only after the last frame that binds a
        /// set naming it).
        ///
        /// # Panics
        ///
        /// When `layout` is stale.
        pub unsafe fn bind_descriptor_sets(
            &mut self,
            bind_point: vk::PipelineBindPoint,
            layout: PipelineLayout,
            first: u32,
            sets: &[vk::DescriptorSet],
            dynamic_offsets: &[u32],
        ) {
            let rec = self.rec();
            rec.shared.check(&layout);
            // SAFETY: the caller's promise for the sets; a live layout.
            unsafe {
                rec.shared.raw.cmd_bind_descriptor_sets(
                    rec.raw,
                    bind_point,
                    layout.raw,
                    first,
                    sets,
                    dynamic_offsets,
                );
            }
        }

        /// The raw command buffer, for commands the layer doesn't wrap
        /// (every ash call on it is `unsafe`).
        #[must_use]
        pub fn raw(&self) -> vk::CommandBuffer {
            self.rec_ref().raw
        }

        /// The frame slot it is recorded for; `None` in
        /// [`Device::run_now`](crate::Device::run_now).
        #[must_use]
        pub fn slot(&self) -> Option<Slot> {
            self.rec_ref().frame.map(|(_, slot)| slot)
        }
    };
}

impl<'a> Recording<'a> {
    pub(crate) fn new(
        shared: &'a Shared,
        raw: vk::CommandBuffer,
        epoch: u64,
        frame: Option<(&'a Cell<bool>, Slot)>,
    ) -> Self {
        Self {
            shared,
            raw,
            epoch,
            frame,
            pass: None,
        }
    }

    fn rec(&mut self) -> &mut Self {
        self
    }

    fn rec_ref(&self) -> &Self {
        self
    }

    common!();

    /// Ends the command buffer.
    ///
    /// # Errors
    ///
    /// Out of memory while recording (Vulkan reports it here).
    pub fn finish(mut self) -> crate::Result<Recorded> {
        self.end_pass();
        // SAFETY: our buffer, recording, outside a pass.
        unsafe { self.shared.raw.end_command_buffer(self.raw)? };
        Ok(Recorded {
            raw: self.raw,
            epoch: self.epoch,
            device: self.shared.id,
        })
    }

    /// Commands outside a pass don't go inside one, even when an
    /// [`InPass`] was leaked instead of dropped.
    fn outside(&self) {
        assert!(
            self.pass.is_none(),
            "command outside a pass recorded inside one"
        );
    }

    fn end_pass(&mut self) {
        let s = self.shared;
        // SAFETY: the pass this buffer opened, through the route it was
        // opened with.
        unsafe {
            match self.pass.take() {
                None => {}
                Some(PassEnd::RenderPass) => s.raw.cmd_end_render_pass(self.raw),
                Some(PassEnd::Rendering) => match &s.rendering {
                    Some(Rendering::Core) => s.raw.cmd_end_rendering(self.raw),
                    Some(Rendering::Khr(fns)) => fns.cmd_end_rendering(self.raw),
                    None => unreachable!("rendering began without the route"),
                },
            }
        }
    }

    /// One pipeline barrier with every barrier of `barriers`: through
    /// `vkCmdPipelineBarrier2` when granted, else lowered (see
    /// [`barrier`](crate::barrier)).
    ///
    /// # Panics
    ///
    /// When a handle is stale or a range runs past its buffer or image.
    pub fn barrier(&mut self, barriers: &Barriers<'_>) {
        self.outside();
        let s = self.shared;
        for b in barriers.buffers {
            s.check(&b.buffer);
            assert!(
                b.buffer.contains(b.offset, b.size),
                "buffer barrier past the buffer"
            );
        }
        let ranges: Vec<vk::ImageSubresourceRange> = barriers
            .images
            .iter()
            .map(|b| {
                s.check(&b.image);
                let range = b.range.unwrap_or_else(|| b.image.whole());
                b.image
                    .resolve(range)
                    .unwrap_or_else(|| panic!("image barrier range {range:?} runs past the image"))
            })
            .collect();
        if barriers.memory.is_empty() && barriers.buffers.is_empty() && barriers.images.is_empty() {
            return;
        }
        match &s.sync2 {
            Some(route) => self.barrier2(route, barriers, &ranges),
            None => self.barrier1(barriers, &ranges),
        }
    }

    /// The barriers as they are, through `vkCmdPipelineBarrier2`.
    fn barrier2(
        &self,
        route: &Sync2,
        barriers: &Barriers<'_>,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        let s = self.shared;
        let ignored = vk::QUEUE_FAMILY_IGNORED;
        let memory: Vec<_> = barriers
            .memory
            .iter()
            .map(|b| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(b.src.stages)
                    .src_access_mask(b.src.access)
                    .dst_stage_mask(b.dst.stages)
                    .dst_access_mask(b.dst.access)
            })
            .collect();
        let buffers: Vec<_> = barriers
            .buffers
            .iter()
            .map(|b| {
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(b.src.stages)
                    .src_access_mask(b.src.access)
                    .dst_stage_mask(b.dst.stages)
                    .dst_access_mask(b.dst.access)
                    .src_queue_family_index(ignored)
                    .dst_queue_family_index(ignored)
                    .buffer(b.buffer.raw)
                    .offset(b.offset)
                    .size(b.size)
            })
            .collect();
        let images: Vec<_> = barriers
            .images
            .iter()
            .zip(ranges)
            .map(|(b, &range)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(b.src.stages)
                    .src_access_mask(b.src.access)
                    .dst_stage_mask(b.dst.stages)
                    .dst_access_mask(b.dst.access)
                    .old_layout(b.old)
                    .new_layout(b.new)
                    .src_queue_family_index(ignored)
                    .dst_queue_family_index(ignored)
                    .image(b.image.raw)
                    .subresource_range(range)
            })
            .collect();
        let dependency = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .buffer_memory_barriers(&buffers)
            .image_memory_barriers(&images);
        // SAFETY: live handles, ranges inside them, outside a pass.
        unsafe {
            match route {
                Sync2::Core => s.raw.cmd_pipeline_barrier2(self.raw, &dependency),
                Sync2::Khr(fns) => fns.cmd_pipeline_barrier2(self.raw, &dependency),
            }
        }
    }

    /// The barriers lowered to `vkCmdPipelineBarrier`.
    fn barrier1(&self, barriers: &Barriers<'_>, ranges: &[vk::ImageSubresourceRange]) {
        let s = self.shared;
        let ignored = vk::QUEUE_FAMILY_IGNORED;
        // One call has one pair of stage masks: the union of all.
        let all = |f: fn(&barrier::Scope) -> vk::PipelineStageFlags2, src: bool| {
            let mut stages = vk::PipelineStageFlags2::NONE;
            for b in barriers.memory {
                stages |= f(if src { &b.src } else { &b.dst });
            }
            for b in barriers.buffers {
                stages |= f(if src { &b.src } else { &b.dst });
            }
            for b in barriers.images {
                stages |= f(if src { &b.src } else { &b.dst });
            }
            barrier::legacy_stages(stages, src)
        };
        let src_stages = all(|s| s.stages, true);
        let dst_stages = all(|s| s.stages, false);
        let memory: Vec<_> = barriers
            .memory
            .iter()
            .map(|b| {
                vk::MemoryBarrier::default()
                    .src_access_mask(barrier::legacy_access(b.src.access))
                    .dst_access_mask(barrier::legacy_access(b.dst.access))
            })
            .collect();
        let buffers: Vec<_> = barriers
            .buffers
            .iter()
            .map(|b| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(barrier::legacy_access(b.src.access))
                    .dst_access_mask(barrier::legacy_access(b.dst.access))
                    .src_queue_family_index(ignored)
                    .dst_queue_family_index(ignored)
                    .buffer(b.buffer.raw)
                    .offset(b.offset)
                    .size(b.size)
            })
            .collect();
        let images: Vec<_> = barriers
            .images
            .iter()
            .zip(ranges)
            .map(|(b, &range)| {
                let aspect = b.image.aspect();
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(barrier::legacy_access(b.src.access))
                    .dst_access_mask(barrier::legacy_access(b.dst.access))
                    .old_layout(barrier::legacy_layout(b.old, aspect))
                    .new_layout(barrier::legacy_layout(b.new, aspect))
                    .src_queue_family_index(ignored)
                    .dst_queue_family_index(ignored)
                    .image(b.image.raw)
                    .subresource_range(range)
            })
            .collect();
        // SAFETY: live handles, ranges inside them, outside a pass.
        unsafe {
            s.raw.cmd_pipeline_barrier(
                self.raw,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &memory,
                &buffers,
                &images,
            );
        }
    }

    /// `vkCmdCopyBuffer`.
    ///
    /// # Panics
    ///
    /// When a buffer is stale or lacks the transfer usage, or a region runs
    /// past it.
    pub fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[vk::BufferCopy]) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        assert!(
            src.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC),
            "copy from a buffer without TRANSFER_SRC"
        );
        assert!(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "copy to a buffer without TRANSFER_DST"
        );
        for r in regions {
            assert!(
                r.size > 0
                    && src.contains(r.src_offset, r.size)
                    && dst.contains(r.dst_offset, r.size),
                "copy region {r:?} runs past a buffer"
            );
        }
        // SAFETY: live buffers, regions inside them.
        unsafe { s.raw.cmd_copy_buffer(self.raw, src.raw, dst.raw, regions) };
    }

    /// `vkCmdCopyBufferToImage`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// When a handle is stale or lacks the transfer usage, a region runs
    /// past the buffer or image, or the format's block size is unknown.
    pub fn copy_buffer_to_image(
        &mut self,
        src: Buffer,
        dst: Image,
        layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        assert!(
            src.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC),
            "copy from a buffer without TRANSFER_SRC"
        );
        assert!(
            dst.usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
            "copy to an image without TRANSFER_DST"
        );
        check_image_copy(src, dst, regions);
        let layout = s.layout(layout, dst.aspect());
        // SAFETY: live handles, regions inside them.
        unsafe {
            s.raw
                .cmd_copy_buffer_to_image(self.raw, src.raw, dst.raw, layout, regions);
        };
    }

    /// `vkCmdCopyImageToBuffer`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// As [`copy_buffer_to_image`](Self::copy_buffer_to_image).
    pub fn copy_image_to_buffer(
        &mut self,
        src: Image,
        layout: vk::ImageLayout,
        dst: Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        assert!(
            src.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC),
            "copy from an image without TRANSFER_SRC"
        );
        assert!(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "copy to a buffer without TRANSFER_DST"
        );
        check_image_copy(dst, src, regions);
        let layout = s.layout(layout, src.aspect());
        // SAFETY: live handles, regions inside them.
        unsafe {
            s.raw
                .cmd_copy_image_to_buffer(self.raw, src.raw, layout, dst.raw, regions);
        };
    }

    /// `vkCmdFillBuffer`: `size` bytes (or `WHOLE_SIZE`) of `data` from
    /// `offset`.
    ///
    /// # Panics
    ///
    /// When `dst` is stale or lacks `TRANSFER_DST`, the range runs past it,
    /// or isn't 4-byte aligned.
    pub fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, data: u32) {
        self.outside();
        let s = self.shared;
        s.check(&dst);
        assert!(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "fill of a buffer without TRANSFER_DST"
        );
        assert!(
            dst.contains(offset, size)
                && offset.is_multiple_of(4)
                && (size == vk::WHOLE_SIZE || size.is_multiple_of(4)),
            "fill {offset}+{size} past the buffer or unaligned"
        );
        // SAFETY: a live buffer, a range inside it.
        unsafe { s.raw.cmd_fill_buffer(self.raw, dst.raw, offset, size, data) };
    }

    /// `vkCmdUpdateBuffer`: up to 65536 bytes recorded into the command
    /// buffer itself.
    ///
    /// # Panics
    ///
    /// When `dst` is stale or lacks `TRANSFER_DST`, the range runs past it,
    /// is longer than 65536 bytes, or isn't 4-byte aligned.
    pub fn update_buffer<T: Pod>(&mut self, dst: Buffer, offset: u64, data: &[T]) {
        self.outside();
        let s = self.shared;
        s.check(&dst);
        let bytes = as_bytes(data);
        let len = bytes.len() as u64;
        assert!(
            dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST),
            "update of a buffer without TRANSFER_DST"
        );
        assert!(
            len > 0
                && len <= 65536
                && len.is_multiple_of(4)
                && offset.is_multiple_of(4)
                && dst.contains(offset, len),
            "update {offset}+{len} past the buffer, too long or unaligned"
        );
        // SAFETY: a live buffer, a range inside it.
        unsafe { s.raw.cmd_update_buffer(self.raw, dst.raw, offset, bytes) };
    }

    /// `vkCmdClearColorImage`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// When `image` is stale or lacks `TRANSFER_DST`, or a range runs past
    /// it.
    pub fn clear_color_image(
        &mut self,
        image: Image,
        layout: vk::ImageLayout,
        color: vk::ClearColorValue,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&image);
        assert!(
            image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
            "clear of an image without TRANSFER_DST"
        );
        for &r in ranges {
            assert!(
                image.resolve(r).is_some(),
                "clear range {r:?} runs past the image"
            );
        }
        let layout = s.layout(layout, image.aspect());
        // SAFETY: a live image, ranges inside it.
        unsafe {
            s.raw
                .cmd_clear_color_image(self.raw, image.raw, layout, &color, ranges);
        };
    }

    /// `vkCmdBindPipeline` for a compute pipeline.
    ///
    /// # Panics
    ///
    /// When `pipeline` is stale or not a compute pipeline.
    pub fn bind_compute_pipeline(&mut self, pipeline: Pipeline) {
        self.outside();
        self.shared.check(&pipeline);
        assert_eq!(
            pipeline.bind_point,
            vk::PipelineBindPoint::COMPUTE,
            "not a compute pipeline"
        );
        // SAFETY: a live pipeline.
        unsafe {
            self.shared
                .raw
                .cmd_bind_pipeline(self.raw, pipeline.bind_point, pipeline.raw);
        };
    }

    /// `vkCmdDispatch`.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.outside();
        // SAFETY: plain data.
        unsafe { self.shared.raw.cmd_dispatch(self.raw, x, y, z) };
    }

    /// `vkCmdDispatchIndirect` from `buffer` at `offset`.
    ///
    /// # Panics
    ///
    /// When `buffer` is stale or lacks `INDIRECT_BUFFER`, or the 12 bytes
    /// run past it or are unaligned.
    pub fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.outside();
        check_indirect(self.shared, buffer, offset, 1, 12, 12);
        // SAFETY: a live buffer, the command inside it.
        unsafe {
            self.shared
                .raw
                .cmd_dispatch_indirect(self.raw, buffer.raw, offset);
        };
    }

    /// Begins drawing into `target`, clearing the attachments that load
    /// with `CLEAR` to `clears` (one per attachment, colours then depth).
    /// Attachments are in `ATTACHMENT_OPTIMAL` (lowered without
    /// `synchronization2`), and stay there: the pass makes no layout
    /// transitions on either route, barriers do.
    ///
    /// # Panics
    ///
    /// When the target (a view, its image, its framebuffer) is stale, a
    /// clear value is missing, or a pass is open.
    pub fn begin_pass<'r>(
        &'r mut self,
        target: &Target,
        clears: &[vk::ClearValue],
    ) -> InPass<'r, 'a> {
        self.outside();
        let end = target.begin(self.shared, self.raw, clears);
        self.pass = Some(if end {
            PassEnd::Rendering
        } else {
            PassEnd::RenderPass
        });
        InPass { rec: self }
    }
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        if let Some((open, _)) = self.frame {
            open.set(false);
        }
    }
}

impl<'a> InPass<'_, 'a> {
    fn rec(&mut self) -> &mut Recording<'a> {
        self.rec
    }

    fn rec_ref(&self) -> &Recording<'a> {
        self.rec
    }

    common!();

    /// `vkCmdBindPipeline` for a graphics pipeline.
    ///
    /// # Panics
    ///
    /// When `pipeline` is stale or not a graphics pipeline.
    pub fn bind_pipeline(&mut self, pipeline: Pipeline) {
        let rec = &mut *self.rec;
        rec.shared.check(&pipeline);
        assert_eq!(
            pipeline.bind_point,
            vk::PipelineBindPoint::GRAPHICS,
            "not a graphics pipeline"
        );
        // SAFETY: a live pipeline.
        unsafe {
            rec.shared
                .raw
                .cmd_bind_pipeline(rec.raw, pipeline.bind_point, pipeline.raw);
        };
    }

    /// `vkCmdBindVertexBuffers` of `(buffer, offset)` pairs from binding
    /// `first`.
    ///
    /// # Panics
    ///
    /// When a buffer is stale or lacks `VERTEX_BUFFER`, or an offset is
    /// past its end.
    pub fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        let rec = &mut *self.rec;
        let mut raws = Vec::with_capacity(buffers.len());
        let mut offsets = Vec::with_capacity(buffers.len());
        for &(b, offset) in buffers {
            rec.shared.check(&b);
            assert!(
                b.usage.contains(vk::BufferUsageFlags::VERTEX_BUFFER),
                "vertex buffer without VERTEX_BUFFER"
            );
            assert!(
                offset < b.size,
                "vertex buffer offset {offset} past its {} bytes",
                b.size
            );
            raws.push(b.raw);
            offsets.push(offset);
        }
        // SAFETY: live buffers, offsets inside them.
        unsafe {
            rec.shared
                .raw
                .cmd_bind_vertex_buffers(rec.raw, first, &raws, &offsets);
        };
    }

    /// `vkCmdBindIndexBuffer`.
    ///
    /// # Panics
    ///
    /// When `buffer` is stale or lacks `INDEX_BUFFER`, or `offset` is past
    /// its end or not aligned to the index size.
    pub fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: vk::IndexType) {
        let rec = &mut *self.rec;
        rec.shared.check(&buffer);
        let size = if ty == vk::IndexType::UINT32 {
            4
        } else if ty == vk::IndexType::UINT8_EXT {
            1
        } else {
            2
        };
        assert!(
            buffer.usage.contains(vk::BufferUsageFlags::INDEX_BUFFER),
            "index buffer without INDEX_BUFFER"
        );
        assert!(
            offset < buffer.size && offset.is_multiple_of(size),
            "index buffer offset {offset} past the end or unaligned"
        );
        // SAFETY: a live buffer, an offset inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_bind_index_buffer(rec.raw, buffer.raw, offset, ty);
        };
    }

    /// `vkCmdDraw`.
    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        let rec = &mut *self.rec;
        // SAFETY: plain data.
        unsafe {
            rec.shared
                .raw
                .cmd_draw(rec.raw, vertices, instances, first_vertex, first_instance);
        };
    }

    /// `vkCmdDrawIndexed`.
    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        let rec = &mut *self.rec;
        // SAFETY: plain data.
        unsafe {
            rec.shared.raw.cmd_draw_indexed(
                rec.raw,
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
    }

    /// `vkCmdDrawIndirect`: `count` `VkDrawIndirectCommand`s `stride`
    /// bytes apart from `offset`.
    ///
    /// # Panics
    ///
    /// When `buffer` is stale or lacks `INDIRECT_BUFFER`, or the commands
    /// run past it or are unaligned.
    pub fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        let rec = &mut *self.rec;
        check_indirect(rec.shared, buffer, offset, count, stride, 16);
        // SAFETY: a live buffer, the commands inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_draw_indirect(rec.raw, buffer.raw, offset, count, stride);
        };
    }

    /// `vkCmdDrawIndexedIndirect`: as [`draw_indirect`](Self::draw_indirect)
    /// with `VkDrawIndexedIndirectCommand`s.
    ///
    /// # Panics
    ///
    /// As [`draw_indirect`](Self::draw_indirect).
    pub fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        let rec = &mut *self.rec;
        check_indirect(rec.shared, buffer, offset, count, stride, 20);
        // SAFETY: a live buffer, the commands inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_draw_indexed_indirect(rec.raw, buffer.raw, offset, count, stride);
        };
    }
}

impl Drop for InPass<'_, '_> {
    fn drop(&mut self) {
        self.rec.end_pass();
    }
}

/// `count` indirect commands of `size` bytes, `stride` apart from `offset`,
/// lie in `buffer`.
fn check_indirect(
    shared: &Shared,
    buffer: Buffer,
    offset: u64,
    count: u32,
    stride: u32,
    size: u32,
) {
    shared.check(&buffer);
    assert!(
        buffer.usage.contains(vk::BufferUsageFlags::INDIRECT_BUFFER),
        "indirect buffer without INDIRECT_BUFFER"
    );
    assert!(
        indirect_fits(buffer.size, offset, count, stride, size),
        "indirect commands past the buffer or unaligned"
    );
}

pub(crate) fn indirect_fits(buffer: u64, offset: u64, count: u32, stride: u32, size: u32) -> bool {
    if !offset.is_multiple_of(4) {
        return false;
    }
    if count == 0 {
        return true;
    }
    if count > 1 && (stride < size || !stride.is_multiple_of(4)) {
        return false;
    }
    u64::from(count - 1)
        .checked_mul(u64::from(stride))
        .and_then(|v| v.checked_add(offset))
        .and_then(|v| v.checked_add(u64::from(size)))
        .is_some_and(|end| end <= buffer)
}

/// Every region of a copy between `buffer` and `image` lies in both.
fn check_image_copy(buffer: Buffer, image: Image, regions: &[vk::BufferImageCopy]) {
    for r in regions {
        let layers = r.image_subresource;
        assert!(
            image.contains_layers(layers),
            "copy region {r:?} names mips or layers the image lacks"
        );
        assert!(
            image.contains_region(layers.mip_level, r.image_offset, r.image_extent),
            "copy region {r:?} runs past the image"
        );
        let end = crate::format::copy_end(image.format, r).unwrap_or_else(|| {
            panic!(
                "copy region {r:?} of {:?}: unknown block size or empty",
                image.format
            )
        });
        assert!(
            end <= buffer.size,
            "copy region {r:?} runs past the buffer's {} bytes",
            buffer.size
        );
    }
}

#[cfg(test)]
mod tests {
    use super::indirect_fits;

    #[test]
    fn indirect_ranges() {
        assert!(indirect_fits(64, 0, 4, 16, 16));
        assert!(!indirect_fits(64, 4, 4, 16, 16), "one past");
        assert!(
            indirect_fits(64, 44, 1, 0, 20),
            "a single command needs no stride"
        );
        assert!(!indirect_fits(64, 0, 2, 12, 16), "stride below the command");
        assert!(!indirect_fits(64, 2, 1, 16, 16), "unaligned");
        assert!(indirect_fits(0, 0, 0, 0, 16), "no commands");
        assert!(
            !indirect_fits(u64::MAX, 0, u32::MAX, u32::MAX, 16),
            "overflow"
        );
    }
}
