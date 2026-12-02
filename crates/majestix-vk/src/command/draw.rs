//! Passes and what is recorded in them: pipelines, vertex and index
//! buffers, clears, draws.

use ash::vk;

use super::check::check_indirect;
use super::{InPass, PassEnd, Recording};
use crate::base::handle::{Buffer, Pipeline};
use crate::base::Small;
use crate::device::Via;
use crate::render::pass::Target;

impl<'a> Recording<'a> {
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
        self.pass_labels = self.labels;
        self.pass = Some(if end {
            PassEnd::Rendering
        } else {
            PassEnd::RenderPass
        });
        InPass {
            rec: self,
            extent: target.extent(),
            colors: target.color_count(),
            depth: target.depth_aspect(),
            layers: target.layers(),
        }
    }
}

impl InPass<'_, '_> {
    /// `vkCmdBindPipeline` for a graphics pipeline.
    ///
    /// # Panics
    ///
    /// When `pipeline` is stale or not a graphics pipeline.
    pub fn bind_pipeline(&mut self, pipeline: Pipeline) {
        let rec = &mut self.rec.0;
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
        rec.bound[0] = pipeline.layout;
    }

    /// `vkCmdBindVertexBuffers` of `(buffer, offset)` pairs from binding
    /// `first`.
    ///
    /// # Panics
    ///
    /// When a buffer is stale or lacks `VERTEX_BUFFER`, or an offset is
    /// past its end.
    pub fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        let rec = &mut self.rec.0;
        for &(b, offset) in buffers {
            rec.shared.check(&b);
            b.require(vk::BufferUsageFlags::VERTEX_BUFFER, "vertices from");
            assert!(
                offset < b.size,
                "vertex buffer offset {offset} past its {} bytes",
                b.size
            );
        }
        let raws: Small<vk::Buffer, 16> = Small::collect(buffers.iter().map(|(b, _)| b.raw));
        let offsets: Small<u64, 16> = Small::collect(buffers.iter().map(|&(_, o)| o));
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
        let rec = &mut self.rec.0;
        rec.shared.check(&buffer);
        let size = if ty == vk::IndexType::UINT32 {
            4
        } else if ty == vk::IndexType::UINT8_EXT {
            1
        } else {
            2
        };
        buffer.require(vk::BufferUsageFlags::INDEX_BUFFER, "indices from");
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

    /// `vkCmdClearAttachments`: `attachments` cleared in `rects`.
    ///
    /// # Panics
    ///
    /// When an attachment isn't the target's (a colour index past its
    /// colours, an aspect its depth attachment lacks), or a rect runs past
    /// the target or its layers.
    pub fn clear_attachments(
        &mut self,
        attachments: &[vk::ClearAttachment],
        rects: &[vk::ClearRect],
    ) {
        for a in attachments {
            let ok = if a.aspect_mask == vk::ImageAspectFlags::COLOR {
                a.color_attachment < self.colors
            } else {
                !a.aspect_mask.is_empty() && self.depth.contains(a.aspect_mask)
            };
            assert!(ok, "clear of {a:?}, which the target lacks");
        }
        for r in rects {
            let fits = |o: i32, e: u32, size: u32| {
                u32::try_from(o).is_ok_and(|o| o.checked_add(e).is_some_and(|end| end <= size))
            };
            assert!(
                r.rect.extent.width > 0
                    && r.rect.extent.height > 0
                    && fits(r.rect.offset.x, r.rect.extent.width, self.extent.width)
                    && fits(r.rect.offset.y, r.rect.extent.height, self.extent.height)
                    && r.layer_count > 0
                    && r.base_array_layer
                        .checked_add(r.layer_count)
                        .is_some_and(|end| end <= self.layers),
                "clear rect {r:?} runs past the target"
            );
        }
        let rec = &mut self.rec.0;
        // SAFETY: the target's attachments, rects inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_clear_attachments(rec.raw, attachments, rects);
        };
    }

    /// `vkCmdDraw`.
    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        let rec = &mut self.rec.0;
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
        let rec = &mut self.rec.0;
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
        let rec = &mut self.rec.0;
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
        let rec = &mut self.rec.0;
        check_indirect(rec.shared, buffer, offset, count, stride, 20);
        // SAFETY: a live buffer, the commands inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_draw_indexed_indirect(rec.raw, buffer.raw, offset, count, stride);
        };
    }

    /// `vkCmdDrawIndexedIndirectCount`: as
    /// [`draw_indexed_indirect`](Self::draw_indexed_indirect), with at most
    /// `max_count` commands, as many as the `u32` at `count_offset` of
    /// `counts` says (written on the GPU, by culling).
    ///
    /// # Panics
    ///
    /// When the plan didn't grant `draw_indirect_count`
    /// ([`Device::has_draw_indirect_count`](crate::Device::has_draw_indirect_count)),
    /// as [`draw_indexed_indirect`](Self::draw_indexed_indirect) for
    /// `max_count` commands, or when the count runs past `counts`.
    pub fn draw_indexed_indirect_count(
        &mut self,
        buffer: Buffer,
        offset: u64,
        counts: Buffer,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) {
        let rec = &mut self.rec.0;
        check_indirect(rec.shared, buffer, offset, max_count, stride, 20);
        check_indirect(rec.shared, counts, count_offset, 1, 4, 4);
        let route = rec
            .shared
            .draw_count
            .as_ref()
            .expect("draw_indirect_count not granted by the plan");
        // SAFETY: live buffers, the commands and the count inside them.
        unsafe {
            match route {
                Via::Core => rec.shared.raw.cmd_draw_indexed_indirect_count(
                    rec.raw,
                    buffer.raw,
                    offset,
                    counts.raw,
                    count_offset,
                    max_count,
                    stride,
                ),
                Via::Ext(fns) => fns.cmd_draw_indexed_indirect_count(
                    rec.raw,
                    buffer.raw,
                    offset,
                    counts.raw,
                    count_offset,
                    max_count,
                    stride,
                ),
            }
        }
    }
}
