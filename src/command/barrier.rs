//! Barriers, through `vkCmdPipelineBarrier2` when the plan granted it,
//! else lowered to `vkCmdPipelineBarrier`.

use ash::vk;

use super::Recording;
use crate::base::small::Small;
use crate::device::Via;
use crate::sync::barrier::{self, Barriers};

impl Recording<'_> {
    /// One pipeline barrier with every barrier of `barriers`: through
    /// `vkCmdPipelineBarrier2` when granted, else lowered (see
    /// [`barrier`]).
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
        let ranges: Small<vk::ImageSubresourceRange, 8> =
            Small::collect(barriers.images.iter().map(|b| {
                s.check(&b.image);
                let range = b.range.unwrap_or_else(|| b.image.whole());
                b.image
                    .resolve(range)
                    .unwrap_or_else(|| panic!("image barrier range {range:?} runs past the image"))
            }));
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
        route: &super::super::device::Sync2,
        barriers: &Barriers<'_>,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        let s = self.shared;
        let ignored = vk::QUEUE_FAMILY_IGNORED;
        let memory: Small<_, 8> = Small::collect(barriers.memory.iter().map(|b| {
            vk::MemoryBarrier2::default()
                .src_stage_mask(b.src.stages)
                .src_access_mask(b.src.access)
                .dst_stage_mask(b.dst.stages)
                .dst_access_mask(b.dst.access)
        }));
        let buffers: Small<_, 8> = Small::collect(barriers.buffers.iter().map(|b| {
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
        }));
        let images: Small<_, 8> =
            Small::collect(barriers.images.iter().zip(ranges).map(|(b, &range)| {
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
            }));
        let dependency = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .buffer_memory_barriers(&buffers)
            .image_memory_barriers(&images);
        // SAFETY: live handles, ranges inside them, outside a pass.
        unsafe {
            match route {
                Via::Core => s.raw.cmd_pipeline_barrier2(self.raw, &dependency),
                Via::Ext(fns) => fns.cmd_pipeline_barrier2(self.raw, &dependency),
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
        let memory: Small<_, 8> = Small::collect(barriers.memory.iter().map(|b| {
            vk::MemoryBarrier::default()
                .src_access_mask(barrier::legacy_access(b.src.access))
                .dst_access_mask(barrier::legacy_access(b.dst.access))
        }));
        let buffers: Small<_, 8> = Small::collect(barriers.buffers.iter().map(|b| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(barrier::legacy_access(b.src.access))
                .dst_access_mask(barrier::legacy_access(b.dst.access))
                .src_queue_family_index(ignored)
                .dst_queue_family_index(ignored)
                .buffer(b.buffer.raw)
                .offset(b.offset)
                .size(b.size)
        }));
        let images: Small<_, 8> =
            Small::collect(barriers.images.iter().zip(ranges).map(|(b, &range)| {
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
            }));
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
}
