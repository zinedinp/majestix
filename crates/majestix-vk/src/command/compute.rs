//! Compute: binding a compute pipeline, dispatching.

use ash::vk;

use super::Recording;
use super::check::check_indirect;
use crate::base::handle::{Buffer, Pipeline};

impl Recording<'_> {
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
        self.bound[1] = pipeline.layout;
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
}
