//! Dispatches, and barriers: GL orders everything but shader writes to
//! storage buffers and images, which `glMemoryBarrier` makes visible.

use glow::HasContext;
use majestix_core::desc::{Access, BufferUsage, Transition};
use numerobis::gl::Capability;

use super::Recording;
use crate::convert::int;
use crate::handle::{Buffer, Pipeline};

impl Recording<'_> {
    /// Binds a compute pipeline; the bound sets go to its slots.
    ///
    /// # Panics
    ///
    /// For a stale or graphics pipeline.
    pub fn bind_compute_pipeline(&mut self, pipeline: Pipeline) {
        assert!(pipeline.compute, "a graphics pipeline for dispatches");
        let data = self.0.device.pipeline(pipeline);
        // SAFETY: a live program.
        unsafe { self.0.device.gl().use_program(Some(data.program.raw)) };
        self.0.apply_sets(&data.program);
        self.0.bound.pipeline = Some(data);
    }

    /// `x` x `y` x `z` workgroups.
    ///
    /// # Panics
    ///
    /// Without a compute pipeline bound.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.require_compute();
        self.0.flush_push();
        // SAFETY: a compute program is in use.
        unsafe { self.0.device.gl().dispatch_compute(x, y, z) };
    }

    /// The workgroup counts are the three `u32`s at `offset` in `buffer`.
    ///
    /// # Panics
    ///
    /// Without a compute pipeline bound, for a stale buffer, one without
    /// [`BufferUsage::INDIRECT`], or a range past its end.
    pub fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.require_compute();
        self.0.flush_push();
        self.0.device.check(buffer.id, "buffer");
        buffer.require(BufferUsage::INDIRECT, "dispatch from");
        buffer.check_range(offset, 12, "dispatch");
        let gl = self.0.device.gl();
        // SAFETY: a live buffer, in range.
        unsafe {
            gl.bind_buffer(glow::DISPATCH_INDIRECT_BUFFER, Some(buffer.raw));
            gl.dispatch_compute_indirect(int(offset));
            gl.bind_buffer(glow::DISPATCH_INDIRECT_BUFFER, None);
        }
    }

    fn require_compute(&self) {
        let compute = self
            .0
            .bound
            .pipeline
            .as_ref()
            .is_some_and(|p| p.fixed.is_none());
        assert!(compute, "a dispatch without a compute pipeline");
    }

    /// Makes the writes of `transitions` visible to their next uses. Only
    /// shader writes to storage need a GL barrier; the rest GL orders.
    pub fn barrier(&mut self, transitions: &[Transition]) {
        let bits = transitions
            .iter()
            .filter(|t| t.before.contains(Access::STORAGE_WRITE))
            .fold(0, |bits, t| bits | barrier_bits(t.after));
        let device = self.0.device;
        let can = device.has(Capability::ImageLoadStore) || device.has(Capability::StorageBuffer);
        if bits != 0 && can {
            // SAFETY: valid barrier bits.
            unsafe { device.gl().memory_barrier(bits) };
        }
    }
}

/// The `glMemoryBarrier` bits that make storage writes visible to `after`.
fn barrier_bits(after: Access) -> u32 {
    let mut bits = 0;
    let mut add = |access: Access, bit: u32| {
        if after.intersects(access) {
            bits |= bit;
        }
    };
    add(Access::VERTEX_READ, glow::VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
    add(Access::INDEX_READ, glow::ELEMENT_ARRAY_BARRIER_BIT);
    add(Access::INDIRECT_READ, glow::COMMAND_BARRIER_BIT);
    add(Access::UNIFORM_READ, glow::UNIFORM_BARRIER_BIT);
    add(
        Access::STORAGE_READ.with(Access::STORAGE_WRITE),
        glow::SHADER_STORAGE_BARRIER_BIT | glow::SHADER_IMAGE_ACCESS_BARRIER_BIT,
    );
    add(Access::SAMPLED_READ, glow::TEXTURE_FETCH_BARRIER_BIT);
    add(
        Access::COLOR_WRITE
            .with(Access::DEPTH_WRITE)
            .with(Access::DEPTH_READ),
        glow::FRAMEBUFFER_BARRIER_BIT,
    );
    add(
        Access::COPY_READ.with(Access::COPY_WRITE),
        glow::BUFFER_UPDATE_BARRIER_BIT
            | glow::TEXTURE_UPDATE_BARRIER_BIT
            | glow::PIXEL_BUFFER_BARRIER_BIT,
    );
    add(
        Access::HOST_READ.with(Access::HOST_WRITE),
        glow::CLIENT_MAPPED_BUFFER_BARRIER_BIT | glow::BUFFER_UPDATE_BARRIER_BIT,
    );
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_writes_reach_their_readers() {
        let bits = barrier_bits(Access::VERTEX_READ | Access::INDIRECT_READ);
        assert_eq!(
            bits,
            glow::VERTEX_ATTRIB_ARRAY_BARRIER_BIT | glow::COMMAND_BARRIER_BIT
        );
        assert_eq!(barrier_bits(Access::NONE), 0);
    }
}
