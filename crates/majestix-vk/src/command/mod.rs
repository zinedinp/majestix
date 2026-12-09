//! Command buffers as typestate: a [`Recording`] outside a pass takes
//! copies, barriers and dispatches; [`Recording::begin_pass`] turns it into
//! an [`InPass`], which takes draws, until it is dropped. Both deref to
//! [`Commands`], what is recorded either way (push constants, descriptor
//! sets, dynamic state, timestamps). Every handle a command names is
//! checked live on the device, and every range against the buffer or image
//! it lies in.
//!
//! By kind, one file each:
//!
//! - `transfer.rs`: copies, blits, fills, clears.
//! - `barrier.rs`: barriers through the plan's route.
//! - `compute.rs`: compute pipelines and dispatches.
//! - `draw.rs`: passes and what is recorded in them.
//! - `query.rs`: timestamps and query resets.
//! - `debug.rs`: debug labels.
//! - `upload.rs`: staged uploads recorded in place (part of an image).
//! - `fallible.rs`: `try_*` forms of the commands whose arguments come
//!   from data, returning errors instead of panicking.
//! - `check.rs`: the range checks they share.

use std::cell::Cell;
use std::ops::{Deref, DerefMut};

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use crate::base::Small;
use crate::base::handle::{DescriptorSet, PipelineLayout};
use crate::device::{Shared, Via};
use crate::sync::frame::Slot;

/// Which call ends the open pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassEnd {
    RenderPass,
    Rendering,
}

/// A command buffer being recorded: what both a [`Recording`] and an
/// [`InPass`] take.
pub struct Commands<'a> {
    shared: &'a Shared,
    raw: vk::CommandBuffer,
    epoch: u64,
    /// The frame's "a recording is open" flag and slot; `None` for
    /// [`Device::run_now`](crate::Device::run_now).
    frame: Option<(&'a Cell<bool>, Slot)>,
    pass: Option<PassEnd>,
    /// Debug labels open, and how many of them were open when the pass
    /// began.
    labels: u32,
    pass_labels: u32,
    /// The layouts of the graphics and compute pipelines bound last, for
    /// the backend traits' sets and push constants.
    pub(crate) bound: [Option<PipelineLayout>; 2],
}

/// A command buffer being recorded, outside a pass.
pub struct Recording<'a>(Commands<'a>);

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
    /// The target's size, colour attachments, depth aspects and layers,
    /// which clears are checked against.
    extent: vk::Extent2D,
    colors: u32,
    depth: vk::ImageAspectFlags,
    layers: u32,
}

mod barrier;
mod check;
mod compute;
mod debug;
mod draw;
mod fallible;
mod mips;
mod query;
mod transfer;
mod upload;

impl Commands<'_> {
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
        let rec = &*self;
        rec.shared.check(&layout);
        let bytes = as_bytes(data);
        let end = u32::try_from(bytes.len())
            .ok()
            .and_then(|n| offset.checked_add(n));
        assert!(
            offset.is_multiple_of(4)
                && bytes.len().is_multiple_of(4)
                && end.is_some_and(|e| e <= layout.push),
            "push constants {offset}+{} past the layout's {} bytes, or unaligned",
            bytes.len(),
            layout.push
        );
        // SAFETY: a live layout, a range inside its push constants.
        unsafe {
            rec.shared
                .raw
                .cmd_push_constants(rec.raw, layout.raw, stages, offset, bytes);
        };
    }

    /// `vkCmdSetViewport`.
    pub fn set_viewport(&mut self, first: u32, viewports: &[vk::Viewport]) {
        let rec = &*self;
        // SAFETY: plain data.
        unsafe { rec.shared.raw.cmd_set_viewport(rec.raw, first, viewports) };
    }

    /// `vkCmdSetScissor`.
    pub fn set_scissor(&mut self, first: u32, scissors: &[vk::Rect2D]) {
        let rec = &*self;
        // SAFETY: plain data.
        unsafe { rec.shared.raw.cmd_set_scissor(rec.raw, first, scissors) };
    }

    /// `vkCmdBindDescriptorSets` of `sets` from set `first` of `layout`,
    /// with one offset per dynamic buffer of the sets, in their order.
    ///
    /// # Panics
    ///
    /// When `layout` or a set is stale (a set goes stale with every handle
    /// it names), the offsets don't match the sets' dynamic buffers, or one
    /// is unaligned or moves its range past its buffer.
    pub fn bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: PipelineLayout,
        first: u32,
        sets: &[DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        let rec = &*self;
        rec.shared.check(&layout);
        let mut offsets = dynamic_offsets.iter();
        for set in sets {
            rec.shared.check(set);
            for &limit in &set.dynamic[..set.dynamic_count()] {
                let offset = offsets
                    .next()
                    .expect("fewer dynamic offsets than the sets' dynamic buffers");
                assert!(
                    u64::from(*offset) <= limit && offset.is_multiple_of(set.dynamic_align),
                    "dynamic offset {offset} past {limit} or not a multiple of {}",
                    set.dynamic_align
                );
            }
        }
        assert!(
            offsets.next().is_none(),
            "more dynamic offsets than the sets' dynamic buffers"
        );
        let raws: Small<vk::DescriptorSet, 8> = Small::collect(sets.iter().map(|s| s.raw));
        // SAFETY: a live layout; live sets, whose handles are live (a set
        // goes stale with them); offsets keeping every range inside.
        unsafe {
            rec.shared.raw.cmd_bind_descriptor_sets(
                rec.raw,
                bind_point,
                layout.raw,
                first,
                &raws,
                dynamic_offsets,
            );
        }
    }

    /// `vkCmdBindDescriptorSets` with raw sets the host made itself.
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
    pub unsafe fn bind_descriptor_sets_raw(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: PipelineLayout,
        first: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        let rec = &*self;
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
        self.raw
    }

    /// The frame slot it is recorded for; `None` in
    /// [`Device::run_now`](crate::Device::run_now).
    #[must_use]
    pub fn slot(&self) -> Option<Slot> {
        self.frame.map(|(_, slot)| slot)
    }

    /// Whether a pass is open.
    pub(crate) fn in_pass(&self) -> bool {
        self.pass.is_some()
    }

    /// Commands outside a pass don't go inside one, even when an
    /// [`InPass`] was leaked instead of dropped.
    pub(crate) fn outside(&self) {
        assert!(
            self.pass.is_none(),
            "command outside a pass recorded inside one"
        );
    }

    pub(crate) fn end_pass(&mut self) {
        if self.pass.is_some() {
            self.close_labels(self.pass_labels);
        }
        let s = self.shared;
        // SAFETY: the pass this buffer opened, through the route it was
        // opened with.
        unsafe {
            match self.pass.take() {
                None => {}
                Some(PassEnd::RenderPass) => s.raw.cmd_end_render_pass(self.raw),
                Some(PassEnd::Rendering) => match &s.rendering {
                    Some(Via::Core) => s.raw.cmd_end_rendering(self.raw),
                    Some(Via::Ext(fns)) => fns.cmd_end_rendering(self.raw),
                    None => unreachable!("rendering began without the route"),
                },
            }
        }
    }
}

impl<'a> Deref for Recording<'a> {
    type Target = Commands<'a>;

    fn deref(&self) -> &Commands<'a> {
        &self.0
    }
}

impl<'a> DerefMut for Recording<'a> {
    fn deref_mut(&mut self) -> &mut Commands<'a> {
        &mut self.0
    }
}

impl<'a> Deref for InPass<'_, 'a> {
    type Target = Commands<'a>;

    fn deref(&self) -> &Commands<'a> {
        &self.rec.0
    }
}

impl<'a> DerefMut for InPass<'_, 'a> {
    fn deref_mut(&mut self) -> &mut Commands<'a> {
        &mut self.rec.0
    }
}

impl<'r, 'a> InPass<'r, 'a> {
    /// The target's size.
    pub(crate) fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The aspects of the target's depth attachment, empty without one.
    pub(crate) fn depth_aspect(&self) -> vk::ImageAspectFlags {
        self.depth
    }

    /// Ends the pass and hands back the recording it began on, for what
    /// goes between passes (a compute dispatch, a barrier) before the next.
    #[must_use]
    pub fn end(self) -> &'r mut Recording<'a> {
        let mut this = std::mem::ManuallyDrop::new(self);
        this.rec.0.end_pass();
        // SAFETY: `this` is never used or dropped again, and the reference
        // is all it owns.
        unsafe { std::ptr::read(&raw const this.rec) }
    }
}

impl<'a> Recording<'a> {
    pub(crate) fn new(
        shared: &'a Shared,
        raw: vk::CommandBuffer,
        epoch: u64,
        frame: Option<(&'a Cell<bool>, Slot)>,
    ) -> Self {
        Self(Commands {
            shared,
            raw,
            epoch,
            frame,
            pass: None,
            labels: 0,
            pass_labels: 0,
            bound: [None; 2],
        })
    }

    /// Ends the command buffer.
    ///
    /// # Errors
    ///
    /// Out of memory while recording (Vulkan reports it here).
    pub fn finish(mut self) -> crate::Result<Recorded> {
        self.end_pass();
        self.close_labels(0);
        // SAFETY: our buffer, recording, outside a pass.
        self.shared
            .vk(unsafe { self.shared.raw.end_command_buffer(self.raw) })?;
        Ok(Recorded {
            raw: self.raw,
            epoch: self.epoch,
            device: self.shared.id,
        })
    }
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        if let Some((open, _)) = self.frame {
            open.set(false);
        }
    }
}

impl Drop for InPass<'_, '_> {
    fn drop(&mut self) {
        self.rec.0.end_pass();
    }
}
