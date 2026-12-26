//! Recording.
//!
//! - `bind.rs`: what is bound, set on the context where a draw needs it.
//! - `pass.rs`: passes and draws.
//! - `copy.rs`: copies and clears. `blit.rs`: copies that draw.

use std::cell::Cell;
use std::rc::Rc;

use majestix_core::backend::{self, Barrier, Commands};
use majestix_core::desc::{
    Access, BufferCopy, BufferUsage, ClearValue, Filter, PassDesc, Rect, Region, Viewport,
};
use windows::Win32::Graphics::Direct3D11::*;
use windows::core::HSTRING;

use crate::Direct3D11;
use crate::device::Shared;
use crate::error::{Error, Result};
use crate::handle::{BindSet, Buffer, Pipeline, Target, TargetData, Texture};

mod bind;
mod blit;
mod copy;
mod pass;

pub(crate) use bind::{Copied, VERTEX_SLOTS};
pub(crate) use blit::Blits;
pub use pass::InPass;

use bind::{COMPUTE, State};

/// The device's immediate context, being recorded into: its commands go to
/// the driver as they are recorded.
pub struct Recording<'a> {
    s: &'a Rc<Shared>,
    /// Its number, by which the context's state is known to be its own.
    serial: u64,
    epoch: u64,
    /// The frame's flag that a recording is open.
    open: Option<&'a Cell<bool>>,
    bound: Box<State>,
    /// What the pass draws into, set again where another recording ran in
    /// between.
    pass: Option<TargetData>,
    /// The first thing that failed, for `finish`.
    failed: Option<Error>,
}

/// A finished recording, for its frame's submit.
pub struct Recorded {
    pub(crate) shared: Rc<Shared>,
    pub(crate) epoch: u64,
}

impl std::fmt::Debug for Recorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorded")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl<'a> Recording<'a> {
    pub(crate) fn new(s: &'a Rc<Shared>, open: Option<&'a Cell<bool>>) -> Self {
        s.enter();
        s.unsignalled.set(true);
        Self {
            s,
            serial: s.next_serial(),
            epoch: s.epoch.get(),
            open,
            bound: Box::default(),
            pass: None,
            failed: None,
        }
    }

    /// The context, for calls the layer lacks. What they bind is bound
    /// again before the next draw through the layer.
    pub fn raw(&mut self) -> &ID3D11DeviceContext {
        // The state is nobody's any more.
        self.s.owner.set(0);
        &self.s.context
    }

    pub(crate) fn context(&self) -> &ID3D11DeviceContext {
        &self.s.context
    }

    pub(crate) fn shared(&self) -> &Shared {
        self.s
    }

    /// Notes that something failed, which `finish` tells.
    pub(crate) fn fail(&mut self, e: Error) {
        self.failed.get_or_insert(e);
    }

    pub(crate) const fn has_failed(&self) -> bool {
        self.failed.is_some()
    }

    /// Notes `result`'s error; whether there was none.
    fn went(&mut self, result: Result<()>) -> bool {
        result.map_err(|e| self.fail(e)).is_ok()
    }

    fn label(&self, name: &str) {
        if let Some(annotation) = &self.s.annotation {
            // SAFETY: a live interface, a terminated name.
            unsafe {
                // Only a tool that is there reads names.
                if annotation.GetStatus().as_bool() {
                    annotation.BeginEvent(&HSTRING::from(name));
                }
            }
        }
    }

    fn end_event(&self) {
        if let Some(annotation) = &self.s.annotation {
            // SAFETY: a live interface.
            unsafe {
                if annotation.GetStatus().as_bool() {
                    annotation.EndEvent();
                }
            }
        }
    }

    pub(crate) fn done(mut self) -> Result<Recorded> {
        let recorded = Recorded {
            shared: self.s.clone(),
            epoch: self.epoch,
        };
        self.failed.take().map_or(Ok(recorded), Err)
    }
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        let s = self.s;
        if s.owner.get() == self.serial {
            // What is retired isn't held by the context.
            // SAFETY: a live context.
            unsafe { s.context.ClearState() };
            s.owner.set(0);
        }
        if let Some(open) = self.open {
            open.set(false);
        }
        s.leave();
    }
}

impl Commands<Direct3D11> for Recording<'_> {
    fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
        self.bound.push(COMPUTE, offset, bytes);
    }

    fn set_viewport(&mut self, viewport: &Viewport) {
        self.bound.set_viewport(viewport);
    }

    fn set_scissor(&mut self, rect: &Rect) {
        self.bound.set_scissor(rect);
    }

    fn bind_set(&mut self, index: u32, set: &BindSet, dynamic_offsets: &[u32]) {
        self.set(COMPUTE, index, set, dynamic_offsets);
    }

    fn begin_label(&mut self, name: &str) {
        self.label(name);
    }

    fn end_label(&mut self) {
        self.end_event();
    }
}

impl<'a> backend::Recording<'a, Direct3D11> for Recording<'a> {
    fn begin_pass<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a>
    where
        'a: 'r,
    {
        self.begin(target, desc)
    }

    fn barrier(&mut self, barriers: &[Barrier<Direct3D11>]) {
        // The runtime orders everything itself; only the handles are
        // looked at, as on the other backends.
        for b in barriers {
            match b {
                Barrier::Memory(_) => {}
                Barrier::Buffer(buffer, _) => self.s.check(buffer.id, "buffer"),
                Barrier::Texture(texture, _) | Barrier::Discard(texture, _) => {
                    self.s.check(texture.id, "texture");
                }
            }
        }
    }

    fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        self.copy_buffers(&src, &dst, regions);
    }

    fn update_buffer(&mut self, dst: Buffer, offset: u64, bytes: &[u8]) {
        self.update(&dst, offset, bytes);
    }

    fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, value: u32) {
        self.fill(&dst, offset, size, value);
    }

    fn copy_buffer_to_texture(&mut self, src: Buffer, offset: u64, dst: Texture, region: Region) {
        self.copy_to_texture(&src, &dst, &[(offset, region)]);
    }

    fn copy_buffer_to_texture_regions(
        &mut self,
        src: Buffer,
        dst: Texture,
        regions: &[(u64, Region)],
    ) {
        self.copy_to_texture(&src, &dst, regions);
    }

    fn copy_texture_to_buffer(&mut self, src: Texture, region: Region, dst: Buffer, offset: u64) {
        self.copy_from_texture(&src, region, &dst, offset);
    }

    fn copy_texture(&mut self, src: Texture, src_region: Region, dst: Texture, dst_region: Region) {
        self.copy_textures(&src, src_region, &dst, dst_region);
    }

    fn blit_texture(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
        filter: Filter,
    ) {
        self.s.check(src.id, "texture");
        self.s.check(dst.id, "texture");
        self.blit(&src, src_region, &dst, dst_region, filter);
    }

    fn clear_texture(&mut self, texture: Texture, value: ClearValue) {
        self.clear(&texture, value);
    }

    fn generate_mips(&mut self, texture: Texture, _: Access, _: Access) {
        self.mips(&texture);
    }

    fn bind_compute_pipeline(&mut self, pipeline: Pipeline) {
        self.pipeline(COMPUTE, pipeline);
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        if !self.apply(COMPUTE) {
            return;
        }
        // SAFETY: a compute pipeline and its bindings are set.
        unsafe { self.s.context.Dispatch(x, y, z) };
        self.bound.wrote(COMPUTE);
    }

    fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.s.check(buffer.id, "buffer");
        assert!(
            buffer.usage.contains(BufferUsage::INDIRECT)
                && offset.is_multiple_of(4)
                && offset + 12 <= buffer.size,
            "indirect arguments past their buffer, off 4-byte steps or without INDIRECT"
        );
        if let Some([x, y, z]) = self.arguments::<3>(&buffer, offset) {
            self.dispatch(x, y, z);
            return;
        }
        if !self.apply(COMPUTE) {
            return;
        }
        let at = u32::try_from(offset).expect("inside the buffer");
        // SAFETY: as for `dispatch`, arguments inside a live buffer.
        unsafe {
            self.s
                .context
                .DispatchIndirect(buffer.data().raw.as_ref(), at);
        }
        self.bound.wrote(COMPUTE);
    }

    fn finish(self) -> Result<Recorded> {
        self.done()
    }
}

impl Recording<'_> {
    /// The words at `offset` of `buffer` where the CPU has them; `None`
    /// where the GPU does.
    fn arguments<const N: usize>(&mut self, buffer: &Buffer, offset: u64) -> Option<[u32; N]> {
        let data = buffer.data();
        let host = data.host.as_ref()?;
        let len = 4 * N as u64;
        let fetched = self.s.fetch(data, offset, len);
        self.went(fetched);
        let from = host.range(offset, len);
        // SAFETY: as many bytes of CPU memory; any are words.
        Some(unsafe { from.cast::<[u32; N]>().read_unaligned() })
    }
}
