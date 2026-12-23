//! Recording.
//!
//! - `recorder.rs`: the lists and their memory.
//! - `bind.rs`: what is bound, set on the list where a draw needs it.
//! - `barrier.rs`: both kinds of barriers.
//! - `pass.rs`: passes and draws. `indirect.rs`: command signatures.
//! - `copy.rs`: copies and clears. `blit.rs`: copies that draw.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use majestix_core::Id;
use majestix_core::backend::{self, Barrier, Commands};
use majestix_core::desc::{
    Access, BufferCopy, ClearValue, Filter, PassDesc, Rect, Region, Viewport,
};
use numerobis::directx::modern::barrier::state;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;

use crate::Direct3D12;
use crate::device::{Shared, lock};
use crate::error::{Error, Result};
use crate::handle::{BindSet, Buffer, Pipeline, Target, Texture};

mod barrier;
mod bind;
pub(crate) mod blit;
mod copy;
pub(crate) mod indirect;
mod pass;
pub(crate) mod recorder;

pub(crate) use bind::VERTEX_SLOTS;
pub use pass::InPass;

use bind::{COMPUTE, State};
use recorder::Recorder;

/// A command list being recorded.
pub struct Recording<'a> {
    s: &'a Arc<Shared>,
    /// Gone once it is finished.
    recorder: Option<Recorder>,
    list: ID3D12GraphicsCommandList,
    list4: Option<ID3D12GraphicsCommandList4>,
    list7: Option<ID3D12GraphicsCommandList7>,
    pub(crate) epoch: u64,
    /// The frame's flag that a recording is open.
    open: Option<&'a Cell<bool>>,
    bound: State,
    /// Without enhanced barriers: the buffers used, and the states of the
    /// textures this recording moved.
    touched: Option<barrier::Touched>,
    states: HashMap<Id, u32>,
    /// The command signature used last.
    signature: Option<(indirect::Key, ID3D12CommandSignature)>,
    /// The first thing that failed, for `finish`.
    failed: Option<Error>,
}

/// A finished recording, for its frame's submit.
pub struct Recorded {
    pub(crate) shared: Arc<Shared>,
    /// Gone once it was submitted.
    pub(crate) recorder: Option<Recorder>,
    pub(crate) epoch: u64,
    states: HashMap<Id, u32>,
}

impl std::fmt::Debug for Recorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorded")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl Recorded {
    /// Runs it on the queue: the fence value that says it is done.
    pub(crate) fn execute(mut self) -> Result<u64> {
        let recorder = self.recorder.take().ok_or(Error::Stale)?;
        let s = &*self.shared;
        if !self.states.is_empty() {
            let mut states = lock(&s.states);
            for (id, state) in self.states.drain() {
                if s.registry.is_live(id) {
                    states.insert(id, state);
                }
            }
        }
        let ran = s.execute(&recorder.list);
        // A device that failed it is lost, and reuses nothing.
        s.give_recorder(*ran.as_ref().unwrap_or(&u64::MAX), recorder);
        ran
    }
}

impl Drop for Recorded {
    fn drop(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            self.shared.give_recorder(0, recorder);
        }
    }
}

impl<'a> Recording<'a> {
    pub(crate) fn new(
        s: &'a Arc<Shared>,
        epoch: u64,
        open: Option<&'a Cell<bool>>,
    ) -> Result<Self> {
        let recorder = s.recorder()?;
        let list = recorder.list.clone();
        let heaps = [Some(s.views.raw.clone()), Some(s.samplers.raw.clone())];
        // SAFETY: an open list, the device's two visible heaps.
        unsafe { list.SetDescriptorHeaps(&heaps) };
        Ok(Self {
            s,
            list4: recorder.list4.clone(),
            list7: recorder.list7.clone(),
            recorder: Some(recorder),
            list,
            epoch,
            open,
            bound: State::default(),
            touched: (!s.paths.enhanced).then(barrier::Touched::default),
            states: HashMap::new(),
            signature: None,
            failed: None,
        })
    }

    /// The command list, for calls the layer lacks. They leave descriptor
    /// heaps and resource states as they found them; what else they bind
    /// is bound again before the next draw through the layer.
    pub fn raw(&mut self) -> &ID3D12GraphicsCommandList {
        self.forget_bindings();
        &self.list
    }

    pub(crate) const fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    pub(crate) fn shared(&self) -> &Shared {
        self.s
    }

    /// Without enhanced barriers, the state `id` is in here; `None` for a
    /// texture never used.
    fn state(&self, id: Id) -> Option<u32> {
        self.states
            .get(&id)
            .or(lock(&self.s.states).get(&id))
            .copied()
    }

    fn set_state(&mut self, id: Id, state: u32) {
        self.states.insert(id, state);
    }

    /// `len` bytes of upload memory for this recording: the buffer, the
    /// offset and where to write. `None` when that failed, which `finish`
    /// tells.
    fn scratch(&mut self, len: u64, align: u64) -> Option<(Buffer, u64, *mut u8)> {
        let recorder = self.recorder.as_mut()?;
        match recorder.scratch(self.s, len, align) {
            Ok((buffer, at)) => {
                let offset = usize::try_from(at).ok()?;
                let to = std::ptr::with_exposed_provenance_mut::<u8>(buffer.mapped);
                Some((buffer, at, to.wrapping_add(offset)))
            }
            Err(e) => {
                self.failed.get_or_insert(e);
                None
            }
        }
    }

    /// As [`scratch`](Self::scratch), for the submissions that stage before
    /// they record.
    pub(crate) fn stage(&mut self, len: u64, align: u64) -> Result<(Buffer, u64, *mut u8)> {
        self.scratch(len, align)
            .ok_or_else(|| self.failed.take().unwrap_or(Error::OutOfMemory))
    }

    fn viewport(&self, v: &Viewport) {
        let v = D3D12_VIEWPORT {
            TopLeftX: v.x,
            TopLeftY: v.y,
            Width: v.width,
            Height: v.height,
            MinDepth: v.min_depth,
            MaxDepth: v.max_depth,
        };
        // SAFETY: an open list.
        unsafe { self.list.RSSetViewports(&[v]) };
    }

    fn scissor(&self, r: &Rect) {
        let end = |start: i32, len: u32| start.saturating_add_unsigned(len);
        let r = RECT {
            left: r.x,
            top: r.y,
            right: end(r.x, r.width),
            bottom: end(r.y, r.height),
        };
        // SAFETY: an open list.
        unsafe { self.list.RSSetScissorRects(&[r]) };
    }

    fn label(&self, name: &str) {
        let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let bytes = u32::try_from(size_of_val(&name[..])).unwrap_or(0);
        // SAFETY: metadata 0 is a UTF-16 text of `bytes` bytes.
        unsafe {
            self.list.BeginEvent(0, Some(name.as_ptr().cast()), bytes);
        }
    }

    fn end_event(&self) {
        // SAFETY: an open list.
        unsafe { self.list.EndEvent() };
    }

    fn close(&mut self) -> Result<Recorder> {
        let recorder = self.recorder.take().ok_or(Error::Stale)?;
        if let Some(open) = self.open.take() {
            open.set(false);
        }
        // SAFETY: an open list with no pass running.
        let closed = unsafe { self.list.Close() };
        match self.s.run("a command list", closed) {
            Ok(()) => Ok(recorder),
            Err(e) => {
                // A list that failed to close resets all the same.
                self.s.give_recorder(0, recorder);
                Err(e)
            }
        }
    }

    pub(crate) fn done(mut self) -> Result<Recorded> {
        let closed = self.close()?;
        let recorded = Recorded {
            shared: self.s.clone(),
            recorder: Some(closed),
            epoch: self.epoch,
            states: std::mem::take(&mut self.states),
        };
        self.failed.take().map_or(Ok(recorded), Err)
    }
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        if self.recorder.is_some()
            && let Ok(recorder) = self.close()
        {
            // Called off: never submitted.
            self.s.give_recorder(0, recorder);
        }
    }
}

impl Commands<Direct3D12> for Recording<'_> {
    fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
        self.bound.push(COMPUTE, offset, bytes);
    }

    fn set_viewport(&mut self, viewport: &Viewport) {
        self.viewport(viewport);
    }

    fn set_scissor(&mut self, rect: &Rect) {
        self.scissor(rect);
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

impl<'a> backend::Recording<'a, Direct3D12> for Recording<'a> {
    fn begin_pass<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a>
    where
        'a: 'r,
    {
        self.pass(target, desc)
    }

    fn barrier(&mut self, barriers: &[Barrier<Direct3D12>]) {
        self.barriers(barriers);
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

    fn generate_mips(&mut self, texture: Texture, before: Access, after: Access) {
        self.mips(&texture, before, after);
    }

    fn bind_compute_pipeline(&mut self, pipeline: Pipeline) {
        self.pipeline(COMPUTE, pipeline);
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.apply(COMPUTE);
        // SAFETY: a compute pipeline and its bindings are set.
        unsafe { self.list.Dispatch(x, y, z) };
    }

    fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.s.check(buffer.id, "buffer");
        self.touch(&buffer, state::INDIRECT_ARGUMENT);
        self.apply(COMPUTE);
        self.indirect(indirect::Draws::DISPATCH, (&buffer, offset), None, 1);
    }

    fn finish(self) -> Result<Recorded> {
        self.done()
    }
}
