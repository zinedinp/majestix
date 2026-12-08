//! The device: makes resources and pipelines, and retires them.

use numerobis::elem::Pod;

use super::{Backend, Compute, Features, Graphics, Resource, Result, Slot, View};
use crate::desc::{
    BufferDesc, BufferUsage, Filter, Format, LayoutEntry, Memory, PassDesc, Priority, SamplerDesc,
    TextureDesc, TextureUsage,
};

/// What makes a backend's resources. Cheap to clone; every clone is the
/// same device.
pub trait Device<B: Backend>: Clone {
    fn features(&self) -> Features;

    /// Whether textures of `format` can be made for `usage`.
    fn supports(&self, format: Format, usage: TextureUsage) -> bool;

    /// Whether textures of `format` can be [blitted](super::Recording::blit_texture)
    /// into each other with `filter`.
    fn can_blit(&self, format: Format, filter: Filter) -> bool;

    /// Whether textures of `format` sample with [`Filter::Linear`].
    fn can_filter(&self, format: Format) -> bool;

    /// Whether drawing into `format` blends.
    fn can_blend(&self, format: Format) -> bool;

    /// Names `pipeline` for debuggers and crash dumps; nothing where the
    /// backend has no names.
    fn name_pipeline(&self, pipeline: B::Pipeline, name: &str) {
        let _ = (pipeline, name);
    }

    /// A buffer, undefined until written.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_buffer(&self, desc: &BufferDesc) -> Result<B::Buffer, B>;

    /// A texture, undefined until written.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_texture(&self, desc: &TextureDesc) -> Result<B::Texture, B>;

    /// `buffer` read as texels of `format`.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_texel_view(&self, buffer: B::Buffer, format: Format) -> Result<B::TexelView, B>;

    /// # Errors
    ///
    /// Out of memory.
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<B::Sampler, B>;

    /// What passes draw into: `colors` in attachment order, and `depth`,
    /// all of one size.
    ///
    /// # Errors
    ///
    /// Out of memory, or a combination the driver can't render to.
    fn create_target(&self, colors: &[View<B>], depth: Option<View<B>>) -> Result<B::Target, B>;

    /// Makes now what the first pass of `desc`'s loads and stores on
    /// `target` would make, which panics when it can't.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn prepare_pass(&self, target: &B::Target, desc: &PassDesc<'_>) -> Result<(), B> {
        let _ = (target, desc);
        Ok(())
    }

    /// A set of `layout` holding `resources`, by binding. It stays as made.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<B>)],
    ) -> Result<B::BindSet, B>;

    /// # Errors
    ///
    /// Out of memory, or shaders the driver fails.
    fn create_graphics_pipeline(&self, desc: &Graphics<'_, B>) -> Result<B::Pipeline, B>;

    /// # Errors
    ///
    /// Out of memory, or a shader the driver fails.
    fn create_compute_pipeline(&self, desc: &Compute<'_, B>) -> Result<B::Pipeline, B>;

    /// A ring of `len` `T`s per slot of `frames`, written by the CPU.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_mapped<T: Pod>(
        &self,
        frames: &B::Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<B::Mapped<T>, B>;

    /// `len` `T`s that only frames of `slot` reach, written by the CPU: a
    /// ring of one region, for what grows slot by slot. Its
    /// [`offset`](super::Mapped::offset) is 0.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_mapped_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<B::Mapped<T>, B>;

    /// A ring of `len` `T`s per slot of `frames` that the GPU writes
    /// (copies, storage) and the CPU reads once the frame has finished.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_readback<T: Pod>(
        &self,
        frames: &B::Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<B::Mapped<T>, B>;

    /// `len` `T`s that only frames of `slot` reach, written by the GPU and
    /// read back as for [`create_readback`](Self::create_readback): a
    /// ring of one region, for a copy made once. Its
    /// [`offset`](super::Mapped::offset) is 0.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn create_readback_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<B::Mapped<T>, B>;

    /// Upload space per slot of `frames`, keeping up to `keep` bytes
    /// between frames and growing by at least `min`.
    fn create_staging(&self, frames: &B::Frames, keep: usize, min: usize) -> B::Staging;

    /// An arena of `capacity` `T`s in `memory`, usable as `usage` (and as
    /// the source and destination of copies).
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// With `capacity` 0 or a zero-sized `T`.
    fn create_arena<T: Pod>(
        &self,
        capacity: u32,
        usage: BufferUsage,
        memory: Memory,
        priority: Priority,
    ) -> Result<B::Arena<T>, B>;

    fn retire_buffer(&self, buffer: B::Buffer);
    fn retire_texture(&self, texture: B::Texture);
    fn retire_texel_view(&self, view: B::TexelView);
    fn retire_sampler(&self, sampler: B::Sampler);
    fn retire_pipeline(&self, pipeline: B::Pipeline);
    fn retire_target(&self, target: B::Target);
    fn retire_bind_set(&self, set: B::BindSet);

    /// Whether every resource `set` names is still live: retiring a
    /// resource ends the sets naming it.
    fn is_live_set(&self, set: &B::BindSet) -> bool;

    /// Whether `texture` wasn't retired.
    fn is_live_texture(&self, texture: B::Texture) -> bool;

    /// Waits until the GPU is done with everything submitted.
    ///
    /// # Errors
    ///
    /// The device was lost.
    fn wait_idle(&self) -> Result<(), B>;
}
