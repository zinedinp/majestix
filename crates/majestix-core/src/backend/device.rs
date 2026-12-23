//! The device: makes resources and pipelines, and retires them.

use numerobis::elem::Pod;

use super::{Backend, Compute, Features, Graphics, Resource, Result, Slot, View};
use crate::desc::{
    BlockFormat, BufferDesc, BufferUsage, Filter, Format, LayoutEntry, Memory, PassDesc, Priority,
    SamplerDesc, TextureDesc, TextureUsage,
};
use crate::image::{Layout, Sink};

/// GPU memory for this process, summed over the device's own memory (not
/// host memory the GPU reaches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// Bytes still free for this process: what it may allocate before
    /// the driver evicts or fails.
    pub available: u64,
    /// Bytes in use, where the driver says: this process's (Vulkan's
    /// memory budget), or the whole GPU's (OpenGL's memory info).
    pub used: Option<u64>,
}

/// How indirect draws lie in their buffer. Vulkan and OpenGL take the
/// draws alone. Direct3D below shader model 6.8 doesn't tell a vertex
/// shader the draw's first vertex and instance (`SV_VertexID` and
/// `SV_InstanceID` count from 0), so each draw comes after a copy of the
/// two, which the backend hands the shader. The host writes the buffer (or
/// its shader does), so it asks [`Device::indirect_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct IndirectLayout {
    /// Bytes before each draw's arguments: 0, or 8 for its first vertex
    /// (the vertex offset of an indexed draw) and first instance.
    pub prefix: u32,
}

impl IndirectLayout {
    /// The draws alone.
    pub const PLAIN: Self = Self { prefix: 0 };
    /// Each after its first vertex and first instance.
    pub const WITH_BASES: Self = Self { prefix: 8 };

    /// Bytes from one draw to the next, packed: `VkDrawIndirectCommand`'s
    /// 16 and the prefix.
    #[must_use]
    pub const fn stride(self) -> u32 {
        self.prefix + 16
    }

    /// The same for indexed draws (`VkDrawIndexedIndirectCommand`, 20).
    #[must_use]
    pub const fn indexed_stride(self) -> u32 {
        self.prefix + 20
    }

    /// Appends an indexed draw's words to `out`.
    pub fn push_indexed(
        self,
        out: &mut Vec<u32>,
        (indices, instances): (u32, u32),
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        let base = vertex_offset.cast_unsigned();
        if self.prefix != 0 {
            out.extend([base, first_instance]);
        }
        out.extend([indices, instances, first_index, base, first_instance]);
    }

    /// Appends a draw's words to `out`.
    pub fn push(
        self,
        out: &mut Vec<u32>,
        (vertices, instances): (u32, u32),
        first_vertex: u32,
        first_instance: u32,
    ) {
        if self.prefix != 0 {
            out.extend([first_vertex, first_instance]);
        }
        out.extend([vertices, instances, first_vertex, first_instance]);
    }
}

/// What makes a backend's resources. Cheap to clone; every clone is the
/// same device.
pub trait Device<B: Backend>: Clone {
    fn features(&self) -> Features;

    /// How the draws of [`InPass::draw_indirect`](super::InPass::draw_indirect)
    /// and its kin lie in their buffer.
    fn indirect_layout(&self) -> IndirectLayout {
        IndirectLayout::PLAIN
    }

    /// Whether a shader may write what the CPU maps
    /// ([`create_mapped`](Self::create_mapped)). Direct3D 12 doesn't let it:
    /// a buffer both write is device memory there, the CPU's part copied in.
    fn shaders_write_mapped(&self) -> bool {
        true
    }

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

    /// Several graphics pipelines, one result each, in order. Where the
    /// driver compiles in parallel (OpenGL's `KHR_parallel_shader_compile`)
    /// every one starts before any is waited on: what loading a pack or a
    /// level should call. One by one by default.
    fn create_graphics_pipelines(&self, descs: &[Graphics<'_, B>]) -> Vec<Result<B::Pipeline, B>> {
        descs
            .iter()
            .map(|d| self.create_graphics_pipeline(d))
            .collect()
    }

    /// As [`create_graphics_pipelines`](Self::create_graphics_pipelines),
    /// for compute pipelines.
    fn create_compute_pipelines(&self, descs: &[Compute<'_, B>]) -> Vec<Result<B::Pipeline, B>> {
        descs
            .iter()
            .map(|d| self.create_compute_pipeline(d))
            .collect()
    }

    /// Turns on the cache pipelines are built with, seeded with `data`:
    /// what [`pipeline_cache_bytes`](Self::pipeline_cache_bytes) gave in an
    /// earlier run (empty the first time). Data of another driver, GPU or
    /// version is dropped, so a stale file costs the compiles only. Again
    /// later, it replaces the cache. Nothing where the backend keeps none.
    ///
    /// # Errors
    ///
    /// Out of memory.
    fn load_pipeline_cache(&self, data: &[u8]) -> Result<(), B> {
        let _ = data;
        Ok(())
    }

    /// What the cache holds now, for the host to save and hand to
    /// [`load_pipeline_cache`](Self::load_pipeline_cache) next run; empty
    /// before it, or where the backend keeps none.
    ///
    /// # Errors
    ///
    /// Out of memory; the device is lost.
    fn pipeline_cache_bytes(&self) -> Result<Vec<u8>, B> {
        Ok(Vec::new())
    }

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

    /// Records with `record` and submits it outside the frames, after
    /// `after` (whose writes it then sees), without waiting: on the
    /// device's first queue in Vulkan. The closure's `Err` calls it off:
    /// nothing is submitted, and the error comes back.
    ///
    /// # Errors
    ///
    /// The closure's error; out of memory; the device was lost.
    fn submit(
        &self,
        after: &[&B::Submission],
        record: impl FnOnce(&mut B::Recording<'_>) -> Result<(), B>,
    ) -> Result<B::Submission, B>;

    /// Copies `out.len()` `T`s from byte `offset` of `buffer`, as the GPU
    /// left them once `after` finished (waiting for it first). The
    /// submission makes its writes visible to the host with a barrier to
    /// [`Access::HOST_READ`](crate::desc::Access::HOST_READ) after them;
    /// `buffer` is in [`Memory::Readback`] (or another memory the CPU
    /// maps).
    ///
    /// # Errors
    ///
    /// The device was lost. A backend may refuse a stale buffer, or a
    /// range past it, with an error instead of panicking.
    fn read<T: Pod>(
        &self,
        after: &B::Submission,
        buffer: B::Buffer,
        offset: u64,
        out: &mut [T],
    ) -> Result<(), B>;

    /// Copies `data` to byte `offset` of `buffer` (in memory the CPU
    /// maps), for submissions made after; what one in flight reads of the
    /// range is the host's to keep apart.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    fn write<T: Pod>(&self, buffer: B::Buffer, offset: u64, data: &[T]) -> Result<(), B>;

    /// Frees what retired resources finished submissions no longer use,
    /// without waiting: what a host without a frame ring calls now and
    /// then. Nothing where the backend frees at once.
    fn collect(&self) {}

    /// The device memory left for this process, where the driver tells:
    /// what to size caches and streaming by. `None` where it doesn't.
    fn memory_budget(&self) -> Option<Budget> {
        None
    }

    /// Whether textures of the block-compressed `format` take `usage`
    /// here: what to load of an asset in several encodings. `false` by
    /// default.
    fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        let _ = (format, usage);
        false
    }

    /// The longest side a 2D texture may have. By default 2048, what
    /// OpenGL ES 3.0 grants at least; the backends tell theirs.
    fn max_texture_side(&self) -> u32 {
        2048
    }

    /// A texture for images of `layout`, of a texel or a block format;
    /// `Ok(None)` where the device doesn't take its format for `usage`
    /// (load another encoding). By default texel formats only, through
    /// [`create_texture`](Self::create_texture).
    ///
    /// # Errors
    ///
    /// As [`create_texture`](Self::create_texture).
    fn create_texture_for(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> Result<Option<B::Texture>, B> {
        match layout.texture_desc(usage) {
            Some(desc) if self.supports(desc.format, usage) => self
                .create_texture(&TextureDesc { priority, ..desc })
                .map(Some),
            _ => Ok(None),
        }
    }

    /// Uploads outside the frames: `len` bytes that `fill` writes straight
    /// into host memory a copy reads (at a multiple of `align`, which may
    /// be any), then `record` records with that buffer and offset, and
    /// it is submitted after `after`, without waiting. `fill`'s error
    /// calls it off: nothing is submitted.
    ///
    /// The default fills a `Vec`, writes it into an upload buffer of its
    /// own and retires that after the submission; the backends write in
    /// place, into their staging ring.
    ///
    /// # Errors
    ///
    /// What `fill` or `record` return; out of memory; the device was lost.
    fn upload_with<E: From<B::Error>>(
        &self,
        after: &[&B::Submission],
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
        record: impl FnOnce(&mut B::Recording<'_>, B::Buffer, u64) -> Result<(), B>,
    ) -> std::result::Result<B::Submission, E> {
        let _ = align;
        let size = usize::try_from(len).unwrap_or(usize::MAX);
        let mut bytes = vec![0; size];
        fill(&mut Sink::new(&mut bytes))?;
        let buffer = self.create_buffer(&BufferDesc {
            memory: Memory::Upload,
            ..BufferDesc::new(len.max(4), BufferUsage::COPY_SRC)
        })?;
        let submitted = self
            .write(buffer, 0, &bytes)
            .and_then(|()| self.submit(after, |rec| record(rec, buffer, 0)));
        // Freed once the submission is done.
        self.retire_buffer(buffer);
        Ok(submitted?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_follows_its_bases() {
        for layout in [IndirectLayout::PLAIN, IndirectLayout::WITH_BASES] {
            let mut words = Vec::new();
            layout.push_indexed(&mut words, (6, 2), 3, -4, 5);
            assert_eq!(words.len() * 4, layout.indexed_stride() as usize);
            let draw = &words[layout.prefix as usize / 4..];
            assert_eq!(draw, [6, 2, 3, (-4_i32).cast_unsigned(), 5]);
            words.clear();
            layout.push(&mut words, (3, 1), 7, 8);
            assert_eq!(words.len() * 4, layout.stride() as usize);
            assert_eq!(words[words.len() - 4..], [3, 1, 7, 8]);
        }
    }
}
