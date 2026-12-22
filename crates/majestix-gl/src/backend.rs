//! The backend traits of `majestix-core`, on this crate's types: what a
//! renderer generic over its backend calls. Each method is the inherent
//! one of the same name.

use majestix_core::arena::Range;
use majestix_core::backend::{self as b, Backend, Barrier, Features, Slot};
use majestix_core::desc::{
    Access, BlockFormat, BufferCopy, BufferDesc, BufferUsage, Class, ClearValue, Extent, Filter,
    Format, IndexType, LayoutEntry, Memory, PassDesc, Priority, Rect, Region, SamplerDesc,
    TextureDesc, TextureUsage, Transition, Viewport,
};
use majestix_core::image::Sink;
use numerobis::elem::Pod;
use numerobis::gl::{Api, Capability};

use crate::command::{InPass, Recorded, Recording};
use crate::handle::{Buffer, Pipeline, Sampler, TexelView, Texture};
use crate::present::{Acquired, Presenter};
use crate::render::{BindSet, Compute, Graphics, Resource, Target, View};
use crate::sync::{Arena, Frame, Frames, Mapped, Staging, Submission, Write};
use crate::{Device, Error};

/// OpenGL 3.3+ and OpenGL ES 3.0+.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenGl {}

impl Backend for OpenGl {
    const API: b::Api = b::Api::OpenGl;
    type Error = Error;
    type Device = Device;
    type Buffer = Buffer;
    type Texture = Texture;
    type TexelView = TexelView;
    type Sampler = Sampler;
    type Pipeline = Pipeline;
    type BindSet = BindSet;
    type Target = Target;
    type ShaderCode = str;
    type Frames = Frames;
    type Frame<'a> = Frame<'a>;
    type Recording<'a> = Recording<'a>;
    type InPass<'r, 'a>
        = InPass<'r, 'a>
    where
        'a: 'r;
    type Recorded = Recorded;
    type Mapped<T: Pod> = Mapped<T>;
    type Staging = Staging;
    type Arena<T: Pod> = Arena<T>;
    type Presenter = Presenter;
    type Acquired = Acquired;
    type Submission = Submission;
}

impl b::Buffer for Buffer {
    fn size(&self) -> u64 {
        self.size
    }

    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

impl b::Texture for Texture {
    fn format(&self) -> Format {
        self.format
    }

    fn extent(&self) -> Extent {
        self.extent
    }

    fn mips(&self) -> u32 {
        self.mips
    }

    fn layers(&self) -> u32 {
        self.layers
    }

    fn usage(&self) -> TextureUsage {
        self.usage
    }

    fn block_format(&self) -> Option<BlockFormat> {
        self.block
    }
}

impl Device {
    /// What the context does beyond the floor.
    #[must_use]
    pub fn features(&self) -> Features {
        let mut f = Features::NONE;
        let mut set = |flag, on: bool| {
            if on {
                f |= flag;
            }
        };
        set(
            Features::COMPUTE,
            self.has(Capability::ComputeShader) && self.has(Capability::StorageBuffer),
        );
        set(
            Features::STORAGE_IN_VERTEX,
            self.has(Capability::StorageInVertex),
        );
        set(Features::DRAW_INDIRECT, self.has(Capability::DrawIndirect));
        // A multi-draw's first instances reach the shaders only through
        // `gl_BaseInstance`: the uniform emulating it holds one per call.
        set(
            Features::MULTI_DRAW_INDIRECT,
            self.has(Capability::MultiDrawIndirect)
                && self.has(Capability::BaseInstance)
                && self.has(Capability::ShaderDrawParameters),
        );
        set(
            Features::INDIRECT_COUNT,
            self.has(Capability::IndirectCount),
        );
        set(Features::TEXEL_BUFFER, self.has(Capability::TextureBuffer));
        set(
            Features::STORAGE_TEXTURE,
            self.has(Capability::ImageLoadStore),
        );
        for (capability, feature) in [
            (Capability::ImageInVertex, Features::STORES_IN_VERTEX),
            (Capability::ImageInFragment, Features::STORES_IN_FRAGMENT),
            (
                Capability::ImageExtendedFormats,
                Features::STORAGE_TEXTURE_EXTENDED_FORMATS,
            ),
            (
                Capability::ImageWriteWithoutFormat,
                Features::STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT,
            ),
            (
                Capability::ImageReadWithoutFormat,
                Features::STORAGE_TEXTURE_READ_WITHOUT_FORMAT,
            ),
        ] {
            set(feature, self.has(capability));
        }
        set(Features::DEPTH_ZERO_TO_ONE, self.depth_zero_to_one());
        let c = self.compression();
        let storage = self.has(Capability::TextureStorage);
        set(Features::TEXTURE_BC, storage && c.s3tc && c.rgtc && c.bptc);
        set(Features::TEXTURE_ETC2, storage && c.etc2);
        set(Features::TEXTURE_ASTC_LDR, storage && c.astc);
        f
    }

    /// Whether textures of `format` can be blitted into each other with
    /// `filter`: depth and colour that can be drawn into, linearly only
    /// between normalised or float colour.
    #[must_use]
    pub fn can_blit(&self, format: Format, filter: Filter) -> bool {
        match format.class() {
            Class::Depth | Class::DepthStencil => filter == Filter::Nearest,
            Class::Uint | Class::Sint => {
                filter == Filter::Nearest && self.supports(format, TextureUsage::COLOR_TARGET)
            }
            Class::Float => self.supports(format, TextureUsage::COLOR_TARGET),
        }
    }

    /// Whether textures of `format` sample linearly: not integers, nor
    /// 32-bit floats and depth on GLES 3.0.
    #[must_use]
    pub fn can_filter(&self, format: Format) -> bool {
        let es = self.plan().offer.info.version.api == Api::Es;
        let float32 = matches!(
            format,
            Format::R32Sfloat | Format::Rg32Sfloat | Format::Rgb32Sfloat | Format::Rgba32Sfloat
        );
        !format.is_integer()
            && !(es && (float32 || format.is_depth()))
            && self.supports(format, TextureUsage::SAMPLED)
    }

    /// Whether drawing into `format` blends: colour that can be drawn into
    /// and isn't read as integers.
    #[must_use]
    pub fn can_blend(&self, format: Format) -> bool {
        !format.is_integer() && self.supports(format, TextureUsage::COLOR_TARGET)
    }

    /// Whether `format` can be drawn into: what GL 3.3 and GLES 3.0 require
    /// of every driver (GLES draws into floats only with an extension).
    fn renderable(format: Format, es: bool) -> bool {
        use Format as F;
        match format {
            F::R16Sfloat
            | F::Rg16Sfloat
            | F::Rgba16Sfloat
            | F::R32Sfloat
            | F::Rg32Sfloat
            | F::Rgba32Sfloat
            | F::B10g11r11Ufloat
            | F::R16Unorm
            | F::Rg16Unorm
            | F::Rgba16Unorm => !es,
            F::Rgb8Unorm | F::R4g4b4a4Unorm => es,
            F::R8Snorm
            | F::Rg8Snorm
            | F::Rgb8Snorm
            | F::Rgba8Snorm
            | F::R16Snorm
            | F::Rg16Snorm
            | F::Rgb16Snorm
            | F::Rgba16Snorm
            | F::Rgb16Unorm
            | F::Rgb16Sfloat
            | F::Rgb32Uint
            | F::Rgb32Sint
            | F::Rgb32Sfloat
            | F::E5b9g9r9Ufloat
            | F::A1r5g5b5Unorm => false,
            _ => true,
        }
    }

    /// Whether GLES 3.0 has `format` at all: not the 16-bit normalised
    /// ones, nor GL's `RGB5_A1` layout.
    fn in_es(format: Format) -> bool {
        use Format as F;
        !matches!(
            format,
            F::R16Unorm
                | F::Rg16Unorm
                | F::Rgb16Unorm
                | F::Rgba16Unorm
                | F::R16Snorm
                | F::Rg16Snorm
                | F::Rgb16Snorm
                | F::Rgba16Snorm
                | F::A1r5g5b5Unorm
        )
    }

    /// Whether textures of `format` can be made for `usage`: what GL 3.3
    /// and GLES 3.0 require of every driver.
    #[must_use]
    pub fn supports(&self, format: Format, usage: TextureUsage) -> bool {
        let es = self.plan().offer.info.version.api == Api::Es;
        let depth = format.is_depth();
        if usage.contains(TextureUsage::DEPTH_TARGET) && !depth {
            return false;
        }
        if depth {
            return !usage.intersects(TextureUsage::COLOR_TARGET.with(TextureUsage::STORAGE));
        }
        if es && !Self::in_es(format) {
            return false;
        }
        if usage.contains(TextureUsage::COLOR_TARGET) && !Self::renderable(format, es) {
            return false;
        }
        if usage.contains(TextureUsage::STORAGE) {
            let image = matches!(
                format,
                Format::R32Uint
                    | Format::R32Sfloat
                    | Format::Rg32Uint
                    | Format::Rg32Sfloat
                    | Format::Rgba8Unorm
                    | Format::Rgba8Uint
                    | Format::Rgba16Sfloat
                    | Format::Rgba32Uint
                    | Format::Rgba32Sfloat
            );
            if !image || !self.has(Capability::ImageLoadStore) {
                return false;
            }
        }
        true
    }
}

impl b::Device<OpenGl> for Device {
    fn features(&self) -> Features {
        Self::features(self)
    }

    fn supports(&self, format: Format, usage: TextureUsage) -> bool {
        Self::supports(self, format, usage)
    }

    fn can_blit(&self, format: Format, filter: Filter) -> bool {
        Self::can_blit(self, format, filter)
    }

    fn can_filter(&self, format: Format) -> bool {
        Self::can_filter(self, format)
    }

    fn can_blend(&self, format: Format) -> bool {
        Self::can_blend(self, format)
    }

    fn create_buffer(&self, desc: &BufferDesc) -> crate::Result<Buffer> {
        Self::create_buffer(self, desc)
    }

    fn create_texture(&self, desc: &TextureDesc) -> crate::Result<Texture> {
        Self::create_texture(self, desc)
    }

    fn create_texel_view(&self, buffer: Buffer, format: Format) -> crate::Result<TexelView> {
        Self::create_texel_view(self, buffer, format)
    }

    fn create_sampler(&self, desc: &SamplerDesc) -> crate::Result<Sampler> {
        Self::create_sampler(self, desc)
    }

    fn create_target(&self, colors: &[View], depth: Option<View>) -> crate::Result<Target> {
        Self::create_target(self, colors, depth)
    }

    fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource)],
    ) -> crate::Result<BindSet> {
        Ok(Self::create_bind_set(self, layout, resources))
    }

    fn create_graphics_pipeline(&self, desc: &Graphics<'_>) -> crate::Result<Pipeline> {
        Self::create_graphics_pipeline(self, desc)
    }

    fn create_compute_pipeline(&self, desc: &Compute<'_>) -> crate::Result<Pipeline> {
        Self::create_compute_pipeline(self, desc)
    }

    fn create_graphics_pipelines(&self, descs: &[Graphics<'_>]) -> Vec<crate::Result<Pipeline>> {
        let mut batch = crate::render::PipelineBatch::new(self);
        for desc in descs {
            batch.add_graphics(desc);
        }
        batch.finish()
    }

    fn create_compute_pipelines(&self, descs: &[Compute<'_>]) -> Vec<crate::Result<Pipeline>> {
        let mut batch = crate::render::PipelineBatch::new(self);
        for desc in descs {
            batch.add_compute(desc);
        }
        batch.finish()
    }

    fn load_pipeline_cache(&self, data: &[u8]) -> crate::Result<()> {
        Self::load_program_cache(self, data);
        Ok(())
    }

    fn pipeline_cache_bytes(&self) -> crate::Result<Vec<u8>> {
        Ok(Self::program_cache_bytes(self))
    }

    fn create_mapped<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> crate::Result<Mapped<T>> {
        Mapped::new(self, frames, len, usage)
    }

    fn create_mapped_for<T: Pod>(
        &self,
        slot: majestix_core::backend::Slot,
        len: usize,
        usage: BufferUsage,
    ) -> crate::Result<Mapped<T>> {
        Mapped::for_slot(self, slot, len, usage)
    }

    fn create_readback<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> crate::Result<Mapped<T>> {
        Mapped::readback(self, frames, len, usage)
    }

    fn create_readback_for<T: Pod>(
        &self,
        slot: majestix_core::backend::Slot,
        len: usize,
        usage: BufferUsage,
    ) -> crate::Result<Mapped<T>> {
        Mapped::readback_for_slot(self, slot, len, usage)
    }

    fn create_staging(&self, frames: &Frames, keep: usize, min: usize) -> Staging {
        Staging::new(self, frames, keep, min)
    }

    fn create_arena<T: Pod>(
        &self,
        capacity: u32,
        usage: BufferUsage,
        memory: Memory,
        priority: Priority,
    ) -> crate::Result<Arena<T>> {
        Arena::new(self, capacity, usage, memory, priority)
    }

    fn retire_buffer(&self, buffer: Buffer) {
        self.retire(buffer);
    }

    fn retire_texture(&self, texture: Texture) {
        self.retire(texture);
    }

    fn retire_texel_view(&self, view: TexelView) {
        self.retire(view);
    }

    fn retire_sampler(&self, sampler: Sampler) {
        self.retire(sampler);
    }

    fn retire_pipeline(&self, pipeline: Pipeline) {
        self.retire(pipeline);
    }

    fn retire_target(&self, target: Target) {
        self.retire(target);
    }

    fn retire_bind_set(&self, set: BindSet) {
        drop(set);
    }

    fn is_live_set(&self, set: &BindSet) -> bool {
        set.entries.iter().all(|(_, resource)| match *resource {
            Resource::Uniform { buffer, .. }
            | Resource::UniformDynamic { buffer, .. }
            | Resource::Storage { buffer, .. } => self.is_live(buffer),
            Resource::Sampled { texture, sampler } => {
                self.is_live(texture) && self.is_live(sampler)
            }
            Resource::Texels(view) => self.is_live(view),
            Resource::Image { texture, .. } => self.is_live(texture),
        })
    }

    fn is_live_texture(&self, texture: Texture) -> bool {
        self.is_live(texture)
    }

    fn wait_idle(&self) -> crate::Result<()> {
        // SAFETY: plain call on the current context.
        unsafe { glow::HasContext::finish(self.gl()) };
        Ok(())
    }

    fn submit(
        &self,
        after: &[&Submission],
        record: impl FnOnce(&mut Recording<'_>) -> crate::Result<()>,
    ) -> crate::Result<Submission> {
        Self::submit(self, after, record)
    }

    fn read<T: Pod>(
        &self,
        after: &Submission,
        buffer: Buffer,
        offset: u64,
        out: &mut [T],
    ) -> crate::Result<()> {
        Self::read(self, after, buffer, offset, out)
    }

    fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) -> crate::Result<()> {
        Self::write(self, buffer, offset, data);
        Ok(())
    }

    fn memory_budget(&self) -> Option<b::Budget> {
        Self::memory_budget(self)
    }

    fn max_texture_side(&self) -> u32 {
        self.limits().texture_size
    }

    fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        Self::supports_block(self, format, usage)
    }

    fn create_texture_for(
        &self,
        layout: &majestix_core::image::Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> crate::Result<Option<Texture>> {
        Self::create_texture_for(self, layout, usage, priority)
    }

    /// Into an upload buffer of its own, mapped (no copy first), retired
    /// after the submission.
    fn upload_with<E: From<Error>>(
        &self,
        after: &[&Submission],
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Sink<'_>) -> Result<(), E>,
        record: impl FnOnce(&mut Recording<'_>, Buffer, u64) -> crate::Result<()>,
    ) -> Result<Submission, E> {
        let _ = align;
        let size =
            usize::try_from(len).map_err(|_| Error::Create(format!("an upload of {len} bytes")))?;
        let buffer = Self::create_buffer(
            self,
            &BufferDesc {
                memory: Memory::Upload,
                ..BufferDesc::new(len.max(4), BufferUsage::COPY_SRC)
            },
        )?;
        // SAFETY: a new buffer, which no command reads yet; upload memory
        // maps for writes.
        let filled = unsafe { self.write_unsynchronized_with(buffer, 0, size, fill) };
        let submitted = filled.map(|()| Self::submit(self, after, |rec| record(rec, buffer, 0)));
        self.retire(buffer);
        Ok(submitted??)
    }
}

impl b::Submission<OpenGl> for Submission {
    fn wait(&self, timeout: std::time::Duration) -> crate::Result<bool> {
        Self::wait(self, timeout)
    }

    fn is_done(&self) -> crate::Result<bool> {
        Self::is_done(self)
    }
}

/// [`b::Commands`] for a recording and a pass, through their `Commands`.
macro_rules! commands {
    ($($t:ty),*) => {$(
        impl b::Commands<OpenGl> for $t {
            fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
                crate::Commands::push_constants(&mut **self, offset, bytes);
            }

            fn set_viewport(&mut self, viewport: &Viewport) {
                crate::Commands::set_viewport(&mut **self, viewport);
            }

            fn set_scissor(&mut self, rect: &Rect) {
                crate::Commands::set_scissor(&mut **self, rect);
            }

            fn bind_set(&mut self, index: u32, set: &BindSet, dynamic_offsets: &[u32]) {
                crate::Commands::bind_set(&mut **self, index, set, dynamic_offsets);
            }

            fn begin_label(&mut self, name: &str) {
                crate::Commands::begin_label(&mut **self, name);
            }

            fn end_label(&mut self) {
                crate::Commands::end_label(&mut **self);
            }
        }
    )*};
}

commands!(Recording<'_>, InPass<'_, '_>);

impl<'a> b::Recording<'a, OpenGl> for Recording<'a> {
    fn begin_pass<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a>
    where
        'a: 'r,
    {
        Self::begin_pass(self, target, desc)
    }

    fn barrier(&mut self, barriers: &[Barrier<OpenGl>]) {
        let transitions: Vec<Transition> = barriers.iter().map(Barrier::transition).collect();
        Self::barrier(self, &transitions);
    }

    fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        Self::copy_buffer(self, src, dst, regions);
    }

    fn update_buffer(&mut self, dst: Buffer, offset: u64, bytes: &[u8]) {
        Self::update_buffer(self, dst, offset, bytes);
    }

    fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, value: u32) {
        Self::fill_buffer(self, dst, offset, size, value);
    }

    fn copy_buffer_to_texture(&mut self, src: Buffer, offset: u64, dst: Texture, region: Region) {
        Self::copy_buffer_to_texture(self, src, offset, dst, region);
    }

    fn copy_texture_to_buffer(&mut self, src: Texture, region: Region, dst: Buffer, offset: u64) {
        Self::copy_texture_to_buffer(self, src, region, dst, offset);
    }

    fn copy_texture(&mut self, src: Texture, src_region: Region, dst: Texture, dst_region: Region) {
        Self::copy_texture(self, src, src_region, dst, dst_region);
    }

    fn blit_texture(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
        filter: Filter,
    ) {
        Self::blit_texture(self, src, src_region, dst, dst_region, filter);
    }

    fn clear_texture(&mut self, texture: Texture, value: ClearValue) {
        Self::clear_texture(self, texture, value);
    }

    fn generate_mips(&mut self, texture: Texture, before: Access, _after: Access) {
        Self::barrier(self, &[Transition::new(before, Access::SAMPLED_READ)]);
        Self::generate_mips(self, texture);
    }

    fn bind_compute_pipeline(&mut self, pipeline: Pipeline) {
        Self::bind_compute_pipeline(self, pipeline);
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        Self::dispatch(self, x, y, z);
    }

    fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        Self::dispatch_indirect(self, buffer, offset);
    }

    fn finish(self) -> crate::Result<Recorded> {
        Self::finish(self)
    }
}

impl<'r, 'a: 'r> b::InPass<'r, 'a, OpenGl> for InPass<'r, 'a> {
    fn bind_pipeline(&mut self, pipeline: Pipeline) {
        Self::bind_pipeline(self, pipeline);
    }

    fn clear_depth(&mut self, depth: f32) {
        Self::clear_depth(self, depth);
    }

    fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        Self::bind_vertex_buffers(self, first, buffers);
    }

    fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        Self::bind_index_buffer(self, buffer, offset, ty);
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        Self::draw(self, vertices, instances, first_vertex, first_instance);
    }

    fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        Self::draw_indexed(
            self,
            indices,
            instances,
            first_index,
            vertex_offset,
            first_instance,
        );
    }

    fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        Self::draw_indirect(self, buffer, offset, count, stride);
    }

    fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        Self::draw_indexed_indirect(self, buffer, offset, count, stride);
    }

    fn draw_indexed_indirect_count(
        &mut self,
        buffer: Buffer,
        offset: u64,
        counts: Buffer,
        count_offset: u64,
        max: u32,
        stride: u32,
    ) {
        Self::draw_indexed_indirect_count(self, buffer, offset, counts, count_offset, max, stride);
    }

    fn end(self) -> &'r mut Recording<'a> {
        Self::end(self)
    }
}

impl b::Frames<OpenGl> for Frames {
    fn count(&self) -> u32 {
        Self::count(self)
    }

    fn begin(&mut self) -> crate::Result<Frame<'_>> {
        Self::begin(self)
    }
}

impl<'a> b::Frame<'a, OpenGl> for Frame<'a> {
    fn number(&self) -> u64 {
        Self::number(self)
    }

    fn slot(&self) -> Slot {
        Self::slot(self)
    }

    fn record(&self) -> crate::Result<Recording<'_>> {
        Ok(Self::record(self))
    }

    fn submit(self, recorded: Recorded) -> crate::Result<()> {
        Self::submit(self, recorded)
    }

    fn after(&self, earlier: &Submission) -> crate::Result<()> {
        Self::after(self, earlier);
        Ok(())
    }
}

impl<T: Pod> b::Mapped<T, OpenGl> for Mapped<T> {
    type Write<'f>
        = Write<'f, T>
    where
        Self: 'f;
    type Read<'f>
        = &'f [T]
    where
        Self: 'f;

    fn write<'f>(&'f mut self, frame: &'f Frame<'_>) -> Write<'f, T> {
        Self::write(self, frame)
    }

    fn read<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f [T] {
        Self::read(self, frame)
    }

    fn buffer(&self) -> Buffer {
        Self::buffer(self)
    }

    fn offset(&self, slot: Slot) -> u64 {
        Self::offset(self, slot)
    }

    fn len(&self) -> usize {
        Self::len(self)
    }
}

impl b::Staging<OpenGl> for Staging {
    fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> crate::Result<()> {
        Self::prepare(self, frame, bytes)
    }

    fn remaining(&self, frame: &Frame<'_>) -> usize {
        Self::remaining(self, frame)
    }

    fn push(&mut self, frame: &Frame<'_>, bytes: &[u8], align: usize) -> Option<(Buffer, u64)> {
        Self::push(self, frame, bytes, align)
    }

    fn push_with<E>(
        &mut self,
        frame: &Frame<'_>,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> Result<(), E>,
    ) -> Result<Option<(Buffer, u64)>, E> {
        Self::push_with(self, frame, len, align, fill)
    }
}

/// Written in place: nothing is ever queued, so nothing is recorded.
impl<T: Pod> b::Arena<T, OpenGl> for Arena<T> {
    fn buffer(&self) -> Buffer {
        Self::buffer(self)
    }

    fn capacity(&self) -> u32 {
        Self::capacity(self)
    }

    fn is_mapped(&self) -> bool {
        true
    }

    fn free_len(&self) -> u32 {
        Self::free_len(self)
    }

    fn is_unused(&mut self) -> bool {
        Self::is_unused(self)
    }

    fn alloc(&mut self, data: &[T]) -> Option<Range> {
        Self::alloc(self, data)
    }

    fn free(&mut self, range: Range) {
        Self::free(self, range);
    }

    fn pending_bytes(&self) -> usize {
        0
    }

    fn record(&mut self, _: &Frame<'_>, _: &mut Recording<'_>, _: &mut Staging) -> bool {
        false
    }

    fn submitted(&mut self) {}
}

impl b::Acquired<OpenGl> for Acquired {
    fn texture(&self) -> Texture {
        Self::texture(self)
    }

    fn extent(&self) -> Extent {
        Self::extent(self)
    }

    fn index(&self) -> u32 {
        0
    }
}

impl b::Presenter<OpenGl> for Presenter {
    fn acquire(&mut self, frame: &Frame<'_>, window: Extent) -> crate::Result<Option<Acquired>> {
        Self::acquire(self, frame, window)
    }

    fn textures(&self) -> Vec<Texture> {
        self.texture().into_iter().collect()
    }

    fn submit(
        &mut self,
        frame: Frame<'_>,
        recorded: Recorded,
        acquired: &Acquired,
    ) -> crate::Result<()> {
        Self::submit(self, frame, recorded, acquired)
    }

    fn show(&mut self, acquired: Acquired) -> crate::Result<()> {
        Self::show(self, acquired)
    }

    fn present(
        &mut self,
        frame: Frame<'_>,
        recorded: Recorded,
        acquired: Acquired,
    ) -> crate::Result<()> {
        Self::present(self, frame, recorded, acquired)
    }

    fn invalidate(&mut self) {}

    fn set_pacing(&mut self, pacing: b::Pacing) -> crate::Result<bool> {
        Self::set_pacing(self, pacing)
    }
}
