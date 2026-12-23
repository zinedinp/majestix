//! `majestix-core`'s device trait.

use std::time::Duration;

use majestix_core::backend::{
    self, Budget, Compute, Features, Graphics, IndirectLayout, Resource, Slot, Submission as _,
    View,
};
use majestix_core::desc::{
    BlockFormat, BufferDesc, BufferUsage, Filter, Format, LayoutEntry, Memory, PixelFormat,
    Priority, SamplerDesc, TextureDesc, TextureUsage,
};
use majestix_core::image::{Layout, Sink};
use numerobis::elem::{Pod, as_bytes};

use super::Device;
use crate::error::{Error, Result};
use crate::{
    Arena, BindSet, Buffer, Direct3D12, Frames, Mapped, Pipeline, Recording, Sampler, Staging,
    Submission, Target, TexelView, Texture,
};

type Outcome<T, E> = std::result::Result<T, E>;

impl Device {
    /// `bytes` bytes of `buffer` at `offset`, as the CPU has them mapped.
    fn mapped(&self, buffer: Buffer, offset: u64, bytes: usize) -> Result<*mut u8> {
        self.shared.try_check(buffer.id)?;
        let end = offset.checked_add(bytes as u64);
        if end.is_none_or(|end| end > buffer.size) {
            return Err(Error::Invalid("a range past the buffer"));
        }
        if buffer.mapped == 0 {
            return Err(Error::Invalid("a buffer the CPU doesn't map"));
        }
        let at = usize::try_from(offset).map_err(|_| Error::Invalid("a range past the buffer"))?;
        Ok(std::ptr::with_exposed_provenance_mut::<u8>(buffer.mapped).wrapping_add(at))
    }
}

impl backend::Device<Direct3D12> for Device {
    fn features(&self) -> Features {
        self.shared.features
    }

    fn indirect_layout(&self) -> IndirectLayout {
        self.shared.indirect_layout()
    }

    fn shaders_write_mapped(&self) -> bool {
        false
    }

    fn supports(&self, format: Format, usage: TextureUsage) -> bool {
        self.shared.formats.supports(format, usage)
    }

    fn can_blit(&self, format: Format, filter: Filter) -> bool {
        self.shared.formats.blits(format, filter)
    }

    fn can_filter(&self, format: Format) -> bool {
        self.shared.formats.filters(format)
    }

    fn can_blend(&self, format: Format) -> bool {
        self.shared.formats.blends(format)
    }

    fn name_pipeline(&self, pipeline: Pipeline, name: &str) {
        self.shared.check(pipeline.id, "pipeline");
        let name = windows::core::HSTRING::from(name);
        // SAFETY: a live pipeline's data; a terminated name.
        let _ = unsafe { pipeline.data.as_ref().raw.SetName(&name) };
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.make_buffer(desc)
    }

    fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        self.make_texture(desc)
    }

    fn create_texel_view(&self, buffer: Buffer, format: Format) -> Result<TexelView> {
        self.make_texel_view(buffer, format)
    }

    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        self.make_sampler(desc)
    }

    fn create_target(
        &self,
        colors: &[View<Direct3D12>],
        depth: Option<View<Direct3D12>>,
    ) -> Result<Target> {
        self.make_target(colors, depth)
    }

    fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<Direct3D12>)],
    ) -> Result<BindSet> {
        self.make_set(layout, resources)
    }

    fn create_graphics_pipeline(&self, desc: &Graphics<'_, Direct3D12>) -> Result<Pipeline> {
        self.make_graphics(desc)
    }

    fn create_compute_pipeline(&self, desc: &Compute<'_, Direct3D12>) -> Result<Pipeline> {
        self.make_compute(desc)
    }

    fn create_graphics_pipelines(
        &self,
        descs: &[Graphics<'_, Direct3D12>],
    ) -> Vec<Result<Pipeline>> {
        crate::pipeline::parallel(descs, |d| self.make_graphics(d))
    }

    fn create_compute_pipelines(&self, descs: &[Compute<'_, Direct3D12>]) -> Vec<Result<Pipeline>> {
        crate::pipeline::parallel(descs, |d| self.make_compute(d))
    }

    fn load_pipeline_cache(&self, data: &[u8]) -> Result<()> {
        self.open_library(data)
    }

    fn pipeline_cache_bytes(&self) -> Result<Vec<u8>> {
        self.library_bytes()
    }

    fn create_mapped<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::ring(self, frames, len, usage, Memory::Upload)
    }

    fn create_mapped_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::for_slot(self, slot, len, usage, Memory::Upload)
    }

    fn create_readback<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::ring(self, frames, len, usage, Memory::Readback)
    }

    fn create_readback_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::for_slot(self, slot, len, usage, Memory::Readback)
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
    ) -> Result<Arena<T>> {
        Arena::new(self, capacity, usage, memory, priority)
    }

    fn retire_buffer(&self, buffer: Buffer) {
        self.shared.retire(buffer.id);
    }

    fn retire_texture(&self, texture: Texture) {
        self.shared.retire(texture.id);
    }

    fn retire_texel_view(&self, view: TexelView) {
        self.shared.retire(view.id);
    }

    fn retire_sampler(&self, sampler: Sampler) {
        self.shared.retire(sampler.id);
    }

    fn retire_pipeline(&self, pipeline: Pipeline) {
        self.shared.retire(pipeline.id);
    }

    fn retire_target(&self, target: Target) {
        self.shared.retire(target.id);
    }

    fn retire_bind_set(&self, set: BindSet) {
        self.shared.retire(set.id);
    }

    fn is_live_set(&self, set: &BindSet) -> bool {
        self.shared.registry.is_live(set.id)
    }

    fn is_live_texture(&self, texture: Texture) -> bool {
        self.shared.registry.is_live(texture.id)
    }

    fn wait_idle(&self) -> Result<()> {
        self.shared.wait_idle()
    }

    fn submit(
        &self,
        after: &[&Submission],
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Submission> {
        self.submit_with(after, record)
    }

    fn read<T: Pod>(
        &self,
        after: &Submission,
        buffer: Buffer,
        offset: u64,
        out: &mut [T],
    ) -> Result<()> {
        let bytes = size_of_val(out);
        let from = self.mapped(buffer, offset, bytes)?;
        after.wait(Duration::MAX)?;
        // SAFETY: inside the buffer's mapping (checked), which lives while
        // the handle does; any bytes are a `T`.
        unsafe { from.copy_to_nonoverlapping(out.as_mut_ptr().cast(), bytes) };
        Ok(())
    }

    fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) -> Result<()> {
        let bytes = as_bytes(data);
        let to = self.mapped(buffer, offset, bytes.len())?;
        // SAFETY: as in `read`; written in order, as the memory is
        // write-combined.
        unsafe { to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        Ok(())
    }

    fn collect(&self) {
        self.shared.poll();
        self.shared.collect_done();
    }

    fn memory_budget(&self) -> Option<Budget> {
        let (budget, used) = self.shared.memory.budget()?;
        Some(Budget {
            available: budget.saturating_sub(used),
            used: Some(used),
        })
    }

    fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        const TAKEN: TextureUsage = TextureUsage::SAMPLED
            .with(TextureUsage::COPY_SRC)
            .with(TextureUsage::COPY_DST);
        TAKEN.contains(usage) && self.shared.formats.block(format)
    }

    fn max_texture_side(&self) -> u32 {
        // Every feature level from 11_0 on.
        16384
    }

    fn create_texture_for(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> Result<Option<Texture>> {
        if let Some(desc) = layout.texture_desc(usage) {
            return if self.supports(desc.format, usage) {
                self.make_texture(&TextureDesc { priority, ..desc })
                    .map(Some)
            } else {
                Ok(None)
            };
        }
        let PixelFormat::Block(block) = layout.format() else {
            return Ok(None);
        };
        let extent = layout.extent();
        let size = block.block();
        // The first mip in whole blocks, but where the device says else.
        let whole =
            extent.width.is_multiple_of(size.width) && extent.height.is_multiple_of(size.height);
        if !self.supports_block(block, usage) || !whole && !self.shared.paths.unaligned_blocks {
            return Ok(None);
        }
        let desc = TextureDesc {
            format: block.decoded(),
            extent,
            mips: layout.mips(),
            layers: layout.layers(),
            dimension: layout.dimension(),
            usage,
            priority,
        };
        self.make_blocks(block, &desc).map(Some)
    }

    fn upload_with<E: From<Error>>(
        &self,
        after: &[&Submission],
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Sink<'_>) -> Outcome<(), E>,
        record: impl FnOnce(&mut Recording<'_>, Buffer, u64) -> Result<()>,
    ) -> Outcome<Submission, E> {
        self.submit_staged(after, len, align, fill, record)
    }
}
