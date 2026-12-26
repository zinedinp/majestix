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
use numerobis::directx::modern::dxgi::SegmentGroup;
use numerobis::elem::{Pod, as_bytes};
use windows::Win32::Graphics::Direct3D11::ID3D11DeviceChild;
use windows::core::GUID;

use super::Device;
use crate::error::{Error, Result};
use crate::handle::{Home, Program};
use crate::{
    Arena, BindSet, Buffer, Direct3D11, Frames, Mapped, Pipeline, Recording, Sampler, Staging,
    Submission, Target, TexelView, Texture,
};

type Outcome<T, E> = std::result::Result<T, E>;

/// `D3D_DEBUG_OBJECT_NAME`'s id (`WKPDID_D3DDebugObjectName`).
const NAME: GUID = GUID::from_u128(0x429b_8c22_9188_4b0c_8742_acb0_bf85_c200);

/// `bytes` bytes of `buffer` at `offset`, of memory the CPU reaches.
fn on_cpu(buffer: &Buffer, offset: u64, bytes: usize) -> Result<()> {
    let end = offset.checked_add(bytes as u64);
    if end.is_none_or(|end| end > buffer.size) {
        return Err(Error::Invalid("a range past the buffer"));
    }
    if buffer.data().home == Home::Device {
        return Err(Error::Invalid("a buffer the CPU doesn't map"));
    }
    Ok(())
}

impl backend::Device<Direct3D11> for Device {
    fn features(&self) -> Features {
        self.shared.features
    }

    fn indirect_layout(&self) -> IndirectLayout {
        // `SV_VertexID` and `SV_InstanceID` count from 0.
        IndirectLayout::WITH_BASES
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
        let name_of = |object: &ID3D11DeviceChild| {
            let len = u32::try_from(name.len()).unwrap_or(0);
            // SAFETY: a live object, `len` bytes it copies.
            let _ = unsafe { object.SetPrivateData(&NAME, len, Some(name.as_ptr().cast())) };
        };
        match &pipeline.data().program {
            Program::Graphics(drawing) => {
                name_of(&drawing.vertex);
                if let Some(fragment) = &drawing.fragment {
                    name_of(fragment);
                }
            }
            Program::Compute(shader) => name_of(shader),
        }
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.shared.make_buffer(desc)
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
        colors: &[View<Direct3D11>],
        depth: Option<View<Direct3D11>>,
    ) -> Result<Target> {
        self.make_target(colors, depth)
    }

    fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<Direct3D11>)],
    ) -> Result<BindSet> {
        self.make_set(layout, resources)
    }

    fn create_graphics_pipeline(&self, desc: &Graphics<'_, Direct3D11>) -> Result<Pipeline> {
        self.make_pipeline(desc, crate::pipeline::graphics)
    }

    fn create_compute_pipeline(&self, desc: &Compute<'_, Direct3D11>) -> Result<Pipeline> {
        self.make_pipeline(desc, crate::pipeline::compute)
    }

    fn create_graphics_pipelines(
        &self,
        descs: &[Graphics<'_, Direct3D11>],
    ) -> Vec<Result<Pipeline>> {
        self.make_all(descs, crate::pipeline::graphics)
    }

    fn create_compute_pipelines(&self, descs: &[Compute<'_, Direct3D11>]) -> Vec<Result<Pipeline>> {
        self.make_all(descs, crate::pipeline::compute)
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

    fn create_staging(&self, _: &Frames, keep: usize, min: usize) -> Staging {
        Staging::new(self, keep, min)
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
        let s = &*self.shared;
        s.try_check(buffer.id)?;
        on_cpu(&buffer, offset, bytes)?;
        after.wait(Duration::MAX)?;
        if bytes == 0 {
            return Ok(());
        }
        let from = s.bytes(buffer.data(), offset, bytes as u64)?;
        // SAFETY: as many bytes of it; any are a `T`.
        unsafe {
            from.as_ptr()
                .copy_to_nonoverlapping(out.as_mut_ptr().cast(), bytes);
        }
        Ok(())
    }

    fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) -> Result<()> {
        let bytes = as_bytes(data);
        let s = &*self.shared;
        s.alive()?;
        s.try_check(buffer.id)?;
        on_cpu(&buffer, offset, bytes.len())?;
        // SAFETY: inside the buffer (checked), from memory of the caller's.
        unsafe { s.put(buffer.data(), offset, bytes.as_ptr(), bytes.len() as u64) }
    }

    fn collect(&self) {
        self.shared.poll();
    }

    fn memory_budget(&self) -> Option<Budget> {
        let memory = self.shared.adapter.video_memory(SegmentGroup::Local)?;
        Some(Budget {
            available: memory.budget.saturating_sub(memory.current_usage),
            used: Some(memory.current_usage),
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
        // The first mip is whole blocks.
        let whole =
            extent.width.is_multiple_of(size.width) && extent.height.is_multiple_of(size.height);
        if !self.supports_block(block, usage) || !whole {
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
