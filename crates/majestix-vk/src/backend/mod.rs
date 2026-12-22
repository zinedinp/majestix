//! The backend traits of `majestix-core` on this crate's types, for a
//! renderer generic over its backend ([`Vulkan`]).
//!
//! What the traits need beyond the layer's own calls:
//!
//! - [`Texture`]: an image with its view; views of single mips and layers
//!   are made once and go with it.
//! - [`RenderTarget`]: the views a pass draws into, with a render pass (or
//!   rendering info) per load and store combination.
//! - Set and pipeline layouts made once per shape and kept by the device;
//!   pipelines remember theirs, and a recording binds sets and push
//!   constants for the pipeline bound last.
//! - Barriers from usage transitions (`convert`): stages, accesses and
//!   layouts per use.
//! - `convert`: the neutral descriptions as Vulkan values.

use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;
use majestix_core::arena::Range;
use majestix_core::backend::{self as b, Backend, Barrier, Features, Slot, View};
use majestix_core::desc::{
    Access, BlockFormat, BufferCopy, BufferDesc, BufferUsage, ClearValue, Extent, Family, Filter,
    Format, IndexType, LayoutEntry, Memory, PassDesc, Priority, Rect, Region, SamplerDesc,
    TextureDesc, TextureUsage, Transition, Viewport,
};
use majestix_core::image::Sink;
use majestix_core::{Id, Small, Spirv};
use numerobis::elem::Pod;
use numerobis::vulkan::Capability;

use crate::Barriers;
use crate::base::handle::{
    Buffer, DescriptorSet, ImageView, Pipeline, PipelineLayout, Sampler, TexelView,
};
use crate::command::{InPass, Recorded, Recording};
use crate::device::{Device, Submission, SubmitSync};
use crate::error::{Error, Result};
use crate::memory::{Arena, Mapped, MemoryUse, Staging};
use crate::present::{Acquired, Presenter};
use crate::sync::{BufferBarrier, Frame, Frames, ImageBarrier, MemoryBarrier};
pub use pipeline::STAGES;

pub mod convert;
mod pipeline;
mod target;
mod texture;

pub use target::RenderTarget;
pub use texture::Texture;

/// Vulkan 1.0 and newer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vulkan {}

/// A pipeline layout's shape: its sets' layouts and push constant bytes.
type LayoutKey = (Vec<Vec<LayoutEntry>>, u32);

/// An image's mip, and layer (`None` for all of them).
type SubviewKey = (Id, u32, Option<u32>);

/// What the device makes once for the backend traits and keeps.
#[derive(Default)]
pub(crate) struct Caches {
    pub set_layouts: Mutex<HashMap<Vec<LayoutEntry>, crate::DescriptorSetLayout>>,
    pub pipeline_layouts: Mutex<HashMap<LayoutKey, PipelineLayout>>,
    pub subviews: Mutex<HashMap<SubviewKey, ImageView>>,
    /// What neutral pipelines are built with ([`Device::set_pipeline_cache`]).
    pub pipeline_cache: Mutex<Option<crate::PipelineCache>>,
}

impl Backend for Vulkan {
    const API: b::Api = b::Api::Vulkan;
    type Error = Error;
    type Device = Device;
    type Buffer = Buffer;
    type Texture = Texture;
    type TexelView = TexelView;
    type Sampler = Sampler;
    type Pipeline = Pipeline;
    type BindSet = DescriptorSet;
    type Target = RenderTarget;
    type ShaderCode = Spirv<'static>;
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
        let v = self.usage;
        let table = [
            (vk::BufferUsageFlags::VERTEX_BUFFER, BufferUsage::VERTEX),
            (vk::BufferUsageFlags::INDEX_BUFFER, BufferUsage::INDEX),
            (vk::BufferUsageFlags::UNIFORM_BUFFER, BufferUsage::UNIFORM),
            (vk::BufferUsageFlags::STORAGE_BUFFER, BufferUsage::STORAGE),
            (vk::BufferUsageFlags::INDIRECT_BUFFER, BufferUsage::INDIRECT),
            (
                vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
                BufferUsage::TEXEL,
            ),
            (vk::BufferUsageFlags::TRANSFER_SRC, BufferUsage::COPY_SRC),
            (vk::BufferUsageFlags::TRANSFER_DST, BufferUsage::COPY_DST),
        ];
        table
            .iter()
            .filter(|(f, _)| v.contains(*f))
            .fold(BufferUsage::NONE, |acc, &(_, u)| acc | u)
    }
}

impl b::Texture for Texture {
    fn format(&self) -> Format {
        self.format
    }

    fn extent(&self) -> Extent {
        Self::extent(self)
    }

    fn mips(&self) -> u32 {
        self.image.mips()
    }

    fn layers(&self) -> u32 {
        self.image.layers()
    }

    fn usage(&self) -> TextureUsage {
        self.usage
    }

    fn block_format(&self) -> Option<BlockFormat> {
        self.block
    }
}

impl Device {
    /// What the device does beyond the backend traits' floor.
    #[must_use]
    pub fn features(&self) -> Features {
        let mut f = Features::COMPUTE
            | Features::STORAGE_IN_VERTEX
            | Features::DRAW_INDIRECT
            | Features::TEXEL_BUFFER
            | Features::STORAGE_TEXTURE
            | Features::DEPTH_ZERO_TO_ONE;
        if self.plan().has(Capability::MultiDrawIndirect) {
            f |= Features::MULTI_DRAW_INDIRECT;
        }
        if self.has_draw_indirect_count() {
            f |= Features::INDIRECT_COUNT;
        }
        // Granted where the host asked numerobis for them.
        for (capability, feature) in [
            (Capability::VertexPipelineStores, Features::STORES_IN_VERTEX),
            (Capability::FragmentStores, Features::STORES_IN_FRAGMENT),
            (
                Capability::StorageImageExtendedFormats,
                Features::STORAGE_TEXTURE_EXTENDED_FORMATS,
            ),
            (
                Capability::StorageImageWriteWithoutFormat,
                Features::STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT,
            ),
            (
                Capability::StorageImageReadWithoutFormat,
                Features::STORAGE_TEXTURE_READ_WITHOUT_FORMAT,
            ),
        ] {
            if self.plan().has(capability) {
                f |= feature;
            }
        }
        for (family, feature) in [
            (Family::Bc, Features::TEXTURE_BC),
            (Family::Etc2, Features::TEXTURE_ETC2),
            (Family::AstcLdr, Features::TEXTURE_ASTC_LDR),
        ] {
            if self.has_family(family) {
                f |= feature;
            }
        }
        f
    }

    /// Whether the plan granted the capability `family`'s formats need.
    fn has_family(&self, family: Family) -> bool {
        let capability = match family {
            Family::Bc => Capability::TextureCompressionBc,
            Family::Etc2 => Capability::TextureCompressionEtc2,
            Family::AstcLdr => Capability::TextureCompressionAstcLdr,
            _ => return false,
        };
        self.plan().has(capability)
    }

    /// Whether optimal-tiling images of the block-compressed `format` can
    /// be made for `usage`: its family's capability granted (in
    /// [`texture::CAPABILITIES`](crate::texture::CAPABILITIES)), and the
    /// format sampled where `usage` samples. Never as a target or storage.
    #[must_use]
    pub fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        let only = TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
        if !only.contains(usage) || !self.has_family(format.family()) {
            return false;
        }
        let have = self
            .format_properties(crate::format::from_block(format))
            .optimal_tiling_features;
        let needs = if usage.contains(TextureUsage::SAMPLED) {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
        } else {
            vk::FormatFeatureFlags::empty()
        };
        // A format with no features at all isn't there.
        !have.is_empty() && have.contains(needs)
    }

    /// Whether optimal-tiling images of `format` can be blitted into each
    /// other with `filter`.
    #[must_use]
    pub fn can_blit(&self, format: Format, filter: Filter) -> bool {
        use vk::FormatFeatureFlags as F;
        let mut needs = F::BLIT_SRC | F::BLIT_DST;
        if filter == Filter::Linear {
            needs |= F::SAMPLED_IMAGE_FILTER_LINEAR;
        }
        self.format_properties(crate::format::from_desc(format))
            .optimal_tiling_features
            .contains(needs)
    }

    /// Whether optimal-tiling images of `format` sample linearly.
    #[must_use]
    pub fn can_filter(&self, format: Format) -> bool {
        self.format_properties(crate::format::from_desc(format))
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    /// Whether drawing into optimal-tiling images of `format` blends.
    #[must_use]
    pub fn can_blend(&self, format: Format) -> bool {
        self.format_properties(crate::format::from_desc(format))
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
    }

    /// Whether optimal-tiling images of `format` can be made for `usage`
    /// (copies are taken as always possible, as on 1.0).
    #[must_use]
    pub fn supports(&self, format: Format, usage: TextureUsage) -> bool {
        use vk::FormatFeatureFlags as F;
        let have = self
            .format_properties(crate::format::from_desc(format))
            .optimal_tiling_features;
        let table = [
            (TextureUsage::SAMPLED, F::SAMPLED_IMAGE),
            (TextureUsage::COLOR_TARGET, F::COLOR_ATTACHMENT),
            (TextureUsage::DEPTH_TARGET, F::DEPTH_STENCIL_ATTACHMENT),
            (TextureUsage::STORAGE, F::STORAGE_IMAGE),
        ];
        table
            .iter()
            .filter(|(u, _)| usage.contains(*u))
            .all(|&(_, needs)| have.contains(needs))
    }

    /// A sampler from a neutral description; anisotropy only where the
    /// plan granted it.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_sampler_desc(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let anisotropy = desc
            .anisotropy
            .filter(|_| self.plan().has(Capability::SamplerAnisotropy));
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(convert::filter(desc.mag))
            .min_filter(convert::filter(desc.min))
            .mipmap_mode(convert::mipmap_mode(desc.mipmap))
            .address_mode_u(convert::address(desc.address[0]))
            .address_mode_v(convert::address(desc.address[1]))
            .address_mode_w(convert::address(desc.address[2]))
            .min_lod(desc.min_lod)
            .max_lod(desc.max_lod)
            .anisotropy_enable(anisotropy.is_some())
            .max_anisotropy(anisotropy.unwrap_or(1.0))
            .compare_enable(desc.compare.is_some())
            .compare_op(desc.compare.map_or(vk::CompareOp::NEVER, convert::compare));
        self.create_sampler(&info)
    }
}

impl b::Device<Vulkan> for Device {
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

    fn name_pipeline(&self, pipeline: Pipeline, name: &str) {
        // A name is for debuggers: one the driver refuses is left out.
        let _ = self.name(&pipeline, name);
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        Self::create_buffer(
            self,
            &crate::BufferDesc {
                priority: convert::priority(desc.priority),
                ..crate::BufferDesc::new(
                    desc.size,
                    convert::buffer_usage(desc.usage),
                    convert::memory(desc.memory),
                )
            },
        )
    }

    fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        Self::create_texture(self, desc)
    }

    fn create_texel_view(&self, buffer: Buffer, format: Format) -> Result<TexelView> {
        Self::create_texel_view(
            self,
            buffer,
            crate::format::from_desc(format),
            0,
            vk::WHOLE_SIZE,
        )
    }

    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        self.create_sampler_desc(desc)
    }

    fn create_target(
        &self,
        colors: &[View<Vulkan>],
        depth: Option<View<Vulkan>>,
    ) -> Result<RenderTarget> {
        RenderTarget::new(self, colors, depth)
    }

    fn prepare_pass(&self, target: &RenderTarget, desc: &PassDesc<'_>) -> Result<()> {
        target.prepare(desc)
    }

    fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, b::Resource<Vulkan>)],
    ) -> Result<DescriptorSet> {
        self.neutral_bind_set(layout, resources)
    }

    fn create_graphics_pipeline(&self, desc: &b::Graphics<'_, Vulkan>) -> Result<Pipeline> {
        self.neutral_graphics(desc)
    }

    fn create_compute_pipeline(&self, desc: &b::Compute<'_, Vulkan>) -> Result<Pipeline> {
        self.neutral_compute(desc)
    }

    fn load_pipeline_cache(&self, data: &[u8]) -> Result<()> {
        let cache = Self::create_pipeline_cache(self, data)?;
        // Pipelines being made with the old one keep it until they're done.
        if let Some(old) = self.pipeline_cache() {
            self.retire(old);
        }
        self.set_pipeline_cache(Some(cache));
        Ok(())
    }

    fn pipeline_cache_bytes(&self) -> Result<Vec<u8>> {
        self.pipeline_cache().map_or(Ok(Vec::new()), |cache| {
            Self::pipeline_cache_data(self, cache)
        })
    }

    fn create_mapped<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::new(
            self,
            frames,
            len,
            convert::buffer_usage(usage),
            MemoryUse::Upload,
        )
    }

    fn create_mapped_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        let slot = crate::Slot {
            device: self.shared.id,
            index: slot.index,
            count: slot.count,
        };
        Mapped::for_slot(
            self,
            slot,
            len,
            convert::buffer_usage(usage),
            MemoryUse::Upload,
        )
    }

    fn create_readback<T: Pod>(
        &self,
        frames: &Frames,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        Mapped::new(
            self,
            frames,
            len,
            convert::buffer_usage(usage),
            MemoryUse::Readback,
        )
    }

    fn create_readback_for<T: Pod>(
        &self,
        slot: Slot,
        len: usize,
        usage: BufferUsage,
    ) -> Result<Mapped<T>> {
        let slot = crate::Slot {
            device: self.shared.id,
            index: slot.index,
            count: slot.count,
        };
        Mapped::for_slot(
            self,
            slot,
            len,
            convert::buffer_usage(usage),
            MemoryUse::Readback,
        )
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
        Arena::new(
            self,
            capacity,
            convert::buffer_usage(usage),
            convert::memory(memory),
            convert::priority(priority),
        )
    }

    fn retire_buffer(&self, buffer: Buffer) {
        self.retire(buffer);
    }

    fn retire_texture(&self, texture: Texture) {
        Self::retire_texture(self, texture);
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

    fn retire_target(&self, target: RenderTarget) {
        drop(target);
    }

    fn retire_bind_set(&self, set: DescriptorSet) {
        self.retire(set);
    }

    fn is_live_set(&self, set: &DescriptorSet) -> bool {
        self.is_live(set)
    }

    fn is_live_texture(&self, texture: Texture) -> bool {
        self.is_live(&texture.image)
    }

    fn wait_idle(&self) -> Result<()> {
        Self::wait_idle(self)
    }

    fn submit(
        &self,
        after: &[&Submission],
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Submission> {
        let queue = self
            .first_queue()
            .ok_or(Error::Invalid("a device without queues"))?;
        // Neutral code names no stage: everything waits.
        let after: Small<_, 8> = Small::collect(
            after
                .iter()
                .map(|&s| (s, vk::PipelineStageFlags::ALL_COMMANDS)),
        );
        let sync = SubmitSync {
            after: &after,
            ..SubmitSync::default()
        };
        Self::submit_after(self, &queue, &sync, record)
    }

    fn read<T: Pod>(
        &self,
        after: &Submission,
        buffer: Buffer,
        offset: u64,
        out: &mut [T],
    ) -> Result<()> {
        after.wait(self.shared.wait_bound())?;
        Self::read(self, after, buffer, offset, out)
    }

    fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) -> Result<()> {
        Self::write(self, buffer, offset, data)
    }

    fn collect(&self) {
        Self::collect(self);
    }

    fn max_texture_side(&self) -> u32 {
        self.shared.limits.max_image_2d
    }

    fn supports_block(&self, format: BlockFormat, usage: TextureUsage) -> bool {
        Self::supports_block(self, format, usage)
    }

    fn create_texture_for(
        &self,
        layout: &majestix_core::image::Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> Result<Option<Texture>> {
        Self::create_texture_for(self, layout, usage, priority)
    }

    fn upload_with<E: From<Error>>(
        &self,
        after: &[&Submission],
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
        record: impl FnOnce(&mut Recording<'_>, Buffer, u64) -> Result<()>,
    ) -> std::result::Result<Submission, E> {
        let queue = self
            .first_queue()
            .ok_or(Error::Invalid("a device without queues"))?;
        let after: Small<_, 8> = Small::collect(
            after
                .iter()
                .map(|&s| (s, vk::PipelineStageFlags::ALL_COMMANDS)),
        );
        let sync = SubmitSync {
            after: &after,
            ..SubmitSync::default()
        };
        let s = &*self.shared;
        let mut fill = Some(fill);
        let mut failed = None;
        let mut own = None;
        let submitted = Self::submit_after(self, &queue, &sync, |rec| {
            // Staged once the submission pins its epoch, so the range isn't
            // taken again before the GPU is done with it.
            let mut filled = Ok(());
            let staged = s.stage_with(len, align, |sink| {
                if let Some(fill) = fill.take() {
                    filled = fill(sink);
                }
            })?;
            if staged.own {
                own = Some(staged.buffer);
            }
            if let Err(e) = filled {
                failed = Some(e);
                return Err(Error::Invalid("the upload's bytes failed"));
            }
            record(rec, staged.buffer, staged.offset)
        });
        if let Some(buffer) = own {
            // Destroyed once the submission is done (at once, if none).
            s.retire_id(buffer.id);
        }
        if let Some(e) = failed {
            return Err(e);
        }
        Ok(submitted?)
    }

    fn memory_budget(&self) -> Option<b::Budget> {
        Self::memory_budget(self)
    }
}

impl b::Submission<Vulkan> for Submission {
    fn wait(&self, timeout: std::time::Duration) -> Result<bool> {
        match Self::wait(self, timeout) {
            Ok(()) => Ok(true),
            Err(Error::Timeout) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn is_done(&self) -> Result<bool> {
        Self::is_done(self)
    }
}

/// `region`'s mip and layer of `texture`, every aspect.
fn layers(texture: Texture, region: Region) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: texture.image.aspect(),
        mip_level: region.mip,
        base_array_layer: region.layer,
        layer_count: 1,
    }
}

fn offset(region: Region) -> vk::Offset3D {
    let i = |v: u32| i32::try_from(v).expect("offset past i32");
    vk::Offset3D {
        x: i(region.x),
        y: i(region.y),
        z: i(region.z),
    }
}

/// `region`'s first and one-past-last texel.
fn corners(region: Region) -> [vk::Offset3D; 2] {
    let i = |v: u32| i32::try_from(v).expect("offset past i32");
    let start = offset(region);
    [
        start,
        vk::Offset3D {
            x: start.x + i(region.extent.width),
            y: start.y + i(region.extent.height),
            z: start.z + i(region.extent.depth),
        },
    ]
}

/// The copy of `region` of `texture` to or from a buffer at `offset`,
/// tightly packed; a combined depth and stencil texture copies its depth.
/// The layouts a copy reads `texture` in and writes it in.
fn copy_src(texture: Texture) -> vk::ImageLayout {
    convert::kept(texture.usage, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
}

fn copy_dst(texture: Texture) -> vk::ImageLayout {
    convert::kept(texture.usage, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
}

fn image_copy(texture: Texture, region: Region, offset: u64) -> vk::BufferImageCopy {
    let aspect = texture.image.aspect();
    // A combined depth and stencil image takes its depth.
    let aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    };
    vk::BufferImageCopy {
        buffer_offset: offset,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: region.mip,
            base_array_layer: region.layer,
            layer_count: 1,
        },
        image_offset: vk::Offset3D {
            x: i32::try_from(region.x).expect("offset past i32"),
            y: i32::try_from(region.y).expect("offset past i32"),
            z: i32::try_from(region.z).expect("offset past i32"),
        },
        image_extent: vk::Extent3D {
            width: region.extent.width,
            height: region.extent.height,
            depth: region.extent.depth,
        },
    }
}

/// The layout of the pipeline bound last where `commands` is: the graphics
/// one in a pass, else the compute one.
#[inline]
fn bound(commands: &crate::Commands<'_>) -> (vk::PipelineBindPoint, PipelineLayout) {
    let (point, at) = if commands.in_pass() {
        (vk::PipelineBindPoint::GRAPHICS, 0)
    } else {
        (vk::PipelineBindPoint::COMPUTE, 1)
    };
    let layout = commands.bound[at].unwrap_or_else(|| {
        panic!("sets or push constants before a {point:?} pipeline made by the backend traits")
    });
    (point, layout)
}

/// [`b::Commands`] for a recording and a pass, through their `Commands`.
macro_rules! commands {
    ($($t:ty),*) => {$(
        impl b::Commands<Vulkan> for $t {
            #[inline]
            fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
                let c: &mut crate::Commands<'_> = &mut *self;
                let (_, layout) = bound(c);
                c.push_constants(layout, pipeline::STAGES, offset, bytes);
            }

            #[inline]
            fn set_viewport(&mut self, viewport: &Viewport) {
                crate::Commands::set_viewport(&mut **self, 0, &[convert::viewport(viewport)]);
            }

            #[inline]
            fn set_scissor(&mut self, rect: &Rect) {
                crate::Commands::set_scissor(&mut **self, 0, &[convert::rect(rect)]);
            }

            #[inline]
            fn bind_set(&mut self, index: u32, set: &DescriptorSet, dynamic_offsets: &[u32]) {
                let c: &mut crate::Commands<'_> = &mut *self;
                let (point, layout) = bound(c);
                c.bind_descriptor_sets(point, layout, index, &[*set], dynamic_offsets);
            }

            #[inline]
            fn bind_sets(&mut self, first: u32, sets: &[&DescriptorSet]) {
                let c: &mut crate::Commands<'_> = &mut *self;
                let (point, layout) = bound(c);
                let sets: Small<DescriptorSet, 8> = Small::collect(sets.iter().map(|&&s| s));
                c.bind_descriptor_sets(point, layout, first, &sets, &[]);
            }

            fn begin_label(&mut self, name: &str) {
                crate::Commands::begin_label(&mut **self, name, [0.0; 4]);
            }

            fn end_label(&mut self) {
                crate::Commands::end_label(&mut **self);
            }
        }
    )*};
}

commands!(Recording<'_>, InPass<'_, '_>);

impl<'a> b::Recording<'a, Vulkan> for Recording<'a> {
    fn begin_pass<'r>(&'r mut self, target: &RenderTarget, desc: &PassDesc<'_>) -> InPass<'r, 'a>
    where
        'a: 'r,
    {
        target.begin(self, desc)
    }

    fn barrier(&mut self, barriers: &[Barrier<Vulkan>]) {
        let scopes = convert::scopes;
        let memory: Small<MemoryBarrier, 8> =
            Small::collect(barriers.iter().filter_map(|b| match *b {
                Barrier::Memory(t) if t.needs_barrier() => {
                    let (src, dst) = scopes(t);
                    Some(MemoryBarrier { src, dst })
                }
                _ => None,
            }));
        let buffers: Small<BufferBarrier, 8> =
            Small::collect(barriers.iter().filter_map(|b| match *b {
                Barrier::Buffer(buffer, t) if t.needs_barrier() => {
                    let (src, dst) = scopes(t);
                    Some(BufferBarrier::whole(buffer, src, dst))
                }
                _ => None,
            }));
        let images: Small<ImageBarrier, 8> =
            Small::collect(barriers.iter().filter_map(|b| match *b {
                Barrier::Texture(texture, t) => {
                    let layout = |a| convert::kept(texture.usage, convert::layout(a));
                    let (old, new) = (layout(t.before), layout(t.after));
                    (old != new || t.needs_barrier()).then(|| {
                        let (src, dst) = scopes(t);
                        ImageBarrier::whole(texture.image, src, dst, old, new)
                    })
                }
                Barrier::Discard(texture, t) => {
                    let (src, dst) = scopes(t);
                    let old = vk::ImageLayout::UNDEFINED;
                    Some(ImageBarrier::whole(
                        texture.image,
                        src,
                        dst,
                        old,
                        convert::kept(texture.usage, convert::layout(t.after)),
                    ))
                }
                _ => None,
            }));
        if !(memory.is_empty() && buffers.is_empty() && images.is_empty()) {
            Self::barrier(
                self,
                &Barriers {
                    memory: &memory,
                    buffers: &buffers,
                    images: &images,
                },
            );
        }
    }

    fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        let regions: Small<vk::BufferCopy, 8> =
            Small::collect(regions.iter().map(|r| vk::BufferCopy {
                src_offset: r.src_offset,
                dst_offset: r.dst_offset,
                size: r.size,
            }));
        Self::copy_buffer(self, src, dst, &regions);
    }

    fn update_buffer(&mut self, dst: Buffer, offset: u64, bytes: &[u8]) {
        Self::update_buffer(self, dst, offset, bytes);
    }

    fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, value: u32) {
        Self::fill_buffer(self, dst, offset, size, value);
    }

    fn copy_buffer_to_texture(&mut self, src: Buffer, offset: u64, dst: Texture, region: Region) {
        let copy = image_copy(dst, region, offset);
        self.copy_buffer_to_image(src, dst.image, copy_dst(dst), &[copy]);
    }

    fn copy_buffer_to_texture_regions(
        &mut self,
        src: Buffer,
        dst: Texture,
        regions: &[(u64, Region)],
    ) {
        if regions.is_empty() {
            return;
        }
        let copies: Small<_, 8> = Small::collect(
            regions
                .iter()
                .map(|&(offset, region)| image_copy(dst, region, offset)),
        );
        self.copy_buffer_to_image(src, dst.image, copy_dst(dst), &copies);
    }

    fn copy_texture_to_buffer(&mut self, src: Texture, region: Region, dst: Buffer, offset: u64) {
        let copy = image_copy(src, region, offset);
        self.copy_image_to_buffer(src.image, copy_src(src), dst, &[copy]);
    }

    fn copy_texture(&mut self, src: Texture, src_region: Region, dst: Texture, dst_region: Region) {
        let copy = vk::ImageCopy {
            src_subresource: layers(src, src_region),
            src_offset: offset(src_region),
            dst_subresource: layers(dst, dst_region),
            dst_offset: offset(dst_region),
            extent: vk::Extent3D {
                width: src_region.extent.width,
                height: src_region.extent.height,
                depth: src_region.extent.depth,
            },
        };
        self.copy_image(src.image, copy_src(src), dst.image, copy_dst(dst), &[copy]);
    }

    fn blit_texture(
        &mut self,
        src: Texture,
        src_region: Region,
        dst: Texture,
        dst_region: Region,
        filter: Filter,
    ) {
        assert!(
            dst.block.is_none(),
            "a blit into a {:?} texture: compressed textures take copies only",
            dst.block
        );
        let blit = vk::ImageBlit {
            src_subresource: layers(src, src_region),
            src_offsets: corners(src_region),
            dst_subresource: layers(dst, dst_region),
            dst_offsets: corners(dst_region),
        };
        self.blit_image(
            src.image,
            copy_src(src),
            dst.image,
            copy_dst(dst),
            &[blit],
            convert::filter(filter),
        );
    }

    fn clear_texture(&mut self, texture: Texture, value: ClearValue) {
        assert!(
            texture.block.is_none(),
            "clearing a {:?} texture: compressed textures take copies only",
            texture.block
        );
        let layout = copy_dst(texture);
        let range = texture.image.whole();
        match value {
            ClearValue::Color(c) => {
                let color = target::clear_color(c, texture.format);
                self.clear_color_image(texture.image, layout, color, &[range]);
            }
            ClearValue::Depth(depth) => {
                let value = vk::ClearDepthStencilValue { depth, stencil: 0 };
                self.clear_depth_stencil_image(texture.image, layout, value, &[range]);
            }
        }
    }

    fn generate_mips(&mut self, texture: Texture, before: Access, after: Access) {
        assert!(
            texture.block.is_none(),
            "mips of a {:?} texture made on the GPU: make them before compressing",
            texture.block
        );
        if texture.image.mips() < 2 {
            b::Recording::barrier(self, &[Barrier::texture(texture, before, after)]);
            return;
        }
        let (src, dst) = convert::scopes(Transition::new(before, after));
        Self::generate_mips(
            self,
            texture.image,
            (convert::kept(texture.usage, convert::layout(before)), src),
            (convert::kept(texture.usage, convert::layout(after)), dst),
        );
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

    fn finish(self) -> Result<Recorded> {
        Self::finish(self)
    }
}

impl<'r, 'a: 'r> b::InPass<'r, 'a, Vulkan> for InPass<'r, 'a> {
    #[inline]
    fn bind_pipeline(&mut self, pipeline: Pipeline) {
        Self::bind_pipeline(self, pipeline);
    }

    fn clear_depth(&mut self, depth: f32) {
        let clear = vk::ClearAttachment {
            aspect_mask: self.depth_aspect(),
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
            },
        };
        let rect = vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.extent(),
            },
            base_array_layer: 0,
            layer_count: 1,
        };
        self.clear_attachments(&[clear], &[rect]);
    }

    #[inline]
    fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        Self::bind_vertex_buffers(self, first, buffers);
    }

    #[inline]
    fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        Self::bind_index_buffer(self, buffer, offset, convert::index_type(ty));
    }

    #[inline]
    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        Self::draw(self, vertices, instances, first_vertex, first_instance);
    }

    #[inline]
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

    #[inline]
    fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        Self::draw_indirect(self, buffer, offset, count, stride);
    }

    #[inline]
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

impl b::Frames<Vulkan> for Frames {
    fn count(&self) -> u32 {
        Self::count(self)
    }

    fn begin(&mut self) -> Result<Frame<'_>> {
        Self::begin(self)
    }
}

impl<'a> b::Frame<'a, Vulkan> for Frame<'a> {
    fn number(&self) -> u64 {
        Self::number(self)
    }

    fn slot(&self) -> Slot {
        let s = Self::slot(self);
        Slot {
            index: s.index(),
            count: s.count(),
        }
    }

    fn record(&self) -> Result<Recording<'_>> {
        Self::record(self)
    }

    fn submit(self, recorded: Recorded) -> Result<()> {
        let queue = self.queue();
        Self::submit(self, &queue, [recorded], &[], &[])
    }

    fn after(&self, earlier: &Submission) -> Result<()> {
        Self::after(self, earlier, vk::PipelineStageFlags::ALL_COMMANDS)
    }
}

impl<T: Pod> b::Mapped<T, Vulkan> for Mapped<T> {
    type Write<'f>
        = crate::memory::mapped::Write<'f, T>
    where
        Self: 'f;
    type Read<'f>
        = &'f [T]
    where
        Self: 'f;

    fn write<'f>(&'f mut self, frame: &'f Frame<'_>) -> crate::memory::mapped::Write<'f, T> {
        self.get_mut(frame)
    }

    fn read<'f>(&'f mut self, frame: &'f Frame<'_>) -> &'f [T] {
        self.get(frame)
    }

    fn buffer(&self) -> Buffer {
        Self::buffer(self)
    }

    fn offset(&self, slot: Slot) -> u64 {
        Self::offset(self, self.slot_of(slot.index, slot.count))
    }

    fn len(&self) -> usize {
        Self::len(self)
    }
}

impl<T: Pod> b::Arena<T, Vulkan> for Arena<T> {
    fn buffer(&self) -> Buffer {
        Self::buffer(self)
    }

    fn capacity(&self) -> u32 {
        Self::capacity(self)
    }

    fn is_mapped(&self) -> bool {
        Self::is_mapped(self)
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
        Self::pending_bytes(self)
    }

    fn record(
        &mut self,
        frame: &Frame<'_>,
        rec: &mut Recording<'_>,
        staging: &mut Staging,
    ) -> bool {
        Self::record(self, frame, rec, staging)
    }

    fn submitted(&mut self) {
        Self::submitted(self);
    }
}

impl b::Staging<Vulkan> for Staging {
    fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> Result<()> {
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
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Option<(Buffer, u64)>, E> {
        Self::push_with(self, frame, len, align, fill)
    }
}

impl b::Acquired<Vulkan> for Acquired {
    fn texture(&self) -> Texture {
        Texture::of_swapchain(self.image, self.view)
    }

    fn extent(&self) -> Extent {
        Extent::new(self.extent.width, self.extent.height)
    }

    fn index(&self) -> u32 {
        self.index
    }
}

/// The stages that may be the first to touch an acquired image of `usage`:
/// the submit waits for the image there, so a frame's uploads start earlier
/// unless a copy may write the image too.
fn first_stages(usage: vk::ImageUsageFlags) -> vk::PipelineStageFlags {
    let mut stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
    if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        stages |= vk::PipelineStageFlags::TRANSFER;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        stages |= vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER;
    }
    stages
}

impl b::Presenter<Vulkan> for Presenter {
    fn acquire(&mut self, frame: &Frame<'_>, window: Extent) -> Result<Option<Acquired>> {
        let window = numerobis::vulkan::swapchain::Extent::new(window.width, window.height);
        Self::acquire(self, frame, window)
    }

    fn textures(&self) -> Vec<Texture> {
        let views = self.views();
        self.images()
            .iter()
            .zip(views)
            .map(|(&i, &v)| Texture::of_swapchain(i, v))
            .collect()
    }

    fn submit(&mut self, frame: Frame<'_>, recorded: Recorded, acquired: &Acquired) -> Result<()> {
        let queue = frame.queue();
        let stages = first_stages(acquired.image.usage());
        frame.submit(
            &queue,
            [recorded],
            &[(acquired.wait, stages)],
            &[acquired.signal],
        )
    }

    fn show(&mut self, acquired: Acquired) -> Result<()> {
        let queue = self.queue.clone();
        Self::present(self, &queue, acquired)
    }

    fn invalidate(&mut self) {
        Self::invalidate(self);
    }

    /// Always taken: in place where the swapchain can switch, else with
    /// the next acquire's new swapchain; a mode the surface lacks falls
    /// back along [`Pacing::order`](numerobis::vulkan::swapchain::Pacing::order).
    fn set_pacing(&mut self, pacing: b::Pacing) -> Result<bool> {
        use numerobis::vulkan::swapchain::Pacing as P;
        let pacing = match pacing {
            b::Pacing::LowLatency => P::LowLatency,
            b::Pacing::Uncapped => P::Uncapped,
            // Vsync, and what a later core adds: the safe one.
            _ => P::Vsync,
        };
        Self::set_pacing(self, pacing);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_usage_round_trips() {
        let u = BufferUsage::VERTEX | BufferUsage::COPY_DST | BufferUsage::TEXEL;
        let raw = convert::buffer_usage(u);
        assert!(raw.contains(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER));
    }
}
