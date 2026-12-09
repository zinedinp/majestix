//! Pipelines from typed descriptions: graphics pipelines for a
//! [`Pass`] on either route, compute pipelines.
//!
//! Viewport and scissor are always dynamic (one each), as a target's size
//! changes with the window. What the shaders declare (inputs, push
//! constants, descriptor sets) against the layout and vertex input is the
//! validation layer's to check.

use std::ffi::CStr;

use ash::vk::{self, Handle as _};

use crate::base::handle::{Kind, Pipeline, PipelineCache, PipelineLayout, ShaderModule};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::render::pass::{Pass, PipelineTarget};

/// A shader stage: its module, entry point and specialization constants.
#[derive(Debug, Clone, Copy)]
pub struct Shader<'a> {
    pub module: ShaderModule,
    pub entry: &'a CStr,
    /// `(constant_id, value)`: each a 32-bit constant (`bool`, `int`,
    /// `uint`, `float` by its bits).
    pub constants: &'a [(u32, u32)],
}

impl<'a> Shader<'a> {
    /// `main` of `module`.
    #[must_use]
    pub fn main(module: ShaderModule) -> Shader<'static> {
        Shader {
            module,
            entry: c"main",
            constants: &[],
        }
    }

    #[must_use]
    pub fn new(module: ShaderModule, entry: &'a CStr) -> Self {
        Self {
            module,
            entry,
            constants: &[],
        }
    }

    /// The stage with `constants` set (`layout(constant_id = n)`).
    #[must_use]
    pub fn with_constants(self, constants: &'a [(u32, u32)]) -> Self {
        Self { constants, ..self }
    }
}

/// One stage's create info, specialized by `info`.
fn stage<'a>(
    flags: vk::ShaderStageFlags,
    shader: &Shader<'a>,
    info: Option<&'a vk::SpecializationInfo<'a>>,
) -> vk::PipelineShaderStageCreateInfo<'a> {
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(flags)
        .module(shader.module.raw)
        .name(shader.entry);
    match info {
        Some(info) => stage.specialization_info(info),
        None => stage,
    }
}

/// A stage's specialization: its map entries and the values' bytes.
struct Specialization {
    entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
}

impl Specialization {
    fn of(shader: &Shader<'_>) -> Self {
        let entries = (0u32..)
            .zip(shader.constants)
            .map(|(i, &(id, _))| vk::SpecializationMapEntry {
                constant_id: id,
                offset: i * 4,
                size: 4,
            })
            .collect();
        let data = shader
            .constants
            .iter()
            .flat_map(|&(_, v)| v.to_le_bytes())
            .collect();
        Self { entries, data }
    }

    /// The info to chain, if there are constants.
    fn info(&self) -> Option<vk::SpecializationInfo<'_>> {
        (!self.entries.is_empty()).then(|| {
            vk::SpecializationInfo::default()
                .map_entries(&self.entries)
                .data(&self.data)
        })
    }
}

/// `vkCmdSetDepthBias`'s values, fixed in the pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthBias {
    pub constant: f32,
    pub clamp: f32,
    pub slope: f32,
}

/// The depth test: `None` in [`Graphics::depth`] tests nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthTest {
    pub write: bool,
    pub compare: vk::CompareOp,
}

/// A graphics pipeline for a [`Pass`].
#[derive(Debug, Clone, Copy)]
pub struct Graphics<'a> {
    pub layout: PipelineLayout,
    pub vertex: Shader<'a>,
    pub fragment: Option<Shader<'a>>,
    /// Vertex and instance bindings.
    pub bindings: &'a [vk::VertexInputBindingDescription],
    /// The attribute locations the vertex shader reads.
    pub attributes: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    pub polygon: vk::PolygonMode,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub depth_bias: Option<DepthBias>,
    pub depth: Option<DepthTest>,
    /// One per colour attachment; empty: every attachment written without
    /// blending.
    pub blend: &'a [vk::PipelineColorBlendAttachmentState],
    /// Dynamic states besides viewport and scissor (line width, depth bias).
    pub dynamic: &'a [vk::DynamicState],
    pub line_width: f32,
    pub cache: Option<PipelineCache>,
}

impl<'a> Graphics<'a> {
    /// Triangles, filled, no culling, no depth test, no blending, no
    /// vertex input.
    #[must_use]
    pub fn new(layout: PipelineLayout, vertex: Shader<'a>, fragment: Option<Shader<'a>>) -> Self {
        Self {
            layout,
            vertex,
            fragment,
            bindings: &[],
            attributes: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon: vk::PolygonMode::FILL,
            cull: vk::CullModeFlags::NONE,
            front: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_bias: None,
            depth: None,
            blend: &[],
            dynamic: &[],
            line_width: 1.0,
            cache: None,
        }
    }
}

/// Writes every channel, no blending.
pub const OPAQUE: vk::PipelineColorBlendAttachmentState = vk::PipelineColorBlendAttachmentState {
    blend_enable: vk::FALSE,
    src_color_blend_factor: vk::BlendFactor::ONE,
    dst_color_blend_factor: vk::BlendFactor::ZERO,
    color_blend_op: vk::BlendOp::ADD,
    src_alpha_blend_factor: vk::BlendFactor::ONE,
    dst_alpha_blend_factor: vk::BlendFactor::ZERO,
    alpha_blend_op: vk::BlendOp::ADD,
    color_write_mask: vk::ColorComponentFlags::RGBA,
};

/// Source over: alpha blending.
pub const ALPHA: vk::PipelineColorBlendAttachmentState = vk::PipelineColorBlendAttachmentState {
    blend_enable: vk::TRUE,
    src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
    dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
    color_blend_op: vk::BlendOp::ADD,
    src_alpha_blend_factor: vk::BlendFactor::ONE,
    dst_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
    alpha_blend_op: vk::BlendOp::ADD,
    color_write_mask: vk::ColorComponentFlags::RGBA,
};

/// Premultiplied alpha (egui, compositing): `src + (1 - src.a) * dst`,
/// alpha `src.a * (1 - dst.a) + dst.a`; majestix-core's
/// [`Blend::PREMULTIPLIED`](majestix_core::desc::Blend::PREMULTIPLIED).
pub const PREMULTIPLIED: vk::PipelineColorBlendAttachmentState =
    vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::TRUE,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        dst_alpha_blend_factor: vk::BlendFactor::ONE,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };

impl Device {
    /// A graphics pipeline drawing into `pass`'s attachments.
    ///
    /// # Errors
    ///
    /// Out of memory, or the driver failing the shaders;
    /// [`Error::Stale`] when a handle was retired or is of another device; the
    /// device is lost.
    ///
    /// # Panics
    ///
    /// When `pass` is another
    /// device's, `blend` has neither none nor one per colour attachment,
    /// an attribute names a binding not in `bindings`, or a depth test is
    /// asked of a pass without depth.
    #[expect(clippy::too_many_lines, reason = "one create info, state by state")]
    pub fn create_graphics_pipeline(&self, pass: &Pass, desc: &Graphics<'_>) -> Result<Pipeline> {
        self.shared.alive()?;
        let s = &*self.shared;
        assert_eq!(pass.device_id(), s.id, "pass of another device");
        s.try_check(&desc.layout)?;
        s.try_check(&desc.vertex.module)?;
        if let Some(f) = &desc.fragment {
            s.try_check(&f.module)?;
        }
        if let Some(c) = &desc.cache {
            s.try_check(c)?;
        }
        let colors = pass.colors().len();
        assert!(
            desc.blend.is_empty() || desc.blend.len() == colors,
            "{} blend states for {colors} colour attachments",
            desc.blend.len()
        );
        for a in desc.attributes {
            assert!(
                desc.bindings.iter().any(|b| b.binding == a.binding),
                "attribute {} of binding {}, which isn't given",
                a.location,
                a.binding
            );
        }
        assert!(
            desc.depth.is_none() || pass.depth().is_some(),
            "a depth test in a pass without depth"
        );
        let vertex_constants = Specialization::of(&desc.vertex);
        let fragment_constants = desc.fragment.as_ref().map(Specialization::of);
        let (vertex_info, fragment_info) = (
            vertex_constants.info(),
            fragment_constants.as_ref().and_then(Specialization::info),
        );
        let mut stages = vec![stage(
            vk::ShaderStageFlags::VERTEX,
            &desc.vertex,
            vertex_info.as_ref(),
        )];
        if let Some(f) = &desc.fragment {
            stages.push(stage(
                vk::ShaderStageFlags::FRAGMENT,
                f,
                fragment_info.as_ref(),
            ));
        }
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(desc.bindings)
            .vertex_attribute_descriptions(desc.attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let bias = desc.depth_bias;
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(desc.polygon)
            .cull_mode(desc.cull)
            .front_face(desc.front)
            .line_width(desc.line_width)
            .depth_bias_enable(bias.is_some())
            .depth_bias_constant_factor(bias.map_or(0.0, |b| b.constant))
            .depth_bias_clamp(bias.map_or(0.0, |b| b.clamp))
            .depth_bias_slope_factor(bias.map_or(0.0, |b| b.slope));
        let samples = pass
            .colors()
            .first()
            .map(|a| a.samples)
            .or(pass.depth().map(|d| d.samples))
            .unwrap_or(vk::SampleCountFlags::TYPE_1);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(desc.depth.is_some())
            .depth_write_enable(desc.depth.is_some_and(|d| d.write))
            .depth_compare_op(desc.depth.map_or(vk::CompareOp::ALWAYS, |d| d.compare));
        let opaque = vec![OPAQUE; colors];
        let blend_states = if desc.blend.is_empty() {
            &opaque[..]
        } else {
            desc.blend
        };
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(blend_states);
        let mut dynamic_states = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        for &d in desc.dynamic {
            if !dynamic_states.contains(&d) {
                dynamic_states.push(d);
            }
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(desc.layout.raw);
        let mut rendering;
        match pass.pipeline_target() {
            PipelineTarget::RenderPass(rp) => info = info.render_pass(rp).subpass(0),
            PipelineTarget::Rendering(r) => {
                rendering = r;
                info = info.push_next(&mut rendering);
            }
        }
        let cache = desc.cache.map_or(vk::PipelineCache::null(), |c| c.raw);
        // SAFETY: live handles of this device; every array outlives the
        // call; the shaders' validity was promised at module creation.
        let raw = unsafe { s.raw.create_graphics_pipelines(cache, &[info], None) }
            .map_err(|(_, e)| Error::Vulkan(e))?[0];
        let id = s.registry.insert(Kind::Pipeline, raw.as_raw(), 0, 0);
        Ok(Pipeline {
            raw,
            id,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            layout: Some(desc.layout),
        })
    }

    /// A compute pipeline.
    ///
    /// # Errors
    ///
    /// Out of memory, or the driver failing the shader;
    /// [`Error::Stale`] when a handle was retired; the device is lost.
    pub fn create_compute_pipeline(
        &self,
        layout: PipelineLayout,
        shader: Shader<'_>,
        cache: Option<PipelineCache>,
    ) -> Result<Pipeline> {
        self.shared.alive()?;
        let s = &*self.shared;
        s.try_check(&layout)?;
        s.try_check(&shader.module)?;
        if let Some(c) = &cache {
            s.try_check(c)?;
        }
        let constants = Specialization::of(&shader);
        let constants_info = constants.info();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader.module.raw)
            .name(shader.entry);
        if let Some(info) = &constants_info {
            stage = stage.specialization_info(info);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.raw);
        let cache = cache.map_or(vk::PipelineCache::null(), |c| c.raw);
        // SAFETY: live handles; the shader's validity was promised at
        // module creation.
        let raw = unsafe { s.raw.create_compute_pipelines(cache, &[info], None) }
            .map_err(|(_, e)| Error::Vulkan(e))?[0];
        let id = s.registry.insert(Kind::Pipeline, raw.as_raw(), 0, 0);
        Ok(Pipeline {
            raw,
            id,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            layout: Some(layout),
        })
    }
}
