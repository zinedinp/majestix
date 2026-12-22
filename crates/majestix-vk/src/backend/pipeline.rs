//! Pipelines and bind sets from neutral descriptions: set and pipeline
//! layouts made once per shape and kept by the device, shader modules made
//! for the pipeline and retired after.

use std::ffi::CStr;

use ash::vk;
use majestix_core::backend::{Compute, Graphics, Resource};
use majestix_core::desc::{Constant, LayoutEntry};

use super::{Vulkan, convert};
use crate::base::handle::{DescriptorSet, DescriptorSetLayout, Pipeline, PipelineLayout};
use crate::device::{Binding, Device, lock};
use crate::error::Result;
use crate::render::{self, Attachment, Descriptor, Pass, Shader, Write};

/// The stages every layout made here serves.
pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

const MAIN: &CStr = c"main";

fn sorted(entries: &[LayoutEntry]) -> Vec<LayoutEntry> {
    let mut v = entries.to_vec();
    v.sort_by_key(|e| e.binding);
    v
}

fn bits(constants: &[(u32, Constant)]) -> Vec<(u32, u32)> {
    constants.iter().map(|&(id, c)| (id, c.bits())).collect()
}

impl Device {
    /// The cache pipelines made through the backend traits are built with;
    /// `None` for none. The host keeps it live and saves its data.
    pub fn set_pipeline_cache(&self, cache: Option<crate::PipelineCache>) {
        *lock(&self.shared.neutral.pipeline_cache) = cache;
    }

    /// What [`set_pipeline_cache`](Self::set_pipeline_cache) set, for
    /// pipelines made by hand.
    #[must_use]
    pub fn pipeline_cache(&self) -> Option<crate::PipelineCache> {
        *lock(&self.shared.neutral.pipeline_cache)
    }

    /// The set layout of `entries`, made once: what sets from
    /// `create_bind_set` are made with, so a pipeline layout made by hand
    /// from it binds them.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn set_layout(&self, entries: &[LayoutEntry]) -> Result<DescriptorSetLayout> {
        let key = sorted(entries);
        let mut cache = lock(&self.shared.neutral.set_layouts);
        if let Some(&layout) = cache.get(&key) {
            return Ok(layout);
        }
        let bindings: Vec<Binding> = key
            .iter()
            .map(|e| Binding {
                binding: e.binding,
                ty: convert::descriptor_type(e.kind),
                count: 1,
                stages: STAGES,
            })
            .collect();
        let layout = self.create_descriptor_set_layout(&bindings)?;
        cache.insert(key, layout);
        Ok(layout)
    }

    /// The pipeline layout of `sets` and `push` bytes of push constants,
    /// made once.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub(crate) fn pipeline_layout(
        &self,
        sets: &[&[LayoutEntry]],
        push: u32,
    ) -> Result<PipelineLayout> {
        let key = (sets.iter().map(|s| sorted(s)).collect::<Vec<_>>(), push);
        if let Some(&layout) = lock(&self.shared.neutral.pipeline_layouts).get(&key) {
            return Ok(layout);
        }
        let set_layouts = sets
            .iter()
            .map(|s| self.set_layout(s))
            .collect::<Result<Vec<_>>>()?;
        let ranges: &[vk::PushConstantRange] = &[vk::PushConstantRange {
            stage_flags: STAGES,
            offset: 0,
            size: push,
        }];
        let layout =
            self.create_pipeline_layout(&set_layouts, if push > 0 { ranges } else { &[] })?;
        lock(&self.shared.neutral.pipeline_layouts).insert(key, layout);
        Ok(layout)
    }

    pub(crate) fn neutral_graphics(&self, desc: &Graphics<'_, Vulkan>) -> Result<Pipeline> {
        let layout = self.pipeline_layout(desc.sets, desc.push)?;
        let vertex = self.create_shader(desc.vertex.code)?;
        let fragment = match desc
            .fragment
            .map(|f| self.create_shader(f.code))
            .transpose()
        {
            Ok(f) => f,
            Err(e) => {
                self.retire(vertex);
                return Err(e);
            }
        };
        let vertex_constants = bits(desc.vertex.constants);
        let fragment_constants = desc.fragment.map_or_else(Vec::new, |f| bits(f.constants));
        let colors: Vec<Attachment> = desc
            .colors
            .iter()
            .map(|c| Attachment::loaded(crate::format::from_desc(c.format)))
            .collect();
        let depth = desc
            .depth_format
            .map(|f| Attachment::loaded(crate::format::from_desc(f)));
        let result = Pass::new(self, &colors, depth).and_then(|pass| {
            let bindings: Vec<_> = desc
                .vertex_bindings
                .iter()
                .map(|b| vk::VertexInputBindingDescription {
                    binding: b.binding,
                    stride: b.stride,
                    input_rate: convert::rate(b.rate),
                })
                .collect();
            let attributes: Vec<_> = desc
                .vertex_attributes
                .iter()
                .map(|a| vk::VertexInputAttributeDescription {
                    location: a.location,
                    binding: a.binding,
                    format: crate::format::from_desc(a.format),
                    offset: a.offset,
                })
                .collect();
            let blend: Vec<_> = desc.colors.iter().map(convert::blend).collect();
            let info = render::Graphics {
                bindings: &bindings,
                attributes: &attributes,
                topology: convert::topology(desc.topology),
                cull: convert::cull(desc.cull),
                front: convert::front_face(desc.front_face),
                depth_bias: desc.depth_bias.map(|b| render::DepthBias {
                    constant: b.constant,
                    clamp: b.clamp,
                    slope: b.slope,
                }),
                depth: desc.depth.map(|d| render::DepthTest {
                    write: d.write,
                    compare: convert::compare(d.compare),
                }),
                blend: &blend,
                ..render::Graphics::new(
                    layout,
                    Shader::new(vertex, MAIN).with_constants(&vertex_constants),
                    fragment.map(|f| Shader::new(f, MAIN).with_constants(&fragment_constants)),
                )
            };
            let cache = *lock(&self.shared.neutral.pipeline_cache);
            self.create_graphics_pipeline(&pass, &render::Graphics { cache, ..info })
        });
        self.retire(vertex);
        if let Some(f) = fragment {
            self.retire(f);
        }
        result
    }

    pub(crate) fn neutral_compute(&self, desc: &Compute<'_, Vulkan>) -> Result<Pipeline> {
        let layout = self.pipeline_layout(desc.sets, desc.push)?;
        let module = self.create_shader(desc.shader.code)?;
        let constants = bits(desc.shader.constants);
        let cache = *lock(&self.shared.neutral.pipeline_cache);
        let result = self.create_compute_pipeline(
            layout,
            Shader::new(module, MAIN).with_constants(&constants),
            cache,
        );
        self.retire(module);
        result
    }

    pub(crate) fn neutral_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<Vulkan>)],
    ) -> Result<DescriptorSet> {
        let set_layout = self.set_layout(layout)?;
        let writes = resources
            .iter()
            .map(|&(binding, resource)| {
                let descriptor = match resource {
                    Resource::Uniform {
                        buffer,
                        offset,
                        size,
                    }
                    | Resource::Storage {
                        buffer,
                        offset,
                        size,
                    } => Descriptor::Buffer {
                        buffer,
                        offset,
                        range: size,
                    },
                    Resource::UniformDynamic { buffer, size } => Descriptor::Buffer {
                        buffer,
                        offset: 0,
                        range: size,
                    },
                    Resource::Sampled { texture, sampler } => Descriptor::Sampled {
                        view: texture.whole_view(),
                        sampler,
                        layout: convert::kept(
                            texture.usage,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                    },
                    Resource::Texels(view) => Descriptor::Texels(view),
                    Resource::Image { texture, mip } => Descriptor::Image {
                        view: self.subview(texture, mip, None)?,
                        layout: vk::ImageLayout::GENERAL,
                    },
                };
                Ok(Write::new(binding, descriptor))
            })
            .collect::<Result<Vec<_>>>()?;
        self.create_descriptor_set(set_layout, &writes)
    }
}
