//! Pipelines: a program with its fixed-function state and vertex layout,
//! applied when bound.

use glow::{HasContext, NativeVertexArray};
use majestix_core::desc::{
    BindingKind, ColorTarget, Cull, DepthBias, DepthTest, FrontFace, LayoutEntry, VertexAttribute,
    VertexBinding,
};
use numerobis::gl::Capability;

use super::program::{self, Alias, Program, Stage};
use crate::convert;
use crate::handle::{Kind, Pipeline};
use crate::{Device, Error, Result};

/// A graphics pipeline to make, from GLSL.
pub type Graphics<'a> = majestix_core::backend::Graphics<'a, crate::OpenGl>;

/// A compute pipeline to make, from GLSL.
pub type Compute<'a> = majestix_core::backend::Compute<'a, crate::OpenGl>;

/// A stage's GLSL and constants.
pub type Shader<'a> = majestix_core::backend::Shader<'a, crate::OpenGl>;

/// What binding a pipeline applies.
#[derive(Debug)]
pub(crate) struct Fixed {
    pub topology: u32,
    pub cull: Cull,
    pub front_face: FrontFace,
    pub depth: Option<DepthTest>,
    pub depth_bias: Option<DepthBias>,
    pub colors: Vec<ColorTarget>,
}

/// A live pipeline's program, state and vertex layout.
#[derive(Debug)]
pub(crate) struct PipelineData {
    pub program: Program,
    pub fixed: Option<Fixed>,
    pub bindings: Vec<VertexBinding>,
    pub attributes: Vec<VertexAttribute>,
    pub vao: Option<NativeVertexArray>,
}

impl Device {
    /// A graphics pipeline.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] or [`Error::Link`] with the driver's log;
    /// [`Error::Unsupported`] for storage bindings without
    /// [`Capability::StorageBuffer`] or images without
    /// [`Capability::ImageLoadStore`].
    ///
    /// # Panics
    ///
    /// For a vertex attribute format no vertex input takes.
    pub fn create_graphics_pipeline(&self, desc: &Graphics<'_>) -> Result<Pipeline> {
        self.create_graphics_pipeline_named(desc, &[])
    }

    /// As [`create_graphics_pipeline`](Self::create_graphics_pipeline), the
    /// sets' bindings also found by `aliases`: GLSL written for GL (a
    /// pack's, vanilla's) names its blocks and samplers as it likes.
    ///
    /// # Errors
    ///
    /// As [`create_graphics_pipeline`](Self::create_graphics_pipeline).
    ///
    /// # Panics
    ///
    /// As [`create_graphics_pipeline`](Self::create_graphics_pipeline).
    pub fn create_graphics_pipeline_named(
        &self,
        desc: &Graphics<'_>,
        aliases: &[Alias<'_>],
    ) -> Result<Pipeline> {
        self.check_sets(desc.sets)?;
        for a in desc.vertex_attributes {
            assert!(
                convert::attribute(a.format).is_some(),
                "{:?} is no vertex attribute format",
                a.format
            );
        }
        check_push(desc.push);
        let mut stages = vec![Stage {
            kind: glow::VERTEX_SHADER,
            name: "vertex",
            source: self.prepare(&desc.vertex),
        }];
        if let Some(fragment) = desc.fragment {
            stages.push(Stage {
                kind: glow::FRAGMENT_SHADER,
                name: "fragment",
                source: self.prepare(&fragment),
            });
        }
        let program = program::link(self.gl(), &stages, desc.sets, aliases)?;
        // SAFETY: a fresh vertex array, owned by the pipeline.
        let vao = unsafe { self.gl().create_vertex_array() }.map_err(Error::Create)?;
        let data = PipelineData {
            fixed: Some(Fixed {
                topology: convert::topology(desc.topology),
                cull: desc.cull,
                front_face: desc.front_face,
                depth: desc.depth,
                depth_bias: desc.depth_bias,
                colors: desc.colors.to_vec(),
            }),
            bindings: desc.vertex_bindings.to_vec(),
            attributes: desc.vertex_attributes.to_vec(),
            vao: Some(vao),
            program,
        };
        Ok(self.file_pipeline(data, false))
    }

    /// A compute pipeline.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without [`Capability::ComputeShader`] (and as
    /// for graphics pipelines); [`Error::Compile`] or [`Error::Link`].
    pub fn create_compute_pipeline(&self, desc: &Compute<'_>) -> Result<Pipeline> {
        if !self.has(Capability::ComputeShader) {
            return Err(Error::Unsupported("compute shaders".into()));
        }
        self.check_sets(desc.sets)?;
        check_push(desc.push);
        let stages = [Stage {
            kind: glow::COMPUTE_SHADER,
            name: "compute",
            source: self.prepare(&desc.shader),
        }];
        let program = program::link(self.gl(), &stages, desc.sets, &[])?;
        let data = PipelineData {
            program,
            fixed: None,
            bindings: Vec::new(),
            attributes: Vec::new(),
            vao: None,
        };
        Ok(self.file_pipeline(data, true))
    }

    /// A stage's GLSL as this context compiles it: constants defined,
    /// draw parameters off where base instances are emulated.
    fn prepare<'a>(&self, shader: &Shader<'a>) -> std::borrow::Cow<'a, str> {
        let source = program::specialize(shader.code, shader.constants);
        if self.has(Capability::BaseInstance) {
            source
        } else {
            program::without_draw_parameters(source)
        }
    }

    fn check_sets(&self, sets: &[&[LayoutEntry]]) -> Result<()> {
        let kinds = || sets.iter().flat_map(|s| s.iter()).map(|e| e.kind);
        if kinds().any(|k| k == BindingKind::Storage) && !self.has(Capability::StorageBuffer) {
            return Err(Error::Unsupported("storage buffers".into()));
        }
        if kinds().any(|k| k == BindingKind::StorageTexture)
            && !self.has(Capability::ImageLoadStore)
        {
            return Err(Error::Unsupported("storage images".into()));
        }
        if kinds().any(|k| k == BindingKind::TexelBuffer) && !self.has(Capability::TextureBuffer) {
            return Err(Error::Unsupported("texture buffers".into()));
        }
        Ok(())
    }

    fn file_pipeline(&self, data: PipelineData, compute: bool) -> Pipeline {
        let program = data.program.raw;
        let id = self.insert(Kind::Program, program.0);
        self.pipelines()
            .borrow_mut()
            .insert(id.slot(), std::rc::Rc::new(data));
        Pipeline {
            program,
            id,
            compute,
        }
    }
}

impl Fixed {
    /// Sets the state. The winding flips: GL counts it with y up, Vulkan
    /// (whose images this layer lays out alike) with y down.
    pub(crate) unsafe fn apply(&self, gl: &glow::Context, indexed_blend: bool) {
        // SAFETY: state calls with valid enums on the current context.
        unsafe {
            match self.cull {
                Cull::None => gl.disable(glow::CULL_FACE),
                Cull::Front | Cull::Back => {
                    gl.enable(glow::CULL_FACE);
                    gl.cull_face(if self.cull == Cull::Front {
                        glow::FRONT
                    } else {
                        glow::BACK
                    });
                }
            }
            gl.front_face(match self.front_face {
                FrontFace::CounterClockwise => glow::CW,
                FrontFace::Clockwise => glow::CCW,
            });
            if let Some(depth) = self.depth {
                gl.enable(glow::DEPTH_TEST);
                gl.depth_func(convert::compare(depth.compare));
                gl.depth_mask(depth.write);
            } else {
                gl.disable(glow::DEPTH_TEST);
                gl.depth_mask(false);
            }
            if let Some(bias) = self.depth_bias {
                gl.enable(glow::POLYGON_OFFSET_FILL);
                gl.polygon_offset(bias.slope, bias.constant);
            } else {
                gl.disable(glow::POLYGON_OFFSET_FILL);
            }
            self.apply_blend(gl, indexed_blend);
        }
    }

    unsafe fn apply_blend(&self, gl: &glow::Context, indexed: bool) {
        use majestix_core::desc::ColorMask as M;
        // SAFETY: as in `apply`.
        unsafe {
            if !indexed {
                // One state for every target: the first target's.
                match self.colors.first().and_then(|c| c.blend) {
                    Some(b) => {
                        gl.enable(glow::BLEND);
                        gl.blend_func_separate(
                            convert::factor(b.color.src),
                            convert::factor(b.color.dst),
                            convert::factor(b.alpha.src),
                            convert::factor(b.alpha.dst),
                        );
                        gl.blend_equation_separate(
                            convert::blend_op(b.color.op),
                            convert::blend_op(b.alpha.op),
                        );
                    }
                    None => gl.disable(glow::BLEND),
                }
                let m = self.colors.first().map_or(M::ALL, |c| c.mask);
                gl.color_mask(
                    m.contains(M::R),
                    m.contains(M::G),
                    m.contains(M::B),
                    m.contains(M::A),
                );
                return;
            }
            for (i, c) in (0u32..).zip(&self.colors) {
                match c.blend {
                    Some(b) => {
                        gl.enable_draw_buffer(glow::BLEND, i);
                        gl.blend_func_separate_draw_buffer(
                            i,
                            convert::factor(b.color.src),
                            convert::factor(b.color.dst),
                            convert::factor(b.alpha.src),
                            convert::factor(b.alpha.dst),
                        );
                        gl.blend_equation_separate_draw_buffer(
                            i,
                            convert::blend_op(b.color.op),
                            convert::blend_op(b.alpha.op),
                        );
                    }
                    None => gl.disable_draw_buffer(glow::BLEND, i),
                }
                let m = c.mask;
                gl.color_mask_draw_buffer(
                    i,
                    m.contains(M::R),
                    m.contains(M::G),
                    m.contains(M::B),
                    m.contains(M::A),
                );
            }
        }
    }
}

/// Push constants live in a uniform block of at most 128 bytes, as Vulkan
/// guarantees.
fn check_push(push: u32) {
    assert!(push <= 128, "{push} bytes of push constants, past 128");
}
