//! Pipelines: a program with its fixed-function state and vertex layout,
//! applied when bound.

use glow::{HasContext, NativeVertexArray};
use majestix_core::desc::{
    BindingKind, ColorTarget, Cull, DepthBias, DepthTest, FrontFace, LayoutEntry, VertexAttribute,
    VertexBinding,
};
use numerobis::gl::Capability;

use super::program::{self, Alias, Pending, Program, Stage};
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
        let job = self.start_graphics(desc, aliases)?;
        self.finish_job(job)
    }

    /// A compute pipeline.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without [`Capability::ComputeShader`] (and as
    /// for graphics pipelines); [`Error::Compile`] or [`Error::Link`].
    pub fn create_compute_pipeline(&self, desc: &Compute<'_>) -> Result<Pipeline> {
        let job = self.start_compute(desc)?;
        self.finish_job(job)
    }

    /// Checks `desc` and starts its program.
    fn start_graphics(&self, desc: &Graphics<'_>, aliases: &[Alias<'_>]) -> Result<Job> {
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
        let shape = Shape::Graphics {
            fixed: Fixed {
                topology: convert::topology(desc.topology),
                cull: desc.cull,
                front_face: desc.front_face,
                depth: desc.depth,
                depth_bias: desc.depth_bias,
                colors: desc.colors.to_vec(),
            },
            bindings: desc.vertex_bindings.to_vec(),
            attributes: desc.vertex_attributes.to_vec(),
        };
        Job::start(self, stages, shape, desc.sets, aliases)
    }

    /// Checks `desc` and starts its program.
    fn start_compute(&self, desc: &Compute<'_>) -> Result<Job> {
        if !self.has(Capability::ComputeShader) {
            return Err(Error::Unsupported("compute shaders".into()));
        }
        self.check_sets(desc.sets)?;
        check_push(desc.push);
        let stages = vec![Stage {
            kind: glow::COMPUTE_SHADER,
            name: "compute",
            source: self.prepare(&desc.shader),
        }];
        Job::start(self, stages, Shape::Compute, desc.sets, &[])
    }

    /// Waits for `job`'s program and files the pipeline.
    fn finish_job(&self, job: Job) -> Result<Pipeline> {
        let sets: Vec<&[LayoutEntry]> = job.sets.iter().map(Vec::as_slice).collect();
        let aliases: Vec<Alias<'_>> = job
            .aliases
            .iter()
            .map(|(name, set, binding)| Alias {
                name,
                set: *set,
                binding: *binding,
            })
            .collect();
        let program = program::finish(self, job.pending, &sets, &aliases)?;
        let data = match job.shape {
            Shape::Graphics {
                fixed,
                bindings,
                attributes,
            } => {
                // SAFETY: a fresh vertex array, owned by the pipeline.
                let vao = match unsafe { self.gl().create_vertex_array() } {
                    Ok(vao) => vao,
                    Err(e) => {
                        // SAFETY: the program just linked, nothing else holds it.
                        unsafe { self.gl().delete_program(program.raw) };
                        return Err(Error::Create(e));
                    }
                };
                PipelineData {
                    fixed: Some(fixed),
                    bindings,
                    attributes,
                    vao: Some(vao),
                    program,
                }
            }
            Shape::Compute => PipelineData {
                program,
                fixed: None,
                bindings: Vec::new(),
                attributes: Vec::new(),
                vao: None,
            },
        };
        let compute = data.fixed.is_none();
        Ok(self.file_pipeline(data, compute))
    }

    /// A stage's GLSL as this context compiles it: constants defined,
    /// draw parameters off where base instances are emulated.
    fn prepare(&self, shader: &Shader<'_>) -> std::borrow::Cow<'static, str> {
        let source = program::specialize(shader.code, shader.constants);
        let source = if self.has(Capability::BaseInstance) {
            source
        } else {
            program::without_draw_parameters(source)
        };
        // Owned: a batch keeps it past the description.
        std::borrow::Cow::Owned(source.into_owned())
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

/// What a pipeline is besides its program.
enum Shape {
    Graphics {
        fixed: Fixed,
        bindings: Vec<VertexBinding>,
        attributes: Vec<VertexAttribute>,
    },
    Compute,
}

/// A pipeline whose program is compiling.
struct Job {
    pending: Pending,
    shape: Shape,
    sets: Vec<Vec<LayoutEntry>>,
    /// Each alias's name, set and binding.
    aliases: Vec<(String, u32, u32)>,
}

impl Job {
    fn start(
        device: &Device,
        stages: Vec<Stage<'static>>,
        shape: Shape,
        sets: &[&[LayoutEntry]],
        aliases: &[Alias<'_>],
    ) -> Result<Self> {
        Ok(Self {
            pending: program::start(device, stages)?,
            shape,
            sets: sets.iter().map(|s| s.to_vec()).collect(),
            aliases: aliases
                .iter()
                .map(|a| (a.name.to_owned(), a.set, a.binding))
                .collect(),
        })
    }
}

/// Pipelines compiling side by side: each is started as it is added, and
/// none is waited on until [`finish`](Self::finish). Where the driver has
/// `KHR_parallel_shader_compile` ([`Device::compiles_in_parallel`]) its
/// threads work on all at once while the host draws a loading screen,
/// asking [`is_ready`](Self::is_ready); elsewhere they compile as added.
///
/// Dropped unfinished, it deletes what it started.
pub struct PipelineBatch {
    device: Device,
    jobs: Vec<std::result::Result<Job, Error>>,
}

impl PipelineBatch {
    #[must_use]
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            jobs: Vec::new(),
        }
    }

    /// Starts a graphics pipeline; its index in [`finish`](Self::finish)'s
    /// results.
    ///
    /// # Panics
    ///
    /// As [`Device::create_graphics_pipeline`].
    pub fn add_graphics(&mut self, desc: &Graphics<'_>) -> usize {
        self.add_graphics_named(desc, &[])
    }

    /// As [`add_graphics`](Self::add_graphics), with `aliases` as
    /// [`Device::create_graphics_pipeline_named`] takes them.
    ///
    /// # Panics
    ///
    /// As [`Device::create_graphics_pipeline`].
    pub fn add_graphics_named(&mut self, desc: &Graphics<'_>, aliases: &[Alias<'_>]) -> usize {
        let job = self.device.start_graphics(desc, aliases);
        self.jobs.push(job);
        self.jobs.len() - 1
    }

    /// Starts a compute pipeline; its index in [`finish`](Self::finish)'s
    /// results.
    pub fn add_compute(&mut self, desc: &Compute<'_>) -> usize {
        let job = self.device.start_compute(desc);
        self.jobs.push(job);
        self.jobs.len() - 1
    }

    /// How many are added.
    #[must_use]
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// How many [`finish`](Self::finish) would not wait for: for a
    /// progress bar. All of them where the driver doesn't compile in
    /// parallel.
    #[must_use]
    pub fn ready_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| {
                j.as_ref()
                    .map_or(true, |job| program::ready(&self.device, &job.pending))
            })
            .count()
    }

    /// Whether [`finish`](Self::finish) would return without waiting.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.ready_count() == self.jobs.len()
    }

    /// The pipelines, in the order added; waits for those not ready.
    ///
    /// # Errors
    ///
    /// Each as [`Device::create_graphics_pipeline`] or
    /// [`Device::create_compute_pipeline`] fails.
    #[must_use]
    pub fn finish(mut self) -> Vec<Result<Pipeline>> {
        std::mem::take(&mut self.jobs)
            .into_iter()
            .map(|job| job.and_then(|job| self.device.finish_job(job)))
            .collect()
    }
}

impl Drop for PipelineBatch {
    fn drop(&mut self) {
        for job in self.jobs.drain(..).flatten() {
            program::discard(&self.device, job.pending);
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
