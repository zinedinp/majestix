//! Pipelines: a stage's shaders with their registers, and the state
//! objects around them.

use std::ptr::NonNull;

use majestix_core::backend::{Compute, Graphics};
use majestix_core::desc::{BindingKind, FrontFace, LayoutEntry, Rate};
use majestix_hlsl::flat::{Class, Flat};
use windows::Win32::Graphics::Direct3D11::*;
use windows::core::{PCSTR, s};

use crate::Direct3D11;
use crate::command::VERTEX_SLOTS;
use crate::convert;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::handle::{Drawing, Kind, Pipeline, PipelineData, Program, Slot, Stage};
use crate::shader::Dxbc;

/// The most bytes of push constants.
pub(crate) const MAX_PUSH: usize = 256;
/// The most sets a pipeline has.
pub(crate) const MAX_SETS: usize = 8;

type Layouts = Box<[Box<[LayoutEntry]>]>;

/// What several threads make faster than one, in order.
fn parallel<D: Sync, T: Send>(
    descs: &[D],
    make: impl Fn(&D) -> Result<T> + Sync,
) -> Vec<Result<T>> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let each = descs.len().div_ceil(threads).max(1);
    if descs.len() < 2 {
        return descs.iter().map(make).collect();
    }
    let make = &make;
    std::thread::scope(|scope| {
        let parts: Vec<_> = descs
            .chunks(each)
            .map(|part| scope.spawn(move || part.iter().map(make).collect::<Vec<_>>()))
            .collect();
        parts
            .into_iter()
            .flat_map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    })
}

fn layouts(sets: &[&[LayoutEntry]], push: u32) -> Result<(Layouts, usize)> {
    let push = push.next_multiple_of(16) as usize;
    if push > MAX_PUSH || sets.len() > MAX_SETS {
        return Err(Error::Invalid(
            "more than 256 bytes of push constants or 8 sets",
        ));
    }
    let sets = sets
        .iter()
        .map(|entries| {
            let mut entries: Box<[LayoutEntry]> = (*entries).into();
            entries.sort_by_key(|e| e.binding);
            entries
        })
        .collect();
    Ok((sets, push))
}

const fn holds(kind: BindingKind, class: Class) -> bool {
    use BindingKind as K;
    match class {
        Class::Uniform => matches!(kind, K::Uniform | K::UniformDynamic),
        Class::Read => matches!(kind, K::Storage | K::SampledTexture | K::TexelBuffer),
        Class::Write => matches!(kind, K::Storage | K::StorageTexture),
    }
}

/// Where `sets` hold what `flat`'s registers take.
fn stage(flat: &Flat, sets: &Layouts) -> Result<Stage> {
    let of = |class: Class| {
        flat.places
            .iter()
            .filter(|p| p.class == class)
            .map(|p| {
                let set = p.set as usize;
                let entries = sets.get(set).map_or(&[][..], |s| s);
                let entry = entries
                    .iter()
                    .position(|e| e.binding == p.binding && holds(e.kind, class))
                    .ok_or(Error::Invalid(
                        "a shader binds what the pipeline's sets don't have",
                    ))?;
                Ok(Slot {
                    set,
                    entry,
                    register: p.register as usize,
                    sampler: p.sampler.map(|s| s as usize),
                })
            })
            .collect::<Result<Box<[Slot]>>>()
    };
    Ok(Stage {
        uniforms: of(Class::Uniform)?,
        reads: of(Class::Read)?,
        writes: of(Class::Write)?,
        push: flat.push.map(|b| b as usize),
        bases: flat.bases.map(|b| b as usize),
    })
}

fn data(program: Program, stages: Box<[Stage]>, sets: Layouts, push: usize) -> PipelineData {
    let slots = |s: &Stage| {
        let all = s.uniforms.iter().chain(&s.reads).chain(&s.writes);
        all.fold(0u32, |used, slot| used | 1 << slot.set)
    };
    PipelineData {
        used: stages.iter().fold(0, |used, s| used | slots(s)),
        writes: stages.iter().any(|s| !s.writes.is_empty()),
        program,
        stages,
        sets,
        push,
    }
}

/// What a `Create*` call handed out.
fn made<T>(
    what: &'static str,
    create: impl FnOnce(*mut Option<T>) -> windows::core::Result<()>,
) -> Result<T> {
    let mut out = None;
    create(&raw mut out).map_err(Error::of(what))?;
    out.ok_or(Error::OutOfMemory)
}

fn whole(value: f32) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a bias in depth units; `as` saturates"
    )]
    {
        value.round() as i32
    }
}

fn depth_stencil(desc: &Graphics<'_, Direct3D11>) -> D3D11_DEPTH_STENCIL_DESC {
    let keep = D3D11_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D11_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
        StencilPassOp: D3D11_STENCIL_OP_KEEP,
        StencilFunc: D3D11_COMPARISON_ALWAYS,
    };
    D3D11_DEPTH_STENCIL_DESC {
        DepthEnable: desc.depth.is_some().into(),
        DepthWriteMask: if desc.depth.is_some_and(|d| d.write) {
            D3D11_DEPTH_WRITE_MASK_ALL
        } else {
            D3D11_DEPTH_WRITE_MASK_ZERO
        },
        DepthFunc: desc
            .depth
            .map_or(D3D11_COMPARISON_ALWAYS, |d| convert::compare(d.compare)),
        StencilEnable: false.into(),
        StencilReadMask: 0,
        StencilWriteMask: 0,
        FrontFace: keep,
        BackFace: keep,
    }
}

fn rasterizer(desc: &Graphics<'_, Direct3D11>) -> D3D11_RASTERIZER_DESC {
    let bias = desc.depth_bias.unwrap_or_default();
    D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: convert::cull(desc.cull),
        // Both count as the picture lies on screen.
        FrontCounterClockwise: (desc.front_face == FrontFace::CounterClockwise).into(),
        DepthBias: whole(bias.constant),
        DepthBiasClamp: bias.clamp,
        SlopeScaledDepthBias: bias.slope,
        DepthClipEnable: true.into(),
        ScissorEnable: true.into(),
        MultisampleEnable: false.into(),
        AntialiasedLineEnable: false.into(),
    }
}

fn input(
    device: &ID3D11Device,
    desc: &Graphics<'_, Direct3D11>,
    code: &[u8],
) -> Result<Option<ID3D11InputLayout>> {
    // The semantic SPIRV-Cross gives every input.
    const NAME: PCSTR = s!("TEXCOORD");
    if desc.vertex_attributes.is_empty() {
        return Ok(None);
    }
    let elements = desc
        .vertex_attributes
        .iter()
        .map(|a| {
            let instanced = desc
                .vertex_bindings
                .iter()
                .any(|b| b.binding == a.binding && b.rate == Rate::Instance);
            let format = convert::format(a.format)
                .ok_or(Error::Invalid("a vertex format Direct3D lacks"))?;
            Ok(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: NAME,
                SemanticIndex: a.location,
                Format: convert::dxgi(format),
                InputSlot: a.binding,
                AlignedByteOffset: a.offset,
                InputSlotClass: if instanced {
                    D3D11_INPUT_PER_INSTANCE_DATA
                } else {
                    D3D11_INPUT_PER_VERTEX_DATA
                },
                InstanceDataStepRate: instanced.into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // SAFETY: complete descriptions, the vertex shader's own code.
    let layout = made("CreateInputLayout", |out| unsafe {
        device.CreateInputLayout(&elements, code, Some(out))
    })?;
    Ok(Some(layout))
}

/// A graphics pipeline; needs the device alone, so any thread makes it.
pub(crate) fn graphics(
    device: &ID3D11Device,
    desc: &Graphics<'_, Direct3D11>,
) -> Result<PipelineData> {
    if desc.colors.len() > 8 {
        return Err(Error::Invalid("more than 8 colour attachments"));
    }
    let (sets, push) = layouts(desc.sets, desc.push)?;
    let vertex = Dxbc::open(&desc.vertex)?;
    let fragment = desc.fragment.as_ref().map(Dxbc::open).transpose()?;
    let mut stages = vec![stage(&vertex, &sets)?];
    if let Some(fragment) = &fragment {
        let stage = stage(fragment, &sets)?;
        // They share their numbers.
        if stage.writes.iter().any(|w| w.register < desc.colors.len()) {
            return Err(Error::Invalid(
                "more than 8 colour attachments and written resources",
            ));
        }
        stages.push(stage);
    }
    let mut blends = [D3D11_RENDER_TARGET_BLEND_DESC::default(); 8];
    for (blend, c) in blends.iter_mut().zip(desc.colors) {
        *blend = convert::blend(c);
    }
    let blend = D3D11_BLEND_DESC {
        AlphaToCoverageEnable: false.into(),
        IndependentBlendEnable: true.into(),
        RenderTarget: blends,
    };
    let depth = depth_stencil(desc);
    let raster = rasterizer(desc);
    let slots = desc.vertex_bindings.iter().map(|b| b.binding + 1).max();
    let mut strides = vec![0; slots.unwrap_or(0) as usize];
    if strides.len() > VERTEX_SLOTS {
        return Err(Error::Invalid("more vertex buffers than a pipeline takes"));
    }
    for b in desc.vertex_bindings {
        strides[b.binding as usize] = b.stride;
    }
    // SAFETY (all): complete descriptions and code that live across the
    // calls.
    let drawing = Drawing {
        vertex: made("CreateVertexShader", |out| unsafe {
            device.CreateVertexShader(&vertex.code, None, Some(out))
        })?,
        fragment: fragment
            .as_ref()
            .map(|f| {
                made("CreatePixelShader", |out| unsafe {
                    device.CreatePixelShader(&f.code, None, Some(out))
                })
            })
            .transpose()?,
        layout: input(device, desc, &vertex.code)?,
        blend: made("CreateBlendState", |out| unsafe {
            device.CreateBlendState(&raw const blend, Some(out))
        })?,
        depth: made("CreateDepthStencilState", |out| unsafe {
            device.CreateDepthStencilState(&raw const depth, Some(out))
        })?,
        raster: made("CreateRasterizerState", |out| unsafe {
            device.CreateRasterizerState(&raw const raster, Some(out))
        })?,
        topology: desc.topology,
        strides: strides.into(),
    };
    Ok(data(
        Program::Graphics(Box::new(drawing)),
        stages.into(),
        sets,
        push,
    ))
}

/// A compute pipeline, as [`graphics`].
pub(crate) fn compute(
    device: &ID3D11Device,
    desc: &Compute<'_, Direct3D11>,
) -> Result<PipelineData> {
    let (sets, push) = layouts(desc.sets, desc.push)?;
    let flat = Dxbc::open(&desc.shader)?;
    let stage = stage(&flat, &sets)?;
    // SAFETY: the code lives across the call.
    let shader = made("CreateComputeShader", |out| unsafe {
        device.CreateComputeShader(&flat.code, None, Some(out))
    })?;
    Ok(data(Program::Compute(shader), [stage].into(), sets, push))
}

impl Device {
    fn file_pipeline(&self, made: Result<PipelineData>) -> Result<Pipeline> {
        let s = &*self.shared;
        let data = made.map_err(|e| s.note(e))?;
        let (id, data): (_, NonNull<PipelineData>) = s.file(Kind::Pipeline, data);
        Ok(Pipeline { id, data })
    }

    pub(crate) fn make_pipeline<D>(
        &self,
        desc: &D,
        make: impl Fn(&ID3D11Device, &D) -> Result<PipelineData>,
    ) -> Result<Pipeline> {
        self.shared.alive()?;
        self.file_pipeline(make(&self.shared.raw, desc))
    }

    pub(crate) fn make_all<D: Sync>(
        &self,
        descs: &[D],
        make: impl Fn(&ID3D11Device, &D) -> Result<PipelineData> + Sync,
    ) -> Vec<Result<Pipeline>> {
        let raw = &self.shared.raw;
        parallel(descs, |d| make(raw, d))
            .into_iter()
            .map(|made| self.file_pipeline(made))
            .collect()
    }
}
