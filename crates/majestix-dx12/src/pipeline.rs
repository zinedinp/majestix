//! Pipelines from DXIL, and the library that keeps the driver's compiles
//! across runs.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

use majestix_core::backend::{Compute, Graphics, Shader};
use majestix_core::desc::{Constant, FrontFace, LayoutEntry, Rate, Topology};
use majestix_hlsl::{Built, Model, Uses};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{HSTRING, PCSTR, s};

use crate::Direct3D12;
use crate::convert;
use crate::device::{Device, Shared, lock};
use crate::error::{Error, Result};
use crate::handle::{Kind, Pipeline, PipelineData};
use crate::root::{RootKey, RootLayout};

/// Makes a stage's DXIL when a pipeline of it is made, for shaders that
/// only exist at run time. DXIL has no specialization constants, so each
/// set of values is a build of its own; one asked for twice is the
/// implementor's to keep.
pub trait Source: Send + Sync {
    /// The stage with `constants`, `(constant_id, value)`, for a device of
    /// shader model `model`: [`Model::DRAW_PARAMETERS`] or
    /// [`Model::FLOOR`].
    ///
    /// # Errors
    ///
    /// What the translation says.
    fn build(&self, constants: &[(u32, Constant)], model: Model) -> majestix_hlsl::Result<Vec<u8>>;
}

/// A shader stage's DXIL, as majestix-hlsl builds it: for shader model
/// 6.0, and for a vertex shader that reads its draw's first vertex or
/// instance a second build for 6.8, which has them as system values.
#[derive(Clone)]
pub struct Dxil(Code);

#[derive(Clone)]
enum Code {
    Made {
        floor: Cow<'static, [u8]>,
        draw_parameters: Option<Cow<'static, [u8]>>,
    },
    Source(Arc<dyn Source>),
}

impl Dxil {
    #[must_use]
    pub const fn new(floor: &'static [u8], draw_parameters: Option<&'static [u8]>) -> Self {
        Self(Code::Made {
            floor: Cow::Borrowed(floor),
            draw_parameters: match draw_parameters {
                Some(bytes) => Some(Cow::Borrowed(bytes)),
                None => None,
            },
        })
    }

    /// A stage `source` builds once its constants are known.
    #[must_use]
    pub fn from_source(source: Arc<dyn Source>) -> Self {
        Self(Code::Source(source))
    }
}

impl From<Built> for Dxil {
    fn from(built: Built) -> Self {
        Self(Code::Made {
            floor: Cow::Owned(built.floor),
            draw_parameters: built.draw_parameters.map(Cow::Owned),
        })
    }
}

impl std::fmt::Debug for Dxil {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Code::Made {
                floor,
                draw_parameters,
            } => f
                .debug_struct("Dxil")
                .field("floor", &floor.len())
                .field(
                    "draw_parameters",
                    &draw_parameters.as_ref().map(|d| d.len()),
                )
                .finish(),
            Code::Source(_) => f.write_str("Dxil(source)"),
        }
    }
}

/// What several threads make faster than one, in order.
pub(crate) fn parallel<D: Sync, T: Send>(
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

const fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

const NO_CODE: D3D12_SHADER_BYTECODE = D3D12_SHADER_BYTECODE {
    pShaderBytecode: std::ptr::null(),
    BytecodeLength: 0,
};

/// The code of `shader` for the device, and what it binds.
fn stage<'a>(s: &Shared, shader: &Shader<'a, Direct3D12>) -> Result<(Cow<'a, [u8]>, Uses)> {
    let bytes = match &shader.code.0 {
        Code::Source(source) => Cow::Owned(source.build(shader.constants, s.source_model())?),
        Code::Made { .. } if !shader.constants.is_empty() => {
            return Err(Error::Invalid(
                "DXIL has no specialization constants: give the stage as a `Source`",
            ));
        }
        Code::Made {
            draw_parameters: Some(bytes),
            ..
        } if s.paths.draw_parameters => Cow::Borrowed(&**bytes),
        Code::Made { floor, .. } => Cow::Borrowed(&**floor),
    };
    let uses = Uses::of(&bytes)?;
    Ok((bytes, uses))
}

fn key(
    s: &Shared,
    sets: &[&[LayoutEntry]],
    push: u32,
    uses: &[&Uses],
    vertices: bool,
) -> (RootKey, Box<[(u32, u32)]>) {
    let mut written: Vec<_> = uses.iter().flat_map(|u| u.written.clone()).collect();
    written.sort_unstable();
    written.dedup();
    let key = RootKey {
        sets: sets.iter().map(|s| s.to_vec()).collect(),
        push: push.div_ceil(4),
        bases: uses.iter().any(|u| u.bases),
        vertices,
        written: s.paths.uav_by_use.then(|| written.clone()),
    };
    (key, written.into())
}

fn half(value: f32) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a bias in depth units; `as` saturates"
    )]
    {
        value.round() as i32
    }
}

fn depth_stencil(desc: &Graphics<'_, Direct3D12>) -> D3D12_DEPTH_STENCIL_DESC {
    let keep = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_KEEP,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: desc.depth.is_some().into(),
        DepthWriteMask: if desc.depth.is_some_and(|d| d.write) {
            D3D12_DEPTH_WRITE_MASK_ALL
        } else {
            D3D12_DEPTH_WRITE_MASK_ZERO
        },
        DepthFunc: desc.depth.map_or(D3D12_COMPARISON_FUNC_ALWAYS, |d| {
            convert::compare(d.compare)
        }),
        StencilEnable: false.into(),
        StencilReadMask: 0,
        StencilWriteMask: 0,
        FrontFace: keep,
        BackFace: keep,
    }
}

fn rasterizer(desc: &Graphics<'_, Direct3D12>) -> D3D12_RASTERIZER_DESC {
    let bias = desc.depth_bias.unwrap_or_default();
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: convert::cull(desc.cull),
        // Both count as the picture lies on screen.
        FrontCounterClockwise: (desc.front_face == FrontFace::CounterClockwise).into(),
        DepthBias: half(bias.constant),
        DepthBiasClamp: bias.clamp,
        SlopeScaledDepthBias: bias.slope,
        DepthClipEnable: true.into(),
        MultisampleEnable: false.into(),
        AntialiasedLineEnable: false.into(),
        ForcedSampleCount: 0,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
    }
}

fn input(desc: &Graphics<'_, Direct3D12>) -> Result<Vec<D3D12_INPUT_ELEMENT_DESC>> {
    // The semantic SPIRV-Cross gives every input.
    const NAME: PCSTR = s!("TEXCOORD");
    desc.vertex_attributes
        .iter()
        .map(|a| {
            let instanced = desc
                .vertex_bindings
                .iter()
                .any(|b| b.binding == a.binding && b.rate == Rate::Instance);
            let format = convert::format(a.format)
                .ok_or(Error::Invalid("a vertex format Direct3D lacks"))?;
            Ok(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: NAME,
                SemanticIndex: a.location,
                Format: convert::dxgi(format),
                InputSlot: a.binding,
                AlignedByteOffset: a.offset,
                InputSlotClass: if instanced {
                    D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                } else {
                    D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA
                },
                InstanceDataStepRate: instanced.into(),
            })
        })
        .collect()
}

/// The root signature, borrowed for a description.
fn borrow(root: &RootLayout) -> ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: an interface option is laid out as its pointer; never
    // dropped, so the reference stays the layout's.
    unsafe { std::mem::transmute_copy(&root.raw) }
}

impl Shared {
    fn source_model(&self) -> Model {
        if self.paths.draw_parameters {
            Model::DRAW_PARAMETERS
        } else {
            Model::FLOOR
        }
    }
}

impl Device {
    /// The shader model a [`Source`] is asked for, for one that builds
    /// ahead.
    #[must_use]
    pub fn source_model(&self) -> Model {
        self.shared.source_model()
    }

    pub(crate) fn make_graphics(&self, desc: &Graphics<'_, Direct3D12>) -> Result<Pipeline> {
        let s = &*self.shared;
        s.alive()?;
        let (vertex, vertex_uses) = stage(s, &desc.vertex)?;
        let fragment = desc.fragment.as_ref().map(|f| stage(s, f)).transpose()?;
        let mut uses = vec![&vertex_uses];
        uses.extend(fragment.as_ref().map(|(_, u)| u));
        let (key, written) = key(
            s,
            desc.sets,
            desc.push,
            &uses,
            !desc.vertex_attributes.is_empty(),
        );
        let mut hash = Hash::new();
        hash.debug(&key);
        let root = s.root(key)?;
        if desc.colors.len() > 8 {
            return Err(Error::Invalid("more than 8 colour attachments"));
        }
        let elements = input(desc)?;
        let mut blends = [D3D12_RENDER_TARGET_BLEND_DESC::default(); 8];
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        for ((blend, format), c) in blends.iter_mut().zip(&mut targets).zip(desc.colors) {
            *blend = convert::blend(c);
            *format = convert::format(c.format)
                .map(convert::dxgi)
                .ok_or(Error::Invalid("a colour format Direct3D lacks"))?;
        }
        let depth = desc
            .depth_format
            .map(|f| convert::format(f).ok_or(Error::Invalid("a depth format Direct3D lacks")))
            .transpose()?;
        let raw_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: borrow(&root),
            VS: code(&vertex),
            PS: fragment.as_ref().map_or(NO_CODE, |(bytes, _)| code(bytes)),
            BlendState: D3D12_BLEND_DESC {
                AlphaToCoverageEnable: false.into(),
                IndependentBlendEnable: true.into(),
                RenderTarget: blends,
            },
            SampleMask: u32::MAX,
            RasterizerState: rasterizer(desc),
            DepthStencilState: depth_stencil(desc),
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elements.as_ptr(),
                NumElements: u32::try_from(elements.len()).unwrap_or(u32::MAX),
            },
            PrimitiveTopologyType: convert::topology_type(desc.topology),
            NumRenderTargets: u32::try_from(desc.colors.len()).unwrap_or(u32::MAX),
            RTVFormats: targets,
            DSVFormat: depth.map_or(DXGI_FORMAT_UNKNOWN, convert::dxgi),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        hash.bytes(&vertex);
        hash.bytes(fragment.as_ref().map_or(&[], |(bytes, _)| &**bytes));
        hash.debug(&desc.vertex_bindings);
        hash.debug(&(desc.vertex_attributes, desc.topology, desc.cull));
        hash.debug(&(desc.front_face, desc.depth, desc.depth_bias));
        hash.debug(&(desc.colors, desc.depth_format));
        let raw = s.cached(
            &hash.name(),
            // SAFETY: a complete description whose arrays live across the
            // calls.
            |library, name| unsafe { library.LoadGraphicsPipeline(name, &raw const raw_desc) },
            || unsafe { s.raw.CreateGraphicsPipelineState(&raw const raw_desc) },
        )?;
        let slots = desc.vertex_bindings.iter().map(|b| b.binding + 1).max();
        let mut strides = vec![0; slots.unwrap_or(0) as usize];
        if strides.len() > crate::command::VERTEX_SLOTS {
            return Err(Error::Invalid("more vertex buffers than a pipeline takes"));
        }
        for b in desc.vertex_bindings {
            strides[b.binding as usize] = b.stride;
        }
        Ok(s.pipeline(PipelineData {
            raw,
            root,
            compute: false,
            topology: desc.topology,
            strides: strides.into(),
            written,
            sets: uses.iter().fold(0, |sets, u| sets | u.sets),
        }))
    }

    pub(crate) fn make_compute(&self, desc: &Compute<'_, Direct3D12>) -> Result<Pipeline> {
        let s = &*self.shared;
        s.alive()?;
        let (bytes, uses) = stage(s, &desc.shader)?;
        let (key, written) = key(s, desc.sets, desc.push, &[&uses], false);
        let mut hash = Hash::new();
        hash.debug(&key);
        let root = s.root(key)?;
        let raw_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: borrow(&root),
            CS: code(&bytes),
            ..Default::default()
        };
        hash.bytes(&bytes);
        let raw = s.cached(
            &hash.name(),
            // SAFETY: as for graphics pipelines.
            |library, name| unsafe { library.LoadComputePipeline(name, &raw const raw_desc) },
            || unsafe { s.raw.CreateComputePipelineState(&raw const raw_desc) },
        )?;
        Ok(s.pipeline(PipelineData {
            raw,
            root,
            compute: true,
            topology: Topology::TriangleList,
            strides: Box::default(),
            written,
            sets: uses.sets,
        }))
    }

    pub(crate) fn open_library(&self, data: &[u8]) -> Result<()> {
        let s = &*self.shared;
        s.alive()?;
        let library = Library::new(&s.raw, data)?;
        *lock(&s.library) = Some(library);
        Ok(())
    }

    pub(crate) fn library_bytes(&self) -> Result<Vec<u8>> {
        lock(&self.shared.library)
            .as_ref()
            .map_or(Ok(Vec::new()), Library::bytes)
    }
}

impl Shared {
    /// The root signature of `key`, shared by the pipelines with it.
    fn root(&self, key: RootKey) -> Result<Arc<RootLayout>> {
        let mut roots = lock(&self.roots);
        if let Some(root) = roots.get(&key) {
            return Ok(root.clone());
        }
        let root = Arc::new(RootLayout::new(&self.raw, &key).map_err(|e| self.note(e))?);
        roots.insert(key, root.clone());
        Ok(root)
    }

    fn pipeline(&self, data: PipelineData) -> Pipeline {
        let data = NonNull::from(Box::leak(Box::new(data)));
        let id = self
            .registry
            .insert(Kind::Pipeline, data.as_ptr() as u64, 0, 0);
        Pipeline { id, data }
    }

    /// The pipeline `name` from the library, else made and kept in it.
    fn cached(
        &self,
        name: &str,
        load: impl FnOnce(
            &ID3D12PipelineLibrary,
            &HSTRING,
        ) -> windows::core::Result<ID3D12PipelineState>,
        make: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
    ) -> Result<ID3D12PipelineState> {
        let name = HSTRING::from(name);
        if let Some(library) = &*lock(&self.library)
            && let Ok(found) = load(&library.raw, &name)
        {
            return Ok(found);
        }
        // Without the lock: pipelines are compiled side by side.
        let new = self.run("a pipeline", make())?;
        if let Some(library) = &*lock(&self.library) {
            // Refused when another thread was first; it is only a cache.
            // SAFETY: live objects, a terminated name.
            let _ = unsafe { library.raw.StorePipeline(&name, &new) };
        }
        Ok(new)
    }
}

/// What a pipeline is made of, as a name: 128 bits of FNV-1a.
struct Hash([u64; 2]);

impl Hash {
    fn new() -> Self {
        let mut hash = Self([0xcbf2_9ce4_8422_2325, 0x6c62_272e_07bb_0142]);
        // Another version may build another root signature from the same key.
        hash.bytes(env!("CARGO_PKG_VERSION").as_bytes());
        hash
    }

    fn bytes(&mut self, bytes: &[u8]) {
        let len = (bytes.len() as u64).to_le_bytes();
        for &b in len.iter().chain(bytes) {
            self.0[0] = (self.0[0] ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            self.0[1] =
                (self.0[1].rotate_left(5) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn debug(&mut self, value: &impl std::fmt::Debug) {
        let mut text = String::new();
        let _ = write!(text, "{value:?}");
        self.bytes(text.as_bytes());
    }

    fn name(&self) -> String {
        format!("{:016x}{:016x}", self.0[0], self.0[1])
    }
}

/// The driver's compiled pipelines by name.
pub(crate) struct Library {
    raw: ID3D12PipelineLibrary,
    /// What it was made from, which it reads while it lives.
    _data: Box<[u8]>,
}

impl Library {
    /// From what [`bytes`](Self::bytes) gave; empty when that is damaged or
    /// another driver's.
    fn new(device: &ID3D12Device2, data: &[u8]) -> Result<Self> {
        let data: Box<[u8]> = envelope::open(data).unwrap_or_default().into();
        // SAFETY: the bytes live in the library beside it.
        let opened = unsafe { device.CreatePipelineLibrary(&data) };
        let (raw, data) = match opened {
            Ok(raw) => (raw, data),
            Err(_) if !data.is_empty() => {
                // SAFETY: an empty library.
                let raw = unsafe { device.CreatePipelineLibrary(&[]) };
                (
                    raw.map_err(Error::of("CreatePipelineLibrary"))?,
                    Box::default(),
                )
            }
            Err(e) => return Err(Error::of("CreatePipelineLibrary")(e)),
        };
        Ok(Self { raw, _data: data })
    }

    fn bytes(&self) -> Result<Vec<u8>> {
        // SAFETY: a plain query; the device's lock is held, so nothing is
        // stored meanwhile.
        let size = unsafe { self.raw.GetSerializedSize() };
        let mut data = vec![0; size];
        // SAFETY: as many bytes as it asked for.
        unsafe { self.raw.Serialize(&mut data) }.map_err(Error::of("Serialize"))?;
        Ok(envelope::seal(&data))
    }
}

/// The library's bytes with their length and a hash in front: a file cut
/// short never reaches the driver.
mod envelope {
    const MAGIC: &[u8; 4] = b"MXDC";
    const VERSION: u32 = 1;
    const HEAD: usize = 24;

    fn sum(data: &[u8]) -> u64 {
        let mut hash = super::Hash::new();
        hash.bytes(data);
        hash.0[0]
    }

    pub fn seal(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEAD + data.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&sum(data).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    pub fn open(sealed: &[u8]) -> Option<&[u8]> {
        let (head, data) = sealed.split_at_checked(HEAD)?;
        // The head the data would get is the head it has.
        let word = |v: u64, at: usize| head[at..at + 8] == v.to_le_bytes();
        (head[..4] == *MAGIC
            && head[4..8] == VERSION.to_le_bytes()
            && word(data.len() as u64, 8)
            && word(sum(data), 16))
        .then_some(data)
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn only_what_is_whole_opens() {
            let data: Vec<u8> = (0..=255).collect();
            let mut sealed = super::seal(&data);
            assert_eq!(super::open(&sealed), Some(&data[..]));
            assert_eq!(super::open(&sealed[..100]), None, "cut short");
            assert_eq!(super::open(&[]), None);
            sealed[100] ^= 1;
            assert_eq!(super::open(&sealed), None, "damaged");
        }
    }
}
