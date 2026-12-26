//! The handles: plain numbers with the generation that says whether they
//! are live, and where their data lies. The data stays until no recording
//! is open that may have used it; it is followed only with the device or a
//! recording at hand, which stay on their thread.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

use majestix_core::Id;
use majestix_core::desc::{
    BlockFormat, BufferUsage, Dimension, Extent, Format, LayoutEntry, TextureUsage, Topology,
};
use windows::Win32::Graphics::Direct3D11::*;

use crate::memory::Host;
use crate::memory::readback::Part;

/// What a registry slot holds; `raw` is the boxed data's address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Buffer = 1,
    Texture,
    TexelView,
    Sampler,
    Pipeline,
    Set,
    Target,
}

impl majestix_core::Kind for Kind {
    fn tag(self) -> u8 {
        self as u8
    }

    fn from_tag(tag: u8) -> Self {
        match tag {
            1 => Self::Buffer,
            2 => Self::Texture,
            3 => Self::TexelView,
            4 => Self::Sampler,
            5 => Self::Pipeline,
            6 => Self::Set,
            _ => Self::Target,
        }
    }
}

/// Where a buffer lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Home {
    /// GPU memory (`D3D11_USAGE_DEFAULT`).
    Device,
    /// Written by the CPU: a dynamic buffer where the GPU reads it, CPU
    /// memory where only copies do.
    Upload,
    /// CPU memory that copies reach through staging resources.
    Readback,
}

/// What a buffer handle stands for.
pub(crate) struct BufferData {
    /// What the GPU reads; none where only copies read or write it.
    pub raw: Option<ID3D11Buffer>,
    /// Its bytes on the CPU.
    pub host: Option<Host>,
    pub home: Home,
    pub size: u64,
    /// `raw` binds as a constant buffer; else uniforms are copied into one.
    pub constants: bool,
    /// `raw` is written in place (`MAP_WRITE_NO_OVERWRITE`), else whole.
    pub in_place: bool,
    /// Counts what changed its bytes, for uniforms copied out of it.
    pub writes: Cell<u64>,
    /// Copies into it that weren't fetched yet, oldest first.
    pub parts: RefCell<Vec<Part>>,
}

impl BufferData {
    pub fn wrote(&self) {
        self.writes.set(self.writes.get() + 1);
    }
}

/// A mip, and a layer or all of them.
pub(crate) type Slice = (u32, Option<u32>);

/// A view of a part of a texture, made at first use.
#[derive(Clone)]
pub(crate) enum PartView {
    Read(ID3D11ShaderResourceView),
    Color(ID3D11RenderTargetView),
    Depth(ID3D11DepthStencilView),
    Write(ID3D11UnorderedAccessView),
}

/// The copy of a texture that is sampled while the same draw or dispatch
/// writes the texture.
pub(crate) struct Twin {
    pub raw: ID3D11Resource,
    pub read: ID3D11ShaderResourceView,
}

/// What a texture handle stands for.
pub(crate) struct TextureData {
    pub raw: ID3D11Resource,
    /// All of it, for shaders.
    pub read: Option<ID3D11ShaderResourceView>,
    pub views: RefCell<Vec<(Slice, PartView)>>,
    pub twin: RefCell<Option<Twin>>,
    /// The twin lacks what was written since.
    pub stale: Cell<bool>,
}

/// What a texel view stands for.
pub(crate) struct TexelData {
    pub read: ID3D11ShaderResourceView,
}

/// A stage's binding: which resource of which set, and its register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub set: usize,
    /// Its place in the set's layout, by binding.
    pub entry: usize,
    pub register: usize,
    pub sampler: Option<usize>,
}

/// What a stage binds.
#[derive(Debug, Default)]
pub(crate) struct Stage {
    pub uniforms: Box<[Slot]>,
    pub reads: Box<[Slot]>,
    pub writes: Box<[Slot]>,
    /// The register of push constants, and of a draw's first vertex and
    /// instance.
    pub push: Option<usize>,
    pub bases: Option<usize>,
}

/// The state of a graphics pipeline.
pub(crate) struct Drawing {
    pub vertex: ID3D11VertexShader,
    pub fragment: Option<ID3D11PixelShader>,
    pub layout: Option<ID3D11InputLayout>,
    pub blend: ID3D11BlendState,
    pub depth: ID3D11DepthStencilState,
    pub raster: ID3D11RasterizerState,
    pub topology: Topology,
    /// Per vertex buffer binding.
    pub strides: Box<[u32]>,
}

pub(crate) enum Program {
    Graphics(Box<Drawing>),
    Compute(ID3D11ComputeShader),
}

/// What a pipeline handle stands for.
pub(crate) struct PipelineData {
    pub program: Program,
    /// Vertex and fragment, or compute alone.
    pub stages: Box<[Stage]>,
    /// The set layouts, each by binding.
    pub sets: Box<[Box<[LayoutEntry]>]>,
    /// The sets its shaders use, by bit.
    pub used: u32,
    /// Bytes of push constants, whole constants of 16.
    pub push: usize,
    pub writes: bool,
}

/// One resource of a set.
pub(crate) enum Held {
    Uniform {
        buffer: Buffer,
        offset: u64,
        size: u64,
        /// Which of the offsets given at bind it adds.
        dynamic: Option<usize>,
    },
    Storage {
        buffer: Buffer,
        read: ID3D11ShaderResourceView,
        /// None in upload memory, which shaders don't write.
        write: Option<ID3D11UnorderedAccessView>,
    },
    Sampled {
        texture: Texture,
        read: ID3D11ShaderResourceView,
        sampler: ID3D11SamplerState,
    },
    Texels {
        buffer: Buffer,
        read: ID3D11ShaderResourceView,
    },
    Image {
        texture: Texture,
        write: ID3D11UnorderedAccessView,
    },
}

/// What a set handle stands for, both by binding.
pub(crate) struct SetData {
    pub layout: Box<[LayoutEntry]>,
    pub entries: Box<[Held]>,
    /// How many offsets a bind gives.
    pub dynamics: usize,
}

/// The views of a target's attachments.
#[derive(Clone, Default)]
pub(crate) struct TargetData {
    pub colors: Box<[Option<ID3D11RenderTargetView>]>,
    pub depth: Option<ID3D11DepthStencilView>,
    /// The depth attachment has stencil, too.
    pub stencil: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) id: Id,
    pub(crate) data: NonNull<BufferData>,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture {
    pub(crate) id: Id,
    pub(crate) data: NonNull<TextureData>,
    pub(crate) format: Format,
    pub(crate) block: Option<BlockFormat>,
    pub(crate) extent: Extent,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) dimension: Dimension,
    pub(crate) usage: TextureUsage,
    /// The `DXGI_FORMAT` its colour and shader views have.
    pub(crate) view: u32,
    /// Render target or depth views can be made of it.
    pub(crate) drawable: bool,
}

/// A buffer read as texels.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelView {
    pub(crate) id: Id,
    pub(crate) data: NonNull<TexelData>,
    pub(crate) buffer: Buffer,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub(crate) id: Id,
    pub(crate) data: NonNull<ID3D11SamplerState>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    pub(crate) id: Id,
    pub(crate) data: NonNull<PipelineData>,
}

/// The resources of one set.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindSet {
    pub(crate) id: Id,
    pub(crate) data: NonNull<SetData>,
}

macro_rules! handle {
    ($($t:ident => $data:ty),*) => {$(
        // SAFETY: a handle is a number and an address, followed only with
        // the device or a recording at hand, which stay on one thread.
        unsafe impl Send for $t {}
        // SAFETY: as above.
        unsafe impl Sync for $t {}

        impl $t {
            /// What it stands for. Callers checked the handle, so it lives.
            pub(crate) const fn data(&self) -> &$data {
                // SAFETY: a live handle's data (see the module docs), only
                // ever borrowed shared.
                unsafe { self.data.as_ref() }
            }
        }

        impl std::fmt::Debug for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, concat!(stringify!($t), "#{}"), self.id.slot())
            }
        }
    )*};
}

handle!(
    Target => TargetData, Buffer => BufferData, Texture => TextureData, TexelView => TexelData,
    Sampler => ID3D11SamplerState, Pipeline => PipelineData, BindSet => SetData
);

/// What a pass draws into. Its views go as it is retired, not as it drops:
/// a window's images can't change while one is left.
pub struct Target {
    pub(crate) id: Id,
    pub(crate) data: NonNull<TargetData>,
    pub(crate) extent: Extent,
}

impl Target {
    #[must_use]
    pub const fn extent(&self) -> Extent {
        self.extent
    }
}

impl majestix_core::backend::Buffer for Buffer {
    fn size(&self) -> u64 {
        self.size
    }

    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

impl majestix_core::backend::Texture for Texture {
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
