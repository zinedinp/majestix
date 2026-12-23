//! The handles: plain numbers with the generation that says whether they
//! are live. What they point at stays until the frames that may use it have
//! finished, so a handle that was live when a command was recorded is safe
//! to follow then.

use std::ffi::c_void;
use std::ptr::NonNull;

use majestix_core::Id;
use majestix_core::desc::{
    BlockFormat, BufferUsage, Dimension, Extent, Format, LayoutEntry, TextureUsage, Topology,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_SAMPLER_DESC, ID3D12PipelineState, ID3D12Resource,
};
use windows::core::Interface as _;

use crate::root::RootLayout;

/// What a registry slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `raw`: its own resource, or 0 in a shared one; `owner`, `offset`:
    /// its memory.
    Buffer = 1,
    /// As [`Buffer`](Self::Buffer); `owner` 0: a swap chain's.
    Texture,
    TexelView,
    /// `raw`: a boxed `D3D12_SAMPLER_DESC`.
    Sampler,
    /// `raw`: a boxed [`PipelineData`].
    Pipeline,
    /// `raw`: a boxed [`SetData`].
    Set,
    /// `raw`, `owner`: the colour views; `offset`: the depth view plus 1.
    Target,
    /// `raw`, `owner`: shader-visible views a recording used.
    Views,
    /// `raw`: any other COM object.
    Object,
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
            7 => Self::Target,
            8 => Self::Views,
            _ => Self::Object,
        }
    }
}

/// A resource's COM pointer, borrowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Raw(NonNull<c_void>);

// SAFETY: Direct3D 12 resources are free-threaded.
unsafe impl Send for Raw {}
// SAFETY: as above.
unsafe impl Sync for Raw {}

impl Raw {
    pub fn of(resource: &ID3D12Resource) -> Self {
        Self(NonNull::new(resource.as_raw()).expect("a COM pointer"))
    }

    /// The resource. Callers checked the handle, so it lives.
    pub fn get(&self) -> &ID3D12Resource {
        // SAFETY: a live resource's pointer (see the module docs); `Raw` is
        // laid out as the pointer it wraps, as COM interfaces are.
        unsafe { &*(&raw const self.0).cast::<ID3D12Resource>() }
    }
}

/// Which heap a buffer lies in, by what legacy barriers may do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Home {
    /// Its state changes with its use.
    Free,
    /// In an upload or readback heap: one state for life, no barriers.
    Fixed,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) raw: Raw,
    pub(crate) id: Id,
    /// Its GPU address, `offset` included.
    pub(crate) gpu: u64,
    /// Where it starts in its resource, which other buffers may share.
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
    pub(crate) home: Home,
    /// Where the CPU has it mapped; 0: nowhere.
    pub(crate) mapped: usize,
}

impl Buffer {
    /// Its address for shaders and views.
    #[must_use]
    pub const fn gpu_address(&self) -> u64 {
        self.gpu
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture {
    pub(crate) raw: Raw,
    pub(crate) id: Id,
    pub(crate) format: Format,
    pub(crate) block: Option<BlockFormat>,
    pub(crate) extent: Extent,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) dimension: Dimension,
    pub(crate) usage: TextureUsage,
    /// The `DXGI_FORMAT` its colour and shader views have.
    pub(crate) view: u32,
    /// Render target views can be made of it.
    pub(crate) drawable: bool,
}

/// A buffer read as texels.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelView {
    pub(crate) id: Id,
    pub(crate) buffer: Buffer,
    pub(crate) format: Format,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub(crate) id: Id,
    pub(crate) desc: NonNull<D3D12_SAMPLER_DESC>,
}

// SAFETY: the description is never written after it was made.
unsafe impl Send for Sampler {}
// SAFETY: as above.
unsafe impl Sync for Sampler {}

/// What a pipeline handle stands for.
pub(crate) struct PipelineData {
    pub raw: ID3D12PipelineState,
    pub root: std::sync::Arc<RootLayout>,
    pub compute: bool,
    pub topology: Topology,
    /// Per vertex buffer binding.
    pub strides: Box<[u32]>,
    /// The storage bindings its shaders write, as `(set, binding)`.
    pub written: Box<[(u32, u32)]>,
    /// The sets its shaders use, by bit.
    pub sets: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    pub(crate) id: Id,
    pub(crate) data: NonNull<PipelineData>,
}

// SAFETY: the data is never written after it was made; pipelines and root
// signatures are free-threaded.
unsafe impl Send for Pipeline {}
// SAFETY: as above.
unsafe impl Sync for Pipeline {}

/// One storage or uniform buffer a set names, for legacy barriers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetBuffer {
    pub binding: u32,
    pub storage: bool,
    pub buffer: Buffer,
}

/// What a set handle stands for.
pub(crate) struct SetData {
    pub layout: Box<[LayoutEntry]>,
    /// Its range of the view heap, and its GPU address.
    pub views: Option<(majestix_core::arena::Range, u64)>,
    /// Its shared sampler table, by its key, and its GPU address.
    pub samplers: Option<(Box<[Id]>, u64)>,
    /// The dynamic uniforms' addresses and sizes, in binding order.
    pub dynamics: Box<[(u64, u64)]>,
    pub buffers: Box<[SetBuffer]>,
}

/// The resources of one set.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindSet {
    pub(crate) id: Id,
    pub(crate) data: NonNull<SetData>,
}

// SAFETY: as for `Pipeline`.
unsafe impl Send for BindSet {}
// SAFETY: as above.
unsafe impl Sync for BindSet {}

/// What a pass draws into.
#[derive(Debug)]
pub struct Target {
    pub(crate) id: Id,
    pub(crate) colors: Box<[Attachment]>,
    pub(crate) depth: Option<Attachment>,
    pub(crate) extent: Extent,
}

/// One attachment and its view.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Attachment {
    pub texture: Texture,
    pub mip: u32,
    pub layer: u32,
    pub view: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl Target {
    #[must_use]
    pub const fn extent(&self) -> Extent {
        self.extent
    }
}

macro_rules! by_slot {
    ($($t:ident),*) => {$(
        impl std::fmt::Debug for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, concat!(stringify!($t), "#{}"), self.id.slot())
            }
        }
    )*};
}

by_slot!(Buffer, Texture, TexelView, Sampler, Pipeline, BindSet);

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
