//! The handles: `Copy`, each carrying its slot in the device's generation
//! table ([`Id`]) next to the GL name, plus what commands check against.
//! A retired or foreign handle fails the check and panics instead of
//! naming a deleted (and maybe reused) GL object.

use glow::{NativeBuffer, NativeProgram, NativeQuery, NativeSampler, NativeTexture};
use majestix_core::desc::{BlockFormat, BufferUsage, Dimension, Extent, Format, TextureUsage};

pub use majestix_core::Id;

/// What kind of GL object a registry slot holds, so the device knows how
/// to delete it.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Buffer = 1,
    Texture,
    Sampler,
    Program,
    Framebuffer,
    VertexArray,
    Query,
}

impl majestix_core::Kind for Kind {
    fn tag(self) -> u8 {
        self as u8
    }

    fn from_tag(tag: u8) -> Self {
        match tag {
            1 => Self::Buffer,
            2 => Self::Texture,
            3 => Self::Sampler,
            4 => Self::Program,
            5 => Self::Framebuffer,
            6 => Self::VertexArray,
            _ => Self::Query,
        }
    }
}

/// A buffer, with its size and usage, which commands are checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) raw: NativeBuffer,
    pub(crate) id: Id,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
}

impl Buffer {
    #[must_use]
    pub fn raw(&self) -> NativeBuffer {
        self.raw
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub fn usage(&self) -> BufferUsage {
        self.usage
    }

    /// Panics unless made with `usage`; `what` is the command.
    pub(crate) fn require(&self, usage: BufferUsage, what: &str) {
        assert!(
            self.usage.contains(usage),
            "{what} a buffer without {usage:?}"
        );
    }

    /// Panics unless `offset..offset + size` lies in the buffer.
    pub(crate) fn check_range(&self, offset: u64, size: u64, what: &str) {
        assert!(
            offset.checked_add(size).is_some_and(|end| end <= self.size),
            "{what} {offset}+{size} past a buffer of {}",
            self.size
        );
    }
}

/// The texture target of `dimension`.
pub(crate) const fn target(dimension: Dimension) -> u32 {
    match dimension {
        Dimension::D2 => glow::TEXTURE_2D,
        Dimension::D2Array => glow::TEXTURE_2D_ARRAY,
        Dimension::D3 => glow::TEXTURE_3D,
        Dimension::Cube => glow::TEXTURE_CUBE_MAP,
    }
}

/// A texture, with its format, size and levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture {
    pub(crate) raw: NativeTexture,
    pub(crate) id: Id,
    /// What shaders read: a block format's [`BlockFormat::decoded`].
    pub(crate) format: Format,
    /// The block-compressed format it holds, if it holds one.
    pub(crate) block: Option<BlockFormat>,
    pub(crate) extent: Extent,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
    pub(crate) dimension: Dimension,
    pub(crate) usage: TextureUsage,
}

impl Texture {
    #[must_use]
    pub fn raw(&self) -> NativeTexture {
        self.raw
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }

    #[must_use]
    pub fn format(&self) -> Format {
        self.format
    }

    /// Its block-compressed format; `None` for texels.
    #[must_use]
    pub fn block_format(&self) -> Option<BlockFormat> {
        self.block
    }

    #[must_use]
    pub fn extent(&self) -> Extent {
        self.extent
    }

    #[must_use]
    pub fn mips(&self) -> u32 {
        self.mips
    }

    #[must_use]
    pub fn layers(&self) -> u32 {
        self.layers
    }

    #[must_use]
    pub fn dimension(&self) -> Dimension {
        self.dimension
    }

    #[must_use]
    pub fn usage(&self) -> TextureUsage {
        self.usage
    }
}

/// A buffer texture (`samplerBuffer`): a buffer's bytes read as texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelView {
    pub(crate) raw: NativeTexture,
    pub(crate) id: Id,
    pub(crate) format: Format,
    pub(crate) buffer: Buffer,
}

impl TexelView {
    #[must_use]
    pub fn raw(&self) -> NativeTexture {
        self.raw
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }

    #[must_use]
    pub fn format(&self) -> Format {
        self.format
    }

    #[must_use]
    pub fn buffer(&self) -> Buffer {
        self.buffer
    }
}

/// A sampler object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub(crate) raw: NativeSampler,
    pub(crate) id: Id,
}

impl Sampler {
    #[must_use]
    pub fn raw(&self) -> NativeSampler {
        self.raw
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }
}

/// A query object: a timestamp, or a count between
/// [`Commands::begin_query`](crate::Commands::begin_query) and its end.
/// Its result is read by [`Device::query_results`](crate::Device::query_results).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Query {
    pub(crate) raw: NativeQuery,
    pub(crate) id: Id,
}

impl Query {
    #[must_use]
    pub fn raw(&self) -> NativeQuery {
        self.raw
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }
}

/// A linked program with its fixed-function state: a graphics or compute
/// pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    pub(crate) program: NativeProgram,
    pub(crate) id: Id,
    pub(crate) compute: bool,
}

impl Pipeline {
    #[must_use]
    pub fn raw(&self) -> NativeProgram {
        self.program
    }

    #[must_use]
    pub fn id(&self) -> Id {
        self.id
    }

    #[must_use]
    pub fn is_compute(&self) -> bool {
        self.compute
    }
}
