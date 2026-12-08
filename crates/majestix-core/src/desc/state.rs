//! Fixed-function state: how primitives are assembled, culled, tested and
//! blended, and how textures are sampled. Named as Vulkan names it; the
//! backends lower each value.

use super::Format;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Topology {
    PointList,
    LineList,
    LineStrip,
    #[default]
    TriangleList,
    TriangleStrip,
    TriangleFan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Cull {
    #[default]
    None,
    Front,
    Back,
}

/// Which winding faces front, in framebuffer coordinates as Vulkan counts
/// them (y down).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FrontFace {
    #[default]
    CounterClockwise,
    Clockwise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

/// The depth test: compare, and whether passing fragments write depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthTest {
    pub compare: Compare,
    pub write: bool,
}

/// `constant + slope * max slope`, clamped to `clamp` when nonzero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DepthBias {
    pub constant: f32,
    pub slope: f32,
    pub clamp: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Factor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    ConstantColor,
    OneMinusConstantColor,
    /// `min(src.a, 1 - dst.a)` for colour, 1 for alpha.
    SrcAlphaSaturate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// `src * factor (op) dst * factor` for colour or alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    pub src: Factor,
    pub dst: Factor,
    pub op: BlendOp,
}

/// Blending of one colour target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Blend {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

impl Blend {
    /// Premultiplied-free alpha blending: `src.a * src + (1 - src.a) * dst`.
    pub const ALPHA: Self = Self {
        color: BlendComponent {
            src: Factor::SrcAlpha,
            dst: Factor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src: Factor::One,
            dst: Factor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
    };

    /// Premultiplied alpha, the colour already multiplied by its alpha
    /// (egui, most UI and compositing): `src + (1 - src.a) * dst`. Alpha
    /// as `src.a * (1 - dst.a) + dst.a`, which is the same coverage as
    /// `src.a + (1 - src.a) * dst.a` (egui-wgpu's state, so a UI renders
    /// alike on both).
    pub const PREMULTIPLIED: Self = Self {
        color: BlendComponent {
            src: Factor::One,
            dst: Factor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src: Factor::OneMinusDstAlpha,
            dst: Factor::One,
            op: BlendOp::Add,
        },
    };
}

crate::flags! {
    /// The channels a colour target writes.
    pub struct ColorMask {
        R = 1 << 0,
        G = 1 << 1,
        B = 1 << 2,
        A = 1 << 3,
    }
}

impl ColorMask {
    pub const ALL: Self = Self::R.with(Self::G).with(Self::B).with(Self::A);
}

/// One colour target of a pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorTarget {
    pub format: Format,
    pub blend: Option<Blend>,
    pub mask: ColorMask,
}

impl ColorTarget {
    /// `format`, all channels written, no blending.
    #[must_use]
    pub const fn new(format: Format) -> Self {
        Self {
            format,
            blend: None,
            mask: ColorMask::ALL,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexType {
    U16,
    U32,
}

impl IndexType {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// Whether a vertex buffer advances per vertex or per instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Rate {
    #[default]
    Vertex,
    Instance,
}

/// A vertex buffer binding: its stride and rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexBinding {
    pub binding: u32,
    pub stride: u32,
    pub rate: Rate,
}

/// A vertex attribute: shader `location`, read from `binding` at `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: Format,
    pub offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Filter {
    #[default]
    Nearest,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    #[default]
    ClampToEdge,
    ClampToBorder,
}

/// How a sampler filters and addresses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    pub mag: Filter,
    pub min: Filter,
    pub mipmap: Filter,
    /// u, v, w.
    pub address: [AddressMode; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    /// Anisotropic filtering up to this many samples, where offered.
    pub anisotropy: Option<f32>,
    /// A depth comparison sampler (shadow maps).
    pub compare: Option<Compare>,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            mag: Filter::Nearest,
            min: Filter::Nearest,
            mipmap: Filter::Nearest,
            address: [AddressMode::ClampToEdge; 3],
            min_lod: 0.0,
            max_lod: 1000.0,
            anisotropy: None,
            compare: None,
        }
    }
}
