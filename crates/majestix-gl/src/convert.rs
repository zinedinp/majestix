//! The neutral descriptions as GL enums.

use majestix_core::desc::{
    AddressMode, BlendOp, Compare, Factor, Filter, Format, IndexType, Topology,
};

/// A byte offset or size as GL's `GLint`/`GLsizei` takes it.
///
/// # Panics
///
/// Past 2 GiB, which glow's entry points can't express.
pub(crate) fn int(v: u64) -> i32 {
    i32::try_from(v).expect("offset or size past 2 GiB")
}

/// A count or index as `GLint`.
pub(crate) fn int32(v: u32) -> i32 {
    i32::try_from(v).expect("count past i32")
}

/// How a texture of `format` is stored and uploaded: internal format,
/// pixel format, pixel type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexelFormat {
    pub internal: u32,
    pub format: u32,
    pub ty: u32,
}

#[must_use]
pub const fn texel(format: Format) -> TexelFormat {
    let (internal, format, ty) = match format {
        Format::R8Unorm => (glow::R8, glow::RED, glow::UNSIGNED_BYTE),
        Format::R8Uint => (glow::R8UI, glow::RED_INTEGER, glow::UNSIGNED_BYTE),
        Format::Rg8Unorm => (glow::RG8, glow::RG, glow::UNSIGNED_BYTE),
        Format::Rg8Uint => (glow::RG8UI, glow::RG_INTEGER, glow::UNSIGNED_BYTE),
        Format::Rgba8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
        Format::Rgba8Uint => (glow::RGBA8UI, glow::RGBA_INTEGER, glow::UNSIGNED_BYTE),
        Format::Rgba8Srgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE),
        Format::Bgra8Unorm => (glow::RGBA8, glow::BGRA, glow::UNSIGNED_BYTE),
        Format::Bgra8Srgb => (glow::SRGB8_ALPHA8, glow::BGRA, glow::UNSIGNED_BYTE),
        // The packed word's bytes, red lowest, as `Rgba8*` has them.
        Format::A8b8g8r8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_INT_8_8_8_8_REV),
        Format::A8b8g8r8Srgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_INT_8_8_8_8_REV),
        Format::R5g6b5Unorm => (glow::RGB565, glow::RGB, glow::UNSIGNED_SHORT_5_6_5),
        Format::A2r10g10b10Unorm => (glow::RGB10_A2, glow::BGRA, glow::UNSIGNED_INT_2_10_10_10_REV),
        Format::A2b10g10r10Unorm => (glow::RGB10_A2, glow::RGBA, glow::UNSIGNED_INT_2_10_10_10_REV),
        Format::R16Uint => (glow::R16UI, glow::RED_INTEGER, glow::UNSIGNED_SHORT),
        Format::R16Sfloat => (glow::R16F, glow::RED, glow::HALF_FLOAT),
        Format::Rg16Sfloat => (glow::RG16F, glow::RG, glow::HALF_FLOAT),
        Format::Rgba16Unorm => (glow::RGBA16, glow::RGBA, glow::UNSIGNED_SHORT),
        Format::Rgba16Sfloat => (glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT),
        Format::R32Uint => (glow::R32UI, glow::RED_INTEGER, glow::UNSIGNED_INT),
        Format::R32Sfloat => (glow::R32F, glow::RED, glow::FLOAT),
        Format::Rg32Uint => (glow::RG32UI, glow::RG_INTEGER, glow::UNSIGNED_INT),
        Format::Rg32Sfloat => (glow::RG32F, glow::RG, glow::FLOAT),
        Format::Rgb32Sfloat => (glow::RGB32F, glow::RGB, glow::FLOAT),
        Format::Rgba32Uint => (glow::RGBA32UI, glow::RGBA_INTEGER, glow::UNSIGNED_INT),
        Format::Rgba32Sfloat => (glow::RGBA32F, glow::RGBA, glow::FLOAT),
        Format::D16Unorm => (glow::DEPTH_COMPONENT16, glow::DEPTH_COMPONENT, glow::UNSIGNED_SHORT),
        Format::D32Sfloat => (glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
        Format::X8D24Unorm => (glow::DEPTH_COMPONENT24, glow::DEPTH_COMPONENT, glow::UNSIGNED_INT),
        Format::D24UnormS8Uint => (glow::DEPTH24_STENCIL8, glow::DEPTH_STENCIL, glow::UNSIGNED_INT_24_8),
        Format::D32SfloatS8Uint => (
            glow::DEPTH32F_STENCIL8,
            glow::DEPTH_STENCIL,
            glow::FLOAT_32_UNSIGNED_INT_24_8_REV,
        ),
    };
    TexelFormat {
        internal,
        format,
        ty,
    }
}

/// How a vertex attribute of `format` is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttributeFormat {
    /// Components, or `GL_BGRA` for the swizzled one.
    pub size: i32,
    pub ty: u32,
    pub normalized: bool,
    /// Read as integers (`glVertexAttribIPointer`).
    pub integer: bool,
}

/// The attribute layout of `format`; `None` for formats no vertex input
/// takes (depth, sRGB).
#[must_use]
pub const fn attribute(format: Format) -> Option<AttributeFormat> {
    const fn a(size: i32, ty: u32, normalized: bool, integer: bool) -> AttributeFormat {
        AttributeFormat {
            size,
            ty,
            normalized,
            integer,
        }
    }
    match format {
        Format::R8Unorm => Some(a(1, glow::UNSIGNED_BYTE, true, false)),
        Format::R8Uint => Some(a(1, glow::UNSIGNED_BYTE, false, true)),
        Format::Rg8Unorm => Some(a(2, glow::UNSIGNED_BYTE, true, false)),
        Format::Rg8Uint => Some(a(2, glow::UNSIGNED_BYTE, false, true)),
        Format::Rgba8Unorm => Some(a(4, glow::UNSIGNED_BYTE, true, false)),
        Format::Rgba8Uint => Some(a(4, glow::UNSIGNED_BYTE, false, true)),
        Format::Bgra8Unorm => Some(a(glow::BGRA.cast_signed(), glow::UNSIGNED_BYTE, true, false)),
        Format::A2b10g10r10Unorm => Some(a(4, glow::UNSIGNED_INT_2_10_10_10_REV, true, false)),
        Format::R16Uint => Some(a(1, glow::UNSIGNED_SHORT, false, true)),
        Format::R16Sfloat => Some(a(1, glow::HALF_FLOAT, false, false)),
        Format::Rg16Sfloat => Some(a(2, glow::HALF_FLOAT, false, false)),
        Format::Rgba16Unorm => Some(a(4, glow::UNSIGNED_SHORT, true, false)),
        Format::Rgba16Sfloat => Some(a(4, glow::HALF_FLOAT, false, false)),
        Format::R32Uint => Some(a(1, glow::UNSIGNED_INT, false, true)),
        Format::R32Sfloat => Some(a(1, glow::FLOAT, false, false)),
        Format::Rg32Uint => Some(a(2, glow::UNSIGNED_INT, false, true)),
        Format::Rg32Sfloat => Some(a(2, glow::FLOAT, false, false)),
        Format::Rgb32Sfloat => Some(a(3, glow::FLOAT, false, false)),
        Format::Rgba32Uint => Some(a(4, glow::UNSIGNED_INT, false, true)),
        Format::Rgba32Sfloat => Some(a(4, glow::FLOAT, false, false)),
        Format::Rgba8Srgb
        | Format::Bgra8Srgb
        | Format::A8b8g8r8Unorm
        | Format::A8b8g8r8Srgb
        | Format::R5g6b5Unorm
        | Format::A2r10g10b10Unorm
        | Format::D16Unorm
        | Format::D32Sfloat
        | Format::X8D24Unorm
        | Format::D24UnormS8Uint
        | Format::D32SfloatS8Uint => None,
    }
}

pub(crate) const fn topology(t: Topology) -> u32 {
    match t {
        Topology::PointList => glow::POINTS,
        Topology::LineList => glow::LINES,
        Topology::LineStrip => glow::LINE_STRIP,
        Topology::TriangleList => glow::TRIANGLES,
        Topology::TriangleStrip => glow::TRIANGLE_STRIP,
        Topology::TriangleFan => glow::TRIANGLE_FAN,
    }
}

pub(crate) const fn compare(c: Compare) -> u32 {
    match c {
        Compare::Never => glow::NEVER,
        Compare::Less => glow::LESS,
        Compare::Equal => glow::EQUAL,
        Compare::LessOrEqual => glow::LEQUAL,
        Compare::Greater => glow::GREATER,
        Compare::NotEqual => glow::NOTEQUAL,
        Compare::GreaterOrEqual => glow::GEQUAL,
        Compare::Always => glow::ALWAYS,
    }
}

pub(crate) const fn factor(f: Factor) -> u32 {
    match f {
        Factor::Zero => glow::ZERO,
        Factor::One => glow::ONE,
        Factor::SrcColor => glow::SRC_COLOR,
        Factor::OneMinusSrcColor => glow::ONE_MINUS_SRC_COLOR,
        Factor::DstColor => glow::DST_COLOR,
        Factor::OneMinusDstColor => glow::ONE_MINUS_DST_COLOR,
        Factor::SrcAlpha => glow::SRC_ALPHA,
        Factor::OneMinusSrcAlpha => glow::ONE_MINUS_SRC_ALPHA,
        Factor::DstAlpha => glow::DST_ALPHA,
        Factor::OneMinusDstAlpha => glow::ONE_MINUS_DST_ALPHA,
        Factor::ConstantColor => glow::CONSTANT_COLOR,
        Factor::OneMinusConstantColor => glow::ONE_MINUS_CONSTANT_COLOR,
    }
}

pub(crate) const fn blend_op(op: BlendOp) -> u32 {
    match op {
        BlendOp::Add => glow::FUNC_ADD,
        BlendOp::Subtract => glow::FUNC_SUBTRACT,
        BlendOp::ReverseSubtract => glow::FUNC_REVERSE_SUBTRACT,
        BlendOp::Min => glow::MIN,
        BlendOp::Max => glow::MAX,
    }
}

pub(crate) const fn index_type(t: IndexType) -> u32 {
    match t {
        IndexType::U16 => glow::UNSIGNED_SHORT,
        IndexType::U32 => glow::UNSIGNED_INT,
    }
}

pub(crate) const fn address(a: AddressMode) -> u32 {
    match a {
        AddressMode::Repeat => glow::REPEAT,
        AddressMode::MirroredRepeat => glow::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => glow::CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => glow::CLAMP_TO_BORDER,
    }
}

/// `GL_TEXTURE_MIN_FILTER` from the minifying and mip filters.
pub(crate) const fn min_filter(min: Filter, mipmap: Filter) -> u32 {
    match (min, mipmap) {
        (Filter::Nearest, Filter::Nearest) => glow::NEAREST_MIPMAP_NEAREST,
        (Filter::Nearest, Filter::Linear) => glow::NEAREST_MIPMAP_LINEAR,
        (Filter::Linear, Filter::Nearest) => glow::LINEAR_MIPMAP_NEAREST,
        (Filter::Linear, Filter::Linear) => glow::LINEAR_MIPMAP_LINEAR,
    }
}

pub(crate) const fn filter(f: Filter) -> u32 {
    match f {
        Filter::Nearest => glow::NEAREST,
        Filter::Linear => glow::LINEAR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_has_a_texel_layout() {
        for f in Format::ALL {
            let t = texel(f);
            assert_ne!(t.internal, 0, "{f:?}");
        }
        assert!(attribute(Format::D32Sfloat).is_none());
        assert_eq!(attribute(Format::Rg8Uint).map(|a| a.integer), Some(true));
    }
}
