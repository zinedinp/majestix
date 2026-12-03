//! Texel formats: the ones the layers carry, named as Vulkan names them,
//! with what copies need to know about each. Each backend maps them to its
//! API's numbers itself.

/// A texel or vertex attribute format.
///
/// The set a renderer of Melon's kind uses, not every format an API has;
/// the backends map each to a `VkFormat`, a GL internal format, a DXGI
/// format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    R8Uint,
    Rg8Unorm,
    Rg8Uint,
    Rgba8Unorm,
    Rgba8Uint,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    /// `A8B8G8R8_UNORM_PACK32`: [`Rgba8Unorm`](Self::Rgba8Unorm)'s bytes on
    /// little-endian hosts, which some surfaces list instead.
    A8b8g8r8Unorm,
    A8b8g8r8Srgb,
    /// `R5G6B5_UNORM_PACK16`: red in the high bits.
    R5g6b5Unorm,
    /// `A2R10G10B10_UNORM_PACK32`: red in bits 20..30.
    A2r10g10b10Unorm,
    /// `A2B10G10R10_UNORM_PACK32`: red in bits 0..10 (GL's `RGB10_A2`).
    A2b10g10r10Unorm,
    R16Uint,
    R16Sfloat,
    Rg16Sfloat,
    Rgba16Unorm,
    Rgba16Sfloat,
    R32Uint,
    R32Sfloat,
    Rg32Uint,
    Rg32Sfloat,
    Rgb32Sfloat,
    Rgba32Uint,
    Rgba32Sfloat,
    D16Unorm,
    D32Sfloat,
    /// 24 bits of depth in 32.
    X8D24Unorm,
    D24UnormS8Uint,
    D32SfloatS8Uint,
}

/// What a format's texels are read as in a shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Normalised or float: `sampler`, `vec4`.
    Float,
    /// Unsigned integer: `usampler`, `uvec4`.
    Uint,
    Depth,
    DepthStencil,
}

impl Format {
    pub const ALL: [Self; 31] = [
        Self::R8Unorm,
        Self::R8Uint,
        Self::Rg8Unorm,
        Self::Rg8Uint,
        Self::Rgba8Unorm,
        Self::Rgba8Uint,
        Self::Rgba8Srgb,
        Self::Bgra8Unorm,
        Self::Bgra8Srgb,
        Self::A8b8g8r8Unorm,
        Self::A8b8g8r8Srgb,
        Self::R5g6b5Unorm,
        Self::A2r10g10b10Unorm,
        Self::A2b10g10r10Unorm,
        Self::R16Uint,
        Self::R16Sfloat,
        Self::Rg16Sfloat,
        Self::Rgba16Unorm,
        Self::Rgba16Sfloat,
        Self::R32Uint,
        Self::R32Sfloat,
        Self::Rg32Uint,
        Self::Rg32Sfloat,
        Self::Rgb32Sfloat,
        Self::Rgba32Uint,
        Self::Rgba32Sfloat,
        Self::D16Unorm,
        Self::D32Sfloat,
        Self::X8D24Unorm,
        Self::D24UnormS8Uint,
        Self::D32SfloatS8Uint,
    ];

    /// Bytes per texel (depth-stencil: as a copy of both aspects packs them).
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::R8Unorm | Self::R8Uint => 1,
            Self::Rg8Unorm
            | Self::Rg8Uint
            | Self::R5g6b5Unorm
            | Self::R16Uint
            | Self::R16Sfloat
            | Self::D16Unorm => 2,
            Self::Rgba8Unorm
            | Self::Rgba8Uint
            | Self::Rgba8Srgb
            | Self::Bgra8Unorm
            | Self::Bgra8Srgb
            | Self::A8b8g8r8Unorm
            | Self::A8b8g8r8Srgb
            | Self::A2r10g10b10Unorm
            | Self::A2b10g10r10Unorm
            | Self::Rg16Sfloat
            | Self::R32Uint
            | Self::R32Sfloat
            | Self::D32Sfloat
            | Self::X8D24Unorm
            | Self::D24UnormS8Uint => 4,
            Self::Rgba16Unorm
            | Self::Rgba16Sfloat
            | Self::Rg32Uint
            | Self::Rg32Sfloat
            | Self::D32SfloatS8Uint => 8,
            Self::Rgb32Sfloat => 12,
            Self::Rgba32Uint | Self::Rgba32Sfloat => 16,
        }
    }

    #[must_use]
    pub const fn class(self) -> Class {
        match self {
            Self::R8Uint
            | Self::Rg8Uint
            | Self::Rgba8Uint
            | Self::R16Uint
            | Self::R32Uint
            | Self::Rg32Uint
            | Self::Rgba32Uint => Class::Uint,
            Self::D16Unorm | Self::D32Sfloat | Self::X8D24Unorm => Class::Depth,
            Self::D24UnormS8Uint | Self::D32SfloatS8Uint => Class::DepthStencil,
            _ => Class::Float,
        }
    }

    /// A depth or depth-stencil format.
    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(self.class(), Class::Depth | Class::DepthStencil)
    }

    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8Srgb | Self::Bgra8Srgb | Self::A8b8g8r8Srgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_follow_the_names() {
        assert_eq!(Format::Rg8Uint.class(), Class::Uint);
        assert!(Format::D24UnormS8Uint.is_depth());
        assert!(!Format::Rgba16Sfloat.is_depth());
        assert_eq!(Format::Rgb32Sfloat.bytes(), 12);
    }
}
