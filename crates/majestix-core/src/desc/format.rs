//! Texel formats: the ones the layers carry, named as Vulkan names them,
//! with what copies need to know about each. Each backend maps them to its
//! API's numbers itself.

/// A texel or vertex attribute format.
///
/// The set a renderer of Melon's kind uses, not every format an API has;
/// the backends map each to a `VkFormat`, a GL internal format, a DXGI
/// format. Besides the usual ones, the buffer formats GL names (shader
/// packs pick theirs by them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,
    Rgb8Unorm,
    Rgb8Snorm,
    Rgba8Unorm,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    /// `A8B8G8R8_UNORM_PACK32`: [`Rgba8Unorm`](Self::Rgba8Unorm)'s bytes on
    /// little-endian hosts, which some surfaces list instead.
    A8b8g8r8Unorm,
    A8b8g8r8Srgb,
    /// `R5G6B5_UNORM_PACK16`: red in the high bits.
    R5g6b5Unorm,
    /// `A1R5G5B5_UNORM_PACK16`: alpha in the high bit, then red (GL's
    /// `RGB5_A1`).
    A1r5g5b5Unorm,
    /// `R4G4B4A4_UNORM_PACK16`: red in the high bits (GL's `RGBA4`).
    R4g4b4a4Unorm,
    /// `A2R10G10B10_UNORM_PACK32`: red in bits 20..30.
    A2r10g10b10Unorm,
    /// `A2B10G10R10_UNORM_PACK32`: red in bits 0..10 (GL's `RGB10_A2`).
    A2b10g10r10Unorm,
    /// `A2B10G10R10_UINT_PACK32` (GL's `RGB10_A2UI`).
    A2b10g10r10Uint,
    /// `B10G11R11_UFLOAT_PACK32`: red in bits 0..11 (GL's
    /// `R11F_G11F_B10F`).
    B10g11r11Ufloat,
    /// `E5B9G9R9_UFLOAT_PACK32`: a shared exponent (GL's `RGB9_E5`).
    E5b9g9r9Ufloat,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Sfloat,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Uint,
    Rg16Sint,
    Rg16Sfloat,
    Rgb16Unorm,
    Rgb16Snorm,
    Rgb16Sfloat,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Sfloat,
    R32Uint,
    R32Sint,
    R32Sfloat,
    Rg32Uint,
    Rg32Sint,
    Rg32Sfloat,
    Rgb32Uint,
    Rgb32Sint,
    Rgb32Sfloat,
    Rgba32Uint,
    Rgba32Sint,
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
    /// Signed integer: `isampler`, `ivec4`.
    Sint,
    Depth,
    DepthStencil,
}

impl Format {
    pub const ALL: [Self; 62] = [
        Self::R8Unorm,
        Self::R8Snorm,
        Self::R8Uint,
        Self::R8Sint,
        Self::Rg8Unorm,
        Self::Rg8Snorm,
        Self::Rg8Uint,
        Self::Rg8Sint,
        Self::Rgb8Unorm,
        Self::Rgb8Snorm,
        Self::Rgba8Unorm,
        Self::Rgba8Snorm,
        Self::Rgba8Uint,
        Self::Rgba8Sint,
        Self::Rgba8Srgb,
        Self::Bgra8Unorm,
        Self::Bgra8Srgb,
        Self::A8b8g8r8Unorm,
        Self::A8b8g8r8Srgb,
        Self::R5g6b5Unorm,
        Self::A1r5g5b5Unorm,
        Self::R4g4b4a4Unorm,
        Self::A2r10g10b10Unorm,
        Self::A2b10g10r10Unorm,
        Self::A2b10g10r10Uint,
        Self::B10g11r11Ufloat,
        Self::E5b9g9r9Ufloat,
        Self::R16Unorm,
        Self::R16Snorm,
        Self::R16Uint,
        Self::R16Sint,
        Self::R16Sfloat,
        Self::Rg16Unorm,
        Self::Rg16Snorm,
        Self::Rg16Uint,
        Self::Rg16Sint,
        Self::Rg16Sfloat,
        Self::Rgb16Unorm,
        Self::Rgb16Snorm,
        Self::Rgb16Sfloat,
        Self::Rgba16Unorm,
        Self::Rgba16Snorm,
        Self::Rgba16Uint,
        Self::Rgba16Sint,
        Self::Rgba16Sfloat,
        Self::R32Uint,
        Self::R32Sint,
        Self::R32Sfloat,
        Self::Rg32Uint,
        Self::Rg32Sint,
        Self::Rg32Sfloat,
        Self::Rgb32Uint,
        Self::Rgb32Sint,
        Self::Rgb32Sfloat,
        Self::Rgba32Uint,
        Self::Rgba32Sint,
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
            Self::R8Unorm | Self::R8Snorm | Self::R8Uint | Self::R8Sint => 1,
            Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::R5g6b5Unorm
            | Self::A1r5g5b5Unorm
            | Self::R4g4b4a4Unorm
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Sfloat
            | Self::D16Unorm => 2,
            Self::Rgb8Unorm | Self::Rgb8Snorm => 3,
            Self::Rgba8Unorm
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Rgba8Srgb
            | Self::Bgra8Unorm
            | Self::Bgra8Srgb
            | Self::A8b8g8r8Unorm
            | Self::A8b8g8r8Srgb
            | Self::A2r10g10b10Unorm
            | Self::A2b10g10r10Unorm
            | Self::A2b10g10r10Uint
            | Self::B10g11r11Ufloat
            | Self::E5b9g9r9Ufloat
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Sfloat
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Sfloat
            | Self::D32Sfloat
            | Self::X8D24Unorm
            | Self::D24UnormS8Uint => 4,
            Self::Rgb16Unorm | Self::Rgb16Snorm | Self::Rgb16Sfloat => 6,
            Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Sfloat
            | Self::Rg32Uint
            | Self::Rg32Sint
            | Self::Rg32Sfloat
            | Self::D32SfloatS8Uint => 8,
            Self::Rgb32Uint | Self::Rgb32Sint | Self::Rgb32Sfloat => 12,
            Self::Rgba32Uint | Self::Rgba32Sint | Self::Rgba32Sfloat => 16,
        }
    }

    #[must_use]
    pub const fn class(self) -> Class {
        match self {
            Self::R8Uint
            | Self::Rg8Uint
            | Self::Rgba8Uint
            | Self::A2b10g10r10Uint
            | Self::R16Uint
            | Self::Rg16Uint
            | Self::Rgba16Uint
            | Self::R32Uint
            | Self::Rg32Uint
            | Self::Rgb32Uint
            | Self::Rgba32Uint => Class::Uint,
            Self::R8Sint
            | Self::Rg8Sint
            | Self::Rgba8Sint
            | Self::R16Sint
            | Self::Rg16Sint
            | Self::Rgba16Sint
            | Self::R32Sint
            | Self::Rg32Sint
            | Self::Rgb32Sint
            | Self::Rgba32Sint => Class::Sint,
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

    /// Read as integers: [`Class::Uint`] or [`Class::Sint`].
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self.class(), Class::Uint | Class::Sint)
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
        assert_eq!(Format::Rgba16Sint.class(), Class::Sint);
        assert_eq!(Format::A2b10g10r10Uint.class(), Class::Uint);
        assert_eq!(Format::B10g11r11Ufloat.class(), Class::Float);
        assert!(Format::R32Sint.is_integer());
        assert!(Format::D24UnormS8Uint.is_depth());
        assert!(!Format::Rgba16Sfloat.is_depth());
        assert_eq!(Format::Rgb32Sfloat.bytes(), 12);
        assert_eq!(Format::Rgb16Snorm.bytes(), 6);
    }

    /// Each format once in [`Format::ALL`].
    #[test]
    fn all_lists_each_once() {
        for (i, a) in Format::ALL.iter().enumerate() {
            assert!(!Format::ALL[i + 1..].contains(a), "{a:?} twice");
        }
    }
}
