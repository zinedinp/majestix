//! Texel formats: the ones the layers carry, named as Vulkan names them,
//! with what copies and backends need to know about each.

/// A texel or vertex attribute format.
///
/// The set a renderer of Melon's kind uses, not every format an API has;
/// each maps to a `VkFormat` ([`vk_raw`](Self::vk_raw)), a GL internal
/// format and a DXGI format in the backends.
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
    pub const ALL: [Self; 27] = [
        Self::R8Unorm,
        Self::R8Uint,
        Self::Rg8Unorm,
        Self::Rg8Uint,
        Self::Rgba8Unorm,
        Self::Rgba8Uint,
        Self::Rgba8Srgb,
        Self::Bgra8Unorm,
        Self::Bgra8Srgb,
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
        Self::D24UnormS8Uint,
        Self::D32SfloatS8Uint,
    ];

    /// The `VkFormat` number: what numerobis's format tables are keyed by.
    #[must_use]
    pub const fn vk_raw(self) -> i32 {
        match self {
            Self::R8Unorm => 9,
            Self::R8Uint => 13,
            Self::Rg8Unorm => 16,
            Self::Rg8Uint => 20,
            Self::Rgba8Unorm => 37,
            Self::Rgba8Uint => 41,
            Self::Rgba8Srgb => 43,
            Self::Bgra8Unorm => 44,
            Self::Bgra8Srgb => 50,
            Self::A2r10g10b10Unorm => 58,
            Self::A2b10g10r10Unorm => 64,
            Self::R16Uint => 74,
            Self::R16Sfloat => 76,
            Self::Rg16Sfloat => 83,
            Self::Rgba16Unorm => 91,
            Self::Rgba16Sfloat => 97,
            Self::R32Uint => 98,
            Self::R32Sfloat => 100,
            Self::Rg32Uint => 101,
            Self::Rg32Sfloat => 103,
            Self::Rgb32Sfloat => 106,
            Self::Rgba32Uint => 107,
            Self::Rgba32Sfloat => 109,
            Self::D16Unorm => 124,
            Self::D32Sfloat => 126,
            Self::D24UnormS8Uint => 129,
            Self::D32SfloatS8Uint => 130,
        }
    }

    /// The format of a `VkFormat` number, if it is one of these.
    #[must_use]
    pub fn from_vk_raw(raw: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.vk_raw() == raw)
    }

    /// Bytes per texel (depth-stencil: as a copy of both aspects packs them).
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::R8Unorm | Self::R8Uint => 1,
            Self::Rg8Unorm | Self::Rg8Uint | Self::R16Uint | Self::R16Sfloat | Self::D16Unorm => 2,
            Self::Rgba8Unorm
            | Self::Rgba8Uint
            | Self::Rgba8Srgb
            | Self::Bgra8Unorm
            | Self::Bgra8Srgb
            | Self::A2r10g10b10Unorm
            | Self::A2b10g10r10Unorm
            | Self::Rg16Sfloat
            | Self::R32Uint
            | Self::R32Sfloat
            | Self::D32Sfloat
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
            Self::D16Unorm | Self::D32Sfloat => Class::Depth,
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
        matches!(self, Self::Rgba8Srgb | Self::Bgra8Srgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_numbers_round_trip() {
        for f in Format::ALL {
            assert_eq!(Format::from_vk_raw(f.vk_raw()), Some(f));
        }
        assert_eq!(Format::from_vk_raw(0), None);
    }

    #[test]
    fn classes_follow_the_names() {
        assert_eq!(Format::Rg8Uint.class(), Class::Uint);
        assert!(Format::D24UnormS8Uint.is_depth());
        assert!(!Format::Rgba16Sfloat.is_depth());
        assert_eq!(Format::Rgb32Sfloat.bytes(), 12);
    }
}
