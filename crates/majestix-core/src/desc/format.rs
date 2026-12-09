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

impl Format {
    /// Its `VkFormat` number: what files name formats by
    /// ([`image`](crate::image) files), stable across APIs.
    #[must_use]
    pub const fn vk_code(self) -> u32 {
        match self {
            Self::R4g4b4a4Unorm => 2,
            Self::R5g6b5Unorm => 4,
            Self::A1r5g5b5Unorm => 8,
            Self::R8Unorm => 9,
            Self::R8Snorm => 10,
            Self::R8Uint => 13,
            Self::R8Sint => 14,
            Self::Rg8Unorm => 16,
            Self::Rg8Snorm => 17,
            Self::Rg8Uint => 20,
            Self::Rg8Sint => 21,
            Self::Rgb8Unorm => 23,
            Self::Rgb8Snorm => 24,
            Self::Rgba8Unorm => 37,
            Self::Rgba8Snorm => 38,
            Self::Rgba8Uint => 41,
            Self::Rgba8Sint => 42,
            Self::Rgba8Srgb => 43,
            Self::Bgra8Unorm => 44,
            Self::Bgra8Srgb => 50,
            Self::A8b8g8r8Unorm => 51,
            Self::A8b8g8r8Srgb => 57,
            Self::A2r10g10b10Unorm => 58,
            Self::A2b10g10r10Unorm => 64,
            Self::A2b10g10r10Uint => 68,
            Self::R16Unorm => 70,
            Self::R16Snorm => 71,
            Self::R16Uint => 74,
            Self::R16Sint => 75,
            Self::R16Sfloat => 76,
            Self::Rg16Unorm => 77,
            Self::Rg16Snorm => 78,
            Self::Rg16Uint => 81,
            Self::Rg16Sint => 82,
            Self::Rg16Sfloat => 83,
            Self::Rgb16Unorm => 84,
            Self::Rgb16Snorm => 85,
            Self::Rgb16Sfloat => 90,
            Self::Rgba16Unorm => 91,
            Self::Rgba16Snorm => 92,
            Self::Rgba16Uint => 95,
            Self::Rgba16Sint => 96,
            Self::Rgba16Sfloat => 97,
            Self::R32Uint => 98,
            Self::R32Sint => 99,
            Self::R32Sfloat => 100,
            Self::Rg32Uint => 101,
            Self::Rg32Sint => 102,
            Self::Rg32Sfloat => 103,
            Self::Rgb32Uint => 104,
            Self::Rgb32Sint => 105,
            Self::Rgb32Sfloat => 106,
            Self::Rgba32Uint => 107,
            Self::Rgba32Sint => 108,
            Self::Rgba32Sfloat => 109,
            Self::B10g11r11Ufloat => 122,
            Self::E5b9g9r9Ufloat => 123,
            Self::D16Unorm => 124,
            Self::X8D24Unorm => 125,
            Self::D32Sfloat => 126,
            Self::D24UnormS8Uint => 129,
            Self::D32SfloatS8Uint => 130,
        }
    }
}

/// The size of a format's unit of storage: one texel, or a block of
/// `width` x `height` texels compressed together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block {
    pub bytes: u32,
    pub width: u32,
    pub height: u32,
}

impl Block {
    /// Blocks across and down `width` x `height` texels, a partial block
    /// at an edge counted whole.
    #[must_use]
    pub const fn count(self, width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(self.width), height.div_ceil(self.height))
    }
}

/// The hardware a block format needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Family {
    /// BC1 to BC7 (S3TC, RGTC, BPTC): desktop GPUs.
    Bc,
    /// ETC2 and EAC: OpenGL ES 3.0 GPUs.
    Etc2,
    /// ASTC, low dynamic range: mobile GPUs, Apple, Adreno, Mali.
    AstcLdr,
}

/// A block-compressed format: texels stored in fixed-size blocks the GPU
/// decodes as it samples. Uploaded as compressed; never rendered to, blit
/// or mipmapped on the GPU. Apart from [`Format`] so that its matches stay
/// exhaustive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlockFormat {
    Bc1RgbUnorm,
    Bc1RgbSrgb,
    Bc1RgbaUnorm,
    Bc1RgbaSrgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc6hUfloat,
    Bc6hSfloat,
    Bc7Unorm,
    Bc7Srgb,
    Etc2Rgb8Unorm,
    Etc2Rgb8Srgb,
    Etc2Rgb8A1Unorm,
    Etc2Rgb8A1Srgb,
    Etc2Rgba8Unorm,
    Etc2Rgba8Srgb,
    EacR11Unorm,
    EacR11Snorm,
    EacRg11Unorm,
    EacRg11Snorm,
    Astc4x4Unorm,
    Astc4x4Srgb,
    Astc5x4Unorm,
    Astc5x4Srgb,
    Astc5x5Unorm,
    Astc5x5Srgb,
    Astc6x5Unorm,
    Astc6x5Srgb,
    Astc6x6Unorm,
    Astc6x6Srgb,
    Astc8x5Unorm,
    Astc8x5Srgb,
    Astc8x6Unorm,
    Astc8x6Srgb,
    Astc8x8Unorm,
    Astc8x8Srgb,
    Astc10x5Unorm,
    Astc10x5Srgb,
    Astc10x6Unorm,
    Astc10x6Srgb,
    Astc10x8Unorm,
    Astc10x8Srgb,
    Astc10x10Unorm,
    Astc10x10Srgb,
    Astc12x10Unorm,
    Astc12x10Srgb,
    Astc12x12Unorm,
    Astc12x12Srgb,
}

impl BlockFormat {
    /// Every block format, in `VkFormat` order.
    pub const ALL: &'static [Self] = &[
        Self::Bc1RgbUnorm,
        Self::Bc1RgbSrgb,
        Self::Bc1RgbaUnorm,
        Self::Bc1RgbaSrgb,
        Self::Bc2Unorm,
        Self::Bc2Srgb,
        Self::Bc3Unorm,
        Self::Bc3Srgb,
        Self::Bc4Unorm,
        Self::Bc4Snorm,
        Self::Bc5Unorm,
        Self::Bc5Snorm,
        Self::Bc6hUfloat,
        Self::Bc6hSfloat,
        Self::Bc7Unorm,
        Self::Bc7Srgb,
        Self::Etc2Rgb8Unorm,
        Self::Etc2Rgb8Srgb,
        Self::Etc2Rgb8A1Unorm,
        Self::Etc2Rgb8A1Srgb,
        Self::Etc2Rgba8Unorm,
        Self::Etc2Rgba8Srgb,
        Self::EacR11Unorm,
        Self::EacR11Snorm,
        Self::EacRg11Unorm,
        Self::EacRg11Snorm,
        Self::Astc4x4Unorm,
        Self::Astc4x4Srgb,
        Self::Astc5x4Unorm,
        Self::Astc5x4Srgb,
        Self::Astc5x5Unorm,
        Self::Astc5x5Srgb,
        Self::Astc6x5Unorm,
        Self::Astc6x5Srgb,
        Self::Astc6x6Unorm,
        Self::Astc6x6Srgb,
        Self::Astc8x5Unorm,
        Self::Astc8x5Srgb,
        Self::Astc8x6Unorm,
        Self::Astc8x6Srgb,
        Self::Astc8x8Unorm,
        Self::Astc8x8Srgb,
        Self::Astc10x5Unorm,
        Self::Astc10x5Srgb,
        Self::Astc10x6Unorm,
        Self::Astc10x6Srgb,
        Self::Astc10x8Unorm,
        Self::Astc10x8Srgb,
        Self::Astc10x10Unorm,
        Self::Astc10x10Srgb,
        Self::Astc12x10Unorm,
        Self::Astc12x10Srgb,
        Self::Astc12x12Unorm,
        Self::Astc12x12Srgb,
    ];

    /// Its `VkFormat` number. The formats run in `VkFormat` order from
    /// `BC1_RGB_UNORM_BLOCK` (131) to `ASTC_12x12_SRGB_BLOCK` (184),
    /// without gaps.
    #[must_use]
    pub const fn vk_code(self) -> u32 {
        131 + self as u32
    }

    /// The format whose `VkFormat` number is `code`.
    #[must_use]
    pub const fn from_vk_code(code: u32) -> Option<Self> {
        if code < 131 {
            return None;
        }
        let at = (code - 131) as usize;
        if at < Self::ALL.len() {
            Some(Self::ALL[at])
        } else {
            None
        }
    }

    #[must_use]
    pub const fn family(self) -> Family {
        let code = self.vk_code();
        if code <= 146 {
            Family::Bc
        } else if code <= 156 {
            Family::Etc2
        } else {
            Family::AstcLdr
        }
    }

    /// Bytes per block and the texels it covers.
    #[must_use]
    pub const fn block(self) -> Block {
        let (bytes, width, height) = match self {
            Self::Bc1RgbUnorm
            | Self::Bc1RgbSrgb
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaSrgb
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8Srgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1Srgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm => (8, 4, 4),
            Self::Astc5x4Unorm | Self::Astc5x4Srgb => (16, 5, 4),
            Self::Astc5x5Unorm | Self::Astc5x5Srgb => (16, 5, 5),
            Self::Astc6x5Unorm | Self::Astc6x5Srgb => (16, 6, 5),
            Self::Astc6x6Unorm | Self::Astc6x6Srgb => (16, 6, 6),
            Self::Astc8x5Unorm | Self::Astc8x5Srgb => (16, 8, 5),
            Self::Astc8x6Unorm | Self::Astc8x6Srgb => (16, 8, 6),
            Self::Astc8x8Unorm | Self::Astc8x8Srgb => (16, 8, 8),
            Self::Astc10x5Unorm | Self::Astc10x5Srgb => (16, 10, 5),
            Self::Astc10x6Unorm | Self::Astc10x6Srgb => (16, 10, 6),
            Self::Astc10x8Unorm | Self::Astc10x8Srgb => (16, 10, 8),
            Self::Astc10x10Unorm | Self::Astc10x10Srgb => (16, 10, 10),
            Self::Astc12x10Unorm | Self::Astc12x10Srgb => (16, 12, 10),
            Self::Astc12x12Unorm | Self::Astc12x12Srgb => (16, 12, 12),
            // BC2, BC3, BC5 to BC7, ETC2 RGBA, EAC RG, ASTC 4x4.
            _ => (16, 4, 4),
        };
        Block {
            bytes,
            width,
            height,
        }
    }

    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbSrgb
                | Self::Bc1RgbaSrgb
                | Self::Bc2Srgb
                | Self::Bc3Srgb
                | Self::Bc7Srgb
                | Self::Etc2Rgb8Srgb
                | Self::Etc2Rgb8A1Srgb
                | Self::Etc2Rgba8Srgb
        ) || (self.vk_code() >= 157 && self.vk_code().is_multiple_of(2))
    }

    /// What a shader reads from it: its channels, range and encoding as
    /// an uncompressed format ([`Class`], sRGB). Not its size.
    #[must_use]
    pub const fn decoded(self) -> Format {
        match self {
            Self::Bc4Unorm => Format::R8Unorm,
            Self::Bc4Snorm => Format::R8Snorm,
            Self::Bc5Unorm => Format::Rg8Unorm,
            Self::Bc5Snorm => Format::Rg8Snorm,
            Self::Bc6hUfloat | Self::Bc6hSfloat => Format::Rgba16Sfloat,
            Self::EacR11Unorm => Format::R16Unorm,
            Self::EacR11Snorm => Format::R16Snorm,
            Self::EacRg11Unorm => Format::Rg16Unorm,
            Self::EacRg11Snorm => Format::Rg16Snorm,
            _ if self.is_srgb() => Format::Rgba8Srgb,
            _ => Format::Rgba8Unorm,
        }
    }
}

/// A texture's storage format: texels one by one, or compressed blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    Texel(Format),
    Block(BlockFormat),
}

impl PixelFormat {
    /// Its unit of storage; a texel format's is one texel.
    #[must_use]
    pub const fn block(self) -> Block {
        match self {
            Self::Texel(f) => Block {
                bytes: f.bytes(),
                width: 1,
                height: 1,
            },
            Self::Block(b) => b.block(),
        }
    }

    #[must_use]
    pub const fn vk_code(self) -> u32 {
        match self {
            Self::Texel(f) => f.vk_code(),
            Self::Block(b) => b.vk_code(),
        }
    }

    /// The format whose `VkFormat` number is `code`, among those majestix
    /// knows.
    #[must_use]
    pub fn from_vk_code(code: u32) -> Option<Self> {
        if let Some(b) = BlockFormat::from_vk_code(code) {
            return Some(Self::Block(b));
        }
        Format::ALL
            .iter()
            .find(|f| f.vk_code() == code)
            .map(|&f| Self::Texel(f))
    }

    /// What a shader reads: the format itself, or a block format's
    /// [`decoded`](BlockFormat::decoded).
    #[must_use]
    pub const fn decoded(self) -> Format {
        match self {
            Self::Texel(f) => f,
            Self::Block(b) => b.decoded(),
        }
    }

    #[must_use]
    pub const fn is_srgb(self) -> bool {
        match self {
            Self::Texel(f) => f.is_srgb(),
            Self::Block(b) => b.is_srgb(),
        }
    }
}

impl From<Format> for PixelFormat {
    fn from(f: Format) -> Self {
        Self::Texel(f)
    }
}

impl From<BlockFormat> for PixelFormat {
    fn from(b: BlockFormat) -> Self {
        Self::Block(b)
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

    #[test]
    fn block_formats_run_in_vk_order() {
        assert_eq!(BlockFormat::ALL.len(), 54);
        for (i, &b) in BlockFormat::ALL.iter().enumerate() {
            assert_eq!(b.vk_code(), 131 + u32::try_from(i).unwrap(), "{b:?}");
            assert_eq!(BlockFormat::from_vk_code(b.vk_code()), Some(b));
            assert_eq!(
                PixelFormat::from_vk_code(b.vk_code()),
                Some(PixelFormat::Block(b))
            );
        }
        assert_eq!(BlockFormat::from_vk_code(130), None);
        assert_eq!(BlockFormat::from_vk_code(185), None);
        assert_eq!(BlockFormat::Bc7Srgb.vk_code(), 146);
        assert_eq!(BlockFormat::Etc2Rgb8Unorm.vk_code(), 147);
        assert_eq!(BlockFormat::Astc4x4Unorm.vk_code(), 157);
        assert_eq!(BlockFormat::Astc12x12Srgb.vk_code(), 184);
    }

    #[test]
    fn blocks_and_what_shaders_read() {
        let b = |f: BlockFormat| {
            let b = f.block();
            (b.bytes, b.width, b.height)
        };
        assert_eq!(b(BlockFormat::Bc1RgbaUnorm), (8, 4, 4));
        assert_eq!(b(BlockFormat::Bc7Srgb), (16, 4, 4));
        assert_eq!(b(BlockFormat::EacR11Snorm), (8, 4, 4));
        assert_eq!(b(BlockFormat::EacRg11Unorm), (16, 4, 4));
        assert_eq!(b(BlockFormat::Astc8x5Srgb), (16, 8, 5));
        assert_eq!(b(BlockFormat::Astc12x12Unorm), (16, 12, 12));
        assert_eq!(BlockFormat::Bc1RgbaUnorm.block().count(10, 6), (3, 2));
        assert_eq!(BlockFormat::Bc4Unorm.decoded(), Format::R8Unorm);
        assert_eq!(BlockFormat::Bc7Srgb.decoded(), Format::Rgba8Srgb);
        assert_eq!(BlockFormat::Astc6x6Srgb.decoded(), Format::Rgba8Srgb);
        assert_eq!(BlockFormat::Astc6x6Unorm.decoded(), Format::Rgba8Unorm);
        assert_eq!(BlockFormat::Bc6hUfloat.decoded(), Format::Rgba16Sfloat);
        assert_eq!(BlockFormat::Etc2Rgb8Unorm.family(), Family::Etc2);
        assert_eq!(BlockFormat::Bc6hSfloat.family(), Family::Bc);
        assert_eq!(BlockFormat::Astc4x4Srgb.family(), Family::AstcLdr);
        let srgb = BlockFormat::ALL.iter().filter(|b| b.is_srgb()).count();
        assert_eq!(srgb, 5 + 3 + 14);
        let texel = PixelFormat::from(Format::Rgb8Unorm).block();
        assert_eq!((texel.bytes, texel.width, texel.height), (3, 1, 1));
        for &f in &Format::ALL {
            assert_eq!(
                PixelFormat::from_vk_code(f.vk_code()),
                Some(PixelFormat::Texel(f))
            );
        }
    }
}
