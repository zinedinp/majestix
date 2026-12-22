//! What buffers and textures are made for, and the shapes of the commands
//! that move data between them.

crate::flags! {
    /// What a buffer is used as.
    pub struct BufferUsage {
        VERTEX = 1 << 0,
        INDEX = 1 << 1,
        UNIFORM = 1 << 2,
        STORAGE = 1 << 3,
        INDIRECT = 1 << 4,
        /// A uniform texel buffer (`samplerBuffer`, a `Buffer` SRV).
        TEXEL = 1 << 5,
        COPY_SRC = 1 << 6,
        COPY_DST = 1 << 7,
    }
}

crate::flags! {
    /// What a texture is used as.
    pub struct TextureUsage {
        SAMPLED = 1 << 0,
        COLOR_TARGET = 1 << 1,
        DEPTH_TARGET = 1 << 2,
        STORAGE = 1 << 3,
        COPY_SRC = 1 << 4,
        COPY_DST = 1 << 5,
        /// An attachment no pass keeps and nothing else reads: a tiled GPU
        /// needs no memory for it. Only with the attachment uses.
        TRANSIENT = 1 << 6,
        /// Kept in one layout for every use: sampled while a shader writes
        /// it as storage, in one draw or dispatch (Vulkan's `GENERAL`; the
        /// other APIs have no layouts). Not with the attachment uses.
        GENERAL = 1 << 7,
    }
}

/// Where a resource lives, by how the CPU reaches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Memory {
    /// GPU memory, filled by copies.
    #[default]
    Device,
    /// GPU memory the CPU writes in place where it maps all of it
    /// (resizable BAR, unified memory); [`Device`](Self::Device) elsewhere.
    DeviceMapped,
    /// Written by the CPU every frame, read by the GPU.
    Upload,
    /// Written by the GPU, read back by the CPU.
    Readback,
}

/// How hard a backend keeps a resource in GPU memory when it runs short.
/// A hint; backends without residency control ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Priority {
    /// Spares, staging: fine in host memory.
    Low,
    #[default]
    Normal,
    /// Render targets and what every frame reads.
    High,
}

/// `size` bytes from `src_offset` to `dst_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

/// A texture's size in texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Extent {
    /// A 2D extent.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }

    /// The extent of mip `level`, each side at least 1.
    #[must_use]
    pub const fn mip(self, level: u32) -> Self {
        const fn at(side: u32, level: u32) -> u32 {
            let s = side >> level;
            if s == 0 { 1 } else { s }
        }
        Self {
            width: at(self.width, level),
            height: at(self.height, level),
            depth: at(self.depth, level),
        }
    }
}

/// A box of texels in one mip level and array layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub extent: Extent,
}

impl Region {
    /// All of mip 0, layer 0 of a texture of `extent`.
    #[must_use]
    pub const fn whole(extent: Extent) -> Self {
        Self {
            mip: 0,
            layer: 0,
            x: 0,
            y: 0,
            z: 0,
            extent,
        }
    }
}

/// A viewport, in framebuffer pixels (y down) and depth range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    /// All of a `width` x `height` target, depth 0 to 1.
    #[must_use]
    pub fn whole(width: u32, height: u32) -> Self {
        #[expect(
            clippy::cast_precision_loss,
            reason = "framebuffer sizes are far below 2^24"
        )]
        Self {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }
}

/// A rectangle in framebuffer pixels (y down).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// A buffer to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: BufferUsage,
    pub memory: Memory,
    pub priority: Priority,
}

impl BufferDesc {
    /// `size` bytes in device memory.
    #[must_use]
    pub const fn new(size: u64, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory: Memory::Device,
            priority: Priority::Normal,
        }
    }
}

/// Whether a texture is one image, an array of them, a volume or a cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dimension {
    D2,
    D2Array,
    D3,
    Cube,
}

/// A texture to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub format: super::Format,
    pub extent: Extent,
    pub mips: u32,
    /// Array layers (6 for a cube).
    pub layers: u32,
    pub dimension: Dimension,
    pub usage: TextureUsage,
    pub priority: Priority,
}

impl TextureDesc {
    /// A 2D texture with one level.
    #[must_use]
    pub const fn d2(format: super::Format, width: u32, height: u32, usage: TextureUsage) -> Self {
        Self {
            format,
            extent: Extent::new(width, height),
            mips: 1,
            layers: 1,
            dimension: Dimension::D2,
            usage,
            priority: Priority::Normal,
        }
    }
}
