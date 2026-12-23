//! The backend traits: what a renderer generic over `B: Backend` calls.
//! Each backend crate implements them on its own types, so a call costs
//! what the backend's own method costs; nothing is dispatched at run time.
//!
//! - [`Backend`]: one graphics API's handle and recording types.
//! - [`device`]: making resources and pipelines, retiring them.
//! - [`command`]: recording outside and inside passes.
//! - [`frame`]: frames in flight, and what the CPU writes per frame.
//! - [`submit`]: work outside the frames, waited for or polled.
//! - [`present`]: the window's images.
//! - [`desc`](mod@desc): descriptions naming a backend's handles.
//!
//! What every backend keeps to, so generic code draws the same on each:
//!
//! - Images lie as Vulkan lays them out: row 0 is the top, viewports and
//!   scissors count down from it, depth runs from 0 to 1. Only presenting
//!   flips where the window's framebuffer is upside down (GL).
//! - Barriers name a resource and its use before and after
//!   ([`Barrier`]). Attachments are in [`Access::COLOR_WRITE`] or
//!   [`Access::DEPTH_WRITE`] during a pass, copies need
//!   [`Access::COPY_READ`] / [`Access::COPY_WRITE`], and a texture never
//!   used comes from [`Access::NONE`]. Backends without layouts drop what
//!   they don't need.
//! - Sets and push constants go to the pipeline bound last: inside a pass
//!   the graphics one, outside it the compute one. Bind the pipeline first.
//! - Handles are `Copy`; [`Device`]'s `retire_*` ends them once the frames
//!   using them have finished, and a stale handle panics.
//!
//! [`Access::COLOR_WRITE`]: crate::desc::Access::COLOR_WRITE
//! [`Access::DEPTH_WRITE`]: crate::desc::Access::DEPTH_WRITE
//! [`Access::COPY_READ`]: crate::desc::Access::COPY_READ
//! [`Access::COPY_WRITE`]: crate::desc::Access::COPY_WRITE
//! [`Access::NONE`]: crate::desc::Access::NONE

use std::fmt::Debug;
use std::hash::Hash;

use numerobis::elem::Pod;

use crate::desc::{BlockFormat, BufferUsage, Extent, Format, TextureUsage};

pub mod arena;
pub mod command;
pub mod desc;
pub mod device;
pub mod frame;
pub mod present;
pub mod submit;

pub use arena::Arena;
pub use command::{Commands, InPass, Recording};
pub use desc::{Barrier, Compute, Graphics, Resource, Shader, View};
pub use device::{Budget, Device, IndirectLayout};
pub use frame::{Frame, Frames, Mapped, Slot, Staging};
pub use present::{Acquired, Pacing, Presenter};
pub use submit::Submission;

/// The graphics API a backend drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Api {
    Vulkan,
    /// Desktop GL or GLES.
    OpenGl,
    Direct3D11,
    Direct3D12,
}

crate::flags! {
    /// What a device does beyond the floor every backend has (GL 3.3,
    /// GLES 3.0, Vulkan 1.0, D3D feature level 10).
    pub struct Features {
        /// Compute pipelines and storage buffers.
        COMPUTE = 1 << 0,
        /// Storage buffers read in vertex shaders.
        STORAGE_IN_VERTEX = 1 << 1,
        /// Indirect draws.
        DRAW_INDIRECT = 1 << 2,
        /// Several indirect draws in one call, each with its own first
        /// instance.
        MULTI_DRAW_INDIRECT = 1 << 3,
        /// The draw count of indirect draws read from a buffer.
        INDIRECT_COUNT = 1 << 4,
        /// Texel buffers ([`Device::create_texel_view`]).
        TEXEL_BUFFER = 1 << 5,
        /// Textures the shader writes ([`TextureUsage::STORAGE`]).
        STORAGE_TEXTURE = 1 << 6,
        /// Depth from 0 to 1 at full precision (GL without clip control
        /// maps it from -1..1, which loses precision near the far plane).
        DEPTH_ZERO_TO_ONE = 1 << 7,
        /// Sampled textures of the BC formats
        /// ([`Family::Bc`](crate::desc::Family::Bc)): which encoding of
        /// an asset to load. Each format still answers to
        /// [`Device::supports_block`].
        TEXTURE_BC = 1 << 8,
        /// Sampled textures of the ETC2 and EAC formats.
        TEXTURE_ETC2 = 1 << 9,
        /// Sampled textures of the ASTC LDR formats.
        TEXTURE_ASTC_LDR = 1 << 10,
        /// Vertex shaders write storage buffers and textures (and their
        /// atomics).
        STORES_IN_VERTEX = 1 << 11,
        /// Fragment shaders write storage buffers and textures.
        STORES_IN_FRAGMENT = 1 << 12,
        /// Storage textures in the formats beyond the floor's (`R8Uint`,
        /// `Rg16Float`, ...); each format still answers to
        /// [`Device::supports`].
        STORAGE_TEXTURE_EXTENDED_FORMATS = 1 << 13,
        /// Shaders write storage textures declared without a format.
        STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT = 1 << 14,
        /// Shaders read storage textures declared without a format.
        STORAGE_TEXTURE_READ_WITHOUT_FORMAT = 1 << 15,
    }
}

/// One graphics API's types. Implemented on an uninhabited marker
/// (`majestix_vk::Vulkan`, `majestix_gl::OpenGl`); generic code names
/// everything through it.
pub trait Backend: Copy + Eq + Hash + Debug + Send + Sync + 'static {
    const API: Api;
    type Error: std::error::Error + Send + Sync + 'static;
    type Device: Device<Self>;
    type Buffer: Buffer;
    type Texture: Texture;
    /// A buffer read as texels (`samplerBuffer`, a buffer view).
    type TexelView: Copy + Eq + Hash + Debug;
    type Sampler: Copy + Eq + Hash + Debug;
    type Pipeline: Copy + Eq + Hash + Debug;
    /// The resources of one set, made once.
    type BindSet: Clone + Debug;
    /// The textures a pass draws into.
    type Target;
    /// A shader stage's code: SPIR-V for Vulkan, GLSL for GL.
    type ShaderCode: ?Sized + Debug;
    type Frames: Frames<Self>;
    type Frame<'a>: Frame<'a, Self>;
    type Recording<'a>: Recording<'a, Self>;
    type InPass<'r, 'a>: InPass<'r, 'a, Self>
    where
        'a: 'r;
    /// A finished recording, for [`Frame::submit`].
    type Recorded;
    type Mapped<T: Pod>: Mapped<T, Self>;
    type Staging: Staging<Self>;
    type Arena<T: Pod>: Arena<T, Self>;
    type Presenter: Presenter<Self>;
    type Acquired: Acquired<Self>;
    /// Work submitted outside the frames ([`Device::submit`]).
    type Submission: Submission<Self>;
}

/// What a buffer handle tells.
pub trait Buffer: Copy + Eq + Hash + Debug {
    fn size(&self) -> u64;
    fn usage(&self) -> BufferUsage;
}

/// What a texture handle tells.
pub trait Texture: Copy + Eq + Hash + Debug {
    fn format(&self) -> Format;
    fn extent(&self) -> Extent;
    fn mips(&self) -> u32;
    fn layers(&self) -> u32;
    fn usage(&self) -> TextureUsage;

    /// Its block-compressed format, for one made by
    /// [`Device::create_texture_for`]: then [`format`](Self::format) is
    /// what shaders read ([`BlockFormat::decoded`]), and sizes come from
    /// the [`Layout`](crate::image::Layout), never from it. `None` for
    /// texels.
    fn block_format(&self) -> Option<BlockFormat> {
        None
    }
}

/// The result of a backend's call.
pub type Result<T, B> = std::result::Result<T, <B as Backend>::Error>;
