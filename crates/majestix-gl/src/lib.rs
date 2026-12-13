//! A safe OpenGL call layer over [`glow`], for desktop GL 3.3 core and newer
//! and OpenGL ES 3.0 and newer, with the rules of `majestix-vk`:
//!
//! - **Handles are `Copy` and carry their device's generation.** Every
//!   command checks them, so a retired or foreign handle panics instead of
//!   naming a deleted (and maybe reused) GL object. GL keeps objects a
//!   command in flight uses alive by itself, so [`Device::retire`] deletes
//!   at once.
//! - **Frames with fences** ([`Frames`]): beginning a frame waits for its
//!   slot's last one, so what that frame read can be rewritten.
//! - **Recording as typestate** ([`Recording`], [`InPass`]), as in Vulkan.
//!   GL runs each command as it comes; the recording keeps the bindings a
//!   command buffer keeps between commands.
//! - **What the context offers** comes from numerobis's GL plan, with this
//!   layer's quirk table on top ([`device::policy`], vanilla's
//!   `GlHeuristics` to start with). The host picks its paths by
//!   [`Device::has`].
//! - **Images lie as in Vulkan**: row 0 on top, viewports and
//!   `gl_FragCoord` from there, the winding flipped for it. Only
//!   [`Recording::present`] flips, into the window. Depth is 0 to 1 where
//!   `glClipControl` exists ([`Device::depth_zero_to_one`]).
//!
//! Shaders are GLSL from the host (SPIRV-Cross from the SPIR-V the Vulkan
//! path uses), their sets and bindings named as [`render::program`] says.
//! The descriptions are `majestix-core`'s, shared with `majestix-vk`.
//!
//! # The tree
//!
//! - [`device`] - the context, its plan and quirks, handle bookkeeping.
//! - [`resource`] - buffers, textures, samplers, queries.
//! - [`render`] - programs, pipelines, targets, bind sets.
//! - [`sync`] - frames, mapped rings, staging.
//! - [`command`] - recording.
//! - [`present`] - showing frames in the window.
//! - [`backend`] - `majestix-core`'s backend traits on these types
//!   ([`OpenGl`]).

pub mod backend;
pub mod command;
pub mod convert;
pub mod device;
mod error;
pub mod handle;
pub mod present;
pub mod render;
pub mod resource;
pub mod sync;

pub use glow;
pub use majestix_core::backend::{Budget, Pacing};
pub use majestix_core::desc;
pub use numerobis;

pub use backend::OpenGl;
pub use command::{Commands, InPass, Recorded, Recording};
pub use device::{Device, Handle, Named, Severity, Strings};
pub use error::{Error, Result};
pub use handle::{Buffer, Id, Pipeline, Query, Sampler, TexelView, Texture};
pub use present::{Acquired, Presenter};
pub use render::{
    Alias, BindSet, CacheStats, Compute, Graphics, PipelineBatch, Resource, Shader, Target, View,
};
pub use resource::query::Counter;
pub use sync::{Arena, Frame, Frames, Mapped, Slot, Staging, Submission, Write};
