//! Direct3D 11 as a thin, safe call layer under majestix-core's traits, for
//! GPUs with neither Vulkan nor Direct3D 12: feature level `11_0` is
//! enough, and what Direct3D 11.1 and later added is a faster path beside
//! the old one, chosen once when the device is made.
//!
//! - [`Device`]: resources, sets and pipelines. It and all but the handles
//!   stay on one thread, as the immediate context does.
//! - [`Frames`], [`Submission`]: frames in flight, and work beside them.
//! - [`Recording`], [`InPass`]: the immediate context. Bindings are set
//!   where a draw needs them and only when they changed; barriers are
//!   nothing, the runtime orders everything itself.
//! - [`Mapped`], [`Staging`], [`Arena`]: what the CPU writes per frame.
//! - [`Presenter`]: a window's flip-model swap chain.
//!
//! Generic code names all of them through [`Direct3D11`]; [`Device::raw`],
//! [`Device::adopt`] and [`Recording::raw`] open the way to calls the
//! layer lacks. Shaders are what majestix-hlsl builds for shader model 5.0
//! ([`Dxbc`]).
//!
//! What Direct3D 11 can't do as the traits word it:
//!
//! - Commands go to the driver as they are recorded. A recording dropped or
//!   called off has run up to there, and a submission made while a frame
//!   records runs in the middle of it.
//! - Specialization constants: DXBC has none. A stage given as a
//!   [`Source`] is translated once per set of values; with DXBC made
//!   beforehand a pipeline that sets any is refused.
//! - A shader writes no buffer in upload or readback memory, and none it
//!   reads through another binding in the same draw or dispatch.
//! - Copies from a buffer in device memory into a texture, and from a
//!   texture into such a buffer, go over the CPU and wait for the GPU.
//!   From upload memory and into readback memory they don't.
//! - Several indirect draws are drawn one by one, and their count can't
//!   come from the GPU: neither `MULTI_DRAW_INDIRECT` nor `INDIRECT_COUNT`.
//! - Copies of depth are whole mips; no blits of depth, of 3D textures or
//!   from a window's image.
//!
//! Empty on other systems.

#![cfg(windows)]
#![allow(
    clippy::wildcard_imports,
    reason = "Direct3D 11's names carry their prefix, and a call needs dozens"
)]

mod command;
mod convert;
mod device;
mod error;
mod frame;
mod handle;
mod memory;
mod pipeline;
mod present;
mod query;
mod shader;
mod submit;
mod timeline;

pub use command::{InPass, Recorded, Recording};
pub use device::{Device, Message, Options, WANTED};
pub use error::{Error, Result};
pub use frame::{Frame, Frames};
pub use handle::{BindSet, Buffer, Pipeline, Sampler, Target, TexelView, Texture};
pub use majestix_dxgi::{Adapter, Factory};
pub use memory::{Arena, Mapped, Read, Staging, Write};
pub use numerobis;
pub use present::{Acquired, Presenter, Window};
pub use query::{Counts, Statistics, Ticks, Timestamps};
pub use shader::{Dxbc, Source};
pub use submit::Submission;
pub use windows;

use majestix_core::backend::{Api, Backend};

/// Direct3D 11 for `majestix-core`'s traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direct3D11 {}

impl Backend for Direct3D11 {
    const API: Api = Api::Direct3D11;
    type Error = Error;
    type Device = Device;
    type Buffer = Buffer;
    type Texture = Texture;
    type TexelView = TexelView;
    type Sampler = Sampler;
    type Pipeline = Pipeline;
    type BindSet = BindSet;
    type Target = Target;
    type ShaderCode = Dxbc;
    type Frames = Frames;
    type Frame<'a> = Frame<'a>;
    type Recording<'a> = Recording<'a>;
    type InPass<'r, 'a>
        = InPass<'r, 'a>
    where
        'a: 'r;
    type Recorded = Recorded;
    type Mapped<T: numerobis::elem::Pod> = Mapped<T>;
    type Staging = Staging;
    type Arena<T: numerobis::elem::Pod> = Arena<T>;
    type Presenter = Presenter;
    type Acquired = Acquired;
    type Submission = Submission;
}
