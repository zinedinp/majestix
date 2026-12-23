//! Direct3D 12 as a thin, safe call layer under majestix-core's traits:
//! feature level `11_0` is enough, and every newer way of doing something is
//! a path of its own beside the old one, chosen once when the device is
//! made (numerobis's [`Plan`](numerobis::directx::modern::Plan) says what
//! there is).
//!
//! - [`Device`]: resources, sets and pipelines, retired once the GPU is
//!   done with them.
//! - [`Frames`], [`Submission`]: frames in flight, and work beside them. One
//!   direct queue runs both, in the order they were submitted.
//! - [`Recording`], [`InPass`]: command lists. Root bindings are set where a
//!   draw needs them and only when they changed.
//! - [`Mapped`], [`Staging`], [`Arena`]: what the CPU writes per frame.
//! - [`Presenter`]: a window's flip-model swap chain.
//!
//! Generic code names all of them through [`Direct3D12`]; [`Device::raw`],
//! [`Device::adopt`] and [`Recording::raw`] open the way to calls the
//! layer lacks. Shaders are DXIL that follows majestix-hlsl's register
//! rule ([`Dxil`]).
//!
//! What Direct3D 12 can't do as the traits word it:
//!
//! - Specialization constants: DXIL has none. A stage given as a
//!   [`Source`] is translated once per set of values; with DXIL made
//!   beforehand a pipeline that sets any is refused.
//! - A shader writes no buffer in upload memory; storage buffers there are
//!   declared `readonly`.
//! - Without enhanced barriers, a texture sampled and written by the same
//!   draw or dispatch (`TextureUsage::GENERAL`) is in the state to be
//!   written, which the rules don't let it be sampled in: the debug layer
//!   says so, drivers read it all the same.
//! - Blits and mips of 3D textures, and blits of depth.
//!
//! Empty on other systems.

#![cfg(windows)]
#![allow(
    clippy::wildcard_imports,
    reason = "Direct3D 12's names carry their prefix, and a call needs dozens"
)]

mod command;
mod convert;
mod descriptor;
mod device;
mod error;
mod frame;
mod handle;
mod memory;
mod pipeline;
mod present;
mod query;
mod root;
mod submit;

pub use command::{InPass, Recorded, Recording};
pub use device::{Device, Message, Options, WANTED};
pub use error::{Error, Result};
pub use frame::{Frame, Frames};
pub use handle::{BindSet, Buffer, Pipeline, Sampler, Target, TexelView, Texture};
pub use majestix_dxgi::{Adapter, Factory};
pub use memory::{Arena, Mapped, MemoryPolicy, OverBudget, Staging};
pub use numerobis;
pub use pipeline::{Dxil, Source};
pub use present::{Acquired, Images, Presenter, Window};
pub use query::{Counts, Statistics, Timestamps};
pub use submit::Submission;
pub use windows;

use majestix_core::backend::{Api, Backend};

/// Direct3D 12 for `majestix-core`'s traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direct3D12 {}

impl Backend for Direct3D12 {
    const API: Api = Api::Direct3D12;
    type Error = Error;
    type Device = Device;
    type Buffer = Buffer;
    type Texture = Texture;
    type TexelView = TexelView;
    type Sampler = Sampler;
    type Pipeline = Pipeline;
    type BindSet = BindSet;
    type Target = Target;
    type ShaderCode = Dxil;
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
