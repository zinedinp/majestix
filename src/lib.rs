//! A safe Vulkan call layer over [`ash`], for a renderer whose every unsafe
//! Vulkan call rests on the same three rules:
//!
//! 1. every handle comes from the one device and outlives its uses;
//! 2. nothing a frame in flight reads is changed or destroyed before that
//!    frame's fence;
//! 3. a command buffer is recorded by one thread at a time.
//!
//! The layer makes them hold by construction, without vulkano-style
//! per-command reference counting:
//!
//! - **Destruction only through a retire queue.** [`Device::retire`] files
//!   a handle under the frame being recorded and destroys it once that
//!   frame (and every one before it) has finished. As nothing can be
//!   destroyed another way, every handle a command buffer names is alive
//!   until its fence.
//! - **Handles are `Copy` and carry their device.** Each holds its slot in
//!   the device's generation table instead of an `Arc`; every command
//!   checks it (one atomic load), so a stale handle (retired, or from
//!   another device) panics instead of reaching the driver. The check runs
//!   in release builds too: without it a stale handle would be undefined
//!   behaviour in safe code.
//! - **Command buffers as typestate.** A [`Recording`] takes copies,
//!   barriers and dispatches; [`Recording::begin_pass`] gives an
//!   [`InPass`], which takes draws. Ranges are checked against the buffer
//!   or image they lie in. A frame records one command buffer at a time,
//!   on its own thread (it is `!Sync`).
//! - **Mapped memory as slices.** A [`Mapped`] ring hands out the `&mut
//!   [T]` of the frame being recorded only, `T:`
//!   [`Pod`](numerobis::elem::Pod).
//! - **Routes from the plan.** Barriers go through `vkCmdPipelineBarrier2`
//!   or are lowered to `vkCmdPipelineBarrier`; passes through dynamic
//!   rendering or a render pass with framebuffers. The host keeps one code
//!   path per feature, on a Vulkan 1.0 floor.
//!
//! What stays the host's job: image layouts and barriers between passes
//! (correctness, not memory safety), what shaders read, and the calls the
//! layer doesn't wrap yet, through [`Device::raw`] and
//! [`Recording::raw`], which take `unsafe` as before.
//!
//! The device is created by the host from a numerobis
//! [`Plan`](numerobis::vulkan::Plan), then handed over with
//! [`Device::adopt`].

pub mod barrier;
mod command;
mod device;
mod error;
pub mod format;
mod frame;
mod handle;
mod mapped;
mod pass;
mod registry;
mod retire;

pub use ash;
pub use numerobis;

pub use barrier::{Barriers, BufferBarrier, ImageBarrier, MemoryBarrier, Scope};
pub use command::{InPass, Recorded, Recording};
pub use device::{Binding, BufferDesc, Device, ImageDesc, Queue, ViewDesc};
pub use error::{Error, Result};
pub use frame::{Frame, Frames, Slot};
pub use handle::{
    Buffer, DescriptorPool, DescriptorSetLayout, Event, Fence, Framebuffer, Handle, Id, Image,
    ImageView, Kind, Pipeline, PipelineCache, PipelineLayout, QueryPool, RenderPass, Sampler,
    Semaphore, ShaderModule, Simple, Swapchain,
};
pub use mapped::Mapped;
pub use pass::{Attachment, Pass, PipelineTarget, Target};
