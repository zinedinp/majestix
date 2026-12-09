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
//!   until its fence. What depends on a retired handle goes with it: a
//!   swapchain's images, the descriptor sets that name a buffer, view,
//!   image or sampler.
//! - **Handles are `Copy` and carry their device.** Each holds its slot in
//!   the device's generation table instead of an `Arc`; every command
//!   checks it (one atomic load), so a stale handle (retired, or from
//!   another device) panics instead of reaching the driver. The check runs
//!   in release builds too: without it a stale handle would be undefined
//!   behaviour in safe code.
//! - **Command buffers as typestate.** A [`Recording`] takes copies,
//!   barriers and dispatches; [`Recording::begin_pass`] gives an
//!   [`InPass`], which takes draws; both deref to [`Commands`]. Ranges are
//!   checked against the buffer or image they lie in. A frame records one
//!   command buffer at a time, on its own thread (it is `!Sync`).
//! - **Memory in shared blocks.** Buffers and images take ranges of
//!   `vkAllocateMemory` blocks per memory type ([`MemoryUse`]), host memory
//!   first past the VRAM budget; host-visible blocks stay mapped. The
//!   driver is called outside the pools' locks; each pool keeps one empty
//!   block for the next allocation until [`Device::trim_memory`] or the
//!   budget runs short. Where the CPU writes VRAM directly (resizable
//!   BAR, one memory for both), buffers made with data skip staging;
//!   [`Device::memory_budget`] says what is left.
//! - **Uploads in one submission.** [`Device::uploads`] gathers buffer
//!   and image uploads, copies their bytes once into the device's staging
//!   ring and submits them without waiting; uploads inside recordings
//!   ([`Recording::write_image`]) take the same ring.
//! - **Mapped memory as slices.** A [`Mapped`] ring (or one slot's buffer)
//!   hands out the slice of the frame being recorded only, `T:`
//!   [`Pod`](numerobis::elem::Pod), flushed and invalidated where the
//!   memory isn't coherent.
//! - **Descriptor sets written once** ([`Device::create_descriptor_set`])
//!   from the layer's handles, checked against their layout, bound with
//!   their dynamic offsets checked.
//! - **Routes from the plan.** Barriers go through `vkCmdPipelineBarrier2`
//!   or are lowered to `vkCmdPipelineBarrier`; passes through dynamic
//!   rendering or a render pass with framebuffers, and pipelines
//!   ([`Device::create_graphics_pipeline`]) are made for either. The host
//!   keeps one code path per feature, on a Vulkan 1.0 floor.
//! - **Submissions outside the frames** ([`Device::submit`]): each with a
//!   command pool and fence of its own, waited for with a timeout
//!   ([`Submission::wait`]), any number in flight from any number of
//!   threads; they pin the retire queue while they run, so compute work
//!   needs no frame ring. [`Device::submit_after`] and [`Frame::after`]
//!   chain them on the GPU (timeline semaphores where the plan grants
//!   them). [`Device::read`] and [`Device::write`] reach mapped buffers
//!   outside the frames.
//! - **GPU time.** [`Commands::write_timestamp2`],
//!   [`Device::reset_queries`] from the host, [`Queue::elapsed`].
//! - **Loss and limits as errors.** A lost device fails every call that
//!   reaches the GPU with [`Error::DeviceLost`] ([`Device::is_lost`]); a
//!   [`MemoryPolicy`] can cap a device's share of VRAM and fail instead of
//!   spilling to host memory; `try_*` forms of the commands that take
//!   computed ranges return errors instead of panicking.
//! - **Swapchains** ([`Presenter`]) acquire, present and recreate by
//!   numerobis's policy. With the capabilities of [`present::CAPABILITIES`]
//!   asked for (swapchain maintenance, present ids and waits), a resize
//!   waits for nothing on the GPU, an image acquired and dropped goes
//!   back without a new swapchain, [`Presenter::set_pacing`] switches the
//!   present mode in place, and [`PresentConfig::max_queued`] bounds the
//!   frames queued for the display. Without them each falls back to
//!   waiting for the present queue alone.
//! - **Debug names and labels** ([`Device::name`],
//!   [`Commands::begin_label`]) through `VK_EXT_debug_utils`, no-ops
//!   until [`Device::enable_debug_utils`].
//!
//! What stays the host's job: image layouts and barriers between passes
//! (correctness, not memory safety), what shaders read, and the calls the
//! layer doesn't wrap yet, through [`Device::raw`] and
//! [`Commands::raw`], which take `unsafe` as before.
//!
//! The device is created by the host from a numerobis
//! [`Plan`](numerobis::vulkan::Plan), then handed over with
//! [`Device::adopt`], or made by [`Instance::create_device_with`].
//!
//! # After a lost device
//!
//! Every call that reaches the GPU returns [`Error::DeviceLost`]; nothing
//! panics, and dropping things waits only as long as the driver lets a
//! lost device wait. To go on:
//!
//! 1. drop every [`Presenter`], [`Frames`], [`Mapped`], [`Submission`],
//!    [`Queue`] and clone of the [`Device`] ([`Device::strong_count`] says
//!    how many are left: the `VkDevice` goes with the last);
//! 2. make a new device (on the same [`Instance`] and [`Surface`]), its
//!    frames, presenter and pipelines;
//! 3. upload what the GPU held again: the host keeps what it can't make
//!    anew (texture data).
//!
//! # After a lost surface
//!
//! [`Presenter::acquire`] and [`Presenter::present`] return
//! [`Error::SurfaceLost`] (`ERROR_SURFACE_LOST_KHR`: the window's native
//! surface went, as when a window is recreated). The device and its frames
//! are untouched: drop the [`Presenter`] and the [`Surface`], make a new
//! surface for the window and a presenter on it
//! ([`Presenter::on_surface`]) with the same frames.
//!
//! # Vertices of other crates
//!
//! The typed uploads take [`numerobis::elem::Pod`], an `unsafe` trait no
//! crate but numerobis and the type's own may implement. For a vertex type
//! of another crate (egui's `epaint::Vertex`, which is `bytemuck::Pod`),
//! go through bytes: `bytemuck::cast_slice` to `&[u8]`, then a byte path,
//! such as [`Staging::push`](memory::Staging::push),
//! [`Mapped<u8>`](Mapped) or [`Recording::write_image`].

//! # The tree, by what it is for
//!
//! - [`instance`]: the loader, instance, surfaces, GPUs and devices, as
//!   numerobis decides them.
//! - [`device`]: the device, its queues, the handles it makes, uploads.
//! - [`memory`]: where resources live; mapped rings and buffers.
//! - [`sync`]: frames in flight, barriers.
//! - [`command`]: recording: transfers, compute, passes and draws, queries.
//! - [`render`]: passes, pipelines, descriptor sets.
//! - [`present`]: the swapchain of a surface.
//! - [`format`](mod@format): what copies need to know about formats.
//! - [`backend`]: `majestix-core`'s backend traits on these types
//!   ([`Vulkan`]).
//!
//! The types used everywhere are re-exported here.
//!
//! # Features
//!
//! All on by default; without them the crate still computes, draws and
//! presents (on [`Instance::headless_surface`]):
//!
//! - `window`: `Instance::surface` from raw window handles.
//! - `display`: `present::display`, what a monitor says about itself.
//! - `wayland`: what a Wayland compositor shows an output as (Linux).
//! - `dxgi`: HDR10+ through a DXGI swapchain (Windows).

pub mod backend;
mod base;
pub mod command;
pub mod device;
mod error;
pub mod instance;
pub mod memory;
pub mod present;
pub mod render;
pub mod sync;
pub mod texture;

pub use ash;
pub use backend::{RenderTarget, Texture, Vulkan};
/// What [`Device::memory_budget`] returns.
pub use majestix_core::backend::Budget;
pub use numerobis;

pub use base::format;
pub use base::handle::{
    Buffer, DescriptorPool, DescriptorSet, DescriptorSetLayout, Event, Fence, Framebuffer, Handle,
    Id, Image, ImageView, Kind, Pipeline, PipelineCache, PipelineLayout, QueryPool, RenderPass,
    Sampler, Semaphore, ShaderModule, Simple, Swapchain, TexelView,
};
pub use command::{Commands, InPass, Recorded, Recording};
pub use device::{Binding, BufferDesc, Device, ImageDesc, Queue, Submission, SubmitSync, ViewDesc};
pub use error::{Error, Result};
pub use instance::{
    DeviceDesc, Gpu, GpuLimits, Instance, InstanceDesc, OnMessage, QueueDesc, Severity, Surface,
};
pub use memory::{
    Arena, BLOCK_CAP, Mapped, MemoryPolicy, MemoryUse, OverBudget, Priority, Range, Staging,
    Warning,
};
pub use present::{Acquired, PresentConfig, Presenter};
pub use render::{
    Attachment, DepthBias, DepthTest, Descriptor, Graphics, Pass, PipelineTarget, Shader, Spirv,
    Target, Write,
};
pub use sync::{Barriers, BufferBarrier, Frame, Frames, ImageBarrier, MemoryBarrier, Scope, Slot};
