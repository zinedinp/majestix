//! What the majestix graphics layers share, without any graphics API:
//! the handle registry and retire queue, the frame epochs, arena and staging
//! policy, and the API-neutral descriptions a backend lowers.
//!
//! Each backend crate (`majestix-vk`, `majestix-gl`, ...) builds on this one
//! alone, so a build carries only the backends it uses.
//!
//! - [`backend`]: the traits a renderer generic over its backend calls.
//! - [`desc`]: the API-neutral descriptions (formats, state, bindings,
//!   barriers as usage transitions).
//! - [`image`]: images on the CPU: where their mips and layers lie, their
//!   bytes, and writing them into staging.
//! - [`flags!`]: flag sets.
//! - [`memory`]: device memory in shared blocks, its budget and policy.
//! - [`registry`]: the generation table that says which handles are live.
//! - [`arena`]: an arena's free ranges, by epoch, and its queued copies.
//! - [`retire`]: handles waiting for the GPU to finish with them.
//! - [`deps`]: which handles go stale with which.
//! - [`spirv`]: SPIR-V vouched for once.
//! - [`translate`]: the names backends that translate SPIR-V bind by.
//! - [`small`]: short lists on the stack.

#[macro_use]
mod flags;

pub mod arena;
pub mod backend;
pub mod deps;
pub mod desc;
pub mod image;
pub mod memory;
pub mod registry;
pub mod retire;
pub mod small;
pub mod spirv;
pub mod translate;

pub use deps::Deps;
pub use registry::{Dead, Id, Kind, Registry};
pub use retire::Retired;
pub use small::Small;
pub use spirv::Spirv;
