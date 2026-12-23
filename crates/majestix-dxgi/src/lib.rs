//! DXGI, the part of Windows every graphics API meets the display through:
//! adapters and their video memory, and flip-model swap chains. Shared by
//! the Direct3D backends and by Vulkan's HDR10+ route, which presents
//! through one. What to choose is numerobis's
//! ([`swapchain`](numerobis::directx::modern::swapchain)); this crate makes
//! the calls.
//!
//! - [`Factory`]: the adapters, best first, and what DXGI allows.
//! - [`Adapter`]: one GPU, its ids and memory budget.
//! - [`Swapchain`]: a window's buffers: formats and colour spaces tried in
//!   order, pacing, HDR metadata.
//!
//! Empty on other systems.

#![cfg(windows)]

mod adapter;
mod error;
mod swapchain;

pub use adapter::{Adapter, Factory, display_hdr};
pub use error::{Error, Result};
pub use numerobis::directx::modern::swapchain::{After, SwapFormat};
pub use swapchain::{Desc, Swapchain, candidates};
pub use windows;
