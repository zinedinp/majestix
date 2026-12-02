//! The core every other part rests on: the handles, and majestix-core's
//! generation table and retire queue at this layer's handle kinds.
//!
//! - [`handle`]: the `Copy` handles.
//! - [`format`]: what copies need to know about a format.

pub mod format;
pub mod handle;

pub(crate) use majestix_core::Small;

/// The generation table of a Vulkan device.
pub(crate) type Registry = majestix_core::Registry<handle::Kind>;
/// A Vulkan handle to destroy.
pub(crate) type Dead = majestix_core::Dead<handle::Kind>;
/// Vulkan handles waiting for their epoch.
pub(crate) type Retired = majestix_core::Retired<handle::Kind>;
