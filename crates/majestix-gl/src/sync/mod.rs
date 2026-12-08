//! Frames in flight and what is written per frame.
//!
//! - [`arena`]: long-lived buffers handed out in ranges.
//! - [`frame`]: fences per slot, frame epochs.
//! - [`mapped`]: rings the CPU writes every frame.
//! - [`staging`]: upload space per slot.
//! - `stream`: push constant data per slot.
//! - [`submit`]: work outside the frames, with a fence each.

pub mod arena;
pub mod frame;
pub mod mapped;
pub mod staging;
pub(crate) mod stream;
pub mod submit;

pub use arena::Arena;
pub use frame::{Frame, Frames, Slot};
pub use mapped::{Mapped, Write};
pub use staging::Staging;
pub use submit::Submission;
