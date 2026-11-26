//! Synchronization: frames in flight and barriers.
//!
//! - [`frame`]: the frame ring, its fences and the epochs the retire queue
//!   counts.
//! - [`barrier`]: barriers written in `synchronization2` terms, lowered to
//!   1.0 where the plan didn't grant it.

pub mod barrier;
pub mod frame;

pub use barrier::{Barriers, BufferBarrier, ImageBarrier, MemoryBarrier, Scope};
pub use frame::{Frame, Frames, Slot};
