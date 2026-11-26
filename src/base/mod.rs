//! The core every other part rests on: the handles, the generation table
//! that says which are live, and the retire queue that destroys them once
//! the GPU is done.
//!
//! - [`handle`]: the `Copy` handles.
//! - [`registry`]: the generation table.
//! - [`retire`]: the retire queue.
//! - [`format`]: what copies need to know about a format.
//! - [`small`]: short lists on the stack.

pub mod format;
pub mod handle;
pub mod registry;
pub mod retire;
pub mod small;
