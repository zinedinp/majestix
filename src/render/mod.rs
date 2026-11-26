//! What drawing needs besides commands: passes and their targets,
//! pipelines, descriptor sets.
//!
//! - [`pass`]: passes on either route (dynamic rendering or render passes).
//! - [`pipeline`]: graphics pipelines for a pass, compute pipelines.
//! - [`descriptor`]: descriptor sets, written once, stale with their
//!   handles.

pub mod descriptor;
pub mod pass;
pub mod pipeline;

pub use descriptor::{Descriptor, Write};
pub use pass::{Attachment, Pass, PipelineTarget, Target};
pub use pipeline::{DepthBias, DepthTest, Graphics, Shader};
