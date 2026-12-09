//! What drawing needs besides commands: passes and their targets,
//! pipelines, descriptor sets.
//!
//! - [`pass`]: passes on either route (dynamic rendering or render passes).
//! - [`pipeline`]: graphics pipelines for a pass, compute pipelines.
//! - [`descriptor`]: descriptor sets, written once, stale with their
//!   handles.
//! - [`spirv`]: shader code, vouched for where it is made.

pub mod descriptor;
pub mod pass;
pub mod pipeline;
/// Shader code, vouched for where it is made (from majestix-core).
pub use majestix_core::spirv;

pub use descriptor::{Descriptor, Write};
pub use pass::{Attachment, Pass, PipelineTarget, Target};
pub use pipeline::{ALPHA, DepthBias, DepthTest, Graphics, OPAQUE, PREMULTIPLIED, Shader};
pub use spirv::Spirv;
