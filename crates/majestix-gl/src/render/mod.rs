//! What draws are made of.
//!
//! - [`program`]: GLSL linked; sets and bindings by naming convention.
//! - [`cache`]: program binaries kept between runs.
//! - [`pipeline`]: programs with their state and vertex layout.
//! - [`target`]: framebuffer objects.
//! - [`bind`]: the resources a set binds.

pub mod bind;
pub mod cache;
pub mod pipeline;
pub mod program;
pub mod target;

pub use bind::{BindSet, Resource};
pub use cache::CacheStats;
pub use pipeline::{Compute, Graphics, PipelineBatch, Shader};
pub use program::{Alias, PUSH_BLOCK, binding_name};
pub use target::{Target, View};
