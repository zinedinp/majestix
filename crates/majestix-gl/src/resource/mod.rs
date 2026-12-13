//! What commands read and write.
//!
//! - [`buffer`]: buffers, written and read back.
//! - [`texture`]: textures, texel views, samplers.
//! - [`query`]: timestamps and counts, read back.

pub mod buffer;
pub mod query;
pub mod texture;
