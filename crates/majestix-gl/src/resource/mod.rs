//! What commands read and write.
//!
//! - [`buffer`]: buffers, written and read back.
//! - [`texture`]: textures, texel buffers, samplers.

pub mod buffer;
pub mod texture;

pub use buffer::BufferDesc;
pub use texture::TextureDesc;
