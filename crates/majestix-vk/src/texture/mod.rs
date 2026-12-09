//! Textures beyond what the backend traits make: block-compressed formats
//! (made through [`Device::create_texture_for`](crate::Device::create_texture_for)),
//! a [`cache`] of textures in the device's own layout, and [`sparse`]
//! textures bound tile by tile.
//!
//! Hosts add [`CAPABILITIES`] to what they ask
//! [`Instance::gpus`](crate::Instance::gpus) for; what a GPU grants of
//! them shows in [`Features`](majestix_core::backend::Features) and
//! [`Device::supports_block`](crate::Device::supports_block).

use numerobis::vulkan::Capability;

pub mod cache;
pub mod sparse;
pub mod virtual_texture;

pub use cache::{Loaded, Outcome, TextureCache};
pub use sparse::{PagePool, Pages, SparseBinds, SparseLayout, SparseTexture};
pub use virtual_texture::{Tile, VirtualTexture};

/// The capabilities textures make use of where granted: the three
/// families of block-compressed formats, host image copies for the
/// [`cache`], and [`sparse`] 2D images.
pub const CAPABILITIES: &[Capability] = &[
    Capability::TextureCompressionBc,
    Capability::TextureCompressionEtc2,
    Capability::TextureCompressionAstcLdr,
    Capability::HostImageCopy,
    Capability::SparseImage2D,
];
