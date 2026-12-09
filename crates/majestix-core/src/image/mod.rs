//! Images on the CPU, in one order for memory, files and staging.
//!
//! A [`Layout`] says where each mip level and layer of an image lies in
//! its bytes: smallest mip first, each level's layers in turn, tight rows
//! of whole blocks, each subresource aligned for a buffer-to-image copy.
//! [`ImageData`] borrows bytes in that order, [`ImageBuf`] owns them, and
//! a [`Sink`] writes them into mapped staging memory without ever making
//! a reference to it.
//!
//! Formats are [`PixelFormat`](crate::desc::PixelFormat)s: the
//! uncompressed [`Format`](crate::desc::Format)s and the block-compressed
//! [`BlockFormat`](crate::desc::BlockFormat)s, which are uploaded as they
//! are (there is no encoder here).
//!
//! On the GPU: [`upload`] stages images and files and records their
//! copies; [`residency`] plans which mips of many textures stay under a
//! memory limit, and [`stream`] grows and shrinks textures to that plan.

mod atlas;
mod crc;
mod data;
pub mod file;
mod layout;
mod mips;
pub mod residency;
pub mod stream;
pub mod upload;

pub use atlas::{AllocId, Atlas, AtlasId, AtlasRect, Placement, Shelves, pack};
pub use crc::{Crc32c, crc32c};
pub use data::{ImageBuf, ImageData, Sink};
pub use file::{FileError, FileView, Limits, TextureFile, WriteOptions};
pub use layout::{Layout, LayoutError, Level, Subresource};
pub use mips::{Alpha, MipError, MipOptions};
pub use residency::{Action, Residency};
pub use stream::{Resident, StreamOptions, Swapped, resize};
