//! Memory: buffers' bytes on the CPU ([`Host`]), what is fetched back from
//! the GPU ([`readback`]), small constants ([`constants`]), and what the
//! CPU writes per frame: [`Mapped`] rings, [`Staging`], [`Arena`].

mod arena;
pub(crate) mod constants;
mod host;
mod mapped;
pub(crate) mod readback;
mod staging;
pub(crate) mod write;

pub use arena::Arena;
pub(crate) use host::Host;
pub use mapped::{Mapped, Read, Write};
pub use staging::Staging;
