//! Memory: `ID3D12Heap`s in shared blocks ([`heap`]), and what is written
//! or read by the CPU per frame: [`Mapped`] rings, [`Staging`], [`Arena`].

mod arena;
pub(crate) mod heap;
mod mapped;
mod staging;

pub use arena::Arena;
pub use majestix_core::memory::{MemoryPolicy, OverBudget};
pub use mapped::Mapped;
pub use staging::Staging;
