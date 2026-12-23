//! Device memory in shared blocks, as every explicit API hands it out
//! (`vkAllocateMemory`, `ID3D12Heap`): which block a resource lies in, how
//! much of the GPU's budget is left, and what happens past it. The backend
//! makes and frees the blocks; numerobis says how large they are
//! ([`suballoc`](numerobis::suballoc)).
//!
//! - [`Pools`]: the live blocks and the ranges in them.
//! - [`Budgets`]: each heap's budget, read rarely, asked at every
//!   allocation.
//! - [`MemoryPolicy`]: what a device may take.

mod budget;
mod policy;
mod pool;

pub use budget::Budgets;
pub use policy::{MemoryPolicy, OverBudget};
pub use pool::{Block, Place, Pools, Range};

/// The largest block by default ([`MemoryPolicy::block_cap`]): what
/// Melon's renderer settled on.
pub const BLOCK_CAP: u64 = 64 << 20;
