//! Memory: where resources live and how the CPU reaches it.
//!
//! - [`MemoryUse`]: what a resource's memory is for, which picks its memory
//!   types.
//! - [`mapped`]: rings and single-slot buffers the CPU writes or reads,
//!   handed out per frame.
//!
//! Buffers and images share `vkAllocateMemory` blocks, one list of blocks
//! per memory type, placed by numerobis's
//! [`alloc`](numerobis::vulkan::alloc) logic:
//!
//! - A block is [`block_size`](numerobis::vulkan::alloc::block_size) of its
//!   heap ([`BLOCK_CAP`] at most), a resource of more than half a block
//!   ([`dedicated`](numerobis::vulkan::alloc::dedicated)) one of its own.
//! - Ranges are first fit with the resource's alignment and
//!   `bufferImageGranularity` between linear and optimal resources
//!   ([`Block`](numerobis::vulkan::alloc::Block)).
//! - A host-visible block is mapped once, when it is allocated, for its
//!   lifetime: every [`Mapped`] range in it is a slice of that mapping.
//! - Retiring a resource frees its range once its frame has finished, and
//!   the block with its last range.
//! - Past a heap's budget (`VK_EXT_memory_budget`, read again every
//!   second), what may live in host memory goes there first; or the
//!   allocation fails, as the device's [`MemoryPolicy`] says, which can
//!   also cap the share of each heap the process fills.
//! - Blocks hold resources of one [`Priority`], told to the driver with
//!   `VK_EXT_memory_priority`: what pages out first when VRAM runs short.
//! - A resource the driver wants an allocation of its own for
//!   (`VkMemoryDedicatedRequirements`, core 1.1) gets one.
//! - [`Arena`]: ranges of one long-lived buffer, written once, reused once
//!   the frames that read them are done; [`Staging`]: the bytes copies
//!   come from, a buffer per frame slot that grows and shrinks.

use numerobis::vulkan::alloc::Usage;

mod alloc;
pub mod arena;
mod coherence;
pub mod mapped;
pub mod policy;
mod scratch;
pub mod staging;

pub(crate) use alloc::{Allocation, Allocator, Mapping, Owner, Request};
pub use arena::{Arena, Range};
pub use mapped::Mapped;
pub use policy::{MemoryPolicy, OverBudget};
pub(crate) use scratch::Scratch;
pub use staging::Staging;

/// The largest block by default ([`MemoryPolicy`]'s `block_cap`): what
/// Melon's renderer settled on.
pub const BLOCK_CAP: u64 = 64 << 20;

/// What a resource's memory is for: numerobis's [`Usage`]s and
/// [`Staging`](Self::Staging).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryUse {
    /// [`Usage::Device`]: VRAM the CPU doesn't map; on unified memory a
    /// buffer's is mapped all the same.
    Device,
    /// [`Usage::DeviceMapped`]: VRAM the CPU maps (resizable BAR).
    DeviceMapped,
    /// [`Usage::Upload`]: written by the CPU every frame, read by the GPU.
    Upload,
    /// [`Usage::Readback`]: written by the GPU, read by the CPU.
    Readback,
    /// [`Usage::Transient`]: attachments only a pass touches.
    Transient,
    /// Written once and copied from (texture and mesh uploads): host memory
    /// first, so the BAR stays for the per-frame [`Upload`](Self::Upload)
    /// rings.
    Staging,
}

impl MemoryUse {
    /// numerobis's usage, and whether to ask as if over the budget.
    pub(crate) const fn usage(self) -> (Usage, bool) {
        match self {
            Self::Device => (Usage::Device, false),
            Self::DeviceMapped => (Usage::DeviceMapped, false),
            Self::Upload => (Usage::Upload, false),
            Self::Readback => (Usage::Readback, false),
            Self::Transient => (Usage::Transient, false),
            Self::Staging => (Usage::Upload, true),
        }
    }

    /// Whether its memory is mapped, so a [`Mapped`] can
    /// live in it.
    #[must_use]
    pub const fn is_mapped(self) -> bool {
        matches!(
            self,
            Self::DeviceMapped | Self::Upload | Self::Readback | Self::Staging
        )
    }
}

/// How much a resource matters when VRAM runs short
/// (`VK_EXT_memory_priority`; ignored without it). The driver pages out
/// low priorities first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Priority {
    /// Staging, spares: fine in host memory.
    Low,
    #[default]
    Normal,
    /// Render targets and what every frame reads.
    High,
}

impl Priority {
    pub(crate) const COUNT: usize = 3;

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Low => 0,
            Self::Normal => 1,
            Self::High => 2,
        }
    }

    /// `VkMemoryPriorityAllocateInfoEXT::priority`.
    pub(crate) const fn value(self) -> f32 {
        match self {
            Self::Low => 0.25,
            Self::Normal => 0.5,
            Self::High => 1.0,
        }
    }
}

/// Something the host wants to log once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Warning {
    /// Three quarters of `maxMemoryAllocationCount` are live.
    NearAllocationLimit { live: u32, limit: u32 },
    /// A heap is past its budget: resources that may live in host memory
    /// go there until it isn't.
    OverBudget { heap: u32, available: u64 },
}

impl std::fmt::Display for Warning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NearAllocationLimit { live, limit } => {
                write!(f, "{live} of {limit} Vulkan memory allocations live")
            }
            Self::OverBudget { heap, available } => {
                write!(
                    f,
                    "memory heap {heap} past its budget ({} MiB left): new resources go to host memory",
                    available >> 20
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_asks_host_first() {
        assert_eq!(MemoryUse::Staging.usage(), (Usage::Upload, true));
        assert!(MemoryUse::Staging.is_mapped());
        assert!(!MemoryUse::Device.is_mapped());
    }
}
