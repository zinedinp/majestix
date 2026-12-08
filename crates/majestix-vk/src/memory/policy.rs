//! How much of the GPU's memory a device may take, and what happens past
//! that: [`MemoryPolicy`], set per device with
//! [`Device::set_memory_policy`](crate::Device::set_memory_policy).
//!
//! The default suits a renderer that owns the GPU: past a heap's budget
//! what may live in host memory goes there, so a frame still draws. A
//! device that only computes next to one that draws, on the same GPU,
//! wants the opposite: fail early, so the renderer keeps its room
//! ([`MemoryPolicy::compute`]).

use super::BLOCK_CAP;

/// What an allocation in device-local memory does past the heap's budget
/// (or the policy's cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverBudget {
    /// Moves to host memory where the resource's use allows it (slower,
    /// but it works): a renderer's choice.
    #[default]
    SpillToHost,
    /// Fails with [`Error::OverBudget`](crate::Error::OverBudget): the
    /// caller frees memory, waits for retired resources, or works in
    /// smaller pieces.
    Fail,
}

/// How much device-local memory a device may take, and how it grows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPolicy {
    /// What an allocation past the budget or the cap does.
    pub over_budget: OverBudget,
    /// The share (1 to 100) of each device-local heap the process may fill
    /// before this device's allocations are refused (or spill), counting
    /// the allocation asked for. Of the heap's budget and the process's
    /// usage with `VK_EXT_memory_budget`, which count every device of the
    /// process on that GPU (a renderer's too); of the heap's size and this
    /// device's own allocations without it. `None`: no cap but the budget.
    pub cap_percent: Option<u8>,
    /// The largest shared block (`vkAllocateMemory`) a memory type grows
    /// by; resources of more than half of it get one of their own. Smaller
    /// blocks return memory sooner and fit under a cap more closely.
    pub block_cap: u64,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            over_budget: OverBudget::SpillToHost,
            cap_percent: None,
            block_cap: BLOCK_CAP,
        }
    }
}

impl MemoryPolicy {
    /// For a device that computes beside a renderer on the same GPU: fails
    /// past `cap_percent` of the budget instead of spilling, in 8 MiB
    /// blocks.
    #[must_use]
    pub const fn compute(cap_percent: u8) -> Self {
        Self {
            over_budget: OverBudget::Fail,
            cap_percent: Some(cap_percent),
            block_cap: 8 << 20,
        }
    }

    /// Whether `used + size` bytes stay under the cap of a heap that may
    /// hold `limit` bytes (its budget, or its size).
    #[must_use]
    pub(crate) fn fits(&self, limit: u64, used: u64, size: u64) -> bool {
        let Some(percent) = self.cap_percent else {
            return true;
        };
        let percent = u128::from(percent.clamp(1, 100));
        let cap = u128::from(limit) * percent / 100;
        u128::from(used) + u128::from(size) <= cap
    }

    /// The block size, at least 1 MiB.
    #[must_use]
    pub(crate) fn block_cap(&self) -> u64 {
        self.block_cap.max(1 << 20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_counts_the_new_allocation() {
        let none = MemoryPolicy::default();
        assert!(none.fits(100, 100, 1_000), "no cap");
        let p = MemoryPolicy::compute(70);
        assert!(p.fits(1000, 600, 100));
        assert!(!p.fits(1000, 600, 101));
        assert!(!p.fits(u64::MAX, u64::MAX, 1), "no overflow");
        let zero = MemoryPolicy {
            cap_percent: Some(0),
            ..p
        };
        assert!(zero.fits(1000, 0, 10), "0 % is taken as 1 %");
        assert_eq!(MemoryPolicy { block_cap: 0, ..p }.block_cap(), 1 << 20);
    }
}
