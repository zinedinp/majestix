//! Query pools.

use ash::vk;

use super::{Handle, Id, sealed};

/// `VkQueryPool`, with its type and query count, which the commands are
/// checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryPool {
    pub(crate) raw: vk::QueryPool,
    pub(crate) id: Id,
    pub(crate) ty: vk::QueryType,
    pub(crate) count: u32,
}

handle!(QueryPool);

impl QueryPool {
    #[must_use]
    pub fn raw(&self) -> vk::QueryPool {
        self.raw
    }

    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// `count` queries from `first` lie in the pool.
    pub(crate) fn contains(&self, first: u32, count: u32) -> bool {
        count > 0
            && first
                .checked_add(count)
                .is_some_and(|end| end <= self.count)
    }
}
