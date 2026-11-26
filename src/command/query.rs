//! Queries: timestamps anywhere, resets outside a pass.

use ash::vk;

use super::{Commands, Recording};
use crate::base::handle::QueryPool;

impl Commands<'_> {
    /// `vkCmdWriteTimestamp` into `query` of the timestamp pool `pool`,
    /// once the commands before it reached `stage`.
    ///
    /// # Panics
    ///
    /// When `pool` is stale, not of timestamps, or lacks `query`.
    pub fn write_timestamp(&mut self, stage: vk::PipelineStageFlags, pool: QueryPool, query: u32) {
        let rec = &*self;
        rec.shared.check(&pool);
        assert!(
            pool.ty == vk::QueryType::TIMESTAMP && pool.contains(query, 1),
            "timestamp {query} of a pool of {} {:?} queries",
            pool.count,
            pool.ty
        );
        // SAFETY: a live timestamp pool, a query inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_write_timestamp(rec.raw, stage, pool.raw, query);
        };
    }
}

impl Recording<'_> {
    /// `vkCmdResetQueryPool` of `count` queries from `first`.
    ///
    /// # Panics
    ///
    /// When `pool` is stale or the queries run past it.
    pub fn reset_query_pool(&mut self, pool: QueryPool, first: u32, count: u32) {
        self.outside();
        let s = self.shared;
        s.check(&pool);
        assert!(
            pool.contains(first, count),
            "queries {first}+{count} past the pool's {}",
            pool.count
        );
        // SAFETY: a live pool, queries inside it.
        unsafe { s.raw.cmd_reset_query_pool(self.raw, pool.raw, first, count) };
    }
}
