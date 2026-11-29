//! Queries: timestamps, occlusion and statistics anywhere, resets outside
//! a pass.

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

impl Commands<'_> {
    /// `vkCmdBeginQuery` of `query` in an occlusion or statistics pool;
    /// `precise` counts samples exactly (occlusion only). Ended with
    /// [`end_query`](Self::end_query) in the same pass, or outside passes
    /// both.
    ///
    /// # Panics
    ///
    /// When `pool` is stale, of timestamps, or lacks `query`, or `precise`
    /// is asked of statistics.
    pub fn begin_query(&mut self, pool: QueryPool, query: u32, precise: bool) {
        let rec = &*self;
        rec.shared.check(&pool);
        assert!(
            pool.ty != vk::QueryType::TIMESTAMP && pool.contains(query, 1),
            "query {query} of a pool of {} {:?} queries",
            pool.count,
            pool.ty
        );
        assert!(
            !precise || pool.ty == vk::QueryType::OCCLUSION,
            "precise is for occlusion"
        );
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: a live pool of a type that begins, a query inside it.
        unsafe {
            rec.shared
                .raw
                .cmd_begin_query(rec.raw, pool.raw, query, flags);
        };
    }

    /// `vkCmdEndQuery` of a query [`begin_query`](Self::begin_query) began.
    ///
    /// # Panics
    ///
    /// When `pool` is stale, of timestamps, or lacks `query`.
    pub fn end_query(&mut self, pool: QueryPool, query: u32) {
        let rec = &*self;
        rec.shared.check(&pool);
        assert!(
            pool.ty != vk::QueryType::TIMESTAMP && pool.contains(query, 1),
            "query {query} of a pool of {} {:?} queries",
            pool.count,
            pool.ty
        );
        // SAFETY: a live pool, a query inside it.
        unsafe { rec.shared.raw.cmd_end_query(rec.raw, pool.raw, query) };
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
