//! Queries: timestamps, occlusion and statistics anywhere, resets outside
//! a pass. Results, host resets and timestamps as time are the device's
//! (`device/query.rs`).

use ash::vk;

use super::{Commands, Recording};
use crate::base::handle::QueryPool;
use crate::device::Via;
use crate::sync::barrier::legacy_stages;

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
    /// [`write_timestamp`](Self::write_timestamp) with a
    /// `synchronization2` stage (`vkCmdWriteTimestamp2`; lowered to
    /// `vkCmdWriteTimestamp` without it: a stage 1.0 lacks becomes the
    /// one that holds it, else `BOTTOM_OF_PIPE`, which is later, never
    /// earlier). [`Queue::elapsed`](crate::Queue::elapsed) turns two into
    /// time.
    ///
    /// # Panics
    ///
    /// When `pool` is stale, not of timestamps, or lacks `query`, or
    /// `stage` isn't one stage.
    pub fn write_timestamp2(
        &mut self,
        stage: vk::PipelineStageFlags2,
        pool: QueryPool,
        query: u32,
    ) {
        let rec = &*self;
        let s = rec.shared;
        s.check(&pool);
        assert!(
            pool.ty == vk::QueryType::TIMESTAMP && pool.contains(query, 1),
            "timestamp {query} of a pool of {} {:?} queries",
            pool.count,
            pool.ty
        );
        assert!(
            stage.as_raw().is_power_of_two(),
            "{stage:?} isn't one stage"
        );
        // SAFETY: a live timestamp pool, a query inside it, one stage.
        unsafe {
            match &s.sync2 {
                Some(Via::Core) => s.raw.cmd_write_timestamp2(rec.raw, stage, pool.raw, query),
                Some(Via::Ext(route)) => {
                    route.cmd_write_timestamp2(rec.raw, stage, pool.raw, query);
                }
                None => {
                    let lowered = legacy_stages(stage, true);
                    let one = if lowered.as_raw().is_power_of_two() {
                        lowered
                    } else {
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE
                    };
                    s.raw.cmd_write_timestamp(rec.raw, one, pool.raw, query);
                }
            }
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
