//! The host's side of queries: their results, resetting them without a
//! command buffer (`hostQueryReset`, core 1.2), and timestamps as time.
//!
//! What a timestamp query holds is ticks of the queue's clock:
//! `timestampValidBits` of them count (the rest are garbage, and the
//! count wraps), each `timestampPeriod` nanoseconds long.
//! [`Queue::elapsed`] does both.

use std::time::Duration;

use ash::vk;

use super::{Device, Queue, Via};
use crate::base::handle::QueryPool;
use crate::error::{Error, Result};

impl Device {
    /// The 64-bit results of `count` queries from `first`, [`values`](QueryPool::values)
    /// per query in a row; `None` while one of them isn't available yet
    /// (its frame hasn't finished).
    ///
    /// # Errors
    ///
    /// The device is lost; [`Error::Stale`] when `pool` was retired.
    ///
    /// # Panics
    ///
    /// When the queries run past `pool`.
    pub fn query_results(
        &self,
        pool: QueryPool,
        first: u32,
        count: u32,
    ) -> Result<Option<Vec<u64>>> {
        self.shared.alive()?;
        self.shared.try_check(&pool)?;
        assert!(
            pool.contains(first, count),
            "queries {first}+{count} past the pool's {}",
            pool.count
        );
        let values = pool.values as usize;
        let mut out = vec![0_u64; count as usize * values];
        let stride = 8 * values as u64;
        let raw = &self.shared.raw;
        // SAFETY: a live pool, queries inside it, `values` u64s each in
        // `out`, which is `count * stride` bytes. ash's wrapper takes the
        // stride from the slice's element, so the entry point is called.
        let result = unsafe {
            (raw.fp_v1_0().get_query_pool_results)(
                raw.handle(),
                pool.raw,
                first,
                count,
                std::mem::size_of_val(out.as_slice()),
                out.as_mut_ptr().cast(),
                stride,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        match result {
            vk::Result::SUCCESS => Ok(Some(out)),
            vk::Result::NOT_READY => Ok(None),
            e => Err(self.shared.note(e)),
        }
    }

    /// Resets `count` queries from `first` from the host, without a
    /// command buffer (`vkResetQueryPool`): what a calibration that reads
    /// its timestamps and goes again does between runs.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] without the `hostQueryReset` feature (the plan
    /// didn't grant [`Capability::HostQueryReset`]: reset with
    /// [`Recording::reset_query_pool`](crate::Recording::reset_query_pool)
    /// then) or when the queries run past the pool, [`Error::Stale`] for
    /// a stale pool.
    ///
    /// [`Capability::HostQueryReset`]: numerobis::vulkan::Capability::HostQueryReset
    pub fn reset_queries(&self, pool: QueryPool, first: u32, count: u32) -> Result<()> {
        let s = &*self.shared;
        s.alive()?;
        s.try_check(&pool)?;
        if !pool.contains(first, count) {
            return Err(Error::Invalid("queries past the pool"));
        }
        // SAFETY: a live pool, queries inside it; the caller doesn't reset
        // queries a submission in flight still writes (Vulkan's rule; the
        // queries then read as unavailable, nothing worse).
        unsafe {
            match &s.host_reset {
                Some(Via::Core) => s.raw.reset_query_pool(pool.raw, first, count),
                Some(Via::Ext(route)) => {
                    (route.fp().reset_query_pool_ext)(s.raw.handle(), pool.raw, first, count);
                }
                None => return Err(Error::Invalid("no hostQueryReset")),
            }
        }
        Ok(())
    }

    /// Whether [`reset_queries`](Self::reset_queries) works.
    #[must_use]
    pub fn has_host_query_reset(&self) -> bool {
        self.shared.host_reset.is_some()
    }
}

impl Queue {
    /// `timestampValidBits` of its family: 0 when it writes no
    /// timestamps.
    #[must_use]
    pub fn timestamp_bits(&self) -> u32 {
        self.shared.queues[self.index].timestamp_bits
    }

    /// The time between two timestamps this queue wrote, `start` first:
    /// the ticks between them in its valid bits (so a wrap in between
    /// counts right), times `timestampPeriod`. `None` when the queue
    /// writes no timestamps.
    #[must_use]
    pub fn elapsed(&self, start: u64, end: u64) -> Option<Duration> {
        let ticks = ticks_between(start, end, self.timestamp_bits())?;
        let period = f64::from(self.shared.limits.timestamp_period);
        #[expect(
            clippy::cast_precision_loss,
            reason = "ticks past 2^53 are months of GPU time"
        )]
        Some(Duration::from_secs_f64(ticks as f64 * period * 1e-9))
    }
}

/// The ticks from `start` to `end` in the low `bits` of each.
fn ticks_between(start: u64, end: u64, bits: u32) -> Option<u64> {
    let mask = match bits {
        0 => return None,
        64.. => u64::MAX,
        n => (1 << n) - 1,
    };
    Some(end.wrapping_sub(start) & mask)
}

#[cfg(test)]
mod tests {
    use super::ticks_between;

    #[test]
    fn ticks_wrap_in_their_valid_bits() {
        assert_eq!(ticks_between(10, 25, 64), Some(15));
        assert_eq!(ticks_between(u64::MAX - 1, 3, 64), Some(5));
        // 36 valid bits: the counter wraps at 2^36, the bits above are
        // garbage.
        let wrap = 1u64 << 36;
        assert_eq!(ticks_between(wrap - 2, 3 | (7 << 40), 36), Some(5));
        assert_eq!(ticks_between(1, 2, 0), None, "no timestamps");
    }
}
