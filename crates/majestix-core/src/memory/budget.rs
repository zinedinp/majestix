//! What the OS lets the process use of each heap, as of the last read.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const UNKNOWN: u64 = u64::MAX;

/// One heap's last read.
#[derive(Debug)]
struct Heap {
    budget: AtomicU64,
    usage: AtomicU64,
    /// This device's own bytes at the read: what it allocated since is
    /// added to the usage, which can't know it yet.
    own_at_read: AtomicU64,
}

/// The last budget read, in atomics: every allocation looks at it, and
/// only a read takes a lock (the caller's).
#[derive(Debug)]
pub struct Budgets {
    /// When it was read, in nanoseconds since `since`; [`UNKNOWN`]: never.
    read_at: AtomicU64,
    since: Instant,
    heaps: Vec<Heap>,
}

impl Budgets {
    /// For `heaps` heaps, nothing read yet.
    #[must_use]
    pub fn new(heaps: usize) -> Self {
        Self {
            read_at: AtomicU64::new(UNKNOWN),
            since: Instant::now(),
            heaps: (0..heaps)
                .map(|_| Heap {
                    budget: AtomicU64::new(UNKNOWN),
                    usage: AtomicU64::new(UNKNOWN),
                    own_at_read: AtomicU64::new(0),
                })
                .collect(),
        }
    }

    fn now(&self) -> u64 {
        u64::try_from(self.since.elapsed().as_nanos()).unwrap_or(UNKNOWN - 1)
    }

    /// The last read is at least `max_age` old, or there is none.
    #[must_use]
    pub fn is_stale(&self, max_age: Duration) -> bool {
        self.now()
            .checked_sub(self.read_at.load(Relaxed))
            .is_none_or(|age| u128::from(age) >= max_age.as_nanos())
    }

    /// Files a read of `heap`: `budget` and `usage` in bytes, `None` where
    /// the driver said nothing; `own`: what this device had allocated in
    /// it before the read.
    pub fn store(&self, heap: usize, budget: Option<u64>, usage: Option<u64>, own: u64) {
        let Some(h) = self.heaps.get(heap) else {
            return;
        };
        h.budget.store(budget.unwrap_or(UNKNOWN), Relaxed);
        h.usage.store(usage.unwrap_or(UNKNOWN), Relaxed);
        h.own_at_read.store(own, Relaxed);
    }

    /// Every heap is filed: the read counts from now.
    pub fn mark_read(&self) {
        self.read_at.store(self.now(), Relaxed);
    }

    /// `heap`'s budget and usage as read.
    #[must_use]
    pub fn read(&self, heap: usize) -> (Option<u64>, Option<u64>) {
        let known = |v: &AtomicU64| Some(v.load(Relaxed)).filter(|&v| v != UNKNOWN);
        self.heaps
            .get(heap)
            .map_or((None, None), |h| (known(&h.budget), known(&h.usage)))
    }

    /// `heap`'s budget and the process's usage of it as of the last read,
    /// plus what this device, now at `own` bytes, allocated since.
    #[must_use]
    pub fn current(&self, heap: usize, own: u64) -> Option<(u64, u64)> {
        let (budget, usage) = self.read(heap);
        let since = own.saturating_sub(self.heaps.get(heap)?.own_at_read.load(Relaxed));
        Some((budget?, usage?.saturating_add(since)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_allocated_since_counts() {
        let b = Budgets::new(2);
        assert!(b.is_stale(Duration::from_secs(1)));
        assert_eq!(b.current(0, 0), None);
        b.store(0, Some(1000), Some(300), 100);
        b.store(1, None, Some(5), 0);
        b.mark_read();
        assert!(!b.is_stale(Duration::from_secs(60)));
        assert_eq!(b.current(0, 150), Some((1000, 350)));
        assert_eq!(b.current(0, 40), Some((1000, 300)), "freed: no credit");
        assert_eq!(b.current(1, 0), None);
        assert_eq!(b.read(1), (None, Some(5)));
        assert_eq!(b.current(2, 0), None);
    }
}
