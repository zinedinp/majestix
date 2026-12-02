//! The retire queue: handles waiting for the GPU to finish with them.
//!
//! A handle is filed under the epoch (the frame) that was being recorded
//! when it was retired. Every command buffer that may name it belongs to
//! that epoch or an earlier one, so once every epoch up to it has completed
//! nothing on the GPU can use it any more. A one-off submission outside the
//! frames pins the epoch it started in until it has finished.

use std::collections::VecDeque;

use crate::registry::Dead;

/// Retired handles by epoch, and the epochs one-off submissions pin.
pub struct Retired<K> {
    queue: VecDeque<(u64, Dead<K>)>,
    pins: Vec<u64>,
}

impl<K> Default for Retired<K> {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            pins: Vec::new(),
        }
    }
}

impl<K: Copy> Retired<K> {
    /// Files `dead` under `epoch`.
    pub fn push(&mut self, epoch: u64, dead: Dead<K>) {
        self.queue.push_back((epoch, dead));
    }

    /// Holds back everything from `epoch` on.
    pub fn pin(&mut self, epoch: u64) {
        self.pins.push(epoch);
    }

    /// Releases one pin of `epoch`.
    pub fn unpin(&mut self, epoch: u64) {
        if let Some(i) = self.pins.iter().position(|&p| p == epoch) {
            self.pins.swap_remove(i);
        }
    }

    /// What may be destroyed once every epoch up to `completed` has
    /// finished: filed at or before it, and before every pin.
    ///
    /// Epochs are filed almost in order (two threads retiring at a frame
    /// boundary may file out of order); this stops at the first one too
    /// new, so such a handle goes a frame later, never earlier.
    pub fn take(&mut self, completed: u64) -> Vec<Dead<K>> {
        let limit = self.limit(completed);
        let mut dead = Vec::new();
        while let Some(&(epoch, d)) = self.queue.front() {
            if epoch > limit {
                break;
            }
            dead.push(d);
            self.queue.pop_front();
        }
        dead
    }

    /// The newest epoch whose retired handles may go: `completed`, held
    /// back before every pin.
    #[must_use]
    pub fn limit(&self, completed: u64) -> u64 {
        self.pins
            .iter()
            .map(|&p| p.saturating_sub(1))
            .fold(completed, u64::min)
    }

    /// Everything, for a device that waited idle and goes.
    pub fn drain(&mut self) -> Vec<Dead<K>> {
        self.queue.drain(..).map(|(_, d)| d).collect()
    }

    /// How many handles wait.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Whether none waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Retired = super::Retired<()>;

    fn dead(raw: u64) -> Dead<()> {
        Dead {
            kind: (),
            raw,
            owner: 0,
            offset: 0,
        }
    }

    fn raws(v: &[Dead<()>]) -> Vec<u64> {
        v.iter().map(|d| d.raw).collect()
    }

    #[test]
    fn waits_for_its_epoch() {
        let mut r = Retired::default();
        r.push(3, dead(1));
        r.push(4, dead(2));
        assert_eq!(raws(&r.take(2)), [0u64; 0]);
        assert_eq!(raws(&r.take(3)), [1]);
        assert_eq!(raws(&r.take(10)), [2]);
        assert_eq!(r.len(), 0);
    }

    #[test]
    fn pin_holds_its_epoch_and_later() {
        let mut r = Retired::default();
        r.push(2, dead(1));
        r.push(5, dead(2));
        r.pin(5);
        assert_eq!(raws(&r.take(9)), [1], "before the pin");
        assert_eq!(r.len(), 1);
        r.unpin(5);
        assert_eq!(raws(&r.take(9)), [2]);
    }

    #[test]
    fn out_of_order_goes_later() {
        let mut r = Retired::default();
        r.push(6, dead(1));
        r.push(5, dead(2));
        assert_eq!(raws(&r.take(5)), [0u64; 0], "behind a newer one");
        assert_eq!(raws(&r.take(6)), [1, 2]);
    }
}
