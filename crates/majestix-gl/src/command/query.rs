//! Timestamps and counts in the command stream (see
//! [`crate::resource::query`]). GL runs commands as they come, so each
//! lands between the commands recorded around it, in or out of a pass.

use glow::HasContext;

use super::Commands;
use crate::handle::Query;
use crate::resource::query::Counter;

impl Commands<'_> {
    /// Writes the GPU's time into `query` once the commands before have
    /// finished.
    ///
    /// # Panics
    ///
    /// Without [`Device::timestamps`](crate::Device::timestamps), or for a
    /// stale or foreign query.
    pub fn write_timestamp(&mut self, query: Query) {
        assert!(self.device.timestamps(), "timestamps need TimerQuery");
        self.device.check(query.id, "query");
        // SAFETY: a live query, not open as a count.
        unsafe { self.gl().query_counter(query.raw, glow::TIMESTAMP) };
    }

    /// Starts counting `counter` into `query`, until
    /// [`end_query`](Self::end_query).
    ///
    /// # Panics
    ///
    /// When the context can't count it ([`Device::counts`](crate::Device::counts)),
    /// a query of `counter` is open already, or for a stale or foreign query.
    pub fn begin_query(&mut self, counter: Counter, query: Query) {
        assert!(self.device.counts(counter), "{counter:?} not counted here");
        assert_eq!(self.counting & counter.bit(), 0, "{counter:?} open twice");
        self.device.check(query.id, "query");
        // SAFETY: a live query; none of this target is open.
        unsafe { self.gl().begin_query(counter.target(), query.raw) };
        self.counting |= counter.bit();
    }

    /// Ends the open query of `counter`.
    ///
    /// # Panics
    ///
    /// When none is open.
    pub fn end_query(&mut self, counter: Counter) {
        assert_ne!(self.counting & counter.bit(), 0, "{counter:?} not open");
        // SAFETY: `begin_query` opened one of this target.
        unsafe { self.gl().end_query(counter.target()) };
        self.counting &= !counter.bit();
    }
}
