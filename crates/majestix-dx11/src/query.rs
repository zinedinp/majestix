//! GPU timestamps, and counts of what the pipeline did. Direct3D 11 hands
//! both to the CPU alone, a query object each.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;

use windows::Win32::Graphics::Direct3D11::*;

use crate::command::{InPass, Recording};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::timeline::query;

/// Queries fetched together.
struct Sent {
    /// Says how fast the timestamps count, and whether they do evenly.
    clock: Option<ID3D11Query>,
    slots: Vec<ID3D11Query>,
}

/// The queries of some slots: those of the recording, those on their way.
struct Slots {
    device: Device,
    kind: D3D11_QUERY,
    count: u32,
    open: RefCell<Vec<Option<ID3D11Query>>>,
    clock: RefCell<Option<ID3D11Query>>,
    sent: RefCell<VecDeque<Sent>>,
    spare: RefCell<Vec<ID3D11Query>>,
}

impl Slots {
    fn new(device: &Device, kind: D3D11_QUERY, count: u32) -> Result<Self> {
        device.shared.alive()?;
        Ok(Self {
            device: device.clone(),
            kind,
            count,
            open: RefCell::new(vec![None; count as usize]),
            clock: RefCell::default(),
            sent: RefCell::default(),
            spare: RefCell::default(),
        })
    }

    /// Slot `index`'s query, a new one.
    fn slot(&self, index: u32) -> Result<ID3D11Query> {
        assert!(index < self.count, "slot {index} of {}", self.count);
        let mut spare = self.spare.borrow_mut();
        let new = match spare.pop() {
            Some(query) => query,
            None => query(&self.device.shared.raw, self.kind)?,
        };
        let old = self.open.borrow_mut()[index as usize].replace(new.clone());
        spare.extend(old);
        Ok(new)
    }

    /// Takes the first `count` slots to where the answers are read.
    fn send(&self, count: u32) {
        assert!(count <= self.count, "{count} slots of {}", self.count);
        let mut open = self.open.borrow_mut();
        let slots = open[..count as usize]
            .iter_mut()
            .map(|q| q.take().expect("slots written before they are fetched"))
            .collect();
        self.sent.borrow_mut().push_back(Sent {
            clock: self.clock.take(),
            slots,
        });
    }

    /// The answer to `query`, laid out as `T`; `None` until the GPU is
    /// done, while `T` stays `empty`.
    fn answer<T: Copy + PartialEq>(&self, query: &ID3D11Query, empty: T) -> Option<T> {
        let mut out = empty;
        let size = u32::try_from(size_of::<T>()).ok()?;
        let flags = D3D11_ASYNC_GETDATA_DONOTFLUSH.0.cast_unsigned();
        // SAFETY: an ended query, whose answer has `T`'s layout (the
        // callers' word). While it is pending nothing is written.
        let asked = unsafe {
            self.device
                .shared
                .context
                .GetData(query, Some((&raw mut out).cast()), size, flags)
        };
        (asked.is_ok() && out != empty).then_some(out)
    }

    /// The answers that are there by now, oldest first: `N` words a slot,
    /// and the clock's ticks per second.
    fn done<const N: usize>(&self, mut each: impl FnMut(Vec<[u64; N]>, Option<u64>)) {
        let mut sent = self.sent.borrow_mut();
        while let Some(front) = sent.front() {
            let clock = front.clock.as_ref().map(|q| {
                self.answer(q, [0u64; 2])
                    // `D3D11_QUERY_DATA_TIMESTAMP_DISJOINT`: the frequency,
                    // then whether it changed.
                    .map(|[frequency, disjoint]| (frequency, disjoint.cast_signed() << 32 == 0))
            });
            if clock == Some(None) {
                return;
            }
            let answers: Option<Vec<_>> = front
                .slots
                .iter()
                .map(|q| self.answer(q, [u64::MAX; N]))
                .collect();
            let Some(answers) = answers else {
                return;
            };
            let clock = clock.flatten();
            if clock.is_none_or(|(_, even)| even) {
                each(answers, clock.map(|(frequency, _)| frequency));
            }
            if let Some(over) = sent.pop_front() {
                self.spare.borrow_mut().extend(over.slots);
            }
        }
    }
}

/// Times of a recording's points, as [`Timestamps::fetched`] has them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ticks {
    pub ticks: Vec<u64>,
    /// Ticks per second.
    pub frequency: u64,
}

/// Slots for the time the GPU reaches a point of a recording.
pub struct Timestamps {
    slots: Slots,
    last: RefCell<Option<Ticks>>,
}

impl Timestamps {
    /// `count` slots.
    ///
    /// # Errors
    ///
    /// The device was lost.
    pub fn new(device: &Device, count: u32) -> Result<Self> {
        Ok(Self {
            slots: Slots::new(device, D3D11_QUERY_TIMESTAMP, count)?,
            last: RefCell::default(),
        })
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.slots.count
    }

    /// The newest times of a [`Recording::fetch_timestamps`] the GPU is
    /// done with. Those during which its clock changed are left out.
    #[must_use]
    pub fn fetched(&self) -> Option<Ticks> {
        self.slots.done::<1>(|words, frequency| {
            *self.last.borrow_mut() = Some(Ticks {
                ticks: words.into_iter().flatten().collect(),
                frequency: frequency.unwrap_or(1),
            });
        });
        self.last.borrow().clone()
    }
}

/// Slots for what the pipeline did between two points of a recording.
pub struct Statistics {
    slots: Slots,
    last: RefCell<Option<Vec<Counts>>>,
    /// The slots being counted in, by bit.
    counting: Cell<u64>,
}

impl Statistics {
    /// `count` slots, 64 at most.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for more; the device was lost.
    pub fn new(device: &Device, count: u32) -> Result<Self> {
        if count > u64::BITS {
            return Err(Error::Invalid("more than 64 slots of statistics"));
        }
        Ok(Self {
            slots: Slots::new(device, D3D11_QUERY_PIPELINE_STATISTICS, count)?,
            last: RefCell::default(),
            counting: Cell::new(0),
        })
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.slots.count
    }

    /// The newest counts of a [`Recording::fetch_statistics`] the GPU is
    /// done with.
    #[must_use]
    pub fn fetched(&self) -> Option<Vec<Counts>> {
        self.slots.done::<{ Counts::WORDS }>(|words, _| {
            *self.last.borrow_mut() = Some(words.into_iter().map(Counts::from).collect());
        });
        self.last.borrow().clone()
    }
}

/// One slot of [`Statistics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    pub vertices: u64,
    pub primitives: u64,
    pub vertex_shaders: u64,
    /// Primitives that reached clipping, and those it let out.
    pub clipped: u64,
    pub drawn: u64,
    pub fragment_shaders: u64,
    pub compute_shaders: u64,
}

impl Counts {
    /// `D3D11_QUERY_DATA_PIPELINE_STATISTICS`'s `u64`s.
    const WORDS: usize = 11;
}

impl From<[u64; Counts::WORDS]> for Counts {
    fn from(words: [u64; Self::WORDS]) -> Self {
        // Geometry (3, 4) and tessellation shaders (8, 9) aren't ours.
        let [
            vertices,
            primitives,
            vertex_shaders,
            _,
            _,
            clipped,
            drawn,
            fragment_shaders,
            _,
            _,
            compute_shaders,
        ] = words;
        Self {
            vertices,
            primitives,
            vertex_shaders,
            clipped,
            drawn,
            fragment_shaders,
            compute_shaders,
        }
    }
}

impl Recording<'_> {
    /// Writes the time what was recorded so far is done into slot `index`.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn timestamp(&mut self, times: &Timestamps, index: u32) {
        let slots = &times.slots;
        let made = slots.slot(index).and_then(|stamp| {
            let mut clock = slots.clock.borrow_mut();
            if clock.is_none() {
                let new = query(&self.shared().raw, D3D11_QUERY_TIMESTAMP_DISJOINT)?;
                // SAFETY: a live query, ended as the times are fetched.
                unsafe { self.context().Begin(&new) };
                *clock = Some(new);
            }
            Ok(stamp)
        });
        match made {
            // SAFETY: a live query not in use.
            Ok(stamp) => unsafe { self.context().End(&stamp) },
            Err(e) => self.fail(e),
        }
    }

    /// Counts what is recorded from here on in slot `index`, up to
    /// [`end_statistics`](Self::end_statistics).
    ///
    /// # Panics
    ///
    /// For a slot past the last, or one being counted in.
    pub fn begin_statistics(&mut self, counts: &Statistics, index: u32) {
        match counts.slots.slot(index) {
            Ok(query) => {
                let bit = 1 << index;
                assert!(counts.counting.get() & bit == 0, "slot {index} counts");
                counts.counting.set(counts.counting.get() | bit);
                // SAFETY: a live query not in use.
                unsafe { self.context().Begin(&query) };
            }
            Err(e) => self.fail(e),
        }
    }

    /// Ends the count [`begin_statistics`](Self::begin_statistics) began.
    ///
    /// # Panics
    ///
    /// For a slot past the last, or one not begun.
    pub fn end_statistics(&mut self, counts: &Statistics, index: u32) {
        let bit = 1u64.checked_shl(index).unwrap_or(0);
        if counts.counting.get() & bit == 0 {
            assert!(self.has_failed(), "slot {index} wasn't begun");
            return;
        }
        counts.counting.set(counts.counting.get() & !bit);
        if let Some(query) = &counts.slots.open.borrow()[index as usize] {
            // SAFETY: a live query that was begun.
            unsafe { self.context().End(query) };
        }
    }

    /// Takes the first `count` slots, all written before, to where
    /// [`Timestamps::fetched`] reads them.
    ///
    /// # Panics
    ///
    /// For slots past the last, or not written.
    pub fn fetch_timestamps(&mut self, times: &Timestamps, count: u32) {
        if self.has_failed() {
            return;
        }
        if let Some(clock) = &*times.slots.clock.borrow() {
            // SAFETY: begun with the first time.
            unsafe { self.context().End(clock) };
        }
        times.slots.send(count);
    }

    /// The same for counts and [`Statistics::fetched`].
    ///
    /// # Panics
    ///
    /// As [`fetch_timestamps`](Self::fetch_timestamps).
    pub fn fetch_statistics(&mut self, counts: &Statistics, count: u32) {
        if !self.has_failed() {
            counts.slots.send(count);
        }
    }
}

impl InPass<'_, '_> {
    /// [`Recording::timestamp`] in a pass.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn timestamp(&mut self, times: &Timestamps, index: u32) {
        self.recording().timestamp(times, index);
    }

    /// [`Recording::begin_statistics`] in a pass, which it ends in.
    ///
    /// # Panics
    ///
    /// As it.
    pub fn begin_statistics(&mut self, counts: &Statistics, index: u32) {
        self.recording().begin_statistics(counts, index);
    }

    /// [`Recording::end_statistics`] in a pass.
    ///
    /// # Panics
    ///
    /// As it.
    pub fn end_statistics(&mut self, counts: &Statistics, index: u32) {
        self.recording().end_statistics(counts, index);
    }
}
