//! Frames in flight, and the epochs the retire queue counts.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use majestix_core::backend::{self, Slot};

use crate::Direct3D12;
use crate::command::{Recorded, Recording};
use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::submit::Submission;

/// The ring of frames in flight: one per device.
pub struct Frames {
    device: Device,
    /// The fence value each slot's last frame is done at.
    slots: Vec<u64>,
    timeout: Duration,
}

impl Frames {
    /// A ring of `count` frames.
    ///
    /// # Errors
    ///
    /// [`Error::FramesTaken`] when the device has a ring already.
    ///
    /// # Panics
    ///
    /// With `count` 0.
    pub fn new(device: &Device, count: u32) -> Result<Self> {
        assert!(count > 0, "a ring of no frames");
        device.shared.alive()?;
        device.shared.claim_frames(count)?;
        Ok(Self {
            device: device.clone(),
            slots: vec![0; count as usize],
            timeout: Duration::MAX,
        })
    }

    /// How long [`begin`](backend::Frames::begin) waits for a slot's last
    /// frame before it gives up with [`Error::Timeout`]; `None`, the
    /// default, waits without end.
    pub fn set_timeout(&mut self, timeout: Option<Duration>) {
        self.timeout = timeout.unwrap_or(Duration::MAX);
    }
}

impl backend::Frames<Direct3D12> for Frames {
    fn count(&self) -> u32 {
        u32::try_from(self.slots.len()).expect("made from a u32")
    }

    fn begin(&mut self) -> Result<Frame<'_>> {
        let shared = self.device.shared.clone();
        shared.alive()?;
        let epoch = shared.epoch.load(SeqCst);
        let n = self.slots.len() as u64;
        let index = usize::try_from(epoch % n).expect("below the slot count");
        if !shared.wait(self.slots[index], self.timeout)? {
            return Err(Error::Timeout);
        }
        shared.poll();
        // The slot held frame `epoch - n`, and every older frame was waited
        // for when the frame after it in its slot began.
        shared.collect(epoch.saturating_sub(n));
        let slot = Slot {
            index: u32::try_from(index).expect("below the slot count"),
            count: backend::Frames::count(self),
        };
        Ok(Frame {
            shared,
            last: RefCell::new(&mut self.slots[index]),
            epoch,
            slot,
            recording: Cell::new(false),
        })
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let s = &*self.device.shared;
        let last = self.slots.iter().copied().max().unwrap_or(0);
        if s.alive().is_ok() {
            let _ = s.wait(last, Duration::MAX);
        }
        s.release_frames();
        s.poll();
        // Every frame has finished, and none is being recorded; what
        // submissions in flight pin stays.
        s.collect(u64::MAX);
    }
}

/// One frame being recorded. Dropping it without submitting skips it.
pub struct Frame<'a> {
    shared: Arc<Shared>,
    last: RefCell<&'a mut u64>,
    epoch: u64,
    slot: Slot,
    recording: Cell<bool>,
}

impl Frame<'_> {
    pub(crate) fn is_of(&self, device: &Device) -> bool {
        Arc::ptr_eq(&self.shared, &device.shared)
    }

    /// Runs `recorded`, a recording of this frame.
    pub(crate) fn run(&self, recorded: Recorded) -> Result<()> {
        self.shared.alive()?;
        assert!(
            Arc::ptr_eq(&recorded.shared, &self.shared) && recorded.epoch == self.epoch,
            "a recording of another frame"
        );
        **self.last.borrow_mut() = recorded.execute()?;
        Ok(())
    }
}

impl<'a> backend::Frame<'a, Direct3D12> for Frame<'a> {
    fn number(&self) -> u64 {
        self.epoch
    }

    fn slot(&self) -> Slot {
        self.slot
    }

    fn record(&self) -> Result<Recording<'_>> {
        self.shared.alive()?;
        assert!(
            !self.recording.replace(true),
            "one recording at a time per frame"
        );
        Recording::new(&self.shared, self.epoch, Some(&self.recording))
            .inspect_err(|_| self.recording.set(false))
    }

    fn submit(self, recorded: Recorded) -> Result<()> {
        self.run(recorded)
    }

    fn after(&self, earlier: &Submission) -> Result<()> {
        // One queue runs both in order, and what ends a submission makes
        // its writes visible to the next.
        if earlier.is_of(&self.shared) {
            Ok(())
        } else {
            Err(Error::Invalid("a submission of another device"))
        }
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        // What is retired from now on goes under the next frame.
        self.shared.epoch.store(self.epoch + 1, SeqCst);
    }
}
