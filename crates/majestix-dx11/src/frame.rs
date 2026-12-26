//! Frames in flight, and the epochs that count them.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use majestix_core::backend::{self, Slot};

use crate::Direct3D11;
use crate::command::{Recorded, Recording};
use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::submit::Submission;

/// The ring of frames in flight: one per device.
pub struct Frames {
    device: Device,
    /// The value each slot's last frame is done at.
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
        let s = &device.shared;
        s.alive()?;
        if s.frames.get() != 0 {
            return Err(Error::FramesTaken);
        }
        s.frames.set(count);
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

impl backend::Frames<Direct3D11> for Frames {
    fn count(&self) -> u32 {
        u32::try_from(self.slots.len()).expect("made from a u32")
    }

    fn begin(&mut self) -> Result<Frame<'_>> {
        let shared = self.device.shared.clone();
        shared.alive()?;
        let epoch = shared.epoch.get();
        let index = usize::try_from(epoch % self.slots.len() as u64).expect("below the count");
        if !shared.wait(self.slots[index], self.timeout)? {
            return Err(Error::Timeout);
        }
        shared.poll();
        let slot = Slot {
            index: u32::try_from(index).expect("below the slot count"),
            count: backend::Frames::count(self),
        };
        shared.enter();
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
        let _ = s.wait(last, Duration::MAX);
        s.frames.set(0);
        s.poll();
    }
}

/// One frame being recorded. Dropping it without submitting skips it.
pub struct Frame<'a> {
    shared: Rc<Shared>,
    last: RefCell<&'a mut u64>,
    epoch: u64,
    slot: Slot,
    recording: Cell<bool>,
}

impl Frame<'_> {
    pub(crate) fn is_of(&self, device: &Device) -> bool {
        Rc::ptr_eq(&self.shared, &device.shared)
    }

    /// Ends what `recorded`, a recording of this frame, did. The driver
    /// gets it with the next flush or present.
    pub(crate) fn run(&self, recorded: &Recorded) -> Result<()> {
        self.shared.alive()?;
        assert!(
            Rc::ptr_eq(&recorded.shared, &self.shared) && recorded.epoch == self.epoch,
            "a recording of another frame"
        );
        self.shared.signal().map(drop)
    }
}

impl<'a> backend::Frame<'a, Direct3D11> for Frame<'a> {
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
        Ok(Recording::new(&self.shared, Some(&self.recording)))
    }

    fn submit(self, recorded: Recorded) -> Result<()> {
        self.run(&recorded)?;
        self.shared.flush();
        Ok(())
    }

    fn after(&self, earlier: &Submission) -> Result<()> {
        // One context runs both in order.
        if earlier.is_of(&self.shared) {
            Ok(())
        } else {
            Err(Error::Invalid("a submission of another device"))
        }
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        let s = &self.shared;
        s.next_epoch();
        // A frame called off ran, too, as far as it was recorded.
        **self.last.borrow_mut() = s.signalled();
        s.leave();
    }
}
