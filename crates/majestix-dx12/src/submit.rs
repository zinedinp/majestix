//! Work beside the frames, on the same queue.

use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use majestix_core::backend;
use majestix_core::image::Sink;

use crate::Direct3D12;
use crate::command::Recording;
use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::handle::Buffer;

/// Work submitted beside the frames.
pub struct Submission {
    shared: Arc<Shared>,
    value: u64,
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Submission")
            .field("value", &self.value)
            .finish_non_exhaustive()
    }
}

impl Submission {
    pub(crate) fn is_of(&self, shared: &Arc<Shared>) -> bool {
        Arc::ptr_eq(&self.shared, shared)
    }

    /// The value the device's fence has once it is done.
    #[must_use]
    pub const fn value(&self) -> u64 {
        self.value
    }
}

impl backend::Submission<Direct3D12> for Submission {
    fn wait(&self, timeout: Duration) -> Result<bool> {
        let done = self.shared.wait(self.value, timeout)?;
        if done {
            self.shared.poll();
            self.shared.collect_done();
        }
        Ok(done)
    }

    fn is_done(&self) -> Result<bool> {
        let done = self.shared.reached() >= self.value;
        self.shared.alive()?;
        Ok(done)
    }
}

/// The epoch a submission being recorded holds back; let go when it is
/// called off.
struct Pin<'a> {
    shared: &'a Shared,
    epoch: u64,
}

impl Drop for Pin<'_> {
    fn drop(&mut self) {
        self.shared.unpin(self.epoch);
    }
}

impl Device {
    pub(crate) fn submit_with<E: From<Error>>(
        &self,
        after: &[&Submission],
        record: impl FnOnce(&mut Recording<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Submission, E> {
        let s = &self.shared;
        s.alive()?;
        // One queue runs them in order.
        if !after.iter().all(|a| a.is_of(s)) {
            return Err(Error::Invalid("a submission of another device").into());
        }
        let pin = Pin {
            shared: s,
            epoch: s.pin(),
        };
        let mut recording = Recording::new(s, pin.epoch, None)?;
        record(&mut recording)?;
        let value = recording.done()?.execute()?;
        s.pinned_until(value, pin.epoch);
        // The fence lets it go now.
        std::mem::forget(pin);
        Ok(Submission {
            shared: s.clone(),
            value,
        })
    }

    pub(crate) fn submit_staged<E: From<Error>>(
        &self,
        after: &[&Submission],
        len: u64,
        align: u64,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
        record: impl FnOnce(&mut Recording<'_>, Buffer, u64) -> Result<()>,
    ) -> std::result::Result<Submission, E> {
        self.submit_with(after, |rec| {
            let (buffer, offset, to) = rec.stage(len.max(4), align)?;
            let to = NonNull::new(to).ok_or(Error::OutOfMemory)?;
            let len = usize::try_from(len).map_err(|_| Error::OutOfMemory)?;
            // SAFETY: `len` bytes of upload memory that only this recording
            // has.
            fill(&mut unsafe { Sink::from_raw(to, len) })?;
            record(rec, buffer, offset)?;
            Ok(())
        })
    }
}
