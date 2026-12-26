//! Work beside the frames, on the same context.

use std::rc::Rc;
use std::time::Duration;

use majestix_core::backend;
use majestix_core::desc::{BufferDesc, BufferUsage, Memory};
use majestix_core::image::Sink;

use crate::Direct3D11;
use crate::command::Recording;
use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::handle::Buffer;

/// Work submitted beside the frames.
pub struct Submission {
    shared: Rc<Shared>,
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
    pub(crate) fn is_of(&self, shared: &Rc<Shared>) -> bool {
        Rc::ptr_eq(&self.shared, shared)
    }
}

impl backend::Submission<Direct3D11> for Submission {
    fn wait(&self, timeout: Duration) -> Result<bool> {
        let done = self.shared.wait(self.value, timeout)?;
        if done {
            self.shared.poll();
        }
        Ok(done)
    }

    fn is_done(&self) -> Result<bool> {
        Ok(self.shared.reached()? >= self.value)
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
        // One context runs them in order.
        if !after.iter().all(|a| a.is_of(s)) {
            return Err(Error::Invalid("a submission of another device").into());
        }
        let mut recording = Recording::new(s, None);
        record(&mut recording)?;
        recording.done()?;
        let value = s.signal()?;
        s.flush();
        if s.frames.get() == 0 {
            s.next_epoch();
        }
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
        // At its start any alignment holds.
        let _ = align;
        let s = &self.shared;
        let bytes = usize::try_from(len).map_err(|_| Error::OutOfMemory)?;
        let buffer = Temporary(
            s,
            s.make_buffer(&BufferDesc {
                memory: Memory::Upload,
                ..BufferDesc::new(len.max(4), BufferUsage::COPY_SRC)
            })?,
        );
        let host = buffer.1.data().host.as_ref().ok_or(Error::OutOfMemory)?;
        // SAFETY: `len` bytes that nothing else has.
        fill(&mut unsafe { Sink::from_raw(host.range(0, len), bytes) })?;
        self.submit_with(after, |rec| Ok(record(rec, buffer.1, 0)?))
    }
}

/// A buffer retired as this drops.
struct Temporary<'a>(&'a Shared, Buffer);

impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        self.0.retire(self.1.id);
    }
}
