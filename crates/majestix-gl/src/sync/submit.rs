//! Work outside the frames: [`Device::submit`] runs a recording now (GL
//! runs commands as they come) and puts a fence after it, which the
//! [`Submission`] waits for or polls.
//!
//! GL runs one context's commands in order, so a submission after another
//! needs no wait, only a memory barrier where shaders wrote storage. A
//! submission has its own push constant stream, deleted with it (GL keeps
//! a buffer commands in flight read until they are done).

use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

use glow::{HasContext, NativeFence};
use numerobis::elem::{Pod, as_bytes};
use numerobis::gl::Capability;

use super::stream::Stream;
use crate::command::Recording;
use crate::handle::Buffer;
use crate::{Device, Error, Result};

/// The frame number recordings outside the frames carry.
pub(crate) const OUTSIDE: u64 = u64::MAX;

/// A recording run outside the frames, with the fence after it.
pub struct Submission {
    device: Device,
    /// `None` once seen signalled (and deleted).
    fence: Cell<Option<NativeFence>>,
    stream: RefCell<Stream>,
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Submission")
            .field("done", &self.seen_done())
            .finish_non_exhaustive()
    }
}

impl Submission {
    /// Whether its fence was seen signalled.
    #[must_use]
    pub fn seen_done(&self) -> bool {
        let fence = self.fence.take();
        self.fence.set(fence);
        fence.is_none()
    }

    /// Waits up to `timeout` for the GPU to finish it: `true` once it
    /// has, `false` past the timeout.
    ///
    /// # Errors
    ///
    /// [`Error::Lost`] when the wait fails.
    pub fn wait(&self, timeout: Duration) -> Result<bool> {
        let Some(fence) = self.fence.get() else {
            return Ok(true);
        };
        let gl = self.device.gl();
        let deadline = Instant::now().checked_add(timeout);
        let mut flags = glow::SYNC_FLUSH_COMMANDS_BIT;
        loop {
            let left = deadline.map_or(Duration::MAX, |d| {
                d.saturating_duration_since(Instant::now())
            });
            // GL takes the wait in i32 nanoseconds here: a slice at a time.
            let slice = i32::try_from(left.as_nanos()).unwrap_or(100_000_000);
            // SAFETY: a live fence of this context.
            match unsafe { gl.client_wait_sync(fence, flags, slice) } {
                glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => {
                    self.signalled(fence);
                    return Ok(true);
                }
                glow::TIMEOUT_EXPIRED if left.is_zero() => return Ok(false),
                glow::TIMEOUT_EXPIRED => flags = 0,
                _ => return Err(Error::Lost),
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok(false);
            }
        }
    }

    /// Whether the GPU has finished it, without waiting.
    ///
    /// # Errors
    ///
    /// [`Error::Lost`] when asking fails.
    pub fn is_done(&self) -> Result<bool> {
        let Some(fence) = self.fence.get() else {
            return Ok(true);
        };
        // SAFETY: a live fence of this context; no wait.
        match unsafe {
            self.device
                .gl()
                .client_wait_sync(fence, glow::SYNC_FLUSH_COMMANDS_BIT, 0)
        } {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => {
                self.signalled(fence);
                Ok(true)
            }
            glow::TIMEOUT_EXPIRED => Ok(false),
            _ => Err(Error::Lost),
        }
    }

    fn signalled(&self, fence: NativeFence) {
        self.fence.set(None);
        // SAFETY: its own fence, signalled, deleted once.
        unsafe { self.device.gl().delete_sync(fence) };
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        let gl = self.device.gl();
        if let Some(fence) = self.fence.take() {
            // SAFETY: its own fence, deleted once; GL lets a fence go
            // unsignalled.
            unsafe { gl.delete_sync(fence) };
        }
        // GL keeps the chunks until the commands reading them are done.
        self.stream.get_mut().destroy(gl);
    }
}

impl Device {
    /// Runs `record` now and puts a fence after it: work outside the
    /// frames. After `after` (which GL runs before anyway), with a memory
    /// barrier where one hasn't finished, so its storage writes are seen.
    /// The closure's `Err` is returned; GL has run what it recorded so far
    /// all the same (it can't take commands back).
    ///
    /// # Errors
    ///
    /// The closure's error; [`Error::Create`] when the driver gives no
    /// fence.
    pub fn submit(
        &self,
        after: &[&Submission],
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Submission> {
        if after.iter().any(|s| !s.seen_done()) {
            self.barrier_all();
        }
        let stream = RefCell::new(Stream::default());
        let recorded = {
            let mut rec = Recording::outside(self, &stream);
            record(&mut rec).and_then(|()| rec.finish().map(drop))
        };
        let gl = self.gl();
        if let Err(e) = recorded {
            stream.into_inner().destroy(gl);
            return Err(e);
        }
        // SAFETY: a fresh fence after the commands just run.
        let fence = match unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) } {
            Ok(f) => f,
            Err(e) => {
                stream.into_inner().destroy(gl);
                return Err(Error::Create(e));
            }
        };
        // SAFETY: plain flush, so the fence gets to the GPU.
        unsafe { gl.flush() };
        Ok(Submission {
            device: self.clone(),
            fence: Cell::new(Some(fence)),
            stream,
        })
    }

    /// Every write before visible to every read after, where shaders
    /// write storage at all.
    pub(crate) fn barrier_all(&self) {
        if self.has(Capability::ImageLoadStore) || self.has(Capability::StorageBuffer) {
            // SAFETY: valid barrier bits.
            unsafe { self.gl().memory_barrier(glow::ALL_BARRIER_BITS) };
        }
    }

    /// Copies `out.len()` `T`s from byte `offset` of `buffer`, once
    /// `after` finished: what a submission wrote.
    ///
    /// # Errors
    ///
    /// [`Error::Lost`] when the wait fails.
    ///
    /// # Panics
    ///
    /// As [`read_buffer`](Self::read_buffer).
    pub fn read<T: Pod>(
        &self,
        after: &Submission,
        buffer: Buffer,
        offset: u64,
        out: &mut [T],
    ) -> Result<()> {
        after.wait(Duration::MAX)?;
        let len = size_of_val(out);
        // SAFETY: `out`'s own bytes, written whole; any bit pattern is a
        // `T` (`Pod`).
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), len) };
        self.read_buffer(buffer, offset, bytes);
        Ok(())
    }

    /// Copies `data` to byte `offset` of `buffer`, ordered before every
    /// command after.
    ///
    /// # Panics
    ///
    /// As [`write_buffer`](Self::write_buffer).
    pub fn write<T: Pod>(&self, buffer: Buffer, offset: u64, data: &[T]) {
        self.write_buffer(buffer, offset, as_bytes(data));
    }
}
