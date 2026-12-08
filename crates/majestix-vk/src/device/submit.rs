//! Submissions outside the frame ring: [`Device::submit`] records one
//! command buffer, submits it with a fence of its own and hands back a
//! [`Submission`] to wait for (with a timeout) or poll.
//!
//! - **No device-wide lock while recording or waiting.** Each submission
//!   takes a command pool and fence of its own from a free list (or makes
//!   them) and gives them back once it has finished, so any number of
//!   threads record and keep submissions in flight on one queue at once.
//!   Locks are held only to take from or give back to the list, and for
//!   `vkQueueSubmit` (the queue is externally synchronized).
//! - **Retiring stays safe.** A submission pins the epoch being recorded
//!   from the moment its recording begins until it is seen finished, so
//!   nothing retired meanwhile is destroyed under it. Without a frame ring
//!   every submission moves the epoch on, so what is retired goes as soon
//!   as the submissions that may name it have finished
//!   ([`Device::collect`]), however many stay in flight after them.
//! - **Loss is an error.** A lost device fails every submit and wait with
//!   [`Error::DeviceLost`]; a wait past its timeout with
//!   [`Error::Timeout`]. Nothing panics on either.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Duration;

use ash::vk;

use super::{Device, IMMEDIATE, Queue, Shared, lock};
use crate::command::Recording;
use crate::error::{Error, Result};

/// A command pool with one primary buffer, and a fence: what a submission
/// records into and is waited for with, reused once it has finished.
#[derive(Debug, Clone, Copy)]
struct Kit {
    family: u32,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

/// One submission in flight, shared by its [`Submission`] and the
/// device's list until both are done with it.
struct Ticket {
    kit: Kit,
    /// The epoch pinned while it may run.
    epoch: u64,
    /// Seen finished (or the device lost): unpinned, its kit free to go
    /// back once nothing waits on its fence.
    done: AtomicBool,
}

/// The device's submissions: in flight (or done and not yet given back),
/// and the kits ready for the next.
#[derive(Default)]
pub(crate) struct Submissions {
    in_flight: Vec<Arc<Ticket>>,
    free: Vec<Kit>,
}

impl Submissions {
    /// Destroys every kit, for a device that waited idle and goes.
    ///
    /// # Safety
    ///
    /// The device is idle and no [`Submission`] is left (each holds the
    /// device).
    pub unsafe fn destroy(&mut self, raw: &ash::Device) {
        let kits = self
            .in_flight
            .drain(..)
            .map(|t| t.kit)
            .chain(self.free.drain(..));
        for kit in kits {
            // SAFETY: the caller's promise: nothing runs, nothing waits.
            unsafe {
                raw.destroy_command_pool(kit.pool, None);
                raw.destroy_fence(kit.fence, None);
            }
        }
    }

    /// How many are in flight (or done and still held by a
    /// [`Submission`]).
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }
}

/// Work submitted with [`Device::submit`]: wait for it with
/// [`wait`](Self::wait), or ask with [`is_done`](Self::is_done). `Send`
/// and `Sync`, so another thread may wait.
///
/// Dropping it neither waits nor cancels: the work runs on, and what it
/// pinned is released once [`Device::collect`] (or any wait) sees it
/// finished.
pub struct Submission {
    shared: Arc<Shared>,
    /// `Some` until dropped (taken under the list's lock).
    ticket: Option<Arc<Ticket>>,
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ticket = self.ticket();
        f.debug_struct("Submission")
            .field("epoch", &ticket.epoch)
            .field("done", &ticket.done.load(SeqCst))
            .finish_non_exhaustive()
    }
}

impl Submission {
    fn ticket(&self) -> &Ticket {
        self.ticket.as_ref().expect("taken only when dropped")
    }

    /// Waits up to `timeout` for the GPU to finish it.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`] when it hasn't finished in time (it may still);
    /// [`Error::DeviceLost`] when the device is lost.
    pub fn wait(&self, timeout: Duration) -> Result<()> {
        let s = &*self.shared;
        let ticket = self.ticket();
        if ticket.done.load(SeqCst) {
            return s.alive();
        }
        let ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the ticket's fence, submitted; the `Arc` this holds keeps
        // it from being reset or reused while waited on.
        let waited = unsafe { s.raw.wait_for_fences(&[ticket.kit.fence], true, ns) };
        match waited {
            Ok(()) => {
                s.finish(ticket);
                s.collect_now();
                Ok(())
            }
            Err(vk::Result::TIMEOUT) => Err(Error::Timeout),
            Err(e) => {
                let e = s.note(e);
                if e == Error::DeviceLost {
                    // Nothing runs on a lost device any more.
                    s.finish(ticket);
                }
                Err(e)
            }
        }
    }

    /// Whether the GPU has finished it, without waiting.
    ///
    /// # Errors
    ///
    /// [`Error::DeviceLost`] when the device is lost.
    pub fn is_done(&self) -> Result<bool> {
        let s = &*self.shared;
        let ticket = self.ticket();
        if ticket.done.load(SeqCst) {
            s.alive()?;
            return Ok(true);
        }
        // SAFETY: as in `wait`.
        match unsafe { s.raw.get_fence_status(ticket.kit.fence) } {
            Ok(true) => {
                s.finish(ticket);
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(e) => {
                let e = s.note(e);
                if e == Error::DeviceLost {
                    s.finish(ticket);
                }
                Err(e)
            }
        }
    }

    /// The device it was submitted on.
    pub(crate) fn device_id(&self) -> u32 {
        self.shared.id
    }

    /// Whether it was seen finished (by a wait, a poll, or a collect).
    pub(crate) fn seen_done(&self) -> bool {
        self.ticket().done.load(SeqCst)
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        let s = &*self.shared;
        let mut list = lock(&s.submissions);
        // Dropped under the lock, so the list's count is the last word.
        drop(self.ticket.take());
        s.give_back(&mut list);
    }
}

impl Device {
    /// Records with `record` and submits to `queue` without waiting: the
    /// returned [`Submission`] is waited for or polled on its own. Any
    /// number may be in flight on one queue, from any number of threads,
    /// alongside a frame ring.
    ///
    /// The closure returns `Err` to call the submission off: nothing is
    /// submitted then, and its error is returned.
    ///
    /// # Errors
    ///
    /// The closure's error; [`Error::DeviceLost`] when the device is lost;
    /// out of memory.
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub fn submit(
        &self,
        queue: &Queue,
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Submission> {
        self.submit_with(queue, record)
            .map(|(submission, ())| submission)
    }

    /// [`submit`](Self::submit), handing back what `record` returned.
    pub(crate) fn submit_with<R>(
        &self,
        queue: &Queue,
        record: impl FnOnce(&mut Recording<'_>) -> Result<R>,
    ) -> Result<(Submission, R)> {
        let s = &*self.shared;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        s.alive()?;
        let kit = s.take_kit(queue.family())?;
        let epoch = s.pin_submission();
        // Whatever goes wrong from here gives the kit back unsubmitted.
        let fail = |e: Error| {
            s.unpin(epoch);
            s.return_kit(kit);
            Err(e)
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the kit's buffer, in the initial state (its pool was
        // reset when the kit came back, or is new); only this thread has it.
        if let Err(e) = unsafe { s.raw.begin_command_buffer(kit.cmd, &begin) } {
            return fail(s.note(e));
        }
        let mut recording = Recording::new(s, kit.cmd, IMMEDIATE, None);
        let out = match record(&mut recording) {
            Ok(out) => out,
            Err(e) => {
                drop(recording);
                return fail(e);
            }
        };
        let cmd = match recording.finish() {
            Ok(r) => r.raw,
            Err(e) => return fail(e),
        };
        let cmds = [cmd];
        let info = vk::SubmitInfo::default().command_buffers(&cmds);
        // The ticket is listed before the submit so that a concurrent
        // `wait_idle` + poll can't miss it; a failed submit takes it out.
        let ticket = Arc::new(Ticket {
            kit,
            epoch,
            done: AtomicBool::new(false),
        });
        lock(&s.submissions).in_flight.push(ticket.clone());
        let submitted = queue.with_raw(|q| {
            // SAFETY: a recorded buffer of this device, its fence unsignalled
            // and not in use; the queue is locked.
            unsafe { s.raw.queue_submit(q, &[info], kit.fence) }
        });
        if let Err(e) = submitted {
            let e = s.note(e);
            {
                let mut list = lock(&s.submissions);
                list.in_flight.retain(|t| !Arc::ptr_eq(t, &ticket));
            }
            s.unpin(epoch);
            // A failed submit leaves the buffer and fence as they were
            // (Vulkan's rule for out of memory); on a lost device nothing
            // is reused anyway, and the device's drop destroys the kit.
            s.return_kit(kit);
            return Err(e);
        }
        Ok((
            Submission {
                shared: self.shared.clone(),
                ticket: Some(ticket),
            },
            out,
        ))
    }

    /// How many submissions are in flight, or done and still held.
    #[must_use]
    pub fn submissions_in_flight(&self) -> usize {
        lock(&self.shared.submissions).in_flight()
    }
}

impl Shared {
    /// A free kit of `family`, or a new one.
    fn take_kit(&self, family: u32) -> Result<Kit> {
        {
            let mut list = lock(&self.submissions);
            if let Some(at) = list.free.iter().position(|k| k.family == family) {
                return Ok(list.free.swap_remove(at));
            }
        }
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(family);
        // SAFETY: a family the device has a queue of (the queue's).
        let pool =
            unsafe { self.raw.create_command_pool(&info, None) }.map_err(|e| self.note(e))?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the new pool, which nothing else reaches.
        let made = unsafe { self.raw.allocate_command_buffers(&alloc) }.and_then(|cmds| {
            // SAFETY: an empty create info.
            let fence = unsafe { self.raw.create_fence(&vk::FenceCreateInfo::default(), None) }?;
            Ok((cmds[0], fence))
        });
        match made {
            Ok((cmd, fence)) => Ok(Kit {
                family,
                pool,
                cmd,
                fence,
            }),
            Err(e) => {
                // SAFETY: unused.
                unsafe { self.raw.destroy_command_pool(pool, None) };
                Err(self.note(e))
            }
        }
    }

    /// Puts back a kit that was never submitted (or whose submit failed):
    /// its pool reset, so its buffer can begin again.
    fn return_kit(&self, kit: Kit) {
        if !self.lost.load(SeqCst) {
            // SAFETY: not pending (never submitted, or the submit failed);
            // only the caller has the kit.
            let reset = unsafe {
                self.raw
                    .reset_command_pool(kit.pool, vk::CommandPoolResetFlags::empty())
            };
            if let Err(e) = reset {
                self.note(e);
                // SAFETY: as above; nothing waits on the fence.
                unsafe {
                    self.raw.destroy_command_pool(kit.pool, None);
                    self.raw.destroy_fence(kit.fence, None);
                }
                return;
            }
        }
        lock(&self.submissions).free.push(kit);
    }

    /// Marks `ticket` finished: its pin goes, once.
    fn finish(&self, ticket: &Ticket) {
        let mut list = lock(&self.submissions);
        if !ticket.done.swap(true, SeqCst) {
            self.unpin(ticket.epoch);
        }
        self.give_back(&mut list);
    }

    /// Looks at every submission in flight without waiting, marks those
    /// that finished, and gives their kits back.
    pub fn poll_submissions(&self) {
        let mut list = lock(&self.submissions);
        let is_lost = self.lost.load(SeqCst);
        for ticket in &list.in_flight {
            if ticket.done.load(SeqCst) {
                continue;
            }
            // SAFETY: a submitted fence of this device; the list holds it.
            let finished = is_lost
                || match unsafe { self.raw.get_fence_status(ticket.kit.fence) } {
                    Ok(signalled) => signalled,
                    Err(e) => self.note(e) == Error::DeviceLost,
                };
            if finished && !ticket.done.swap(true, SeqCst) {
                self.unpin(ticket.epoch);
            }
        }
        self.give_back(&mut list);
    }

    /// Resets and frees the kits of finished submissions nothing holds
    /// but the list (no [`Submission`] may wait on their fences).
    fn give_back(&self, list: &mut Submissions) {
        let is_lost = self.lost.load(SeqCst);
        let mut at = 0;
        while at < list.in_flight.len() {
            let ticket = &list.in_flight[at];
            if !ticket.done.load(SeqCst) || Arc::strong_count(ticket) > 1 {
                at += 1;
                continue;
            }
            let kit = list.in_flight.swap_remove(at).kit;
            if is_lost {
                // Kept for the device's drop, which destroys them; a lost
                // device submits nothing more.
                list.free.push(kit);
                continue;
            }
            // SAFETY: its submission finished (its fence signalled) and
            // nothing else holds the ticket, so nothing waits on the fence.
            let reset = unsafe {
                self.raw
                    .reset_command_pool(kit.pool, vk::CommandPoolResetFlags::empty())
                    .and_then(|()| self.raw.reset_fences(&[kit.fence]))
            };
            match reset {
                Ok(()) => list.free.push(kit),
                Err(e) => {
                    self.note(e);
                    // SAFETY: as above; not reused.
                    unsafe {
                        self.raw.destroy_command_pool(kit.pool, None);
                        self.raw.destroy_fence(kit.fence, None);
                    }
                }
            }
        }
    }

    /// Frees what may go now, after a submission was seen finished.
    fn collect_now(&self) {
        self.collect_done();
    }
}
