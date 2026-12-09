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
//! - **Submissions wait for submissions on the GPU.**
//!   [`Device::submit_after`] (and [`Frame::after`](crate::Frame::after))
//!   make the GPU wait for earlier submissions, on any queue, without the
//!   CPU waiting: each kit has a timeline semaphore its submissions signal
//!   with rising values (`timelineSemaphore`, core 1.2, when the plan
//!   grants [`Capability::TimelineSemaphore`]). Without it a submission on
//!   the same queue waits behind a barrier, one on another queue on the
//!   CPU first. Binary semaphores (swapchain images, interop) are waited
//!   for and signalled as frames do.
//!
//! [`Capability::TimelineSemaphore`]: numerobis::vulkan::Capability::TimelineSemaphore

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Duration;

use ash::vk;

use numerobis::vulkan::Capability;

use super::{Device, IMMEDIATE, Queue, Shared, lock};
use crate::base::Small;
use crate::base::handle::Semaphore;
use crate::command::Recording;
use crate::error::{Error, Result};

/// A command pool with one primary buffer, a fence, and a timeline
/// semaphore where the device has them: what a submission records into
/// and is waited for with, reused once it has finished.
#[derive(Debug, Clone, Copy)]
struct Kit {
    family: u32,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Signalled with [`value`](Self::value) by each submission; null
    /// without timeline semaphores.
    timeline: vk::Semaphore,
    /// The value the kit's last submission signals: rising, as a kit is
    /// reused only once its last submission finished.
    value: u64,
}

impl Kit {
    /// Destroys its objects.
    ///
    /// # Safety
    ///
    /// Nothing runs on or waits for them.
    unsafe fn destroy(self, raw: &ash::Device) {
        // SAFETY: the caller's promise.
        unsafe {
            raw.destroy_command_pool(self.pool, None);
            raw.destroy_fence(self.fence, None);
            if self.timeline != vk::Semaphore::null() {
                raw.destroy_semaphore(self.timeline, None);
            }
        }
    }
}

/// One submission in flight, shared by its [`Submission`] and the
/// device's list until both are done with it.
struct Ticket {
    kit: Kit,
    /// The queue it went to (an index into the device's queues).
    queue: usize,
    /// The epoch pinned while it may run.
    epoch: u64,
    /// Later command buffers on its queue are ordered behind it by a
    /// barrier: not so for sparse binding, which only semaphores order.
    ordered: bool,
    /// Seen finished (or the device lost): unpinned, its kit free to go
    /// back once nothing waits on its fence.
    done: AtomicBool,
}

/// A kit taken and an epoch pinned for a submission not (yet) made:
/// dropped, by an error or a panic while recording, it gives both back.
struct Unsubmitted<'a> {
    shared: &'a Shared,
    kit: Kit,
    epoch: u64,
}

impl Drop for Unsubmitted<'_> {
    fn drop(&mut self) {
        self.shared.unpin(self.epoch);
        self.shared.return_kit(self.kit);
    }
}

/// The device's submissions: in flight (or done and not yet given back),
/// and the kits ready for the next.
#[derive(Default)]
pub(crate) struct Submissions {
    in_flight: Vec<Arc<Ticket>>,
    free: Vec<Kit>,
    /// Kits that failed to reset: destroyed with the device, as a
    /// submission still pending may wait for their semaphore.
    dead: Vec<Kit>,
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
            .chain(self.free.drain(..))
            .chain(self.dead.drain(..));
        for kit in kits {
            // SAFETY: the caller's promise: nothing runs, nothing waits.
            unsafe { kit.destroy(raw) };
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

    /// The timeline semaphore it signals when it finishes, and the value:
    /// for a host that submits on its own (through
    /// [`Device::raw`](crate::Device::raw)) and waits for it there. The
    /// semaphore lives as long as the device; a later submission signals a
    /// higher value, which a wait for this one's accepts too. `None`
    /// without timeline semaphores.
    #[must_use]
    pub fn timeline(&self) -> Option<(vk::Semaphore, u64)> {
        let kit = self.ticket().kit;
        (kit.timeline != vk::Semaphore::null()).then_some((kit.timeline, kit.value))
    }

    /// How a submission on queue `queue` (an index into the device's
    /// queues) waits for this one before `stage`.
    pub(crate) fn wait_from(&self, queue: usize) -> Wait {
        let ticket = self.ticket();
        if ticket.done.load(SeqCst) {
            Wait::None
        } else if let Some(point) = self.timeline() {
            Wait::Timeline(point)
        } else if ticket.queue == queue && ticket.ordered {
            Wait::Barrier
        } else {
            Wait::Cpu
        }
    }
}

/// How a submission waits for an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Finished already.
    None,
    /// On the GPU, for the timeline semaphore to reach the value.
    Timeline((vk::Semaphore, u64)),
    /// Behind a barrier on all earlier commands of the same queue.
    Barrier,
    /// On the CPU, before submitting.
    Cpu,
}

/// What a submission waits for and signals besides its own fence, for
/// [`Device::submit_after`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SubmitSync<'a> {
    /// Earlier submissions (on any queue of the device) whose work
    /// finishes, and whose writes are visible, before this one's commands
    /// reach the stage.
    pub after: &'a [(&'a Submission, vk::PipelineStageFlags)],
    /// Binary semaphores waited for before the stage (a swapchain image
    /// acquired, an interop signal).
    pub waits: &'a [(Semaphore, vk::PipelineStageFlags)],
    /// Binary semaphores signalled when it finishes.
    pub signals: &'a [Semaphore],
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
        self.submit_with(queue, &SubmitSync::default(), record)
            .map(|(submission, ())| submission)
    }

    /// [`submit`](Self::submit) after earlier submissions and binary
    /// semaphores, signalling semaphores when done, as `sync` says: a
    /// chain of jobs, or a job that waits for an upload on another queue,
    /// without the CPU waiting in between.
    ///
    /// With timeline semaphores the GPU waits. Without, a submission of
    /// `after` on the same queue is waited for behind a barrier at the
    /// start of this one (the queue runs its submissions in order), one on
    /// another queue on the CPU before this is submitted.
    ///
    /// # Errors
    ///
    /// As [`submit`](Self::submit); [`Error::Invalid`] for a submission of
    /// another device, [`Error::Stale`] for a stale semaphore; what the
    /// CPU's wait for a submission on another queue returns.
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub fn submit_after(
        &self,
        queue: &Queue,
        sync: &SubmitSync<'_>,
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Submission> {
        self.submit_with(queue, sync, record)
            .map(|(submission, ())| submission)
    }

    /// Whether submissions wait for each other with timeline semaphores
    /// (the plan granted [`Capability::TimelineSemaphore`]).
    #[must_use]
    pub fn has_timeline_semaphores(&self) -> bool {
        self.shared.timelines()
    }

    /// [`submit_after`](Self::submit_after), handing back what `record`
    /// returned.
    pub(crate) fn submit_with<R>(
        &self,
        queue: &Queue,
        sync: &SubmitSync<'_>,
        record: impl FnOnce(&mut Recording<'_>) -> Result<R>,
    ) -> Result<(Submission, R)> {
        let s = &*self.shared;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        s.alive()?;
        for semaphore in sync.waits.iter().map(|(w, _)| w).chain(sync.signals) {
            s.try_check(semaphore)?;
        }
        let mut timeline_waits = Vec::new();
        let mut behind = vk::PipelineStageFlags::empty();
        for &(earlier, stage) in sync.after {
            if earlier.device_id() != s.id {
                return Err(Error::Invalid("a submission of another device"));
            }
            match earlier.wait_from(queue.index) {
                Wait::None => {}
                Wait::Timeline(point) => timeline_waits.push((point, stage)),
                Wait::Barrier => behind |= stage,
                Wait::Cpu => earlier.wait(s.wait_bound())?,
            }
        }
        let mut kit = s.take_kit(queue.family())?;
        kit.value += 1;
        let epoch = s.pin_submission();
        // Whatever goes wrong from here, an error or a panic in `record`,
        // gives the kit back unsubmitted and the epoch unpinned.
        let guard = Unsubmitted {
            shared: s,
            kit,
            epoch,
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the kit's buffer, in the initial state (its pool was
        // reset when the kit came back, or is new); only this thread has it.
        unsafe { s.raw.begin_command_buffer(kit.cmd, &begin) }.map_err(|e| s.note(e))?;
        if !behind.is_empty() {
            // Everything submitted to the queue before (the earlier
            // submissions among it) finishes, and its writes are visible,
            // before `behind`.
            let all = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            // SAFETY: the kit's buffer, begun; a global barrier.
            unsafe {
                s.raw.cmd_pipeline_barrier(
                    kit.cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    behind,
                    vk::DependencyFlags::empty(),
                    &[all],
                    &[],
                    &[],
                );
            }
        }
        let mut recording = Recording::new(s, kit.cmd, IMMEDIATE, None);
        let out = record(&mut recording)?;
        let cmd = recording.finish()?.raw;
        let cmds = [cmd];
        let batch = Batch::new(
            &timeline_waits,
            sync.waits,
            (kit.timeline != vk::Semaphore::null()).then_some((kit.timeline, kit.value)),
            sync.signals,
        );
        let mut values = batch.values();
        let mut info = batch.info().command_buffers(&cmds);
        if batch.timelines {
            info = info.push_next(&mut values);
        }
        // The ticket is listed before the submit so that a concurrent
        // `wait_idle` + poll can't miss it; a failed submit takes it out.
        let ticket = Arc::new(Ticket {
            kit,
            queue: queue.index,
            epoch,
            ordered: true,
            done: AtomicBool::new(false),
        });
        lock(&s.submissions).in_flight.push(ticket.clone());
        let submitted = queue.with_raw(|q| {
            // SAFETY: a recorded buffer of this device, its fence unsignalled
            // and not in use; live semaphores (checked), the timeline
            // values in a chain that lives across the call; the queue is
            // locked.
            unsafe { s.raw.queue_submit(q, &[info], kit.fence) }
        });
        if let Err(e) = submitted {
            let e = s.note(e);
            lock(&s.submissions)
                .in_flight
                .retain(|t| !Arc::ptr_eq(t, &ticket));
            // A failed submit leaves the buffer and fence as they were
            // (Vulkan's rule for out of memory); on a lost device nothing
            // is reused anyway, and the device's drop destroys the kit.
            // The guard gives it back.
            return Err(e);
        }
        // Submitted: the ticket owns the kit and the pin now.
        std::mem::forget(guard);
        Ok((
            Submission {
                shared: self.shared.clone(),
                ticket: Some(ticket),
            },
            out,
        ))
    }

    /// Binds and unbinds memory of sparse images on `queue`
    /// (`vkQueueBindSparse`) after `after`: a [`Submission`] like any,
    /// which later work waits for (on the GPU with timeline semaphores,
    /// else on the CPU: a barrier doesn't order sparse binding).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a queue without sparse binding or a
    /// submission of another device; the device lost; out of memory.
    ///
    /// # Panics
    ///
    /// When `queue` is another device's.
    pub(crate) fn bind_sparse(
        &self,
        queue: &Queue,
        after: &[&Submission],
        images: &[vk::SparseImageMemoryBindInfo<'_>],
        opaque: &[vk::SparseImageOpaqueMemoryBindInfo<'_>],
    ) -> Result<Submission> {
        let s = &*self.shared;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        s.alive()?;
        // SAFETY: the device's physical device.
        let families = unsafe {
            s.instance
                .get_physical_device_queue_family_properties(s.physical)
        };
        let sparse = families
            .get(queue.family() as usize)
            .is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
        if !sparse {
            return Err(Error::Invalid("a queue without sparse binding"));
        }
        let mut timeline_waits = Vec::new();
        for &earlier in after {
            if earlier.device_id() != s.id {
                return Err(Error::Invalid("a submission of another device"));
            }
            match earlier.wait_from(queue.index) {
                Wait::None => {}
                Wait::Timeline(point) => {
                    timeline_waits.push((point, vk::PipelineStageFlags::ALL_COMMANDS));
                }
                // Binding isn't ordered behind command buffers.
                Wait::Barrier | Wait::Cpu => earlier.wait(s.wait_bound())?,
            }
        }
        let mut kit = s.take_kit(queue.family())?;
        kit.value += 1;
        let epoch = s.pin_submission();
        let guard = Unsubmitted {
            shared: s,
            kit,
            epoch,
        };
        let batch = Batch::new(
            &timeline_waits,
            &[],
            (kit.timeline != vk::Semaphore::null()).then_some((kit.timeline, kit.value)),
            &[],
        );
        let mut values = batch.values();
        let (waits, signals) = batch.semaphores();
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(waits)
            .signal_semaphores(signals)
            .image_binds(images)
            .image_opaque_binds(opaque);
        if batch.timelines {
            info = info.push_next(&mut values);
        }
        let ticket = Arc::new(Ticket {
            kit,
            queue: queue.index,
            epoch,
            ordered: false,
            done: AtomicBool::new(false),
        });
        lock(&s.submissions).in_flight.push(ticket.clone());
        let submitted = queue.with_raw(|q| {
            // SAFETY: live sparse images of this device and memory of it
            // (the callers' promise), the kit's fence unsignalled and not
            // in use, the timeline values in a chain that lives across the
            // call; the queue is locked.
            unsafe { s.raw.queue_bind_sparse(q, &[info], kit.fence) }
        });
        if let Err(e) = submitted {
            let e = s.note(e);
            lock(&s.submissions)
                .in_flight
                .retain(|t| !Arc::ptr_eq(t, &ticket));
            return Err(e);
        }
        std::mem::forget(guard);
        Ok(Submission {
            shared: self.shared.clone(),
            ticket: Some(ticket),
        })
    }

    /// How many submissions are in flight, or done and still held.
    #[must_use]
    pub fn submissions_in_flight(&self) -> usize {
        lock(&self.shared.submissions).in_flight()
    }
}

/// The semaphores of one `vkQueueSubmit` batch, with the values of the
/// timeline ones (0 for binary ones, which ignore it): on the stack for
/// the usual few, so a frame's submit doesn't allocate.
pub(crate) struct Batch {
    waits: Small<vk::Semaphore, BATCH>,
    stages: Small<vk::PipelineStageFlags, BATCH>,
    wait_values: Small<u64, BATCH>,
    signals: Small<vk::Semaphore, BATCH>,
    signal_values: Small<u64, BATCH>,
    /// A timeline semaphore is among them: the values go in the chain.
    pub timelines: bool,
}

/// Semaphores of a batch kept inline.
const BATCH: usize = 8;

impl Batch {
    /// Waits for `timelines` and `binary`, signals `own` (a timeline) and
    /// `signals`.
    pub fn new(
        timelines: &[((vk::Semaphore, u64), vk::PipelineStageFlags)],
        binary: &[(Semaphore, vk::PipelineStageFlags)],
        own: Option<(vk::Semaphore, u64)>,
        signals: &[Semaphore],
    ) -> Self {
        let waits = || {
            let timeline = timelines
                .iter()
                .map(|&((raw, value), stage)| (raw, value, stage));
            timeline.chain(
                binary
                    .iter()
                    .map(|&(semaphore, stage)| (semaphore.raw, 0, stage)),
            )
        };
        let signalled = || own.into_iter().chain(signals.iter().map(|s| (s.raw, 0)));
        Self {
            waits: Small::collect(waits().map(|(raw, _, _)| raw)),
            stages: Small::collect(waits().map(|(_, _, stage)| stage)),
            wait_values: Small::collect(waits().map(|(_, value, _)| value)),
            signals: Small::collect(signalled().map(|(raw, _)| raw)),
            signal_values: Small::collect(signalled().map(|(_, value)| value)),
            timelines: !timelines.is_empty() || own.is_some(),
        }
    }

    /// The batch, without command buffers.
    pub fn info(&self) -> vk::SubmitInfo<'_> {
        vk::SubmitInfo::default()
            .wait_semaphores(&self.waits[..])
            .wait_dst_stage_mask(&self.stages[..])
            .signal_semaphores(&self.signals[..])
    }

    /// The semaphores waited for and signalled, for a batch other than a
    /// submit (sparse binding).
    pub fn semaphores(&self) -> (&[vk::Semaphore], &[vk::Semaphore]) {
        (&self.waits[..], &self.signals[..])
    }

    /// The timeline values, to chain when [`timelines`](Self::timelines).
    pub fn values(&self) -> vk::TimelineSemaphoreSubmitInfo<'_> {
        vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&self.wait_values[..])
            .signal_semaphore_values(&self.signal_values[..])
    }
}

impl Shared {
    /// Whether the device has timeline semaphores.
    pub(crate) fn timelines(&self) -> bool {
        self.plan.has(Capability::TimelineSemaphore)
    }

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
        let (cmd, fence) = match made {
            Ok(made) => made,
            Err(e) => {
                // SAFETY: unused.
                unsafe { self.raw.destroy_command_pool(pool, None) };
                return Err(self.note(e));
            }
        };
        let mut kit = Kit {
            family,
            pool,
            cmd,
            fence,
            timeline: vk::Semaphore::null(),
            value: 0,
        };
        if self.timelines() {
            let mut ty = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
            // SAFETY: a timeline semaphore of a device that has them; the
            // chain lives across the call.
            match unsafe { self.raw.create_semaphore(&info, None) } {
                Ok(semaphore) => kit.timeline = semaphore,
                Err(e) => {
                    // SAFETY: unused.
                    unsafe { kit.destroy(&self.raw) };
                    return Err(self.note(e));
                }
            }
        }
        Ok(kit)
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
                lock(&self.submissions).dead.push(kit);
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
                    // Not reused; a submission still pending may wait for
                    // its semaphore, so it goes with the device.
                    list.dead.push(kit);
                }
            }
        }
    }

    /// Frees what may go now, after a submission was seen finished.
    fn collect_now(&self) {
        self.collect_done();
    }
}
