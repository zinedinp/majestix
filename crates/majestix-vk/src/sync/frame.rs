//! The frame ring: frames in flight, each with its fence and command pool,
//! and the epochs the retire queue counts.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use ash::vk;

use crate::base::handle::Semaphore;
use crate::command::{Recorded, Recording};
use crate::device::{Batch, Device, Queue, Shared, Submission, Wait};
use crate::error::{Error, Result};

struct SlotState {
    fence: vk::Fence,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
    /// The fence was submitted and has not been waited for.
    pending: bool,
}

/// The frames in flight of a device: one ring per device, as the retire
/// queue counts its frames.
///
/// [`begin`](Self::begin) waits for the slot's last frame, destroys what
/// every finished frame retired, and hands out the [`Frame`] that command
/// buffers are recorded in and submitted with.
pub struct Frames {
    shared: Arc<Shared>,
    family: u32,
    /// What the backend traits' submits go to.
    pub(crate) queue: Queue,
    slots: Vec<SlotState>,
    /// How long [`begin`](Self::begin) waits for a slot's last frame, in
    /// ns: no end by default.
    timeout: u64,
}

/// Which slot of the ring a frame uses: what [`Mapped`](crate::Mapped)
/// rings are indexed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Slot {
    pub(crate) device: u32,
    pub(crate) index: u32,
    pub(crate) count: u32,
}

impl Slot {
    #[must_use]
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The ring's slot count.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }
}

impl Frames {
    /// A ring of `count` frames whose command buffers go to queues of
    /// `queue`'s family.
    ///
    /// # Errors
    ///
    /// [`Error::FramesTaken`] when the device has a ring already, else out
    /// of memory.
    ///
    /// # Panics
    ///
    /// With `count` 0, or `queue` of another device.
    pub fn new(device: &Device, queue: &Queue, count: u32) -> Result<Self> {
        assert!(count > 0, "a ring of no frames");
        assert!(
            Arc::ptr_eq(&device.shared, &queue.shared),
            "queue of another device"
        );
        let shared = device.shared.clone();
        shared.alive()?;
        shared.claim_frames(count)?;
        let mut frames = Self {
            shared,
            family: queue.family(),
            queue: queue.clone(),
            slots: Vec::new(),
            timeout: u64::MAX,
        };
        for _ in 0..count {
            let s = &*frames.shared;
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(frames.family);
            // SAFETY: a family the device has a queue of.
            let pool = s.vk(unsafe { s.raw.create_command_pool(&info, None) })?;
            // SAFETY: an empty create info.
            let fence = match unsafe { s.raw.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(f) => f,
                Err(e) => {
                    // SAFETY: unused.
                    unsafe { s.raw.destroy_command_pool(pool, None) };
                    return Err(e.into());
                }
            };
            frames.slots.push(SlotState {
                fence,
                pool,
                buffers: Vec::new(),
                used: 0,
                pending: false,
            });
        }
        Ok(frames)
    }

    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "made from a u32")]
    pub fn count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Every slot of the ring, in order: what a ring's per-slot sets are
    /// made for before its first frame.
    pub fn slots(&self) -> impl ExactSizeIterator<Item = Slot> + use<> {
        let (device, count) = (self.shared.id, self.count());
        (0..count).map(move |index| Slot {
            device,
            index,
            count,
        })
    }

    #[must_use]
    pub fn device_id(&self) -> u32 {
        self.shared.id
    }

    /// How long [`begin`](Self::begin) waits for a slot's last frame before
    /// it gives up with [`Error::Timeout`]; `None` (the default) waits
    /// without end. A GPU hung on one frame then shows as an error the host
    /// can act on (mark the device lost, rebuild) instead of a frozen
    /// window.
    pub fn set_timeout(&mut self, timeout: Option<Duration>) {
        self.timeout = timeout.map_or(u64::MAX, |t| {
            u64::try_from(t.as_nanos()).unwrap_or(u64::MAX)
        });
    }

    /// The next frame: waits until its slot's last frame has finished,
    /// then destroys what every finished frame retired.
    ///
    /// # Errors
    ///
    /// [`Error::DeviceLost`] when the device is lost, [`Error::Timeout`]
    /// past the [timeout](Self::set_timeout) (the frame may still finish:
    /// `begin` again waits on).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the index is below the slot count"
    )]
    pub fn begin(&mut self) -> Result<Frame<'_>> {
        let shared = self.shared.clone();
        shared.alive()?;
        let epoch = shared.epoch.load(SeqCst);
        let n = self.slots.len() as u64;
        let index = (epoch % n) as usize;
        let timeout = self.timeout;
        let slot = &mut self.slots[index];
        if slot.pending {
            // SAFETY: our fence, submitted.
            match unsafe { shared.raw.wait_for_fences(&[slot.fence], true, timeout) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => return Err(Error::Timeout),
                Err(e) => return Err(shared.note(e)),
            }
            slot.pending = false;
        }
        // Submissions outside the ring that finished release their pins.
        shared.poll_submissions();
        // The slot held frame `epoch - n`, and every older frame was
        // waited for when the frame after it in its slot began.
        shared.collect(epoch.saturating_sub(n));
        // SAFETY: every buffer of the pool belongs to the finished frame.
        unsafe {
            shared
                .raw
                .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| shared.note(e))?;
        };
        slot.used = 0;
        let count = self.count();
        Ok(Frame {
            slot: Slot {
                device: shared.id,
                index: index as u32,
                count,
            },
            shared,
            frames: RefCell::new(self),
            epoch,
            index,
            recording: Cell::new(false),
            after: RefCell::new(Vec::new()),
        })
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let s = &*self.shared;
        for slot in &self.slots {
            // SAFETY: our fences and pools; each pool is done once its
            // fence has signalled.
            unsafe {
                if slot.pending {
                    let _ = s.raw.wait_for_fences(&[slot.fence], true, u64::MAX);
                }
                s.raw.destroy_command_pool(slot.pool, None);
                s.raw.destroy_fence(slot.fence, None);
            }
        }
        s.release_frames();
        // Every frame has finished, and none is being recorded; what
        // submissions in flight pin stays.
        s.poll_submissions();
        s.collect(u64::MAX);
    }
}

/// One frame being recorded. Command buffers are recorded from it one at a
/// time ([`record`](Self::record)), on its thread, and handed back to
/// [`submit`](Self::submit). Dropping it without submitting skips the
/// frame.
pub struct Frame<'a> {
    shared: Arc<Shared>,
    frames: RefCell<&'a mut Frames>,
    epoch: u64,
    index: usize,
    slot: Slot,
    recording: Cell<bool>,
    /// Timeline points [`submit`](Self::submit) waits for, from
    /// [`after`](Self::after).
    after: RefCell<Vec<((vk::Semaphore, u64), vk::PipelineStageFlags)>>,
}

impl Frame<'_> {
    /// The frame's number, counting from 1.
    #[must_use]
    pub fn number(&self) -> u64 {
        self.epoch
    }

    /// The slot of the ring it uses.
    #[must_use]
    pub fn slot(&self) -> Slot {
        self.slot
    }

    /// The queue its ring submits to.
    pub(crate) fn queue(&self) -> Queue {
        self.frames.borrow().queue.clone()
    }

    /// Makes the frame's [`submit`](Self::submit) wait for `earlier`
    /// before its commands reach `stage`, with its writes visible: a
    /// frame that draws what a compute job made. With timeline semaphores
    /// the GPU waits (any queue); without, this waits on the CPU, up to
    /// the ring's [timeout](Frames::set_timeout).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a submission of another device; what the
    /// CPU's wait returns ([`Error::Timeout`], [`Error::DeviceLost`]).
    pub fn after(&self, earlier: &Submission, stage: vk::PipelineStageFlags) -> Result<()> {
        if earlier.device_id() != self.shared.id {
            return Err(Error::Invalid("a submission of another device"));
        }
        let (queue, timeout) = {
            let frames = self.frames.borrow();
            (frames.queue.index, frames.timeout)
        };
        match earlier.wait_from(queue) {
            Wait::None => Ok(()),
            Wait::Timeline(point) => {
                self.after.borrow_mut().push((point, stage));
                Ok(())
            }
            // The frame's command buffers are the host's: no barrier goes
            // in front of them.
            Wait::Barrier | Wait::Cpu => earlier.wait(Duration::from_nanos(timeout)),
        }
    }

    /// A primary command buffer to record. One at a time: finish or drop
    /// it before the next.
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// While another recording of the frame is open.
    pub fn record(&self) -> Result<Recording<'_>> {
        self.shared.alive()?;
        assert!(
            !self.recording.replace(true),
            "one recording at a time per frame"
        );
        let s = &*self.shared;
        let cmd = (|| -> Result<vk::CommandBuffer> {
            let mut frames = self.frames.borrow_mut();
            let slot = &mut frames.slots[self.index];
            if slot.used == slot.buffers.len() {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(slot.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the slot's pool, which only this frame uses.
                let new = s.vk(unsafe { s.raw.allocate_command_buffers(&info) })?;
                slot.buffers.extend(new);
            }
            let cmd = slot.buffers[slot.used];
            slot.used += 1;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: reset with its pool when the frame began.
            s.vk(unsafe { s.raw.begin_command_buffer(cmd, &begin) })?;
            Ok(cmd)
        })();
        match cmd {
            Ok(cmd) => Ok(Recording::new(
                s,
                cmd,
                self.epoch,
                Some((&self.recording, self.slot)),
            )),
            Err(e) => {
                self.recording.set(false);
                Err(e)
            }
        }
    }

    /// Submits the frame's command buffers to `queue`, after `waits` (each
    /// with the stages that wait), signalling `signals` and the slot's
    /// fence.
    ///
    /// # Errors
    ///
    /// Out of memory, or the device is lost. The frame is skipped then.
    /// [`Error::Stale`] when a semaphore was retired.
    ///
    /// # Panics
    ///
    /// When a command buffer is of another frame, or `queue` of another
    /// device or queue family.
    pub fn submit(
        mut self,
        queue: &Queue,
        commands: impl IntoIterator<Item = Recorded>,
        waits: &[(Semaphore, vk::PipelineStageFlags)],
        signals: &[Semaphore],
    ) -> Result<()> {
        let s = &*self.shared;
        s.alive()?;
        assert!(
            Arc::ptr_eq(&queue.shared, &self.shared),
            "queue of another device"
        );
        let frames = self.frames.get_mut();
        assert_eq!(
            queue.family(),
            frames.family,
            "queue of another family than the frames'"
        );
        let cmds: Vec<vk::CommandBuffer> = commands
            .into_iter()
            .map(|r| {
                assert!(
                    r.device == s.id && r.epoch == self.epoch,
                    "command buffer of another frame"
                );
                r.raw
            })
            .collect();
        for (semaphore, _) in waits {
            s.try_check(semaphore)?;
        }
        for semaphore in signals {
            s.try_check(semaphore)?;
        }
        let after = std::mem::take(&mut *self.after.borrow_mut());
        let batch = Batch::new(&after, waits, None, signals);
        let mut values = batch.values();
        let mut submit = batch.info().command_buffers(&cmds);
        if batch.timelines {
            submit = submit.push_next(&mut values);
        }
        let slot = &mut frames.slots[self.index];
        // SAFETY: the slot's fence, waited for when the frame began.
        s.vk(unsafe { s.raw.reset_fences(&[slot.fence]) })?;
        let submitted = queue.with_raw(|q| {
            // SAFETY: buffers of this frame, recorded and ended; live
            // semaphores (the timeline ones live with the device), their
            // values chained; the queue is locked.
            unsafe { s.raw.queue_submit(q, &[submit], slot.fence) }
        });
        slot.pending = submitted.is_ok();
        submitted.map_err(|e| s.note(e))
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        // What is retired from now on goes under the next frame.
        self.shared.epoch.store(self.epoch + 1, SeqCst);
    }
}
