//! Frames in flight: a fence per slot. Beginning a frame waits for the
//! slot's previous frame, which makes everything that frame used free to
//! rewrite (its mapped ring slot, its stream, the arena ranges it freed).

use std::cell::RefCell;

use glow::{HasContext, NativeFence};
pub use majestix_core::backend::Slot;

use super::stream::Stream;
use crate::command::{Recorded, Recording};
use crate::{Device, Error, Result};

/// How long one wait for a fence lasts before it is asked again.
const WAIT_NS: i32 = 100_000_000;

#[derive(Debug)]
struct SlotState {
    fence: Option<NativeFence>,
    /// The frame that last used the slot.
    number: u64,
    stream: Stream,
}

/// `count` frames in flight.
pub struct Frames {
    device: Device,
    slots: Vec<SlotState>,
    /// The number of the next frame.
    next: u64,
}

impl Frames {
    /// # Panics
    ///
    /// With `count` zero.
    #[must_use]
    pub fn new(device: &Device, count: u32) -> Self {
        assert!(count > 0, "zero frames in flight");
        Self {
            device: device.clone(),
            slots: (0..count)
                .map(|_| SlotState {
                    fence: None,
                    number: 0,
                    stream: Stream::default(),
                })
                .collect(),
            next: device.epoch(),
        }
    }

    #[must_use]
    pub fn count(&self) -> u32 {
        u32::try_from(self.slots.len()).unwrap_or(u32::MAX)
    }

    /// Every slot, for rings sized per slot.
    pub fn slots(&self) -> impl ExactSizeIterator<Item = Slot> + use<> {
        let count = self.count();
        (0..count).map(move |index| Slot { index, count })
    }

    /// The next frame, once its slot's previous frame has finished.
    ///
    /// # Errors
    ///
    /// [`Error::Lost`] when the wait fails.
    pub fn begin(&mut self) -> Result<Frame<'_>> {
        let number = self.next;
        let count = self.count();
        let index = u32::try_from(number % u64::from(count)).unwrap_or(0);
        let gl = self.device.gl();
        let state = &mut self.slots[index as usize];
        if let Some(fence) = state.fence.take() {
            wait(gl, fence)?;
            self.device.complete(state.number);
        }
        let mut stream = std::mem::take(&mut state.stream);
        stream.reset();
        state.number = number;
        self.next += 1;
        self.device.set_epoch(number);
        Ok(Frame {
            device: &self.device,
            number,
            slot: Slot { index, count },
            stream: RefCell::new(stream),
            state,
        })
    }

    /// Waits for every frame in flight.
    ///
    /// # Errors
    ///
    /// [`Error::Lost`] when a wait fails.
    pub fn wait_idle(&mut self) -> Result<()> {
        for state in &mut self.slots {
            if let Some(fence) = state.fence.take() {
                wait(self.device.gl(), fence)?;
                self.device.complete(state.number);
            }
        }
        Ok(())
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let gl = self.device.gl();
        for state in &mut self.slots {
            if let Some(fence) = state.fence.take() {
                // SAFETY: the slot's own fence, deleted once.
                unsafe { gl.delete_sync(fence) };
            }
            state.stream.destroy(gl);
        }
    }
}

fn wait(gl: &glow::Context, fence: NativeFence) -> Result<()> {
    // SAFETY: a live fence of this context, deleted once it signalled.
    unsafe {
        loop {
            match gl.client_wait_sync(fence, glow::SYNC_FLUSH_COMMANDS_BIT, WAIT_NS) {
                glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => break,
                glow::TIMEOUT_EXPIRED => {}
                _ => {
                    gl.delete_sync(fence);
                    return Err(Error::Lost);
                }
            }
        }
        gl.delete_sync(fence);
    }
    Ok(())
}

/// The frame being recorded. It holds its slot's stream until it ends.
pub struct Frame<'a> {
    device: &'a Device,
    number: u64,
    slot: Slot,
    pub(crate) stream: RefCell<Stream>,
    state: &'a mut SlotState,
}

impl Frame<'_> {
    /// Counts up from the device's first frame.
    #[must_use]
    pub fn number(&self) -> u64 {
        self.number
    }

    #[must_use]
    pub fn slot(&self) -> Slot {
        self.slot
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        self.device
    }

    /// Starts recording. GL runs each command as it is recorded; the
    /// recording only keeps the bindings in the shape Vulkan's command
    /// buffers have.
    #[must_use]
    pub fn record(&self) -> Recording<'_> {
        Recording::new(self)
    }

    /// Ends the frame: a fence after its commands, and a flush.
    ///
    /// # Errors
    ///
    /// [`Error::Create`] when the driver gives no fence.
    ///
    /// # Panics
    ///
    /// For a recording of another frame.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the recording ends it, as in majestix-vk"
    )]
    pub fn submit(self, recorded: Recorded) -> Result<()> {
        assert_eq!(recorded.frame, self.number, "a recording of another frame");
        let gl = self.device.gl();
        // SAFETY: a fresh fence after this frame's commands.
        let fence =
            unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) }.map_err(Error::Create)?;
        // SAFETY: plain flush.
        unsafe { gl.flush() };
        self.state.fence = Some(fence);
        Ok(())
    }
    /// Makes the frame see what `earlier` wrote. GL runs `earlier`'s
    /// commands first anyway; where it hasn't finished, a memory barrier
    /// makes its storage writes visible.
    pub fn after(&self, earlier: &crate::Submission) {
        if !earlier.seen_done() {
            self.device.barrier_all();
        }
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        // The stream goes back to its slot, submitted or not.
        self.state.stream = std::mem::take(self.stream.get_mut());
        // What is retired from now on goes under the next frame, which a
        // ring made later starts at too: never under this one, which may
        // finish (or have finished) before the GPU is done with it.
        self.device.set_epoch(self.number + 1);
    }
}
