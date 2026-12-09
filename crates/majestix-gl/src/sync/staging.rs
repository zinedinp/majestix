//! The bytes uploads are copied from: one buffer per frame slot, grown to
//! what a frame needs and given back after a while of needing little, as
//! `majestix-vk`'s staging does.
//!
//! Pushes map their range unsynchronized: the slot's previous frame has
//! finished, so nothing reads it, and the driver neither waits nor
//! copies (as it may for a `glBufferSubData` into a buffer it sees busy).

use majestix_core::desc::{BufferDesc, BufferUsage, Memory, Priority};
use majestix_core::image::Sink;

use super::frame::{Frame, Frames};
use crate::handle::Buffer;
use crate::{Device, Result};

/// Frames in a row needing a quarter of a buffer or less before it goes.
const TRIM_AFTER: u32 = 240;

/// One staging buffer per frame slot.
pub struct Staging {
    device: Device,
    slots: Vec<Option<Buffer>>,
    /// Per slot: frames in a row that needed a quarter of it or less.
    slack: Vec<u32>,
    /// Bytes pushed in the frame being prepared.
    at: usize,
    /// A buffer this large stays however little of it is used.
    keep: usize,
    /// The smallest buffer made.
    min: usize,
}

impl Staging {
    /// No buffers yet; each is at least `min` bytes, and one up to `keep`
    /// bytes is never trimmed.
    #[must_use]
    pub fn new(device: &Device, frames: &Frames, keep: usize, min: usize) -> Self {
        let count = frames.count() as usize;
        Self {
            device: device.clone(),
            slots: vec![None; count],
            slack: vec![0; count],
            at: 0,
            keep,
            min: min.max(4),
        }
    }

    fn len(buffer: Option<&Buffer>) -> usize {
        buffer.map_or(0, |b| usize::try_from(b.size).unwrap_or(usize::MAX))
    }

    /// Room for `bytes` in `frame`'s buffer (its pushes start over).
    ///
    /// # Errors
    ///
    /// [`Error::Create`](crate::Error::Create) when the driver gives no buffer.
    pub fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> Result<()> {
        let i = frame.slot().index as usize;
        self.at = 0;
        let capacity = Self::len(self.slots[i].as_ref());
        if capacity > self.keep && bytes <= capacity / 4 {
            self.slack[i] += 1;
            if self.slack[i] >= TRIM_AFTER {
                if let Some(old) = self.slots[i].take() {
                    self.device.retire(old);
                }
                self.slack[i] = 0;
            }
        } else {
            self.slack[i] = 0;
        }
        if bytes > 0 && bytes > Self::len(self.slots[i].as_ref()) {
            let len = bytes.next_power_of_two().max(self.min);
            let buffer = self.device.create_buffer(&BufferDesc {
                size: len as u64,
                usage: BufferUsage::COPY_SRC,
                memory: Memory::Upload,
                priority: Priority::Normal,
            })?;
            if let Some(old) = self.slots[i].replace(buffer) {
                self.device.retire(old);
            }
        }
        Ok(())
    }

    /// What is left of `frame`'s buffer after its pushes so far.
    #[must_use]
    pub fn remaining(&self, frame: &Frame<'_>) -> usize {
        let i = frame.slot().index as usize;
        Self::len(self.slots[i].as_ref()).saturating_sub(self.at)
    }

    /// Writes `bytes` at the next offset aligned to `align` (a power of
    /// two): the buffer and offset to copy from. `None` when
    /// [`prepare`](Self::prepare) left too little room.
    ///
    /// # Panics
    ///
    /// When `align` is not a power of two.
    pub fn push(&mut self, frame: &Frame<'_>, bytes: &[u8], align: usize) -> Option<(Buffer, u64)> {
        assert!(align.is_power_of_two(), "alignment {align}");
        let buffer = self.slots[frame.slot().index as usize]?;
        let at = self.at.next_multiple_of(align);
        let end = at.checked_add(bytes.len())?;
        if end > Self::len(Some(&buffer)) {
            return None;
        }
        // SAFETY: the slot's buffer, which only its frames use, and the
        // slot's last frame finished (`Frames::begin` waited); this frame's
        // pushes so far lie before `at`. Upload memory maps for writes.
        unsafe { self.device.write_unsynchronized(buffer, at as u64, bytes) };
        self.at = end;
        Some((buffer, at as u64))
    }

    /// `len` bytes that `fill` writes straight into `frame`'s buffer,
    /// mapped unsynchronized, at the next multiple of `align` (any, not
    /// only a power of two): the buffer and offset to copy from.
    /// `Ok(None)` when [`prepare`](Self::prepare) left too little room; on
    /// `fill`'s error the bytes stay taken until the slot comes round.
    /// `fill` must not call GL.
    ///
    /// # Errors
    ///
    /// What `fill` returns.
    pub fn push_with<E>(
        &mut self,
        frame: &Frame<'_>,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Option<(Buffer, u64)>, E> {
        let Some(buffer) = self.slots[frame.slot().index as usize] else {
            return Ok(None);
        };
        let at = self.at.next_multiple_of(align.max(1));
        let Some(end) = at
            .checked_add(len)
            .filter(|&end| end <= Self::len(Some(&buffer)))
        else {
            return Ok(None);
        };
        self.at = end;
        // SAFETY: as in `push`.
        unsafe {
            self.device
                .write_unsynchronized_with(buffer, at as u64, len, fill)?;
        }
        Ok(Some((buffer, at as u64)))
    }

    /// Bytes held in staging buffers now.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.slots.iter().flatten().map(|b| b.size).sum()
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        for buffer in self.slots.iter_mut().filter_map(Option::take) {
            self.device.retire(buffer);
        }
    }
}
