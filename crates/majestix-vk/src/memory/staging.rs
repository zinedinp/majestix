//! The bytes uploads are copied from: one buffer per frame slot, grown to
//! what a frame needs and given back after a while of needing little.

use ash::vk;
use majestix_core::image::Sink;

use crate::base::handle::Buffer;
use crate::device::Device;
use crate::error::Result;
use crate::memory::{Mapped, MemoryUse};
use crate::sync::frame::{Frame, Frames};

/// Frames in a row needing a quarter of a buffer or less before it goes.
const TRIM_AFTER: u32 = 240;

/// One staging buffer per frame slot, in [`MemoryUse::Staging`] memory
/// (host first, so the BAR stays for the per-frame rings).
///
/// Each frame [`prepare`](Self::prepare)s room for what it uploads, then
/// [`push`](Self::push)es the bytes and records copies from where they
/// landed. A slot's buffer is only reached in frames of that slot, which
/// [`Frames::begin`] waited for, so a push never meets a copy still
/// running. A buffer that grows or goes is retired, not destroyed.
pub struct Staging {
    device: Device,
    slots: Vec<Option<Mapped<u8>>>,
    /// Per slot: frames in a row that needed a quarter of it or less.
    slack: Vec<u32>,
    /// Bytes pushed in the frame being prepared.
    at: usize,
    /// A buffer this large stays however little of it is used.
    keep: usize,
    /// The smallest buffer made.
    min: usize,
    /// What its buffers are made for, and where.
    usage: vk::BufferUsageFlags,
    memory: MemoryUse,
}

const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// What a buffer grows to: half as large again, or what is needed if
/// more; past 64 KiB in steps of it (a power of two would waste up to
/// half of a large one), below in powers of two.
fn grown(capacity: usize, needed: usize) -> usize {
    const STEP: usize = 64 << 10;
    let more = capacity.saturating_add(capacity / 2).max(needed);
    if more <= STEP {
        more.next_power_of_two()
    } else {
        more.checked_next_multiple_of(STEP).unwrap_or(more)
    }
}

impl Staging {
    /// No buffers yet; each is at least `min` bytes, and one up to `keep`
    /// bytes is never trimmed.
    ///
    /// # Panics
    ///
    /// With frames of another device.
    #[must_use]
    pub fn new(device: &Device, frames: &Frames, keep: usize, min: usize) -> Self {
        Self::with_usage(
            device,
            frames,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Staging,
            keep,
            min,
        )
    }

    /// [`new`](Self::new) for buffers of `usage` in `memory`: with
    /// `VERTEX_BUFFER | INDEX_BUFFER` and [`MemoryUse::Upload`], a frame's
    /// meshes are pushed and drawn from where they landed (a GUI's vertex
    /// and index ring that grows with the frame).
    ///
    /// # Panics
    ///
    /// With frames of another device.
    #[must_use]
    pub fn with_usage(
        device: &Device,
        frames: &Frames,
        usage: vk::BufferUsageFlags,
        memory: MemoryUse,
        keep: usize,
        min: usize,
    ) -> Self {
        assert_eq!(
            frames.device_id(),
            device.shared.id,
            "frames of another device"
        );
        let count = frames.count() as usize;
        Self {
            device: device.clone(),
            slots: (0..count).map(|_| None).collect(),
            slack: vec![0; count],
            at: 0,
            keep,
            min: min.max(4),
            usage,
            memory,
        }
    }

    /// Room for `bytes` in `frame`'s buffer (its pushes start over): grows
    /// it when short, gives it back after 240 frames of needing
    /// little. Before a frame acquires its image, so running out of memory
    /// skips the frame instead of breaking it halfway.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> Result<()> {
        let slot = frame.slot();
        let i = slot.index() as usize;
        self.at = 0;
        let capacity = self.slots[i].as_ref().map_or(0, Mapped::len);
        if capacity > self.keep && bytes <= capacity / 4 {
            self.slack[i] += 1;
            if self.slack[i] >= TRIM_AFTER {
                self.slots[i] = None;
                self.slack[i] = 0;
            }
        } else {
            self.slack[i] = 0;
        }
        // Read again: a trim just now left none.
        let capacity = self.slots[i].as_ref().map_or(0, Mapped::len);
        if bytes > 0 && bytes > capacity {
            let len = grown(capacity, bytes).max(self.min);
            // The old one, if any, is retired as it drops. Not zeroed:
            // pushes write what copies and draws read.
            self.slots[i] = Some(Mapped::for_slot_unzeroed(
                &self.device,
                slot,
                len,
                self.usage,
                self.memory,
            )?);
        }
        Ok(())
    }

    /// What is left of `frame`'s buffer after its pushes so far.
    #[must_use]
    pub fn remaining(&self, frame: &Frame<'_>) -> usize {
        let i = frame.slot().index() as usize;
        self.slots[i]
            .as_ref()
            .map_or(0, |m| m.len().saturating_sub(self.at))
    }

    /// Writes `bytes` into `frame`'s buffer at the next offset aligned to
    /// `align` (a power of two): the buffer and offset to copy from.
    /// `None` when [`prepare`](Self::prepare) left too little room.
    ///
    /// # Panics
    ///
    /// When `align` is not a power of two.
    pub fn push(&mut self, frame: &Frame<'_>, bytes: &[u8], align: usize) -> Option<(Buffer, u64)> {
        assert!(align.is_power_of_two(), "alignment {align}");
        let slot = frame.slot();
        let mapped = self.slots[slot.index() as usize].as_mut()?;
        let at = align_up(self.at, align);
        let end = at.checked_add(bytes.len())?;
        if end > mapped.len() {
            return None;
        }
        mapped.write_slice(frame, at, bytes);
        self.at = end;
        Some((mapped.buffer(), mapped.offset(slot) + at as u64))
    }

    /// `len` bytes that `fill` writes straight into `frame`'s buffer, at
    /// the next offset in the buffer that is a multiple of `align` (any,
    /// not only a power of two): the buffer and offset to copy from.
    /// `Ok(None)` when [`prepare`](Self::prepare) left too little room;
    /// on `fill`'s error the bytes stay taken until the slot comes round.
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
        let slot = frame.slot();
        let Some(mapped) = self.slots[slot.index() as usize].as_mut() else {
            return Ok(None);
        };
        // Aligned in the buffer, where the copy reads: the slot's range
        // starts at a multiple of a power of two, not of 48.
        let base = mapped.offset(slot);
        let Some(at) = (base + self.at as u64)
            .checked_next_multiple_of(align.max(1) as u64)
            .and_then(|abs| usize::try_from(abs - base).ok())
        else {
            return Ok(None);
        };
        let Some(end) = at.checked_add(len).filter(|&end| end <= mapped.len()) else {
            return Ok(None);
        };
        self.at = end;
        mapped.write_with(frame, at, len, fill)?;
        Ok(Some((mapped.buffer(), base + at as u64)))
    }

    /// Bytes held in staging buffers now, for an F3 line.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.slots.iter().flatten().map(Mapped::bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::grown;

    #[test]
    fn growth_is_half_again_in_64_kib_steps_or_powers_of_two() {
        const K: usize = 1 << 10;
        assert_eq!(grown(0, 1), 1);
        assert_eq!(grown(0, 3 * K), 4 * K);
        assert_eq!(grown(32 * K, 40 * K), 64 * K);
        assert_eq!(grown(0, 100 * K), 128 * K);
        assert_eq!(grown(1024 * K, 1025 * K), 1536 * K);
        assert_eq!(grown(1024 * K, 4000 * K), 4032 * K);
        assert_eq!(grown(usize::MAX - 1, usize::MAX), usize::MAX);
    }
}
