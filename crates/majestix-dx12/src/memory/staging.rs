//! The bytes uploads are copied from: one buffer per frame slot, grown to
//! what a frame needs and given back after a while of needing little.

use majestix_core::backend::{self, Frame as _, Mapped as _};
use majestix_core::desc::BufferUsage;
use majestix_core::image::Sink;

use super::Mapped;
use crate::Direct3D12;
use crate::device::Device;
use crate::error::Result;
use crate::frame::{Frame, Frames};
use crate::handle::Buffer;

/// Frames in a row needing a quarter of a buffer or less before it goes.
const TRIM_AFTER: u32 = 240;

/// Upload space per frame slot.
pub struct Staging {
    device: Device,
    slots: Vec<Option<Mapped<u8>>>,
    /// Per slot: frames in a row that needed a quarter of it or less.
    slack: Vec<u32>,
    /// Bytes pushed in the frame being prepared.
    at: usize,
    keep: usize,
    min: usize,
}

/// What a buffer grows to: half as large again, or what is needed if more,
/// in steps of 64 KiB.
fn grown(capacity: usize, needed: usize) -> usize {
    const STEP: usize = 64 << 10;
    let more = capacity.saturating_add(capacity / 2).max(needed);
    more.checked_next_multiple_of(STEP).unwrap_or(more)
}

impl Staging {
    pub(crate) fn new(device: &Device, frames: &Frames, keep: usize, min: usize) -> Self {
        let count = backend::Frames::count(frames) as usize;
        Self {
            device: device.clone(),
            slots: (0..count).map(|_| None).collect(),
            slack: vec![0; count],
            at: 0,
            keep,
            min: min.max(4),
        }
    }

    fn capacity(&self, slot: usize) -> usize {
        self.slots[slot].as_ref().map_or(0, Mapped::len)
    }

    /// Bytes held in staging buffers now.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.slots.iter().flatten().map(|m| m.len() as u64).sum()
    }
}

impl backend::Staging<Direct3D12> for Staging {
    fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> Result<()> {
        let slot = frame.slot();
        let i = slot.index as usize;
        self.at = 0;
        let capacity = self.capacity(i);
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
        let capacity = self.capacity(i);
        if bytes > capacity {
            let len = grown(capacity, bytes).max(self.min);
            // The old one is retired as it drops.
            self.slots[i] = Some(Mapped::unzeroed(
                &self.device,
                slot,
                len,
                BufferUsage::COPY_SRC,
            )?);
        }
        Ok(())
    }

    fn remaining(&self, frame: &Frame<'_>) -> usize {
        self.capacity(frame.slot().index as usize)
            .saturating_sub(self.at)
    }

    fn push(&mut self, frame: &Frame<'_>, bytes: &[u8], align: usize) -> Option<(Buffer, u64)> {
        assert!(align.is_power_of_two(), "alignment {align}");
        self.push_with(frame, bytes.len(), align, |sink| {
            sink.put(0, bytes);
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap_or(None)
    }

    fn push_with<E>(
        &mut self,
        frame: &Frame<'_>,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Option<(Buffer, u64)>, E> {
        let Some(mapped) = self.slots[frame.slot().index as usize].as_mut() else {
            return Ok(None);
        };
        // A slot's buffer is its own, so its range starts at 0.
        let place = self
            .at
            .checked_next_multiple_of(align.max(1))
            .and_then(|at| Some((at, at.checked_add(len)?)))
            .filter(|&(_, end)| end <= mapped.len());
        let Some((at, end)) = place else {
            return Ok(None);
        };
        self.at = end;
        mapped.fill(frame, at, len, fill)?;
        Ok(Some((mapped.buffer(), at as u64)))
    }
}
