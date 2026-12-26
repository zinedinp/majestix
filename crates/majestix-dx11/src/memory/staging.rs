//! The bytes uploads are copied from: CPU memory, which a copy is done with
//! as soon as it is recorded, so every frame uses the same.

use majestix_core::backend;
use majestix_core::desc::{BufferDesc, BufferUsage, Memory};
use majestix_core::image::Sink;

use crate::Direct3D11;
use crate::device::Device;
use crate::error::Result;
use crate::frame::Frame;
use crate::handle::Buffer;

/// Frames in a row needing a quarter of the buffer or less before it goes.
const TRIM_AFTER: u32 = 240;

/// Upload space for one frame at a time.
pub struct Staging {
    device: Device,
    buffer: Option<Buffer>,
    /// Frames in a row that needed a quarter of it or less.
    slack: u32,
    /// Bytes pushed in the frame being prepared.
    at: usize,
    keep: usize,
    min: usize,
}

/// What the buffer grows to: half as large again, or what is needed if
/// more, in steps of 64 KiB.
fn grown(capacity: usize, needed: usize) -> usize {
    const STEP: usize = 64 << 10;
    let more = capacity.saturating_add(capacity / 2).max(needed);
    more.checked_next_multiple_of(STEP).unwrap_or(more)
}

impl Staging {
    pub(crate) fn new(device: &Device, keep: usize, min: usize) -> Self {
        Self {
            device: device.clone(),
            buffer: None,
            slack: 0,
            at: 0,
            keep,
            min: min.max(4),
        }
    }

    fn capacity(&self) -> usize {
        self.buffer
            .map_or(0, |b| usize::try_from(b.size).unwrap_or(0))
    }

    /// Bytes held in the staging buffer now.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.buffer.map_or(0, |b| b.size)
    }

    fn drop_buffer(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.device.shared.retire(buffer.id);
        }
    }
}

impl backend::Staging<Direct3D11> for Staging {
    fn prepare(&mut self, frame: &Frame<'_>, bytes: usize) -> Result<()> {
        assert!(frame.is_of(&self.device), "staging of another device");
        self.at = 0;
        let capacity = self.capacity();
        if capacity > self.keep && bytes <= capacity / 4 {
            self.slack += 1;
            if self.slack >= TRIM_AFTER {
                self.drop_buffer();
                self.slack = 0;
            }
        } else {
            self.slack = 0;
        }
        // Read again: a trim just now left none.
        let capacity = self.capacity();
        if bytes > capacity {
            let len = grown(capacity, bytes).max(self.min) as u64;
            self.drop_buffer();
            self.buffer = Some(self.device.shared.make_buffer(&BufferDesc {
                memory: Memory::Upload,
                ..BufferDesc::new(len, BufferUsage::COPY_SRC)
            })?);
        }
        Ok(())
    }

    fn remaining(&self, _: &Frame<'_>) -> usize {
        self.capacity().saturating_sub(self.at)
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
        _: &Frame<'_>,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut Sink<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Option<(Buffer, u64)>, E> {
        let place = self
            .at
            .checked_next_multiple_of(align.max(1))
            .and_then(|at| Some((at, at.checked_add(len)?)))
            .filter(|&(_, end)| end <= self.capacity());
        let (Some(buffer), Some((at, end))) = (self.buffer, place) else {
            return Ok(None);
        };
        self.device.shared.check(buffer.id, "staging buffer");
        self.at = end;
        let host = buffer.data().host.as_ref().expect("CPU memory");
        let to = host.range(at as u64, len as u64);
        // SAFETY: `len` bytes (checked) that only this frame's pushes hand
        // out, each once; copies out of them ended as they were recorded.
        fill(&mut unsafe { Sink::from_raw(to, len) })?;
        Ok(Some((buffer, at as u64)))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        self.drop_buffer();
    }
}
