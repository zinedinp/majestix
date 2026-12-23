//! GPU timestamps, and counts of what the pipeline did.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface as _;

use std::sync::Mutex;

use majestix_core::Id;
use majestix_core::desc::{BufferDesc, BufferUsage, Memory};
use numerobis::directx::modern::barrier::state;

use crate::command::{InPass, Recording};
use crate::device::{Device, lock};
use crate::error::{Error, Result};
use crate::handle::{Buffer, Kind};

/// A heap of query slots with room for the CPU to read them; dropping it
/// retires both.
struct Slots {
    device: Device,
    raw: ID3D12QueryHeap,
    id: Id,
    count: u32,
    readback: Buffer,
    /// What `readback` gets: the epoch that copies it there and how many
    /// slots.
    fetched: Mutex<Option<(u64, u32)>>,
}

impl Slots {
    fn new(
        device: &Device,
        kind: D3D12_QUERY_HEAP_TYPE,
        (count, words): (u32, usize),
    ) -> Result<Self> {
        let s = &*device.shared;
        s.alive()?;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: kind,
            Count: count,
            NodeMask: 0,
        };
        let mut raw: Option<ID3D12QueryHeap> = None;
        // SAFETY: a complete description.
        s.run("CreateQueryHeap", unsafe {
            s.raw.CreateQueryHeap(&raw const desc, &raw mut raw)
        })?;
        let raw = raw.ok_or(Error::OutOfMemory)?;
        let len = u64::from(count) * words as u64 * 8;
        let readback = s.make_buffer(&BufferDesc {
            memory: Memory::Readback,
            ..BufferDesc::new(len, BufferUsage::COPY_DST)
        })?;
        let id = s
            .registry
            .insert(Kind::Object, raw.clone().into_raw() as u64, 0, 0);
        Ok(Self {
            device: device.clone(),
            raw,
            id,
            count,
            readback,
            fetched: Mutex::new(None),
        })
    }

    /// The slots last fetched, `N` words each, once the GPU is done.
    fn fetched<const N: usize>(&self) -> Option<Vec<[u64; N]>> {
        let (epoch, count) = (*lock(&self.fetched))?;
        if !self.device.finished(epoch) {
            return None;
        }
        let mut out = vec![[0; N]; count as usize];
        let from = std::ptr::with_exposed_provenance::<u8>(self.readback.mapped);
        // SAFETY: the readback buffer's mapping has `N` words for each of the
        // heap's slots, and the GPU is done writing.
        unsafe { from.copy_to_nonoverlapping(out.as_mut_ptr().cast(), size_of_val(&*out)) };
        Some(out)
    }

    fn check(&self, index: u32) {
        assert!(index < self.count, "slot {index} of {}", self.count);
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        self.device.shared.retire(self.id);
        self.device.shared.retire(self.readback.id);
    }
}

/// Slots for the time the GPU reaches a point of a recording, in ticks of
/// [`Device::timestamp_frequency`]. Dropping it retires them.
pub struct Timestamps(Slots);

impl Timestamps {
    /// `count` slots.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn new(device: &Device, count: u32) -> Result<Self> {
        Slots::new(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, (count, 1)).map(Self)
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.0.count
    }

    /// What [`Recording::fetch_timestamps`] fetched last, once the GPU is
    /// done with that recording.
    #[must_use]
    pub fn fetched(&self) -> Option<Vec<u64>> {
        Some(self.0.fetched::<1>()?.into_iter().flatten().collect())
    }
}

/// Slots for what the pipeline did between two points of a recording.
/// Dropping it retires them.
pub struct Statistics(Slots);

impl Statistics {
    /// `count` slots.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn new(device: &Device, count: u32) -> Result<Self> {
        let kind = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS;
        Slots::new(device, kind, (count, Counts::WORDS)).map(Self)
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.0.count
    }

    /// What [`Recording::fetch_statistics`] fetched last, once the GPU is
    /// done with that recording.
    #[must_use]
    pub fn fetched(&self) -> Option<Vec<Counts>> {
        let words = self.0.fetched::<{ Counts::WORDS }>()?;
        Some(words.into_iter().map(Counts::from).collect())
    }
}

/// One slot of [`Statistics`], as [`Recording::resolve_statistics`] writes
/// it (`D3D12_QUERY_DATA_PIPELINE_STATISTICS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    pub vertices: u64,
    pub primitives: u64,
    pub vertex_shaders: u64,
    /// Primitives that reached clipping, and those it let out.
    pub clipped: u64,
    pub drawn: u64,
    pub fragment_shaders: u64,
    pub compute_shaders: u64,
}

impl Counts {
    /// `u64`s a slot takes.
    pub const WORDS: usize = 11;
}

impl From<[u64; Counts::WORDS]> for Counts {
    fn from(words: [u64; Self::WORDS]) -> Self {
        // Geometry (3, 4) and tessellation shaders (8, 9) aren't ours.
        let [
            vertices,
            primitives,
            vertex_shaders,
            _,
            _,
            clipped,
            drawn,
            fragment_shaders,
            _,
            _,
            compute_shaders,
        ] = words;
        Self {
            vertices,
            primitives,
            vertex_shaders,
            clipped,
            drawn,
            fragment_shaders,
            compute_shaders,
        }
    }
}

const STATISTICS: D3D12_QUERY_TYPE = D3D12_QUERY_TYPE_PIPELINE_STATISTICS;

impl Recording<'_> {
    /// Writes the time what was recorded so far is done into slot `index`.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn timestamp(&mut self, times: &Timestamps, index: u32) {
        times.0.check(index);
        // SAFETY: a slot of a live heap.
        unsafe {
            self.list()
                .EndQuery(&times.0.raw, D3D12_QUERY_TYPE_TIMESTAMP, index);
        }
    }

    /// Counts what is recorded from here on in slot `index`, up to
    /// [`end_statistics`](Self::end_statistics).
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn begin_statistics(&mut self, counts: &Statistics, index: u32) {
        counts.0.check(index);
        // SAFETY: a slot of a live heap.
        unsafe { self.list().BeginQuery(&counts.0.raw, STATISTICS, index) };
    }

    /// Ends the count [`begin_statistics`](Self::begin_statistics) began.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn end_statistics(&mut self, counts: &Statistics, index: u32) {
        counts.0.check(index);
        // SAFETY: a slot of a live heap.
        unsafe { self.list().EndQuery(&counts.0.raw, STATISTICS, index) };
    }

    /// Copies slots `first..first + count`, all written before, as `u64`s
    /// to `offset` (a multiple of 8) of `buffer`, which takes copies.
    ///
    /// # Panics
    ///
    /// For slots past the last, or a retired buffer.
    pub fn resolve_timestamps(
        &mut self,
        times: &Timestamps,
        slots: (u32, u32),
        buffer: Buffer,
        offset: u64,
    ) {
        self.resolve(
            (&times.0, D3D12_QUERY_TYPE_TIMESTAMP, 1),
            slots,
            buffer,
            offset,
        );
    }

    /// The same for counts, [`Counts::WORDS`] `u64`s a slot.
    ///
    /// # Panics
    ///
    /// As [`resolve_timestamps`](Self::resolve_timestamps).
    pub fn resolve_statistics(
        &mut self,
        counts: &Statistics,
        slots: (u32, u32),
        buffer: Buffer,
        offset: u64,
    ) {
        let words = Counts::WORDS as u64;
        self.resolve((&counts.0, STATISTICS, words), slots, buffer, offset);
    }

    /// Copies the first `count` slots, all written before, to where
    /// [`Timestamps::fetched`] reads them.
    ///
    /// # Panics
    ///
    /// For slots past the last.
    pub fn fetch_timestamps(&mut self, times: &Timestamps, count: u32) {
        self.resolve_timestamps(times, (0, count), times.0.readback, 0);
        *lock(&times.0.fetched) = Some((self.epoch, count));
    }

    /// The same for counts and [`Statistics::fetched`].
    ///
    /// # Panics
    ///
    /// As [`fetch_timestamps`](Self::fetch_timestamps).
    pub fn fetch_statistics(&mut self, counts: &Statistics, count: u32) {
        self.resolve_statistics(counts, (0, count), counts.0.readback, 0);
        *lock(&counts.0.fetched) = Some((self.epoch, count));
    }

    fn resolve(
        &mut self,
        (heap, kind, words): (&Slots, D3D12_QUERY_TYPE, u64),
        (first, count): (u32, u32),
        buffer: Buffer,
        offset: u64,
    ) {
        assert!(
            first + count <= heap.count && offset + u64::from(count) * words * 8 <= buffer.size,
            "queries past their slots or buffer"
        );
        self.shared().check(buffer.id, "buffer");
        self.touch(&buffer, state::COPY_DEST);
        // SAFETY: written slots of a live heap, room in a live buffer.
        unsafe {
            self.list().ResolveQueryData(
                &heap.raw,
                kind,
                first,
                count,
                buffer.raw.get(),
                buffer.offset + offset,
            );
        }
    }
}

impl InPass<'_, '_> {
    /// [`Recording::timestamp`] in a pass.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn timestamp(&mut self, times: &Timestamps, index: u32) {
        self.recording().timestamp(times, index);
    }

    /// [`Recording::begin_statistics`] in a pass, which it ends in.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn begin_statistics(&mut self, counts: &Statistics, index: u32) {
        self.recording().begin_statistics(counts, index);
    }

    /// [`Recording::end_statistics`] in a pass.
    ///
    /// # Panics
    ///
    /// For a slot past the last.
    pub fn end_statistics(&mut self, counts: &Statistics, index: u32) {
        self.recording().end_statistics(counts, index);
    }
}
