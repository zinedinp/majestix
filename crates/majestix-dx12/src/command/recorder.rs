//! Command lists with their memory, reused once the GPU is done with them,
//! and the upload memory a recording writes small data through.

use majestix_core::desc::{BufferDesc, BufferUsage, Memory, Priority};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface as _;

use crate::device::Shared;
use crate::error::Result;
use crate::handle::Buffer;

/// The smallest chunk of upload memory.
pub(crate) const CHUNK: u64 = 64 << 10;
/// A list keeps chunks up to this size for its next recording.
const KEEP: u64 = 4 << 20;

pub(crate) struct Recorder {
    allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
    /// For `BeginRenderPass`.
    pub list4: Option<ID3D12GraphicsCommandList4>,
    /// For enhanced barriers.
    pub list7: Option<ID3D12GraphicsCommandList7>,
    chunks: Vec<Buffer>,
    /// The chunk written next, and the bytes taken of it.
    chunk: usize,
    used: u64,
}

impl Recorder {
    /// An open list.
    pub fn new(s: &Shared) -> Result<Self> {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: plain calls on a live device.
        let allocator: ID3D12CommandAllocator = s.run("CreateCommandAllocator", unsafe {
            s.raw.CreateCommandAllocator(ty)
        })?;
        // SAFETY: the allocator just made, used by this list alone.
        let list: ID3D12GraphicsCommandList = s.run("CreateCommandList", unsafe {
            s.raw.CreateCommandList(0, ty, &allocator, None)
        })?;
        Ok(Self {
            list4: s.paths.passes.then(|| list.cast().ok()).flatten(),
            list7: s.paths.enhanced.then(|| list.cast().ok()).flatten(),
            allocator,
            list,
            chunks: Vec::new(),
            chunk: 0,
            used: 0,
        })
    }

    /// Opens it again: the GPU is done with what it held.
    pub fn reset(&mut self, s: &Shared) -> Result<()> {
        // SAFETY: the list is closed and has finished (its fence value).
        s.run("a command list's reset", unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        })?;
        self.chunks.retain(|c| {
            let keep = c.size <= KEEP;
            if !keep {
                s.retire(c.id);
            }
            keep
        });
        (self.chunk, self.used) = (0, 0);
        Ok(())
    }

    /// `len` bytes of upload memory for this recording, at a multiple of
    /// `align` in their buffer.
    pub fn scratch(&mut self, s: &Shared, len: u64, align: u64) -> Result<(Buffer, u64)> {
        while let Some(&chunk) = self.chunks.get(self.chunk) {
            let at = self.used.next_multiple_of(align.max(1));
            if at + len <= chunk.size {
                self.used = at + len;
                return Ok((chunk, at));
            }
            self.chunk += 1;
            self.used = 0;
        }
        let chunk = s.make_buffer(&BufferDesc {
            size: len.next_multiple_of(CHUNK).max(CHUNK),
            usage: BufferUsage::COPY_SRC,
            memory: Memory::Upload,
            priority: Priority::Low,
        })?;
        self.chunks.push(chunk);
        self.used = len;
        Ok((chunk, 0))
    }
}
