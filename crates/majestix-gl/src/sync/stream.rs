//! A frame slot's stream of small uniform data (push constants): chunks of
//! a uniform buffer filled front to back, taken back when the slot comes
//! round again, so a write never lands where a frame in flight reads.
//! Persistently mapped where buffer storage is granted: a write is a copy.
//! Without it each write maps its range unsynchronized (the range is free),
//! which drivers take far faster than a `glBufferSubData` per draw.

use std::ptr::NonNull;

use glow::{HasContext, NativeBuffer};

use crate::convert::int;

/// Bytes per chunk.
const CHUNK: u64 = 1 << 20;

/// One chunk and, where persistent, its coherent write mapping.
#[derive(Debug)]
struct Chunk {
    buffer: NativeBuffer,
    mapping: Option<NonNull<u8>>,
}

#[derive(Debug, Default)]
pub(crate) struct Stream {
    chunks: Vec<Chunk>,
    /// The chunk being filled.
    current: usize,
    /// The next free byte in it.
    cursor: u64,
}

impl Stream {
    /// The slot's frame has finished: everything is free again.
    pub(crate) fn reset(&mut self) {
        self.current = 0;
        self.cursor = 0;
    }

    /// Writes `bytes` at the next `align`ed offset and returns where;
    /// `persistent`: new chunks are mapped for good (buffer storage).
    ///
    /// # Panics
    ///
    /// For more than a chunk at once, or when the driver gives no buffer
    /// or mapping.
    pub(crate) fn push(
        &mut self,
        gl: &glow::Context,
        persistent: bool,
        bytes: &[u8],
        align: u64,
    ) -> (NativeBuffer, u64) {
        let len = bytes.len() as u64;
        assert!(len <= CHUNK, "{len} bytes of push constants");
        let mut at = self.cursor.next_multiple_of(align.max(1));
        if at + len > CHUNK {
            self.current += 1;
            at = 0;
        }
        if self.current == self.chunks.len() {
            self.chunks.push(new_chunk(gl, persistent));
        }
        let chunk = &self.chunks[self.current];
        if let Some(mapping) = chunk.mapping {
            // SAFETY: `at + len` lies in the chunk's mapping, a range no
            // frame in flight reads (the slot's last frame finished); the
            // mapping is coherent, so the draws after see it.
            unsafe {
                let to = mapping
                    .as_ptr()
                    .add(usize::try_from(at).unwrap_or(usize::MAX));
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
            }
        } else {
            // SAFETY: the chunk is this stream's, its range free since reset:
            // no frame in flight reads it, so the write needs no sync.
            unsafe {
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(chunk.buffer));
                let flags = glow::MAP_WRITE_BIT
                    | glow::MAP_UNSYNCHRONIZED_BIT
                    | glow::MAP_INVALIDATE_RANGE_BIT;
                let p = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, int(at), int(len), flags);
                if p.is_null() {
                    gl.buffer_sub_data_u8_slice(glow::COPY_WRITE_BUFFER, int(at), bytes);
                } else {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
                    gl.unmap_buffer(glow::COPY_WRITE_BUFFER);
                }
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            }
        }
        self.cursor = at + len;
        (chunk.buffer, at)
    }

    pub(crate) fn destroy(&mut self, gl: &glow::Context) {
        for chunk in self.chunks.drain(..) {
            // SAFETY: the stream's own buffers, unmapped and deleted once.
            unsafe {
                if chunk.mapping.is_some() {
                    gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(chunk.buffer));
                    gl.unmap_buffer(glow::COPY_WRITE_BUFFER);
                    gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
                }
                gl.delete_buffer(chunk.buffer);
            }
        }
    }
}

/// A chunk, mapped for good when `persistent`.
fn new_chunk(gl: &glow::Context, persistent: bool) -> Chunk {
    // SAFETY: a fresh buffer; a mapping lives until `destroy`.
    unsafe {
        let buffer = gl.create_buffer().expect("a stream buffer");
        gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer));
        let mapping = if persistent {
            let flags = glow::MAP_WRITE_BIT | glow::MAP_PERSISTENT_BIT | glow::MAP_COHERENT_BIT;
            gl.buffer_storage(glow::COPY_WRITE_BUFFER, int(CHUNK), None, flags);
            let p = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, 0, int(CHUNK), flags);
            Some(NonNull::new(p).expect("a persistent stream mapping"))
        } else {
            gl.buffer_data_size(glow::COPY_WRITE_BUFFER, int(CHUNK), glow::STREAM_DRAW);
            None
        };
        gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
        Chunk { buffer, mapping }
    }
}
