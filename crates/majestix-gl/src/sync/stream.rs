//! A frame slot's stream of small uniform data (push constants): chunks of
//! a uniform buffer filled front to back, taken back when the slot comes
//! round again, so a write never lands where a frame in flight reads.

use glow::{HasContext, NativeBuffer};

use crate::convert::int;

/// Bytes per chunk.
const CHUNK: u64 = 1 << 20;

#[derive(Debug, Default)]
pub(crate) struct Stream {
    chunks: Vec<NativeBuffer>,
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

    /// Writes `bytes` at the next `align`ed offset and returns where.
    ///
    /// # Panics
    ///
    /// For more than a chunk at once, or when the driver gives no buffer.
    pub(crate) fn push(&mut self, gl: &glow::Context, bytes: &[u8], align: u64) -> (NativeBuffer, u64) {
        let len = bytes.len() as u64;
        assert!(len <= CHUNK, "{len} bytes of push constants");
        let mut at = self.cursor.next_multiple_of(align.max(1));
        if at + len > CHUNK {
            self.current += 1;
            at = 0;
        }
        // SAFETY: the chunk is this stream's, its range free since reset.
        unsafe {
            if self.current == self.chunks.len() {
                let buffer = gl.create_buffer().expect("a stream buffer");
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer));
                gl.buffer_data_size(glow::COPY_WRITE_BUFFER, int(CHUNK), glow::STREAM_DRAW);
                self.chunks.push(buffer);
            }
            let buffer = self.chunks[self.current];
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(buffer));
            gl.buffer_sub_data_u8_slice(glow::COPY_WRITE_BUFFER, int(at), bytes);
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, None);
            self.cursor = at + len;
            (buffer, at)
        }
    }

    pub(crate) fn destroy(&mut self, gl: &glow::Context) {
        for buffer in self.chunks.drain(..) {
            // SAFETY: the stream's own buffers, deleted once.
            unsafe { gl.delete_buffer(buffer) };
        }
    }
}
