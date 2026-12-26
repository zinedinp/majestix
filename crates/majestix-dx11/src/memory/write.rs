//! Writing buffers' bytes from the CPU, wherever they lie.

use std::cell::{Cell, OnceCell};
use std::ptr::NonNull;

use windows::Win32::Graphics::Direct3D11::*;

use crate::device::Shared;
use crate::error::{Error, Result};
use crate::handle::{BufferData, Home};

/// Constant buffers are written in whole constants.
const CONSTANT: u64 = 16;

/// Bytes `at..at + size` of a buffer as a box.
pub(crate) fn span(at: u64, size: u64) -> D3D11_BOX {
    let clamp = |v: u64| u32::try_from(v).expect("buffers end below 4 GiB");
    D3D11_BOX {
        left: clamp(at),
        top: 0,
        front: 0,
        right: clamp(at + size),
        bottom: 1,
        back: 1,
    }
}

/// A ring that parts of constant buffers are copied from.
pub(crate) struct Upload {
    raw: OnceCell<ID3D11Buffer>,
    /// The next range; the ring's end: it starts over.
    at: Cell<u32>,
}

impl Upload {
    const SIZE: u32 = 1 << 20;
}

impl Default for Upload {
    fn default() -> Self {
        Self {
            raw: OnceCell::new(),
            at: Cell::new(Self::SIZE),
        }
    }
}

impl Shared {
    /// Copies `size` bytes from one buffer to another; constant buffers in
    /// whole constants.
    pub fn copy_raw(&self, to: (&ID3D11Buffer, u64), from: (&ID3D11Buffer, u64), size: u64) {
        let part = span(from.1, size);
        let at = u32::try_from(to.1).expect("buffers end below 4 GiB");
        let (to, from) = (to.0, from.0);
        // SAFETY: ranges of live buffers, which the callers checked.
        unsafe {
            if to == from
                && let Some(context) = &self.context1
            {
                let part = Some(&raw const part);
                context.CopySubresourceRegion1(to, 0, at, 0, 0, from, 0, part, 0);
            } else {
                let part = Some(&raw const part);
                self.context
                    .CopySubresourceRegion(to, 0, at, 0, 0, from, 0, part);
            }
        }
    }

    /// Has `write` fill bytes `at..at + size` of the constant buffer `raw`
    /// in a plain buffer, over the whole constants they are part of.
    pub fn through_window(
        &self,
        raw: &ID3D11Buffer,
        at: u64,
        size: u64,
        write: impl FnOnce(&ID3D11Buffer, u64),
    ) -> Result<()> {
        let from = at / CONSTANT * CONSTANT;
        let len = (at + size).next_multiple_of(CONSTANT) - from;
        let window = self.plain_buffer(len)?;
        self.copy_raw((&window, 0), (raw, from), len);
        write(&window, at - from);
        self.copy_raw((raw, from), (&window, 0), len);
        Ok(())
    }

    /// A buffer that only copies reach.
    pub fn plain_buffer(&self, size: u64) -> Result<ID3D11Buffer> {
        self.raw_buffer(&D3D11_BUFFER_DESC {
            ByteWidth: u32::try_from(size).map_err(|_| Error::OutOfMemory)?,
            Usage: D3D11_USAGE_DEFAULT,
            ..Default::default()
        })
    }

    /// Whether only whole constants of `b` are written at once.
    pub const fn by_constants(b: &BufferData, at: u64, size: u64) -> bool {
        b.constants && !(at.is_multiple_of(CONSTANT) && size.is_multiple_of(CONSTANT))
    }

    /// Writes `size` bytes `from` the CPU to `at` of `b`, in order with the
    /// commands so far.
    ///
    /// # Safety
    ///
    /// `from` has as many bytes, outside of `b`; they lie inside `b`.
    pub unsafe fn put(&self, b: &BufferData, at: u64, from: *const u8, size: u64) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        b.wrote();
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory)?;
        match (b.home, &b.raw, &b.host) {
            (Home::Device, Some(raw), _) => {
                let update = |raw: &ID3D11Buffer, at: u64| {
                    let part = span(at, size);
                    // SAFETY: a range of a live buffer; the caller's bytes,
                    // which the call copies.
                    unsafe {
                        self.context.UpdateSubresource(
                            raw,
                            0,
                            Some(&raw const part),
                            from.cast(),
                            0,
                            0,
                        );
                    }
                };
                if Self::by_constants(b, at, size) {
                    return self.through_window(raw, at, size, update);
                }
                if b.constants && size < b.size {
                    // SAFETY: the caller's.
                    return unsafe { self.put_constants(raw, at, from, bytes) };
                }
                if b.constants {
                    // SAFETY: all of a live buffer from the caller's bytes.
                    unsafe {
                        self.context
                            .UpdateSubresource(raw, 0, None, from.cast(), 0, 0);
                    }
                } else {
                    update(raw, at);
                }
            }
            (_, _, Some(host)) => {
                if b.home == Home::Readback {
                    // Later than the copies before it.
                    self.outdate(b, at, size)?;
                }
                let to = host.range(at, size).as_ptr();
                // SAFETY: inside the buffer's memory (checked), which the
                // caller keeps apart from what is in flight.
                unsafe { to.copy_from_nonoverlapping(from, bytes) };
                self.load(b, at, size)?;
            }
            (_, Some(_), None) => {
                let (to, _) = self.map(b, at)?;
                // SAFETY: the mapping at `at`, written in order as it is
                // write-combined.
                unsafe { to.as_ptr().copy_from_nonoverlapping(from, bytes) };
                self.unmap(b);
            }
            (_, None, None) => return Err(Error::Invalid("a buffer the CPU doesn't write")),
        }
        Ok(())
    }

    /// Writes whole constants into part of a constant buffer: over a buffer
    /// in between, as only a copy keeps the order there.
    ///
    /// # Safety
    ///
    /// `from` has `bytes` bytes; they lie inside `raw` at `at`.
    unsafe fn put_constants(
        &self,
        raw: &ID3D11Buffer,
        at: u64,
        from: *const u8,
        bytes: usize,
    ) -> Result<()> {
        let up = &self.upload;
        if up.raw.get().is_none() {
            let new = self.raw_buffer(&D3D11_BUFFER_DESC {
                ByteWidth: Upload::SIZE,
                Usage: D3D11_USAGE_DYNAMIC,
                // It has to be good for something.
                BindFlags: D3D11_BIND_VERTEX_BUFFER.0.cast_unsigned(),
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0.cast_unsigned(),
                ..Default::default()
            })?;
            let _ = up.raw.set(new);
        }
        let ring = up.raw.get().expect("just made");
        let mut done = 0;
        while done < bytes {
            let part = (bytes - done).min(Upload::SIZE as usize);
            let size = u32::try_from(part).expect("the ring's at most");
            let (how, start) = if up.at.get() + size > Upload::SIZE {
                (D3D11_MAP_WRITE_DISCARD, 0)
            } else {
                (D3D11_MAP_WRITE_NO_OVERWRITE, up.at.get())
            };
            up.at.set(start + size);
            let to = self.map_raw(ring, how)?;
            // SAFETY: a range of its own in the mapping, from the caller's.
            unsafe {
                to.as_ptr()
                    .add(start as usize)
                    .copy_from_nonoverlapping(from.add(done), part);
                self.context.Unmap(ring, 0);
            }
            self.copy_raw((raw, at + done as u64), (ring, start.into()), size.into());
            done += part;
        }
        Ok(())
    }

    /// Drops the copies into `at..at + size` of `b`; those that reach past
    /// it are fetched first.
    fn outdate(&self, b: &BufferData, at: u64, size: u64) -> Result<()> {
        let inside = |p: &mut super::readback::Part| at <= p.at && p.at + p.size <= at + size;
        let old: Vec<_> = b.parts.borrow_mut().extract_if(.., inside).collect();
        for p in old {
            self.keep_staging(p.staged);
        }
        self.fetch(b, at, size)
    }

    /// Bytes `at..at + size` of an upload buffer's CPU memory were written:
    /// brings them to what the GPU reads.
    pub fn load(&self, b: &BufferData, at: u64, size: u64) -> Result<()> {
        b.wrote();
        let (Some(_), Some(host)) = (&b.raw, &b.host) else {
            return Ok(());
        };
        // Written whole where the GPU may still read the rest.
        let (at, size) = if b.in_place { (at, size) } else { (0, b.size) };
        let from = host.range(at, size);
        let (to, _) = self.map(b, at)?;
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory)?;
        // SAFETY: the same range of the buffer's two memories.
        unsafe { to.as_ptr().copy_from_nonoverlapping(from.as_ptr(), bytes) };
        self.unmap(b);
        Ok(())
    }

    /// Maps an upload buffer's dynamic buffer from `at` on; `true`: what it
    /// held is still there.
    pub fn map(&self, b: &BufferData, at: u64) -> Result<(NonNull<u8>, bool)> {
        let raw = b.raw.as_ref().ok_or(Error::Stale)?;
        let how = if b.in_place {
            D3D11_MAP_WRITE_NO_OVERWRITE
        } else {
            D3D11_MAP_WRITE_DISCARD
        };
        let start = self.map_raw(raw, how)?;
        let at = usize::try_from(at).map_err(|_| Error::OutOfMemory)?;
        // SAFETY: inside the mapping: callers checked `at`.
        Ok((unsafe { start.add(at) }, b.in_place))
    }

    pub fn map_raw(&self, raw: &ID3D11Buffer, how: D3D11_MAP) -> Result<NonNull<u8>> {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: a live dynamic buffer.
        self.run("Map", unsafe {
            self.context.Map(raw, 0, how, 0, Some(&raw mut mapped))
        })?;
        NonNull::new(mapped.pData.cast()).ok_or(Error::OutOfMemory)
    }

    pub fn unmap(&self, b: &BufferData) {
        if let Some(raw) = &b.raw {
            // SAFETY: a live buffer; nothing happens where it isn't mapped.
            unsafe { self.context.Unmap(raw, 0) };
        }
    }
}
