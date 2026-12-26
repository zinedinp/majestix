//! Copies back to the CPU: each goes into a staging resource of its own,
//! which is fetched when somebody reads the bytes. One buffer for a whole
//! ring would make a read of one frame's bytes wait for the others.

use std::cell::RefCell;
use std::ptr::NonNull;

use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface as _;

use crate::convert;
use crate::device::Shared;
use crate::error::{Error, Result};
use crate::handle::{BufferData, Home};

/// The smallest staging buffer.
const SMALLEST: u64 = 4 << 10;
/// Staging resources kept for the next copies, of each kind.
const SPARES: usize = 32;

/// What tells two staging textures apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub volume: bool,
}

/// How a staging texture's texels become a buffer's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texels {
    /// As they are.
    Same,
    /// Depth in the low 24 bits, without the stencil above.
    Depth24,
    /// Depth in the first 4 bytes of 8, without the stencil behind.
    Depth32,
}

/// Rows of texels, tightly packed in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rows {
    /// Bytes of a row in the buffer.
    pub bytes: u32,
    pub lines: u32,
    pub slices: u32,
    pub texels: Texels,
}

impl Rows {
    pub fn size(&self) -> u64 {
        u64::from(self.bytes) * u64::from(self.lines) * u64::from(self.slices)
    }
}

pub(crate) enum Staged {
    Buffer(ID3D11Buffer),
    Texture(ID3D11Resource, Shape, Rows),
}

/// Bytes `at..at + size` of a buffer, in a staging resource still.
pub(crate) struct Part {
    pub at: u64,
    pub size: u64,
    pub staged: Staged,
}

/// Staging resources for copies to come.
#[derive(Default)]
pub(crate) struct Pool {
    buffers: RefCell<Vec<(u64, ID3D11Buffer)>>,
    textures: RefCell<Vec<(Shape, ID3D11Resource)>>,
}

impl Shared {
    /// A staging buffer of at least `size` bytes.
    pub fn staging_buffer(&self, size: u64) -> Result<ID3D11Buffer> {
        let size = size.max(SMALLEST).next_power_of_two();
        let mut spares = self.pool.buffers.borrow_mut();
        if let Some(i) = spares.iter().position(|(s, _)| *s == size) {
            return Ok(spares.swap_remove(i).1);
        }
        self.raw_buffer(&D3D11_BUFFER_DESC {
            ByteWidth: u32::try_from(size).map_err(|_| Error::OutOfMemory)?,
            Usage: D3D11_USAGE_STAGING,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0.cast_unsigned(),
            ..Default::default()
        })
    }

    pub fn staging_texture(&self, shape: Shape) -> Result<ID3D11Resource> {
        let mut spares = self.pool.textures.borrow_mut();
        if let Some(i) = spares.iter().position(|(s, _)| *s == shape) {
            return Ok(spares.swap_remove(i).1);
        }
        let read = D3D11_CPU_ACCESS_READ.0.cast_unsigned();
        self.raw_image(&shape, D3D11_USAGE_STAGING, read)
    }

    /// A texture of `shape` that only copies reach.
    pub fn raw_image(
        &self,
        shape: &Shape,
        usage: D3D11_USAGE,
        access: u32,
    ) -> Result<ID3D11Resource> {
        if shape.volume {
            let desc = D3D11_TEXTURE3D_DESC {
                Width: shape.width,
                Height: shape.height,
                Depth: shape.depth,
                MipLevels: 1,
                Format: convert::dxgi(shape.format),
                Usage: usage,
                CPUAccessFlags: access,
                ..Default::default()
            };
            let mut raw = None;
            // SAFETY: a complete description.
            self.run("CreateTexture3D", unsafe {
                self.raw
                    .CreateTexture3D(&raw const desc, None, Some(&raw mut raw))
            })?;
            return raw
                .ok_or(Error::OutOfMemory)?
                .cast()
                .map_err(Error::of("a texture"));
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: shape.width,
            Height: shape.height,
            MipLevels: 1,
            ArraySize: 1,
            Format: convert::dxgi(shape.format),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: usage,
            CPUAccessFlags: access,
            ..Default::default()
        };
        let mut raw = None;
        // SAFETY: a complete description.
        self.run("CreateTexture2D", unsafe {
            self.raw
                .CreateTexture2D(&raw const desc, None, Some(&raw mut raw))
        })?;
        raw.ok_or(Error::OutOfMemory)?
            .cast()
            .map_err(Error::of("a texture"))
    }

    pub fn keep_staging(&self, staged: Staged) {
        match staged {
            Staged::Buffer(raw) => {
                let mut desc = D3D11_BUFFER_DESC::default();
                // SAFETY: a live buffer, asked for its description.
                unsafe { raw.GetDesc(&raw mut desc) };
                let mut spares = self.pool.buffers.borrow_mut();
                if spares.len() < SPARES {
                    spares.push((desc.ByteWidth.into(), raw));
                }
            }
            Staged::Texture(raw, shape, _) => {
                let mut spares = self.pool.textures.borrow_mut();
                if spares.len() < SPARES {
                    spares.push((shape, raw));
                }
            }
        }
    }

    /// A copy into the readback buffer `b` was recorded: what it covers of
    /// earlier ones is of no use any more.
    pub fn file_part(&self, b: &BufferData, part: Part) {
        let covered = |p: &mut Part| part.at <= p.at && p.at + p.size <= part.at + part.size;
        let mut parts = b.parts.borrow_mut();
        let old: Vec<_> = parts.extract_if(.., covered).collect();
        parts.push(part);
        drop(parts);
        for p in old {
            self.keep_staging(p.staged);
        }
    }

    /// Brings what was copied into bytes `at..at + len` of `b` to its CPU
    /// memory, waiting for the GPU where it isn't done.
    pub fn fetch(&self, b: &BufferData, at: u64, len: u64) -> Result<()> {
        let over = |p: &mut Part| p.at < at + len && at < p.at + p.size;
        let parts: Vec<_> = b.parts.borrow_mut().extract_if(.., over).collect();
        let Some(host) = &b.host else {
            return Ok(());
        };
        for p in parts {
            self.unload(&p.staged, host.range(p.at, p.size), p.size)?;
            self.keep_staging(p.staged);
        }
        Ok(())
    }

    /// Copies what `staged` holds to `to`, which has room for `size` bytes.
    pub fn unload(&self, staged: &Staged, to: NonNull<u8>, size: u64) -> Result<()> {
        let raw: &ID3D11Resource = match staged {
            Staged::Buffer(raw) => raw,
            Staged::Texture(raw, ..) => raw,
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: a live staging resource, unmapped below.
        self.run("Map", unsafe {
            self.context
                .Map(raw, 0, D3D11_MAP_READ, 0, Some(&raw mut mapped))
        })?;
        let from = mapped.pData.cast::<u8>().cast_const();
        match staged {
            Staged::Buffer(_) => {
                let size = usize::try_from(size).unwrap_or(0);
                // SAFETY: the staging buffer is as large, `to` has room.
                unsafe { from.copy_to_nonoverlapping(to.as_ptr(), size) };
            }
            Staged::Texture(_, _, rows) => {
                debug_assert_eq!(rows.size(), size);
                // SAFETY: a mapped image of these rows, `to` has room.
                unsafe { unpack(from, &mapped, to.as_ptr(), rows) };
            }
        }
        // SAFETY: mapped above.
        unsafe { self.context.Unmap(raw, 0) };
        Ok(())
    }

    /// Bytes `at..at + len` of `b` for the CPU to read: where they lie, or
    /// fetched from the GPU, for which it waits.
    pub fn bytes(&self, b: &BufferData, at: u64, len: u64) -> Result<Bytes> {
        if let Some(host) = &b.host {
            self.fetch(b, at, len)?;
            return Ok(Bytes::There(host.range(at, len)));
        }
        let raw = b.raw.as_ref().ok_or(Error::Stale)?;
        let staging = self.staging_buffer(len)?;
        self.copy_raw((&staging, 0), (raw, at), len);
        let mut out = vec![0; usize::try_from(len).map_err(|_| Error::OutOfMemory)?];
        let to = NonNull::from(&mut out[..]).cast();
        let staged = Staged::Buffer(staging);
        self.unload(&staged, to, len)?;
        self.keep_staging(staged);
        Ok(Bytes::Fetched(out))
    }
}

/// What the CPU reads of a buffer.
pub(crate) enum Bytes {
    /// In the buffer's CPU memory.
    There(NonNull<u8>),
    Fetched(Vec<u8>),
}

impl Bytes {
    pub const fn as_ptr(&self) -> *const u8 {
        match self {
            Self::There(at) => at.as_ptr().cast_const(),
            Self::Fetched(bytes) => bytes.as_ptr(),
        }
    }
}

/// # Safety
///
/// `from` is an image of `rows`, mapped as `mapped` says; `to` has room for
/// their size.
unsafe fn unpack(from: *const u8, mapped: &D3D11_MAPPED_SUBRESOURCE, to: *mut u8, rows: &Rows) {
    let row = rows.bytes as usize;
    for z in 0..rows.slices as usize {
        for y in 0..rows.lines as usize {
            let line = (z * rows.lines as usize + y) * row;
            // SAFETY: the row's start in both.
            let (from, to) = unsafe {
                (
                    from.add(z * mapped.DepthPitch as usize + y * mapped.RowPitch as usize),
                    to.add(line),
                )
            };
            let (step, mask) = match rows.texels {
                Texels::Same => {
                    // SAFETY: a row's bytes in both.
                    unsafe { from.copy_to_nonoverlapping(to, row) };
                    continue;
                }
                Texels::Depth24 => (4, 0x00FF_FFFF),
                Texels::Depth32 => (8, u32::MAX),
            };
            for x in 0..row / 4 {
                // SAFETY: texel `x` of the row, 4 bytes of depth first.
                unsafe {
                    let depth = u32::from_le_bytes(from.add(x * step).cast::<[u8; 4]>().read());
                    to.add(x * 4)
                        .cast::<[u8; 4]>()
                        .write((depth & mask).to_le_bytes());
                }
            }
        }
    }
}

impl BufferData {
    /// Whether copies read it from the CPU's side.
    pub const fn is_on_cpu(&self) -> bool {
        self.host.is_some() || matches!(self.home, Home::Readback)
    }
}
