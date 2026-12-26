//! Small constants written per draw: push constants, a draw's first vertex
//! and instance, a blit's.

use std::cell::{Cell, OnceCell};

use windows::Win32::Graphics::Direct3D11::*;

use crate::device::Shared;
use crate::error::Result;

/// The ring's bytes.
const RING: u32 = 1 << 20;
/// Ranges of a constant buffer start and end at multiples of it.
pub(crate) const STEP: u32 = 256;

/// Whose constants they are: without the ring each has a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum User {
    Graphics,
    Compute,
    Bases,
    Blit,
}

/// A ring the constants of many draws lie side by side in, where constant
/// buffers bind by range; else a buffer per [`User`], renamed by the driver
/// with every write.
pub(crate) struct Constants {
    ring: OnceCell<ID3D11Buffer>,
    /// The next range; the ring's end: it starts over.
    at: Cell<u32>,
    own: [OnceCell<ID3D11Buffer>; 4],
    /// Counts the ring's new starts, each of which ends what it held.
    pub generation: Cell<u64>,
}

impl Default for Constants {
    fn default() -> Self {
        Self {
            ring: OnceCell::new(),
            at: Cell::new(RING),
            own: [const { OnceCell::new() }; 4],
            generation: Cell::new(0),
        }
    }
}

/// A constant buffer and the range of it that is bound: first constant and
/// count, a count of 0 for all.
pub(crate) type Range = (ID3D11Buffer, u32, u32);

fn dynamic(size: u32) -> D3D11_BUFFER_DESC {
    D3D11_BUFFER_DESC {
        ByteWidth: size,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0.cast_unsigned(),
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0.cast_unsigned(),
        ..Default::default()
    }
}

impl Shared {
    /// Makes sure the next few constants lie in the ring together: starting
    /// over between two would end the first.
    #[inline]
    pub fn room(&self) {
        const FEW: u32 = 4 * STEP;
        let all = &self.constants;
        if self.paths.constants && all.at.get() + FEW > RING {
            all.at.set(RING);
            all.generation.set(all.generation.get() + 1);
        }
    }

    fn made<'a>(&self, cell: &'a OnceCell<ID3D11Buffer>, size: u32) -> Result<&'a ID3D11Buffer> {
        if cell.get().is_none() {
            let new = self.raw_buffer(&dynamic(size))?;
            let _ = cell.set(new);
        }
        Ok(cell.get().expect("just set"))
    }

    /// `bytes` (256 at most) where the next draw reads them, after
    /// [`room`](Self::room).
    pub fn small(&self, user: User, bytes: &[u8]) -> Result<Range> {
        assert!(bytes.len() <= STEP as usize, "more than {STEP} bytes");
        let all = &self.constants;
        let (raw, how, at) = if self.paths.constants {
            let at = all.at.get();
            let (how, at) = if at == RING {
                (D3D11_MAP_WRITE_DISCARD, 0)
            } else {
                (D3D11_MAP_WRITE_NO_OVERWRITE, at)
            };
            all.at.set(at + STEP);
            (self.made(&all.ring, RING)?, how, at)
        } else {
            let own = self.made(&all.own[user as usize], STEP)?;
            (own, D3D11_MAP_WRITE_DISCARD, 0)
        };
        let to = self.map_raw(raw, how)?;
        // SAFETY: a range of its own in the mapping.
        unsafe {
            to.add(at as usize)
                .copy_from_nonoverlapping(std::ptr::NonNull::from(bytes).cast(), bytes.len());
            self.context.Unmap(raw, 0);
        }
        let count = if self.paths.constants { STEP / 16 } else { 0 };
        Ok((raw.clone(), at / 16, count))
    }
}
