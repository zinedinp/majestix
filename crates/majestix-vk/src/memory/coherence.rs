//! Host access to memory that isn't `HOST_COHERENT`: what the CPU wrote
//! is flushed before the GPU reads it, and what the GPU wrote is
//! invalidated before the CPU reads it, in whole `nonCoherentAtomSize`
//! blocks. Both are no-ops on coherent memory.
//!
//! Vulkan always offers a coherent host-visible type, so coherence is
//! never what makes an allocation fail; it is what lets a readback land
//! in `HOST_CACHED` memory that isn't coherent (Mali, Adreno, some
//! integrated GPUs), where reading uncached memory instead costs tenfold.

use ash::vk;

use super::Mapping;
use crate::device::Shared;
use crate::error::Result;

impl Mapping {
    /// The same mapping `skip` bytes further on.
    ///
    /// # Safety
    ///
    /// `skip` stays inside the range the mapping was made for.
    pub(crate) unsafe fn at(self, skip: usize) -> Self {
        Self {
            // SAFETY: the caller's promise.
            ptr: unsafe { self.ptr.add(skip) },
            offset: self.offset + skip as u64,
            ..self
        }
    }

    /// The atom-aligned range of its memory covering `len` bytes from it,
    /// inside its block.
    fn range(&self, len: u64, atom: u64) -> vk::MappedMemoryRange<'static> {
        let (offset, size) = atom_range(self.offset, len, atom, self.block);
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(offset)
            .size(size)
    }
}

impl Shared {
    /// Makes `len` bytes the CPU wrote at `map` visible to the GPU.
    pub(crate) fn flush(&self, map: &Mapping, len: u64) -> Result<()> {
        if map.coherent || len == 0 {
            return Ok(());
        }
        let range = map.range(len, self.limits.atom);
        // SAFETY: a live mapped range of this device's memory, inside its
        // block, aligned to the atom size.
        unsafe { self.raw.flush_mapped_memory_ranges(&[range]) }.map_err(|e| self.note(e))
    }

    /// Makes `len` bytes the GPU wrote at `map` visible to the CPU (after
    /// a barrier to the host made them available).
    pub(crate) fn invalidate(&self, map: &Mapping, len: u64) -> Result<()> {
        if map.coherent || len == 0 {
            return Ok(());
        }
        let range = map.range(len, self.limits.atom);
        // SAFETY: as in `flush`.
        unsafe { self.raw.invalidate_mapped_memory_ranges(&[range]) }.map_err(|e| self.note(e))
    }
}

/// `[at, at + len)` widened to `atom` boundaries, the end capped at `block`
/// (a range that ends the block needn't be aligned).
fn atom_range(at: u64, len: u64, atom: u64, block: u64) -> (u64, u64) {
    let atom = atom.max(1);
    let start = at - at % atom;
    let end = (at + len).next_multiple_of(atom).min(block);
    (start, end.saturating_sub(start))
}

#[cfg(test)]
mod tests {
    use super::atom_range;

    #[test]
    fn ranges_widen_to_atoms_inside_the_block() {
        assert_eq!(atom_range(0, 4, 64, 1024), (0, 64));
        assert_eq!(atom_range(70, 10, 64, 1024), (64, 64));
        assert_eq!(atom_range(60, 10, 64, 1024), (0, 128));
        assert_eq!(
            atom_range(1000, 24, 64, 1024),
            (960, 64),
            "capped at the block"
        );
        assert_eq!(atom_range(5, 3, 1, 1024), (5, 3), "coherent-sized atoms");
    }
}
