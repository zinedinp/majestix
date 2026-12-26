//! CPU memory of a buffer's own.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;

use crate::error::{Error, Result};

/// Ranges of every element start at multiples of it, as uniforms do.
const ALIGNMENT: usize = 256;

/// Zeroed at first. Reached through raw pointers, as mapped memory is: the
/// frame ring keeps readers and writers of a range apart.
pub(crate) struct Host {
    at: NonNull<u8>,
    layout: Layout,
}

impl Host {
    pub fn new(size: u64) -> Result<Self> {
        let size = usize::try_from(size.max(1)).map_err(|_| Error::OutOfMemory)?;
        let layout = Layout::from_size_align(size, ALIGNMENT).map_err(|_| Error::OutOfMemory)?;
        // SAFETY: a layout of at least one byte.
        let at = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(Error::OutOfMemory)?;
        Ok(Self { at, layout })
    }

    /// `len` bytes at `offset`.
    ///
    /// # Panics
    ///
    /// When they lie past the end.
    pub fn range(&self, offset: u64, len: u64) -> NonNull<u8> {
        let end = offset.checked_add(len);
        assert!(
            end.is_some_and(|end| end <= self.layout.size() as u64),
            "{len} bytes at {offset} past a buffer of {}",
            self.layout.size()
        );
        let offset = usize::try_from(offset).expect("inside an allocation");
        // SAFETY: inside the allocation, or its end (checked).
        unsafe { self.at.add(offset) }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, freed once.
        unsafe { dealloc(self.at.as_ptr(), self.layout) };
    }
}
