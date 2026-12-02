//! Buffers.

use ash::vk;

use super::{Handle, Id, sealed};

/// `VkBuffer`, with its size and usage, which copies and binds are checked
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) raw: vk::Buffer,
    pub(crate) id: Id,
    pub(crate) size: u64,
    pub(crate) usage: vk::BufferUsageFlags,
}
handle!(Buffer);

impl Buffer {
    #[must_use]
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    /// Panics unless the buffer was made with `usage`: `what` is the
    /// command, as in "copy from".
    pub(crate) fn require(&self, usage: vk::BufferUsageFlags, what: &str) {
        assert!(
            self.usage.contains(usage),
            "{what} a buffer without {usage:?}"
        );
    }

    /// `offset..offset + size` lies in the buffer (`WHOLE_SIZE` for the
    /// rest from `offset`).
    pub(crate) fn contains(&self, offset: u64, size: u64) -> bool {
        if size == vk::WHOLE_SIZE {
            return offset < self.size;
        }
        offset.checked_add(size).is_some_and(|end| end <= self.size)
    }
}

/// `VkBufferView`: a buffer read as texels (a uniform texel buffer), with
/// the buffer it views (checked when it is used too).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelView {
    pub(crate) raw: vk::BufferView,
    pub(crate) id: Id,
    pub(crate) buffer: Id,
    pub(crate) format: vk::Format,
}
handle!(TexelView);

impl TexelView {
    #[must_use]
    pub fn raw(&self) -> vk::BufferView {
        self.raw
    }

    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }
}
