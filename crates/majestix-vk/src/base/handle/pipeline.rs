//! Pipelines, their layouts, and descriptor sets: what a command binds.

use ash::vk;

use super::{Handle, Id, sealed};

/// `VkPipelineLayout`, with the bytes of push constants it declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineLayout {
    pub(crate) raw: vk::PipelineLayout,
    pub(crate) id: Id,
    pub(crate) push: u32,
}
handle!(PipelineLayout);

impl PipelineLayout {
    #[must_use]
    pub fn raw(&self) -> vk::PipelineLayout {
        self.raw
    }

    /// The end of its last push constant range.
    #[must_use]
    pub fn push_constant_size(&self) -> u32 {
        self.push
    }
}

/// `VkPipeline`, with its bind point: graphics pipelines are bound inside a
/// pass, compute pipelines outside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    pub(crate) raw: vk::Pipeline,
    pub(crate) id: Id,
    pub(crate) bind_point: vk::PipelineBindPoint,
    /// What it was made with; `None` for an adopted one.
    pub(crate) layout: Option<PipelineLayout>,
}
handle!(Pipeline);

impl Pipeline {
    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }

    #[must_use]
    pub fn bind_point(&self) -> vk::PipelineBindPoint {
        self.bind_point
    }

    /// The layout it was made with; `None` for an adopted one.
    #[must_use]
    pub fn layout(&self) -> Option<PipelineLayout> {
        self.layout
    }
}

/// The most dynamic buffers one descriptor set holds, whose offsets
/// binds are checked against.
pub(crate) const MAX_DYNAMIC: usize = 4;

/// `VkDescriptorSet`, allocated and written once by
/// [`Device::create_descriptor_set`](crate::Device::create_descriptor_set).
/// It goes stale when retired, or when a handle it names is: binding a set
/// whose buffer was retired panics instead of reading freed memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorSet {
    pub(crate) raw: vk::DescriptorSet,
    pub(crate) id: Id,
    /// Per dynamic buffer, in binding order: the largest dynamic offset
    /// that keeps its range inside the buffer.
    pub(crate) dynamic: [u64; MAX_DYNAMIC],
    pub(crate) dynamic_count: u8,
    /// The alignment every dynamic offset needs.
    pub(crate) dynamic_align: u32,
}
handle!(DescriptorSet);

impl DescriptorSet {
    #[must_use]
    pub fn raw(&self) -> vk::DescriptorSet {
        self.raw
    }

    /// How many dynamic offsets a bind of it takes.
    #[must_use]
    pub fn dynamic_count(&self) -> usize {
        usize::from(self.dynamic_count)
    }
}
