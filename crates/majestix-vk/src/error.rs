use std::fmt;

use ash::vk;

/// What the layer's fallible calls return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The driver's error.
    Vulkan(vk::Result),
    /// No memory type of the device fits the resource and its use.
    NoMemoryType,
    /// `maxMemoryAllocationCount` allocations are live.
    AllocationLimit,
    /// The device was not created with this queue.
    NoQueue { family: u32, index: u32 },
    /// The device has a frame ring already: one per device, as the retire
    /// queue counts its frames.
    FramesTaken,
    /// No Vulkan loader could be opened.
    NoLoader,
}

/// The layer's result.
pub type Result<T> = std::result::Result<T, Error>;

impl From<vk::Result> for Error {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan(e) => write!(f, "vulkan: {e}"),
            Self::NoMemoryType => f.write_str("no memory type fits"),
            Self::AllocationLimit => f.write_str("maxMemoryAllocationCount allocations are live"),
            Self::NoQueue { family, index } => write!(f, "no queue {index} of family {family}"),
            Self::FramesTaken => f.write_str("the device has a frame ring already"),
            Self::NoLoader => f.write_str("no Vulkan loader is installed"),
        }
    }
}

impl std::error::Error for Error {}
