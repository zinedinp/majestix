use std::fmt;

use ash::vk;

/// What the layer's fallible calls return.
///
/// Errors that say the device can't go on ([`DeviceLost`](Self::DeviceLost))
/// are kept apart from those that only refuse one call
/// ([`OverBudget`](Self::OverBudget), [`Timeout`](Self::Timeout),
/// [`Stale`](Self::Stale), [`Invalid`](Self::Invalid)): after the latter the
/// device stays usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The driver's error (never `ERROR_DEVICE_LOST`, which is
    /// [`DeviceLost`](Self::DeviceLost), nor `ERROR_SURFACE_LOST_KHR`, which
    /// is [`SurfaceLost`](Self::SurfaceLost)).
    Vulkan(vk::Result),
    /// The window's surface is gone (`VK_ERROR_SURFACE_LOST_KHR`: its native
    /// window was destroyed under it). The device goes on: make a new
    /// surface and presenter for the window.
    SurfaceLost,
    /// The device is lost (`VK_ERROR_DEVICE_LOST`, or
    /// [`Device::mark_lost`](crate::Device::mark_lost)): every call that
    /// reaches the GPU fails with this from now on. Drop every clone of the
    /// device and make a new one.
    DeviceLost,
    /// A wait ran out of time; the work it waited for may still finish.
    Timeout,
    /// The submission waited for hasn't finished yet.
    NotReady,
    /// The memory policy refused the allocation: past the device's cap,
    /// or past the heap's budget with
    /// [`OverBudget::Fail`](crate::memory::OverBudget::Fail). Freeing memory
    /// (or waiting for retired resources to go) makes room again.
    OverBudget { heap: u32 },
    /// A handle (of this kind) used after it, or a handle it names, was
    /// retired, or on another device.
    Stale(&'static str),
    /// Arguments the call can't take (a range past its buffer, a missing
    /// usage); the panicking form of the call says more.
    Invalid(&'static str),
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
        match e {
            vk::Result::ERROR_DEVICE_LOST => Self::DeviceLost,
            vk::Result::ERROR_SURFACE_LOST_KHR => Self::SurfaceLost,
            e => Self::Vulkan(e),
        }
    }
}

impl Error {
    /// Whether the device can't go on: it has to be made again.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        *self == Self::DeviceLost
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan(e) => write!(f, "vulkan: {e}"),
            Self::DeviceLost => f.write_str("the Vulkan device is lost"),
            Self::SurfaceLost => f.write_str("the window's Vulkan surface is lost"),
            Self::Timeout => f.write_str("timed out waiting for the GPU"),
            Self::NotReady => f.write_str("the GPU hasn't finished the submission yet"),
            Self::OverBudget { heap } => {
                write!(
                    f,
                    "memory heap {heap}: past the device's memory cap or budget"
                )
            }
            Self::Stale(kind) => {
                write!(f, "{kind} used after it was retired, or on another device")
            }
            Self::Invalid(what) => write!(f, "invalid call: {what}"),
            Self::NoMemoryType => f.write_str("no memory type fits"),
            Self::AllocationLimit => f.write_str("maxMemoryAllocationCount allocations are live"),
            Self::NoQueue { family, index } => write!(f, "no queue {index} of family {family}"),
            Self::FramesTaken => f.write_str("the device has a frame ring already"),
            Self::NoLoader => f.write_str("no Vulkan loader is installed"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_lost_is_its_own_error() {
        assert_eq!(
            Error::from(vk::Result::ERROR_DEVICE_LOST),
            Error::DeviceLost
        );
        assert!(Error::from(vk::Result::ERROR_DEVICE_LOST).is_device_lost());
        assert_eq!(
            Error::from(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
        );
        assert!(!Error::Timeout.is_device_lost());
        assert_eq!(
            Error::from(vk::Result::ERROR_SURFACE_LOST_KHR),
            Error::SurfaceLost
        );
        assert!(!Error::SurfaceLost.is_device_lost());
    }
}
