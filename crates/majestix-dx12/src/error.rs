//! What can fail.

use windows::Win32::Foundation::E_OUTOFMEMORY;

/// A failed call. After [`DeviceLost`](Self::DeviceLost) everything made on
/// the device is gone.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The GPU was removed, reset or hung.
    DeviceLost,
    /// No heap had room.
    OutOfMemory,
    /// Past the budget or the cap, under
    /// [`OverBudget::Fail`](majestix_core::memory::OverBudget::Fail).
    OverBudget,
    /// A descriptor heap is full.
    Descriptors(&'static str),
    /// The GPU wasn't done in time.
    Timeout,
    /// The device has a frame ring already.
    FramesTaken,
    /// A handle that was retired, or another device's.
    Stale,
    /// The device lacks something every use of this crate needs.
    Unsupported(&'static str),
    Invalid(&'static str),
    /// A shader that isn't DXIL.
    Shader(majestix_hlsl::Error),
    Dxgi(majestix_dxgi::Error),
    /// Another call the runtime refused.
    Direct3D {
        what: &'static str,
        source: windows::core::Error,
    },
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// For `map_err`: names the call, and tells the losses apart.
    pub(crate) fn of(what: &'static str) -> impl FnOnce(windows::core::Error) -> Self {
        move |source| {
            use numerobis::directx::modern::swapchain::{After, after};
            if after(source.code().0.cast_unsigned()) == After::DeviceLost {
                Self::DeviceLost
            } else if source.code() == E_OUTOFMEMORY {
                Self::OutOfMemory
            } else {
                Self::Direct3D { what, source }
            }
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceLost => f.write_str("the Direct3D 12 device was lost"),
            Self::OutOfMemory => f.write_str("out of memory"),
            Self::OverBudget => f.write_str("past the video memory budget"),
            Self::Descriptors(which) => write!(f, "the {which} descriptor heap is full"),
            Self::Timeout => f.write_str("the GPU wasn't done in time"),
            Self::FramesTaken => f.write_str("the device has a frame ring already"),
            Self::Stale => f.write_str("a stale handle, or another device's"),
            Self::Unsupported(what) => write!(f, "the device lacks {what}"),
            Self::Invalid(what) => f.write_str(what),
            Self::Shader(e) => e.fmt(f),
            Self::Dxgi(e) => e.fmt(f),
            Self::Direct3D { what, source } => write!(f, "{what}: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Shader(e) => Some(e),
            Self::Dxgi(e) => Some(e),
            Self::Direct3D { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<majestix_dxgi::Error> for Error {
    fn from(e: majestix_dxgi::Error) -> Self {
        if e.is_device_lost() {
            Self::DeviceLost
        } else {
            Self::Dxgi(e)
        }
    }
}

impl From<majestix_hlsl::Error> for Error {
    fn from(e: majestix_hlsl::Error) -> Self {
        Self::Shader(e)
    }
}
