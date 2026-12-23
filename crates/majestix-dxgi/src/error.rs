//! A failed DXGI call.

use numerobis::directx::modern::swapchain::{After, after};

/// The call that failed and its `HRESULT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub what: &'static str,
    pub source: windows::core::Error,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// For `map_err`: names the call.
    pub(crate) fn of(what: &'static str) -> impl FnOnce(windows::core::Error) -> Self {
        move |source| Self { what, source }
    }

    /// The device went (removed, hung, reset): everything made on it is
    /// lost.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        after(self.source.code().0.cast_unsigned()) == After::DeviceLost
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.what, self.source)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
