//! `VK_EXT_debug_utils`: names for handles and labels for command buffer
//! regions, which the validation layer's messages, RenderDoc and GPU
//! profilers show. Without the extension every call is a no-op, so the
//! host names its handles unconditionally.

use std::ffi::CString;

use ash::vk;

use super::{Device, Pin, lock};
use crate::base::handle::Handle;

/// `name` as a C string, cut at its first NUL.
pub(crate) fn c_name(name: &str) -> CString {
    let name = name.split('\0').next().unwrap_or_default();
    CString::new(name).expect("cut at the first NUL")
}

impl Device {
    /// Turns on names and labels.
    ///
    /// # Safety
    ///
    /// The instance the device was adopted with was created with
    /// `VK_EXT_debug_utils`.
    pub unsafe fn enable_debug_utils(&self) {
        let s = &*self.shared;
        s.debug
            .get_or_init(|| ash::ext::debug_utils::Device::new(&s.instance, &s.raw));
    }

    /// Whether names and labels reach the driver
    /// ([`enable_debug_utils`](Self::enable_debug_utils)).
    #[must_use]
    pub fn debug_utils(&self) -> bool {
        self.shared.debug.get().is_some()
    }

    /// Names `handle` (`vkSetDebugUtilsObjectNameEXT`); a no-op without
    /// [`enable_debug_utils`](Self::enable_debug_utils). Cut at a NUL.
    ///
    /// # Errors
    ///
    /// When the driver fails (out of host memory).
    ///
    /// # Panics
    ///
    /// When `handle` is stale.
    pub fn name<H: Handle>(&self, handle: &H, name: &str) -> crate::Result<()> {
        let s = &*self.shared;
        let Some(fns) = s.debug.get() else {
            return Ok(());
        };
        // Retired from here on, the handle stays until the name is set.
        let _pin = Pin::new(s);
        s.check(handle);
        let (ty, raw) = handle.object();
        let name = c_name(name);
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default().object_name(&name);
        info.object_type = ty;
        info.object_handle = raw;
        let _one = lock(&s.external);
        // SAFETY: a live handle of this device (checked, and pinned); the
        // layer's other externally synchronized calls on handles it has
        // handed out (acquire, present) take the same lock.
        unsafe { fns.set_debug_utils_object_name(&info)? };
        Ok(())
    }
}
