//! How a command that a capability of the plan brings is reached: through
//! the core entry point (the version made it core) or the extension's.

use numerobis::vulkan::{Capability, Plan, Route};

/// The core entry point, or the extension's functions `T`.
pub(crate) enum Via<T> {
    Core,
    Ext(T),
}

impl<T> Via<T> {
    /// The route `plan` granted for `cap`, loading the extension's
    /// functions with `ext` when it is the extension; `None` when not
    /// granted.
    pub fn of(plan: &Plan, cap: Capability, ext: impl FnOnce() -> T) -> Option<Self> {
        plan.route(cap).map(|r| match r {
            Route::Extension { .. } => Self::Ext(ext()),
            _ => Self::Core,
        })
    }
}

/// `vkCmdPipelineBarrier2`.
pub(crate) type Sync2 = Via<ash::khr::synchronization2::Device>;
/// `vkCmdBeginRendering`.
pub(crate) type Rendering = Via<ash::khr::dynamic_rendering::Device>;
/// `vkCmdDrawIndexedIndirectCount`.
pub(crate) type DrawCount = Via<ash::khr::draw_indirect_count::Device>;
/// `vkGetBufferDeviceAddress`.
pub(crate) type Address = Via<ash::khr::buffer_device_address::Device>;
/// `vkResetQueryPool`.
pub(crate) type HostReset = Via<ash::ext::host_query_reset::Device>;
