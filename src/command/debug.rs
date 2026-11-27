//! Debug labels: named regions of a command buffer for RenderDoc, GPU
//! profilers and the validation layer's messages. Without
//! [`Device::enable_debug_utils`](crate::Device::enable_debug_utils) they
//! are counted but not recorded, so the host labels unconditionally.
//!
//! A region opened in a pass ends with it, the rest with
//! [`Recording::finish`](super::Recording::finish), if the host doesn't
//! end them first.

use ash::vk;

use super::Commands;
use crate::device::debug::c_name;

impl Commands<'_> {
    /// Opens a region named `name` (`vkCmdBeginDebugUtilsLabelEXT`), in
    /// `color` (RGBA, 0 for none) where the tool shows one.
    pub fn begin_label(&mut self, name: &str, color: [f32; 4]) {
        self.labels += 1;
        if let Some(fns) = self.shared.debug.get() {
            let name = c_name(name);
            let label = vk::DebugUtilsLabelEXT::default()
                .label_name(&name)
                .color(color);
            // SAFETY: our buffer, recording.
            unsafe { fns.cmd_begin_debug_utils_label(self.raw, &label) };
        }
    }

    /// Ends the innermost region.
    ///
    /// # Panics
    ///
    /// When none is open, or inside a pass when the innermost was opened
    /// before the pass.
    pub fn end_label(&mut self) {
        let floor = if self.pass.is_some() {
            self.pass_labels
        } else {
            0
        };
        assert!(
            self.labels > floor,
            "end_label without a label opened (in this pass)"
        );
        self.close_labels(self.labels - 1);
    }

    /// A single point named `name` (`vkCmdInsertDebugUtilsLabelEXT`).
    pub fn insert_label(&mut self, name: &str, color: [f32; 4]) {
        if let Some(fns) = self.shared.debug.get() {
            let name = c_name(name);
            let label = vk::DebugUtilsLabelEXT::default()
                .label_name(&name)
                .color(color);
            // SAFETY: our buffer, recording.
            unsafe { fns.cmd_insert_debug_utils_label(self.raw, &label) };
        }
    }

    /// Ends regions until `open` are left.
    pub(crate) fn close_labels(&mut self, open: u32) {
        while self.labels > open {
            self.labels -= 1;
            if let Some(fns) = self.shared.debug.get() {
                // SAFETY: our buffer, recording, with a region it opened.
                unsafe { fns.cmd_end_debug_utils_label(self.raw) };
            }
        }
    }
}
