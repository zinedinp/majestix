//! The debug layer: switched on before a device is made, its messages
//! read back.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface as _;

use super::Device;

/// One message of the debug layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// A corruption or an error, else a warning or a note.
    pub error: bool,
    /// `D3D12_MESSAGE_ID`.
    pub id: i32,
    pub text: String,
}

/// Turns on the debug layer and, after a lost device, the trail of the last
/// commands. Without the layer (an optional part of Windows) nothing.
pub(super) fn enable(gpu_validation: bool) {
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: a plain call.
    if unsafe { D3D12GetDebugInterface(&raw mut debug) }.is_ok()
        && let Some(debug) = debug
    {
        // SAFETY: before the device is made, which is when it counts.
        unsafe { debug.EnableDebugLayer() };
        if let (true, Ok(debug)) = (gpu_validation, debug.cast::<ID3D12Debug1>()) {
            // SAFETY: as above.
            unsafe { debug.SetEnableGPUBasedValidation(true) };
        }
    }
    let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
    // SAFETY: plain calls, before the device is made.
    unsafe {
        if D3D12GetDebugInterface(&raw mut dred).is_ok()
            && let Some(dred) = dred
        {
            dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
    }
}

impl Device {
    /// Takes the debug layer's messages since the last call; none without
    /// [`Options::debug`](crate::Options::debug).
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        let Some(info) = &self.shared.info else {
            return Vec::new();
        };
        // SAFETY: a plain query.
        let count = unsafe { info.GetNumStoredMessages() };
        let out = (0..count).filter_map(|i| message(info, i)).collect();
        // SAFETY: a plain call.
        unsafe { info.ClearStoredMessages() };
        out
    }

    /// Whether the debug layer watches the device.
    #[must_use]
    pub fn is_validated(&self) -> bool {
        self.shared.info.is_some()
    }
}

fn message(info: &ID3D12InfoQueue, index: u64) -> Option<Message> {
    let mut len = 0;
    // SAFETY: asks for the size alone.
    unsafe { info.GetMessage(index, None, &raw mut len) }.ok()?;
    // Aligned for the struct at its start.
    let mut bytes = vec![0u64; len.div_ceil(8)];
    let at = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
    // SAFETY: `len` bytes, aligned; the text pointer leads into them.
    unsafe {
        info.GetMessage(index, Some(at), &raw mut len).ok()?;
        let m = &*at;
        let text = std::slice::from_raw_parts(m.pDescription.cast::<u8>(), m.DescriptionByteLength);
        let text = text.strip_suffix(&[0]).unwrap_or(text);
        Some(Message {
            error: m.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                || m.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION,
            id: m.ID.0,
            text: String::from_utf8_lossy(text).into_owned(),
        })
    }
}
