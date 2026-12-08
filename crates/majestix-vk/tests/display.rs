//! The primary monitor's colour as Windows describes it: whatever the
//! machine has, the query answers without failing.

#![cfg(windows)]

use majestix_vk::present::display::{self, Compositor, MonitorId};
use windows_sys::Win32::Foundation::POINT;
use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTOPRIMARY, MonitorFromPoint};

#[test]
fn the_primary_monitor_answers() {
    // SAFETY: a plain query; (0, 0) is on the primary monitor.
    let hmonitor = unsafe { MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) };
    let info = display::query(&MonitorId {
        hmonitor: Some(hmonitor as isize),
        name: None,
    });
    assert_eq!(info.compositor, Compositor::Dwm);
    for line in info.lines() {
        eprintln!("{line}");
    }
    if let Some(output) = info.output {
        assert!(output.mastering.max_luminance >= 0.0);
        assert!(
            info.os.is_some(),
            "DXGI found the output, DisplayConfig too"
        );
    }
}
