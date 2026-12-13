//! The primary monitor's colour as Windows describes it: whatever the
//! machine has, the query answers without failing.

#![cfg(windows)]

use majestix_vk::present::display::{self, Compositor, DisplayWatch, MonitorId};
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
    for mode in [info.mode, info.preferred].into_iter().flatten() {
        assert!(mode.refresh > 0.0, "a mode with a refresh: {mode:?}");
        assert!(mode.frame_time().is_some());
    }
    if let Some(native) = info.preferred {
        assert!(native.width > 0 && native.height > 0);
    }
    // The same walk as the standalone call.
    assert_eq!(
        info.adapter_luid,
        display::adapter_luid(&MonitorId {
            hmonitor: Some(hmonitor as isize),
            name: None,
        })
    );
    if let Some(output) = info.output {
        assert!(output.mastering.max_luminance >= 0.0);
        assert!(
            info.os.is_some(),
            "DXGI found the output, DisplayConfig too"
        );
    }
}

#[test]
fn a_watch_sees_no_change_while_nothing_changes() {
    let mut watch = DisplayWatch::new().expect("DXGI makes a factory");
    // A monitor plugged in or HDR switched during the test would say so.
    assert!(!watch.changed());
    assert!(!watch.changed());
}
