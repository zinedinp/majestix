//! Linux: the monitor's EDID from the DRM connector in sysfs. The
//! compositor's own colour management (`wp_color_management_v1`) is still
//! to do; Vulkan's surface formats tell whether it takes HDR.

use keinbonus::hdr::formats::edid::Edid;

use super::DisplayInfo;

pub(super) fn query(monitor: Option<&str>, info: &mut DisplayInfo) {
    info.edid = edid(monitor).and_then(|bytes| Edid::parse(&bytes));
}

/// The EDID of connector `name` (`DP-1`, as X11 and most Wayland
/// compositors name outputs), else of the only connected display.
fn edid(name: Option<&str>) -> Option<Vec<u8>> {
    let connectors: Vec<(String, Vec<u8>)> = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let file = entry.file_name().into_string().ok()?;
            let bytes = std::fs::read(entry.path().join("edid")).ok()?;
            (!bytes.is_empty()).then_some((file, bytes))
        })
        .collect();
    if let Some(name) = name
        && let Some((_, bytes)) = connectors
            .iter()
            .find(|(file, _)| file.split_once('-').is_some_and(|(_, c)| c == name))
    {
        return Some(bytes.clone());
    }
    match connectors.as_slice() {
        [(_, only)] => Some(only.clone()),
        _ => None,
    }
}
