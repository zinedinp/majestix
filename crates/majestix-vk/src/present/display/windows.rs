//! Windows: DXGI's output description, `DisplayConfig`'s advanced colour
//! state and SDR white level, and the monitor's EDID from the registry.

use super::{AdvancedColor, DisplayInfo, MonitorId, OsColor, Output};
use keinbonus::hdr::formats::edid::Edid;
use numerobis::directx::modern::color::OutputDesc1;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6,
};
use windows::core::Interface as _;
use windows_sys::Win32::Devices::Display::{
    DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
    DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
    DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DISPLAYCONFIG_DEVICE_INFO_TYPE, DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_MODE_INFO,
    DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME,
    DISPLAYCONFIG_TARGET_DEVICE_NAME, DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes,
    QDC_ONLY_ACTIVE_PATHS, QueryDisplayConfig,
};
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, LUID};
use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_BINARY, RegGetValueW};

pub(super) fn query(monitor: &MonitorId, info: &mut DisplayInfo) {
    let desc = monitor.hmonitor.and_then(dxgi_output);
    if let Some(desc) = &desc {
        info.output = Some(Output {
            hdr: desc.hdr(),
            bits_per_color: desc.bits_per_color,
            mastering: desc.mastering(),
            max_full_frame: f64::from(desc.max_full_frame_luminance),
        });
    }
    // The GDI name ties DXGI's output to DisplayConfig's path.
    let gdi = desc.map(|d| d.name()).or_else(|| monitor.name.clone());
    let Some(target) = gdi.as_deref().and_then(display_config) else {
        return;
    };
    info.os = Some(target.os);
    info.name = target.name;
    info.edid = target
        .path
        .as_deref()
        .and_then(edid)
        .and_then(|bytes| Edid::parse(&bytes));
}

/// The DXGI output showing `hmonitor`.
fn dxgi_output(hmonitor: isize) -> Option<OutputDesc1> {
    // SAFETY: plain COM calls; each interface is released when dropped.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for adapter in (0..).map_while(|i| factory.EnumAdapters1(i).ok()) {
            for output in (0..).map_while(|i| adapter.EnumOutputs(i).ok()) {
                let Ok(desc) = output.cast::<IDXGIOutput6>().and_then(|o| o.GetDesc1()) else {
                    continue;
                };
                if desc.Monitor.0.addr() == hmonitor.cast_unsigned() {
                    return Some(output_desc(&desc));
                }
            }
        }
    }
    None
}

/// The LUID of the adapter that scans out `hmonitor`, as Vulkan's
/// `deviceLUID` bytes (`LowPart` then `HighPart`, little-endian).
pub(super) fn adapter_luid(hmonitor: isize) -> Option<[u8; 8]> {
    // SAFETY: plain COM calls; each interface is released when dropped.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for adapter in (0..).map_while(|i| factory.EnumAdapters1(i).ok()) {
            for output in (0..).map_while(|i| adapter.EnumOutputs(i).ok()) {
                let Ok(desc) = output.GetDesc() else {
                    continue;
                };
                if desc.Monitor.0.addr() == hmonitor.cast_unsigned() {
                    let luid = adapter.GetDesc1().ok()?.AdapterLuid;
                    return Some(luid_bytes(luid.LowPart, luid.HighPart));
                }
            }
        }
    }
    None
}

/// A LUID as the 8 bytes Vulkan's `deviceLUID` holds.
fn luid_bytes(low: u32, high: i32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&low.to_le_bytes());
    bytes[4..].copy_from_slice(&high.to_le_bytes());
    bytes
}

/// The `windows` crate's struct as numerobis's, which decodes it.
fn output_desc(d: &DXGI_OUTPUT_DESC1) -> OutputDesc1 {
    let r = d.DesktopCoordinates;
    OutputDesc1 {
        device_name: d.DeviceName,
        desktop_coordinates: [r.left, r.top, r.right, r.bottom],
        attached_to_desktop: d.AttachedToDesktop.0,
        rotation: d.Rotation.0.cast_unsigned(),
        monitor: d.Monitor.0.addr(),
        bits_per_color: d.BitsPerColor,
        color_space: d.ColorSpace.0.cast_unsigned(),
        red_primary: d.RedPrimary,
        green_primary: d.GreenPrimary,
        blue_primary: d.BluePrimary,
        white_point: d.WhitePoint,
        min_luminance: d.MinLuminance,
        max_luminance: d.MaxLuminance,
        max_full_frame_luminance: d.MaxFullFrameLuminance,
    }
}

/// What `DisplayConfig` knows about the display of GDI source `gdi`.
struct Target {
    os: OsColor,
    name: Option<String>,
    /// The monitor's device interface path, for its registry key.
    path: Option<String>,
}

fn display_config(gdi: &str) -> Option<Target> {
    let (mut paths_len, mut modes_len) = (0u32, 0u32);
    // SAFETY: two out-parameters of this frame.
    let sized = unsafe {
        GetDisplayConfigBufferSizes(
            QDC_ONLY_ACTIVE_PATHS,
            &raw mut paths_len,
            &raw mut modes_len,
        )
    };
    if sized != ERROR_SUCCESS {
        return None;
    }
    let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); paths_len as usize];
    let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); modes_len as usize];
    // SAFETY: the arrays hold the counts passed with them; no topology asked for.
    let queried = unsafe {
        QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &raw mut paths_len,
            paths.as_mut_ptr(),
            &raw mut modes_len,
            modes.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if queried != ERROR_SUCCESS {
        return None;
    }
    paths.truncate(paths_len as usize);
    for path in &paths {
        let (s, t) = (&path.sourceInfo, &path.targetInfo);
        let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
            header: header::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>(
                DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                s.adapterId,
                s.id,
            ),
            ..Default::default()
        };
        if !device_info(&mut source.header) || wide(&source.viewGdiDeviceName) != gdi {
            continue;
        }
        let mut name = DISPLAYCONFIG_TARGET_DEVICE_NAME {
            header: header::<DISPLAYCONFIG_TARGET_DEVICE_NAME>(
                DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME,
                t.adapterId,
                t.id,
            ),
            ..Default::default()
        };
        let named = device_info(&mut name.header);
        let mut color = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO {
            header: header::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>(
                DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
                t.adapterId,
                t.id,
            ),
            ..Default::default()
        };
        let mut os = OsColor::default();
        if device_info(&mut color.header) {
            // SAFETY: every bit pattern is a valid `u32`.
            os.advanced = AdvancedColor(unsafe { color.Anonymous.value });
            os.bits_per_channel = color.bitsPerColorChannel;
        }
        let mut white = DISPLAYCONFIG_SDR_WHITE_LEVEL {
            header: header::<DISPLAYCONFIG_SDR_WHITE_LEVEL>(
                DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                t.adapterId,
                t.id,
            ),
            ..Default::default()
        };
        if device_info(&mut white.header) {
            // In thousandths of 80 cd/m².
            os.sdr_white = Some(f64::from(white.SDRWhiteLevel) * 80.0 / 1000.0);
        }
        return Some(Target {
            os,
            name: named
                .then(|| wide(&name.monitorFriendlyDeviceName))
                .filter(|n| !n.is_empty()),
            path: named
                .then(|| wide(&name.monitorDevicePath))
                .filter(|p| !p.is_empty()),
        });
    }
    None
}

/// A request header for a `T` packet.
fn header<T>(
    kind: DISPLAYCONFIG_DEVICE_INFO_TYPE,
    adapter: LUID,
    id: u32,
) -> DISPLAYCONFIG_DEVICE_INFO_HEADER {
    DISPLAYCONFIG_DEVICE_INFO_HEADER {
        r#type: kind,
        size: u32::try_from(size_of::<T>()).unwrap_or(0),
        adapterId: adapter,
        id,
    }
}

/// `DisplayConfigGetDeviceInfo` on a packet that starts with `header`.
fn device_info(header: &mut DISPLAYCONFIG_DEVICE_INFO_HEADER) -> bool {
    // SAFETY: `header` heads a packet of the size it states (made by `header::<T>`).
    unsafe { DisplayConfigGetDeviceInfo(header) == 0 }
}

/// A NUL-terminated UTF-16 array as text.
fn wide(chars: &[u16]) -> String {
    let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
    String::from_utf16_lossy(&chars[..end])
}

/// The EDID of the monitor at device interface `path`
/// (`\\?\DISPLAY#DEL40F6#5&2f1b&0&UID4357#{e6f07b5f-...}`), from its
/// `Device Parameters` key.
fn edid(path: &str) -> Option<Vec<u8>> {
    let mut parts = path.strip_prefix(r"\\?\")?.split('#');
    let (class, hardware, instance) = (parts.next()?, parts.next()?, parts.next()?);
    let key: Vec<u16> =
        format!(r"SYSTEM\CurrentControlSet\Enum\{class}\{hardware}\{instance}\Device Parameters")
            .encode_utf16()
            .chain([0])
            .collect();
    let value: Vec<u16> = "EDID".encode_utf16().chain([0]).collect();
    let mut len = 0u32;
    // SAFETY: NUL-terminated strings; a size query without a buffer.
    let sized = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_BINARY,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &raw mut len,
        )
    };
    if sized != ERROR_SUCCESS || len == 0 {
        return None;
    }
    let mut bytes = vec![0u8; len as usize];
    // SAFETY: `bytes` holds the `len` bytes asked for.
    let read = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_BINARY,
            std::ptr::null_mut(),
            bytes.as_mut_ptr().cast(),
            &raw mut len,
        )
    };
    (read == ERROR_SUCCESS).then(|| {
        bytes.truncate(len as usize);
        bytes
    })
}
