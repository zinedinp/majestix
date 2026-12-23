//! What the display, the OS and the compositor say about HDR and colour,
//! beside the swapchain's HDR metadata: the monitor's EDID, Windows' DXGI
//! output and advanced colour state, the compositor. A host reads it once
//! (at start, or when asked to look again), not per frame. The swapchain's
//! side (its formats and colour spaces) is each backend's presenter's.

use keinbonus::hdr::formats::MasteringDisplay;
use keinbonus::hdr::formats::edid::Edid;

pub use compositor::{CompositorColor, Transfer};

pub mod compositor;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(all(target_os = "linux", feature = "wayland"))]
mod wayland;
#[cfg(windows)]
mod windows;

/// A GPU that knows its LUID: each backend's, so [`gpu_for_monitor`] picks
/// among them.
pub trait HasLuid {
    /// The adapter's LUID as bytes (Vulkan's `deviceLUID`, DXGI's
    /// `AdapterLuid`, little-endian); `None` where the driver has none.
    fn luid(&self) -> Option<[u8; 8]>;
}

/// Everything known about the window's display.
#[derive(Debug, Clone, Default)]
pub struct DisplayInfo {
    /// The monitor's name (the OS's friendly name, else the EDID's).
    pub name: Option<String>,
    /// DXGI's description of the output (Windows).
    pub output: Option<Output>,
    /// Windows' advanced colour state.
    pub os: Option<OsColor>,
    pub compositor: Compositor,
    /// The compositor's description of the output (Wayland's
    /// `wp_color_management_v1`).
    pub compositor_color: Option<CompositorColor>,
    /// The monitor's EDID, its colour parts.
    pub edid: Option<Edid>,
    /// The mode the link carries now (Windows' `DisplayConfig`).
    pub mode: Option<Mode>,
    /// The panel's own mode: native resolution, its refresh there
    /// (Windows' `DisplayConfig`). What exclusive or borderless
    /// fullscreen should ask for.
    pub preferred: Option<Mode>,
    /// The LUID of the GPU that scans the monitor out, as Vulkan's
    /// `deviceLUID` bytes (Windows, through DXGI): [`DisplayInfo::gpu`].
    pub adapter_luid: Option<[u8; 8]>,
    /// Whether Windows reserves the monitor for one use (Windows 11).
    pub specialization: Option<Specialization>,
}

/// A video mode: the signal's active pixels and its vertical refresh.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Mode {
    pub width: u32,
    pub height: u32,
    /// Hz; on a variable refresh link, its top.
    pub refresh: f64,
}

impl Mode {
    /// One refresh period; `None` for a refresh of 0 (unknown).
    #[must_use]
    pub fn frame_time(self) -> Option<std::time::Duration> {
        (self.refresh > 0.0).then(|| std::time::Duration::from_secs_f64(1.0 / self.refresh))
    }
}

/// `DISPLAYCONFIG_GET_MONITOR_SPECIALIZATION`'s bits: a monitor Windows
/// sets aside for one purpose (a headset, a specialized display), which
/// the desktop does not use and a host should not pick by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Specialization(pub u32);

impl Specialization {
    /// The monitor is specialized now.
    #[must_use]
    pub const fn enabled(self) -> bool {
        self.0 & 1 != 0
    }

    /// The monitor can be specialized.
    #[must_use]
    pub const fn available_for_monitor(self) -> bool {
        self.0 & 2 != 0
    }

    /// The system can specialize monitors.
    #[must_use]
    pub const fn available_for_system(self) -> bool {
        self.0 & 4 != 0
    }
}

/// `IDXGIOutput6::GetDesc1`, decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Output {
    /// The OS composes the output in HDR (PQ, BT.2020).
    pub hdr: bool,
    pub bits_per_color: u32,
    /// Primaries, peak and black.
    pub mastering: MasteringDisplay,
    /// cd/m² the whole screen can hold.
    pub max_full_frame: f64,
}

/// `DisplayConfigGetDeviceInfo`'s advanced colour info and SDR white level.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OsColor {
    pub advanced: AdvancedColor,
    /// Bits per channel of the link to the display.
    pub bits_per_channel: u32,
    /// The "SDR content brightness" slider, cd/m².
    pub sdr_white: Option<f64>,
}

/// `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO`'s bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AdvancedColor(pub u32);

impl AdvancedColor {
    /// The display can show advanced colour (HDR or wide gamut).
    #[must_use]
    pub const fn supported(self) -> bool {
        self.0 & 1 != 0
    }

    /// The OS shows it so now (Windows' "Use HDR").
    #[must_use]
    pub const fn enabled(self) -> bool {
        self.0 & 2 != 0
    }

    /// Wide colour gamut forced on (an SDR wide-gamut panel).
    #[must_use]
    pub const fn wide_color_enforced(self) -> bool {
        self.0 & 4 != 0
    }

    /// Advanced colour turned off by policy.
    #[must_use]
    pub const fn force_disabled(self) -> bool {
        self.0 & 8 != 0
    }
}

/// Who composes the window onto the screen.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Compositor {
    /// Windows' Desktop Window Manager.
    Dwm,
    /// A Wayland compositor, by `XDG_CURRENT_DESKTOP` when set.
    Wayland(Option<String>),
    /// An X11 session (a compositing manager or none).
    X11(Option<String>),
    /// macOS's `WindowServer`.
    Quartz,
    #[default]
    Unknown,
}

impl Compositor {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Dwm => "DWM".to_owned(),
            Self::Wayland(name) => name
                .as_deref()
                .map_or("Wayland".to_owned(), |n| format!("Wayland ({n})")),
            Self::X11(name) => name
                .as_deref()
                .map_or("X11".to_owned(), |n| format!("X11 ({n})")),
            Self::Quartz => "Quartz".to_owned(),
            Self::Unknown => "unknown".to_owned(),
        }
    }
}

/// Which monitor to ask about, as the windowing library names it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MonitorId {
    /// `HMONITOR` (Windows).
    pub hmonitor: Option<isize>,
    /// The OS's name for it: the GDI device name on Windows
    /// (`\\.\DISPLAY1`), the connector on Linux (`DP-1`).
    pub name: Option<String>,
}

/// Reads what the platform says about `monitor`.
#[must_use]
pub fn query(monitor: &MonitorId) -> DisplayInfo {
    let mut info = DisplayInfo {
        compositor: compositor(),
        ..DisplayInfo::default()
    };
    #[cfg(windows)]
    windows::query(monitor, &mut info);
    #[cfg(target_os = "linux")]
    {
        linux::query(monitor.name.as_deref(), &mut info);
        #[cfg(feature = "wayland")]
        if matches!(info.compositor, Compositor::Wayland(_)) {
            info.compositor_color = wayland::query(monitor.name.as_deref());
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = monitor;
    if info.name.is_none() {
        info.name = info.edid.as_ref().and_then(|e| e.name.clone());
    }
    info
}

/// The LUID of the GPU that scans out `monitor` (Windows, through DXGI);
/// `None` elsewhere, or when DXGI doesn't know the monitor. [`query`]
/// gives it too ([`DisplayInfo::adapter_luid`]), from the same walk.
#[must_use]
pub fn adapter_luid(monitor: &MonitorId) -> Option<[u8; 8]> {
    #[cfg(windows)]
    {
        monitor.hmonitor.and_then(windows::adapter_luid)
    }
    #[cfg(not(windows))]
    {
        let _ = monitor;
        None
    }
}

/// Which of `gpus` drives `monitor`: the one whose LUID is the monitor's
/// adapter's. Two identical cards rank alike and both present to any
/// window (Windows copies across adapters), so this is what puts a window's
/// device on the GPU its monitor hangs off. `None` when no LUID matches
/// (not Windows, a Vulkan 1.0 driver, a monitor DXGI doesn't list): rank as
/// usual then.
#[must_use]
pub fn gpu_for_monitor<'a, G: HasLuid>(gpus: &'a [G], monitor: &MonitorId) -> Option<&'a G> {
    find_gpu(gpus, adapter_luid(monitor)?)
}

fn find_gpu<G: HasLuid>(gpus: &[G], luid: [u8; 8]) -> Option<&G> {
    gpus.iter().find(|g| g.luid() == Some(luid))
}

/// Tells a host when to [`query`] again: the outputs, their modes or
/// their HDR state changed (a monitor plugged in, "Use HDR" switched, a
/// new resolution). Cheap enough to ask once a frame.
///
/// Windows only (DXGI's `IDXGIFactory1::IsCurrent`): [`DisplayWatch::new`]
/// is `None` where the platform can't tell.
pub struct DisplayWatch {
    #[cfg(windows)]
    factory: windows::Watch,
}

impl DisplayWatch {
    /// A watch from now on; `None` where the platform can't tell.
    #[must_use]
    pub fn new() -> Option<Self> {
        #[cfg(windows)]
        {
            windows::Watch::new().map(|factory| Self { factory })
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Whether anything changed since the watch was made or last said so;
    /// once `true`, it watches from now on.
    pub fn changed(&mut self) -> bool {
        #[cfg(windows)]
        {
            self.factory.changed()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
}

fn compositor() -> Compositor {
    if cfg!(windows) {
        return Compositor::Dwm;
    }
    if cfg!(target_os = "macos") {
        return Compositor::Quartz;
    }
    let desktop = std::env::var("XDG_CURRENT_DESKTOP")
        .ok()
        .filter(|d| !d.is_empty());
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        Compositor::Wayland(desktop)
    } else if std::env::var_os("DISPLAY").is_some() {
        Compositor::X11(desktop)
    } else {
        Compositor::Unknown
    }
}

impl DisplayInfo {
    /// The display's peak, cd/m²: DXGI's, else the compositor's target,
    /// else the EDID's desired content max.
    #[must_use]
    pub fn peak(&self) -> Option<f64> {
        let positive = |p: &f64| *p > 0.0;
        self.output
            .map(|o| o.mastering.max_luminance)
            .filter(positive)
            .or_else(|| {
                self.compositor_hdr()?
                    .target
                    .map(|t| t.max_luminance)
                    .filter(positive)
            })
            .or_else(|| self.edid.as_ref()?.hdr?.max_luminance)
    }

    /// Where the OS or compositor puts SDR white in HDR, cd/m².
    #[must_use]
    pub fn sdr_white(&self) -> Option<f64> {
        self.os
            .and_then(|o| o.sdr_white)
            .or_else(|| self.compositor_hdr()?.reference_white.filter(|&w| w > 0.0))
    }

    /// Whether the OS shows the display in HDR now; `None` where it can't be told.
    #[must_use]
    pub fn hdr_on(&self) -> Option<bool> {
        self.output
            .map(|o| o.hdr)
            .or_else(|| self.os.map(|o| o.advanced.enabled()))
            .or_else(|| Some(self.compositor_color.as_ref()?.transfer?.is_hdr()))
    }

    /// The compositor's description while it shows the output in HDR (an
    /// SDR output's target is its SDR range, no peak to map to).
    fn compositor_hdr(&self) -> Option<&CompositorColor> {
        self.compositor_color
            .as_ref()
            .filter(|c| c.transfer.is_some_and(Transfer::is_hdr))
    }

    /// Which of `gpus` scans the monitor out, by [`adapter_luid`](Self::adapter_luid):
    /// [`gpu_for_monitor`] without asking DXGI again.
    #[must_use]
    pub fn gpu<'a, G: HasLuid>(&self, gpus: &'a [G]) -> Option<&'a G> {
        find_gpu(gpus, self.adapter_luid?)
    }

    /// The VESA `DisplayHDR` tier the peak would reach, a hint only (the
    /// certification tests far more than the peak).
    #[must_use]
    pub fn display_hdr_hint(&self) -> Option<u32> {
        let peak = self.peak()?;
        [1400, 1000, 600, 500, 400]
            .into_iter()
            .find(|&tier| peak >= f64::from(tier))
    }

    /// One line per fact, for the log and the HDR screen.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "display: {} via {}",
            self.name.as_deref().unwrap_or("unknown"),
            self.compositor.label()
        )];
        if let Some(o) = self.output {
            lines.push(format!(
                "dxgi: hdr {}, {} bits, peak {:.0} cd/m2 ({:.0} full frame), black {:.4}",
                o.hdr,
                o.bits_per_color,
                o.mastering.max_luminance,
                o.max_full_frame,
                o.mastering.min_luminance
            ));
        }
        if let Some(os) = self.os {
            lines.push(format!(
                "os: advanced colour supported {}, on {}, wide gamut forced {}, {} bits, sdr white {}",
                os.advanced.supported(),
                os.advanced.enabled(),
                os.advanced.wide_color_enforced(),
                os.bits_per_channel,
                os.sdr_white.map_or("unknown".to_owned(), |w| format!("{w:.0} cd/m2"))
            ));
        }
        let mode = |m: Mode| format!("{}x{} at {:.3} Hz", m.width, m.height, m.refresh);
        match (self.mode, self.preferred) {
            (None, None) => {}
            (now, native) => lines.push(format!(
                "mode: {}, native {}",
                now.map_or("unknown".to_owned(), mode),
                native.map_or("unknown".to_owned(), mode)
            )),
        }
        if let Some(s) = self.specialization {
            lines.push(format!(
                "specialization: on {}, monitor can {}, system can {}",
                s.enabled(),
                s.available_for_monitor(),
                s.available_for_system()
            ));
        }
        if let Some(c) = &self.compositor_color {
            lines.push(c.line());
        }
        if let Some(e) = &self.edid {
            let hdr = e.hdr.map_or("no HDR block".to_owned(), |h| {
                format!(
                    "pq {} hlg {}, max {} frame average {} min {}",
                    h.eotfs.pq(),
                    h.eotfs.hlg(),
                    nits(h.max_luminance),
                    nits(h.max_frame_average),
                    nits(h.min_luminance)
                )
            });
            lines.push(format!(
                "edid: {}{:04X}, {} bits, {hdr}, bt2020 {}, dci-p3 {}, hdr10+ {}, dolby vision {}",
                String::from_utf8_lossy(&e.manufacturer),
                e.product,
                e.bits_per_color.map_or("?".to_owned(), |b| b.to_string()),
                e.colorimetry.bt2020_rgb,
                e.colorimetry.dci_p3,
                e.hdr10_plus,
                e.dolby_vision
            ));
        }
        lines
    }
}

fn nits(v: Option<f64>) -> String {
    v.map_or("?".to_owned(), |v| format!("{v:.1}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Gpu(Option<[u8; 8]>);
    impl HasLuid for Gpu {
        fn luid(&self) -> Option<[u8; 8]> {
            self.0
        }
    }

    #[test]
    fn the_peak_falls_back_to_the_edid_and_names_a_tier() {
        let mut info = DisplayInfo::default();
        assert_eq!((info.peak(), info.display_hdr_hint()), (None, None));
        info.edid = Some(Edid {
            hdr: Some(keinbonus::hdr::formats::edid::HdrStatic {
                max_luminance: Some(650.0),
                ..Default::default()
            }),
            ..Edid::default()
        });
        assert_eq!(
            (info.peak(), info.display_hdr_hint()),
            (Some(650.0), Some(600))
        );
        info.output = Some(Output {
            hdr: true,
            bits_per_color: 10,
            mastering: MasteringDisplay {
                max_luminance: 1499.0,
                ..Default::default()
            },
            max_full_frame: 800.0,
        });
        assert_eq!(
            (info.peak(), info.display_hdr_hint(), info.hdr_on()),
            (Some(1499.0), Some(1400), Some(true))
        );
        let os = AdvancedColor(0b0011);
        assert!(
            os.supported() && os.enabled() && !os.wide_color_enforced() && !os.force_disabled()
        );
        assert!(info.lines().iter().any(|l| l.starts_with("dxgi: hdr true")));
    }

    #[test]
    fn modes_and_specialization_read_and_print() {
        let mode = Mode {
            width: 3840,
            height: 2160,
            refresh: 120.0,
        };
        assert_eq!(
            mode.frame_time(),
            Some(std::time::Duration::from_secs_f64(1.0 / 120.0))
        );
        assert_eq!(Mode::default().frame_time(), None);
        let s = Specialization(0b110);
        assert!(!s.enabled() && s.available_for_monitor() && s.available_for_system());
        let info = DisplayInfo {
            mode: Some(mode),
            specialization: Some(s),
            ..DisplayInfo::default()
        };
        let lines = info.lines();
        assert!(lines.contains(&"mode: 3840x2160 at 120.000 Hz, native unknown".to_owned()));
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("specialization: on false"))
        );
        let gpus = [Gpu(None), Gpu(Some([1; 8])), Gpu(Some([2; 8]))];
        assert!(info.gpu(&gpus).is_none());
        let on = DisplayInfo {
            adapter_luid: Some([2; 8]),
            ..DisplayInfo::default()
        };
        assert!(on.gpu(&gpus).is_some_and(|g| g.0 == Some([2; 8])));
    }

    #[test]
    fn a_wayland_compositor_in_hdr_gives_peak_and_white() {
        let mut collect = compositor::Collect::default();
        collect.color.transfer = Some(Transfer::Pq);
        collect.color.primaries = compositor::named_primaries(6);
        collect.luminances(50, 10_000, 203);
        collect.target_luminance(2, 800);
        let mut info = DisplayInfo {
            compositor: Compositor::Wayland(Some("KDE".to_owned())),
            compositor_color: Some(collect.finish()),
            ..DisplayInfo::default()
        };
        assert_eq!(
            (info.peak(), info.sdr_white(), info.hdr_on()),
            (Some(800.0), Some(203.0), Some(true))
        );
        assert!(
            info.lines()
                .iter()
                .any(|l| l.starts_with("compositor: PQ, white 203"))
        );
        if let Some(c) = &mut info.compositor_color {
            c.transfer = Some(Transfer::Gamma22);
        }
        assert_eq!(
            (info.peak(), info.sdr_white(), info.hdr_on()),
            (None, None, Some(false))
        );
    }
}
