//! The factory and its adapters.

use numerobis::directx::modern::color::space;
use numerobis::directx::modern::dxgi::{self as facts, AdapterDesc1, SegmentGroup, VideoMemory};
use windows::Win32::Foundation::{HWND, LUID};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_FEATURE_PRESENT_ALLOW_TEARING, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    DXGI_MEMORY_SEGMENT_GROUP, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1, IDXGIAdapter3,
    IDXGIDevice, IDXGIFactory4, IDXGIFactory5, IDXGIFactory6, IDXGIOutput6,
};
use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::core::Interface as _;

use crate::{Error, Result};

/// DXGI's entry point (`IDXGIFactory4`: Windows 10).
#[derive(Debug, Clone)]
pub struct Factory {
    raw: IDXGIFactory4,
    tearing: bool,
}

// SAFETY: DXGI's factory and adapters are free-threaded.
unsafe impl Send for Factory {}
// SAFETY: as above.
unsafe impl Sync for Factory {}

impl Factory {
    /// `debug`: with DXGI's debug layer, where it is installed.
    ///
    /// # Errors
    ///
    /// Before Windows 10.
    pub fn new(debug: bool) -> Result<Self> {
        let make = |flags| {
            // SAFETY: a plain call.
            unsafe { CreateDXGIFactory2::<IDXGIFactory4>(flags) }
        };
        let raw = if debug {
            make(DXGI_CREATE_FACTORY_DEBUG).or_else(|_| make(DXGI_CREATE_FACTORY_FLAGS(0)))
        } else {
            make(DXGI_CREATE_FACTORY_FLAGS(0))
        }
        .map_err(Error::of("CreateDXGIFactory2"))?;
        Ok(Self {
            tearing: allows_tearing(&raw),
            raw,
        })
    }

    /// Presenting without waiting for vertical blank may tear
    /// (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`: variable refresh).
    #[must_use]
    pub const fn tearing(&self) -> bool {
        self.tearing
    }

    /// The adapters, in Windows' order by performance (as the user set it
    /// per program, from Windows 10 1803), software ones last.
    #[must_use]
    pub fn adapters(&self) -> Vec<Adapter> {
        let ranked = self.raw.cast::<IDXGIFactory6>().ok();
        let mut found: Vec<Adapter> = (0..)
            .map_while(|i| {
                // SAFETY: plain queries; they fail past the last adapter.
                unsafe {
                    match &ranked {
                        Some(f) => {
                            f.EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                        }
                        None => self.raw.EnumAdapters1(i),
                    }
                }
                .ok()
            })
            .filter_map(|raw| Adapter::new(raw).ok())
            .collect();
        found.sort_by_key(|a| a.info.software);
        found
    }

    /// The adapter with `luid`, as Vulkan's `deviceLUID` has its bytes.
    ///
    /// # Errors
    ///
    /// When there is none.
    pub fn by_luid(&self, luid: [u8; 8]) -> Result<Adapter> {
        let id = i64::from_le_bytes(luid);
        let luid = LUID {
            LowPart: u32::try_from(id & 0xFFFF_FFFF).unwrap_or(0),
            HighPart: i32::try_from(id >> 32).unwrap_or(0),
        };
        // SAFETY: a plain query.
        let raw = unsafe { self.raw.EnumAdapterByLuid::<IDXGIAdapter1>(luid) };
        Adapter::new(raw.map_err(Error::of("EnumAdapterByLuid"))?)
    }

    /// WARP, Microsoft's software rasterizer.
    ///
    /// # Errors
    ///
    /// When Windows has none.
    pub fn warp(&self) -> Result<Adapter> {
        // SAFETY: a plain query.
        let raw = unsafe { self.raw.EnumWarpAdapter::<IDXGIAdapter1>() };
        Adapter::new(raw.map_err(Error::of("EnumWarpAdapter"))?)
    }

    /// No adapter came or went since it was made; otherwise make a new one.
    #[must_use]
    pub fn is_current(&self) -> bool {
        // SAFETY: a plain query.
        unsafe { self.raw.IsCurrent() }.as_bool()
    }

    #[must_use]
    pub const fn raw(&self) -> &IDXGIFactory4 {
        &self.raw
    }
}

/// Whether Windows shows the monitor the window `hwnd` is on in HDR now
/// (`IDXGIOutput6`); `None` where it doesn't say. A swap chain takes
/// HDR10 either way: on an SDR monitor Windows maps it down.
#[must_use]
pub fn display_hdr(hwnd: isize) -> Option<bool> {
    // SAFETY: plain queries; a window gone gives the primary monitor. A new
    // factory, as an old one keeps answering what was when it was made.
    unsafe {
        let window = HWND(hwnd as *mut core::ffi::c_void);
        let monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let output = (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .flat_map(|adapter| (0..).map_while(move |i| adapter.EnumOutputs(i).ok()))
            .find(|o| o.GetDesc().is_ok_and(|d| d.Monitor == monitor))?;
        let desc = output.cast::<IDXGIOutput6>().ok()?.GetDesc1().ok()?;
        Some(desc.ColorSpace.0.cast_unsigned() == space::RGB_FULL_G2084_NONE_P2020)
    }
}

/// Whether DXGI lets a windowed swap chain tear.
fn allows_tearing(factory: &IDXGIFactory4) -> bool {
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else {
        return false;
    };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized buffer, which this feature takes.
    let checked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            std::ptr::from_mut(&mut allowed).cast(),
            4,
        )
    };
    checked.is_ok() && allowed.as_bool()
}

/// One GPU as DXGI has it.
#[derive(Debug, Clone)]
pub struct Adapter {
    raw: IDXGIAdapter1,
    info: facts::Adapter,
}

// SAFETY: as for `Factory`.
unsafe impl Send for Adapter {}
// SAFETY: as above.
unsafe impl Sync for Adapter {}

impl Adapter {
    /// Reads what `raw` says about itself.
    ///
    /// # Errors
    ///
    /// When it doesn't answer.
    pub fn new(raw: IDXGIAdapter1) -> Result<Self> {
        const {
            assert!(size_of::<DXGI_ADAPTER_DESC1>() == size_of::<AdapterDesc1>());
        }
        // SAFETY: a plain query.
        let desc = unsafe { raw.GetDesc1() }.map_err(Error::of("GetDesc1"))?;
        // SAFETY: both are `DXGI_ADAPTER_DESC1`, plain numbers.
        let desc: AdapterDesc1 = unsafe { std::mem::transmute_copy(&desc) };
        Ok(Self {
            info: facts::Adapter::from_desc1(&desc),
            raw,
        })
    }

    #[must_use]
    pub const fn info(&self) -> &facts::Adapter {
        &self.info
    }

    /// Its LUID, as Vulkan's `deviceLUID` has the bytes.
    #[must_use]
    pub const fn luid(&self) -> [u8; 8] {
        self.info.luid.to_le_bytes()
    }

    /// The driver's version as Windows numbers it (`32.0.15.6094`).
    #[must_use]
    pub fn driver_version(&self) -> Option<[u16; 4]> {
        // SAFETY: a plain query.
        let version = unsafe { self.raw.CheckInterfaceSupport(&IDXGIDevice::IID) };
        let v = version.ok()?.cast_unsigned();
        let part = |shift: u32| u16::try_from(v >> shift & 0xFFFF).unwrap_or(0);
        Some([part(48), part(32), part(16), part(0)])
    }

    /// The OS's budget for this process and its usage; `None` before
    /// Windows 10. Changes while the program runs.
    #[must_use]
    pub fn video_memory(&self, group: SegmentGroup) -> Option<VideoMemory> {
        let adapter = self.raw.cast::<IDXGIAdapter3>().ok()?;
        let mut out = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let group = DXGI_MEMORY_SEGMENT_GROUP(group as i32);
        // SAFETY: the struct this query fills; node 0.
        unsafe { adapter.QueryVideoMemoryInfo(0, group, &raw mut out) }.ok()?;
        Some(VideoMemory {
            budget: out.Budget,
            current_usage: out.CurrentUsage,
            available_for_reservation: out.AvailableForReservation,
            current_reservation: out.CurrentReservation,
        })
    }

    #[must_use]
    pub const fn raw(&self) -> &IDXGIAdapter1 {
        &self.raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_is_always_there_and_found_again() {
        let factory = Factory::new(false).expect("Windows 10");
        let warp = factory.warp().expect("part of Windows");
        assert!(warp.info().software);
        for adapter in factory.adapters() {
            println!("{}", adapter.info().describe());
            let again = factory.by_luid(adapter.luid()).expect("listed");
            assert_eq!(again.info(), adapter.info());
            println!("driver {:?}", adapter.driver_version());
            let memory = adapter.video_memory(SegmentGroup::Local);
            assert!(memory.is_some_and(|m| m.budget > 0) || adapter.info().software);
        }
        assert!(factory.is_current());
    }
}
