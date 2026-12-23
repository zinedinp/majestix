//! A window's flip-model swap chain.

use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};
use std::time::Duration;

use numerobis::directx::modern::color::{HdrMetadataHdr10, metadata_type};
use numerobis::directx::modern::swapchain::{
    After, SwapFormat, after, buffer_count, flag, formats, present_mode,
};
use numerobis::keinbonus::hdr::formats::Hdr10;
use numerobis::present::{Extent, Output, Pacing, PresentMode};
use windows::Win32::Foundation::{HANDLE, HWND, WAIT_OBJECT_0};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_UNSUPPORTED, DXGI_HDR_METADATA_TYPE, DXGI_HDR_METADATA_TYPE_NONE,
    DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIOutput, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::Win32::System::Threading::WaitForSingleObjectEx;
use windows::core::{IUnknown, Interface as _};

use crate::{Error, Factory, Result};

/// What a [`Swapchain`] is made for.
#[derive(Debug, Clone, Copy)]
pub struct Desc<'a> {
    /// The outputs to try in order, each with a format ([`candidates`]);
    /// the first one the display takes.
    pub outputs: &'a [(Output, SwapFormat)],
    pub extent: Extent,
    /// Frames recorded ahead: one more buffer than that.
    pub in_flight: u32,
    pub pacing: Pacing,
    /// Instead of `pacing`'s order, where DXGI has it.
    pub mode: Option<PresentMode>,
    /// Frames queued for the display at most ([`Swapchain::wait`] waits
    /// for room).
    pub latency: u32,
}

/// `outputs` with every format DXGI has for each, best first.
#[must_use]
pub fn candidates(outputs: &[Output]) -> Vec<(Output, SwapFormat)> {
    outputs
        .iter()
        .flat_map(|&o| formats(o).iter().map(move |&f| (o, f)))
        .collect()
}

/// A flip-model swap chain. Alt+Enter is left to the program: DXGI's own
/// switch would change the mode behind the renderer's back.
#[derive(Debug)]
pub struct Swapchain {
    raw: IDXGISwapChain3,
    /// For HDR metadata (Windows 10 1703).
    hdr: Option<IDXGISwapChain4>,
    /// Signalled when the display has room for another frame.
    waitable: Option<OwnedHandle>,
    flags: DXGI_SWAP_CHAIN_FLAG,
    tearing: bool,
    buffers: u32,
    extent: Extent,
    output: Output,
    format: SwapFormat,
    mode: PresentMode,
}

// SAFETY: DXGI's swap chains may be called from any thread, one at a time.
unsafe impl Send for Swapchain {}

const NO_OUTPUT: &str = "the display takes none of the outputs asked for";

impl Swapchain {
    /// A swap chain for the window `hwnd`. `device`: the direct command
    /// queue that draws into it (Direct3D 12), or the device (Direct3D 11).
    ///
    /// # Errors
    ///
    /// What DXGI refused, or that no output of `desc` is shown.
    ///
    /// # Safety
    ///
    /// `hwnd` is a live window of this process that outlives the swap chain
    /// and has no other one, of any API.
    pub unsafe fn new(
        factory: &Factory,
        device: &IUnknown,
        hwnd: isize,
        desc: &Desc<'_>,
    ) -> Result<Self> {
        let &(output, format) = desc.outputs.first().ok_or_else(no_output)?;
        let mut flags = flag::FRAME_LATENCY_WAITABLE_OBJECT;
        if factory.tearing() {
            flags |= flag::ALLOW_TEARING;
        }
        let buffers = buffer_count(desc.in_flight);
        let info = DXGI_SWAP_CHAIN_DESC1 {
            Width: desc.extent.width,
            Height: desc.extent.height,
            Format: dxgi(format),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: buffers,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: flags,
            ..Default::default()
        };
        let window = HWND(hwnd as *mut core::ffi::c_void);
        // SAFETY: a live window (the caller's promise) and device, a
        // complete description.
        let raw = unsafe {
            factory.raw().CreateSwapChainForHwnd(
                device,
                window,
                &raw const info,
                None,
                None::<&IDXGIOutput>,
            )
        }
        .and_then(|s| s.cast::<IDXGISwapChain3>())
        .map_err(Error::of("CreateSwapChainForHwnd"))?;
        // SAFETY: the live window and swap chain; the waitable handle is
        // the caller's to close, which `OwnedHandle` does.
        let waitable = unsafe {
            let _ = factory
                .raw()
                .MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER);
            let _ = raw.SetMaximumFrameLatency(desc.latency.clamp(1, 16));
            let handle = raw.GetFrameLatencyWaitableObject();
            (!handle.is_invalid()).then(|| OwnedHandle::from_raw_handle(handle.0))
        };
        let mut chain = Self {
            hdr: raw.cast().ok(),
            raw,
            waitable,
            flags: DXGI_SWAP_CHAIN_FLAG(flags.cast_signed()),
            tearing: factory.tearing(),
            buffers,
            extent: desc.extent,
            output,
            format,
            mode: present_mode(desc.pacing, desc.mode, factory.tearing()),
        };
        chain.choose(desc.outputs)?;
        Ok(chain)
    }

    /// New buffers in `extent`, for the first of `outputs` the display
    /// takes now (the window may have moved to another one, or HDR been
    /// switched).
    ///
    /// # Errors
    ///
    /// What DXGI refused: a buffer still held, a lost device.
    pub fn resize(&mut self, extent: Extent, outputs: &[(Output, SwapFormat)]) -> Result<()> {
        let &(_, format) = outputs.first().ok_or_else(no_output)?;
        self.extent = extent;
        self.set_buffers(format)?;
        self.choose(outputs)
    }

    fn set_buffers(&mut self, format: SwapFormat) -> Result<()> {
        let Extent { width, height } = self.extent;
        // SAFETY: DXGI fails the call while a buffer is referenced.
        unsafe {
            self.raw
                .ResizeBuffers(self.buffers, width, height, dxgi(format), self.flags)
        }
        .map_err(Error::of("ResizeBuffers"))?;
        self.format = format;
        Ok(())
    }

    /// Sets the first of `outputs` the display presents. What it takes
    /// depends on the buffers' format, so they follow the candidates.
    fn choose(&mut self, outputs: &[(Output, SwapFormat)]) -> Result<()> {
        for &(output, format) in outputs {
            if format.buffer != self.format.buffer {
                self.set_buffers(format)?;
            }
            let space = DXGI_COLOR_SPACE_TYPE(format.color_space.cast_signed());
            // SAFETY: plain calls on the live swap chain.
            let set = unsafe {
                let support = self.raw.CheckColorSpaceSupport(space).unwrap_or(0);
                let present = DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0;
                support & present.cast_unsigned() != 0 && self.raw.SetColorSpace1(space).is_ok()
            };
            if set {
                (self.output, self.format) = (output, format);
                return Ok(());
            }
        }
        Err(no_output())
    }

    /// Changes how frames meet the display, from the next present on.
    pub fn set_pacing(&mut self, pacing: Pacing, mode: Option<PresentMode>) {
        self.mode = present_mode(pacing, mode, self.tearing);
    }

    /// Waits until the display has room for another frame, `timeout` at
    /// most. Before recording a frame, so its input is as fresh as can be.
    /// Whether there was room in time.
    #[must_use]
    pub fn wait(&self, timeout: Duration) -> bool {
        let Some(handle) = &self.waitable else {
            return true;
        };
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX - 1);
        // SAFETY: the swap chain's own live waitable object.
        unsafe { WaitForSingleObjectEx(HANDLE(handle.as_raw_handle()), ms, true) == WAIT_OBJECT_0 }
    }

    /// The buffer the next present shows.
    #[must_use]
    pub fn current(&self) -> u32 {
        // SAFETY: a plain query.
        unsafe { self.raw.GetCurrentBackBufferIndex() }
    }

    /// Buffer `index` (`ID3D12Resource`, `ID3D11Texture2D`), to be let go
    /// before [`resize`](Self::resize).
    ///
    /// # Errors
    ///
    /// For an index past [`len`](Self::len), or another API's type.
    pub fn buffer<T: windows::core::Interface>(&self, index: u32) -> Result<T> {
        // SAFETY: the interface is `T`'s.
        unsafe { self.raw.GetBuffer(index) }.map_err(Error::of("GetBuffer"))
    }

    /// Shows the current buffer.
    #[must_use]
    pub fn present(&self) -> After {
        let how = self.mode.how();
        // SAFETY: the flags match the interval (`how`) and the swap
        // chain's own (the mode was chosen by `tearing`).
        let hr = unsafe { self.raw.Present(how.interval, DXGI_PRESENT(how.flags)) };
        after(hr.0.cast_unsigned())
    }

    /// Tells the display how the content was mastered (HDR10).
    ///
    /// # Errors
    ///
    /// Before Windows 10 1703, or when DXGI refuses it.
    pub fn set_hdr10(&self, hdr: Option<&Hdr10>) -> Result<()> {
        let Some(hdr) = hdr else {
            return self.set_metadata(DXGI_HDR_METADATA_TYPE_NONE, None);
        };
        let m = HdrMetadataHdr10::from(hdr);
        // SAFETY: plain numbers without padding.
        let bytes = unsafe {
            std::slice::from_raw_parts((&raw const m).cast::<u8>(), size_of::<HdrMetadataHdr10>())
        };
        self.set_metadata(kind(metadata_type::HDR10), Some(bytes))
    }

    /// HDR10+'s metadata for the next present
    /// (`DXGI_HDR_METADATA_HDR10PLUS`).
    ///
    /// # Errors
    ///
    /// As [`set_hdr10`](Self::set_hdr10).
    pub fn set_hdr10_plus(&self, data: &[u8; 72]) -> Result<()> {
        self.set_metadata(kind(metadata_type::HDR10PLUS), Some(data))
    }

    fn set_metadata(&self, kind: DXGI_HDR_METADATA_TYPE, bytes: Option<&[u8]>) -> Result<()> {
        let chain = self.hdr.as_ref().ok_or_else(|| Error {
            what: "IDXGISwapChain4",
            source: DXGI_ERROR_UNSUPPORTED.into(),
        })?;
        // SAFETY: the struct `kind` names, or none.
        unsafe { chain.SetHDRMetaData(kind, bytes) }.map_err(Error::of("SetHDRMetaData"))
    }

    /// The number of buffers.
    #[must_use]
    #[expect(clippy::len_without_is_empty, reason = "never empty")]
    pub const fn len(&self) -> u32 {
        self.buffers
    }

    #[must_use]
    pub const fn extent(&self) -> Extent {
        self.extent
    }

    /// What the shaders write, and the buffers' format for it.
    #[must_use]
    pub const fn output(&self) -> (Output, SwapFormat) {
        (self.output, self.format)
    }

    #[must_use]
    pub const fn mode(&self) -> PresentMode {
        self.mode
    }

    #[must_use]
    pub const fn raw(&self) -> &IDXGISwapChain3 {
        &self.raw
    }
}

const fn kind(value: u32) -> DXGI_HDR_METADATA_TYPE {
    DXGI_HDR_METADATA_TYPE(value.cast_signed())
}

const fn dxgi(format: SwapFormat) -> DXGI_FORMAT {
    DXGI_FORMAT(format.buffer.cast_signed())
}

fn no_output() -> Error {
    Error {
        what: NO_OUTPUT,
        source: DXGI_ERROR_UNSUPPORTED.into(),
    }
}
