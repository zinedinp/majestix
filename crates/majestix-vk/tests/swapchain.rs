//! A swapchain on a real (hidden) Win32 window: acquire, clear, present,
//! a recreate halfway, both routes (see `gpu.rs`).

#![cfg(windows)]
#![allow(clippy::too_many_lines, reason = "a test records a whole frame")]

mod common;

use std::ptr;
use std::sync::{Mutex, MutexGuard, PoisonError};

use common::{ERRORS, LEGACY, MODERN, gpu_with};
use majestix_core::backend;
use majestix_vk::ash::{self, vk};
use majestix_vk::numerobis::keinbonus::cicp::ColourPrimaries;
use majestix_vk::numerobis::keinbonus::hdr::formats::{ContentLight, Hdr10, MasteringDisplay};
use majestix_vk::numerobis::vulkan::Capability as Cap;
use majestix_vk::numerobis::vulkan::swapchain::Extent;
use majestix_vk::present::surface_capabilities;
use majestix_vk::sync::barrier::{ImageBarrier, Scope};
use majestix_vk::{Barriers, Frames, PresentConfig, Presenter};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassW, WNDCLASSW, WS_OVERLAPPEDWINDOW,
};

/// One test at a time: an Intel driver (Arc, 101.9175) crashes or hangs now
/// and then when one thread makes a swapchain while another goes through DXGI.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A hidden 256 x 256 window of a class registered once.
fn window() -> (HWND, isize) {
    let class: Vec<u16> = "majestix-vk-test\0".encode_utf16().collect();
    // SAFETY: plain Win32 calls with valid, NUL-terminated strings.
    unsafe {
        let instance = GetModuleHandleW(ptr::null());
        let wc = WNDCLASSW {
            lpfnWndProc: Some(DefWindowProcW),
            hInstance: instance,
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        // Fails harmlessly when the class exists (a second test).
        RegisterClassW(&raw const wc);
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            class.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            256,
            256,
            ptr::null_mut(),
            ptr::null_mut(),
            instance,
            ptr::null(),
        );
        assert!(!hwnd.is_null(), "CreateWindowExW failed");
        (hwnd, instance as isize)
    }
}

#[test]
fn present_and_recreate() {
    let _serial = serial();
    // Both routes, each asking for HDR metadata too (taken where offered).
    let modern: Vec<Cap> = MODERN.iter().copied().chain([Cap::HdrMetadata]).collect();
    let legacy: Vec<Cap> = LEGACY.iter().copied().chain([Cap::HdrMetadata]).collect();
    for wanted in [&modern[..], &legacy[..]] {
        let Some(gpu) = gpu_with(wanted, true) else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let (hwnd, hinstance) = window();
        let win32 = ash::khr::win32_surface::Instance::new(&gpu.entry, &gpu.instance);
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance)
            .hwnd(hwnd as isize);
        // SAFETY: a live window of this process.
        let surface = unsafe { win32.create_win32_surface(&info, None) }.unwrap();
        let surface_fns = ash::khr::surface::Instance::new(&gpu.entry, &gpu.instance);
        let device = gpu.device();
        // SAFETY: plain queries of a live surface.
        let (supported, caps) = unsafe {
            (
                surface_fns
                    .get_physical_device_surface_support(device.physical(), gpu.family, surface)
                    .unwrap(),
                surface_fns
                    .get_physical_device_surface_capabilities(device.physical(), surface)
                    .unwrap(),
            )
        };
        assert!(supported, "the graphics family can't present to the window");
        let caps = surface_capabilities(&caps);
        assert!(caps.min_image_count >= 1);
        let mut frames = Frames::new(device, gpu.queue(), 2).unwrap();
        let config = PresentConfig {
            usage: vk::ImageUsageFlags::TRANSFER_DST,
            ..PresentConfig::default()
        };
        // SAFETY: the surface is of this instance, outlives the presenter
        // (destroyed below, after it), and the family presents to it; the
        // device has VK_KHR_swapchain.
        let mut presenter =
            unsafe { Presenter::new(device, &gpu.entry, surface, &frames, config) }.unwrap();
        // Before the first swapchain: kept for it, sent once it exists.
        let hdr10 = Hdr10 {
            mastering: MasteringDisplay {
                primaries: ColourPrimaries::Bt2020.chromaticities().unwrap(),
                max_luminance: 1000.0,
                min_luminance: 0.005,
            },
            content: ContentLight {
                max_cll: 1000,
                max_fall: 400,
            },
        };
        assert!(!presenter.set_hdr_metadata(Some(hdr10)));
        let window = Extent::new(256, 256);
        let mut shown = 0;
        let mut first_images = Vec::new();
        for n in 0..12 {
            if n == 6 {
                first_images = presenter.images().to_vec();
                presenter.invalidate();
            }
            let frame = frames.begin().unwrap();
            let Some(acquired) = presenter.acquire(&frame, window).unwrap() else {
                continue;
            };
            if n == 3 {
                eprintln!("hdr metadata: {}", presenter.hdr_metadata_supported());
                assert_eq!(
                    presenter.set_hdr_metadata(Some(hdr10)),
                    presenter.hdr_metadata_supported()
                );
            }
            assert!(
                presenter
                    .usage()
                    .contains(vk::ImageUsageFlags::TRANSFER_DST)
            );
            let mut rec = frame.record().unwrap();
            let write = Scope::new(
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    acquired.image,
                    Scope::new(
                        vk::PipelineStageFlags2::ALL_TRANSFER,
                        vk::AccessFlags2::NONE,
                    ),
                    write,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )],
                ..Barriers::default()
            });
            #[expect(clippy::cast_precision_loss, reason = "a frame count")]
            let shade = n as f32 / 12.0;
            rec.clear_color_image(
                acquired.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue {
                    float32: [shade, 0.3, 1.0 - shade, 1.0],
                },
                &[acquired.image.whole()],
            );
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    acquired.image,
                    write,
                    Scope::new(vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                )],
                ..Barriers::default()
            });
            let recorded = rec.finish().unwrap();
            if n % 2 == 0 {
                frame
                    .submit(
                        gpu.queue(),
                        [recorded],
                        &[(acquired.wait, vk::PipelineStageFlags::TRANSFER)],
                        &[acquired.signal],
                    )
                    .unwrap();
                presenter.present(gpu.queue(), acquired).unwrap();
            } else {
                // As a renderer generic over the backend does it.
                let textures = backend::Presenter::textures(&presenter);
                assert_eq!(
                    textures[acquired.index as usize],
                    backend::Acquired::texture(&acquired)
                );
                backend::Presenter::submit(&mut presenter, frame, recorded, &acquired).unwrap();
                backend::Presenter::show(&mut presenter, acquired).unwrap();
            }
            shown += 1;
        }
        assert!(shown >= 10, "only {shown} frames presented");
        assert_ne!(first_images, [] as [majestix_vk::Image; 0]);
        assert!(
            first_images.iter().all(|i| !device.is_live(i)),
            "images outlived their swapchain"
        );
        drop(presenter);
        drop(frames);
        // SAFETY: the presenter (and so its swapchains) is gone.
        unsafe { surface_fns.destroy_surface(surface, None) };
        // SAFETY: our window.
        unsafe { DestroyWindow(hwnd) };
        drop(gpu);
    }
    assert_eq!(
        ERRORS.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "validation errors"
    );
}

#[cfg(feature = "dxgi")]
#[test]
fn dynamic_hdr_through_dxgi() {
    use majestix_vk::numerobis::vulkan::swapchain::{Encoding, Output, Precision};
    use windows_sys::Win32::UI::WindowsAndMessaging::{SWP_NOMOVE, SWP_NOZORDER, SetWindowPos};
    let _serial = serial();
    let wanted: Vec<Cap> = MODERN
        .iter()
        .copied()
        .chain([
            Cap::HdrMetadata,
            Cap::TimelineSemaphore,
            Cap::ExternalMemoryWin32,
            Cap::ExternalSemaphoreWin32,
        ])
        .collect();
    let Some(gpu) = gpu_with(&wanted, true) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let (hwnd, hinstance) = window();
    let win32 = ash::khr::win32_surface::Instance::new(&gpu.entry, &gpu.instance);
    let info = vk::Win32SurfaceCreateInfoKHR::default()
        .hinstance(hinstance)
        .hwnd(hwnd as isize);
    // SAFETY: a live window of this process.
    let surface = unsafe { win32.create_win32_surface(&info, None) }.unwrap();
    let surface_fns = ash::khr::surface::Instance::new(&gpu.entry, &gpu.instance);
    let device = gpu.device();
    let mut frames = Frames::new(device, gpu.queue(), 2).unwrap();
    let config = PresentConfig {
        usage: vk::ImageUsageFlags::TRANSFER_DST,
        ..PresentConfig::default()
    };
    // HDR10 only through DXGI: the test instance has no
    // VK_EXT_swapchain_colorspace for Vulkan's.
    let dxgi = PresentConfig {
        outputs: vec![
            Output::Hdr10(Precision::Bits10),
            Output::Sdr(Encoding::Srgb),
        ],
        dynamic_hdr: true,
        ..config.clone()
    };
    let vulkan = config.clone();
    // SAFETY: as in `present_and_recreate`; the window outlives the presenter.
    let mut presenter = unsafe {
        let mut p = Presenter::new(device, &gpu.entry, surface, &frames, config).unwrap();
        p.set_dxgi_window(hwnd as isize, gpu.queue());
        p
    };
    let hdr10 = Hdr10 {
        mastering: MasteringDisplay {
            primaries: ColourPrimaries::Bt2020.chromaticities().unwrap(),
            max_luminance: 1000.0,
            min_luminance: 0.005,
        },
        content: ContentLight {
            max_cll: 1000,
            max_fall: 400,
        },
    };
    presenter.set_hdr_metadata(Some(hdr10));
    let mut shown = 0;
    let mut sizes = Vec::new();
    for n in 0..16 {
        // Vulkan's swapchain, then DXGI's, a resize (DXGI's made again),
        // then Vulkan's again.
        match n {
            4 => presenter.set_config(dxgi.clone()),
            // SAFETY: our window.
            8 => unsafe {
                SetWindowPos(
                    hwnd,
                    ptr::null_mut(),
                    0,
                    0,
                    200,
                    180,
                    SWP_NOMOVE | SWP_NOZORDER,
                );
            },
            12 => presenter.set_config(vulkan.clone()),
            _ => {}
        }
        let window = if n < 8 {
            Extent::new(256, 256)
        } else {
            Extent::new(200, 180)
        };
        let frame = frames.begin().unwrap();
        let Some(acquired) = presenter.acquire(&frame, window).unwrap() else {
            continue;
        };
        sizes.push((presenter.dynamic_hdr(), acquired.extent.width));
        if n == 5 {
            eprintln!(
                "dynamic hdr: {} ({:?}), {:?}",
                presenter.dynamic_hdr(),
                presenter.dynamic_hdr_error(),
                presenter.current()
            );
            // A T.35 header and nothing more: DXGI takes any payload.
            assert_eq!(
                presenter.set_hdr10_plus(&[0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04, 0x01]),
                presenter.dynamic_hdr()
            );
            assert!(
                !presenter.set_hdr10_plus(&[0; 73]),
                "longer than DXGI's 72 bytes"
            );
        }
        if presenter.dynamic_hdr() {
            assert_eq!(Some(acquired.extent), presenter.current().map(|c| c.0));
        }
        let mut rec = frame.record().unwrap();
        let write = Scope::new(
            vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        rec.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                acquired.image,
                Scope::new(
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::NONE,
                ),
                write,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )],
            ..Barriers::default()
        });
        rec.clear_color_image(
            acquired.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue {
                float32: [0.6, 0.6, 0.6, 1.0],
            },
            &[acquired.image.whole()],
        );
        rec.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                acquired.image,
                write,
                Scope::new(vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            )],
            ..Barriers::default()
        });
        let recorded = rec.finish().unwrap();
        frame
            .submit(
                gpu.queue(),
                [recorded],
                &[(acquired.wait, vk::PipelineStageFlags::TRANSFER)],
                &[acquired.signal],
            )
            .unwrap();
        presenter.present(gpu.queue(), acquired).unwrap();
        shown += 1;
    }
    eprintln!(
        "dynamic hdr, width per frame: {sizes:?} ({:?})",
        presenter.dynamic_hdr_error()
    );
    assert!(shown >= 14, "only {shown} frames presented");
    assert!(
        !sizes[0].0 && !sizes[15].0,
        "Vulkan's swapchain first and last"
    );
    if presenter.dynamic_hdr_error().is_none() && sizes[5].0 {
        assert!(
            sizes[4..12].iter().all(|s| s.0),
            "DXGI's from the config on"
        );
        assert!(sizes[7].1 > sizes[8].1, "made again for the smaller window");
    }
    drop(presenter);
    drop(frames);
    // SAFETY: the presenter (and so its swapchains) is gone.
    unsafe { surface_fns.destroy_surface(surface, None) };
    // SAFETY: our window.
    unsafe { DestroyWindow(hwnd) };
    drop(gpu);
    assert_eq!(
        ERRORS.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "validation errors"
    );
}
