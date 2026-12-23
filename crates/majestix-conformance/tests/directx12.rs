//! The cases on Direct3D 12: the card and WARP, each with every path and
//! as the floor of feature level `11_0`, and on a device the host made,
//! under the debug layer where it is installed; with
//! `MAJESTIX_GPU_VALIDATION` set also under its slow checks of what shaders
//! do. Elsewhere than on Windows,
//! or without a driver: skipped.

#[cfg(windows)]
mod cases;

#[cfg(windows)]
#[path = "../../majestix-dx12/tests/common/mod.rs"]
mod common;

#[cfg(not(windows))]
fn main() {
    println!("no Direct3D 12: skipped");
}

#[cfg(windows)]
fn main() {
    windows::main();
}

#[cfg(windows)]
mod windows {
    use majestix_core::backend::Device as _;
    use majestix_dx12::{Device, Direct3D12, Dxil, Frames, Options, WANTED};

    use super::cases::{self, Name, Shaders};
    use super::common;

    macro_rules! dxil {
        ($file:literal) => {
            Dxil::new(
                include_bytes!(concat!("../shaders/directx12/", $file, ".dxil")),
                None,
            )
        };
        ($file:literal, draw) => {
            Dxil::new(
                include_bytes!(concat!("../shaders/directx12/", $file, ".dxil")),
                Some(include_bytes!(concat!(
                    "../shaders/directx12/",
                    $file,
                    ".6_8.dxil"
                ))),
            )
        };
    }

    impl Shaders for Direct3D12 {
        fn code(name: Name) -> &'static Dxil {
            static QUAD_VERT: Dxil = dxil!("quad.vert", draw);
            static QUAD_FRAG: Dxil = dxil!("quad.frag");
            static SAMPLE_VERT: Dxil = dxil!("sample.vert", draw);
            static SAMPLE_FRAG: Dxil = dxil!("sample.frag");
            static INSTANCE_VERT: Dxil = dxil!("instance.vert", draw);
            static INSTANCE_FRAG: Dxil = dxil!("instance.frag");
            static HANDOFF_VERT: Dxil = dxil!("handoff.vert", draw);
            static HANDOFF_FRAG: Dxil = dxil!("handoff.frag");
            static FILL: Dxil = dxil!("fill.comp");
            static LENGTH: Dxil = dxil!("length.comp");
            static GENERAL: Dxil = dxil!("general.comp");
            match name {
                Name::QuadVert => &QUAD_VERT,
                Name::QuadFrag => &QUAD_FRAG,
                Name::SampleVert => &SAMPLE_VERT,
                Name::SampleFrag => &SAMPLE_FRAG,
                Name::InstanceVert => &INSTANCE_VERT,
                Name::InstanceFrag => &INSTANCE_FRAG,
                Name::HandoffVert => &HANDOFF_VERT,
                Name::HandoffFrag => &HANDOFF_FRAG,
                Name::FillComp => &FILL,
                Name::LengthComp => &LENGTH,
                Name::GeneralComp => &GENERAL,
            }
        }
    }

    fn run(what: &str, device: &Device, ran: &mut u32, failed: &mut u32) {
        println!("\n== {what}, debug layer {} ==", device.is_validated());
        let mut frames = Frames::new(device, 1).expect("frames");
        cases::run_cases::<Direct3D12>(device, &mut frames, ran, failed);
        device.wait_idle().expect("idle");
        drop(frames);
        let errors = common::errors(device);
        if errors > 0 {
            println!("{errors} errors from the debug layer");
            *failed += 1;
        }
    }

    pub fn main() {
        let (mut ran, mut failed) = (0u32, 0u32);
        let Some((factory, adapters)) = common::adapters() else {
            println!("no DXGI: skipped");
            return;
        };
        for (name, adapter) in &adapters {
            for (route, options) in &common::ROUTES {
                let options = &Options {
                    gpu_validation: std::env::var_os("MAJESTIX_GPU_VALIDATION").is_some(),
                    ..*options
                };
                match Device::new(&factory, adapter, options) {
                    Ok(device) => {
                        let what = format!("Direct3D 12, {name}, {route}");
                        run(&what, &device, &mut ran, &mut failed);
                    }
                    Err(e) => println!("{name}, {route}: {e}: skipped"),
                }
            }
            // A second layer on the device and queue of the first.
            let Ok(host) = Device::new(&factory, adapter, &common::ROUTES[0].1) else {
                continue;
            };
            // SAFETY: the host's own direct queue, on its adapter, idle.
            let adopted =
                unsafe { Device::adopt(adapter, host.raw(), host.queue().clone(), WANTED) };
            let what = format!("Direct3D 12, {name}, adopted");
            run(&what, &adopted.expect("adopted"), &mut ran, &mut failed);
        }
        println!("\n{ran} cases, {failed} failed");
        if failed > 0 {
            std::process::exit(1);
        }
    }
}
