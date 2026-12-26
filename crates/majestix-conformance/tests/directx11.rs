//! The cases on Direct3D 11: the card and WARP, each with every path and
//! as Direct3D 11.0 ran, and on a device the host made, under the debug
//! layer where it is installed. Elsewhere than on Windows, or without a
//! driver: skipped.

#[cfg(windows)]
mod cases;

#[cfg(windows)]
#[path = "../../majestix-dx11/tests/common/mod.rs"]
mod common;

#[cfg(not(windows))]
fn main() {
    println!("no Direct3D 11: skipped");
}

#[cfg(windows)]
fn main() {
    windows::main();
}

#[cfg(windows)]
mod windows {
    use majestix_core::backend::Device as _;
    use majestix_dx11::{Device, Direct3D11, Dxbc, Frames};

    use super::cases::{self, Name, Shaders};
    use super::common;

    macro_rules! dxbc {
        ($file:literal) => {
            Dxbc::new(include_bytes!(concat!(
                "../shaders/directx11/",
                $file,
                ".dxbc"
            )))
        };
    }

    impl Shaders for Direct3D11 {
        fn code(name: Name) -> &'static Dxbc {
            static QUAD_VERT: Dxbc = dxbc!("quad.vert");
            static QUAD_FRAG: Dxbc = dxbc!("quad.frag");
            static SAMPLE_VERT: Dxbc = dxbc!("sample.vert");
            static SAMPLE_FRAG: Dxbc = dxbc!("sample.frag");
            static INSTANCE_VERT: Dxbc = dxbc!("instance.vert");
            static INSTANCE_FRAG: Dxbc = dxbc!("instance.frag");
            static HANDOFF_VERT: Dxbc = dxbc!("handoff.vert");
            static HANDOFF_FRAG: Dxbc = dxbc!("handoff.frag");
            static FILL: Dxbc = dxbc!("fill.comp");
            static LENGTH: Dxbc = dxbc!("length.comp");
            static GENERAL: Dxbc = dxbc!("general.comp");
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
        cases::run_cases::<Direct3D11>(device, &mut frames, ran, failed);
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
                match Device::new(&factory, adapter, options) {
                    Ok(device) => {
                        let what = format!("Direct3D 11, {name}, {route}");
                        run(&what, &device, &mut ran, &mut failed);
                    }
                    Err(e) => println!("{name}, {route}: {e}: skipped"),
                }
            }
            // A second layer on the device of the first.
            let Ok(host) = Device::new(&factory, adapter, &common::ROUTES[0].1) else {
                continue;
            };
            // SAFETY: the host's own device, on its adapter, whose context
            // it leaves alone.
            let adopted = unsafe { Device::adopt(adapter, host.raw(), true) };
            let what = format!("Direct3D 11, {name}, adopted");
            run(&what, &adopted.expect("adopted"), &mut ran, &mut failed);
        }
        println!("\n{ran} cases, {failed} failed");
        if failed > 0 {
            std::process::exit(1);
        }
    }
}
