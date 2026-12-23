//! The cases on Vulkan, on both routes (dynamic rendering and
//! `synchronization2`, then render passes and legacy barriers), under the
//! validation layer where it is installed. Without a driver: skipped.

mod cases;

#[path = "../../majestix-vk/tests/common/mod.rs"]
mod common;

use std::sync::atomic::Ordering;

use majestix_core::Spirv;
use majestix_vk::Vulkan;

use cases::{Name, Shaders};

macro_rules! spirv {
    ($file:literal) => {{
        // SAFETY: glslc's output for Vulkan 1.0 (`shaders/regen.py`).
        static CODE: Spirv<'static> = unsafe {
            Spirv::from_bytes(include_bytes!(concat!("../shaders/vulkan/", $file, ".spv")))
        };
        &CODE
    }};
}

impl Shaders for Vulkan {
    fn code(name: Name) -> &'static Spirv<'static> {
        match name {
            Name::QuadVert => spirv!("quad.vert"),
            Name::QuadFrag => spirv!("quad.frag"),
            Name::SampleVert => spirv!("sample.vert"),
            Name::SampleFrag => spirv!("sample.frag"),
            Name::InstanceVert => spirv!("instance.vert"),
            Name::InstanceFrag => spirv!("instance.frag"),
            Name::HandoffVert => spirv!("handoff.vert"),
            Name::HandoffFrag => spirv!("handoff.frag"),
            Name::FillComp => spirv!("fill.comp"),
            Name::LengthComp => spirv!("length.comp"),
            Name::GeneralComp => spirv!("general.comp"),
        }
    }
}

fn main() {
    let (mut ran, mut failed) = (0u32, 0u32);
    for (route, wanted) in [("modern", common::MODERN), ("legacy", common::LEGACY)] {
        let Some(gpu) = common::gpu(wanted) else {
            println!("no Vulkan device: skipped");
            return;
        };
        println!(
            "\n== Vulkan, {route} route, validation {} ==",
            gpu.validated
        );
        let mut frames = majestix_vk::Frames::new(gpu.device(), gpu.queue(), 1).expect("frames");
        cases::run_cases::<Vulkan>(gpu.device(), &mut frames, &mut ran, &mut failed);
        gpu.device().wait_idle().expect("idle");
        drop(frames);
    }
    let errors = common::ERRORS.load(Ordering::SeqCst);
    if errors > 0 {
        println!("{errors} validation errors");
        failed += 1;
    }
    println!("\n{ran} cases, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}
