//! The cases on GL 4.6, 3.3, and 3.3 with the floor's capabilities only,
//! in a hidden window. Without a driver: skipped.

mod cases;

#[path = "../../majestix-gl/tests/common/mod.rs"]
mod common;

use majestix_gl::OpenGl;

use cases::{Name, Shaders};

impl Shaders for OpenGl {
    fn code(name: Name) -> &'static str {
        match name {
            Name::QuadVert => include_str!("../shaders/opengl/quad.vert.glsl"),
            Name::QuadFrag => include_str!("../shaders/opengl/quad.frag.glsl"),
            Name::SampleVert => include_str!("../shaders/opengl/sample.vert.glsl"),
            Name::SampleFrag => include_str!("../shaders/opengl/sample.frag.glsl"),
            Name::InstanceVert => include_str!("../shaders/opengl/instance.vert.glsl"),
            Name::InstanceFrag => include_str!("../shaders/opengl/instance.frag.glsl"),
            Name::HandoffVert => include_str!("../shaders/opengl/handoff.vert.glsl"),
            Name::HandoffFrag => include_str!("../shaders/opengl/handoff.frag.glsl"),
            Name::FillComp => include_str!("../shaders/opengl/fill.comp.glsl"),
            Name::LengthComp => include_str!("../shaders/opengl/length.comp.glsl"),
            Name::GeneralComp => include_str!("../shaders/opengl/general.comp.glsl"),
        }
    }
}

fn main() {
    let (mut ran, mut failed) = (0u32, 0u32);
    common::on_contexts(&common::ALL, |device, name| {
        println!("\n== {name} ==");
        let mut frames = majestix_gl::Frames::new(device, 1);
        cases::run_cases::<OpenGl>(device, &mut frames, &mut ran, &mut failed);
    });
    println!("\n{ran} cases, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}
