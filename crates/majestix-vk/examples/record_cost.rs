//! What recording costs through `majestix-core`'s backend traits against
//! this crate's own calls, on Vulkan: the same frame recorded both ways,
//! frames alternating, recording timed alone (no submit, no wait), without
//! the validation layer. Both routes (dynamic rendering and
//! `synchronization2`, then render passes and legacy barriers).
//!
//! A frame: a barrier into the pass, 5000 draws that bind one of two sets
//! each, 5000 that push 48 bytes of constants each, a barrier out.
//!
//! `cargo run -p majestix-vk --example record_cost --release`

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::{Duration, Instant};

use ash::vk;
use majestix_core::Spirv;
use majestix_core::backend::{
    Barrier, Commands as _, Device as Neutral, Graphics, Resource, Shader, View,
};
use majestix_core::desc::{
    Access, BindingKind, BufferDesc, BufferUsage, ColorTarget, Format, LayoutEntry, Load, PassDesc,
    SamplerDesc, Store, TextureDesc, TextureUsage,
};
use majestix_vk::ash;
use majestix_vk::{Attachment, Barriers, Frames, ImageBarrier, Pass, Scope, Target, Vulkan};

const DRAWS: u32 = 5000;
const FRAMES: usize = 300;
const SIZE: u32 = 256;
/// The stages the traits' layouts declare.
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

macro_rules! spirv {
    ($file:literal) => {{
        // SAFETY: glslc's output for Vulkan 1.0 (majestix-conformance's).
        static CODE: Spirv<'static> = unsafe {
            Spirv::from_bytes(include_bytes!(concat!(
                "../../majestix-conformance/shaders/vulkan/",
                $file,
                ".spv"
            )))
        };
        &CODE
    }};
}

/// Median and mean of `v`.
fn stats(mut v: Vec<Duration>) -> (Duration, Duration) {
    v.sort();
    let n = u32::try_from(v.len()).expect("few frames");
    (v[v.len() / 2], v.iter().sum::<Duration>() / n)
}

#[expect(
    clippy::too_many_lines,
    reason = "setup, then the two recordings side by side"
)]
fn run(gpu: &common::Gpu) {
    let device = gpu.device();
    let mut frames = Frames::new(device, gpu.queue(), 2).expect("frames");
    let usage = TextureUsage::COLOR_TARGET | TextureUsage::SAMPLED;
    let target_texture = device
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, SIZE, SIZE, usage))
        .expect("a texture");
    let target = device
        .create_target(&[View::whole(target_texture)], None)
        .expect("a target");
    let source = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            4,
            4,
            TextureUsage::SAMPLED,
        ))
        .expect("a texture");
    let sampler = Neutral::create_sampler(device, &SamplerDesc::default()).expect("a sampler");
    let uniforms = Neutral::create_buffer(device, &BufferDesc::new(512, BufferUsage::UNIFORM))
        .expect("a buffer");
    let layout = [
        LayoutEntry {
            binding: 0,
            kind: BindingKind::SampledTexture,
        },
        LayoutEntry {
            binding: 1,
            kind: BindingKind::Uniform,
        },
    ];
    let set = |offset| {
        device
            .create_bind_set(
                &layout,
                &[
                    (
                        0,
                        Resource::Sampled {
                            texture: source,
                            sampler,
                        },
                    ),
                    (
                        1,
                        Resource::Uniform {
                            buffer: uniforms,
                            offset,
                            size: 16,
                        },
                    ),
                ],
            )
            .expect("a set")
    };
    let sets = [set(0), set(256)];
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let with_sets = Neutral::create_graphics_pipeline(
        device,
        &Graphics::<Vulkan> {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(
                Shader::new(spirv!("sample.vert")),
                Some(Shader::new(spirv!("sample.frag"))),
            )
        },
    )
    .expect("a pipeline");
    let with_push = Neutral::create_graphics_pipeline(
        device,
        &Graphics::<Vulkan> {
            push: 48,
            colors: &colors,
            ..Graphics::new(
                Shader::new(spirv!("quad.vert")),
                Some(Shader::new(spirv!("quad.frag"))),
            )
        },
    )
    .expect("a pipeline");
    let (sets_layout, push_layout) = (
        with_sets.layout().expect("made with a layout"),
        with_push.layout().expect("made with a layout"),
    );
    // The direct calls' pass and framebuffer over the same view.
    let pass = Pass::new(
        device,
        &[Attachment {
            store: vk::AttachmentStoreOp::STORE,
            ..Attachment::cleared(vk::Format::R8G8B8A8_UNORM)
        }],
        None,
    )
    .expect("a pass");
    let direct_target = Target::new(
        &pass,
        &[target_texture.view().expect("a colour target's view")],
        None,
    )
    .expect("a target");
    let clear = [vk::ClearValue {
        color: vk::ClearColorValue { float32: [0.0; 4] },
    }];
    let constants = [0.5f32; 12];
    let into = ImageBarrier::whole(
        target_texture.image(),
        Scope::new(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::NONE,
        ),
        Scope::new(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::ATTACHMENT_OPTIMAL,
    );
    let out = ImageBarrier::whole(
        target_texture.image(),
        Scope::new(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        Scope::new(
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        vk::ImageLayout::ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let pass_desc = PassDesc {
        colors: &[(Load::ClearColor([0.0; 4]), Store::Keep)],
        depth: None,
    };
    let graphics = vk::PipelineBindPoint::GRAPHICS;
    // `RECORD_COST_AA` records both halves directly: a control for bias
    // between even and odd frames.
    let control = std::env::var_os("RECORD_COST_AA").is_some();
    // `RECORD_COST_NEUTRAL_BARRIERS`: the direct half takes the traits'
    // barriers, to tell their cost from the pass's.
    let neutral_barriers = std::env::var_os("RECORD_COST_NEUTRAL_BARRIERS").is_some();
    // `RECORD_COST_DRAWS` sets the draws per half, to tell per-frame costs
    // from per-draw ones.
    let draws: u32 = std::env::var("RECORD_COST_DRAWS")
        .ok()
        .and_then(|d| d.parse().ok())
        .unwrap_or(DRAWS);
    let (mut direct, mut traits) = (Vec::new(), Vec::new());
    for i in 0..FRAMES * 2 {
        let frame = frames.begin().expect("a frame");
        let mut rec = frame.record().expect("a recording");
        let started = Instant::now();
        if i % 2 == 0 || control {
            if neutral_barriers {
                majestix_core::backend::Recording::barrier(
                    &mut rec,
                    &[Barrier::texture(
                        target_texture,
                        Access::NONE,
                        Access::COLOR_WRITE,
                    )],
                );
            } else {
                rec.barrier(&Barriers {
                    images: &[into],
                    ..Barriers::default()
                });
            }
            {
                let mut p = rec.begin_pass(&direct_target, &clear);
                let viewport = vk::Viewport {
                    width: 256.0,
                    height: 256.0,
                    max_depth: 1.0,
                    ..vk::Viewport::default()
                };
                majestix_vk::Commands::set_viewport(&mut p, 0, &[viewport]);
                majestix_vk::Commands::set_scissor(
                    &mut p,
                    0,
                    &[vk::Rect2D {
                        extent: vk::Extent2D {
                            width: SIZE,
                            height: SIZE,
                        },
                        ..vk::Rect2D::default()
                    }],
                );
                majestix_vk::InPass::bind_pipeline(&mut p, with_sets);
                for d in 0..draws {
                    p.bind_descriptor_sets(
                        graphics,
                        sets_layout,
                        0,
                        &[sets[(d % 2) as usize]],
                        &[],
                    );
                    majestix_vk::InPass::draw(&mut p, 3, 1, 0, 0);
                }
                majestix_vk::InPass::bind_pipeline(&mut p, with_push);
                for _ in 0..draws {
                    p.push_constants(push_layout, STAGES, 0, &constants);
                    majestix_vk::InPass::draw(&mut p, 6, 1, 0, 0);
                }
            }
            if neutral_barriers {
                majestix_core::backend::Recording::barrier(
                    &mut rec,
                    &[Barrier::texture(
                        target_texture,
                        Access::COLOR_WRITE,
                        Access::SAMPLED_READ,
                    )],
                );
            } else {
                rec.barrier(&Barriers {
                    images: &[out],
                    ..Barriers::default()
                });
            }
        } else {
            let texture = target_texture;
            majestix_core::backend::Recording::barrier(
                &mut rec,
                &[Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE)],
            );
            {
                let mut p =
                    majestix_core::backend::Recording::begin_pass(&mut rec, &target, &pass_desc);
                p.bind_pipeline(with_sets);
                for d in 0..draws {
                    p.bind_set(0, &sets[(d % 2) as usize], &[]);
                    p.draw(3, 1, 0, 0);
                }
                p.bind_pipeline(with_push);
                for _ in 0..draws {
                    p.push(0, &constants);
                    p.draw(6, 1, 0, 0);
                }
            }
            majestix_core::backend::Recording::barrier(
                &mut rec,
                &[Barrier::texture(
                    texture,
                    Access::COLOR_WRITE,
                    Access::SAMPLED_READ,
                )],
            );
        }
        let done = rec.finish().expect("recorded");
        let took = started.elapsed();
        if i >= 20 {
            if i % 2 == 0 { &mut direct } else { &mut traits }.push(took);
        }
        frame
            .submit(gpu.queue(), [done], &[], &[])
            .expect("submitted");
    }
    device.wait_idle().expect("idle");
    let (dm, da) = stats(direct);
    let (tm, ta) = stats(traits);
    let per_draw = |d: Duration| d.as_secs_f64() * 1e9 / f64::from(2 * draws);
    println!(
        "  direct: median {:>7.1} us, mean {:>7.1} us  ({:.1} ns per draw)",
        dm.as_secs_f64() * 1e6,
        da.as_secs_f64() * 1e6,
        per_draw(dm)
    );
    println!(
        "  traits: median {:>7.1} us, mean {:>7.1} us  ({:.1} ns per draw)  {:+.1}%",
        tm.as_secs_f64() * 1e6,
        ta.as_secs_f64() * 1e6,
        per_draw(tm),
        (tm.as_secs_f64() / dm.as_secs_f64() - 1.0) * 100.0
    );
    drop(direct_target);
    drop(pass);
    device.retire_target(target);
}

fn main() {
    // SAFETY: set before any thread reads the environment.
    unsafe { std::env::set_var("MAJESTIX_NO_VALIDATION", "1") };
    for (route, wanted) in [("modern", common::MODERN), ("legacy", common::LEGACY)] {
        let Some(gpu) = common::gpu(wanted) else {
            println!("no Vulkan device: skipped");
            return;
        };
        println!("{route} route (validation {}):", gpu.validated);
        run(&gpu);
    }
}
