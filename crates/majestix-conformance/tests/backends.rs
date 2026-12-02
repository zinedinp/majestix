//! The same cases on every backend, through `majestix-core`'s traits alone:
//! Vulkan on both routes (dynamic rendering and `synchronization2`, then
//! render passes and legacy barriers), under the validation layer where it
//! is installed; GL 4.6, 3.3, and 3.3 with the floor's capabilities only.
//! Each case checks the pixels (or words) it reads back, so passing on
//! every backend means drawing alike. Without a driver a backend is
//! skipped.

#[path = "../../majestix-vk/tests/common/mod.rs"]
mod vk_common;

#[path = "../../majestix-gl/tests/common/mod.rs"]
mod gl_common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;

use majestix_core::Spirv;
use majestix_core::backend::{
    Backend, Barrier, Commands, Compute, Device, Features, Frame, Frames, Graphics, InPass,
    Mapped, Recording, Resource, Shader, Slot, Staging, View,
};
use majestix_core::desc::{
    Access, BindingKind, BufferCopy, BufferDesc, BufferUsage, ColorTarget, Compare, DepthTest,
    Extent, Format, IndexType, LayoutEntry, Load, PassDesc, Rate, Region, SamplerDesc, Store,
    TextureDesc, TextureUsage, VertexAttribute, VertexBinding,
};
use majestix_gl::OpenGl;
use majestix_vk::Vulkan;
use numerobis::elem::{Pod, as_bytes};

const SIZE: u32 = 8;
const TEXELS: usize = (SIZE * SIZE) as usize;
/// Every ring here has one slot.
const SLOT: Slot = Slot { index: 0, count: 1 };

const BLACK: [u8; 4] = [0, 0, 0, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// The shaders, as each backend takes them.
#[derive(Debug, Clone, Copy)]
enum Name {
    QuadVert,
    QuadFrag,
    SampleVert,
    SampleFrag,
    InstanceVert,
    InstanceFrag,
    FillComp,
}

trait Shaders: Backend {
    fn code(name: Name) -> &'static Self::ShaderCode;
}

macro_rules! spirv {
    ($file:literal) => {{
        // SAFETY: glslc's output for Vulkan 1.0 (`shaders/regen.py`).
        static CODE: Spirv<'static> =
            unsafe { Spirv::from_bytes(include_bytes!(concat!("../shaders/spv/", $file, ".spv"))) };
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
            Name::FillComp => spirv!("fill.comp"),
        }
    }
}

impl Shaders for OpenGl {
    fn code(name: Name) -> &'static str {
        match name {
            Name::QuadVert => include_str!("../shaders/gl/quad.vert.glsl"),
            Name::QuadFrag => include_str!("../shaders/gl/quad.frag.glsl"),
            Name::SampleVert => include_str!("../shaders/gl/sample.vert.glsl"),
            Name::SampleFrag => include_str!("../shaders/gl/sample.frag.glsl"),
            Name::InstanceVert => include_str!("../shaders/gl/instance.vert.glsl"),
            Name::InstanceFrag => include_str!("../shaders/gl/instance.frag.glsl"),
            Name::FillComp => include_str!("../shaders/gl/fill.comp.glsl"),
        }
    }
}

fn shader<B: Shaders>(name: Name) -> Shader<'static, B> {
    Shader::new(B::code(name))
}

/// A case: `false` when the device lacks what it needs.
type Case<B> = (&'static str, fn(&<B as Backend>::Device, &mut <B as Backend>::Frames) -> bool);

fn cases<B: Shaders>() -> [Case<B>; 5] {
    [
        ("rows and push constants", rows_and_push_constants::<B>),
        ("textures through sets", textures_through_sets::<B>),
        ("instances and mapped vertices", instances_and_mapped_vertices::<B>),
        ("depth", depth::<B>),
        ("compute fills storage", compute_fills_storage::<B>),
    ]
}

/// One frame recorded by `record`, then `read` in the next, which begins
/// once the first has finished (the ring has one slot).
fn run_frame<B: Backend, R>(
    frames: &mut B::Frames,
    record: impl FnOnce(&B::Frame<'_>, &mut B::Recording<'_>),
    read: impl FnOnce(&B::Frame<'_>) -> R,
) -> R {
    {
        let frame = frames.begin().expect("a frame");
        let mut rec = frame.record().expect("a recording");
        record(&frame, &mut rec);
        let done = rec.finish().expect("recorded");
        frame.submit(done).expect("submitted");
    }
    let next = frames.begin().expect("the next frame");
    read(&next)
}

/// An `SIZE`-square colour texture and a target over it.
fn color_target<B: Backend>(device: &B::Device, depth: Option<B::Texture>) -> (B::Texture, B::Target) {
    let texture = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            SIZE,
            SIZE,
            TextureUsage::COLOR_TARGET | TextureUsage::COPY_SRC,
        ))
        .expect("a texture");
    let target = device
        .create_target(&[View::whole(texture)], depth.map(View::whole))
        .expect("a target");
    (texture, target)
}

/// Copies `texture` out after its pass, for the next frame to read.
fn copy_out<B: Backend>(rec: &mut B::Recording<'_>, texture: B::Texture, readback: (B::Buffer, u64)) {
    rec.barrier(&[Barrier::texture(texture, Access::COLOR_WRITE, Access::COPY_READ)]);
    rec.copy_texture_to_buffer(texture, Region::whole(Extent::new(SIZE, SIZE)), readback.0, readback.1);
    rec.barrier(&[Barrier::buffer(readback.0, Access::COPY_WRITE, Access::HOST_READ)]);
}

/// Row `y` of what was read back.
fn row(texels: &[[u8; 4]], y: u32) -> &[[u8; 4]] {
    let w = SIZE as usize;
    &texels[y as usize * w..(y as usize + 1) * w]
}

/// The quad shaders' push constants: rectangle, colour, depth.
fn quad(rect: [f32; 4], color: [f32; 4], depth: f32) -> [f32; 12] {
    let mut p = [0.0; 12];
    p[..4].copy_from_slice(&rect);
    p[4..8].copy_from_slice(&color);
    p[8] = depth;
    p
}

fn quad_pipeline<B: Shaders>(device: &B::Device, depth: Option<Format>) -> B::Pipeline {
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    device
        .create_graphics_pipeline(&Graphics {
            push: 48,
            colors: &colors,
            depth: depth.map(|_| DepthTest { compare: Compare::Less, write: true }),
            depth_format: depth,
            ..Graphics::new(shader::<B>(Name::QuadVert), Some(shader::<B>(Name::QuadFrag)))
        })
        .expect("a pipeline")
}

/// The top half drawn green over red: rows lie as Vulkan lays them, and
/// push constants reach both stages.
fn rows_and_push_constants<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let (texture, target) = color_target::<B>(device, None);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let pipeline = quad_pipeline::<B>(device, None);
    let texels = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE)]);
            {
                let clear = (Load::ClearColor([1.0, 0.0, 0.0, 1.0]), Store::Keep);
                let mut pass = rec.begin_pass(&target, &PassDesc { colors: &[clear], depth: None });
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad([-1.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], 0.0));
                pass.draw(6, 1, 0, 0);
            }
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        let want = if y < SIZE / 2 { GREEN } else { RED };
        assert!(row(&texels, y).iter().all(|&t| t == want), "row {y}: {:?}", row(&texels, y));
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// A 2x2 texture uploaded through staging, sampled through a set with a
/// uniform buffer that tints it.
fn textures_through_sets<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let (target_texture, target) = color_target::<B>(device, None);
    let source = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .expect("a texture");
    let sampler = device.create_sampler(&SamplerDesc::default()).expect("a sampler");
    let tint = device
        .create_buffer(&BufferDesc::new(16, BufferUsage::UNIFORM | BufferUsage::COPY_DST))
        .expect("a buffer");
    let layout = [
        LayoutEntry { binding: 0, kind: BindingKind::SampledTexture },
        LayoutEntry { binding: 1, kind: BindingKind::Uniform },
    ];
    let set = device
        .create_bind_set(
            &layout,
            &[
                (0, Resource::Sampled { texture: source, sampler }),
                (1, Resource::Uniform { buffer: tint, offset: 0, size: 16 }),
            ],
        )
        .expect("a set");
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(shader::<B>(Name::SampleVert), Some(shader::<B>(Name::SampleFrag)))
        })
        .expect("a pipeline");
    let mut staging = device.create_staging(frames, 1 << 16, 256);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let texels: [u8; 16] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
    let yellow = bytes(&[1.0f32, 1.0, 0.0, 1.0]);
    let read = run_frame::<B, _>(
        frames,
        |frame, rec| {
            staging.prepare(frame, texels.len()).expect("staging room");
            let (from, at) = staging.push(frame, &texels, 4).expect("staged");
            rec.barrier(&[Barrier::texture(source, Access::NONE, Access::COPY_WRITE)]);
            rec.copy_buffer_to_texture(from, at, source, Region::whole(Extent::new(2, 2)));
            rec.barrier(&[Barrier::texture(source, Access::COPY_WRITE, Access::SAMPLED_READ)]);
            rec.update_buffer(tint, 0, &yellow);
            rec.barrier(&[
                Barrier::buffer(tint, Access::COPY_WRITE, Access::UNIFORM_READ),
                Barrier::texture(target_texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            {
                let clear = (Load::DontCare, Store::Keep);
                let mut pass = rec.begin_pass(&target, &PassDesc { colors: &[clear], depth: None });
                pass.bind_pipeline(pipeline);
                pass.bind_set(0, &set, &[]);
                pass.draw(3, 1, 0, 0);
            }
            copy_out::<B>(rec, target_texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    // Red, green / blue, white; the tint drops blue.
    let quadrant = |x: usize, y: u32| match (x < 4, y < 4) {
        (true, true) => RED,
        (false, true) => GREEN,
        (true, false) => BLACK,
        (false, false) => [255, 255, 0, 255],
    };
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            assert_eq!(t, quadrant(x, y), "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    device.retire_buffer(tint);
    device.retire_sampler(sampler);
    device.retire_texture(source);
    device.retire_target(target);
    device.retire_texture(target_texture);
    true
}

/// Two instances from first instance 1, their attributes from an instance
/// buffer and their corners from a mapped ring, drawn indexed; blue says
/// which instance index the shader saw.
fn instances_and_mapped_vertices<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let (texture, target) = color_target::<B>(device, None);
    let mut corners = device
        .create_mapped::<[f32; 2]>(frames, 4, BufferUsage::VERTEX)
        .expect("a mapped ring");
    let usage = BufferUsage::VERTEX | BufferUsage::COPY_DST;
    let instances = device.create_buffer(&BufferDesc::new(72, usage)).expect("a buffer");
    let indices = device
        .create_buffer(&BufferDesc::new(12, BufferUsage::INDEX | BufferUsage::COPY_DST))
        .expect("a buffer");
    let bindings = [
        VertexBinding { binding: 0, stride: 8, rate: Rate::Vertex },
        VertexBinding { binding: 1, stride: 24, rate: Rate::Instance },
    ];
    let attributes = [
        VertexAttribute { location: 0, binding: 0, format: Format::Rg32Sfloat, offset: 0 },
        VertexAttribute { location: 1, binding: 1, format: Format::Rg32Sfloat, offset: 0 },
        VertexAttribute { location: 2, binding: 1, format: Format::Rgba32Sfloat, offset: 8 },
    ];
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &bindings,
            vertex_attributes: &attributes,
            colors: &colors,
            ..Graphics::new(shader::<B>(Name::InstanceVert), Some(shader::<B>(Name::InstanceFrag)))
        })
        .expect("a pipeline");
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    // Instance 0 would cover everything in white: first instance 1 skips it.
    let per_instance = bytes(&[
        -1.0f32, 2.0, 1.0, 1.0, 1.0, 1.0, //
        -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
        0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
    ]);
    let index_bytes = bytes(&[0u16, 1, 2, 2, 1, 3]);
    let read = run_frame::<B, _>(
        frames,
        |frame, rec| {
            corners.write(frame).copy_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
            rec.update_buffer(instances, 0, &per_instance);
            rec.update_buffer(indices, 0, &index_bytes);
            rec.barrier(&[
                Barrier::buffer(instances, Access::COPY_WRITE, Access::VERTEX_READ),
                Barrier::buffer(indices, Access::COPY_WRITE, Access::INDEX_READ),
                Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            {
                let clear = (Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep);
                let mut pass = rec.begin_pass(&target, &PassDesc { colors: &[clear], depth: None });
                pass.bind_pipeline(pipeline);
                pass.bind_vertex_buffers(0, &[(corners.buffer(), corners.offset(SLOT)), (instances, 0)]);
                pass.bind_index_buffer(indices, 0, IndexType::U16);
                pass.draw_indexed(6, 2, 0, 0, 1);
            }
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            let want = if x < 4 { [255, 0, 51, 255] } else { [0, 255, 102, 255] };
            assert_eq!(t, want, "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_buffer(indices);
    device.retire_buffer(instances);
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// A near green quad on the left, then a far red one over everything: the
/// depth test keeps the green.
fn depth<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let Some(format) = [Format::D32Sfloat, Format::D24UnormS8Uint, Format::D16Unorm]
        .into_iter()
        .find(|&f| device.supports(f, TextureUsage::DEPTH_TARGET))
    else {
        return false;
    };
    let depth_texture = device
        .create_texture(&TextureDesc::d2(format, SIZE, SIZE, TextureUsage::DEPTH_TARGET))
        .expect("a depth texture");
    let (texture, target) = color_target::<B>(device, Some(depth_texture));
    let pipeline = quad_pipeline::<B>(device, Some(format));
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[
                Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
                Barrier::texture(depth_texture, Access::NONE, Access::DEPTH_WRITE),
            ]);
            {
                let desc = PassDesc {
                    colors: &[(Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep)],
                    depth: Some((Load::ClearDepth(1.0), Store::DontCare)),
                };
                let mut pass = rec.begin_pass(&target, &desc);
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad([-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.25));
                pass.draw(6, 1, 0, 0);
                pass.push(0, &quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.75));
                pass.draw(6, 1, 0, 0);
            }
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            assert_eq!(t, if x < 4 { GREEN } else { RED }, "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(texture);
    device.retire_texture(depth_texture);
    true
}

/// A compute pipeline writes a storage buffer through a set, with a push
/// constant; a copy brings it back.
fn compute_fills_storage<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    if !device.features().contains(Features::COMPUTE) {
        return false;
    }
    let storage = device
        .create_buffer(&BufferDesc::new(1024, BufferUsage::STORAGE | BufferUsage::COPY_SRC))
        .expect("a buffer");
    let layout = [LayoutEntry { binding: 0, kind: BindingKind::Storage }];
    let set = device
        .create_bind_set(&layout, &[(0, Resource::Storage { buffer: storage, offset: 0, size: 1024 })])
        .expect("a set");
    let pipeline = device
        .create_compute_pipeline(&Compute { shader: shader::<B>(Name::FillComp), sets: &[&layout], push: 16 })
        .expect("a pipeline");
    let mut readback = device
        .create_readback::<u32>(frames, 256, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let words = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.bind_compute_pipeline(pipeline);
            rec.bind_set(0, &set, &[]);
            rec.push(0, &[3u32, 0, 0, 0]);
            rec.dispatch(4, 1, 1);
            rec.barrier(&[Barrier::buffer(storage, Access::STORAGE_WRITE, Access::COPY_READ)]);
            rec.copy_buffer(storage, to, &[BufferCopy { src_offset: 0, dst_offset: at, size: 1024 }]);
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for (i, &w) in (0u32..).zip(&words) {
        assert_eq!(w, i * 3, "word {i}");
    }
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    device.retire_buffer(storage);
    true
}

fn bytes<T: Pod>(data: &[T]) -> Vec<u8> {
    as_bytes(data).to_vec()
}

/// Runs every case, counting what ran and failed.
fn run_cases<B: Shaders>(device: &B::Device, frames: &mut B::Frames, ran: &mut u32, failed: &mut u32) {
    for (name, case) in cases::<B>() {
        match catch_unwind(AssertUnwindSafe(|| case(device, frames))) {
            Ok(true) => {
                *ran += 1;
                println!("  ok   {name}");
            }
            Ok(false) => println!("  skip {name}"),
            Err(_) => {
                *ran += 1;
                *failed += 1;
                println!("  FAIL {name}");
            }
        }
    }
}

fn main() {
    let (mut ran, mut failed) = (0u32, 0u32);
    for (route, wanted) in [("modern", vk_common::MODERN), ("legacy", vk_common::LEGACY)] {
        let Some(gpu) = vk_common::gpu(wanted) else {
            println!("no Vulkan device: skipped");
            break;
        };
        println!("\n== Vulkan, {route} route, validation {} ==", gpu.validated);
        let mut frames = majestix_vk::Frames::new(gpu.device(), gpu.queue(), 1).expect("frames");
        run_cases::<Vulkan>(gpu.device(), &mut frames, &mut ran, &mut failed);
        gpu.device().wait_idle().expect("idle");
        drop(frames);
    }
    let errors = vk_common::ERRORS.load(Ordering::SeqCst);
    if errors > 0 {
        println!("{errors} validation errors");
        failed += 1;
    }
    gl_common::on_contexts(&gl_common::ALL, |device, name| {
        println!("\n== {name} ==");
        let mut frames = majestix_gl::Frames::new(device, 1);
        run_cases::<OpenGl>(device, &mut frames, &mut ran, &mut failed);
    });
    println!("\n{ran} cases, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}
