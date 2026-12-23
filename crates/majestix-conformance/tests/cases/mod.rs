//! The cases, generic over the backend: each draws (or computes) through
//! `majestix-core`'s traits alone and checks the pixels (or words) it
//! reads back. Every backend's test binary runs them with its own shaders,
//! so passing everywhere means drawing alike.

#![allow(clippy::too_many_lines, reason = "a case records a whole scene")]

use std::panic::{AssertUnwindSafe, catch_unwind};

mod draws;
mod texture;

use majestix_core::backend::{
    Arena, Backend, Barrier, Commands, Compute, Device, Features, Frame, Frames, Graphics, InPass,
    Mapped, Recording, Resource, Shader, Slot, Staging, Submission, View,
};
use majestix_core::desc::{
    Access, BindingKind, BufferCopy, BufferDesc, BufferUsage, ClearValue, ColorTarget, Compare,
    DepthTest, Extent, Filter, Format, IndexType, LayoutEntry, Load, Memory, PassDesc, Priority,
    Rate, Region, SamplerDesc, Store, TextureDesc, TextureUsage, VertexAttribute, VertexBinding,
};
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
pub enum Name {
    QuadVert,
    QuadFrag,
    SampleVert,
    SampleFrag,
    InstanceVert,
    InstanceFrag,
    HandoffVert,
    HandoffFrag,
    FillComp,
    LengthComp,
    GeneralComp,
}

/// A backend with the cases' shaders in its own form.
pub trait Shaders: Backend {
    fn code(name: Name) -> &'static Self::ShaderCode;
}

fn shader<B: Shaders>(name: Name) -> Shader<'static, B> {
    Shader::new(B::code(name))
}

/// A case: `false` when the device lacks what it needs.
type Case<B> = (
    &'static str,
    fn(&<B as Backend>::Device, &mut <B as Backend>::Frames) -> bool,
);

fn cases<B: Shaders>() -> [Case<B>; 25] {
    [
        ("rows and push constants", rows_and_push_constants::<B>),
        ("textures through sets", textures_through_sets::<B>),
        (
            "instances and mapped vertices",
            instances_and_mapped_vertices::<B>,
        ),
        ("depth", depth::<B>),
        ("depth clears in a pass", depth_clears_in_a_pass::<B>),
        ("copies and blits", copies_and_blits::<B>),
        ("compute fills storage", compute_fills_storage::<B>),
        (
            "sampled and stored in one dispatch",
            sampled_and_stored::<B>,
        ),
        ("draws from a buffer", draws::indirect::<B>),
        ("several draws of one call", draws::multi_indirect::<B>),
        ("a dispatch over a fill", draws::dispatch::<B>),
        ("a scissor", draws::scissor::<B>),
        ("fragments that skip what they get", draws::handoff::<B>),
        ("mips of layers", draws::mips::<B>),
        ("copied depth", draws::copied_depth::<B>),
        ("arena ranges", arena_ranges::<B>),
        ("a mapped region of one slot", mapped_region_of_a_slot::<B>),
        ("textures cleared outside passes", textures_cleared::<B>),
        (
            "submissions outside the frames",
            submissions_outside_frames::<B>,
        ),
        ("a file into a texture", texture::a_file_into_a_texture::<B>),
        ("images staged in a frame", texture::staged_in_a_frame::<B>),
        (
            "many uploads outside the frames",
            texture::many_uploads_outside_frames::<B>,
        ),
        ("compressed blocks", texture::compressed_blocks::<B>),
        ("streamed up and down", texture::streamed_up_and_down::<B>),
        ("pipelines from a cache", pipelines_from_a_cache::<B>),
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
fn color_target<B: Backend>(
    device: &B::Device,
    depth: Option<B::Texture>,
) -> (B::Texture, B::Target) {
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
fn copy_out<B: Backend>(
    rec: &mut B::Recording<'_>,
    texture: B::Texture,
    readback: (B::Buffer, u64),
) {
    rec.barrier(&[Barrier::texture(
        texture,
        Access::COLOR_WRITE,
        Access::COPY_READ,
    )]);
    rec.copy_texture_to_buffer(
        texture,
        Region::whole(Extent::new(SIZE, SIZE)),
        readback.0,
        readback.1,
    );
    rec.barrier(&[Barrier::buffer(
        readback.0,
        Access::COPY_WRITE,
        Access::HOST_READ,
    )]);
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
            depth: depth.map(|_| DepthTest {
                compare: Compare::Less,
                write: true,
            }),
            depth_format: depth,
            ..Graphics::new(
                shader::<B>(Name::QuadVert),
                Some(shader::<B>(Name::QuadFrag)),
            )
        })
        .expect("a pipeline")
}

/// Pipelines made several at once, in order, with the cache on; its bytes
/// seed a fresh cache, through which the quad draws as before.
fn pipelines_from_a_cache<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    device.load_pipeline_cache(&[]).expect("a cache");
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let quad = || Graphics {
        push: 48,
        colors: &colors,
        ..Graphics::new(
            shader::<B>(Name::QuadVert),
            Some(shader::<B>(Name::QuadFrag)),
        )
    };
    let made = device.create_graphics_pipelines(&[quad(), quad()]);
    assert_eq!(made.len(), 2);
    for pipeline in made {
        device.retire_pipeline(pipeline.expect("a pipeline"));
    }
    let saved = device.pipeline_cache_bytes().expect("the cache's bytes");
    println!("        ({} bytes cached)", saved.len());
    device.load_pipeline_cache(&saved).expect("a seeded cache");
    // Cut short: dropped before the driver sees it, not an error.
    device
        .load_pipeline_cache(&saved[..saved.len() / 2])
        .expect("a fresh cache");
    device.load_pipeline_cache(&saved).expect("a seeded cache");
    rows_and_push_constants::<B>(device, frames)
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
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[clear],
                        depth: None,
                    },
                );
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
        assert!(
            row(&texels, y).iter().all(|&t| t == want),
            "row {y}: {:?}",
            row(&texels, y)
        );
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
    let sampler = device
        .create_sampler(&SamplerDesc::default())
        .expect("a sampler");
    let tint = device
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        ))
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
    let set = device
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
                        buffer: tint,
                        offset: 0,
                        size: 16,
                    },
                ),
            ],
        )
        .expect("a set");
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(
                shader::<B>(Name::SampleVert),
                Some(shader::<B>(Name::SampleFrag)),
            )
        })
        .expect("a pipeline");
    let mut staging = device.create_staging(frames, 1 << 16, 256);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let texels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let yellow = bytes(&[1.0f32, 1.0, 0.0, 1.0]);
    let read = run_frame::<B, _>(
        frames,
        |frame, rec| {
            staging.prepare(frame, texels.len()).expect("staging room");
            let (from, at) = staging.push(frame, &texels, 4).expect("staged");
            rec.barrier(&[Barrier::texture(source, Access::NONE, Access::COPY_WRITE)]);
            // Both rows in one call.
            let row = |y| Region {
                y,
                ..Region::whole(Extent::new(2, 1))
            };
            rec.copy_buffer_to_texture_regions(from, source, &[(at, row(0)), (at + 8, row(1))]);
            rec.barrier(&[Barrier::texture(
                source,
                Access::COPY_WRITE,
                Access::SAMPLED_READ,
            )]);
            rec.update_buffer(tint, 0, &yellow);
            rec.barrier(&[
                Barrier::buffer(tint, Access::COPY_WRITE, Access::UNIFORM_READ),
                Barrier::texture(target_texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            {
                let clear = (Load::DontCare, Store::Keep);
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[clear],
                        depth: None,
                    },
                );
                pass.bind_pipeline(pipeline);
                pass.bind_sets(0, &[&set]);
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
    assert!(
        device.is_live_set(&set) && device.is_live_texture(source),
        "live until retired"
    );
    device.retire_texture(source);
    assert!(!device.is_live_texture(source), "a retired texture");
    assert!(!device.is_live_set(&set), "a set goes with what it names");
    device.retire_buffer(tint);
    device.retire_sampler(sampler);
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
    let instances = device
        .create_buffer(&BufferDesc::new(72, usage))
        .expect("a buffer");
    let indices = device
        .create_buffer(&BufferDesc::new(
            12,
            BufferUsage::INDEX | BufferUsage::COPY_DST,
        ))
        .expect("a buffer");
    let bindings = [
        VertexBinding {
            binding: 0,
            stride: 8,
            rate: Rate::Vertex,
        },
        VertexBinding {
            binding: 1,
            stride: 24,
            rate: Rate::Instance,
        },
    ];
    let attributes = [
        VertexAttribute {
            location: 0,
            binding: 0,
            format: Format::Rg32Sfloat,
            offset: 0,
        },
        VertexAttribute {
            location: 1,
            binding: 1,
            format: Format::Rg32Sfloat,
            offset: 0,
        },
        VertexAttribute {
            location: 2,
            binding: 1,
            format: Format::Rgba32Sfloat,
            offset: 8,
        },
    ];
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &bindings,
            vertex_attributes: &attributes,
            colors: &colors,
            ..Graphics::new(
                shader::<B>(Name::InstanceVert),
                Some(shader::<B>(Name::InstanceFrag)),
            )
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
            corners
                .write(frame)
                .copy_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
            rec.update_buffer(instances, 0, &per_instance);
            rec.update_buffer(indices, 0, &index_bytes);
            rec.barrier(&[
                Barrier::buffer(instances, Access::COPY_WRITE, Access::VERTEX_READ),
                Barrier::buffer(indices, Access::COPY_WRITE, Access::INDEX_READ),
                Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            {
                let clear = (Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep);
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[clear],
                        depth: None,
                    },
                );
                pass.bind_pipeline(pipeline);
                pass.bind_vertex_buffers(
                    0,
                    &[(corners.buffer(), corners.offset(SLOT)), (instances, 0)],
                );
                pass.bind_index_buffer(indices, 0, IndexType::U16);
                pass.draw_indexed(6, 2, 0, 0, 1);
            }
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            let want = if x < 4 {
                [255, 0, 51, 255]
            } else {
                [0, 255, 102, 255]
            };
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
        .create_texture(&TextureDesc::d2(
            format,
            SIZE,
            SIZE,
            TextureUsage::DEPTH_TARGET,
        ))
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

/// A near green quad over everything, the depth cleared, then a far red
/// one on the left: it lands, as nothing is nearer any more.
fn depth_clears_in_a_pass<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let Some(format) = [Format::D32Sfloat, Format::D24UnormS8Uint, Format::D16Unorm]
        .into_iter()
        .find(|&f| device.supports(f, TextureUsage::DEPTH_TARGET))
    else {
        return false;
    };
    let depth_texture = device
        .create_texture(&TextureDesc::d2(
            format,
            SIZE,
            SIZE,
            TextureUsage::DEPTH_TARGET,
        ))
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
                Barrier::discard(
                    depth_texture,
                    Access::DEPTH_WRITE | Access::SAMPLED_READ,
                    Access::DEPTH_WRITE,
                ),
            ]);
            {
                let desc = PassDesc {
                    colors: &[(Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep)],
                    depth: Some((Load::ClearDepth(1.0), Store::DontCare)),
                };
                let mut pass = rec.begin_pass(&target, &desc);
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.25));
                pass.draw(6, 1, 0, 0);
                pass.clear_depth(1.0);
                pass.push(0, &quad([-1.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.75));
                pass.draw(6, 1, 0, 0);
            }
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            assert_eq!(t, if x < 4 { RED } else { GREEN }, "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(texture);
    device.retire_texture(depth_texture);
    true
}

/// The top half drawn green over red, copied texel for texel into a second
/// texture, then blitted at half the size with linear filtering into a
/// third: rows stay where they were.
fn copies_and_blits<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    assert!(
        device.can_blit(Format::Rgba8Unorm, Filter::Linear),
        "every device blits RGBA8 linearly"
    );
    assert!(
        !device.can_blit(Format::Rg8Uint, Filter::Linear),
        "integers aren't filtered"
    );
    let (drawn, target) = color_target::<B>(device, None);
    let usage = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    let copied = device
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, SIZE, SIZE, usage))
        .expect("a texture");
    let half = SIZE / 2;
    let small = device
        .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, half, half, usage))
        .expect("a texture");
    let pipeline = quad_pipeline::<B>(device, None);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, (half * half) as usize, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let whole = Region::whole(Extent::new(SIZE, SIZE));
    let halved = Region::whole(Extent::new(half, half));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[Barrier::texture(drawn, Access::NONE, Access::COLOR_WRITE)]);
            {
                let clear = (Load::ClearColor([1.0, 0.0, 0.0, 1.0]), Store::Keep);
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[clear],
                        depth: None,
                    },
                );
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad([-1.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], 0.0));
                pass.draw(6, 1, 0, 0);
            }
            rec.barrier(&[
                // Says less than the texture's own, and may stand beside it.
                Barrier::memory(
                    Access::COLOR_WRITE | Access::DEPTH_WRITE,
                    Access::SAMPLED_READ | Access::COPY_READ,
                ),
                Barrier::texture(drawn, Access::COLOR_WRITE, Access::COPY_READ),
                Barrier::texture(copied, Access::NONE, Access::COPY_WRITE),
            ]);
            rec.copy_texture(drawn, whole, copied, whole);
            rec.barrier(&[
                Barrier::texture(copied, Access::COPY_WRITE, Access::COPY_READ),
                Barrier::texture(small, Access::NONE, Access::COPY_WRITE),
            ]);
            rec.blit_texture(copied, whole, small, halved, Filter::Linear);
            rec.barrier(&[Barrier::texture(
                small,
                Access::COPY_WRITE,
                Access::COPY_READ,
            )]);
            rec.copy_texture_to_buffer(small, halved, to, at);
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..half {
        let want = if y < half / 2 { GREEN } else { RED };
        let line = &read[(y * half) as usize..((y + 1) * half) as usize];
        assert!(line.iter().all(|&t| t == want), "row {y}: {line:?}");
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(drawn);
    device.retire_texture(copied);
    device.retire_texture(small);
    true
}

/// A compute pipeline writes a storage buffer through a set, with a push
/// constant and a part of a second one it only reads, whose length it
/// asks for; a copy brings it back.
fn compute_fills_storage<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    if !device.features().contains(Features::COMPUTE) {
        return false;
    }
    let storage = device
        .create_buffer(&BufferDesc::new(
            1024,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .expect("a buffer");
    let more = device
        .create_buffer(&BufferDesc::new(
            512,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .expect("a buffer");
    let added: [u32; 32] = std::array::from_fn(|i| 100 + u32::try_from(i).expect("small"));
    let layout = [0, 1].map(|binding| LayoutEntry {
        binding,
        kind: BindingKind::Storage,
    });
    let set = device
        .create_bind_set(
            &layout,
            &[
                (
                    0,
                    Resource::Storage {
                        buffer: storage,
                        offset: 0,
                        size: 1024,
                    },
                ),
                (
                    1,
                    Resource::Storage {
                        buffer: more,
                        offset: 256,
                        size: 128,
                    },
                ),
            ],
        )
        .expect("a set");
    let pipeline = device
        .create_compute_pipeline(&Compute {
            shader: shader::<B>(Name::LengthComp),
            sets: &[&layout],
            push: 16,
        })
        .expect("a pipeline");
    let mut readback = device
        .create_readback::<u32>(frames, 256, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let words = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.update_buffer(more, 256, bytes(&added).as_slice());
            rec.barrier(&[Barrier::buffer(
                more,
                Access::COPY_WRITE,
                Access::STORAGE_READ,
            )]);
            rec.bind_compute_pipeline(pipeline);
            rec.bind_set(0, &set, &[]);
            rec.push(0, &[3u32, 0, 0, 0]);
            rec.dispatch(4, 1, 1);
            rec.barrier(&[Barrier::buffer(
                storage,
                Access::STORAGE_WRITE,
                Access::COPY_READ,
            )]);
            rec.copy_buffer(
                storage,
                to,
                &[BufferCopy {
                    src_offset: 0,
                    dst_offset: at,
                    size: 1024,
                }],
            );
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for (i, &w) in (0u32..).zip(&words) {
        assert_eq!(w, i * 3 + 32 + 100 + i % 32, "word {i}");
    }
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    device.retire_buffer(storage);
    device.retire_buffer(more);
    true
}

/// A 3D texture kept in one layout ([`TextureUsage::GENERAL`]), sampled
/// and stored in the same dispatch, twice: a quarter added each time.
fn sampled_and_stored<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let needs = Features::COMPUTE | Features::STORAGE_TEXTURE;
    if !device.features().contains(needs) {
        return false;
    }
    let side = 4;
    let extent = Extent {
        width: side,
        height: side,
        depth: side,
    };
    let texture = device
        .create_texture(&TextureDesc {
            extent,
            dimension: majestix_core::desc::Dimension::D3,
            ..TextureDesc::d2(
                Format::Rgba8Unorm,
                side,
                side,
                TextureUsage::STORAGE
                    | TextureUsage::SAMPLED
                    | TextureUsage::GENERAL
                    | TextureUsage::COPY_SRC
                    | TextureUsage::COPY_DST,
            )
        })
        .expect("a texture");
    let sampler = device
        .create_sampler(&SamplerDesc::default())
        .expect("a sampler");
    let layout = [
        LayoutEntry {
            binding: 0,
            kind: BindingKind::StorageTexture,
        },
        LayoutEntry {
            binding: 1,
            kind: BindingKind::SampledTexture,
        },
    ];
    let set = device
        .create_bind_set(
            &layout,
            &[
                (0, Resource::Image { texture, mip: 0 }),
                (1, Resource::Sampled { texture, sampler }),
            ],
        )
        .expect("a set");
    let pipeline = device
        .create_compute_pipeline(&Compute {
            shader: shader::<B>(Name::GeneralComp),
            sets: &[&layout],
            push: 0,
        })
        .expect("a pipeline");
    let texels = (side * side * side) as usize;
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, texels, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let both = Access::STORAGE_WRITE | Access::SAMPLED_READ;
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[Barrier::discard(texture, Access::NONE, Access::COPY_WRITE)]);
            rec.clear_texture(texture, ClearValue::Color([0.0; 4]));
            rec.barrier(&[Barrier::texture(texture, Access::COPY_WRITE, both)]);
            rec.bind_compute_pipeline(pipeline);
            rec.bind_set(0, &set, &[]);
            rec.dispatch(1, 1, 1);
            rec.barrier(&[Barrier::texture(texture, both, both)]);
            rec.dispatch(1, 1, 1);
            rec.barrier(&[Barrier::texture(texture, both, Access::COPY_READ)]);
            // A slice at a time, as GL reads them.
            let slice = u64::from(side * side * 4);
            for z in 0..side {
                let region = Region {
                    z,
                    ..Region::whole(Extent::new(side, side))
                };
                rec.copy_texture_to_buffer(texture, region, to, at + u64::from(z) * slice);
            }
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    assert!(
        read.iter()
            .all(|t| t.iter().all(|&c| (127..=129).contains(&c))),
        "a half everywhere: {read:?}"
    );
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    device.retire_sampler(sampler);
    device.retire_texture(texture);
    true
}

/// Work outside the frames: a dispatch, a copy of its result after it,
/// read back without a frame; a CPU write copied and read back; a frame
/// that copies what a submission wrote.
fn submissions_outside_frames<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    if !device.features().contains(Features::COMPUTE) {
        return false;
    }
    let timeout = std::time::Duration::from_secs(30);
    let storage = device
        .create_buffer(&BufferDesc::new(
            1024,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .expect("a buffer");
    let back = device
        .create_buffer(&BufferDesc {
            memory: Memory::Readback,
            ..BufferDesc::new(1024, BufferUsage::COPY_DST)
        })
        .expect("a readback buffer");
    let up = device
        .create_buffer(&BufferDesc {
            memory: Memory::Upload,
            ..BufferDesc::new(64, BufferUsage::COPY_SRC)
        })
        .expect("an upload buffer");
    let layout = [LayoutEntry {
        binding: 0,
        kind: BindingKind::Storage,
    }];
    let set = device
        .create_bind_set(
            &layout,
            &[(
                0,
                Resource::Storage {
                    buffer: storage,
                    offset: 0,
                    size: 1024,
                },
            )],
        )
        .expect("a set");
    let pipeline = device
        .create_compute_pipeline(&Compute {
            shader: shader::<B>(Name::FillComp),
            sets: &[&layout],
            push: 16,
        })
        .expect("a pipeline");
    let fill = |factor: u32| {
        device
            .submit(&[], |rec| {
                rec.bind_compute_pipeline(pipeline);
                rec.bind_set(0, &set, &[]);
                rec.push(0, &[factor, 0, 0, 0]);
                rec.dispatch(4, 1, 1);
                Ok(())
            })
            .expect("submitted")
    };
    let copy = |rec: &mut B::Recording<'_>, from, size| {
        rec.copy_buffer(
            from,
            back,
            &[BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            }],
        );
        rec.barrier(&[Barrier::buffer(back, Access::COPY_WRITE, Access::HOST_READ)]);
    };

    // The copy names the dispatch: no barrier of its own.
    let first = fill(5);
    let second = device
        .submit(&[&first], |rec| {
            copy(rec, storage, 1024);
            Ok(())
        })
        .expect("submitted");
    assert!(second.wait(timeout).expect("waited"), "finished in time");
    assert!(second.is_done().expect("asked"));
    let mut words = [0u32; 256];
    device
        .read(&second, back, 0, &mut words)
        .expect("read back");
    for (i, &w) in (0u32..).zip(&words) {
        assert_eq!(w, i * 5, "word {i}");
    }

    let written = [7u32, 8, 9, 10];
    device.write(up, 16, &written).expect("written");
    let third = device
        .submit(&[], |rec| {
            copy(rec, up, 64);
            Ok(())
        })
        .expect("submitted");
    let mut got = [0u32; 4];
    device.read(&third, back, 16, &mut got).expect("read back");
    assert_eq!(got, written);
    drop((first, second, third));

    // A frame after a dispatch, copying its result into a readback ring.
    let mut ring = device
        .create_readback::<u32>(frames, 256, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (ring.buffer(), ring.offset(SLOT));
    let job = fill(6);
    let words = run_frame::<B, _>(
        frames,
        |frame, rec| {
            frame.after(&job).expect("after the job");
            rec.copy_buffer(
                storage,
                to,
                &[BufferCopy {
                    src_offset: 0,
                    dst_offset: at,
                    size: 1024,
                }],
            );
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| ring.read(frame).to_vec(),
    );
    for (i, &w) in (0u32..).zip(&words) {
        assert_eq!(w, i * 6, "word {i} in the frame");
    }
    drop(job);
    device.collect();
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    for buffer in [storage, back, up] {
        device.retire_buffer(buffer);
    }
    true
}

/// Regions only one slot reaches start their buffers; what the CPU writes
/// into one a copy brings into the other, read back.
fn mapped_region_of_a_slot<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let mut region = device
        .create_mapped_for::<u32>(SLOT, 64, BufferUsage::COPY_SRC)
        .expect("a mapped region");
    assert_eq!(
        region.offset(SLOT),
        0,
        "a region of one slot starts its buffer"
    );
    let mut readback = device
        .create_readback_for::<u32>(SLOT, 64, BufferUsage::COPY_DST)
        .expect("a readback region");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    assert_eq!(at, 0, "a readback region of one slot starts its buffer");
    let words = run_frame::<B, _>(
        frames,
        |frame, rec| {
            for (i, w) in (0u32..).zip(region.write(frame).iter_mut()) {
                *w = i * 7 + 1;
            }
            rec.copy_buffer(
                region.buffer(),
                to,
                &[BufferCopy {
                    src_offset: 0,
                    dst_offset: at,
                    size: 256,
                }],
            );
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for (i, &w) in (0u32..).zip(&words) {
        assert_eq!(w, i * 7 + 1, "word {i}");
    }
    true
}

/// Ranges placed in an arena, in device memory and where the CPU maps it,
/// land where they say (through staging where the backend copies); a
/// freed range comes back once its frame has finished.
fn arena_ranges<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    for memory in [Memory::Device, Memory::DeviceMapped] {
        let mut arena = device
            .create_arena::<u32>(64, BufferUsage::STORAGE, memory, Priority::Normal)
            .expect("an arena");
        let mut staging = device.create_staging(frames, 1024, 256);
        let first: Vec<u32> = (1..=16).collect();
        let second: Vec<u32> = (100..108).collect();
        let a = arena.alloc(&first).expect("room");
        let b = arena.alloc(&second).expect("room");
        assert_eq!((a.offset, b.offset), (0, 16), "first fit");
        let mut readback = device
            .create_readback::<u32>(frames, 24, BufferUsage::COPY_DST)
            .expect("a readback ring");
        let (to, at) = (readback.buffer(), readback.offset(SLOT));
        let buffer = arena.buffer();
        let words = run_frame::<B, _>(
            frames,
            |frame, rec| {
                staging
                    .prepare(frame, arena.pending_bytes())
                    .expect("staging room");
                if arena.record(frame, rec, &mut staging) {
                    rec.barrier(&[Barrier::buffer(
                        buffer,
                        Access::COPY_WRITE,
                        Access::COPY_READ,
                    )]);
                }
                rec.copy_buffer(
                    buffer,
                    to,
                    &[BufferCopy {
                        src_offset: 0,
                        dst_offset: at,
                        size: 24 * 4,
                    }],
                );
                rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
            },
            |frame| readback.read(frame).to_vec(),
        );
        arena.submitted();
        assert_eq!(
            &words[..16],
            first.as_slice(),
            "{memory:?}: the first range"
        );
        assert_eq!(
            &words[16..],
            second.as_slice(),
            "{memory:?}: the second range"
        );
        arena.free(a);
        run_frame::<B, _>(frames, |_, _| {}, |_| ());
        let again = arena.alloc(&first).expect("room");
        assert_eq!(again.offset, 0, "{memory:?}: the freed range comes back");
        arena.free(again);
        arena.free(b);
        run_frame::<B, _>(frames, |_, _| {}, |_| ());
        assert!(arena.is_unused(), "{memory:?}: every range back");
    }
    true
}

/// A depth texture cleared to 0.7 outside a pass hides a far red quad
/// below a near green one (at either depth range: 0.25 and 0.75 land at
/// 0.625 and 0.875 where depth runs from -1); colour, unsigned and signed
/// textures cleared read back their values.
fn textures_cleared<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    assert!(device.can_filter(Format::Rgba8Unorm) && !device.can_filter(Format::R32Uint));
    assert!(device.can_blend(Format::Rgba8Unorm) && !device.can_blend(Format::R32Sint));
    let Some(format) = [Format::D32Sfloat, Format::D24UnormS8Uint, Format::D16Unorm]
        .into_iter()
        .find(|&f| device.supports(f, TextureUsage::DEPTH_TARGET))
    else {
        return false;
    };
    let depth_texture = device
        .create_texture(&TextureDesc::d2(
            format,
            SIZE,
            SIZE,
            TextureUsage::DEPTH_TARGET | TextureUsage::COPY_DST,
        ))
        .expect("a depth texture");
    let (drawn, target) = color_target::<B>(device, Some(depth_texture));
    let pipeline = quad_pipeline::<B>(device, Some(format));
    let usage = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    let cleared: Vec<(B::Texture, [f32; 4])> = [
        (Format::Rgba8Unorm, [1.0, 0.0, 0.0, 1.0]),
        (Format::R32Uint, [7.0, 0.0, 0.0, 0.0]),
        (Format::R32Sint, [-5.0, 0.0, 0.0, 0.0]),
    ]
    .into_iter()
    .map(|(f, value)| {
        let texture = device
            .create_texture(&TextureDesc::d2(f, SIZE, SIZE, usage))
            .expect("a texture");
        (texture, value)
    })
    .collect();
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, 4 * TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let whole = Region::whole(Extent::new(SIZE, SIZE));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            let mut first: Vec<Barrier<B>> = cleared
                .iter()
                .map(|&(t, _)| Barrier::discard(t, Access::NONE, Access::COPY_WRITE))
                .collect();
            first.push(Barrier::discard(
                depth_texture,
                Access::NONE,
                Access::COPY_WRITE,
            ));
            first.push(Barrier::texture(drawn, Access::NONE, Access::COLOR_WRITE));
            rec.barrier(&first);
            rec.clear_texture(depth_texture, ClearValue::Depth(0.7));
            for &(texture, value) in &cleared {
                rec.clear_texture(texture, ClearValue::Color(value));
            }
            let mut next: Vec<Barrier<B>> = cleared
                .iter()
                .map(|&(t, _)| Barrier::texture(t, Access::COPY_WRITE, Access::COPY_READ))
                .collect();
            next.push(Barrier::texture(
                depth_texture,
                Access::COPY_WRITE,
                Access::DEPTH_WRITE,
            ));
            rec.barrier(&next);
            {
                let desc = PassDesc {
                    colors: &[(Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep)],
                    depth: Some((Load::Keep, Store::DontCare)),
                };
                let mut pass = rec.begin_pass(&target, &desc);
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad([-1.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], 0.25));
                pass.draw(6, 1, 0, 0);
                pass.push(0, &quad([-1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.75));
                pass.draw(6, 1, 0, 0);
            }
            rec.barrier(&[Barrier::texture(
                drawn,
                Access::COLOR_WRITE,
                Access::COPY_READ,
            )]);
            let bytes = u64::from(SIZE * SIZE * 4);
            rec.copy_texture_to_buffer(drawn, whole, to, at);
            for (i, &(texture, _)) in (1u64..).zip(&cleared) {
                rec.copy_texture_to_buffer(texture, whole, to, at + i * bytes);
            }
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        let want = if y < SIZE / 2 { GREEN } else { BLACK };
        assert!(
            row(&read, y).iter().all(|&t| t == want),
            "row {y}: {:?}",
            row(&read, y)
        );
    }
    let part = |i: usize| &read[i * TEXELS..(i + 1) * TEXELS];
    assert!(part(1).iter().all(|&t| t == RED), "colour: {:?}", part(1));
    assert!(
        part(2).iter().all(|&t| u32::from_le_bytes(t) == 7),
        "unsigned: {:?}",
        part(2)
    );
    assert!(
        part(3).iter().all(|&t| i32::from_le_bytes(t) == -5),
        "signed: {:?}",
        part(3)
    );
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(drawn);
    device.retire_texture(depth_texture);
    for (texture, _) in cleared {
        device.retire_texture(texture);
    }
    true
}

fn bytes<T: Pod>(data: &[T]) -> Vec<u8> {
    as_bytes(data).to_vec()
}

/// Runs every case, or those the first argument is part of the name of,
/// counting what ran and failed.
pub fn run_cases<B: Shaders>(
    device: &B::Device,
    frames: &mut B::Frames,
    ran: &mut u32,
    failed: &mut u32,
) {
    let only = std::env::args().nth(1).unwrap_or_default();
    for (name, case) in cases::<B>() {
        if !name.contains(&only) {
            continue;
        }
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
