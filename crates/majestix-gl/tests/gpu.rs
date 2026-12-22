//! The layer on a real driver: a hidden window, a GL 4.6 core and a 3.3
//! core context, every case on each. Without a GL driver the run says so
//! and passes.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::atomic::Ordering;

use majestix_gl::desc::{
    Access, BindingKind, BufferCopy, BufferDesc, BufferUsage, Cull, Extent, Format, FrontFace,
    IndexType, LayoutEntry, Load, Memory, PassDesc, Priority, Rate, Region, SamplerDesc, Store,
    TextureDesc, TextureUsage, Transition, VertexAttribute, VertexBinding,
};
use majestix_gl::numerobis::gl::Capability;
use majestix_gl::{
    Arena, CacheStats, Compute, Counter, Device, Error, Frames, Graphics, Mapped, Pacing,
    PipelineBatch, Presenter, Resource, Shader, Staging, Target, Texture, View,
};

const SIZE: u32 = 8;

/// A full-screen triangle (Vulkan NDC, y down) in the colour of the push
/// constants.
const FLAT_VS: &str = "#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}";
const FLAT_FS: &str = "#version 330 core
layout(std140) uniform _push { vec4 color; };
out vec4 o;
void main() { o = color; }";

/// The triangle in `pos`, as given.
const POS_VS: &str = "#version 330 core
layout(location = 0) in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";

/// Per-instance colours through `SPIRV_Cross_BaseInstance` and an
/// instanced attribute.
const INSTANCE_VS: &str = "#version 330 core
layout(location = 0) in vec2 pos;
layout(location = 1) in vec4 tint;
uniform int SPIRV_Cross_BaseInstance;
flat out vec4 color;
flat out int instance;
void main() {
    gl_Position = vec4(pos, 0.0, 1.0);
    color = tint;
    instance = gl_InstanceID + SPIRV_Cross_BaseInstance;
}";
const INSTANCE_FS: &str = "#version 330 core
flat in vec4 color;
flat in int instance;
out vec4 o;
void main() { o = vec4(color.rgb, float(instance) / 255.0); }";

/// A texture times a uniform.
const SAMPLE_FS: &str = "#version 330 core
uniform sampler2D _s0_b0;
layout(std140) uniform _s0_b1 { vec4 scale; };
out vec4 o;
void main() { o = texelFetch(_s0_b0, ivec2(gl_FragCoord.xy) / 4, 0) * scale; }";

const FILL_CS: &str = "#version 430 core
layout(local_size_x = 64) in;
layout(std430) buffer _s0_b0 { uint data[]; };
void main() { data[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 2u; }";

/// A case's name and body.
mod common;

type Case = (&'static str, fn(&Device));

const CASES: [Case; 16] = [
    ("rows lie as in Vulkan", rows_lie_as_in_vulkan),
    ("winding follows Vulkan", winding_follows_vulkan),
    ("sets bind by name", sets_bind_by_name),
    ("instances and vertex offsets", instances_and_vertex_offsets),
    ("mapped rings per frame", mapped_rings_per_frame),
    ("copies and fills", copies_and_fills),
    ("compute writes storage", compute_writes_storage),
    ("indirect draws", indirect_draws),
    ("stale handles panic", stale_handles_panic),
    (
        "staging and arenas write unsynchronized",
        staging_and_arenas_over_frames,
    ),
    (
        "the presenter fences after the swap",
        presenter_fences_after_the_swap,
    ),
    ("memory budget", memory_budget),
    ("compressed uploads", compressed_uploads),
    ("queries time and count", queries_time_and_count),
    ("program cache and batches", program_cache_and_batches),
    (
        "image features follow the plan",
        image_features_follow_the_plan,
    ),
];

fn main() {
    let (mut ran, mut failed) = (0u32, 0u32);
    common::on_contexts(&common::ALL, |device, name| {
        println!("\n== {name} ==");
        for (case, run) in CASES {
            ran += 1;
            let errors = common::GL_ERRORS.load(Ordering::SeqCst);
            let ran_through = catch_unwind(AssertUnwindSafe(|| run(device))).is_ok();
            let ok = ran_through && common::GL_ERRORS.load(Ordering::SeqCst) == errors;
            println!("  {} {case}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                failed += 1;
            }
        }
    });
    println!("\n{ran} cases, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}

fn color_target(device: &Device) -> (Texture, Target) {
    let texture = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            SIZE,
            SIZE,
            TextureUsage::COLOR_TARGET | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .expect("a texture");
    let target = device
        .create_target(&[View::whole(texture)], None)
        .expect("a target");
    (texture, target)
}

fn read(device: &Device, texture: Texture) -> Vec<[u8; 4]> {
    let mut bytes = vec![0u8; (SIZE * SIZE * 4) as usize];
    device.read_texture(texture, Region::whole(texture.extent()), &mut bytes);
    bytes.as_chunks::<4>().0.to_vec()
}

fn vertices(device: &Device, data: &[f32]) -> majestix_gl::Buffer {
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_ne_bytes()).collect();
    let buffer = device
        .create_buffer(&BufferDesc {
            size: bytes.len() as u64,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: Memory::Device,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    device.write_buffer(buffer, 0, &bytes);
    buffer
}

const CLEAR: (Load, Store) = (Load::ClearColor([0.0, 0.0, 0.0, 0.0]), Store::Keep);

/// One frame that runs `body` in a pass on `target`.
fn frame_pass(
    device: &Device,
    target: &Target,
    body: impl FnOnce(&mut majestix_gl::InPass<'_, '_>),
) {
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    {
        let mut pass = rec.begin_pass(
            target,
            &PassDesc {
                colors: &[CLEAR],
                depth: None,
            },
        );
        body(&mut pass);
    }
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
}

fn rows_lie_as_in_vulkan(device: &Device) {
    let (texture, target) = color_target(device);
    // The top half in Vulkan's NDC: y from -1 to 0.
    let quad = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 0.0]);
    let binding = [VertexBinding {
        binding: 0,
        stride: 8,
        rate: Rate::Vertex,
    }];
    let attribute = [VertexAttribute {
        location: 0,
        binding: 0,
        format: Format::Rg32Sfloat,
        offset: 0,
    }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &binding,
            vertex_attributes: &attribute,
            colors: &colors,
            ..Graphics::new(Shader::new(POS_VS), Some(Shader::new(FLAT_FS)))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(quad, 0)]);
        pass.push_constants(0, &[1.0f32, 0.0, 0.0, 1.0]);
        pass.draw(3, 1, 0, 0);
    });
    let px = read(device, texture);
    assert_eq!(px[0], [255, 0, 0, 255], "row 0 is the top");
    assert_eq!(
        px[(SIZE * (SIZE - 1)) as usize],
        [0, 0, 0, 0],
        "the last row is the bottom"
    );
    device.retire(pipeline);
    device.retire(quad);
    device.retire(target);
    device.retire(texture);
}

fn winding_follows_vulkan(device: &Device) {
    let (texture, target) = color_target(device);
    // Top-left, top-right, bottom-left: clockwise on a y-down screen.
    let tri = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
    let binding = [VertexBinding {
        binding: 0,
        stride: 8,
        rate: Rate::Vertex,
    }];
    let attribute = [VertexAttribute {
        location: 0,
        binding: 0,
        format: Format::Rg32Sfloat,
        offset: 0,
    }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    for (front, drawn) in [
        (FrontFace::CounterClockwise, false),
        (FrontFace::Clockwise, true),
    ] {
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                vertex_bindings: &binding,
                vertex_attributes: &attribute,
                colors: &colors,
                cull: Cull::Back,
                front_face: front,
                ..Graphics::new(Shader::new(POS_VS), Some(Shader::new(FLAT_FS)))
            })
            .expect("a pipeline");
        frame_pass(device, &target, |pass| {
            pass.bind_pipeline(pipeline);
            pass.bind_vertex_buffers(0, &[(tri, 0)]);
            pass.push_constants(0, &[0.0f32, 1.0, 0.0, 1.0]);
            pass.draw(3, 1, 0, 0);
        });
        let hit = read(device, texture)[0] == [0, 255, 0, 255];
        assert_eq!(hit, drawn, "front face {front:?}");
        device.retire(pipeline);
    }
    device.retire(tri);
    device.retire(target);
    device.retire(texture);
}

fn sets_bind_by_name(device: &Device) {
    let (texture, target) = color_target(device);
    let source = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .expect("a texture");
    let texels: [u8; 16] = [
        200, 0, 0, 255, 0, 200, 0, 255, 0, 0, 200, 255, 200, 200, 200, 255,
    ];
    device.write_texture(source, Region::whole(source.extent()), &texels);
    let sampler = device
        .create_sampler(&SamplerDesc::default())
        .expect("a sampler");
    let uniform = device
        .create_buffer(&BufferDesc {
            size: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            memory: Memory::Device,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    device.write_buffer(uniform, 0, &bytes_of(&[0.5f32, 1.0, 1.0, 1.0]));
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
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(Shader::new(FLAT_VS), Some(Shader::new(SAMPLE_FS)))
        })
        .expect("a pipeline");
    let set = device.create_bind_set(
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
                    buffer: uniform,
                    offset: 0,
                    size: 16,
                },
            ),
        ],
    );
    frame_pass(device, &target, |pass| {
        // Bound before the pipeline: it goes to the pipeline's slots.
        pass.bind_set(0, &set, &[]);
        pass.bind_pipeline(pipeline);
        pass.draw(3, 1, 0, 0);
    });
    let px = read(device, texture);
    // Texel (0, 0) halved in red; texel (1, 1) in the bottom right.
    assert_eq!(px[0], [100, 0, 0, 255]);
    assert_eq!(px[(SIZE * SIZE - 1) as usize], [100, 200, 200, 255]);
    device.retire(pipeline);
    device.retire(uniform);
    device.retire(sampler);
    device.retire(source);
    device.retire(target);
    device.retire(texture);
}

fn instances_and_vertex_offsets(device: &Device) {
    let (texture, target) = color_target(device);
    // Two triangles' worth: the second (from vertex 3) covers the screen.
    let tri = vertices(
        device,
        &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0,
        ],
    );
    let tints = vertices(device, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    let indices = device
        .create_buffer(&BufferDesc {
            size: 8,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            memory: Memory::Device,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    device.write_buffer(indices, 0, &bytes_of(&[0u16, 1, 2, 0]));
    let bindings = [
        VertexBinding {
            binding: 0,
            stride: 8,
            rate: Rate::Vertex,
        },
        VertexBinding {
            binding: 1,
            stride: 16,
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
            format: Format::Rgba32Sfloat,
            offset: 0,
        },
    ];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &bindings,
            vertex_attributes: &attributes,
            colors: &colors,
            ..Graphics::new(Shader::new(INSTANCE_VS), Some(Shader::new(INSTANCE_FS)))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(tri, 0), (tints, 0)]);
        pass.bind_index_buffer(indices, 0, IndexType::U16);
        // Vertex offset 3, first instance 1: the blue tint, instance 1.
        pass.draw_indexed(3, 1, 0, 3, 1);
    });
    let px = read(device, texture);
    assert_eq!(px[0], [0, 0, 255, 1], "tint and instance of instance 1");
    device.retire(pipeline);
    device.retire(tri);
    device.retire(tints);
    device.retire(indices);
    device.retire(target);
    device.retire(texture);
}

fn mapped_rings_per_frame(device: &Device) {
    let mut frames = Frames::new(device, 2);
    let mut ring: Mapped<u32> = Mapped::new(
        device,
        &frames,
        4,
        BufferUsage::COPY_SRC | BufferUsage::UNIFORM,
    )
    .expect("a ring");
    let out = device
        .create_buffer(&BufferDesc {
            size: 16 * 4,
            usage: BufferUsage::COPY_DST,
            memory: Memory::Readback,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    for n in 0..4u32 {
        let frame = frames.begin().expect("a frame");
        ring.write(&frame)
            .copy_from_slice(&[n, n + 1, n + 2, n + 3]);
        let mut rec = frame.record();
        let src = ring.offset(frame.slot());
        rec.copy_buffer(
            ring.buffer(),
            out,
            &[BufferCopy {
                src_offset: src,
                dst_offset: u64::from(n) * 16,
                size: 16,
            }],
        );
        let done = rec.finish().expect("recorded");
        frame.submit(done).expect("submitted");
    }
    frames.wait_idle().expect("idle");
    let mut back = [0u8; 64];
    device.read_buffer(out, 0, &mut back);
    let words: Vec<u32> = back
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_ne_bytes(*c))
        .collect();
    let want: Vec<u32> = (0..4).flat_map(|n| [n, n + 1, n + 2, n + 3]).collect();
    assert_eq!(words, want);
    println!("        (ring persistent: {})", ring.is_persistent());
    device.retire(out);
}

fn copies_and_fills(device: &Device) {
    let desc = BufferDesc {
        size: 64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: Memory::Device,
        priority: Priority::Normal,
    };
    let a = device.create_buffer(&desc).expect("a buffer");
    let b = device.create_buffer(&desc).expect("a buffer");
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    rec.fill_buffer(a, 0, 64, 0xAABB_CCDD);
    rec.update_buffer(a, 8, &[7u32, 8]);
    rec.copy_buffer(
        a,
        b,
        &[BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: 64,
        }],
    );
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
    let mut back = [0u8; 16];
    device.read_buffer(b, 0, &mut back);
    assert_eq!(&back[..4], &0xAABB_CCDDu32.to_ne_bytes());
    assert_eq!(&back[8..12], &7u32.to_ne_bytes());
    device.retire(a);
    device.retire(b);
}

fn compute_writes_storage(device: &Device) {
    if !device.has(Capability::ComputeShader) || !device.has(Capability::StorageBuffer) {
        println!("        (no compute here)");
        return;
    }
    let buffer = device
        .create_buffer(&BufferDesc {
            size: 256 * 4,
            usage: BufferUsage::STORAGE,
            memory: Memory::Readback,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    let layout = [LayoutEntry {
        binding: 0,
        kind: BindingKind::Storage,
    }];
    let pipeline = device
        .create_compute_pipeline(&Compute {
            shader: Shader::new(FILL_CS),
            sets: &[&layout],
            push: 0,
        })
        .expect("a pipeline");
    let set = device.create_bind_set(
        &layout,
        &[(
            0,
            Resource::Storage {
                buffer,
                offset: 0,
                size: 256 * 4,
            },
        )],
    );
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    rec.bind_compute_pipeline(pipeline);
    rec.bind_set(0, &set, &[]);
    rec.dispatch(4, 1, 1);
    rec.barrier(&[Transition::new(Access::STORAGE_WRITE, Access::HOST_READ)]);
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
    let mut back = vec![0u8; 256 * 4];
    device.read_buffer(buffer, 0, &mut back);
    let last = u32::from_ne_bytes([back[1020], back[1021], back[1022], back[1023]]);
    assert_eq!(last, 255 * 2);
    device.retire(pipeline);
    device.retire(buffer);
}

fn indirect_draws(device: &Device) {
    if !device.has(Capability::DrawIndirect) {
        println!("        (no indirect draws here)");
        return;
    }
    let (texture, target) = color_target(device);
    let quad = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
    // Two commands: an empty one, then the triangle.
    let commands: [u32; 8] = [0, 1, 0, 0, 3, 1, 0, 0];
    let indirect = device
        .create_buffer(&BufferDesc {
            size: 32,
            usage: BufferUsage::INDIRECT | BufferUsage::COPY_DST,
            memory: Memory::Device,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    device.write_buffer(indirect, 0, &bytes_of(&commands));
    let binding = [VertexBinding {
        binding: 0,
        stride: 8,
        rate: Rate::Vertex,
    }];
    let attribute = [VertexAttribute {
        location: 0,
        binding: 0,
        format: Format::Rg32Sfloat,
        offset: 0,
    }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &binding,
            vertex_attributes: &attribute,
            colors: &colors,
            ..Graphics::new(Shader::new(POS_VS), Some(Shader::new(FLAT_FS)))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(quad, 0)]);
        pass.push_constants(0, &[0.0f32, 0.0, 1.0, 1.0]);
        pass.draw_indirect(indirect, 0, 2, 16);
    });
    assert_eq!(read(device, texture)[0], [0, 0, 255, 255]);
    device.retire(pipeline);
    device.retire(quad);
    device.retire(indirect);
    device.retire(target);
    device.retire(texture);
}

fn stale_handles_panic(device: &Device) {
    let buffer = device
        .create_buffer(&BufferDesc {
            size: 4,
            usage: BufferUsage::COPY_DST,
            memory: Memory::Device,
            priority: Priority::Normal,
        })
        .expect("a buffer");
    device.retire(buffer);
    let stale = common::catch_quietly(|| device.write_buffer(buffer, 0, &[0; 4]));
    assert!(stale.is_err(), "a retired buffer was written");
}

fn bytes_of<T: majestix_gl::numerobis::elem::Pod>(data: &[T]) -> Vec<u8> {
    majestix_gl::numerobis::elem::as_bytes(data).to_vec()
}

/// Staging pushes and arena ranges, mapped unsynchronized, over more
/// frames than the ring has slots: each frame's bytes land, and ranges
/// freed come back once their frame is done.
fn staging_and_arenas_over_frames(device: &Device) {
    for memory in [Memory::Upload, Memory::Device] {
        let mut frames = Frames::new(device, 2);
        let mut staging = Staging::new(device, &frames, 1 << 20, 256);
        let mut arena: Arena<u32> =
            Arena::new(device, 16, BufferUsage::COPY_SRC, memory, Priority::Normal)
                .expect("an arena");
        let rounds = 8u32;
        let out = device
            .create_buffer(&BufferDesc {
                size: u64::from(rounds) * 32,
                usage: BufferUsage::COPY_DST,
                memory: Memory::Readback,
                priority: Priority::Normal,
            })
            .expect("a buffer");
        for n in 0..rounds {
            let frame = frames.begin().expect("a frame");
            staging.prepare(&frame, 64).expect("room");
            let pushed: Vec<u8> = (0..4).flat_map(|k| (n * 10 + k).to_ne_bytes()).collect();
            let (buffer, at) = staging.push(&frame, &pushed, 4).expect("pushed");
            // 16 elements: the ranges of the frames in flight plus this
            // one fit only if freed ones come back.
            let range = arena
                .alloc(&[n + 100, n + 101, n + 102, n + 103])
                .expect("a range");
            let mut rec = frame.record();
            let dst = u64::from(n) * 32;
            rec.copy_buffer(
                buffer,
                out,
                &[BufferCopy {
                    src_offset: at,
                    dst_offset: dst,
                    size: 16,
                }],
            );
            rec.copy_buffer(
                arena.buffer(),
                out,
                &[BufferCopy {
                    src_offset: u64::from(range.offset) * 4,
                    dst_offset: dst + 16,
                    size: 16,
                }],
            );
            let done = rec.finish().expect("recorded");
            arena.free(range);
            frame.submit(done).expect("submitted");
        }
        frames.wait_idle().expect("idle");
        let mut back = vec![0u8; rounds as usize * 32];
        device.read_buffer(out, 0, &mut back);
        let words: Vec<u32> = back
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect();
        let want: Vec<u32> = (0..rounds)
            .flat_map(|n| {
                [
                    n * 10,
                    n * 10 + 1,
                    n * 10 + 2,
                    n * 10 + 3,
                    n + 100,
                    n + 101,
                    n + 102,
                    n + 103,
                ]
            })
            .collect();
        assert_eq!(words, want, "{memory:?}");
        device.retire(out);
    }
}

/// A hundred presents: each blits and swaps, the frame fenced after the
/// swap (even a failed one); pacing reaches the host only through its
/// setter.
fn presenter_fences_after_the_swap(device: &Device) {
    let swaps = Rc::new(Cell::new(0u32));
    let counted = swaps.clone();
    let mut presenter = Presenter::new(device, Format::Rgba8Unorm, move || {
        counted.set(counted.get() + 1);
        if counted.get() == 50 {
            return Err(Error::Present("a lost surface, once".into()));
        }
        Ok(())
    });
    assert!(!presenter.set_pacing(Pacing::Uncapped).expect("no setter"));
    let mut frames = Frames::new(device, 2);
    let window = Extent::new(SIZE, SIZE);
    for n in 1..=100u32 {
        let frame = frames.begin().expect("a frame");
        let acquired = presenter
            .acquire(&frame, window)
            .expect("acquired")
            .expect("not minimized");
        let rec = frame.record();
        let done = rec.finish().expect("recorded");
        let shown = presenter.present(frame, done, acquired);
        assert_eq!(shown.is_err(), n == 50, "present {n}: {shown:?}");
    }
    frames.wait_idle().expect("idle");
    assert_eq!(swaps.get(), 100);
    let asked = Rc::new(Cell::new(None));
    let seen = asked.clone();
    let mut presenter = presenter.with_interval(move |pacing| {
        seen.set(Some(pacing));
        Ok(true)
    });
    assert!(presenter.set_pacing(Pacing::LowLatency).expect("set"));
    assert_eq!(asked.get(), Some(Pacing::LowLatency));
}

/// What is left of the GPU's memory, where the driver says.
fn memory_budget(device: &Device) {
    let budget = device.memory_budget();
    println!("        ({budget:?})");
    if device.plan().offer.has_extension("GL_NVX_gpu_memory_info") {
        let budget = budget.expect("NVX memory info");
        assert!(budget.available > 0);
    }
}

/// Block-compressed textures made and filled from memory, from a buffer
/// and through the upload helpers, without a GL error.
fn compressed_uploads(device: &Device) {
    use majestix_core::image::{ImageBuf, Layout, upload};
    use majestix_gl::desc::{BlockFormat, Dimension};
    let usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
    let mut made = 0;
    for (format, dimension, layers) in [
        (BlockFormat::Bc1RgbaUnorm, Dimension::D2Array, 2),
        (BlockFormat::Bc4Unorm, Dimension::D2, 1),
        (BlockFormat::Bc7Srgb, Dimension::Cube, 6),
        (BlockFormat::Etc2Rgba8Unorm, Dimension::D2, 1),
    ] {
        if !device.supports_block(format, usage) {
            println!("        (no {format:?} here)");
            continue;
        }
        let extent = if dimension == Dimension::Cube {
            Extent::new(12, 12)
        } else {
            Extent::new(20, 12)
        };
        let layout = Layout::new(format, extent, 3, layers, dimension).expect("a layout");
        let mut image = ImageBuf::zeroed(layout);
        for (i, b) in image.bytes_mut().iter_mut().enumerate() {
            *b = u8::try_from(i % 251).expect("below 251");
        }
        let texture = device
            .create_texture_for(&layout, usage, Priority::Normal)
            .expect("made")
            .expect("supported");
        assert_eq!(texture.block_format(), Some(format));
        // From memory, subresource by subresource.
        for mip in 0..layout.mips() {
            for layer in 0..layers {
                let sub = layout.subresource(mip, layer).expect("in range");
                let region = Region {
                    mip,
                    layer,
                    x: 0,
                    y: 0,
                    z: 0,
                    extent: sub.extent,
                };
                device.write_texture(
                    texture,
                    region,
                    image.subresource(mip, layer).expect("in range"),
                );
            }
        }
        // From a buffer, through the helpers.
        let done = upload::upload_image::<majestix_gl::OpenGl>(
            device,
            &[],
            texture,
            &image.data(),
            Access::SAMPLED_READ,
        )
        .expect("uploaded");
        drop(done);
        device.retire(texture);
        made += 1;
    }
    println!("        ({made} compressed formats)");
}

fn queries_time_and_count(device: &Device) {
    let (texture, target) = color_target(device);
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            colors: &colors,
            ..Graphics::new(Shader::new(FLAT_VS), Some(Shader::new(FLAT_FS)))
        })
        .expect("a pipeline");
    let query = || device.create_query().expect("a query");
    let marks = [query(), query()];
    let (any, vertices, fragments) = (query(), query(), query());
    let statistics = device.counts(Counter::VertexShaderInvocations);
    assert_eq!(
        statistics,
        device.has(Capability::PipelineStatistics),
        "statistics as the plan says"
    );
    frame_pass(device, &target, |pass| {
        if device.timestamps() {
            pass.write_timestamp(marks[0]);
        }
        pass.begin_query(Counter::AnySamplesPassed, any);
        if statistics {
            pass.begin_query(Counter::VertexShaderInvocations, vertices);
            pass.begin_query(Counter::FragmentShaderInvocations, fragments);
        }
        pass.bind_pipeline(pipeline);
        pass.push_constants(0, &[0.0f32, 1.0, 0.0, 1.0]);
        pass.draw(3, 1, 0, 0);
        pass.end_query(Counter::AnySamplesPassed);
        if statistics {
            pass.end_query(Counter::VertexShaderInvocations);
            pass.end_query(Counter::FragmentShaderInvocations);
        }
        if device.timestamps() {
            pass.write_timestamp(marks[1]);
        }
        let twice = common::catch_quietly(|| {
            pass.end_query(Counter::AnySamplesPassed);
        });
        assert!(twice.is_err(), "a query ended twice");
    });
    assert_eq!(
        device.query_results(&[any]),
        Some(vec![1]),
        "samples passed"
    );
    if device.timestamps() {
        let t = device.query_results(&marks).expect("written after idle");
        assert!(t[1] >= t[0], "time runs forward: {t:?}");
    }
    if statistics {
        let n = device
            .query_results(&[vertices, fragments])
            .expect("counted after idle");
        assert!(n[0] >= 3, "three vertices at least: {n:?}");
        assert!(n[1] >= u64::from(SIZE * SIZE), "every pixel shaded: {n:?}");
    }
    for q in marks.into_iter().chain([any, vertices, fragments]) {
        device.retire(q);
    }
    let stale = common::catch_quietly(|| device.query_results(&[any]));
    assert!(stale.is_err(), "a retired query was read");
    device.retire(pipeline);
    device.retire(target);
    device.retire(texture);
}

/// A batch starts every program before waiting on any, errors in their
/// place; the cache brings the programs back from binaries, which draw as
/// the compiled ones did.
fn program_cache_and_batches(device: &Device) {
    use majestix_gl::desc::{ColorTarget, Constant};
    println!(
        "        (parallel compile: {})",
        device.compiles_in_parallel()
    );
    let on = device.load_program_cache(&[]);
    if !on {
        println!("        (no program binaries here)");
    }
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let flat = Graphics {
        colors: &colors,
        ..Graphics::new(Shader::new(FLAT_VS), Some(Shader::new(FLAT_FS)))
    };
    // Another source (a constant defined): another program.
    let constants = [(3, Constant::Uint(1))];
    let other = Graphics {
        colors: &colors,
        ..Graphics::new(
            Shader::new(FLAT_VS),
            Some(Shader {
                constants: &constants,
                ..Shader::new(FLAT_FS)
            }),
        )
    };
    let broken = Graphics {
        colors: &colors,
        ..Graphics::new(
            Shader::new(FLAT_VS),
            Some(Shader::new("#version 330 core\nvoid main() { nope; }")),
        )
    };
    let mut batch = PipelineBatch::new(device);
    let a = batch.add_graphics(&flat);
    let bad = batch.add_graphics(&broken);
    let b = batch.add_graphics(&other);
    assert_eq!(batch.len(), 3);
    assert!(batch.ready_count() <= 3);
    let mut made = batch.finish();
    assert!(
        matches!(
            &made[bad],
            Err(Error::Compile {
                stage: "fragment",
                ..
            })
        ),
        "{:?}",
        made[bad]
    );
    let b = made.remove(b).expect("the other pipeline");
    let a = made.remove(a).expect("the flat pipeline");
    device.retire(a);
    device.retire(b);

    let saved = device.program_cache_bytes();
    if on {
        assert_eq!(
            device.program_cache_stats(),
            CacheStats {
                hits: 0,
                misses: 3,
                rejected: 0
            }
        );
        assert!(!saved.is_empty(), "two programs kept");
    } else {
        assert_eq!(saved, Vec::<u8>::new());
    }

    // The next run: the flat program from its binary.
    assert_eq!(device.load_program_cache(&saved), on);
    let (texture, target) = color_target(device);
    let pipeline = device.create_graphics_pipeline(&flat).expect("a pipeline");
    if on {
        assert_eq!(device.program_cache_stats().hits, 1, "loaded, not compiled");
        assert_eq!(device.program_cache_bytes(), saved, "nothing new to keep");
    }
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.push_constants(0, &[0.0f32, 1.0, 0.0, 1.0]);
        pass.draw(3, 1, 0, 0);
    });
    assert!(
        read(device, texture).iter().all(|&p| p == [0, 255, 0, 255]),
        "the cached program draws and its push block is bound"
    );
    device.retire(pipeline);
    device.retire(target);
    device.retire(texture);

    // Data cut short is dropped: compiled again.
    device.load_program_cache(&saved[..saved.len() / 2]);
    let pipeline = device.create_graphics_pipeline(&flat).expect("a pipeline");
    assert_eq!(device.program_cache_stats().hits, 0);
    device.retire(pipeline);

    // A batch dropped unfinished deletes what it started.
    let mut dropped = PipelineBatch::new(device);
    dropped.add_graphics(&flat);
    drop(dropped);
}

/// The image features follow what numerobis granted, the stages' limits
/// read from the context.
fn image_features_follow_the_plan(device: &Device) {
    use majestix_core::backend::Features;
    let features = device.features();
    for (cap, feature) in [
        (Capability::ImageInVertex, Features::STORES_IN_VERTEX),
        (Capability::ImageInFragment, Features::STORES_IN_FRAGMENT),
        (
            Capability::ImageExtendedFormats,
            Features::STORAGE_TEXTURE_EXTENDED_FORMATS,
        ),
        (
            Capability::ImageWriteWithoutFormat,
            Features::STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT,
        ),
        (
            Capability::ImageReadWithoutFormat,
            Features::STORAGE_TEXTURE_READ_WITHOUT_FORMAT,
        ),
    ] {
        let granted = device.has(cap);
        println!("        ({cap:?}: {granted})");
        assert_eq!(features.contains(feature), granted, "{cap:?}");
    }
}
