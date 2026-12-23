//! Indirect draws and dispatches, scissors, fills, mips and copied depth.

use majestix_core::backend::{
    Barrier, Commands, Compute, Device, Features, Graphics, InPass, Mapped, Recording, Resource,
};
use majestix_core::desc::{
    Access, BindingKind, BufferCopy, BufferDesc, BufferUsage, ColorTarget, Dimension, Extent,
    Filter, Format, IndexType, LayoutEntry, Load, PassDesc, Rate, Rect, Region, Store, TextureDesc,
    TextureUsage, VertexAttribute, VertexBinding,
};
use numerobis::elem::as_bytes;

use super::{
    BLACK, GREEN, Name, RED, SIZE, SLOT, Shaders, TEXELS, bytes, color_target, copy_out, quad,
    quad_pipeline, row, run_frame, shader,
};

/// A buffer of `words`, filled before the frame's draws.
fn words<B: Shaders>(device: &B::Device, words: &[u32], usage: BufferUsage) -> B::Buffer {
    let size = size_of_val(words) as u64;
    device
        .create_buffer(&BufferDesc::new(size, usage | BufferUsage::COPY_DST))
        .expect("a buffer")
}

/// The top half by one draw of two triangles, the second from vertex 3: a
/// shader that doesn't learn its draw's first vertex draws the first twice.
pub fn indirect<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    if !device.features().contains(Features::DRAW_INDIRECT) {
        return false;
    }
    let (texture, target) = color_target::<B>(device, None);
    let pipeline = quad_pipeline::<B>(device, None);
    let layout = device.indirect_layout();
    let mut args = Vec::new();
    layout.push(&mut args, (3, 1), 0, 0);
    layout.push(&mut args, (3, 1), 3, 0);
    let draws = words::<B>(device, &args, BufferUsage::INDIRECT);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.update_buffer(draws, 0, as_bytes(&args));
            rec.barrier(&[
                Barrier::buffer(draws, Access::COPY_WRITE, Access::INDIRECT_READ),
                Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
            ]);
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
            let stride = layout.stride();
            // One call each: more needs a feature.
            pass.draw_indirect(draws, 0, 1, stride);
            pass.draw_indirect(draws, stride.into(), 1, stride);
            drop(pass);
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        let want = if y < SIZE / 2 { GREEN } else { RED };
        assert!(row(&read, y).iter().all(|&t| t == want), "row {y}");
    }
    device.retire_pipeline(pipeline);
    device.retire_buffer(draws);
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// Two indexed draws of one call, each with its own first index, vertex
/// offset and first instance; then as many as a buffer counts.
pub fn multi_indirect<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let features = device.features();
    if !features.contains(Features::DRAW_INDIRECT | Features::MULTI_DRAW_INDIRECT) {
        return false;
    }
    let bindings = [(8, Rate::Vertex), (24, Rate::Instance)];
    let bindings: Vec<_> = (0..)
        .zip(bindings)
        .map(|(binding, (stride, rate))| VertexBinding {
            binding,
            stride,
            rate,
        })
        .collect();
    let attributes = [
        (0, 0, Format::Rg32Sfloat, 0),
        (1, 1, Format::Rg32Sfloat, 0),
        (2, 1, Format::Rgba32Sfloat, 8),
    ]
    .map(|(location, binding, format, offset)| VertexAttribute {
        location,
        binding,
        format,
        offset,
    });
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
    // Four corners nobody should draw, then the square's.
    let mut corners = vec![0f32; 8];
    corners.extend([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let corners = bytes(&corners);
    let spans = bytes(&[
        -1.0f32, 2.0, 1.0, 1.0, 1.0, 1.0, //
        -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
        0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
    ]);
    // The second draw's indices are 4 less than the first's, its vertex
    // offset 4 more.
    let indices = bytes(&[3u16, 4, 5, 5, 4, 6, 0, 1, 2, 2, 1, 3]);
    let layout = device.indirect_layout();
    let mut args = Vec::new();
    layout.push_indexed(&mut args, (6, 1), 0, 1, 1);
    layout.push_indexed(&mut args, (6, 1), 6, 4, 2);
    // How many: the first word is another's.
    let counts = [7u32, 1];
    let make = |bytes: &[u8], usage| {
        device
            .create_buffer(&BufferDesc::new(
                bytes.len() as u64,
                usage | BufferUsage::COPY_DST,
            ))
            .expect("a buffer")
    };
    let all = [
        (make(&corners, BufferUsage::VERTEX), &corners[..]),
        (make(&spans, BufferUsage::VERTEX), &spans),
        (make(&indices, BufferUsage::INDEX), &indices),
        (
            make(as_bytes(&args), BufferUsage::INDIRECT),
            as_bytes(&args),
        ),
        (
            make(as_bytes(&counts), BufferUsage::INDIRECT),
            as_bytes(&counts),
        ),
    ];
    let [vertices, instances, index, draws, count] = all.map(|(buffer, _)| buffer);
    let (texture, target) = color_target::<B>(device, None);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let counted = features.contains(Features::INDIRECT_COUNT);
    for from_buffer in [false, true] {
        if from_buffer && !counted {
            continue;
        }
        let read = run_frame::<B, _>(
            frames,
            |_, rec| {
                for (buffer, bytes) in &all {
                    rec.update_buffer(*buffer, 0, bytes);
                }
                rec.barrier(&[
                    Barrier::memory(
                        Access::COPY_WRITE,
                        Access::VERTEX_READ | Access::INDEX_READ | Access::INDIRECT_READ,
                    ),
                    Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
                ]);
                let clear = (Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep);
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[clear],
                        depth: None,
                    },
                );
                pass.bind_pipeline(pipeline);
                pass.bind_vertex_buffers(0, &[(vertices, 0), (instances, 0)]);
                pass.bind_index_buffer(index, 0, IndexType::U16);
                let stride = layout.indexed_stride();
                if from_buffer {
                    pass.draw_indexed_indirect_count(draws, 0, count, 4, 2, stride);
                } else {
                    pass.draw_indexed_indirect(draws, 0, 2, stride);
                }
                drop(pass);
                copy_out::<B>(rec, texture, out);
            },
            |frame| readback.read(frame).to_vec(),
        );
        for (i, &t) in read.iter().enumerate() {
            let want = match (i % (SIZE as usize) < 4, from_buffer) {
                (true, _) => [255, 0, 51, 255],
                (false, false) => [0, 255, 102, 255],
                (false, true) => BLACK,
            };
            assert_eq!(t, want, "texel {i}, counted {from_buffer}");
        }
    }
    device.retire_pipeline(pipeline);
    for (buffer, _) in all {
        device.retire_buffer(buffer);
    }
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// A dispatch whose size a buffer holds, over a buffer filled before: what
/// it doesn't reach stays.
pub fn dispatch<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    // More than one copy's worth of a fill.
    const BYTES: u64 = 100 << 10;
    if !device.features().contains(Features::COMPUTE) {
        return false;
    }
    let storage = device
        .create_buffer(&BufferDesc::new(
            BYTES,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        ))
        .expect("a buffer");
    let args = [9u32, 2, 1, 1];
    let sizes = words::<B>(device, &args, BufferUsage::INDIRECT);
    let layout = [LayoutEntry {
        binding: 0,
        kind: BindingKind::Storage,
    }];
    let bound = Resource::Storage {
        buffer: storage,
        offset: 0,
        size: BYTES,
    };
    let set = device
        .create_bind_set(&layout, &[(0, bound)])
        .expect("a set");
    let pipeline = device
        .create_compute_pipeline(&Compute {
            shader: shader::<B>(Name::FillComp),
            sets: &[&layout],
            push: 16,
        })
        .expect("a pipeline");
    let len = usize::try_from(BYTES / 4).expect("small");
    let mut readback = device
        .create_readback::<u32>(frames, len, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.fill_buffer(storage, 0, BYTES, 0xDEAD_BEEF);
            rec.update_buffer(sizes, 0, as_bytes(&args));
            rec.barrier(&[
                Barrier::buffer(storage, Access::COPY_WRITE, Access::STORAGE_WRITE),
                Barrier::buffer(sizes, Access::COPY_WRITE, Access::INDIRECT_READ),
            ]);
            rec.bind_compute_pipeline(pipeline);
            rec.bind_set(0, &set, &[]);
            rec.push(0, &[5u32, 0, 0, 0]);
            rec.dispatch_indirect(sizes, 4);
            rec.barrier(&[Barrier::buffer(
                storage,
                Access::STORAGE_WRITE,
                Access::COPY_READ,
            )]);
            let whole = BufferCopy {
                src_offset: 0,
                dst_offset: at,
                size: BYTES,
            };
            rec.copy_buffer(storage, to, &[whole]);
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for (i, &w) in (0u32..).zip(&read) {
        let want = if i < 128 { i * 5 } else { 0xDEAD_BEEF };
        assert_eq!(w, want, "word {i}");
    }
    device.retire_pipeline(pipeline);
    device.retire_bind_set(set);
    device.retire_buffer(sizes);
    device.retire_buffer(storage);
    true
}

/// A scissor cuts the pass's draws and counts rows from the top.
pub fn scissor<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let (texture, target) = color_target::<B>(device, None);
    let pipeline = quad_pipeline::<B>(device, None);
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE)]);
            let clear = (Load::ClearColor([1.0, 0.0, 0.0, 1.0]), Store::Keep);
            let mut pass = rec.begin_pass(
                &target,
                &PassDesc {
                    colors: &[clear],
                    depth: None,
                },
            );
            pass.bind_pipeline(pipeline);
            pass.set_scissor(&Rect {
                x: 1,
                y: 2,
                width: 3,
                height: 1,
            });
            pass.push(0, &quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.0));
            pass.draw(6, 1, 0, 0);
            drop(pass);
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            let inside = y == 2 && (1..4).contains(&x);
            assert_eq!(t, if inside { GREEN } else { RED }, "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// A fragment shader links that reads only the last of what the vertex
/// shader hands on.
pub fn handoff<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let (texture, target) = color_target::<B>(device, None);
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            colors: &[ColorTarget::new(Format::Rgba8Unorm)],
            ..Graphics::new(
                shader::<B>(Name::HandoffVert),
                Some(shader::<B>(Name::HandoffFrag)),
            )
        })
        .expect("a pipeline");
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE)]);
            let clear = (Load::ClearColor([1.0, 0.0, 0.0, 1.0]), Store::Keep);
            let mut pass = rec.begin_pass(
                &target,
                &PassDesc {
                    colors: &[clear],
                    depth: None,
                },
            );
            pass.bind_pipeline(pipeline);
            pass.draw(3, 1, 0, 0);
            drop(pass);
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        for (x, &t) in row(&read, y).iter().enumerate() {
            let expected = if x < 4 { GREEN } else { [0, 255, 255, 255] };
            assert_eq!(t, expected, "texel {x},{y}");
        }
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    device.retire_texture(texture);
    true
}

/// Mips of two layers: columns two texels wide stay in the first and are
/// mixed in the second.
pub fn mips<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    const LAYERS: u32 = 2;
    if !device.can_blit(Format::Rgba8Unorm, Filter::Linear) {
        return false;
    }
    let texture = device
        .create_texture(&TextureDesc {
            mips: 3,
            layers: LAYERS,
            dimension: Dimension::D2Array,
            ..TextureDesc::d2(
                Format::Rgba8Unorm,
                SIZE,
                SIZE,
                TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            )
        })
        .expect("a texture");
    let blue = [0, 0, 255, 255];
    let texels: Vec<[u8; 4]> = (0..LAYERS)
        .flat_map(|layer| {
            (0..SIZE * SIZE).map(move |i| match (i / 2 % 2, layer) {
                (0, _) => RED,
                (_, 0) => GREEN,
                _ => blue,
            })
        })
        .collect();
    let mut staging = device.create_staging(frames, 1 << 16, 256);
    // Mips 1 and 2 of both layers.
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, 40, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let (to, at) = (readback.buffer(), readback.offset(SLOT));
    let mip = |mip: u32, layer| Region {
        mip,
        layer,
        ..Region::whole(Extent::new(SIZE >> mip, SIZE >> mip))
    };
    let read = run_frame::<B, _>(
        frames,
        |frame, rec| {
            use majestix_core::backend::Staging as _;
            let bytes = as_bytes(&texels);
            staging.prepare(frame, bytes.len()).expect("staging room");
            let (from, start) = staging.push(frame, bytes, 4).expect("staged");
            rec.barrier(&[Barrier::texture(texture, Access::NONE, Access::COPY_WRITE)]);
            let layer = u64::from(SIZE * SIZE * 4);
            rec.copy_buffer_to_texture_regions(
                from,
                texture,
                &[(start, mip(0, 0)), (start + layer, mip(0, 1))],
            );
            rec.generate_mips(texture, Access::COPY_WRITE, Access::COPY_READ);
            for layer in 0..LAYERS {
                let start = at + u64::from(layer) * 80;
                rec.copy_texture_to_buffer(texture, mip(1, layer), to, start);
                rec.copy_texture_to_buffer(texture, mip(2, layer), to, start + 64);
            }
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for (other, layer) in [GREEN, blue].into_iter().zip(read.as_chunks::<20>().0) {
        for (i, &t) in layer[..16].iter().enumerate() {
            assert_eq!(t, if i % 2 == 0 { RED } else { other }, "mip 1, texel {i}");
        }
        for t in &layer[16..] {
            for ((&got, r), o) in t.iter().zip(RED).zip(other) {
                let want = r.midpoint(o);
                assert!(got.abs_diff(want) <= 1, "mip 2: {t:?}");
            }
        }
    }
    device.retire_texture(texture);
    true
}

/// Depth cleared, copied and tested against: a quad behind it is hidden,
/// one before it seen.
pub fn copied_depth<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let format = Format::D32Sfloat;
    let usage = TextureUsage::DEPTH_TARGET | TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    if !device.supports(format, usage) {
        return false;
    }
    let make = || {
        device
            .create_texture(&TextureDesc::d2(format, SIZE, SIZE, usage))
            .expect("a depth texture")
    };
    let (cleared, copied) = (make(), make());
    let (texture, target) = color_target::<B>(device, Some(copied));
    let pipeline = quad_pipeline::<B>(device, Some(format));
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(SLOT));
    // Halfway to the near plane, where that isn't 0.
    let before = if device.features().contains(Features::DEPTH_ZERO_TO_ONE) {
        0.25
    } else {
        -0.5
    };
    let read = run_frame::<B, _>(
        frames,
        |_, rec| {
            rec.barrier(&[
                Barrier::texture(cleared, Access::NONE, Access::COPY_WRITE),
                Barrier::texture(copied, Access::NONE, Access::COPY_WRITE),
                Barrier::texture(texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            rec.clear_texture(cleared, majestix_core::desc::ClearValue::Depth(0.5));
            rec.barrier(&[Barrier::texture(
                cleared,
                Access::COPY_WRITE,
                Access::COPY_READ,
            )]);
            let whole = Region::whole(Extent::new(SIZE, SIZE));
            rec.copy_texture(cleared, whole, copied, whole);
            rec.barrier(&[Barrier::texture(
                copied,
                Access::COPY_WRITE,
                Access::DEPTH_WRITE,
            )]);
            let clear = (Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep);
            let mut pass = rec.begin_pass(
                &target,
                &PassDesc {
                    colors: &[clear],
                    depth: Some((Load::Keep, Store::DontCare)),
                },
            );
            pass.bind_pipeline(pipeline);
            pass.push(0, &quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.75));
            pass.draw(6, 1, 0, 0);
            pass.push(
                0,
                &quad([-1.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], before),
            );
            pass.draw(6, 1, 0, 0);
            drop(pass);
            copy_out::<B>(rec, texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    for y in 0..SIZE {
        let want = if y < SIZE / 2 { GREEN } else { BLACK };
        assert!(row(&read, y).iter().all(|&t| t == want), "row {y}");
    }
    device.retire_pipeline(pipeline);
    device.retire_target(target);
    for t in [texture, cleared, copied] {
        device.retire_texture(t);
    }
    true
}
