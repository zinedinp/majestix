//! What only this backend has: queries, messages, its ways to draw what
//! Direct3D 11 lacks, the rules it panics or errs on.

#![cfg(windows)]

mod common;

use majestix_core::backend::{
    Barrier, Commands as _, Compute, Device as _, Frame as _, Frames as _, Graphics, InPass as _,
    Mapped as _, Recording as _, Resource, Shader, Submission as _, View,
};
use majestix_core::desc::{
    Access, BindingKind, BufferDesc, BufferUsage, ColorTarget, Constant, Extent, Format, IndexType,
    LayoutEntry, Load, PassDesc, Rate, Region, SamplerDesc, Store, TextureDesc, TextureUsage,
    Topology, VertexAttribute, VertexBinding,
};
use majestix_dx11::numerobis::directx::Runtime;
use majestix_dx11::numerobis::elem::as_bytes;
use majestix_dx11::{
    BindSet, Buffer, Counts, Device, Dxbc, Error, Frames, InPass, Recording, Source, Statistics,
    Timestamps,
};
use majestix_hlsl::flat::Flat;
use std::sync::{Arc, Mutex};
use std::time::Duration;

macro_rules! sealed {
    ($file:literal) => {
        include_bytes!(concat!(
            "../../majestix-conformance/shaders/directx11/",
            $file,
            ".dxbc"
        ))
    };
}

static QUAD_VERT: Dxbc = Dxbc::new(sealed!("quad.vert"));
static QUAD_FRAG: Dxbc = Dxbc::new(sealed!("quad.frag"));
static SAMPLE_VERT: Dxbc = Dxbc::new(sealed!("sample.vert"));
static SAMPLE_FRAG: Dxbc = Dxbc::new(sealed!("sample.frag"));
static INSTANCE_VERT: Dxbc = Dxbc::new(sealed!("instance.vert"));
static INSTANCE_FRAG: Dxbc = Dxbc::new(sealed!("instance.frag"));
const FILL: &[u8] = sealed!("fill.comp");

const SIZE: u32 = 8;
const TEXELS: usize = (SIZE * SIZE) as usize;
const GREEN: [u8; 4] = [0, 255, 0, 255];

fn each(test: impl Fn(&Device)) {
    let Some((factory, adapters)) = common::adapters() else {
        println!("no DXGI: skipped");
        return;
    };
    for (name, adapter) in &adapters {
        for (route, options) in &common::ROUTES {
            println!("{name}, {route}");
            let device = Device::new(&factory, adapter, options).expect("a device");
            test(&device);
            device.wait_idle().expect("idle");
            assert_eq!(common::errors(&device), 0);
        }
    }
}

/// The texels of a small texture `draw` draws into, cleared to black.
fn drawn(
    device: &Device,
    frames: &mut Frames,
    before: impl FnOnce(&mut Recording<'_>),
    draw: impl FnOnce(&mut InPass<'_, '_>),
) -> Vec<[u8; 4]> {
    let usage = TextureUsage::COLOR_TARGET | TextureUsage::COPY_SRC;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, SIZE, SIZE, usage);
    let texture = device.create_texture(&desc).expect("a texture");
    let target = device
        .create_target(&[View::whole(texture)], None)
        .expect("a target");
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    {
        let frame = frames.begin().expect("a frame");
        let mut rec = frame.record().expect("a recording");
        before(&mut rec);
        let clear = (Load::ClearColor([0.0, 0.0, 0.0, 1.0]), Store::Keep);
        let mut pass = rec.begin_pass(
            &target,
            &PassDesc {
                colors: &[clear],
                depth: None,
            },
        );
        draw(&mut pass);
        drop(pass);
        let whole = Region::whole(Extent::new(SIZE, SIZE));
        let (to, at) = (readback.buffer(), readback.offset(frame.slot()));
        rec.copy_texture_to_buffer(texture, whole, to, at);
        let recorded = rec.finish().expect("recorded");
        frame.submit(recorded).expect("submitted");
    }
    device.retire_target(target);
    device.retire_texture(texture);
    let frame = frames.begin().expect("the next frame");
    readback.read(&frame).to_vec()
}

fn buffer(device: &Device, bytes: &[u8], usage: BufferUsage) -> Buffer {
    let desc = BufferDesc::new(bytes.len() as u64, usage | BufferUsage::COPY_DST);
    let buffer = device.create_buffer(&desc).expect("a buffer");
    device
        .submit(&[], |rec| {
            rec.update_buffer(buffer, 0, bytes);
            Ok(())
        })
        .expect("submitted");
    buffer
}

#[test]
fn timestamps_rise() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        let times = Timestamps::new(device, 2).expect("timestamps");
        assert_eq!(times.fetched(), None);
        let busy = device
            .create_buffer(&BufferDesc::new(1 << 20, BufferUsage::COPY_DST))
            .expect("a buffer");
        // A clock that changes meanwhile leaves its times out.
        for _ in 0..20 {
            let frame = frames.begin().expect("a frame");
            let mut rec = frame.record().expect("a recording");
            rec.timestamp(&times, 0);
            rec.fill_buffer(busy, 0, 1 << 20, 1);
            rec.timestamp(&times, 1);
            rec.fetch_timestamps(&times, 2);
            let recorded = rec.finish().expect("recorded");
            frame.submit(recorded).expect("submitted");
            device.wait_idle().expect("idle");
            if times.fetched().is_some() {
                break;
            }
        }
        device.retire_buffer(busy);
        let read = times.fetched().expect("the times");
        assert!(read.frequency > 1000);
        assert!(
            read.ticks[0] > 0 && read.ticks[0] <= read.ticks[1],
            "{read:?}"
        );
    });
}

#[test]
fn statistics_count() {
    each(|device| {
        let software = device.adapter().info().software;
        let expected = if software {
            Runtime::Warp
        } else {
            Runtime::Microsoft
        };
        // Neither machine this runs on has a layer in between.
        assert_eq!(device.runtime(), expected);
        let mut frames = Frames::new(device, 1).expect("frames");
        let counts = Statistics::new(device, 2).expect("statistics");
        let colors = [ColorTarget::new(Format::Rgba8Unorm)];
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                push: 48,
                colors: &colors,
                ..Graphics::new(Shader::new(&QUAD_VERT), Some(Shader::new(&QUAD_FRAG)))
            })
            .expect("a pipeline");
        drawn(
            device,
            &mut frames,
            |rec| {
                rec.begin_statistics(&counts, 0);
                rec.end_statistics(&counts, 0);
            },
            |pass| {
                pass.begin_statistics(&counts, 1);
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad(GREEN_COLOR));
                pass.draw(6, 1, 0, 0);
                pass.end_statistics(&counts, 1);
            },
        );
        let frame = frames.begin().expect("a frame");
        let mut rec = frame.record().expect("a recording");
        rec.fetch_statistics(&counts, 2);
        let recorded = rec.finish().expect("recorded");
        frame.submit(recorded).expect("submitted");
        device.wait_idle().expect("idle");
        let read = counts.fetched().expect("the counts");
        assert_eq!(read[0], Counts::default());
        assert_eq!((read[1].vertices, read[1].primitives), (6, 2));
        assert!(read[1].fragment_shaders >= 64, "{read:?}");
    });
}

const GREEN_COLOR: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

/// `quad.vert`'s push constants for the whole target in `color`.
fn quad(color: [f32; 4]) -> [[f32; 4]; 3] {
    [[-1.0, -1.0, 1.0, 1.0], color, [0.0; 4]]
}

#[test]
fn fans_are_triangles() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        let colors = [ColorTarget::new(Format::Rgba8Unorm)];
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                push: 48,
                topology: Topology::TriangleFan,
                colors: &colors,
                ..Graphics::new(Shader::new(&QUAD_VERT), Some(Shader::new(&QUAD_FRAG)))
            })
            .expect("a pipeline");
        let read = drawn(
            device,
            &mut frames,
            |_| {},
            |pass| {
                pass.bind_pipeline(pipeline);
                pass.push(0, &quad(GREEN_COLOR));
                // Nothing, then the upper left half and the lower right.
                pass.draw(2, 1, 0, 0);
                pass.draw(3, 1, 0, 0);
                pass.draw(3, 1, 3, 0);
            },
        );
        assert!(read.iter().all(|&t| t == GREEN), "{read:?}");
    });
}

/// Two indexed draws of one call, each with its own first index, vertex
/// offset and first instance, from memory of either side.
#[test]
fn indirect_draws_have_their_bases() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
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
                    Shader::new(&INSTANCE_VERT),
                    Some(Shader::new(&INSTANCE_FRAG)),
                )
            })
            .expect("a pipeline");
        // Four corners nobody should draw, then the square's.
        let mut corners = vec![0f32; 8];
        corners.extend([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let spans = [
            [-1.0f32, 2.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ];
        // The second draw's indices are 4 less than the first's, its
        // vertex offset 4 more.
        let indices = [3u16, 4, 5, 5, 4, 6, 0, 1, 2, 2, 1, 3];
        let layout = device.indirect_layout();
        let mut args = Vec::new();
        layout.push_indexed(&mut args, (6, 1), 0, 1, 1);
        layout.push_indexed(&mut args, (6, 1), 6, 4, 2);
        let vertices = buffer(device, as_bytes(&corners), BufferUsage::VERTEX);
        let instances = buffer(device, as_bytes(&spans), BufferUsage::VERTEX);
        let index = buffer(device, as_bytes(&indices), BufferUsage::INDEX);
        let there = buffer(device, as_bytes(&args), BufferUsage::INDIRECT);
        let mut here = device
            .create_mapped::<u32>(&frames, args.len(), BufferUsage::INDIRECT)
            .expect("a ring");
        for mapped in [false, true] {
            if mapped {
                let frame = frames.begin().expect("a frame");
                here.write(&frame).copy_from_slice(&args);
            }
            let from = if mapped { here.buffer() } else { there };
            let read = drawn(
                device,
                &mut frames,
                |_| {},
                |pass| {
                    pass.bind_pipeline(pipeline);
                    pass.bind_vertex_buffers(0, &[(vertices, 0), (instances, 0)]);
                    pass.bind_index_buffer(index, 0, IndexType::U16);
                    pass.draw_indexed_indirect(from, 0, 2, layout.indexed_stride());
                },
            );
            for (i, &t) in read.iter().enumerate() {
                let want = if i % 8 < 4 {
                    [255, 0, 51, 255]
                } else {
                    [0, 255, 102, 255]
                };
                assert_eq!(t, want, "texel {i}, mapped {mapped}");
            }
        }
    });
}

/// Uniforms by offset from device and upload memory, in buffers of their
/// own and in ones shared with other uses, written between draws.
#[test]
#[expect(clippy::too_many_lines, reason = "one pipeline, many ways to bind")]
fn uniforms_bind_from_any_buffer() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        let layout = [
            LayoutEntry {
                binding: 0,
                kind: BindingKind::SampledTexture,
            },
            LayoutEntry {
                binding: 1,
                kind: BindingKind::UniformDynamic,
            },
        ];
        let colors = [ColorTarget::new(Format::Rgba8Unorm)];
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                sets: &[&layout],
                colors: &colors,
                ..Graphics::new(Shader::new(&SAMPLE_VERT), Some(Shader::new(&SAMPLE_FRAG)))
            })
            .expect("a pipeline");
        let usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
        let white = device
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1, usage))
            .expect("a texture");
        let sampler = device
            .create_sampler(&SamplerDesc::default())
            .expect("a sampler");
        let set = |buffer: Buffer| -> BindSet {
            let resources = [
                (
                    0,
                    Resource::Sampled {
                        texture: white,
                        sampler,
                    },
                ),
                (1, Resource::UniformDynamic { buffer, size: 16 }),
            ];
            device.create_bind_set(&layout, &resources).expect("a set")
        };
        // Black, then the colour 256 bytes in.
        let mut tints = [[0f32; 4]; 17];
        tints[16] = [0.0, 1.0, 0.0, 1.0];
        let shared = BufferUsage::UNIFORM | BufferUsage::VERTEX;
        let own = buffer(device, as_bytes(&tints), BufferUsage::UNIFORM);
        let mixed = buffer(device, as_bytes(&tints), shared);
        let mut rings = [BufferUsage::UNIFORM, shared].map(|usage| {
            device
                .create_mapped::<[f32; 4]>(&frames, tints.len(), usage)
                .expect("a ring")
        });
        for ring in &mut rings {
            let frame = frames.begin().expect("a frame");
            ring.write(&frame).copy_from_slice(&tints);
        }
        let all = [own, mixed, rings[0].buffer(), rings[1].buffer()];
        for (i, buffer) in all.into_iter().enumerate() {
            let set = set(buffer);
            for (offset, want) in [(256, GREEN), (0, [0; 4])] {
                let read = drawn(
                    device,
                    &mut frames,
                    |rec| {
                        rec.clear_texture(white, majestix_core::desc::ClearValue::Color([1.0; 4]));
                    },
                    |pass| {
                        pass.bind_pipeline(pipeline);
                        pass.bind_set(0, &set, &[256 - offset]);
                        pass.draw(3, 1, 0, 0);
                        pass.bind_set(0, &set, &[offset]);
                        pass.draw(3, 1, 0, 0);
                    },
                );
                assert!(read.iter().all(|&t| t == want), "{i}, {offset}: {read:?}");
            }
        }
        // What a draw saw is gone once the buffer is written.
        for buffer in [own, mixed] {
            let set = set(buffer);
            let read = drawn(
                device,
                &mut frames,
                |rec| rec.update_buffer(buffer, 0, as_bytes(&[[0f32, 1.0, 0.0, 1.0]])),
                |pass| {
                    pass.bind_pipeline(pipeline);
                    pass.bind_set(0, &set, &[0]);
                    pass.draw(3, 1, 0, 0);
                },
            );
            assert!(read.iter().all(|&t| t == GREEN), "{read:?}");
            // Less than a constant of it; the rest stays.
            let read = drawn(
                device,
                &mut frames,
                |rec| rec.update_buffer(buffer, 0, as_bytes(&[1f32, 0.0])),
                |pass| {
                    pass.bind_pipeline(pipeline);
                    pass.bind_set(0, &set, &[0]);
                    pass.draw(3, 1, 0, 0);
                },
            );
            assert!(read.iter().all(|&t| t == [255, 0, 0, 255]), "{read:?}");
        }
    });
}

/// More draws than the ring of constants has room for: each still reads
/// its own.
#[test]
fn constants_outlive_their_ring() {
    const DRAWS: u32 = 5000;
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        let colors = [ColorTarget::new(Format::Rgba8Unorm)];
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                push: 48,
                colors: &colors,
                ..Graphics::new(Shader::new(&QUAD_VERT), Some(Shader::new(&QUAD_FRAG)))
            })
            .expect("a pipeline");
        let read = drawn(
            device,
            &mut frames,
            |_| {},
            |pass| {
                pass.bind_pipeline(pipeline);
                // The push constants stay while the bases change.
                pass.push(0, &quad(GREEN_COLOR));
                for i in 0..DRAWS {
                    pass.draw(3, 1, i % 2 * 3, 0);
                }
                // The other way around.
                for i in 0..DRAWS {
                    let blue = if i + 1 == DRAWS { 0.0 } else { 1.0 };
                    pass.push(0, &quad([0.0, 1.0, blue, 1.0]));
                    pass.draw(6, 1, 0, 0);
                }
            },
        );
        assert!(read.iter().all(|&t| t == GREEN), "{read:?}");
    });
}

/// Hands out a finished build and notes what it was asked for.
#[derive(Default)]
struct Asked(Mutex<Vec<Vec<(u32, Constant)>>>);

impl Source for Asked {
    fn build(&self, constants: &[(u32, Constant)]) -> majestix_hlsl::Result<Flat> {
        self.0.lock().expect("no panic").push(constants.to_vec());
        Flat::open(FILL)
    }
}

#[test]
fn a_source_builds_for_its_constants() {
    each(|device| {
        let layout = [LayoutEntry {
            binding: 0,
            kind: BindingKind::Storage,
        }];
        let make = |code: &Dxbc, constants: &[(u32, Constant)]| {
            device.create_compute_pipeline(&Compute {
                shader: Shader::new(code).with_constants(constants),
                sets: &[&layout],
                push: 16,
            })
        };
        let source = Arc::new(Asked::default());
        let code = Dxbc::from_source(source.clone());
        let constants = [(3, Constant::Uint(7))];
        device.retire_pipeline(make(&code, &constants).expect("a pipeline"));
        let asked = source.0.lock().expect("no panic");
        assert_eq!(*asked, [constants.to_vec()]);
        // DXBC made beforehand takes none.
        let finished = Dxbc::new(FILL);
        assert!(make(&finished, &constants).is_err());
        device.retire_pipeline(make(&finished, &[]).expect("a pipeline"));
    });
}

#[test]
fn misuse_is_caught() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        assert!(matches!(Frames::new(device, 1), Err(Error::FramesTaken)));
        let gone = device
            .create_buffer(&BufferDesc::new(64, BufferUsage::COPY_DST))
            .expect("a buffer");
        device.retire_buffer(gone);
        let used = common::catch_quietly(|| {
            let frame = frames.begin().expect("a frame");
            let mut rec = frame.record().expect("a recording");
            rec.fill_buffer(gone, 0, 64, 0);
        });
        assert!(used.is_err(), "a retired buffer is filled");
        // The frame called off leaves the ring usable.
        let frame = frames.begin().expect("a frame");
        let rec = frame.record().expect("a recording");
        let recorded = rec.finish().expect("recorded");
        frame.submit(recorded).expect("submitted");
        let garbage = Dxbc::new(b"not DXBC");
        let bad = device.create_graphics_pipeline(&Graphics::new(Shader::new(&garbage), None));
        assert!(bad.is_err());
        // A submission called off by its recorder.
        let called_off = device.submit(&[], |_| Err(Error::Invalid("called off")));
        assert!(called_off.is_err());
        let done = device.submit(&[], |_| Ok(())).expect("submitted");
        assert!(done.wait(Duration::MAX).expect("waited"));
        // A shader writes no upload memory.
        let layout = [LayoutEntry {
            binding: 0,
            kind: BindingKind::Storage,
        }];
        let fill = Dxbc::new(FILL);
        let pipeline = device
            .create_compute_pipeline(&Compute {
                shader: Shader::new(&fill),
                sets: &[&layout],
                push: 16,
            })
            .expect("a pipeline");
        let ring = device
            .create_mapped::<u32>(&frames, 64, BufferUsage::STORAGE)
            .expect("a ring");
        let resource = Resource::Storage {
            buffer: ring.buffer(),
            offset: 0,
            size: 256,
        };
        let set = device
            .create_bind_set(&layout, &[(0, resource)])
            .expect("a set");
        let written = common::catch_quietly(|| {
            device.submit(&[], |rec| {
                rec.bind_compute_pipeline(pipeline);
                rec.bind_set(0, &set, &[]);
                rec.push(0, &[1u32, 0, 0, 0]);
                rec.dispatch(1, 1, 1);
                Ok(())
            })
        });
        assert!(written.is_err(), "a shader writes upload memory");
        let barrier = Barrier::buffer(ring.buffer(), Access::HOST_WRITE, Access::STORAGE_READ);
        let after = device.submit(&[], |rec| {
            rec.barrier(&[barrier]);
            Ok(())
        });
        assert!(after.is_ok());
    });
}
