//! Pipelines, descriptor sets, push constants, depth and stencil, uploads,
//! against a real device on both routes (see `gpu.rs`).

#![allow(clippy::too_many_lines, reason = "a test records a whole frame")]

mod common;

use common::{Gpu, both};
use majestix_vk::ash::vk;
use majestix_vk::sync::barrier::{ImageBarrier, MemoryBarrier, Scope};
use majestix_vk::{
    Attachment, Barriers, Binding, BufferDesc, Descriptor, Device, Frames, Graphics, ImageDesc,
    Mapped, MemoryUse, Pass, Shader, ShaderModule, Spirv, Target, ViewDesc, Write,
};

fn shader(device: &Device, spv: &[u8]) -> ShaderModule {
    // SAFETY: glslc's output for Vulkan 1.0 (`tests/shaders`).
    let spirv = unsafe { Spirv::from_bytes(spv) };
    device.create_shader(&spirv).unwrap()
}

const TRANSFER_READ: Scope = Scope::new(
    vk::PipelineStageFlags2::COPY,
    vk::AccessFlags2::TRANSFER_READ,
);
const COLOR_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
);
const HOST_READ: Scope = Scope::new(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);

fn layers(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: aspect,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Records `record` in the first frame of a fresh ring of two, then
/// hands the frame that has the first one's slot again (its fence passed)
/// to `read`.
fn in_frame(
    gpu: &Gpu,
    record: impl FnOnce(&mut majestix_vk::Recording<'_>, majestix_vk::Slot),
    read: impl FnOnce(&majestix_vk::Frame<'_>),
    frames: &mut Frames,
) {
    {
        let frame = frames.begin().unwrap();
        let mut rec = frame.record().unwrap();
        let slot = rec.slot().unwrap();
        record(&mut rec, slot);
        let done = rec.finish().unwrap();
        frame.submit(gpu.queue(), [done], &[], &[]).unwrap();
    }
    drop(frames.begin().unwrap());
    let frame = frames.begin().unwrap();
    read(&frame);
}

/// A full-screen triangle whose colour is a uniform (through a descriptor
/// set) times a push constant; retiring the uniform buffer makes the set
/// stale.
#[test]
fn triangle_with_descriptors() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let vert = shader(device, include_bytes!("shaders/triangle.vert.spv"));
        let frag = shader(device, include_bytes!("shaders/color.frag.spv"));
        let set_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::FRAGMENT,
            }])
            .unwrap();
        let push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 16,
        };
        let layout = device
            .create_pipeline_layout(&[set_layout], &[push])
            .unwrap();
        let color = device
            .create_buffer_init(
                queue,
                &BufferDesc {
                    size: 16,
                    usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                    memory: MemoryUse::Device,
                    priority: majestix_vk::memory::Priority::Normal,
                },
                &[[0.5f32, 1.0, 0.25, 1.0]],
            )
            .unwrap();
        let set = device
            .create_descriptor_set(set_layout, &[Write::new(0, Descriptor::buffer(color))])
            .unwrap();
        let format = vk::Format::R8G8B8A8_UNORM;
        let image = device
            .create_image(&ImageDesc::d2(
                format,
                16,
                16,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ))
            .unwrap();
        let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
        let pass = Pass::new(device, &[Attachment::cleared(format)], None).unwrap();
        let target = Target::new(&pass, &[view], None).unwrap();
        let pipeline = device
            .create_graphics_pipeline(
                &pass,
                &Graphics::new(layout, Shader::main(vert), Some(Shader::main(frag))),
            )
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let readback = Mapped::<[u8; 4]>::new(
            device,
            &frames,
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let (buffer, offset_of) = (readback.buffer(), |slot| readback.offset(slot));
        in_frame(
            gpu,
            |rec, slot| {
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        Scope::NONE,
                        COLOR_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::ATTACHMENT_OPTIMAL,
                    )],
                    ..Barriers::default()
                });
                {
                    let clear = vk::ClearValue::default();
                    let mut pass = rec.begin_pass(&target, &[clear]);
                    pass.set_viewport(
                        0,
                        &[vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: 16.0,
                            height: 16.0,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                    );
                    pass.set_scissor(
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent: target.extent(),
                        }],
                    );
                    pass.bind_pipeline(pipeline);
                    pass.bind_descriptor_sets(
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &[set],
                        &[],
                    );
                    pass.push_constants(
                        layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &[[1.0f32, 0.5, 1.0, 1.0]],
                    );
                    pass.draw(3, 1, 0, 0);
                }
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        COLOR_WRITE,
                        TRANSFER_READ,
                        vk::ImageLayout::ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )],
                    ..Barriers::default()
                });
                rec.copy_image_to_buffer(
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[vk::BufferImageCopy {
                        buffer_offset: offset_of(slot),
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: layers(vk::ImageAspectFlags::COLOR),
                        image_offset: vk::Offset3D::default(),
                        image_extent: image.extent(),
                    }],
                );
            },
            |frame| {
                for texel in readback.get(frame) {
                    let near = |v: u8, want: u8| v.abs_diff(want) <= 1;
                    assert!(
                        near(texel[0], 128)
                            && near(texel[1], 128)
                            && near(texel[2], 64)
                            && texel[3] == 255,
                        "{texel:?}"
                    );
                }
            },
            &mut frames,
        );
        // The set names the buffer: it goes with it.
        assert!(device.retire(color));
        assert!(!device.is_live(&set), "set outlived its buffer");
        let bound = common::catch_quietly(|| {
            device.run_now(queue, |rec| {
                rec.bind_descriptor_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            })
        });
        assert!(bound.is_err(), "a stale set was bound");
        assert!(!device.retire(set), "already retired with its buffer");
        drop((readback, target, pass));
        device.wait_idle().unwrap();
    });
}

/// A compute shader writing a storage buffer; dynamic offsets checked
/// against their buffer.
#[test]
fn compute_and_dynamic_offsets() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let fill = shader(device, include_bytes!("shaders/fill.comp.spv"));
        let set_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 4,
        };
        let layout = device
            .create_pipeline_layout(&[set_layout], &[push])
            .unwrap();
        let pipeline = device
            .create_compute_pipeline(layout, Shader::main(fill), None)
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let out = Mapped::<u32>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryUse::Readback,
        )
        .unwrap();
        // One set per slot: each names its slot's range.
        let range = out.bytes();
        let set_for = |slot| {
            device
                .create_descriptor_set(
                    set_layout,
                    &[Write::new(
                        0,
                        Descriptor::Buffer {
                            buffer: out.buffer(),
                            offset: out.offset(slot),
                            range,
                        },
                    )],
                )
                .unwrap()
        };
        in_frame(
            gpu,
            |rec, slot| {
                let set = set_for(slot);
                rec.bind_compute_pipeline(pipeline);
                rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[7u32]);
                rec.dispatch(1, 1, 1);
                rec.barrier(&Barriers {
                    memory: &[MemoryBarrier {
                        src: Scope::new(
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        ),
                        dst: HOST_READ,
                    }],
                    ..Barriers::default()
                });
            },
            |frame| {
                let want: Vec<u32> = (7..71).collect();
                assert_eq!(out.get(frame), want);
            },
            &mut frames,
        );

        let dynamic_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let pl = device
            .create_pipeline_layout(&[dynamic_layout], &[])
            .unwrap();
        let uniforms = device
            .create_buffer(&BufferDesc {
                size: 1024,
                usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        let set = device
            .create_descriptor_set(
                dynamic_layout,
                &[Write::new(
                    0,
                    Descriptor::Buffer {
                        buffer: uniforms,
                        offset: 0,
                        range: 256,
                    },
                )],
            )
            .unwrap();
        assert_eq!(set.dynamic_count(), 1);
        let bind = |offset: u32| {
            common::catch_quietly(|| {
                device
                    .run_now(queue, |rec| {
                        rec.bind_descriptor_sets(
                            vk::PipelineBindPoint::COMPUTE,
                            pl,
                            0,
                            &[set],
                            &[offset],
                        );
                    })
                    .unwrap();
            })
            .is_ok()
        };
        assert!(bind(768), "the last 256 bytes");
        assert!(!bind(1024), "past the buffer");
        drop(out);
        device.wait_idle().unwrap();
    });
}

/// The first of `candidates` the device can use as a depth-stencil
/// attachment and copy from.
fn depth_format(device: &Device, candidates: &[vk::Format]) -> Option<vk::Format> {
    candidates.iter().copied().find(|&f| {
        // SAFETY: a plain query of the device's physical device.
        let props = unsafe {
            device
                .instance()
                .get_physical_device_format_properties(device.physical(), f)
        };
        props.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC,
        )
    })
}

/// A depth-stencil attachment cleared by its pass, both aspects copied out.
#[test]
fn depth_and_stencil() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let Some(format) = depth_format(
            device,
            &[
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D24_UNORM_S8_UINT,
            ],
        ) else {
            eprintln!("no depth-stencil format: skipped");
            return;
        };
        let image = device
            .create_image(&ImageDesc::d2(
                format,
                8,
                8,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ))
            .unwrap();
        let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
        let pass = Pass::new(device, &[], Some(Attachment::cleared(format))).unwrap();
        let target = Target::new(&pass, &[], Some(view)).unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        // 64 depth texels of 4 bytes, then 64 stencil bytes.
        let readback = Mapped::<u8>::new(
            device,
            &frames,
            64 * 4 + 64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let tests = Scope::new(
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        let (buffer, offset_of) = (readback.buffer(), |slot| readback.offset(slot));
        in_frame(
            gpu,
            |rec, slot| {
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        Scope::NONE,
                        tests,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::ATTACHMENT_OPTIMAL,
                    )],
                    ..Barriers::default()
                });
                let clear = vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.25,
                        stencil: 7,
                    },
                };
                drop(rec.begin_pass(&target, &[clear]));
                rec.barrier(&Barriers {
                    images: &[ImageBarrier::whole(
                        image,
                        tests,
                        TRANSFER_READ,
                        vk::ImageLayout::ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )],
                    ..Barriers::default()
                });
                let region = |aspect, at| vk::BufferImageCopy {
                    buffer_offset: offset_of(slot) + at,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: layers(aspect),
                    image_offset: vk::Offset3D::default(),
                    image_extent: image.extent(),
                };
                rec.copy_image_to_buffer(
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[
                        region(vk::ImageAspectFlags::DEPTH, 0),
                        region(vk::ImageAspectFlags::STENCIL, 256),
                    ],
                );
            },
            |frame| {
                let bytes = readback.get(frame);
                for texel in bytes[..256].as_chunks::<4>().0 {
                    let raw = u32::from_le_bytes(*texel);
                    let depth = if format == vk::Format::D32_SFLOAT_S8_UINT {
                        f64::from(f32::from_bits(raw))
                    } else {
                        f64::from(raw & 0x00FF_FFFF) / f64::from(0x00FF_FFFF)
                    };
                    assert!((depth - 0.25).abs() < 1e-3, "depth {depth}");
                }
                assert!(
                    bytes[256..].iter().all(|&s| s == 7),
                    "stencil {:?}",
                    &bytes[256..264]
                );
            },
            &mut frames,
        );
        drop((readback, target, pass));
        device.retire(view);
        device.retire(image);
        device.wait_idle().unwrap();
    });
}

/// A texture uploaded through staging, read back; byte writes into a
/// uniform ring; a buffer of one slot reached from another.
#[test]
fn uploads_and_byte_writes() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let format = vk::Format::R8G8B8A8_UNORM;
        let image = device
            .create_image(&ImageDesc::d2(
                format,
                4,
                4,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            ))
            .unwrap();
        let pixels: Vec<u8> = (0..64).collect();
        let whole = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: layers(vk::ImageAspectFlags::COLOR),
            image_offset: vk::Offset3D::default(),
            image_extent: image.extent(),
        };
        device
            .upload_image(
                queue,
                image,
                &pixels,
                &[whole],
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let readback = Mapped::<u8>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let mut uniforms = Mapped::<u8>::new(
            device,
            &frames,
            512,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryUse::Upload,
        )
        .unwrap();
        let (buffer, offset_of) = (readback.buffer(), |slot| readback.offset(slot));
        in_frame(
            gpu,
            |rec, slot| {
                rec.copy_image_to_buffer(
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[vk::BufferImageCopy {
                        buffer_offset: offset_of(slot),
                        ..whole
                    }],
                );
            },
            |frame| {
                assert_eq!(readback.get(frame), pixels);
                uniforms.write(frame, 256, &[1.0f32, 2.0, 3.0, 4.0]);
                uniforms.write(frame, 3, &0xAABB_CCDDu32);
                let bytes = uniforms.get_mut(frame);
                assert_eq!(&bytes[3..7], 0xAABB_CCDDu32.to_le_bytes());
                assert_eq!(&bytes[256..260], 1.0f32.to_le_bytes());
                drop(bytes);
                let past = common::catch_quietly(|| uniforms.write(frame, 510, &0u32));
                assert!(past.is_err(), "a write past the range");

                let mut own = Mapped::<u32>::for_slot(
                    device,
                    frame.slot(),
                    16,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    MemoryUse::Staging,
                )
                .unwrap();
                own.get_mut(frame).fill(5);
                assert_eq!(own.offset(frame.slot()), 0);
                drop(own);
            },
            &mut frames,
        );
        let frame = frames.begin().unwrap();
        let mut other = Mapped::<u32>::for_slot(
            device,
            frame.slot(),
            4,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Staging,
        )
        .unwrap();
        drop(frame);
        let next = frames.begin().unwrap();
        let reached = common::catch_quietly(|| {
            other.get_mut(&next).fill(1);
        });
        assert!(
            reached.is_err(),
            "a buffer of one slot reached from another"
        );
        drop(next);
        drop((other, readback, uniforms));
        device.retire(image);
        device.wait_idle().unwrap();
    });
}

/// A pipeline cache filled by a compute pipeline, saved and seeded again;
/// data with another device's header seeds nothing.
#[test]
fn pipeline_cache_round_trip() {
    both(|gpu| {
        let device = gpu.device();
        let fill = shader(device, include_bytes!("shaders/fill.comp.spv"));
        let set_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 4,
        };
        let layout = device
            .create_pipeline_layout(&[set_layout], &[push])
            .unwrap();

        let cache = device.create_pipeline_cache(&[]).unwrap();
        let pipeline = device
            .create_compute_pipeline(layout, Shader::main(fill), Some(cache))
            .unwrap();
        let data = device.pipeline_cache_data(cache).unwrap();
        assert!(data.len() >= 32, "no header in {} bytes", data.len());
        device.retire(cache);

        let seeded = device.create_pipeline_cache(&data).unwrap();
        let again = device
            .create_compute_pipeline(layout, Shader::main(fill), Some(seeded))
            .unwrap();
        assert!(device.pipeline_cache_data(seeded).unwrap().len() >= 32);

        // Whatever isn't whole starts as empty as a new cache.
        let empty = device.create_pipeline_cache(&[]).unwrap();
        let empty_len = device.pipeline_cache_data(empty).unwrap().len();
        assert!(empty_len < data.len(), "the seeded cache holds more");
        let mut damaged = data.clone();
        let last = damaged.len() - 1;
        damaged[last] ^= 0xff;
        let mut run_on = data.clone();
        run_on.push(0);
        let mut fresh = vec![empty];
        for bad in [&data[..20], &data[..data.len() - 1], &damaged, &run_on] {
            let cache = device.create_pipeline_cache(bad).unwrap();
            assert_eq!(device.pipeline_cache_data(cache).unwrap().len(), empty_len);
            fresh.push(cache);
        }
        for c in std::iter::once(seeded).chain(fresh) {
            device.retire(c);
        }
        device.retire(pipeline);
        device.retire(again);
        device.retire(fill);
        device.wait_idle().unwrap();
    });
}

/// A mip chain halves each level from the one above: a 4 × 4 image black
/// on the left, white on the right, is that at 2 × 2 and grey at 1 × 1.
#[test]
fn mips_halve_down_to_one_texel() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let format = vk::Format::R8G8B8A8_UNORM;
        let needs = vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        assert!(
            device
                .format_properties(format)
                .optimal_tiling_features
                .contains(needs),
            "RGBA8 blits linearly on every device"
        );
        let image = device
            .create_image(&ImageDesc {
                mips: 3,
                ..ImageDesc::d2(
                    format,
                    4,
                    4,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                )
            })
            .unwrap();
        let pixels: Vec<u8> = (0..16)
            .flat_map(|i| if i % 4 < 2 { [0, 0, 0, 255] } else { [255; 4] })
            .collect();
        let first = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: layers(vk::ImageAspectFlags::COLOR),
            image_offset: vk::Offset3D::default(),
            image_extent: image.extent(),
        };
        let readable = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        device
            .upload_image(queue, image, &pixels, &[first], readable)
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        // Mip 1 (2 × 2), then mip 2 (1 × 1).
        let readback = Mapped::<u8>::new(
            device,
            &frames,
            20,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let (buffer, offset_of) = (readback.buffer(), |slot| readback.offset(slot));
        let sampled = Scope::new(
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        in_frame(
            gpu,
            |rec, slot| {
                let source = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                rec.generate_mips(image, (readable, sampled), (source, TRANSFER_READ));
                for (level, at, side) in [(1, 0, 2), (2, 16, 1)] {
                    rec.copy_image_to_buffer(
                        image,
                        source,
                        buffer,
                        &[vk::BufferImageCopy {
                            buffer_offset: offset_of(slot) + at,
                            image_subresource: vk::ImageSubresourceLayers {
                                mip_level: level,
                                ..layers(vk::ImageAspectFlags::COLOR)
                            },
                            image_extent: vk::Extent3D {
                                width: side,
                                height: side,
                                depth: 1,
                            },
                            ..first
                        }],
                    );
                }
            },
            |frame| {
                let got = readback.get(frame);
                let red: Vec<u8> = got.chunks(4).map(|t| t[0]).collect();
                assert_eq!(red[..4], [0, 255, 0, 255], "mip 1: the halves");
                assert!(
                    (127..=128).contains(&red[4]),
                    "mip 2: their average, {}",
                    red[4]
                );
            },
            &mut frames,
        );
        drop(readback);
        device.retire(image);
        device.wait_idle().unwrap();
    });
}

/// A specialization constant set at pipeline creation replaces the
/// shader's default.
#[test]
fn specialization_constants() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let module = shader(device, include_bytes!("shaders/constant.comp.spv"));
        let set_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let layout = device.create_pipeline_layout(&[set_layout], &[]).unwrap();
        let constants = [(3, 40)];
        let pipeline = device
            .create_compute_pipeline(
                layout,
                Shader::main(module).with_constants(&constants),
                None,
            )
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let out = Mapped::<u32>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryUse::Readback,
        )
        .unwrap();
        let range = out.bytes();
        in_frame(
            gpu,
            |rec, slot| {
                let set = device
                    .create_descriptor_set(
                        set_layout,
                        &[Write::new(
                            0,
                            Descriptor::Buffer {
                                buffer: out.buffer(),
                                offset: out.offset(slot),
                                range,
                            },
                        )],
                    )
                    .unwrap();
                rec.bind_compute_pipeline(pipeline);
                rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                rec.dispatch(1, 1, 1);
                rec.barrier(&Barriers {
                    memory: &[MemoryBarrier {
                        src: Scope::new(
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        ),
                        dst: HOST_READ,
                    }],
                    ..Barriers::default()
                });
            },
            |frame| {
                let want: Vec<u32> = (40..104).collect();
                assert_eq!(out.get(frame), want, "the constant, not the default 1");
            },
            &mut frames,
        );
        drop(out);
        device.wait_idle().unwrap();
    });
}

/// One vertex of [`egui_like_draw`]: a position in pixels, texture
/// coordinates and a premultiplied colour, 20 bytes as egui lays them out.
fn vertex(out: &mut Vec<u8>, pos: [f32; 2], uv: [f32; 2], color: [u8; 4]) {
    for v in pos.into_iter().chain(uv) {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out.extend_from_slice(&color);
}

/// A rectangle of four vertices from `min` to `max`, texture coordinates
/// 0 to 1.
fn rect(out: &mut Vec<u8>, min: [f32; 2], max: [f32; 2], color: [u8; 4]) {
    vertex(out, min, [0.0, 0.0], color);
    vertex(out, [max[0], min[1]], [1.0, 0.0], color);
    vertex(out, max, [1.0, 1.0], color);
    vertex(out, [min[0], max[1]], [0.0, 1.0], color);
}

/// What a GUI renderer draws, checked pixel by pixel against the CPU: two
/// meshes in one vertex and one index buffer pushed to a growing
/// [`Staging`](majestix_vk::memory::Staging) ring, drawn with
/// `draw_indexed` at their `first_index` and `vertex_offset`, each with its
/// texture (nearest and linear), the second under a scissor and blended
/// premultiplied over the clear colour. The first texture is changed in
/// part after its upload.
#[test]
fn egui_like_draw() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let vert = shader(device, include_bytes!("shaders/mesh.vert.spv"));
        let frag = shader(device, include_bytes!("shaders/textured.frag.spv"));
        let set_layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                count: 1,
                stages: vk::ShaderStageFlags::FRAGMENT,
            }])
            .unwrap();
        let push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: 8,
        };
        let layout = device
            .create_pipeline_layout(&[set_layout], &[push])
            .unwrap();

        // Texture A, 2x2, nearest: white, red / green, blue, then its
        // last texel made yellow in place. Texture B, 2x1, linear: black
        // to white.
        let texture = |w: u32, h: u32, bytes: &[u8]| {
            let image = device
                .create_image(&ImageDesc::d2(
                    vk::Format::R8G8B8A8_UNORM,
                    w,
                    h,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                ))
                .unwrap();
            let region = vk::BufferImageCopy {
                image_subresource: layers(vk::ImageAspectFlags::COLOR),
                image_extent: image.extent(),
                ..vk::BufferImageCopy::default()
            };
            device
                .upload_image(
                    queue,
                    image,
                    bytes,
                    &[region],
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .unwrap();
            image
        };
        let a = texture(
            2,
            2,
            &[
                255, 255, 255, 255, 255, 0, 0, 255, //
                0, 255, 0, 255, 0, 0, 255, 255,
            ],
        );
        device
            .update_image(
                queue,
                a,
                &[255, 255, 0, 255],
                &[vk::BufferImageCopy {
                    image_subresource: layers(vk::ImageAspectFlags::COLOR),
                    image_offset: vk::Offset3D { x: 1, y: 1, z: 0 },
                    image_extent: vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    ..vk::BufferImageCopy::default()
                }],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .unwrap();
        let b = texture(2, 1, &[0, 0, 0, 255, 255, 255, 255, 255]);
        let sampler = |filter: vk::Filter| {
            let clamp = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(filter)
                        .min_filter(filter)
                        .address_mode_u(clamp)
                        .address_mode_v(clamp)
                        .address_mode_w(clamp),
                )
                .unwrap()
        };
        let set_of = |image, filter| {
            let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
            device
                .create_descriptor_set(
                    set_layout,
                    &[Write::new(0, Descriptor::sampled(view, sampler(filter)))],
                )
                .unwrap()
        };
        let (set_a, set_b) = (
            set_of(a, vk::Filter::NEAREST),
            set_of(b, vk::Filter::LINEAR),
        );

        let format = vk::Format::R8G8B8A8_UNORM;
        let image = device
            .create_image(&ImageDesc::d2(
                format,
                16,
                16,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ))
            .unwrap();
        let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
        let pass = Pass::new(device, &[Attachment::cleared(format)], None).unwrap();
        let target = Target::new(&pass, &[view], None).unwrap();
        let bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 20,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attribute = |location, format, offset| vk::VertexInputAttributeDescription {
            location,
            binding: 0,
            format,
            offset,
        };
        let attributes = [
            attribute(0, vk::Format::R32G32_SFLOAT, 0),
            attribute(1, vk::Format::R32G32_SFLOAT, 8),
            attribute(2, vk::Format::R8G8B8A8_UNORM, 16),
        ];
        let pipeline = device
            .create_graphics_pipeline(
                &pass,
                &Graphics {
                    bindings: &bindings,
                    attributes: &attributes,
                    blend: &[majestix_vk::render::PREMULTIPLIED],
                    ..Graphics::new(layout, Shader::main(vert), Some(Shader::main(frag)))
                },
            )
            .unwrap();

        // Mesh A over the top left quarter, opaque; mesh B over the right
        // half at half alpha, its last four rows scissored off.
        let mut vertices = Vec::new();
        rect(&mut vertices, [0.0, 0.0], [8.0, 8.0], [255; 4]);
        rect(&mut vertices, [8.0, 0.0], [16.0, 16.0], [128, 0, 0, 128]);
        let quad = [0u32, 1, 2, 0, 2, 3];
        let indices: Vec<u8> = quad
            .iter()
            .chain(&quad)
            .flat_map(|i| i.to_ne_bytes())
            .collect();

        let mut frames = Frames::new(device, queue, 2).unwrap();
        frames.set_timeout(Some(std::time::Duration::from_secs(30)));
        let mut meshes = majestix_vk::memory::Staging::with_usage(
            device,
            &frames,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
            MemoryUse::Upload,
            0,
            64,
        );
        let readback = Mapped::<[u8; 4]>::new(
            device,
            &frames,
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let slot = {
            let frame = frames.begin().unwrap();
            meshes
                .prepare(&frame, vertices.len() + indices.len() + 4)
                .unwrap();
            let (vb, vo) = meshes.push(&frame, &vertices, 4).unwrap();
            let (ib, io) = meshes.push(&frame, &indices, 4).unwrap();
            let mut rec = frame.record().unwrap();
            let slot = rec.slot().unwrap();
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    image,
                    Scope::NONE,
                    COLOR_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::ATTACHMENT_OPTIMAL,
                )],
                ..Barriers::default()
            });
            {
                let clear = vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.5, 1.0],
                    },
                };
                let mut pass = rec.begin_pass(&target, &[clear]);
                pass.set_viewport(
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: 16.0,
                        height: 16.0,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                pass.bind_pipeline(pipeline);
                pass.push_constants(layout, vk::ShaderStageFlags::VERTEX, 0, &[[16.0f32, 16.0]]);
                pass.bind_vertex_buffers(0, &[(vb, vo)]);
                pass.bind_index_buffer(ib, io, vk::IndexType::UINT32);
                let scissor = |height| vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D { width: 16, height },
                };
                pass.set_scissor(0, &[scissor(16)]);
                pass.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set_a],
                    &[],
                );
                pass.draw_indexed(6, 1, 0, 0, 0);
                pass.set_scissor(0, &[scissor(12)]);
                pass.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set_b],
                    &[],
                );
                pass.draw_indexed(6, 1, 6, 4, 0);
            }
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    image,
                    COLOR_WRITE,
                    TRANSFER_READ,
                    vk::ImageLayout::ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )],
                ..Barriers::default()
            });
            rec.copy_image_to_buffer(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer(),
                &[vk::BufferImageCopy {
                    buffer_offset: readback.offset(slot),
                    image_subresource: layers(vk::ImageAspectFlags::COLOR),
                    image_extent: image.extent(),
                    ..vk::BufferImageCopy::default()
                }],
            );
            let done = rec.finish().unwrap();
            frame.submit(queue, [done], &[], &[]).unwrap();
            slot
        };
        drop(frames.begin().unwrap());
        let frame = frames.begin().unwrap();
        assert_eq!(frame.slot(), slot);

        // The CPU's picture, in 0..1.
        let clear = [0.0, 0.0, 0.5, 1.0];
        let a_texels = [
            [[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
            [[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]],
        ];
        let expected = |x: usize, y: usize| -> [f32; 4] {
            if x < 8 && y < 8 {
                return a_texels[y / 4][x / 4];
            }
            if x < 8 || y >= 12 {
                return clear;
            }
            // Linear between the two texels' centres, clamped at the edges.
            let u = (f32::from(u8::try_from(x).unwrap()) - 8.0 + 0.5) / 8.0;
            let w = (u * 2.0 - 0.5).clamp(0.0, 1.0);
            let alpha = 128.0 / 255.0;
            [
                alpha * w,
                0.0,
                clear[2] * (1.0 - alpha),
                alpha * (1.0 - clear[3]) + clear[3],
            ]
        };
        let texels = readback.get(&frame);
        for y in 0..16 {
            for x in 0..16 {
                let got = texels[y * 16 + x];
                let want = expected(x, y).map(|v| v * 255.0);
                let off = got
                    .iter()
                    .zip(want)
                    .map(|(&g, w)| (f32::from(g) - w).abs())
                    .fold(0.0, f32::max);
                assert!(off <= 3.5, "pixel {x},{y}: {got:?}, want {want:?}");
            }
        }
        drop(frame);
        drop((readback, meshes, frames, target, pass));
        device.wait_idle().unwrap();
    });
}
