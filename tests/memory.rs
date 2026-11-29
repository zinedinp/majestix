//! Sub-allocation and retiring from several threads, against a real
//! device (see `gpu.rs`).

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use common::both;
use majestix_vk::ash::vk;
use majestix_vk::{
    BLOCK_CAP, Binding, BufferDesc, Descriptor, Frames, ImageDesc, MemoryUse, ViewDesc, Write,
};

/// Many small textures share a few blocks (Melon's baked item icons: 575
/// allocations one each); a large buffer gets one of its own; every block
/// goes once its last resource has.
#[test]
fn textures_share_blocks() {
    both(|gpu| {
        let device = gpu.device();
        device.on_warning(|w| panic!("unexpected warning: {w}"));
        let before = device.allocations().live();
        let (shared_before, dedicated_before) = device.memory_blocks();
        let images: Vec<_> = (0..600)
            .map(|_| {
                device
                    .create_image(&ImageDesc::d2(
                        vk::Format::R8G8B8A8_UNORM,
                        16,
                        16,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    ))
                    .unwrap()
            })
            .collect();
        let live = device.allocations().live() - before;
        assert!(live <= 4, "600 textures in {live} allocations");
        let big = device
            .create_buffer(&BufferDesc {
                size: BLOCK_CAP,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        assert_eq!(
            device.memory_blocks().1,
            dedicated_before + 1,
            "a block's worth on its own"
        );
        for image in images {
            device.retire(image);
        }
        device.retire(big);
        device.wait_idle().unwrap();
        assert_eq!(device.allocations().live(), before);
        assert_eq!(device.memory_blocks(), (shared_before, dedicated_before));
    });
}

/// Mapped memory of every use, side by side in host-visible blocks.
#[test]
fn mapped_uses() {
    both(|gpu| {
        let device = gpu.device();
        let frames = Frames::new(device, gpu.queue(), 3).unwrap();
        for memory in [MemoryUse::Upload, MemoryUse::Readback, MemoryUse::Staging] {
            let rings: Vec<_> = (0..8)
                .map(|_| {
                    majestix_vk::Mapped::<u64>::new(
                        device,
                        &frames,
                        100,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                        memory,
                    )
                    .unwrap()
                })
                .collect();
            drop(rings);
        }
        drop(frames);
        device.wait_idle().unwrap();
    });
}

/// One thread records frames that create, use and retire buffers while
/// two others create and retire buffers, images, views and descriptor sets
/// naming them: what the retire queue's epochs are for.
#[test]
fn retire_while_recording() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let layout = device
            .create_descriptor_set_layout(&[
                Binding {
                    binding: 0,
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                },
                Binding {
                    binding: 1,
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                },
            ])
            .unwrap();
        let done = AtomicBool::new(false);
        let desc = BufferDesc {
            size: 4096,
            usage: vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: MemoryUse::Device,
            priority: majestix_vk::memory::Priority::Normal,
        };
        thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let mut made = 0;
                    while !done.load(Ordering::Relaxed) || made < 50 {
                        let buffer = device.create_buffer(&desc).unwrap();
                        let image = device
                            .create_image(&ImageDesc::d2(
                                vk::Format::R8G8B8A8_UNORM,
                                8,
                                8,
                                vk::ImageUsageFlags::SAMPLED,
                            ))
                            .unwrap();
                        let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
                        let set = device
                            .create_descriptor_set(
                                layout,
                                &[
                                    Write::new(0, Descriptor::buffer(buffer)),
                                    Write::new(
                                        1,
                                        Descriptor::Image {
                                            view,
                                            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        },
                                    ),
                                ],
                            )
                            .unwrap();
                        // The image first: the view and the set go with it.
                        assert!(device.retire(image));
                        assert!(!device.is_live(&set));
                        device.retire(view);
                        device.retire(buffer);
                        made += 1;
                    }
                });
            }
            let mut frames = Frames::new(device, queue, 2).unwrap();
            for _ in 0..60 {
                let frame = frames.begin().unwrap();
                let buffer = device.create_buffer(&desc).unwrap();
                let mut rec = frame.record().unwrap();
                rec.fill_buffer(buffer, 0, vk::WHOLE_SIZE, 3);
                let recorded = rec.finish().unwrap();
                device.retire(buffer);
                frame.submit(queue, [recorded], &[], &[]).unwrap();
            }
            done.store(true, Ordering::Relaxed);
        });
        device.wait_idle().unwrap();
    });
}
