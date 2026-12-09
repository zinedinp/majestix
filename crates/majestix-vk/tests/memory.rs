//! Sub-allocation and retiring from several threads, against a real
//! device (see `gpu.rs`).

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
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
        // One empty block stays for the next allocation, until trimmed.
        assert!(device.allocations().live() - before <= 1);
        assert_eq!(device.memory_blocks().1, dedicated_before);
        device.trim_memory();
        assert_eq!(device.allocations().live(), before);
        assert_eq!(device.memory_blocks(), (shared_before, dedicated_before));
    });
}

/// A resource made and retired over and over reuses the kept empty block
/// instead of allocating one each time; a policy with a cap keeps none.
#[test]
fn an_empty_block_is_kept_for_the_next() {
    both(|gpu| {
        let device = gpu.device();
        device.on_warning(|w| panic!("unexpected warning: {w}"));
        device.trim_memory();
        let before = device.allocations().live();
        let desc = ImageDesc::d2(
            vk::Format::R8G8B8A8_UNORM,
            64,
            64,
            vk::ImageUsageFlags::SAMPLED,
        );
        for _ in 0..20 {
            let image = device.create_image(&desc).unwrap();
            assert!(
                device.allocations().live() - before <= 1,
                "one block at most"
            );
            device.retire(image);
            device.wait_idle().unwrap();
            assert_eq!(device.allocations().live() - before, 1, "kept");
        }
        device.trim_memory();
        assert_eq!(device.allocations().live(), before);

        let policy = device.memory_policy();
        device.set_memory_policy(majestix_vk::MemoryPolicy::compute(90));
        let image = device.create_image(&desc).unwrap();
        device.retire(image);
        device.wait_idle().unwrap();
        assert_eq!(device.allocations().live(), before, "a cap keeps none");
        device.set_memory_policy(policy);
    });
}

/// Eight threads allocate and free in the same memory type at once: the
/// driver calls run outside the pool's lock, and every range is its own.
#[test]
fn threads_allocate_side_by_side() {
    both(|gpu| {
        let device = gpu.device();
        let desc = BufferDesc {
            size: 64 << 10,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: MemoryUse::Upload,
            priority: majestix_vk::memory::Priority::Normal,
        };
        let held: Vec<_> = thread::scope(|s| {
            let threads: Vec<_> = (0..8u8)
                .map(|t| {
                    s.spawn(move || {
                        (0..64u8)
                            .map(|i| {
                                let buffer = device.create_buffer(&desc).unwrap();
                                device.write(buffer, 0, &[t, i]).unwrap();
                                (buffer, [t, i])
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads
                .into_iter()
                .flat_map(|t| t.join().unwrap())
                .collect()
        });
        let after = device.submit(gpu.queue(), |_| Ok(())).unwrap();
        after.wait(std::time::Duration::from_secs(10)).unwrap();
        for &(buffer, want) in &held {
            let mut got = [0u8; 2];
            device.read(&after, buffer, 0, &mut got).unwrap();
            assert_eq!(got, want, "a range shared with another thread");
        }
        for (buffer, _) in held {
            device.retire(buffer);
        }
        device.wait_idle().unwrap();
        device.trim_memory();
    });
}

/// A buffer whose address a shader takes: refused without the feature,
/// with it memory that has the address flag (the validation layer checks)
/// and an address.
#[test]
fn device_addresses_need_the_feature() {
    let desc = BufferDesc {
        size: 4096,
        usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        memory: MemoryUse::Device,
        priority: majestix_vk::memory::Priority::Normal,
    };
    if let Some(gpu) = common::gpu(common::LEGACY) {
        let d = gpu.device();
        assert!(matches!(
            d.create_buffer(&desc),
            Err(majestix_vk::Error::Invalid(_))
        ));
    }
    let Some(gpu) = common::gpu(&[majestix_vk::numerobis::vulkan::Capability::BufferDeviceAddress])
    else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    if !d
        .plan()
        .has(majestix_vk::numerobis::vulkan::Capability::BufferDeviceAddress)
    {
        eprintln!("no bufferDeviceAddress: skipped");
        return;
    }
    let buffer = d.create_buffer(&desc).unwrap();
    let address = d.buffer_address(buffer).unwrap().expect("an address");
    assert_ne!(address, 0);
    let plain = d
        .create_buffer(&BufferDesc {
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            ..desc
        })
        .unwrap();
    assert_eq!(d.buffer_address(plain).unwrap(), None);
    d.retire(buffer);
    d.retire(plain);
    d.wait_idle().unwrap();
    drop(gpu);
    assert_eq!(
        common::ERRORS.load(Ordering::SeqCst),
        0,
        "validation errors"
    );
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
/// The budget left in the device's own memory, where the driver tells:
/// a new allocation counts at once, not with the next read a second on.
#[test]
fn the_budget_counts_new_allocations_at_once() {
    both(|gpu| {
        let device = gpu.device();
        let Some(before) = device.memory_budget() else {
            eprintln!("no memory budget: nothing to check");
            return;
        };
        let used = before.used.expect("Vulkan's budget says what is used");
        let size = 64 << 20;
        let big = device
            .create_buffer(&BufferDesc {
                size,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        let after = device.memory_budget().unwrap();
        assert!(
            after.used.unwrap() >= used + size,
            "{after:?} after {size} more than {before:?}"
        );
        device.retire(big);
        device.wait_idle().unwrap();
    });
}

/// A panic while recording gives the submission's pin and command kit
/// back: what was staged (or retired) before it is still freed.
#[test]
fn a_panic_while_recording_gives_everything_back() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let dst = device
            .create_buffer(&BufferDesc {
                size: 4096,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        device.wait_idle().unwrap();
        device.trim_memory();
        assert_eq!(device.staging_chunks(), 0);
        let in_flight = device.submissions_in_flight();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            device.run_now(queue, |rec| {
                rec.write_buffer(dst, 0, &[7u8; 1024]).unwrap();
                panic!("on purpose, after staging");
            })
        }));
        assert!(panicked.is_err());
        assert_eq!(device.submissions_in_flight(), in_flight);
        device.wait_idle().unwrap();
        device.trim_memory();
        assert_eq!(device.staging_chunks(), 0, "the pin outlived the panic");
        device
            .run_now(queue, |rec| rec.write_buffer(dst, 0, &[1u8; 1024]))
            .unwrap()
            .unwrap();
        device.retire(dst);
        device.wait_idle().unwrap();
    });
}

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

/// Without `VK_EXT_memory_priority` the priorities mean nothing to the
/// driver, and resources of all three share one block.
#[test]
fn priorities_share_blocks_without_the_extension() {
    let Some(gpu) = common::gpu(common::LEGACY) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    d.trim_memory();
    let before = d.allocations().live();
    let made: Vec<_> = [
        majestix_vk::memory::Priority::Low,
        majestix_vk::memory::Priority::Normal,
        majestix_vk::memory::Priority::High,
    ]
    .into_iter()
    .map(|priority| {
        d.create_buffer(&BufferDesc {
            size: 4096,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: MemoryUse::Device,
            priority,
        })
        .unwrap()
    })
    .collect();
    assert_eq!(
        d.allocations().live() - before,
        1,
        "one block for all three"
    );
    for b in made {
        d.retire(b);
    }
    d.wait_idle().unwrap();
    d.trim_memory();
    assert_eq!(d.allocations().live(), before);
}
