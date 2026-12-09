//! What waits for its epoch before it is used again: arena ranges, staging
//! buffers, descriptor pools; and the queries that count a frame.

mod common;

use common::{both, gpu};
use majestix_vk::ash::vk;
use majestix_vk::numerobis::vulkan::Capability as Cap;
use majestix_vk::{
    Arena, Binding, BufferDesc, Descriptor, Frames, Mapped, MemoryUse, Priority, Staging, Write,
};

/// A freed range comes back only once the frame that freed it is done;
/// what was placed reads back the same, written directly or copied from
/// staging.
#[test]
fn arena_reuses_ranges_after_their_epoch() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        for memory in [
            MemoryUse::Device,
            MemoryUse::DeviceMapped,
            MemoryUse::Upload,
        ] {
            let mut arena = Arena::<u32>::new(
                device,
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                memory,
                Priority::Normal,
            )
            .unwrap();
            let mut staging = Staging::new(device, &frames, 1 << 20, 64);
            let readback = Mapped::<u32>::new(
                device,
                &frames,
                16,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryUse::Readback,
            )
            .unwrap();
            let a = arena.alloc(&[1; 8]).unwrap();
            let b = arena.alloc(&[2; 8]).unwrap();
            assert_eq!((a.offset, b.offset), (0, 8));
            assert!(arena.alloc(&[3]).is_none(), "full");
            arena.free(a);
            assert!(
                arena.alloc(&[3]).is_none(),
                "freed in the epoch being recorded"
            );
            let mut copied_in = None;
            for n in 0..6 {
                let frame = frames.begin().unwrap();
                staging.prepare(&frame, arena.pending_bytes()).unwrap();
                let mut rec = frame.record().unwrap();
                arena.record(&frame, &mut rec, &mut staging);
                if n == 0 {
                    rec.barrier(&majestix_vk::Barriers {
                        memory: &[majestix_vk::MemoryBarrier {
                            src: majestix_vk::Scope::new(
                                vk::PipelineStageFlags2::COPY,
                                vk::AccessFlags2::TRANSFER_WRITE,
                            ),
                            dst: majestix_vk::Scope::new(
                                vk::PipelineStageFlags2::COPY,
                                vk::AccessFlags2::TRANSFER_READ,
                            ),
                        }],
                        ..Default::default()
                    });
                    rec.copy_buffer(
                        arena.buffer(),
                        readback.buffer(),
                        &[vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: readback.offset(frame.slot()),
                            size: 64,
                        }],
                    );
                    copied_in = Some(frame.slot());
                } else if Some(frame.slot()) == copied_in && n == 2 {
                    assert_eq!(
                        readback.get(&frame)[..16],
                        [[1; 8], [2; 8]].concat()[..],
                        "{memory:?}"
                    );
                }
                let recorded = rec.finish().unwrap();
                frame.submit(queue, [recorded], &[], &[]).unwrap();
                arena.submitted();
            }
            assert_eq!(
                arena.alloc(&[3; 8]).map(|r| r.offset),
                Some(0),
                "back after its frame"
            );
            assert!(!arena.is_unused());
        }
        drop(frames);
        device.wait_idle().unwrap();
    });
}

/// A staging buffer grows to what a frame asks and goes after a long run
/// of frames needing little.
#[test]
fn staging_grows_and_trims() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let mut staging = Staging::new(device, &frames, 4096, 256);
        for n in 0..600 {
            let frame = frames.begin().unwrap();
            let want = if n < 2 { 100_000 } else { 16 };
            staging.prepare(&frame, want).unwrap();
            assert!(staging.remaining(&frame) >= want);
            let (_, at) = staging.push(&frame, &[7; 16], 16).unwrap();
            assert_eq!(at % 16, 0);
            if n < 2 {
                assert!(staging.bytes() >= 100_000);
            }
            let rec = frame.record().unwrap().finish().unwrap();
            frame.submit(queue, [rec], &[], &[]).unwrap();
        }
        assert!(
            staging.bytes() < 100_000,
            "trimmed to {} bytes",
            staging.bytes()
        );
        drop(staging);
        drop(frames);
        device.wait_idle().unwrap();
    });
}

/// `push_with` writes in place at a multiple of any alignment in the
/// buffer (each slot's range starts elsewhere in it), and a failing fill
/// keeps its bytes taken.
#[test]
fn staging_pushes_at_any_alignment() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let mut staging = Staging::new(device, &frames, 4096, 1000);
        for _ in 0..4 {
            let frame = frames.begin().unwrap();
            staging.prepare(&frame, 1000).unwrap();
            staging.push(&frame, &[1], 1).unwrap();
            let (_, at) = staging
                .push_with(&frame, 30, 48, |sink| {
                    sink.put(0, &[9; 30]);
                    Ok::<(), ()>(())
                })
                .unwrap()
                .unwrap();
            assert_eq!(at % 48, 0, "{at}");
            let left = staging.remaining(&frame);
            assert_eq!(staging.push_with(&frame, 8, 4, |_| Err("no")), Err("no"));
            assert!(staging.remaining(&frame) <= left - 8, "taken all the same");
            assert_eq!(
                staging.push_with(&frame, 1 << 20, 4, |_| Err("called")),
                Ok(None),
                "no room: not called"
            );
            let rec = frame.record().unwrap().finish().unwrap();
            frame.submit(queue, [rec], &[], &[]).unwrap();
        }
        drop(staging);
        drop(frames);
        device.wait_idle().unwrap();
    });
}

/// Sets of a full pool spill into a new one; once they are freed the
/// emptied pool goes and the next sets reuse what is left.
#[test]
fn descriptor_pools_are_reused() {
    both(|gpu| {
        let device = gpu.device();
        let layout = device
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let buffer = device
            .create_buffer(&BufferDesc::new(
                256,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryUse::Device,
            ))
            .unwrap();
        let before = device.descriptor_pools();
        let make = || {
            (0..600)
                .map(|_| {
                    device
                        .create_descriptor_set(layout, &[Write::new(0, Descriptor::buffer(buffer))])
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let sets = make();
        let grown = device.descriptor_pools();
        assert!(grown > before, "600 sets spill past one pool");
        for set in sets {
            device.retire(set);
        }
        device.wait_idle().unwrap();
        assert!(
            device.descriptor_pools() <= before.max(1),
            "emptied pools go"
        );
        let sets = make();
        assert!(
            device.descriptor_pools() <= grown,
            "no more than the first time"
        );
        drop(sets);
        device.retire(buffer);
        device.wait_idle().unwrap();
    });
}

/// Pipeline statistics: one value per statistic counted.
#[test]
fn statistics_pool_counts() {
    let Some(gpu) = gpu(&[Cap::PipelineStatistics]) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let device = gpu.device();
    if !device.plan().has(Cap::PipelineStatistics) {
        eprintln!("no pipelineStatisticsQuery: skipped");
        return;
    }
    let pool = device
        .create_statistics_pool(
            vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS
                | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES,
            2,
        )
        .unwrap();
    assert_eq!(pool.values(), 2);
    device
        .run_now(gpu.queue(), |rec| {
            rec.reset_query_pool(pool, 0, 2);
            rec.begin_query(pool, 0, false);
            rec.end_query(pool, 0);
            rec.begin_query(pool, 1, false);
            rec.end_query(pool, 1);
        })
        .unwrap();
    let results = device.query_results(pool, 0, 2).unwrap().unwrap();
    assert_eq!(results, [0; 4], "nothing ran between begin and end");
    device.retire(pool);
    device.wait_idle().unwrap();
}

/// Each heap reports its size, and with `VK_EXT_memory_budget` its budget.
#[test]
fn heaps_have_budgets() {
    both(|gpu| {
        let heaps = gpu.device().heaps();
        assert_ne!(heaps.len(), 0, "{heaps:?}");
        assert!(heaps.iter().all(|h| h.size > 0));
        if let Some(h) = heaps.iter().find(|h| h.budget.is_some()) {
            assert!(h.usage.is_some());
        }
    });
}
