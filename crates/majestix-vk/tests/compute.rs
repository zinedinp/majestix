//! Work outside the frame ring, as a compute host does it: submissions
//! waited for with a timeout, several in flight from several threads,
//! readback without frames, retiring while work runs, the memory cap, a
//! lost device, the `try_*` commands, uploads into part of an image, and
//! more than one device in a process. Against a real device (under the
//! validation layer when it is installed); skipped without a driver.

#![allow(clippy::too_many_lines, reason = "a test records a whole job")]

mod common;

use std::time::Duration;

use common::{ERRORS, both};
use majestix_vk::ash::vk;
use majestix_vk::numerobis::vulkan::{Capability as Cap, GlobalPriority};
use majestix_vk::sync::barrier::{MemoryBarrier, Scope};
use majestix_vk::{
    Barriers, Binding, Buffer, BufferDesc, Descriptor, Device, DeviceDesc, Error, Frames,
    ImageDesc, Instance, InstanceDesc, Mapped, MemoryPolicy, MemoryUse, OverBudget, Pipeline,
    PipelineLayout, Queue, QueueDesc, Recording, Shader, Spirv, SubmitSync, ViewDesc, Write,
};

const TIMEOUT: Duration = Duration::from_secs(30);

/// The tests that make several devices of their own take turns: the
/// NVIDIA driver once failed one of them with
/// `ERROR_INITIALIZATION_FAILED` while both made devices at once.
static MANY_DEVICES: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn many_devices() -> std::sync::MutexGuard<'static, ()> {
    MANY_DEVICES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const TRANSFER_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);
const TRANSFER_READ: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_READ,
);
const COMPUTE_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::SHADER_STORAGE_WRITE,
);
const COMPUTE_READ: Scope = Scope::new(
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::SHADER_STORAGE_READ,
);

const BOTH_WAYS: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

fn barrier(rec: &mut Recording<'_>, src: Scope, dst: Scope) {
    rec.barrier(&Barriers {
        memory: &[MemoryBarrier { src, dst }],
        ..Barriers::default()
    });
}

fn to_host(rec: &mut Recording<'_>) {
    rec.barrier(&Barriers {
        memory: &[MemoryBarrier::TO_HOST],
        ..Barriers::default()
    });
}

fn readback(device: &Device, size: u64) -> Buffer {
    device
        .create_buffer(&BufferDesc::new(
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        ))
        .unwrap()
}

fn region(src: u64, dst: u64, size: u64) -> vk::BufferCopy {
    vk::BufferCopy {
        src_offset: src,
        dst_offset: dst,
        size,
    }
}

fn module(device: &Device, spv: &[u8]) -> majestix_vk::ShaderModule {
    // SAFETY: glslc's output for Vulkan 1.0 (`tests/shaders`).
    let spirv = unsafe { Spirv::from_bytes(spv) };
    device.create_shader(&spirv).unwrap()
}

/// The spin shader's pipeline: one invocation counting `iterations` steps
/// into a storage buffer, keeping its submission in flight meanwhile.
struct Spin {
    pipeline: Pipeline,
    layout: PipelineLayout,
    set: majestix_vk::DescriptorSet,
}

impl Spin {
    fn new(device: &Device) -> (Self, Buffer) {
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
        let spin = module(device, include_bytes!("shaders/spin.comp.spv"));
        let pipeline = device
            .create_compute_pipeline(layout, Shader::main(spin), None)
            .unwrap();
        let out = device
            .create_buffer(&BufferDesc::new(
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryUse::Device,
            ))
            .unwrap();
        let set = device
            .create_descriptor_set(
                set_layout,
                &[Write::new(
                    0,
                    Descriptor::Buffer {
                        buffer: out,
                        offset: 0,
                        range: 16,
                    },
                )],
            )
            .unwrap();
        (
            Self {
                pipeline,
                layout,
                set,
            },
            out,
        )
    }

    fn record(&self, rec: &mut Recording<'_>, iterations: u32) {
        rec.bind_compute_pipeline(self.pipeline);
        rec.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[self.set],
            &[],
        );
        rec.push_constants(self.layout, vk::ShaderStageFlags::COMPUTE, 0, &[iterations]);
        rec.dispatch(1, 1, 1);
    }
}

/// A fill copied into a readback buffer and read without a frame ring, on
/// both routes; what a read refuses.
#[test]
fn submit_and_read_back_without_frames() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let work = d
            .create_buffer(&BufferDesc::new(4096, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let back = readback(d, 4096);
        let sub = d
            .submit(q, |rec| {
                rec.fill_buffer(work, 0, vk::WHOLE_SIZE, 0x1234_5678);
                barrier(rec, TRANSFER_WRITE, TRANSFER_READ);
                rec.copy_buffer(work, back, &[region(0, 0, 4096)]);
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        assert!(sub.is_done().unwrap());
        let mut out = vec![0u32; 1024];
        d.read(&sub, back, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0x1234_5678));
        assert!(matches!(
            d.read(&sub, back, 4092, &mut out[..2]),
            Err(Error::Invalid(_))
        ));
        // A buffer written by the CPU, read back the same way.
        d.write(back, 8, &[7u32, 8]).unwrap();
        d.read(&sub, back, 8, &mut out[..2]).unwrap();
        assert_eq!(out[..2], [7, 8]);
        d.retire(work);
        assert!(d.retire(back));
        assert_eq!(d.read(&sub, back, 0, &mut out), Err(Error::Stale("Buffer")));
        drop(sub);
        d.collect();
        assert_eq!(d.submissions_in_flight(), 0, "finished kits given back");
    });
}

/// Two threads with three submissions each in flight on one queue, waited
/// for in reverse; then the same kits serve again.
#[test]
fn two_threads_three_in_flight_on_one_queue() {
    const PER: u64 = 8 << 20;
    const TAIL: u64 = 4096;
    let Some(gpu) = common::gpu(common::MODERN) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    let work = d
        .create_buffer(&BufferDesc::new(6 * PER, BOTH_WAYS, MemoryUse::Device))
        .unwrap();
    let back = readback(d, 6 * TAIL);
    for round in 0..2u32 {
        std::thread::scope(|scope| {
            for t in 0..2u64 {
                let (d, q) = (d.clone(), q.clone());
                scope.spawn(move || {
                    let subs: Vec<_> = (0..3u64)
                        .map(|j| {
                            let k = t * 3 + j;
                            let value = u32::try_from(k).unwrap() + 1 + round * 100;
                            d.submit(&q, |rec| {
                                rec.fill_buffer(work, k * PER, PER, value);
                                barrier(rec, TRANSFER_WRITE, TRANSFER_READ);
                                rec.copy_buffer(
                                    work,
                                    back,
                                    &[region(k * PER + PER - TAIL, k * TAIL, TAIL)],
                                );
                                to_host(rec);
                                Ok(())
                            })
                            .map(|s| (k, value, s))
                            .unwrap()
                        })
                        .collect();
                    for (k, value, sub) in subs.iter().rev() {
                        sub.wait(TIMEOUT).unwrap();
                        let mut out = vec![0u32; 1024];
                        d.read(sub, back, k * TAIL, &mut out).unwrap();
                        assert!(out.iter().all(|v| v == value), "job {k}");
                    }
                });
            }
        });
        d.collect();
        assert_eq!(d.submissions_in_flight(), 0);
    }
    d.wait_idle().unwrap();
}

/// A buffer retired while a submission naming it runs is destroyed only
/// once the submission is seen finished; one retired after the last
/// submission goes at the next collect.
#[test]
fn retired_while_in_flight_waits_for_the_submission() {
    let Some(gpu) = common::gpu(common::MODERN) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    let (spin, spin_out) = Spin::new(d);
    // Larger than half a block: a dedicated allocation, counted on its own.
    let big = d
        .create_buffer(&BufferDesc::new(96 << 20, BOTH_WAYS, MemoryUse::Device))
        .unwrap();
    let (_, dedicated) = d.memory_blocks();
    let sub = d
        .submit(q, |rec| {
            spin.record(rec, 40_000_000);
            rec.fill_buffer(big, 0, vk::WHOLE_SIZE, 3);
            Ok(())
        })
        .unwrap();
    assert!(d.retire(big));
    assert!(!d.is_live(&big));
    let running = !sub.is_done().unwrap();
    d.collect();
    if running {
        assert_eq!(
            d.memory_blocks().1,
            dedicated,
            "destroyed while its submission ran"
        );
    } else {
        eprintln!("the spin finished before the check: nothing to compare");
    }
    sub.wait(TIMEOUT).unwrap();
    assert_eq!(d.memory_blocks().1, dedicated - 1, "gone once it finished");

    // Retired with nothing in flight: the next collect takes it.
    let late = d
        .create_buffer(&BufferDesc::new(96 << 20, BOTH_WAYS, MemoryUse::Device))
        .unwrap();
    assert_eq!(d.memory_blocks().1, dedicated);
    d.retire(late);
    d.collect();
    assert_eq!(d.memory_blocks().1, dedicated - 1);
    drop(sub);
    d.retire(spin_out);
}

/// Submissions next to a frame ring: what they pin holds back the frames'
/// collection, not the other way round.
#[test]
fn submissions_beside_a_frame_ring() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let mut frames = Frames::new(d, q, 2).unwrap();
        frames.set_timeout(Some(TIMEOUT));
        let (spin, spin_out) = Spin::new(d);
        let big = d
            .create_buffer(&BufferDesc::new(96 << 20, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let (_, dedicated) = d.memory_blocks();
        let sub = d
            .submit(q, |rec| {
                spin.record(rec, 20_000_000);
                rec.fill_buffer(big, 0, vk::WHOLE_SIZE, 3);
                Ok(())
            })
            .unwrap();
        d.retire(big);
        let mut running = !sub.is_done().unwrap();
        for _ in 0..4 {
            let frame = frames.begin().unwrap();
            running &= !sub.is_done().unwrap();
            if running {
                assert_eq!(d.memory_blocks().1, dedicated, "pinned by the submission");
            }
            let rec = frame.record().unwrap().finish().unwrap();
            frame.submit(q, [rec], &[], &[]).unwrap();
        }
        sub.wait(TIMEOUT).unwrap();
        for _ in 0..3 {
            let frame = frames.begin().unwrap();
            let rec = frame.record().unwrap().finish().unwrap();
            frame.submit(q, [rec], &[], &[]).unwrap();
        }
        assert_eq!(d.memory_blocks().1, dedicated - 1);
        d.retire(spin_out);
    });
}

/// A new buffer's bytes are 0 when made zeroed, in VRAM (filled) and in
/// mapped memory (cleared by the CPU).
#[test]
fn zeroed_buffers() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let size = 1 << 20;
        // Leave garbage behind in the memory the next buffer may get.
        let dirty = d
            .create_buffer(&BufferDesc::new(size, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        d.run_now(q, |rec| {
            rec.fill_buffer(dirty, 0, vk::WHOLE_SIZE, 0xDEAD_BEEF);
        })
        .unwrap();
        d.retire(dirty);
        d.collect();
        let zeroed = d
            .create_buffer_zeroed(
                q,
                &BufferDesc::new(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryUse::Device),
            )
            .unwrap();
        let back = readback(d, size);
        let sub = d
            .submit(q, |rec| {
                rec.copy_buffer(zeroed, back, &[region(0, 0, size)]);
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        let mut out = vec![1u32; usize::try_from(size / 4).unwrap()];
        d.read(&sub, back, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0), "VRAM zeroed");

        let mapped = d
            .create_buffer_zeroed(
                q,
                &BufferDesc::new(
                    size,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    MemoryUse::Readback,
                ),
            )
            .unwrap();
        d.read(&sub, mapped, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0), "mapped memory zeroed");
        for b in [zeroed, back, mapped] {
            d.retire(b);
        }
    });
}

/// f64 through a storage buffer bound with dynamic offsets: several
/// dispatches into one output, each picking its parameter block by offset,
/// equal to the CPU's result to the bit.
#[test]
fn f64_with_dynamic_offsets_matches_the_cpu() {
    const N: usize = 10_000;
    let Some(gpu) = common::gpu(&[Cap::Float64]) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    if !d.plan().has(Cap::Float64) {
        eprintln!("no shaderFloat64: skipped");
        return;
    }
    let set_layout = d
        .create_descriptor_set_layout(&[
            Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            },
            Binding {
                binding: 1,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            },
            Binding {
                binding: 2,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            },
        ])
        .unwrap();
    let layout = d.create_pipeline_layout(&[set_layout], &[]).unwrap();
    let scale = module(d, include_bytes!("shaders/scale_f64.comp.spv"));
    let pipeline = d
        .create_compute_pipeline(layout, Shader::main(scale), None)
        .unwrap();

    let x: Vec<f64> = (0..N)
        .map(|i| {
            let i = f64::from(u32::try_from(i).unwrap());
            i.sqrt() * 1.000_000_1 - 37.25 + 1.0 / (i + 3.0)
        })
        .collect();
    // Four windows of the array, each with its own factors.
    let windows: [(u32, u32, f64, f64); 4] = [
        (0, 2500, 1.0 / 3.0, 1e-17),
        (2500, 2500, -7.125, 0.1),
        (5000, 3000, std::f64::consts::PI, -2.0_f64.sqrt()),
        (8000, 2000, 1e300, 1e-300),
    ];
    let stride: u64 = 256;
    let mut params = vec![0u8; usize::try_from(stride).unwrap() * windows.len()];
    for (i, &(first, count, s, a)) in windows.iter().enumerate() {
        let at = i * 256;
        params[at..at + 4].copy_from_slice(&first.to_le_bytes());
        params[at + 4..at + 8].copy_from_slice(&count.to_le_bytes());
        params[at + 8..at + 16].copy_from_slice(&s.to_le_bytes());
        params[at + 16..at + 24].copy_from_slice(&a.to_le_bytes());
    }
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let params_buffer = d
        .create_buffer(&BufferDesc::new(
            params.len() as u64,
            storage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Device,
        ))
        .unwrap();
    let bytes = (N * 8) as u64;
    let input = d
        .create_buffer(&BufferDesc::new(
            bytes,
            storage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Device,
        ))
        .unwrap();
    let output = d
        .create_buffer_zeroed(
            q,
            &BufferDesc::new(
                bytes,
                storage | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryUse::Device,
            ),
        )
        .unwrap();
    let back = readback(d, bytes);
    let set = d
        .create_descriptor_set(
            set_layout,
            &[
                Write::new(
                    0,
                    Descriptor::Buffer {
                        buffer: params_buffer,
                        offset: 0,
                        range: 24,
                    },
                ),
                Write::new(
                    1,
                    Descriptor::Buffer {
                        buffer: input,
                        offset: 0,
                        range: vk::WHOLE_SIZE,
                    },
                ),
                Write::new(
                    2,
                    Descriptor::Buffer {
                        buffer: output,
                        offset: 0,
                        range: vk::WHOLE_SIZE,
                    },
                ),
            ],
        )
        .unwrap();
    let sub = d
        .submit(q, |rec| {
            rec.write_buffer(params_buffer, 0, &params)?;
            rec.write_buffer(input, 0, &x)?;
            barrier(rec, TRANSFER_WRITE, COMPUTE_READ);
            rec.try_bind_compute_pipeline(pipeline)?;
            for (i, &(_, count, ..)) in windows.iter().enumerate() {
                let offset = u32::try_from(i as u64 * stride).unwrap();
                rec.try_bind_descriptor_sets(
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[set],
                    &[offset],
                )?;
                rec.dispatch(count.div_ceil(64), 1, 1);
            }
            barrier(rec, COMPUTE_WRITE, TRANSFER_READ);
            rec.copy_buffer(output, back, &[region(0, 0, bytes)]);
            to_host(rec);
            Ok(())
        })
        .unwrap();
    sub.wait(TIMEOUT).unwrap();
    let mut y = vec![0f64; N];
    d.read(&sub, back, 0, &mut y).unwrap();
    for &(first, count, s, a) in &windows {
        for k in first as usize..(first + count) as usize {
            let want = x[k] * s + a;
            assert_eq!(y[k].to_bits(), want.to_bits(), "element {k}");
        }
    }
    // A dynamic offset past the buffer is refused, not recorded.
    let refused = d.submit(q, |rec| {
        rec.try_bind_compute_pipeline(pipeline)?;
        rec.try_bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            &[set],
            &[u32::try_from(stride * 4).unwrap()],
        )
    });
    assert!(matches!(refused, Err(Error::Invalid(_))));
    assert_eq!(ERRORS.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// The memory cap refuses (or spills) and the device stays usable.
#[test]
fn memory_cap_refuses_and_the_device_goes_on() {
    let Some(gpu) = common::gpu(common::MODERN) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    // Past 1 % of the largest device-local heap, whatever its size
    // (lavapipe's is the host's memory).
    let largest = d
        .memory()
        .heaps
        .iter()
        .filter(|h| h.device_local)
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let size = (largest / 64).max(256 << 20);
    if d.max_allocation_size().is_some_and(|max| size > max)
        || d.max_buffer_size().is_some_and(|max| size > max)
    {
        eprintln!("{size} bytes past the device's largest allocation: skipped");
        return;
    }
    let vram = BufferDesc::new(size, BOTH_WAYS, MemoryUse::Device);
    d.set_memory_policy(MemoryPolicy::compute(1));
    match d.create_buffer(&vram) {
        Err(Error::OverBudget { heap }) => eprintln!("refused on heap {heap}"),
        Ok(b) => {
            // A GPU whose memory is all host memory (no device-local heap
            // to cap) takes it.
            assert!(
                d.memory().heaps.iter().all(|h| !h.device_local),
                "1 % of the VRAM held {size} bytes"
            );
            d.retire(b);
        }
        Err(e) => panic!("{e}"),
    }
    // Spilling instead: host memory takes it, where there is a heap that
    // isn't device-local (lavapipe's one heap is both: nowhere to spill).
    d.set_memory_policy(MemoryPolicy {
        over_budget: OverBudget::SpillToHost,
        ..MemoryPolicy::compute(1)
    });
    let spilled = d.create_buffer(&vram);
    if d.memory().heaps.iter().any(|h| !h.device_local) {
        d.retire(spilled.unwrap());
    } else {
        assert!(
            matches!(spilled, Err(Error::OverBudget { .. })),
            "{spilled:?}"
        );
    }
    // Back to the default: VRAM again, and the device works.
    d.set_memory_policy(MemoryPolicy::default());
    let fine = d.create_buffer(&vram).unwrap();
    d.run_now(q, |rec| rec.fill_buffer(fine, 0, vk::WHOLE_SIZE, 1))
        .unwrap();
    d.retire(fine);
    d.collect();
    assert!(
        d.memory_used().iter().sum::<u64>() < size,
        "the big blocks went"
    );
}

/// A lost device fails every call with `DeviceLost` and panics nowhere;
/// once every clone is dropped a new device works.
#[test]
fn a_lost_device_fails_calls_and_a_new_one_works() {
    let Some(gpu) = common::gpu(common::MODERN) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    let buffer = d
        .create_buffer(&BufferDesc::new(4096, BOTH_WAYS, MemoryUse::Readback))
        .unwrap();
    let mut frames = Frames::new(d, q, 2).unwrap();
    let done = d
        .submit(q, |rec| {
            rec.fill_buffer(buffer, 0, vk::WHOLE_SIZE, 9);
            to_host(rec);
            Ok(())
        })
        .unwrap();
    done.wait(TIMEOUT).unwrap();
    assert!(!d.is_lost());
    let image = d
        .create_image(&ImageDesc::d2(
            vk::Format::R8G8B8A8_UNORM,
            4,
            4,
            vk::ImageUsageFlags::SAMPLED,
        ))
        .unwrap();
    let set_layout = d
        .create_descriptor_set_layout(&[Binding {
            binding: 0,
            ty: vk::DescriptorType::STORAGE_BUFFER,
            count: 1,
            stages: vk::ShaderStageFlags::COMPUTE,
        }])
        .unwrap();

    d.mark_lost();
    assert!(d.is_lost());
    let lost = Err(Error::DeviceLost);
    // Every maker fails, not only those that reach the GPU.
    assert_eq!(d.create_image_view(&ViewDesc::d2(image)).map(|_| ()), lost);
    assert_eq!(
        d.create_sampler(&vk::SamplerCreateInfo::default())
            .map(|_| ()),
        lost
    );
    assert_eq!(d.create_semaphore().map(|_| ()), lost);
    assert_eq!(
        d.create_query_pool(vk::QueryType::TIMESTAMP, 2).map(|_| ()),
        lost
    );
    assert_eq!(d.create_descriptor_set_layout(&[]).map(|_| ()), lost);
    assert_eq!(
        d.create_pipeline_layout(&[set_layout], &[]).map(|_| ()),
        lost
    );
    assert_eq!(d.create_descriptor_set(set_layout, &[]).map(|_| ()), lost);
    assert_eq!(d.create_pipeline_cache(&[]).map(|_| ()), lost);
    let mut back = [0u32; 4];
    assert_eq!(d.read(&done, buffer, 0, &mut back), lost);
    assert_eq!(d.submit(q, |_| Ok(())).map(|_| ()), lost);
    assert_eq!(d.run_now(q, |_| ()), lost);
    assert_eq!(
        d.create_buffer(&BufferDesc::new(64, BOTH_WAYS, MemoryUse::Device))
            .map(|_| ()),
        lost
    );
    assert_eq!(
        d.create_image(&ImageDesc::d2(
            vk::Format::R8G8B8A8_UNORM,
            4,
            4,
            vk::ImageUsageFlags::TRANSFER_DST
        ))
        .map(|_| ()),
        lost
    );
    assert_eq!(d.wait_idle(), lost);
    assert_eq!(frames.begin().map(|_| ()), lost);
    assert_eq!(done.wait(TIMEOUT), lost);
    assert_eq!(d.write(buffer, 0, &[1u32]), lost);
    assert!(
        d.strong_count() > 1,
        "the frames, queue and submission hold it"
    );
    drop(done);
    drop(frames);

    // The way back: everything of the old device dropped (the test's
    // `Gpu` holds the last clone and its queue), a new one made.
    drop(gpu);
    let Some(again) = common::gpu(common::MODERN) else {
        panic!("the GPU went away");
    };
    let d = again.device();
    assert!(!d.is_lost());
    assert_eq!(d.strong_count(), 2, "the test's device and queue");
    let b = d
        .create_buffer(&BufferDesc::new(4096, BOTH_WAYS, MemoryUse::Readback))
        .unwrap();
    let sub = d
        .submit(again.queue(), |rec| {
            rec.fill_buffer(b, 0, vk::WHOLE_SIZE, 5);
            to_host(rec);
            Ok(())
        })
        .unwrap();
    sub.wait(TIMEOUT).unwrap();
    let mut out = [0u32; 4];
    d.read(&sub, b, 0, &mut out).unwrap();
    assert_eq!(out, [5; 4]);
}

/// The `try_*` commands refuse what the panicking ones panic on; a closure
/// that fails calls its submission off, and the device goes on.
#[test]
fn try_commands_refuse_instead_of_panicking() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let a = d
            .create_buffer(&BufferDesc::new(256, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let b = d
            .create_buffer(&BufferDesc::new(256, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let only_src = d
            .create_buffer(&BufferDesc::new(
                256,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryUse::Device,
            ))
            .unwrap();
        let refused = |record: &dyn Fn(&mut Recording<'_>) -> majestix_vk::Result<()>| {
            d.submit(q, |rec| record(rec)).map(|_| ())
        };
        let invalid = |r: majestix_vk::Result<()>| matches!(r, Err(Error::Invalid(_)));
        assert!(invalid(refused(&|rec| rec.try_copy_buffer(
            a,
            b,
            &[region(200, 0, 100)]
        ))));
        assert!(invalid(refused(&|rec| rec.try_copy_buffer(
            a,
            b,
            &[region(0, 0, 0)]
        ))));
        assert!(invalid(refused(&|rec| rec.try_copy_buffer(
            a,
            only_src,
            &[region(0, 0, 4)]
        ))));
        assert!(invalid(refused(&|rec| rec.try_fill_buffer(a, 2, 4, 0))));
        assert!(invalid(refused(&|rec| rec.try_fill_buffer(a, 0, 512, 0))));
        assert!(invalid(refused(&|rec| rec.try_update_buffer(
            a,
            252,
            &[1u32, 2]
        ))));
        assert!(invalid(
            refused(&|rec| rec.write_buffer(a, 250, &[0u8; 10]))
        ));
        d.retire(b);
        assert_eq!(
            refused(&|rec| rec.try_copy_buffer(a, b, &[region(0, 0, 4)])),
            Err(Error::Stale("Buffer"))
        );
        assert_eq!(d.submissions_in_flight(), 0, "nothing was submitted");
        // The same kits record a valid job after.
        let back = readback(d, 256);
        let sub = d
            .submit(q, |rec| {
                rec.try_fill_buffer(a, 0, 256, 42)?;
                barrier(rec, TRANSFER_WRITE, TRANSFER_READ);
                rec.try_copy_buffer(a, back, &[region(0, 0, 256)])?;
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        let mut out = [0u32; 64];
        d.read(&sub, back, 0, &mut out).unwrap();
        assert_eq!(out, [42; 64]);
        for x in [a, only_src, back] {
            d.retire(x);
        }
    });
}

/// Part of an image written in a submission, the rest kept (the image
/// isn't taken from `UNDEFINED`).
#[test]
fn write_image_keeps_the_rest() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let (w, h) = (8u32, 8u32);
        let image = d
            .create_image(&ImageDesc::d2(
                vk::Format::R8G8B8A8_UNORM,
                w,
                h,
                // Sampled too: the view at the end needs a usage that views.
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            ))
            .unwrap();
        let whole = vec![0x11u8; (w * h * 4) as usize];
        let all = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
        };
        let kept = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        d.upload_image(q, image, &whole, &[all], kept).unwrap();
        let patch = vec![0xEEu8; 2 * 2 * 4];
        let part = vk::BufferImageCopy {
            image_offset: vk::Offset3D { x: 3, y: 4, z: 0 },
            image_extent: vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
            ..all
        };
        let back = readback(d, u64::from(w * h * 4));
        let sub = d
            .submit(q, |rec| {
                rec.write_image(image, &patch, &[part], kept, kept)?;
                rec.try_copy_image_to_buffer(image, kept, back, &[all])?;
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        let mut pixels = vec![0u32; (w * h) as usize];
        d.read(&sub, back, 0, &mut pixels).unwrap();
        for y in 0..h {
            for x in 0..w {
                let inside = (3..5).contains(&x) && (4..6).contains(&y);
                let want = if inside { 0xEEEE_EEEE } else { 0x1111_1111 };
                assert_eq!(pixels[(y * w + x) as usize], want, "pixel {x},{y}");
            }
        }
        // The same through the blocking call.
        d.update_image(
            q,
            image,
            &[0x22u8; 4],
            &[vk::BufferImageCopy {
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                ..all
            }],
            kept,
            kept,
        )
        .unwrap();
        let sub = d
            .submit(q, |rec| {
                rec.copy_image_to_buffer(image, kept, back, &[all]);
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        d.read(&sub, back, 0, &mut pixels).unwrap();
        assert_eq!(pixels[0], 0x2222_2222);
        assert_eq!(pixels[1], 0x1111_1111);
        assert_eq!(pixels[(4 * w + 3) as usize], 0xEEEE_EEEE);
        // A view goes with its image.
        let view = d
            .create_image_view(&majestix_vk::ViewDesc::d2(image))
            .unwrap();
        d.retire(image);
        assert!(!d.is_live(&view), "the view went with its image");
        d.retire(back);
    });
}

/// The whole of a 2D colour image of `w` × `h`, from `offset`.
fn whole_image(offset: u64, w: u32, h: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: offset,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D::default(),
        image_extent: vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        },
    }
}

/// Many images and buffers in one batch: one submission, every byte where
/// it belongs, the images' bytes aligned after odd-sized buffer bytes.
#[test]
fn uploads_go_in_one_submission() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let (w, h) = (4u32, 4u32);
        let texels = (w * h) as usize;
        let count = 40usize;
        let image_desc = ImageDesc::d2(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        );
        let images: Vec<_> = (0..count)
            .map(|_| d.create_image(&image_desc).unwrap())
            .collect();
        let buffers: Vec<_> = (0..count)
            .map(|_| {
                d.create_buffer(&BufferDesc::new(64, BOTH_WAYS, MemoryUse::Device))
                    .unwrap()
            })
            .collect();
        // Image `i` is filled with `i + 1`, buffer `i` with `200 - i`, and
        // buffer bytes come in odd lengths (`i % 7 + 1`).
        let pixels: Vec<Vec<u8>> = (0..count)
            .map(|i| vec![u8::try_from(i + 1).unwrap(); texels * 4])
            .collect();
        let bytes: Vec<Vec<u8>> = (0..count)
            .map(|i| vec![u8::try_from(200 - i).unwrap(); i % 7 + 1])
            .collect();
        let all = [whole_image(0, w, h)];
        let kept = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let in_flight = d.submissions_in_flight();
        let mut uploads = d.uploads();
        assert!(uploads.is_empty());
        for i in 0..count {
            uploads.buffer(buffers[i], 0, &bytes[i]).unwrap();
            uploads.image(images[i], &pixels[i], &all, kept).unwrap();
        }
        assert!(uploads.len() >= (count * texels * 4) as u64);
        let sub = uploads.submit(q).unwrap();
        assert_eq!(d.submissions_in_flight(), in_flight + 1, "one submission");

        let image_bytes = (texels * 4) as u64;
        let back = readback(d, count as u64 * (image_bytes + 64));
        let read = d
            // On the same queue: the uploads' last barrier orders them.
            .submit(q, |rec| {
                for (i, &image) in images.iter().enumerate() {
                    rec.copy_image_to_buffer(
                        image,
                        kept,
                        back,
                        &[whole_image(i as u64 * image_bytes, w, h)],
                    );
                }
                for (i, &buffer) in buffers.iter().enumerate() {
                    let at = count as u64 * image_bytes + i as u64 * 64;
                    rec.copy_buffer(buffer, back, &[region(0, at, 64)]);
                }
                to_host(rec);
                Ok(())
            })
            .unwrap();
        read.wait(TIMEOUT).unwrap();
        let mut got = vec![0u8; usize::try_from(count as u64 * (image_bytes + 64)).unwrap()];
        d.read(&read, back, 0, &mut got).unwrap();
        let (got_images, got_buffers) = got.split_at(count * texels * 4);
        for (i, image) in got_images.chunks(texels * 4).enumerate() {
            assert_eq!(image, &pixels[i][..], "image {i}");
        }
        for (i, buffer) in got_buffers.chunks(64).enumerate() {
            assert_eq!(&buffer[..bytes[i].len()], &bytes[i][..], "buffer {i}");
        }
        drop((sub, read));
        for (image, buffer) in images.into_iter().zip(buffers) {
            d.retire(image);
            d.retire(buffer);
        }
        d.retire(back);
        d.wait_idle().unwrap();
    });
}

/// Uploads inside recordings take their bytes from the device's staging
/// ring: no buffer of their own each, the ring's chunks reused once their
/// submissions finished; a large one gets its own, freed after.
#[test]
fn write_image_reuses_the_staging_ring() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let (w, h) = (128u32, 128u32);
        let image = d
            .create_image(&ImageDesc::d2(
                vk::Format::R8G8B8A8_UNORM,
                w,
                h,
                vk::ImageUsageFlags::TRANSFER_DST,
            ))
            .unwrap();
        let target = d
            .create_buffer(&BufferDesc::new(32 << 20, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let kept = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let pixels = vec![0x5Au8; (w * h * 4) as usize];
        d.upload_image(q, image, &pixels, &[whole_image(0, w, h)], kept)
            .unwrap();
        d.wait_idle().unwrap();
        d.trim_memory();
        let blocks = d.allocations().live();
        let chunks = d.staging_chunks();
        for _ in 0..200 {
            d.run_now(q, |rec| {
                rec.write_image(image, &pixels, &[whole_image(0, w, h)], kept, kept)?;
                rec.write_buffer(target, 0, &pixels)
            })
            .unwrap()
            .unwrap();
        }
        // 25 MiB in all, through a ring of two chunks: the one a submission
        // fills and the one it spills into, as the first is still its own.
        assert!(
            (1..=chunks + 2).contains(&d.staging_chunks()),
            "{} chunks for 200 small uploads",
            d.staging_chunks()
        );
        assert!(
            d.allocations().live() <= blocks + 1,
            "an allocation per upload"
        );
        // Past the ring's largest: a buffer of its own, gone after.
        let large = vec![7u8; 20 << 20];
        let with_large = d.staging_chunks();
        d.run_now(q, |rec| rec.write_buffer(target, 0, &large))
            .unwrap()
            .unwrap();
        assert_eq!(
            d.staging_chunks(),
            with_large,
            "a large upload went in the ring"
        );
        d.wait_idle().unwrap();
        d.trim_memory();
        assert!(d.allocations().live() <= blocks, "the large staging stayed");
        assert_eq!(d.staging_chunks(), 0, "a trim keeps no finished chunk");
        d.retire(image);
        d.retire(target);
        d.wait_idle().unwrap();
    });
}

/// A region past its bytes, or a buffer range past the buffer, is
/// refused before anything is staged.
#[test]
fn uploads_past_their_bytes_are_invalid() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let invalid = |r: majestix_vk::Result<()>| matches!(r, Err(Error::Invalid(_)));
        let image = d
            .create_image(&ImageDesc::d2(
                vk::Format::R8G8B8A8_UNORM,
                4,
                4,
                vk::ImageUsageFlags::TRANSFER_DST,
            ))
            .unwrap();
        let buffer = d
            .create_buffer(&BufferDesc::new(1024, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let short = [0u8; 63];
        let all = [whole_image(0, 4, 4)];
        let shifted = [whole_image(4, 4, 4)];
        let kept = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let mut uploads = d.uploads();
        assert!(invalid(
            uploads.image(image, &short, &all, kept).map(|_| ())
        ));
        assert!(invalid(
            uploads.image(image, &[0u8; 64], &shifted, kept).map(|_| ())
        ));
        assert!(invalid(uploads.buffer(buffer, 1020, &[0u8; 8]).map(|_| ())));
        assert!(uploads.is_empty(), "a refused upload was kept");
        drop(uploads);
        assert!(invalid(d.upload_image(q, image, &short, &all, kept)));
        let recorded = d
            .run_now(q, |rec| rec.write_image(image, &short, &all, kept, kept))
            .unwrap();
        assert!(invalid(recorded));
        d.retire(image);
        d.retire(buffer);
        d.wait_idle().unwrap();
    });
}

/// Offsets past 4 GiB of a buffer larger than 2 GiB, where the GPU has
/// room (8 GiB of VRAM or more).
#[test]
fn a_buffer_past_two_gib() {
    let Some(gpu) = common::gpu(common::MODERN) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let d = gpu.device();
    let q = gpu.queue();
    let vram: u64 = d
        .memory()
        .heaps
        .iter()
        .filter(|h| h.device_local)
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    if vram < 8 << 30 {
        eprintln!("{} MiB of VRAM: skipped", vram >> 20);
        return;
    }
    let size: u64 = 5 << 30;
    let big = match d.create_buffer(&BufferDesc::new(size, BOTH_WAYS, MemoryUse::Device)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no 5 GiB buffer ({e}): skipped");
            return;
        }
    };
    let back = readback(d, 4096);
    let far = (4 << 30) + (512 << 20);
    let sub = d
        .submit(q, |rec| {
            rec.try_fill_buffer(big, far, 4096, 0xABCD_EF01)?;
            barrier(rec, TRANSFER_WRITE, TRANSFER_READ);
            rec.try_copy_buffer(big, back, &[region(far, 0, 4096)])?;
            to_host(rec);
            Ok(())
        })
        .unwrap();
    sub.wait(TIMEOUT).unwrap();
    let mut out = [0u32; 1024];
    d.read(&sub, back, 0, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 0xABCD_EF01));
    d.retire(big);
    d.retire(back);
}

/// Devices made through `Instance`: two on the first GPU (a renderer's and
/// a low-priority one that computes under a cap, the case of a window
/// beside a compute job) and one on every other GPU, working at once from
/// their own threads. A handle of one device is stale on the others.
#[test]
fn several_devices_in_one_process() {
    let _turn = many_devices();
    let instance = match Instance::new(InstanceDesc {
        validation: true,
        ..InstanceDesc::default()
    }) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("no Vulkan ({e}): skipped");
            return;
        }
    };
    let wanted = [Cap::GlobalPriority, Cap::GlobalPriorityQuery];
    let gpus: Vec<_> = instance
        .gpus(&wanted, &[], None)
        .unwrap()
        .into_iter()
        .filter(majestix_vk::Gpu::usable)
        .collect();
    let Some(first) = gpus.first() else {
        eprintln!("no usable GPU: skipped");
        return;
    };
    let one = [1.0f32];
    let device = |gpu: &majestix_vk::Gpu, global, memory| -> (Device, Queue) {
        let family = gpu.compute_family.or(gpu.family).unwrap();
        let queues = [QueueDesc {
            family,
            priorities: &one,
        }];
        let d = instance
            .create_device_with(
                gpu,
                &DeviceDesc {
                    queues: &queues,
                    global_priority: global,
                    memory,
                },
            )
            .unwrap();
        let q = d.queue(family, 0).unwrap();
        (d, q)
    };
    let mut devices = vec![
        device(first, None, MemoryPolicy::default()),
        device(first, Some(GlobalPriority::Low), MemoryPolicy::compute(70)),
    ];
    eprintln!(
        "compute device on {:?}: global priority {:?}",
        first.info().map(|i| i.name.clone()),
        devices[1].0.global_priority()
    );
    assert_eq!(devices[1].0.memory_policy(), MemoryPolicy::compute(70));
    for gpu in &gpus[1..] {
        devices.push(device(gpu, None, MemoryPolicy::default()));
    }
    let foreign = devices[0]
        .0
        .create_buffer(&BufferDesc::new(64, BOTH_WAYS, MemoryUse::Device))
        .unwrap();
    std::thread::scope(|scope| {
        for (i, (d, q)) in devices.iter().enumerate() {
            scope.spawn(move || {
                let work = d
                    .create_buffer(&BufferDesc::new(1 << 20, BOTH_WAYS, MemoryUse::Device))
                    .unwrap();
                let back = readback(d, 1 << 20);
                let value = u32::try_from(i).unwrap() * 0x0101_0101 + 1;
                let subs: Vec<_> = (0..4)
                    .map(|_| {
                        d.submit(q, |rec| {
                            rec.fill_buffer(work, 0, vk::WHOLE_SIZE, value);
                            barrier(rec, TRANSFER_WRITE, TRANSFER_READ);
                            rec.copy_buffer(work, back, &[region(0, 0, 1 << 20)]);
                            to_host(rec);
                            Ok(())
                        })
                        .unwrap()
                    })
                    .collect();
                for sub in &subs {
                    sub.wait(TIMEOUT).unwrap();
                }
                let mut out = vec![0u32; 1 << 18];
                d.read(&subs[3], back, 0, &mut out).unwrap();
                assert!(out.iter().all(|&v| v == value), "device {i}");
                if i > 0 {
                    assert!(!d.is_live(&foreign));
                    let stale = d.submit(q, |rec| rec.try_fill_buffer(foreign, 0, 64, 0));
                    assert_eq!(stale.map(|_| ()), Err(Error::Stale("Buffer")));
                }
            });
        }
    });
}

/// Host access with every flush and invalidate made, as on memory that
/// isn't coherent: a frame's upload ring copied into its readback ring
/// (ranges that don't start on an atom), and `Device::read`/`write` at an
/// odd offset.
#[test]
fn host_access_flushes_where_memory_is_not_coherent() {
    const LEN: u32 = 37;
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        d.assume_non_coherent(true);
        let mut frames = Frames::new(d, q, 2).unwrap();
        frames.set_timeout(Some(TIMEOUT));
        let mut up = Mapped::<u32>::new(
            d,
            &frames,
            LEN as usize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUse::Upload,
        )
        .unwrap();
        let back = Mapped::<u32>::new(
            d,
            &frames,
            LEN as usize,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        for n in 0..6u32 {
            let frame = frames.begin().unwrap();
            if n >= 2 {
                // What the slot's last frame, two before, copied.
                let want: Vec<u32> = (0..LEN).map(|i| i * 3 + n - 2).collect();
                assert_eq!(back.get(&frame), want, "frame {n}");
            }
            let mut write = up.get_mut(&frame);
            assert!(format!("{write:?}").contains("flushes: true"));
            for (i, v) in (0..).zip(write.iter_mut()) {
                *v = i * 3 + n;
            }
            drop(write);
            let slot = frame.slot();
            let mut rec = frame.record().unwrap();
            rec.copy_buffer(
                up.buffer(),
                back.buffer(),
                &[region(
                    up.offset(slot),
                    back.offset(slot),
                    u64::from(LEN) * 4,
                )],
            );
            to_host(&mut rec);
            let rec = rec.finish().unwrap();
            frame.submit(q, [rec], &[], &[]).unwrap();
        }
        drop(frames);

        let host = d
            .create_buffer(&BufferDesc::new(1000, BOTH_WAYS, MemoryUse::Upload))
            .unwrap();
        let other = readback(d, 1000);
        d.write(host, 4, &[1u32, 2, 3]).unwrap();
        d.write(host, 996, &[9u32]).unwrap();
        let sub = d
            .submit(q, |rec| {
                rec.copy_buffer(host, other, &[region(0, 0, 1000)]);
                to_host(rec);
                Ok(())
            })
            .unwrap();
        sub.wait(TIMEOUT).unwrap();
        let mut out = [0u32; 3];
        d.read(&sub, other, 4, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3]);
        d.read(&sub, other, 996, &mut out[..1]).unwrap();
        assert_eq!(out[0], 9);
        d.retire(host);
        d.retire(other);
    });
}

const STAGE_TRANSFER: vk::PipelineStageFlags = vk::PipelineStageFlags::TRANSFER;

/// A spin, then a fill of `a` with `value` behind it: what reads `a` too
/// early (before the job finished) sees the zeroes it was made with.
fn slow_fill(d: &Device, q: &Queue, spin: &Spin, a: Buffer, value: u32) -> majestix_vk::Submission {
    d.submit(q, |rec| {
        spin.record(rec, 3_000_000);
        barrier(
            rec,
            COMPUTE_WRITE,
            Scope::new(
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
        );
        rec.fill_buffer(a, 0, vk::WHOLE_SIZE, value);
        Ok(())
    })
    .unwrap()
}

/// Three submissions chained with `submit_after`, each reading what the one
/// before wrote while the first still spins, and a frame after a
/// submission: in order on the GPU (timeline semaphores on the modern
/// route, a barrier on the legacy one) without the CPU waiting between.
#[test]
fn submissions_wait_for_submissions() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let modern = d.has_timeline_semaphores();
        let (spin, spin_out) = Spin::new(d);
        let zeroed = |size| {
            d.create_buffer_zeroed(q, &BufferDesc::new(size, BOTH_WAYS, MemoryUse::Device))
                .unwrap()
        };
        let (a, b) = (zeroed(4096), zeroed(4096));
        let back = readback(d, 4096);
        let first = slow_fill(d, q, &spin, a, 7);
        assert_eq!(first.timeline().is_some(), modern);
        let second = d
            .submit_after(
                q,
                &SubmitSync {
                    after: &[(&first, STAGE_TRANSFER)],
                    ..SubmitSync::default()
                },
                |rec| {
                    rec.copy_buffer(a, b, &[region(0, 0, 4096)]);
                    Ok(())
                },
            )
            .unwrap();
        let third = d
            .submit_after(
                q,
                &SubmitSync {
                    after: &[(&second, STAGE_TRANSFER)],
                    ..SubmitSync::default()
                },
                |rec| {
                    rec.copy_buffer(b, back, &[region(0, 0, 4096)]);
                    to_host(rec);
                    Ok(())
                },
            )
            .unwrap();
        if modern {
            let ((_, one), (_, two)) = (first.timeline().unwrap(), second.timeline().unwrap());
            assert!(one > 0 && two > 0);
        }
        third.wait(TIMEOUT).unwrap();
        let mut out = vec![0u32; 1024];
        d.read(&third, back, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 7), "read before the fill");
        drop((first, second, third));

        // A frame after a submission, read back two frames on.
        let mut frames = Frames::new(d, q, 2).unwrap();
        frames.set_timeout(Some(TIMEOUT));
        let ring = Mapped::<u32>::new(
            d,
            &frames,
            1024,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let job = slow_fill(d, q, &spin, a, 9);
        for n in 0..3 {
            let frame = frames.begin().unwrap();
            let slot = frame.slot();
            if n == 2 {
                assert!(
                    ring.get(&frame).iter().all(|&v| v == 9),
                    "drew before the job"
                );
                break;
            }
            let mut rec = frame.record().unwrap();
            if n == 0 {
                frame.after(&job, STAGE_TRANSFER).unwrap();
                rec.copy_buffer(a, ring.buffer(), &[region(0, ring.offset(slot), 4096)]);
                to_host(&mut rec);
            }
            let rec = rec.finish().unwrap();
            frame.submit(q, [rec], &[], &[]).unwrap();
        }
        drop(frames);
        for buffer in [spin_out, a, b, back] {
            d.retire(buffer);
        }
    });
}

/// Across two queues of one family: a job on one, the copy of its result
/// on the other after it, with timeline semaphores and without (the CPU
/// waits then); and a binary semaphore signalled by one submission and
/// waited for by another.
#[test]
fn submissions_wait_across_queues() {
    let _turn = many_devices();
    let instance = match Instance::new(InstanceDesc {
        validation: true,
        ..InstanceDesc::default()
    }) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("no Vulkan ({e}): skipped");
            return;
        }
    };
    for wanted in [&[Cap::TimelineSemaphore][..], &[]] {
        let gpus = instance.gpus(wanted, &[], None).unwrap();
        let Some((gpu, family)) = gpus.iter().find_map(|g| {
            let family = g.family?;
            (g.usable() && g.queue_count(family) >= 2).then_some((g, family))
        }) else {
            eprintln!("no GPU with two queues of a family: skipped");
            return;
        };
        let two = [1.0f32, 1.0];
        let queues = [QueueDesc {
            family,
            priorities: &two,
        }];
        let d = instance
            .create_device_with(gpu, &DeviceDesc::new(&queues))
            .unwrap();
        assert_eq!(d.has_timeline_semaphores(), !wanted.is_empty());
        let (q0, q1) = (d.queue(family, 0).unwrap(), d.queue(family, 1).unwrap());
        let (spin, spin_out) = Spin::new(&d);
        let a = d
            .create_buffer_zeroed(&q0, &BufferDesc::new(4096, BOTH_WAYS, MemoryUse::Device))
            .unwrap();
        let back = readback(&d, 4096);
        let copy_back = |rec: &mut Recording<'_>| {
            rec.copy_buffer(a, back, &[region(0, 0, 4096)]);
            to_host(rec);
            Ok(())
        };
        let mut out = vec![0u32; 1024];

        let first = slow_fill(&d, &q0, &spin, a, 3);
        let second = d
            .submit_after(
                &q1,
                &SubmitSync {
                    after: &[(&first, STAGE_TRANSFER)],
                    ..SubmitSync::default()
                },
                copy_back,
            )
            .unwrap();
        second.wait(TIMEOUT).unwrap();
        d.read(&second, back, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 3), "copied before the fill");
        drop((first, second));

        let signal = d.create_semaphore().unwrap();
        let first = d
            .submit_after(
                &q0,
                &SubmitSync {
                    signals: &[signal],
                    ..SubmitSync::default()
                },
                |rec| {
                    spin.record(rec, 3_000_000);
                    barrier(rec, COMPUTE_WRITE, TRANSFER_WRITE);
                    rec.fill_buffer(a, 0, vk::WHOLE_SIZE, 4);
                    Ok(())
                },
            )
            .unwrap();
        let second = d
            .submit_after(
                &q1,
                &SubmitSync {
                    waits: &[(signal, STAGE_TRANSFER)],
                    ..SubmitSync::default()
                },
                copy_back,
            )
            .unwrap();
        second.wait(TIMEOUT).unwrap();
        first.wait(TIMEOUT).unwrap();
        d.read(&second, back, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 4), "copied before the signal");
        drop((first, second));
        d.retire(signal);
        for buffer in [spin_out, a, back] {
            d.retire(buffer);
        }
        d.wait_idle().unwrap();
    }
}

/// GPU time of a dispatch: timestamps around it (`write_timestamp2`,
/// lowered on the legacy route), the pool reset from the host where the
/// device can (else in the command buffer), the ticks turned into time.
/// A longer spin takes longer.
#[test]
fn timestamps_measure_gpu_time() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        if q.timestamp_bits() == 0 {
            eprintln!("no timestamps on this queue: skipped");
            return;
        }
        assert_eq!(d.has_host_query_reset(), d.has_timeline_semaphores());
        let (spin, spin_out) = Spin::new(d);
        let pool = d.create_query_pool(vk::QueryType::TIMESTAMP, 2).unwrap();
        let time = |iterations| {
            let host = d.reset_queries(pool, 0, 2).is_ok();
            let job = d
                .submit(q, |rec| {
                    if !host {
                        rec.reset_query_pool(pool, 0, 2);
                    }
                    rec.write_timestamp2(vk::PipelineStageFlags2::TOP_OF_PIPE, pool, 0);
                    spin.record(rec, iterations);
                    rec.write_timestamp2(vk::PipelineStageFlags2::COMPUTE_SHADER, pool, 1);
                    Ok(())
                })
                .unwrap();
            job.wait(TIMEOUT).unwrap();
            let ticks = d.query_results(pool, 0, 2).unwrap().expect("finished");
            q.elapsed(ticks[0], ticks[1]).unwrap()
        };
        let short = time(1_000);
        let long = time(2_000_000);
        eprintln!("spin of 1k: {short:?}, of 2M: {long:?}");
        assert!(long > short, "{long:?} not above {short:?}");
        assert!(long < TIMEOUT);
        assert!(matches!(
            d.reset_queries(pool, 1, 2),
            Err(Error::Invalid(_))
        ));
        d.retire(pool);
        d.retire(spin_out);
    });
}

/// A wait shorter than the job fails with `Timeout` and the job goes on to
/// finish; the device's wait timeout bounds `run_now` the same way.
#[test]
fn waits_time_out_and_the_job_still_finishes() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let (spin, spin_out) = Spin::new(d);
        // A fixed count may finish before the host looks (a fast GPU), and
        // timing one is fooled by other tests on the GPU: the spin grows
        // until a wait of zero sees it running. Waits that said done for
        // unfinished work would reach the cap.
        let mut long = 1_000_000u32;
        loop {
            let job = d
                .submit(q, |rec| {
                    spin.record(rec, long);
                    Ok(())
                })
                .unwrap();
            let first = job.wait(Duration::ZERO);
            job.wait(TIMEOUT).unwrap();
            assert!(job.is_done().unwrap());
            if first == Err(Error::Timeout) {
                break;
            }
            assert_eq!(first, Ok(()));
            assert!(long < u32::MAX / 8, "never caught the spin running");
            long *= 8;
        }

        assert_eq!(d.wait_timeout(), None, "for ever by default");
        d.set_wait_timeout(Some(Duration::ZERO));
        assert_eq!(d.wait_timeout(), Some(Duration::ZERO));
        loop {
            match d.run_now(q, |rec| spin.record(rec, long)) {
                Err(Error::Timeout) => break,
                Ok(()) => {
                    assert!(long < u32::MAX / 8, "never caught the spin running");
                    long *= 8;
                }
                Err(e) => panic!("{e}"),
            }
        }
        d.set_wait_timeout(Some(TIMEOUT));
        d.run_now(q, |rec| spin.record(rec, 1000)).unwrap();
        d.set_wait_timeout(None);
        d.wait_idle().unwrap();
        assert!(!d.is_lost());
        d.retire(spin_out);
    });
}

/// Where a call already returns a `Result`, a retired handle is
/// `Error::Stale` and a size out of range `Error::Invalid`, not a panic;
/// the device goes on after.
#[test]
fn stale_handles_and_bad_sizes_are_errors() {
    both(|gpu| {
        let d = gpu.device();
        let q = gpu.queue();
        let invalid = |r: majestix_vk::Result<()>| matches!(r, Err(Error::Invalid(_)));
        assert!(invalid(
            d.create_buffer(&BufferDesc::new(0, BOTH_WAYS, MemoryUse::Device))
                .map(|_| ())
        ));
        if let Some(max) = d.max_buffer_size() {
            assert!(invalid(
                d.create_buffer(&BufferDesc::new(max + 1, BOTH_WAYS, MemoryUse::Device))
                    .map(|_| ())
            ));
        }
        if let Some(max) = d.max_allocation_size() {
            eprintln!(
                "maxMemoryAllocationSize {max}, maxBufferSize {:?}",
                d.max_buffer_size()
            );
        }

        // A set naming a retired buffer.
        let set_layout = d
            .create_descriptor_set_layout(&[Binding {
                binding: 0,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            }])
            .unwrap();
        let gone = d
            .create_buffer(&BufferDesc::new(
                64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryUse::Device,
            ))
            .unwrap();
        d.retire(gone);
        let write = Write::new(
            0,
            Descriptor::Buffer {
                buffer: gone,
                offset: 0,
                range: 64,
            },
        );
        assert_eq!(
            d.create_descriptor_set(set_layout, &[write]).map(|_| ()),
            Err(Error::Stale("buffer"))
        );

        // A view of a retired image, a layout over a retired set layout.
        let image = d
            .create_image(&ImageDesc::d2(
                vk::Format::R8G8B8A8_UNORM,
                4,
                4,
                vk::ImageUsageFlags::SAMPLED,
            ))
            .unwrap();
        d.retire(image);
        assert!(matches!(
            d.create_image_view(&ViewDesc::d2(image)),
            Err(Error::Stale(_))
        ));
        let old_layout = d.create_descriptor_set_layout(&[]).unwrap();
        d.retire(old_layout);
        assert!(matches!(
            d.create_pipeline_layout(&[old_layout], &[]),
            Err(Error::Stale(_))
        ));

        // A frame signalling a retired semaphore is skipped; the next goes.
        let semaphore = d.create_semaphore().unwrap();
        d.retire(semaphore);
        let mut frames = Frames::new(d, q, 2).unwrap();
        frames.set_timeout(Some(TIMEOUT));
        let frame = frames.begin().unwrap();
        let rec = frame.record().unwrap().finish().unwrap();
        assert!(matches!(
            frame.submit(q, [rec], &[], &[semaphore]),
            Err(Error::Stale(_))
        ));
        for _ in 0..3 {
            let frame = frames.begin().unwrap();
            let rec = frame.record().unwrap().finish().unwrap();
            frame.submit(q, [rec], &[], &[]).unwrap();
        }
        drop(frames);
        d.wait_idle().unwrap();
        assert!(!d.is_lost());
    });
}

/// A compressed image takes uploads on whole blocks (or up to its edge)
/// only.
#[test]
fn uploads_off_the_blocks_are_invalid() {
    use majestix_core::desc::{BlockFormat, TextureUsage};
    both(|gpu| {
        let d = gpu.device();
        if !d.supports_block(BlockFormat::Bc1RgbaUnorm, TextureUsage::COPY_DST) {
            return;
        }
        let image = d
            .create_image(&ImageDesc::d2(
                vk::Format::BC1_RGBA_UNORM_BLOCK,
                10,
                6,
                vk::ImageUsageFlags::TRANSFER_DST,
            ))
            .unwrap();
        let region = |x: i32, y: i32, width: u32, height: u32| vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x, y, z: 0 },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            ..Default::default()
        };
        let data = [0u8; 64];
        let kept = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let invalid = |r: majestix_vk::Result<()>| matches!(r, Err(Error::Invalid(_)));
        let good = [region(4, 0, 4, 4), region(8, 4, 2, 2), region(0, 0, 10, 6)];
        for r in good {
            let regions = [r];
            let mut uploads = d.uploads();
            assert!(uploads.image(image, &data, &regions, kept).is_ok(), "{r:?}");
        }
        for r in [region(2, 0, 4, 4), region(0, 0, 3, 4), region(4, 2, 4, 4)] {
            let regions = [r];
            let mut uploads = d.uploads();
            assert!(
                invalid(uploads.image(image, &data, &regions, kept).map(|_| ())),
                "{r:?}"
            );
        }
        d.retire(image);
        d.wait_idle().unwrap();
    });
}
