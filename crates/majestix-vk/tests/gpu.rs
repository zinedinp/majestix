//! Against a real device, under the validation layer when it is installed.
//! Skips (passes, with a note) without a Vulkan driver.
//!
//! Each test runs on both routes: with dynamic rendering and
//! `synchronization2` asked for, and with nothing asked for, which leaves
//! render passes and `vkCmdPipelineBarrier`.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use common::both;
use majestix_vk::ash::vk;
use majestix_vk::sync::barrier::{BufferBarrier, ImageBarrier, Scope};
use majestix_vk::{
    Attachment, Barriers, BufferDesc, Frames, ImageDesc, Mapped, MemoryUse, Pass, Target, ViewDesc,
};

const TRANSFER_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::COPY,
    vk::AccessFlags2::TRANSFER_WRITE,
);
const TRANSFER_READ: Scope = Scope::new(
    vk::PipelineStageFlags2::COPY,
    vk::AccessFlags2::TRANSFER_READ,
);

fn values(frame: u64) -> Vec<u32> {
    (0..64)
        .map(|k| u32::try_from(frame).unwrap() * 1000 + k)
        .collect()
}

/// A staging ring to a buffer and back into a readback ring, frame after
/// frame, with a buffer created, used and retired in every frame while the
/// frame is in flight.
#[test]
fn ring_round_trip() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let usage = vk::BufferUsageFlags::TRANSFER_SRC;
        let mut upload = Mapped::<u32>::new(device, &frames, 64, usage, MemoryUse::Upload).unwrap();
        let readback = Mapped::<u32>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let both_ways = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let middle = device
            .create_buffer(&BufferDesc {
                size: 256,
                usage: both_ways,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        let slots: Vec<_> = frames.slots().collect();
        assert_eq!(slots.len(), 2);
        let mut checked = 0;
        for _ in 0..8 {
            let frame = frames.begin().unwrap();
            let number = frame.number();
            assert!(slots.contains(&frame.slot()), "a slot `slots` left out");
            assert_eq!(
                upload.offset(frame.slot()),
                upload.offset(slots[frame.slot().index() as usize])
            );
            if number > 2 {
                assert_eq!(readback.get(&frame), values(number - 2), "frame {number}");
                checked += 1;
            }
            upload.get_mut(&frame).copy_from_slice(&values(number));
            let temp = device
                .create_buffer(&BufferDesc {
                    size: 256,
                    usage: both_ways,
                    memory: MemoryUse::Device,
                    priority: majestix_vk::memory::Priority::Normal,
                })
                .unwrap();
            let mut rec = frame.record().unwrap();
            let slot = rec.slot().unwrap();
            let all = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 256,
            };
            rec.copy_buffer(
                upload.buffer(),
                temp,
                &[vk::BufferCopy {
                    src_offset: upload.offset(slot),
                    ..all
                }],
            );
            rec.barrier(&Barriers {
                buffers: &[BufferBarrier::whole(temp, TRANSFER_WRITE, TRANSFER_READ)],
                ..Barriers::default()
            });
            rec.copy_buffer(temp, middle, &[all]);
            rec.barrier(&Barriers {
                buffers: &[BufferBarrier::whole(middle, TRANSFER_WRITE, TRANSFER_READ)],
                ..Barriers::default()
            });
            rec.copy_buffer(
                middle,
                readback.buffer(),
                &[vk::BufferCopy {
                    dst_offset: readback.offset(slot),
                    ..all
                }],
            );
            rec.barrier(&Barriers {
                buffers: &[BufferBarrier::whole(middle, TRANSFER_READ, TRANSFER_WRITE)],
                memory: &[majestix_vk::MemoryBarrier {
                    src: TRANSFER_WRITE,
                    dst: Scope::new(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
                }],
                ..Barriers::default()
            });
            let recorded = rec.finish().unwrap();
            // In flight from here on: destroyed after the frame's fence.
            device.retire(temp);
            assert!(!device.is_live(&temp));
            frame.submit(queue, [recorded], &[], &[]).unwrap();
        }
        assert_eq!(checked, 6);
        device.wait_idle().unwrap();
    });
}

/// A pass that clears a colour image, then a copy of it into a readback
/// ring.
#[test]
fn pass_clears() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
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
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let readback = Mapped::<[u8; 4]>::new(
            device,
            &frames,
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        {
            let frame = frames.begin().unwrap();
            let mut rec = frame.record().unwrap();
            let slot = rec.slot().unwrap();
            let attachment = Scope::new(
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    image,
                    Scope::NONE,
                    attachment,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::ATTACHMENT_OPTIMAL,
                )],
                ..Barriers::default()
            });
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.5, 1.0, 1.0],
                },
            };
            drop(rec.begin_pass(&target, &[clear]));
            rec.barrier(&Barriers {
                images: &[ImageBarrier::whole(
                    image,
                    attachment,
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
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: image.extent(),
                }],
            );
            let recorded = rec.finish().unwrap();
            frame.submit(queue, [recorded], &[], &[]).unwrap();
        }
        drop(frames.begin().unwrap()); // the other slot, skipped
        let frame = frames.begin().unwrap(); // the first slot again
        for texel in readback.get(&frame) {
            assert_eq!(texel[0], 0);
            assert!((127..=128).contains(&texel[1]), "{texel:?}");
            assert_eq!(&texel[2..], [255, 255]);
        }
        drop(frame);
        drop(target);
        drop(pass);
        device.retire(view);
        device.retire(image);
        device.wait_idle().unwrap();
    });
}

/// Names and labels: nested, one left open in a pass and one at the end
/// (both closed by the layer), under validation; and a no-op without the
/// extension.
#[test]
fn names_and_labels() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        if gpu.debug_utils() {
            // SAFETY: the instance has VK_EXT_debug_utils.
            unsafe { device.enable_debug_utils() };
        }
        assert_eq!(device.debug_utils(), gpu.debug_utils());
        let format = vk::Format::R8G8B8A8_UNORM;
        let image = device
            .create_image(&ImageDesc::d2(
                format,
                16,
                16,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ))
            .unwrap();
        let view = device.create_image_view(&ViewDesc::d2(image)).unwrap();
        device.name(&image, "names_and_labels: image").unwrap();
        device.name(&view, "a view  cut at the NUL").unwrap();
        let pass = Pass::new(device, &[Attachment::cleared(format)], None).unwrap();
        let target = Target::new(&pass, &[view], None).unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let frame = frames.begin().unwrap();
        let mut rec = frame.record().unwrap();
        rec.begin_label("frame", [0.2, 0.4, 0.8, 1.0]);
        rec.insert_label("before the pass", [0.0; 4]);
        rec.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                image,
                Scope::NONE,
                Scope::new(
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ),
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::ATTACHMENT_OPTIMAL,
            )],
            ..Barriers::default()
        });
        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0; 4] },
        };
        {
            let mut pass = rec.begin_pass(&target, &[clear]);
            pass.begin_label("pass", [0.0; 4]);
            pass.begin_label("left open", [0.0; 4]);
            pass.end_label();
            // "pass" ends with the pass; "frame" opened before it can't.
            let outer = catch_unwind(AssertUnwindSafe(|| {
                pass.end_label();
                pass.end_label();
            }));
            assert!(outer.is_err(), "ended a label opened before the pass");
        }
        rec.begin_label("left open at the end", [0.0; 4]);
        let recorded = rec.finish().unwrap();
        frame.submit(queue, [recorded], &[], &[]).unwrap();
        let stale = catch_unwind(AssertUnwindSafe(|| {
            device.retire(image);
            device.name(&image, "stale")
        }));
        assert!(
            stale.is_err() || !device.debug_utils(),
            "named a retired image"
        );
        drop(frames);
        drop(target);
        drop(pass);
        device.retire(view);
        device.wait_idle().unwrap();
    });
}

/// A retired handle panics in a command instead of reaching the driver,
/// and the device records fine afterwards.
#[test]
fn stale_handle_panics() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let desc = BufferDesc {
            size: 64,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            memory: MemoryUse::Device,
            priority: majestix_vk::memory::Priority::Normal,
        };
        let stale = device.create_buffer(&desc).unwrap();
        device.retire(stale);
        let used = catch_unwind(AssertUnwindSafe(|| {
            device.run_now(queue, |rec| rec.fill_buffer(stale, 0, 64, 0))
        }));
        assert!(used.is_err(), "a stale buffer was recorded");
        assert!(!device.retire(stale), "retired twice");

        let live = device.create_buffer(&desc).unwrap();
        device
            .run_now(queue, |rec| rec.fill_buffer(live, 0, vk::WHOLE_SIZE, 7))
            .unwrap();
        let past = catch_unwind(AssertUnwindSafe(|| {
            device.run_now(queue, |rec| rec.fill_buffer(live, 32, 64, 0))
        }));
        assert!(past.is_err(), "a fill past the buffer was recorded");
        device.retire(live);
        device.wait_idle().unwrap();
    });
}

/// Retired handles are destroyed by `wait_idle` without frames, their
/// block with the last of them (or at the next trim, kept as a spare), and
/// the device's drop destroys what is left.
#[test]
fn wait_idle_destroys() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let before = device.allocations().live();
        let buffers: Vec<_> = (0..4)
            .map(|_| {
                device
                    .create_buffer(&BufferDesc {
                        size: 1024,
                        usage: vk::BufferUsageFlags::TRANSFER_DST,
                        memory: MemoryUse::Device,
                        priority: majestix_vk::memory::Priority::Normal,
                    })
                    .unwrap()
            })
            .collect();
        assert_eq!(device.allocations().live(), before + 1, "one shared block");
        device
            .run_now(queue, |rec| {
                for &b in &buffers {
                    rec.fill_buffer(b, 0, vk::WHOLE_SIZE, 1);
                }
            })
            .unwrap();
        for &b in &buffers[..3] {
            device.retire(b);
        }
        device.wait_idle().unwrap();
        assert_eq!(
            device.allocations().live(),
            before + 1,
            "the fourth keeps the block"
        );
        device.retire(buffers[3]);
        device.wait_idle().unwrap();
        // Empty, it may stay as its pool's spare until a trim.
        assert!(
            device.allocations().live() <= before + 1,
            "more than one spare"
        );
        device.trim_memory();
        assert_eq!(
            device.allocations().live(),
            before,
            "the block went with its last buffer"
        );
        let kept = device
            .create_buffer(&BufferDesc {
                size: 64,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                memory: MemoryUse::Device,
                priority: majestix_vk::memory::Priority::Normal,
            })
            .unwrap();
        // Left to the device's drop.
        let _ = kept;
    });
}

/// A cleared image blitted to half its size, copied texel for texel into
/// a third, read back; timestamps around it, read once the frame finished.
#[test]
#[expect(clippy::too_many_lines, reason = "one frame records the whole chain")]
fn blit_copy_and_timestamps() {
    both(|gpu| {
        let device = gpu.device();
        let queue = gpu.queue();
        let format = vk::Format::R8G8B8A8_UNORM;
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let big = device
            .create_image(&ImageDesc::d2(format, 16, 16, usage))
            .unwrap();
        let half = device
            .create_image(&ImageDesc::d2(format, 8, 8, usage))
            .unwrap();
        let copy = device
            .create_image(&ImageDesc::d2(format, 8, 8, usage))
            .unwrap();
        let times = device
            .create_query_pool(vk::QueryType::TIMESTAMP, 2)
            .unwrap();
        let mut frames = Frames::new(device, queue, 2).unwrap();
        let readback = Mapped::<[u8; 4]>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUse::Readback,
        )
        .unwrap();
        let to = |image, src, dst, old, new| ImageBarrier::whole(image, src, dst, old, new);
        let (src, dst) = (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let undefined = vk::ImageLayout::UNDEFINED;
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let corner = |x, y| vk::Offset3D { x, y, z: 1 };
        {
            let frame = frames.begin().unwrap();
            let mut rec = frame.record().unwrap();
            let slot = rec.slot().unwrap();
            rec.reset_query_pool(times, 0, 2);
            rec.write_timestamp(vk::PipelineStageFlags::TOP_OF_PIPE, times, 0);
            rec.barrier(&Barriers {
                images: &[
                    to(big, Scope::NONE, TRANSFER_WRITE, undefined, dst),
                    to(half, Scope::NONE, TRANSFER_WRITE, undefined, dst),
                    to(copy, Scope::NONE, TRANSFER_WRITE, undefined, dst),
                ],
                ..Barriers::default()
            });
            let color = vk::ClearColorValue {
                float32: [1.0, 0.0, 1.0, 1.0],
            };
            rec.clear_color_image(big, dst, color, &[big.whole()]);
            rec.barrier(&Barriers {
                images: &[to(big, TRANSFER_WRITE, TRANSFER_READ, dst, src)],
                ..Barriers::default()
            });
            rec.blit_image(
                big,
                src,
                half,
                dst,
                &[vk::ImageBlit {
                    src_subresource: layers,
                    src_offsets: [vk::Offset3D::default(), corner(16, 16)],
                    dst_subresource: layers,
                    dst_offsets: [vk::Offset3D::default(), corner(8, 8)],
                }],
                vk::Filter::LINEAR,
            );
            rec.barrier(&Barriers {
                images: &[to(half, TRANSFER_WRITE, TRANSFER_READ, dst, src)],
                ..Barriers::default()
            });
            rec.copy_image(
                half,
                src,
                copy,
                dst,
                &[vk::ImageCopy {
                    src_subresource: layers,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: layers,
                    dst_offset: vk::Offset3D::default(),
                    extent: half.extent(),
                }],
            );
            rec.barrier(&Barriers {
                images: &[to(copy, TRANSFER_WRITE, TRANSFER_READ, dst, src)],
                ..Barriers::default()
            });
            rec.copy_image_to_buffer(
                copy,
                src,
                readback.buffer(),
                &[vk::BufferImageCopy {
                    buffer_offset: readback.offset(slot),
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: layers,
                    image_offset: vk::Offset3D::default(),
                    image_extent: copy.extent(),
                }],
            );
            rec.write_timestamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, times, 1);
            let recorded = rec.finish().unwrap();
            frame.submit(queue, [recorded], &[], &[]).unwrap();
        }
        drop(frames.begin().unwrap());
        let frame = frames.begin().unwrap();
        assert!(
            readback
                .get(&frame)
                .iter()
                .all(|&t| t == [255, 0, 255, 255])
        );
        let stamps = device
            .query_results(times, 0, 2)
            .unwrap()
            .expect("frame finished");
        assert!(stamps[1] >= stamps[0], "{stamps:?}");
        drop(frame);
        for image in [big, half, copy] {
            device.retire(image);
        }
        device.retire(times);
        device.wait_idle().unwrap();
    });
}

/// The store and storage-texture features follow what numerobis granted:
/// on where the host asked and the device gives, off where it didn't ask.
#[test]
fn store_features_follow_the_plan() {
    use majestix_core::backend::Features;
    use majestix_vk::numerobis::vulkan::Capability as Cap;
    const PAIRS: [(Cap, Features); 5] = [
        (Cap::VertexPipelineStores, Features::STORES_IN_VERTEX),
        (Cap::FragmentStores, Features::STORES_IN_FRAGMENT),
        (
            Cap::StorageImageExtendedFormats,
            Features::STORAGE_TEXTURE_EXTENDED_FORMATS,
        ),
        (
            Cap::StorageImageWriteWithoutFormat,
            Features::STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT,
        ),
        (
            Cap::StorageImageReadWithoutFormat,
            Features::STORAGE_TEXTURE_READ_WITHOUT_FORMAT,
        ),
    ];
    let asked = PAIRS.map(|(cap, _)| cap);
    for wanted in [&asked[..], &[]] {
        let Some(gpu) = common::gpu(wanted) else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let device = gpu.device();
        let features = device.features();
        for (cap, feature) in PAIRS {
            let granted = device.plan().has(cap);
            eprintln!("{cap:?}: {granted}");
            assert_eq!(features.contains(feature), granted, "{cap:?}");
            if wanted.is_empty() {
                assert!(!granted, "{cap:?} granted unasked");
            }
        }
        drop(gpu);
    }
    assert_eq!(common::ERRORS.load(std::sync::atomic::Ordering::SeqCst), 0);
}
