//! Against a real device, under the validation layer when it is installed.
//! Skips (passes, with a note) without a Vulkan driver.
//!
//! Each test runs on both routes: with dynamic rendering and
//! `synchronization2` asked for, and with nothing asked for, which leaves
//! render passes and `vkCmdPipelineBarrier`.

use std::ffi::{CStr, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};

use majestix_vk::ash::{self, vk};
use majestix_vk::barrier::{BufferBarrier, ImageBarrier, Scope};
use majestix_vk::numerobis::vulkan::alloc::Usage;
use majestix_vk::numerobis::vulkan::{self as nv, ApiVersion, Capability as Cap, Offer, Probe};
use majestix_vk::{
    Attachment, Barriers, BufferDesc, Device, Frames, ImageDesc, Mapped, Pass, Queue, Target,
    ViewDesc,
};

static ERRORS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes a valid callback data with a message.
    let message = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        ERRORS.fetch_add(1, Ordering::SeqCst);
        eprintln!("validation error: {message}");
    } else {
        eprintln!("validation: {message}");
    }
    vk::FALSE
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    device: Option<Device>,
    queue: Option<Queue>,
    validated: bool,
}

impl Gpu {
    fn device(&self) -> &Device {
        self.device.as_ref().unwrap()
    }

    fn queue(&self) -> &Queue {
        self.queue.as_ref().unwrap()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.queue = None;
        self.device = None;
        // SAFETY: the device and everything of it is gone.
        unsafe {
            if let Some((fns, messenger)) = self.messenger.take() {
                fns.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// A device of the first GPU with a graphics queue (a discrete one
/// first), probed for `wanted`; `None` without a driver.
#[expect(
    clippy::too_many_lines,
    reason = "instance, probe and device in one go"
)]
fn gpu(wanted: &[Cap]) -> Option<Gpu> {
    // SAFETY: loading the system's Vulkan loader.
    let entry = unsafe { ash::Entry::load() }.ok()?;
    // SAFETY: plain queries of the loader.
    let (loader, extensions, layers) = unsafe {
        (
            entry.try_enumerate_instance_version().ok().flatten(),
            entry.enumerate_instance_extension_properties(None).ok()?,
            entry.enumerate_instance_layer_properties().ok()?,
        )
    };
    let names: Vec<&CStr> = extensions
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok())
        .collect();
    let plan_instance = nv::Instance::new(
        loader.and_then(ApiVersion::from_raw),
        ApiVersion::V1_3,
        names.iter().copied(),
    );
    let debug = names.contains(&ash::ext::debug_utils::NAME);
    let mut ext_ptrs: Vec<_> = plan_instance
        .extensions()
        .iter()
        .map(|e| e.as_ptr())
        .collect();
    if debug {
        ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
    }
    let validation = c"VK_LAYER_KHRONOS_validation";
    let validated = layers
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(validation))
        && debug;
    let layer_ptrs = if validated {
        vec![validation.as_ptr()]
    } else {
        Vec::new()
    };
    let app = vk::ApplicationInfo::default()
        .application_name(c"majestix-vk tests")
        .api_version(plan_instance.api.raw());
    let info = vk::InstanceCreateInfo::default()
        .flags(vk::InstanceCreateFlags::from_raw(plan_instance.flags))
        .application_info(&app)
        .enabled_extension_names(&ext_ptrs)
        .enabled_layer_names(&layer_ptrs);
    // SAFETY: a valid create info.
    let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
    let messenger = validated.then(|| {
        let fns = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
            )
            .pfn_user_callback(Some(on_message));
        // SAFETY: a valid create info.
        let messenger = unsafe { fns.create_debug_utils_messenger(&info, None) }.unwrap();
        (fns, messenger)
    });
    let mut gpu = Gpu {
        _entry: entry,
        instance,
        messenger,
        device: None,
        queue: None,
        validated,
    };
    let instance = &gpu.instance;
    // SAFETY: plain queries of a live instance.
    let mut physicals = unsafe { instance.enumerate_physical_devices() }.ok()?;
    physicals.sort_by_key(|&p| {
        // SAFETY: as above.
        let ty = unsafe { instance.get_physical_device_properties(p) }.device_type;
        u8::from(ty != vk::PhysicalDeviceType::DISCRETE_GPU)
    });
    let (physical, family) = physicals.into_iter().find_map(|p| {
        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(p) };
        families
            .iter()
            .position(|f| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|i| (p, u32::try_from(i).unwrap()))
    })?;
    // SAFETY: as above.
    let (properties, offered) = unsafe {
        (
            instance.get_physical_device_properties(physical),
            instance
                .enumerate_device_extension_properties(physical)
                .ok()?,
        )
    };
    let offer = Offer::new(
        plan_instance.api,
        ApiVersion::from_raw(properties.api_version).unwrap_or(ApiVersion::V1_0),
        offered
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok()),
    )
    .with_instance(plan_instance.extensions().iter().copied());
    let at_1_0 = offer.api() < ApiVersion::V1_1;
    let mut probe = Probe::new(offer, wanted);
    // SAFETY: the probe's chains are the plain C structs.
    unsafe {
        if at_1_0 {
            *probe.core_features().cast::<vk::PhysicalDeviceFeatures>() =
                instance.get_physical_device_features(physical);
            *probe
                .memory_properties()
                .cast::<vk::PhysicalDeviceMemoryProperties>() =
                instance.get_physical_device_memory_properties(physical);
        } else {
            instance.get_physical_device_features2(physical, &mut *probe.features2().cast());
            instance.get_physical_device_memory_properties2(
                physical,
                &mut *probe.memory_properties2().cast(),
            );
        }
    }
    let plan = probe.plan();
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let ext_ptrs: Vec<_> = plan.extensions().iter().map(|e| e.as_ptr()).collect();
    let mut chain = plan.device_chain();
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&ext_ptrs);
    if plan.api < ApiVersion::V1_1 {
        info.p_enabled_features = chain.core_features().cast();
    } else {
        info.p_next = chain.features2().cast_const();
    }
    // SAFETY: a create info from the plan, its chain alive.
    let raw = unsafe { instance.create_device(physical, &info, None) }.ok()?;
    drop(chain);
    // SAFETY: created from `plan` with this queue; the instance outlives it
    // (`Gpu` drops the device first).
    let device = unsafe { Device::adopt(instance, physical, raw, plan, &[(family, 1)]) }.unwrap();
    gpu.queue = Some(device.queue(family, 0).unwrap());
    gpu.device = Some(device);
    Some(gpu)
}

const MODERN: &[Cap] = &[Cap::DynamicRendering, Cap::Synchronization2];
const LEGACY: &[Cap] = &[];

/// Runs `test` on both routes.
fn both(test: impl Fn(&Gpu)) {
    for (name, wanted) in [("modern", MODERN), ("legacy", LEGACY)] {
        let Some(gpu) = gpu(wanted) else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let d = gpu.device();
        eprintln!(
            "{name}: validation {}, dynamic rendering {}, synchronization2 {}",
            gpu.validated,
            d.has_dynamic_rendering(),
            d.has_synchronization2()
        );
        if wanted.is_empty() {
            assert!(!d.has_dynamic_rendering() && !d.has_synchronization2());
        }
        test(&gpu);
        drop(gpu);
    }
    assert_eq!(ERRORS.load(Ordering::SeqCst), 0, "validation errors");
}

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
        let mut upload = Mapped::<u32>::new(device, &frames, 64, usage, Usage::Upload).unwrap();
        let readback = Mapped::<u32>::new(
            device,
            &frames,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            Usage::Readback,
        )
        .unwrap();
        let both_ways = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let middle = device
            .create_buffer(&BufferDesc {
                size: 256,
                usage: both_ways,
                memory: Usage::Device,
            })
            .unwrap();
        let mut checked = 0;
        for _ in 0..8 {
            let frame = frames.begin().unwrap();
            let number = frame.number();
            if number > 2 {
                assert_eq!(readback.get(&frame), values(number - 2), "frame {number}");
                checked += 1;
            }
            upload.get_mut(&frame).copy_from_slice(&values(number));
            let temp = device
                .create_buffer(&BufferDesc {
                    size: 256,
                    usage: both_ways,
                    memory: Usage::Device,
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
            Usage::Readback,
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
            memory: Usage::Device,
        };
        let stale = device.create_buffer(&desc).unwrap();
        device.retire(stale);
        let used = catch_unwind(AssertUnwindSafe(|| {
            device.run_now(queue, |rec| rec.fill_buffer(stale, 0, 64, 0))
        }));
        assert!(used.is_err(), "a stale buffer was recorded");
        assert!(
            catch_unwind(AssertUnwindSafe(|| device.retire(stale))).is_err(),
            "retired twice"
        );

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

/// Retired handles are destroyed by `wait_idle` without frames, and the
/// device's drop destroys what is left.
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
                        memory: Usage::Device,
                    })
                    .unwrap()
            })
            .collect();
        assert_eq!(device.allocations().live(), before + 4);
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
        assert_eq!(
            device.allocations().live(),
            before + 4,
            "retired, not destroyed yet"
        );
        device.wait_idle().unwrap();
        assert_eq!(device.allocations().live(), before + 1);
        // The fourth is left to the device's drop.
    });
}
