#![allow(dead_code, reason = "each test binary uses part of it")]

//! The device the GPU tests run on: a real one, under the validation layer
//! when it is installed.
//! Skips (passes, with a note) without a Vulkan driver.
//!
//! Each test runs on both routes: with dynamic rendering and
//! `synchronization2` asked for, and with nothing asked for, which leaves
//! render passes and `vkCmdPipelineBarrier`.

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

use majestix_vk::ash::{self, vk};
use majestix_vk::numerobis::vulkan::{self as nv, ApiVersion, Capability as Cap, Offer, Probe};
use majestix_vk::{Device, Queue};

pub static ERRORS: AtomicUsize = AtomicUsize::new(0);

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

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    device: Option<Device>,
    queue: Option<Queue>,
    pub validated: bool,
    pub family: u32,
}

impl Gpu {
    pub fn device(&self) -> &Device {
        self.device.as_ref().unwrap()
    }

    pub fn queue(&self) -> &Queue {
        self.queue.as_ref().unwrap()
    }

    /// Whether the instance has `VK_EXT_debug_utils`.
    pub fn debug_utils(&self) -> bool {
        self.messenger.is_some()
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
pub fn gpu(wanted: &[Cap]) -> Option<Gpu> {
    gpu_with(wanted, false)
}

/// As [`gpu`], with `surface`: the Win32 surface extensions on the
/// instance and `VK_KHR_swapchain` on the device.
#[expect(
    clippy::too_many_lines,
    reason = "instance, probe and device in one go"
)]
pub fn gpu_with(wanted: &[Cap], surface: bool) -> Option<Gpu> {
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
    if surface {
        ext_ptrs.push(ash::khr::surface::NAME.as_ptr());
        ext_ptrs.push(ash::khr::win32_surface::NAME.as_ptr());
    }
    let validation = c"VK_LAYER_KHRONOS_validation";
    // `MAJESTIX_NO_VALIDATION` leaves it out, for timings.
    let validated = layers
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(validation))
        && debug
        && std::env::var_os("MAJESTIX_NO_VALIDATION").is_none();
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
        entry,
        instance,
        messenger,
        device: None,
        queue: None,
        validated,
        family: 0,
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
    .with_instance(
        plan_instance.extensions().iter().copied().chain(
            // What the surface needs, which device extensions (HDR metadata) depend on.
            surface
                .then_some([ash::khr::surface::NAME, ash::khr::win32_surface::NAME])
                .into_iter()
                .flatten(),
        ),
    );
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
    let mut ext_ptrs: Vec<_> = plan.extensions().iter().map(|e| e.as_ptr()).collect();
    if surface {
        ext_ptrs.push(ash::khr::swapchain::NAME.as_ptr());
    }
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
    gpu.family = family;
    gpu.queue = Some(device.queue(family, 0).unwrap());
    gpu.device = Some(device);
    Some(gpu)
}

/// The modern route: also timeline semaphores and host query resets,
/// which the legacy one goes without (its fallbacks).
pub const MODERN: &[Cap] = &[
    Cap::DynamicRendering,
    Cap::Synchronization2,
    Cap::TimelineSemaphore,
    Cap::HostQueryReset,
    // Block-compressed textures where the GPU has them (legacy: none).
    Cap::TextureCompressionBc,
    Cap::TextureCompressionEtc2,
    Cap::TextureCompressionAstcLdr,
    Cap::MultiDrawIndirect,
    Cap::DrawIndirectCount,
    // The texture cache's host copies, sparse textures.
    Cap::HostImageCopy,
    Cap::SparseImage2D,
];
pub const LEGACY: &[Cap] = &[];

/// Runs `test` on both routes.
pub fn both(test: impl Fn(&Gpu)) {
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

thread_local! {
    /// This thread is in [`catch_quietly`].
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f`'s panic caught, without its message: a check that a misuse panics
/// reads as one, not as a failure. Panics on other threads (the parallel
/// tests') still print.
pub fn catch_quietly<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let loud = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET.with(std::cell::Cell::get) {
                loud(info);
            }
        }));
    });
    QUIET.with(|q| q.set(true));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    QUIET.with(|q| q.set(false));
    caught
}
