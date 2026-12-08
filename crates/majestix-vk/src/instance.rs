//! Bringing Vulkan up: the loader, the instance with its layers and debug
//! messenger, a window's surface, the GPUs with what numerobis makes of
//! them, and devices on them.
//!
//! numerobis decides: the instance's version and extensions
//! ([`numerobis::vulkan::Instance`]), each capability's route on a device
//! ([`Probe`] → [`Plan`]), the device's facts ([`DeviceInfo`]) and which
//! GPU ranks first ([`numerobis::vulkan::rank`]). This module makes the
//! calls that carries out. The host keeps its own choices: which
//! capabilities it wants, which GPU it prefers, which layers it turns on.
//!
//! A [`Device`] made here keeps its instance (and the surfaces it presents
//! to) alive, so they are destroyed after it, in that order, however the
//! host drops its handles.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::Arc;

use ash::vk;
use numerobis::vulkan::{
    self as nv, ApiVersion, Capability, DeviceInfo, Offer, Plan, Probe, Quirk,
};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::device::Device;
use crate::error::{Error, Result};

/// How bad a message of the validation layer (or the driver) is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Warning,
    Error,
}

/// What the debug messenger calls with each warning and error.
pub type OnMessage = Box<dyn Fn(Severity, &str) + Send + Sync>;

/// What [`Instance::new`] makes.
pub struct InstanceDesc<'a> {
    /// `VkApplicationInfo`'s application and engine name.
    pub app: &'a CStr,
    /// The newest version to ask for; the loader may cap it lower.
    pub ceiling: ApiVersion,
    /// The window system whose surfaces the instance makes; `None` for no
    /// surfaces (compute, tests).
    pub display: Option<RawDisplayHandle>,
    /// `VK_LAYER_KHRONOS_validation`, where installed.
    pub validation: bool,
    /// The validation layer's synchronization checks too, where it takes
    /// `VK_EXT_layer_settings`.
    pub sync_validation: bool,
    /// `VK_LAYER_LUNARG_crash_diagnostic` (Vulkan SDK), dumping into this
    /// folder on a lost device or a hang, with this watchdog in ms.
    pub crash_dump: Option<(&'a Path, u64)>,
    /// `VK_EXT_swapchain_colorspace` and what HDR surfaces need besides.
    pub color_spaces: bool,
    /// Where the messenger's warnings and errors go; the messenger is made
    /// with validation only.
    pub on_message: Option<OnMessage>,
}

impl Default for InstanceDesc<'_> {
    fn default() -> Self {
        Self {
            app: c"majestix",
            ceiling: ApiVersion::NEWEST,
            display: None,
            validation: false,
            sync_validation: false,
            crash_dump: None,
            color_spaces: false,
            on_message: None,
        }
    }
}

/// The loader and the instance, destroyed with the last [`Instance`],
/// [`Surface`] or [`Device`] made from it.
struct Core {
    /// Dropped after the instance: it unloads the loader.
    entry: ash::Entry,
    raw: ash::Instance,
    surface_fns: ash::khr::surface::Instance,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// What the messenger's user data points at; freed after it.
    on_message: Option<Box<OnMessage>>,
    loader: ApiVersion,
    api: ApiVersion,
    extensions: Vec<&'static CStr>,
    labels: bool,
    color_spaces: bool,
    validated: bool,
}

impl Drop for Core {
    fn drop(&mut self) {
        // SAFETY: the last owner: every device and surface of the instance
        // is gone (they hold this core); each is destroyed once, here.
        unsafe {
            if let Some((fns, messenger)) = self.messenger.take() {
                fns.destroy_debug_utils_messenger(messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}

/// A Vulkan instance. Cheap to clone.
#[derive(Clone)]
pub struct Instance {
    core: Arc<Core>,
}

/// A window's surface, destroyed after the last presenter and device using
/// it.
#[derive(Clone)]
pub struct Surface {
    core: Arc<SurfaceCore>,
}

struct SurfaceCore {
    instance: Arc<Core>,
    raw: vk::SurfaceKHR,
}

impl Drop for SurfaceCore {
    fn drop(&mut self) {
        // SAFETY: the last owner: no swapchain on it is left (the device,
        // which destroys them, holds this core).
        unsafe { self.instance.surface_fns.destroy_surface(self.raw, None) };
    }
}

/// What a GPU allows of what renderers size by, from its
/// `VkPhysicalDeviceLimits`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuLimits {
    /// `maxImageDimension2D`.
    pub max_texture_side: u32,
    /// The lower of `maxPerStageDescriptorSamplers` and
    /// `maxPerStageDescriptorSampledImages`.
    pub max_stage_samplers: u32,
    /// `maxColorAttachments`.
    pub max_color_attachments: u32,
    /// `timestampComputeAndGraphics`: every graphics and compute queue
    /// writes timestamps.
    pub timestamps: bool,
    /// `timestampPeriod`: nanoseconds per timestamp tick.
    pub timestamp_period: f32,
}

/// A GPU, with what numerobis made of it.
#[derive(Clone)]
pub struct Gpu {
    pub physical: vk::PhysicalDevice,
    /// The waterfall's verdicts, with the device's facts and memory.
    pub plan: Plan,
    /// A family that draws, computes and (with a surface) presents.
    pub family: Option<u32>,
    /// It offers `VK_KHR_swapchain`; asked with a surface only, `false`
    /// without one.
    pub swapchain: bool,
    /// `timestampValidBits` of [`family`](Self::family).
    pub timestamp_bits: u32,
    /// `VkPhysicalDeviceProperties`: its limits above all.
    pub properties: vk::PhysicalDeviceProperties,
}

impl Gpu {
    /// Its limits, without Vulkan's types.
    #[must_use]
    pub fn limits(&self) -> GpuLimits {
        let l = &self.properties.limits;
        GpuLimits {
            max_texture_side: l.max_image_dimension2_d,
            max_stage_samplers: l
                .max_per_stage_descriptor_samplers
                .min(l.max_per_stage_descriptor_sampled_images),
            max_color_attachments: l.max_color_attachments,
            timestamps: l.timestamp_compute_and_graphics == vk::TRUE,
            timestamp_period: l.timestamp_period,
        }
    }

    /// What the device says about itself.
    #[must_use]
    pub fn info(&self) -> Option<&DeviceInfo> {
        self.plan.device_info()
    }

    /// Whether it can be drawn with (and present, where a surface was
    /// asked about).
    #[must_use]
    pub fn usable(&self) -> bool {
        self.family.is_some()
    }
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const CRASH_LAYER: &CStr = c"VK_LAYER_LUNARG_crash_diagnostic";
const LAYER_SETTINGS: &CStr = c"VK_EXT_layer_settings";

/// `name` as a C string's pointer, for ash's name lists.
fn names(list: &[&CStr]) -> Vec<*const c_char> {
    list.iter().map(|n| n.as_ptr()).collect()
}

/// The `CStr` of one of Vulkan's fixed-size name arrays.
fn fixed(name: &[c_char]) -> &CStr {
    // SAFETY: Vulkan's fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(name.as_ptr()) }
}

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes valid callback data; `user` is the core's
    // boxed callback, which outlives the messenger.
    unsafe {
        let callback = &*user.cast::<OnMessage>();
        let text = if (*data).p_message.is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr((*data).p_message).to_string_lossy()
        };
        let severity = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            Severity::Error
        } else {
            Severity::Warning
        };
        callback(severity, &text);
    }
    vk::FALSE
}

impl Instance {
    /// Loads Vulkan and makes the instance: numerobis's version and
    /// extensions, the window system's, debug utils where offered (labels
    /// for GPU profilers), and the layers `desc` asks for that are
    /// installed.
    ///
    /// # Errors
    ///
    /// [`Error::NoLoader`] without a Vulkan loader; else what
    /// `vkCreateInstance` or the messenger returns.
    #[expect(
        clippy::too_many_lines,
        reason = "the layers, extensions and settings of one call"
    )]
    pub fn new(mut desc: InstanceDesc<'_>) -> Result<Self> {
        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|_| Error::NoLoader)?;
        // SAFETY: plain queries of the loaded loader.
        let (loader, layers, available) = unsafe {
            (
                entry
                    .try_enumerate_instance_version()?
                    .and_then(ApiVersion::from_raw),
                entry.enumerate_instance_layer_properties()?,
                entry.enumerate_instance_extension_properties(None)?,
            )
        };
        let has_layer = |name: &CStr| layers.iter().any(|l| fixed(&l.layer_name) == name);
        let offered: Vec<&CStr> = available.iter().map(|e| fixed(&e.extension_name)).collect();
        let offers = |name: &CStr| offered.contains(&name);
        let validated = desc.validation && has_layer(VALIDATION_LAYER);
        // A folder with a NUL byte can't be named to the layer: no dumps.
        let crash_dir = desc
            .crash_dump
            .filter(|_| has_layer(CRASH_LAYER))
            .and_then(|(dir, ms)| {
                Some((CString::new(dir.to_string_lossy().into_owned()).ok()?, ms))
            });
        let crash = crash_dir.as_ref().map(|&(_, ms)| ms);
        let layer_settings = |layer: &CStr| {
            // SAFETY: the layer was listed above.
            unsafe { entry.enumerate_instance_extension_properties(Some(layer)) }
                .unwrap_or_default()
                .iter()
                .any(|e| fixed(&e.extension_name) == LAYER_SETTINGS)
        };
        let settings = (validated && desc.sync_validation && layer_settings(VALIDATION_LAYER))
            || (crash.is_some() && layer_settings(CRASH_LAYER));

        let mut plan = nv::Instance::new(loader, desc.ceiling, offered.iter().copied());
        if desc.color_spaces {
            plan = plan.with_color_spaces(offered.iter().copied());
        }
        let mut extensions: Vec<&'static CStr> = plan.extensions().to_vec();
        if let Some(display) = desc.display {
            for &name in ash_window::enumerate_required_extensions(display)? {
                // SAFETY: ash_window's names are NUL-terminated statics.
                extensions.push(unsafe { CStr::from_ptr(name) });
            }
        }
        let labels = offers(ash::ext::debug_utils::NAME) || validated;
        if labels {
            extensions.push(ash::ext::debug_utils::NAME);
        }
        if settings {
            extensions.push(LAYER_SETTINGS);
        }
        let color_spaces =
            desc.color_spaces && offers(numerobis::vulkan::color_space::SWAPCHAIN_COLORSPACE);
        if color_spaces {
            // AMD FreeSync 2 (`VK_AMD_display_native_hdr`) needs both.
            for name in [
                ash::khr::get_surface_capabilities2::NAME,
                ash::khr::get_physical_device_properties2::NAME,
            ] {
                if offers(name) {
                    extensions.push(name);
                }
            }
        }
        extensions.sort_unstable();
        extensions.dedup();

        let mut layer_names: Vec<&CStr> = Vec::new();
        if validated {
            layer_names.push(VALIDATION_LAYER);
        }
        if crash.is_some() {
            layer_names.push(CRASH_LAYER);
        }
        // The layer settings point into these until the instance is made.
        let on: [u8; 4] = 1u32.to_ne_bytes();
        let watchdog: [u8; 8] = crash.unwrap_or(0).to_ne_bytes();
        let output: [*const c_char; 1] =
            [crash_dir.as_ref().map_or(c"".as_ptr(), |(d, _)| d.as_ptr())];
        let on_crash: [*const c_char; 1] = [c"on_crash".as_ptr()];
        let one = |layer: &'static CStr, name: &'static CStr, ty, values: *const c_void| {
            let mut setting = vk::LayerSettingEXT::default()
                .layer_name(layer)
                .setting_name(name)
                .ty(ty);
            setting.value_count = 1;
            setting.p_values = values;
            setting
        };
        let mut list = Vec::new();
        if settings && validated && desc.sync_validation {
            list.push(one(
                VALIDATION_LAYER,
                c"validate_sync",
                vk::LayerSettingTypeEXT::BOOL32,
                on.as_ptr().cast(),
            ));
        }
        if settings && crash.is_some() {
            list.extend([
                one(
                    CRASH_LAYER,
                    c"output_path",
                    vk::LayerSettingTypeEXT::STRING,
                    output.as_ptr().cast(),
                ),
                one(
                    CRASH_LAYER,
                    c"watchdog_timeout_ms",
                    vk::LayerSettingTypeEXT::UINT64,
                    watchdog.as_ptr().cast(),
                ),
                one(
                    CRASH_LAYER,
                    c"instrument_all_commands",
                    vk::LayerSettingTypeEXT::BOOL32,
                    on.as_ptr().cast(),
                ),
                one(
                    CRASH_LAYER,
                    c"dump_shaders",
                    vk::LayerSettingTypeEXT::STRING,
                    on_crash.as_ptr().cast(),
                ),
            ]);
        }
        let api = plan.api;
        let app = vk::ApplicationInfo::default()
            .application_name(desc.app)
            .engine_name(desc.app)
            .api_version(api.raw());
        let extension_ptrs = names(&extensions);
        let layer_ptrs = names(&layer_names);
        let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&list);
        let mut info = vk::InstanceCreateInfo::default()
            .flags(vk::InstanceCreateFlags::from_raw(plan.flags))
            .application_info(&app)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&extension_ptrs);
        if !list.is_empty() {
            info = info.push_next(&mut layer_settings);
        }
        // SAFETY: every name, setting and value the info points at lives
        // until here.
        let raw = unsafe { entry.create_instance(&info, None) }?;
        let surface_fns = ash::khr::surface::Instance::new(&entry, &raw);
        let mut core = Core {
            surface_fns,
            messenger: None,
            on_message: None,
            loader: loader.unwrap_or(ApiVersion::V1_0),
            api,
            extensions,
            labels,
            color_spaces,
            validated,
            raw,
            entry,
        };
        if validated && let Some(callback) = desc.on_message.take() {
            let callback = Box::new(callback);
            let fns = ash::ext::debug_utils::Instance::new(&core.entry, &core.raw);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(on_message))
                .user_data(std::ptr::from_ref::<OnMessage>(&callback).cast_mut().cast());
            // SAFETY: the instance's own messenger; the callback it points
            // at is kept in the core, freed after the messenger.
            let messenger = unsafe { fns.create_debug_utils_messenger(&info, None) }?;
            core.messenger = Some((fns, messenger));
            core.on_message = Some(callback);
        }
        Ok(Self {
            core: Arc::new(core),
        })
    }

    /// The version it was made with: what each device works at, capped by
    /// its own.
    #[must_use]
    pub fn api(&self) -> ApiVersion {
        self.core.api
    }

    /// The loader's own version.
    #[must_use]
    pub fn loader_version(&self) -> ApiVersion {
        self.core.loader
    }

    /// The instance extensions it was made with.
    #[must_use]
    pub fn extensions(&self) -> &[&'static CStr] {
        &self.core.extensions
    }

    /// `VK_EXT_debug_utils` is on: passes can carry labels.
    #[must_use]
    pub fn labels(&self) -> bool {
        self.core.labels
    }

    /// `VK_EXT_swapchain_colorspace` is on: surfaces list HDR formats.
    #[must_use]
    pub fn color_spaces(&self) -> bool {
        self.core.color_spaces
    }

    /// The validation layer is on.
    #[must_use]
    pub fn validated(&self) -> bool {
        self.core.validated
    }

    /// The ash instance, for calls this layer doesn't make.
    #[must_use]
    pub fn raw(&self) -> &ash::Instance {
        &self.core.raw
    }

    /// The loader's entry points.
    #[must_use]
    pub fn entry(&self) -> &ash::Entry {
        &self.core.entry
    }

    /// `window`'s surface.
    ///
    /// # Errors
    ///
    /// When the window system's surface can't be made.
    ///
    /// # Safety
    ///
    /// `display` and `window` are live and outlive the surface (and every
    /// device presenting to it).
    pub unsafe fn surface(
        &self,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<Surface> {
        let core = &self.core;
        // SAFETY: the caller's promise; the instance is live.
        let raw =
            unsafe { ash_window::create_surface(&core.entry, &core.raw, display, window, None) }?;
        Ok(Surface {
            core: Arc::new(SurfaceCore {
                instance: Arc::clone(core),
                raw,
            }),
        })
    }

    /// Every GPU, each probed for `wanted` (with `quirks`) by numerobis;
    /// with `surface`, a family that presents to it and the swapchain
    /// extension are required for [`Gpu::usable`].
    ///
    /// # Errors
    ///
    /// When the devices can't be listed.
    pub fn gpus(
        &self,
        wanted: &[Capability],
        quirks: &[Quirk],
        surface: Option<&Surface>,
    ) -> Result<Vec<Gpu>> {
        let core = &*self.core;
        // SAFETY: a live instance.
        let physicals = unsafe { core.raw.enumerate_physical_devices() }?;
        physicals
            .into_iter()
            .map(|physical| {
                let plan = self.probe(physical, wanted, quirks);
                // SAFETY: the instance's own device.
                let properties = unsafe { core.raw.get_physical_device_properties(physical) };
                // SAFETY: the instance's own device.
                let families = unsafe {
                    core.raw
                        .get_physical_device_queue_family_properties(physical)
                };
                // Asked about a surface only: without one the instance has
                // no `VK_KHR_surface`, which the swapchain extension needs.
                // SAFETY: as above.
                let swapchain = surface.is_some()
                    && unsafe { core.raw.enumerate_device_extension_properties(physical) }
                        .unwrap_or_default()
                        .iter()
                        .any(|e| fixed(&e.extension_name) == ash::khr::swapchain::NAME);
                let family = (0u32..).zip(&families).find_map(|(index, f)| {
                    let draws = f
                        .queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
                    let presents = surface.is_none_or(|s| {
                        // SAFETY: the instance's own device and surface.
                        unsafe {
                            core.surface_fns
                                .get_physical_device_surface_support(physical, index, s.core.raw)
                        }
                        .unwrap_or(false)
                    });
                    (draws && presents).then_some(index)
                });
                let family = family.filter(|_| surface.is_none() || swapchain);
                let timestamp_bits = family
                    .and_then(|f| families.get(f as usize))
                    .map_or(0, |f| f.timestamp_valid_bits);
                Ok(Gpu {
                    physical,
                    plan,
                    family,
                    swapchain,
                    timestamp_bits,
                    properties,
                })
            })
            .collect()
    }

    /// numerobis's plan for `physical`: the routes for `wanted`, the
    /// features, properties and memory read through the probe.
    fn probe(&self, physical: vk::PhysicalDevice, wanted: &[Capability], quirks: &[Quirk]) -> Plan {
        let core = &*self.core;
        // SAFETY: the instance's own device; plain queries into structs
        // the probe owns, of the C layout its query names.
        unsafe {
            let offered = core
                .raw
                .enumerate_device_extension_properties(physical)
                .unwrap_or_default();
            let properties = core.raw.get_physical_device_properties(physical);
            let device_api =
                ApiVersion::from_raw(properties.api_version).unwrap_or(ApiVersion::V1_0);
            let mut offer = Offer::new(
                core.api,
                device_api,
                offered.iter().map(|e| fixed(&e.extension_name)),
            )
            .with_instance(core.extensions.iter().copied());
            let at_1_0 = offer.api() < ApiVersion::V1_1;
            if at_1_0
                && let Some(info) =
                    DeviceInfo::from_properties(std::ptr::from_ref(&properties).cast())
            {
                offer = offer.with_device(info);
            }
            let mut probe = Probe::new(offer, wanted).with_quirks(quirks);
            if at_1_0 {
                *probe.core_features().cast::<vk::PhysicalDeviceFeatures>() =
                    core.raw.get_physical_device_features(physical);
                *probe
                    .memory_properties()
                    .cast::<vk::PhysicalDeviceMemoryProperties>() =
                    core.raw.get_physical_device_memory_properties(physical);
            } else {
                core.raw.get_physical_device_features2(
                    physical,
                    &mut *probe.features2().cast::<vk::PhysicalDeviceFeatures2>(),
                );
                core.raw.get_physical_device_properties2(
                    physical,
                    &mut *probe.properties2().cast::<vk::PhysicalDeviceProperties2>(),
                );
                core.raw.get_physical_device_memory_properties2(
                    physical,
                    &mut *probe
                        .memory_properties2()
                        .cast::<vk::PhysicalDeviceMemoryProperties2>(),
                );
            }
            probe.plan()
        }
    }

    /// A device on `gpu` with its plan's extensions and features, and
    /// `queues` of `(family, count)`; with `VK_KHR_swapchain` where the GPU
    /// was asked about a surface, debug names and labels where the instance
    /// has debug utils. It keeps the instance alive.
    ///
    /// # Errors
    ///
    /// When `vkCreateDevice` fails.
    pub fn create_device(&self, gpu: &Gpu, queues: &[(u32, u32)]) -> Result<Device> {
        let core = &*self.core;
        let mut extensions: Vec<&CStr> = gpu.plan.extensions().to_vec();
        if gpu.swapchain && gpu.family.is_some() && !extensions.contains(&ash::khr::swapchain::NAME)
        {
            extensions.push(ash::khr::swapchain::NAME);
        }
        let extension_ptrs = names(&extensions);
        let priorities: Vec<Vec<f32>> =
            queues.iter().map(|&(_, n)| vec![1.0; n as usize]).collect();
        let queue_infos: Vec<_> = queues
            .iter()
            .zip(&priorities)
            .map(|(&(family, _), p)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(p)
            })
            .collect();
        let mut chain = gpu.plan.device_chain();
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extension_ptrs);
        if gpu.plan.api < ApiVersion::V1_1 {
            info.p_enabled_features = chain.core_features().cast();
        } else {
            info.p_next = chain.features2().cast_const();
        }
        // SAFETY: the instance's own device; the plan's chain and every
        // name live until here.
        let raw = unsafe { core.raw.create_device(gpu.physical, &info, None) }?;
        // SAFETY: made just now from this plan on this device, with these
        // queues; the device keeps the instance alive.
        let device =
            unsafe { Device::adopt(&core.raw, gpu.physical, raw, gpu.plan.clone(), queues) }?;
        device.keep(self.core.clone());
        if core.labels {
            // SAFETY: the instance was made with `VK_EXT_debug_utils` on.
            unsafe { device.enable_debug_utils() };
        }
        Ok(device)
    }
}

impl Surface {
    #[must_use]
    pub fn raw(&self) -> vk::SurfaceKHR {
        self.core.raw
    }

    /// Kept alive by `device` from now on, so its swapchains go first.
    pub(crate) fn keep_on(&self, device: &Device) {
        device.keep(self.core.clone());
    }
}
