//! A triangle, offscreen, from instance to pixels: numerobis's plan, the
//! device handed to majestix-vk, a pass, a pipeline with a descriptor set
//! and push constants, one frame, and the image read back to a PPM file.
//!
//! ```sh
//! cargo run --example triangle
//! ```
//!
//! The validation layer and `VK_EXT_debug_utils` are used when installed:
//! the handles get names, the frame labels (RenderDoc shows both).

use std::ffi::CStr;
use std::io::{Cursor, Write as _};

use majestix_vk::ash::{self, vk};
use majestix_vk::numerobis::vulkan::{self as nv, ApiVersion, Capability, Offer, Plan, Probe};
use majestix_vk::sync::barrier::{ImageBarrier, Scope};
use majestix_vk::{
    Attachment, Barriers, Binding, BufferDesc, Descriptor, Device, Frames, Graphics, ImageDesc,
    Mapped, MemoryUse, Pass, Shader, Target, ViewDesc, Write,
};

const SIZE: u32 = 128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: loading the system's Vulkan loader.
    let entry = unsafe { ash::Entry::load()? };
    let (instance, api, debug) = create_instance(&entry)?;
    let (device, family) = create_device(&instance, api)?;
    let result = render(&device, family, debug);
    drop(device);
    // SAFETY: the device and everything of it is gone.
    unsafe { instance.destroy_instance(None) };
    let pixels = result?;
    let path = std::env::temp_dir().join("majestix-triangle.ppm");
    let mut file = std::fs::File::create(&path)?;
    writeln!(file, "P6 {SIZE} {SIZE} 255")?;
    for texel in &pixels {
        file.write_all(&texel[..3])?;
    }
    let center = pixels[(SIZE * SIZE / 2 + SIZE / 2) as usize];
    println!("{} (centre {center:?})", path.display());
    Ok(())
}

/// The instance at the newest version the loader and numerobis's tables
/// share, with what the plan needs, and debug utils and the validation
/// layer where installed.
fn create_instance(entry: &ash::Entry) -> Result<(ash::Instance, ApiVersion, bool), vk::Result> {
    // SAFETY: plain queries of the loader.
    let (loader, extensions, layers) = unsafe {
        (
            entry.try_enumerate_instance_version()?,
            entry.enumerate_instance_extension_properties(None)?,
            entry.enumerate_instance_layer_properties()?,
        )
    };
    let names: Vec<&CStr> = extensions
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok())
        .collect();
    let plan = nv::Instance::new(
        loader.and_then(ApiVersion::from_raw),
        ApiVersion::NEWEST,
        names.iter().copied(),
    );
    let mut enabled: Vec<_> = plan.extensions().iter().map(|e| e.as_ptr()).collect();
    let debug = names.contains(&ash::ext::debug_utils::NAME);
    if debug {
        enabled.push(ash::ext::debug_utils::NAME.as_ptr());
    }
    let validation = c"VK_LAYER_KHRONOS_validation";
    let layer = layers
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(validation));
    let layers = if layer {
        vec![validation.as_ptr()]
    } else {
        Vec::new()
    };
    let app = vk::ApplicationInfo::default()
        .application_name(c"majestix-vk triangle")
        .api_version(plan.api.raw());
    let info = vk::InstanceCreateInfo::default()
        .flags(vk::InstanceCreateFlags::from_raw(plan.flags))
        .application_info(&app)
        .enabled_extension_names(&enabled)
        .enabled_layer_names(&layers);
    // SAFETY: a valid create info.
    let instance = unsafe { entry.create_instance(&info, None)? };
    Ok((instance, plan.api, debug))
}

/// The first GPU with a graphics queue, probed for dynamic rendering and
/// `synchronization2`: where it lacks them, the plan leaves render passes
/// and `vkCmdPipelineBarrier`, and the code below runs unchanged.
fn create_device(
    instance: &ash::Instance,
    instance_api: ApiVersion,
) -> Result<(Device, u32), Box<dyn std::error::Error>> {
    // SAFETY: plain queries of a live instance.
    let physicals = unsafe { instance.enumerate_physical_devices()? };
    let (physical, family) = physicals
        .into_iter()
        .find_map(|p| {
            // SAFETY: as above.
            let families = unsafe { instance.get_physical_device_queue_family_properties(p) };
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
            Some((p, u32::try_from(family).ok()?))
        })
        .ok_or("no GPU with a graphics queue")?;
    // SAFETY: as above.
    let (properties, offered) = unsafe {
        (
            instance.get_physical_device_properties(physical),
            instance.enumerate_device_extension_properties(physical)?,
        )
    };
    let api = ApiVersion::from_raw(properties.api_version).unwrap_or(ApiVersion::V1_0);
    let offer = Offer::new(
        instance_api,
        api,
        offered
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok()),
    );
    // The version both sides have: features2 from 1.1 on.
    let at_1_0 = offer.api() < ApiVersion::V1_1;
    let mut probe = Probe::new(
        offer,
        &[Capability::DynamicRendering, Capability::Synchronization2],
    );
    // SAFETY: the probe's chains are the plain C structs ash fills.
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
    let plan: Plan = probe.plan();
    println!("{plan}");
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let extensions: Vec<_> = plan.extensions().iter().map(|e| e.as_ptr()).collect();
    let mut chain = plan.device_chain();
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions);
    if plan.api < ApiVersion::V1_1 {
        info.p_enabled_features = chain.core_features().cast();
    } else {
        info.p_next = chain.features2().cast_const();
    }
    // SAFETY: a create info from the plan, its chain alive.
    let raw = unsafe { instance.create_device(physical, &info, None)? };
    drop(chain);
    // SAFETY: created from `plan` with this queue; `main` destroys the
    // instance after the device.
    let device = unsafe { Device::adopt(instance, physical, raw, plan, &[(family, 1)])? };
    Ok((device, family))
}

/// One frame: the triangle into a 128 x 128 image, copied to a readback
/// buffer, read after the frame's fence.
#[expect(clippy::too_many_lines, reason = "one frame from start to end")]
fn render(
    device: &Device,
    family: u32,
    debug: bool,
) -> Result<Vec<[u8; 4]>, Box<dyn std::error::Error>> {
    if debug {
        // SAFETY: the instance has VK_EXT_debug_utils.
        unsafe { device.enable_debug_utils() };
    }
    let queue = device.queue(family, 0)?;
    let spv = |bytes: &[u8]| ash::util::read_spv(&mut Cursor::new(bytes));
    // SAFETY: glslc's output for Vulkan 1.0 (`examples/shaders`).
    let (vert, frag) = unsafe {
        (
            device.create_shader_module(&spv(include_bytes!("shaders/gradient.vert.spv"))?)?,
            device.create_shader_module(&spv(include_bytes!("shaders/gradient.frag.spv"))?)?,
        )
    };

    // The fragment shader's tint (set 0) and brightness (push constant).
    let set_layout = device.create_descriptor_set_layout(&[Binding {
        binding: 0,
        ty: vk::DescriptorType::UNIFORM_BUFFER,
        count: 1,
        stages: vk::ShaderStageFlags::FRAGMENT,
    }])?;
    let push = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: 4,
    };
    let layout = device.create_pipeline_layout(&[set_layout], &[push])?;
    let tint = device.create_buffer_init(
        &queue,
        &BufferDesc {
            size: 16,
            usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
            memory: MemoryUse::Device,
            priority: majestix_vk::memory::Priority::Normal,
        },
        &[[1.0f32, 0.9, 0.8, 1.0]],
    )?;
    device.name(&tint, "tint")?;
    let set =
        device.create_descriptor_set(set_layout, &[Write::new(0, Descriptor::buffer(tint))])?;

    // The image, a pass that clears it, the pipeline for that pass.
    let format = vk::Format::R8G8B8A8_UNORM;
    let image = device.create_image(&ImageDesc::d2(
        format,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    ))?;
    device.name(&image, "triangle target")?;
    let view = device.create_image_view(&ViewDesc::d2(image))?;
    let pass = Pass::new(device, &[Attachment::cleared(format)], None)?;
    let target = Target::new(&pass, &[view], None)?;
    let pipeline = device.create_graphics_pipeline(
        &pass,
        &Graphics::new(layout, Shader::main(vert), Some(Shader::main(frag))),
    )?;
    device.name(&pipeline, "gradient")?;

    // A ring of one frame, and a readback range for it.
    let mut frames = Frames::new(device, &queue, 1)?;
    let readback = Mapped::<[u8; 4]>::new(
        device,
        &frames,
        (SIZE * SIZE) as usize,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryUse::Readback,
    )?;
    let color_write = Scope::new(
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    let transfer_read = Scope::new(
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );

    let frame = frames.begin()?;
    let mut rec = frame.record()?;
    let slot = rec.slot().expect("a frame's recording");
    rec.begin_label("triangle", [0.9, 0.5, 0.1, 1.0]);
    rec.barrier(&Barriers {
        images: &[ImageBarrier::whole(
            image,
            Scope::NONE,
            color_write,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::ATTACHMENT_OPTIMAL,
        )],
        ..Barriers::default()
    });
    {
        let clear = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.05, 0.05, 0.08, 1.0],
            },
        };
        let mut pass = rec.begin_pass(&target, &[clear]);
        let extent = target.extent();
        #[expect(clippy::cast_precision_loss, reason = "128 texels")]
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        pass.set_viewport(0, &[viewport]);
        pass.set_scissor(
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            }],
        );
        pass.bind_pipeline(pipeline);
        pass.bind_descriptor_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
        pass.push_constants(layout, vk::ShaderStageFlags::FRAGMENT, 0, &[1.0f32]);
        pass.draw(3, 1, 0, 0);
    } // the pass ends here
    rec.barrier(&Barriers {
        images: &[ImageBarrier::whole(
            image,
            color_write,
            transfer_read,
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
    rec.end_label();
    let recorded = rec.finish()?;
    frame.submit(&queue, [recorded], &[], &[])?;

    // The ring's one slot again: `begin` waits for its fence, so the
    // readback range holds what the frame copied.
    let frame = frames.begin()?;
    let pixels = readback.get(&frame).to_vec();
    drop(frame);

    // Retired handles are destroyed once the frames that used them are
    // done; `wait_idle` gets there now. What isn't retired, the device's
    // drop destroys.
    drop((readback, target, pass, frames));
    for retired in [
        device.retire(pipeline),
        device.retire(set),
        device.retire(view),
        device.retire(image),
        device.retire(tint),
    ] {
        debug_assert!(retired);
    }
    device.wait_idle()?;
    Ok(pixels)
}
