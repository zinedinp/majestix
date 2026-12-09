//! The presenting path without a window: a headless surface
//! (`VK_EXT_headless_surface`, Mesa's drivers among others), cleared and
//! presented frame after frame through resizes and a minimized window, a
//! presenter dropped and made again on the same surface while the frames
//! live, and the surface let go before the device; a render pass drawing
//! into the swapchain images. Skipped where no GPU presents to a headless
//! surface.

#![allow(clippy::too_many_lines, reason = "a test records a whole frame")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use majestix_vk::ash::vk;
use majestix_vk::instance::Severity;
use majestix_vk::numerobis::vulkan::Capability;
use majestix_vk::numerobis::vulkan::swapchain::{Encoding, Extent, Output, Pacing};
use majestix_vk::sync::barrier::{ImageBarrier, Scope};
use majestix_vk::{
    Attachment, Barriers, Binding, BufferDesc, Descriptor, Device, Frames, Graphics, Instance,
    InstanceDesc, MemoryUse, Pass, Pipeline, PresentConfig, Presenter, Queue, Shader, Spirv,
    Surface, Target, Write, present,
};

/// Validation errors of every instance here: each test ends asking for 0.
static ERRORS: AtomicUsize = AtomicUsize::new(0);

fn assert_no_errors() {
    assert_eq!(ERRORS.load(Ordering::SeqCst), 0, "validation errors");
}

const CLEAR: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);

struct Setup {
    instance: Instance,
    surface: Surface,
    device: Device,
    queue: Queue,
}

/// With what the presenter makes use of: swapchain maintenance where the
/// driver has it.
fn setup() -> Option<Setup> {
    setup_with(present::CAPABILITIES)
}

/// `wanted` empty: the paths without swapchain maintenance.
fn setup_with(wanted: &[Capability]) -> Option<Setup> {
    let instance = Instance::new(InstanceDesc {
        headless: true,
        validation: true,
        on_message: Some(Box::new(|severity, message| {
            if severity == Severity::Error {
                eprintln!("validation error: {message}");
                ERRORS.fetch_add(1, Ordering::SeqCst);
            }
        })),
        ..InstanceDesc::default()
    })
    .ok()?;
    let Ok(surface) = instance.headless_surface() else {
        eprintln!("no VK_EXT_headless_surface: skipped");
        return None;
    };
    let gpus = instance.gpus(wanted, &[], Some(&surface)).ok()?;
    let Some(gpu) = gpus.iter().find(|g| g.usable() && g.swapchain) else {
        eprintln!("no GPU presents to a headless surface: skipped");
        return None;
    };
    eprintln!("presenting on {:?}", gpu.info().map(|i| i.name.clone()));
    let family = gpu.family?;
    let device = instance.create_device(gpu, &[(family, 1)]).ok()?;
    let queue = device.queue(family, 0).ok()?;
    Some(Setup {
        instance,
        surface,
        device,
        queue,
    })
}

fn config() -> PresentConfig {
    PresentConfig {
        outputs: vec![Output::Sdr(Encoding::Unorm), Output::Sdr(Encoding::Srgb)],
        usage: vk::ImageUsageFlags::TRANSFER_DST,
        ..PresentConfig::default()
    }
}

/// One frame for a window of `size`: the image cleared and presented.
/// Whether an image came.
fn frame(s: &Setup, frames: &mut Frames, presenter: &mut Presenter, size: (u32, u32)) -> bool {
    frame_then(s, frames, presenter, size, || {})
}

/// [`frame`], calling `acquired` once the image came (before anything is
/// submitted or presented).
fn frame_then(
    s: &Setup,
    frames: &mut Frames,
    presenter: &mut Presenter,
    size: (u32, u32),
    acquired: impl FnOnce(),
) -> bool {
    let frame = frames.begin().unwrap();
    let after = acquired;
    let Some(acquired) = presenter
        .acquire(&frame, Extent::new(size.0, size.1))
        .unwrap()
    else {
        return false;
    };
    after();
    assert_eq!(
        (acquired.extent.width, acquired.extent.height),
        size,
        "a window-sized surface takes the window's size"
    );
    let mut rec = frame.record().unwrap();
    rec.barrier(&Barriers {
        images: &[ImageBarrier::whole(
            acquired.image,
            Scope::NONE,
            CLEAR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )],
        ..Barriers::default()
    });
    rec.clear_color_image(
        acquired.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue {
            float32: [0.2, 0.4, 0.6, 1.0],
        },
        &[acquired.image.whole()],
    );
    rec.barrier(&Barriers {
        images: &[ImageBarrier::whole(
            acquired.image,
            CLEAR,
            Scope::NONE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        )],
        ..Barriers::default()
    });
    let rec = rec.finish().unwrap();
    frame
        .submit(
            &s.queue,
            [rec],
            &[(acquired.wait, vk::PipelineStageFlags::TRANSFER)],
            &[acquired.signal],
        )
        .unwrap();
    presenter.present(&s.queue, acquired).unwrap();
    true
}

#[test]
fn present_resize_minimize_and_a_second_presenter() {
    resize_minimize_and_a_second_presenter(present::CAPABILITIES);
    resize_minimize_and_a_second_presenter(&[]);
}

fn resize_minimize_and_a_second_presenter(wanted: &[Capability]) {
    let Some(s) = setup_with(wanted) else {
        return;
    };
    let mut frames = Frames::new(&s.device, &s.queue, 2).unwrap();
    let mut presenter =
        Presenter::on_surface(&s.device, &s.instance, &s.surface, &frames, config()).unwrap();
    for size in [(64, 64), (64, 64), (96, 48), (96, 48), (32, 80)] {
        assert!(frame(&s, &mut frames, &mut presenter, size), "{size:?}");
    }
    // Minimized: no pixels, no image, the old chain kept.
    assert!(!frame(&s, &mut frames, &mut presenter, (0, 0)));
    assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
    assert_eq!(
        presenter.current().map(|(e, ..)| (e.width, e.height)),
        Some((64, 64))
    );

    // A new presenter on the same surface while the frames live: the old
    // swapchain is gone at once, so the surface takes a new one.
    drop(presenter);
    let mut presenter =
        Presenter::on_surface(&s.device, &s.instance, &s.surface, &frames, config()).unwrap();
    for _ in 0..3 {
        assert!(frame(&s, &mut frames, &mut presenter, (50, 70)));
    }
    drop(presenter);
    // The surface let go while the device and frames go on.
    let Setup {
        instance,
        surface,
        device,
        queue,
    } = s;
    drop(surface);
    for _ in 0..3 {
        let f = frames.begin().unwrap();
        let rec = f.record().unwrap().finish().unwrap();
        f.submit(&queue, [rec], &[], &[]).unwrap();
    }
    drop(frames);
    device.wait_idle().unwrap();
    // A new surface and presenter on the same device and instance.
    let surface = instance.headless_surface().unwrap();
    let mut frames = Frames::new(&device, &queue, 2).unwrap();
    let mut presenter =
        Presenter::on_surface(&device, &instance, &surface, &frames, config()).unwrap();
    let s = Setup {
        instance: instance.clone(),
        surface: surface.clone(),
        device: device.clone(),
        queue: queue.clone(),
    };
    assert!(frame(&s, &mut frames, &mut presenter, (40, 40)));
    drop(presenter);
    drop(frames);
    device.wait_idle().unwrap();
    assert_no_errors();
}

/// A pass that clears the swapchain image and draws a triangle into it,
/// frame after frame through a resize and a minimized window; the pass
/// and pipeline follow the swapchain's format, and the presenter says once
/// whether that format is another than the first one asked for.
#[test]
fn a_pass_draws_into_the_swapchain_image() {
    let Some(s) = setup() else {
        return;
    };
    let device = &s.device;
    let spirv = |bytes: &[u8]| {
        // SAFETY: glslc's output for Vulkan 1.0 (`tests/shaders`).
        let spirv = unsafe { Spirv::from_bytes(bytes) };
        device.create_shader(&spirv).unwrap()
    };
    let vert = spirv(include_bytes!("shaders/triangle.vert.spv"));
    let frag = spirv(include_bytes!("shaders/push_color.frag.spv"));
    let layout = device
        .create_pipeline_layout(
            &[],
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: 16,
            }],
        )
        .unwrap();
    let mut frames = Frames::new(device, &s.queue, 2).unwrap();
    let mut presenter = Presenter::on_surface(
        device,
        &s.instance,
        &s.surface,
        &frames,
        PresentConfig {
            usage: vk::ImageUsageFlags::empty(),
            ..config()
        },
    )
    .unwrap();
    let write = Scope::new(
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    let mut made: Option<(vk::Format, Pass, Pipeline)> = None;
    let mut asked = false;
    let mut drawn = 0;
    for size in [(64, 64), (64, 64), (0, 0), (48, 32), (48, 32), (80, 40)] {
        let frame = frames.begin().unwrap();
        let Some(acquired) = presenter
            .acquire(&frame, Extent::new(size.0, size.1))
            .unwrap()
        else {
            assert_eq!(size, (0, 0), "an image for a window with pixels");
            continue;
        };
        let (extent, format, output, _) = presenter.current().unwrap();
        #[expect(clippy::cast_precision_loss, reason = "a window's pixels fit an f32")]
        let (width, height) = (extent.width as f32, extent.height as f32);
        if !asked {
            // Said once, for the first chain, only if it isn't the first
            // output asked for.
            let change = presenter.take_output_change();
            assert_eq!(
                change.is_some(),
                output != Output::Sdr(Encoding::Unorm),
                "{change:?} for {output:?}"
            );
            asked = true;
        }
        assert_eq!(presenter.take_output_change(), None, "said once");
        if made.as_ref().is_none_or(|(f, ..)| *f != format) {
            let pass = Pass::new(device, &[Attachment::cleared(format)], None).unwrap();
            let pipeline = device
                .create_graphics_pipeline(
                    &pass,
                    &Graphics::new(layout, Shader::main(vert), Some(Shader::main(frag))),
                )
                .unwrap();
            made = Some((format, pass, pipeline));
        }
        let (_, pass, pipeline) = made.as_ref().unwrap();
        let target = Target::new(pass, &[acquired.view], None).unwrap();
        let mut rec = frame.record().unwrap();
        rec.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                acquired.image,
                Scope::NONE,
                write,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::ATTACHMENT_OPTIMAL,
            )],
            ..Barriers::default()
        });
        {
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.1, 0.1, 0.1, 1.0],
                },
            };
            let mut pass = rec.begin_pass(&target, &[clear]);
            pass.set_viewport(
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width,
                    height,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            pass.set_scissor(
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                }],
            );
            pass.bind_pipeline(*pipeline);
            pass.push_constants(
                layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &[[0.8f32, 0.3, 0.1, 1.0]],
            );
            pass.draw(3, 1, 0, 0);
        }
        rec.barrier(&Barriers {
            images: &[ImageBarrier::whole(
                acquired.image,
                write,
                Scope::NONE,
                vk::ImageLayout::ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            )],
            ..Barriers::default()
        });
        let rec = rec.finish().unwrap();
        frame
            .submit(
                &s.queue,
                [rec],
                &[(
                    acquired.wait,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )],
                &[acquired.signal],
            )
            .unwrap();
        presenter.present(&s.queue, acquired).unwrap();
        drop(target);
        drawn += 1;
    }
    assert_eq!(drawn, 5);
    drop(presenter);
    drop(made);
    drop(frames);
    device.wait_idle().unwrap();
    assert_no_errors();
}

/// The spin shader: one invocation counting steps into a buffer, keeping
/// its submission in flight meanwhile.
struct Spin {
    pipeline: Pipeline,
    layout: majestix_vk::PipelineLayout,
    set: majestix_vk::DescriptorSet,
    out: majestix_vk::Buffer,
}

impl Spin {
    fn new(device: &Device) -> Self {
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
        // SAFETY: glslc's output for Vulkan 1.0 (`tests/shaders`).
        let spirv = unsafe { Spirv::from_bytes(include_bytes!("shaders/spin.comp.spv")) };
        let module = device.create_shader(&spirv).unwrap();
        let pipeline = device
            .create_compute_pipeline(layout, Shader::main(module), None)
            .unwrap();
        let out = device
            .create_buffer(&BufferDesc::new(
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryUse::Device,
            ))
            .unwrap();
        let set = device
            .create_descriptor_set(set_layout, &[Write::new(0, Descriptor::buffer(out))])
            .unwrap();
        Self {
            pipeline,
            layout,
            set,
            out,
        }
    }

    /// A submission on `queue` spinning `iterations` steps.
    fn submit(&self, device: &Device, queue: &Queue, iterations: u32) -> majestix_vk::Submission {
        device
            .submit(queue, |rec| {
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
                Ok(())
            })
            .unwrap()
    }

    /// Steps that keep the GPU busy for about `target`.
    fn calibrate(&self, device: &Device, queue: &Queue, target: Duration) -> u32 {
        let mut iterations = 100_000u32;
        loop {
            let start = Instant::now();
            self.submit(device, queue, iterations)
                .wait(Duration::from_secs(60))
                .unwrap();
            let took = start.elapsed();
            if took >= target / 4 || iterations >= u32::MAX / 4 {
                let scale = target.as_secs_f64() / took.as_secs_f64().max(1e-6);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a step count"
                )]
                return (f64::from(iterations) * scale).min(f64::from(u32::MAX)) as u32;
            }
            iterations *= 4;
        }
    }
}

/// A resize while the queue is busy: with swapchain maintenance the new
/// swapchain comes without waiting for the queue (the old one goes by its
/// present fences); without, the presenter waits for its present queue,
/// never the whole device.
#[test]
fn a_resize_while_the_queue_is_busy() {
    for (wanted, maintained) in [(present::CAPABILITIES, true), (&[][..], false)] {
        let Some(s) = setup_with(wanted) else {
            return;
        };
        let mut frames = Frames::new(&s.device, &s.queue, 2).unwrap();
        let mut presenter =
            Presenter::on_surface(&s.device, &s.instance, &s.surface, &frames, config()).unwrap();
        if maintained && !presenter.has_maintenance() {
            eprintln!("no swapchain maintenance: skipped");
            continue;
        }
        assert_eq!(presenter.has_maintenance(), maintained);
        for _ in 0..3 {
            assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
        }
        let spin = Spin::new(&s.device);
        let steps = spin.calibrate(&s.device, &s.queue, Duration::from_millis(800));
        let busy = spin.submit(&s.device, &s.queue, steps);
        let made = presenter.recreations();
        // Checked before this frame's present, which a software WSI makes
        // on the host once the queue got to it.
        let mut done = None;
        assert!(frame_then(
            &s,
            &mut frames,
            &mut presenter,
            (96, 48),
            || {
                done = Some(busy.is_done().unwrap());
            }
        ));
        assert_eq!(presenter.recreations(), made + 1);
        let done = done.unwrap();
        if maintained {
            assert!(!done, "the resize waited for the queue");
        } else {
            assert!(done, "the old swapchain went before its presents were done");
        }
        busy.wait(Duration::from_secs(60)).unwrap();
        for _ in 0..3 {
            assert!(frame(&s, &mut frames, &mut presenter, (96, 48)));
        }
        drop(presenter);
        s.device.retire(spin.out);
        drop(frames);
        s.device.wait_idle().unwrap();
    }
    assert_no_errors();
}

/// An image acquired and dropped: with swapchain maintenance it goes back
/// to the swapchain, which stays; without, a new swapchain takes it back.
#[test]
fn a_dropped_image_goes_back() {
    for (wanted, maintained) in [(present::CAPABILITIES, true), (&[][..], false)] {
        let Some(s) = setup_with(wanted) else {
            return;
        };
        let mut frames = Frames::new(&s.device, &s.queue, 2).unwrap();
        let mut presenter =
            Presenter::on_surface(&s.device, &s.instance, &s.surface, &frames, config()).unwrap();
        if maintained && !presenter.has_maintenance() {
            eprintln!("no swapchain maintenance: skipped");
            continue;
        }
        for _ in 0..2 {
            assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
        }
        let made = presenter.recreations();
        // Acquired, nothing drawn, never presented.
        for _ in 0..3 {
            let f = frames.begin().unwrap();
            // Acquired, then let go of: dropped at the end of the statement.
            assert!(
                presenter
                    .acquire(&f, Extent::new(64, 64))
                    .unwrap()
                    .is_some()
            );
            let rec = f.record().unwrap().finish().unwrap();
            f.submit(&s.queue, [rec], &[], &[]).unwrap();
        }
        for _ in 0..4 {
            assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
        }
        if maintained {
            assert_eq!(presenter.recreations(), made, "released in place");
        } else {
            assert!(
                presenter.recreations() > made,
                "a new swapchain took it back"
            );
        }
        drop(presenter);
        drop(frames);
        s.device.wait_idle().unwrap();
    }
    assert_no_errors();
}

/// A new pacing switches the present mode in place where the swapchain
/// was made able to, else makes a new swapchain; frames go on either way.
#[test]
fn pacing_switches_the_present_mode() {
    for wanted in [present::CAPABILITIES, &[][..]] {
        let Some(s) = setup_with(wanted) else {
            return;
        };
        let mut frames = Frames::new(&s.device, &s.queue, 2).unwrap();
        let mut presenter =
            Presenter::on_surface(&s.device, &s.instance, &s.surface, &frames, config()).unwrap();
        for _ in 0..2 {
            assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
        }
        for pacing in [Pacing::Uncapped, Pacing::LowLatency, Pacing::Vsync] {
            let made = presenter.recreations();
            let in_place = presenter.set_pacing(pacing);
            for _ in 0..3 {
                assert!(frame(&s, &mut frames, &mut presenter, (64, 64)));
            }
            let now = presenter.current().unwrap().3;
            eprintln!("{pacing:?}: {now} (in place: {in_place})");
            if in_place {
                assert_eq!(presenter.recreations(), made, "{pacing:?}");
            } else {
                assert_eq!(presenter.recreations(), made + 1, "{pacing:?}");
            }
        }
        drop(presenter);
        drop(frames);
        s.device.wait_idle().unwrap();
    }
    assert_no_errors();
}
