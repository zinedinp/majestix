//! The presenting path without a window: a headless surface
//! (`VK_EXT_headless_surface`, Mesa's drivers among others), cleared and
//! presented frame after frame through resizes and a minimized window, a
//! presenter dropped and made again on the same surface while the frames
//! live, and the surface let go before the device. Skipped where no GPU
//! presents to a headless surface.

use majestix_vk::ash::vk;
use majestix_vk::numerobis::vulkan::swapchain::{Encoding, Extent, Output};
use majestix_vk::sync::barrier::{ImageBarrier, Scope};
use majestix_vk::{
    Barriers, Device, Frames, Instance, InstanceDesc, PresentConfig, Presenter, Queue, Surface,
};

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

fn setup() -> Option<Setup> {
    let instance = Instance::new(InstanceDesc {
        headless: true,
        validation: true,
        ..InstanceDesc::default()
    })
    .ok()?;
    let Ok(surface) = instance.headless_surface() else {
        eprintln!("no VK_EXT_headless_surface: skipped");
        return None;
    };
    let gpus = instance.gpus(&[], &[], Some(&surface)).ok()?;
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
    let frame = frames.begin().unwrap();
    let Some(acquired) = presenter
        .acquire(&frame, Extent::new(size.0, size.1))
        .unwrap()
    else {
        return false;
    };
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
    let Some(s) = setup() else {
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
}
