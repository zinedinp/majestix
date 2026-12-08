//! The bring-up on a real driver: an instance under the validation layer
//! where installed, every GPU probed and ranked by numerobis, a device on
//! the first, a frame recorded and submitted on it; the handles dropped
//! with the instance first. Without a Vulkan loader the test passes.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use majestix_vk::numerobis::vulkan::{Capability, rank};
use majestix_vk::{Error, Frames, Instance, InstanceDesc, Severity};

#[test]
fn an_instance_brings_a_device_up() {
    let errors = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&errors);
    let made = Instance::new(InstanceDesc {
        validation: true,
        sync_validation: true,
        on_message: Some(Box::new(move |severity, text| {
            if severity == Severity::Error {
                counted.fetch_add(1, Ordering::SeqCst);
            }
            eprintln!("{severity:?}: {text}");
        })),
        ..InstanceDesc::default()
    });
    let instance = match made {
        Ok(i) => i,
        Err(Error::NoLoader) => {
            eprintln!("no Vulkan loader: skipped");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    eprintln!(
        "Vulkan {} (loader {}), validation {}",
        instance.api(),
        instance.loader_version(),
        instance.validated()
    );
    let gpus = instance
        .gpus(&[Capability::MultiDrawIndirect], &[], None)
        .expect("the GPUs");
    assert!(!gpus.is_empty(), "a loader with no GPU");
    for gpu in &gpus {
        let info = gpu.info().expect("the probe reads the properties");
        eprintln!("  {} (usable {})", info.name, gpu.usable());
    }
    let plans: Vec<_> = gpus.iter().map(|g| g.plan.clone()).collect();
    let first = rank(&plans, &[])
        .into_iter()
        .find(|&i| gpus[i].usable())
        .expect("a usable GPU");
    let gpu = &gpus[first];
    let family = gpu.family.expect("usable");
    let device = instance
        .create_device(gpu, &[(family, 1)])
        .expect("a device");
    let queue = device.queue(family, 0).expect("its queue");
    // The instance goes first: the device keeps it alive.
    drop(instance);
    let mut frames = Frames::new(&device, &queue, 1).expect("frames");
    let frame = frames.begin().expect("a frame");
    let rec = frame.record().expect("a recording");
    let done = rec.finish().expect("recorded");
    frame.submit(&queue, [done], &[], &[]).expect("submitted");
    device.wait_idle().expect("idle");
    drop(frames);
    drop(queue);
    drop(device);
    assert_eq!(errors.load(Ordering::SeqCst), 0, "validation errors");
}
