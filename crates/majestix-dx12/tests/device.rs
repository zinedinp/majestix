//! What only this backend has: timestamps, messages, the rules it panics
//! or errs on.

#![cfg(windows)]

mod common;

use majestix_core::backend::{
    Barrier, Compute, Device as _, Frame as _, Frames as _, Graphics, Mapped as _, Recording as _,
    Shader, Submission as _,
};
use majestix_core::desc::{Access, BindingKind, BufferDesc, BufferUsage, Constant, LayoutEntry};
use majestix_dx12::numerobis::directx::Runtime;
use majestix_dx12::{Counts, Device, Dxil, Error, Frames, Source, Statistics, Timestamps};
use majestix_hlsl::Model;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn each(test: impl Fn(&Device)) {
    let Some((factory, adapters)) = common::adapters() else {
        println!("no DXGI: skipped");
        return;
    };
    for (name, adapter) in &adapters {
        for (route, options) in &common::ROUTES {
            println!("{name}, {route}");
            let device = Device::new(&factory, adapter, options).expect("a device");
            test(&device);
            device.wait_idle().expect("idle");
            assert_eq!(common::errors(&device), 0);
        }
    }
}

#[test]
fn timestamps_rise() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        let times = Timestamps::new(device, 2).expect("timestamps");
        assert!(device.timestamp_frequency().expect("a frequency") > 1000);
        let mut readback = device
            .create_readback::<u64>(&frames, 2, BufferUsage::COPY_DST)
            .expect("a readback ring");
        let busy = device
            .create_buffer(&BufferDesc::new(1 << 20, BufferUsage::COPY_DST))
            .expect("a buffer");
        {
            let frame = frames.begin().expect("a frame");
            let mut rec = frame.record().expect("a recording");
            rec.timestamp(&times, 0);
            rec.fill_buffer(busy, 0, 1 << 20, 1);
            rec.timestamp(&times, 1);
            let (to, at) = (readback.buffer(), readback.offset(frame.slot()));
            rec.resolve_timestamps(&times, (0, 2), to, at);
            rec.barrier(&[Barrier::buffer(to, Access::COPY_WRITE, Access::HOST_READ)]);
            // Used by the frame in flight, let go safely.
            drop(times);
            device.retire_buffer(busy);
            let recorded = rec.finish().expect("recorded");
            frame.submit(recorded).expect("submitted");
        }
        let frame = frames.begin().expect("the next frame");
        let read = readback.read(&frame);
        assert!(read[0] > 0 && read[0] < read[1], "{read:?}");
    });
}

#[test]
fn statistics_of_nothing_are_zero() {
    each(|device| {
        let software = device.adapter().info().software;
        let expected = if software {
            Runtime::Warp
        } else {
            Runtime::Microsoft
        };
        // Neither machine this runs on has a layer in between.
        assert_eq!(device.runtime(), expected);
        let mut frames = Frames::new(device, 1).expect("frames");
        let counts = Statistics::new(device, 2).expect("statistics");
        let times = Timestamps::new(device, 2).expect("timestamps");
        assert_eq!(times.fetched(), None);
        let frame = frames.begin().expect("a frame");
        let mut rec = frame.record().expect("a recording");
        rec.timestamp(&times, 0);
        for slot in 0..2 {
            rec.begin_statistics(&counts, slot);
            rec.end_statistics(&counts, slot);
        }
        rec.timestamp(&times, 1);
        rec.fetch_timestamps(&times, 2);
        rec.fetch_statistics(&counts, 2);
        let recorded = rec.finish().expect("recorded");
        frame.submit(recorded).expect("submitted");
        let _next = frames.begin().expect("the next frame");
        assert_eq!(counts.fetched(), Some(vec![Counts::default(); 2]));
        let ticks = times.fetched().expect("the times");
        assert!(ticks[0] > 0 && ticks[1] >= ticks[0]);
    });
}

/// Hands out a finished build and notes what it was asked for.
#[derive(Default)]
struct Asked(Mutex<Vec<Request>>);

type Request = (Vec<(u32, Constant)>, Model);

impl Source for Asked {
    fn build(&self, constants: &[(u32, Constant)], model: Model) -> majestix_hlsl::Result<Vec<u8>> {
        let mut asked = self.0.lock().expect("no panic");
        asked.push((constants.to_vec(), model));
        Ok(FILL.to_vec())
    }
}

const FILL: &[u8] = include_bytes!("../../majestix-conformance/shaders/directx12/fill.comp.dxil");

#[test]
fn a_source_builds_for_its_constants() {
    each(|device| {
        let layout = [LayoutEntry {
            binding: 0,
            kind: BindingKind::Storage,
        }];
        let make = |code: &Dxil, constants: &[(u32, Constant)]| {
            device.create_compute_pipeline(&Compute {
                shader: Shader::new(code).with_constants(constants),
                sets: &[&layout],
                push: 16,
            })
        };
        let source = Arc::new(Asked::default());
        let code = Dxil::from_source(source.clone());
        let constants = [(3, Constant::Uint(7))];
        device.retire_pipeline(make(&code, &constants).expect("a pipeline"));
        let asked = source.0.lock().expect("no panic");
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].0, constants);
        assert!([Model::FLOOR, Model::DRAW_PARAMETERS].contains(&asked[0].1));
        // DXIL made beforehand takes none.
        let finished = Dxil::new(FILL, None);
        assert!(make(&finished, &constants).is_err());
        device.retire_pipeline(make(&finished, &[]).expect("a pipeline"));
    });
}

#[test]
fn misuse_is_caught() {
    each(|device| {
        let mut frames = Frames::new(device, 1).expect("frames");
        assert!(matches!(Frames::new(device, 1), Err(Error::FramesTaken)));
        let buffer = device
            .create_buffer(&BufferDesc::new(64, BufferUsage::COPY_DST))
            .expect("a buffer");
        device.retire_buffer(buffer);
        let used = common::catch_quietly(|| {
            let frame = frames.begin().expect("a frame");
            let mut rec = frame.record().expect("a recording");
            rec.fill_buffer(buffer, 0, 64, 0);
        });
        assert!(used.is_err(), "a retired buffer is filled");
        // The frame called off leaves the ring usable.
        let frame = frames.begin().expect("a frame");
        let rec = frame.record().expect("a recording");
        let recorded = rec.finish().expect("recorded");
        frame.submit(recorded).expect("submitted");
        let garbage = Dxil::new(b"not DXIL", None);
        let bad = device.create_graphics_pipeline(&Graphics::new(Shader::new(&garbage), None));
        assert!(bad.is_err());
        // A submission called off by its recorder.
        let called_off = device.submit(&[], |_| Err(Error::Invalid("called off")));
        assert!(called_off.is_err());
        let done = device.submit(&[], |_| Ok(())).expect("submitted");
        assert!(done.wait(Duration::MAX).expect("waited"));
    });
}
