//! A hidden window's swap chain: frames drawn, read back and shown, other
//! sizes and pacings between them.

#![cfg(windows)]

mod common;

use majestix_core::backend::{
    Acquired as _, Barrier, Device as _, Frame as _, Frames as _, Mapped as _, Pacing,
    Presenter as _, Recording as _, Texture as _,
};
use majestix_core::desc::{
    Access, BufferUsage, ClearValue, Extent, Filter, Region, TextureDesc, TextureUsage,
};
use majestix_dx11::numerobis::present::{Encoding, Output};
use majestix_dx11::{
    Adapter, Device, Factory, Frames, Options, Presenter, Recording, Texture, Window,
};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
};
use windows::core::w;

/// A hidden window of a class Windows has.
struct Hidden(HWND);

impl Hidden {
    fn new() -> Self {
        // SAFETY: a plain call with a class every process has.
        let made = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("majestix-dx11"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                320,
                240,
                None,
                None,
                None,
                None,
            )
        };
        Self(made.expect("a window"))
    }
}

impl Drop for Hidden {
    fn drop(&mut self) {
        // SAFETY: this thread's window, whose presenter is gone.
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

/// `texture`, scaled to half its size and ready to copy.
fn halved(device: &Device, rec: &mut Recording<'_>, texture: Texture) -> Texture {
    let size = texture.extent();
    let half = Extent::new(size.width / 2, size.height / 2);
    let small = device
        .create_texture(&TextureDesc::d2(
            texture.format(),
            half.width,
            half.height,
            TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ))
        .expect("a texture");
    rec.barrier(&[Barrier::texture(small, Access::NONE, Access::COPY_WRITE)]);
    let (from, to) = (Region::whole(size), Region::whole(half));
    rec.blit_texture(texture, from, small, to, Filter::Linear);
    rec.barrier(&[Barrier::texture(
        small,
        Access::COPY_WRITE,
        Access::COPY_READ,
    )]);
    small
}

fn show(factory: &Factory, adapter: &Adapter, options: &Options, encoding: Encoding) {
    let device = Device::new(factory, adapter, options).expect("a device");
    let hidden = Hidden::new();
    let mut frames = Frames::new(&device, 2).expect("frames");
    let window = Window {
        hwnd: hidden.0.0 as isize,
        outputs: &[Output::Sdr(encoding)],
        pacing: Pacing::Uncapped,
        frames: 2,
    };
    // SAFETY: a live window of this thread, which outlives the presenter
    // (declared after it) and which nothing else presents to.
    let mut presenter = unsafe { Presenter::new(&device, factory, &window) }.expect("a presenter");
    let mut readback = device
        .create_readback::<[u8; 4]>(&frames, 64, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let mut expected = [None; 2];
    for n in 0..24u8 {
        match n {
            8 => assert!(presenter.set_pacing(Pacing::Vsync).expect("a pacing")),
            12 => presenter.invalidate(),
            16 => assert!(presenter.set_pacing(Pacing::LowLatency).expect("a pacing")),
            _ => {}
        }
        let size = if (6..14).contains(&n) {
            Extent::new(200, 100)
        } else {
            Extent::new(320, 240)
        };
        let frame = frames.begin().expect("a frame");
        let slot = frame.slot();
        if let Some(want) = expected[slot.index as usize] {
            assert!(
                readback.read(&frame).iter().all(|&t| t == want),
                "frame {n}"
            );
        }
        let empty = presenter.acquire(&frame, Extent::new(0, 0));
        assert!(empty.expect("minimized").is_none());
        let image = presenter
            .acquire(&frame, size)
            .expect("acquired")
            .expect("an image");
        assert_eq!(image.extent(), size);
        assert!(presenter.textures().contains(&image.texture()));
        let on = [n & 1, n >> 1 & 1, n >> 2 & 1];
        let texel = on.map(|b| b * 255);
        expected[slot.index as usize] = Some(match presenter.output() {
            // 8 bits in this order, or blue first: grey is the same.
            _ if on[0] == on[2] => [texel[0], texel[1], texel[2], 255],
            _ => [255, texel[1], 255, 255],
        });
        let color = if on[0] == on[2] { on } else { [1, on[1], 1] };
        let color = [color[0], color[1], color[2], 1].map(f32::from);
        let mut rec = frame.record().expect("a recording");
        let texture = image.texture();
        rec.barrier(&[Barrier::texture(texture, Access::NONE, Access::COPY_WRITE)]);
        rec.clear_texture(texture, ClearValue::Color(color));
        rec.barrier(&[Barrier::texture(
            texture,
            Access::COPY_WRITE,
            Access::COPY_READ,
        )]);
        let part = Region {
            x: 17,
            y: 5,
            ..Region::whole(Extent::new(8, 8))
        };
        // Every other frame scaled first, as a blurred menu reads it.
        let small = (n % 2 == 0).then(|| halved(&device, &mut rec, texture));
        let read = small.unwrap_or(texture);
        rec.copy_texture_to_buffer(read, part, readback.buffer(), readback.offset(slot));
        rec.barrier(&[
            Barrier::texture(texture, Access::COPY_READ, Access::PRESENT),
            Barrier::buffer(readback.buffer(), Access::COPY_WRITE, Access::HOST_READ),
        ]);
        let recorded = rec.finish().expect("recorded");
        presenter
            .present(frame, recorded, image)
            .expect("presented");
        if let Some(small) = small {
            device.retire_texture(small);
        }
    }
    drop(presenter);
    drop(readback);
    drop(frames);
    device.wait_idle().expect("idle");
    assert_eq!(common::errors(&device), 0);
}

#[test]
fn frames_are_shown_at_every_size() {
    let Some((factory, adapters)) = common::adapters() else {
        println!("no DXGI: skipped");
        return;
    };
    for (name, adapter) in &adapters {
        for (route, options) in &common::ROUTES {
            for encoding in [Encoding::Srgb, Encoding::Unorm] {
                println!("{name}, {route}, {encoding:?}");
                show(&factory, adapter, options, encoding);
            }
        }
    }
}
