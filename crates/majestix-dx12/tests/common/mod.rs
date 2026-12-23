//! Devices to test on: the card and WARP, Windows' own rasterizer.

#![allow(dead_code, reason = "each test binary uses its part")]

use majestix_dx12::{Adapter, Device, Factory, Options, WANTED};

/// The adapters there are, by name: the first of the hardware and WARP.
pub fn adapters() -> Option<(Factory, Vec<(&'static str, Adapter)>)> {
    let factory = Factory::new(true).or_else(|_| Factory::new(false)).ok()?;
    let card = factory
        .adapters()
        .into_iter()
        .find(|a| !a.info().software)
        .map(|a| ("hardware", a));
    let warp = factory.warp().ok().map(|a| ("WARP", a));
    let all = card.into_iter().chain(warp).collect();
    Some((factory, all))
}

/// With every path, then as the floor of feature level `11_0`.
pub const ROUTES: [(&str, Options<'static>); 2] = [
    (
        "fast",
        Options {
            wanted: WANTED,
            debug: true,
            gpu_validation: false,
        },
    ),
    (
        "floor",
        Options {
            wanted: &[],
            debug: true,
            gpu_validation: false,
        },
    ),
];

/// Prints what the debug layer said; how many errors that were.
pub fn errors(device: &Device) -> u32 {
    let mut count = 0;
    for m in device.messages() {
        // `TextureUsage::GENERAL` without enhanced barriers, as the crate
        // documents.
        let known = !device.has_enhanced_barriers()
            && (m.id == 538
                && m.text.contains("UNORDERED_ACCESS) of resource")
                && m.text.contains("invalid for use as a NON_PIXEL_SHADER")
                || m.id == 1358 && m.text.contains("LAYOUT_UNORDERED_ACCESS"));
        if m.error && !known {
            count += 1;
            if count <= 10 {
                println!("  debug layer, {}: {}", m.id, m.text);
            }
        }
    }
    count
}

thread_local! {
    /// This thread is in [`catch_quietly`].
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f`'s panic caught, without its message: a check that a misuse panics
/// reads as one, not as a failure.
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
