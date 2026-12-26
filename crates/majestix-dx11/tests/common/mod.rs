//! Devices to test on: the card and WARP, Windows' own rasterizer.

#![allow(dead_code, reason = "each test binary uses its part")]

use majestix_dx11::{Adapter, Device, Factory, Options};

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

/// With every path, then as Direct3D 11.0 ran.
pub const ROUTES: [(&str, Options); 2] = [
    (
        "fast",
        Options {
            fast: true,
            debug: true,
        },
    ),
    (
        "floor",
        Options {
            fast: false,
            debug: true,
        },
    ),
];

/// Prints what the debug layer said; how many errors that were.
pub fn errors(device: &Device) -> usize {
    let messages = device.messages();
    let errors = messages.iter().filter(|m| m.error);
    for m in errors.clone().take(10) {
        println!("  debug layer, {}: {}", m.id, m.text);
    }
    errors.count()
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
