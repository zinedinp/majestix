#![allow(dead_code, reason = "each test binary uses part of it")]

//! GL devices for the GPU tests: a hidden window and a core context per
//! version asked for, each current while its cases run. Without a GL
//! driver the run says so and passes.

use std::ffi::CString;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};

use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, GlProfile, Version};
use glutin::display::{Display, GetGlDisplay};
use glutin::prelude::*;
use glutin::surface::{SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use majestix_gl::Device;
use majestix_gl::numerobis::gl::Capability;
use raw_window_handle::HasWindowHandle;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

/// High-severity debug messages (GL errors) so far, where the context has
/// debug output: a case that adds to them fails.
pub static GL_ERRORS: AtomicUsize = AtomicUsize::new(0);

/// A context to run on.
#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub major: u8,
    pub minor: u8,
    /// Only the floor's capabilities, whatever the driver offers.
    pub floor: bool,
}

/// GL 4.6, 3.3, and 3.3 with the floor's capabilities only.
pub const ALL: [Context; 3] = [
    Context {
        major: 4,
        minor: 6,
        floor: false,
    },
    Context {
        major: 3,
        minor: 3,
        floor: false,
    },
    Context {
        major: 3,
        minor: 3,
        floor: true,
    },
];

/// Runs `each` with a device on every context of `contexts` the driver
/// makes, and the line that names it. Once per process: it owns the event
/// loop.
pub fn on_contexts(contexts: &[Context], each: impl FnMut(&Device, &str)) {
    let event_loop = EventLoop::new().expect("an event loop");
    let mut app = App {
        contexts: contexts.to_vec(),
        each: Box::new(each),
        done: false,
    };
    event_loop.run_app(&mut app).expect("the event loop");
}

/// What runs on each device.
type Each<'a> = Box<dyn FnMut(&Device, &str) + 'a>;

struct App<'a> {
    contexts: Vec<Context>,
    each: Each<'a>,
    done: bool,
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.done {
            return;
        }
        self.done = true;
        let attrs = Window::default_attributes().with_visible(false);
        let built = DisplayBuilder::new()
            .with_window_attributes(Some(attrs))
            .build(event_loop, ConfigTemplateBuilder::new(), |mut c| {
                c.next().expect("a config")
            });
        let Ok((Some(window), config)) = built else {
            println!("no GL display or window here: skipped");
            event_loop.exit();
            return;
        };
        let display = config.display();
        let raw = window.window_handle().expect("a window handle").as_raw();
        let size = window.inner_size();
        let surface_attrs = SurfaceAttributesBuilder::<WindowSurface>::new().build(
            raw,
            NonZeroU32::new(size.width.max(1)).expect("nonzero"),
            NonZeroU32::new(size.height.max(1)).expect("nonzero"),
        );
        // SAFETY: the window outlives the surface.
        let surface = unsafe { display.create_window_surface(&config, &surface_attrs) }
            .expect("a window surface");
        for c in self.contexts.clone() {
            let ctx_attrs = ContextAttributesBuilder::new()
                .with_profile(GlProfile::Core)
                .with_context_api(ContextApi::OpenGl(Some(Version::new(c.major, c.minor))))
                .build(Some(raw));
            // SAFETY: a context for this display's config.
            let Ok(context) = (unsafe { display.create_context(&config, &ctx_attrs) }) else {
                println!("GL {}.{} core: no context, skipped", c.major, c.minor);
                continue;
            };
            let current = context.make_current(&surface).expect("current");
            self.run(c, &display);
            drop(current);
        }
        drop(window);
        event_loop.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
}

impl App<'_> {
    fn run(&mut self, c: Context, display: &Display) {
        let only = if c.floor { &[][..] } else { Capability::ALL };
        // SAFETY: the context was just made current on this thread and
        // stays so until the device drops at the end of this function.
        let device = unsafe {
            Device::with_capabilities(
                |name| {
                    let name = CString::from(name);
                    display.get_proc_address(&name)
                },
                only,
            )
        };
        let mut device = match device {
            Ok(d) => d,
            Err(e) => {
                println!("GL {}.{}: {e}", c.major, c.minor);
                return;
            }
        };
        device.set_debug_callback(|severity, text| {
            if severity == majestix_gl::Severity::High {
                GL_ERRORS.fetch_add(1, Ordering::SeqCst);
                println!("        GL error: {text}");
            }
        });
        let floor = if c.floor { ", floor only" } else { "" };
        let plan = device.plan();
        let name = format!(
            "{}{floor}: {}",
            plan.offer.info.version,
            plan.offer.identity.vendor.name().unwrap_or("?")
        );
        (self.each)(&device, &name);
    }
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
