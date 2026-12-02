//! The layer on a real driver: a hidden window, a GL 4.6 core and a 3.3
//! core context, every case on each. Without a GL driver the run says so
//! and passes.

use std::ffi::CString;
use std::num::NonZeroU32;
use std::panic::{AssertUnwindSafe, catch_unwind};

use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, GlProfile, Version};
use glutin::display::{Display, GetGlDisplay};
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, WindowSurface};
use glutin_winit::DisplayBuilder;
use majestix_gl::desc::{
    Access, BindingKind, BufferCopy, BufferUsage, Cull, Format, FrontFace, IndexType,
    LayoutEntry, Load, Memory, Rate, Region, SamplerDesc, Store, TextureUsage, Transition,
    VertexAttribute, VertexBinding,
};
use majestix_gl::numerobis::gl::Capability;
use majestix_gl::{
    BindSet, BufferDesc, Compute, Device, Frames, Graphics, Mapped, PassDesc, Resource, Target,
    Texture, TextureDesc,
};
use raw_window_handle::HasWindowHandle;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const SIZE: u32 = 8;

/// A full-screen triangle (Vulkan NDC, y down) in the colour of the push
/// constants.
const FLAT_VS: &str = "#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}";
const FLAT_FS: &str = "#version 330 core
layout(std140) uniform _push { vec4 color; };
out vec4 o;
void main() { o = color; }";

/// The triangle in `pos`, as given.
const POS_VS: &str = "#version 330 core
layout(location = 0) in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }";

/// Per-instance colours through `SPIRV_Cross_BaseInstance` and an
/// instanced attribute.
const INSTANCE_VS: &str = "#version 330 core
layout(location = 0) in vec2 pos;
layout(location = 1) in vec4 tint;
uniform int SPIRV_Cross_BaseInstance;
flat out vec4 color;
flat out int instance;
void main() {
    gl_Position = vec4(pos, 0.0, 1.0);
    color = tint;
    instance = gl_InstanceID + SPIRV_Cross_BaseInstance;
}";
const INSTANCE_FS: &str = "#version 330 core
flat in vec4 color;
flat in int instance;
out vec4 o;
void main() { o = vec4(color.rgb, float(instance) / 255.0); }";

/// A texture times a uniform.
const SAMPLE_FS: &str = "#version 330 core
uniform sampler2D _s0_b0;
layout(std140) uniform _s0_b1 { vec4 scale; };
out vec4 o;
void main() { o = texelFetch(_s0_b0, ivec2(gl_FragCoord.xy) / 4, 0) * scale; }";

const FILL_CS: &str = "#version 430 core
layout(local_size_x = 64) in;
layout(std430) buffer _s0_b0 { uint data[]; };
void main() { data[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 2u; }";

/// A case's name and body.
type Case = (&'static str, fn(&Device));

struct Harness {
    version: (u8, u8),
    /// Only the floor's capabilities, whatever the driver offers.
    floor: bool,
    failed: u32,
    ran: u32,
}

fn main() {
    let event_loop = EventLoop::new().expect("an event loop");
    let mut app = App {
        harnesses: vec![
            Harness { version: (4, 6), floor: false, failed: 0, ran: 0 },
            Harness { version: (3, 3), floor: false, failed: 0, ran: 0 },
            Harness { version: (3, 3), floor: true, failed: 0, ran: 0 },
        ],
        done: false,
    };
    event_loop.run_app(&mut app).expect("the event loop");
    let failed: u32 = app.harnesses.iter().map(|h| h.failed).sum();
    let ran: u32 = app.harnesses.iter().map(|h| h.ran).sum();
    println!("\n{ran} cases, {failed} failed");
    if failed > 0 {
        std::process::exit(1);
    }
}

struct App {
    harnesses: Vec<Harness>,
    done: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.done {
            return;
        }
        self.done = true;
        let attrs = Window::default_attributes().with_visible(false);
        let built = DisplayBuilder::new()
            .with_window_attributes(Some(attrs))
            .build(event_loop, ConfigTemplateBuilder::new(), |mut c| c.next().expect("a config"));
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
        for h in &mut self.harnesses {
            let (major, minor) = h.version;
            let ctx_attrs = ContextAttributesBuilder::new()
                .with_profile(GlProfile::Core)
                .with_context_api(ContextApi::OpenGl(Some(Version::new(major, minor))))
                .build(Some(raw));
            // SAFETY: a context for this display's config.
            let Ok(context) = (unsafe { display.create_context(&config, &ctx_attrs) }) else {
                println!("GL {major}.{minor} core: no context, skipped");
                continue;
            };
            let current = context.make_current(&surface).expect("current");
            run(h, &display, &surface);
            drop(current);
        }
        drop(window);
        event_loop.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
}

fn run(h: &mut Harness, display: &Display, _surface: &Surface<WindowSurface>) {
    // SAFETY: the context was just made current on this thread and stays
    // so until the device drops at the end of this function.
    let only = if h.floor { &[][..] } else { Capability::ALL };
    let device = unsafe {
        Device::with_capabilities(
            |name| {
                let name = CString::from(name);
                display.get_proc_address(&name)
            },
            only,
        )
    };
    let device = match device {
        Ok(d) => d,
        Err(e) => {
            println!("GL {}.{}: {e}", h.version.0, h.version.1);
            return;
        }
    };
    let floor = if h.floor { ", floor only" } else { "" };
    let plan = device.plan();
    println!("\n== {}{floor}: {} ==", plan.offer.info.version, plan.offer.identity.vendor.name().unwrap_or("?"));
    let cases: [Case; 9] = [
        ("rows lie as in Vulkan", rows_lie_as_in_vulkan),
        ("winding follows Vulkan", winding_follows_vulkan),
        ("sets bind by name", sets_bind_by_name),
        ("instances and vertex offsets", instances_and_vertex_offsets),
        ("mapped rings per frame", mapped_rings_per_frame),
        ("copies and fills", copies_and_fills),
        ("compute writes storage", compute_writes_storage),
        ("indirect draws", indirect_draws),
        ("stale handles panic", stale_handles_panic),
    ];
    for (name, case) in cases {
        h.ran += 1;
        let ok = catch_unwind(AssertUnwindSafe(|| case(&device))).is_ok();
        println!("  {} {name}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            h.failed += 1;
        }
    }
}

fn color_target(device: &Device) -> (Texture, Target) {
    let texture = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            SIZE,
            SIZE,
            TextureUsage::COLOR_TARGET | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .expect("a texture");
    let target = device.create_target(&[texture.into()], None).expect("a target");
    (texture, target)
}

fn read(device: &Device, texture: Texture) -> Vec<[u8; 4]> {
    let mut bytes = vec![0u8; (SIZE * SIZE * 4) as usize];
    device.read_texture(texture, Region::whole(texture.extent()), &mut bytes);
    bytes.as_chunks::<4>().0.to_vec()
}

fn vertices(device: &Device, data: &[f32]) -> majestix_gl::Buffer {
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_ne_bytes()).collect();
    let buffer = device
        .create_buffer(&BufferDesc {
            size: bytes.len() as u64,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: Memory::Device,
        })
        .expect("a buffer");
    device.write_buffer(buffer, 0, &bytes);
    buffer
}

const CLEAR: (Load, Store) = (Load::ClearColor([0.0, 0.0, 0.0, 0.0]), Store::Keep);

/// One frame that runs `body` in a pass on `target`.
fn frame_pass(device: &Device, target: &Target, body: impl FnOnce(&mut majestix_gl::InPass<'_, '_>)) {
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    {
        let mut pass = rec.begin_pass(target, &PassDesc { colors: &[CLEAR], depth: None });
        body(&mut pass);
    }
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
}

fn rows_lie_as_in_vulkan(device: &Device) {
    let (texture, target) = color_target(device);
    // The top half in Vulkan's NDC: y from -1 to 0.
    let quad = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 0.0]);
    let binding = [VertexBinding { binding: 0, stride: 8, rate: Rate::Vertex }];
    let attribute = [VertexAttribute { location: 0, binding: 0, format: Format::Rg32Sfloat, offset: 0 }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &binding,
            vertex_attributes: &attribute,
            colors: &colors,
            ..Graphics::new(POS_VS, Some(FLAT_FS))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(quad, 0)]);
        pass.push_constants(0, &[1.0f32, 0.0, 0.0, 1.0]);
        pass.draw(3, 1, 0, 0);
    });
    let px = read(device, texture);
    assert_eq!(px[0], [255, 0, 0, 255], "row 0 is the top");
    assert_eq!(px[(SIZE * (SIZE - 1)) as usize], [0, 0, 0, 0], "the last row is the bottom");
    device.retire(pipeline);
    device.retire(quad);
    device.retire(target);
    device.retire(texture);
}

fn winding_follows_vulkan(device: &Device) {
    let (texture, target) = color_target(device);
    // Top-left, top-right, bottom-left: clockwise on a y-down screen.
    let tri = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
    let binding = [VertexBinding { binding: 0, stride: 8, rate: Rate::Vertex }];
    let attribute = [VertexAttribute { location: 0, binding: 0, format: Format::Rg32Sfloat, offset: 0 }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    for (front, drawn) in [(FrontFace::CounterClockwise, false), (FrontFace::Clockwise, true)] {
        let pipeline = device
            .create_graphics_pipeline(&Graphics {
                vertex_bindings: &binding,
                vertex_attributes: &attribute,
                colors: &colors,
                cull: Cull::Back,
                front_face: front,
                ..Graphics::new(POS_VS, Some(FLAT_FS))
            })
            .expect("a pipeline");
        frame_pass(device, &target, |pass| {
            pass.bind_pipeline(pipeline);
            pass.bind_vertex_buffers(0, &[(tri, 0)]);
            pass.push_constants(0, &[0.0f32, 1.0, 0.0, 1.0]);
            pass.draw(3, 1, 0, 0);
        });
        let hit = read(device, texture)[0] == [0, 255, 0, 255];
        assert_eq!(hit, drawn, "front face {front:?}");
        device.retire(pipeline);
    }
    device.retire(tri);
    device.retire(target);
    device.retire(texture);
}

fn sets_bind_by_name(device: &Device) {
    let (texture, target) = color_target(device);
    let source = device
        .create_texture(&TextureDesc::d2(
            Format::Rgba8Unorm,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .expect("a texture");
    let texels: [u8; 16] = [200, 0, 0, 255, 0, 200, 0, 255, 0, 0, 200, 255, 200, 200, 200, 255];
    device.write_texture(source, Region::whole(source.extent()), &texels);
    let sampler = device.create_sampler(&SamplerDesc::default()).expect("a sampler");
    let uniform = device
        .create_buffer(&BufferDesc {
            size: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            memory: Memory::Device,
        })
        .expect("a buffer");
    device.write_buffer(uniform, 0, &bytes_of(&[0.5f32, 1.0, 1.0, 1.0]));
    let layout = [
        LayoutEntry { binding: 0, kind: BindingKind::SampledTexture },
        LayoutEntry { binding: 1, kind: BindingKind::Uniform },
    ];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(FLAT_VS, Some(SAMPLE_FS))
        })
        .expect("a pipeline");
    let set = BindSet::new(&[
        (0, Resource::Sampled { texture: source, sampler }),
        (1, Resource::Uniform { buffer: uniform, offset: 0, size: 16 }),
    ]);
    frame_pass(device, &target, |pass| {
        // Bound before the pipeline: it goes to the pipeline's slots.
        pass.bind_set(0, &set, &[]);
        pass.bind_pipeline(pipeline);
        pass.draw(3, 1, 0, 0);
    });
    let px = read(device, texture);
    // Texel (0, 0) halved in red; texel (1, 1) in the bottom right.
    assert_eq!(px[0], [100, 0, 0, 255]);
    assert_eq!(px[(SIZE * SIZE - 1) as usize], [100, 200, 200, 255]);
    device.retire(pipeline);
    device.retire(uniform);
    device.retire(sampler);
    device.retire(source);
    device.retire(target);
    device.retire(texture);
}

fn instances_and_vertex_offsets(device: &Device) {
    let (texture, target) = color_target(device);
    // Two triangles' worth: the second (from vertex 3) covers the screen.
    let tri = vertices(device, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
    let tints = vertices(device, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    let indices = device
        .create_buffer(&BufferDesc {
            size: 8,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            memory: Memory::Device,
        })
        .expect("a buffer");
    device.write_buffer(indices, 0, &bytes_of(&[0u16, 1, 2, 0]));
    let bindings = [
        VertexBinding { binding: 0, stride: 8, rate: Rate::Vertex },
        VertexBinding { binding: 1, stride: 16, rate: Rate::Instance },
    ];
    let attributes = [
        VertexAttribute { location: 0, binding: 0, format: Format::Rg32Sfloat, offset: 0 },
        VertexAttribute { location: 1, binding: 1, format: Format::Rgba32Sfloat, offset: 0 },
    ];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &bindings,
            vertex_attributes: &attributes,
            colors: &colors,
            ..Graphics::new(INSTANCE_VS, Some(INSTANCE_FS))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(tri, 0), (tints, 0)]);
        pass.bind_index_buffer(indices, 0, IndexType::U16);
        // Vertex offset 3, first instance 1: the blue tint, instance 1.
        pass.draw_indexed(3, 1, 0, 3, 1);
    });
    let px = read(device, texture);
    assert_eq!(px[0], [0, 0, 255, 1], "tint and instance of instance 1");
    device.retire(pipeline);
    device.retire(tri);
    device.retire(tints);
    device.retire(indices);
    device.retire(target);
    device.retire(texture);
}

fn mapped_rings_per_frame(device: &Device) {
    let mut frames = Frames::new(device, 2);
    let mut ring: Mapped<u32> =
        Mapped::new(device, &frames, 4, BufferUsage::COPY_SRC | BufferUsage::UNIFORM).expect("a ring");
    let out = device
        .create_buffer(&BufferDesc {
            size: 16 * 4,
            usage: BufferUsage::COPY_DST,
            memory: Memory::Readback,
        })
        .expect("a buffer");
    for n in 0..4u32 {
        let frame = frames.begin().expect("a frame");
        ring.write(&frame).copy_from_slice(&[n, n + 1, n + 2, n + 3]);
        let mut rec = frame.record();
        let src = ring.offset(frame.slot());
        rec.copy_buffer(
            ring.buffer(),
            out,
            &[BufferCopy { src_offset: src, dst_offset: u64::from(n) * 16, size: 16 }],
        );
        let done = rec.finish().expect("recorded");
        frame.submit(done).expect("submitted");
    }
    frames.wait_idle().expect("idle");
    let mut back = [0u8; 64];
    device.read_buffer(out, 0, &mut back);
    let words: Vec<u32> = back.as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect();
    let want: Vec<u32> = (0..4).flat_map(|n| [n, n + 1, n + 2, n + 3]).collect();
    assert_eq!(words, want);
    println!("        (ring persistent: {})", ring.is_persistent());
    device.retire(out);
}

fn copies_and_fills(device: &Device) {
    let desc = BufferDesc {
        size: 64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: Memory::Device,
    };
    let a = device.create_buffer(&desc).expect("a buffer");
    let b = device.create_buffer(&desc).expect("a buffer");
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    rec.fill_buffer(a, 0, 64, 0xAABB_CCDD);
    rec.update_buffer(a, 8, &[7u32, 8]);
    rec.copy_buffer(a, b, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 64 }]);
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
    let mut back = [0u8; 16];
    device.read_buffer(b, 0, &mut back);
    assert_eq!(&back[..4], &0xAABB_CCDDu32.to_ne_bytes());
    assert_eq!(&back[8..12], &7u32.to_ne_bytes());
    device.retire(a);
    device.retire(b);
}

fn compute_writes_storage(device: &Device) {
    if !device.has(Capability::ComputeShader) || !device.has(Capability::StorageBuffer) {
        println!("        (no compute here)");
        return;
    }
    let buffer = device
        .create_buffer(&BufferDesc {
            size: 256 * 4,
            usage: BufferUsage::STORAGE,
            memory: Memory::Readback,
        })
        .expect("a buffer");
    let layout = [LayoutEntry { binding: 0, kind: BindingKind::Storage }];
    let pipeline = device
        .create_compute_pipeline(&Compute { source: FILL_CS, sets: &[&layout] })
        .expect("a pipeline");
    let set = BindSet::new(&[(0, Resource::Storage { buffer, offset: 0, size: 256 * 4 })]);
    let mut frames = Frames::new(device, 1);
    let frame = frames.begin().expect("a frame");
    let mut rec = frame.record();
    rec.bind_compute_pipeline(pipeline);
    rec.bind_set(0, &set, &[]);
    rec.dispatch(4, 1, 1);
    rec.barrier(&[Transition::new(Access::STORAGE_WRITE, Access::HOST_READ)]);
    let done = rec.finish().expect("recorded");
    frame.submit(done).expect("submitted");
    frames.wait_idle().expect("idle");
    let mut back = vec![0u8; 256 * 4];
    device.read_buffer(buffer, 0, &mut back);
    let last = u32::from_ne_bytes([back[1020], back[1021], back[1022], back[1023]]);
    assert_eq!(last, 255 * 2);
    device.retire(pipeline);
    device.retire(buffer);
}

fn indirect_draws(device: &Device) {
    if !device.has(Capability::DrawIndirect) {
        println!("        (no indirect draws here)");
        return;
    }
    let (texture, target) = color_target(device);
    let quad = vertices(device, &[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
    // Two commands: an empty one, then the triangle.
    let commands: [u32; 8] = [0, 1, 0, 0, 3, 1, 0, 0];
    let indirect = device
        .create_buffer(&BufferDesc {
            size: 32,
            usage: BufferUsage::INDIRECT | BufferUsage::COPY_DST,
            memory: Memory::Device,
        })
        .expect("a buffer");
    device.write_buffer(indirect, 0, &bytes_of(&commands));
    let binding = [VertexBinding { binding: 0, stride: 8, rate: Rate::Vertex }];
    let attribute = [VertexAttribute { location: 0, binding: 0, format: Format::Rg32Sfloat, offset: 0 }];
    let colors = [majestix_gl::desc::ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            vertex_bindings: &binding,
            vertex_attributes: &attribute,
            colors: &colors,
            ..Graphics::new(POS_VS, Some(FLAT_FS))
        })
        .expect("a pipeline");
    frame_pass(device, &target, |pass| {
        pass.bind_pipeline(pipeline);
        pass.bind_vertex_buffers(0, &[(quad, 0)]);
        pass.push_constants(0, &[0.0f32, 0.0, 1.0, 1.0]);
        pass.draw_indirect(indirect, 0, 2, 16);
    });
    assert_eq!(read(device, texture)[0], [0, 0, 255, 255]);
    device.retire(pipeline);
    device.retire(quad);
    device.retire(indirect);
    device.retire(target);
    device.retire(texture);
}

fn stale_handles_panic(device: &Device) {
    let buffer = device
        .create_buffer(&BufferDesc { size: 4, usage: BufferUsage::COPY_DST, memory: Memory::Device })
        .expect("a buffer");
    device.retire(buffer);
    let stale = catch_unwind(AssertUnwindSafe(|| device.write_buffer(buffer, 0, &[0; 4])));
    assert!(stale.is_err(), "a retired buffer was written");
}

fn bytes_of<T: majestix_gl::numerobis::elem::Pod>(data: &[T]) -> Vec<u8> {
    majestix_gl::numerobis::elem::as_bytes(data).to_vec()
}
