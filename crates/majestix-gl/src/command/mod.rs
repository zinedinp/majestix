//! Recording, with Vulkan's typestate: a [`Recording`] takes copies,
//! barriers and dispatches; [`Recording::begin_pass`] gives an [`InPass`]
//! that takes draws; both deref to [`Commands`]. GL runs every command as
//! it comes; the recording keeps what Vulkan's command buffers keep
//! between commands (the pipeline, vertex and index buffers, sets, push
//! constants), so the host's code is the same for both.
//!
//! - `pass`: beginning and ending passes, presenting.
//! - `draw`: pipelines, vertex input, draws.
//! - `compute`: dispatches and barriers.
//! - `transfer`: copies and fills.

mod compute;
mod draw;
pub(crate) mod pass;
mod query;
mod transfer;

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use glow::HasContext;
use majestix_core::desc::{IndexType, Rect, Viewport};
use numerobis::elem::{Pod, as_bytes};
use numerobis::gl::Capability;

use crate::convert::{int, int32};
use crate::handle::Buffer;
use crate::render::bind::{BindSet, Resource};
use crate::render::pipeline::PipelineData;
use crate::render::program::{PUSH_SLOT, Program};
use crate::render::target::Target;
use crate::sync::frame::Frame;
use crate::sync::stream::Stream;
use crate::{Device, Result};

/// Vertex buffer bindings tracked.
const MAX_VERTEX_BUFFERS: usize = 16;
/// Sets tracked: Vulkan guarantees four, its desktop drivers eight.
const MAX_SETS: usize = 8;
/// Push constant bytes, as Vulkan guarantees.
const MAX_PUSH: usize = 128;

/// What stays bound between commands.
#[derive(Default)]
struct Bound {
    pipeline: Option<Rc<PipelineData>>,
    vertex: [Option<(Buffer, u64)>; MAX_VERTEX_BUFFERS],
    index: Option<(Buffer, u64, IndexType)>,
    sets: [Option<(BindSet, Vec<u32>)>; MAX_SETS],
    /// The base vertex and instance the attribute pointers were last set
    /// for; `None` when they need setting.
    applied: Option<(i64, u32)>,
    push: Vec<u8>,
    /// The push constants changed since the last draw or dispatch.
    push_dirty: bool,
}

/// What [`Recording`] and [`InPass`] share.
pub struct Commands<'a> {
    device: &'a Device,
    stream: &'a RefCell<Stream>,
    bound: Bound,
    labels: u32,
    /// The counters with a query open, by [`Counter::bit`](crate::Counter).
    counting: u16,
    in_pass: Option<Target>,
    frame: u64,
}

/// A frame's commands outside a pass.
pub struct Recording<'a>(Commands<'a>);

/// A recording ended cleanly, ready for [`Frame::submit`].
#[derive(Debug)]
pub struct Recorded {
    /// The frame it was recorded in.
    pub(crate) frame: u64,
}

/// A recording inside a pass, taking draws.
pub struct InPass<'r, 'a> {
    rec: &'r mut Recording<'a>,
    stores: pass::Stores,
}

impl<'a> Recording<'a> {
    pub(crate) fn new(frame: &'a Frame<'_>) -> Self {
        Self(Commands {
            device: frame.device(),
            stream: &frame.stream,
            bound: Bound::default(),
            labels: 0,
            counting: 0,
            in_pass: None,
            frame: frame.number(),
        })
    }

    /// A recording outside the frames, pushing into `stream`.
    pub(crate) fn outside(device: &'a Device, stream: &'a RefCell<Stream>) -> Self {
        Self(Commands {
            device,
            stream,
            bound: Bound::default(),
            labels: 0,
            counting: 0,
            in_pass: None,
            frame: crate::sync::submit::OUTSIDE,
        })
    }

    /// Ends recording.
    ///
    /// # Errors
    ///
    /// None so far; kept for the shape Vulkan's has.
    ///
    /// # Panics
    ///
    /// With a label or a query still open.
    pub fn finish(self) -> Result<Recorded> {
        assert_eq!(self.0.labels, 0, "a debug label left open");
        assert_eq!(self.0.counting, 0, "a query left open");
        Ok(Recorded {
            frame: self.0.frame,
        })
    }
}

impl<'a> Deref for Recording<'a> {
    type Target = Commands<'a>;

    fn deref(&self) -> &Commands<'a> {
        &self.0
    }
}

impl<'a> DerefMut for Recording<'a> {
    fn deref_mut(&mut self) -> &mut Commands<'a> {
        &mut self.0
    }
}

impl<'a> Deref for InPass<'_, 'a> {
    type Target = Commands<'a>;

    fn deref(&self) -> &Commands<'a> {
        &self.rec.0
    }
}

impl<'a> DerefMut for InPass<'_, 'a> {
    fn deref_mut(&mut self) -> &mut Commands<'a> {
        &mut self.rec.0
    }
}

impl Commands<'_> {
    fn gl(&self) -> &glow::Context {
        self.device.gl()
    }

    /// Sets push constant bytes `offset..` to `data`; the shaders see them
    /// in their [`PUSH_BLOCK`](crate::render::PUSH_BLOCK) uniform block.
    ///
    /// # Panics
    ///
    /// Past 128 bytes, or unaligned to 4.
    pub fn push_constants<T: Pod>(&mut self, offset: u32, data: &[T]) {
        let bytes = as_bytes(data);
        let at = offset as usize;
        let end = at + bytes.len();
        assert!(
            offset.is_multiple_of(4) && bytes.len().is_multiple_of(4) && end <= MAX_PUSH,
            "push constants {offset}+{} past 128 bytes, or unaligned",
            bytes.len()
        );
        let push = &mut self.bound.push;
        // Whole std140 rows: a block's size rounds up to 16 bytes, and the
        // range bound has to cover it.
        let rows = end.next_multiple_of(16);
        if push.len() < rows {
            push.resize(rows, 0);
        }
        push[at..end].copy_from_slice(bytes);
        self.bound.push_dirty = true;
    }

    /// Before a draw or dispatch: the push constants into the stream and
    /// bound, once however many pushes changed them.
    pub(crate) fn flush_push(&mut self) {
        if !std::mem::take(&mut self.bound.push_dirty) {
            return;
        }
        let device = self.device;
        let push = &self.bound.push;
        let align = u64::from(device.limits().uniform_offset_alignment.max(16));
        let persistent = device.has(Capability::BufferStorage);
        let (buffer, offset) = self
            .stream
            .borrow_mut()
            .push(device.gl(), persistent, push, align);
        let size = int(push.len() as u64);
        // SAFETY: a stream chunk, the range just written.
        unsafe {
            self.gl().bind_buffer_range(
                glow::UNIFORM_BUFFER,
                PUSH_SLOT,
                Some(buffer),
                int(offset),
                size,
            );
        }
    }

    /// Sets the viewport, in framebuffer pixels from the top left.
    pub fn set_viewport(&mut self, viewport: &Viewport) {
        #[expect(clippy::cast_possible_truncation, reason = "pixel coordinates")]
        // SAFETY: plain state.
        unsafe {
            self.gl().viewport(
                viewport.x as i32,
                viewport.y as i32,
                viewport.width as i32,
                viewport.height as i32,
            );
            self.gl()
                .depth_range_f32(viewport.min_depth, viewport.max_depth);
        }
    }

    /// Sets the scissor, in framebuffer pixels from the top left.
    pub fn set_scissor(&mut self, rect: &Rect) {
        // SAFETY: plain state.
        unsafe {
            self.gl()
                .scissor(rect.x, rect.y, int32(rect.width), int32(rect.height));
        }
    }

    /// Binds `set` as set `index`, its dynamic uniform buffers at
    /// `dynamic_offsets` (in binding order). It stays bound across
    /// pipelines, bound to each one's slots.
    ///
    /// # Panics
    ///
    /// For an index past 7, a stale handle in the set, the wrong number of
    /// dynamic offsets, or an offset past its alignment.
    pub fn bind_set(&mut self, index: u32, set: &BindSet, dynamic_offsets: &[u32]) {
        assert!(
            (index as usize) < MAX_SETS,
            "set {index} past the eight tracked"
        );
        assert_eq!(
            dynamic_offsets.len(),
            set.dynamic_count(),
            "dynamic offsets for the set's dynamic buffers"
        );
        self.bound.sets[index as usize] = Some((set.clone(), dynamic_offsets.to_vec()));
        if let Some(pipeline) = self.bound.pipeline.clone() {
            self.apply_set(&pipeline.program, index);
        }
    }

    /// Opens a debug group; nothing without [`Capability::Debug`].
    pub fn begin_label(&mut self, name: &str) {
        self.labels += 1;
        if self.device.has(Capability::Debug) {
            // SAFETY: plain debug call.
            unsafe {
                self.gl()
                    .push_debug_group(glow::DEBUG_SOURCE_APPLICATION, 0, name);
            };
        }
    }

    /// Closes the innermost debug group.
    ///
    /// # Panics
    ///
    /// With none open.
    pub fn end_label(&mut self) {
        assert!(self.labels > 0, "no debug label open");
        self.labels -= 1;
        if self.device.has(Capability::Debug) {
            // SAFETY: a group this recording opened.
            unsafe { self.gl().pop_debug_group() };
        }
    }

    /// The device recorded for.
    #[must_use]
    pub fn device(&self) -> &Device {
        self.device
    }

    /// Binds every set to the slots of `program`.
    fn apply_sets(&self, program: &Program) {
        for index in 0..MAX_SETS {
            self.apply_set(program, u32::try_from(index).unwrap_or(0));
        }
    }

    fn apply_set(&self, program: &Program, index: u32) {
        let Some((set, dynamic)) = &self.bound.sets[index as usize] else {
            return;
        };
        let mut dynamic = dynamic.iter();
        let gl = self.gl();
        let align = u64::from(self.device.limits().uniform_offset_alignment.max(1));
        for &(binding, resource) in set.entries.iter() {
            // The dynamic offsets go in binding order, used or not.
            let resource = match resource {
                Resource::UniformDynamic { buffer, size } => Resource::Uniform {
                    buffer,
                    offset: u64::from(*dynamic.next().expect("checked at bind")),
                    size,
                },
                other => other,
            };
            let Some(slot) = program.slot(index, binding) else {
                continue;
            };
            let unit = Program::unit(slot);
            // SAFETY: live resources (checked), bound to the program's slots.
            unsafe {
                match resource {
                    Resource::Uniform {
                        buffer,
                        offset,
                        size,
                    } => {
                        self.device.check(buffer.id, "buffer");
                        assert!(
                            offset.is_multiple_of(align),
                            "uniform offset {offset} not a multiple of {align}"
                        );
                        buffer.check_range(offset, size, "bind");
                        gl.bind_buffer_range(
                            glow::UNIFORM_BUFFER,
                            unit,
                            Some(buffer.raw),
                            int(offset),
                            int(size),
                        );
                    }
                    Resource::Storage {
                        buffer,
                        offset,
                        size,
                    } => {
                        self.device.check(buffer.id, "buffer");
                        buffer.check_range(offset, size, "bind");
                        gl.bind_buffer_range(
                            glow::SHADER_STORAGE_BUFFER,
                            unit,
                            Some(buffer.raw),
                            int(offset),
                            int(size),
                        );
                    }
                    Resource::Sampled { texture, sampler } => {
                        self.device.check(texture.id, "texture");
                        self.device.check(sampler.id, "sampler");
                        gl.active_texture(glow::TEXTURE0 + unit);
                        gl.bind_texture(
                            crate::handle::target(texture.dimension),
                            Some(texture.raw),
                        );
                        gl.bind_sampler(unit, Some(sampler.raw));
                    }
                    Resource::Texels(view) => {
                        self.device.check(view.id, "texel view");
                        self.device.check(view.buffer.id, "buffer");
                        gl.active_texture(glow::TEXTURE0 + unit);
                        gl.bind_texture(glow::TEXTURE_BUFFER, Some(view.raw));
                        gl.bind_sampler(unit, None);
                    }
                    Resource::UniformDynamic { .. } => unreachable!("made static above"),
                    Resource::Image { texture, mip } => {
                        self.device.check(texture.id, "texture");
                        // Every slice of a 3D texture, every layer of an
                        // array or cube: one alone binds a 2D image.
                        let layered = texture.layers > 1
                            || texture.dimension != majestix_core::desc::Dimension::D2;
                        gl.bind_image_texture(
                            unit,
                            Some(texture.raw),
                            int32(mip),
                            layered,
                            0,
                            glow::READ_WRITE,
                            crate::convert::texel(texture.format).internal,
                        );
                    }
                }
            }
        }
    }
}
