//! Graphics pipelines, vertex input and draws.
//!
//! Below GL 3.2 / GLES 3.2 (base vertex) and GL 4.2 (base instance) the
//! layer moves the attribute pointers instead: a vertex offset or first
//! instance other than zero still lands right for attributes. Shaders
//! that read `gl_VertexID` see it without the offset there.

use std::rc::Rc;

use glow::HasContext;
use majestix_core::desc::{BufferUsage, IndexType, Rate};
use numerobis::gl::Capability;

use super::InPass;
use crate::convert::{self, int, int32};
use crate::handle::{Buffer, Pipeline};
use crate::render::pipeline::PipelineData;

/// `glDrawArraysIndirect`'s command: 4 `u32`s.
const DRAW_BYTES: u64 = 16;
/// `glDrawElementsIndirect`'s command: 5 `u32`s.
const DRAW_INDEXED_BYTES: u64 = 20;

impl InPass<'_, '_> {
    /// Binds a graphics pipeline: its program, state and vertex layout;
    /// the bound sets go to its slots.
    ///
    /// # Panics
    ///
    /// For a stale or compute pipeline.
    pub fn bind_pipeline(&mut self, pipeline: Pipeline) {
        assert!(!pipeline.compute, "a compute pipeline in a pass");
        let device = self.rec.0.device;
        let data = device.pipeline(pipeline);
        let gl = device.gl();
        let fixed = data.fixed.as_ref().expect("graphics pipelines have state");
        // SAFETY: a live program and its own vertex array.
        unsafe {
            gl.use_program(Some(data.program.raw));
            gl.bind_vertex_array(data.vao);
            fixed.apply(gl, device.has(Capability::IndexedBlend));
            if let Some((buffer, _, _)) = self.rec.0.bound.index {
                // The element binding is the vertex array's.
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(buffer.raw));
            }
        }
        self.rec.0.apply_sets(&data.program);
        self.rec.0.bound.pipeline = Some(data);
        self.rec.0.bound.applied = None;
    }

    /// Binds vertex buffers `first..` at their byte offsets.
    ///
    /// # Panics
    ///
    /// Past binding 15, for a stale buffer or one without
    /// [`BufferUsage::VERTEX`].
    pub fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        for (i, &(buffer, offset)) in (first as usize..).zip(buffers) {
            assert!(
                i < super::MAX_VERTEX_BUFFERS,
                "vertex buffer binding {i} past 15"
            );
            self.rec.0.device.check(buffer.id, "buffer");
            buffer.require(BufferUsage::VERTEX, "bind as vertices");
            self.rec.0.bound.vertex[i] = Some((buffer, offset));
        }
        self.rec.0.bound.applied = None;
    }

    /// Binds the index buffer.
    ///
    /// # Panics
    ///
    /// For a stale buffer or one without [`BufferUsage::INDEX`].
    pub fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        self.rec.0.device.check(buffer.id, "buffer");
        buffer.require(BufferUsage::INDEX, "bind as indices");
        self.rec.0.bound.index = Some((buffer, offset, ty));
        if self.rec.0.bound.pipeline.is_some() {
            // SAFETY: a live buffer on the bound vertex array.
            unsafe {
                self.rec
                    .0
                    .device
                    .gl()
                    .bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(buffer.raw));
            }
        }
    }

    fn pipeline(&self) -> Rc<PipelineData> {
        self.rec
            .0
            .bound
            .pipeline
            .clone()
            .expect("a draw without a pipeline")
    }

    /// Points the attributes at the bound buffers, moved by `base_vertex`
    /// vertices and `base_instance` instances where the draw can't.
    fn apply_vertices(&mut self, base_vertex: i64, base_instance: u32) {
        if self.rec.0.bound.applied == Some((base_vertex, base_instance)) {
            return;
        }
        let data = self.pipeline();
        let gl = self.rec.0.device.gl();
        for a in &data.attributes {
            let Some(binding) = data.bindings.iter().find(|b| b.binding == a.binding) else {
                continue;
            };
            let Some((buffer, offset)) = self
                .rec
                .0
                .bound
                .vertex
                .get(a.binding as usize)
                .copied()
                .flatten()
            else {
                continue;
            };
            let stride = i64::from(binding.stride);
            let moved = match binding.rate {
                Rate::Vertex => base_vertex * stride,
                Rate::Instance => i64::from(base_instance) * stride,
            };
            let at = i64::try_from(offset + u64::from(a.offset)).expect("offsets fit i64") + moved;
            let at = u64::try_from(at).expect("a vertex offset before the buffer");
            let f = convert::attribute(a.format).expect("checked at pipeline creation");
            // SAFETY: a live buffer; the program's own vertex array is bound.
            unsafe {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer.raw));
                gl.enable_vertex_attrib_array(a.location);
                if f.integer {
                    gl.vertex_attrib_pointer_i32(
                        a.location,
                        f.size,
                        f.ty,
                        int32(binding.stride),
                        int(at),
                    );
                } else {
                    gl.vertex_attrib_pointer_f32(
                        a.location,
                        f.size,
                        f.ty,
                        f.normalized,
                        int32(binding.stride),
                        int(at),
                    );
                }
                gl.vertex_attrib_divisor(a.location, u32::from(binding.rate == Rate::Instance));
            }
        }
        // SAFETY: plain unbind.
        unsafe { gl.bind_buffer(glow::ARRAY_BUFFER, None) };
        self.rec.0.bound.applied = Some((base_vertex, base_instance));
    }

    /// Sets the program's `SPIRV_Cross_BaseInstance` where it has one.
    fn set_base_instance(&self, data: &PipelineData, first_instance: u32) {
        if let Some(at) = &data.program.base_instance {
            // SAFETY: the bound program's own uniform.
            unsafe {
                self.rec
                    .0
                    .device
                    .gl()
                    .uniform_1_i32(Some(at), int32(first_instance));
            }
        }
    }

    /// `vertices` vertices, `instances` times.
    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.rec.0.flush_push();
        let data = self.pipeline();
        let mode = data.fixed.as_ref().map_or(glow::TRIANGLES, |f| f.topology);
        let native = self.rec.0.device.has(Capability::BaseInstance);
        let emulated = if native { 0 } else { first_instance };
        self.apply_vertices(0, emulated);
        self.set_base_instance(&data, first_instance);
        let gl = self.rec.0.device.gl();
        let (first, count, n) = (int32(first_vertex), int32(vertices), int32(instances));
        // SAFETY: a bound pipeline and vertex array.
        unsafe {
            if native && first_instance != 0 {
                gl.draw_arrays_instanced_base_instance(mode, first, count, n, first_instance);
            } else {
                gl.draw_arrays_instanced(mode, first, count, n);
            }
        }
    }

    /// `indices` indices from `first_index`, each plus `vertex_offset`,
    /// `instances` times.
    ///
    /// # Panics
    ///
    /// Without an index buffer.
    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        self.rec.0.flush_push();
        let data = self.pipeline();
        let (_, offset, ty) = self
            .rec
            .0
            .bound
            .index
            .expect("an indexed draw without indices");
        let mode = data.fixed.as_ref().map_or(glow::TRIANGLES, |f| f.topology);
        let device = self.rec.0.device;
        let base_vertex = device.has(Capability::BaseVertex);
        let base_instance = device.has(Capability::BaseInstance);
        let moved_vertices = if base_vertex {
            0
        } else {
            i64::from(vertex_offset)
        };
        let moved_instances = if base_instance { 0 } else { first_instance };
        self.apply_vertices(moved_vertices, moved_instances);
        self.set_base_instance(&data, first_instance);
        let gl = device.gl();
        let at = int(offset + u64::from(first_index) * ty.bytes());
        let (count, n, t) = (int32(indices), int32(instances), convert::index_type(ty));
        let vertex_offset = if base_vertex { vertex_offset } else { 0 };
        // SAFETY: a bound pipeline, vertex array and index buffer.
        unsafe {
            if base_instance && first_instance != 0 {
                gl.draw_elements_instanced_base_vertex_base_instance(
                    mode,
                    count,
                    t,
                    at,
                    n,
                    vertex_offset,
                    first_instance,
                );
            } else if vertex_offset != 0 {
                gl.draw_elements_instanced_base_vertex(mode, count, t, at, n, vertex_offset);
            } else {
                gl.draw_elements_instanced(mode, count, t, at, n);
            }
        }
    }

    /// `count` draws from `buffer`, `stride` bytes apart. Their first
    /// instances need [`Capability::BaseInstance`] and shaders with
    /// `gl_BaseInstance`.
    ///
    /// # Panics
    ///
    /// Without [`Capability::DrawIndirect`], for a stale buffer, one
    /// without [`BufferUsage::INDIRECT`], or commands past its end.
    pub fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        let mode = self.indirect(buffer, offset, count, stride, DRAW_BYTES);
        let gl = self.rec.0.device.gl();
        let extra = self.rec.0.device.extra();
        // SAFETY: the indirect buffer is bound and holds `count` commands.
        unsafe {
            match extra.multi_draw_arrays_indirect {
                Some(multi) if count > 1 => {
                    multi(
                        mode,
                        std::ptr::without_provenance(
                            usize::try_from(offset).expect("offsets fit usize"),
                        ),
                        int32(count),
                        int32(stride),
                    );
                }
                _ => {
                    for i in 0..u64::from(count) {
                        gl.draw_arrays_indirect_offset(mode, int(offset + i * u64::from(stride)));
                    }
                }
            }
            gl.bind_buffer(glow::DRAW_INDIRECT_BUFFER, None);
        }
    }

    /// As [`draw_indirect`](Self::draw_indirect), indexed.
    ///
    /// # Panics
    ///
    /// As there, and without an index buffer.
    pub fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        let (_, _, ty) = self
            .rec
            .0
            .bound
            .index
            .expect("an indexed draw without indices");
        let mode = self.indirect(buffer, offset, count, stride, DRAW_INDEXED_BYTES);
        let gl = self.rec.0.device.gl();
        let extra = self.rec.0.device.extra();
        let t = convert::index_type(ty);
        // SAFETY: as in `draw_indirect`.
        unsafe {
            match extra.multi_draw_elements_indirect {
                Some(multi) if count > 1 => {
                    multi(
                        mode,
                        t,
                        std::ptr::without_provenance(
                            usize::try_from(offset).expect("offsets fit usize"),
                        ),
                        int32(count),
                        int32(stride),
                    );
                }
                _ => {
                    for i in 0..u64::from(count) {
                        gl.draw_elements_indirect_offset(
                            mode,
                            t,
                            int(offset + i * u64::from(stride)),
                        );
                    }
                }
            }
            gl.bind_buffer(glow::DRAW_INDIRECT_BUFFER, None);
        }
    }

    /// Up to `max` indexed draws from `buffer`, as many as the `u32` at
    /// `count_offset` in `count_buffer` says.
    ///
    /// # Panics
    ///
    /// Without [`Capability::IndirectCount`], and as for
    /// [`draw_indexed_indirect`](Self::draw_indexed_indirect).
    pub fn draw_indexed_indirect_count(
        &mut self,
        buffer: Buffer,
        offset: u64,
        count_buffer: Buffer,
        count_offset: u64,
        max: u32,
        stride: u32,
    ) {
        let (_, _, ty) = self
            .rec
            .0
            .bound
            .index
            .expect("an indexed draw without indices");
        let multi = self
            .rec
            .0
            .device
            .extra()
            .multi_draw_elements_indirect_count
            .expect("indirect count draws need Capability::IndirectCount");
        self.rec.0.device.check(count_buffer.id, "buffer");
        count_buffer.require(BufferUsage::INDIRECT, "read draw counts from");
        count_buffer.check_range(count_offset, 4, "draw count at");
        let mode = self.indirect(buffer, offset, max, stride, DRAW_INDEXED_BYTES);
        let gl = self.rec.0.device.gl();
        // SAFETY: both buffers bound, in range.
        unsafe {
            gl.bind_buffer(glow::PARAMETER_BUFFER, Some(count_buffer.raw));
            multi(
                mode,
                convert::index_type(ty),
                std::ptr::without_provenance(usize::try_from(offset).expect("offsets fit usize")),
                isize::try_from(count_offset).expect("offsets fit isize"),
                int32(max),
                int32(stride),
            );
            gl.bind_buffer(glow::PARAMETER_BUFFER, None);
            gl.bind_buffer(glow::DRAW_INDIRECT_BUFFER, None);
        }
    }

    /// As [`draw_indexed_indirect_count`](Self::draw_indexed_indirect_count),
    /// not indexed.
    ///
    /// # Panics
    ///
    /// As there, but without needing indices.
    pub fn draw_indirect_count(
        &mut self,
        buffer: Buffer,
        offset: u64,
        count_buffer: Buffer,
        count_offset: u64,
        max: u32,
        stride: u32,
    ) {
        let multi = self
            .rec
            .0
            .device
            .extra()
            .multi_draw_arrays_indirect_count
            .expect("indirect count draws need Capability::IndirectCount");
        self.rec.0.device.check(count_buffer.id, "buffer");
        count_buffer.require(BufferUsage::INDIRECT, "read draw counts from");
        count_buffer.check_range(count_offset, 4, "draw count at");
        let mode = self.indirect(buffer, offset, max, stride, DRAW_BYTES);
        let gl = self.rec.0.device.gl();
        // SAFETY: both buffers bound, in range.
        unsafe {
            gl.bind_buffer(glow::PARAMETER_BUFFER, Some(count_buffer.raw));
            multi(
                mode,
                std::ptr::without_provenance(usize::try_from(offset).expect("offsets fit usize")),
                isize::try_from(count_offset).expect("offsets fit isize"),
                int32(max),
                int32(stride),
            );
            gl.bind_buffer(glow::PARAMETER_BUFFER, None);
            gl.bind_buffer(glow::DRAW_INDIRECT_BUFFER, None);
        }
    }

    /// Checks and binds an indirect buffer; the pipeline's topology.
    fn indirect(
        &mut self,
        buffer: Buffer,
        offset: u64,
        count: u32,
        stride: u32,
        bytes: u64,
    ) -> u32 {
        let device = self.rec.0.device;
        assert!(
            device.has(Capability::DrawIndirect),
            "indirect draws need Capability::DrawIndirect"
        );
        device.check(buffer.id, "buffer");
        buffer.require(BufferUsage::INDIRECT, "draw from");
        assert!(
            offset.is_multiple_of(4)
                && (count <= 1 || u64::from(stride) >= bytes)
                && stride.is_multiple_of(4),
            "indirect offset {offset} or stride {stride} unaligned or too small"
        );
        if count > 0 {
            buffer.check_range(
                offset,
                u64::from(count - 1) * u64::from(stride) + bytes,
                "draw",
            );
        }
        self.rec.0.flush_push();
        let data = self.pipeline();
        self.apply_vertices(0, 0);
        self.set_base_instance(&data, 0);
        // SAFETY: a live buffer.
        unsafe {
            device
                .gl()
                .bind_buffer(glow::DRAW_INDIRECT_BUFFER, Some(buffer.raw));
        };
        data.fixed.as_ref().map_or(glow::TRIANGLES, |f| f.topology)
    }
}
