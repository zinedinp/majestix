//! Passes and what they draw.

use majestix_core::backend::{self, Commands, IndirectLayout};
use majestix_core::desc::{
    BufferUsage, IndexType, Load, PassDesc, Rect, Store, Topology, Viewport,
};
use windows::Win32::Graphics::Direct3D11::*;

use super::Recording;
use super::bind::GRAPHICS;
use crate::Direct3D11;
use crate::convert;
use crate::handle::{BindSet, Buffer, Pipeline, Target};

/// Vertices the indices for triangle fans reach.
const FAN: u16 = 4096;

/// A recording inside a pass; dropping it ends the pass.
pub struct InPass<'r, 'a> {
    rec: &'r mut Recording<'a>,
    /// The colour attachments whose contents go with the pass, by bit; and
    /// whether the depth attachment's do.
    dropped: (u32, bool),
}

impl<'a> Recording<'a> {
    pub(super) fn begin<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a> {
        self.s.check(target.id, "target");
        let views = target.data();
        assert_eq!(
            (views.colors.len(), views.depth.is_some()),
            (desc.colors.len(), desc.depth.is_some()),
            "one load and store per attachment"
        );
        self.own();
        // Nothing that is drawn into stays bound to be read.
        self.clear_context();
        self.pass = Some(views.clone());
        let context = &self.s.context;
        // SAFETY: views of live textures.
        unsafe { context.OMSetRenderTargets(Some(&views.colors), views.depth.as_ref()) };
        for (view, &(load, _)) in views.colors.iter().flatten().zip(desc.colors) {
            match load {
                Load::Keep | Load::ClearDepth(_) => {}
                Load::DontCare => self.discard(view),
                // SAFETY: a live view.
                Load::ClearColor(color) => unsafe {
                    context.ClearRenderTargetView(view, &color);
                },
            }
        }
        if let (Some(view), Some((load, _))) = (&views.depth, desc.depth) {
            match load {
                Load::Keep | Load::ClearColor(_) => {}
                Load::DontCare => self.discard(view),
                Load::ClearDepth(depth) => self.clear_depth(view, views.stencil, depth),
            }
        }
        let Target { extent, .. } = target;
        self.bound
            .set_viewport(&Viewport::whole(extent.width, extent.height));
        self.bound.set_scissor(&Rect {
            x: 0,
            y: 0,
            width: extent.width,
            height: extent.height,
        });
        let dropped = |store: Store| store == Store::DontCare;
        let colors = desc.colors.iter().enumerate();
        InPass {
            rec: self,
            dropped: (
                colors.fold(0, |bits, (i, c)| bits | u32::from(dropped(c.1)) << i),
                desc.depth.is_some_and(|d| dropped(d.1)),
            ),
        }
    }

    pub(super) fn clear_depth(&self, view: &ID3D11DepthStencilView, stencil: bool, depth: f32) {
        let mut flags = D3D11_CLEAR_DEPTH.0;
        if stencil {
            flags |= D3D11_CLEAR_STENCIL.0;
        }
        // SAFETY: a live view.
        unsafe {
            self.s.context.ClearDepthStencilView(view, flags, depth, 0);
        }
    }

    /// What `view` shows isn't needed.
    fn discard<V: windows::core::Param<ID3D11View>>(&self, view: V) {
        if self.s.paths.discard
            && let Some(context) = &self.s.context1
        {
            // SAFETY: a live view.
            unsafe { context.DiscardView(view) };
        }
    }

    /// The indices that make triangles of a fan.
    fn fan_indices(&mut self) -> Option<ID3D11Buffer> {
        if let Some(fan) = self.s.fan.get() {
            return Some(fan.clone());
        }
        let indices: Vec<u16> = (0..FAN - 2).flat_map(|i| [i + 1, i + 2, 0]).collect();
        let bytes = numerobis::elem::as_bytes(&indices);
        match self.s.fixed_buffer(bytes, D3D11_BIND_INDEX_BUFFER) {
            Ok(new) => Some(self.s.fan.get_or_init(|| new).clone()),
            Err(e) => {
                self.fail(e);
                None
            }
        }
    }
}

impl Drop for InPass<'_, '_> {
    fn drop(&mut self) {
        let rec = &mut *self.rec;
        // Another recording's state isn't this one's to clear.
        rec.own();
        if let Some(pass) = rec.pass.take() {
            for (i, view) in pass.colors.iter().flatten().enumerate() {
                if self.dropped.0 & (1 << i) != 0 {
                    rec.discard(view);
                }
            }
            if self.dropped.1
                && let Some(view) = &pass.depth
            {
                rec.discard(view);
            }
        }
        rec.clear_context();
    }
}

impl<'a> InPass<'_, 'a> {
    pub(crate) const fn recording(&mut self) -> &mut Recording<'a> {
        self.rec
    }
}

impl InPass<'_, '_> {
    /// Draws a fan of `vertices` as triangles through indices.
    fn fan(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        assert!(
            vertices <= u32::from(FAN),
            "a triangle fan of more than {FAN} vertices"
        );
        let rec = &mut *self.rec;
        let Some(fan) = rec.fan_indices() else {
            return;
        };
        if !rec.ready(first, first_instance) {
            return;
        }
        // SAFETY: the fan's indices, which live as long as the device.
        unsafe {
            let context = &rec.s.context;
            context.IASetIndexBuffer(&fan, convert::index_format(IndexType::U16), 0);
            context.DrawIndexedInstanced(
                vertices.saturating_sub(2) * 3,
                instances,
                0,
                first.cast_signed(),
                first_instance,
            );
        }
        rec.lose_index();
        rec.bound.wrote(GRAPHICS);
    }

    fn indirect(&mut self, indexed: bool, buffer: &Buffer, offset: u64, count: u32, stride: u32) {
        const LAYOUT: IndirectLayout = IndirectLayout::WITH_BASES;
        const PREFIX: u64 = LAYOUT.prefix as u64;
        if count == 0 {
            return;
        }
        let size = if indexed {
            LAYOUT.indexed_stride()
        } else {
            LAYOUT.stride()
        };
        self.rec.s.check(buffer.id, "buffer");
        assert!(
            buffer.usage.contains(BufferUsage::INDIRECT)
                && offset.is_multiple_of(4)
                && stride.is_multiple_of(4)
                && (count == 1 || stride >= size)
                && offset + u64::from(count - 1) * u64::from(stride) + u64::from(size)
                    <= buffer.size,
            "indirect draws past their buffer, off 4-byte steps, closer than \
             `Device::indirect_layout` or without INDIRECT"
        );
        assert!(
            self.rec.drawing().1.topology != Topology::TriangleFan,
            "indirect triangle fans"
        );
        for i in 0..count {
            let at = offset + u64::from(i) * u64::from(stride);
            if buffer.data().host.is_some() {
                // The CPU has them: drawn as any other.
                let draw = at + PREFIX;
                if indexed {
                    if let Some(a) = self.rec.arguments::<5>(buffer, draw) {
                        backend::InPass::draw_indexed(
                            self,
                            a[0],
                            a[1],
                            a[2],
                            a[3].cast_signed(),
                            a[4],
                        );
                    }
                } else if let Some(a) = self.rec.arguments::<4>(buffer, draw) {
                    backend::InPass::draw(self, a[0], a[1], a[2], a[3]);
                }
                continue;
            }
            let Some(raw) = &buffer.data().raw else {
                return;
            };
            if !self.rec.ready_from(raw, at) {
                return;
            }
            let at = u32::try_from(at + PREFIX).expect("inside the buffer");
            let context = &self.rec.s.context;
            // SAFETY: a pipeline and what it reads are set, arguments
            // inside a live buffer.
            unsafe {
                if indexed {
                    context.DrawIndexedInstancedIndirect(raw, at);
                } else {
                    context.DrawInstancedIndirect(raw, at);
                }
            }
            self.rec.bound.wrote(GRAPHICS);
        }
    }
}

impl Commands<Direct3D11> for InPass<'_, '_> {
    fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
        self.rec.bound.push(GRAPHICS, offset, bytes);
    }

    fn set_viewport(&mut self, viewport: &Viewport) {
        self.rec.bound.set_viewport(viewport);
    }

    fn set_scissor(&mut self, rect: &Rect) {
        self.rec.bound.set_scissor(rect);
    }

    fn bind_set(&mut self, index: u32, set: &BindSet, dynamic_offsets: &[u32]) {
        self.rec.set(GRAPHICS, index, set, dynamic_offsets);
    }

    fn begin_label(&mut self, name: &str) {
        self.rec.label(name);
    }

    fn end_label(&mut self) {
        self.rec.end_event();
    }
}

impl<'r, 'a> backend::InPass<'r, 'a, Direct3D11> for InPass<'r, 'a>
where
    'a: 'r,
{
    fn bind_pipeline(&mut self, pipeline: Pipeline) {
        self.rec.pipeline(GRAPHICS, pipeline);
    }

    fn clear_depth(&mut self, depth: f32) {
        let pass = self.rec.pass.as_ref().expect("in a pass");
        let view = pass.depth.as_ref().expect("a pass with a depth attachment");
        self.rec.clear_depth(view, pass.stencil, depth);
    }

    fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        self.rec.vertices(first, buffers);
    }

    fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        self.rec.indices(buffer, offset, ty);
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        if self.rec.drawing().1.topology == Topology::TriangleFan {
            self.fan(vertices, instances, first_vertex, first_instance);
            return;
        }
        if !self.rec.ready(first_vertex, first_instance) {
            return;
        }
        // SAFETY: a pipeline and what it reads are set.
        unsafe {
            self.rec
                .s
                .context
                .DrawInstanced(vertices, instances, first_vertex, first_instance);
        }
        self.rec.bound.wrote(GRAPHICS);
    }

    fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        assert!(
            self.rec.drawing().1.topology != Topology::TriangleFan,
            "indexed triangle fans"
        );
        if !self
            .rec
            .ready(vertex_offset.cast_unsigned(), first_instance)
        {
            return;
        }
        // SAFETY: as for `draw`.
        unsafe {
            self.rec.s.context.DrawIndexedInstanced(
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
        self.rec.bound.wrote(GRAPHICS);
    }

    fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        self.indirect(false, &buffer, offset, count, stride);
    }

    fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        self.indirect(true, &buffer, offset, count, stride);
    }

    /// # Panics
    ///
    /// Always: `Features::INDIRECT_COUNT` isn't there.
    fn draw_indexed_indirect_count(
        &mut self,
        _: Buffer,
        _: u64,
        _: Buffer,
        _: u64,
        _: u32,
        _: u32,
    ) {
        panic!("Direct3D 11 takes no draw count from the GPU (Features::INDIRECT_COUNT)");
    }

    fn end(self) -> &'r mut Recording<'a> {
        let mut this = std::mem::ManuallyDrop::new(self);
        let rec: *mut Recording<'a> = &raw mut *this.rec;
        // SAFETY: dropped once, here; it ends the pass.
        unsafe { std::mem::ManuallyDrop::drop(&mut this) };
        // SAFETY: the pass held the only borrow, for `'r`, and is gone.
        unsafe { &mut *rec }
    }
}
