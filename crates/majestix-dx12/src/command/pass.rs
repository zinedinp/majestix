//! Passes and what they draw.

use majestix_core::backend::{self, Commands};
use majestix_core::desc::{IndexType, Load, PassDesc, Rect, Store, Topology, Viewport};
use numerobis::directx::modern::barrier::state;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::Recording;
use super::bind::GRAPHICS;
use super::indirect::Draws;
use crate::Direct3D12;
use crate::convert;
use crate::handle::{Attachment, BindSet, Buffer, Pipeline, Target};

/// Vertices the indices for triangle fans reach.
const FAN: u16 = 4096;

/// A recording inside a pass; dropping it ends the pass.
pub struct InPass<'r, 'a> {
    rec: &'r mut Recording<'a>,
    depth: Option<Attachment>,
    /// The attachments whose contents go with the pass.
    dropped: Vec<Attachment>,
    /// `BeginRenderPass` runs, with these views.
    passes: Option<Box<Views>>,
}

/// A render pass that keeps what is there: begun again after a clear in
/// its middle.
struct Views {
    colors: Vec<D3D12_RENDER_PASS_RENDER_TARGET_DESC>,
    depth: Option<D3D12_RENDER_PASS_DEPTH_STENCIL_DESC>,
}

const fn begin(
    kind: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE,
) -> D3D12_RENDER_PASS_BEGINNING_ACCESS {
    D3D12_RENDER_PASS_BEGINNING_ACCESS {
        Type: kind,
        Anonymous: D3D12_RENDER_PASS_BEGINNING_ACCESS_0 {
            Clear: D3D12_RENDER_PASS_BEGINNING_ACCESS_CLEAR_PARAMETERS {
                ClearValue: D3D12_CLEAR_VALUE {
                    Format: DXGI_FORMAT(0),
                    Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
                },
            },
        },
    }
}

/// What a render pass does with an attachment first.
fn loads(load: Load, format: u32) -> D3D12_RENDER_PASS_BEGINNING_ACCESS {
    let value = |v| D3D12_RENDER_PASS_BEGINNING_ACCESS {
        Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR,
        Anonymous: D3D12_RENDER_PASS_BEGINNING_ACCESS_0 {
            Clear: D3D12_RENDER_PASS_BEGINNING_ACCESS_CLEAR_PARAMETERS {
                ClearValue: D3D12_CLEAR_VALUE {
                    Format: convert::dxgi(format),
                    Anonymous: v,
                },
            },
        },
    };
    match load {
        Load::Keep => begin(D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE),
        Load::DontCare => begin(D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_DISCARD),
        Load::ClearColor(color) => value(D3D12_CLEAR_VALUE_0 { Color: color }),
        Load::ClearDepth(depth) => value(D3D12_CLEAR_VALUE_0 {
            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                Depth: depth,
                Stencil: 0,
            },
        }),
    }
}

/// Always kept: a clear in the middle ends the pass and begins it again, so
/// what is dropped is dropped after.
const KEEP: D3D12_RENDER_PASS_ENDING_ACCESS_TYPE = D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE;

fn ending() -> D3D12_RENDER_PASS_ENDING_ACCESS {
    D3D12_RENDER_PASS_ENDING_ACCESS {
        Type: KEEP,
        ..Default::default()
    }
}

fn has_stencil(a: &Attachment) -> bool {
    a.texture.format.class() == majestix_core::desc::Class::DepthStencil
        || a.texture.format == majestix_core::desc::Format::X8D24Unorm
}

impl<'a> Recording<'a> {
    pub(super) fn pass<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a> {
        self.s.check(target.id, "target");
        assert_eq!(
            (target.colors.len(), target.depth.is_some()),
            (desc.colors.len(), desc.depth.is_some()),
            "one load and store per attachment"
        );
        let ops = || target.colors.iter().zip(desc.colors);
        let dropped = ops()
            .chain(target.depth.iter().zip(&desc.depth))
            .filter(|(_, (_, store))| *store == Store::DontCare)
            .map(|(a, _)| *a)
            .collect();
        let passes = self.list4.is_some().then(|| {
            self.begin_pass_on_tiles(target, desc);
            Box::new(Views::kept(target))
        });
        if passes.is_none() {
            self.begin_on_targets(target, desc);
        }
        self.viewport(&Viewport::whole(target.extent.width, target.extent.height));
        self.scissor(&Rect {
            x: 0,
            y: 0,
            width: target.extent.width,
            height: target.extent.height,
        });
        InPass {
            rec: self,
            depth: target.depth,
            dropped,
            passes,
        }
    }

    fn begin_on_targets(&mut self, target: &Target, desc: &PassDesc<'_>) {
        let mut views = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        for (view, a) in views.iter_mut().zip(&target.colors) {
            *view = a.view;
        }
        let depth = target.depth.as_ref().map(|d| &raw const d.view);
        let count = u32::try_from(target.colors.len()).unwrap_or(0);
        // SAFETY: views of live textures in the states a pass takes.
        unsafe {
            self.list
                .OMSetRenderTargets(count, Some(views.as_ptr()), false, depth);
        }
        for (a, &(load, _)) in target
            .colors
            .iter()
            .chain(&target.depth)
            .zip(desc.colors.iter().chain(&desc.depth))
        {
            match load {
                Load::Keep => {}
                Load::DontCare => self.discard(a),
                // SAFETY: an attachment just set.
                Load::ClearColor(color) => unsafe {
                    self.list.ClearRenderTargetView(a.view, &color, None);
                },
                Load::ClearDepth(depth) => self.clear_view(a, depth),
            }
        }
    }

    fn begin_pass_on_tiles(&mut self, target: &Target, desc: &PassDesc<'_>) {
        let mut views = Views::kept(target);
        for ((view, a), &(load, _)) in views.colors.iter_mut().zip(&target.colors).zip(desc.colors)
        {
            view.BeginningAccess = loads(load, a.texture.view);
        }
        if let (Some(view), Some(a), Some((load, _))) =
            (&mut views.depth, &target.depth, desc.depth)
        {
            view.DepthBeginningAccess = loads(load, a.texture.view);
            if has_stencil(a) {
                view.StencilBeginningAccess = loads(load, a.texture.view);
            }
        }
        self.begin_views(&views);
    }

    fn begin_views(&mut self, views: &Views) {
        let Some(list) = &self.list4 else {
            return;
        };
        // SAFETY: views of live textures in the states a pass takes.
        unsafe {
            list.BeginRenderPass(
                Some(&views.colors),
                views.depth.as_ref().map(std::ptr::from_ref),
                D3D12_RENDER_PASS_FLAG_ALLOW_UAV_WRITES,
            );
        }
    }

    fn end_views(&mut self) {
        if let Some(list) = &self.list4 {
            // SAFETY: a pass runs.
            unsafe { list.EndRenderPass() };
        }
    }

    fn clear_view(&mut self, a: &Attachment, depth: f32) {
        let mut flags = D3D12_CLEAR_FLAG_DEPTH;
        if has_stencil(a) {
            flags |= D3D12_CLEAR_FLAG_STENCIL;
        }
        // SAFETY: a depth view of a live texture in the write state.
        unsafe {
            self.list
                .ClearDepthStencilView(a.view, flags, depth, 0, None);
        }
    }

    /// What `a` holds isn't needed.
    fn discard(&mut self, a: &Attachment) {
        // One slice of a 3D texture has no subresource of its own.
        if a.texture.dimension == majestix_core::desc::Dimension::D3 {
            return;
        }
        let region = D3D12_DISCARD_REGION {
            NumRects: 0,
            pRects: std::ptr::null(),
            FirstSubresource: a.mip + a.layer * a.texture.mips,
            NumSubresources: 1,
        };
        // SAFETY: a subresource of a live texture in its write state.
        unsafe {
            self.list
                .DiscardResource(a.texture.raw.get(), Some(&raw const region));
        }
    }
}

impl Views {
    fn kept(target: &Target) -> Self {
        let keep = || begin(D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE);
        Self {
            colors: target
                .colors
                .iter()
                .map(|a| D3D12_RENDER_PASS_RENDER_TARGET_DESC {
                    cpuDescriptor: a.view,
                    BeginningAccess: keep(),
                    EndingAccess: ending(),
                })
                .collect(),
            depth: target.depth.as_ref().map(|a| {
                let mut desc = D3D12_RENDER_PASS_DEPTH_STENCIL_DESC {
                    cpuDescriptor: a.view,
                    DepthBeginningAccess: keep(),
                    StencilBeginningAccess: keep(),
                    DepthEndingAccess: ending(),
                    StencilEndingAccess: ending(),
                };
                if !has_stencil(a) {
                    desc.StencilBeginningAccess =
                        begin(D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS);
                    desc.StencilEndingAccess.Type = D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_NO_ACCESS;
                }
                desc
            }),
        }
    }
}

impl Drop for InPass<'_, '_> {
    fn drop(&mut self) {
        if self.passes.is_some() {
            self.rec.end_views();
        }
        for a in &self.dropped {
            self.rec.discard(a);
        }
    }
}

impl<'a> InPass<'_, 'a> {
    pub(crate) const fn recording(&mut self) -> &mut Recording<'a> {
        self.rec
    }
}

impl InPass<'_, '_> {
    /// Draws a fan of `vertices` through indices, where the topology is
    /// gone; `false` when the pipeline draws no fan so.
    fn fan(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) -> bool {
        let rec = &mut *self.rec;
        let data = rec.apply(GRAPHICS);
        if data.topology != Topology::TriangleFan || rec.s.paths.fans {
            return false;
        }
        assert!(
            vertices <= u32::from(FAN),
            "a triangle fan of more than {FAN} vertices"
        );
        let Some(fan) = rec.fan_indices() else {
            return true;
        };
        rec.ready(first, first_instance);
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: fan.gpu,
            SizeInBytes: u32::try_from(fan.size).unwrap_or(0),
            Format: convert::index_format(IndexType::U16),
        };
        // SAFETY: the fan's indices, which live as long as the device.
        unsafe {
            rec.list.IASetIndexBuffer(Some(&raw const view));
            rec.list.DrawIndexedInstanced(
                vertices.saturating_sub(2) * 3,
                instances,
                0,
                first.cast_signed(),
                first_instance,
            );
        }
        rec.lose_index();
        true
    }

    fn indirect(
        &mut self,
        draws: Draws,
        buffer: (&Buffer, u64),
        count: Option<(&Buffer, u64)>,
        max: u32,
    ) {
        let rec = &mut *self.rec;
        for b in [Some(buffer), count].into_iter().flatten() {
            rec.s.check(b.0.id, "buffer");
            rec.touch(b.0, state::INDIRECT_ARGUMENT);
        }
        let data = rec.apply(GRAPHICS);
        assert!(
            data.topology != Topology::TriangleFan || rec.s.paths.fans,
            "indirect triangle fans"
        );
        rec.inputs();
        rec.indirect(draws, buffer, count, max);
    }
}

impl Recording<'_> {
    fn fan_indices(&mut self) -> Option<Buffer> {
        if let Some(fan) = self.s.fan.get() {
            return Some(*fan);
        }
        let indices: Vec<u16> = (0..FAN - 2).flat_map(|i| [i + 1, i + 2, 0]).collect();
        let bytes = numerobis::elem::as_bytes(&indices);
        let made = self.s.make_buffer(&majestix_core::desc::BufferDesc {
            memory: majestix_core::desc::Memory::Upload,
            ..majestix_core::desc::BufferDesc::new(
                bytes.len() as u64,
                majestix_core::desc::BufferUsage::INDEX,
            )
        });
        match made {
            Ok(buffer) => {
                let to = std::ptr::with_exposed_provenance_mut::<u8>(buffer.mapped);
                // SAFETY: the new buffer's mapping, of this size.
                unsafe { to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
                let kept = *self.s.fan.get_or_init(|| buffer);
                if kept != buffer {
                    self.s.retire(buffer.id);
                }
                Some(kept)
            }
            Err(e) => {
                self.failed.get_or_insert(e);
                None
            }
        }
    }
}

impl Commands<Direct3D12> for InPass<'_, '_> {
    fn push_bytes(&mut self, offset: u32, bytes: &[u8]) {
        self.rec.bound.push(GRAPHICS, offset, bytes);
    }

    fn set_viewport(&mut self, viewport: &Viewport) {
        self.rec.viewport(viewport);
    }

    fn set_scissor(&mut self, rect: &Rect) {
        self.rec.scissor(rect);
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

impl<'r, 'a> backend::InPass<'r, 'a, Direct3D12> for InPass<'r, 'a>
where
    'a: 'r,
{
    fn bind_pipeline(&mut self, pipeline: Pipeline) {
        self.rec.pipeline(GRAPHICS, pipeline);
    }

    fn clear_depth(&mut self, depth: f32) {
        let a = self.depth.expect("a pass with a depth attachment");
        if let Some(views) = &self.passes {
            self.rec.end_views();
            self.rec.clear_view(&a, depth);
            self.rec.begin_views(views);
        } else {
            self.rec.clear_view(&a, depth);
        }
    }

    fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        self.rec.vertices(first, buffers);
    }

    fn bind_index_buffer(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        self.rec.indices(buffer, offset, ty);
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        if self.fan(vertices, instances, first_vertex, first_instance) {
            return;
        }
        self.rec.ready(first_vertex, first_instance);
        // SAFETY: a pipeline and what it reads are set.
        unsafe {
            self.rec
                .list
                .DrawInstanced(vertices, instances, first_vertex, first_instance);
        }
    }

    fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        self.rec
            .ready(vertex_offset.cast_unsigned(), first_instance);
        // SAFETY: as for `draw`.
        unsafe {
            self.rec.list.DrawIndexedInstanced(
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
    }

    fn draw_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        self.indirect(Draws::plain(stride), (&buffer, offset), None, count);
    }

    fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, count: u32, stride: u32) {
        self.indirect(Draws::indexed(stride), (&buffer, offset), None, count);
    }

    fn draw_indexed_indirect_count(
        &mut self,
        buffer: Buffer,
        offset: u64,
        counts: Buffer,
        count_offset: u64,
        max: u32,
        stride: u32,
    ) {
        self.indirect(
            Draws::indexed(stride),
            (&buffer, offset),
            Some((&counts, count_offset)),
            max,
        );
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
