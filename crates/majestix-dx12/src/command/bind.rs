//! What is bound. A shadow of it is kept and set on the list where a draw
//! or dispatch needs it, and only what changed: a root signature's change
//! drops every root argument in Direct3D, not in the traits.

use std::ptr::NonNull;

use majestix_core::desc::{IndexType, Topology};
use numerobis::directx::modern::barrier::state;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface as _;

use super::Recording;
use crate::convert;
use crate::handle::{BindSet, Buffer, Home, Pipeline, PipelineData, SetData};
use crate::root::{MAX_PUSH, MAX_SETS, RootLayout};

/// Vertex buffers a pipeline has at most.
pub(crate) const VERTEX_SLOTS: usize = 16;
/// Dynamic uniforms a set has at most.
const DYNAMICS: usize = 8;

/// The two bind points, as indices.
pub(super) const GRAPHICS: usize = 0;
pub(super) const COMPUTE: usize = 1;

#[derive(Clone, Copy)]
struct Bound {
    data: NonNull<SetData>,
    offsets: [u32; DYNAMICS],
}

/// One bind point.
struct Point {
    pipeline: Option<NonNull<PipelineData>>,
    /// The root signature set on the list, by address.
    root: *const RootLayout,
    sets: [Option<Bound>; MAX_SETS],
    /// The sets to bind again, by bit.
    stale: u8,
    push: [u32; MAX_PUSH],
    /// The words of `push` to set.
    fresh: (usize, usize),
    /// The first vertex and instance set last.
    bases: Option<[u32; 2]>,
    /// Everything is on the list.
    clean: bool,
}

impl Default for Point {
    fn default() -> Self {
        Self {
            pipeline: None,
            root: std::ptr::null(),
            sets: [None; MAX_SETS],
            stale: 0,
            push: [0; MAX_PUSH],
            fresh: (MAX_PUSH, 0),
            bases: None,
            clean: false,
        }
    }
}

/// What is bound at both points.
pub(super) struct State {
    points: [Point; 2],
    /// The pipeline set on the list, whose slot both points share.
    pso: *mut std::ffi::c_void,
    vertex: [Option<(Buffer, u64)>; VERTEX_SLOTS],
    vertex_stale: bool,
    /// The strides the vertex buffers were set with, by address.
    strides: *const [u32],
    index: Option<(Buffer, u64, IndexType)>,
    index_stale: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            points: Default::default(),
            pso: std::ptr::null_mut(),
            vertex: [None; VERTEX_SLOTS],
            vertex_stale: false,
            strides: std::ptr::slice_from_raw_parts(std::ptr::null(), 0),
            index: None,
            index_stale: false,
        }
    }
}

impl State {
    /// Sets push constants at `point`.
    pub fn push(&mut self, point: usize, offset: u32, bytes: &[u8]) {
        let p = &mut self.points[point];
        let first = offset as usize / 4;
        let end = first + bytes.len() / 4;
        assert!(
            offset.is_multiple_of(4) && bytes.len().is_multiple_of(4) && end <= MAX_PUSH,
            "{} push constant bytes at {offset}: words, {} bytes at most",
            bytes.len(),
            MAX_PUSH * 4
        );
        for (word, b) in p.push[first..end].iter_mut().zip(bytes.as_chunks().0) {
            *word = u32::from_ne_bytes(*b);
        }
        p.fresh = (p.fresh.0.min(first), p.fresh.1.max(end));
        p.clean = false;
    }
}

impl Recording<'_> {
    pub(super) fn pipeline(&mut self, point: usize, pipeline: Pipeline) {
        self.s.check(pipeline.id, "pipeline");
        // SAFETY: a live pipeline's data, which stays until this recording
        // has run.
        let data = unsafe { pipeline.data.as_ref() };
        assert!(
            data.compute == (point == COMPUTE),
            "a compute pipeline in a pass, or a graphics one outside"
        );
        let p = &mut self.bound.points[point];
        if p.pipeline != Some(pipeline.data) {
            p.pipeline = Some(pipeline.data);
            p.clean = false;
            // It may write other bindings of the same sets.
            if self.touched.is_some() {
                p.stale = u8::MAX;
            }
        }
    }

    pub(super) fn set(&mut self, point: usize, index: u32, set: &BindSet, offsets: &[u32]) {
        self.s.check(set.id, "bind set");
        // SAFETY: as for pipelines.
        let data = unsafe { set.data.as_ref() };
        assert!(
            offsets.len() == data.dynamics.len() && offsets.len() <= DYNAMICS,
            "{} offsets for {} dynamic uniforms",
            offsets.len(),
            data.dynamics.len()
        );
        let mut bound = Bound {
            data: set.data,
            offsets: [0; DYNAMICS],
        };
        for ((to, &offset), &(_, most)) in bound.offsets.iter_mut().zip(offsets).zip(&data.dynamics)
        {
            assert!(
                u64::from(offset) <= most && offset % 256 == 0,
                "a dynamic offset past its buffer or off 256-byte steps"
            );
            *to = offset;
        }
        let p = &mut self.bound.points[point];
        p.sets[index as usize] = Some(bound);
        p.stale |= 1 << index;
        p.clean = false;
    }

    /// The bound sets are bound again: what they hold may have changed.
    pub(super) fn rebind(&mut self) {
        for p in &mut self.bound.points {
            p.stale = u8::MAX;
            p.clean = false;
        }
        if self.touched.is_some() {
            self.bound.vertex_stale = true;
            self.bound.index_stale = true;
        }
    }

    /// Nothing is on the list any more, but it stays bound.
    pub(super) fn forget_bindings(&mut self) {
        self.rebind();
        for p in &mut self.bound.points {
            p.root = std::ptr::null();
        }
        self.bound.pso = std::ptr::null_mut();
        self.bound.vertex_stale = true;
        self.bound.index_stale = true;
    }

    /// Sets on the list what `point`'s next command needs.
    #[inline]
    pub(super) fn apply(&mut self, point: usize) -> &PipelineData {
        let p = &self.bound.points[point];
        let data = p.pipeline.expect("a pipeline is bound first");
        if !p.clean {
            self.apply_changes(point, data);
        }
        // SAFETY: as in `pipeline`.
        unsafe { data.as_ref() }
    }

    #[cold]
    #[inline(never)]
    fn apply_changes(&mut self, point: usize, pipeline: NonNull<PipelineData>) {
        // SAFETY: as in `pipeline`.
        let data = unsafe { pipeline.as_ref() };
        let compute = point == COMPUTE;
        let list = &self.list;
        if self.bound.pso != data.raw.as_raw() {
            self.bound.pso = data.raw.as_raw();
            // SAFETY: a live pipeline.
            unsafe { list.SetPipelineState(&data.raw) };
            if !compute {
                let t = match data.topology {
                    Topology::TriangleFan if !self.s.paths.fans => Topology::TriangleList,
                    t => t,
                };
                // SAFETY: an open list.
                unsafe { list.IASetPrimitiveTopology(convert::topology(t)) };
            }
            // The other point's pipeline is off the list.
            self.bound.points[1 - point].clean = false;
        }
        let root = &*data.root;
        let p = &mut self.bound.points[point];
        if !std::ptr::eq(p.root, root) {
            p.root = root;
            // SAFETY: the pipeline's own root signature.
            unsafe {
                if compute {
                    list.SetComputeRootSignature(&root.raw);
                } else {
                    list.SetGraphicsRootSignature(&root.raw);
                }
            }
            p.stale = u8::MAX;
            p.fresh = (0, MAX_PUSH);
            p.bases = None;
        }
        if let Some((parameter, words)) = root.push {
            let (first, end) = (p.fresh.0, p.fresh.1.min(words as usize));
            if first < end {
                let count = u32::try_from(end - first).unwrap_or(0);
                let from = p.push[first..end].as_ptr().cast();
                let at = u32::try_from(first).unwrap_or(0);
                // SAFETY: `count` words inside the parameter's.
                unsafe {
                    if compute {
                        list.SetComputeRoot32BitConstants(parameter, count, from, at);
                    } else {
                        list.SetGraphicsRoot32BitConstants(parameter, count, from, at);
                    }
                }
            }
        }
        p.fresh = (MAX_PUSH, 0);
        // A set the shaders use nothing of may be anything, as in Vulkan: of
        // another layout, or with a texture being drawn into. It waits for a
        // pipeline that uses it.
        let used = data.sets & u32::from(u8::MAX);
        let stale = u32::from(p.stale) & used;
        p.stale &= !u8::try_from(used).unwrap_or(0);
        p.clean = true;
        let sets = p.sets;
        bind_sets(list, compute, root, &sets, stale);
        if self.touched.is_none() && data.written.is_empty() {
            return;
        }
        for (index, bound) in (0..).zip(&sets) {
            if let Some(bound) = bound
                && stale & (1 << index) != 0
            {
                // SAFETY: a live set's data, as for pipelines.
                self.uses(index, unsafe { bound.data.as_ref() }, data);
            }
        }
    }

    /// `pipeline` uses the buffers of `set` as set `index`.
    fn uses(&mut self, index: u32, set: &SetData, pipeline: &PipelineData) {
        for b in &set.buffers {
            let written = b.storage && pipeline.written.contains(&(index, b.binding));
            assert!(
                !written || b.buffer.home == Home::Free,
                "a shader writes (or doesn't declare `readonly`) set {index} binding {}, a \
                 buffer in upload memory",
                b.binding
            );
            let used = if written {
                state::UNORDERED_ACCESS
            } else if set
                .layout
                .iter()
                .any(|e| e.binding == b.binding && is_uniform(e.kind))
            {
                state::VERTEX_AND_CONSTANT_BUFFER
            } else {
                state::PIXEL_SHADER_RESOURCE | state::NON_PIXEL_SHADER_RESOURCE
            };
            self.touch(&b.buffer, used);
        }
    }

    /// Readies a draw: its first vertex and instance go where the shader
    /// reads them, below shader model 6.8.
    #[inline]
    pub(super) fn ready(&mut self, first_vertex: u32, first_instance: u32) {
        self.apply(GRAPHICS);
        self.inputs();
        let p = &mut self.bound.points[GRAPHICS];
        // SAFETY: the root layout just applied, its pipeline's.
        let root = unsafe { &*p.root };
        if let Some(parameter) = root.bases
            && p.bases != Some([first_vertex, first_instance])
        {
            let bases = [first_vertex, first_instance];
            p.bases = Some(bases);
            // SAFETY: the parameter's two words.
            unsafe {
                self.list
                    .SetGraphicsRoot32BitConstants(parameter, 2, bases.as_ptr().cast(), 0);
            }
        }
    }

    /// An indirect draw set the bases itself.
    pub(super) fn lose_bases(&mut self) {
        self.bound.points[GRAPHICS].bases = None;
    }

    /// Sets the vertex and index buffers that changed.
    #[inline]
    pub(super) fn inputs(&mut self) {
        let Some(data) = self.bound.points[GRAPHICS].pipeline else {
            return;
        };
        // SAFETY: as in `pipeline`.
        let strides = &*unsafe { data.as_ref() }.strides;
        if self.bound.vertex_stale || !std::ptr::eq(self.bound.strides, strides) {
            self.apply_vertices(strides);
        }
        if self.bound.index_stale {
            self.apply_index();
        }
    }

    fn apply_vertices(&mut self, strides: &[u32]) {
        self.bound.vertex_stale = false;
        self.bound.strides = strides;
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); VERTEX_SLOTS];
        let bound = self.bound.vertex;
        for ((view, &stride), bound) in views.iter_mut().zip(strides).zip(&bound) {
            if let Some((buffer, offset)) = bound {
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: buffer.gpu + offset,
                    SizeInBytes: size_after(buffer, *offset),
                    StrideInBytes: stride,
                };
                self.touch(buffer, state::VERTEX_AND_CONSTANT_BUFFER);
            }
        }
        if !strides.is_empty() {
            // SAFETY: ranges of live buffers.
            unsafe {
                self.list
                    .IASetVertexBuffers(0, Some(&views[..strides.len()]));
            }
        }
    }

    fn apply_index(&mut self) {
        self.bound.index_stale = false;
        let Some((buffer, offset, ty)) = self.bound.index else {
            return;
        };
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: buffer.gpu + offset,
            SizeInBytes: size_after(&buffer, offset),
            Format: convert::index_format(ty),
        };
        // SAFETY: a range of a live buffer.
        unsafe { self.list.IASetIndexBuffer(Some(&raw const view)) };
        self.touch(&buffer, state::INDEX_BUFFER);
    }

    pub(super) fn vertices(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        for (slot, &(buffer, offset)) in (first as usize..).zip(buffers) {
            self.s.check(buffer.id, "vertex buffer");
            let bound = Some((buffer, offset));
            if self.bound.vertex[slot] != bound {
                self.bound.vertex[slot] = bound;
                self.bound.vertex_stale = true;
            }
        }
    }

    pub(super) fn indices(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        self.s.check(buffer.id, "index buffer");
        let bound = Some((buffer, offset, ty));
        if self.bound.index != bound {
            self.bound.index = bound;
            self.bound.index_stale = true;
        }
    }

    /// Another index buffer is on the list than the one bound.
    pub(super) fn lose_index(&mut self) {
        self.bound.index_stale = true;
    }
}

const fn is_uniform(kind: majestix_core::desc::BindingKind) -> bool {
    use majestix_core::desc::BindingKind as K;
    matches!(kind, K::Uniform | K::UniformDynamic)
}

/// Sets the root arguments of the `stale` ones among `sets`.
fn bind_sets(
    list: &ID3D12GraphicsCommandList,
    compute: bool,
    root: &RootLayout,
    sets: &[Option<Bound>; MAX_SETS],
    stale: u32,
) {
    for (index, (slots, bound)) in root.sets.iter().zip(sets).enumerate() {
        let Some(bound) = bound else {
            continue;
        };
        if stale & (1 << index) == 0 {
            continue;
        }
        // SAFETY: a live set's data, as for pipelines.
        let set = unsafe { bound.data.as_ref() };
        debug_assert_eq!(
            slots.dynamics.len(),
            set.dynamics.len(),
            "set {index} of another layout than the pipeline's"
        );
        let table = |parameter: u32, ptr: u64| {
            let at = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
            // SAFETY: descriptors of the bound heaps, laid out as the
            // parameter's ranges.
            unsafe {
                if compute {
                    list.SetComputeRootDescriptorTable(parameter, at);
                } else {
                    list.SetGraphicsRootDescriptorTable(parameter, at);
                }
            }
        };
        if let (Some(parameter), Some((_, at))) = (slots.views, set.views) {
            table(parameter, at);
        }
        if let (Some(parameter), Some((_, at))) = (slots.samplers, &set.samplers) {
            table(parameter, *at);
        }
        for ((&parameter, &(gpu, _)), &offset) in
            slots.dynamics.iter().zip(&set.dynamics).zip(&bound.offsets)
        {
            let at = gpu + u64::from(offset);
            // SAFETY: a range of a live buffer (checked when bound).
            unsafe {
                if compute {
                    list.SetComputeRootConstantBufferView(parameter, at);
                } else {
                    list.SetGraphicsRootConstantBufferView(parameter, at);
                }
            }
        }
    }
}

/// The bytes of `buffer` from `offset` on, as a view takes them.
fn size_after(buffer: &Buffer, offset: u64) -> u32 {
    u32::try_from(buffer.size.saturating_sub(offset)).unwrap_or(u32::MAX)
}
