//! What is bound. A shadow of it is kept and set on the context where a
//! draw or dispatch needs it, and only what changed.
//!
//! The runtime takes a resource off every register it can be read from as
//! soon as it can be written, so the shadow would lie. Hence whatever ends
//! up written starts from a context without readers: passes clear it, and a
//! new list of written resources takes every read one off first.

use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};

use majestix_core::Id;
use majestix_core::desc::{IndexType, Rect, Topology, Viewport};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D11::*;
use windows::core::Interface;

use super::Recording;
use crate::convert;
use crate::error::Result;
use crate::handle::{
    BindSet, Buffer, BufferData, Drawing, Held, Pipeline, PipelineData, Program, SetData, Slot,
    TextureData,
};
use crate::memory::constants::{Range, User};
use crate::pipeline::{MAX_PUSH, MAX_SETS};

/// Vertex buffers a pipeline has at most.
pub(crate) const VERTEX_SLOTS: usize = 16;
/// Dynamic uniforms a set has at most.
const DYNAMICS: usize = 8;
/// Registers of a stage: views read, samplers, constant buffers; and those
/// written, which all stages of a pass share.
const READS: usize = 128;
const SAMPLERS: usize = 16;
const UNIFORMS: usize = 14;
const WRITES: usize = 64;

/// The two bind points, as indices.
pub(super) const GRAPHICS: usize = 0;
pub(super) const COMPUTE: usize = 1;

/// The stages, as indices of their registers.
const VERTEX: usize = 0;
const FRAGMENT: usize = 1;
const KERNEL: usize = 2;

/// An interface by its address, not counted.
type Raw = *mut c_void;

/// `raw` as the calls take it.
fn interfaces<T: Interface>(raw: &[Raw]) -> &[Option<T>] {
    const { assert!(size_of::<Option<T>>() == size_of::<Raw>()) };
    // SAFETY: an interface option is laid out as its pointer, null for
    // `None`; borrowed, so no reference is let go.
    unsafe { std::slice::from_raw_parts(raw.as_ptr().cast(), raw.len()) }
}

/// A constant buffer as `u32` first constant and count (0: all of it).
type Uniform = (Raw, u32, u32);

/// One stage's registers, as the context has them.
struct Registers {
    reads: [Raw; READS],
    /// Past the last one set.
    top: usize,
    samplers: [Raw; SAMPLERS],
    uniforms: [Uniform; UNIFORMS],
}

impl Default for Registers {
    fn default() -> Self {
        Self {
            reads: [null_mut(); READS],
            top: 0,
            samplers: [null_mut(); SAMPLERS],
            uniforms: [(null_mut(), 0, 0); UNIFORMS],
        }
    }
}

/// The shaders and state objects on the context.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Objects {
    vertex: Raw,
    fragment: Raw,
    layout: Raw,
    blend: Raw,
    depth: Raw,
    raster: Raw,
    kernel: Raw,
    topology: Option<Topology>,
}

const NOTHING: Objects = Objects {
    vertex: null_mut(),
    fragment: null_mut(),
    layout: null_mut(),
    blend: null_mut(),
    depth: null_mut(),
    raster: null_mut(),
    kernel: null_mut(),
    topology: None,
};

#[derive(Clone, Copy)]
struct Bound {
    data: NonNull<SetData>,
    offsets: [u32; DYNAMICS],
}

/// One bind point.
struct Point {
    pipeline: Option<NonNull<PipelineData>>,
    sets: [Option<Bound>; MAX_SETS],
    push: [u8; MAX_PUSH],
    /// Push constants, and all else, are on the context.
    pushed: bool,
    clean: bool,
    /// The ring's count when push constants and bases went there.
    push_generation: u64,
    bases: Option<([u32; 2], u64)>,
    /// The uniforms that were copied, and at which count of writes.
    copies: Vec<(NonNull<BufferData>, u64)>,
    /// What the shaders write, and the written textures they sample.
    buffers: Vec<NonNull<BufferData>>,
    textures: Vec<NonNull<TextureData>>,
    twins: Vec<NonNull<TextureData>>,
}

impl Default for Point {
    fn default() -> Self {
        Self {
            pipeline: None,
            sets: [None; MAX_SETS],
            push: [0; MAX_PUSH],
            pushed: false,
            clean: false,
            push_generation: 0,
            bases: None,
            copies: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            twins: Vec::new(),
        }
    }
}

/// What is bound at both points.
pub(super) struct State {
    points: [Point; 2],
    stages: [Registers; 3],
    objects: Objects,
    /// Per point: the written views, and whether there are any.
    writes: [([Raw; WRITES], bool); 2],
    vertex: [Option<(Buffer, u64)>; VERTEX_SLOTS],
    vertex_stale: bool,
    /// The strides the vertex buffers were set with, by address.
    strides: *const [u32],
    index: Option<(Buffer, u64, IndexType)>,
    index_stale: bool,
    viewport: D3D11_VIEWPORT,
    scissor: RECT,
    view_stale: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            points: Default::default(),
            stages: Default::default(),
            objects: NOTHING,
            writes: [([null_mut(); WRITES], false); 2],
            vertex: [None; VERTEX_SLOTS],
            vertex_stale: false,
            strides: std::ptr::slice_from_raw_parts(std::ptr::null(), 0),
            index: None,
            index_stale: false,
            viewport: D3D11_VIEWPORT::default(),
            scissor: RECT::default(),
            view_stale: false,
        }
    }
}

/// A constant buffer uniforms are copied into, and what it holds: a
/// buffer's bytes from an offset, at its count of writes.
pub(crate) struct Copied {
    raw: ID3D11Buffer,
    holds: Option<(Id, u64, u64)>,
}

impl State {
    /// Sets push constants at `point`.
    pub fn push(&mut self, point: usize, offset: u32, bytes: &[u8]) {
        let p = &mut self.points[point];
        let first = offset as usize;
        let end = first + bytes.len();
        assert!(
            offset.is_multiple_of(4) && bytes.len().is_multiple_of(4) && end <= MAX_PUSH,
            "{} push constant bytes at {offset}: words, {MAX_PUSH} bytes at most",
            bytes.len()
        );
        if p.push[first..end] != *bytes {
            p.push[first..end].copy_from_slice(bytes);
            p.pushed = false;
        }
    }

    pub fn set_viewport(&mut self, v: &Viewport) {
        self.viewport = D3D11_VIEWPORT {
            TopLeftX: v.x,
            TopLeftY: v.y,
            Width: v.width,
            Height: v.height,
            MinDepth: v.min_depth,
            MaxDepth: v.max_depth,
        };
        self.view_stale = true;
    }

    pub fn set_scissor(&mut self, r: &Rect) {
        let end = |start: i32, len: u32| start.saturating_add_unsigned(len);
        self.scissor = RECT {
            left: r.x,
            top: r.y,
            right: end(r.x, r.width),
            bottom: end(r.y, r.height),
        };
        self.view_stale = true;
    }

    /// Nothing is on the context any more, but it stays bound.
    fn forget(&mut self) {
        for stage in &mut self.stages {
            let top = std::mem::take(&mut stage.top);
            stage.reads[..top].fill(null_mut());
            stage.samplers = [null_mut(); SAMPLERS];
            stage.uniforms = [(null_mut(), 0, 0); UNIFORMS];
        }
        self.objects = NOTHING;
        for (views, any) in &mut self.writes {
            if std::mem::take(any) {
                views.fill(null_mut());
            }
        }
        for p in &mut self.points {
            p.clean = false;
            p.pushed = false;
            p.bases = None;
        }
        self.vertex_stale = true;
        self.index_stale = true;
        self.view_stale = true;
    }

    /// A draw or dispatch at `point` wrote what its shaders write.
    #[inline]
    pub fn wrote(&self, point: usize) {
        let p = &self.points[point];
        // SAFETY (both): data of live handles, which stays while the
        // recording is open.
        for b in &p.buffers {
            unsafe { b.as_ref() }.wrote();
        }
        for t in &p.textures {
            unsafe { t.as_ref() }.stale.set(true);
        }
    }
}

/// What `slot` names in `sets`.
fn held(sets: &[Option<Bound>; MAX_SETS], slot: Slot) -> (&Held, &[u32; DYNAMICS]) {
    let bound = sets[slot.set].as_ref().expect("a set the shaders use");
    // SAFETY: a live set's data, which stays while the recording is open.
    let set = unsafe { bound.data.as_ref() };
    (&set.entries[slot.entry], &bound.offsets)
}

impl Recording<'_> {
    /// Makes the context's state this recording's: another may have run
    /// since.
    #[inline]
    pub(super) fn own(&mut self) {
        if self.s.owner.get() != self.serial {
            self.take();
        }
    }

    #[cold]
    fn take(&mut self) {
        self.s.owner.set(self.serial);
        self.clear_context();
        if let Some(pass) = &self.pass {
            // SAFETY: the pass's live views.
            unsafe {
                self.s
                    .context
                    .OMSetRenderTargets(Some(&pass.colors), pass.depth.as_ref());
            }
        }
    }

    /// Takes everything off the context, which is this recording's.
    pub(super) fn clear_context(&mut self) {
        // SAFETY: a live context.
        unsafe { self.s.context.ClearState() };
        self.bound.forget();
    }

    pub(super) fn pipeline(&mut self, point: usize, pipeline: Pipeline) {
        self.s.check(pipeline.id, "pipeline");
        let compute = matches!(pipeline.data().program, Program::Compute(_));
        assert!(
            compute == (point == COMPUTE),
            "a compute pipeline in a pass, or a graphics one outside"
        );
        let p = &mut self.bound.points[point];
        if p.pipeline != Some(pipeline.data) {
            p.pipeline = Some(pipeline.data);
            p.clean = false;
            p.pushed = false;
            p.bases = None;
        }
    }

    pub(super) fn set(&mut self, point: usize, index: u32, set: &BindSet, offsets: &[u32]) {
        self.s.check(set.id, "bind set");
        let data = set.data();
        assert!(
            offsets.len() == data.dynamics && offsets.len() <= DYNAMICS,
            "{} offsets for {} dynamic uniforms",
            offsets.len(),
            data.dynamics
        );
        let mut bound = Bound {
            data: set.data,
            offsets: [0; DYNAMICS],
        };
        if !offsets.is_empty() {
            for held in &data.entries {
                if let Held::Uniform {
                    buffer,
                    size,
                    dynamic: Some(i),
                    ..
                } = held
                {
                    let offset = offsets[*i];
                    assert!(
                        u64::from(offset) + size <= buffer.size && offset.is_multiple_of(256),
                        "a dynamic offset past its buffer or off 256-byte steps"
                    );
                    bound.offsets[*i] = offset;
                }
            }
        }
        let p = &mut self.bound.points[point];
        let slot = &mut p.sets[index as usize];
        let same = slot.is_some_and(|b| b.data == bound.data && b.offsets == bound.offsets);
        if !same {
            *slot = Some(bound);
            p.clean = false;
        }
    }

    /// Sets on the context what `point`'s next command needs; `false` when
    /// that failed, which `finish` tells.
    #[inline]
    pub(super) fn apply(&mut self, point: usize) -> bool {
        self.own();
        self.s.room();
        let p = &self.bound.points[point];
        let data = p.pipeline.expect("a pipeline is bound first");
        // SAFETY (both): data of live handles, which stays while the
        // recording is open.
        let data = unsafe { data.as_ref() };
        let changed = |(b, writes): &(NonNull<BufferData>, u64)| {
            unsafe { b.as_ref() }.writes.get() != *writes
        };
        if !p.clean || p.copies.iter().any(changed) {
            let applied = self.apply_changes(point, data);
            if !self.went(applied) {
                return false;
            }
        }
        let p = &self.bound.points[point];
        if data.push > 0 && (!p.pushed || p.push_generation != self.s.constants.generation.get()) {
            let pushed = self.apply_push(point, data);
            if !self.went(pushed) {
                return false;
            }
        }
        if !self.bound.points[point].twins.is_empty() {
            self.refresh_twins(point);
        }
        true
    }

    /// Brings the copies that are sampled up to date.
    fn refresh_twins(&self, point: usize) {
        for t in &self.bound.points[point].twins {
            // SAFETY: a live texture's data, as above.
            let t = unsafe { t.as_ref() };
            if let Some(twin) = &*t.twin.borrow()
                && t.stale.replace(false)
            {
                // SAFETY: two live textures of one description.
                unsafe { self.s.context.CopyResource(&twin.raw, &t.raw) };
            }
        }
    }

    fn apply_push(&mut self, point: usize, data: &PipelineData) -> Result<()> {
        let user = if point == COMPUTE {
            User::Compute
        } else {
            User::Graphics
        };
        if data.stages.iter().any(|s| s.push.is_some()) {
            let bytes = &self.bound.points[point].push[..data.push];
            let range = self.s.small(user, bytes)?;
            for (stage, s) in stages(point).zip(&data.stages) {
                if let Some(register) = s.push {
                    self.set_constants(stage, register, &range);
                }
            }
        }
        let p = &mut self.bound.points[point];
        p.pushed = true;
        p.push_generation = self.s.constants.generation.get();
        Ok(())
    }

    fn set_constants(&mut self, stage: usize, register: usize, range: &Range) {
        let uniform = (range.0.as_raw(), range.1, range.2);
        self.set_uniforms(stage, &[(register, uniform)]);
    }

    #[cold]
    #[inline(never)]
    fn apply_changes(&mut self, point: usize, data: &PipelineData) -> Result<()> {
        self.set_objects(data);
        let sets = self.bound.points[point].sets;
        for (index, layout) in data.sets.iter().enumerate() {
            if data.used & (1 << index) != 0 {
                let bound = sets[index].expect("every set the shaders use is bound");
                // SAFETY: a live set's data, which stays while the
                // recording is open.
                let set = unsafe { bound.data.as_ref() };
                assert!(
                    set.layout == *layout,
                    "set {index} of another layout than the pipeline's"
                );
            }
        }
        let p = &mut self.bound.points[point];
        p.copies.clear();
        p.buffers.clear();
        p.textures.clear();
        p.twins.clear();
        if data.writes || self.bound.writes[point].1 {
            self.apply_writes(point, data, &sets);
        }
        for (stage, s) in stages(point).zip(&data.stages) {
            self.apply_reads(point, stage, &s.reads, &sets)?;
            self.apply_uniforms(point, stage, &s.uniforms, &sets)?;
        }
        self.bound.points[point].clean = true;
        Ok(())
    }

    fn set_objects(&mut self, data: &PipelineData) {
        let context = &self.s.context;
        let on = &mut self.bound.objects;
        match &data.program {
            Program::Compute(shader) => {
                if on.kernel != shader.as_raw() {
                    on.kernel = shader.as_raw();
                    // SAFETY: a live shader.
                    unsafe { context.CSSetShader(shader, None) };
                }
            }
            Program::Graphics(drawing) => set_drawing(context, on, drawing),
        }
    }

    /// Sets what the shaders write, after taking off all they read.
    fn apply_writes(
        &mut self,
        point: usize,
        data: &PipelineData,
        sets: &[Option<Bound>; MAX_SETS],
    ) {
        let mut views = [null_mut(); WRITES];
        let p = &mut self.bound.points[point];
        for &slot in data.stages.iter().flat_map(|s| &s.writes) {
            views[slot.register] = match held(sets, slot).0 {
                Held::Storage { buffer, write, .. } => {
                    let write = write.as_ref().unwrap_or_else(|| {
                        panic!(
                            "a shader writes (or doesn't declare `readonly`) set {} binding {}, \
                             a buffer in upload memory",
                            slot.set, data.sets[slot.set][slot.entry].binding
                        )
                    });
                    p.buffers.push(buffer.data);
                    write.as_raw()
                }
                Held::Image { texture, write } => {
                    p.textures.push(texture.data);
                    write.as_raw()
                }
                _ => unreachable!("the pipeline's layout has a written resource here"),
            };
        }
        let (on, any) = &mut self.bound.writes[point];
        if *on == views {
            return;
        }
        let differs = |i: &usize| on[*i] != views[*i];
        let first = (0..WRITES).find(differs).unwrap_or(0);
        let end = (0..WRITES).rfind(differs).map_or(0, |i| i + 1);
        *on = views;
        *any = views.iter().any(|v| !v.is_null());
        let any = *any;
        for stage in stages(point) {
            self.drop_reads(stage);
        }
        let context = &self.s.context;
        let count = |n: usize| u32::try_from(n).expect("a register");
        if point == COMPUTE {
            let views = interfaces(&views[first..end]);
            // SAFETY: live views and nulls, none with a counter.
            unsafe {
                context.CSSetUnorderedAccessViews(
                    count(first),
                    count(views.len()),
                    Some(views.as_ptr()),
                    None,
                );
            }
            return;
        }
        let Some(pass) = &self.pass else {
            return;
        };
        if !any {
            // SAFETY: the pass's live views; written ones go with the call.
            unsafe { context.OMSetRenderTargets(Some(&pass.colors), pass.depth.as_ref()) };
            return;
        }
        // All at once: what the call doesn't name is taken off.
        let is_set = |i: &usize| !views[*i].is_null();
        let first = (0..WRITES).find(is_set).unwrap_or(0);
        let end = (0..WRITES).rfind(is_set).map_or(0, |i| i + 1);
        assert!(
            first >= pass.colors.len(),
            "written resources where the pass has colour attachments"
        );
        let views = interfaces(&views[first..end]);
        // SAFETY: the pass's live views, and those above.
        unsafe {
            context.OMSetRenderTargetsAndUnorderedAccessViews(
                Some(&pass.colors),
                pass.depth.as_ref(),
                count(first),
                count(views.len()),
                Some(views.as_ptr()),
                None,
            );
        }
    }

    /// Takes off all that `stage` reads.
    fn drop_reads(&mut self, stage: usize) {
        let on = &mut self.bound.stages[stage];
        let top = std::mem::take(&mut on.top);
        if top > 0 {
            on.reads[..top].fill(null_mut());
            set_reads(&self.s.context, stage, 0, &on.reads[..top]);
        }
    }

    fn apply_reads(
        &mut self,
        point: usize,
        stage: usize,
        slots: &[Slot],
        sets: &[Option<Bound>; MAX_SETS],
    ) -> Result<()> {
        let p = &mut self.bound.points[point];
        let on = &mut self.bound.stages[stage];
        // The registers that change, and the samplers'.
        let mut reads = Changed::default();
        let mut samplers = Changed::default();
        for &slot in slots {
            let read = match held(sets, slot).0 {
                Held::Storage { buffer, read, .. } | Held::Texels { buffer, read } => {
                    assert!(
                        !p.buffers.contains(&buffer.data),
                        "a shader reads a buffer that another binding of the same draw or \
                         dispatch writes"
                    );
                    read.as_raw()
                }
                Held::Sampled {
                    texture,
                    read,
                    sampler,
                } => {
                    if let Some(register) = slot.sampler {
                        samplers.set(&mut on.samplers, register, sampler.as_raw());
                    }
                    if p.textures.contains(&texture.data) {
                        self.s.make_twin(texture)?;
                        if !p.twins.contains(&texture.data) {
                            p.twins.push(texture.data);
                        }
                        let twin = texture.data().twin.borrow();
                        twin.as_ref().map_or(read.as_raw(), |t| t.read.as_raw())
                    } else {
                        read.as_raw()
                    }
                }
                _ => unreachable!("the pipeline's layout has a read resource here"),
            };
            reads.set(&mut on.reads, slot.register, read);
            on.top = on.top.max(slot.register + 1);
        }
        let context = &self.s.context;
        if let Some((first, end)) = reads.range() {
            set_reads(context, stage, first, &on.reads[first..end]);
        }
        if let Some((first, end)) = samplers.range() {
            let views = Some(interfaces(&on.samplers[first..end]));
            let first = u32::try_from(first).expect("a register");
            // SAFETY: live samplers and nulls.
            unsafe {
                match stage {
                    VERTEX => context.VSSetSamplers(first, views),
                    FRAGMENT => context.PSSetSamplers(first, views),
                    _ => context.CSSetSamplers(first, views),
                }
            }
        }
        Ok(())
    }

    fn apply_uniforms(
        &mut self,
        point: usize,
        stage: usize,
        slots: &[Slot],
        sets: &[Option<Bound>; MAX_SETS],
    ) -> Result<()> {
        let mut wanted = [(0, (null_mut(), 0, 0)); UNIFORMS];
        for (to, &slot) in wanted.iter_mut().zip(slots) {
            let (
                Held::Uniform {
                    buffer,
                    offset,
                    size,
                    dynamic,
                },
                offsets,
            ) = held(sets, slot)
            else {
                unreachable!("the pipeline's layout has a uniform here");
            };
            let offset = offset + dynamic.map_or(0, |i| u64::from(offsets[i]));
            let data = buffer.data();
            let count = |bytes: u64| u32::try_from(bytes / 16).expect("4096 at most");
            // Ranges are whole 256 bytes, as such buffers are.
            let constants = count(size.next_multiple_of(256));
            let uniform = match &data.raw {
                Some(raw) if data.constants => {
                    let first = u32::try_from(offset / 16).expect("inside the buffer");
                    (raw.as_raw(), first, constants)
                }
                _ => {
                    let p = &mut self.bound.points[point];
                    p.copies.push((buffer.data, data.writes.get()));
                    (
                        self.copy_uniform((stage, slot.register), buffer, offset, *size)?,
                        0,
                        0,
                    )
                }
            };
            *to = (slot.register, uniform);
        }
        self.set_uniforms(stage, &wanted[..slots.len()]);
        Ok(())
    }

    /// Copies a uniform range into the constant buffer of its register,
    /// unless it is what that holds.
    fn copy_uniform(
        &self,
        (stage, register): (usize, usize),
        buffer: &Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Raw> {
        let s = self.s;
        let size = size.next_multiple_of(16);
        let bytes = u32::try_from(size).expect("64 KiB at most");
        let mut all = s.copied.borrow_mut();
        let key = (stage, register, bytes);
        let copied = match all.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(Copied {
                raw: s.raw_buffer(&D3D11_BUFFER_DESC {
                    ByteWidth: bytes,
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0.cast_unsigned(),
                    ..Default::default()
                })?,
                holds: None,
            }),
        };
        let data = buffer.data();
        let holds = Some((buffer.id, offset, data.writes.get()));
        if copied.holds != holds {
            copied.holds = holds;
            match (&data.host, &data.raw) {
                (Some(host), _) => {
                    s.fetch(data, offset, size)?;
                    let from = host.range(offset, size).as_ptr().cast();
                    // SAFETY: the whole buffer from as many bytes.
                    unsafe {
                        s.context
                            .UpdateSubresource(&copied.raw, 0, None, from, 0, 0);
                    }
                }
                (None, Some(raw)) => s.copy_raw((&copied.raw, 0), (raw, offset), size),
                (None, None) => {}
            }
        }
        Ok(copied.raw.as_raw())
    }

    /// Sets `wanted`, by register, where the context has something else.
    fn set_uniforms(&mut self, stage: usize, wanted: &[(usize, Uniform)]) {
        let on = &mut self.bound.stages[stage].uniforms;
        let mut changed = Changed::default();
        for &(register, uniform) in wanted {
            changed.set(on, register, uniform);
        }
        let Some((first, end)) = changed.range() else {
            return;
        };
        let mut raw = [null_mut(); UNIFORMS];
        let (mut firsts, mut counts) = ([0; UNIFORMS], [0; UNIFORMS]);
        let count = end - first;
        for (i, &(r, from, len)) in on[first..end].iter().enumerate() {
            raw[i] = r;
            firsts[i] = from;
            // All of a small one: reads past its end give 0.
            counts[i] = if len == 0 { 4096 } else { len };
        }
        let buffers = interfaces::<ID3D11Buffer>(&raw[..count]);
        let first = u32::try_from(first).expect("a register");
        if self.s.paths.constants
            && let Some(context) = &self.s.context1
        {
            let n = u32::try_from(count).expect("a register");
            let buffers = Some(buffers.as_ptr());
            let (firsts, counts) = (Some(firsts.as_ptr()), Some(counts.as_ptr()));
            // SAFETY: live buffers and nulls, `n` of each array.
            unsafe {
                match stage {
                    VERTEX => context.VSSetConstantBuffers1(first, n, buffers, firsts, counts),
                    FRAGMENT => context.PSSetConstantBuffers1(first, n, buffers, firsts, counts),
                    _ => context.CSSetConstantBuffers1(first, n, buffers, firsts, counts),
                }
            }
            return;
        }
        let context = &self.s.context;
        // SAFETY: live buffers and nulls.
        unsafe {
            match stage {
                VERTEX => context.VSSetConstantBuffers(first, Some(buffers)),
                FRAGMENT => context.PSSetConstantBuffers(first, Some(buffers)),
                _ => context.CSSetConstantBuffers(first, Some(buffers)),
            }
        }
    }

    /// The bound graphics pipeline.
    pub(super) fn drawing(&self) -> (&PipelineData, &Drawing) {
        let data = self.bound.points[GRAPHICS].pipeline;
        // SAFETY: a live pipeline's data, which stays while the recording
        // is open.
        let data = unsafe { data.expect("a pipeline is bound first").as_ref() };
        match &data.program {
            Program::Graphics(drawing) => (data, drawing),
            Program::Compute(_) => unreachable!("checked when it was bound"),
        }
    }

    /// Readies a draw but for its first vertex and instance, whose register
    /// is [`bases`](Self::bases); `false` when that failed.
    #[inline]
    fn ready_inputs(&mut self) -> bool {
        if !self.apply(GRAPHICS) {
            return false;
        }
        if self.bound.view_stale {
            self.bound.view_stale = false;
            // SAFETY: a live context.
            unsafe {
                self.s.context.RSSetViewports(Some(&[self.bound.viewport]));
                self.s
                    .context
                    .RSSetScissorRects(Some(&[self.bound.scissor]));
            }
        }
        let (_, drawing) = self.drawing();
        let strides = &raw const *drawing.strides;
        if self.bound.vertex_stale || !std::ptr::eq(self.bound.strides, strides) {
            self.apply_vertices(strides);
        }
        if self.bound.index_stale {
            self.apply_index();
        }
        true
    }

    /// The register the vertex shader wants a draw's bases in.
    fn bases(&self) -> Option<usize> {
        self.drawing().0.stages[0].bases
    }

    /// Readies a draw: its first vertex and instance go where the shader
    /// reads them. `false` when that failed.
    #[inline]
    pub(super) fn ready(&mut self, first_vertex: u32, first_instance: u32) -> bool {
        if !self.ready_inputs() {
            return false;
        }
        let Some(register) = self.bases() else {
            return true;
        };
        let wanted = (
            [first_vertex, first_instance],
            self.s.constants.generation.get(),
        );
        if self.bound.points[GRAPHICS].bases == Some(wanted) {
            return true;
        }
        match self
            .s
            .small(User::Bases, numerobis::elem::as_bytes(&wanted.0))
        {
            Ok(range) => {
                self.set_constants(VERTEX, register, &range);
                self.bound.points[GRAPHICS].bases = Some(wanted);
                true
            }
            Err(e) => {
                self.fail(e);
                false
            }
        }
    }

    /// Readies an indirect draw, whose first vertex and instance lie at
    /// `at` of `arguments`.
    pub(super) fn ready_from(&mut self, arguments: &ID3D11Buffer, at: u64) -> bool {
        if !self.ready_inputs() {
            return false;
        }
        let Some(register) = self.bases() else {
            return true;
        };
        let s = self.s;
        if s.bases.get().is_none() {
            let made = s.raw_buffer(&D3D11_BUFFER_DESC {
                ByteWidth: 16,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0.cast_unsigned(),
                ..Default::default()
            });
            match made {
                Ok(new) => {
                    let _ = s.bases.set(new);
                }
                Err(e) => {
                    self.fail(e);
                    return false;
                }
            }
        }
        let bases = s.bases.get().expect("just made");
        // The two words after them are the draw's, which nobody reads.
        s.copy_raw((bases, 0), (arguments, at), 16);
        self.set_constants(VERTEX, register, &(bases.clone(), 0, 0));
        self.bound.points[GRAPHICS].bases = None;
        true
    }

    fn apply_vertices(&mut self, strides: *const [u32]) {
        self.bound.vertex_stale = false;
        self.bound.strides = strides;
        // SAFETY: the bound pipeline's, as in `drawing`.
        let strides = unsafe { &*strides };
        let mut raw = [null_mut(); VERTEX_SLOTS];
        let mut offsets = [0; VERTEX_SLOTS];
        for ((raw, at), bound) in raw.iter_mut().zip(&mut offsets).zip(&self.bound.vertex) {
            if let Some((buffer, offset)) = bound {
                let data = buffer.data();
                *raw = data.raw.as_ref().map_or(null_mut(), Interface::as_raw);
                *at = u32::try_from(*offset).expect("inside the buffer");
            }
        }
        if strides.is_empty() {
            return;
        }
        let count = u32::try_from(strides.len()).expect("16 at most");
        let buffers = interfaces::<ID3D11Buffer>(&raw);
        // SAFETY: live buffers and nulls, `count` of each array.
        unsafe {
            self.s.context.IASetVertexBuffers(
                0,
                count,
                Some(buffers.as_ptr()),
                Some(strides.as_ptr()),
                Some(offsets.as_ptr()),
            );
        }
    }

    fn apply_index(&mut self) {
        self.bound.index_stale = false;
        let Some((buffer, offset, ty)) = self.bound.index else {
            return;
        };
        let at = u32::try_from(offset).expect("inside the buffer");
        // SAFETY: a live buffer.
        unsafe {
            self.s.context.IASetIndexBuffer(
                buffer.data().raw.as_ref(),
                convert::index_format(ty),
                at,
            );
        }
    }

    pub(super) fn vertices(&mut self, first: u32, buffers: &[(Buffer, u64)]) {
        for (slot, &(buffer, offset)) in (first as usize..).zip(buffers) {
            self.s.check(buffer.id, "vertex buffer");
            assert!(offset <= buffer.size, "an offset past the vertex buffer");
            let bound = Some((buffer, offset));
            if self.bound.vertex[slot] != bound {
                self.bound.vertex[slot] = bound;
                self.bound.vertex_stale = true;
            }
        }
    }

    pub(super) fn indices(&mut self, buffer: Buffer, offset: u64, ty: IndexType) {
        self.s.check(buffer.id, "index buffer");
        assert!(offset <= buffer.size, "an offset past the index buffer");
        let bound = Some((buffer, offset, ty));
        if self.bound.index != bound {
            self.bound.index = bound;
            self.bound.index_stale = true;
        }
    }

    /// Another index buffer is on the context than the one bound.
    pub(super) const fn lose_index(&mut self) {
        self.bound.index_stale = true;
    }
}

/// The registers' stages of `point`.
fn stages(point: usize) -> std::ops::Range<usize> {
    if point == COMPUTE {
        KERNEL..KERNEL + 1
    } else {
        VERTEX..FRAGMENT + 1
    }
}

/// The registers a change reaches from and to.
#[derive(Default)]
struct Changed(Option<(usize, usize)>);

impl Changed {
    fn set<T: PartialEq>(&mut self, on: &mut [T], register: usize, value: T) {
        if on[register] != value {
            on[register] = value;
            let (first, end) = self.0.unwrap_or((register, register + 1));
            self.0 = Some((first.min(register), end.max(register + 1)));
        }
    }

    const fn range(&self) -> Option<(usize, usize)> {
        self.0
    }
}

fn set_reads(context: &ID3D11DeviceContext, stage: usize, first: usize, views: &[Raw]) {
    let views = Some(interfaces(views));
    let first = u32::try_from(first).expect("a register");
    // SAFETY: live views and nulls.
    unsafe {
        match stage {
            VERTEX => context.VSSetShaderResources(first, views),
            FRAGMENT => context.PSSetShaderResources(first, views),
            _ => context.CSSetShaderResources(first, views),
        }
    }
}

/// Sets those of `drawing`'s objects that aren't `on` the context.
fn set_drawing(context: &ID3D11DeviceContext, on: &mut Objects, drawing: &Drawing) {
    let changes = |on: &mut Raw, new: Raw| std::mem::replace(on, new) != new;
    let raw = |o: Option<Raw>| o.unwrap_or(null_mut());
    let fragment = drawing.fragment.as_ref();
    let layout = drawing.layout.as_ref();
    // SAFETY: live objects.
    unsafe {
        if changes(&mut on.vertex, drawing.vertex.as_raw()) {
            context.VSSetShader(&drawing.vertex, None);
        }
        if changes(&mut on.fragment, raw(fragment.map(Interface::as_raw))) {
            context.PSSetShader(fragment, None);
        }
        if changes(&mut on.layout, raw(layout.map(Interface::as_raw))) {
            context.IASetInputLayout(layout);
        }
        if changes(&mut on.blend, drawing.blend.as_raw()) {
            // Vulkan's blend constants, which nothing sets.
            context.OMSetBlendState(&drawing.blend, Some(&[0.0; 4]), u32::MAX);
        }
        if changes(&mut on.depth, drawing.depth.as_raw()) {
            context.OMSetDepthStencilState(&drawing.depth, 0);
        }
        if changes(&mut on.raster, drawing.raster.as_raw()) {
            context.RSSetState(&drawing.raster);
        }
        if on.topology != Some(drawing.topology) {
            on.topology = Some(drawing.topology);
            context.IASetPrimitiveTopology(convert::topology(drawing.topology));
        }
    }
}
