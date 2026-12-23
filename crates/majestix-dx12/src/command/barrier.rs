//! Barriers on both routes. Enhanced ones say what Vulkan's say, access by
//! access. Legacy ones move resources between states, which the recording
//! follows itself: a buffer decays to the common state after every
//! submission and is promoted by its first use, so only a buffer used in
//! this recording is moved, back to common; a texture stays as it was left.

use std::collections::HashMap;
use std::mem::ManuallyDrop;

use majestix_core::Small;
use majestix_core::backend::Barrier;
use majestix_core::desc::{Access, TextureUsage, Transition};
use numerobis::directx::modern::barrier::{access, layout, needs_transition, state, states, sync};
use windows::Win32::Graphics::Direct3D12::*;

use super::Recording;
use crate::Direct3D12;
use crate::device::lock;
use crate::handle::{Buffer, Home, Raw, Texture};

/// Each neutral access as a sync scope and accesses, for buffers; textures
/// differ in [`Access::STORAGE_READ`].
const TABLE: [(Access, u32, u32); 12] = [
    (
        Access::VERTEX_READ,
        sync::VERTEX_SHADING,
        access::VERTEX_BUFFER,
    ),
    (Access::INDEX_READ, sync::INDEX_INPUT, access::INDEX_BUFFER),
    (
        Access::INDIRECT_READ,
        sync::EXECUTE_INDIRECT,
        access::INDIRECT_ARGUMENT,
    ),
    (
        Access::UNIFORM_READ,
        sync::ALL_SHADING,
        access::CONSTANT_BUFFER,
    ),
    // A shader may read through a write view.
    (
        Access::STORAGE_READ,
        sync::ALL_SHADING,
        access::SHADER_RESOURCE | access::UNORDERED_ACCESS,
    ),
    (
        Access::STORAGE_WRITE,
        sync::ALL_SHADING,
        access::UNORDERED_ACCESS,
    ),
    (
        Access::SAMPLED_READ,
        sync::ALL_SHADING,
        access::SHADER_RESOURCE,
    ),
    (
        Access::COLOR_WRITE,
        sync::RENDER_TARGET,
        access::RENDER_TARGET,
    ),
    (
        Access::DEPTH_WRITE,
        sync::DEPTH_STENCIL,
        access::DEPTH_STENCIL_WRITE,
    ),
    (
        Access::DEPTH_READ,
        sync::DEPTH_STENCIL,
        access::DEPTH_STENCIL_READ,
    ),
    (Access::COPY_READ, sync::COPY, access::COPY_SOURCE),
    (Access::COPY_WRITE, sync::COPY, access::COPY_DEST),
];

/// Accesses as Direct3D says them. The CPU's and the display's are none: a
/// submission makes its writes visible to both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scope {
    sync: u32,
    access: u32,
}

const NONE: Scope = Scope {
    sync: sync::NONE,
    access: access::NO_ACCESS,
};

fn scope(a: Access, texture: bool) -> Scope {
    let mut out = Scope { sync: 0, access: 0 };
    for &(bit, sync, access) in &TABLE {
        if a.contains(bit) {
            out.sync |= sync;
            out.access |= if texture && bit == Access::STORAGE_READ {
                access::UNORDERED_ACCESS
            } else {
                access
            };
        }
    }
    if out.sync == 0 { NONE } else { out }
}

/// A texture's layout while used as `a`.
fn layout_of(a: Access, usage: TextureUsage) -> u32 {
    if a.is_empty() {
        return layout::UNDEFINED;
    }
    let drawn = a.intersects(Access::COLOR_WRITE | Access::DEPTH_WRITE);
    if usage.contains(TextureUsage::GENERAL) && !drawn {
        return layout::DIRECT_QUEUE_COMMON;
    }
    match scope(a, true) {
        // Shown, or the CPU's.
        NONE => layout::PRESENT,
        s => numerobis::directx::modern::barrier::layout(s.access).unwrap_or(layout::COMMON),
    }
}

/// A texture's legacy state while used as `a`: one write, or its reads.
fn state_of(a: Access) -> u32 {
    let s = scope(a, true);
    if s == NONE {
        return state::COMMON;
    }
    let all = states(s.sync, s.access);
    match all & state::WRITES {
        0 => all,
        w if w & state::UNORDERED_ACCESS != 0 => state::UNORDERED_ACCESS,
        w => w,
    }
}

/// The state a texture never used is made ready to be drawn into in.
fn first_state(t: &Texture) -> u32 {
    if t.format.is_depth() {
        state::DEPTH_WRITE
    } else {
        state::RENDER_TARGET
    }
}

/// Part of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Whole,
    Mip { mip: u32, layer: u32 },
}

/// The buffers this recording used, and the states that promoted them to.
#[derive(Default)]
pub(crate) struct Touched(HashMap<Raw, u32>);

pub(super) const fn wrap(raw: Raw) -> ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: an interface option is laid out as its pointer; it is never
    // dropped, so the reference stays its owner's.
    unsafe { std::mem::transmute::<Raw, ManuallyDrop<Option<ID3D12Resource>>>(raw) }
}

fn transition(raw: Raw, sub: u32, before: u32, after: u32) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: wrap(raw),
                Subresource: sub,
                StateBefore: D3D12_RESOURCE_STATES(before.cast_signed()),
                StateAfter: D3D12_RESOURCE_STATES(after.cast_signed()),
            }),
        },
    }
}

fn unordered(raw: Raw) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: wrap(raw),
            }),
        },
    }
}

const fn sync_of(v: u32) -> D3D12_BARRIER_SYNC {
    D3D12_BARRIER_SYNC(v.cast_signed())
}

const fn access_of(v: u32) -> D3D12_BARRIER_ACCESS {
    D3D12_BARRIER_ACCESS(v.cast_signed())
}

/// The enhanced barrier over `part` of `texture`; `None` when nothing has
/// to wait. `keep`: its contents are.
fn texture_barrier(
    texture: &Texture,
    part: Part,
    t: Transition,
    keep: bool,
) -> Option<D3D12_TEXTURE_BARRIER> {
    let (mut src, dst) = (scope(t.before, true), scope(t.after, true));
    let (mut old, new) = (
        layout_of(t.before, texture.usage),
        layout_of(t.after, texture.usage),
    );
    if !keep {
        old = layout::UNDEFINED;
    }
    if old == new && !t.needs_barrier() {
        return None;
    }
    let fresh = old == layout::UNDEFINED;
    if fresh {
        // What was there isn't needed; the commands using it still finish.
        src.access = access::NO_ACCESS;
    }
    let Part::Mip { mip, layer } = part else {
        return Some(enhanced(
            texture.raw,
            src,
            dst,
            (old, new),
            ALL_PARTS,
            fresh,
        ));
    };
    let range = D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: mip,
        NumMipLevels: 1,
        FirstArraySlice: layer,
        NumArraySlices: 1,
        FirstPlane: 0,
        NumPlanes: 1,
    };
    Some(enhanced(texture.raw, src, dst, (old, new), range, fresh))
}

/// Every subresource.
const ALL_PARTS: D3D12_BARRIER_SUBRESOURCE_RANGE = D3D12_BARRIER_SUBRESOURCE_RANGE {
    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    NumMipLevels: 0,
    FirstArraySlice: 0,
    NumArraySlices: 0,
    FirstPlane: 0,
    NumPlanes: 0,
};

fn enhanced(
    raw: Raw,
    src: Scope,
    dst: Scope,
    (old, new): (u32, u32),
    range: D3D12_BARRIER_SUBRESOURCE_RANGE,
    discard: bool,
) -> D3D12_TEXTURE_BARRIER {
    D3D12_TEXTURE_BARRIER {
        SyncBefore: sync_of(src.sync),
        SyncAfter: sync_of(dst.sync),
        AccessBefore: access_of(src.access),
        AccessAfter: access_of(dst.access),
        LayoutBefore: D3D12_BARRIER_LAYOUT(old.cast_signed()),
        LayoutAfter: D3D12_BARRIER_LAYOUT(new.cast_signed()),
        pResource: wrap(raw),
        Subresources: range,
        Flags: if discard {
            D3D12_TEXTURE_BARRIER_FLAG_DISCARD
        } else {
            D3D12_TEXTURE_BARRIER_FLAG_NONE
        },
    }
}

/// A memory barrier's scopes; `None` when nothing on the GPU has to wait:
/// a submission sees what the CPU wrote before it, and the CPU what a
/// finished one wrote.
fn scopes(t: Transition) -> Option<(Scope, Scope)> {
    let (src, dst) = (scope(t.before, false), scope(t.after, false));
    (t.needs_barrier() && src != NONE && dst != NONE).then_some((src, dst))
}

/// [`scopes`] of a barrier over every resource. What draws write moves on
/// with its texture's layout, which only a barrier of that texture says, so
/// the attachment accesses are left out here.
fn global_scopes(t: Transition) -> Option<(Scope, Scope)> {
    let attachments = Access::COLOR_WRITE | Access::DEPTH_WRITE | Access::DEPTH_READ;
    let rest = |a: Access| {
        TABLE
            .iter()
            .filter(|(bit, ..)| a.contains(*bit) && !attachments.contains(*bit))
            .fold(Access::NONE, |out, (bit, ..)| out | *bit)
    };
    scopes(Transition::new(rest(t.before), rest(t.after)))
}

fn presents(b: &Barrier<Direct3D12>) -> bool {
    match b {
        Barrier::Texture(_, how) | Barrier::Discard(_, how) => {
            (how.before | how.after).contains(Access::PRESENT)
        }
        _ => false,
    }
}

impl Recording<'_> {
    pub(crate) fn barriers(&mut self, barriers: &[Barrier<Direct3D12>]) {
        for b in barriers {
            match b {
                Barrier::Buffer(buffer, _) => self.s.check(buffer.id, "buffer"),
                Barrier::Texture(t, _) | Barrier::Discard(t, _) => self.s.check(t.id, "texture"),
                Barrier::Memory(_) => {}
            }
        }
        // What the bound sets' data holds may change here: bind again.
        self.rebind();
        if barriers.iter().any(presents) {
            self.show(barriers);
        } else {
            self.place(barriers);
        }
    }

    /// `barriers` with those of textures drawn beside a swap chain: ready to
    /// be shown, one is copied to the chain's buffer.
    fn show(&mut self, barriers: &[Barrier<Direct3D12>]) {
        let mut copies = Vec::new();
        let mut barriers = barriers.to_vec();
        {
            let shown = lock(&self.s.shown);
            for b in &mut barriers {
                let (Barrier::Texture(t, how) | Barrier::Discard(t, how)) = b else {
                    continue;
                };
                let Some(&buffer) = shown.get(&t.id) else {
                    continue;
                };
                if how.before == Access::PRESENT {
                    how.before = Access::COPY_READ;
                }
                if how.after == Access::PRESENT {
                    how.after = Access::COPY_READ;
                    copies.push((*t, buffer));
                }
            }
        }
        self.place(&barriers);
        for (from, to) in copies {
            self.place(&[Barrier::texture(to, Access::PRESENT, Access::COPY_WRITE)]);
            // SAFETY: two live textures of one size and format family, in
            // the copy states.
            unsafe { self.list.CopyResource(to.raw.get(), from.raw.get()) };
            self.place(&[Barrier::texture(to, Access::COPY_WRITE, Access::PRESENT)]);
        }
    }

    fn place(&mut self, barriers: &[Barrier<Direct3D12>]) {
        if self.touched.is_some() {
            self.legacy(barriers);
            return;
        }
        let globals: Small<D3D12_GLOBAL_BARRIER, 4> =
            Small::collect(barriers.iter().filter_map(|b| match *b {
                Barrier::Memory(t) => global_scopes(t).map(|(src, dst)| D3D12_GLOBAL_BARRIER {
                    SyncBefore: sync_of(src.sync),
                    SyncAfter: sync_of(dst.sync),
                    AccessBefore: access_of(src.access),
                    AccessAfter: access_of(dst.access),
                }),
                _ => None,
            }));
        let buffers: Vec<D3D12_BUFFER_BARRIER> = barriers
            .iter()
            .filter_map(|b| match b {
                Barrier::Buffer(buffer, t) if buffer.home == Home::Free => {
                    scopes(*t).map(|(src, dst)| D3D12_BUFFER_BARRIER {
                        SyncBefore: sync_of(src.sync),
                        SyncAfter: sync_of(dst.sync),
                        AccessBefore: access_of(src.access),
                        AccessAfter: access_of(dst.access),
                        pResource: wrap(buffer.raw),
                        Offset: 0,
                        Size: u64::MAX,
                    })
                }
                _ => None,
            })
            .collect();
        let mut first = Vec::new();
        let mut textures = Vec::new();
        for b in barriers {
            let (Barrier::Texture(t, how) | Barrier::Discard(t, how)) = b else {
                continue;
            };
            let keep = matches!(b, Barrier::Texture(..));
            let mut how = *how;
            let fresh = !keep || how.before.is_empty();
            // A discard makes a target's data anew only on the way into the
            // layout it is drawn in.
            let into_target = how
                .after
                .intersects(Access::COLOR_WRITE | Access::DEPTH_WRITE);
            if fresh && t.drawable && !into_target && !how.after.is_empty() {
                let drawn = if t.format.is_depth() {
                    Access::DEPTH_WRITE
                } else {
                    Access::COLOR_WRITE
                };
                let start = Transition::new(how.before, drawn);
                first.extend(texture_barrier(t, Part::Whole, start, false));
                how.before = drawn;
                textures.extend(texture_barrier(t, Part::Whole, how, true));
            } else {
                textures.extend(texture_barrier(t, Part::Whole, how, keep));
            }
        }
        if !first.is_empty() {
            self.enhanced(&[], &[], &first);
        }
        self.enhanced(&globals, &buffers, &textures);
    }

    fn enhanced(
        &self,
        globals: &[D3D12_GLOBAL_BARRIER],
        buffers: &[D3D12_BUFFER_BARRIER],
        textures: &[D3D12_TEXTURE_BARRIER],
    ) {
        let count = |n: usize| u32::try_from(n).expect("a few barriers");
        let group = |ty, n, of| D3D12_BARRIER_GROUP {
            Type: ty,
            NumBarriers: count(n),
            Anonymous: of,
        };
        let groups = [
            group(
                D3D12_BARRIER_TYPE_GLOBAL,
                globals.len(),
                D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: globals.as_ptr(),
                },
            ),
            group(
                D3D12_BARRIER_TYPE_BUFFER,
                buffers.len(),
                D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: buffers.as_ptr(),
                },
            ),
            group(
                D3D12_BARRIER_TYPE_TEXTURE,
                textures.len(),
                D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: textures.as_ptr(),
                },
            ),
        ];
        let groups: Small<D3D12_BARRIER_GROUP, 3> =
            Small::collect(groups.into_iter().filter(|g| g.NumBarriers > 0));
        if let (false, Some(list)) = (groups.is_empty(), &self.list7) {
            // SAFETY: the groups name live arrays of live resources.
            unsafe { list.Barrier(&groups) };
        }
    }

    /// Moves `part` of `texture` from `before` to `after`, for the layer's
    /// own draws and clears.
    pub(crate) fn part(&mut self, texture: &Texture, part: Part, before: Access, after: Access) {
        if self.touched.is_none() {
            let t = Transition::new(before, after);
            if let Some(b) = texture_barrier(texture, part, t, true) {
                self.enhanced(&[], &[], &[b]);
            }
            return;
        }
        let sub = match part {
            Part::Whole => D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            Part::Mip { mip, layer } => mip + layer * texture.mips,
        };
        // The host's barrier may have asked for more than the copy needs.
        let held = self.state(texture.id).unwrap_or(state::COMMON);
        let actual = |a| {
            let state = state_of(a);
            if held & state == state && state != 0 {
                held
            } else {
                state
            }
        };
        let (from, to) = (actual(before), actual(after));
        if needs_transition(from, to) {
            // SAFETY: a live texture in the state before.
            unsafe {
                self.list()
                    .ResourceBarrier(&[transition(texture.raw, sub, from, to)]);
            }
        }
        if part == Part::Whole {
            self.set_state(texture.id, to);
        }
    }

    /// Notes that a command uses `buffer` in `state`, promoting it. Without
    /// a barrier since a use that excludes it, the two are of parts apart,
    /// which only Direct3D minds: the buffer goes back to common first.
    pub(crate) fn touch(&mut self, buffer: &Buffer, state: u32) {
        let Some(touched) = &mut self.touched else {
            return;
        };
        if buffer.home != Home::Free {
            return;
        }
        let held = touched.0.entry(buffer.raw).or_insert(0);
        let before = *held;
        if before == state || (before | state) & state::WRITES == 0 {
            *held |= state;
            return;
        }
        *held = state;
        if before != 0 {
            let whole = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            let back = transition(buffer.raw, whole, before, state::COMMON);
            // SAFETY: a live buffer in the state its last use promoted it to.
            unsafe { self.list().ResourceBarrier(&[back]) };
        }
    }

    fn legacy(&mut self, barriers: &[Barrier<Direct3D12>]) {
        let mut out = Vec::new();
        for b in barriers {
            match b {
                Barrier::Memory(t) => {
                    let all: Vec<Raw> = self
                        .touched
                        .iter()
                        .flat_map(|t| t.0.keys().copied())
                        .collect();
                    for raw in all {
                        self.settle(raw, *t, &mut out);
                    }
                }
                Barrier::Buffer(buffer, t) if buffer.home == Home::Free => {
                    self.settle(buffer.raw, *t, &mut out);
                }
                Barrier::Buffer(..) => {}
                Barrier::Texture(t, how) | Barrier::Discard(t, how) => {
                    let to = state_of(how.after);
                    let from = match self.state(t.id) {
                        Some(from) => from,
                        None if t.drawable => {
                            // A target placed in a heap starts with a
                            // discard, in the state it is drawn in.
                            let drawn = first_state(t);
                            let whole = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                            // SAFETY: a live texture never used, common as
                            // it was made.
                            unsafe {
                                self.list.ResourceBarrier(&[transition(
                                    t.raw,
                                    whole,
                                    state::COMMON,
                                    drawn,
                                )]);
                                self.list.DiscardResource(t.raw.get(), None);
                            }
                            drawn
                        }
                        None => state::COMMON,
                    };
                    if from == to && to == state::UNORDERED_ACCESS && how.needs_barrier() {
                        out.push(unordered(t.raw));
                    } else if needs_transition(from, to) {
                        out.push(transition(
                            t.raw,
                            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            from,
                            to,
                        ));
                    }
                    // Fewer reads than it allows leave it as it is.
                    let now = if needs_transition(from, to) { to } else { from };
                    self.set_state(t.id, now);
                }
            }
        }
        if !out.is_empty() {
            // SAFETY: live resources, each in the state it was left in.
            unsafe { self.list().ResourceBarrier(&out) };
        }
    }

    /// The barrier a used buffer needs before what `t` lets come after.
    fn settle(&mut self, raw: Raw, t: Transition, out: &mut Vec<D3D12_RESOURCE_BARRIER>) {
        let Some(touched) = &mut self.touched else {
            return;
        };
        let Some(&held) = touched.0.get(&raw) else {
            return;
        };
        let (src, dst) = (scope(t.before, false), scope(t.after, false));
        let after = states(dst.sync, dst.access);
        if src == NONE || dst == NONE || states(src.sync, src.access) & held == 0 {
            return;
        }
        if held == state::UNORDERED_ACCESS && after & state::UNORDERED_ACCESS != 0 {
            // The next use may still be a read view's: common takes both.
            if t.after == Access::STORAGE_WRITE {
                out.push(unordered(raw));
                return;
            }
        } else if (held | after) & state::WRITES == 0 {
            return;
        }
        out.push(transition(
            raw,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            held,
            state::COMMON,
        ));
        touched.0.remove(&raw);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_barriers_leave_attachments_to_their_textures() {
        let drawn = Access::COLOR_WRITE | Access::DEPTH_WRITE;
        let read = Access::SAMPLED_READ | Access::COPY_READ;
        assert_eq!(global_scopes(Transition::new(drawn, read)), None);
        assert_eq!(
            global_scopes(Transition::new(drawn | Access::STORAGE_WRITE, read)),
            scopes(Transition::new(Access::STORAGE_WRITE, read))
        );
    }

    #[test]
    fn layouts_and_states_follow_the_access() {
        let u = TextureUsage::SAMPLED;
        assert_eq!(layout_of(Access::NONE, u), layout::UNDEFINED);
        assert_eq!(layout_of(Access::PRESENT, u), layout::PRESENT);
        assert_eq!(layout_of(Access::COLOR_WRITE, u), layout::RENDER_TARGET);
        assert_eq!(
            layout_of(Access::COPY_WRITE, u | TextureUsage::GENERAL),
            layout::DIRECT_QUEUE_COMMON
        );
        assert_eq!(state_of(Access::PRESENT), state::COMMON);
        assert_eq!(
            state_of(Access::STORAGE_WRITE | Access::SAMPLED_READ),
            state::UNORDERED_ACCESS
        );
        assert_eq!(
            state_of(Access::SAMPLED_READ | Access::DEPTH_READ),
            state::DEPTH_READ | state::PIXEL_SHADER_RESOURCE | state::NON_PIXEL_SHADER_RESOURCE
        );
    }

    #[test]
    fn the_cpu_and_the_display_need_no_barrier() {
        assert_eq!(
            scopes(Transition::new(Access::COPY_WRITE, Access::HOST_READ)),
            None
        );
        assert_eq!(
            scopes(Transition::new(Access::HOST_WRITE, Access::VERTEX_READ)),
            None
        );
        assert_eq!(
            scopes(Transition::new(Access::VERTEX_READ, Access::INDEX_READ)),
            None
        );
        assert!(
            scopes(Transition::new(
                Access::STORAGE_WRITE,
                Access::INDIRECT_READ
            ))
            .is_some()
        );
    }
}
