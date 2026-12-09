//! Descriptor sets: allocated from the device's own pools, written once
//! with the layer's handles, and stale with any handle they name.
//!
//! A set is never updated after it is made: a set the GPU may still read
//! can't be rewritten safely without knowing which frames bind it. A host
//! that rewrites (a post chain after a resize) makes a new set and retires
//! the old one. Retiring a buffer, view, image or sampler retires every set
//! that names it, so a bind of such a set panics instead of reading what
//! was destroyed.

use ash::vk::{self, Handle as _};

use crate::base::handle::{
    Buffer, DescriptorSet, DescriptorSetLayout, Handle, Id, ImageView, Kind, MAX_DYNAMIC, Sampler,
    TexelView,
};
use crate::device::{Device, Pin, Shared, lock};
use crate::error::{Error, Result};

/// Sets per pool; each pool holds this many of every type, times
/// [`PER_SET`].
const SETS: u32 = 256;
const PER_SET: u32 = 4;

/// The types a pool holds.
const TYPES: [vk::DescriptorType; 10] = [
    vk::DescriptorType::SAMPLER,
    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
    vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
    vk::DescriptorType::INPUT_ATTACHMENT,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
];

/// What one array element of a binding holds.
#[derive(Debug, Clone, Copy)]
pub enum Descriptor {
    /// A uniform or storage buffer (dynamic or not): `range` bytes from
    /// `offset`, `WHOLE_SIZE` for the rest.
    Buffer {
        buffer: Buffer,
        offset: u64,
        range: u64,
    },
    /// A sampled or storage image, or an input attachment, in `layout`.
    Image {
        view: ImageView,
        layout: vk::ImageLayout,
    },
    /// A combined image sampler, the image in `layout`.
    Sampled {
        view: ImageView,
        sampler: Sampler,
        layout: vk::ImageLayout,
    },
    Sampler(Sampler),
    /// A uniform texel buffer.
    Texels(TexelView),
}

impl Descriptor {
    /// The whole buffer.
    #[must_use]
    pub fn buffer(buffer: Buffer) -> Self {
        Self::Buffer {
            buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }
    }

    /// A combined image sampler in `SHADER_READ_ONLY_OPTIMAL`.
    #[must_use]
    pub fn sampled(view: ImageView, sampler: Sampler) -> Self {
        Self::Sampled {
            view,
            sampler,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }
    }
}

/// `descriptor` into array element `element` of `binding`.
#[derive(Debug, Clone, Copy)]
pub struct Write {
    pub binding: u32,
    pub element: u32,
    pub descriptor: Descriptor,
}

impl Write {
    /// Element 0 of `binding`.
    #[must_use]
    pub fn new(binding: u32, descriptor: Descriptor) -> Self {
        Self {
            binding,
            element: 0,
            descriptor,
        }
    }
}

fn is_buffer(ty: vk::DescriptorType) -> bool {
    matches!(
        ty,
        vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    )
}

fn is_dynamic(ty: vk::DescriptorType) -> bool {
    matches!(
        ty,
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    )
}

fn is_uniform(ty: vk::DescriptorType) -> bool {
    matches!(
        ty,
        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    )
}

/// What a checked write leaves for the set: the handles it names and, for
/// a dynamic buffer, the largest dynamic offset and its alignment.
struct Checked {
    parents: Vec<Id>,
    dynamic: Option<(u64, u64)>,
}

/// Checks one write against its binding's type and the device's limits:
/// [`Error::Stale`] for a handle retired (or of another device), a panic
/// for what only a wrong program writes.
fn check(s: &Shared, ty: vk::DescriptorType, d: &Descriptor) -> Result<Checked> {
    let live = |h: &dyn Fn() -> bool, what: &'static str| {
        if h() { Ok(()) } else { Err(Error::Stale(what)) }
    };
    let mut parents = Vec::new();
    let mut view_of = |view: &ImageView, needs: vk::ImageUsageFlags| -> Result<()> {
        live(
            &|| s.registry.is_live(view.id()) && s.registry.is_live(view.image),
            "image view (or its image)",
        )?;
        assert!(
            view.usage.contains(needs),
            "a {ty:?} of an image without {needs:?}"
        );
        parents.push(view.id());
        parents.push(view.image);
        Ok(())
    };
    let mut dynamic = None;
    match (*d, ty) {
        (
            Descriptor::Buffer {
                buffer,
                offset,
                range,
            },
            ty,
        ) if is_buffer(ty) => {
            live(&|| s.registry.is_live(buffer.id()), "buffer")?;
            let (needs, align, max) = if is_uniform(ty) {
                (
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    s.limits.uniform_align,
                    s.limits.uniform_range,
                )
            } else {
                (
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    s.limits.storage_align,
                    s.limits.storage_range,
                )
            };
            assert!(
                buffer.usage.contains(needs),
                "a {ty:?} of a buffer without {needs:?}"
            );
            let len = if range == vk::WHOLE_SIZE {
                buffer.size.saturating_sub(offset)
            } else {
                range
            };
            assert!(
                len > 0
                    && buffer.contains(offset, len)
                    && offset % align.max(1) == 0
                    && len <= u64::from(max),
                "{ty:?} {offset}+{len}: past the buffer's {} bytes, unaligned to {align} or over {max}",
                buffer.size
            );
            if is_dynamic(ty) {
                dynamic = Some((buffer.size - offset - len, align.max(1)));
            }
            parents.push(buffer.id());
        }
        (Descriptor::Image { view, .. }, vk::DescriptorType::SAMPLED_IMAGE) => {
            view_of(&view, vk::ImageUsageFlags::SAMPLED)?;
        }
        (Descriptor::Image { view, .. }, vk::DescriptorType::STORAGE_IMAGE) => {
            view_of(&view, vk::ImageUsageFlags::STORAGE)?;
        }
        (Descriptor::Image { view, .. }, vk::DescriptorType::INPUT_ATTACHMENT) => {
            view_of(&view, vk::ImageUsageFlags::INPUT_ATTACHMENT)?;
        }
        (Descriptor::Sampled { view, sampler, .. }, vk::DescriptorType::COMBINED_IMAGE_SAMPLER) => {
            view_of(&view, vk::ImageUsageFlags::SAMPLED)?;
            live(&|| s.registry.is_live(sampler.id()), "sampler")?;
            parents.push(sampler.id());
        }
        (Descriptor::Sampler(sampler), vk::DescriptorType::SAMPLER) => {
            live(&|| s.registry.is_live(sampler.id()), "sampler")?;
            parents.push(sampler.id());
        }
        (Descriptor::Texels(view), vk::DescriptorType::UNIFORM_TEXEL_BUFFER) => {
            live(
                &|| s.registry.is_live(view.id()) && s.registry.is_live(view.buffer),
                "texel view (or its buffer)",
            )?;
            parents.push(view.id());
            parents.push(view.buffer);
        }
        (d, ty) => panic!("{d:?} written to a {ty:?} binding"),
    }
    Ok(Checked { parents, dynamic })
}

impl Device {
    /// A descriptor set of `layout` with every element of every binding
    /// written by `writes`. It goes stale with each handle it names.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`] when `layout` or a handle a write
    /// names was retired (or is of another device); [`Error::DeviceLost`].
    ///
    /// # Panics
    ///
    /// When `layout` wasn't made by the layer, a write names a binding or
    /// element the layout lacks, twice, doesn't match its binding's type (or the handle's usage), runs past
    /// a buffer or the device's limits, an element is left unwritten, or
    /// the set has more than four dynamic buffers.
    pub fn create_descriptor_set(
        &self,
        layout: DescriptorSetLayout,
        writes: &[Write],
    ) -> Result<DescriptorSet> {
        self.shared.alive()?;
        let s = &*self.shared;
        s.try_check(&layout)?;
        let bindings = lock(&s.layouts)
            .get(&layout.id())
            .cloned()
            .expect("a set layout the layer didn't make");
        // What is retired from here on stays until the set is written.
        let pin = Pin::new(s);
        let mut written: Vec<Vec<bool>> = bindings
            .iter()
            .map(|b| vec![false; b.count as usize])
            .collect();
        let mut parents = Vec::new();
        let mut dynamic: Vec<(u32, u32, u64, u64)> = Vec::new();
        for w in writes {
            let at = bindings
                .iter()
                .position(|b| b.binding == w.binding)
                .unwrap_or_else(|| panic!("binding {} not in the layout", w.binding));
            let slot = written[at].get_mut(w.element as usize).unwrap_or_else(|| {
                panic!(
                    "element {} past binding {}'s {}",
                    w.element, w.binding, bindings[at].count
                )
            });
            assert!(
                !*slot,
                "binding {} element {} written twice",
                w.binding, w.element
            );
            *slot = true;
            let checked = check(s, bindings[at].ty, &w.descriptor)?;
            parents.extend(checked.parents);
            if let Some((limit, align)) = checked.dynamic {
                dynamic.push((w.binding, w.element, limit, align));
            }
        }
        for (b, done) in bindings.iter().zip(&written) {
            assert!(
                done.iter().all(|&d| d),
                "binding {} not fully written",
                b.binding
            );
        }
        assert!(
            dynamic.len() <= MAX_DYNAMIC,
            "more than {MAX_DYNAMIC} dynamic buffers in one set"
        );
        // Dynamic offsets come in binding order, then element order.
        dynamic.sort_unstable_by_key(|&(b, e, _, _)| (b, e));
        let (raw, pool) = self.allocate_set(layout)?;
        let infos: Vec<_> = writes.iter().map(|w| info(s, &w.descriptor)).collect();
        let raw_writes: Vec<vk::WriteDescriptorSet<'_>> = writes
            .iter()
            .zip(&infos)
            .map(|(w, info)| {
                let ty = bindings
                    .iter()
                    .find(|b| b.binding == w.binding)
                    .expect("checked")
                    .ty;
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(raw)
                    .dst_binding(w.binding)
                    .dst_array_element(w.element)
                    .descriptor_type(ty);
                match info {
                    Info::Buffer(b) => write.buffer_info(std::slice::from_ref(b)),
                    Info::Image(i) => write.image_info(std::slice::from_ref(i)),
                    Info::Texel(v) => write.texel_buffer_view(std::slice::from_ref(v)),
                }
            })
            .collect();
        // SAFETY: a fresh set no command buffer names; live handles, checked
        // against the layout (and pinned against destruction until here).
        unsafe { s.raw.update_descriptor_sets(&raw_writes, &[]) };
        let id = s
            .registry
            .insert(Kind::DescriptorSet, raw.as_raw(), pool.as_raw(), 0);
        if !s.depend(id, &parents) {
            // A handle it names was retired meanwhile.
            s.retire_id(id);
        }
        drop(pin);
        let mut limits = [0; MAX_DYNAMIC];
        for (l, d) in limits.iter_mut().zip(&dynamic) {
            *l = d.2;
        }
        let align = dynamic.iter().map(|d| d.3).max().unwrap_or(1);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "at most MAX_DYNAMIC, and limits are u32"
        )]
        Ok(DescriptorSet {
            raw,
            id,
            dynamic: limits,
            dynamic_count: dynamic.len() as u8,
            dynamic_align: align.min(u64::from(u32::MAX)) as u32,
        })
    }

    /// A set of `layout` from a pool with room (the newest first, then
    /// older ones whose sets were freed), or from a new pool.
    fn allocate_set(
        &self,
        layout: DescriptorSetLayout,
    ) -> Result<(vk::DescriptorSet, vk::DescriptorPool)> {
        let s = &*self.shared;
        let mut pools = lock(&s.descriptor_pools);
        let layouts = [layout.raw];
        let try_pool = |pool: &mut PoolState| {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool.raw)
                .set_layouts(&layouts);
            // SAFETY: our pool, locked; a live layout.
            match unsafe { s.raw.allocate_descriptor_sets(&info) } {
                Ok(sets) => {
                    pool.live += 1;
                    Ok(Some(sets[0]))
                }
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                    Ok(None)
                }
                Err(e) => Err(Error::Vulkan(e)),
            }
        };
        for pool in pools.iter_mut().rev().filter(|p| p.live < SETS) {
            if let Some(set) = try_pool(pool)? {
                return Ok((set, pool.raw));
            }
        }
        let sizes = TYPES.map(|ty| vk::DescriptorPoolSize {
            ty,
            descriptor_count: SETS * PER_SET,
        });
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(SETS)
            .pool_sizes(&sizes);
        // SAFETY: a valid create info.
        let raw = s.vk(unsafe { s.raw.create_descriptor_pool(&info, None) })?;
        pools.push(PoolState { raw, live: 0 });
        let pool = pools.last_mut().expect("pushed above");
        match try_pool(pool)? {
            Some(set) => Ok((set, raw)),
            None => Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_POOL_MEMORY)),
        }
    }
}

/// A pool sets are allocated from and the sets of it still live.
pub(crate) struct PoolState {
    pub raw: vk::DescriptorPool,
    pub live: u32,
}

/// Frees `set` of `pool`; a pool left without sets is destroyed, but for
/// the newest, which takes the next ones.
///
/// # Safety
///
/// `set` is of `pool`, retired, and its epoch has finished; `pools` is the
/// device's, locked.
pub(crate) unsafe fn free_set(
    device: &ash::Device,
    pools: &mut Vec<PoolState>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
) {
    // SAFETY: the caller's promise; the pool is locked.
    let _ = unsafe { device.free_descriptor_sets(pool, &[set]) };
    let Some(at) = pools.iter().position(|p| p.raw == pool) else {
        return;
    };
    pools[at].live = pools[at].live.saturating_sub(1);
    if pools[at].live == 0 && at + 1 < pools.len() {
        let gone = pools.remove(at);
        // SAFETY: none of its sets is left.
        unsafe { device.destroy_descriptor_pool(gone.raw, None) };
    }
}

enum Info {
    Buffer(vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
    Texel(vk::BufferView),
}

fn info(s: &Shared, d: &Descriptor) -> Info {
    let image = |view: &ImageView, sampler: vk::Sampler, layout| {
        Info::Image(vk::DescriptorImageInfo {
            sampler,
            image_view: view.raw,
            image_layout: s.layout(layout, view.range.aspect_mask),
        })
    };
    match *d {
        Descriptor::Buffer {
            buffer,
            offset,
            range,
        } => Info::Buffer(vk::DescriptorBufferInfo {
            buffer: buffer.raw,
            offset,
            range,
        }),
        Descriptor::Image { view, layout } => image(&view, vk::Sampler::null(), layout),
        Descriptor::Sampled {
            view,
            sampler,
            layout,
        } => image(&view, sampler.raw, layout),
        Descriptor::Sampler(sampler) => Info::Image(vk::DescriptorImageInfo {
            sampler: sampler.raw,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }),
        Descriptor::Texels(view) => Info::Texel(view.raw),
    }
}
