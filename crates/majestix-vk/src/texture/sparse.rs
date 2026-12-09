//! Sparse textures: 2D images whose memory is bound tile by tile
//! (`sparseResidencyImage2D`, [`Capability::SparseImage2D`]), the base of
//! [virtual textures](super::virtual_texture).
//!
//! A [`SparseTexture`] has no memory of its own. Its largest mips are
//! cut into tiles of one page each ([`SparseLayout::tile`]: 64 KiB, e.g.
//! 128×128 RGBA8 or 256×256 BC7); its smallest are its *mip tail*, bound
//! once whole ([`SparseBinds::bind_tail`]) and kept. Pages come from a
//! [`PagePool`]; [`SparseBinds`] gathers binds and unbinds and submits
//! them (`vkQueueBindSparse`) as a [`Submission`] later work waits for.
//!
//! A page freed to the pool is reused only once the epoch it was freed in
//! has finished on the GPU, so nothing still sampling its old tile reads
//! the new one.
//!
//! [`Capability::SparseImage2D`]: numerobis::vulkan::Capability::SparseImage2D

use std::collections::VecDeque;

use ash::vk::{self, Handle as _};
use majestix_core::Id;
use majestix_core::desc::{
    BlockFormat, Dimension, Extent, Format, PixelFormat, Region, TextureUsage,
};
use majestix_core::image::Layout;
use numerobis::vulkan::Capability;

use crate::backend::convert;
use crate::base::handle::{Image, Kind};
use crate::device::Shared;
use crate::error::Result;
use crate::memory::{MemoryUse, Owner, Priority, Request};
use crate::{Device, Queue, Submission, Texture, ViewDesc};

/// How a sparse texture's memory is laid out, as its driver says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseLayout {
    /// Texels (of mip 0's grid, at any mip) one page holds.
    pub tile: Extent,
    /// Bytes of a page: of a tile, and the alignment of all memory bound.
    pub page: u64,
    /// The first mip of the tail; the mip count for none.
    pub tail_first: u32,
    /// Bytes of a tail (one for all layers where
    /// [`single_tail`](Self::single_tail), else one per layer).
    pub tail_size: u64,
    /// Where the (first layer's) tail starts in the image's memory.
    pub tail_offset: u64,
    /// From one layer's tail to the next.
    pub tail_stride: u64,
    pub single_tail: bool,
    pub extent: Extent,
    pub mips: u32,
    pub layers: u32,
    /// The memory types pages may be of.
    memory_types: u32,
}

impl SparseLayout {
    /// The tiles across and down mip `mip`; `None` for a mip of the tail.
    #[must_use]
    pub const fn tiles(&self, mip: u32) -> Option<(u32, u32)> {
        if mip >= self.tail_first {
            return None;
        }
        let e = self.extent.mip(mip);
        Some((
            e.width.div_ceil(self.tile.width),
            e.height.div_ceil(self.tile.height),
        ))
    }

    /// The texels of tile `(x, y)` of mip `mip` and layer `layer`: a whole
    /// tile, cut at the mip's edge. `None` outside.
    #[must_use]
    pub const fn tile_region(&self, layer: u32, mip: u32, x: u32, y: u32) -> Option<Region> {
        let Some((across, down)) = self.tiles(mip) else {
            return None;
        };
        if x >= across || y >= down || layer >= self.layers {
            return None;
        }
        let e = self.extent.mip(mip);
        let (left, top) = (x * self.tile.width, y * self.tile.height);
        let width = if e.width - left < self.tile.width {
            e.width - left
        } else {
            self.tile.width
        };
        let height = if e.height - top < self.tile.height {
            e.height - top
        } else {
            self.tile.height
        };
        Some(Region {
            mip,
            layer,
            x: left,
            y: top,
            z: 0,
            extent: Extent::new(width, height),
        })
    }

    /// The tails to bind: (offset in the image's memory, bytes) each.
    fn tails(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let count = if self.tail_first >= self.mips {
            0
        } else if self.single_tail {
            1
        } else {
            self.layers
        };
        (0..u64::from(count)).map(|l| (self.tail_offset + l * self.tail_stride, self.tail_size))
    }
}

/// A texture of a [`SparseLayout`]: its tiles bound by [`SparseBinds`].
#[derive(Debug)]
pub struct SparseTexture {
    pub texture: Texture,
    pub layout: SparseLayout,
    /// The pages of its tails, once bound.
    tail: Vec<Pages>,
}

impl SparseTexture {
    /// Whether its mip tail is bound (or it has none).
    #[must_use]
    pub fn tail_bound(&self) -> bool {
        self.layout.tails().next().is_none() || !self.tail.is_empty()
    }

    /// Retires the texture and frees its tail's pages to `pool`; its tiles'
    /// pages are the host's to free.
    pub fn retire(self, device: &Device, pool: &mut PagePool) {
        for pages in self.tail {
            pool.free(pages);
        }
        device.retire_texture(self.texture);
    }
}

/// The format of `layout`, and the one shaders read, where `usage`
/// takes it.
fn formats(
    device: &Device,
    layout: &Layout,
    usage: TextureUsage,
) -> Option<(vk::Format, Format, Option<BlockFormat>)> {
    match layout.format() {
        PixelFormat::Texel(f) if device.supports(f, usage) => {
            Some((crate::format::from_desc(f), f, None))
        }
        PixelFormat::Block(b) if device.supports_block(b, usage) => {
            Some((crate::format::from_block(b), b.decoded(), Some(b)))
        }
        _ => None,
    }
}

/// The sparse layout of `raw`, an image of `layout`; `None` for tiles of
/// no standard shape.
///
/// # Safety
///
/// `raw` is a live sparse image of the device.
unsafe fn sparse_layout(s: &Shared, raw: vk::Image, layout: &Layout) -> Option<SparseLayout> {
    // SAFETY: the caller's promise.
    let (req, sparse) = unsafe {
        (
            s.raw.get_image_memory_requirements(raw),
            s.raw.get_image_sparse_memory_requirements(raw),
        )
    };
    let colour = sparse.iter().find(|r| {
        r.format_properties
            .aspect_mask
            .contains(vk::ImageAspectFlags::COLOR)
    })?;
    if colour
        .format_properties
        .flags
        .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
    {
        return None;
    }
    let g = colour.format_properties.image_granularity;
    Some(SparseLayout {
        tile: Extent::new(g.width, g.height),
        page: req.alignment,
        tail_first: colour.image_mip_tail_first_lod.min(layout.mips()),
        tail_size: colour.image_mip_tail_size,
        tail_offset: colour.image_mip_tail_offset,
        tail_stride: colour.image_mip_tail_stride,
        single_tail: colour
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL),
        extent: layout.extent(),
        mips: layout.mips(),
        layers: layout.layers(),
        memory_types: req.memory_type_bits,
    })
}

impl Device {
    /// Whether the plan granted sparse 2D images
    /// ([`Capability::SparseImage2D`], in
    /// [`CAPABILITIES`](super::CAPABILITIES)).
    #[must_use]
    pub fn has_sparse_images(&self) -> bool {
        self.shared.plan.has(Capability::SparseImage2D)
    }

    /// Whether [`create_sparse_texture`](Self::create_sparse_texture) takes
    /// `layout` and `usage`: a 2D image or array of a format the driver
    /// tiles in its standard tile shapes.
    #[must_use]
    pub fn supports_sparse(&self, layout: &Layout, usage: TextureUsage) -> bool {
        if !self.has_sparse_images()
            || !matches!(layout.dimension(), Dimension::D2 | Dimension::D2Array)
        {
            return false;
        }
        let Some((format, _, _)) = formats(self, layout, usage) else {
            return false;
        };
        let s = &*self.shared;
        // SAFETY: the device's physical device; plain values.
        let props = unsafe {
            s.instance
                .get_physical_device_sparse_image_format_properties(
                    s.physical,
                    format,
                    vk::ImageType::TYPE_2D,
                    vk::SampleCountFlags::TYPE_1,
                    convert::texture_usage(usage),
                    vk::ImageTiling::OPTIMAL,
                )
        };
        props.iter().any(|p| {
            p.aspect_mask.contains(vk::ImageAspectFlags::COLOR)
                && !p
                    .flags
                    .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
        })
    }

    /// A sparse texture of `layout`, nothing bound: `Ok(None)` where
    /// [`supports_sparse`](Self::supports_sparse) says no. Bind its tail
    /// ([`SparseBinds::bind_tail`]) before it is used.
    ///
    /// # Errors
    ///
    /// Out of memory; the device lost.
    pub fn create_sparse_texture(
        &self,
        layout: &Layout,
        usage: TextureUsage,
    ) -> Result<Option<SparseTexture>> {
        if !self.supports_sparse(layout, usage) {
            return Ok(None);
        }
        let Some((format, decoded, block)) = formats(self, layout, usage) else {
            return Ok(None);
        };
        let s = &*self.shared;
        s.alive()?;
        let e = layout.extent();
        let extent = vk::Extent3D {
            width: e.width,
            height: e.height,
            depth: 1,
        };
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent)
            .mip_levels(layout.mips())
            .array_layers(layout.layers())
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(convert::texture_usage(usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: a valid create info without pointers; sparse residency
        // granted (checked).
        let raw = s.vk(unsafe { s.raw.create_image(&info, None) })?;
        // SAFETY: a live sparse image of this device, unbound.
        let Some(layout_of) = (unsafe { sparse_layout(s, raw, layout) }) else {
            // SAFETY: unused, unbound.
            unsafe { s.raw.destroy_image(raw, None) };
            return Ok(None);
        };
        // No memory of its own: the pool's pages are freed on their own.
        let id = s.registry.insert(Kind::Image, raw.as_raw(), 0, 0);
        let image = Image {
            raw,
            id,
            format,
            extent,
            mips: layout.mips(),
            layers: layout.layers(),
            samples: vk::SampleCountFlags::TYPE_1,
            usage: convert::texture_usage(usage),
        };
        let view = if usage.contains(TextureUsage::SAMPLED) {
            let ty = if layout.dimension() == Dimension::D2Array {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            };
            match self.create_image_view(&ViewDesc {
                ty,
                ..ViewDesc::d2(image)
            }) {
                Ok(v) => Some(v),
                Err(e) => {
                    self.retire(image);
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Some(SparseTexture {
            texture: Texture {
                image,
                view,
                format: decoded,
                block,
                dimension: layout.dimension(),
                usage,
                owned: true,
            },
            layout: layout_of,
            tail: Vec::new(),
        }))
    }
}

/// A run of pages of one block of a [`PagePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pages {
    block: u32,
    first: u32,
    count: u32,
}

impl Pages {
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }
}

struct Block {
    memory: vk::DeviceMemory,
    offset: u64,
    /// Its slot, retired with the pool.
    id: Id,
    free: Vec<bool>,
}

/// Pages for sparse textures: blocks of device memory, page by page, a
/// page freed reused once its epoch has finished.
pub struct PagePool {
    device: Device,
    page: u64,
    per_block: u32,
    memory_types: u32,
    priority: Priority,
    max_blocks: usize,
    blocks: Vec<Block>,
    /// Freed in the epoch, not yet free.
    waiting: VecDeque<(u64, Pages)>,
    used: u64,
}

impl std::fmt::Debug for PagePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagePool")
            .field("page", &self.page)
            .field("per_block", &self.per_block)
            .field("blocks", &self.blocks.len())
            .field("used", &self.used)
            .field("waiting", &self.waiting.len())
            .finish_non_exhaustive()
    }
}

impl PagePool {
    /// Pages for textures of `layout` (pages of its size and memory
    /// types), in blocks of `block_bytes` (rounded to whole pages, 16 MiB
    /// a common choice), at most `max_blocks` of them.
    ///
    /// Drop it with (or after) retiring the textures its pages are bound
    /// to: its blocks are freed once the epoch it is dropped in finishes.
    #[must_use]
    pub fn new(
        device: &Device,
        layout: &SparseLayout,
        block_bytes: u64,
        max_blocks: usize,
        priority: majestix_core::desc::Priority,
    ) -> Self {
        let per_block = u32::try_from((block_bytes / layout.page).max(1)).unwrap_or(u32::MAX);
        Self {
            device: device.clone(),
            page: layout.page,
            per_block,
            memory_types: layout.memory_types,
            priority: convert::priority(priority),
            max_blocks,
            blocks: Vec::new(),
            waiting: VecDeque::new(),
            used: 0,
        }
    }

    /// Bytes of a page.
    #[must_use]
    pub const fn page(&self) -> u64 {
        self.page
    }

    /// Pages in use (bound, or freed and waiting for their epoch).
    #[must_use]
    pub const fn used(&self) -> u64 {
        self.used
    }

    /// Blocks made so far.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// `count` pages in a row (a tail may need several): `Ok(None)` when
    /// every block is full and no more may be made.
    ///
    /// # Errors
    ///
    /// Out of memory making a block.
    ///
    /// # Panics
    ///
    /// For no pages, or more than a block holds.
    pub fn alloc(&mut self, count: u32) -> Result<Option<Pages>> {
        assert!(
            count > 0 && count <= self.per_block,
            "{count} pages in a row"
        );
        self.reclaim();
        for (b, block) in self.blocks.iter_mut().enumerate() {
            if let Some(first) = run(&block.free, count) {
                block.free[first..first + count as usize].fill(false);
                self.used += u64::from(count);
                return Ok(Some(Pages {
                    block: u32::try_from(b).unwrap_or(u32::MAX),
                    first: u32::try_from(first).unwrap_or(u32::MAX),
                    count,
                }));
            }
        }
        if self.blocks.len() >= self.max_blocks {
            return Ok(None);
        }
        self.grow()?;
        self.alloc(count)
    }

    /// Frees `pages`: reused once the epoch being recorded now finishes.
    pub fn free(&mut self, pages: Pages) {
        self.waiting.push_back((self.device.epoch(), pages));
    }

    /// Frees the pages whose epoch has finished.
    pub fn reclaim(&mut self) {
        let s = &*self.device.shared;
        while let Some(&(epoch, pages)) = self.waiting.front() {
            if !s.finished(epoch) {
                break;
            }
            self.waiting.pop_front();
            let block = &mut self.blocks[pages.block as usize];
            let at = pages.first as usize;
            block.free[at..at + pages.count as usize].fill(true);
            self.used -= u64::from(pages.count);
        }
    }

    /// The memory and offset of `pages`.
    fn memory(&self, pages: Pages) -> (vk::DeviceMemory, u64) {
        let block = &self.blocks[pages.block as usize];
        (
            block.memory,
            block.offset + u64::from(pages.first) * self.page,
        )
    }

    fn grow(&mut self) -> Result<()> {
        let s: &Shared = &self.device.shared;
        let size = self.page * u64::from(self.per_block);
        let request = Request {
            req: vk::MemoryRequirements {
                size,
                alignment: self.page,
                memory_type_bits: self.memory_types,
            },
            wanted: MemoryUse::Device,
            tiling: numerobis::vulkan::alloc::Tiling::Optimal,
            required: 0,
            priority: self.priority,
            dedicated: (false, false),
            owner: Owner::Image(vk::Image::null()),
        };
        let at = s.allocate(&request)?;
        let id = s
            .registry
            .insert(Kind::Memory, at.memory.as_raw(), at.key, at.offset);
        self.blocks.push(Block {
            memory: at.memory,
            offset: at.offset,
            id,
            free: vec![true; self.per_block as usize],
        });
        Ok(())
    }
}

impl Drop for PagePool {
    fn drop(&mut self) {
        let s = &*self.device.shared;
        for block in &self.blocks {
            s.retire_id(block.id);
        }
    }
}

/// The first of `count` free pages in a row.
fn run(free: &[bool], count: u32) -> Option<usize> {
    let count = count as usize;
    let mut start = 0;
    let mut len = 0;
    for (i, &f) in free.iter().enumerate() {
        if f {
            if len == 0 {
                start = i;
            }
            len += 1;
            if len == count {
                return Some(start);
            }
        } else {
            len = 0;
        }
    }
    None
}

/// Binds and unbinds gathered for one `vkQueueBindSparse`.
#[derive(Debug, Default)]
pub struct SparseBinds {
    tiles: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>,
    tails: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>,
}

impl SparseBinds {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty() && self.tails.is_empty()
    }

    fn tile(
        &mut self,
        texture: &SparseTexture,
        at: (u32, u32, u32, u32),
        memory: (vk::DeviceMemory, u64),
    ) {
        let (layer, mip, x, y) = at;
        let region = texture
            .layout
            .tile_region(layer, mip, x, y)
            .unwrap_or_else(|| panic!("tile {x},{y} of mip {mip}, layer {layer}: not a tile"));
        let bind = vk::SparseImageMemoryBind {
            subresource: vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                array_layer: layer,
            },
            offset: vk::Offset3D {
                x: i32::try_from(region.x).unwrap_or(i32::MAX),
                y: i32::try_from(region.y).unwrap_or(i32::MAX),
                z: 0,
            },
            extent: vk::Extent3D {
                width: region.extent.width,
                height: region.extent.height,
                depth: 1,
            },
            memory: memory.0,
            memory_offset: memory.1,
            flags: vk::SparseMemoryBindFlags::empty(),
        };
        let image = texture.texture.image.raw;
        match self.tiles.iter_mut().find(|(i, _)| *i == image) {
            Some((_, binds)) => binds.push(bind),
            None => self.tiles.push((image, vec![bind])),
        }
    }

    /// Binds tile `(x, y)` of mip `mip` and layer `layer` of `texture` to
    /// `pages` (one page) of `pool`.
    ///
    /// # Panics
    ///
    /// For a tile outside the texture's tiles, or not one page.
    pub fn bind(
        &mut self,
        texture: &SparseTexture,
        (layer, mip, x, y): (u32, u32, u32, u32),
        pool: &PagePool,
        pages: Pages,
    ) {
        assert_eq!(pages.count, 1, "a tile takes one page");
        self.tile(texture, (layer, mip, x, y), pool.memory(pages));
    }

    /// Unbinds the tile: reading it gives what the device gives for
    /// unbound memory, writing it does nothing.
    ///
    /// # Panics
    ///
    /// For a tile outside the texture's tiles.
    pub fn unbind(&mut self, texture: &SparseTexture, at: (u32, u32, u32, u32)) {
        self.tile(texture, at, (vk::DeviceMemory::null(), 0));
    }

    /// Binds `texture`'s mip tail (each layer's, or the one), once: `false`
    /// (nothing bound) when the pool has no pages for it.
    ///
    /// # Errors
    ///
    /// As [`PagePool::alloc`].
    pub fn bind_tail(&mut self, texture: &mut SparseTexture, pool: &mut PagePool) -> Result<bool> {
        if texture.tail_bound() {
            return Ok(true);
        }
        let mut binds = Vec::new();
        let mut taken = Vec::new();
        for (offset, size) in texture.layout.tails() {
            let count = u32::try_from(size.div_ceil(pool.page())).unwrap_or(u32::MAX);
            let Some(pages) = pool.alloc(count)? else {
                for p in taken {
                    pool.free(p);
                }
                return Ok(false);
            };
            let (memory, memory_offset) = pool.memory(pages);
            binds.push(vk::SparseMemoryBind {
                resource_offset: offset,
                size,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
            taken.push(pages);
        }
        texture.tail = taken;
        self.tails.push((texture.texture.image.raw, binds));
        Ok(true)
    }

    /// Submits what was gathered on `queue` after `after`, and starts
    /// over. Work using the tiles bound waits for the [`Submission`]
    /// ([`Frame::after`](crate::Frame::after), `submit_after`).
    ///
    /// # Errors
    ///
    /// As [`Device::submit_after`]; [`Error::Invalid`](crate::Error::Invalid) for a queue
    /// without sparse binding.
    pub fn submit(
        &mut self,
        device: &Device,
        queue: &Queue,
        after: &[&Submission],
    ) -> Result<Submission> {
        let images: Vec<vk::SparseImageMemoryBindInfo<'_>> = self
            .tiles
            .iter()
            .map(|(image, binds)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let opaque: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = self
            .tails
            .iter()
            .map(|(image, binds)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(*image)
                    .binds(binds)
            })
            .collect();
        let submitted = device.bind_sparse(queue, after, &images, &opaque);
        self.tiles.clear();
        self.tails.clear();
        submitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_first_fit() {
        let free = [true, false, true, true, false, true, true, true];
        assert_eq!(run(&free, 1), Some(0));
        assert_eq!(run(&free, 2), Some(2));
        assert_eq!(run(&free, 3), Some(5));
        assert_eq!(run(&free, 4), None);
    }

    #[test]
    fn tiles_are_cut_at_the_edges() {
        let l = SparseLayout {
            tile: Extent::new(128, 128),
            page: 65536,
            tail_first: 3,
            tail_size: 65536,
            tail_offset: 0,
            tail_stride: 0,
            single_tail: false,
            extent: Extent::new(300, 200),
            mips: 9,
            layers: 2,
            memory_types: 1,
        };
        assert_eq!(l.tiles(0), Some((3, 2)));
        assert_eq!(l.tiles(1), Some((2, 1)));
        assert_eq!(l.tiles(3), None);
        let r = l.tile_region(1, 0, 2, 1).unwrap();
        assert_eq!((r.x, r.y, r.extent), (256, 128, Extent::new(44, 72)));
        assert_eq!(l.tile_region(0, 0, 3, 0), None);
        assert_eq!(l.tile_region(2, 0, 0, 0), None);
        assert_eq!(l.tails().count(), 2);
    }
}
