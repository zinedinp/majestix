//! A virtual texture: a [`SparseTexture`] streamed tile by tile from a
//! portable texture file, its tiles kept or dropped by a
//! [`Residency`] under a memory limit, and a *min-LOD map* that tells
//! shaders how fine they may sample.
//!
//! The host says which tiles a frame would like ([`VirtualTexture::want`],
//! [`want_area`](VirtualTexture::want_area): from what it draws, on the
//! CPU), then calls [`update`](VirtualTexture::update) once a frame: it
//! drops the tiles least recently wanted above the limit, binds pages
//! for those to load, reads their texels straight from the file into
//! staging and copies them in, and keeps the map current. The frame that
//! samples waits for the submission it returns
//! ([`Frame::after`](crate::Frame::after)).
//!
//! # Shader contract
//!
//! The map ([`VirtualTexture::min_lod_map`]) is an `R8Uint` array texture
//! of one texel per tile of mip 0 per layer: the finest mip from which
//! every coarser mip of that area is resident. A shader samples at
//! `max(textureQueryLod(..).y, minLod[tile])` (with `textureLod`), so it
//! never reads a tile that isn't there. The mip tail (or, where the
//! driver tiles every mip, the smallest mip) is always resident.

use std::collections::HashMap;
use std::io::{Read, Seek};

use majestix_core::backend::{Barrier, Recording as CoreRecording};
use majestix_core::desc::{
    Access, Dimension, Extent, Format, Priority, Region, TextureDesc, TextureUsage,
};
use majestix_core::image::residency::{Action, Residency};
use majestix_core::image::upload::UploadError;
use majestix_core::image::{FileError, Sink, TextureFile};

use super::sparse::{PagePool, Pages, SparseBinds, SparseTexture};
use crate::{Device, Error, Queue, Submission, Texture, Vulkan};

/// A tile of a virtual texture: `(x, y)` of mip `mip`, layer `layer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile {
    pub layer: u32,
    pub mip: u32,
    pub x: u32,
    pub y: u32,
}

/// A sparse texture streamed from a texture file. See the
/// [module](self).
pub struct VirtualTexture<R> {
    sparse: SparseTexture,
    pool: PagePool,
    file: TextureFile<R>,
    residency: Residency<Tile>,
    /// The pages of the tiles resident (as planned).
    pages: HashMap<Tile, Pages>,
    binds: SparseBinds,
    map: Texture,
    /// Per layer, row by row: the map's texels.
    min_lod: Vec<u8>,
    /// The tail (or smallest mip) uploaded, the image no longer
    /// undefined.
    started: bool,
}

impl<R> std::fmt::Debug for VirtualTexture<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualTexture")
            .field("sparse", &self.sparse)
            .field("pool", &self.pool)
            .field("tiles", &self.pages.len())
            .finish_non_exhaustive()
    }
}

impl<R: Read + Seek> VirtualTexture<R> {
    /// A virtual texture of `file`'s image, with pages for its tiles in
    /// blocks of 16 MiB, at most `max_blocks` of them. `Ok(None)` where
    /// the device has no sparse texture of its layout
    /// ([`Device::supports_sparse`]).
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn new(
        device: &Device,
        file: TextureFile<R>,
        max_blocks: usize,
    ) -> Result<Option<Self>, Error> {
        let layout = file.layout();
        // Readable too, for a host that checks what it streamed.
        let usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC;
        let Some(sparse) = device.create_sparse_texture(&layout, usage)? else {
            return Ok(None);
        };
        let l = sparse.layout;
        let pool = PagePool::new(device, &l, 16 << 20, max_blocks, Priority::Normal);
        let (across, down) = l.tiles(0).unwrap_or((1, 1));
        let map = device.create_texture(&TextureDesc {
            format: Format::R8Uint,
            extent: Extent::new(across, down),
            mips: 1,
            layers: l.layers,
            dimension: Dimension::D2Array,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            priority: Priority::Normal,
        });
        let map = match map {
            Ok(m) => m,
            Err(e) => {
                device.retire_texture(sparse.texture);
                return Err(e);
            }
        };
        let mut vt = Self {
            sparse,
            pool,
            file,
            residency: Residency::new(),
            pages: HashMap::new(),
            binds: SparseBinds::new(),
            map,
            min_lod: vec![0; (across * down * l.layers) as usize],
            started: false,
        };
        // Without a tail, the smallest mip's tiles stay instead.
        if l.tail_first >= l.mips {
            let mip = l.mips - 1;
            for layer in 0..l.layers {
                let tile = Tile {
                    layer,
                    mip,
                    x: 0,
                    y: 0,
                };
                vt.residency
                    .insert_levels(tile, &[vt.pool.page()], 1, Priority::High);
                vt.residency.pin(tile, true);
            }
        }
        vt.recompute();
        Ok(Some(vt))
    }

    /// The sparse texture: sample it through its view.
    #[must_use]
    pub fn texture(&self) -> &SparseTexture {
        &self.sparse
    }

    /// The min-LOD map (see the [module](self)), in
    /// [`Access::SAMPLED_READ`] once [`update`](Self::update) has run.
    #[must_use]
    pub fn min_lod_map(&self) -> Texture {
        self.map
    }

    /// The map's texels as last computed: per layer, rows of mip 0's
    /// tiles.
    #[must_use]
    pub fn min_lod(&self) -> &[u8] {
        &self.min_lod
    }

    /// Tiles resident (as planned).
    #[must_use]
    pub fn resident_tiles(&self) -> usize {
        self.pages.len()
    }

    /// Whether `tile` is resident (as planned).
    #[must_use]
    pub fn is_resident(&self, tile: Tile) -> bool {
        self.pages.contains_key(&tile)
    }

    /// `frame` would like `tile` (a tile of a mip above the tail).
    /// `false` for one that isn't.
    pub fn want(&mut self, tile: Tile, frame: u64) -> bool {
        let l = self.sparse.layout;
        if l.tile_region(tile.layer, tile.mip, tile.x, tile.y)
            .is_none()
        {
            return false;
        }
        if !self.residency.contains(tile) {
            self.residency
                .insert_levels(tile, &[self.pool.page()], 0, Priority::Normal);
        }
        self.residency.touch(tile, frame, 0)
    }

    /// `frame` would like the tiles of mip `mip` of layer `layer` that the
    /// texels `x0..x1`, `y0..y1` of that mip touch (none of the tail's).
    pub fn want_area(
        &mut self,
        frame: u64,
        layer: u32,
        mip: u32,
        (x0, y0): (u32, u32),
        (x1, y1): (u32, u32),
    ) {
        let l = self.sparse.layout;
        let Some((across, down)) = l.tiles(mip) else {
            return;
        };
        let (tw, th) = (l.tile.width, l.tile.height);
        for y in (y0 / th)..y1.div_ceil(th).min(down) {
            for x in (x0 / tw)..x1.div_ceil(tw).min(across) {
                self.want(Tile { layer, mip, x, y }, frame);
            }
        }
    }

    /// Plans `frame` under `limit` bytes of tiles, uploading at most
    /// `upload` bytes of them (at least one tile); binds, unbinds and
    /// uploads after `after`. The submission sampling waits for (`None`
    /// when nothing changed).
    ///
    /// # Errors
    ///
    /// Reading the file (the tiles of this update are dropped again), or
    /// the device's.
    pub fn update(
        &mut self,
        device: &Device,
        queue: &Queue,
        frame: u64,
        limit: u64,
        upload: u64,
        after: &[&Submission],
    ) -> Result<Option<Submission>, UploadError<Error>> {
        self.pool.reclaim();
        if !self.started && !self.binds.bind_tail(&mut self.sparse, &mut self.pool)? {
            return Err(UploadError::Backend(Error::Invalid(
                "no pages for the mip tail",
            )));
        }
        let mut actions = Vec::new();
        self.residency.plan(frame, limit, upload, &mut actions);
        let mut loads: Vec<Tile> = Vec::new();
        for action in actions {
            match action {
                Action::Load { key, .. } => match self.pool.alloc(1)? {
                    Some(pages) => {
                        self.binds.bind(
                            &self.sparse,
                            (key.layer, key.mip, key.x, key.y),
                            &self.pool,
                            pages,
                        );
                        self.pages.insert(key, pages);
                        loads.push(key);
                    }
                    None => {
                        self.residency.done(key, false);
                    }
                },
                Action::Evict { key, .. } | Action::Shrink { key, .. } => {
                    if let Some(pages) = self.pages.remove(&key) {
                        self.binds
                            .unbind(&self.sparse, (key.layer, key.mip, key.x, key.y));
                        self.pool.free(pages);
                    }
                    self.residency.done(key, true);
                }
                _ => {}
            }
        }
        let bound = if self.binds.is_empty() {
            None
        } else {
            Some(self.binds.submit(device, queue, after)?)
        };
        let before = self.min_lod.clone();
        self.recompute();
        let map_changed = before != self.min_lod || !self.started;
        if self.started && loads.is_empty() && !map_changed {
            return Ok(bound);
        }
        let waits: Vec<&Submission> = match &bound {
            Some(b) => vec![b],
            None => after.to_vec(),
        };
        match self.upload(device, &waits, &loads) {
            Ok(s) => {
                for &tile in &loads {
                    self.residency.done(tile, true);
                }
                self.started = true;
                Ok(Some(s))
            }
            Err(e) => {
                for &tile in &loads {
                    if let Some(pages) = self.pages.remove(&tile) {
                        self.binds
                            .unbind(&self.sparse, (tile.layer, tile.mip, tile.x, tile.y));
                        self.pool.free(pages);
                    }
                    self.residency.done(tile, false);
                }
                self.recompute();
                Err(e)
            }
        }
    }

    /// The map from the tiles resident: for each tile of mip 0, the finest
    /// mip down to which every mip over it is resident.
    fn recompute(&mut self) {
        let l = self.sparse.layout;
        let (across, down) = l.tiles(0).unwrap_or((1, 1));
        for layer in 0..l.layers {
            for y in 0..down {
                for x in 0..across {
                    let mut lod = l.tail_first;
                    for mip in (0..l.tail_first).rev() {
                        let tile = Tile {
                            layer,
                            mip,
                            x: x >> mip,
                            y: y >> mip,
                        };
                        if !self.pages.contains_key(&tile) {
                            break;
                        }
                        lod = mip;
                    }
                    let at = ((layer * down + y) * across + x) as usize;
                    self.min_lod[at] = u8::try_from(lod).unwrap_or(u8::MAX);
                }
            }
        }
    }

    /// Uploads the tail (the first time), `loads` and the map.
    fn upload(
        &mut self,
        device: &Device,
        after: &[&Submission],
        loads: &[Tile],
    ) -> Result<Submission, UploadError<Error>> {
        let layout = self.file.layout();
        let l = self.sparse.layout;
        let align = layout.align();
        let tail = (!self.started && l.tail_first < l.mips).then_some(l.tail_first..l.mips);
        let mut at = 0u64;
        // The tail: the start of the file's bytes, smallest mips first.
        let mut tail_copies: Vec<(u64, Region)> = Vec::new();
        if let Some(mips) = tail.clone() {
            let run = layout.mips_bytes(mips.clone());
            at = run.end - run.start;
            tail_copies.extend(layout.copies(0, mips));
        }
        let mut tiles = Vec::with_capacity(loads.len());
        for &tile in loads {
            let region = l
                .tile_region(tile.layer, tile.mip, tile.x, tile.y)
                .expect("a planned tile");
            let bytes = layout
                .check_update(region)
                .map_err(|e| UploadError::File(FileError::Layout(e)))?;
            at = at.next_multiple_of(align);
            tiles.push((at, region));
            at += bytes;
        }
        at = at.next_multiple_of(align);
        let map_at = at;
        at += self.min_lod.len() as u64;
        let file = &mut self.file;
        let min_lod = &self.min_lod;
        let (sparse, map, started) = (self.sparse.texture, self.map, self.started);
        let (across, down) = l.tiles(0).unwrap_or((1, 1));
        <Device as majestix_core::backend::Device<Vulkan>>::upload_with(
            device,
            after,
            at,
            align,
            |sink: &mut Sink<'_>| {
                if let Some(mips) = tail.clone() {
                    file.read_mips(mips, sink, 0).map_err(UploadError::File)?;
                }
                for &(offset, region) in &tiles {
                    let to = usize::try_from(offset)
                        .map_err(|_| UploadError::File(FileError::Limit("bytes")))?;
                    file.read_rect(region, sink, to)
                        .map_err(UploadError::File)?;
                }
                sink.put(usize::try_from(map_at).unwrap_or(usize::MAX), min_lod);
                Ok(())
            },
            |rec, buffer, offset| {
                let before = if started {
                    Access::SAMPLED_READ
                } else {
                    Access::NONE
                };
                CoreRecording::barrier(
                    rec,
                    &[
                        Barrier::texture(sparse, before, Access::COPY_WRITE),
                        Barrier::texture(map, before, Access::COPY_WRITE),
                    ],
                );
                for &(o, region) in tail_copies.iter().chain(&tiles) {
                    CoreRecording::copy_buffer_to_texture(rec, buffer, offset + o, sparse, region);
                }
                for layer in 0..l.layers {
                    let row = u64::from(across) * u64::from(down) * u64::from(layer);
                    CoreRecording::copy_buffer_to_texture(
                        rec,
                        buffer,
                        offset + map_at + row,
                        map,
                        Region {
                            layer,
                            ..Region::whole(Extent::new(across, down))
                        },
                    );
                }
                CoreRecording::barrier(
                    rec,
                    &[
                        Barrier::texture(sparse, Access::COPY_WRITE, Access::SAMPLED_READ),
                        Barrier::texture(map, Access::COPY_WRITE, Access::SAMPLED_READ),
                    ],
                );
                Ok(())
            },
        )
    }

    /// Retires the textures and frees every page; the pool's blocks go
    /// once the epoch finishes.
    pub fn retire(mut self, device: &Device) {
        for (_, pages) in self.pages.drain() {
            self.pool.free(pages);
        }
        device.retire_texture(self.map);
        self.sparse.retire(device, &mut self.pool);
    }
}
