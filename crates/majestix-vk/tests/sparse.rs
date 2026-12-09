//! Sparse textures: the tail and a tile bound, filled and read back; pages
//! freed and reused after their epoch.

mod common;

use common::both;
use majestix_core::backend::{Barrier, Device as CoreDevice, Recording as Rec};
use majestix_core::desc::{
    Access, BufferDesc, BufferUsage, Dimension, Extent, Format, Memory, Priority, Region,
    TextureUsage,
};
use std::io::Cursor;

use majestix_core::image::{ImageBuf, Layout, Limits, TextureFile, WriteOptions};
use majestix_vk::numerobis::vulkan::Capability as Cap;
use majestix_vk::texture::{PagePool, SparseBinds, VirtualTexture};
use majestix_vk::{Device, Vulkan};

fn bytes_of(region: Region, seed: u8) -> Vec<u8> {
    let n = region.extent.width as usize * region.extent.height as usize * 4;
    (0..n)
        .map(|i| {
            u8::try_from(i % 251)
                .unwrap()
                .wrapping_mul(7)
                .wrapping_add(seed)
        })
        .collect()
}

/// Writes each region's bytes into `texture` after `after`, reads them all
/// back, and checks them.
fn fill_and_check(
    d: &Device,
    after: &majestix_vk::Submission,
    texture: majestix_vk::Texture,
    regions: &[(Region, Vec<u8>)],
) {
    let total: u64 = regions.iter().map(|(_, b)| b.len() as u64).sum();
    let make = |memory, usage| {
        <Device as CoreDevice<Vulkan>>::create_buffer(
            d,
            &BufferDesc {
                memory,
                ..BufferDesc::new(total, usage)
            },
        )
        .unwrap()
    };
    let up = make(Memory::Upload, BufferUsage::COPY_SRC);
    let back = make(Memory::Readback, BufferUsage::COPY_DST);
    let mut at = 0;
    for (_, bytes) in regions {
        <Device as CoreDevice<Vulkan>>::write(d, up, at, bytes).unwrap();
        at += bytes.len() as u64;
    }
    let done = <Device as CoreDevice<Vulkan>>::submit(d, &[after], |rec| {
        Rec::barrier(
            rec,
            &[Barrier::texture(texture, Access::NONE, Access::COPY_WRITE)],
        );
        let mut at = 0;
        for (region, bytes) in regions {
            Rec::copy_buffer_to_texture(rec, up, at, texture, *region);
            at += bytes.len() as u64;
        }
        Rec::barrier(
            rec,
            &[Barrier::texture(
                texture,
                Access::COPY_WRITE,
                Access::COPY_READ,
            )],
        );
        let mut at = 0;
        for (region, bytes) in regions {
            Rec::copy_texture_to_buffer(rec, texture, *region, back, at);
            at += bytes.len() as u64;
        }
        Rec::barrier(
            rec,
            &[Barrier::buffer(back, Access::COPY_WRITE, Access::HOST_READ)],
        );
        Ok(())
    })
    .unwrap();
    let mut out = vec![0u8; usize::try_from(total).unwrap()];
    <Device as CoreDevice<Vulkan>>::read(d, &done, back, 0, &mut out).unwrap();
    let mut at = 0;
    for (region, bytes) in regions {
        assert_eq!(&out[at..at + bytes.len()], &bytes[..], "{region:?}");
        at += bytes.len();
    }
    <Device as CoreDevice<Vulkan>>::retire_buffer(d, up);
    <Device as CoreDevice<Vulkan>>::retire_buffer(d, back);
}

#[test]
fn tiles_and_tails_bind_fill_and_free() {
    both(tiles_and_tails);
}

/// Without timeline semaphores, later work waits for binding on the CPU.
#[test]
fn binding_orders_without_timelines() {
    let Some(gpu) = common::gpu(&[Cap::SparseImage2D]) else {
        return;
    };
    assert!(!gpu.device().has_timeline_semaphores());
    tiles_and_tails(&gpu);
    drop(gpu);
    assert_eq!(common::ERRORS.load(std::sync::atomic::Ordering::SeqCst), 0);
}

fn tiles_and_tails(gpu: &common::Gpu) {
    let d = gpu.device();
    let usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC;
    let layout = Layout::new(
        Format::Rgba8Unorm,
        Extent::new(512, 384),
        10,
        2,
        Dimension::D2Array,
    )
    .unwrap();
    if !d.supports_sparse(&layout, usage) {
        eprintln!("no sparse textures: skipped");
        return;
    }
    let mut texture = d.create_sparse_texture(&layout, usage).unwrap().unwrap();
    let l = texture.layout;
    eprintln!("sparse layout {l:?}");
    assert!(l.tail_first > 0 && l.tail_first <= l.mips, "{l:?}");
    let mut pool = PagePool::new(d, &l, 16 * l.page, 4, Priority::Normal);
    let mut binds = SparseBinds::new();
    assert!(binds.bind_tail(&mut texture, &mut pool).unwrap());
    assert!(texture.tail_bound());
    let tile = (1, 0, 1, 1);
    let page = pool.alloc(1).unwrap().unwrap();
    binds.bind(&texture, tile, &pool, page);
    let bound = binds.submit(d, gpu.queue(), &[]).unwrap();
    assert!(binds.is_empty());
    // The tile, and every mip of the tail.
    let mut regions = vec![{
        let r = l.tile_region(tile.0, tile.1, tile.2, tile.3).unwrap();
        (r, bytes_of(r, 1))
    }];
    for mip in l.tail_first..l.mips {
        for layer in 0..l.layers {
            let r = Region {
                mip,
                layer,
                ..Region::whole(layout.extent().mip(mip))
            };
            regions.push((r, bytes_of(r, u8::try_from(mip * 3 + layer).unwrap())));
        }
    }
    fill_and_check(d, &bound, texture.texture, &regions);
    // Unbound and freed: the page comes back once its epoch is done.
    binds.unbind(&texture, tile);
    pool.free(page);
    let unbound = binds.submit(d, gpu.queue(), &[&bound]).unwrap();
    unbound.wait(std::time::Duration::from_secs(30)).unwrap();
    d.wait_idle().unwrap();
    d.collect();
    let used = pool.used();
    assert_eq!(pool.alloc(1).unwrap(), Some(page), "reused after its epoch");
    assert_eq!(pool.used(), used, "the same page again");
    pool.free(page);
    texture.retire(d, &mut pool);
    drop(pool);
    d.wait_idle().unwrap();
    d.collect();
}

/// Every texel of mip `mip` (layer 0) of `texture`, in `SAMPLED_READ`.
fn read_mip(d: &Device, texture: majestix_vk::Texture, layout: &Layout, mip: u32) -> Vec<u8> {
    let sub = layout.subresource(mip, 0).unwrap();
    let back = <Device as CoreDevice<Vulkan>>::create_buffer(
        d,
        &BufferDesc {
            memory: Memory::Readback,
            ..BufferDesc::new(sub.size, BufferUsage::COPY_DST)
        },
    )
    .unwrap();
    let done = <Device as CoreDevice<Vulkan>>::submit(d, &[], |rec| {
        Rec::barrier(
            rec,
            &[Barrier::texture(
                texture,
                Access::SAMPLED_READ,
                Access::COPY_READ,
            )],
        );
        let region = Region {
            mip,
            ..Region::whole(sub.extent)
        };
        Rec::copy_texture_to_buffer(rec, texture, region, back, 0);
        Rec::barrier(
            rec,
            &[
                Barrier::buffer(back, Access::COPY_WRITE, Access::HOST_READ),
                Barrier::texture(texture, Access::COPY_READ, Access::SAMPLED_READ),
            ],
        );
        Ok(())
    })
    .unwrap();
    let mut out = vec![0u8; usize::try_from(sub.size).unwrap()];
    <Device as CoreDevice<Vulkan>>::read(d, &done, back, 0, &mut out).unwrap();
    <Device as CoreDevice<Vulkan>>::retire_buffer(d, back);
    out
}

#[test]
fn virtual_textures_stream_tiles_and_keep_the_map() {
    both(|gpu| {
        let d = gpu.device();
        let queue = gpu.queue();
        let layout = Layout::d2(Format::Rgba8Unorm, 512, 512, 10).unwrap();
        if !d.supports_sparse(&layout, TextureUsage::SAMPLED | TextureUsage::COPY_DST) {
            eprintln!("no sparse textures: skipped");
            return;
        }
        let mut image = ImageBuf::zeroed(layout);
        for (i, b) in image.bytes_mut().iter_mut().enumerate() {
            *b = u8::try_from((i * 29 + 3) % 247).unwrap();
        }
        let mut bytes = Vec::new();
        majestix_core::image::file::write(&mut bytes, &image.data(), &WriteOptions::new()).unwrap();
        let file = TextureFile::open(Cursor::new(bytes), &Limits::DEFAULT).unwrap();
        let mut vt = VirtualTexture::new(d, file, 2).unwrap().unwrap();
        let l = vt.texture().layout;
        let want = |vt: &mut VirtualTexture<_>, frame, mips: std::ops::Range<u32>| {
            for mip in mips {
                vt.want_area(frame, 0, mip, (0, 0), (u32::MAX, u32::MAX));
            }
        };
        let tiles = |mips: std::ops::Range<u32>| -> u64 {
            mips.map(|m| {
                let (a, b) = l.tiles(m).unwrap();
                u64::from(a * b)
            })
            .sum()
        };
        // Everything: mip 0 is all there, the map all 0.
        want(&mut vt, 1, 0..l.tail_first);
        let done = vt
            .update(d, queue, 1, u64::MAX, u64::MAX, &[])
            .unwrap()
            .unwrap();
        done.wait(std::time::Duration::from_secs(30)).unwrap();
        assert_eq!(vt.resident_tiles() as u64, tiles(0..l.tail_first));
        assert!(vt.min_lod().iter().all(|&m| m == 0), "{:?}", vt.min_lod());
        let texture = vt.texture().texture;
        assert_eq!(
            read_mip(d, texture, &layout, 0),
            image.subresource(0, 0).unwrap()
        );
        // Mip 0 no longer wanted and over the limit: its tiles go, the map
        // says 1.
        want(&mut vt, 2, 1..l.tail_first);
        let keep = tiles(1..l.tail_first) * l.page;
        let limit = keep * 20 / 19 + l.page / 2;
        let done = vt
            .update(d, queue, 2, limit, u64::MAX, &[])
            .unwrap()
            .unwrap();
        done.wait(std::time::Duration::from_secs(30)).unwrap();
        assert_eq!(vt.resident_tiles() as u64, tiles(1..l.tail_first));
        assert!(vt.min_lod().iter().all(|&m| m == 1), "{:?}", vt.min_lod());
        assert_eq!(
            read_mip(d, texture, &layout, 1),
            image.subresource(1, 0).unwrap()
        );
        // Back again, on pages freed a frame ago.
        d.wait_idle().unwrap();
        d.collect();
        want(&mut vt, 3, 0..l.tail_first);
        let done = vt
            .update(d, queue, 3, u64::MAX, u64::MAX, &[])
            .unwrap()
            .unwrap();
        done.wait(std::time::Duration::from_secs(30)).unwrap();
        assert!(vt.min_lod().iter().all(|&m| m == 0));
        assert_eq!(
            read_mip(d, texture, &layout, 0),
            image.subresource(0, 0).unwrap()
        );
        // Nothing new: nothing to do.
        want(&mut vt, 4, 0..l.tail_first);
        assert!(
            vt.update(d, queue, 4, u64::MAX, u64::MAX, &[])
                .unwrap()
                .is_none()
        );
        vt.retire(d);
        d.wait_idle().unwrap();
        d.collect();
    });
}
