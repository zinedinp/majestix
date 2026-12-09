//! The texture cache: built from the portable bytes, copied back on a new
//! device, and rebuilt whenever an entry doesn't check out.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{MODERN, both, gpu};
use majestix_core::backend::{Barrier, Recording as Rec};
use majestix_core::desc::{
    Access, BlockFormat, BufferDesc, BufferUsage, Dimension, Extent, Format, Memory, Priority,
    Region, TextureUsage,
};
use majestix_core::image::{Crc32c, ImageBuf, Layout};
use majestix_vk::texture::{Outcome, TextureCache};
use majestix_vk::{Device, Texture, Vulkan};

/// A directory of the test's own, empty.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("texture-cache-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn filled(layout: Layout, seed: usize) -> ImageBuf {
    let mut buf = ImageBuf::zeroed(layout);
    for (i, b) in buf.bytes_mut().iter_mut().enumerate() {
        *b = u8::try_from((i * 13 + seed * 5) % 241).expect("below 241");
    }
    buf
}

/// Every subresource of `texture` (in `SAMPLED_READ`) in its canonical
/// place.
fn read_back(d: &Device, texture: Texture, layout: Layout) -> ImageBuf {
    let back = <Device as majestix_core::backend::Device<Vulkan>>::create_buffer(
        d,
        &BufferDesc {
            memory: Memory::Readback,
            ..BufferDesc::new(layout.size(), BufferUsage::COPY_DST)
        },
    )
    .unwrap();
    let copied = <Device as majestix_core::backend::Device<Vulkan>>::submit(d, &[], |rec| {
        Rec::barrier(
            rec,
            &[Barrier::texture(
                texture,
                Access::SAMPLED_READ,
                Access::COPY_READ,
            )],
        );
        for mip in 0..layout.mips() {
            for layer in 0..layout.layers() {
                let sub = layout.subresource(mip, layer).unwrap();
                let region = Region {
                    mip,
                    layer,
                    x: 0,
                    y: 0,
                    z: 0,
                    extent: sub.extent,
                };
                Rec::copy_texture_to_buffer(rec, texture, region, back, sub.offset);
            }
        }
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
    let mut out = ImageBuf::zeroed(layout);
    <Device as majestix_core::backend::Device<Vulkan>>::read(d, &copied, back, 0, out.bytes_mut())
        .unwrap();
    <Device as majestix_core::backend::Device<Vulkan>>::retire_buffer(d, back);
    out
}

fn same_texels(a: &ImageBuf, b: &ImageBuf) -> bool {
    let l = a.layout();
    (0..l.mips()).all(|m| (0..l.layers()).all(|y| a.subresource(m, y) == b.subresource(m, y)))
}

/// Loads `image` as `fingerprint` through `cache` and checks its texels;
/// whether the source was read, and the outcome.
fn load(
    cache: &TextureCache,
    d: &Device,
    fingerprint: [u8; 16],
    image: &ImageBuf,
) -> (Outcome, bool) {
    let layout = image.layout();
    let mut read = false;
    let loaded = cache
        .load_or_build(
            fingerprint,
            &layout,
            TextureUsage::COPY_SRC,
            Priority::Normal,
            || {
                read = true;
                Ok(image.clone())
            },
        )
        .unwrap();
    if let Some(s) = &loaded.submission {
        s.wait(std::time::Duration::from_secs(30)).unwrap();
    }
    let back = read_back(d, loaded.texture, layout);
    assert!(
        same_texels(&back, image),
        "{:?} gives the image",
        loaded.outcome
    );
    d.retire_texture(loaded.texture);
    (loaded.outcome, read)
}

/// The one entry in `dir`.
fn entry(dir: &Path) -> PathBuf {
    let mut all: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(all.len(), 1, "{all:?}");
    all.pop().unwrap()
}

/// Changes `entry` with `change` and makes its header's CRC right again,
/// so only what changed tells.
fn forge(entry: &Path, change: impl FnOnce(&mut Vec<u8>)) {
    let mut bytes = fs::read(entry).unwrap();
    change(&mut bytes);
    let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut crc = Crc32c::new();
    crc.update(&bytes[..164]);
    crc.update(&bytes[168..168 + count * 8]);
    let sum = crc.finish().to_le_bytes();
    bytes[164..168].copy_from_slice(&sum);
    fs::write(entry, bytes).unwrap();
}

/// A name, and what it does to an entry's bytes.
type Damage = (&'static str, fn(&mut Vec<u8>));

#[test]
fn entries_are_built_hit_and_rebuilt() {
    both(|gpu_now| {
        let d = gpu_now.device();
        let dir = scratch("entries");
        let Some(cache) = d.texture_cache(&dir) else {
            eprintln!("no host image copies: skipped");
            return;
        };
        let cache = cache.always();
        let layout = Layout::new(
            Format::Rgba8Unorm,
            Extent::new(37, 21),
            5,
            3,
            Dimension::D2Array,
        )
        .unwrap();
        let image = filled(layout, 1);
        let print = [1; 16];
        assert_eq!(load(&cache, d, print, &image), (Outcome::Built, true));
        assert_eq!(load(&cache, d, print, &image), (Outcome::Hit, false));
        // On a device of its own (another instance, the same GPU).
        {
            let other = gpu(MODERN).unwrap();
            let again = other.device().texture_cache(&dir).unwrap().always();
            assert_eq!(again.device_key(), cache.device_key());
            assert_eq!(
                load(&again, other.device(), print, &image),
                (Outcome::Hit, false)
            );
        }
        let file = entry(&dir);
        let len = fs::metadata(&file).unwrap().len();
        // Damage anywhere is caught: the payload, the header, the end.
        let damages: [Damage; 3] = [
            ("payload", |b| *b.last_mut().unwrap() ^= 1),
            ("header", |b| b[20] ^= 0x10),
            ("truncated", |b| b.truncate(b.len() - 3)),
        ];
        for (what, damage) in damages {
            let mut bytes = fs::read(&file).unwrap();
            damage(&mut bytes);
            fs::write(&file, bytes).unwrap();
            assert_eq!(
                load(&cache, d, print, &image),
                (Outcome::Rebuilt, true),
                "{what}"
            );
            assert_eq!(fs::metadata(&file).unwrap().len(), len, "{what}: rewritten");
        }
        // Forged so that the CRCs hold: another driver build, sizes that
        // aren't what the driver says now.
        forge(&file, |b| b[80] ^= 1);
        assert_eq!(load(&cache, d, print, &image), (Outcome::Rebuilt, true));
        forge(&file, |b| b[168] ^= 4);
        assert_eq!(load(&cache, d, print, &image), (Outcome::Rebuilt, true));
        // Another asset is another entry.
        let other = filled(layout, 2);
        assert_eq!(load(&cache, d, [2; 16], &other), (Outcome::Built, true));
        assert_eq!(load(&cache, d, print, &image), (Outcome::Hit, false));
        // Blocks too, and a cube.
        if d.supports_block(BlockFormat::Bc7Unorm, TextureUsage::SAMPLED) {
            let cube = Layout::new(
                BlockFormat::Bc7Unorm,
                Extent::new(32, 32),
                6,
                6,
                Dimension::Cube,
            )
            .unwrap();
            let bc = filled(cube, 3);
            let (first, _) = load(&cache, d, [3; 16], &bc);
            assert!(
                matches!(first, Outcome::Built | Outcome::Portable),
                "{first:?}"
            );
            if first == Outcome::Built {
                assert_eq!(load(&cache, d, [3; 16], &bc), (Outcome::Hit, false));
            }
        }
        // As it would decide, paying or not: the texels are right.
        let judged = d.texture_cache(&dir).unwrap();
        let (outcome, _) = load(&judged, d, [4; 16], &image);
        eprintln!("without always(): {outcome:?}");
        d.wait_idle().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    });
}
