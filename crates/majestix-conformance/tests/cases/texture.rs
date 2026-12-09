//! Images through `majestix_core::image`: files, staging and uploads into
//! textures, read back subresource by subresource.

use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use majestix_core::backend::Texture as _;
use majestix_core::backend::{
    Api, Barrier, Commands as _, Device, Features, Frame as _, Graphics, InPass as _, Mapped as _,
    Recording, Resource, Staging, Submission as _,
};
use majestix_core::desc::{
    Access, BindingKind, BlockFormat, BufferDesc, BufferUsage, ColorTarget, Dimension, Extent,
    Format, LayoutEntry, Load, Memory, PassDesc, Priority, Region, SamplerDesc, Store,
    TextureUsage,
};
use majestix_core::image::upload::UploadError;
use majestix_core::image::{
    self, FileError, ImageBuf, ImageData, Layout, LayoutError, Limits, StreamOptions, TextureFile,
    WriteOptions, upload,
};

use super::{Name, Shaders, run_frame};

const TIMEOUT: Duration = Duration::from_secs(30);

/// Bytes that differ per subresource, texel and channel.
fn filled(layout: Layout, seed: usize) -> ImageBuf {
    let mut buf = ImageBuf::zeroed(layout);
    for (i, b) in buf.bytes_mut().iter_mut().enumerate() {
        *b = u8::try_from((i * 31 + seed * 7) % 251).expect("below 251");
    }
    buf
}

fn usage() -> TextureUsage {
    TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC
}

/// Every subresource of `texture` (in `access`, and left in it), after
/// `after`, into its canonical place.
fn read_back<B: Shaders>(
    device: &B::Device,
    after: &B::Submission,
    texture: B::Texture,
    layout: Layout,
    access: Access,
) -> ImageBuf {
    let back = device
        .create_buffer(&BufferDesc {
            memory: Memory::Readback,
            ..BufferDesc::new(layout.size(), BufferUsage::COPY_DST)
        })
        .expect("a readback buffer");
    let copied = device
        .submit(&[after], |rec| {
            rec.barrier(&[Barrier::texture(texture, access, Access::COPY_READ)]);
            for mip in 0..layout.mips() {
                for layer in 0..layout.layers() {
                    let sub = layout.subresource(mip, layer).expect("in range");
                    let region = Region {
                        mip,
                        layer,
                        x: 0,
                        y: 0,
                        z: 0,
                        extent: sub.extent,
                    };
                    rec.copy_texture_to_buffer(texture, region, back, sub.offset);
                }
            }
            rec.barrier(&[
                Barrier::buffer(back, Access::COPY_WRITE, Access::HOST_READ),
                Barrier::texture(texture, Access::COPY_READ, access),
            ]);
            Ok(())
        })
        .expect("submitted");
    let mut out = ImageBuf::zeroed(layout);
    device
        .read(&copied, back, 0, out.bytes_mut())
        .expect("read back");
    device.retire_buffer(back);
    out
}

/// Whether two images have the same texels (padding aside).
fn same_texels(a: &ImageBuf, b: &ImageBuf) -> bool {
    let l = a.layout();
    (0..l.mips()).all(|m| (0..l.layers()).all(|y| a.subresource(m, y) == b.subresource(m, y)))
}

pub fn a_file_into_a_texture<B: Shaders>(device: &B::Device, _: &mut B::Frames) -> bool {
    let layout = Layout::new(
        Format::Rgba8Unorm,
        Extent::new(13, 7),
        4,
        3,
        Dimension::D2Array,
    )
    .expect("a layout");
    let image = filled(layout, 1);
    let mut file_bytes = Vec::new();
    image::file::write(&mut file_bytes, &image.data(), &WriteOptions::new()).expect("written");
    let mut file = TextureFile::open(Cursor::new(file_bytes), &Limits::DEFAULT).expect("opened");
    let texture = device
        .create_texture_for(&file.layout(), usage(), Priority::Normal)
        .expect("made")
        .expect("RGBA8 is taken everywhere");
    // The small mips first, as streaming would, then the top one.
    let low = upload::upload_file::<B, _>(
        device,
        &[],
        texture,
        &mut file,
        1..4,
        Access::NONE,
        Access::SAMPLED_READ,
    )
    .expect("uploaded");
    let all = upload::upload_file::<B, _>(
        device,
        &[&low],
        texture,
        &mut file,
        0..1,
        Access::SAMPLED_READ,
        Access::SAMPLED_READ,
    )
    .expect("uploaded");
    let back = read_back::<B>(device, &all, texture, layout, Access::SAMPLED_READ);
    assert!(same_texels(&back, &image), "every mip and layer");
    // A damaged level calls the upload off.
    let mut bad = Vec::new();
    image::file::write(&mut bad, &image.data(), &WriteOptions::new()).expect("written");
    let last = bad.len() - 1;
    bad[last] ^= 1;
    let mut file = TextureFile::open(Cursor::new(bad), &Limits::DEFAULT).expect("opened");
    let failed = upload::upload_file::<B, _>(
        device,
        &[],
        texture,
        &mut file,
        0..1,
        Access::SAMPLED_READ,
        Access::SAMPLED_READ,
    );
    assert!(matches!(failed, Err(upload::UploadError::File(_))));
    all.wait(TIMEOUT).expect("waited");
    device.retire_texture(texture);
    true
}

pub fn staged_in_a_frame<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let layout = Layout::d2(Format::Rgba8Unorm, 16, 16, 2).expect("a layout");
    let image = filled(layout, 2);
    let texture = device
        .create_texture_for(&layout, usage(), Priority::Normal)
        .expect("made")
        .expect("RGBA8");
    // A 3×5 box at (5, 6) of mip 0, from rows 20 bytes apart.
    let rect = Region {
        mip: 0,
        layer: 0,
        x: 5,
        y: 6,
        z: 0,
        extent: Extent::new(3, 5),
    };
    let src: Vec<u8> = (0..100u8).map(|i| i.wrapping_mul(13)).collect();
    // RGB8 where the device takes it: staged at a multiple of 48.
    let rgb = Layout::d2(Format::Rgb8Unorm, 5, 3, 1).expect("a layout");
    let rgb_image = filled(rgb, 3);
    let rgb_texture = device
        .create_texture_for(&rgb, usage(), Priority::Normal)
        .expect("made");
    let mut staging = device.create_staging(frames, 0, 1 << 16);
    let mut odd_offset = None;
    run_frame::<B, ()>(
        frames,
        |frame, rec| {
            let need =
                upload::staging_bytes(&layout, 0..2) + 100 + upload::staging_bytes(&rgb, 0..1) + 64;
            staging.prepare(frame, need).expect("prepared");
            let staged =
                upload::stage::<B>(&mut staging, frame, &image.data(), 0..2).expect("room");
            upload::record::<B>(rec, texture, &staged, Access::NONE, Access::COPY_WRITE);
            // Something of an odd length in between.
            staging.push(frame, &[1, 2, 3], 1).expect("room");
            let (buffer, offset) =
                upload::stage_rect::<B>(&mut staging, frame, &layout, rect, &src, 20)
                    .expect("a valid box")
                    .expect("room");
            rec.copy_buffer_to_texture(buffer, offset, texture, rect);
            rec.barrier(&[Barrier::texture(
                texture,
                Access::COPY_WRITE,
                Access::SAMPLED_READ,
            )]);
            if let Some(rgb_texture) = rgb_texture {
                staging.push(frame, &[1], 1).expect("room");
                let staged =
                    upload::stage::<B>(&mut staging, frame, &rgb_image.data(), 0..1).expect("room");
                odd_offset = Some(staged.copies[0].0);
                upload::record::<B>(
                    rec,
                    rgb_texture,
                    &staged,
                    Access::NONE,
                    Access::SAMPLED_READ,
                );
            }
        },
        |_| (),
    );
    let done = device.submit(&[], |_| Ok(())).expect("submitted");
    let mut want = image.clone();
    want.write_rect(rect, &src, 20).expect("the same box");
    let back = read_back::<B>(device, &done, texture, layout, Access::SAMPLED_READ);
    assert!(same_texels(&back, &want), "the image, then the box over it");
    if let (Some(rgb_texture), Some(offset)) = (rgb_texture, odd_offset) {
        assert_eq!(offset % 48, 0, "RGB8 staged at a multiple of 48");
        let back = read_back::<B>(device, &done, rgb_texture, rgb, Access::SAMPLED_READ);
        assert!(same_texels(&back, &rgb_image), "RGB8 of an odd width");
        device.retire_texture(rgb_texture);
    }
    drop(staging);
    device.retire_texture(texture);
    true
}

pub fn many_uploads_outside_frames<B: Shaders>(device: &B::Device, _: &mut B::Frames) -> bool {
    let layout = Layout::d2(Format::Rgba8Unorm, 64, 64, 7).expect("a layout");
    let images: Vec<_> = (0..48).map(|i| filled(layout, i)).collect();
    let mut uploads = Vec::new();
    let mut textures = Vec::new();
    for image in &images {
        let texture = device
            .create_texture_for(&layout, usage(), Priority::Normal)
            .expect("made")
            .expect("RGBA8");
        let data: ImageData<'_> = image.data();
        uploads.push(
            upload::upload_image::<B>(device, &[], texture, &data, Access::SAMPLED_READ)
                .expect("uploaded"),
        );
        textures.push(texture);
    }
    for (i, (texture, up)) in textures.iter().zip(&uploads).enumerate().step_by(7) {
        let back = read_back::<B>(device, up, *texture, layout, Access::SAMPLED_READ);
        assert!(same_texels(&back, &images[i]), "texture {i}");
    }
    assert!(device.max_texture_side() >= 2048);
    for texture in textures {
        device.retire_texture(texture);
    }
    true
}

/// Draws `source` (sampled after `after`) over an `SIZE`-square target and
/// reads it back.
fn draw_sampled<B: Shaders>(
    device: &B::Device,
    frames: &mut B::Frames,
    source: B::Texture,
    after: &B::Submission,
) -> Vec<[u8; 4]> {
    let (target_texture, target) = super::color_target::<B>(device, None);
    let sampler = device
        .create_sampler(&SamplerDesc::default())
        .expect("a sampler");
    let tint = device
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        ))
        .expect("a buffer");
    let layout = [
        LayoutEntry {
            binding: 0,
            kind: BindingKind::SampledTexture,
        },
        LayoutEntry {
            binding: 1,
            kind: BindingKind::Uniform,
        },
    ];
    let set = device
        .create_bind_set(
            &layout,
            &[
                (
                    0,
                    Resource::Sampled {
                        texture: source,
                        sampler,
                    },
                ),
                (
                    1,
                    Resource::Uniform {
                        buffer: tint,
                        offset: 0,
                        size: 16,
                    },
                ),
            ],
        )
        .expect("a set");
    let colors = [ColorTarget::new(Format::Rgba8Unorm)];
    let pipeline = device
        .create_graphics_pipeline(&Graphics {
            sets: &[&layout],
            colors: &colors,
            ..Graphics::new(
                super::shader::<B>(Name::SampleVert),
                Some(super::shader::<B>(Name::SampleFrag)),
            )
        })
        .expect("a pipeline");
    let mut readback = device
        .create_readback::<[u8; 4]>(frames, super::TEXELS, BufferUsage::COPY_DST)
        .expect("a readback ring");
    let out = (readback.buffer(), readback.offset(super::SLOT));
    let white = super::bytes(&[1.0f32; 4]);
    let read = run_frame::<B, _>(
        frames,
        |frame, rec| {
            frame.after(after).expect("after the upload");
            rec.update_buffer(tint, 0, &white);
            rec.barrier(&[
                Barrier::buffer(tint, Access::COPY_WRITE, Access::UNIFORM_READ),
                Barrier::texture(target_texture, Access::NONE, Access::COLOR_WRITE),
            ]);
            {
                let mut pass = rec.begin_pass(
                    &target,
                    &PassDesc {
                        colors: &[(Load::DontCare, Store::Keep)],
                        depth: None,
                    },
                );
                pass.bind_pipeline(pipeline);
                pass.bind_sets(0, &[&set]);
                pass.draw(3, 1, 0, 0);
            }
            super::copy_out::<B>(rec, target_texture, out);
        },
        |frame| readback.read(frame).to_vec(),
    );
    device.retire_pipeline(pipeline);
    device.retire_buffer(tint);
    device.retire_sampler(sampler);
    device.retire_target(target);
    device.retire_texture(target_texture);
    read
}

/// One BC1 block of a single 5:6:5 colour.
fn solid_bc1(color: u16) -> [u8; 8] {
    let [lo, hi] = color.to_le_bytes();
    [lo, hi, lo, hi, 0, 0, 0, 0]
}

pub fn compressed_blocks<B: Shaders>(device: &B::Device, frames: &mut B::Frames) -> bool {
    let sampled = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
    if device.features().contains(Features::TEXTURE_BC) {
        for f in [
            BlockFormat::Bc1RgbaUnorm,
            BlockFormat::Bc4Unorm,
            BlockFormat::Bc7Srgb,
        ] {
            assert!(device.supports_block(f, sampled), "{f:?} under TEXTURE_BC");
        }
    }
    if !device.supports_block(BlockFormat::Bc1RgbaUnorm, sampled) {
        return false;
    }
    assert!(
        !device.supports_block(BlockFormat::Bc1RgbaUnorm, TextureUsage::COLOR_TARGET),
        "never a target"
    );
    // 8×8: red, green / blue, white blocks, decoded as RGBA8.
    let bytes: Vec<u8> = [0xF800, 0x07E0, 0x001F, 0xFFFF]
        .into_iter()
        .flat_map(solid_bc1)
        .collect();
    let layout = Layout::d2(BlockFormat::Bc1RgbaUnorm, 8, 8, 1).expect("a layout");
    let texture = device
        .create_texture_for(&layout, sampled, Priority::Normal)
        .expect("made")
        .expect("supported");
    assert_eq!(texture.format(), Format::Rgba8Unorm, "what shaders read");
    assert_eq!(texture.block_format(), Some(BlockFormat::Bc1RgbaUnorm));
    let image = ImageData::new(layout, &bytes).expect("four blocks");
    let up = upload::upload_image::<B>(device, &[], texture, &image, Access::SAMPLED_READ)
        .expect("uploaded");
    let read = draw_sampled::<B>(device, frames, texture, &up);
    let quadrant = |x: usize, y: u32| match (x < 4, y < 4) {
        (true, true) => super::RED,
        (false, true) => super::GREEN,
        (true, false) => [0, 0, 255, 255],
        (false, false) => [255; 4],
    };
    for y in 0..super::SIZE {
        for (x, &t) in super::row(&read, y).iter().enumerate() {
            assert_eq!(t, quadrant(x, y), "texel {x},{y}");
        }
    }
    // A copy that splits a block is refused.
    let up_buffer = device
        .create_buffer(&BufferDesc {
            memory: Memory::Upload,
            ..BufferDesc::new(64, BufferUsage::COPY_SRC)
        })
        .expect("a buffer");
    let split = catch_unwind(AssertUnwindSafe(|| {
        device.submit(&[&up], |rec| {
            let region = Region {
                x: 2,
                ..Region::whole(Extent::new(4, 4))
            };
            rec.copy_buffer_to_texture(up_buffer, 0, texture, region);
            Ok(())
        })
    }));
    assert!(split.is_err(), "a copy off the blocks panics");
    device.retire_buffer(up_buffer);
    // Byte for byte back, where the API copies compressed textures out.
    if B::API == Api::Vulkan {
        let both = sampled | TextureUsage::COPY_SRC;
        for format in [
            BlockFormat::Bc7Unorm,
            BlockFormat::Bc1RgbaSrgb,
            BlockFormat::Bc5Snorm,
        ] {
            if !device.supports_block(format, both) {
                continue;
            }
            let layout = Layout::new(format, Extent::new(10, 6), 3, 2, Dimension::D2Array)
                .expect("a layout");
            let image = filled(layout, 4);
            let texture = device
                .create_texture_for(&layout, both, Priority::Normal)
                .expect("made")
                .expect("supported");
            let up = upload::upload_image::<B>(
                device,
                &[],
                texture,
                &image.data(),
                Access::SAMPLED_READ,
            )
            .expect("uploaded");
            let back = read_back::<B>(device, &up, texture, layout, Access::SAMPLED_READ);
            assert!(same_texels(&back, &image), "{format:?} byte for byte");
            device.retire_texture(texture);
        }
    }
    device.retire_texture(texture);
    true
}

/// Resizes `texture` through tops `steps` and checks after each that it
/// holds exactly the file's mips from its top: grown and shrunk alike.
fn resize_through<B: Shaders>(
    device: &B::Device,
    image: &ImageBuf,
    usage: TextureUsage,
    steps: &[u32],
) {
    let layout = image.layout();
    let mut file_bytes = Vec::new();
    image::file::write(&mut file_bytes, &image.data(), &WriteOptions::new()).expect("written");
    let mut file = TextureFile::open(Cursor::new(file_bytes), &Limits::DEFAULT).expect("opened");
    let options = StreamOptions::new().usage(usage);
    let mut resident = None;
    let mut last: Option<B::Submission> = None;
    for &top in steps {
        let after: Vec<&B::Submission> = last.iter().collect();
        let swapped = image::resize::<B, _>(device, &after, &mut file, resident, top, &options)
            .expect("resized");
        if let Some(old) = swapped.old {
            assert!(!device.is_live_texture(old), "the old one is retired");
        }
        assert_eq!(swapped.new.top, top);
        let tail = layout.from_mip(top).expect("in range");
        // The tail's bytes start the image's.
        let want = ImageBuf::from_vec(tail, image.data().mips(top..layout.mips()).to_vec())
            .expect("a tail");
        let back = read_back::<B>(
            device,
            &swapped.submission,
            swapped.new.texture,
            tail,
            Access::SAMPLED_READ,
        );
        assert!(same_texels(&back, &want), "mips {top}.. after {resident:?}");
        resident = Some(swapped.new);
        last = Some(swapped.submission);
    }
    let r = resident.expect("resized once");
    let past = image::resize::<B, _>(device, &[], &mut file, Some(r), layout.mips(), &options);
    assert!(
        matches!(
            past,
            Err(UploadError::File(FileError::Layout(
                LayoutError::OutOfRange
            )))
        ),
        "a top past the mips"
    );
    assert!(device.is_live_texture(r.texture), "kept on an error");
    device.retire_texture(r.texture);
}

pub fn streamed_up_and_down<B: Shaders>(device: &B::Device, _: &mut B::Frames) -> bool {
    // Small mips only, grown in two steps, shrunk, grown again; on
    // Vulkan the shared mips are copied, elsewhere read again.
    let steps = [4, 2, 0, 3, 5, 1];
    let layout = Layout::new(
        Format::Rgba8Unorm,
        Extent::new(40, 24),
        6,
        2,
        Dimension::D2Array,
    )
    .expect("a layout");
    resize_through::<B>(device, &filled(layout, 9), TextureUsage::SAMPLED, &steps);
    let rgb = Layout::d2(Format::Rgb8Unorm, 33, 17, 6).expect("a layout");
    if device.supports(Format::Rgb8Unorm, usage()) {
        resize_through::<B>(device, &filled(rgb, 2), TextureUsage::SAMPLED, &steps);
    }
    // Blocks, where they can be read back (copied from texture to texture
    // on Vulkan).
    let bc = TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    if B::API == Api::Vulkan && device.supports_block(BlockFormat::Bc7Unorm, bc) {
        let cube = Layout::new(
            BlockFormat::Bc7Unorm,
            Extent::new(64, 64),
            7,
            6,
            Dimension::Cube,
        )
        .expect("a layout");
        resize_through::<B>(
            device,
            &filled(cube, 5),
            TextureUsage::SAMPLED,
            &[6, 2, 0, 4],
        );
    }
    true
}
