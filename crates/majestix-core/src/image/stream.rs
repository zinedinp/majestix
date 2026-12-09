//! Textures that hold a run of their file's mips (`top..`, down to the
//! smallest) and grow or shrink to another run: what a
//! [`Residency`](super::residency::Residency) plan asks for.
//!
//! [`resize`] makes a texture of the new run, fills it and retires the old
//! one. The mips both runs share are copied from the old texture on the
//! GPU where copies take every format (Vulkan); elsewhere (GL copies go
//! through framebuffers, which take no compressed and not every other
//! format) they are read from the file again with the new ones. The new
//! mips are read from the file in one run straight into staging.

use std::io::{Read, Seek};

use super::data::Sink;
use super::file::{FileError, TextureFile};
use super::layout::{Layout, LayoutError};
use super::upload::UploadError;
use crate::Small;
use crate::backend::{Api, Backend, Barrier, Device, Recording};
use crate::desc::{Access, Priority, Region, TextureUsage};

/// A texture holding mips `top..` of its file: its mip 0 is the file's
/// mip `top`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resident<T> {
    pub texture: T,
    pub top: u32,
}

/// How [`resize`] makes the new texture, and what it is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamOptions {
    /// Its uses; [`TextureUsage::COPY_SRC`] and
    /// [`TextureUsage::COPY_DST`] are added, for the next resize.
    pub usage: TextureUsage,
    pub priority: Priority,
    /// What the old texture is in, and the new one is left in.
    pub access: Access,
}

impl StreamOptions {
    /// Sampled textures, of [`Priority::Normal`], left in
    /// [`Access::SAMPLED_READ`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            usage: TextureUsage::SAMPLED,
            priority: Priority::Normal,
            access: Access::SAMPLED_READ,
        }
    }

    #[must_use]
    pub const fn usage(mut self, usage: TextureUsage) -> Self {
        self.usage = usage;
        self
    }

    #[must_use]
    pub const fn priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    #[must_use]
    pub const fn access(mut self, access: Access) -> Self {
        self.access = access;
        self
    }
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// What [`resize`] did: `new` replaces `old` wherever it is bound, from
/// work after `submission`.
#[derive(Debug)]
pub struct Swapped<B: Backend> {
    /// Retired already: its handle names what to rebind, nothing more.
    pub old: Option<B::Texture>,
    pub new: Resident<B::Texture>,
    pub submission: B::Submission,
}

/// Whether `B` copies whole mips of every format from texture to texture.
fn copies_all<B: Backend>() -> bool {
    B::API == Api::Vulkan
}

/// Makes a texture of mips `top..` of `file` and fills it, after `after`:
/// the mips `old` has too from `old` (then retired), the others from the
/// file. With `old` `None`, a texture of its own. Growing (`top` below
/// `old.top`) and shrinking alike.
///
/// # Errors
///
/// [`UploadError::Unsupported`] where the device makes no texture of the
/// file's layout and `options`, the file's error (a `top` or `old.top`
/// past its mips is [`LayoutError::OutOfRange`]), or the backend's. On
/// any, `old` is left as it was and nothing new stays.
pub fn resize<B: Backend, R: Read + Seek>(
    device: &B::Device,
    after: &[&B::Submission],
    file: &mut TextureFile<R>,
    old: Option<Resident<B::Texture>>,
    top: u32,
    options: &StreamOptions,
) -> Result<Swapped<B>, UploadError<B::Error>> {
    let layout = file.layout();
    let mips = layout.mips();
    let out_of_range = || UploadError::File(FileError::Layout(LayoutError::OutOfRange));
    if old.is_some_and(|o| o.top >= mips) {
        return Err(out_of_range());
    }
    let tail = layout.from_mip(top).map_err(|_| out_of_range())?;
    let usage = options.usage | TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    let texture = device
        .create_texture_for(&tail, usage, options.priority)?
        .ok_or(UploadError::Unsupported)?;
    let new = Resident { texture, top };
    // The file's mips `shared..` come from `old`, `top..read` from the
    // file.
    let source = old.filter(|_| copies_all::<B>());
    let shared = source.map_or(mips, |o| o.top.max(top));
    let read = shared.min(mips);
    let copy = |rec: &mut B::Recording<'_>| {
        if let Some(o) = source {
            copy_shared::<B>(rec, &layout, o, new, shared);
        }
    };
    let access = options.access;
    let submitted = if top < read {
        let len = run(&tail, read - top);
        device.upload_with(
            after,
            len,
            layout.align(),
            |sink: &mut Sink<'_>| {
                file.read_mips(top..read, sink, 0)
                    .map_err(UploadError::File)
            },
            |rec, buffer, offset| {
                begin::<B>(rec, new.texture, source, access);
                let copies: Small<(u64, Region), 16> =
                    Small::collect(tail.copies(offset, 0..read - top));
                rec.copy_buffer_to_texture_regions(buffer, new.texture, &copies);
                copy(rec);
                end::<B>(rec, new.texture, access);
                Ok(())
            },
        )
    } else {
        device
            .submit(after, |rec| {
                begin::<B>(rec, new.texture, source, access);
                copy(rec);
                end::<B>(rec, new.texture, access);
                Ok(())
            })
            .map_err(UploadError::Backend)
    };
    match submitted {
        Ok(submission) => {
            if let Some(o) = old {
                device.retire_texture(o.texture);
            }
            Ok(Swapped {
                old: old.map(|o| o.texture),
                new,
                submission,
            })
        }
        Err(e) => {
            device.retire_texture(new.texture);
            Err(e)
        }
    }
}

/// The bytes of mips `0..count` of `tail`: they start it.
fn run(tail: &Layout, count: u32) -> u64 {
    let r = tail.mips_bytes(0..count);
    r.end - r.start
}

fn begin<B: Backend>(
    rec: &mut B::Recording<'_>,
    new: B::Texture,
    source: Option<Resident<B::Texture>>,
    access: Access,
) {
    let fresh = Barrier::texture(new, Access::NONE, Access::COPY_WRITE);
    match source {
        Some(o) => rec.barrier(&[
            fresh,
            Barrier::texture(o.texture, access, Access::COPY_READ),
        ]),
        None => rec.barrier(&[fresh]),
    }
}

fn end<B: Backend>(rec: &mut B::Recording<'_>, new: B::Texture, access: Access) {
    rec.barrier(&[Barrier::texture(new, Access::COPY_WRITE, access)]);
}

/// The file's mips `shared..` of `old` into `new`, every layer.
fn copy_shared<B: Backend>(
    rec: &mut B::Recording<'_>,
    layout: &Layout,
    old: Resident<B::Texture>,
    new: Resident<B::Texture>,
    shared: u32,
) {
    for mip in shared..layout.mips() {
        for layer in 0..layout.layers() {
            let region = |top: u32| Region {
                mip: mip - top,
                layer,
                x: 0,
                y: 0,
                z: 0,
                extent: layout.extent().mip(mip),
            };
            rec.copy_texture(old.texture, region(old.top), new.texture, region(new.top));
        }
    }
}
