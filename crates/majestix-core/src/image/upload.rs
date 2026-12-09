//! Images into textures, for any backend: staged in canonical order
//! (straight from a file where they come from one), copied by the regions
//! [`Layout::copies`] gives.
//!
//! In a frame: [`staging_bytes`] for [`Staging::prepare`] before the
//! frame's recording, [`stage`] (or [`stage_file`], [`stage_rect`]), then
//! [`record`]. Outside the frames: [`upload_image`] and [`upload_file`],
//! through [`Device::upload_with`].

use std::io::{Read, Seek};
use std::ops::Range;

use super::data::{ImageData, Sink};
use super::file::{FileError, TextureFile};
use super::layout::{Layout, LayoutError};
use crate::Small;
use crate::backend::{Backend, Barrier, Device, Recording, Staging};
use crate::desc::{Access, Region};

/// The staging bytes mips `mips` of `layout` take: their run, and room to
/// align it.
///
/// # Panics
///
/// As [`Layout::mips_bytes`].
#[must_use]
pub fn staging_bytes(layout: &Layout, mips: Range<u32>) -> usize {
    let run = layout.mips_bytes(mips);
    usize::try_from(run.end - run.start + layout.align() - 1).unwrap_or(usize::MAX)
}

/// Mips staged for their copies: the buffer, and each subresource's
/// offset in it and region.
pub struct Staged<B: Backend> {
    pub buffer: B::Buffer,
    pub copies: Small<(u64, Region), 16>,
}

impl<B: Backend> std::fmt::Debug for Staged<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Staged")
            .field("buffer", &self.buffer)
            .field("copies", &&*self.copies)
            .finish()
    }
}

fn staged<B: Backend>(layout: &Layout, mips: Range<u32>, at: (B::Buffer, u64)) -> Staged<B> {
    Staged {
        buffer: at.0,
        copies: Small::collect(layout.copies(at.1, mips)),
    }
}

fn run_len(layout: &Layout, mips: &Range<u32>) -> usize {
    let run = layout.mips_bytes(mips.clone());
    usize::try_from(run.end - run.start).unwrap_or(usize::MAX)
}

/// Pushes mips `mips` of `image` into `frame`'s staging; `None` without
/// room.
///
/// # Panics
///
/// As [`Layout::mips_bytes`].
pub fn stage<B: Backend>(
    staging: &mut B::Staging,
    frame: &B::Frame<'_>,
    image: &ImageData<'_>,
    mips: Range<u32>,
) -> Option<Staged<B>> {
    let layout = image.layout();
    let bytes = image.mips(mips.clone());
    let align = usize::try_from(layout.align()).unwrap_or(usize::MAX);
    let Ok(at) = staging.push_with(frame, bytes.len(), align, |sink| {
        sink.put(0, bytes);
        Ok::<(), std::convert::Infallible>(())
    });
    at.map(|at| staged(&layout, mips, at))
}

/// Reads mips `mips` of `file` straight into `frame`'s staging; `Ok(None)`
/// without room.
///
/// # Errors
///
/// As [`TextureFile::read_mips`]: then the staged bytes are not the image,
/// and nothing may be copied from them.
pub fn stage_file<B: Backend, R: Read + Seek>(
    staging: &mut B::Staging,
    frame: &B::Frame<'_>,
    file: &mut TextureFile<R>,
    mips: Range<u32>,
) -> Result<Option<Staged<B>>, FileError> {
    let layout = file.layout();
    if mips.start >= mips.end || mips.end > layout.mips() {
        return Err(FileError::Layout(LayoutError::OutOfRange));
    }
    let len = run_len(&layout, &mips);
    let align = usize::try_from(layout.align()).unwrap_or(usize::MAX);
    let at = staging.push_with(frame, len, align, |sink| {
        file.read_mips(mips.clone(), sink, 0)
    })?;
    Ok(at.map(|at| staged(&layout, mips, at)))
}

/// Stages the box `region` of an image of `layout` from `src`, rows of
/// whole blocks `pitch` bytes apart (slices `pitch × rows` apart): an
/// atlas entry, a sprite, a GUI's changed rectangle. Its copy is
/// `copy_buffer_to_texture(buffer, offset, texture, region)`. `Ok(None)`
/// without room.
///
/// # Errors
///
/// As [`ImageData::read_rect`].
pub fn stage_rect<B: Backend>(
    staging: &mut B::Staging,
    frame: &B::Frame<'_>,
    layout: &Layout,
    region: Region,
    src: &[u8],
    pitch: usize,
) -> Result<Option<(B::Buffer, u64)>, LayoutError> {
    let bytes = layout.check_update(region)?;
    let block = layout.block();
    let (bx, by) = block.count(region.extent.width, region.extent.height);
    let row = bx as usize * block.bytes as usize;
    let rows = by as usize * region.extent.depth as usize;
    if pitch < row {
        return Err(LayoutError::Pitch {
            row: row as u64,
            pitch: pitch as u64,
        });
    }
    let needed = (rows - 1)
        .checked_mul(pitch)
        .and_then(|n| n.checked_add(row))
        .ok_or(LayoutError::TooLarge)?;
    if src.len() < needed {
        return Err(LayoutError::Length {
            expected: needed as u64,
            got: src.len() as u64,
        });
    }
    let len = usize::try_from(bytes).map_err(|_| LayoutError::TooLarge)?;
    let align = usize::try_from(layout.align()).unwrap_or(usize::MAX);
    staging.push_with(frame, len, align, |sink| {
        sink.put_rows(0, row, src, pitch, row, rows);
        Ok(())
    })
}

/// Records `staged`'s copies into `texture`: from `before` to
/// [`Access::COPY_WRITE`], the copies, then on to `after`. `before` is
/// [`Access::NONE`] for a texture whose old contents go (a new one, or
/// every mip and layer replaced).
pub fn record<B: Backend>(
    rec: &mut B::Recording<'_>,
    texture: B::Texture,
    staged: &Staged<B>,
    before: Access,
    after: Access,
) {
    rec.barrier(&[Barrier::texture(texture, before, Access::COPY_WRITE)]);
    rec.copy_buffer_to_texture_regions(staged.buffer, texture, &staged.copies);
    rec.barrier(&[Barrier::texture(texture, Access::COPY_WRITE, after)]);
}

/// Why [`upload_file`] or [`resize`](super::stream::resize) failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum UploadError<E> {
    Backend(E),
    File(FileError),
    /// The device makes no texture of the layout and usage asked for
    /// ([`Device::create_texture_for`] gave `None`).
    Unsupported,
}

impl<E> From<E> for UploadError<E> {
    fn from(e: E) -> Self {
        Self::Backend(e)
    }
}

impl<E: std::fmt::Display> std::fmt::Display for UploadError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Backend(e) => e.fmt(f),
            Self::File(e) => e.fmt(f),
            Self::Unsupported => f.write_str("no texture of that layout and usage on this device"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for UploadError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend(e) => Some(e),
            Self::File(e) => Some(e),
            Self::Unsupported => None,
        }
    }
}

/// Uploads all of `image` into `texture` outside the frames, after
/// `after`; the texture is left in `access`.
///
/// # Errors
///
/// As [`Device::upload_with`].
pub fn upload_image<B: Backend>(
    device: &B::Device,
    after: &[&B::Submission],
    texture: B::Texture,
    image: &ImageData<'_>,
    access: Access,
) -> crate::backend::Result<B::Submission, B> {
    let layout = image.layout();
    let mips = 0..layout.mips();
    device.upload_with(
        after,
        layout.size(),
        layout.align(),
        |sink: &mut Sink<'_>| {
            sink.put(0, image.bytes());
            Ok(())
        },
        |rec, buffer, offset| {
            record(
                rec,
                texture,
                &staged::<B>(&layout, mips, (buffer, offset)),
                Access::NONE,
                access,
            );
            Ok(())
        },
    )
}

/// Reads mips `mips` of `file` straight into staging and uploads them into
/// `texture` outside the frames, after `after`: from `before` (the
/// texture's other mips keep their contents unless it is
/// [`Access::NONE`]) to `access`.
///
/// # Errors
///
/// The file's error (then nothing is submitted), or the backend's.
pub fn upload_file<B: Backend, R: Read + Seek>(
    device: &B::Device,
    after: &[&B::Submission],
    texture: B::Texture,
    file: &mut TextureFile<R>,
    mips: Range<u32>,
    before: Access,
    access: Access,
) -> Result<B::Submission, UploadError<B::Error>> {
    let layout = file.layout();
    if mips.start >= mips.end || mips.end > layout.mips() {
        return Err(UploadError::File(FileError::Layout(
            LayoutError::OutOfRange,
        )));
    }
    let len = run_len(&layout, &mips) as u64;
    let copies = mips.clone();
    device.upload_with(
        after,
        len,
        layout.align(),
        |sink: &mut Sink<'_>| file.read_mips(mips, sink, 0).map_err(UploadError::File),
        |rec, buffer, offset| {
            record(
                rec,
                texture,
                &staged::<B>(&layout, copies, (buffer, offset)),
                before,
                access,
            );
            Ok(())
        },
    )
}
