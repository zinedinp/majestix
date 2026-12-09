//! [`Uploads`]: many buffer and image uploads in one submission, their
//! bytes copied once into one staging range, without the CPU waiting:
//! what a level or a burst of new textures loads.

use ash::vk;

use super::{Device, Queue, Submission};
use crate::base::format;
use crate::base::handle::{Buffer, Image};
use crate::error::{Error, Result};
use crate::sync::barrier::{Barriers, ImageBarrier, MemoryBarrier, Scope};

const TRANSFER_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);

/// Every access of everything recorded or submitted before or after.
const ANYTHING: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_COMMANDS,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
);

/// One upload and where its bytes go in the staging range.
struct Item<'a> {
    data: &'a [u8],
    at: u64,
    to: Target<'a>,
}

enum Target<'a> {
    Buffer {
        dst: Buffer,
        offset: u64,
    },
    Image {
        image: Image,
        regions: &'a [vk::BufferImageCopy],
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    },
}

/// Uploads gathered for one submission: [`Device::uploads`], then
/// [`buffer`](Self::buffer), [`image`](Self::image) and
/// [`update_image`](Self::update_image), then [`submit`](Self::submit).
/// The bytes are borrowed until then and copied once, into the device's
/// staging ring (one buffer of its own past 16 MiB); the copies run in one
/// command buffer, the images' layout changes batched, and everything
/// submitted after on the queue sees them.
pub struct Uploads<'a> {
    device: &'a Device,
    items: Vec<Item<'a>>,
    /// Staging bytes so far, each item at its alignment.
    len: u64,
    /// The alignment the whole range needs: every image item's.
    align: u64,
}

/// Where an image's bytes may start in a buffer: a multiple of its texel
/// block, and of 4 (depth and stencil copies).
pub(crate) fn image_align(image: Image, regions: &[vk::BufferImageCopy]) -> u64 {
    regions
        .iter()
        .filter_map(|r| format::block(image.format, r.image_subresource.aspect_mask))
        .map(|b| u64::from(b.bytes))
        .fold(4, lcm)
}

fn lcm(a: u64, b: u64) -> u64 {
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    a / gcd(a, b) * b
}

impl Device {
    /// An empty batch of uploads for one submission.
    #[must_use]
    pub fn uploads(&self) -> Uploads<'_> {
        Uploads {
            device: self,
            items: Vec::new(),
            len: 0,
            align: 4,
        }
    }
}

impl<'a> Uploads<'a> {
    /// Nothing gathered yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The staging bytes the batch takes so far.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    fn take(&mut self, bytes: usize, align: u64) -> u64 {
        let at = self.len.next_multiple_of(align);
        self.len = at + bytes as u64;
        self.align = lcm(self.align, align);
        at
    }

    /// `data` into `dst` from byte `offset`.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a retired buffer; [`Error::Invalid`] when it
    /// lacks `TRANSFER_DST` or the range runs past it.
    pub fn buffer(&mut self, dst: Buffer, offset: u64, data: &'a [u8]) -> Result<&mut Self> {
        self.device.shared.try_check(&dst)?;
        if !dst.usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
            return Err(Error::Invalid("upload into a buffer without TRANSFER_DST"));
        }
        if !dst.contains(offset, data.len() as u64) {
            return Err(Error::Invalid("upload past the end of the buffer"));
        }
        if !data.is_empty() {
            let at = self.take(data.len(), 4);
            self.items.push(Item {
                data,
                at,
                to: Target::Buffer { dst, offset },
            });
        }
        Ok(self)
    }

    /// `data` into a new image, its old contents dropped: from `UNDEFINED`
    /// to `layout`. Each region's `buffer_offset` is into `data`.
    ///
    /// # Errors
    ///
    /// As [`update_image`](Self::update_image).
    pub fn image(
        &mut self,
        image: Image,
        data: &'a [u8],
        regions: &'a [vk::BufferImageCopy],
        layout: vk::ImageLayout,
    ) -> Result<&mut Self> {
        self.update_image(image, data, regions, vk::ImageLayout::UNDEFINED, layout)
    }

    /// `data` into `regions` of `image`, keeping the rest: from `from`, the
    /// layout it is in, to `to`.
    ///
    /// # Errors
    ///
    /// [`Error::Stale`] for a retired image; [`Error::Invalid`] when it
    /// lacks `TRANSFER_DST`, a region runs past the image or past `data`,
    /// or the format has no block size the copy knows.
    pub fn update_image(
        &mut self,
        image: Image,
        data: &'a [u8],
        regions: &'a [vk::BufferImageCopy],
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) -> Result<&mut Self> {
        self.device.shared.try_check(&image)?;
        check_image_upload(image, data, regions)?;
        let at = self.take(data.len(), image_align(image, regions));
        self.items.push(Item {
            data,
            at,
            to: Target::Image {
                image,
                regions,
                from,
                to,
            },
        });
        Ok(self)
    }

    /// Copies the bytes into staging memory and submits the uploads on
    /// `queue`, without waiting: wait for the [`Submission`], or submit
    /// what uses them after it on the same queue.
    ///
    /// # Errors
    ///
    /// Out of memory for the staging range; the device is lost.
    pub fn submit(self, queue: &Queue) -> Result<Submission> {
        let device = self.device;
        let s = &*device.shared;
        if self.items.is_empty() {
            return device.submit(queue, |_| Ok(()));
        }
        let mut own = None;
        let submitted = device.submit(queue, |rec| {
            // Staged once the submission pins its epoch, so the range isn't
            // taken again before the GPU is done with it.
            let staged = s.stage_with(self.len, self.align, |w| {
                for item in &self.items {
                    w.put(usize::try_from(item.at).unwrap_or(usize::MAX), item.data);
                }
            })?;
            if staged.own {
                own = Some(staged.buffer);
            }
            self.record(rec, staged.buffer, staged.offset);
            Ok(())
        });
        if let Some(buffer) = own {
            // Destroyed once the submission is done.
            s.retire_id(buffer.id);
        }
        submitted
    }
}

impl Uploads<'_> {
    /// The layout changes and copies, from `staging` at `base`.
    fn record(&self, rec: &mut crate::Recording<'_>, staging: Buffer, base: u64) {
        let mut before = Vec::new();
        let mut after = Vec::new();
        for item in &self.items {
            if let Target::Image {
                image, from, to, ..
            } = item.to
            {
                // Contents in no layout need nothing to wait for.
                let src = if from == vk::ImageLayout::UNDEFINED {
                    Scope::NONE
                } else {
                    ANYTHING
                };
                let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                before.push(ImageBarrier::whole(image, src, TRANSFER_WRITE, from, dst));
                after.push(ImageBarrier::whole(
                    image,
                    TRANSFER_WRITE,
                    ANYTHING,
                    dst,
                    to,
                ));
            }
        }
        // What read the buffers before is done before they are written.
        rec.barrier(&Barriers {
            memory: &[MemoryBarrier {
                src: ANYTHING,
                dst: TRANSFER_WRITE,
            }],
            images: &before,
            ..Barriers::default()
        });
        let mut moved = Vec::new();
        for item in &self.items {
            let at = base + item.at;
            match item.to {
                Target::Buffer { dst, offset } => rec.copy_buffer(
                    staging,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: at,
                        dst_offset: offset,
                        size: item.data.len() as u64,
                    }],
                ),
                Target::Image { image, regions, .. } => {
                    moved.clear();
                    moved.extend(regions.iter().map(|r| vk::BufferImageCopy {
                        buffer_offset: at + r.buffer_offset,
                        ..*r
                    }));
                    rec.copy_buffer_to_image(
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &moved,
                    );
                }
            }
        }
        rec.barrier(&Barriers {
            memory: &[MemoryBarrier {
                src: TRANSFER_WRITE,
                dst: ANYTHING,
            }],
            images: &after,
            ..Barriers::default()
        });
    }
}

/// Every region of an upload of `data` into `image` lies in both.
pub(crate) fn check_image_upload(
    image: Image,
    data: &[u8],
    regions: &[vk::BufferImageCopy],
) -> Result<()> {
    if !image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return Err(Error::Invalid("upload into an image without TRANSFER_DST"));
    }
    for r in regions {
        let layers = r.image_subresource;
        if !image.contains_layers(layers)
            || !image.contains_region(layers.mip_level, r.image_offset, r.image_extent)
        {
            return Err(Error::Invalid("an upload region runs past the image"));
        }
        if !image.on_blocks(layers.mip_level, r.image_offset, r.image_extent) {
            return Err(Error::Invalid("an upload region not on whole blocks"));
        }
        let end = format::copy_end(image.format, r).ok_or(Error::Invalid(
            "an upload region of a format without a known block, or empty",
        ))?;
        if end > data.len() as u64 {
            return Err(Error::Invalid("an upload region runs past its bytes"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::lcm;

    #[test]
    fn alignments_combine() {
        assert_eq!(lcm(4, 16), 16);
        assert_eq!(lcm(4, 3), 12, "R8G8B8: a multiple of 3 and of 4");
        assert_eq!(lcm(4, 8), 8);
        assert_eq!(lcm(12, 16), 48);
    }
}
