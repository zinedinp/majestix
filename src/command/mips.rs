//! Mip chains: every level of an image made from its first by blits,
//! each from the level above, with the barriers between them.

use ash::vk;

use super::Recording;
use crate::base::handle::Image;
use crate::sync::barrier::{Barriers, ImageBarrier, Scope};

const COPY_READ: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_READ,
);
const COPY_WRITE: Scope = Scope::new(
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);

/// Level `level` of `image`'s colour, every layer.
fn level(image: Image, level: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: level,
        level_count: 1,
        base_array_layer: 0,
        layer_count: image.layers(),
    }
}

/// One side of a blit: `0..` the size of level `l`.
fn corner(image: Image, l: u32) -> vk::Offset3D {
    let e = image.mip_extent(l);
    let i = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
    vk::Offset3D {
        x: i(e.width),
        y: i(e.height),
        z: i(e.depth),
    }
}

impl Recording<'_> {
    /// Makes mips `1..` of the colour image `image` from mip 0, each
    /// halved from the one above with linear filtering, every layer.
    ///
    /// Mip 0 comes in `from`, last touched by `before`; every mip leaves
    /// in `to`, for `after`. The other mips' contents are discarded.
    ///
    /// # Panics
    ///
    /// When `image` is stale, lacks `TRANSFER_SRC` or `TRANSFER_DST`, or
    /// its format can't be blitted with linear filtering (see
    /// [`blit_image`](Self::blit_image)).
    pub fn generate_mips(
        &mut self,
        image: Image,
        (from, before): (vk::ImageLayout, Scope),
        (to, after): (vk::ImageLayout, Scope),
    ) {
        let (src, dst) = (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let mips = image.mips();
        if mips < 2 {
            return;
        }
        let layers = |l: u32| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: l,
            base_array_layer: 0,
            layer_count: image.layers(),
        };
        for l in 1..mips {
            // The level above: mip 0 as it came, the others just written.
            let (above, above_scope) = if l == 1 {
                (from, before)
            } else {
                (dst, COPY_WRITE)
            };
            self.barrier(&Barriers {
                images: &[
                    ImageBarrier {
                        range: Some(level(image, l - 1)),
                        ..ImageBarrier::whole(image, above_scope, COPY_READ, above, src)
                    },
                    ImageBarrier {
                        range: Some(level(image, l)),
                        ..ImageBarrier::whole(
                            image,
                            before,
                            COPY_WRITE,
                            vk::ImageLayout::UNDEFINED,
                            dst,
                        )
                    },
                ],
                ..Barriers::default()
            });
            self.blit_image(
                image,
                src,
                image,
                dst,
                &[vk::ImageBlit {
                    src_subresource: layers(l - 1),
                    src_offsets: [vk::Offset3D::default(), corner(image, l - 1)],
                    dst_subresource: layers(l),
                    dst_offsets: [vk::Offset3D::default(), corner(image, l)],
                }],
                vk::Filter::LINEAR,
            );
            self.barrier(&Barriers {
                images: &[ImageBarrier {
                    range: Some(level(image, l - 1)),
                    ..ImageBarrier::whole(image, COPY_READ, after, src, to)
                }],
                ..Barriers::default()
            });
        }
        self.barrier(&Barriers {
            images: &[ImageBarrier {
                range: Some(level(image, mips - 1)),
                ..ImageBarrier::whole(image, COPY_WRITE, after, dst, to)
            }],
            ..Barriers::default()
        });
    }
}
