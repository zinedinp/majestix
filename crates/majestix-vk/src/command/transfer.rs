//! Copies between buffers and images, blits, fills, updates, clears:
//! outside a pass.

use ash::vk;
use numerobis::elem::{Pod, as_bytes};

use super::Recording;
use super::check::check_image_copy;
use crate::base::handle::{Buffer, Image};

impl Recording<'_> {
    /// `vkCmdCopyBuffer`.
    ///
    /// # Panics
    ///
    /// When a buffer is stale or lacks the transfer usage, or a region runs
    /// past it.
    pub fn copy_buffer(&mut self, src: Buffer, dst: Buffer, regions: &[vk::BufferCopy]) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        src.require(vk::BufferUsageFlags::TRANSFER_SRC, "copy from");
        dst.require(vk::BufferUsageFlags::TRANSFER_DST, "copy to");
        for r in regions {
            assert!(
                r.size > 0
                    && src.contains(r.src_offset, r.size)
                    && dst.contains(r.dst_offset, r.size),
                "copy region {r:?} runs past a buffer"
            );
        }
        // SAFETY: live buffers, regions inside them.
        unsafe { s.raw.cmd_copy_buffer(self.raw, src.raw, dst.raw, regions) };
    }

    /// `vkCmdCopyBufferToImage`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// When a handle is stale or lacks the transfer usage, a region runs
    /// past the buffer or image, or the format's block size is unknown.
    pub fn copy_buffer_to_image(
        &mut self,
        src: Buffer,
        dst: Image,
        layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        src.require(vk::BufferUsageFlags::TRANSFER_SRC, "copy from");
        dst.require(vk::ImageUsageFlags::TRANSFER_DST, "copy to");
        check_image_copy(src, dst, regions);
        let layout = s.layout(layout, dst.aspect());
        // SAFETY: live handles, regions inside them.
        unsafe {
            s.raw
                .cmd_copy_buffer_to_image(self.raw, src.raw, dst.raw, layout, regions);
        };
    }

    /// `vkCmdCopyImageToBuffer`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// As [`copy_buffer_to_image`](Self::copy_buffer_to_image).
    pub fn copy_image_to_buffer(
        &mut self,
        src: Image,
        layout: vk::ImageLayout,
        dst: Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        src.require(vk::ImageUsageFlags::TRANSFER_SRC, "copy from");
        dst.require(vk::BufferUsageFlags::TRANSFER_DST, "copy to");
        check_image_copy(dst, src, regions);
        let layout = s.layout(layout, src.aspect());
        // SAFETY: live handles, regions inside them.
        unsafe {
            s.raw
                .cmd_copy_image_to_buffer(self.raw, src.raw, layout, dst.raw, regions);
        };
    }

    /// `vkCmdCopyImage`, each image in its layout. The formats must have
    /// blocks of one size (a copy is texel for texel).
    ///
    /// # Panics
    ///
    /// When an image is stale or lacks the transfer usage, a region names
    /// mips or layers an image lacks or runs past one, or the block sizes
    /// differ or are unknown.
    pub fn copy_image(
        &mut self,
        src: Image,
        src_layout: vk::ImageLayout,
        dst: Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        src.require(vk::ImageUsageFlags::TRANSFER_SRC, "copy from");
        dst.require(vk::ImageUsageFlags::TRANSFER_DST, "copy to");
        for r in regions {
            let (from, to) = (r.src_subresource, r.dst_subresource);
            assert!(
                src.contains_layers(from) && dst.contains_layers(to),
                "image copy {r:?} names mips or layers an image lacks"
            );
            assert!(
                src.contains_region(from.mip_level, r.src_offset, r.extent)
                    && dst.contains_region(to.mip_level, r.dst_offset, r.extent),
                "image copy {r:?} runs past an image"
            );
            assert!(
                src.on_blocks(from.mip_level, r.src_offset, r.extent)
                    && dst.on_blocks(to.mip_level, r.dst_offset, r.extent),
                "image copy {r:?} not on whole blocks"
            );
            let block = crate::base::format::block(src.format, from.aspect_mask);
            assert!(
                block.is_some() && block == crate::base::format::block(dst.format, to.aspect_mask),
                "image copy between {:?} and {:?}: block sizes differ or are unknown",
                src.format,
                dst.format
            );
        }
        let (src_layout, dst_layout) = (
            s.layout(src_layout, src.aspect()),
            s.layout(dst_layout, dst.aspect()),
        );
        // SAFETY: live images, regions inside both, texel for texel.
        unsafe {
            s.raw
                .cmd_copy_image(self.raw, src.raw, src_layout, dst.raw, dst_layout, regions);
        };
    }

    /// `vkCmdBlitImage`: each region's corners scaled from `src` to `dst`
    /// with `filter`, each image in its layout.
    ///
    /// # Panics
    ///
    /// When an image is stale, lacks the transfer usage, is multisampled
    /// or its format can't be blitted (or filtered linearly, with
    /// `LINEAR`), or a region names mips or layers it lacks or a corner
    /// outside it.
    pub fn blit_image(
        &mut self,
        src: Image,
        src_layout: vk::ImageLayout,
        dst: Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageBlit],
        filter: vk::Filter,
    ) {
        self.outside();
        let s = self.shared;
        s.check(&src);
        s.check(&dst);
        src.require(vk::ImageUsageFlags::TRANSFER_SRC, "blit from");
        dst.require(vk::ImageUsageFlags::TRANSFER_DST, "blit to");
        assert!(
            src.samples == vk::SampleCountFlags::TYPE_1
                && dst.samples == vk::SampleCountFlags::TYPE_1,
            "blit of a multisampled image"
        );
        let features = |format| {
            // SAFETY: the device's own physical device and instance.
            unsafe {
                s.instance
                    .get_physical_device_format_properties(s.physical, format)
            }
            .optimal_tiling_features
        };
        let mut needs = vk::FormatFeatureFlags::BLIT_SRC;
        if filter == vk::Filter::LINEAR {
            needs |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        }
        assert!(
            features(src.format).contains(needs)
                && features(dst.format).contains(vk::FormatFeatureFlags::BLIT_DST),
            "{:?} can't be blitted to {:?} with {filter:?}",
            src.format,
            dst.format
        );
        for r in regions {
            let (from, to) = (r.src_subresource, r.dst_subresource);
            assert!(
                src.contains_layers(from) && dst.contains_layers(to),
                "blit {r:?} names mips or layers an image lacks"
            );
            assert!(
                r.src_offsets
                    .iter()
                    .all(|&o| src.contains_corner(from.mip_level, o))
                    && r.dst_offsets
                        .iter()
                        .all(|&o| dst.contains_corner(to.mip_level, o)),
                "blit {r:?} has a corner outside an image"
            );
        }
        let (src_layout, dst_layout) = (
            s.layout(src_layout, src.aspect()),
            s.layout(dst_layout, dst.aspect()),
        );
        // SAFETY: live, blittable images, corners inside both.
        unsafe {
            s.raw.cmd_blit_image(
                self.raw, src.raw, src_layout, dst.raw, dst_layout, regions, filter,
            );
        };
    }

    /// `vkCmdFillBuffer`: `size` bytes (or `WHOLE_SIZE`) of `data` from
    /// `offset`.
    ///
    /// # Panics
    ///
    /// When `dst` is stale or lacks `TRANSFER_DST`, the range runs past it,
    /// or isn't 4-byte aligned.
    pub fn fill_buffer(&mut self, dst: Buffer, offset: u64, size: u64, data: u32) {
        self.outside();
        let s = self.shared;
        s.check(&dst);
        dst.require(vk::BufferUsageFlags::TRANSFER_DST, "fill");
        assert!(
            dst.contains(offset, size)
                && offset.is_multiple_of(4)
                && (size == vk::WHOLE_SIZE || size.is_multiple_of(4)),
            "fill {offset}+{size} past the buffer or unaligned"
        );
        // SAFETY: a live buffer, a range inside it.
        unsafe { s.raw.cmd_fill_buffer(self.raw, dst.raw, offset, size, data) };
    }

    /// `vkCmdUpdateBuffer`: up to 65536 bytes recorded into the command
    /// buffer itself.
    ///
    /// # Panics
    ///
    /// When `dst` is stale or lacks `TRANSFER_DST`, the range runs past it,
    /// is longer than 65536 bytes, or isn't 4-byte aligned.
    pub fn update_buffer<T: Pod>(&mut self, dst: Buffer, offset: u64, data: &[T]) {
        self.outside();
        let s = self.shared;
        s.check(&dst);
        let bytes = as_bytes(data);
        let len = bytes.len() as u64;
        dst.require(vk::BufferUsageFlags::TRANSFER_DST, "update");
        assert!(
            len > 0
                && len <= 65536
                && len.is_multiple_of(4)
                && offset.is_multiple_of(4)
                && dst.contains(offset, len),
            "update {offset}+{len} past the buffer, too long or unaligned"
        );
        // SAFETY: a live buffer, a range inside it.
        unsafe { s.raw.cmd_update_buffer(self.raw, dst.raw, offset, bytes) };
    }

    /// `vkCmdClearColorImage`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// When `image` is stale or lacks `TRANSFER_DST`, or a range runs past
    /// it.
    pub fn clear_color_image(
        &mut self,
        image: Image,
        layout: vk::ImageLayout,
        color: vk::ClearColorValue,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&image);
        image.require(vk::ImageUsageFlags::TRANSFER_DST, "clear");
        for &r in ranges {
            assert!(
                image.resolve(r).is_some(),
                "clear range {r:?} runs past the image"
            );
        }
        let layout = s.layout(layout, image.aspect());
        // SAFETY: a live image, ranges inside it.
        unsafe {
            s.raw
                .cmd_clear_color_image(self.raw, image.raw, layout, &color, ranges);
        };
    }

    /// `vkCmdClearDepthStencilImage`, the image in `layout`.
    ///
    /// # Panics
    ///
    /// When `image` is stale or lacks `TRANSFER_DST`, or a range runs past
    /// it.
    pub fn clear_depth_stencil_image(
        &mut self,
        image: Image,
        layout: vk::ImageLayout,
        value: vk::ClearDepthStencilValue,
        ranges: &[vk::ImageSubresourceRange],
    ) {
        self.outside();
        let s = self.shared;
        s.check(&image);
        image.require(vk::ImageUsageFlags::TRANSFER_DST, "clear");
        for &r in ranges {
            assert!(
                image.resolve(r).is_some(),
                "clear range {r:?} runs past the image"
            );
        }
        let layout = s.layout(layout, image.aspect());
        // SAFETY: a live image, ranges inside it.
        unsafe {
            s.raw
                .cmd_clear_depth_stencil_image(self.raw, image.raw, layout, &value, ranges);
        };
    }
}
