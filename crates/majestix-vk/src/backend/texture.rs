//! Textures: an image with the view that samples it, and views of single
//! mips and layers made once, as passes and storage binds need them.

use ash::vk;
use majestix_core::Id;
use majestix_core::desc::{
    BlockFormat, Dimension, Extent, Format, PixelFormat, Priority, TextureDesc, TextureUsage,
};
use majestix_core::image::Layout;

use super::convert;
use crate::base::handle::{Handle, Image, ImageView};
use crate::device::{Device, lock};
use crate::error::Result;
use crate::{ImageDesc, ViewDesc};

/// An image and its view of every mip and layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture {
    pub(crate) image: Image,
    /// `None` for a texture only copied to and from, which takes no view.
    pub(crate) view: Option<ImageView>,
    /// What shaders read: a block format's [`BlockFormat::decoded`].
    pub(crate) format: Format,
    /// The block-compressed format it holds, if it holds one.
    pub(crate) block: Option<BlockFormat>,
    pub(crate) dimension: Dimension,
    pub(crate) usage: TextureUsage,
    /// Made by the device; a swapchain's images are its presenter's.
    pub(crate) owned: bool,
}

impl Texture {
    /// Its image's slot in the device's table.
    #[must_use]
    pub fn id(&self) -> Id {
        self.image.id()
    }

    #[must_use]
    pub fn image(&self) -> Image {
        self.image
    }

    /// The view of every mip and layer; `None` for a texture made only for
    /// copies.
    #[must_use]
    pub fn view(&self) -> Option<ImageView> {
        self.view
    }

    /// The view, which the texture's use needs.
    pub(crate) fn whole_view(&self) -> ImageView {
        self.view
            .expect("a view of a texture made only for copies (give it SAMPLED or a target use)")
    }

    /// What shaders read (for a block-compressed texture, its
    /// [`BlockFormat::decoded`]).
    #[must_use]
    pub fn format(&self) -> Format {
        self.format
    }

    /// Its block-compressed format; `None` for texels.
    #[must_use]
    pub fn block_format(&self) -> Option<BlockFormat> {
        self.block
    }

    #[must_use]
    pub fn extent(&self) -> Extent {
        let e = self.image.extent();
        Extent {
            width: e.width,
            height: e.height,
            depth: e.depth,
        }
    }

    #[must_use]
    pub fn dimension(&self) -> Dimension {
        self.dimension
    }

    #[must_use]
    pub fn usage(&self) -> TextureUsage {
        self.usage
    }

    /// A 2D `image` made by hand and its whole view as a texture; they stay
    /// the host's to retire. `None` for a format majestix-core doesn't name.
    #[must_use]
    pub fn borrowed(image: Image, view: ImageView) -> Option<Self> {
        Some(Self {
            image,
            view: Some(view),
            format: crate::format::to_desc(image.format())?,
            block: None,
            dimension: Dimension::D2,
            usage: convert::texture_usage_of(image.usage()),
            owned: false,
        })
    }

    /// A presenter's image as a texture.
    ///
    /// # Panics
    ///
    /// For a format `majestix-core` doesn't name.
    pub(crate) fn of_swapchain(image: Image, view: ImageView) -> Self {
        Self::borrowed(image, view)
            .unwrap_or_else(|| panic!("swapchain format {:?}", image.format()))
    }
}

const fn view_type(dimension: Dimension) -> vk::ImageViewType {
    match dimension {
        Dimension::D2 => vk::ImageViewType::TYPE_2D,
        Dimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
        Dimension::D3 => vk::ImageViewType::TYPE_3D,
        Dimension::Cube => vk::ImageViewType::CUBE,
    }
}

impl Device {
    /// A texture in device memory, `UNDEFINED` until a barrier moves it.
    ///
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// For a cube without six layers or a 3D texture one texel deep.
    pub fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        self.make_texture(
            desc,
            crate::format::from_desc(desc.format),
            None,
            vk::ImageUsageFlags::empty(),
        )
    }

    /// A texture for images of `layout`, of a texel or a block-compressed
    /// format; `Ok(None)` where the device doesn't take the format for
    /// `usage` ([`supports`](Self::supports),
    /// [`supports_block`](Self::supports_block)).
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn create_texture_for(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
    ) -> Result<Option<Texture>> {
        self.texture_of_layout(layout, usage, priority, vk::ImageUsageFlags::empty())
    }

    /// [`create_texture_for`](Self::create_texture_for), its image used as
    /// `extra` too.
    pub(crate) fn texture_of_layout(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
        extra: vk::ImageUsageFlags,
    ) -> Result<Option<Texture>> {
        let (format, vk_format, block) = match layout.format() {
            PixelFormat::Texel(f) if self.supports(f, usage) => {
                (f, crate::format::from_desc(f), None)
            }
            PixelFormat::Block(b) if self.supports_block(b, usage) => {
                (b.decoded(), crate::format::from_block(b), Some(b))
            }
            _ => return Ok(None),
        };
        let desc = TextureDesc {
            format,
            extent: layout.extent(),
            mips: layout.mips(),
            layers: layout.layers(),
            dimension: layout.dimension(),
            usage,
            priority,
        };
        self.make_texture(&desc, vk_format, block, extra).map(Some)
    }

    fn make_texture(
        &self,
        desc: &TextureDesc,
        format: vk::Format,
        block: Option<BlockFormat>,
        extra: vk::ImageUsageFlags,
    ) -> Result<Texture> {
        assert!(
            desc.dimension != Dimension::Cube || desc.layers == 6,
            "a cube texture needs six layers"
        );
        let deep = desc.dimension == Dimension::D3;
        assert!(
            !deep || desc.extent.depth > 1,
            "a 3D texture one texel deep"
        );
        let mut image = ImageDesc::d2(
            format,
            desc.extent.width,
            desc.extent.height,
            convert::texture_usage(desc.usage) | extra,
        );
        image.extent.depth = if deep { desc.extent.depth } else { 1 };
        image.mips = desc.mips;
        image.layers = desc.layers;
        image.priority = convert::priority(desc.priority);
        if desc.usage.contains(TextureUsage::TRANSIENT) {
            image.memory = crate::MemoryUse::Transient;
        }
        if desc.dimension == Dimension::Cube {
            image.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let image = self.create_image(&image)?;
        let viewed = TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COLOR_TARGET
            | TextureUsage::DEPTH_TARGET;
        let view = if desc.usage.intersects(viewed) {
            match self.create_image_view(&ViewDesc {
                ty: view_type(desc.dimension),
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
        Ok(Texture {
            image,
            view,
            format: desc.format,
            block,
            dimension: desc.dimension,
            usage: desc.usage,
            owned: true,
        })
    }

    /// The view of mip `mip` and layer `layer` (every layer for `None`):
    /// the texture's own where that is all of it, else one made once and
    /// kept until the texture is retired.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub(crate) fn subview(
        &self,
        texture: Texture,
        mip: u32,
        layer: Option<u32>,
    ) -> Result<ImageView> {
        let image = texture.image;
        let single = image.layers() == 1 && layer.is_none_or(|l| l == 0);
        if mip == 0 && image.mips() == 1 && (single || layer.is_none()) {
            return Ok(texture.whole_view());
        }
        let key = (image.id(), mip, layer);
        let mut views = lock(&self.shared.neutral.subviews);
        if let Some(&view) = views.get(&key) {
            return Ok(view);
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: image.aspect(),
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer.unwrap_or(0),
            layer_count: if layer.is_some() {
                1
            } else {
                vk::REMAINING_ARRAY_LAYERS
            },
        };
        let ty = if layer.is_some() {
            vk::ImageViewType::TYPE_2D
        } else {
            view_type(texture.dimension)
        };
        let view = self.create_image_view(&ViewDesc {
            ty,
            range: Some(range),
            ..ViewDesc::d2(image)
        })?;
        views.insert(key, view);
        Ok(view)
    }

    /// Retires `texture`'s views and image; a presenter's stays.
    pub fn retire_texture(&self, texture: Texture) {
        if !texture.owned {
            return;
        }
        let id: Id = texture.image.id();
        let mine: Vec<ImageView> = {
            let mut views = lock(&self.shared.neutral.subviews);
            let keys: Vec<_> = views.keys().filter(|k| k.0 == id).copied().collect();
            keys.iter().filter_map(|k| views.remove(k)).collect()
        };
        for view in mine {
            self.retire(view);
        }
        if let Some(view) = texture.view {
            self.retire(view);
        }
        self.retire(texture.image);
    }
}
