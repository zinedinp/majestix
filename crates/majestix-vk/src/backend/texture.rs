//! Textures: an image with the view that samples it, and views of single
//! mips and layers made once, as passes and storage binds need them.

use ash::vk;
use majestix_core::Id;
use majestix_core::desc::{Dimension, Extent, Format, TextureDesc, TextureUsage};

use super::convert;
use crate::base::handle::{Handle, Image, ImageView};
use crate::device::{Device, lock};
use crate::error::Result;
use crate::{ImageDesc, ViewDesc};

/// An image and its view of every mip and layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture {
    pub(crate) image: Image,
    pub(crate) view: ImageView,
    pub(crate) format: Format,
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

    /// The view of every mip and layer.
    #[must_use]
    pub fn view(&self) -> ImageView {
        self.view
    }

    #[must_use]
    pub fn format(&self) -> Format {
        self.format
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

    /// A presenter's image as a texture.
    ///
    /// # Panics
    ///
    /// For a format `majestix-core` doesn't name.
    pub(crate) fn of_swapchain(image: Image, view: ImageView) -> Self {
        Self {
            image,
            view,
            format: Format::from_vk_raw(image.format().as_raw())
                .unwrap_or_else(|| panic!("swapchain format {:?}", image.format())),
            dimension: Dimension::D2,
            usage: convert::texture_usage_of(image.usage()),
            owned: false,
        }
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
        assert!(
            desc.dimension != Dimension::Cube || desc.layers == 6,
            "a cube texture needs six layers"
        );
        let deep = desc.dimension == Dimension::D3;
        assert!(!deep || desc.extent.depth > 1, "a 3D texture one texel deep");
        let format = crate::format::from_desc(desc.format);
        let mut image = ImageDesc::d2(
            format,
            desc.extent.width,
            desc.extent.height,
            convert::texture_usage(desc.usage),
        );
        image.extent.depth = if deep { desc.extent.depth } else { 1 };
        image.mips = desc.mips;
        image.layers = desc.layers;
        if desc.dimension == Dimension::Cube {
            image.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let image = self.create_image(&image)?;
        let view = match self.create_image_view(&ViewDesc {
            ty: view_type(desc.dimension),
            ..ViewDesc::d2(image)
        }) {
            Ok(v) => v,
            Err(e) => {
                self.retire(image);
                return Err(e);
            }
        };
        Ok(Texture {
            image,
            view,
            format: desc.format,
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
    pub(crate) fn subview(&self, texture: Texture, mip: u32, layer: Option<u32>) -> Result<ImageView> {
        let image = texture.image;
        let single = image.layers() == 1 && layer.is_none_or(|l| l == 0);
        if mip == 0 && image.mips() == 1 && (single || layer.is_none()) {
            return Ok(texture.view);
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
            layer_count: if layer.is_some() { 1 } else { vk::REMAINING_ARRAY_LAYERS },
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
    pub(crate) fn retire_texture(&self, texture: Texture) {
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
        self.retire(texture.view);
        self.retire(texture.image);
    }
}
