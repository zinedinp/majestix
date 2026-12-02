//! Render targets: framebuffer objects over textures.
//!
//! Images lie in memory as Vulkan lays them out: row 0 is the top of what
//! the camera sees, `gl_FragCoord` and viewports count from it. Only the
//! window's framebuffer is upside down to that, so a frame reaches it
//! through [`Recording::present`](crate::Recording::present), which flips.

use glow::{HasContext, NativeFramebuffer};
use majestix_core::desc::{Extent, Format, TextureUsage};

use crate::convert::int32;
use crate::handle::{Dimension, Id, Kind, Texture};
use crate::{Device, Error, Result};

/// A framebuffer object: its colour attachments and depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Target {
    pub(crate) fbo: NativeFramebuffer,
    pub(crate) id: Id,
    pub(crate) colors: [Option<Format>; 8],
    pub(crate) depth: Option<Format>,
    pub(crate) extent: Extent,
}

impl Target {
    #[must_use]
    pub fn raw(&self) -> NativeFramebuffer {
        self.fbo
    }

    /// Width and height, the smallest of the attachments'.
    #[must_use]
    pub fn extent(&self) -> Extent {
        self.extent
    }

    /// The colour attachments' formats, in order.
    pub fn colors(&self) -> impl Iterator<Item = Format> + '_ {
        self.colors.iter().map_while(|f| *f)
    }

    #[must_use]
    pub fn depth(&self) -> Option<Format> {
        self.depth
    }
}

/// One attachment: mip `mip` (and `layer`) of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct View {
    pub texture: Texture,
    pub mip: u32,
    pub layer: u32,
}

impl From<Texture> for View {
    fn from(texture: Texture) -> Self {
        Self {
            texture,
            mip: 0,
            layer: 0,
        }
    }
}

impl Device {
    /// A target over `colors` (in attachment order) and `depth`.
    ///
    /// # Errors
    ///
    /// [`Error::Incomplete`] when the driver can't render to the
    /// combination, [`Error::Create`] when it gives no name.
    ///
    /// # Panics
    ///
    /// With no attachment, more than eight colours, a stale texture, or one
    /// not made for its use.
    pub fn create_target(&self, colors: &[View], depth: Option<View>) -> Result<Target> {
        assert!(!colors.is_empty() || depth.is_some(), "a target without attachments");
        assert!(colors.len() <= 8, "more than eight colour attachments");
        let mut extent = Extent::new(u32::MAX, u32::MAX);
        let mut fit = |v: &View| {
            let m = v.texture.extent.mip(v.mip);
            extent = Extent::new(extent.width.min(m.width), extent.height.min(m.height));
        };
        for v in colors {
            self.check(v.texture.id, "texture");
            assert!(
                v.texture.usage.contains(TextureUsage::COLOR_TARGET),
                "a colour attachment without COLOR_TARGET"
            );
            fit(v);
        }
        if let Some(v) = &depth {
            self.check(v.texture.id, "texture");
            assert!(
                v.texture.usage.contains(TextureUsage::DEPTH_TARGET),
                "a depth attachment without DEPTH_TARGET"
            );
            fit(v);
        }
        // SAFETY: a fresh framebuffer over live textures; deleted on failure.
        let fbo = unsafe {
            let fbo = self.gl().create_framebuffer().map_err(Error::Create)?;
            self.gl().bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            for (i, v) in (0u32..).zip(colors) {
                self.attach(glow::COLOR_ATTACHMENT0 + i, v);
            }
            if let Some(v) = &depth {
                let point = if v.texture.format.class() == majestix_core::desc::Class::DepthStencil {
                    glow::DEPTH_STENCIL_ATTACHMENT
                } else {
                    glow::DEPTH_ATTACHMENT
                };
                self.attach(point, v);
            }
            let buffers: Vec<u32> = (0..u32::try_from(colors.len()).unwrap_or(0))
                .map(|i| glow::COLOR_ATTACHMENT0 + i)
                .collect();
            self.gl().draw_buffers(&buffers);
            let status = self.gl().check_framebuffer_status(glow::FRAMEBUFFER);
            self.gl().bind_framebuffer(glow::FRAMEBUFFER, None);
            if status != glow::FRAMEBUFFER_COMPLETE {
                self.gl().delete_framebuffer(fbo);
                return Err(Error::Incomplete(status));
            }
            fbo
        };
        Ok(Target {
            fbo,
            id: self.insert(Kind::Framebuffer, fbo.0),
            colors: std::array::from_fn(|i| colors.get(i).map(|v| v.texture.format)),
            depth: depth.map(|v| v.texture.format),
            extent,
        })
    }

    unsafe fn attach(&self, point: u32, v: &View) {
        let t = v.texture;
        // SAFETY: the framebuffer is bound; a live texture.
        unsafe {
            match t.dimension {
                Dimension::D2 => self.gl().framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    point,
                    glow::TEXTURE_2D,
                    Some(t.raw),
                    int32(v.mip),
                ),
                Dimension::Cube => self.gl().framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    point,
                    glow::TEXTURE_CUBE_MAP_POSITIVE_X + v.layer,
                    Some(t.raw),
                    int32(v.mip),
                ),
                Dimension::D2Array | Dimension::D3 => self.gl().framebuffer_texture_layer(
                    glow::FRAMEBUFFER,
                    point,
                    Some(t.raw),
                    int32(v.mip),
                    int32(v.layer),
                ),
                Dimension::Buffer => panic!("a buffer texture can't be rendered to"),
            }
        }
    }
}
