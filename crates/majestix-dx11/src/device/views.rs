//! Textures and the views of them.

use std::cell::{Cell, RefCell};

use majestix_core::desc::{BlockFormat, Dimension, Extent, Format, TextureDesc, TextureUsage};
use numerobis::directx::modern::format as facts;
use windows::Win32::Graphics::Direct3D::{
    D3D11_SRV_DIMENSION_TEXTURE2D, D3D11_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D11_SRV_DIMENSION_TEXTURE3D, D3D11_SRV_DIMENSION_TEXTURECUBE,
};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface as _;

use super::{Device, Shared};
use crate::convert;
use crate::error::{Error, Result};
use crate::handle::{Kind, PartView, Slice, Texture, TextureData, Twin};

/// Every mip and layer of `t` as shaders read it, or one of them.
fn read_desc(t: &Texture, one: Option<(u32, u32)>) -> D3D11_SHADER_RESOURCE_VIEW_DESC {
    let sampled = facts::depth(t.view).map_or(t.view, |d| d.sampled);
    let (first_mip, mips) = one.map_or((0, t.mips), |(mip, _)| (mip, 1));
    let (first_layer, layers) = one.map_or((0, t.layers), |(_, layer)| (layer, 1));
    // One mip of one layer is always an array, for the blits' one shader.
    let (dimension, view) = match t.dimension {
        Dimension::D3 => (
            D3D11_SRV_DIMENSION_TEXTURE3D,
            D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D11_TEX3D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                },
            },
        ),
        Dimension::D2 if one.is_none() => (
            D3D11_SRV_DIMENSION_TEXTURE2D,
            D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                },
            },
        ),
        Dimension::Cube if one.is_none() => (
            D3D11_SRV_DIMENSION_TEXTURECUBE,
            D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D11_TEXCUBE_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                },
            },
        ),
        _ => (
            D3D11_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    FirstArraySlice: first_layer,
                    ArraySize: layers,
                },
            },
        ),
    };
    D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: convert::dxgi(sampled),
        ViewDimension: dimension,
        Anonymous: view,
    }
}

fn write_desc(t: &Texture, mip: u32) -> D3D11_UNORDERED_ACCESS_VIEW_DESC {
    let (dimension, view) = match t.dimension {
        Dimension::D2 => (
            D3D11_UAV_DIMENSION_TEXTURE2D,
            D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_UAV { MipSlice: mip },
            },
        ),
        Dimension::D3 => (
            D3D11_UAV_DIMENSION_TEXTURE3D,
            D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D11_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                },
            },
        ),
        Dimension::D2Array | Dimension::Cube => (
            D3D11_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D11_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: 0,
                    ArraySize: t.layers,
                },
            },
        ),
    };
    D3D11_UNORDERED_ACCESS_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: dimension,
        Anonymous: view,
    }
}

fn color_desc(t: &Texture, (mip, layer): Slice) -> D3D11_RENDER_TARGET_VIEW_DESC {
    let (dimension, view) = match t.dimension {
        Dimension::D2 => (
            D3D11_RTV_DIMENSION_TEXTURE2D,
            D3D11_RENDER_TARGET_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_RTV { MipSlice: mip },
            },
        ),
        Dimension::D3 => (
            D3D11_RTV_DIMENSION_TEXTURE3D,
            D3D11_RENDER_TARGET_VIEW_DESC_0 {
                Texture3D: D3D11_TEX3D_RTV {
                    MipSlice: mip,
                    FirstWSlice: layer.unwrap_or(0),
                    WSize: layer.map_or(u32::MAX, |_| 1),
                },
            },
        ),
        Dimension::D2Array | Dimension::Cube => (
            D3D11_RTV_DIMENSION_TEXTURE2DARRAY,
            D3D11_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D11_TEX2D_ARRAY_RTV {
                    MipSlice: mip,
                    FirstArraySlice: layer.unwrap_or(0),
                    ArraySize: layer.map_or(t.layers, |_| 1),
                },
            },
        ),
    };
    D3D11_RENDER_TARGET_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: dimension,
        Anonymous: view,
    }
}

fn depth_desc(t: &Texture, (mip, layer): Slice) -> D3D11_DEPTH_STENCIL_VIEW_DESC {
    D3D11_DEPTH_STENCIL_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: D3D11_DSV_DIMENSION_TEXTURE2DARRAY,
        Flags: 0,
        Anonymous: D3D11_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D11_TEX2D_ARRAY_DSV {
                MipSlice: mip,
                FirstArraySlice: layer.unwrap_or(0),
                ArraySize: layer.map_or(t.layers, |_| 1),
            },
        },
    }
}

/// A texture's memory to make.
struct Make {
    dxgi: u32,
    extent: Extent,
    mips: u32,
    layers: u32,
    dimension: Dimension,
    bind: D3D11_BIND_FLAG,
}

impl Shared {
    fn make_raw(&self, make: &Make) -> Result<ID3D11Resource> {
        let Extent {
            width,
            height,
            depth,
        } = make.extent;
        let bind = make.bind.0.cast_unsigned();
        if make.dimension == Dimension::D3 {
            let desc = D3D11_TEXTURE3D_DESC {
                Width: width,
                Height: height,
                Depth: depth,
                MipLevels: make.mips,
                Format: convert::dxgi(make.dxgi),
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind,
                ..Default::default()
            };
            let mut raw = None;
            // SAFETY: a complete description.
            self.run("CreateTexture3D", unsafe {
                self.raw
                    .CreateTexture3D(&raw const desc, None, Some(&raw mut raw))
            })?;
            return raw
                .ok_or(Error::OutOfMemory)?
                .cast()
                .map_err(Error::of("a texture"));
        }
        let misc = if make.dimension == Dimension::Cube {
            D3D11_RESOURCE_MISC_TEXTURECUBE.0
        } else {
            0
        };
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: make.mips,
            ArraySize: make.layers,
            Format: convert::dxgi(make.dxgi),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind,
            MiscFlags: misc.cast_unsigned(),
            ..Default::default()
        };
        let mut raw = None;
        // SAFETY: a complete description.
        self.run("CreateTexture2D", unsafe {
            self.raw
                .CreateTexture2D(&raw const desc, None, Some(&raw mut raw))
        })?;
        raw.ok_or(Error::OutOfMemory)?
            .cast()
            .map_err(Error::of("a texture"))
    }

    fn read_view(
        &self,
        raw: &ID3D11Resource,
        desc: &D3D11_SHADER_RESOURCE_VIEW_DESC,
    ) -> Result<ID3D11ShaderResourceView> {
        let mut view = None;
        // SAFETY: a live texture made to be read, its description.
        self.run("CreateShaderResourceView", unsafe {
            self.raw
                .CreateShaderResourceView(raw, Some(&raw const *desc), Some(&raw mut view))
        })?;
        view.ok_or(Error::OutOfMemory)
    }

    /// The view of a part of `t` that `is` it, else what `make` makes.
    fn part<V>(
        t: &Texture,
        slice: Slice,
        is: impl Fn(&PartView) -> Option<&V>,
        make: impl FnOnce() -> Result<PartView>,
    ) -> Result<V>
    where
        V: Clone,
    {
        let mut views = t.data().views.borrow_mut();
        let found = views
            .iter()
            .filter(|(s, _)| *s == slice)
            .find_map(|(_, v)| is(v).cloned());
        if let Some(view) = found {
            return Ok(view);
        }
        let new = make()?;
        let view = is(&new).cloned();
        views.push((slice, new));
        view.ok_or(Error::OutOfMemory)
    }

    /// One mip and layer of `t` to read.
    pub fn read_part(&self, t: &Texture, mip: u32, layer: u32) -> Result<ID3D11ShaderResourceView> {
        if t.data().read.is_none() {
            return Err(Error::Invalid("a read of a texture shaders can't"));
        }
        Self::part(
            t,
            (mip, Some(layer)),
            |v| match v {
                PartView::Read(v) => Some(v),
                _ => None,
            },
            || {
                self.read_view(&t.data().raw, &read_desc(t, Some((mip, layer))))
                    .map(PartView::Read)
            },
        )
    }

    /// A mip of `t` to draw into.
    pub fn color_part(&self, t: &Texture, slice: Slice) -> Result<ID3D11RenderTargetView> {
        Self::part(
            t,
            slice,
            |v| match v {
                PartView::Color(v) => Some(v),
                _ => None,
            },
            || {
                let desc = color_desc(t, slice);
                let mut view = None;
                // SAFETY: a live texture made to be drawn into.
                self.run("CreateRenderTargetView", unsafe {
                    self.raw.CreateRenderTargetView(
                        &t.data().raw,
                        Some(&raw const desc),
                        Some(&raw mut view),
                    )
                })?;
                view.map(PartView::Color).ok_or(Error::OutOfMemory)
            },
        )
    }

    /// The same for a depth format.
    pub fn depth_part(&self, t: &Texture, slice: Slice) -> Result<ID3D11DepthStencilView> {
        Self::part(
            t,
            slice,
            |v| match v {
                PartView::Depth(v) => Some(v),
                _ => None,
            },
            || {
                let desc = depth_desc(t, slice);
                let mut view = None;
                // SAFETY: a live texture of a depth format.
                self.run("CreateDepthStencilView", unsafe {
                    self.raw.CreateDepthStencilView(
                        &t.data().raw,
                        Some(&raw const desc),
                        Some(&raw mut view),
                    )
                })?;
                view.map(PartView::Depth).ok_or(Error::OutOfMemory)
            },
        )
    }

    /// A mip of `t` for shaders to write.
    pub fn write_part(&self, t: &Texture, mip: u32) -> Result<ID3D11UnorderedAccessView> {
        Self::part(
            t,
            (mip, None),
            |v| match v {
                PartView::Write(v) => Some(v),
                _ => None,
            },
            || {
                let desc = write_desc(t, mip);
                let mut view = None;
                // SAFETY: a live texture made for it.
                self.run("CreateUnorderedAccessView", unsafe {
                    self.raw.CreateUnorderedAccessView(
                        &t.data().raw,
                        Some(&raw const desc),
                        Some(&raw mut view),
                    )
                })?;
                view.map(PartView::Write).ok_or(Error::OutOfMemory)
            },
        )
    }

    /// Makes the copy of `t` that is sampled while `t` is written.
    pub fn make_twin(&self, t: &Texture) -> Result<()> {
        let data = t.data();
        if data.twin.borrow().is_some() {
            return Ok(());
        }
        let raw = self.make_raw(&Make {
            dxgi: t.view,
            extent: t.extent,
            mips: t.mips,
            layers: t.layers,
            dimension: t.dimension,
            bind: D3D11_BIND_SHADER_RESOURCE,
        })?;
        let read = self.read_view(&raw, &read_desc(t, None))?;
        *data.twin.borrow_mut() = Some(Twin { raw, read });
        data.stale.set(true);
        Ok(())
    }

    /// A copy of `t` as it is now, to read: shaders can't sample a swap
    /// chain's buffer.
    pub fn read_copy(&self, t: &Texture) -> Result<ID3D11ShaderResourceView> {
        self.make_twin(t)?;
        let data = t.data();
        let twin = data.twin.borrow();
        let twin = twin.as_ref().ok_or(Error::OutOfMemory)?;
        // SAFETY: live textures of the same format and size.
        unsafe { self.context.CopyResource(&twin.raw, &data.raw) };
        Ok(twin.read.clone())
    }

    /// Files a swap chain's buffer as a texture; it goes as it is retired.
    pub fn adopt_texture(
        &self,
        raw: ID3D11Resource,
        format: Format,
        view: u32,
        extent: Extent,
    ) -> Texture {
        self.file_texture(raw, |id, data| Texture {
            id,
            data,
            format,
            block: None,
            extent,
            mips: 1,
            layers: 1,
            dimension: Dimension::D2,
            usage: TextureUsage::COLOR_TARGET | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view,
            drawable: true,
        })
    }

    fn file_texture(
        &self,
        raw: ID3D11Resource,
        handle: impl FnOnce(majestix_core::Id, std::ptr::NonNull<TextureData>) -> Texture,
    ) -> Texture {
        let (id, data) = self.file(
            Kind::Texture,
            TextureData {
                raw,
                read: None,
                views: RefCell::default(),
                twin: RefCell::default(),
                stale: Cell::new(false),
            },
        );
        handle(id, data)
    }
}

impl Device {
    pub(crate) fn make_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        let dxgi = convert::format(desc.format).ok_or(Error::Invalid("a format Direct3D lacks"))?;
        self.texture_of(desc, dxgi, None)
    }

    /// A texture of block-compressed texels; `desc.format` is ignored.
    pub(crate) fn make_blocks(&self, block: BlockFormat, desc: &TextureDesc) -> Result<Texture> {
        let dxgi = convert::block(block).ok_or(Error::Invalid("a format Direct3D lacks"))?;
        self.texture_of(desc, dxgi, Some(block))
    }

    fn texture_of(
        &self,
        desc: &TextureDesc,
        view: u32,
        block: Option<BlockFormat>,
    ) -> Result<Texture> {
        let s = &*self.shared;
        s.alive()?;
        let TextureDesc {
            extent,
            mips,
            layers,
            dimension,
            usage,
            ..
        } = *desc;
        if extent.width.min(extent.height).min(extent.depth) == 0 || mips == 0 || layers == 0 {
            return Err(Error::Invalid("an empty texture"));
        }
        if layers > 1 && matches!(dimension, Dimension::D2 | Dimension::D3) {
            return Err(Error::Invalid("layers of a texture that is no array"));
        }
        let format = block.map_or(desc.format, BlockFormat::decoded);
        let mut bind = D3D11_BIND_FLAG(0);
        let mut dxgi = view;
        if let Some(depth) = facts::depth(view) {
            if usage.contains(TextureUsage::DEPTH_TARGET) || usage.contains(TextureUsage::COPY_DST)
            {
                bind |= D3D11_BIND_DEPTH_STENCIL;
            }
            if usage.contains(TextureUsage::SAMPLED) {
                bind |= D3D11_BIND_SHADER_RESOURCE;
                dxgi = depth.resource;
            }
        } else {
            // Clears, blits and mips draw.
            let draws = usage.contains(TextureUsage::COPY_DST)
                && block.is_none()
                && s.formats.drawable(desc.format);
            if draws || usage.contains(TextureUsage::COLOR_TARGET) {
                bind |= D3D11_BIND_RENDER_TARGET;
            }
            if usage.contains(TextureUsage::STORAGE) {
                bind |= D3D11_BIND_UNORDERED_ACCESS;
            }
            // Blits read.
            if usage.contains(TextureUsage::SAMPLED)
                || usage.contains(TextureUsage::COPY_SRC) && s.formats.readable(desc.format)
            {
                bind |= D3D11_BIND_SHADER_RESOURCE;
            }
        }
        let drawable =
            bind.contains(D3D11_BIND_RENDER_TARGET) || bind.contains(D3D11_BIND_DEPTH_STENCIL);
        let raw = s.make_raw(&Make {
            dxgi,
            extent,
            mips,
            layers,
            dimension,
            bind,
        })?;
        let mut texture = s.file_texture(raw, |id, data| Texture {
            id,
            data,
            format,
            block,
            extent,
            mips,
            layers,
            dimension,
            usage,
            view,
            drawable,
        });
        if bind.contains(D3D11_BIND_SHADER_RESOURCE) {
            match s.read_view(&texture.data().raw, &read_desc(&texture, None)) {
                // SAFETY: its data was just filed; nothing else borrows it.
                Ok(read) => unsafe { texture.data.as_mut().read = Some(read) },
                Err(e) => {
                    s.retire(texture.id);
                    return Err(e);
                }
            }
        }
        Ok(texture)
    }
}
