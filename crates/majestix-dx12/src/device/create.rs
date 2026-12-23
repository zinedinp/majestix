//! Making buffers, textures, views, samplers, sets and targets.

use std::ptr::NonNull;

use majestix_core::Id;
use majestix_core::backend::{Resource, View};
use majestix_core::desc::{
    BindingKind, BlockFormat, BufferDesc, BufferUsage, Dimension, Extent, Format, LayoutEntry,
    SamplerDesc, TextureDesc, TextureUsage,
};
use numerobis::directx::modern::format as facts;
use numerobis::directx::modern::memory::CONSTANT_ALIGNMENT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::Interface as _;

use super::{Device, Shared, lock};
use crate::Direct3D12;
use crate::convert;
use crate::error::{Error, Result};
use crate::handle::{
    Attachment, BindSet, Buffer, Home, Kind, Raw, Sampler, SetBuffer, SetData, Target, TexelView,
    Texture,
};
use crate::root::{Spot, spots};

/// The most a constant buffer view covers.
const CONSTANTS: u64 = 64 << 10;
/// Raw buffer views start and end at multiples of it.
const RAW_ALIGNMENT: u64 = 16;

const fn d2(width: u32, height: u32, depth: u32) -> bool {
    width > 0 && height > 0 && depth > 0
}

fn size16(value: u32) -> Result<u16> {
    u16::try_from(value).map_err(|_| Error::Invalid("a texture larger than Direct3D's"))
}

/// A view of `size` raw bytes at `offset` of a resource.
fn raw_buffer_srv(offset: u64, size: u64) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: offset / 4,
                NumElements: u32::try_from(size / 4).unwrap_or(u32::MAX),
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    }
}

fn raw_buffer_uav(offset: u64, size: u64) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: offset / 4,
                NumElements: u32::try_from(size / 4).unwrap_or(u32::MAX),
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    }
}

/// Every mip and layer of `t` as shaders read it, or one of them.
pub(crate) fn texture_srv(t: &Texture, one: Option<(u32, u32)>) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let sampled = facts::depth(t.view).map_or(t.view, |d| d.sampled);
    let (first_mip, mips) = one.map_or((0, t.mips), |(mip, _)| (mip, 1));
    let (first_layer, layers) = one.map_or((0, t.layers), |(_, layer)| (layer, 1));
    let array = D3D12_TEX2D_ARRAY_SRV {
        MostDetailedMip: first_mip,
        MipLevels: mips,
        FirstArraySlice: first_layer,
        ArraySize: layers,
        PlaneSlice: 0,
        ResourceMinLODClamp: 0.0,
    };
    // One mip of one layer is always an array, for the blits' one shader.
    let (dimension, view) = match t.dimension {
        Dimension::D3 => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        Dimension::D2 if one.is_none() => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        Dimension::Cube if one.is_none() => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: array,
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: convert::dxgi(sampled),
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: view,
    }
}

fn texture_uav(t: &Texture, mip: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let (dimension, view) = match t.dimension {
        Dimension::D2 => (
            D3D12_UAV_DIMENSION_TEXTURE2D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: mip,
                    PlaneSlice: 0,
                },
            },
        ),
        Dimension::D3 => (
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                },
            },
        ),
        Dimension::D2Array | Dimension::Cube => (
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: 0,
                    ArraySize: t.layers,
                    PlaneSlice: 0,
                },
            },
        ),
    };
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: dimension,
        Anonymous: view,
    }
}

/// Mip `mip` and layer `layer` of `t` (a slice of a 3D texture; `None`: all
/// of them) to draw into.
pub(crate) fn color_view(
    t: &Texture,
    mip: u32,
    layer: Option<u32>,
) -> D3D12_RENDER_TARGET_VIEW_DESC {
    let (dimension, view) = match t.dimension {
        Dimension::D2 => (
            D3D12_RTV_DIMENSION_TEXTURE2D,
            D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_RTV {
                    MipSlice: mip,
                    PlaneSlice: 0,
                },
            },
        ),
        Dimension::D3 => (
            D3D12_RTV_DIMENSION_TEXTURE3D,
            D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_RTV {
                    MipSlice: mip,
                    FirstWSlice: layer.unwrap_or(0),
                    WSize: layer.map_or(u32::MAX, |_| 1),
                },
            },
        ),
        Dimension::D2Array | Dimension::Cube => (
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                    MipSlice: mip,
                    FirstArraySlice: layer.unwrap_or(0),
                    ArraySize: layer.map_or(t.layers, |_| 1),
                    PlaneSlice: 0,
                },
            },
        ),
    };
    D3D12_RENDER_TARGET_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: dimension,
        Anonymous: view,
    }
}

pub(crate) fn depth_view(
    t: &Texture,
    mip: u32,
    layer: Option<u32>,
) -> D3D12_DEPTH_STENCIL_VIEW_DESC {
    D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: convert::dxgi(t.view),
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Flags: D3D12_DSV_FLAG_NONE,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                MipSlice: mip,
                FirstArraySlice: layer.unwrap_or(0),
                ArraySize: layer.map_or(t.layers, |_| 1),
            },
        },
    }
}

/// A texture to make.
struct Make {
    format: Format,
    block: Option<BlockFormat>,
    dxgi: u32,
    desc: TextureDesc,
}

impl Device {
    pub(crate) fn make_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.shared.make_buffer(desc)
    }

    pub(crate) fn make_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        let dxgi = convert::format(desc.format).ok_or(Error::Invalid("a format Direct3D lacks"))?;
        self.texture_of(&Make {
            format: desc.format,
            block: None,
            dxgi,
            desc: *desc,
        })
    }

    /// A texture of block-compressed texels; `desc.format` is ignored.
    pub(crate) fn make_blocks(&self, block: BlockFormat, desc: &TextureDesc) -> Result<Texture> {
        let dxgi = convert::block(block).ok_or(Error::Invalid("a format Direct3D lacks"))?;
        self.texture_of(&Make {
            format: block.decoded(),
            block: Some(block),
            dxgi,
            desc: *desc,
        })
    }

    fn texture_of(&self, make: &Make) -> Result<Texture> {
        let s = &*self.shared;
        s.alive()?;
        let TextureDesc {
            extent,
            mips,
            layers,
            dimension,
            usage,
            priority,
            ..
        } = make.desc;
        if !d2(extent.width, extent.height, extent.depth) || mips == 0 || layers == 0 {
            return Err(Error::Invalid("an empty texture"));
        }
        if layers > 1 && matches!(dimension, Dimension::D2 | Dimension::D3) {
            return Err(Error::Invalid("layers of a texture that is no array"));
        }
        let mut flags = D3D12_RESOURCE_FLAG_NONE;
        let mut dxgi = make.dxgi;
        if let Some(depth) = facts::depth(dxgi) {
            if usage.contains(TextureUsage::DEPTH_TARGET) || usage.contains(TextureUsage::COPY_DST)
            {
                flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            }
            if usage.contains(TextureUsage::SAMPLED) {
                dxgi = depth.resource;
            } else if flags != D3D12_RESOURCE_FLAG_NONE {
                flags |= D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
            }
        } else {
            // Clears, blits and mips draw.
            let draws = usage.contains(TextureUsage::COPY_DST)
                && make.block.is_none()
                && s.formats.drawable(make.format);
            if draws || usage.contains(TextureUsage::COLOR_TARGET) {
                flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            }
            if usage.contains(TextureUsage::STORAGE) {
                flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            }
        }
        let drawable = flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
            || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let volume = dimension == Dimension::D3;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: if volume {
                D3D12_RESOURCE_DIMENSION_TEXTURE3D
            } else {
                D3D12_RESOURCE_DIMENSION_TEXTURE2D
            },
            Alignment: 0,
            Width: extent.width.into(),
            Height: extent.height,
            DepthOrArraySize: size16(if volume { extent.depth } else { layers })?,
            MipLevels: size16(mips)?,
            Format: convert::dxgi(dxgi),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        };
        let placed = s
            .memory
            .texture(&s.raw, s.layouts.as_ref(), desc, drawable, priority)
            .map_err(|e| s.note(e))?;
        let raw = Raw::of(&placed.raw);
        let id = s.registry.insert(
            Kind::Texture,
            placed.raw.into_raw() as u64,
            placed.key,
            placed.at,
        );
        Ok(Texture {
            raw,
            id,
            format: make.format,
            block: make.block,
            extent,
            mips,
            layers,
            dimension,
            usage,
            view: make.dxgi,
            drawable,
        })
    }

    pub(crate) fn make_texel_view(&self, buffer: Buffer, format: Format) -> Result<TexelView> {
        let s = &*self.shared;
        s.try_check(buffer.id)?;
        if !buffer.usage.contains(BufferUsage::TEXEL) {
            return Err(Error::Invalid("a texel view of a buffer without TEXEL"));
        }
        if convert::format(format).is_none() {
            return Err(Error::Invalid("a format Direct3D lacks"));
        }
        if !buffer.offset.is_multiple_of(u64::from(format.bytes())) {
            return Err(Error::Invalid("texels of 12 bytes in upload memory"));
        }
        let id = s.registry.insert(Kind::TexelView, 0, 0, 0);
        s.depend(id, &[buffer.id])?;
        Ok(TexelView { id, buffer, format })
    }

    pub(crate) fn make_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let s = &*self.shared;
        s.alive()?;
        let desc = Box::leak(Box::new(convert::sampler(desc)));
        let desc = NonNull::from(desc);
        let id = s.registry.insert(Kind::Sampler, desc.as_ptr() as u64, 0, 0);
        Ok(Sampler { id, desc })
    }

    pub(crate) fn make_target(
        &self,
        colors: &[View<Direct3D12>],
        depth: Option<View<Direct3D12>>,
    ) -> Result<Target> {
        let s = &*self.shared;
        s.alive()?;
        let views = || colors.iter().chain(&depth);
        let mut extent: Option<Extent> = None;
        for v in views() {
            s.try_check(v.texture.id)?;
            let e = v.texture.extent.mip(v.mip);
            if !v.texture.drawable {
                return Err(Error::Invalid(
                    "a target of a texture made without its usage",
                ));
            }
            if extent.is_some_and(|x| (x.width, x.height) != (e.width, e.height)) {
                return Err(Error::Invalid("attachments of different sizes"));
            }
            extent = Some(Extent::new(e.width, e.height));
        }
        let extent = extent.ok_or(Error::Invalid("a target of nothing"))?;
        let count = u32::try_from(colors.len()).unwrap_or(u32::MAX);
        if count > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT {
            return Err(Error::Invalid("more than 8 colour attachments"));
        }
        let range = if count > 0 {
            Some(s.color_views.take(count)?)
        } else {
            None
        };
        let below = depth.map(|_| s.depth_views.take(1)).transpose();
        let below = below.inspect_err(|_| {
            if let Some(range) = range {
                s.color_views.give(range);
            }
        })?;
        let id = s.registry.insert(
            Kind::Target,
            range.map_or(0, |r| r.offset.into()),
            count.into(),
            below.map_or(0, |r| u64::from(r.offset) + 1),
        );
        let first = range.map_or(0, |r| r.offset);
        let attachments = (first..)
            .zip(colors)
            .map(|(at, v)| {
                let view = s.color_views.cpu(at);
                let desc = color_view(&v.texture, v.mip, Some(v.layer));
                // SAFETY: a live texture made to be drawn into, and a
                // descriptor of ours.
                unsafe {
                    s.raw
                        .CreateRenderTargetView(v.texture.raw.get(), Some(&raw const desc), view);
                }
                Attachment {
                    texture: v.texture,
                    mip: v.mip,
                    layer: v.layer,
                    view,
                }
            })
            .collect();
        let depth = depth.zip(below).map(|(v, at)| {
            let view = s.depth_views.cpu(at.offset);
            let desc = depth_view(&v.texture, v.mip, Some(v.layer));
            // SAFETY: as above, of a depth format.
            unsafe {
                s.raw
                    .CreateDepthStencilView(v.texture.raw.get(), Some(&raw const desc), view);
            }
            Attachment {
                texture: v.texture,
                mip: v.mip,
                layer: v.layer,
                view,
            }
        });
        let parents: Vec<Id> = views().map(|v| v.texture.id).collect();
        s.depend(id, &parents)?;
        Ok(Target {
            id,
            colors: attachments,
            depth,
            extent,
        })
    }

    pub(crate) fn make_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<Direct3D12>)],
    ) -> Result<BindSet> {
        let s = &*self.shared;
        s.alive()?;
        let (spots, views, _) = spots(layout);
        let found: Vec<_> = spots
            .iter()
            .map(|spot| {
                resources
                    .iter()
                    .find(|(b, _)| *b == spot.entry.binding)
                    .map(|&(_, r)| (*spot, r))
                    .ok_or(Error::Invalid(
                        "a set without one of its layout's resources",
                    ))
            })
            .collect::<Result<_>>()?;
        let mut parents = Vec::new();
        for (_, r) in &found {
            match r {
                Resource::Uniform { buffer, .. }
                | Resource::UniformDynamic { buffer, .. }
                | Resource::Storage { buffer, .. } => parents.push(buffer.id),
                Resource::Sampled { texture, sampler } => {
                    parents.extend([texture.id, sampler.id]);
                }
                Resource::Texels(view) => parents.push(view.id),
                Resource::Image { texture, .. } => parents.push(texture.id),
            }
        }
        parents.iter().try_for_each(|&p| s.try_check(p))?;
        let range = if views > 0 {
            Some(s.views.take(views)?)
        } else {
            None
        };
        // Files itself first: whatever fails from here gives it all back.
        let mut data = SetData {
            layout: spots.iter().map(|s| s.entry).collect(),
            views: range.map(|r| (r, s.views.gpu(r.offset))),
            samplers: None,
            dynamics: Box::default(),
            buffers: Box::default(),
        };
        let wrote = s.write_set(&found, range.map_or(0, |r| r.offset), &mut data);
        let data = NonNull::from(Box::leak(Box::new(data)));
        let id = s.registry.insert(Kind::Set, data.as_ptr() as u64, 0, 0);
        if let Err(e) = wrote {
            s.retire(id);
            return Err(e);
        }
        s.depend(id, &parents)?;
        Ok(BindSet { id, data })
    }
}

/// `size` bytes at `offset` lie in `buffer`.
fn inside(buffer: &Buffer, offset: u64, size: u64) -> bool {
    size > 0
        && offset
            .checked_add(size)
            .is_some_and(|end| end <= buffer.size)
}

impl Shared {
    pub(crate) fn make_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.alive()?;
        let made = self
            .memory
            .buffer(&self.raw, desc.size, desc.usage, desc.memory, desc.priority)
            .map_err(|e| self.note(e))?;
        let own = made.own.map_or(0, |own| own.into_raw() as u64);
        let id = self.registry.insert(Kind::Buffer, own, made.key, made.at);
        Ok(Buffer {
            raw: made.raw,
            id,
            gpu: made.gpu,
            offset: made.offset,
            size: desc.size,
            usage: desc.usage,
            home: made.home,
            mapped: made.mapped.map_or(0, |p| p.as_ptr() as usize),
        })
    }

    fn write_uniform(&self, buffer: &Buffer, offset: u64, size: u64, view: u32) -> Result<()> {
        if !inside(buffer, offset, size)
            || !offset.is_multiple_of(CONSTANT_ALIGNMENT)
            || size > CONSTANTS
        {
            return Err(Error::Invalid(
                "a uniform range past its buffer, 64 KiB or 256-byte steps",
            ));
        }
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: buffer.gpu + offset,
            // Buffers end at a multiple of it, too.
            SizeInBytes: u32::try_from(size.next_multiple_of(CONSTANT_ALIGNMENT))
                .unwrap_or(u32::MAX),
        };
        // SAFETY: a range of a live buffer, a descriptor of ours.
        unsafe {
            self.raw
                .CreateConstantBufferView(Some(&raw const desc), self.views.cpu(view));
        }
        Ok(())
    }

    /// Writes `found` into the descriptors from `first`, and what isn't a
    /// view into `data`.
    fn write_set(
        &self,
        found: &[(Spot, Resource<Direct3D12>)],
        first: u32,
        data: &mut SetData,
    ) -> Result<()> {
        const MIXED: Error = Error::Invalid("a resource of another kind than its layout says");
        let (mut samplers, mut dynamics, mut buffers) = (Vec::new(), Vec::new(), Vec::new());
        for &(spot, resource) in found {
            let view = first + spot.view;
            let mut named = |buffer: Buffer, storage| {
                buffers.push(SetBuffer {
                    binding: spot.entry.binding,
                    storage,
                    buffer,
                });
            };
            match (spot.entry.kind, resource) {
                (
                    BindingKind::Uniform,
                    Resource::Uniform {
                        buffer,
                        offset,
                        size,
                    },
                ) => {
                    self.write_uniform(&buffer, offset, size, view)?;
                    named(buffer, false);
                }
                (BindingKind::UniformDynamic, Resource::UniformDynamic { buffer, size }) => {
                    if size > CONSTANTS || !inside(&buffer, 0, size) {
                        return Err(Error::Invalid("a uniform range past its buffer or 64 KiB"));
                    }
                    dynamics.push((buffer.gpu, buffer.size - size));
                    named(buffer, false);
                }
                (
                    BindingKind::Storage,
                    Resource::Storage {
                        buffer,
                        offset,
                        size,
                    },
                ) => {
                    if !buffer.usage.contains(BufferUsage::STORAGE)
                        || !inside(&buffer, offset, size)
                        || !offset.is_multiple_of(RAW_ALIGNMENT)
                    {
                        return Err(Error::Invalid(
                            "a storage range past its buffer, off 16-byte steps or without STORAGE",
                        ));
                    }
                    self.write_storage(&buffer, offset, size.next_multiple_of(4), view);
                    named(buffer, true);
                }
                (BindingKind::SampledTexture, Resource::Sampled { texture, sampler }) => {
                    let desc = texture_srv(&texture, None);
                    // SAFETY: a live texture that shaders may read.
                    unsafe {
                        self.raw.CreateShaderResourceView(
                            texture.raw.get(),
                            Some(&raw const desc),
                            self.views.cpu(view),
                        );
                    }
                    samplers.push((sampler.id, sampler.desc.as_ptr().cast_const()));
                }
                (BindingKind::TexelBuffer, Resource::Texels(texels)) => {
                    self.write_texels(&texels, view);
                    named(texels.buffer, false);
                }
                (BindingKind::StorageTexture, Resource::Image { texture, mip }) => {
                    if !texture.usage.contains(TextureUsage::STORAGE) || mip >= texture.mips {
                        return Err(Error::Invalid("a storage image without STORAGE or its mip"));
                    }
                    let desc = texture_uav(&texture, mip);
                    // SAFETY: a live texture that shaders may write.
                    unsafe {
                        self.raw.CreateUnorderedAccessView(
                            texture.raw.get(),
                            None,
                            Some(&raw const desc),
                            self.views.cpu(view),
                        );
                    }
                }
                _ => return Err(MIXED),
            }
        }
        if !samplers.is_empty() {
            data.samplers = Some(
                self.sampler_tables
                    .take(&self.samplers, &self.raw, &samplers)?,
            );
        }
        data.dynamics = dynamics.into();
        data.buffers = buffers.into();
        Ok(())
    }

    /// Both views of a storage buffer's range: to read, then to write.
    fn write_storage(&self, buffer: &Buffer, offset: u64, size: u64, view: u32) {
        let srv = raw_buffer_srv(buffer.offset + offset, size);
        let uav = raw_buffer_uav(buffer.offset + offset, size);
        // Shaders write nothing in shared upload memory: an empty view.
        let written = (buffer.home == Home::Free).then(|| buffer.raw.get());
        // SAFETY: a range of a live buffer, two descriptors of ours; a view
        // of no resource with a description is a null one.
        unsafe {
            self.raw.CreateShaderResourceView(
                buffer.raw.get(),
                Some(&raw const srv),
                self.views.cpu(view),
            );
            self.raw.CreateUnorderedAccessView(
                written,
                None,
                Some(&raw const uav),
                self.views.cpu(view + 1),
            );
        }
    }

    fn write_texels(&self, texels: &TexelView, view: u32) {
        let bytes = u64::from(texels.format.bytes());
        let buffer = &texels.buffer;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: convert::format(texels.format).map_or(DXGI_FORMAT_UNKNOWN, convert::dxgi),
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: buffer.offset / bytes,
                    NumElements: u32::try_from(buffer.size / bytes).unwrap_or(u32::MAX),
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        // SAFETY: a live buffer's whole texels, a descriptor of ours.
        unsafe {
            self.raw.CreateShaderResourceView(
                buffer.raw.get(),
                Some(&raw const desc),
                self.views.cpu(view),
            );
        }
    }

    /// Files a swap chain's buffer as a texture; it goes with
    /// [`forget`](Self::forget).
    pub(crate) fn adopt_texture(
        &self,
        raw: ID3D12Resource,
        format: Format,
        view: u32,
        extent: Extent,
    ) -> Texture {
        let handle = Raw::of(&raw);
        let id = self
            .registry
            .insert(Kind::Texture, raw.into_raw() as u64, 0, 0);
        if !self.paths.enhanced {
            // As the display hands it over.
            lock(&self.states).insert(id, D3D12_RESOURCE_STATE_PRESENT.0.cast_unsigned());
        }
        Texture {
            raw: handle,
            id,
            format,
            block: None,
            extent,
            mips: 1,
            layers: 1,
            dimension: Dimension::D2,
            usage: TextureUsage::COLOR_TARGET | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view,
            drawable: true,
        }
    }
}
