//! Making buffers, texel views, samplers, sets and targets.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

use majestix_core::Id;
use majestix_core::backend::{Resource, View};
use majestix_core::desc::{
    BindingKind, BufferDesc, BufferUsage, Class, Extent, Format, LayoutEntry, Memory, SamplerDesc,
    TextureUsage,
};
use windows::Win32::Graphics::Direct3D::{
    D3D11_SRV_DIMENSION_BUFFER, D3D11_SRV_DIMENSION_BUFFEREX,
};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

use super::{Device, Shared};
use crate::Direct3D11;
use crate::convert;
use crate::error::{Error, Result};
use crate::handle::{
    BindSet, Buffer, BufferData, Held, Home, Kind, Sampler, SetData, Target, TargetData, TexelData,
    TexelView,
};
use crate::memory::Host;
use crate::memory::constants::STEP;

/// The most a uniform range covers.
const CONSTANTS: u64 = 64 << 10;
/// Raw buffer views start at multiples of it.
const RAW_ALIGNMENT: u64 = 16;

/// `size` bytes at `offset` lie in `buffer`.
fn inside(buffer: &Buffer, offset: u64, size: u64) -> bool {
    size > 0
        && offset
            .checked_add(size)
            .is_some_and(|end| end <= buffer.size)
}

/// What a buffer's Direct3D one is for, if there is one.
fn binds(usage: BufferUsage, home: Home) -> (D3D11_BIND_FLAG, i32) {
    let mut bind = D3D11_BIND_FLAG(0);
    let mut misc = 0;
    if usage.contains(BufferUsage::VERTEX) {
        bind |= D3D11_BIND_VERTEX_BUFFER;
    }
    if usage.contains(BufferUsage::INDEX) {
        bind |= D3D11_BIND_INDEX_BUFFER;
    }
    if usage.contains(BufferUsage::TEXEL) {
        bind |= D3D11_BIND_SHADER_RESOURCE;
    }
    if usage.contains(BufferUsage::STORAGE) {
        bind |= D3D11_BIND_SHADER_RESOURCE;
        misc |= D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0;
        if home == Home::Device {
            bind |= D3D11_BIND_UNORDERED_ACCESS;
        }
    }
    if usage.contains(BufferUsage::INDIRECT) && home == Home::Device {
        misc |= D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS.0;
    }
    (bind, misc)
}

impl Shared {
    /// Boxes `data` and files it as a live handle's.
    pub fn file<T>(&self, kind: Kind, data: T) -> (Id, NonNull<T>) {
        let data = NonNull::from(Box::leak(Box::new(data)));
        let raw = data.as_ptr().expose_provenance() as u64;
        (self.registry.insert(kind, raw, 0, 0), data)
    }

    pub fn raw_buffer(&self, desc: &D3D11_BUFFER_DESC) -> Result<ID3D11Buffer> {
        self.buffer_with(desc, None)
    }

    /// A buffer that holds `bytes` for good.
    pub fn fixed_buffer(&self, bytes: &[u8], bind: D3D11_BIND_FLAG) -> Result<ID3D11Buffer> {
        self.buffer_with(
            &D3D11_BUFFER_DESC {
                ByteWidth: u32::try_from(bytes.len()).map_err(|_| Error::OutOfMemory)?,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: bind.0.cast_unsigned(),
                ..Default::default()
            },
            Some(bytes),
        )
    }

    fn buffer_with(&self, desc: &D3D11_BUFFER_DESC, bytes: Option<&[u8]>) -> Result<ID3D11Buffer> {
        let data = bytes.map(|b| D3D11_SUBRESOURCE_DATA {
            pSysMem: b.as_ptr().cast(),
            ..Default::default()
        });
        let mut raw = None;
        // SAFETY: a complete description; the bytes, if any, are as many
        // as it says and copied by the call.
        self.run("CreateBuffer", unsafe {
            self.raw.CreateBuffer(
                &raw const *desc,
                data.as_ref().map(std::ptr::from_ref),
                Some(&raw mut raw),
            )
        })?;
        raw.ok_or(Error::OutOfMemory)
    }

    pub fn make_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        const COPIES: BufferUsage = BufferUsage::COPY_SRC.with(BufferUsage::COPY_DST);
        self.alive()?;
        if desc.size == 0 {
            return Err(Error::Invalid("an empty buffer"));
        }
        let home = match desc.memory {
            Memory::Device | Memory::DeviceMapped => Home::Device,
            Memory::Upload => Home::Upload,
            Memory::Readback => Home::Readback,
        };
        let usage = desc.usage;
        // A constant buffer is nothing else besides.
        let uniform = usage.contains(BufferUsage::UNIFORM);
        let alone = uniform && BufferUsage::UNIFORM.with(COPIES).contains(usage);
        let constants = alone && self.paths.constants && home != Home::Readback;
        let step = if constants { STEP.into() } else { 16 };
        let size = desc
            .size
            .checked_next_multiple_of(step)
            .ok_or(Error::OutOfMemory)?;
        let (mut bind, misc) = binds(usage, home);
        if constants {
            bind = D3D11_BIND_CONSTANT_BUFFER;
        }
        let read = bind.contains(D3D11_BIND_SHADER_RESOURCE);
        let in_place = constants || !read || self.paths.reads_in_place;
        let raw = match home {
            Home::Device => true,
            Home::Upload => bind.0 != 0,
            Home::Readback => false,
        };
        let raw = raw
            .then(|| {
                let dynamic = home == Home::Upload;
                self.raw_buffer(&D3D11_BUFFER_DESC {
                    ByteWidth: u32::try_from(size).map_err(|_| Error::OutOfMemory)?,
                    Usage: if dynamic {
                        D3D11_USAGE_DYNAMIC
                    } else {
                        D3D11_USAGE_DEFAULT
                    },
                    BindFlags: bind.0.cast_unsigned(),
                    CPUAccessFlags: if dynamic {
                        D3D11_CPU_ACCESS_WRITE.0.cast_unsigned()
                    } else {
                        0
                    },
                    MiscFlags: misc.cast_unsigned(),
                    StructureByteStride: 0,
                })
            })
            .transpose()?;
        let host = match home {
            Home::Device => false,
            Home::Readback => true,
            Home::Upload => {
                raw.is_none()
                    || !in_place
                    || uniform && !constants
                    || usage.contains(BufferUsage::COPY_SRC)
                    || usage.contains(BufferUsage::INDIRECT)
            }
        };
        let (id, data) = self.file(
            Kind::Buffer,
            BufferData {
                raw,
                host: host.then(|| Host::new(size)).transpose()?,
                home,
                size,
                constants,
                in_place,
                writes: Cell::new(0),
                parts: RefCell::default(),
            },
        );
        Ok(Buffer {
            id,
            data,
            size: desc.size,
            usage,
        })
    }

    fn buffer_read(
        &self,
        buffer: &Buffer,
        desc: &D3D11_SHADER_RESOURCE_VIEW_DESC,
    ) -> Result<ID3D11ShaderResourceView> {
        const UNREAD: Error = Error::Invalid("a buffer shaders don't read");
        let raw = buffer.data().raw.as_ref().ok_or(UNREAD)?;
        let mut view = None;
        // SAFETY: a range of a live buffer (checked by the callers).
        self.run("CreateShaderResourceView", unsafe {
            self.raw
                .CreateShaderResourceView(raw, Some(&raw const *desc), Some(&raw mut view))
        })?;
        view.ok_or(Error::OutOfMemory)
    }

    fn storage(&self, buffer: Buffer, offset: u64, size: u64) -> Result<Held> {
        if !buffer.usage.contains(BufferUsage::STORAGE)
            || !inside(&buffer, offset, size)
            || !offset.is_multiple_of(RAW_ALIGNMENT)
        {
            return Err(Error::Invalid(
                "a storage range past its buffer, off 16-byte steps or without STORAGE",
            ));
        }
        let first = u32::try_from(offset / 4).map_err(|_| Error::OutOfMemory)?;
        let count = u32::try_from(size.div_ceil(4)).map_err(|_| Error::OutOfMemory)?;
        let read = self.buffer_read(
            &buffer,
            &D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    BufferEx: D3D11_BUFFEREX_SRV {
                        FirstElement: first,
                        NumElements: count,
                        Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0.cast_unsigned(),
                    },
                },
            },
        )?;
        let write = if buffer.data().home == Home::Device {
            Some(self.raw_write(&buffer, first, count)?)
        } else {
            None
        };
        Ok(Held::Storage {
            buffer,
            read,
            write,
        })
    }

    /// `count` words from word `first` of a storage buffer, to write.
    pub fn raw_write(
        &self,
        buffer: &Buffer,
        first: u32,
        count: u32,
    ) -> Result<ID3D11UnorderedAccessView> {
        let raw = buffer.data().raw.as_ref().ok_or(Error::Stale)?;
        let desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D11_BUFFER_UAV {
                    FirstElement: first,
                    NumElements: count,
                    Flags: D3D11_BUFFER_UAV_FLAG_RAW.0.cast_unsigned(),
                },
            },
        };
        let mut view = None;
        // SAFETY: a range of a live buffer made for it.
        self.run("CreateUnorderedAccessView", unsafe {
            self.raw
                .CreateUnorderedAccessView(raw, Some(&raw const desc), Some(&raw mut view))
        })?;
        view.ok_or(Error::OutOfMemory)
    }

    /// `resource` as `kind` of a set; `dynamics` counts the dynamic ones.
    fn held(
        &self,
        kind: BindingKind,
        resource: Resource<Direct3D11>,
        dynamics: &mut usize,
    ) -> Result<Held> {
        match (kind, resource) {
            (
                BindingKind::Uniform,
                Resource::Uniform {
                    buffer,
                    offset,
                    size,
                },
            ) => {
                if !buffer.usage.contains(BufferUsage::UNIFORM)
                    || !inside(&buffer, offset, size)
                    || !offset.is_multiple_of(STEP.into())
                    || size > CONSTANTS
                {
                    return Err(Error::Invalid(
                        "a uniform range past its buffer or 64 KiB, off 256-byte steps or \
                         without UNIFORM",
                    ));
                }
                Ok(Held::Uniform {
                    buffer,
                    offset,
                    size,
                    dynamic: None,
                })
            }
            (BindingKind::UniformDynamic, Resource::UniformDynamic { buffer, size }) => {
                if !buffer.usage.contains(BufferUsage::UNIFORM)
                    || size > CONSTANTS
                    || !inside(&buffer, 0, size)
                {
                    return Err(Error::Invalid(
                        "a uniform range past its buffer or 64 KiB, or without UNIFORM",
                    ));
                }
                let dynamic = Some(*dynamics);
                *dynamics += 1;
                Ok(Held::Uniform {
                    buffer,
                    offset: 0,
                    size,
                    dynamic,
                })
            }
            (
                BindingKind::Storage,
                Resource::Storage {
                    buffer,
                    offset,
                    size,
                },
            ) => self.storage(buffer, offset, size),
            (BindingKind::SampledTexture, Resource::Sampled { texture, sampler }) => {
                let read = texture.data().read.clone();
                Ok(Held::Sampled {
                    texture,
                    read: read.ok_or(Error::Invalid("a sampled texture without SAMPLED"))?,
                    sampler: sampler.data().clone(),
                })
            }
            (BindingKind::TexelBuffer, Resource::Texels(view)) => Ok(Held::Texels {
                buffer: view.buffer,
                read: view.data().read.clone(),
            }),
            (BindingKind::StorageTexture, Resource::Image { texture, mip }) => {
                if !texture.usage.contains(TextureUsage::STORAGE) || mip >= texture.mips {
                    return Err(Error::Invalid("a storage image without STORAGE or its mip"));
                }
                Ok(Held::Image {
                    texture,
                    write: self.write_part(&texture, mip)?,
                })
            }
            _ => Err(Error::Invalid(
                "a resource of another kind than its layout says",
            )),
        }
    }
}

impl Device {
    pub(crate) fn make_texel_view(&self, buffer: Buffer, format: Format) -> Result<TexelView> {
        let s = &*self.shared;
        s.alive()?;
        s.try_check(buffer.id)?;
        if !buffer.usage.contains(BufferUsage::TEXEL) {
            return Err(Error::Invalid("a texel view of a buffer without TEXEL"));
        }
        let dxgi = convert::format(format).ok_or(Error::Invalid("a format Direct3D lacks"))?;
        let count = buffer.size / u64::from(format.bytes());
        let read = s.buffer_read(
            &buffer,
            &D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: convert::dxgi(dxgi),
                ViewDimension: D3D11_SRV_DIMENSION_BUFFER,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D11_BUFFER_SRV {
                        Anonymous1: D3D11_BUFFER_SRV_0 { FirstElement: 0 },
                        Anonymous2: D3D11_BUFFER_SRV_1 {
                            NumElements: u32::try_from(count).unwrap_or(u32::MAX),
                        },
                    },
                },
            },
        )?;
        let (id, data) = s.file(Kind::TexelView, TexelData { read });
        s.depend(id, &[buffer.id]);
        Ok(TexelView { id, data, buffer })
    }

    pub(crate) fn make_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let s = &*self.shared;
        s.alive()?;
        let desc = convert::sampler(desc);
        let mut raw = None;
        // SAFETY: a complete description.
        s.run("CreateSamplerState", unsafe {
            s.raw
                .CreateSamplerState(&raw const desc, Some(&raw mut raw))
        })?;
        let (id, data) = s.file(Kind::Sampler, raw.ok_or(Error::OutOfMemory)?);
        Ok(Sampler { id, data })
    }

    pub(crate) fn make_target(
        &self,
        colors: &[View<Direct3D11>],
        depth: Option<View<Direct3D11>>,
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
        if colors.len() > 8 {
            return Err(Error::Invalid("more than 8 colour attachments"));
        }
        let made = colors
            .iter()
            .map(|v| s.color_part(&v.texture, (v.mip, Some(v.layer))).map(Some))
            .collect::<Result<_>>()?;
        let below = depth
            .map(|v| s.depth_part(&v.texture, (v.mip, Some(v.layer))))
            .transpose()?;
        let (id, data) = s.file(
            Kind::Target,
            TargetData {
                colors: made,
                depth: below,
                stencil: depth.is_some_and(|v| has_stencil(v.texture.format)),
            },
        );
        let parents: Vec<Id> = views().map(|v| v.texture.id).collect();
        s.depend(id, &parents);
        Ok(Target { id, data, extent })
    }

    pub(crate) fn make_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource<Direct3D11>)],
    ) -> Result<BindSet> {
        let s = &*self.shared;
        s.alive()?;
        let mut layout: Box<[LayoutEntry]> = layout.into();
        layout.sort_by_key(|e| e.binding);
        let mut parents = Vec::new();
        let found = layout
            .iter()
            .map(|e| {
                let (_, r) =
                    resources
                        .iter()
                        .find(|(b, _)| *b == e.binding)
                        .ok_or(Error::Invalid(
                            "a set without one of its layout's resources",
                        ))?;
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
                Ok((e.kind, *r))
            })
            .collect::<Result<Vec<_>>>()?;
        parents.iter().try_for_each(|&p| s.try_check(p))?;
        let mut dynamics = 0;
        let entries = found
            .into_iter()
            .map(|(kind, r)| s.held(kind, r, &mut dynamics))
            .collect::<Result<_>>()?;
        let (id, data) = s.file(
            Kind::Set,
            SetData {
                layout,
                entries,
                dynamics,
            },
        );
        s.depend(id, &parents);
        Ok(BindSet { id, data })
    }
}

pub(crate) fn has_stencil(format: Format) -> bool {
    // 24 bits of depth come with stencil here.
    format.class() == Class::DepthStencil || format == Format::X8D24Unorm
}
