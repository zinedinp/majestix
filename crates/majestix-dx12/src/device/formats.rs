//! What each format can do on the device, asked once.

use majestix_core::backend::Features;
use majestix_core::desc::{BlockFormat, Class, Family, Filter, Format, TextureUsage};
use numerobis::directx::FeatureLevel;
use numerobis::directx::modern::{Capability, Plan, format as dxgi_facts};
use windows::Win32::Graphics::Direct3D12::*;

use crate::convert;

/// `D3D12_FEATURE_DATA_FORMAT_SUPPORT`'s answer.
#[derive(Debug, Clone, Copy, Default)]
struct Support {
    /// The `DXGI_FORMAT`; 0 where Direct3D has none.
    dxgi: u32,
    /// Of the format itself.
    one: i32,
    two: i32,
    /// Of what shaders read it as: a depth format's colour one.
    read: i32,
}

pub(crate) struct Table {
    formats: Vec<Support>,
    blocks: Vec<bool>,
}

fn ask(device: &ID3D12Device, dxgi: u32) -> (i32, i32) {
    let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: convert::dxgi(dxgi),
        ..Default::default()
    };
    let size = u32::try_from(size_of_val(&data)).expect("a small struct");
    // SAFETY: the struct this feature takes.
    let known = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut data).cast(), size)
    };
    if known.is_ok() {
        (data.Support1.0, data.Support2.0)
    } else {
        (0, 0)
    }
}

const fn has(have: i32, all: i32) -> bool {
    have & all == all
}

impl Table {
    pub fn new(device: &ID3D12Device, typed_loads: bool) -> Self {
        let formats = Format::ALL
            .iter()
            .map(|&f| {
                let Some(dxgi) = convert::format(f) else {
                    return Support::default();
                };
                let (one, mut two) = ask(device, dxgi);
                if !typed_loads {
                    two &= !D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0;
                }
                let read =
                    dxgi_facts::depth(dxgi).map_or(one, |depth| ask(device, depth.sampled).0);
                Support {
                    dxgi,
                    one,
                    two,
                    read,
                }
            })
            .collect();
        let blocks = BlockFormat::ALL
            .iter()
            .map(|&f| {
                convert::block(f).is_some_and(|dxgi| {
                    let need =
                        D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0;
                    has(ask(device, dxgi).0, need)
                })
            })
            .collect();
        Self { formats, blocks }
    }

    fn of(&self, format: Format) -> Support {
        Format::ALL
            .iter()
            .position(|&f| f == format)
            .map_or(Support::default(), |i| self.formats[i])
    }

    pub fn supports(&self, format: Format, usage: TextureUsage) -> bool {
        let s = self.of(format);
        if s.dxgi == 0 || !has(s.one, D3D12_FORMAT_SUPPORT1_TEXTURE2D.0) {
            return false;
        }
        let needs = |u: TextureUsage, have: i32, bit: D3D12_FORMAT_SUPPORT1| {
            !usage.contains(u) || has(have, bit.0)
        };
        needs(
            TextureUsage::SAMPLED,
            s.read,
            // Integers are only fetched.
            if format.is_integer() {
                D3D12_FORMAT_SUPPORT1_SHADER_LOAD
            } else {
                D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
            },
        ) && needs(
            TextureUsage::COLOR_TARGET,
            s.one,
            D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
        ) && needs(
            TextureUsage::DEPTH_TARGET,
            s.one,
            D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
        ) && (!usage.contains(TextureUsage::STORAGE)
            || has(s.one, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0)
                && has(s.two, D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0))
    }

    /// Render target views can be made of it.
    pub fn drawable(&self, format: Format) -> bool {
        has(self.of(format).one, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0)
    }

    pub fn filters(&self, format: Format) -> bool {
        // Integers have the bit nowhere.
        has(self.of(format).read, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0) && !format.is_integer()
    }

    pub fn blends(&self, format: Format) -> bool {
        has(self.of(format).one, D3D12_FORMAT_SUPPORT1_BLENDABLE.0)
    }

    /// Blits draw: a colour the shader reads and the output takes.
    pub fn blits(&self, format: Format, filter: Filter) -> bool {
        let class = format.class();
        !matches!(class, Class::Depth | Class::DepthStencil)
            && self.drawable(format)
            && (filter == Filter::Nearest || self.filters(format))
    }

    pub fn block(&self, format: BlockFormat) -> bool {
        BlockFormat::ALL
            .iter()
            .position(|&f| f == format)
            .is_some_and(|i| self.blocks[i])
    }

    pub fn features(&self, plan: &Plan) -> Features {
        let mut f = Features::COMPUTE
            | Features::STORAGE_IN_VERTEX
            | Features::DRAW_INDIRECT
            | Features::MULTI_DRAW_INDIRECT
            | Features::INDIRECT_COUNT
            | Features::TEXEL_BUFFER
            | Features::STORAGE_TEXTURE
            | Features::DEPTH_ZERO_TO_ONE
            | Features::STORES_IN_FRAGMENT
            | Features::STORAGE_TEXTURE_WRITE_WITHOUT_FORMAT
            | Features::STORAGE_TEXTURE_EXTENDED_FORMATS;
        // Feature level 11_0 writes from pixel and compute shaders alone.
        if plan.level.raw() > FeatureLevel::L11_0.raw() {
            f |= Features::STORES_IN_VERTEX;
        }
        if plan.has(Capability::TypedUavLoads) {
            f |= Features::STORAGE_TEXTURE_READ_WITHOUT_FORMAT;
        }
        let all = |family: Family| {
            BlockFormat::ALL
                .iter()
                .zip(&self.blocks)
                .filter(|(b, _)| b.family() == family)
                .all(|(_, &ok)| ok)
        };
        if all(Family::Bc) {
            f |= Features::TEXTURE_BC;
        }
        f
    }
}
