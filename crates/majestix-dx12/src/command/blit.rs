//! Scaled copies and mips, drawn: Direct3D 12 has no command for either.

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::Mutex;

use majestix_core::Dead;
use majestix_core::desc::{Access, Class, Dimension, Filter, Rect, Region, Viewport};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::Recording;
use super::barrier::Part;
use crate::convert;
use crate::device::{Shared, color_view, lock, texture_srv};
use crate::error::Result;
use crate::handle::{Kind, Texture};
use crate::root;

/// Which shader draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Read {
    Linear,
    Float,
    Uint,
    Sint,
}

impl Read {
    const fn code(self) -> &'static [u8] {
        match self {
            Self::Linear => include_bytes!("../../shaders/linear.ps.dxil"),
            Self::Float => include_bytes!("../../shaders/float.ps.dxil"),
            Self::Uint => include_bytes!("../../shaders/uint.ps.dxil"),
            Self::Sint => include_bytes!("../../shaders/sint.ps.dxil"),
        }
    }
}

const VERTEX: &[u8] = include_bytes!("../../shaders/blit.vs.dxil");
/// `blit.hlsl`'s constants, in words.
const CONSTANTS: u32 = 8;

/// The pipelines that blit, by target format, made at first use.
#[derive(Default)]
pub(crate) struct Pipelines {
    root: Mutex<Option<ID3D12RootSignature>>,
    made: Mutex<HashMap<(u32, Read), ID3D12PipelineState>>,
}

const fn parameter(
    ty: D3D12_ROOT_PARAMETER_TYPE,
    value: D3D12_ROOT_PARAMETER1_0,
) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: ty,
        Anonymous: value,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

impl Shared {
    fn blit_root(&self) -> Result<ID3D12RootSignature> {
        let mut root = lock(&self.blits.root);
        if let Some(root) = &*root {
            return Ok(root.clone());
        }
        let source = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            ..Default::default()
        };
        let parameters = [
            parameter(
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: CONSTANTS,
                    },
                },
            ),
            parameter(
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &raw const source,
                    },
                },
            ),
        ];
        let smooth = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: D3D12_FLOAT32_MAX,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let made = root::create(
            &self.raw,
            &parameters,
            &[smooth],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        )?;
        *root = Some(made.clone());
        Ok(made)
    }

    fn blit_pipeline(
        &self,
        root: &ID3D12RootSignature,
        format: u32,
        read: Read,
    ) -> Result<ID3D12PipelineState> {
        let mut made = lock(&self.blits.made);
        if let Some(found) = made.get(&(format, read)) {
            return Ok(found.clone());
        }
        let code = |bytes: &'static [u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask =
            D3D12_COLOR_WRITE_ENABLE_ALL.0.to_le_bytes()[0];
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = convert::dxgi(format);
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: an interface option is laid out as its pointer; never
            // dropped, so the reference stays the caller's.
            pRootSignature: unsafe {
                std::mem::transmute_copy::<
                    ID3D12RootSignature,
                    ManuallyDrop<Option<ID3D12RootSignature>>,
                >(root)
            },
            VS: code(VERTEX),
            PS: code(read.code()),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: targets,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        // SAFETY: a complete description.
        let new: ID3D12PipelineState = self.run("a blit's pipeline", unsafe {
            self.raw.CreateGraphicsPipelineState(&raw const desc)
        })?;
        made.insert((format, read), new.clone());
        Ok(new)
    }
}

const fn float(v: u32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "texture sides are far below 2^24"
    )]
    {
        v as f32
    }
}

impl Recording<'_> {
    /// Copies in [`Access::COPY_READ`] and [`Access::COPY_WRITE`].
    pub(super) fn blit(
        &mut self,
        src: &Texture,
        from: Region,
        dst: &Texture,
        to: Region,
        filter: Filter,
    ) {
        let source = Part::Mip {
            mip: from.mip,
            layer: from.layer,
        };
        let target = Part::Mip {
            mip: to.mip,
            layer: to.layer,
        };
        self.part(src, source, Access::COPY_READ, Access::SAMPLED_READ);
        self.part(dst, target, Access::COPY_WRITE, Access::COLOR_WRITE);
        self.draw_over(src, from, dst, to, filter);
        self.part(src, source, Access::SAMPLED_READ, Access::COPY_READ);
        self.part(dst, target, Access::COLOR_WRITE, Access::COPY_WRITE);
    }

    /// Draws `from` of `src`, being sampled, over `to` of `dst`, being
    /// drawn into.
    fn draw_over(&mut self, src: &Texture, from: Region, dst: &Texture, to: Region, f: Filter) {
        assert!(
            src.dimension != Dimension::D3 && dst.dimension != Dimension::D3,
            "blits of 3D textures"
        );
        let read = match (dst.format.class(), f) {
            (Class::Uint, _) => Read::Uint,
            (Class::Sint, _) => Read::Sint,
            (Class::Float, Filter::Nearest) => Read::Float,
            (Class::Float, Filter::Linear) => Read::Linear,
            _ => panic!("a blit of depth"),
        };
        assert!(
            src.format.class() == dst.format.class() && dst.drawable,
            "a blit from {:?} into {:?}",
            src.format,
            dst.format
        );
        let made = self
            .s
            .blit_root()
            .and_then(|root| Ok((self.s.blit_pipeline(&root, dst.view, read)?, root)));
        let views = self.s.views.take(1);
        let ((pipeline, root), range) = match (made, views) {
            (Ok(made), Ok(range)) => (made, range),
            (Err(e), views) => {
                if let Ok(range) = views {
                    self.s.views.give(range);
                }
                self.failed.get_or_insert(e);
                return;
            }
            (_, Err(e)) => {
                self.failed.get_or_insert(e);
                return;
            }
        };
        let view = texture_srv(src, Some((from.mip, from.layer)));
        // SAFETY: a live texture, a descriptor of ours, given back once
        // this recording has run.
        unsafe {
            self.s.raw.CreateShaderResourceView(
                src.raw.get(),
                Some(&raw const view),
                self.s.views.cpu(range.offset),
            );
        }
        self.s.file(Dead {
            kind: Kind::Views,
            raw: range.offset.into(),
            owner: range.len.into(),
            offset: 0,
        });
        let size = src.extent.mip(from.mip);
        let constants = [
            float(from.x),
            float(from.y),
            float(from.extent.width) / float(to.extent.width),
            float(from.extent.height) / float(to.extent.height),
            float(to.x),
            float(to.y),
            1.0 / float(size.width),
            1.0 / float(size.height),
        ];
        self.viewport(&Viewport {
            x: float(to.x),
            y: float(to.y),
            ..Viewport::whole(to.extent.width, to.extent.height)
        });
        self.scissor(&Rect {
            x: to.x.cast_signed(),
            y: to.y.cast_signed(),
            width: to.extent.width,
            height: to.extent.height,
        });
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.s.views.gpu(range.offset),
        };
        let desc = color_view(dst, to.mip, Some(to.layer));
        self.with_color_view(dst, &desc, |rec, view| {
            let list = &rec.list;
            // SAFETY: a pipeline with its root signature and all it reads.
            unsafe {
                list.OMSetRenderTargets(1, Some(&raw const view), false, None);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
                list.SetGraphicsRootDescriptorTable(1, table);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(3, 1, 0, 0);
            }
        });
        self.forget_bindings();
    }

    /// Mips `1..` of `t` from mip 0; all come from `before` and leave for
    /// `after`.
    pub(super) fn mips(&mut self, t: &Texture, before: Access, after: Access) {
        self.s.check(t.id, "texture");
        let filter = if self.s.formats.filters(t.format) {
            Filter::Linear
        } else {
            Filter::Nearest
        };
        let every = |mip| (0..t.layers).map(move |layer| Part::Mip { mip, layer });
        // Into a state each mip leaves one by one.
        self.part(t, Part::Whole, before, Access::SAMPLED_READ);
        for mip in 1..t.mips {
            for part in every(mip) {
                self.part(t, part, Access::SAMPLED_READ, Access::COLOR_WRITE);
            }
            for layer in 0..t.layers {
                let at = |mip| Region {
                    mip,
                    layer,
                    ..Region::whole(t.extent.mip(mip))
                };
                self.draw_over(t, at(mip - 1), t, at(mip), filter);
            }
            for part in every(mip) {
                self.part(t, part, Access::COLOR_WRITE, Access::SAMPLED_READ);
            }
        }
        self.part(t, Part::Whole, Access::SAMPLED_READ, after);
    }
}
