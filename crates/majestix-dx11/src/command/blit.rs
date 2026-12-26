//! Scaled copies and mips, drawn: Direct3D 11 has no command for the first,
//! and one for the second that leaves out formats and views.

use majestix_core::desc::{Class, Dimension, Filter, Region, TextureUsage};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D11::*;

use super::Recording;
use crate::device::Shared;
use crate::error::{Error, Result};
use crate::handle::Texture;
use crate::memory::constants::User;

/// Which shader draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read {
    Linear,
    Float,
    Uint,
    Sint,
}

const VERTEX: &[u8] = include_bytes!("../../shaders/blit.vs.dxbc");
/// By [`Read`].
const PIXELS: [&[u8]; 4] = [
    include_bytes!("../../shaders/linear.ps.dxbc"),
    include_bytes!("../../shaders/float.ps.dxbc"),
    include_bytes!("../../shaders/uint.ps.dxbc"),
    include_bytes!("../../shaders/sint.ps.dxbc"),
];

/// What blits, made at first use.
pub(crate) struct Blits {
    vertex: ID3D11VertexShader,
    pixels: [Option<ID3D11PixelShader>; 4],
    smooth: ID3D11SamplerState,
}

impl Blits {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let of = || Error::of("a blit's pipeline");
        let desc = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            ComparisonFunc: D3D11_COMPARISON_NEVER,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        let (mut vertex, mut smooth) = (None, None);
        let mut pixels = [const { None }; 4];
        // SAFETY: shaders of ours, a complete description.
        unsafe {
            device
                .CreateVertexShader(VERTEX, None, Some(&raw mut vertex))
                .map_err(of())?;
            for (code, out) in PIXELS.iter().zip(&mut pixels) {
                device
                    .CreatePixelShader(code, None, Some(&raw mut *out))
                    .map_err(of())?;
            }
            device
                .CreateSamplerState(&raw const desc, Some(&raw mut smooth))
                .map_err(of())?;
        }
        Ok(Self {
            vertex: vertex.ok_or(Error::OutOfMemory)?,
            pixels,
            smooth: smooth.ok_or(Error::OutOfMemory)?,
        })
    }
}

impl Shared {
    fn blits(&self) -> Result<&Blits> {
        if self.blits.get().is_none() {
            let _ = self.blits.set(Blits::new(&self.raw)?);
        }
        self.blits.get().ok_or(Error::OutOfMemory)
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
    pub(super) fn blit(
        &mut self,
        src: &Texture,
        from: Region,
        dst: &Texture,
        to: Region,
        filter: Filter,
    ) {
        assert!(
            src.dimension != Dimension::D3 && dst.dimension != Dimension::D3,
            "blits of 3D textures"
        );
        let read = match (dst.format.class(), filter) {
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
        let drawn = self.draw_over(src, &from, dst, &to, read);
        self.went(drawn);
        Self::changed(dst);
    }

    fn draw_over(
        &mut self,
        src: &Texture,
        from: &Region,
        dst: &Texture,
        to: &Region,
        read: Read,
    ) -> Result<()> {
        self.own();
        let s = self.s;
        let blits = s.blits()?;
        let source = if src.data().read.is_none() && src.usage.contains(TextureUsage::COPY_SRC) {
            s.read_copy(src)?
        } else {
            s.read_part(src, from.mip, from.layer)?
        };
        let target = s.color_part(dst, (to.mip, Some(to.layer)))?;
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
        s.room();
        let (buffer, first, count) = s.small(User::Blit, numerobis::elem::as_bytes(&constants))?;
        let viewport = D3D11_VIEWPORT {
            TopLeftX: float(to.x),
            TopLeftY: float(to.y),
            Width: float(to.extent.width),
            Height: float(to.extent.height),
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        // Without states: no blending, depth or scissor.
        self.clear_context();
        let context = &s.context;
        let buffer = Some(buffer);
        // SAFETY: live objects; the blit's shaders and all they read.
        unsafe {
            context.OMSetRenderTargets(Some(&[Some(target)]), None);
            context.RSSetViewports(Some(&[viewport]));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&blits.vertex, None);
            context.PSSetShader(blits.pixels[read as usize].as_ref(), None);
            context.PSSetShaderResources(0, Some(&[Some(source)]));
            context.PSSetSamplers(0, Some(&[Some(blits.smooth.clone())]));
            match &s.context1 {
                Some(context) if count > 0 => context.PSSetConstantBuffers1(
                    0,
                    1,
                    Some(&raw const buffer),
                    Some(&raw const first),
                    Some(&raw const count),
                ),
                _ => context.PSSetConstantBuffers(0, Some(&[buffer])),
            }
            context.Draw(3, 0);
        }
        self.clear_context();
        Ok(())
    }

    /// Mips `1..` of `t` from mip 0.
    pub(super) fn mips(&mut self, t: &Texture) {
        self.s.check(t.id, "texture");
        let filter = if self.s.formats.filters(t.format) {
            Filter::Linear
        } else {
            Filter::Nearest
        };
        for mip in 1..t.mips {
            for layer in 0..t.layers {
                let at = |mip| Region {
                    mip,
                    layer,
                    ..Region::whole(t.extent.mip(mip))
                };
                self.blit(t, at(mip - 1), t, at(mip), filter);
            }
        }
    }
}
