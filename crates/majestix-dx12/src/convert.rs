//! `majestix-core`'s descriptions as Direct3D 12 values.

use majestix_core::desc::{
    AddressMode, Blend, BlendComponent, BlendOp, BlockFormat, ColorTarget, Compare, Cull, Factor,
    Filter, Format, IndexType, SamplerDesc, Topology,
};
use numerobis::directx::vulkan::format::from_vk;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
    D3D_PRIMITIVE_TOPOLOGY_POINTLIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLEFAN,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT,
};

/// `format`'s `DXGI_FORMAT`; `None` where Direct3D has none (24-bit RGB).
pub(crate) fn format(format: Format) -> Option<u32> {
    // 24 bits of depth come with stencil here.
    let format = match format {
        Format::X8D24Unorm => Format::D24UnormS8Uint,
        f => f,
    };
    from_vk(format.vk_code())
}

pub(crate) fn block(format: BlockFormat) -> Option<u32> {
    from_vk(format.vk_code())
}

pub(crate) const fn dxgi(format: u32) -> DXGI_FORMAT {
    DXGI_FORMAT(format.cast_signed())
}

pub(crate) const fn topology(t: Topology) -> D3D_PRIMITIVE_TOPOLOGY {
    match t {
        Topology::PointList => D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
        Topology::LineList => D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        Topology::LineStrip => D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        Topology::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        Topology::TriangleStrip => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        Topology::TriangleFan => D3D_PRIMITIVE_TOPOLOGY_TRIANGLEFAN,
    }
}

pub(crate) const fn topology_type(t: Topology) -> D3D12_PRIMITIVE_TOPOLOGY_TYPE {
    match t {
        Topology::PointList => D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
        Topology::LineList | Topology::LineStrip => D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
        _ => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    }
}

pub(crate) const fn cull(c: Cull) -> D3D12_CULL_MODE {
    match c {
        Cull::None => D3D12_CULL_MODE_NONE,
        Cull::Front => D3D12_CULL_MODE_FRONT,
        Cull::Back => D3D12_CULL_MODE_BACK,
    }
}

pub(crate) const fn compare(c: Compare) -> D3D12_COMPARISON_FUNC {
    match c {
        Compare::Never => D3D12_COMPARISON_FUNC_NEVER,
        Compare::Less => D3D12_COMPARISON_FUNC_LESS,
        Compare::Equal => D3D12_COMPARISON_FUNC_EQUAL,
        Compare::LessOrEqual => D3D12_COMPARISON_FUNC_LESS_EQUAL,
        Compare::Greater => D3D12_COMPARISON_FUNC_GREATER,
        Compare::NotEqual => D3D12_COMPARISON_FUNC_NOT_EQUAL,
        Compare::GreaterOrEqual => D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        Compare::Always => D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

const fn factor(f: Factor) -> D3D12_BLEND {
    match f {
        Factor::Zero => D3D12_BLEND_ZERO,
        Factor::One => D3D12_BLEND_ONE,
        Factor::SrcColor => D3D12_BLEND_SRC_COLOR,
        Factor::OneMinusSrcColor => D3D12_BLEND_INV_SRC_COLOR,
        Factor::DstColor => D3D12_BLEND_DEST_COLOR,
        Factor::OneMinusDstColor => D3D12_BLEND_INV_DEST_COLOR,
        Factor::SrcAlpha => D3D12_BLEND_SRC_ALPHA,
        Factor::OneMinusSrcAlpha => D3D12_BLEND_INV_SRC_ALPHA,
        Factor::DstAlpha => D3D12_BLEND_DEST_ALPHA,
        Factor::OneMinusDstAlpha => D3D12_BLEND_INV_DEST_ALPHA,
        Factor::ConstantColor => D3D12_BLEND_BLEND_FACTOR,
        Factor::OneMinusConstantColor => D3D12_BLEND_INV_BLEND_FACTOR,
        Factor::SrcAlphaSaturate => D3D12_BLEND_SRC_ALPHA_SAT,
    }
}

/// The alpha blend's factor: Direct3D takes no colour there, whose alpha is
/// what the others read.
const fn alpha_factor(f: Factor) -> D3D12_BLEND {
    factor(match f {
        Factor::SrcColor => Factor::SrcAlpha,
        Factor::OneMinusSrcColor => Factor::OneMinusSrcAlpha,
        Factor::DstColor => Factor::DstAlpha,
        Factor::OneMinusDstColor => Factor::OneMinusDstAlpha,
        Factor::SrcAlphaSaturate => Factor::One,
        f => f,
    })
}

const fn blend_op(op: BlendOp) -> D3D12_BLEND_OP {
    match op {
        BlendOp::Add => D3D12_BLEND_OP_ADD,
        BlendOp::Subtract => D3D12_BLEND_OP_SUBTRACT,
        BlendOp::ReverseSubtract => D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOp::Min => D3D12_BLEND_OP_MIN,
        BlendOp::Max => D3D12_BLEND_OP_MAX,
    }
}

pub(crate) fn blend(target: &ColorTarget) -> D3D12_RENDER_TARGET_BLEND_DESC {
    const KEEP: BlendComponent = BlendComponent {
        src: Factor::One,
        dst: Factor::Zero,
        op: BlendOp::Add,
    };
    let Blend { color, alpha } = target.blend.unwrap_or(Blend {
        color: KEEP,
        alpha: KEEP,
    });
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: target.blend.is_some().into(),
        LogicOpEnable: false.into(),
        SrcBlend: factor(color.src),
        DestBlend: factor(color.dst),
        BlendOp: blend_op(color.op),
        SrcBlendAlpha: alpha_factor(alpha.src),
        DestBlendAlpha: alpha_factor(alpha.dst),
        BlendOpAlpha: blend_op(alpha.op),
        LogicOp: D3D12_LOGIC_OP_NOOP,
        // The same bits: red 1 to alpha 8.
        RenderTargetWriteMask: target.mask.bits().to_le_bytes()[0],
    }
}

pub(crate) const fn index_format(ty: IndexType) -> DXGI_FORMAT {
    match ty {
        IndexType::U16 => DXGI_FORMAT_R16_UINT,
        IndexType::U32 => DXGI_FORMAT_R32_UINT,
    }
}

const fn address(mode: AddressMode) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        AddressMode::Repeat => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressMode::MirroredRepeat => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        AddressMode::ClampToEdge => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressMode::ClampToBorder => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
    }
}

pub(crate) fn sampler(desc: &SamplerDesc) -> D3D12_SAMPLER_DESC {
    // `D3D12_ENCODE_BASIC_FILTER`: linear bits for mip, mag and min, the
    // reduction above them.
    let bit = |f: Filter, at: i32| i32::from(f == Filter::Linear) << at;
    let mut filter = bit(desc.mipmap, 0) | bit(desc.mag, 2) | bit(desc.min, 4);
    if desc.anisotropy.is_some() {
        filter = D3D12_FILTER_ANISOTROPIC.0;
    }
    if desc.compare.is_some() {
        filter |= D3D12_FILTER_REDUCTION_TYPE_COMPARISON.0 << 7;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 1..=16"
    )]
    let anisotropy = desc.anisotropy.unwrap_or(1.0).clamp(1.0, 16.0) as u32;
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(filter),
        AddressU: address(desc.address[0]),
        AddressV: address(desc.address[1]),
        AddressW: address(desc.address[2]),
        MipLODBias: 0.0,
        MaxAnisotropy: anisotropy,
        ComparisonFunc: desc.compare.map_or(D3D12_COMPARISON_FUNC_NEVER, compare),
        // Transparent black, Vulkan's default.
        BorderColor: [0.0; 4],
        MinLOD: desc.min_lod,
        MaxLOD: desc.max_lod,
    }
}
