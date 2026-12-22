//! `majestix-core`'s descriptions as Vulkan values.

use ash::vk;
use majestix_core::desc::{
    Access, AddressMode, BindingKind, BlendOp, BufferUsage, ColorMask, ColorTarget, Compare, Cull,
    Factor, Filter, FrontFace, IndexType, Memory, Rate, Rect, TextureUsage, Topology, Transition,
    Viewport,
};

use crate::memory::MemoryUse;
use crate::sync::Scope;

pub(crate) fn buffer_usage(u: BufferUsage) -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as V;
    let table = [
        (BufferUsage::VERTEX, V::VERTEX_BUFFER),
        (BufferUsage::INDEX, V::INDEX_BUFFER),
        (BufferUsage::UNIFORM, V::UNIFORM_BUFFER),
        (BufferUsage::STORAGE, V::STORAGE_BUFFER),
        (BufferUsage::INDIRECT, V::INDIRECT_BUFFER),
        (BufferUsage::TEXEL, V::UNIFORM_TEXEL_BUFFER),
        (BufferUsage::COPY_SRC, V::TRANSFER_SRC),
        (BufferUsage::COPY_DST, V::TRANSFER_DST),
    ];
    table
        .iter()
        .filter(|(n, _)| u.contains(*n))
        .fold(V::empty(), |acc, &(_, v)| acc | v)
}

pub(crate) fn texture_usage(u: TextureUsage) -> vk::ImageUsageFlags {
    use vk::ImageUsageFlags as V;
    let table = [
        (TextureUsage::SAMPLED, V::SAMPLED),
        (TextureUsage::COLOR_TARGET, V::COLOR_ATTACHMENT),
        (TextureUsage::DEPTH_TARGET, V::DEPTH_STENCIL_ATTACHMENT),
        (TextureUsage::STORAGE, V::STORAGE),
        (TextureUsage::COPY_SRC, V::TRANSFER_SRC),
        (TextureUsage::COPY_DST, V::TRANSFER_DST),
        (TextureUsage::TRANSIENT, V::TRANSIENT_ATTACHMENT),
    ];
    table
        .iter()
        .filter(|(n, _)| u.contains(*n))
        .fold(V::empty(), |acc, &(_, v)| acc | v)
}

/// What an image of `usage` is used as, back in neutral terms.
pub(crate) fn texture_usage_of(usage: vk::ImageUsageFlags) -> TextureUsage {
    use vk::ImageUsageFlags as V;
    let table = [
        (V::SAMPLED, TextureUsage::SAMPLED),
        (V::COLOR_ATTACHMENT, TextureUsage::COLOR_TARGET),
        (V::DEPTH_STENCIL_ATTACHMENT, TextureUsage::DEPTH_TARGET),
        (V::STORAGE, TextureUsage::STORAGE),
        (V::TRANSFER_SRC, TextureUsage::COPY_SRC),
        (V::TRANSFER_DST, TextureUsage::COPY_DST),
        (V::TRANSIENT_ATTACHMENT, TextureUsage::TRANSIENT),
    ];
    table
        .iter()
        .filter(|(v, _)| usage.contains(*v))
        .fold(TextureUsage::NONE, |acc, &(_, n)| acc | n)
}

pub(crate) const fn memory(m: Memory) -> MemoryUse {
    match m {
        Memory::Device => MemoryUse::Device,
        Memory::DeviceMapped => MemoryUse::DeviceMapped,
        Memory::Upload => MemoryUse::Upload,
        Memory::Readback => MemoryUse::Readback,
    }
}

pub(crate) const fn priority(p: majestix_core::desc::Priority) -> crate::Priority {
    match p {
        majestix_core::desc::Priority::Low => crate::Priority::Low,
        majestix_core::desc::Priority::Normal => crate::Priority::Normal,
        majestix_core::desc::Priority::High => crate::Priority::High,
    }
}

pub(crate) const fn topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
        Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
    }
}

#[must_use]
pub const fn cull(c: Cull) -> vk::CullModeFlags {
    match c {
        Cull::None => vk::CullModeFlags::NONE,
        Cull::Front => vk::CullModeFlags::FRONT,
        Cull::Back => vk::CullModeFlags::BACK,
    }
}

pub(crate) const fn front_face(f: FrontFace) -> vk::FrontFace {
    match f {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

#[must_use]
pub const fn compare(c: Compare) -> vk::CompareOp {
    match c {
        Compare::Never => vk::CompareOp::NEVER,
        Compare::Less => vk::CompareOp::LESS,
        Compare::Equal => vk::CompareOp::EQUAL,
        Compare::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        Compare::Greater => vk::CompareOp::GREATER,
        Compare::NotEqual => vk::CompareOp::NOT_EQUAL,
        Compare::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        Compare::Always => vk::CompareOp::ALWAYS,
    }
}

const fn factor(f: Factor) -> vk::BlendFactor {
    match f {
        Factor::Zero => vk::BlendFactor::ZERO,
        Factor::One => vk::BlendFactor::ONE,
        Factor::SrcColor => vk::BlendFactor::SRC_COLOR,
        Factor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        Factor::DstColor => vk::BlendFactor::DST_COLOR,
        Factor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        Factor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        Factor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        Factor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        Factor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        Factor::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
        Factor::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        Factor::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
    }
}

const fn blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

pub fn blend(target: &ColorTarget) -> vk::PipelineColorBlendAttachmentState {
    let m = target.mask;
    let mut mask = vk::ColorComponentFlags::empty();
    for (bit, flag) in [
        (ColorMask::R, vk::ColorComponentFlags::R),
        (ColorMask::G, vk::ColorComponentFlags::G),
        (ColorMask::B, vk::ColorComponentFlags::B),
        (ColorMask::A, vk::ColorComponentFlags::A),
    ] {
        if m.contains(bit) {
            mask |= flag;
        }
    }
    let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
    match target.blend {
        None => state,
        Some(b) => state
            .blend_enable(true)
            .src_color_blend_factor(factor(b.color.src))
            .dst_color_blend_factor(factor(b.color.dst))
            .color_blend_op(blend_op(b.color.op))
            .src_alpha_blend_factor(factor(b.alpha.src))
            .dst_alpha_blend_factor(factor(b.alpha.dst))
            .alpha_blend_op(blend_op(b.alpha.op)),
    }
}

pub(crate) const fn index_type(t: IndexType) -> vk::IndexType {
    match t {
        IndexType::U16 => vk::IndexType::UINT16,
        IndexType::U32 => vk::IndexType::UINT32,
    }
}

pub(crate) const fn rate(r: Rate) -> vk::VertexInputRate {
    match r {
        Rate::Vertex => vk::VertexInputRate::VERTEX,
        Rate::Instance => vk::VertexInputRate::INSTANCE,
    }
}

pub(crate) const fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

pub(crate) const fn mipmap_mode(f: Filter) -> vk::SamplerMipmapMode {
    match f {
        Filter::Nearest => vk::SamplerMipmapMode::NEAREST,
        Filter::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

pub(crate) const fn address(a: AddressMode) -> vk::SamplerAddressMode {
    match a {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

pub(crate) const fn descriptor_type(k: BindingKind) -> vk::DescriptorType {
    match k {
        BindingKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
        BindingKind::UniformDynamic => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        BindingKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
        BindingKind::SampledTexture => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        BindingKind::StorageTexture => vk::DescriptorType::STORAGE_IMAGE,
        BindingKind::TexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    }
}

pub(crate) fn viewport(v: &Viewport) -> vk::Viewport {
    vk::Viewport {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
        min_depth: v.min_depth,
        max_depth: v.max_depth,
    }
}

pub(crate) fn rect(r: &Rect) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: r.x, y: r.y },
        extent: vk::Extent2D {
            width: r.width,
            height: r.height,
        },
    }
}

/// The stages that run shaders the backend traits' resources reach.
const SHADERS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
);

/// The two sides of `t`. A first use (nothing before) waits in the stages
/// of what comes after, with no access to make visible: what a swapchain
/// image's acquire needs, as the submit waits for it in those stages
/// (colour output, transfer), and no wider.
pub(crate) fn scopes(t: Transition) -> (Scope, Scope) {
    let dst = scope(t.after);
    let src = if !t.before.is_empty() {
        scope(t.before)
    } else if dst.stages.is_empty() {
        Scope::new(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::NONE,
        )
    } else {
        Scope::new(dst.stages, vk::AccessFlags2::NONE)
    };
    (src, dst)
}

/// The stages and accesses of `access`.
pub(crate) fn scope(access: Access) -> Scope {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let table = [
        (
            Access::VERTEX_READ,
            S::VERTEX_ATTRIBUTE_INPUT,
            A::VERTEX_ATTRIBUTE_READ,
        ),
        (Access::INDEX_READ, S::INDEX_INPUT, A::INDEX_READ),
        (
            Access::INDIRECT_READ,
            S::DRAW_INDIRECT,
            A::INDIRECT_COMMAND_READ,
        ),
        (Access::UNIFORM_READ, SHADERS, A::UNIFORM_READ),
        (Access::STORAGE_READ, SHADERS, A::SHADER_STORAGE_READ),
        (Access::STORAGE_WRITE, SHADERS, A::SHADER_STORAGE_WRITE),
        (Access::SAMPLED_READ, SHADERS, A::SHADER_SAMPLED_READ),
        (
            Access::COLOR_WRITE,
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
        (
            Access::DEPTH_WRITE,
            tests,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        (Access::DEPTH_READ, tests, A::DEPTH_STENCIL_ATTACHMENT_READ),
        (Access::COPY_READ, S::ALL_TRANSFER, A::TRANSFER_READ),
        (Access::COPY_WRITE, S::ALL_TRANSFER, A::TRANSFER_WRITE),
        (Access::HOST_READ, S::HOST, A::HOST_READ),
        (Access::HOST_WRITE, S::HOST, A::HOST_WRITE),
        (Access::PRESENT, S::NONE, A::NONE),
    ];
    table
        .iter()
        .filter(|(a, _, _)| access.contains(*a))
        .fold(Scope::NONE, |acc, &(_, stages, accesses)| {
            Scope::new(acc.stages | stages, acc.access | accesses)
        })
}

/// `layout`, or `GENERAL` for a texture made with
/// [`TextureUsage::GENERAL`], which stays in it.
pub(crate) fn kept(usage: TextureUsage, layout: vk::ImageLayout) -> vk::ImageLayout {
    if usage.contains(TextureUsage::GENERAL) && layout != vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::GENERAL
    } else {
        layout
    }
}

/// The layout a texture is in for `access`: `UNDEFINED` before its first
/// use, `GENERAL` where uses with different layouts mix.
pub(crate) fn layout(access: Access) -> vk::ImageLayout {
    use vk::ImageLayout as L;
    if access.is_empty() {
        return L::UNDEFINED;
    }
    let table = [
        (Access::STORAGE_READ, L::GENERAL),
        (Access::STORAGE_WRITE, L::GENERAL),
        (Access::SAMPLED_READ, L::SHADER_READ_ONLY_OPTIMAL),
        (Access::COLOR_WRITE, L::ATTACHMENT_OPTIMAL),
        (Access::DEPTH_WRITE, L::ATTACHMENT_OPTIMAL),
        (Access::DEPTH_READ, L::ATTACHMENT_OPTIMAL),
        (Access::COPY_READ, L::TRANSFER_SRC_OPTIMAL),
        (Access::COPY_WRITE, L::TRANSFER_DST_OPTIMAL),
        (Access::HOST_READ, L::GENERAL),
        (Access::HOST_WRITE, L::GENERAL),
        (Access::PRESENT, L::PRESENT_SRC_KHR),
    ];
    let mut layouts = table
        .iter()
        .filter(|(a, _)| access.contains(*a))
        .map(|&(_, l)| l);
    match layouts.next() {
        Some(first) if layouts.all(|l| l == first) => first,
        _ => L::GENERAL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accesses_pick_their_layouts() {
        assert_eq!(layout(Access::NONE), vk::ImageLayout::UNDEFINED);
        assert_eq!(
            layout(Access::SAMPLED_READ),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            layout(Access::DEPTH_WRITE | Access::DEPTH_READ),
            vk::ImageLayout::ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            layout(Access::SAMPLED_READ | Access::COPY_READ),
            vk::ImageLayout::GENERAL
        );
        assert_eq!(layout(Access::PRESENT), vk::ImageLayout::PRESENT_SRC_KHR);
        let general = TextureUsage::SAMPLED | TextureUsage::GENERAL;
        assert_eq!(
            kept(general, layout(Access::SAMPLED_READ)),
            vk::ImageLayout::GENERAL
        );
        assert_eq!(
            kept(general, layout(Access::NONE)),
            vk::ImageLayout::UNDEFINED
        );
    }

    #[test]
    fn a_first_use_waits_in_its_own_stages() {
        let (src, dst) = scopes(Transition::new(Access::NONE, Access::COLOR_WRITE));
        assert_eq!(src.stages, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(src.access, vk::AccessFlags2::NONE);
        assert_eq!(dst.stages, src.stages);
        let (src, _) = scopes(Transition::new(Access::NONE, Access::PRESENT));
        assert_eq!(src.stages, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(scope(Access::NONE), Scope::NONE);
        assert_eq!(
            scope(Access::COPY_WRITE).access,
            vk::AccessFlags2::TRANSFER_WRITE
        );
    }

    #[test]
    fn usages_round_trip() {
        let u = TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COLOR_TARGET;
        assert_eq!(texture_usage_of(texture_usage(u)), u);
    }
}
