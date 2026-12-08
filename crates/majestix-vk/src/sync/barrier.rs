//! Barriers, written once in `synchronization2` terms and recorded through
//! whichever route the plan granted: `vkCmdPipelineBarrier2` (1.3 or
//! `VK_KHR_synchronization2`), else lowered to `vkCmdPipelineBarrier`.
//!
//! Lowering keeps the meaning or widens it: a stage only `synchronization2`
//! names becomes the legacy stage that contains it (`COPY` is `TRANSFER`),
//! an access becomes the legacy access that contains it
//! (`SHADER_SAMPLED_READ` is `SHADER_READ`), and a bit the tables don't
//! know becomes `ALL_COMMANDS` / `MEMORY_READ | MEMORY_WRITE`. The layouts
//! `synchronization2` added (`ATTACHMENT_OPTIMAL`, `READ_ONLY_OPTIMAL`)
//! become the colour or depth layout the image's aspect asks for.

use ash::vk;
use numerobis::vulkan::barrier as lower;

use crate::base::handle::{Buffer, Image};

/// One side of a dependency: the stages and the accesses in them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Scope {
    pub stages: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

impl Scope {
    pub const NONE: Self = Self::new(vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);

    /// Every write of every command before: the first scope when what came
    /// before isn't worth naming (a hand-over to the host).
    pub const ALL_WRITES: Self = Self::new(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_WRITE,
    );

    /// The host reading mapped memory after a submission's fence
    /// ([`Device::read`](crate::Device::read)): a fence alone doesn't make
    /// the GPU's writes visible to it.
    pub const HOST_READ: Self =
        Self::new(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);

    #[must_use]
    pub const fn new(stages: vk::PipelineStageFlags2, access: vk::AccessFlags2) -> Self {
        Self { stages, access }
    }
}

/// A global memory barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryBarrier {
    pub src: Scope,
    pub dst: Scope,
}

impl MemoryBarrier {
    /// Everything written before, made visible to the host: the last
    /// barrier of a submission whose results [`Device::read`](crate::Device::read)
    /// takes.
    pub const TO_HOST: Self = Self {
        src: Scope::ALL_WRITES,
        dst: Scope::HOST_READ,
    };
}

/// A barrier on a range of a buffer. `size` may be `WHOLE_SIZE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferBarrier {
    pub buffer: Buffer,
    pub src: Scope,
    pub dst: Scope,
    pub offset: u64,
    pub size: u64,
}

impl BufferBarrier {
    /// The whole buffer.
    #[must_use]
    pub fn whole(buffer: Buffer, src: Scope, dst: Scope) -> Self {
        Self {
            buffer,
            src,
            dst,
            offset: 0,
            size: vk::WHOLE_SIZE,
        }
    }
}

/// A barrier on an image range, with a layout transition (`old == new`
/// for none). `range: None` is the whole image.
#[derive(Debug, Clone, Copy)]
pub struct ImageBarrier {
    pub image: Image,
    pub src: Scope,
    pub dst: Scope,
    pub old: vk::ImageLayout,
    pub new: vk::ImageLayout,
    pub range: Option<vk::ImageSubresourceRange>,
}

impl ImageBarrier {
    /// The whole image from `old` to `new`.
    #[must_use]
    pub fn whole(
        image: Image,
        src: Scope,
        dst: Scope,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> Self {
        Self {
            image,
            src,
            dst,
            old,
            new,
            range: None,
        }
    }
}

/// Every barrier of one `vkCmdPipelineBarrier(2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Barriers<'a> {
    pub memory: &'a [MemoryBarrier],
    pub buffers: &'a [BufferBarrier],
    pub images: &'a [ImageBarrier],
}

/// `stages` as `VkPipelineStageFlags`, by numerobis's table. `src`: the
/// first scope, where an empty mask means `TOP_OF_PIPE` (the second's
/// means `BOTTOM_OF_PIPE`), as 1.0 doesn't allow empty masks.
#[must_use]
pub fn legacy_stages(stages: vk::PipelineStageFlags2, src: bool) -> vk::PipelineStageFlags {
    vk::PipelineStageFlags::from_raw(lower::stages(stages.as_raw(), src))
}

/// `access` as `VkAccessFlags`, by numerobis's table.
#[must_use]
pub fn legacy_access(access: vk::AccessFlags2) -> vk::AccessFlags {
    vk::AccessFlags::from_raw(lower::accesses(access.as_raw()))
}

/// `layout` without the layouts `synchronization2` added, for an image of
/// `aspect`.
#[must_use]
pub fn legacy_layout(layout: vk::ImageLayout, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    let raw = lower::layout(layout.as_raw().cast_unsigned(), aspect.as_raw());
    vk::ImageLayout::from_raw(raw.cast_signed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::AccessFlags as A1;
    use vk::AccessFlags2 as A2;
    use vk::PipelineStageFlags as S1;
    use vk::PipelineStageFlags2 as S2;

    #[test]
    fn shared_bits_pass_through() {
        let s =
            S2::FRAGMENT_SHADER | S2::COLOR_ATTACHMENT_OUTPUT | S2::TRANSFER | S2::MESH_SHADER_EXT;
        assert_eq!(
            legacy_stages(s, true),
            S1::FRAGMENT_SHADER | S1::COLOR_ATTACHMENT_OUTPUT | S1::TRANSFER | S1::MESH_SHADER_EXT
        );
        let a = A2::SHADER_READ | A2::COLOR_ATTACHMENT_WRITE | A2::TRANSFER_WRITE;
        assert_eq!(
            legacy_access(a),
            A1::SHADER_READ | A1::COLOR_ATTACHMENT_WRITE | A1::TRANSFER_WRITE
        );
    }

    #[test]
    fn legacy_masks_match_ash() {
        // The highest legacy bits are inside the masks.
        assert_ne!(
            S2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw() & lower::stage::LEGACY,
            0
        );
        assert_eq!(S2::VIDEO_DECODE_KHR.as_raw() & lower::stage::LEGACY, 0);
        assert_ne!(
            A2::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT.as_raw() & lower::access::LEGACY,
            0
        );
        assert_eq!(A2::SHADER_SAMPLED_READ.as_raw() & lower::access::LEGACY, 0);
    }

    #[test]
    fn numerobis_bits_are_ash_bits() {
        use lower::{access, access2, layout, stage, stage2};
        use vk::ImageLayout as L;
        let stages2 = [
            (stage2::COPY, S2::COPY),
            (stage2::RESOLVE, S2::RESOLVE),
            (stage2::BLIT, S2::BLIT),
            (stage2::CLEAR, S2::CLEAR),
            (stage2::INDEX_INPUT, S2::INDEX_INPUT),
            (stage2::VERTEX_ATTRIBUTE_INPUT, S2::VERTEX_ATTRIBUTE_INPUT),
            (
                stage2::PRE_RASTERIZATION_SHADERS,
                S2::PRE_RASTERIZATION_SHADERS,
            ),
        ];
        for (ours, ash) in stages2 {
            assert_eq!(ours, ash.as_raw());
        }
        let stages = [
            (stage::TOP_OF_PIPE, S1::TOP_OF_PIPE),
            (stage::VERTEX_INPUT, S1::VERTEX_INPUT),
            (stage::VERTEX_SHADER, S1::VERTEX_SHADER),
            (
                stage::TESSELLATION_CONTROL_SHADER,
                S1::TESSELLATION_CONTROL_SHADER,
            ),
            (
                stage::TESSELLATION_EVALUATION_SHADER,
                S1::TESSELLATION_EVALUATION_SHADER,
            ),
            (stage::GEOMETRY_SHADER, S1::GEOMETRY_SHADER),
            (stage::TRANSFER, S1::TRANSFER),
            (stage::BOTTOM_OF_PIPE, S1::BOTTOM_OF_PIPE),
            (stage::ALL_GRAPHICS, S1::ALL_GRAPHICS),
            (stage::ALL_COMMANDS, S1::ALL_COMMANDS),
        ];
        for (ours, ash) in stages {
            assert_eq!(ours, ash.as_raw());
        }
        assert_eq!(
            access2::SHADER_SAMPLED_READ,
            A2::SHADER_SAMPLED_READ.as_raw()
        );
        assert_eq!(
            access2::SHADER_STORAGE_READ,
            A2::SHADER_STORAGE_READ.as_raw()
        );
        assert_eq!(
            access2::SHADER_STORAGE_WRITE,
            A2::SHADER_STORAGE_WRITE.as_raw()
        );
        assert_eq!(access::SHADER_READ, A1::SHADER_READ.as_raw());
        assert_eq!(access::SHADER_WRITE, A1::SHADER_WRITE.as_raw());
        assert_eq!(access::MEMORY_READ, A1::MEMORY_READ.as_raw());
        assert_eq!(access::MEMORY_WRITE, A1::MEMORY_WRITE.as_raw());
        let layouts = [
            (
                layout::COLOR_ATTACHMENT_OPTIMAL,
                L::COLOR_ATTACHMENT_OPTIMAL,
            ),
            (
                layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            ),
            (
                layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                L::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            ),
            (
                layout::SHADER_READ_ONLY_OPTIMAL,
                L::SHADER_READ_ONLY_OPTIMAL,
            ),
            (layout::READ_ONLY_OPTIMAL, L::READ_ONLY_OPTIMAL),
            (layout::ATTACHMENT_OPTIMAL, L::ATTACHMENT_OPTIMAL),
        ];
        for (ours, ash) in layouts {
            assert_eq!(ours, ash.as_raw().cast_unsigned());
        }
    }

    #[test]
    fn new_stages_widen() {
        assert_eq!(legacy_stages(S2::COPY | S2::BLIT, true), S1::TRANSFER);
        assert_eq!(legacy_stages(S2::INDEX_INPUT, false), S1::VERTEX_INPUT);
        // Not the shader stages it stands for: a 1.0 barrier may name
        // geometry and tessellation only with their features on.
        assert_eq!(
            legacy_stages(S2::PRE_RASTERIZATION_SHADERS, true),
            S1::ALL_GRAPHICS
        );
        assert_eq!(legacy_stages(S2::VIDEO_DECODE_KHR, true), S1::ALL_COMMANDS);
    }

    #[test]
    fn empty_stages() {
        assert_eq!(legacy_stages(S2::NONE, true), S1::TOP_OF_PIPE);
        assert_eq!(legacy_stages(S2::NONE, false), S1::BOTTOM_OF_PIPE);
    }

    #[test]
    fn new_access_widens() {
        assert_eq!(
            legacy_access(A2::SHADER_SAMPLED_READ | A2::SHADER_STORAGE_READ),
            A1::SHADER_READ
        );
        assert_eq!(legacy_access(A2::SHADER_STORAGE_WRITE), A1::SHADER_WRITE);
        assert_eq!(
            legacy_access(A2::DESCRIPTOR_BUFFER_READ_EXT),
            A1::MEMORY_READ | A1::MEMORY_WRITE
        );
        assert_eq!(legacy_access(A2::NONE), A1::empty());
    }

    #[test]
    fn layouts_by_aspect() {
        use vk::ImageAspectFlags as Asp;
        use vk::ImageLayout as L;
        assert_eq!(
            legacy_layout(L::ATTACHMENT_OPTIMAL, Asp::COLOR),
            L::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            legacy_layout(L::ATTACHMENT_OPTIMAL, Asp::DEPTH),
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            legacy_layout(L::READ_ONLY_OPTIMAL, Asp::COLOR),
            L::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            legacy_layout(L::READ_ONLY_OPTIMAL, Asp::DEPTH | Asp::STENCIL),
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(legacy_layout(L::GENERAL, Asp::COLOR), L::GENERAL);
    }
}
