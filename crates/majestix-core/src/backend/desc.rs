//! Descriptions that name a backend's handles.

use super::Backend;
use crate::desc::{
    Access, ColorTarget, Constant, Cull, DepthBias, DepthTest, Format, FrontFace, LayoutEntry,
    Topology, Transition, VertexAttribute, VertexBinding,
};

/// One attachment: mip `mip` (and layer `layer`) of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct View<B: Backend> {
    pub texture: B::Texture,
    pub mip: u32,
    pub layer: u32,
}

impl<B: Backend> View<B> {
    /// Mip 0, layer 0.
    #[must_use]
    pub const fn whole(texture: B::Texture) -> Self {
        Self {
            texture,
            mip: 0,
            layer: 0,
        }
    }
}

/// One resource of a bind set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Resource<B: Backend> {
    /// `size` bytes of a uniform buffer from `offset`.
    Uniform {
        buffer: B::Buffer,
        offset: u64,
        size: u64,
    },
    /// `size` bytes of a uniform buffer from the offset given at bind.
    UniformDynamic { buffer: B::Buffer, size: u64 },
    /// `size` bytes of a storage buffer from `offset`.
    Storage {
        buffer: B::Buffer,
        offset: u64,
        size: u64,
    },
    /// A texture (every mip and layer) with its sampler.
    Sampled {
        texture: B::Texture,
        sampler: B::Sampler,
    },
    /// A buffer read as texels.
    Texels(B::TexelView),
    /// Mip `mip` of a texture the shader reads and writes.
    Image { texture: B::Texture, mip: u32 },
}

/// A barrier: what a resource was used for and what it is used for next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Barrier<B: Backend> {
    /// Every resource.
    Memory(Transition),
    Buffer(B::Buffer, Transition),
    /// Every mip and layer of a texture.
    Texture(B::Texture, Transition),
    /// The same, its contents not needed any more: after everything in
    /// `before`, whichever of them was last.
    Discard(B::Texture, Transition),
}

impl<B: Backend> Barrier<B> {
    #[must_use]
    pub const fn texture(texture: B::Texture, before: Access, after: Access) -> Self {
        Self::Texture(texture, Transition::new(before, after))
    }

    #[must_use]
    pub const fn discard(texture: B::Texture, before: Access, after: Access) -> Self {
        Self::Discard(texture, Transition::new(before, after))
    }

    #[must_use]
    pub const fn buffer(buffer: B::Buffer, before: Access, after: Access) -> Self {
        Self::Buffer(buffer, Transition::new(before, after))
    }

    #[must_use]
    pub const fn memory(before: Access, after: Access) -> Self {
        Self::Memory(Transition::new(before, after))
    }

    /// The usage transition.
    #[must_use]
    pub const fn transition(&self) -> Transition {
        match *self {
            Self::Memory(t)
            | Self::Buffer(_, t)
            | Self::Texture(_, t)
            | Self::Discard(_, t) => t,
        }
    }
}

/// A shader stage: its code (entry point `main`) and specialization
/// constants.
#[derive(Debug)]
pub struct Shader<'a, B: Backend> {
    pub code: &'a B::ShaderCode,
    /// `(constant_id, value)`.
    pub constants: &'a [(u32, Constant)],
}

impl<'a, B: Backend> Shader<'a, B> {
    #[must_use]
    pub const fn new(code: &'a B::ShaderCode) -> Self {
        Self {
            code,
            constants: &[],
        }
    }

    #[must_use]
    pub const fn with_constants(self, constants: &'a [(u32, Constant)]) -> Self {
        Self { constants, ..self }
    }
}

/// A graphics pipeline to make.
#[derive(Debug)]
pub struct Graphics<'a, B: Backend> {
    pub vertex: Shader<'a, B>,
    pub fragment: Option<Shader<'a, B>>,
    /// The set layouts, in set order.
    pub sets: &'a [&'a [LayoutEntry]],
    /// Bytes of push constants the shaders read.
    pub push: u32,
    pub vertex_bindings: &'a [VertexBinding],
    pub vertex_attributes: &'a [VertexAttribute],
    pub topology: Topology,
    pub cull: Cull,
    pub front_face: FrontFace,
    pub depth: Option<DepthTest>,
    pub depth_bias: Option<DepthBias>,
    /// One per colour attachment of the targets it draws into.
    pub colors: &'a [ColorTarget],
    /// The targets' depth format, tested or not.
    pub depth_format: Option<Format>,
}

impl<'a, B: Backend> Graphics<'a, B> {
    /// Triangles from `vertex` and `fragment`, no culling, depth or
    /// blending, no attachments.
    #[must_use]
    pub const fn new(vertex: Shader<'a, B>, fragment: Option<Shader<'a, B>>) -> Self {
        Self {
            vertex,
            fragment,
            sets: &[],
            push: 0,
            vertex_bindings: &[],
            vertex_attributes: &[],
            topology: Topology::TriangleList,
            cull: Cull::None,
            front_face: FrontFace::CounterClockwise,
            depth: None,
            depth_bias: None,
            colors: &[],
            depth_format: None,
        }
    }
}

/// A compute pipeline to make.
#[derive(Debug)]
pub struct Compute<'a, B: Backend> {
    pub shader: Shader<'a, B>,
    pub sets: &'a [&'a [LayoutEntry]],
    pub push: u32,
}

/// By hand: a derive would ask `B::ShaderCode: Copy`, which `str` isn't.
macro_rules! copy {
    ($($t:ident),*) => {$(
        #[expect(clippy::expl_impl_clone_on_copy, reason = "a derive would ask `B::ShaderCode: Clone`")]
        impl<B: Backend> Clone for $t<'_, B> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<B: Backend> Copy for $t<'_, B> {}
    )*};
}

copy!(Shader, Graphics, Compute);
