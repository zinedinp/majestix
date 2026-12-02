//! What a set binds: GL has no descriptor sets, so a [`BindSet`] is the
//! list of resources, bound to the flat slots of the pipeline in use.

use std::rc::Rc;

use crate::handle::{Buffer, Sampler, Texture};

/// One resource of a set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resource {
    /// `size` bytes of a uniform buffer from `offset`.
    Uniform { buffer: Buffer, offset: u64, size: u64 },
    /// `size` bytes of a uniform buffer from the offset given at bind.
    UniformDynamic { buffer: Buffer, size: u64 },
    /// `size` bytes of a storage buffer from `offset`.
    Storage { buffer: Buffer, offset: u64, size: u64 },
    /// A texture with its sampler.
    Sampled { texture: Texture, sampler: Sampler },
    /// A texture buffer ([`Device::create_texel_buffer`](crate::Device::create_texel_buffer)).
    Texels { texture: Texture },
    /// Mip `mip` of a texture, read and written by the shader.
    Image { texture: Texture, mip: u32 },
}

/// The resources of one set, by binding: cheap to clone and keep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindSet {
    pub(crate) entries: Rc<[(u32, Resource)]>,
}

impl BindSet {
    /// A set of `(binding, resource)`s.
    #[must_use]
    pub fn new(entries: &[(u32, Resource)]) -> Self {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|&(binding, _)| binding);
        Self {
            entries: entries.into(),
        }
    }

    /// The number of dynamic offsets binding it takes.
    #[must_use]
    pub fn dynamic_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, r)| matches!(r, Resource::UniformDynamic { .. }))
            .count()
    }
}
