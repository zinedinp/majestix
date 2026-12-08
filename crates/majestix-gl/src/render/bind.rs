//! What a set binds: GL has no descriptor sets, so a [`BindSet`] is the
//! list of resources, bound to the flat slots of the pipeline in use.

use std::rc::Rc;

use majestix_core::desc::{BindingKind, LayoutEntry, TextureUsage};

use crate::Device;

/// One resource of a set.
pub type Resource = majestix_core::backend::Resource<crate::OpenGl>;

/// The resources of one set, by binding: cheap to clone and keep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindSet {
    pub(crate) entries: Rc<[(u32, Resource)]>,
}

impl BindSet {
    /// The number of dynamic offsets binding it takes.
    #[must_use]
    pub fn dynamic_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, r)| matches!(r, Resource::UniformDynamic { .. }))
            .count()
    }
}

impl Device {
    /// A set of `layout` holding `resources` by binding.
    ///
    /// # Panics
    ///
    /// When a binding is missing from `layout`, given twice or left out,
    /// a resource doesn't match its binding's kind or usage, or a handle
    /// is stale.
    #[must_use]
    pub fn create_bind_set(
        &self,
        layout: &[LayoutEntry],
        resources: &[(u32, Resource)],
    ) -> BindSet {
        let mut entries = resources.to_vec();
        entries.sort_by_key(|&(binding, _)| binding);
        assert!(
            entries.windows(2).all(|w| w[0].0 != w[1].0),
            "a binding given twice"
        );
        assert_eq!(
            entries.len(),
            layout.len(),
            "a resource per binding of the layout"
        );
        for (binding, resource) in &entries {
            let kind = layout
                .iter()
                .find(|e| e.binding == *binding)
                .unwrap_or_else(|| panic!("binding {binding} not in the layout"))
                .kind;
            self.check_resource(kind, resource);
        }
        BindSet {
            entries: entries.into(),
        }
    }

    fn check_resource(&self, kind: BindingKind, resource: &Resource) {
        use majestix_core::desc::BufferUsage as U;
        match (kind, *resource) {
            (
                BindingKind::Uniform,
                Resource::Uniform {
                    buffer,
                    offset,
                    size,
                },
            ) => {
                self.check(buffer.id, "buffer");
                buffer.require(U::UNIFORM, "bind as uniforms");
                buffer.check_range(offset, size, "bind");
            }
            (BindingKind::UniformDynamic, Resource::UniformDynamic { buffer, size }) => {
                self.check(buffer.id, "buffer");
                buffer.require(U::UNIFORM, "bind as uniforms");
                buffer.check_range(0, size, "bind");
            }
            (
                BindingKind::Storage,
                Resource::Storage {
                    buffer,
                    offset,
                    size,
                },
            ) => {
                self.check(buffer.id, "buffer");
                buffer.require(U::STORAGE, "bind as storage");
                buffer.check_range(offset, size, "bind");
            }
            (BindingKind::SampledTexture, Resource::Sampled { texture, sampler }) => {
                self.check(texture.id, "texture");
                self.check(sampler.id, "sampler");
                assert!(
                    texture.usage.contains(TextureUsage::SAMPLED),
                    "sampling a texture without SAMPLED"
                );
            }
            (BindingKind::TexelBuffer, Resource::Texels(view)) => self.check(view.id, "texel view"),
            (BindingKind::StorageTexture, Resource::Image { texture, mip }) => {
                self.check(texture.id, "texture");
                assert!(
                    texture.usage.contains(TextureUsage::STORAGE),
                    "a storage image without STORAGE"
                );
                assert!(
                    mip < texture.mips,
                    "mip {mip} past the texture's {}",
                    texture.mips
                );
            }
            (kind, resource) => panic!("{resource:?} for a {kind:?} binding"),
        }
    }
}
