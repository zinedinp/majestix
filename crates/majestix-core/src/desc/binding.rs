//! What shaders bind, by set and binding as SPIR-V numbers them. Vulkan
//! keeps the sets; D3D12 makes them descriptor tables; GL and D3D11 flatten
//! them into one slot range per class.

/// The class of a binding: which slot range it takes where sets are
/// flattened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// A uniform buffer (`UBO`, constant buffer).
    Uniform,
    /// A uniform buffer whose offset is given when the set is bound.
    UniformDynamic,
    /// A storage buffer (`SSBO`, structured buffer).
    Storage,
    /// A texture with its sampler (`sampler2D`).
    SampledTexture,
    /// A texture written by the shader (`image2D`).
    StorageTexture,
    /// A uniform texel buffer (`samplerBuffer`).
    TexelBuffer,
}

/// The slot range a kind takes where sets are flattened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotClass {
    Uniform,
    Storage,
    Texture,
    Image,
}

impl BindingKind {
    #[must_use]
    pub const fn slot_class(self) -> SlotClass {
        match self {
            Self::Uniform | Self::UniformDynamic => SlotClass::Uniform,
            Self::Storage => SlotClass::Storage,
            Self::SampledTexture | Self::TexelBuffer => SlotClass::Texture,
            Self::StorageTexture => SlotClass::Image,
        }
    }
}

/// One binding of a set layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LayoutEntry {
    pub binding: u32,
    pub kind: BindingKind,
}

/// Where a binding of a pipeline's sets lands once flattened: its slot in
/// its class, numbered in set order, then binding order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlatSlot {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub slot: u32,
}

/// The flat slots of `sets` (each a set layout, in set order), for the
/// backends without sets.
#[must_use]
pub fn flatten(sets: &[&[LayoutEntry]]) -> Vec<FlatSlot> {
    let mut next = [0u32; 4];
    let mut out = Vec::new();
    for (set, entries) in (0u32..).zip(sets) {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|e| e.binding);
        for e in entries {
            let class = e.kind.slot_class() as usize;
            out.push(FlatSlot {
                set,
                binding: e.binding,
                kind: e.kind,
                slot: next[class],
            });
            next[class] += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_count_per_class_across_sets() {
        let set0 = [
            LayoutEntry {
                binding: 1,
                kind: BindingKind::SampledTexture,
            },
            LayoutEntry {
                binding: 0,
                kind: BindingKind::Uniform,
            },
        ];
        let set1 = [
            LayoutEntry {
                binding: 0,
                kind: BindingKind::Storage,
            },
            LayoutEntry {
                binding: 1,
                kind: BindingKind::UniformDynamic,
            },
            LayoutEntry {
                binding: 2,
                kind: BindingKind::TexelBuffer,
            },
        ];
        let flat = flatten(&[&set0, &set1]);
        let slot = |set, binding| {
            flat.iter()
                .find(|f| f.set == set && f.binding == binding)
                .map(|f| f.slot)
        };
        assert_eq!(slot(0, 0), Some(0)); // uniform 0
        assert_eq!(slot(0, 1), Some(0)); // texture 0
        assert_eq!(slot(1, 0), Some(0)); // storage 0
        assert_eq!(slot(1, 1), Some(1)); // uniform 1
        assert_eq!(slot(1, 2), Some(1)); // texture 1
    }
}
