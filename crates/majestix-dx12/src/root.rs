//! Root signatures: majestix-core's set layouts as Direct3D binds them.
//!
//! Set `S`'s resources are one descriptor table in register space `S`, its
//! samplers a second. A storage buffer has a read and a write view in the
//! table, and the shader's declaration picks one. A dynamic uniform is a
//! root constant buffer: binding it with another offset is one address.
//! Push constants, and below shader model 6.8 a draw's first vertex and
//! instance, are root constants.

use majestix_core::desc::{BindingKind, LayoutEntry};
use majestix_hlsl::{BASES_REGISTER, PUSH_REGISTER, PUSH_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

use crate::error::{Error, Result};

/// The sets a pipeline has at most.
pub(crate) const MAX_SETS: usize = 8;
/// Push constants in 32-bit words at most: Vulkan's guaranteed 128 bytes.
pub(crate) const MAX_PUSH: usize = 32;

/// Where the parameters of a set are.
#[derive(Debug, Clone, Default)]
pub(crate) struct SetSlots {
    pub views: Option<u32>,
    pub samplers: Option<u32>,
    /// One root constant buffer per dynamic uniform, in binding order.
    pub dynamics: Box<[u32]>,
}

/// A root signature and where things are in it.
#[derive(Debug)]
pub(crate) struct RootLayout {
    pub raw: ID3D12RootSignature,
    pub sets: Box<[SetSlots]>,
    /// The parameter and its size in words.
    pub push: Option<(u32, u32)>,
    pub bases: Option<u32>,
}

// SAFETY: root signatures are immutable and free-threaded.
unsafe impl Send for RootLayout {}
// SAFETY: as above.
unsafe impl Sync for RootLayout {}

/// What makes a root signature: equal keys share one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RootKey {
    pub sets: Vec<Vec<LayoutEntry>>,
    /// Words of push constants.
    pub push: u32,
    pub bases: bool,
    /// It has vertex buffers.
    pub vertices: bool,
    /// On binding tier 1, the storage bindings that need a write view: the
    /// tier has 8 of them.
    pub written: Option<Vec<(u32, u32)>>,
}

/// Where a binding's descriptors are in its set's tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Spot {
    pub entry: LayoutEntry,
    /// Its first descriptor in the view table.
    pub view: u32,
    /// Its descriptor in the sampler table.
    pub sampler: u32,
}

/// The spots of a set's bindings, by binding, and the tables' sizes.
pub(crate) fn spots(layout: &[LayoutEntry]) -> (Vec<Spot>, u32, u32) {
    let mut entries = layout.to_vec();
    entries.sort_by_key(|e| e.binding);
    let (mut views, mut samplers) = (0, 0);
    let spots = entries
        .into_iter()
        .map(|entry| {
            let spot = Spot {
                entry,
                view: views,
                sampler: samplers,
            };
            views += match entry.kind {
                BindingKind::UniformDynamic => 0,
                BindingKind::Storage => 2,
                _ => 1,
            };
            samplers += u32::from(entry.kind == BindingKind::SampledTexture);
            spot
        })
        .collect();
    (spots, views, samplers)
}

fn range(
    ty: D3D12_DESCRIPTOR_RANGE_TYPE,
    set: u32,
    binding: u32,
    offset: u32,
    volatile: bool,
) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: ty,
        NumDescriptors: 1,
        BaseShaderRegister: binding,
        RegisterSpace: set,
        // Sets are written once, before they are bound. Their data holds
        // still while they are (recordings bind again after a barrier), but
        // for a storage buffer's, which has a write view beside this one, and
        // a texture's: one no shader reads may be drawn into meanwhile.
        Flags: if volatile {
            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
        } else {
            D3D12_DESCRIPTOR_RANGE_FLAG_NONE
        },
        OffsetInDescriptorsFromTableStart: offset,
    }
}

/// The view and sampler ranges of set `set`.
fn ranges(
    set: u32,
    layout: &[LayoutEntry],
    written: Option<&[(u32, u32)]>,
) -> [Vec<D3D12_DESCRIPTOR_RANGE1>; 2] {
    let (mut views, mut samplers) = (Vec::new(), Vec::new());
    for s in spots(layout).0 {
        let b = s.entry.binding;
        let volatile = matches!(
            s.entry.kind,
            BindingKind::Storage | BindingKind::SampledTexture
        );
        let mut view = |ty, at| views.push(range(ty, set, b, at, volatile));
        match s.entry.kind {
            BindingKind::Uniform => view(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, s.view),
            BindingKind::UniformDynamic => {}
            BindingKind::Storage => {
                let writes = written.is_none_or(|w| w.contains(&(set, b)));
                if written.is_none() || !writes {
                    view(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, s.view);
                }
                if writes {
                    view(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, s.view + 1);
                }
            }
            BindingKind::SampledTexture => {
                view(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, s.view);
                samplers.push(range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    set,
                    b,
                    s.sampler,
                    false,
                ));
            }
            BindingKind::TexelBuffer => view(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, s.view),
            BindingKind::StorageTexture => view(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, s.view),
        }
    }
    [views, samplers]
}

fn count(len: usize) -> u32 {
    u32::try_from(len).expect("a few ranges")
}

fn parameter(
    ty: D3D12_ROOT_PARAMETER_TYPE,
    value: D3D12_ROOT_PARAMETER1_0,
) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: ty,
        Anonymous: value,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn constants(register: u32, words: u32) -> D3D12_ROOT_PARAMETER1 {
    parameter(
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: register,
                RegisterSpace: PUSH_SPACE,
                Num32BitValues: words,
            },
        },
    )
}

fn table(ranges: &[D3D12_DESCRIPTOR_RANGE1]) -> D3D12_ROOT_PARAMETER1 {
    parameter(
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: count(ranges.len()),
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
    )
}

impl RootLayout {
    pub fn new(device: &ID3D12Device2, key: &RootKey) -> Result<Self> {
        if key.sets.len() > MAX_SETS || key.push as usize > MAX_PUSH {
            return Err(Error::Invalid(
                "more sets or push constants than a pipeline takes",
            ));
        }
        // What changes most often comes first.
        let mut params = Vec::new();
        let mut add = |p| {
            params.push(p);
            count(params.len() - 1)
        };
        let push = (key.push > 0).then(|| (add(constants(PUSH_REGISTER, key.push)), key.push));
        let bases = key.bases.then(|| add(constants(BASES_REGISTER, 2)));
        let mut sets = vec![SetSlots::default(); key.sets.len()];
        for (set, (slots, layout)) in (0..).zip(sets.iter_mut().zip(&key.sets)) {
            slots.dynamics = spots(layout)
                .0
                .iter()
                .filter(|s| s.entry.kind == BindingKind::UniformDynamic)
                .map(|s| {
                    add(parameter(
                        D3D12_ROOT_PARAMETER_TYPE_CBV,
                        D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: s.entry.binding,
                                RegisterSpace: set,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                            },
                        },
                    ))
                })
                .collect();
        }
        let tables: Vec<_> = (0..)
            .zip(&key.sets)
            .map(|(set, layout)| ranges(set, layout, key.written.as_deref()))
            .collect();
        for (slots, [views, samplers]) in sets.iter_mut().zip(&tables) {
            slots.views = (!views.is_empty()).then(|| add(table(views)));
            slots.samplers = (!samplers.is_empty()).then(|| add(table(samplers)));
        }
        let mut flags = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
        if key.vertices {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        }
        let raw = create(device, &params, &[], flags)?;
        Ok(Self {
            raw,
            sets: sets.into(),
            push,
            bases,
        })
    }
}

/// Serializes and makes a root signature.
pub(crate) fn create(
    device: &ID3D12Device2,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> Result<ID3D12RootSignature> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: count(params.len()),
                pParameters: params.as_ptr(),
                NumStaticSamplers: count(samplers.len()),
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    let (mut blob, mut said): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the parameters and their ranges live across the calls; the
    // blob's bytes are its own.
    unsafe {
        D3D12SerializeVersionedRootSignature(&raw const desc, &raw mut blob, Some(&raw mut said))
            .map_err(Error::of("D3D12SerializeVersionedRootSignature"))?;
        let blob = blob.ok_or(Error::Invalid("an empty root signature"))?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device
            .CreateRootSignature(0, bytes)
            .map_err(Error::of("CreateRootSignature"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn entry(binding: u32, kind: BindingKind) -> LayoutEntry {
        LayoutEntry { binding, kind }
    }

    #[test]
    fn a_set_is_laid_out_by_binding() {
        let layout = [
            entry(3, BindingKind::SampledTexture),
            entry(0, BindingKind::Storage),
            entry(1, BindingKind::UniformDynamic),
            entry(2, BindingKind::SampledTexture),
        ];
        let (spots, views, samplers) = spots(&layout);
        assert_eq!((views, samplers), (4, 2));
        let at: Vec<_> = spots
            .iter()
            .map(|s| (s.entry.binding, s.view, s.sampler))
            .collect();
        assert_eq!(at, [(0, 0, 0), (1, 2, 0), (2, 2, 0), (3, 3, 1)]);
        let [views, samplers] = ranges(5, &layout, None);
        assert_eq!((views.len(), samplers.len()), (4, 2));
        assert!(views.iter().all(|r| r.RegisterSpace == 5));
        // Tier 1: only the view the shader declares.
        let [views, _] = ranges(5, &layout, Some(&[(5, 0)]));
        assert_eq!(views.len(), 3);
        assert_eq!(views[0].OffsetInDescriptorsFromTableStart, 1);
    }
}
