//! Policy: which offered capabilities not to use on which drivers, and how
//! to name the GPU where the GL strings don't. numerobis reports; the
//! choices are made here.

use numerobis::gl::{Capability as Cap, Identity, Kind, Layer, Quirk};
use numerobis::pci::{Architecture, IntelArch, Vendor};

/// The Intel generations before Arc, on which multi-draw indirect has
/// known issues.
const INTEL_BEFORE_ARC: [IntelArch; 8] = [
    IntelArch::Gen6,
    IntelArch::Gen7,
    IntelArch::Gen7_5,
    IntelArch::Gen8,
    IntelArch::Gen9,
    IntelArch::Gen11,
    IntelArch::XeLp,
    IntelArch::XeLpg,
];

/// The driver problems this layer works around, starting from vanilla's
/// `GlHeuristics` (26.3).
#[must_use]
pub fn quirks() -> Vec<Quirk> {
    let mut quirks = vec![
        Quirk {
            vendor: Some(Vendor::Nvidia),
            ..Quirk::new(
                Cap::BufferStorage,
                "off on NVIDIA, as in vanilla's GlHeuristics",
            )
        },
        Quirk {
            architecture: Some(Architecture::Intel(IntelArch::Gen7)),
            ..Quirk::new(
                Cap::BufferStorage,
                "off on Intel Gen7, as in vanilla's GlHeuristics",
            )
        },
        Quirk {
            layer: Some(Layer::D3d12),
            ..Quirk::new(
                Cap::DirectStateAccess,
                "off on GL over D3D12, as in vanilla's GlHeuristics",
            )
        },
    ];
    quirks.extend(INTEL_BEFORE_ARC.map(|arch| Quirk {
        architecture: Some(Architecture::Intel(arch)),
        ..Quirk::new(
            Cap::MultiDrawIndirect,
            "known issues on Intel before Arc, as in vanilla's GlHeuristics",
        )
    }));
    quirks
}

/// Names the architecture from the PCI scan where the GL strings don't
/// (proprietary drivers say "Intel(R) HD Graphics 4600"): when every GPU
/// of the context's vendor on the bus is the same architecture.
pub fn fill_architecture(identity: &mut Identity) {
    if identity.architecture != Architecture::Unknown || identity.kind != Kind::Hardware {
        return;
    }
    let Ok(gpus) = numerobis::pci::bar::scan() else {
        return;
    };
    let mut archs = gpus
        .iter()
        .filter(|g| g.ids.vendor == identity.vendor)
        .map(|g| g.ids.architecture)
        .filter(|&a| a != Architecture::Unknown);
    if let Some(first) = archs.next()
        && archs.all(|a| a == first)
    {
        identity.architecture = first;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numerobis::gl::{Offer, Plan, VersionInfo};

    fn plan(version: &str, vendor: &str, renderer: &str, exts: &[&str]) -> Plan {
        let offer = Offer::new(
            VersionInfo::parse(version).unwrap(),
            Identity::new(vendor, renderer),
            exts.iter().copied(),
        );
        Plan::new(offer, &[], &quirks())
    }

    #[test]
    fn vanilla_heuristics_apply() {
        let nv = plan(
            "4.6.0 NVIDIA 566.36",
            "NVIDIA Corporation",
            "NVIDIA GeForce GTX 970/PCIe/SSE2",
            &[],
        );
        assert!(!nv.has(Cap::BufferStorage));
        assert!(nv.has(Cap::MultiDrawIndirect));
        let ivb = plan(
            "4.2 (Core Profile) Mesa 24.3.1",
            "Intel",
            "Mesa Intel(R) HD Graphics 4000 (IVB GT2)",
            &["GL_ARB_buffer_storage", "GL_ARB_multi_draw_indirect"],
        );
        assert!(!ivb.has(Cap::BufferStorage));
        assert!(!ivb.has(Cap::MultiDrawIndirect));
        let arc = plan(
            "4.6 (Core Profile) Mesa 24.3.1",
            "Intel",
            "Mesa Intel(R) Arc(tm) B580 Graphics (BMG G21)",
            &[],
        );
        assert!(arc.has(Cap::BufferStorage) && arc.has(Cap::MultiDrawIndirect));
        let on12 = plan(
            "4.6 (Core Profile) Mesa 24.3.1",
            "Microsoft Corporation",
            "D3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)",
            &[],
        );
        assert!(!on12.has(Cap::DirectStateAccess));
    }
}
