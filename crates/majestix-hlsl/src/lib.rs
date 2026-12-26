//! SPIR-V for Direct3D: SPIRV-Cross turns it into HLSL, DXC that into
//! signed DXIL for Direct3D 12, Windows' own compiler into DXBC for
//! Direct3D 11 ([`flat`]). The input is always SPIR-V and the target a value
//! ([`Model`]), so whatever makes SPIR-V (glslc, shaderc, a translator of
//! older bytecode) can stand in front.
//!
//! One register rule for DXIL, which `majestix-dx12`'s root signatures
//! follow:
//!
//! - Set `S`, binding `B` is register `B` of space `S`: `b` for uniform
//!   buffers, `t` and `s` for a texture and its sampler, `t` for texel
//!   buffers, `u` for storage images. A storage buffer is `t` where the
//!   shader only reads it (`readonly`), `u` elsewhere.
//! - Push constants are `b0` of space [`PUSH_SPACE`].
//! - Below shader model 6.8 the first vertex and instance of a draw are
//!   `b1` of it ([`BASES_REGISTER`]), as `SV_VertexID` and `SV_InstanceID`
//!   count from 0; from 6.8 on they are system values.
//!
//! Shader model 5.0 has no spaces, so there the registers are dealt out per
//! stage and told with the code ([`flat::Flat`]). For both:
//!
//! - What a vertex shader hands on lies by its location, the position
//!   first, so any fragment shader that may follow in Vulkan links.
//! - Where Windows' compiler gives up on a shader, textures its loops read
//!   are read at their first mip.
//! - `atan2(0, 0)` is what C and Vulkan's drivers have, not HLSL's.
//! - Clip space `y` is negated at the end of a vertex shader, so images lie
//!   as Vulkan lays them out.
//!
//! [`Uses::of`] reads back from a DXIL container what it binds. `cli`
//! translates with the Vulkan SDK's tools, for build scripts; `library`
//! with their DLLs, at run time.

mod container;
mod error;
pub mod flat;
#[cfg(any(feature = "cli", all(feature = "library", windows)))]
mod fxc;
#[cfg(any(feature = "cli", all(feature = "library", windows), test))]
mod link;
#[cfg(any(all(any(feature = "cli", feature = "library"), windows), test))]
mod loops;
#[cfg(any(feature = "cli", all(feature = "library", windows), test))]
mod math;

#[cfg(feature = "cli")]
pub mod cli;
#[cfg(all(feature = "library", windows))]
pub mod library;

pub use container::{Uses, is_container};
pub use error::{Error, Result};

/// The register space of push constants and [`BASES_REGISTER`]: past any
/// set a pipeline has.
pub const PUSH_SPACE: u32 = 128;
/// The register (`b`) of push constants.
pub const PUSH_REGISTER: u32 = 0;
/// The register (`b`) of a draw's first vertex and first instance.
pub const BASES_REGISTER: u32 = 1;

/// A shader stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// A shader model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Model {
    pub major: u8,
    pub minor: u8,
}

impl Model {
    /// Direct3D 11's, as DXBC ([`flat`]).
    pub const FLAT: Self = Self { major: 5, minor: 0 };
    /// The first with DXIL: every Direct3D 12 driver that has it.
    pub const FLOOR: Self = Self { major: 6, minor: 0 };
    /// The first and last draw parameters as system values.
    pub const DRAW_PARAMETERS: Self = Self { major: 6, minor: 8 };

    /// The compiler's target: `vs_6_0`.
    #[must_use]
    pub fn profile(self, stage: Stage) -> String {
        let stage = match stage {
            Stage::Vertex => "vs",
            Stage::Fragment => "ps",
            Stage::Compute => "cs",
        };
        format!("{stage}_{}_{}", self.major, self.minor)
    }

    /// SPIRV-Cross's number for it.
    #[must_use]
    pub const fn number(self) -> u32 {
        self.major as u32 * 10 + self.minor as u32
    }
}

/// The DXIL a pipeline is made from: one build for every device, and for a
/// vertex shader that counts from its draw's first vertex or instance one
/// for [`Model::DRAW_PARAMETERS`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Built {
    pub floor: Vec<u8>,
    pub draw_parameters: Option<Vec<u8>>,
}

/// Optimized, without debug info and reflection, which the runtime
/// doesn't read.
#[cfg(any(feature = "cli", all(feature = "library", windows)))]
const DXC_ARGS: [&str; 4] = ["-O3", "-Qstrip_debug", "-Qstrip_reflect", "-no-warnings"];

/// `spirv` as SPIRV-Cross is to read it.
#[cfg(any(feature = "cli", all(feature = "library", windows)))]
fn prepare(spirv: &[u32]) -> Vec<u32> {
    use majestix_core::translate::{merge_aliases, push_as_uniform};
    push_as_uniform(&merge_aliases(spirv), PUSH_SPACE, PUSH_REGISTER)
}

/// SPIRV-Cross's `hlsl` as DXC is to read it.
#[cfg(any(feature = "cli", all(feature = "library", windows)))]
fn finish(hlsl: &str, stage: Stage) -> String {
    math::as_spirv(match stage {
        Stage::Vertex => link::vertex(hlsl),
        Stage::Fragment => link::fragment(hlsl),
        Stage::Compute => hlsl.to_owned(),
    })
}

/// Both builds of `spirv`, by `one`'s translation for a model.
#[cfg(any(feature = "cli", all(feature = "library", windows)))]
fn both(stage: Stage, mut one: impl FnMut(Model) -> Result<Vec<u8>>) -> Result<Built> {
    let floor = one(Model::FLOOR)?;
    let counts = stage == Stage::Vertex && Uses::of(&floor)?.bases;
    Ok(Built {
        draw_parameters: counts.then(|| one(Model::DRAW_PARAMETERS)).transpose()?,
        floor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_name_their_targets() {
        assert_eq!(Model::FLOOR.profile(Stage::Fragment), "ps_6_0");
        assert_eq!(Model::DRAW_PARAMETERS.profile(Stage::Vertex), "vs_6_8");
        assert_eq!(Model::DRAW_PARAMETERS.number(), 68);
        assert!(Model::FLOOR < Model::DRAW_PARAMETERS);
    }
}
