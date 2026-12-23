//! With the Vulkan SDK's `spirv-cross` and `dxc`, for build scripts.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::error::{Error, Result};
use crate::{BASES_REGISTER, Built, Model, PUSH_SPACE, Stage, both, prepare};

/// The two programs.
#[derive(Debug, Clone)]
pub struct Tools {
    pub spirv_cross: PathBuf,
    pub dxc: PathBuf,
}

impl Default for Tools {
    /// From the SDK `VULKAN_SDK` names, else from `PATH`.
    fn default() -> Self {
        let sdk = std::env::var_os("VULKAN_SDK").map(PathBuf::from);
        let tool = |name: &str| {
            let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
            sdk.iter()
                .flat_map(|s| [s.join("Bin"), s.join("bin")])
                .map(|dir| dir.join(&file))
                .find(|p| p.is_file())
                .unwrap_or_else(|| PathBuf::from(name))
        };
        Self {
            spirv_cross: tool("spirv-cross"),
            dxc: tool("dxc"),
        }
    }
}

/// Runs `command`; what it printed when it failed.
fn run(command: &mut Command, what: &'static str) -> Result<std::result::Result<(), String>> {
    let out = command.output().map_err(|e| Error::Missing {
        what,
        why: e.to_string(),
    })?;
    if out.status.success() {
        return Ok(Ok(()));
    }
    let said = [out.stdout, out.stderr].concat();
    Ok(Err(String::from_utf8_lossy(&said).trim().to_owned()))
}

fn io(what: &'static str) -> impl FnOnce(std::io::Error) -> Error {
    move |e| Error::Missing {
        what,
        why: e.to_string(),
    }
}

impl Tools {
    /// `spirv` as DXIL, its files named after `name` in `dir`.
    ///
    /// # Errors
    ///
    /// What a tool said, or that it isn't there.
    pub fn build(&self, spirv: &[u32], stage: Stage, dir: &Path, name: &str) -> Result<Built> {
        let spv = dir.join(format!("{name}.dx.spv"));
        let bytes: Vec<u8> = prepare(spirv)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        std::fs::write(&spv, bytes).map_err(io("the output directory"))?;
        both(stage, |model| self.one(&spv, stage, model, dir, name))
    }

    fn one(
        &self,
        spv: &Path,
        stage: Stage,
        model: Model,
        dir: &Path,
        name: &str,
    ) -> Result<Vec<u8>> {
        let profile = model.profile(stage);
        let hlsl = dir.join(format!("{name}.{profile}.hlsl"));
        let dxil = dir.join(format!("{name}.{profile}.dxil"));
        let mut cross = Command::new(&self.spirv_cross);
        cross.arg(spv).arg("--hlsl");
        cross.args(["--shader-model", &model.number().to_string()]);
        if stage == Stage::Vertex {
            cross.arg("--flip-vert-y");
            cross.arg("--hlsl-support-nonzero-basevertex-baseinstance");
            cross.arg("--hlsl-basevertex-baseinstance-binding");
            cross.args([BASES_REGISTER.to_string(), PUSH_SPACE.to_string()]);
        }
        cross.arg("--output").arg(&hlsl);
        run(&mut cross, "spirv-cross")?.map_err(Error::Cross)?;
        let text = std::fs::read_to_string(&hlsl).map_err(io("spirv-cross's output"))?;
        let text = text.replace("\r\n", "\n");
        std::fs::write(&hlsl, crate::finish(&text, stage)).map_err(io("the output directory"))?;
        let mut dxc = Command::new(&self.dxc);
        dxc.args(["-nologo", "-T", &profile, "-E", "main"])
            .args(crate::DXC_ARGS)
            .arg("-Fo")
            .arg(&dxil)
            .arg(&hlsl);
        run(&mut dxc, "dxc")?.map_err(Error::Compile)?;
        std::fs::read(&dxil).map_err(io("dxc's output"))
    }
}
