//! Builds a directory of SPIR-V as DXIL with the Vulkan SDK's tools, and
//! where a third directory is named for shader model 5.0 into it:
//!
//! ```text
//! cargo run -p majestix-hlsl --features cli --example dxil -- <spirv dir> <out dir> [<5.0 dir>]
//! ```
//!
//! `quad.vert.spv` becomes `quad.vert.dxil`, and `quad.vert.6_8.dxil`
//! beside it where the shader reads its draw's first vertex or instance;
//! `quad.vert.dxbc` is a sealed `Flat`.

use std::error::Error;
use std::path::Path;

use majestix_hlsl::{Stage, cli::Tools};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(from), Some(to)) = (args.next(), args.next()) else {
        return Err("usage: dxil <spirv dir> <out dir> [<5.0 dir>]".into());
    };
    let flat = args.next();
    let to = Path::new(&to);
    let scratch = std::env::temp_dir().join(format!("majestix-dxil-{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;
    let tools = Tools::default();
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "spv") {
            continue;
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let stage = match name.rsplit('.').next() {
            Some("vert") => Stage::Vertex,
            Some("frag") => Stage::Fragment,
            Some("comp") => Stage::Compute,
            _ => continue,
        };
        let words: Vec<u32> = std::fs::read(&path)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let built = tools.build(&words, stage, &scratch, &name)?;
        std::fs::write(to.join(format!("{name}.dxil")), &built.floor)?;
        if let Some(bytes) = &built.draw_parameters {
            std::fs::write(to.join(format!("{name}.6_8.dxil")), bytes)?;
        }
        if let Some(flat) = &flat {
            let built = tools.build_flat(&words, stage, &scratch, &name)?;
            std::fs::write(Path::new(flat).join(format!("{name}.dxbc")), built.seal())?;
        }
        println!("{name}: {} bytes", built.floor.len());
    }
    std::fs::remove_dir_all(&scratch)?;
    Ok(())
}
