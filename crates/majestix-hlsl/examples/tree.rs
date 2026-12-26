//! Translates every `*.spv` under a directory with the DLLs, on all cores,
//! and lists what fails and how long one takes:
//!
//! ```text
//! cargo run -p majestix-hlsl --features library --example tree -- <dir> [5_0|6_8]
//! ```

#[cfg(not(windows))]
fn main() {
    println!("Windows only");
}

#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use majestix_core::translate::execution_model;
    use majestix_hlsl::{Model, Stage, library::Library};

    fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                collect(&path, out)?;
            } else if path.extension().is_some_and(|e| e == "spv") {
                out.push(path);
            }
        }
        Ok(())
    }

    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("usage: tree <dir> [5_0|6_8]")?;
    let model = match args.next().as_deref() {
        Some("5_0") => Model::FLAT,
        Some("6_8") => Model::DRAW_PARAMETERS,
        _ => Model::FLOOR,
    };
    let sdk = std::env::var_os("VULKAN_SDK").map(|s| Path::new(&s).join("Bin"));
    let library = Library::load(sdk.as_deref())?;
    let mut files = Vec::new();
    collect(Path::new(&dir), &mut files)?;
    let (next, failed) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let times = Mutex::new(Vec::new());
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let bytes = std::fs::read(path).unwrap_or_default();
                    let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                        .map(|&w| u32::from_le_bytes(w))
                        .collect();
                    let stage = match execution_model(&words) {
                        Some(0) => Stage::Vertex,
                        Some(4) => Stage::Fragment,
                        Some(5) => Stage::Compute,
                        _ => continue,
                    };
                    let one = Instant::now();
                    let built = if model == Model::FLAT {
                        library.build_flat(&words, stage).map(|f| f.code)
                    } else {
                        library.build_for(&words, stage, model)
                    };
                    times.lock().expect("no panic").push(one.elapsed());
                    if let Err(e) = built {
                        let said = e.to_string();
                        let line = said.lines().next().unwrap_or_default().to_owned();
                        let mut failed = failed.lock().expect("no panic");
                        failed.push(format!("{}: {line}", path.display()));
                    }
                }
            });
        }
    });
    let (mut times, failed) = (times.into_inner()?, failed.into_inner()?);
    times.sort_unstable();
    for line in failed.iter().take(40) {
        println!("{line}");
    }
    let at = |part: usize| times.get(times.len() * part / 100).copied();
    println!(
        "{} built, {} failed in {:.1?}; one takes {:?} (median), {:?} (99%)",
        times.len() - failed.len(),
        failed.len(),
        started.elapsed(),
        at(50).unwrap_or(Duration::ZERO),
        at(99).unwrap_or(Duration::ZERO),
    );
    Ok(())
}
