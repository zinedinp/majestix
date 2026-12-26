//! Real shaders through the SDK's tools, and through its DLLs, which must
//! bind alike. Skipped without the SDK.

use std::path::Path;

use majestix_hlsl::cli::Tools;
use majestix_hlsl::{Error, Stage, Uses};

fn spirv(name: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../majestix-conformance/shaders/vulkan")
        .join(format!("{name}.spv"));
    let bytes = std::fs::read(path).expect("a conformance shader");
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|&w| u32::from_le_bytes(w)).collect()
}

/// What a shader uses: written bindings, push constants, bases.
type Use = (&'static [(u32, u32)], bool, bool);

const SHADERS: [(&str, Stage, Use); 6] = [
    ("quad.vert", Stage::Vertex, (&[], true, true)),
    ("quad.frag", Stage::Fragment, (&[], true, false)),
    ("instance.vert", Stage::Vertex, (&[], false, true)),
    ("sample.frag", Stage::Fragment, (&[], false, false)),
    ("fill.comp", Stage::Compute, (&[(0, 0)], true, false)),
    ("general.comp", Stage::Compute, (&[(0, 0)], false, false)),
];

#[test]
fn shaders_bind_by_the_register_rule() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (name, stage, (written, push, bases)) in SHADERS {
        let words = spirv(name);
        let built = match Tools::default().build(&words, stage, dir, name) {
            Err(Error::Missing { what, why }) => {
                println!("no {what} ({why}): skipped");
                return;
            }
            other => other.expect(name),
        };
        let uses = Uses::of(&built.floor).expect("a container");
        assert_eq!(uses.written, written, "{name}");
        assert_eq!((uses.push, uses.bases), (push, bases), "{name}");
        assert_eq!(built.draw_parameters.is_some(), bases, "{name}");
        if let Some(modern) = &built.draw_parameters {
            let uses = Uses::of(modern).expect("a container");
            assert_eq!((uses.push, uses.bases), (push, false), "{name} at 6.8");
        }
        #[cfg(all(feature = "library", windows))]
        {
            let sdk = std::env::var_os("VULKAN_SDK").map(|s| Path::new(&s).join("Bin"));
            let library =
                majestix_hlsl::library::Library::load(sdk.as_deref()).expect("the SDK's DLLs");
            let loaded = library.build(&words, stage).expect(name);
            assert_eq!(Uses::of(&loaded.floor).expect("a container"), uses);
            assert_eq!(loaded.draw_parameters.is_some(), bases, "{name}");
        }
    }
}

/// Specialization constants become the values a build is made with.
#[test]
#[cfg(all(feature = "library", windows))]
fn constants_change_the_build() {
    use majestix_core::desc::Constant;
    use majestix_core::translate;
    use majestix_hlsl::Model;

    const SOURCE: &str = "#version 450
layout(constant_id = 0) const float CUT = 0.1;
layout(constant_id = 2) const uint FUNC = 0u;
layout(location = 0) in vec4 v;
layout(location = 0) out vec4 color;
void main() {
    if (FUNC == 1u && v.a <= CUT) discard;
    color = v;
}";
    let Some(bin) = std::env::var_os("VULKAN_SDK").map(|s| Path::new(&s).join("Bin")) else {
        println!("no SDK: skipped");
        return;
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (glsl, spv) = (dir.join("constants.frag"), dir.join("constants.spv"));
    std::fs::write(&glsl, SOURCE).expect("written");
    let done = std::process::Command::new(bin.join("glslc"))
        .args(["--target-env=vulkan1.0", "-O", "-o"])
        .args([&spv, &glsl])
        .status();
    assert!(done.is_ok_and(|s| s.success()), "glslc");
    let bytes = std::fs::read(&spv).expect("SPIR-V");
    let words = bytes.as_chunks::<4>().0;
    let words: Vec<u32> = words.iter().map(|&w| u32::from_le_bytes(w)).collect();
    assert_eq!(translate::execution_model(&words), Some(4));
    let library = majestix_hlsl::library::Library::load(Some(&bin)).expect("the SDK's DLLs");
    let build = |constants: &[(u32, Constant)]| {
        library
            .build_for(
                &translate::specialize(&words, constants),
                Stage::Fragment,
                Model::FLOOR,
            )
            .expect("DXIL")
    };
    let (never, tested) = (build(&[]), build(&[(2, Constant::Uint(1))]));
    assert_ne!(never, tested);
    let half = [(0, Constant::Float(0.5)), (2, Constant::Uint(1))];
    assert_ne!(tested, build(&half));
    assert_eq!(build(&half), build(&half));
    // What the test doesn't reach changes nothing.
    assert_eq!(never, build(&[(0, Constant::Float(0.5))]));
}

/// Shader model 5.0: the same shaders bind the same, by registers dealt
/// out per stage.
#[test]
#[cfg(windows)]
fn flat_shaders_say_where_things_are() {
    use majestix_hlsl::flat::{Class, Flat};

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (name, stage, (written, push, bases)) in SHADERS {
        let words = spirv(name);
        let flat = match Tools::default().build_flat(&words, stage, dir, name) {
            Err(Error::Missing { what, why }) => {
                println!("no {what} ({why}): skipped");
                return;
            }
            other => other.expect(name),
        };
        let wrote: Vec<_> = (flat.places.iter())
            .filter(|p| p.class == Class::Write)
            .map(|p| (p.set, p.binding))
            .collect();
        assert_eq!(wrote, written, "{name}");
        assert_eq!((flat.push.is_some(), flat.bases.is_some()), (push, bases));
        assert_eq!(Flat::open(&flat.seal()).expect("sealed"), flat);
        if name == "sample.frag" {
            let texture = flat.places.iter().find(|p| p.class == Class::Read);
            let texture = texture.expect("a texture");
            assert_eq!((texture.set, texture.binding), (0, 0));
            assert_eq!((texture.register, texture.sampler), (0, Some(0)));
        }
        #[cfg(feature = "library")]
        {
            let sdk = std::env::var_os("VULKAN_SDK").map(|s| Path::new(&s).join("Bin"));
            let library =
                majestix_hlsl::library::Library::load_flat(sdk.as_deref()).expect("the SDK's DLL");
            assert_eq!(library.build_flat(&words, stage).expect(name), flat);
        }
    }
}
