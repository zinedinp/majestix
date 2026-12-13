//! Programs: GLSL compiled and linked, and SPIR-V's sets and bindings
//! resolved to GL's flat slots.
//!
//! The GLSL is the host's (SPIRV-Cross output, or hand-written), named by
//! a convention this layer resolves after linking, so it works without
//! `layout(binding)` (GL 3.3, GLES 3.0):
//!
//! - set `S`, binding `B` (`majestix_core::translate`, whose `rename` writes
//!   these names into SPIR-V for SPIRV-Cross): a uniform or storage block whose block name is
//!   [`binding_name`]`(S, B)` (`_s0_b1`), or a sampler or image uniform of
//!   that name;
//! - push constants: a std140 uniform block named [`PUSH_BLOCK`];
//! - `SPIRV_Cross_BaseInstance`: set to each draw's first instance where
//!   `gl_BaseInstance` is missing. Where this layer emulates base instances
//!   (no [`Capability::BaseInstance`](numerobis::gl::Capability::BaseInstance)),
//!   SPIRV-Cross's `GL_ARB_shader_draw_parameters` branch is switched off,
//!   so the uniform is used even where the driver has the extension;
//! - specialization constant `N`: the macro `SPIRV_CROSS_CONSTANT_ID_N`,
//!   defined after `#version` (SPIRV-Cross reads it, with its default where
//!   undefined).

use std::borrow::Cow;
use std::fmt::Write as _;

use glow::{HasContext, NativeProgram, NativeShader, NativeUniformLocation};
use majestix_core::desc::{Constant, FlatSlot, LayoutEntry, SlotClass, flatten};

use super::cache;
use crate::{Device, Error, Result};

pub use majestix_core::translate::{PUSH_BLOCK, binding_name};

/// The uniform buffer binding of the push constant block; set bindings
/// start after it.
pub(crate) const PUSH_SLOT: u32 = 0;

/// What linking left: the program, where each binding landed, and the
/// uniform it sets for base instances.
#[derive(Debug)]
pub(crate) struct Program {
    pub raw: NativeProgram,
    pub slots: Vec<FlatSlot>,
    pub base_instance: Option<NativeUniformLocation>,
}

impl Program {
    /// The GL binding point of a flat slot: uniform buffers after the push
    /// block, the rest as numbered.
    pub(crate) const fn unit(slot: &FlatSlot) -> u32 {
        match slot.kind.slot_class() {
            SlotClass::Uniform => slot.slot + 1,
            _ => slot.slot,
        }
    }

    /// The slot of `set`, `binding`.
    pub(crate) fn slot(&self, set: u32, binding: u32) -> Option<&FlatSlot> {
        self.slots
            .iter()
            .find(|s| s.set == set && s.binding == binding)
    }
}

/// Another name set `set`, binding `binding` goes by in a program: a
/// uniform or storage block's block name, or a sampler's or image's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias<'a> {
    pub name: &'a str,
    pub set: u32,
    pub binding: u32,
}

/// One stage's source.
pub(crate) struct Stage<'a> {
    pub kind: u32,
    pub name: &'static str,
    pub source: Cow<'a, str>,
}

/// `source` with SPIRV-Cross's `GL_ARB_shader_draw_parameters` branches
/// off: draws whose base instance is emulated set the uniform instead.
pub(crate) fn without_draw_parameters(source: Cow<'_, str>) -> Cow<'_, str> {
    const BRANCH: &str = "#ifdef GL_ARB_shader_draw_parameters";
    if source.contains(BRANCH) {
        Cow::Owned(source.replace(
            BRANCH,
            "#if 0 // GL_ARB_shader_draw_parameters: base instance emulated",
        ))
    } else {
        source
    }
}

/// `source` with `constants` defined as SPIRV-Cross names them, after the
/// `#version` line (or at the top without one).
pub(crate) fn specialize<'a>(source: &'a str, constants: &[(u32, Constant)]) -> Cow<'a, str> {
    if constants.is_empty() {
        return Cow::Borrowed(source);
    }
    let mut defines = String::new();
    for &(id, value) in constants {
        let _ = match value {
            Constant::Bool(b) => writeln!(defines, "#define SPIRV_CROSS_CONSTANT_ID_{id} {b}"),
            Constant::Int(i) => writeln!(defines, "#define SPIRV_CROSS_CONSTANT_ID_{id} {i}"),
            Constant::Uint(u) => writeln!(defines, "#define SPIRV_CROSS_CONSTANT_ID_{id} {u}u"),
            Constant::Float(f) => writeln!(defines, "#define SPIRV_CROSS_CONSTANT_ID_{id} {f:?}"),
        };
    }
    let at = if source.trim_start().starts_with("#version") {
        source.find('\n').map_or(source.len(), |n| n + 1)
    } else {
        0
    };
    let (head, tail) = source.split_at(at);
    let newline = if head.is_empty() || head.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    Cow::Owned(format!("{head}{newline}{defines}{tail}"))
}

/// A program compiling and linking: started, not yet waited on. Where the
/// driver compiles in parallel, many run at once until [`finish`]ed.
pub(crate) struct Pending {
    program: NativeProgram,
    /// Its shaders, with their stages' names, until finished.
    shaders: Vec<(NativeShader, &'static str)>,
    /// What to compile, should the cached binary be refused.
    stages: Vec<Stage<'static>>,
    /// Its key in the program cache, while the cache is on.
    key: Option<u128>,
    /// Loaded from a binary, not compiled.
    cached: bool,
}

/// Starts `stages`: from the program cache where it has them, else
/// compiled and linked without waiting on either.
pub(crate) fn start(device: &Device, stages: Vec<Stage<'static>>) -> Result<Pending> {
    let gl = device.gl();
    let cache = device.program_cache().borrow();
    let key = cache.on().then(|| cache::key(&stages));
    // SAFETY: a fresh program, deleted on failure.
    let program = unsafe { gl.create_program() }.map_err(Error::Create)?;
    if let Some(binary) = key.and_then(|k| cache.get(k)) {
        // SAFETY: a fresh program; a format the driver lists.
        unsafe { gl.program_binary(program, binary) };
        return Ok(Pending {
            program,
            shaders: Vec::new(),
            stages,
            key,
            cached: true,
        });
    }
    drop(cache);
    // SAFETY: a fresh program, deleted on failure.
    match unsafe { compile_and_link(gl, program, &stages, key.is_some()) } {
        Ok(shaders) => Ok(Pending {
            program,
            shaders,
            stages,
            key,
            cached: false,
        }),
        Err(e) => {
            // SAFETY: the program made above, nothing else holds it.
            unsafe { gl.delete_program(program) };
            Err(e)
        }
    }
}

/// Whether [`finish`] would return without waiting on the driver: always
/// where it doesn't compile in parallel.
pub(crate) fn ready(device: &Device, pending: &Pending) -> bool {
    // SAFETY: a query on a live program.
    !device.compiles_in_parallel()
        || unsafe { device.gl().get_program_completion_status(pending.program) }
}

/// Waits for `pending`, keeps its binary, binds `sets` by the naming
/// convention.
pub(crate) fn finish(
    device: &Device,
    mut pending: Pending,
    sets: &[&[LayoutEntry]],
    aliases: &[Alias<'_>],
) -> Result<Program> {
    let gl = device.gl();
    let mut cache = device.program_cache().borrow_mut();
    // SAFETY: `pending`'s own objects; each is deleted on every path out.
    unsafe {
        let mut linked = gl.get_program_link_status(pending.program);
        if pending.cached && linked {
            cache.stats.hits += 1;
        } else if pending.cached {
            // The driver's own cache moved on: compile after all.
            cache.stats.rejected += 1;
            if let Some(key) = pending.key {
                cache.remove(key);
            }
            gl.delete_program(pending.program);
            pending.program = gl.create_program().map_err(Error::Create)?;
            pending.cached = false;
            match compile_and_link(gl, pending.program, &pending.stages, true) {
                Ok(shaders) => pending.shaders = shaders,
                Err(e) => {
                    gl.delete_program(pending.program);
                    return Err(e);
                }
            }
            linked = gl.get_program_link_status(pending.program);
        } else if pending.key.is_some() {
            cache.stats.misses += 1;
        }
        let program = pending.program;
        let failed = (!linked).then(|| failure(gl, &pending));
        for (shader, _) in pending.shaders.drain(..) {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        if let Some(e) = failed {
            gl.delete_program(program);
            return Err(e);
        }
        if let (Some(key), false) = (pending.key, pending.cached)
            && let Some(binary) = gl.get_program_binary(program)
            && !binary.buffer.is_empty()
        {
            cache.insert(key, binary);
        }
        drop(cache);
        let slots = flatten(sets);
        bind(gl, program, &slots, aliases);
        let base_instance = gl.get_uniform_location(program, "SPIRV_Cross_BaseInstance");
        Ok(Program {
            raw: program,
            slots,
            base_instance,
        })
    }
}

/// Deletes what `pending` made, unfinished.
pub(crate) fn discard(device: &Device, pending: Pending) {
    let gl = device.gl();
    // SAFETY: `pending`'s own objects, nothing else holds them.
    unsafe {
        for (shader, _) in pending.shaders {
            gl.delete_shader(shader);
        }
        gl.delete_program(pending.program);
    }
}

/// Why a program didn't link: the first stage that didn't compile, else
/// the linker's log.
unsafe fn failure(gl: &glow::Context, pending: &Pending) -> Error {
    // SAFETY: queries on `pending`'s live objects.
    unsafe {
        for &(shader, stage) in &pending.shaders {
            if !gl.get_shader_compile_status(shader) {
                return Error::Compile {
                    stage,
                    log: gl.get_shader_info_log(shader),
                };
            }
        }
        Error::Link(gl.get_program_info_log(pending.program))
    }
}

/// Compiles `stages` into `program` and links it, asking no status: with
/// `KHR_parallel_shader_compile` the driver works on while the host goes
/// on. `retrievable` asks for its binary to be kept.
unsafe fn compile_and_link(
    gl: &glow::Context,
    program: NativeProgram,
    stages: &[Stage<'_>],
    retrievable: bool,
) -> Result<Vec<(NativeShader, &'static str)>> {
    // SAFETY: fresh shaders, deleted on failure; `program` is the caller's.
    unsafe {
        let mut shaders = Vec::with_capacity(stages.len());
        for stage in stages {
            let shader = match gl.create_shader(stage.kind) {
                Ok(s) => s,
                Err(e) => {
                    for (s, _) in shaders {
                        gl.delete_shader(s);
                    }
                    return Err(Error::Create(e));
                }
            };
            gl.shader_source(shader, &stage.source);
            gl.compile_shader(shader);
            gl.attach_shader(program, shader);
            shaders.push((shader, stage.name));
        }
        if retrievable {
            gl.program_binary_retrievable_hint(program, true);
        }
        gl.link_program(program);
        Ok(shaders)
    }
}

/// Points every named block and sampler at its flat slot. Names the
/// linker dropped (unused) are skipped.
unsafe fn bind(
    gl: &glow::Context,
    program: NativeProgram,
    slots: &[FlatSlot],
    aliases: &[Alias<'_>],
) {
    // SAFETY: a linked program, current for the sampler uniforms.
    unsafe {
        if let Some(index) = gl.get_uniform_block_index(program, PUSH_BLOCK) {
            gl.uniform_block_binding(program, index, PUSH_SLOT);
        }
        gl.use_program(Some(program));
        let named = slots
            .iter()
            .map(|s| (*s, binding_name(s.set, s.binding)))
            .chain(aliases.iter().filter_map(|a| {
                slots
                    .iter()
                    .find(|s| s.set == a.set && s.binding == a.binding)
                    .map(|s| (*s, a.name.to_owned()))
            }));
        for (slot, name) in named {
            let unit = Program::unit(&slot);
            match slot.kind.slot_class() {
                SlotClass::Uniform => {
                    if let Some(index) = gl.get_uniform_block_index(program, &name) {
                        gl.uniform_block_binding(program, index, unit);
                    }
                }
                SlotClass::Storage => {
                    if let Some(index) = gl.get_shader_storage_block_index(program, &name) {
                        gl.shader_storage_block_binding(program, index, unit);
                    }
                }
                SlotClass::Texture | SlotClass::Image => {
                    if let Some(at) = gl.get_uniform_location(program, &name) {
                        gl.uniform_1_i32(Some(&at), crate::convert::int32(unit));
                    }
                }
            }
        }
        gl.use_program(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majestix_core::desc::BindingKind;

    #[test]
    fn names_and_units_follow_the_convention() {
        assert_eq!(binding_name(1, 2), "_s1_b2");
        let set = [
            LayoutEntry {
                binding: 0,
                kind: BindingKind::Uniform,
            },
            LayoutEntry {
                binding: 1,
                kind: BindingKind::SampledTexture,
            },
        ];
        let slots = flatten(&[&set]);
        let units: Vec<u32> = slots.iter().map(Program::unit).collect();
        // The uniform block comes after the push block's binding 0.
        assert_eq!(units, [1, 0]);
    }

    #[test]
    fn constants_follow_the_version_line() {
        let src = "#version 330 core\nvoid main() {}\n";
        let out = specialize(src, &[(0, Constant::Uint(3)), (2, Constant::Float(1.0))]);
        assert_eq!(
            out,
            "#version 330 core\n\
             #define SPIRV_CROSS_CONSTANT_ID_0 3u\n\
             #define SPIRV_CROSS_CONSTANT_ID_2 1.0\n\
             void main() {}\n"
        );
        assert!(matches!(specialize(src, &[]), Cow::Borrowed(_)));
        let bare = specialize("void main() {}", &[(1, Constant::Bool(true))]);
        assert!(bare.starts_with("#define SPIRV_CROSS_CONSTANT_ID_1 true\n"));
    }

    #[test]
    fn emulated_base_instances_skip_draw_parameters() {
        let src = "#ifdef GL_ARB_shader_draw_parameters\nX\n#endif\n";
        let out = without_draw_parameters(Cow::Borrowed(src));
        assert!(out.starts_with("#if 0"));
        let plain = without_draw_parameters(Cow::Borrowed("void main() {}"));
        assert!(matches!(plain, Cow::Borrowed(_)));
    }
}
