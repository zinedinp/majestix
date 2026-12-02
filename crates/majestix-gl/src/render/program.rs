//! Programs: GLSL compiled and linked, and SPIR-V's sets and bindings
//! resolved to GL's flat slots.
//!
//! The GLSL is the host's (SPIRV-Cross output, or hand-written), named by
//! a convention this layer resolves after linking, so it works without
//! `layout(binding)` (GL 3.3, GLES 3.0):
//!
//! - set `S`, binding `B`: a uniform or storage block whose block name is
//!   [`binding_name`]`(S, B)` (`_s0_b1`), or a sampler or image uniform of
//!   that name;
//! - push constants: a std140 uniform block named [`PUSH_BLOCK`];
//! - `SPIRV_Cross_BaseInstance`: set to each draw's first instance where
//!   `gl_BaseInstance` is missing.

use glow::{HasContext, NativeProgram, NativeUniformLocation};
use majestix_core::desc::{FlatSlot, LayoutEntry, SlotClass, flatten};

use crate::{Error, Result};

/// The uniform block push constants live in.
pub const PUSH_BLOCK: &str = "_push";

/// The uniform buffer binding of the push constant block; set bindings
/// start after it.
pub(crate) const PUSH_SLOT: u32 = 0;

/// The name a program gives set `set`, binding `binding`.
#[must_use]
pub fn binding_name(set: u32, binding: u32) -> String {
    format!("_s{set}_b{binding}")
}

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
        self.slots.iter().find(|s| s.set == set && s.binding == binding)
    }
}

/// One stage's source.
pub(crate) struct Stage<'a> {
    pub kind: u32,
    pub name: &'static str,
    pub source: &'a str,
}

/// Compiles and links `stages` and binds `sets` by the naming convention.
pub(crate) fn link(
    gl: &glow::Context,
    stages: &[Stage<'_>],
    sets: &[&[LayoutEntry]],
) -> Result<Program> {
    // SAFETY: fresh objects; every shader is deleted before returning.
    unsafe {
        let program = gl.create_program().map_err(Error::Create)?;
        let mut shaders = Vec::with_capacity(stages.len());
        for stage in stages {
            let shader = match compile(gl, stage) {
                Ok(s) => s,
                Err(e) => {
                    for s in shaders {
                        gl.delete_shader(s);
                    }
                    gl.delete_program(program);
                    return Err(e);
                }
            };
            gl.attach_shader(program, shader);
            shaders.push(shader);
        }
        gl.link_program(program);
        for s in shaders {
            gl.detach_shader(program, s);
            gl.delete_shader(s);
        }
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(Error::Link(log));
        }
        let slots = flatten(sets);
        bind(gl, program, &slots);
        let base_instance = gl.get_uniform_location(program, "SPIRV_Cross_BaseInstance");
        Ok(Program {
            raw: program,
            slots,
            base_instance,
        })
    }
}

unsafe fn compile(gl: &glow::Context, stage: &Stage<'_>) -> Result<glow::NativeShader> {
    // SAFETY: a fresh shader, deleted on failure.
    unsafe {
        let shader = gl.create_shader(stage.kind).map_err(Error::Create)?;
        gl.shader_source(shader, stage.source);
        gl.compile_shader(shader);
        if gl.get_shader_compile_status(shader) {
            Ok(shader)
        } else {
            let log = gl.get_shader_info_log(shader);
            gl.delete_shader(shader);
            Err(Error::Compile {
                stage: stage.name,
                log,
            })
        }
    }
}

/// Points every named block and sampler at its flat slot. Names the
/// linker dropped (unused) are skipped.
unsafe fn bind(gl: &glow::Context, program: NativeProgram, slots: &[FlatSlot]) {
    // SAFETY: a linked program, current for the sampler uniforms.
    unsafe {
        if let Some(index) = gl.get_uniform_block_index(program, PUSH_BLOCK) {
            gl.uniform_block_binding(program, index, PUSH_SLOT);
        }
        gl.use_program(Some(program));
        for slot in slots {
            let name = binding_name(slot.set, slot.binding);
            let unit = Program::unit(slot);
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
            LayoutEntry { binding: 0, kind: BindingKind::Uniform },
            LayoutEntry { binding: 1, kind: BindingKind::SampledTexture },
        ];
        let slots = flatten(&[&set]);
        let units: Vec<u32> = slots.iter().map(Program::unit).collect();
        // The uniform block comes after the push block's binding 0.
        assert_eq!(units, [1, 0]);
    }
}
