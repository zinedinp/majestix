//! What backends that translate SPIR-V into a language binding by name
//! (GL's GLSL; HLSL for D3D11) agree on, and the pass that writes those
//! names into SPIR-V before a translator such as SPIRV-Cross reads it:
//!
//! - a uniform or storage block of set `S`, binding `B`: its block (the
//!   struct type) named [`binding_name`]`(S, B)`, `_s0_b1`;
//! - a texture, sampler, image or texel buffer: the variable, likewise;
//! - the push constant block: [`PUSH_BLOCK`];
//! - what one stage hands the next at location `N` (vertex outputs,
//!   fragment inputs): [`varying_name`]`(N)`, so stages link by name where
//!   Vulkan links them by location.
//!
//! The pass takes the decorations, not the names a compiler kept (an
//! optimizing `glslc -O` keeps none), so the sources may name things as
//! they like.

use std::collections::HashMap;

/// The block push constants live in.
pub const PUSH_BLOCK: &str = "_push";

/// The name of set `set`, binding `binding`.
#[must_use]
pub fn binding_name(set: u32, binding: u32) -> String {
    format!("_s{set}_b{binding}")
}

/// The name of what passes between stages at `location`.
#[must_use]
pub fn varying_name(location: u32) -> String {
    format!("_v{location}")
}

mod op {
    pub const NAME: u16 = 5;
    pub const ENTRY_POINT: u16 = 15;
    pub const TYPE_POINTER: u16 = 32;
    pub const VARIABLE: u16 = 59;
    pub const DECORATE: u16 = 71;
    /// What may come before names: capabilities, extensions, imports,
    /// the memory model, entry points, execution modes, sources.
    pub const BEFORE_NAMES: [u16; 11] = [17, 10, 11, 14, 15, 16, 331, 7, 4, 3, 2];
}

mod decoration {
    pub const LOCATION: u32 = 30;
    pub const BINDING: u32 = 33;
    pub const SET: u32 = 34;
}

mod class {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
}

const VERTEX: u32 = 0;
const FRAGMENT: u32 = 4;

/// One instruction: its opcode and operands.
fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u16, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let head = *words.get(at)?;
        let count = (head >> 16) as usize;
        let end = at + count.max(1);
        let operands = words.get(at + 1..end)?;
        let item = (at, (head & 0xFFFF) as u16, operands);
        at = end;
        Some(item)
    })
}

/// A literal string's words, nul-terminated and padded.
fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// `words` (one module, one entry point) with names as this module's
/// convention says; everything else as it was.
///
/// # Panics
///
/// When `words` isn't SPIR-V.
#[must_use]
pub fn rename(words: &[u32]) -> Vec<u32> {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let mut model = None;
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    let mut decorations: HashMap<(u32, u32), u32> = HashMap::new();
    for (_, opcode, ops) in instructions(words) {
        match opcode {
            op::ENTRY_POINT if model.is_none() => model = ops.first().copied(),
            op::TYPE_POINTER if ops.len() >= 3 => {
                pointers.insert(ops[0], (ops[1], ops[2]));
            }
            op::VARIABLE if ops.len() >= 3 => variables.push((ops[0], ops[1], ops[2])),
            op::DECORATE if ops.len() >= 3 => {
                decorations.insert((ops[0], ops[1]), ops[2]);
            }
            _ => {}
        }
    }
    let mut names: HashMap<u32, String> = HashMap::new();
    for (pointer, id, storage) in variables {
        let pointee = pointers.get(&pointer).map(|&(_, t)| t);
        let set = decorations.get(&(id, decoration::SET)).copied();
        let binding = decorations.get(&(id, decoration::BINDING)).copied();
        let location = decorations.get(&(id, decoration::LOCATION)).copied();
        match storage {
            class::UNIFORM | class::STORAGE_BUFFER => {
                if let (Some(s), Some(b), Some(t)) = (set, binding, pointee) {
                    names.insert(t, binding_name(s, b));
                }
            }
            class::UNIFORM_CONSTANT => {
                if let (Some(s), Some(b)) = (set, binding) {
                    names.insert(id, binding_name(s, b));
                }
            }
            class::PUSH_CONSTANT => {
                if let Some(t) = pointee {
                    names.insert(t, PUSH_BLOCK.to_owned());
                }
            }
            class::INPUT if model != Some(VERTEX) => {
                if let Some(l) = location {
                    names.insert(id, varying_name(l));
                }
            }
            class::OUTPUT if model != Some(FRAGMENT) => {
                if let Some(l) = location {
                    names.insert(id, varying_name(l));
                }
            }
            _ => {}
        }
    }
    // The names go where the old ones were: after the sources, before
    // whatever follows the debug names.
    let mut out = words[..5].to_vec();
    let mut placed = false;
    for (at, opcode, ops) in instructions(words) {
        let raw = &words[at..at + 1 + ops.len()];
        if opcode == op::NAME && ops.first().is_some_and(|t| names.contains_key(t)) {
            continue;
        }
        if !placed && opcode != op::NAME && !op::BEFORE_NAMES.contains(&opcode) {
            let mut sorted: Vec<_> = names.iter().collect();
            sorted.sort();
            for (&target, name) in sorted {
                let text = string_words(name);
                let count = u32::try_from(2 + text.len()).expect("a short name");
                out.push((count << 16) | u32::from(op::NAME));
                out.push(target);
                out.extend(text);
            }
            placed = true;
        }
        out.extend_from_slice(raw);
    }
    out
}

/// The names `words` gives, by id: what [`rename`] leaves, for tests and
/// checks.
#[must_use]
pub fn names(words: &[u32]) -> HashMap<u32, String> {
    instructions(words)
        .filter(|&(_, opcode, ops)| opcode == op::NAME && !ops.is_empty())
        .map(|(_, _, ops)| {
            let bytes: Vec<u8> = ops[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            (ops[0], String::from_utf8_lossy(&bytes[..end]).into_owned())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-made fragment shader module: a uniform block at set 0
    /// binding 1, a sampler at set 1 binding 2, push constants, an input
    /// at location 3, an output at location 0; the block named `Old`.
    fn module() -> Vec<u32> {
        let i = |op: u16, ops: &[u32]| {
            let mut v = vec![(u32::try_from(1 + ops.len()).unwrap() << 16) | u32::from(op)];
            v.extend_from_slice(ops);
            v
        };
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
        w.extend(i(17, &[1])); // OpCapability Shader
        w.extend(i(14, &[0, 1])); // OpMemoryModel
        w.extend(i(op::ENTRY_POINT, &[FRAGMENT, 1, 0x6E69_616D, 0]));
        let mut name = vec![10];
        name.extend(string_words("Old"));
        w.extend(i(op::NAME, &name));
        for (var, d, v) in [(20, decoration::SET, 0), (20, decoration::BINDING, 1)] {
            w.extend(i(op::DECORATE, &[var, d, v]));
        }
        for (var, d, v) in [(21, decoration::SET, 1), (21, decoration::BINDING, 2)] {
            w.extend(i(op::DECORATE, &[var, d, v]));
        }
        w.extend(i(op::DECORATE, &[23, decoration::LOCATION, 3]));
        w.extend(i(op::DECORATE, &[24, decoration::LOCATION, 0]));
        w.extend(i(op::TYPE_POINTER, &[30, class::UNIFORM, 10]));
        w.extend(i(op::TYPE_POINTER, &[31, class::UNIFORM_CONSTANT, 11]));
        w.extend(i(op::TYPE_POINTER, &[32, class::PUSH_CONSTANT, 12]));
        w.extend(i(op::TYPE_POINTER, &[33, class::INPUT, 13]));
        w.extend(i(op::TYPE_POINTER, &[34, class::OUTPUT, 13]));
        w.extend(i(op::VARIABLE, &[30, 20, class::UNIFORM]));
        w.extend(i(op::VARIABLE, &[31, 21, class::UNIFORM_CONSTANT]));
        w.extend(i(op::VARIABLE, &[32, 22, class::PUSH_CONSTANT]));
        w.extend(i(op::VARIABLE, &[33, 23, class::INPUT]));
        w.extend(i(op::VARIABLE, &[34, 24, class::OUTPUT]));
        w
    }

    #[test]
    fn names_follow_the_decorations() {
        let out = rename(&module());
        let n = names(&out);
        assert_eq!(n[&10], "_s0_b1");
        assert_eq!(n[&21], "_s1_b2");
        assert_eq!(n[&12], "_push");
        assert_eq!(n[&23], "_v3");
        // A fragment output keeps its name: it binds by location.
        assert!(!n.contains_key(&24));
        assert_eq!(n.len(), 4, "the old name is gone");
        // Names come before the decorations.
        let first_decorate = instructions(&out).position(|(_, op, _)| op == op::DECORATE);
        let ops: Vec<u16> = instructions(&out).map(|(_, op, _)| op).collect();
        let last_name = ops.iter().rposition(|&op| op == op::NAME);
        assert!(last_name < first_decorate);
    }
}
