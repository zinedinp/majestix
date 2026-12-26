//! Passes over SPIR-V before a translator such as SPIRV-Cross reads it.
//!
//! [`push_as_uniform`] gives push constants a set and binding, for a
//! language that binds everything by number (HLSL). [`rename`] writes the
//! names that backends binding by name (GL's GLSL) agree on:
//!
//! - a uniform or storage block of set `S`, binding `B`: its block (the
//!   struct type) named [`binding_name`]`(S, B)`, `_s0_b1`;
//! - a texture, sampler, image or texel buffer: the variable, likewise;
//! - the push constant block: [`PUSH_BLOCK`];
//! - what one stage hands the next at location `N` (vertex outputs,
//!   fragment inputs): [`varying_name`]`(N)`, so stages link by name where
//!   Vulkan links them by location.
//!
//! [`merge_aliases`] makes one of the textures that share a binding, which
//! HLSL doesn't allow.
//!
//! [`number_bindings`] gives every resource a binding of its own, for a
//! language without sets (HLSL below shader model 5.1).
//!
//! [`specialize`] writes specialization constants down, for a target that
//! has none (DXIL).
//!
//! [`rename`] takes the decorations, not the names a compiler kept (an
//! optimizing `glslc -O` keeps none), so the sources may name things as
//! they like.

use std::collections::HashMap;

use crate::desc::Constant;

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
    pub const FUNCTION_CALL: u16 = 57;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    /// `OpAccessChain` and its in-bounds and pointer forms.
    pub const CHAINS: [u16; 4] = [65, 66, 67, 70];
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const VARIABLE: u16 = 59;
    pub const DECORATE: u16 = 71;
    /// What may come before names: capabilities, extensions, imports,
    /// the memory model, entry points, execution modes, sources.
    pub const BEFORE_NAMES: [u16; 11] = [17, 10, 11, 14, 15, 16, 331, 7, 4, 3, 2];
}

mod decoration {
    pub const SPEC_ID: u32 = 1;
    pub const NON_WRITABLE: u32 = 24;
    pub const NON_READABLE: u32 = 25;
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

/// `words` with its push constant block, if it has one, as the uniform
/// block of set `set`, binding `binding`; everything else as it was.
///
/// # Panics
///
/// When `words` isn't SPIR-V.
#[must_use]
pub fn push_as_uniform(words: &[u32], set: u32, binding: u32) -> Vec<u32> {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let block = instructions(words).find_map(|(_, opcode, ops)| {
        (opcode == op::VARIABLE && ops.len() >= 3 && ops[2] == class::PUSH_CONSTANT).then(|| ops[1])
    });
    let Some(block) = block else {
        return words.to_vec();
    };
    let mut out = words[..5].to_vec();
    let mut placed = false;
    for (at, opcode, ops) in instructions(words) {
        // Decorations go after the debug names, among the others: a push
        // constant block is itself decorated, so there is one.
        if !placed && opcode == op::DECORATE {
            for (what, value) in [(decoration::SET, set), (decoration::BINDING, binding)] {
                out.extend([(4 << 16) | u32::from(op::DECORATE), block, what, value]);
            }
            placed = true;
        }
        let from = out.len();
        out.extend_from_slice(&words[at..at + 1 + ops.len()]);
        // The storage class: a pointer type's second operand, a variable's
        // third.
        let class_at = match opcode {
            op::TYPE_POINTER => 2,
            op::VARIABLE => 3,
            _ => continue,
        };
        if out.get(from + class_at) == Some(&class::PUSH_CONSTANT) {
            out[from + class_at] = class::UNIFORM;
        }
    }
    assert!(placed, "a push constant block without decorations");
    out
}

/// `words` with one variable for all textures, samplers and images of the
/// same set, binding, type and access (GLSL lets several names share a
/// binding); everything else as it was. Aliases of other types stay.
///
/// # Panics
///
/// When `words` isn't SPIR-V.
#[must_use]
pub fn merge_aliases(words: &[u32]) -> Vec<u32> {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let mut decorations: HashMap<(u32, u32), u32> = HashMap::new();
    let mut first = HashMap::new();
    let mut merged: HashMap<u32, u32> = HashMap::new();
    for (_, opcode, ops) in instructions(words) {
        match (opcode, ops) {
            (op::DECORATE, &[target, what, ref value @ ..]) => {
                decorations.insert((target, what), value.first().copied().unwrap_or(0));
            }
            (op::VARIABLE, &[pointer, id, class::UNIFORM_CONSTANT, ..]) => {
                let of = |what| decorations.get(&(id, what)).copied();
                let (Some(set), Some(binding)) = (of(decoration::SET), of(decoration::BINDING))
                else {
                    continue;
                };
                let access = [decoration::NON_WRITABLE, decoration::NON_READABLE].map(of);
                let kept = *first.entry((set, binding, pointer, access)).or_insert(id);
                if kept != id {
                    merged.insert(id, kept);
                }
            }
            _ => {}
        }
    }
    if merged.is_empty() {
        return words.to_vec();
    }
    let kept = |id: &mut u32| *id = merged.get(id).copied().unwrap_or(*id);
    let mut out = words[..5].to_vec();
    for (at, opcode, ops) in instructions(words) {
        let from = out.len();
        let names = match opcode {
            op::NAME | op::DECORATE => ops.first(),
            op::VARIABLE => ops.get(1),
            _ => None,
        };
        if names.is_some_and(|id| merged.contains_key(id)) {
            continue;
        }
        out.extend_from_slice(&words[at..at + 1 + ops.len()]);
        let copied = &mut out[from + 1..];
        match opcode {
            op::LOAD | op::IMAGE_TEXEL_POINTER => copied[2..].iter_mut().take(1).for_each(kept),
            op::FUNCTION_CALL => copied[3..].iter_mut().for_each(kept),
            _ if op::CHAINS.contains(&opcode) => copied[2..].iter_mut().take(1).for_each(kept),
            op::ENTRY_POINT => {
                // The model, the function and the name, then the interface,
                // which from SPIR-V 1.4 on lists these variables too.
                let name = (ops.iter().skip(2))
                    .position(|w| w.to_le_bytes().contains(&0))
                    .expect("a name ends");
                let listed = from + 1 + 2 + name + 1;
                let interface = out.split_off(listed);
                out.extend(interface.iter().filter(|id| !merged.contains_key(id)));
                let count = u32::try_from(out.len() - from).expect("it only shrank");
                out[from] = (count << 16) | u32::from(op::ENTRY_POINT);
            }
            _ => {}
        }
    }
    out
}

/// `words` with every resource in set 0 at a binding of its own, and what
/// each of these was before, `(set, binding)`: for a target that numbers
/// anew. Resources that shared a binding no longer do.
///
/// # Panics
///
/// When `words` aren't SPIR-V.
#[must_use]
pub fn number_bindings(words: &[u32]) -> (Vec<u32>, Vec<(u32, u32)>) {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let mut sets = HashMap::new();
    for (_, opcode, ops) in instructions(words) {
        if let (op::DECORATE, &[target, decoration::SET, set]) = (opcode, ops) {
            sets.insert(target, set);
        }
    }
    let mut out = words.to_vec();
    let mut places = Vec::new();
    for (at, opcode, ops) in instructions(words) {
        match (opcode, ops) {
            (op::DECORATE, &[_, decoration::SET, _]) => out[at + 3] = 0,
            (op::DECORATE, &[target, decoration::BINDING, binding]) => {
                out[at + 3] = u32::try_from(places.len()).expect("few resources");
                places.push((sets.get(&target).copied().unwrap_or(0), binding));
            }
            _ => {}
        }
    }
    (out, places)
}

/// `words` with `constants` as the defaults of its specialization
/// constants, `(constant_id, value)`, for a target that has none (DXIL).
/// Ids the module lacks are skipped, as Vulkan does.
///
/// # Panics
///
/// When `words` aren't SPIR-V.
#[must_use]
pub fn specialize(words: &[u32], constants: &[(u32, Constant)]) -> Vec<u32> {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203, "not SPIR-V");
    let mut out = words.to_vec();
    // Decorations come before the constants they name.
    let mut ids = HashMap::new();
    for (at, opcode, ops) in instructions(words) {
        match (opcode, ops) {
            (op::DECORATE, &[target, decoration::SPEC_ID, id]) => {
                ids.insert(target, id);
            }
            (op::SPEC_CONSTANT_TRUE | op::SPEC_CONSTANT_FALSE | op::SPEC_CONSTANT, ops)
                if ops.len() >= 2 =>
            {
                let value = ids
                    .get(&ops[1])
                    .and_then(|id| constants.iter().find(|(c, _)| c == id));
                let Some((_, value)) = value else { continue };
                if opcode == op::SPEC_CONSTANT {
                    out[at + 3] = value.bits();
                } else {
                    let of = if value.bits() == 0 {
                        op::SPEC_CONSTANT_FALSE
                    } else {
                        op::SPEC_CONSTANT_TRUE
                    };
                    out[at] = (words[at] & 0xFFFF_0000) | u32::from(of);
                }
            }
            _ => {}
        }
    }
    out
}

/// The execution model of the one entry point in `words` (0 vertex, 4
/// fragment, 5 compute); `None` when they aren't SPIR-V or have none.
#[must_use]
pub fn execution_model(words: &[u32]) -> Option<u32> {
    if words.first() != Some(&0x0723_0203) {
        return None;
    }
    instructions(words)
        .find(|&(_, opcode, ops)| opcode == op::ENTRY_POINT && !ops.is_empty())
        .map(|(_, _, ops)| ops[0])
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
    fn push_constants_become_a_uniform() {
        let out = push_as_uniform(&module(), 7, 3);
        let of = |code: u16| {
            instructions(&out)
                .filter(|&(_, op, _)| op == code)
                .map(|(_, _, ops)| ops.to_vec())
                .collect::<Vec<_>>()
        };
        assert!(of(op::VARIABLE).contains(&vec![32, 22, class::UNIFORM]));
        assert!(of(op::TYPE_POINTER).contains(&vec![32, class::UNIFORM, 12]));
        let decorations = of(op::DECORATE);
        assert!(decorations.contains(&vec![22, decoration::SET, 7]));
        assert!(decorations.contains(&vec![22, decoration::BINDING, 3]));
        // Nothing left to move: the same module back.
        assert_eq!(push_as_uniform(&out, 1, 1), out);
    }

    #[test]
    fn resources_get_bindings_of_their_own() {
        let (out, places) = number_bindings(&push_as_uniform(&module(), 7, 3));
        // In the order they are decorated, push constants before all.
        assert_eq!(places, [(7, 3), (0, 1), (1, 2)]);
        let decorated: Vec<_> = instructions(&out)
            .filter(|&(_, code, ops)| code == op::DECORATE && ops[1] != decoration::LOCATION)
            .map(|(_, _, ops)| (ops[0], ops[1], ops[2]))
            .collect();
        for (number, id) in (0..).zip([22, 20, 21]) {
            assert!(decorated.contains(&(id, decoration::BINDING, number)));
            assert!(decorated.contains(&(id, decoration::SET, 0)));
        }
    }

    #[test]
    fn textures_of_one_binding_become_one() {
        let i = |op: u16, ops: &[u32]| {
            let mut v = vec![(u32::try_from(1 + ops.len()).unwrap() << 16) | u32::from(op)];
            v.extend_from_slice(ops);
            v
        };
        let module = |interface: &[u32], doubled: bool| {
            let mut w = vec![0x0723_0203, 0x0001_0400, 0, 100, 0];
            let mut entry = vec![FRAGMENT, 1, 0x6E69_616D, 0];
            entry.extend_from_slice(interface);
            w.extend(i(op::ENTRY_POINT, &entry));
            // 22 is of another type, 23 of another binding.
            for (id, binding) in [(20, 0), (21, 0), (22, 0), (23, 1)] {
                if doubled || id != 21 {
                    w.extend(i(op::DECORATE, &[id, decoration::SET, 0]));
                    w.extend(i(op::DECORATE, &[id, decoration::BINDING, binding]));
                }
            }
            for (id, pointer) in [(20, 30), (21, 30), (22, 31), (23, 30)] {
                if doubled || id != 21 {
                    w.extend(i(op::VARIABLE, &[pointer, id, class::UNIFORM_CONSTANT]));
                }
            }
            let second = if doubled { 21 } else { 20 };
            // Its number as a type and a result isn't the variable.
            w.extend(i(op::LOAD, &[21, 40, second]));
            w.extend(i(op::LOAD, &[10, 41, 22]));
            w.extend(i(op::FUNCTION_CALL, &[2, 42, 5, 23, second]));
            w
        };
        let one = module(&[20, 22, 23], false);
        assert_eq!(merge_aliases(&module(&[20, 21, 22, 23], true)), one);
        assert_eq!(merge_aliases(&one), one);
    }

    #[test]
    fn constants_become_the_defaults() {
        let i = |op: u16, ops: &[u32]| {
            let mut v = vec![(u32::try_from(1 + ops.len()).unwrap() << 16) | u32::from(op)];
            v.extend_from_slice(ops);
            v
        };
        let module = |float: f32, flag: u16| {
            let mut w = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
            for (target, id) in [(20, 0), (21, 1), (22, 7)] {
                w.extend(i(op::DECORATE, &[target, decoration::SPEC_ID, id]));
            }
            w.extend(i(op::SPEC_CONSTANT, &[10, 20, float.to_bits()]));
            w.extend(i(flag, &[11, 21]));
            w.extend(i(op::SPEC_CONSTANT, &[12, 22, 5]));
            w
        };
        let words = module(0.1, op::SPEC_CONSTANT_FALSE);
        let given = [
            (0, Constant::Float(0.5)),
            (1, Constant::Bool(true)),
            (3, Constant::Uint(9)),
        ];
        // The third keeps its default; id 3 isn't there.
        assert_eq!(
            specialize(&words, &given),
            module(0.5, op::SPEC_CONSTANT_TRUE)
        );
        assert_eq!(specialize(&words, &[]), words);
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
