//! Shader model 5.0, for Direct3D 11: no register spaces, few registers.
//!
//! Every resource first gets a number of its own as its binding; SPIRV-Cross
//! then says by the letter of its register what each became, and the
//! registers are dealt out from 0 per letter and stage. Write registers
//! share their numbers with a pass's colour targets and other stages, so a
//! fragment shader's count down from `u7` and a vertex shader's up from
//! `u8`. What landed where goes with the bytecode ([`Flat::seal`]).
//!
//! FXC refuses what DXC takes in one case: a texture sampled with implicit
//! derivatives in a loop too long to unroll.

use crate::error::{Error, Result};

/// What a register holds, by its letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// `b`: a uniform buffer.
    Uniform,
    /// `t`: a texture, a texel buffer or a storage buffer only read.
    Read,
    /// `u`: a storage buffer or image that may be written.
    Write,
}

/// Where a binding of the SPIR-V landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Place {
    pub set: u32,
    pub binding: u32,
    pub class: Class,
    pub register: u32,
    /// The register (`s`) of a texture's sampler.
    pub sampler: Option<u32>,
}

/// A stage's bytecode (DXBC) and its registers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Flat {
    /// What the shader uses, no more.
    pub places: Vec<Place>,
    /// The register (`b`) of push constants.
    pub push: Option<u32>,
    /// The register (`b`) of a draw's first vertex and first instance.
    pub bases: Option<u32>,
    pub code: Vec<u8>,
}

const MAGIC: [u8; 4] = *b"MXD5";
const VERSION: u32 = 1;
const NONE: u32 = u32::MAX;

impl Flat {
    /// One blob of it, for a file beside the program.
    #[must_use]
    pub fn seal(&self) -> Vec<u8> {
        let count = u32::try_from(self.places.len()).unwrap_or(NONE);
        let or_none = |r: Option<u32>| r.unwrap_or(NONE);
        let mut words = vec![VERSION, count, or_none(self.push), or_none(self.bases)];
        for p in &self.places {
            let class = p.class as u32;
            words.extend([p.set, p.binding, class, p.register, or_none(p.sampler)]);
        }
        let mut out = MAGIC.to_vec();
        out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        out.extend_from_slice(&self.code);
        out
    }

    /// What [`seal`](Self::seal) made.
    ///
    /// # Errors
    ///
    /// [`Error::Container`] for anything else.
    pub fn open(sealed: &[u8]) -> Result<Self> {
        const CUT: Error = Error::Container("cut short");
        let mut rest = sealed
            .strip_prefix(&MAGIC)
            .ok_or(Error::Container("no sealed shader model 5.0 code"))?;
        let mut word = || -> Result<u32> {
            let (first, after) = rest.split_first_chunk().ok_or(CUT)?;
            rest = after;
            Ok(u32::from_le_bytes(*first))
        };
        let some = |w: u32| (w != NONE).then_some(w);
        if word()? != VERSION {
            return Err(Error::Container("another version's"));
        }
        let count = word()?;
        let (push, bases) = (some(word()?), some(word()?));
        let mut places = Vec::new();
        for _ in 0..count {
            places.push(Place {
                set: word()?,
                binding: word()?,
                class: match word()? {
                    0 => Class::Uniform,
                    1 => Class::Read,
                    2 => Class::Write,
                    _ => return Err(Error::Container("an unknown register class")),
                },
                register: word()?,
                sampler: some(word()?),
            });
        }
        if !rest.starts_with(b"DXBC") {
            return Err(Error::Container("no DXBC"));
        }
        Ok(Self {
            places,
            push,
            bases,
            code: rest.to_vec(),
        })
    }
}

#[cfg(any(feature = "cli", all(feature = "library", windows)))]
pub(crate) use build::{Numbered, build};

#[cfg(any(feature = "cli", all(feature = "library", windows)))]
mod build {
    use std::collections::HashMap;
    use std::fmt::Write as _;

    use majestix_core::translate::{merge_aliases, number_bindings, push_as_uniform};

    use super::{Class, Flat, Place};
    use crate::error::{Error, Result};
    use crate::{PUSH_REGISTER, PUSH_SPACE, Stage};

    /// SPIR-V whose every resource has a number of its own.
    pub struct Numbered {
        pub words: Vec<u32>,
        /// The set and binding of each number.
        places: Vec<(u32, u32)>,
    }

    impl Numbered {
        pub fn new(spirv: &[u32]) -> Self {
            let words = push_as_uniform(&merge_aliases(spirv), PUSH_SPACE, PUSH_REGISTER);
            let (words, places) = number_bindings(&words);
            Self { words, places }
        }

        /// The number for a draw's first vertex and instance.
        pub fn bases(&self) -> u32 {
            u32::try_from(self.places.len()).unwrap_or(u32::MAX)
        }
    }

    const REGISTER: &str = ": register(";

    /// The registers of each class handed out so far.
    struct Next {
        stage: Stage,
        used: HashMap<char, u32>,
    }

    impl Next {
        fn take(&mut self, class: char) -> Result<u32> {
            let used = self.used.entry(class).or_default();
            let n = *used;
            *used += 1;
            match (class, self.stage) {
                ('u', Stage::Fragment) => 7u32
                    .checked_sub(n)
                    .ok_or_else(|| Error::Compile("more than 8 written resources".to_owned())),
                ('u', Stage::Vertex) => Ok(8 + n),
                _ => Ok(n),
            }
        }
    }

    /// `hlsl` with registers dealt out anew, and what is where.
    fn renumber(hlsl: &str, stage: Stage, numbered: &Numbered) -> Result<(String, Flat)> {
        let odd = || Error::Cross("a register that isn't one".to_owned());
        let mut next = Next {
            stage,
            used: HashMap::new(),
        };
        let mut out = String::with_capacity(hlsl.len());
        let mut flat = Flat::default();
        let mut samplers = HashMap::new();
        for line in hlsl.split_inclusive('\n') {
            let Some(at) = line.find(REGISTER) else {
                out.push_str(line);
                continue;
            };
            let (head, tail) = line.split_at(at + REGISTER.len());
            let end = tail.find([')', ',']).ok_or_else(odd)?;
            let class = tail.chars().next().ok_or_else(odd)?;
            let number: usize = tail[class.len_utf8()..end].parse().map_err(|_| odd())?;
            if head[..at].ends_with(']') {
                return Err(Error::Compile("an array of resources".to_owned()));
            }
            let register = next.take(class)?;
            out.push_str(head);
            let _ = write!(out, "{class}{register}");
            out.push_str(&tail[end..]);
            let place = numbered.places.get(number).copied();
            match (class, place) {
                ('b', None) => flat.bases = Some(register),
                ('b', Some((PUSH_SPACE, _))) => flat.push = Some(register),
                ('s', Some(place)) => {
                    samplers.insert(place, register);
                }
                (_, Some((set, binding))) => flat.places.push(Place {
                    set,
                    binding,
                    class: match class {
                        'b' => Class::Uniform,
                        't' => Class::Read,
                        'u' => Class::Write,
                        _ => return Err(odd()),
                    },
                    register,
                    sampler: None,
                }),
                (_, None) => return Err(odd()),
            }
        }
        for p in flat.places.iter_mut().filter(|p| p.class == Class::Read) {
            p.sampler = samplers.get(&(p.set, p.binding)).copied();
        }
        Ok((out, flat))
    }

    /// `hlsl`, as SPIRV-Cross made it of `numbered`, compiled.
    pub fn build(hlsl: &str, stage: Stage, numbered: &Numbered) -> Result<Flat> {
        let mut hlsl = crate::finish(hlsl, stage);
        if stage == Stage::Vertex {
            hlsl = crate::link::unfolded(&hlsl);
        }
        let (hlsl, mut flat) = renumber(&hlsl, stage, numbered)?;
        let (code, used) = crate::fxc::compile(&hlsl, stage)?;
        let binds = |class: char, register: u32| used.contains(&(class, register));
        flat.places.retain_mut(|p| {
            p.sampler = p.sampler.filter(|&s| binds('s', s));
            let class = match p.class {
                Class::Uniform => 'b',
                Class::Read => 't',
                Class::Write => 'u',
            };
            binds(class, p.register)
        });
        flat.push = flat.push.filter(|&b| binds('b', b));
        flat.bases = flat.bases.filter(|&b| binds('b', b));
        flat.code = code;
        Ok(flat)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const HLSL: &str = "\
cbuffer u : register(b3)
Texture2D<float4> a : register(t1);
SamplerState _a_sampler : register(s1);
ByteAddressBuffer r : register(t2);
RWByteAddressBuffer w : register(u4);
RWByteAddressBuffer x : register(u0);
cbuffer SPIRV_Cross_VertexInfo : register(b6)
cbuffer _push : register(b5)
";

        fn numbered() -> Numbered {
            Numbered {
                words: Vec::new(),
                places: vec![(0, 0), (0, 1), (1, 1), (2, 0), (2, 7), (PUSH_SPACE, 0)],
            }
        }

        #[test]
        fn registers_are_dealt_per_class() {
            let (out, flat) = renumber(HLSL, Stage::Fragment, &numbered()).expect("renumbered");
            for part in [
                "u : register(b0)",
                "_a_sampler : register(s0)",
                "r : register(t1)",
            ] {
                assert!(out.contains(part), "{part} in {out}");
            }
            assert_eq!((flat.bases, flat.push), (Some(1), Some(2)));
            let place = |set, binding, class, register, sampler| Place {
                set,
                binding,
                class,
                register,
                sampler,
            };
            assert_eq!(
                flat.places,
                [
                    place(2, 0, Class::Uniform, 0, None),
                    place(0, 1, Class::Read, 0, Some(0)),
                    place(1, 1, Class::Read, 1, None),
                    // Down from the last, away from the colour targets.
                    place(2, 7, Class::Write, 7, None),
                    place(0, 0, Class::Write, 6, None),
                ]
            );
            let (_, vertex) = renumber(HLSL, Stage::Vertex, &numbered()).expect("renumbered");
            assert_eq!(vertex.places[3].register, 8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sealed_shader_opens_whole_or_not() {
        let flat = Flat {
            places: vec![Place {
                set: 1,
                binding: 4,
                class: Class::Read,
                register: 2,
                sampler: Some(0),
            }],
            push: Some(3),
            bases: None,
            code: b"DXBC and more".to_vec(),
        };
        let sealed = flat.seal();
        assert_eq!(Flat::open(&sealed), Ok(flat));
        for end in [0, 3, 10, 25, 38, 41] {
            assert!(Flat::open(&sealed[..end]).is_err(), "cut at {end}");
        }
    }
}
