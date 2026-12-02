//! SPIR-V vouched for once, where it is made, so that modules from it are
//! safe to create.

use std::borrow::Cow;

/// The first word of every SPIR-V module.
const MAGIC: u32 = 0x0723_0203;

/// SPIR-V code for a backend's shader modules: Vulkan takes it as it is,
/// GL and Direct3D translate it.
///
/// Making one is `unsafe`: the layer can't check that the code is valid
/// for the device, so the promise is made once, where the code comes from
/// (`glslc` at build time, shaderc at run time), not at every module.
#[derive(Debug, Clone)]
pub struct Spirv<'a>(Code<'a>);

#[derive(Debug, Clone)]
enum Code<'a> {
    /// Little-endian bytes, as `include_bytes!` gives a `.spv` file: not
    /// aligned for words.
    Bytes(&'a [u8]),
    Words(Cow<'a, [u32]>),
}

impl<'a> Spirv<'a> {
    /// SPIR-V from the little-endian bytes of a `.spv` file.
    ///
    /// # Safety
    ///
    /// `bytes` is valid SPIR-V for every device a module is made on from
    /// it: its version and the features its capabilities need (the output
    /// of `glslc` or shaderc for the right target is).
    ///
    /// # Panics
    ///
    /// When `bytes` isn't whole words starting with the SPIR-V magic
    /// number; in a `const`, at compile time.
    #[must_use]
    pub const unsafe fn from_bytes(bytes: &'a [u8]) -> Self {
        assert!(
            bytes.len().is_multiple_of(4)
                && bytes.len() >= 4
                && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == MAGIC,
            "not SPIR-V"
        );
        Self(Code::Bytes(bytes))
    }

    /// SPIR-V from its words.
    ///
    /// # Safety
    ///
    /// As for [`from_bytes`](Self::from_bytes).
    ///
    /// # Panics
    ///
    /// When `words` doesn't start with the SPIR-V magic number.
    #[must_use]
    pub const unsafe fn from_words(words: &'a [u32]) -> Self {
        assert!(!words.is_empty() && words[0] == MAGIC, "not SPIR-V");
        Self(Code::Words(Cow::Borrowed(words)))
    }

    /// SPIR-V from words it owns (a compiler's output).
    ///
    /// # Safety
    ///
    /// As for [`from_bytes`](Self::from_bytes).
    ///
    /// # Panics
    ///
    /// When `words` doesn't start with the SPIR-V magic number.
    #[must_use]
    pub unsafe fn from_vec(words: Vec<u32>) -> Spirv<'static> {
        assert_eq!(words.first(), Some(&MAGIC), "not SPIR-V");
        Spirv(Code::Words(Cow::Owned(words)))
    }

    /// The code as words, copied when it was made from bytes.
    #[must_use]
    pub fn words(&self) -> Cow<'_, [u32]> {
        match &self.0 {
            Code::Bytes(bytes) => Cow::Owned(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes(*w))
                    .collect(),
            ),
            Code::Words(words) => Cow::Borrowed(words),
        }
    }

    /// The same code, borrowed.
    #[must_use]
    pub fn borrow(&self) -> Spirv<'_> {
        Spirv(match &self.0 {
            Code::Bytes(bytes) => Code::Bytes(bytes),
            Code::Words(words) => Code::Words(Cow::Borrowed(words)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_and_words_agree() {
        let words = [MAGIC, 0x0001_0000, 7];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // SAFETY: never made into a module.
        let (a, b) = unsafe { (Spirv::from_bytes(&bytes), Spirv::from_words(&words)) };
        assert_eq!(a.words(), b.words());
        assert_eq!(a.borrow().words(), &words[..]);
    }

    #[test]
    #[should_panic(expected = "not SPIR-V")]
    fn refuses_what_is_not_spirv() {
        // SAFETY: panics before anything else.
        let _ = unsafe { Spirv::from_bytes(&[1, 2, 3, 4]) };
    }

    #[test]
    #[should_panic(expected = "not SPIR-V")]
    fn refuses_a_partial_word() {
        let mut bytes = MAGIC.to_le_bytes().to_vec();
        bytes.push(0);
        // SAFETY: panics before anything else.
        let _ = unsafe { Spirv::from_bytes(&bytes) };
    }
}
