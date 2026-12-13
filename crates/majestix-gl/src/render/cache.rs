//! Program binaries kept between runs (`glGetProgramBinary`, GL 4.1,
//! `ARB_get_program_binary`, GLES 3.0): a program linked once is loaded
//! the next run instead of compiled.
//!
//! Each binary is filed under a hash of its stages' kinds and sources (as
//! compiled: constants defined, draw parameters switched); the data as a
//! whole under the driver's strings, so a new driver, GPU or GL version
//! starts empty. A binary the driver refuses all the same (its own cache
//! went stale) is dropped and the program compiled.

use std::collections::HashMap;

use super::program::Stage;
use crate::Strings;

/// The data's first bytes, then its format version.
const MAGIC: &[u8; 4] = b"MXPB";
const VERSION: u32 = 1;

/// How the cache did since it was turned on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Programs loaded from a binary.
    pub hits: u32,
    /// Programs compiled, the cache having none for them.
    pub misses: u32,
    /// Binaries the driver refused, compiled instead.
    pub rejected: u32,
}

/// One program's binary: the driver's format and bytes.
pub(crate) type Binary = glow::ProgramBinary;

/// The binaries, once the host turned the cache on.
#[derive(Default)]
pub(crate) struct ProgramCache {
    /// The formats the driver loads; none where it keeps no binaries.
    formats: Vec<u32>,
    /// The hash of the driver's strings, what the data is filed under.
    driver: u128,
    on: bool,
    entries: HashMap<u128, Binary>,
    pub stats: CacheStats,
}

impl ProgramCache {
    pub(crate) fn new(formats: Vec<u32>, strings: &Strings) -> Self {
        let mut driver = Fnv::new();
        for s in [&strings.vendor, &strings.renderer, &strings.version] {
            driver.str(s);
        }
        Self {
            formats,
            driver: driver.0,
            ..Self::default()
        }
    }

    /// Whether the driver keeps binaries at all.
    pub(crate) fn supported(&self) -> bool {
        !self.formats.is_empty()
    }

    /// Whether programs are looked up and kept.
    pub(crate) fn on(&self) -> bool {
        self.on
    }

    /// Turns the cache on with what `data` holds for this driver.
    pub(crate) fn load(&mut self, data: &[u8]) {
        self.on = self.supported();
        self.entries = if self.on {
            parse(data, self.driver).unwrap_or_default()
        } else {
            HashMap::new()
        };
        self.stats = CacheStats::default();
    }

    /// The binary filed under `key`, in a format the driver loads.
    pub(crate) fn get(&self, key: u128) -> Option<&Binary> {
        self.entries
            .get(&key)
            .filter(|b| self.formats.contains(&b.format))
    }

    pub(crate) fn insert(&mut self, key: u128, binary: Binary) {
        self.entries.insert(key, binary);
    }

    pub(crate) fn remove(&mut self, key: u128) {
        self.entries.remove(&key);
    }

    /// The data to save, for [`load`](Self::load) next run; empty while off.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        if !self.on {
            return Vec::new();
        }
        let size: usize = self.entries.values().map(|b| 24 + b.buffer.len()).sum();
        let mut out = Vec::with_capacity(28 + size);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.driver.to_le_bytes());
        let count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&count.to_le_bytes());
        // Sorted, so the same programs give the same bytes.
        let mut keys: Vec<_> = self.entries.keys().copied().collect();
        keys.sort_unstable();
        for key in keys.into_iter().take(count as usize) {
            let b = &self.entries[&key];
            let Ok(len) = u32::try_from(b.buffer.len()) else {
                continue;
            };
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&b.format.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&b.buffer);
        }
        out
    }
}

/// The key of a program of `stages`: their kinds and sources.
pub(crate) fn key(stages: &[Stage<'_>]) -> u128 {
    let mut h = Fnv::new();
    for s in stages {
        h.bytes(&s.kind.to_le_bytes());
        h.str(&s.source);
    }
    h.0
}

/// The entries of `data`, when it was written for `driver`; `None` for
/// anything else (empty, cut short, another format or driver).
fn parse(data: &[u8], driver: u128) -> Option<HashMap<u128, Binary>> {
    let mut r = Reader(data);
    if r.take(4)? != MAGIC || r.u32()? != VERSION || r.u128()? != driver {
        return None;
    }
    let count = r.u32()?;
    let mut entries = HashMap::new();
    for _ in 0..count {
        let key = r.u128()?;
        let format = r.u32()?;
        let len = r.u32()? as usize;
        let buffer = r.take(len)?.to_vec();
        entries.insert(key, Binary { buffer, format });
    }
    r.0.is_empty().then_some(entries)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)?.try_into().ok().map(u32::from_le_bytes)
    }

    fn u128(&mut self) -> Option<u128> {
        self.take(16)?.try_into().ok().map(u128::from_le_bytes)
    }
}

/// FNV-1a, 128 bits: the same every run and Rust version (`std`'s
/// hasher promises neither), wide enough that two programs never meet.
struct Fnv(u128);

impl Fnv {
    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u128::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    /// A string and its length, so `"ab" "c"` and `"a" "bc"` differ.
    fn str(&mut self, s: &str) {
        self.bytes(&(s.len() as u64).to_le_bytes());
        self.bytes(s.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    fn strings(version: &str) -> Strings {
        Strings {
            vendor: "V".into(),
            renderer: "R".into(),
            version: version.into(),
        }
    }

    fn stage(source: &str) -> Stage<'_> {
        Stage {
            kind: glow::VERTEX_SHADER,
            name: "vertex",
            source: Cow::Borrowed(source),
        }
    }

    #[test]
    fn data_round_trips_for_its_driver_only() {
        let mut cache = ProgramCache::new(vec![7], &strings("4.6"));
        assert!(cache.bytes().is_empty(), "nothing while off");
        cache.load(&[]);
        let k = key(&[stage("void main() {}")]);
        cache.insert(
            k,
            Binary {
                buffer: vec![1, 2, 3],
                format: 7,
            },
        );
        let data = cache.bytes();

        let mut again = ProgramCache::new(vec![7], &strings("4.6"));
        again.load(&data);
        assert_eq!(again.get(k).map(|b| b.buffer.clone()), Some(vec![1, 2, 3]));
        assert_eq!(again.bytes(), data, "the same bytes back");

        let mut other = ProgramCache::new(vec![7], &strings("4.5"));
        other.load(&data);
        assert!(other.get(k).is_none(), "another driver starts empty");

        let mut short = ProgramCache::new(vec![7], &strings("4.6"));
        short.load(&data[..data.len() - 1]);
        assert!(short.get(k).is_none(), "cut short: dropped");

        let mut format = ProgramCache::new(vec![8], &strings("4.6"));
        format.load(&data);
        assert!(format.get(k).is_none(), "a format the driver doesn't load");
    }

    #[test]
    fn keys_tell_sources_and_stages_apart() {
        let a = key(&[stage("ab"), stage("c")]);
        let b = key(&[stage("a"), stage("bc")]);
        assert_ne!(a, b);
        let mut fragment = stage("ab");
        fragment.kind = glow::FRAGMENT_SHADER;
        assert_ne!(key(&[stage("ab")]), key(&[fragment]));
        assert_eq!(key(&[stage("ab")]), key(&[stage("ab")]));
    }

    #[test]
    fn without_formats_it_stays_off() {
        let mut cache = ProgramCache::new(Vec::new(), &strings("3.0 ES"));
        cache.load(&[]);
        assert!(!cache.on() && cache.bytes().is_empty());
    }
}
