//! What a DXIL container says it binds: the resource list of its pipeline
//! state validation part (`PSV0`), which DXC always writes and the driver
//! checks the root signature against.

use crate::error::{Error, Result};
use crate::{BASES_REGISTER, PUSH_REGISTER, PUSH_SPACE};

/// What a shader uses of its pipeline's layout.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Uses {
    /// The sets it binds anything of, by bit.
    pub sets: u32,
    /// Storage buffers and images the shader reaches as unordered access
    /// views, as `(set, binding)`: those it may write.
    pub written: Vec<(u32, u32)>,
    /// It reads push constants.
    pub push: bool,
    /// It reads its draw's first vertex or instance from
    /// [`BASES_REGISTER`].
    pub bases: bool,
}

/// `PSVResourceType`: a constant buffer, the unordered access views.
const CBV: u32 = 2;
const UAV: std::ops::RangeInclusive<u32> = 6..=9;

fn word(bytes: &[u8], at: usize) -> Result<u32> {
    at.checked_add(4)
        .and_then(|end| bytes.get(at..end))
        .and_then(|b| b.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or(Error::Container("cut short"))
}

fn index(bytes: &[u8], at: usize) -> Result<usize> {
    usize::try_from(word(bytes, at)?).map_err(|_| Error::Container("cut short"))
}

/// Whether `bytes` start as a DXIL (or DXBC) container of their length.
#[must_use]
pub fn is_container(bytes: &[u8]) -> bool {
    bytes.starts_with(b"DXBC") && index(bytes, 24).is_ok_and(|size| size <= bytes.len())
}

/// The data of the part named `name`.
fn part(bytes: &[u8], name: [u8; 4]) -> Result<Option<&[u8]>> {
    if !is_container(bytes) {
        return Err(Error::Container("no DXBC header"));
    }
    for i in 0..index(bytes, 28)? {
        let at = index(bytes, 32 + i * 4)?;
        let size = index(bytes, at.saturating_add(4))?;
        if bytes[at..at + 4] == name {
            let data = bytes.get(at + 8..).and_then(|d| d.get(..size));
            return data.map(Some).ok_or(Error::Container("cut short"));
        }
    }
    Ok(None)
}

impl Uses {
    /// What the shader in the container `dxil` binds.
    ///
    /// # Errors
    ///
    /// [`Error::Container`] when it isn't one.
    pub fn of(dxil: &[u8]) -> Result<Self> {
        let psv = part(dxil, *b"PSV0")?.ok_or(Error::Container("no PSV0 part"))?;
        // The runtime info and its size, the resource count, one
        // resource's size, the resources.
        let mut at = 4 + index(psv, 0)?;
        let count = index(psv, at)?;
        let mut uses = Self::default();
        if count == 0 {
            return Ok(uses);
        }
        let size = index(psv, at + 4)?;
        at += 8;
        for i in 0..count {
            let at = at + i * size;
            let (kind, space) = (word(psv, at)?, word(psv, at + 4)?);
            let (low, high) = (word(psv, at + 8)?, word(psv, at + 12)?);
            uses.sets |= 1_u32.checked_shl(space).unwrap_or(0);
            if UAV.contains(&kind) {
                // An array is one binding of the set.
                uses.written.push((space, low));
            } else if kind == CBV && space == PUSH_SPACE {
                let has = |r: u32| (low..=high).contains(&r);
                uses.push |= has(PUSH_REGISTER);
                uses.bases |= has(BASES_REGISTER);
            }
        }
        uses.written.sort_unstable();
        Ok(uses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container with a `PSV0` part listing `resources`.
    fn container(resources: &[[u32; 4]]) -> Vec<u8> {
        let mut psv = vec![4, 0, u32::try_from(resources.len()).unwrap()];
        if !resources.is_empty() {
            psv.push(16);
            psv.extend(resources.iter().flatten());
        }
        let size = u32::try_from(psv.len() * 4).unwrap();
        let mut words = vec![u32::from_le_bytes(*b"DXBC"), 1, 2, 3, 4, 1];
        words.extend([36 + 8 + size, 1, 36, u32::from_le_bytes(*b"PSV0"), size]);
        words.extend(psv);
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn reads_what_is_written_and_counted_from() {
        let uses = Uses::of(&container(&[
            [CBV, 0, 1, 1],
            [CBV, PUSH_SPACE, 1, 1],
            [7, 1, 3, 3],
            [4, 1, 0, 0],
            [6, 0, 2, 2],
        ]))
        .unwrap();
        assert_eq!(uses.written, [(0, 2), (1, 3)]);
        assert_eq!(uses.sets, 0b11);
        assert!(uses.bases && !uses.push);
        assert_eq!(Uses::of(&container(&[])).unwrap(), Uses::default());
    }

    #[test]
    fn refuses_what_is_cut_short() {
        let whole = container(&[[7, 0, 0, 0]]);
        for len in 0..whole.len() {
            assert!(Uses::of(&whole[..len]).is_err(), "{len} bytes");
        }
        // Lengths that point past the end.
        for at in (24..whole.len() - 16).step_by(4) {
            let mut bad = whole.clone();
            bad[at..at + 4].fill(0xFF);
            let _ = Uses::of(&bad);
        }
    }
}
