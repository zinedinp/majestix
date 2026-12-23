//! `ExecuteIndirect` and its command signatures: how the arguments of one
//! draw lie in their buffer.

use majestix_core::backend::IndirectLayout;
use windows::Win32::Graphics::Direct3D12::*;

use super::Recording;
use super::bind::GRAPHICS;
use crate::device::{Shared, lock};
use crate::error::{Error, Result};
use crate::handle::Buffer;
use crate::root::RootLayout;

/// What the arguments are, and the bytes from one to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Draws {
    kind: Kind,
    stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Draw,
    Indexed,
    Dispatch,
}

impl Draws {
    pub const DISPATCH: Self = Self {
        kind: Kind::Dispatch,
        stride: 12,
    };

    pub const fn plain(stride: u32) -> Self {
        Self {
            kind: Kind::Draw,
            stride,
        }
    }

    pub const fn indexed(stride: u32) -> Self {
        Self {
            kind: Kind::Indexed,
            stride,
        }
    }

    const fn argument(self) -> D3D12_INDIRECT_ARGUMENT_DESC {
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: match self.kind {
                Kind::Draw => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
                Kind::Indexed => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                Kind::Dispatch => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            },
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: 0,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 0,
                },
            },
        }
    }
}

/// A signature by its draws and, where it sets root constants, the root
/// signature's address (they live as long as the device).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    draws: Draws,
    root: usize,
}

impl Shared {
    /// The signature `key` names: its draws, each after its bases when
    /// `root` reads them.
    fn signature(
        &self,
        key: Key,
        root: Option<(&RootLayout, u32)>,
    ) -> Result<ID3D12CommandSignature> {
        let draws = key.draws;
        let mut signatures = lock(&self.signatures);
        if let Some(found) = signatures.get(&key) {
            return Ok(found.clone());
        }
        let bases = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: root.map_or(0, |(_, parameter)| parameter),
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 2,
                },
            },
        };
        let both = [bases, draws.argument()];
        let arguments = if root.is_some() {
            &both[..]
        } else {
            &both[1..]
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: draws.stride,
            NumArgumentDescs: u32::try_from(arguments.len()).unwrap_or(1),
            pArgumentDescs: arguments.as_ptr(),
            NodeMask: 0,
        };
        let mut made: Option<ID3D12CommandSignature> = None;
        // SAFETY: a complete description; the root signature that has the
        // parameter, or none where no root argument is set.
        let result = unsafe {
            self.raw.CreateCommandSignature(
                &raw const desc,
                root.map(|(r, _)| &r.raw),
                &raw mut made,
            )
        };
        self.run("CreateCommandSignature", result)?;
        let made = made.ok_or(Error::OutOfMemory)?;
        signatures.insert(key, made.clone());
        Ok(made)
    }
}

impl Recording<'_> {
    /// Up to `max` commands from `buffer`, as many as `count` says. What
    /// they need is applied.
    pub(super) fn indirect(
        &mut self,
        draws: Draws,
        (buffer, offset): (&Buffer, u64),
        count: Option<(&Buffer, u64)>,
        max: u32,
    ) {
        if max == 0 {
            return;
        }
        let (mut root, mut offset) = (None, offset);
        if draws.kind != Kind::Dispatch {
            let layout = self.s.indirect_layout();
            let data = self.apply(GRAPHICS);
            let data_root: *const RootLayout = &raw const *data.root;
            let bases = data.root.bases;
            assert!(
                bases.is_none() || layout == IndirectLayout::WITH_BASES,
                "indirect draws with a vertex shader without its shader model 6.8 build"
            );
            match bases {
                // SAFETY: the bound pipeline's root layout lives on.
                Some(parameter) => root = Some((unsafe { &*data_root }, parameter)),
                // Past the bases, which nothing reads.
                None => offset += u64::from(layout.prefix),
            }
        }
        let key = Key {
            draws,
            root: root.map_or(0, |(r, _)| std::ptr::from_ref(r) as usize),
        };
        if self.signature.as_ref().is_none_or(|(k, _)| *k != key) {
            match self.s.signature(key, root) {
                Ok(signature) => self.signature = Some((key, signature)),
                Err(e) => {
                    self.failed.get_or_insert(e);
                    return;
                }
            }
        }
        let Some((_, signature)) = &self.signature else {
            return;
        };
        let (counts, count_offset) =
            count.map_or((None, 0), |(b, at)| (Some(b.raw.get()), b.offset + at));
        // SAFETY: live buffers whose arguments lie as the signature says.
        unsafe {
            self.list.ExecuteIndirect(
                signature,
                max,
                buffer.raw.get(),
                buffer.offset + offset,
                counts,
                count_offset,
            );
        }
        if root.is_some() {
            self.lose_bases();
        }
    }
}
