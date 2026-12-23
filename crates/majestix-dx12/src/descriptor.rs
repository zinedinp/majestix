//! Descriptor heaps, handed out in ranges. One shader-visible heap holds
//! every set's views and one every set's samplers, so a recording binds the
//! heaps once and a set is an offset into each.

use std::collections::HashMap;
use std::sync::Mutex;

use majestix_core::Id;
use majestix_core::arena::{Range, Ranges};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_SAMPLER_DESC,
    ID3D12DescriptorHeap, ID3D12Device2,
};

use crate::device::lock;
use crate::error::{Error, Result};

/// One heap and its free ranges.
pub(crate) struct Heap {
    pub raw: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    name: &'static str,
    ranges: Mutex<Ranges>,
}

impl Heap {
    pub fn new(
        device: &ID3D12Device2,
        ty: D3D12_DESCRIPTOR_HEAP_TYPE,
        count: u32,
        visible: bool,
        name: &'static str,
    ) -> Result<Self> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: count,
            Flags: if visible {
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
            } else {
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE
            },
            NodeMask: 0,
        };
        // SAFETY: a complete description; the starts are plain queries, the
        // GPU one only of a shader-visible heap.
        unsafe {
            let raw: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&raw const desc)
                .map_err(Error::of("CreateDescriptorHeap"))?;
            Ok(Self {
                cpu: raw.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: if visible {
                    raw.GetGPUDescriptorHandleForHeapStart().ptr
                } else {
                    0
                },
                step: device.GetDescriptorHandleIncrementSize(ty),
                name,
                ranges: Mutex::new(Ranges::new(count)),
                raw,
            })
        }
    }

    /// `len` descriptors in a row.
    pub fn take(&self, len: u32) -> Result<Range> {
        lock(&self.ranges)
            .take(len, |_| true)
            .ok_or(Error::Descriptors(self.name))
    }

    /// Takes `range` back: no command that reads it is left.
    pub fn give(&self, range: Range) {
        lock(&self.ranges).retire(0, range);
    }

    pub const fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    pub const fn gpu(&self, index: u32) -> u64 {
        self.gpu + index as u64 * self.step as u64
    }
}

/// The sampler heap holds 2048 at most, so sets with the same samplers
/// share one table.
#[derive(Default)]
pub(crate) struct SamplerTables(Mutex<HashMap<Box<[Id]>, Table>>);

/// Where a table is, and how many sets use it.
type Table = (Range, u32);

impl SamplerTables {
    /// The GPU address of the table of `samplers`, made when it is new.
    pub fn take(
        &self,
        heap: &Heap,
        device: &ID3D12Device2,
        samplers: &[(Id, *const D3D12_SAMPLER_DESC)],
    ) -> Result<(Box<[Id]>, u64)> {
        let key: Box<[Id]> = samplers.iter().map(|s| s.0).collect();
        let mut tables = lock(&self.0);
        if let Some((range, users)) = tables.get_mut(&key) {
            *users += 1;
            return Ok((key, heap.gpu(range.offset)));
        }
        let range = heap.take(u32::try_from(samplers.len()).unwrap_or(u32::MAX))?;
        for (at, &(_, desc)) in (range.offset..).zip(samplers) {
            // SAFETY: a live sampler's description, a descriptor of ours.
            unsafe { device.CreateSampler(desc, heap.cpu(at)) };
        }
        tables.insert(key.clone(), (range, 1));
        Ok((key, heap.gpu(range.offset)))
    }

    /// One set fewer uses the table `key`.
    pub fn give(&self, heap: &Heap, key: &[Id]) {
        let mut tables = lock(&self.0);
        if let Some((range, users)) = tables.get_mut(key) {
            *users -= 1;
            if *users == 0 {
                heap.give(*range);
                tables.remove(key);
            }
        }
    }
}
