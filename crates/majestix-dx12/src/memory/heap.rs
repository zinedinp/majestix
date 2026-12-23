//! Resources placed in heaps. Which heap is numerobis's choice
//! ([`heaps_for`]), where in it majestix-core's ([`Pools`]).
//!
//! An upload or readback heap is covered by one buffer that every buffer in
//! it shares: its state never changes, so nothing tells them apart, and a
//! range of it starts at 256 bytes where a resource of its own takes
//! 64 KiB. Buffers whose state changes get their own resource.

use std::ptr::NonNull;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use majestix_core::desc::{BufferUsage, Memory as Use, Priority};
use majestix_core::memory::{Block, Budgets, MemoryPolicy, OverBudget, Place, Pools, Range};
use majestix_dxgi::Adapter;
use numerobis::directx::modern::dxgi::SegmentGroup;
use numerobis::directx::modern::memory::{
    ALIGNMENT, CONSTANT_ALIGNMENT, Heap, Kind, SMALL_ALIGNMENT, Traits, heaps_for,
};
use numerobis::suballoc::{self, Tiling, Usage};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface as _;

use crate::error::{Error, Result};
use crate::handle::{Home, Raw};

/// How long a budget read counts.
const BUDGET_MAX_AGE: Duration = Duration::from_millis(100);
/// Past it a block of system memory gets no larger.
const SYSTEM_BLOCK_CAP: u64 = 64 << 20;
const HEAPS: [Heap; 6] = [
    Heap::Default,
    Heap::GpuUpload,
    Heap::Upload,
    Heap::Readback,
    Heap::System,
    Heap::Unified,
];
const KINDS: usize = 3;
const PRIORITIES: usize = 3;

/// A heap, and the buffer over all of it where its buffers share one.
#[derive(Debug, Clone)]
pub(crate) struct HeapRef {
    heap: ID3D12Heap,
    whole: Option<(ID3D12Resource, u64)>,
}

/// A buffer placed.
pub(crate) struct PlacedBuffer {
    pub raw: Raw,
    /// Its own resource, to release with it.
    pub own: Option<ID3D12Resource>,
    pub gpu: u64,
    /// Where it starts in the resource.
    pub offset: u64,
    pub mapped: Option<NonNull<u8>>,
    pub home: Home,
    /// For [`Memory::free`].
    pub key: u64,
    pub at: u64,
}

/// A texture placed.
pub(crate) struct PlacedTexture {
    pub raw: ID3D12Resource,
    pub key: u64,
    pub at: u64,
}

pub(crate) struct Memory {
    pools: Pools<HeapRef>,
    traits: Traits,
    /// One heap holds any kind of resource (resource heap tier 2).
    mixed: bool,
    /// Enhanced barriers: buffers have no state, textures are made in a
    /// layout.
    enhanced: bool,
    /// Heaps can be made without clearing them (Windows 10 2004).
    unzeroed: AtomicBool,
    policy: RwLock<MemoryPolicy>,
    budgets: Budgets,
    reading: Mutex<()>,
    adapter: Adapter,
    /// Bytes in the GPU's own memory and in the system's.
    sizes: [u64; 2],
    used: [AtomicU64; 2],
}

fn place(size: u64, align: u64) -> Place {
    Place {
        size,
        align,
        tiling: Tiling::Linear,
    }
}

pub(crate) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

const fn usage(memory: Use, priority: Priority) -> Usage {
    match memory {
        Use::Device => Usage::Device,
        Use::DeviceMapped => Usage::DeviceMapped,
        Use::Upload if matches!(priority, Priority::Low) => Usage::Staging,
        Use::Upload => Usage::Upload,
        Use::Readback => Usage::Readback,
    }
}

impl Memory {
    pub fn new(adapter: Adapter, traits: Traits, mixed: bool, enhanced: bool) -> Self {
        let info = adapter.info();
        let sizes = [
            info.dedicated_video.max(info.shared_system / 2),
            info.shared_system,
        ];
        Self {
            pools: Pools::new(HEAPS.len() * KINDS * PRIORITIES),
            traits,
            mixed,
            enhanced,
            unzeroed: AtomicBool::new(true),
            policy: RwLock::new(MemoryPolicy::default()),
            budgets: Budgets::new(2),
            reading: Mutex::new(()),
            adapter,
            sizes,
            used: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    pub fn policy(&self) -> MemoryPolicy {
        *self.policy.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn set_policy(&self, policy: MemoryPolicy) {
        *self.policy.write().unwrap_or_else(PoisonError::into_inner) = policy;
    }

    /// Which budget `heap` counts against: the GPU's own memory or the
    /// system's. Unified memory is all the former.
    const fn segment(&self, heap: Heap) -> usize {
        if self.traits.uma || matches!(heap, Heap::Default | Heap::GpuUpload) {
            0
        } else {
            1
        }
    }

    fn refresh(&self) {
        if !self.budgets.is_stale(BUDGET_MAX_AGE) {
            return;
        }
        let Ok(_one) = self.reading.try_lock() else {
            return;
        };
        for (i, group) in [SegmentGroup::Local, SegmentGroup::NonLocal]
            .into_iter()
            .enumerate()
        {
            let own = self.used[i].load(Relaxed);
            let read = self.adapter.video_memory(group);
            self.budgets.store(
                i,
                read.map(|m| m.budget),
                read.map(|m| m.current_usage),
                own,
            );
        }
        self.budgets.mark_read();
    }

    /// The GPU's own memory: budget and usage.
    pub fn budget(&self) -> Option<(u64, u64)> {
        self.refresh();
        self.budgets.current(0, self.used[0].load(Relaxed))
    }

    /// Whether `size` more bytes stay in the budget and under the cap.
    fn fits(&self, size: u64) -> bool {
        let own = self.used[0].load(Relaxed);
        let policy = self.policy();
        match self.budget() {
            Some((budget, usage)) => {
                usage.saturating_add(size) <= budget && policy.fits(budget, usage.max(own), size)
            }
            None => policy.fits(self.sizes[0], own, size),
        }
    }

    /// The heaps to try for `usage`, or that there is no room.
    fn heaps(&self, usage: Usage, size: u64) -> Result<&'static [Heap]> {
        let device = matches!(usage, Usage::Device | Usage::DeviceMapped);
        let over = !self.fits(size);
        if over && device && self.policy().over_budget == OverBudget::Fail {
            return Err(Error::OverBudget);
        }
        Ok(heaps_for(usage, self.traits, over))
    }

    /// A buffer of `size` bytes.
    pub fn buffer(
        &self,
        device: &ID3D12Device2,
        size: u64,
        wanted: BufferUsage,
        memory: Use,
        priority: Priority,
    ) -> Result<PlacedBuffer> {
        // Constant buffer views are whole multiples of it.
        let size = size.max(4).next_multiple_of(CONSTANT_ALIGNMENT);
        let written = wanted.contains(BufferUsage::STORAGE);
        let mut last = Error::OutOfMemory;
        // Shaders can't write a readback heap; a cached custom one they can.
        let heaps = if memory == Use::Readback && written {
            &[Heap::Unified]
        } else {
            self.heaps(usage(memory, priority), size)?
        };
        for &heap in heaps {
            // Nothing the GPU writes: neither state nor view differs. A
            // mapped one is only ever read when the CPU writes it per frame.
            let shared = heap.fixed_state().is_some()
                || (self.enhanced && heap == Heap::GpuUpload && memory == Use::Upload);
            match self.buffer_in(device, heap, size, written, shared, priority) {
                Err(Error::OutOfMemory) => last = Error::OutOfMemory,
                other => return other,
            }
        }
        Err(last)
    }

    fn buffer_in(
        &self,
        device: &ID3D12Device2,
        heap: Heap,
        size: u64,
        written: bool,
        shared: bool,
        priority: Priority,
    ) -> Result<PlacedBuffer> {
        if shared {
            let at = self.range(device, heap, Kind::Buffer, place(size, 256), priority, true)?;
            let (whole, gpu) = at.memory.whole.as_ref().ok_or(Error::OutOfMemory)?;
            return Ok(PlacedBuffer {
                raw: Raw::of(whole),
                own: None,
                gpu: gpu + at.offset,
                offset: at.offset,
                mapped: at.mapped,
                home: Home::Fixed,
                key: at.key,
                at: at.offset,
            });
        }
        let size = size.next_multiple_of(ALIGNMENT);
        let at = self.range(
            device,
            heap,
            Kind::Buffer,
            place(size, ALIGNMENT),
            priority,
            false,
        )?;
        let flags = if written {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        };
        let made = self
            .placed(device, &at.memory.heap, at.offset, size, flags, None)
            .and_then(|raw| {
                let mapped = if heap.mapped() { map(&raw)? } else { None };
                Ok((raw, mapped))
            });
        let (raw, mapped) = made.inspect_err(|_| self.free(at.key, at.offset))?;
        Ok(PlacedBuffer {
            raw: Raw::of(&raw),
            // SAFETY: a buffer has an address.
            gpu: unsafe { raw.GetGPUVirtualAddress() },
            own: Some(raw),
            offset: 0,
            mapped,
            home: Home::Free,
            key: at.key,
            at: at.offset,
        })
    }

    /// A buffer resource at `offset` of `heap`, in `state` for life or
    /// free to change.
    fn placed(
        &self,
        device: &ID3D12Device2,
        heap: &ID3D12Heap,
        offset: u64,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: Option<u32>,
    ) -> Result<ID3D12Resource> {
        let desc = buffer_desc(size, flags);
        let mut raw = None;
        if let (None, true, Ok(device)) = (state, self.enhanced, device.cast::<ID3D12Device10>()) {
            // Without a state the debug layer goes by the barriers alone; it
            // doesn't see a global one move a buffer made in a state.
            let desc = desc1(&desc);
            // SAFETY: as below.
            unsafe {
                device.CreatePlacedResource2(
                    heap,
                    offset,
                    &raw const desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    &raw mut raw,
                )
            }
            .map_err(Error::of("CreatePlacedResource2"))?;
            return raw.ok_or(Error::OutOfMemory);
        }
        let state = state.unwrap_or(D3D12_RESOURCE_STATE_COMMON.0.cast_unsigned());
        // SAFETY: the range is free and inside the heap, which holds
        // buffers.
        unsafe {
            device.CreatePlacedResource(
                heap,
                offset,
                &raw const desc,
                D3D12_RESOURCE_STATES(state.cast_signed()),
                None,
                &raw mut raw,
            )
        }
        .map_err(Error::of("CreatePlacedResource"))?;
        raw.ok_or(Error::OutOfMemory)
    }

    /// A texture of `desc`, in the GPU's memory; `target`: drawn into.
    pub fn texture(
        &self,
        device: &ID3D12Device2,
        layouts: Option<&ID3D12Device10>,
        mut desc: D3D12_RESOURCE_DESC,
        target: bool,
        priority: Priority,
    ) -> Result<PlacedTexture> {
        // Small textures fit 4 KiB where the device says so.
        let ask = |desc: &D3D12_RESOURCE_DESC| {
            // SAFETY: a plain query.
            unsafe { device.GetResourceAllocationInfo(0, std::slice::from_ref(desc)) }
        };
        let mut info = None;
        if !target {
            desc.Alignment = SMALL_ALIGNMENT;
            info = Some(ask(&desc)).filter(|i| i.Alignment == SMALL_ALIGNMENT);
        }
        let info = info.unwrap_or_else(|| {
            desc.Alignment = 0;
            ask(&desc)
        });
        if info.SizeInBytes == u64::MAX {
            return Err(Error::Invalid("a texture the device can't make"));
        }
        let kind = if target { Kind::Target } else { Kind::Texture };
        let spot = place(info.SizeInBytes, info.Alignment);
        let mut last = Error::OutOfMemory;
        for &heap in self.heaps(Usage::Device, info.SizeInBytes)? {
            let at = match self.range(device, heap, kind, spot, priority, false) {
                Ok(at) => at,
                Err(Error::OutOfMemory) => continue,
                Err(e) => return Err(e),
            };
            let mut raw = None;
            let newer = desc1(&desc);
            // SAFETY: a free, aligned range of a heap for its kind.
            let made = unsafe {
                if let Some(layouts) = layouts {
                    layouts.CreatePlacedResource2(
                        &at.memory.heap,
                        at.offset,
                        &raw const newer,
                        D3D12_BARRIER_LAYOUT_UNDEFINED,
                        None,
                        None,
                        &raw mut raw,
                    )
                } else {
                    device.CreatePlacedResource(
                        &at.memory.heap,
                        at.offset,
                        &raw const desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &raw mut raw,
                    )
                }
            };
            match (made, raw) {
                (Ok(()), Some(raw)) => {
                    return Ok(PlacedTexture {
                        raw,
                        key: at.key,
                        at: at.offset,
                    });
                }
                (Err(e), _) => last = Error::of("CreatePlacedResource")(e),
                (Ok(()), None) => {}
            }
            self.free(at.key, at.offset);
        }
        Err(last)
    }

    /// Room for `spot` in a heap of the kind.
    fn range(
        &self,
        device: &ID3D12Device2,
        heap: Heap,
        kind: Kind,
        spot: Place,
        priority: Priority,
        shared: bool,
    ) -> Result<Range<HeapRef>> {
        let which = HEAPS.iter().position(|&h| h == heap).unwrap_or(0);
        // Buffers of a shared resource never mix with ones of their own.
        let kind_index = if self.mixed && !shared && !heap.mapped() {
            2
        } else {
            kind as usize
        };
        let pool = (which * KINDS + kind_index) * PRIORITIES + priority as usize;
        let segment = self.segment(heap);
        let cap = self.policy().block_cap();
        let cap = if segment == 0 {
            cap
        } else {
            cap.min(SYSTEM_BLOCK_CAP)
        };
        let block = suballoc::block_size(self.sizes[segment], cap);
        let dedicated = suballoc::dedicated(spot.size, block, false);
        if !dedicated && let Some(range) = self.pools.place(pool, spot) {
            return Ok(range);
        }
        let size = if dedicated {
            spot.size
        } else {
            block.max(spot.size)
        };
        let size = size.next_multiple_of(ALIGNMENT);
        let made = self.block(device, heap, kind, size, priority, shared, dedicated)?;
        self.used[segment].fetch_add(size, Relaxed);
        self.pools.file(pool, made, spot).map_err(|block| {
            self.used[segment].fetch_sub(block.size, Relaxed);
            Error::OutOfMemory
        })
    }

    #[expect(clippy::too_many_arguments, reason = "what a heap is made of")]
    fn block(
        &self,
        device: &ID3D12Device2,
        heap: Heap,
        kind: Kind,
        size: u64,
        priority: Priority,
        shared: bool,
        dedicated: bool,
    ) -> Result<Block<HeapRef>> {
        // A cached custom heap where the GPU has memory of its own is for
        // reading back.
        let traits = Traits {
            cache_coherent: self.traits.cache_coherent || !self.traits.uma,
            ..self.traits
        };
        let p = heap.properties(traits);
        let mixed = self.mixed && !heap.mapped();
        let mut desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE(p.kind.cast_signed()),
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY(p.cpu_page.cast_signed()),
                MemoryPoolPreference: D3D12_MEMORY_POOL(p.pool.cast_signed()),
                CreationNodeMask: 0,
                VisibleNodeMask: 0,
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAGS(kind.heap_flags(mixed).cast_signed()),
        };
        let create = |desc: &D3D12_HEAP_DESC| {
            let mut raw: Option<ID3D12Heap> = None;
            // SAFETY: a complete description.
            unsafe { device.CreateHeap(&raw const *desc, &raw mut raw) }.map(|()| raw)
        };
        let plain = desc.Flags;
        if self.unzeroed.load(Relaxed) {
            desc.Flags |= D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        }
        let mut made = create(&desc);
        if desc.Flags != plain && made.as_ref().is_err_and(|e| e.code() == E_INVALIDARG) {
            desc.Flags = plain;
            made = create(&desc);
            if made.is_ok() {
                self.unzeroed.store(false, Relaxed);
            }
        }
        let raw = made
            .map_err(Error::of("CreateHeap"))?
            .ok_or(Error::OutOfMemory)?;
        if priority != Priority::Normal {
            let level = if priority == Priority::High {
                D3D12_RESIDENCY_PRIORITY_HIGH
            } else {
                D3D12_RESIDENCY_PRIORITY_LOW
            };
            let object: Option<ID3D12Pageable> = raw.cast().ok();
            // A hint: refused, the heap stays at normal.
            // SAFETY: one live object and its priority.
            let _ = unsafe { device.SetResidencyPriority(1, &raw const object, &raw const level) };
        }
        let (mut whole, mut mapped) = (None, None);
        if shared {
            let buffer = self.placed(
                device,
                &raw,
                0,
                size,
                D3D12_RESOURCE_FLAG_NONE,
                heap.fixed_state(),
            )?;
            mapped = map(&buffer)?;
            // SAFETY: a buffer has an address.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            whole = Some((buffer, gpu));
        }
        Ok(Block::new(
            HeapRef { heap: raw, whole },
            size,
            1,
            mapped,
            dedicated,
        ))
    }

    /// Gives a range back; its block goes with the last one.
    pub fn free(&self, key: u64, offset: u64) {
        if key == 0 {
            return;
        }
        if let Some(block) = self.pools.free(key, offset, true) {
            let heap = HEAPS[Pools::<HeapRef>::pool_of(key) / (KINDS * PRIORITIES)];
            self.used[self.segment(heap)].fetch_sub(block.size, Relaxed);
        }
    }

    /// Heap blocks alive: shared, dedicated.
    pub fn blocks(&self) -> (usize, usize) {
        self.pools.count()
    }
}

/// `desc` as the newer struct.
const fn desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION {
            Width: 0,
            Height: 0,
            Depth: 0,
        },
    }
}

/// Maps a buffer for its lifetime: Direct3D unmaps it as it goes.
fn map(buffer: &ID3D12Resource) -> Result<Option<NonNull<u8>>> {
    let mut at = std::ptr::null_mut();
    // SAFETY: a buffer in a heap the CPU maps.
    unsafe { buffer.Map(0, None, Some(&raw mut at)) }.map_err(Error::of("Map"))?;
    Ok(NonNull::new(at.cast()))
}
