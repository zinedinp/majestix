//! Blocks per memory type and ranges in them, placed by numerobis's
//! `alloc` logic; see the [module](super) docs.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use numerobis::pci::bar::{Placement, UploadPath};
use numerobis::ram::Ram;
use numerobis::vulkan::alloc::{self, AllocationCount, Tiling, Usage};
use numerobis::vulkan::memory::{BudgetCache, Heap, flags};
use numerobis::vulkan::{ApiVersion, Capability, DeviceInfo, Memory, Plan};

use super::{BLOCK_CAP, MemoryUse, Priority, Warning};
use crate::error::{Error, Result};

type Hook = Box<dyn Fn(Warning) + Send + Sync>;

/// How old a read of the free system RAM may be.
const RAM_MAX_AGE: Duration = Duration::from_secs(1);

/// The last read of the RAM and when it was made.
type LastRead = Option<(Instant, Option<Ram>)>;

/// One `vkAllocateMemory`.
struct BlockState {
    memory: vk::DeviceMemory,
    ranges: alloc::Block,
    /// The block's mapping, for host-visible types.
    mapped: Option<NonNull<u8>>,
    /// Made for one resource: freed with it, never shared.
    dedicated: bool,
}

#[derive(Default)]
struct TypePool {
    blocks: Vec<Option<BlockState>>,
    free: Vec<u32>,
}

/// A range of a block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Allocation {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    /// The range's mapping, for host-visible types.
    pub mapped: Option<NonNull<u8>>,
    /// The type is also host coherent: writes through `mapped` need no
    /// flush.
    pub coherent: bool,
    /// The pool and block, for [`Allocator::free`].
    pub key: u64,
}

/// The resource a dedicated allocation is made for
/// (`VkMemoryDedicatedAllocateInfo`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Owner {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

/// What [`Allocator::allocate`] is asked for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request {
    pub req: vk::MemoryRequirements,
    pub wanted: MemoryUse,
    pub tiling: Tiling,
    /// Memory property flags the type must have.
    pub required: u32,
    pub priority: Priority,
    /// `VkMemoryDedicatedRequirements`: (prefers, requires).
    pub dedicated: (bool, bool),
    pub owner: Owner,
}

// SAFETY: the mapping is a plain address; who writes through it is the
// owner of the range (`Mapped`).
unsafe impl Send for Allocation {}
// SAFETY: as above.
unsafe impl Sync for Allocation {}

pub(crate) struct Allocator {
    memory: Memory,
    /// One per memory type and [`Priority`]: blocks of one priority each.
    pools: Vec<Mutex<TypePool>>,
    pub count: AllocationCount,
    granularity: u64,
    budget: Option<Mutex<BudgetCache>>,
    /// How uploads reach the device's memory. With
    /// [`ZeroCopy`](UploadPath::ZeroCopy) buffers the GPU uses are mapped
    /// too, so they are written without a staging copy.
    pub path: UploadPath,
    /// Shared system RAM without `VK_EXT_memory_budget`: the RAM free at
    /// the last read, which stands in for the budget.
    ram: Option<Mutex<LastRead>>,
    /// Bit `h`: heap `h` was past its budget at the last look.
    over_budget: AtomicU32,
    /// `VK_EXT_memory_priority` was granted.
    priorities: bool,
    /// `VkMemoryDedicatedAllocateInfo` and the `*2` requirement queries
    /// (core 1.1).
    pub dedicated_info: bool,
    hook: Mutex<Option<Hook>>,
}

// SAFETY: block mappings are reached only under their type's lock or
// through the `Allocation` of a live range.
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

/// How uploads reach the memory of `plan`'s device: zero-copy where it
/// shares system RAM (numerobis's scan places it on the `SoC` or in the CPU
/// package, the driver calls it integrated, or one memory serves both);
/// otherwise as the memory types let the CPU map VRAM.
fn upload_path(memory: &Memory, plan: &Plan) -> UploadPath {
    let device = plan.device_info();
    let placed = device
        .and_then(DeviceInfo::bar)
        .and_then(|gpu| gpu.placement)
        .is_some_and(Placement::shares_system_ram);
    if placed || device.is_some_and(DeviceInfo::is_integrated) || memory.is_unified() {
        UploadPath::ZeroCopy
    } else if memory.full_cpu_access() {
        UploadPath::DirectVram
    } else {
        UploadPath::Staging
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Allocator {
    pub fn new(
        memory: Memory,
        plan: &numerobis::vulkan::Plan,
        limit: u32,
        granularity: u64,
    ) -> Self {
        let count = AllocationCount::new(AllocationCount::DEFAULT_LIMIT);
        count.set_limit(limit);
        // The budget comes through vkGetPhysicalDeviceMemoryProperties2,
        // whose core entry point is null on a 1.0 instance.
        let budget = (plan.app >= ApiVersion::V1_1 && plan.api >= ApiVersion::V1_1)
            .then(|| BudgetCache::for_plan(plan, Duration::from_secs(1)))
            .filter(|_| {
                plan.memory()
                    .is_some_and(|m| m.heaps.iter().any(|h| h.budget.is_some()))
            })
            .map(Mutex::new);
        let path = upload_path(&memory, plan);
        Self {
            ram: (path == UploadPath::ZeroCopy && budget.is_none()).then(|| Mutex::new(None)),
            path,
            pools: (0..memory.types.len() * Priority::COUNT)
                .map(|_| Mutex::default())
                .collect(),
            memory,
            count,
            granularity: granularity.max(1),
            budget,
            over_budget: AtomicU32::new(0),
            priorities: plan.has(Capability::MemoryPriority),
            dedicated_info: plan.api >= ApiVersion::V1_1,
            hook: Mutex::new(None),
        }
    }

    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    pub fn set_hook(&self, hook: Hook) {
        *lock(&self.hook) = Some(hook);
    }

    fn warn(&self, warning: Warning) {
        match &*lock(&self.hook) {
            Some(hook) => hook(warning),
            None => eprintln!("majestix-vk: {warning}"),
        }
    }

    /// The heaps with their budget and usage, read again when the last
    /// read is a second old; without `VK_EXT_memory_budget` as the device
    /// reported them, with neither.
    pub fn heaps(&self, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<Heap> {
        self.with_budget(instance, physical, |m| m.heaps.clone())
            .unwrap_or_else(|| self.memory.heaps.clone())
    }

    fn with_budget<R>(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        f: impl FnOnce(&Memory) -> R,
    ) -> Option<R> {
        let mut cache = lock(self.budget.as_ref()?);
        cache
            .get(|properties2| {
                // SAFETY: a `VkPhysicalDeviceMemoryProperties2` chain of the
                // cache, on a 1.1 instance and device.
                unsafe {
                    instance
                        .get_physical_device_memory_properties2(physical, &mut *properties2.cast());
                }
            })
            .map(f)
    }

    /// Whether `heap` has less than `size` left of its budget.
    fn past_budget(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        heap: usize,
        size: u64,
    ) -> bool {
        let available = self
            .with_budget(instance, physical, |m| {
                let h = m.heaps.get(heap)?;
                Some(h.budget?.saturating_sub(h.usage?))
            })
            .flatten()
            .or_else(|| self.free_ram());
        let over = available.is_some_and(|left| left < size);
        let bit = 1_u32 << (heap % 32);
        let before = if over {
            self.over_budget.fetch_or(bit, Relaxed)
        } else {
            self.over_budget.fetch_and(!bit, Relaxed)
        };
        if over && before & bit == 0 {
            self.warn(Warning::OverBudget {
                heap: u32::try_from(heap).unwrap_or(u32::MAX),
                available: available.unwrap_or(0),
            });
        }
        over
    }

    /// The system RAM free now, for shared memory without a budget; read
    /// again once the last read is [`RAM_MAX_AGE`] old.
    fn free_ram(&self) -> Option<u64> {
        let mut last = lock(self.ram.as_ref()?);
        if last.is_none_or(|(at, _)| at.elapsed() > RAM_MAX_AGE) {
            *last = Some((Instant::now(), numerobis::ram::read()));
        }
        last.and_then(|(_, ram)| ram).map(|ram| ram.available)
    }

    /// A range for `request`, in the first memory type of its waterfall
    /// that has the required flags and room. VRAM goes host first when the
    /// heap of the type it would take is past its budget. Where the GPU shares
    /// system RAM a buffer for the GPU takes a mapped type.
    pub fn allocate(
        &self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        request: &Request,
    ) -> Result<Allocation> {
        let bits = request.req.memory_type_bits;
        let has = |t: u32| self.memory.types[t as usize].has(request.required);
        let (mut usage, host_first) = request.wanted.usage();
        let zero_copy = self.path == UploadPath::ZeroCopy;
        if zero_copy && usage == Usage::Device && matches!(request.owner, Owner::Buffer(_)) {
            usage = Usage::DeviceMapped;
        }
        let over = host_first
            || (matches!(usage, Usage::Device | Usage::DeviceMapped)
                && self
                    .memory
                    .types_for(bits, usage, false)
                    .into_iter()
                    .find(|&t| has(t))
                    .is_some_and(|t| {
                        let heap = self.memory.types[t as usize].heap;
                        self.past_budget(instance, physical, heap, request.req.size)
                    }));
        let types = self.memory.types_for(bits, usage, over);
        let mut types = types.into_iter().filter(|&t| has(t)).peekable();
        if types.peek().is_none() {
            return Err(Error::NoMemoryType);
        }
        let mut last = Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        for ty in types {
            match self.allocate_in(device, ty, request) {
                Ok(a) => return Ok(a),
                Err(
                    e @ Error::Vulkan(
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                        | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    ),
                ) => {
                    last = e;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }

    fn allocate_in(&self, device: &ash::Device, ty: u32, request: &Request) -> Result<Allocation> {
        let req = request.req;
        let tiling = request.tiling;
        let heap = self.memory.heaps[self.memory.types[ty as usize].heap].size;
        let block_size = alloc::block_size(heap, BLOCK_CAP);
        let (prefers, requires) = request.dedicated;
        // A preference is better ignored near the allocation limit.
        let near_limit = u64::from(self.count.live()) * 4 >= u64::from(self.count.limit()) * 3;
        let dedicated = requires || alloc::dedicated(req.size, block_size, prefers && !near_limit);
        let pool_index = pool_of(ty, request.priority);
        let coherent =
            self.memory.types[ty as usize].has(flags::HOST_VISIBLE | flags::HOST_COHERENT);
        let mut pool = lock(&self.pools[pool_index]);
        if !dedicated {
            for (index, block) in pool.blocks.iter_mut().enumerate() {
                let Some(b) = block.as_mut().filter(|b| !b.dedicated) else {
                    continue;
                };
                if let Some(offset) = b.ranges.alloc(req.size, req.alignment.max(1), tiling) {
                    return Ok(range(pool_index, index, b, offset, coherent));
                }
            }
        }
        let size = if dedicated {
            req.size
        } else {
            block_size.max(req.size)
        };
        // What the driver asked a block of its own for names its resource;
        // one that is only large doesn't.
        let owner = (dedicated && (prefers || requires) && self.dedicated_info)
            .then_some(request.owner);
        let state = self.new_block(device, ty, size, dedicated, request.priority, owner)?;
        let index = if let Some(i) = pool.free.pop() {
            i as usize
        } else {
            pool.blocks.push(None);
            pool.blocks.len() - 1
        };
        let block = pool.blocks[index].insert(state);
        let offset = block
            .ranges
            .alloc(req.size, req.alignment.max(1), tiling)
            .expect("a fresh block holds the resource it was made for");
        Ok(range(pool_index, index, block, offset, coherent))
    }

    fn new_block(
        &self,
        device: &ash::Device,
        ty: u32,
        size: u64,
        dedicated: bool,
        priority: Priority,
        owner: Option<Owner>,
    ) -> Result<BlockState> {
        if !self.count.has_room() {
            return Err(Error::AllocationLimit);
        }
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(priority.value());
        if self.priorities {
            info = info.push_next(&mut prio);
        }
        let mut only = match owner {
            Some(Owner::Buffer(b)) => vk::MemoryDedicatedAllocateInfo::default().buffer(b),
            Some(Owner::Image(i)) => vk::MemoryDedicatedAllocateInfo::default().image(i),
            None => vk::MemoryDedicatedAllocateInfo::default(),
        };
        if owner.is_some() {
            info = info.push_next(&mut only);
        }
        // SAFETY: a valid size and type of the device; the chain lives
        // across the call and names a live, unbound resource of it.
        let memory = unsafe { device.allocate_memory(&info, None)? };
        if let Some(live) = self.count.allocated() {
            self.warn(Warning::NearAllocationLimit {
                live,
                limit: self.count.limit(),
            });
        }
        let mapped = if self.memory.types[ty as usize].has(flags::HOST_VISIBLE) {
            // SAFETY: fresh host-visible memory, mapped once for its lifetime.
            match unsafe {
                device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => NonNull::new(p.cast()),
                Err(e) => {
                    // SAFETY: unused.
                    unsafe { device.free_memory(memory, None) };
                    self.count.freed();
                    return Err(e.into());
                }
            }
        } else {
            None
        };
        Ok(BlockState {
            memory,
            ranges: alloc::Block::new(size, self.granularity),
            mapped,
            dedicated,
        })
    }

    /// Frees the range at `offset` of the block `key` names, and the block
    /// once it is empty.
    ///
    /// # Safety
    ///
    /// Nothing uses the range any more (its resource is destroyed).
    pub unsafe fn free(&self, device: &ash::Device, key: u64, offset: u64) {
        let (ty, index) = unkey(key);
        let mut pool = lock(&self.pools[ty]);
        let Some(Some(block)) = pool.blocks.get_mut(index) else {
            return;
        };
        block.ranges.free(offset);
        if block.ranges.is_empty() {
            let block = pool.blocks[index].take().expect("checked above");
            pool.free.push(u32::try_from(index).expect("block index"));
            drop(pool);
            // SAFETY: no range of it is used (the caller's promise for the
            // last one); freeing unmaps it.
            unsafe { device.free_memory(block.memory, None) };
            self.count.freed();
        }
    }

    /// Frees every block, for a device that goes.
    ///
    /// # Safety
    ///
    /// Nothing uses any of them.
    pub unsafe fn drain(&mut self, device: &ash::Device) {
        for pool in &mut self.pools {
            let pool = pool.get_mut().unwrap_or_else(PoisonError::into_inner);
            for block in pool.blocks.drain(..).flatten() {
                // SAFETY: the caller's promise.
                unsafe { device.free_memory(block.memory, None) };
                self.count.freed();
            }
        }
    }

    /// The blocks live of each kind, for tests and an F3 line: (shared,
    /// dedicated).
    pub fn blocks(&self) -> (usize, usize) {
        let mut shared = 0;
        let mut dedicated = 0;
        for pool in &self.pools {
            for b in lock(pool).blocks.iter().flatten() {
                if b.dedicated {
                    dedicated += 1;
                } else {
                    shared += 1;
                }
            }
        }
        (shared, dedicated)
    }
}

fn range(pool: usize, index: usize, block: &BlockState, offset: u64, coherent: bool) -> Allocation {
    Allocation {
        memory: block.memory,
        offset,
        mapped: block.mapped.map(|p| {
            let at = usize::try_from(offset).expect("a mapped offset fits the address space");
            // SAFETY: inside the block's mapping.
            unsafe { p.add(at) }
        }),
        coherent,
        key: key(pool, index),
    }
}

/// The pool of memory type `ty`'s blocks of `priority`.
fn pool_of(ty: u32, priority: Priority) -> usize {
    ty as usize * Priority::COUNT + priority.index()
}

/// Pool and block index, never 0 (which means "no allocation").
fn key(pool: usize, index: usize) -> u64 {
    (pool as u64 + 1) << 32 | index as u64
}

fn unkey(key: u64) -> (usize, usize) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "built from a u32 and a block index"
    )]
    (((key >> 32) - 1) as usize, (key & 0xFFFF_FFFF) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip() {
        assert_eq!(unkey(key(0, 0)), (0, 0));
        assert_eq!(unkey(key(31, 77)), (31, 77));
        assert_eq!(
            unkey(key(pool_of(5, Priority::High), 3)),
            (5 * Priority::COUNT + 2, 3)
        );
        assert_ne!(key(0, 0), 0);
    }

    #[test]
    fn the_upload_path_follows_where_the_memory_is() {
        use numerobis::vulkan::memory::MemoryType;
        use numerobis::vulkan::{ApiVersion as V, Offer, Probe};
        const DL: u32 = flags::DEVICE_LOCAL;
        const HV: u32 = flags::HOST_VISIBLE | flags::HOST_COHERENT;

        let memory = |heaps: &[(u64, bool)], types: &[(u32, usize)]| Memory {
            heaps: heaps
                .iter()
                .map(|&(size, device_local)| Heap {
                    size,
                    device_local,
                    budget: None,
                    usage: None,
                })
                .collect(),
            types: types
                .iter()
                .map(|&(flags, heap)| MemoryType { flags, heap })
                .collect(),
        };
        let plan = Probe::new(Offer::new(V::V1_3, V::V1_3, []), &[]).plan();
        let path = |m: &Memory| upload_path(m, &plan);
        // Adreno X1: device-only, mapped, lazy and protected types on one RAM.
        let adreno = memory(
            &[(16 << 30, true), (4 << 30, true)],
            &[
                (DL, 0),
                (DL | HV, 0),
                (DL | HV | flags::HOST_CACHED, 0),
                (DL | flags::LAZILY_ALLOCATED, 0),
                (DL | flags::PROTECTED, 1),
            ],
        );
        assert_eq!(path(&adreno), UploadPath::ZeroCopy);
        // A card with resizable BAR, and one with the 256 MiB window.
        let rebar = memory(
            &[(12 << 30, true), (32 << 30, false)],
            &[(DL, 0), (HV, 1), (DL | HV, 0)],
        );
        assert_eq!(path(&rebar), UploadPath::DirectVram);
        let small = memory(
            &[(12 << 30, true), (32 << 30, false), (256 << 20, true)],
            &[(DL, 0), (HV, 1), (DL | HV, 2)],
        );
        assert_eq!(path(&small), UploadPath::Staging);
    }
}
