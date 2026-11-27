//! Blocks per memory type and ranges in them, placed by numerobis's
//! `alloc` logic; see the [module](super) docs.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use ash::vk;
use numerobis::vulkan::alloc::{self, AllocationCount, Tiling, Usage};
use numerobis::vulkan::memory::{BudgetCache, flags};
use numerobis::vulkan::{ApiVersion, Memory};

use super::{BLOCK_CAP, MemoryUse, Warning};
use crate::error::{Error, Result};

type Hook = Box<dyn Fn(Warning) + Send + Sync>;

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
    /// The type and block, for [`Allocator::free`].
    pub key: u64,
}

// SAFETY: the mapping is a plain address; who writes through it is the
// owner of the range (`Mapped`).
unsafe impl Send for Allocation {}
// SAFETY: as above.
unsafe impl Sync for Allocation {}

pub(crate) struct Allocator {
    memory: Memory,
    pools: Vec<Mutex<TypePool>>,
    pub count: AllocationCount,
    granularity: u64,
    budget: Option<Mutex<BudgetCache>>,
    over_budget: AtomicBool,
    hook: Mutex<Option<Hook>>,
}

// SAFETY: block mappings are reached only under their type's lock or
// through the `Allocation` of a live range.
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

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
        Self {
            pools: (0..memory.types.len()).map(|_| Mutex::default()).collect(),
            memory,
            count,
            granularity: granularity.max(1),
            budget,
            over_budget: AtomicBool::new(false),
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

    /// Whether VRAM has less than `size` left of its budget, read again
    /// when the last read is a second old.
    fn past_budget(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        size: u64,
    ) -> bool {
        let Some(budget) = &self.budget else {
            return false;
        };
        let mut cache = lock(budget);
        let available = cache
            .get(|properties2| {
                // SAFETY: a `VkPhysicalDeviceMemoryProperties2` chain of the
                // cache, on a 1.1 instance and device.
                unsafe {
                    instance
                        .get_physical_device_memory_properties2(physical, &mut *properties2.cast());
                }
            })
            .and_then(Memory::available_vram);
        let over = available.is_some_and(|left| left < size);
        if over != self.over_budget.swap(over, Relaxed) && over {
            drop(cache);
            self.warn(Warning::OverBudget {
                available: available.unwrap_or(0),
            });
        }
        over
    }

    /// A range for `req`, in the first memory type of `wanted`'s waterfall
    /// that has `required` and room.
    #[expect(
        clippy::too_many_arguments,
        reason = "the device's three handles and the request"
    )]
    pub fn allocate(
        &self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        req: vk::MemoryRequirements,
        wanted: MemoryUse,
        tiling: Tiling,
        required: u32,
    ) -> Result<Allocation> {
        let (usage, host_first) = wanted.usage();
        let over = host_first
            || (matches!(usage, Usage::Device | Usage::DeviceMapped)
                && self.past_budget(instance, physical, req.size));
        let types = self.memory.types_for(req.memory_type_bits, usage, over);
        let mut types = types
            .into_iter()
            .filter(|&t| self.memory.types[t as usize].has(required))
            .peekable();
        if types.peek().is_none() {
            return Err(Error::NoMemoryType);
        }
        let mut last = Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        for ty in types {
            match self.allocate_in(device, ty, req, tiling) {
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

    fn allocate_in(
        &self,
        device: &ash::Device,
        ty: u32,
        req: vk::MemoryRequirements,
        tiling: Tiling,
    ) -> Result<Allocation> {
        let heap = self.memory.heaps[self.memory.types[ty as usize].heap].size;
        let block_size = alloc::block_size(heap, BLOCK_CAP);
        let dedicated = alloc::dedicated(req.size, block_size, false);
        let mut pool = lock(&self.pools[ty as usize]);
        if !dedicated {
            for (index, block) in pool.blocks.iter_mut().enumerate() {
                let Some(b) = block.as_mut().filter(|b| !b.dedicated) else {
                    continue;
                };
                if let Some(offset) = b.ranges.alloc(req.size, req.alignment.max(1), tiling) {
                    return Ok(range(ty, index, b, offset));
                }
            }
        }
        let size = if dedicated {
            req.size
        } else {
            block_size.max(req.size)
        };
        let state = self.new_block(device, ty, size, dedicated)?;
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
        Ok(range(ty, index, block, offset))
    }

    fn new_block(
        &self,
        device: &ash::Device,
        ty: u32,
        size: u64,
        dedicated: bool,
    ) -> Result<BlockState> {
        if !self.count.has_room() {
            return Err(Error::AllocationLimit);
        }
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        // SAFETY: a valid size and type of the device.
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

fn range(ty: u32, index: usize, block: &BlockState, offset: u64) -> Allocation {
    Allocation {
        memory: block.memory,
        offset,
        mapped: block.mapped.map(|p| {
            let at = usize::try_from(offset).expect("a mapped offset fits the address space");
            // SAFETY: inside the block's mapping.
            unsafe { p.add(at) }
        }),
        key: key(ty, index),
    }
}

/// Type and block index, never 0 (which means "no allocation").
fn key(ty: u32, index: usize) -> u64 {
    (u64::from(ty) + 1) << 32 | index as u64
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
        assert_ne!(key(0, 0), 0);
    }
}
