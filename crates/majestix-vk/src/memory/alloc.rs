//! Vulkan's side of majestix-core's [`memory`](majestix_core::memory):
//! which memory type, `vkAllocateMemory` and its chains, the budget query;
//! see the [module](super) docs.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant};

use ash::vk;
use majestix_core::memory::{Block, Budgets, Place, Pools, Range};
use numerobis::pci::bar::{Placement, UploadPath};
use numerobis::ram::Ram;
use numerobis::vulkan::alloc::{self, AllocationCount, Tiling, Usage};
use numerobis::vulkan::memory::{BudgetCache, Heap, flags};
use numerobis::vulkan::{ApiVersion, Capability, DeviceInfo, Memory, Plan};

use super::{MemoryPolicy, MemoryUse, OverBudget, Priority, Warning};
use crate::error::{Error, Result};

type Hook = Box<dyn Fn(Warning) + Send + Sync>;

/// How old a read of the free system RAM may be.
const RAM_MAX_AGE: Duration = Duration::from_secs(1);

/// The last read of the RAM and when it was made.
type LastRead = Option<(Instant, Option<Ram>)>;

/// The budget query and its last read.
struct BudgetSource {
    cache: Mutex<BudgetCache>,
    read: Budgets,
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

/// Where a range of a host-visible block is mapped, for the CPU to read or
/// write a buffer outside the frames.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mapping {
    /// The block's mapping, at the range's offset.
    pub ptr: NonNull<u8>,
    pub memory: vk::DeviceMemory,
    /// The range's offset in `memory`.
    pub offset: u64,
    /// The block's size: flushes and invalidates stay inside.
    pub block: u64,
    /// No flush or invalidate needed.
    pub coherent: bool,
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
    pools: Pools<vk::DeviceMemory>,
    pub count: AllocationCount,
    granularity: u64,
    budget: Option<BudgetSource>,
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
    /// Read on every allocation, set rarely: readers don't wait on each
    /// other.
    policy: RwLock<MemoryPolicy>,
    /// `bufferDeviceAddress` is on: every block may back a buffer whose
    /// address a shader takes, which needs
    /// `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` on its memory.
    pub device_address: bool,
    /// `maxMemoryAllocationSize`; `u64::MAX` where the device doesn't say.
    max_allocation: u64,
    /// Bytes of `vkAllocateMemory` live per heap, this device's.
    used: Vec<AtomicU64>,
    /// Treats every type as not coherent, so host access flushes and
    /// invalidates (legal on coherent memory): for tests on GPUs that
    /// only have coherent memory.
    flush_always: AtomicBool,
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
        max_allocation: u64,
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
            .map(|cache| BudgetSource {
                cache: Mutex::new(cache),
                read: Budgets::new(memory.heaps.len()),
            });
        let path = upload_path(&memory, plan);
        Self {
            ram: (path == UploadPath::ZeroCopy && budget.is_none()).then(|| Mutex::new(None)),
            path,
            pools: Pools::new(memory.types.len() * Priority::COUNT),
            count,
            granularity: granularity.max(1),
            budget,
            over_budget: AtomicU32::new(0),
            priorities: plan.has(Capability::MemoryPriority),
            dedicated_info: plan.api >= ApiVersion::V1_1,
            hook: Mutex::new(None),
            policy: RwLock::new(MemoryPolicy::default()),
            // VkMemoryAllocateFlagsInfo is core 1.1 (or VK_KHR_device_group).
            device_address: plan.has(Capability::BufferDeviceAddress)
                && plan.api >= ApiVersion::V1_1,
            max_allocation,
            used: (0..memory.heaps.len()).map(|_| AtomicU64::new(0)).collect(),
            flush_always: AtomicBool::new(false),
            memory,
        }
    }

    pub fn policy(&self) -> MemoryPolicy {
        *self.policy.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn set_policy(&self, policy: MemoryPolicy) {
        *self.policy.write().unwrap_or_else(PoisonError::into_inner) = policy;
    }

    /// Bytes this device has allocated per heap.
    pub fn used(&self) -> Vec<u64> {
        self.used.iter().map(|u| u.load(Relaxed)).collect()
    }

    /// Reads the budget again when the last read is a second old. One
    /// thread reads; the others go on with the last one.
    fn refresh(&self, instance: &ash::Instance, physical: vk::PhysicalDevice) {
        let Some(b) = &self.budget else {
            return;
        };
        if !b.read.is_stale(BUDGET_MAX_AGE) {
            return;
        }
        let Ok(mut cache) = b.cache.try_lock() else {
            return;
        };
        let own: Vec<u64> = self.used();
        let read = cache.refresh(|properties2| {
            // SAFETY: a `VkPhysicalDeviceMemoryProperties2` chain of the
            // cache, on a 1.1 instance and device.
            unsafe {
                instance.get_physical_device_memory_properties2(physical, &mut *properties2.cast());
            }
        });
        let Some(read) = read else {
            return;
        };
        for (h, heap) in read.heaps.iter().enumerate() {
            b.read
                .store(h, heap.budget, heap.usage, own.get(h).copied().unwrap_or(0));
        }
        b.read.mark_read();
    }

    /// `heap`'s budget and the process's usage of it as of the last read,
    /// plus what this device allocated since.
    fn budget_of(&self, heap: usize) -> Option<(u64, u64)> {
        let own = self.used.get(heap).map_or(0, |u| u.load(Relaxed));
        self.budget.as_ref()?.read.current(heap, own)
    }

    /// Whether `size` more bytes in `heap` stay under the policy's cap:
    /// the process's usage against the heap's budget, else this device's
    /// own against the heap's size. Host heaps have no cap.
    fn under_cap(&self, policy: &MemoryPolicy, heap: usize, size: u64) -> bool {
        if policy.cap_percent.is_none()
            || !self.memory.heaps.get(heap).is_some_and(|h| h.device_local)
        {
            return true;
        }
        let own = self.used.get(heap).map_or(0, |u| u.load(Relaxed));
        match self.budget_of(heap) {
            Some((budget, usage)) => policy.fits(budget, usage.max(own), size),
            None => policy.fits(self.memory.heaps[heap].size, own, size),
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
        self.refresh(instance, physical);
        let mut heaps = self.memory.heaps.clone();
        if let Some(b) = &self.budget {
            for (h, heap) in heaps.iter_mut().enumerate() {
                (heap.budget, heap.usage) = b.read.read(h);
            }
        }
        heaps
    }

    /// What is left and used of the device-local heaps' budgets, summed;
    /// `None` without `VK_EXT_memory_budget`.
    pub fn device_budget(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
    ) -> Option<(u64, u64)> {
        self.refresh(instance, physical);
        let mut sum = None::<(u64, u64)>;
        for (h, heap) in self.memory.heaps.iter().enumerate() {
            if heap.device_local {
                let (budget, usage) = self.budget_of(h)?;
                let (left, used) = sum.unwrap_or_default();
                sum = Some((
                    left.saturating_add(budget.saturating_sub(usage)),
                    used.saturating_add(usage),
                ));
            }
        }
        sum
    }

    /// Whether `heap` has less than `size` left of its budget.
    fn past_budget(&self, heap: usize, size: u64) -> bool {
        let available = self
            .budget_of(heap)
            .map(|(budget, usage)| budget.saturating_sub(usage))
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
        let policy = self.policy();
        self.refresh(instance, physical);
        // Cached memory that isn't coherent reads back fast where it is
        // the only cached kind (Mali, Adreno); host access to it flushes
        // and invalidates (`coherence`).
        let non_coherent = request.wanted == MemoryUse::Readback;
        let mut over = host_first;
        if !over && matches!(usage, Usage::Device | Usage::DeviceMapped) {
            let first = self
                .memory
                .types_for_with(bits, usage, false, non_coherent)
                .into_iter()
                .find(|&t| has(t));
            if let Some(t) = first {
                let heap = self.memory.types[t as usize].heap;
                let size = request.req.size;
                over = self.past_budget(heap, size) || !self.under_cap(&policy, heap, size);
                if over {
                    // An empty block kept for later only adds to it.
                    self.release_spares(device, Some(heap));
                }
                if over && policy.over_budget == OverBudget::Fail {
                    return Err(Error::OverBudget {
                        heap: u32::try_from(heap).unwrap_or(u32::MAX),
                    });
                }
            }
        }
        let types = self.memory.types_for_with(bits, usage, over, non_coherent);
        let mut types = types.into_iter().filter(|&t| has(t)).peekable();
        if types.peek().is_none() {
            return Err(Error::NoMemoryType);
        }
        let mut last = Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        for ty in types {
            match self.allocate_in(device, &policy, ty, request) {
                Ok(a) => return Ok(a),
                Err(
                    e @ Error::Vulkan(
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                        | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    ),
                ) => {
                    last = e;
                }
                // Past the cap: the next type (host memory) may take it.
                Err(e @ Error::OverBudget { .. })
                    if policy.over_budget == OverBudget::SpillToHost =>
                {
                    last = e;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }

    /// A range in a block of type `ty`. The pool's lock is held only to
    /// look for room and to file a new block: `vkAllocateMemory` and
    /// `vkMapMemory` run outside it, so threads that allocate in the same
    /// type don't queue behind the driver. Two threads that both found no
    /// room make a block each, and both are used.
    fn allocate_in(
        &self,
        device: &ash::Device,
        policy: &MemoryPolicy,
        ty: u32,
        request: &Request,
    ) -> Result<Allocation> {
        let req = request.req;
        let heap_index = self.memory.types[ty as usize].heap;
        let heap = self.memory.heaps[heap_index].size;
        if req.size > self.max_allocation {
            return Err(Error::Invalid("larger than maxMemoryAllocationSize"));
        }
        let block_size = alloc::block_size(heap, policy.block_cap()).min(self.max_allocation);
        let (prefers, requires) = request.dedicated;
        // A preference is better ignored near the allocation limit.
        let near_limit = u64::from(self.count.live()) * 4 >= u64::from(self.count.limit()) * 3;
        // Lazily allocated memory is committed as a pass touches it, per
        // allocation: a block shared by transient attachments would hold
        // the sum of them, one of its own only what its attachment uses.
        let lazy = self.memory.types[ty as usize].has(flags::LAZILY_ALLOCATED);
        let dedicated =
            requires || lazy || alloc::dedicated(req.size, block_size, prefers && !near_limit);
        let pool_index = self.pool_of(ty, request.priority);
        let place = Place {
            size: req.size,
            align: req.alignment,
            tiling: request.tiling,
        };
        if !dedicated && let Some(range) = self.pools.place(pool_index, place) {
            return Ok(self.allocation(range));
        }
        let size = if dedicated {
            req.size
        } else {
            block_size.max(req.size)
        };
        if !self.under_cap(policy, heap_index, size) {
            return Err(Error::OverBudget {
                heap: u32::try_from(heap_index).unwrap_or(u32::MAX),
            });
        }
        // What the driver asked a block of its own for names its resource;
        // one that is only large doesn't.
        let owner =
            (dedicated && (prefers || requires) && self.dedicated_info).then_some(request.owner);
        let block = self.new_block(device, ty, size, dedicated, request.priority, owner)?;
        // A fresh block holds the resource it was made for.
        match self.pools.file(pool_index, block, place) {
            Ok(range) => Ok(self.allocation(range)),
            Err(block) => {
                // SAFETY: fresh, unused.
                unsafe { self.free_block(device, ty as usize, &block) };
                Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
            }
        }
    }

    fn allocation(&self, range: Range<vk::DeviceMemory>) -> Allocation {
        let ty = Pools::<vk::DeviceMemory>::pool_of(range.key) / Priority::COUNT;
        Allocation {
            memory: range.memory,
            offset: range.offset,
            mapped: range.mapped,
            coherent: self.coherent(ty),
            key: range.key,
        }
    }

    fn new_block(
        &self,
        device: &ash::Device,
        ty: u32,
        size: u64,
        dedicated: bool,
        priority: Priority,
        owner: Option<Owner>,
    ) -> Result<Block<vk::DeviceMemory>> {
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
        let mut address =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if self.device_address {
            info = info.push_next(&mut address);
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
        if let Some(used) = self.used.get(self.memory.types[ty as usize].heap) {
            used.fetch_add(size, Relaxed);
        }
        Ok(Block::new(
            memory,
            size,
            self.granularity,
            mapped,
            dedicated,
        ))
    }

    /// Frees the range at `offset` of the block `key` names, and the block
    /// once it is empty: but for one empty shared block per pool, kept for
    /// the next allocation while the policy sets no cap and the heap is
    /// under its budget ([`trim`](Self::trim) frees it).
    ///
    /// # Safety
    ///
    /// Nothing uses the range any more (its resource is destroyed).
    pub unsafe fn free(&self, device: &ash::Device, key: u64, offset: u64) {
        let ty = Pools::<vk::DeviceMemory>::pool_of(key) / Priority::COUNT;
        let heap = self.memory.types[ty].heap;
        let keep = self.over_budget.load(Relaxed) & (1 << (heap % 32)) == 0
            && self.policy().cap_percent.is_none();
        if let Some(block) = self.pools.free(key, offset, keep) {
            // SAFETY: no range of it is used (the caller's promise for the
            // last one).
            unsafe { self.free_block(device, ty, &block) };
        }
    }

    /// Frees the empty blocks kept for later, of every heap or of `heap`.
    pub fn release_spares(&self, device: &ash::Device, heap: Option<usize>) {
        for pool in 0..self.pools.len() {
            let ty = pool / Priority::COUNT;
            if heap.is_some_and(|h| self.memory.types[ty].heap != h) {
                continue;
            }
            if let Some(block) = self.pools.take_spare(pool) {
                // SAFETY: empty, so nothing uses it.
                unsafe { self.free_block(device, ty, &block) };
            }
        }
    }

    /// Gives a block's memory back.
    ///
    /// # Safety
    ///
    /// Nothing uses it; freeing unmaps it.
    unsafe fn free_block(&self, device: &ash::Device, ty: usize, block: &Block<vk::DeviceMemory>) {
        let (memory, size) = (block.memory, block.size);
        // SAFETY: the caller's promise.
        unsafe { device.free_memory(memory, None) };
        self.count.freed();
        if let Some(used) = self.used.get(self.memory.types[ty].heap) {
            used.fetch_sub(size, Relaxed);
        }
    }

    /// Where the range at `offset` of the block `key` names is mapped;
    /// `None` for memory the CPU doesn't map, or a key of no live block.
    pub fn mapping(&self, key: u64, offset: u64) -> Option<Mapping> {
        let range = self.pools.get(key, offset)?;
        let ty = Pools::<vk::DeviceMemory>::pool_of(key) / Priority::COUNT;
        Some(Mapping {
            ptr: range.mapped?,
            memory: range.memory,
            offset,
            block: range.block,
            coherent: self.coherent(ty),
        })
    }

    /// The pool for `ty` and `priority`: one per priority only where
    /// `VK_EXT_memory_priority` tells the driver; without it, blocks of
    /// every priority are the same and share one pool.
    fn pool_of(&self, ty: u32, priority: Priority) -> usize {
        pool_of(
            ty,
            if self.priorities {
                priority
            } else {
                Priority::Normal
            },
        )
    }

    /// Whether host access to type `ty` needs no flush or invalidate.
    fn coherent(&self, ty: usize) -> bool {
        self.memory.types[ty].has(flags::HOST_VISIBLE | flags::HOST_COHERENT)
            && !self.flush_always.load(Relaxed)
    }

    /// See the field.
    pub fn set_flush_always(&self, on: bool) {
        self.flush_always.store(on, Relaxed);
    }

    /// Frees every block, for a device that goes.
    ///
    /// # Safety
    ///
    /// Nothing uses any of them.
    pub unsafe fn drain(&mut self, device: &ash::Device) {
        for block in self.pools.drain() {
            // SAFETY: the caller's promise.
            unsafe { device.free_memory(block.memory, None) };
            self.count.freed();
        }
        for used in &self.used {
            used.store(0, Relaxed);
        }
    }

    /// The blocks live of each kind, for tests and an F3 line: (shared,
    /// dedicated).
    pub fn blocks(&self) -> (usize, usize) {
        self.pools.count()
    }
}

/// The pool of memory type `ty`'s blocks of `priority`.
fn pool_of(ty: u32, priority: Priority) -> usize {
    ty as usize * Priority::COUNT + priority.index()
}

/// How old a budget read may be.
const BUDGET_MAX_AGE: Duration = Duration::from_secs(1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_per_type_and_priority() {
        assert_eq!(
            pool_of(5, Priority::High),
            5 * Priority::COUNT + Priority::High.index()
        );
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
