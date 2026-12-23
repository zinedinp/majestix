//! The device: its one queue and fence, the handles, the retire queue.
//!
//! - `create.rs`: buffers, textures, views, sets and targets.
//! - `formats.rs`: what each format can do here.
//! - `backend.rs`: the core trait.
//! - `debug.rs`: the debug layer's messages.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use majestix_core::backend::{Features, IndirectLayout};
use majestix_core::{Dead, Deps, Id, Registry, Retired};
use majestix_dxgi::{Adapter, Factory};
use numerobis::directx::modern::memory::Traits;
use numerobis::directx::modern::{Capability, D3D12_LEVELS, FeatureLevels, Plan, Probe};
use numerobis::directx::{Api, FeatureLevel, Runtime};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{IUnknown, Interface as _};

use crate::command::recorder::Recorder;
use crate::descriptor::{Heap, SamplerTables};
use crate::error::{Error, Result};
use crate::handle::{Kind, PipelineData, SetData};
use crate::memory::heap::Memory;
use crate::pipeline::Library;
use crate::root::{RootKey, RootLayout};

mod backend;
mod create;
mod debug;
mod formats;

pub(crate) use create::{color_view, depth_view, texture_srv};
pub use debug::Message;

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// Descriptors in the shader-visible heap: what feature level `11_0` has room
/// for four times over.
const VIEWS: u32 = 1 << 18;
/// The most a sampler heap may hold.
const SAMPLERS: u32 = 2048;
const COLOR_VIEWS: u32 = 4096;
const DEPTH_VIEWS: u32 = 1024;

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every faster path this crate has, by what it needs.
pub const WANTED: &[Capability] = &[
    Capability::EnhancedBarriers,
    Capability::GpuUploadHeap,
    Capability::Uma,
    Capability::CacheCoherentUma,
    Capability::ResourceHeapTier2,
    Capability::BindingTier2,
    Capability::TypedUavLoads,
    Capability::ExtendedCommandInfo,
    Capability::TriangleFans,
    Capability::RenderPasses,
    Capability::UnrestrictedCopyPitch,
    Capability::UnalignedBlockTextures,
];

/// How a [`Device`] is made.
#[derive(Debug, Clone, Copy)]
pub struct Options<'a> {
    /// The faster paths to take where the device has them: [`WANTED`], or
    /// fewer to run as an older one would.
    pub wanted: &'a [Capability],
    /// With the debug layer and crash breadcrumbs, where they are
    /// installed ([`Device::messages`]).
    pub debug: bool,
    /// With checks of what shaders do, many times slower.
    pub gpu_validation: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            wanted: WANTED,
            debug: false,
            gpu_validation: false,
        }
    }
}

/// The paths taken, read where a command chooses.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools, reason = "each a path of its own")]
pub(crate) struct Paths {
    /// Enhanced barriers, else resource states.
    pub enhanced: bool,
    pub fans: bool,
    pub passes: bool,
    /// Texture copies from any row pitch and offset.
    pub tight_copies: bool,
    /// A draw's first vertex and instance as system values.
    pub draw_parameters: bool,
    /// Binding tier 1: only the write views a shader uses fit.
    pub uav_by_use: bool,
    pub unaligned_blocks: bool,
}

pub(crate) struct Shared {
    pub raw: ID3D12Device2,
    /// For textures made in a layout, with enhanced barriers.
    pub layouts: Option<ID3D12Device10>,
    pub adapter: Adapter,
    pub plan: Plan,
    pub paths: Paths,
    pub features: Features,
    pub formats: formats::Table,
    queue: ID3D12CommandQueue,
    /// The last value signalled; held while something is submitted.
    submitted: Mutex<u64>,
    fence: ID3D12Fence,
    pub memory: Memory,
    pub views: Heap,
    pub samplers: Heap,
    pub color_views: Heap,
    pub depth_views: Heap,
    pub sampler_tables: SamplerTables,
    pub roots: Mutex<HashMap<RootKey, Arc<RootLayout>>>,
    pub signatures: Mutex<HashMap<crate::command::indirect::Key, ID3D12CommandSignature>>,
    pub library: Mutex<Option<Library>>,
    pub blits: crate::command::blit::Pipelines,
    /// Indices that make a triangle fan of triangles.
    pub fan: OnceLock<crate::handle::Buffer>,
    /// Command lists, each with the fence value it is free after.
    recorders: Mutex<Vec<(u64, Recorder)>>,
    /// Submissions in flight: their fence value and the epoch each pins.
    pins: Mutex<Vec<(u64, u64)>>,
    /// Without enhanced barriers: the state each texture is in once
    /// everything submitted has run; none while it was never used.
    pub states: Mutex<HashMap<Id, u32>>,
    /// The textures drawn beside a swap chain, each with the buffer that
    /// shows it this frame.
    pub shown: Mutex<HashMap<Id, crate::handle::Texture>>,
    pub registry: Registry<Kind>,
    retired: Mutex<Retired<Kind>>,
    deps: Mutex<Deps>,
    any_deps: AtomicBool,
    pub epoch: AtomicU64,
    completed: AtomicU64,
    frames: AtomicU32,
    lost: AtomicBool,
    info: Option<ID3D12InfoQueue>,
}

/// A Direct3D 12 device. Cheap to clone; every clone is the same one.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = &*self.shared;
        f.debug_struct("Device")
            .field("adapter", &s.adapter.info().name)
            .field("level", &s.plan.level)
            .field("paths", &s.paths)
            .finish_non_exhaustive()
    }
}

/// `CheckFeatureSupport` as a [`Probe`] asks.
fn check(device: &ID3D12Device, feature: u32, data: *mut std::ffi::c_void, size: u32) -> bool {
    // SAFETY: the struct `feature` names, of its size (numerobis's table).
    unsafe { device.CheckFeatureSupport(D3D12_FEATURE(feature.cast_signed()), data, size) }.is_ok()
}

/// The highest feature level `device` has.
fn level(device: &ID3D12Device) -> FeatureLevel {
    let mut levels = FeatureLevels::new(&D3D12_LEVELS);
    let size = u32::try_from(size_of::<FeatureLevels>()).expect("a small struct");
    check(
        device,
        numerobis::directx::modern::D3D12_FEATURE_FEATURE_LEVELS,
        (&raw mut levels).cast(),
        size,
    );
    levels.max().unwrap_or(FeatureLevel::L11_0)
}

impl Device {
    /// A device on `adapter`, one of `factory`'s.
    ///
    /// # Errors
    ///
    /// When the adapter has no feature level `11_0` or no shader model 6.0
    /// ([`Error::Unsupported`]), or its driver fails.
    pub fn new(factory: &Factory, adapter: &Adapter, options: &Options<'_>) -> Result<Self> {
        let _ = factory;
        if options.debug {
            debug::enable(options.gpu_validation);
        }
        let mut raw: Option<ID3D12Device> = None;
        // SAFETY: a live adapter.
        unsafe { D3D12CreateDevice(adapter.raw(), D3D_FEATURE_LEVEL_11_0, &raw mut raw) }
            .map_err(Error::of("D3D12CreateDevice"))?;
        let raw = raw.ok_or(Error::Unsupported("Direct3D 12"))?;
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: a complete description.
        let queue = unsafe { raw.CreateCommandQueue(&raw const desc) }
            .map_err(Error::of("CreateCommandQueue"))?;
        // SAFETY: the direct queue just made on the device, whose adapter
        // this is; nothing else knows either.
        unsafe { Self::adopt(adapter, &raw, queue, options.wanted) }
    }

    /// The layer on a device and direct queue the host made; both stay the
    /// host's, too.
    ///
    /// # Errors
    ///
    /// When it lacks what every use needs ([`Error::Unsupported`]).
    ///
    /// # Safety
    ///
    /// `queue` is a direct queue of `device`, made on `adapter`. What the
    /// host submits to it finishes before the layer's resources it uses are
    /// retired, and leaves them in the state it found them.
    pub unsafe fn adopt(
        adapter: &Adapter,
        device: &ID3D12Device,
        queue: ID3D12CommandQueue,
        wanted: &[Capability],
    ) -> Result<Self> {
        let raw: ID3D12Device2 = device
            .cast()
            .map_err(|_| Error::Unsupported("ID3D12Device2 (Windows 10 1709)"))?;
        // Asked for its verdict, not as a path of its own.
        let caps: Vec<Capability> = wanted
            .iter()
            .copied()
            .chain([Capability::RootSignature11])
            .collect();
        let mut probe =
            Probe::new(Api::D3D12, level(device), &caps).with_adapter(adapter.info().clone());
        probe.fill(|feature, data, size| check(device, feature, data, size));
        let plan = probe.plan();
        let model = plan.shader_model.map_or((0, 0), |m| (m.major, m.minor));
        if model < (6, 0) {
            return Err(Error::Unsupported("shader model 6.0"));
        }
        if !plan.has(Capability::RootSignature11) {
            return Err(Error::Unsupported("root signature 1.1"));
        }
        let layouts = plan
            .has(Capability::EnhancedBarriers)
            .then(|| device.cast::<ID3D12Device10>().ok())
            .flatten();
        let paths = Paths {
            enhanced: layouts.is_some(),
            fans: plan.has(Capability::TriangleFans),
            passes: plan.has(Capability::RenderPasses),
            tight_copies: plan.has(Capability::UnrestrictedCopyPitch),
            draw_parameters: model >= (6, 8) && plan.has(Capability::ExtendedCommandInfo),
            uav_by_use: !plan.has(Capability::BindingTier2),
            unaligned_blocks: plan.has(Capability::UnalignedBlockTextures),
        };
        let formats = formats::Table::new(device, plan.has(Capability::TypedUavLoads));
        let id = NEXT_DEVICE.fetch_add(1, SeqCst);
        // SAFETY: plain calls on the live device.
        let fence = unsafe { raw.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(Error::of("CreateFence"))?;
        let heap = |ty, count, visible, name| Heap::new(&raw, ty, count, visible, name);
        let memory = Memory::new(
            adapter.clone(),
            Traits::of(&plan),
            plan.has(Capability::ResourceHeapTier2),
            paths.enhanced,
        );
        Ok(Self {
            shared: Arc::new(Shared {
                features: formats.features(&plan),
                formats,
                memory,
                views: heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, VIEWS, true, "view")?,
                samplers: heap(
                    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    SAMPLERS,
                    true,
                    "sampler",
                )?,
                color_views: heap(
                    D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    COLOR_VIEWS,
                    false,
                    "render target",
                )?,
                depth_views: heap(
                    D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    DEPTH_VIEWS,
                    false,
                    "depth-stencil",
                )?,
                layouts,
                adapter: adapter.clone(),
                plan,
                paths,
                queue,
                submitted: Mutex::new(0),
                fence,
                sampler_tables: SamplerTables::default(),
                roots: Mutex::default(),
                signatures: Mutex::default(),
                library: Mutex::new(None),
                blits: crate::command::blit::Pipelines::default(),
                fan: OnceLock::new(),
                shown: Mutex::default(),
                recorders: Mutex::default(),
                pins: Mutex::default(),
                states: Mutex::default(),
                registry: Registry::new(id),
                retired: Mutex::new(Retired::default()),
                deps: Mutex::new(Deps::default()),
                any_deps: AtomicBool::new(false),
                epoch: AtomicU64::new(1),
                completed: AtomicU64::new(0),
                frames: AtomicU32::new(0),
                lost: AtomicBool::new(false),
                info: raw.cast().ok(),
                raw,
            }),
        })
    }

    #[must_use]
    pub fn raw(&self) -> &ID3D12Device2 {
        &self.shared.raw
    }

    /// The direct queue everything goes to. What the host submits to it
    /// itself keeps to [`adopt`](Self::adopt)'s promise.
    #[must_use]
    pub fn queue(&self) -> &ID3D12CommandQueue {
        &self.shared.queue
    }

    #[must_use]
    pub fn adapter(&self) -> &Adapter {
        &self.shared.adapter
    }

    /// Who implements it: Windows and the GPU's driver, or a layer.
    #[must_use]
    pub fn runtime(&self) -> Runtime {
        let info = self.shared.adapter.info();
        if Runtime::is_warp(info.vendor_id, info.device_id) {
            return Runtime::Warp;
        }
        let answers = |id: &numerobis::directx::Guid| {
            let id = windows::core::GUID::from_values(id.data1, id.data2, id.data3, id.data4);
            let mut found = std::ptr::null_mut();
            // SAFETY: a live object asked for an interface by its id.
            let hr = unsafe { self.shared.raw.query(&raw const id, &raw mut found) };
            if hr.is_err() || found.is_null() {
                return false;
            }
            // SAFETY: the reference just handed out, released here.
            drop(unsafe { IUnknown::from_raw(found) });
            true
        };
        Runtime::ALL
            .into_iter()
            .find(|r| {
                r.apis().contains(&Api::D3D12)
                    && r.interfaces()
                        .iter()
                        .any(|(on, _, id)| *on == "ID3D12Device" && answers(id))
            })
            .unwrap_or(Runtime::Microsoft)
    }

    /// What the device has, and why it lacks the rest.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.shared.plan
    }

    /// Whether barriers name layouts, else resource states.
    #[must_use]
    pub fn has_enhanced_barriers(&self) -> bool {
        self.shared.paths.enhanced
    }

    pub fn set_memory_policy(&self, policy: crate::MemoryPolicy) {
        self.shared.memory.set_policy(policy);
    }

    #[must_use]
    pub fn memory_policy(&self) -> crate::MemoryPolicy {
        self.shared.memory.policy()
    }

    /// Heap blocks alive: those resources share, and those of one.
    #[must_use]
    pub fn memory_blocks(&self) -> (usize, usize) {
        self.shared.memory.blocks()
    }

    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.shared.lost.load(SeqCst)
    }

    /// Why the GPU was removed; `None` while it isn't.
    #[must_use]
    pub fn removed_reason(&self) -> Option<windows::core::Error> {
        // SAFETY: a plain query.
        unsafe { self.shared.raw.GetDeviceRemovedReason() }.err()
    }

    /// The frame being recorded, counting from 1.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.shared.epoch.load(SeqCst)
    }

    /// Whether everything recorded in `epoch` has finished.
    #[must_use]
    pub fn finished(&self, epoch: u64) -> bool {
        self.shared.finished(epoch)
    }

    /// GPU timestamps per second ([`Timestamps`](crate::Timestamps)).
    ///
    /// # Errors
    ///
    /// The device was lost.
    pub fn timestamp_frequency(&self) -> Result<u64> {
        let s = &*self.shared;
        // SAFETY: a plain query on a direct queue.
        s.run("GetTimestampFrequency", unsafe {
            s.queue.GetTimestampFrequency()
        })
    }
}

impl Shared {
    /// # Panics
    ///
    /// When `id` was retired, or is another device's.
    pub fn check(&self, id: Id, what: &'static str) {
        assert!(
            self.registry.is_live(id),
            "{what} used after it (or something it names) was retired, or on another device"
        );
    }

    pub fn try_check(&self, id: Id) -> Result<()> {
        if self.registry.is_live(id) {
            Ok(())
        } else {
            Err(Error::Stale)
        }
    }

    pub fn alive(&self) -> Result<()> {
        if self.lost.load(SeqCst) {
            Err(Error::DeviceLost)
        } else {
            Ok(())
        }
    }

    /// `result` of the call `what`, noting a lost device.
    pub fn run<T>(&self, what: &'static str, result: windows::core::Result<T>) -> Result<T> {
        result.map_err(|e| self.note(Error::of(what)(e)))
    }

    pub fn note(&self, e: Error) -> Error {
        if e == Error::DeviceLost {
            self.lost.store(true, SeqCst);
        }
        e
    }

    pub const fn indirect_layout(&self) -> IndirectLayout {
        if self.paths.draw_parameters {
            IndirectLayout::PLAIN
        } else {
            IndirectLayout::WITH_BASES
        }
    }

    /// The last fence value the GPU reached. A lost device reaches all.
    pub fn reached(&self) -> u64 {
        // SAFETY: a plain query.
        let value = unsafe { self.fence.GetCompletedValue() };
        if value == u64::MAX {
            self.lost.store(true, SeqCst);
        }
        value
    }

    /// Waits up to `timeout` for the fence to reach `value`: whether it
    /// did.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<bool> {
        if self.reached() >= value {
            return self.alive().map(|()| true);
        }
        // SAFETY: an unnamed event, closed below.
        let event = self.run("CreateEvent", unsafe {
            CreateEventW(None, true, false, None)
        })?;
        let event = Event(event);
        // SAFETY: a live event.
        self.run("SetEventOnCompletion", unsafe {
            self.fence.SetEventOnCompletion(value, event.0)
        })?;
        // `u32::MAX` waits without end.
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: the live event.
        let waited = unsafe { WaitForSingleObject(event.0, ms) };
        if waited == WAIT_OBJECT_0 {
            self.reached();
            return self.alive().map(|()| true);
        }
        if waited == WAIT_TIMEOUT {
            return Ok(false);
        }
        Err(Error::Direct3D {
            what: "WaitForSingleObject",
            source: windows::core::Error::from_thread(),
        })
    }

    /// Runs `list` on the queue: the fence value that says it is done.
    pub fn execute(&self, list: &ID3D12GraphicsCommandList) -> Result<u64> {
        let base: ID3D12CommandList = self.run("ID3D12CommandList", list.cast())?;
        let mut value = lock(&self.submitted);
        *value += 1;
        // SAFETY: a closed list whose resources live until the fence says
        // it is done; the queue's lock is held, so values rise in order.
        let signalled = unsafe {
            self.queue.ExecuteCommandLists(&[Some(base)]);
            self.queue.Signal(&self.fence, *value)
        };
        self.run("Signal", signalled)?;
        Ok(*value)
    }

    /// Waits for all the queue was given: what was submitted, presents,
    /// and what a host submitted itself.
    pub fn drain(&self) -> Result<()> {
        let value = {
            let mut value = lock(&self.submitted);
            *value += 1;
            // SAFETY: a live queue and fence; the lock keeps values rising.
            let signalled = unsafe { self.queue.Signal(&self.fence, *value) };
            self.run("Signal", signalled)?;
            *value
        };
        self.wait(value, Duration::MAX).map(drop)
    }

    pub const fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A command list to record, its memory free.
    pub fn recorder(&self) -> Result<Recorder> {
        self.alive()?;
        let reached = self.reached();
        let free = {
            let mut all = lock(&self.recorders);
            all.iter()
                .position(|&(value, _)| value <= reached)
                .map(|at| all.swap_remove(at).1)
        };
        match free {
            Some(mut recorder) => {
                recorder.reset(self)?;
                Ok(recorder)
            }
            None => Recorder::new(self),
        }
    }

    /// Takes `recorder` back, free once the fence reached `value` (0: now).
    pub fn give_recorder(&self, value: u64, recorder: Recorder) {
        lock(&self.recorders).push((value, recorder));
    }

    /// Claims the frame ring: there is one, as the retire queue counts its
    /// frames.
    pub fn claim_frames(&self, count: u32) -> Result<()> {
        let _retired = lock(&self.retired);
        self.frames
            .compare_exchange(0, count, SeqCst, SeqCst)
            .map(|_| ())
            .map_err(|_| Error::FramesTaken)
    }

    pub fn release_frames(&self) {
        let _retired = lock(&self.retired);
        self.frames.store(0, SeqCst);
    }

    /// Holds back what is retired from the epoch on that is being
    /// recorded, for a submission beside the frames. Without a frame ring
    /// it starts an epoch of its own.
    pub fn pin(&self) -> u64 {
        let mut retired = lock(&self.retired);
        let epoch = self.epoch.load(SeqCst);
        retired.pin(epoch);
        if self.frames.load(SeqCst) == 0 {
            self.epoch.store(epoch + 1, SeqCst);
        }
        epoch
    }

    pub fn unpin(&self, epoch: u64) {
        lock(&self.retired).unpin(epoch);
    }

    /// The submission that pinned `epoch` is done at `value`.
    pub fn pinned_until(&self, value: u64, epoch: u64) {
        lock(&self.pins).push((value, epoch));
    }

    /// Releases the pins of the submissions that finished.
    pub fn poll(&self) {
        let reached = self.reached();
        lock(&self.pins).retain(|&(value, epoch)| {
            let runs = value > reached;
            if !runs {
                self.unpin(epoch);
            }
            runs
        });
    }

    /// Files what `dead` holds, freed once the frames that may use it are
    /// done.
    pub fn file(&self, dead: Dead<Kind>) {
        let mut retired = lock(&self.retired);
        let epoch = self.epoch.load(SeqCst);
        retired.push(epoch, dead);
    }

    fn end(&self, id: Id) -> bool {
        let Some(dead) = self.registry.remove(id) else {
            return false;
        };
        if dead.kind == Kind::Texture && !self.paths.enhanced {
            lock(&self.states).remove(&id);
        }
        self.file(dead);
        true
    }

    /// Ends `id` and everything that names it; `false` when it was ended
    /// before.
    pub fn retire(&self, id: Id) -> bool {
        if !self.end(id) {
            return false;
        }
        if self.any_deps.load(SeqCst) {
            let mut deps = lock(&self.deps);
            deps.detach(id);
            let mut stack = deps.children.remove(&id).unwrap_or_default();
            while let Some(child) = stack.pop() {
                deps.detach(child);
                self.end(child);
                stack.extend(deps.children.remove(&child).unwrap_or_default());
            }
        }
        true
    }

    /// Ends `id`, which nothing on the GPU uses, and lets go of it at once.
    pub fn release_now(&self, id: Id) {
        let Some(dead) = self.registry.remove(id) else {
            return;
        };
        lock(&self.states).remove(&id);
        let mut deps = lock(&self.deps);
        let children = deps.children.remove(&id).unwrap_or_default();
        for child in children {
            deps.detach(child);
            self.end(child);
        }
        // SAFETY: the caller's word that the GPU is done with it.
        unsafe { self.destroy(dead) };
    }

    /// Ends `child` with any of `parents`; an error when one is stale
    /// already (then `child` ends now).
    pub fn depend(&self, child: Id, parents: &[Id]) -> Result<()> {
        let mut deps = lock(&self.deps);
        if !parents.iter().all(|&p| self.registry.is_live(p)) {
            drop(deps);
            self.end(child);
            return Err(Error::Stale);
        }
        self.any_deps.store(true, SeqCst);
        for &p in parents {
            deps.children.entry(p).or_default().push(child);
        }
        deps.parents
            .entry(child)
            .or_default()
            .extend_from_slice(parents);
        Ok(())
    }

    /// Frees what was retired up to the epoch `completed`.
    pub fn collect(&self, completed: u64) {
        self.collect_with(|_| completed);
    }

    /// Frees what is known to be done: without a frame ring everything no
    /// submission pins.
    pub fn collect_done(&self) {
        self.collect_with(|frames| {
            if frames == 0 {
                u64::MAX
            } else {
                self.completed.load(SeqCst)
            }
        });
    }

    fn collect_with(&self, completed: impl FnOnce(u32) -> u64) {
        let (dead, taken) = {
            let mut retired = lock(&self.retired);
            let completed = completed(self.frames.load(SeqCst));
            (retired.take(completed), retired.limit(completed))
        };
        // Past the epoch being recorded is nothing finished.
        let limit = taken.min(self.epoch.load(SeqCst).saturating_sub(1));
        self.completed.fetch_max(limit, SeqCst);
        for d in dead {
            // SAFETY: retired, and its epoch has completed.
            unsafe { self.destroy(d) };
        }
    }

    pub fn finished(&self, epoch: u64) -> bool {
        if self.frames.load(SeqCst) == 0 {
            self.poll();
            lock(&self.retired).limit(u64::MAX) >= epoch
        } else {
            epoch <= self.completed.load(SeqCst)
        }
    }

    pub fn wait_idle(&self) -> Result<()> {
        self.alive()?;
        self.drain()?;
        self.poll();
        // Without a frame ring nothing is being recorded but submissions,
        // which pin their epoch while they are.
        let completed = if self.frames.load(SeqCst) == 0 {
            u64::MAX
        } else {
            self.epoch.load(SeqCst) - 1
        };
        self.collect(completed);
        Ok(())
    }

    /// Frees what `dead` holds.
    ///
    /// # Safety
    ///
    /// Filed by this device, given once, and the GPU is done with it.
    pub unsafe fn destroy(&self, dead: Dead<Kind>) {
        let range = |offset: u64, len: u64| majestix_core::arena::Range {
            offset: u32::try_from(offset).expect("a descriptor's index"),
            len: u32::try_from(len).expect("a descriptor count"),
        };
        match dead.kind {
            Kind::Buffer | Kind::Texture => {
                if dead.raw != 0 {
                    // SAFETY: the reference the slot held.
                    drop(unsafe { ID3D12Resource::from_raw(dead.raw as *mut _) });
                }
                self.memory.free(dead.owner, dead.offset);
            }
            Kind::TexelView => {}
            Kind::Sampler => {
                // SAFETY: boxed when it was filed.
                drop(unsafe { Box::from_raw(dead.raw as *mut D3D12_SAMPLER_DESC) });
            }
            Kind::Pipeline => {
                // SAFETY: as above.
                drop(unsafe { Box::from_raw(dead.raw as *mut PipelineData) });
            }
            Kind::Set => {
                // SAFETY: as above.
                let set = unsafe { Box::from_raw(dead.raw as *mut SetData) };
                if let Some((range, _)) = set.views {
                    self.views.give(range);
                }
                if let Some((key, _)) = &set.samplers {
                    self.sampler_tables.give(&self.samplers, key);
                }
            }
            Kind::Target => {
                if dead.owner != 0 {
                    self.color_views.give(range(dead.raw, dead.owner));
                }
                if dead.offset != 0 {
                    self.depth_views.give(range(dead.offset - 1, 1));
                }
            }
            Kind::Views => self.views.give(range(dead.raw, dead.owner)),
            // SAFETY: the reference the slot held.
            Kind::Object => drop(unsafe { IUnknown::from_raw(dead.raw as *mut _) }),
        }
    }
}

/// An event handle, closed on drop.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: ours, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // The last owner: no frame ring or recording is left.
        if !self.lost.load(SeqCst) {
            let _ = self.drain();
        }
        let retired = self
            .retired
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let mut dead = retired.drain();
        dead.extend(self.registry.drain());
        for d in dead {
            // SAFETY: the GPU is idle or gone.
            unsafe { self.destroy(d) };
        }
    }
}
