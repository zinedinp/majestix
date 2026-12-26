//! The device: its immediate context, the handles, what is retired.
//!
//! - `create.rs`: buffers, samplers, sets and targets. `views.rs`:
//!   textures and their views.
//! - `formats.rs`: what each format can do here.
//! - `backend.rs`: the core trait.
//! - `debug.rs`: the debug layer's messages.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::time::Duration;

use majestix_core::backend::Features;
use majestix_core::{Dead, Deps, Id, Registry};
use majestix_dxgi::{Adapter, Factory};
use numerobis::directx::modern::{Capability, D3d11Feature, Plan, Probe};
use numerobis::directx::{Api, FeatureLevel, Runtime};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL};
use windows::Win32::Graphics::Direct3D11::*;
use windows::core::{IUnknown, Interface as _};

use crate::command::{Blits, Copied};
use crate::error::{Error, Result};
use crate::handle::{BufferData, Kind, PipelineData, SetData, TargetData, TexelData, TextureData};
use crate::memory::constants::Constants;
use crate::memory::readback::Pool;
use crate::memory::write::Upload;
use crate::timeline::Timeline;

mod backend;
mod create;
mod debug;
mod formats;
mod views;

pub(crate) use create::has_stencil;
pub use debug::Message;

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// What this crate asks the device for ([`Device::plan`]).
pub const WANTED: &[Capability] = &[
    Capability::TypedUavLoads,
    Capability::Uma,
    Capability::DriverConcurrentCreates,
];

/// How a [`Device`] is made.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Direct3D 11.1's paths and later where the device has them, else as
    /// a feature level `11_0` device of Direct3D 11.0 would run.
    pub fast: bool,
    /// With the debug layer, where it is installed ([`Device::messages`]).
    pub debug: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            fast: true,
            debug: false,
        }
    }
}

/// The paths taken, read where a command chooses.
#[derive(Debug, Clone, Copy, Default)]
#[allow(clippy::struct_excessive_bools, reason = "each a path of its own")]
pub(crate) struct Paths {
    /// Constant buffers bind by range and are written in place.
    pub constants: bool,
    /// Copies inside one buffer may overlap.
    pub overlap: bool,
    /// Dynamic buffers shaders read are written in place.
    pub reads_in_place: bool,
    /// The driver heeds what is discarded.
    pub discard: bool,
}

impl Paths {
    fn of(raw: &ID3D11Device) -> Self {
        const OPTIONS: D3d11Feature = D3d11Feature::Options;
        let mut words = [0u32; 32];
        let count = OPTIONS.fields().len();
        let size = u32::try_from(count * 4).unwrap_or(0);
        debug_assert!(count <= words.len());
        // SAFETY: the struct this feature fills is `count` words long.
        let known = unsafe {
            raw.CheckFeatureSupport(
                D3D11_FEATURE(OPTIONS.id().cast_signed()),
                words.as_mut_ptr().cast(),
                size,
            )
        };
        if known.is_err() {
            return Self::default();
        }
        let has = |name| OPTIONS.index(name).is_some_and(|i| words[i] != 0);
        Self {
            constants: has("ConstantBufferOffsetting")
                && has("ConstantBufferPartialUpdate")
                && has("MapNoOverwriteOnDynamicConstantBuffer"),
            overlap: has("CopyWithOverlap"),
            reads_in_place: has("MapNoOverwriteOnDynamicBufferSRV"),
            discard: has("DiscardAPIsSeenByDriver"),
        }
    }
}

pub(crate) struct Shared {
    pub raw: ID3D11Device,
    pub context: ID3D11DeviceContext,
    /// For Direct3D 11.1's paths.
    pub context1: Option<ID3D11DeviceContext1>,
    pub annotation: Option<ID3DUserDefinedAnnotation>,
    pub adapter: Adapter,
    pub plan: Plan,
    pub paths: Paths,
    pub features: Features,
    pub formats: formats::Table,
    timeline: Timeline,
    pub constants: Constants,
    pub upload: Upload,
    /// The constant buffers uniforms are copied into.
    pub copied: RefCell<HashMap<(usize, usize, u32), Copied>>,
    /// A draw's first vertex and instance, copied from its arguments.
    pub bases: OnceCell<ID3D11Buffer>,
    pub pool: Pool,
    pub blits: OnceCell<Blits>,
    /// Indices that make a triangle fan of triangles.
    pub fan: OnceCell<ID3D11Buffer>,
    pub registry: Registry<Kind>,
    /// Retired while something was open that may follow their handles.
    dead: RefCell<Vec<Dead<Kind>>>,
    deps: RefCell<Deps>,
    /// The frame being recorded, counting from 1.
    pub epoch: Cell<u64>,
    /// Past epochs the GPU may still work on, with the value that ends each.
    ended: RefCell<VecDeque<(u64, u64)>>,
    /// The last epoch the GPU is done with.
    done: Cell<u64>,
    /// Frames and recordings open.
    depth: Cell<u32>,
    /// Commands went out since the last signal.
    pub unsignalled: Cell<bool>,
    pub frames: Cell<u32>,
    lost: Cell<bool>,
    /// The recording whose state is on the context, and the last there was.
    pub owner: Cell<u64>,
    serial: Cell<u64>,
    info: Option<ID3D11InfoQueue>,
}

/// A Direct3D 11 device. Cheap to clone; every clone is the same one.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Rc<Shared>,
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

/// The highest of `levels` that `adapter` has, with `flags`.
fn create(
    adapter: &Adapter,
    flags: D3D11_CREATE_DEVICE_FLAG,
    levels: &[FeatureLevel],
) -> windows::core::Result<Option<ID3D11Device>> {
    let levels: Vec<_> = levels
        .iter()
        .map(|l| D3D_FEATURE_LEVEL(l.raw().cast_signed()))
        .collect();
    let mut raw = None;
    // SAFETY: a live adapter, whose driver type is unknown by rule.
    unsafe {
        D3D11CreateDevice(
            adapter.raw(),
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            flags,
            Some(&levels),
            D3D11_SDK_VERSION,
            Some(&raw mut raw),
            None,
            None,
        )
    }?;
    Ok(raw)
}

impl Device {
    /// A device on `adapter`, one of `factory`'s.
    ///
    /// # Errors
    ///
    /// When the adapter has no feature level `11_0`, or its driver fails.
    pub fn new(factory: &Factory, adapter: &Adapter, options: &Options) -> Result<Self> {
        use FeatureLevel as L;
        const FAST: &[FeatureLevel] = &[L::L12_1, L::L12_0, L::L11_1, L::L11_0];
        const FLOOR: &[FeatureLevel] = &[L::L11_0];
        let _ = factory;
        let debug = [D3D11_CREATE_DEVICE_DEBUG, D3D11_CREATE_DEVICE_FLAG(0)];
        let flags = if options.debug {
            &debug[..]
        } else {
            &debug[1..]
        };
        let levels = if options.fast {
            &[FAST, FLOOR][..]
        } else {
            &[FLOOR][..]
        };
        // Without the debug layer, or on Windows 7, a call with it or with
        // later levels fails as a whole.
        let mut made = Ok(None);
        'tries: for &flags in flags {
            for levels in levels {
                made = create(adapter, flags, levels);
                if made.is_ok() {
                    break 'tries;
                }
            }
        }
        let raw = made
            .map_err(Error::of("D3D11CreateDevice"))?
            .ok_or(Error::Unsupported("Direct3D 11"))?;
        // SAFETY: just made on this adapter; nothing else knows it.
        unsafe { Self::adopt(adapter, &raw, options.fast) }
    }

    /// The layer on a device the host made, which stays the host's, too;
    /// `fast` as in [`Options`].
    ///
    /// # Errors
    ///
    /// When it lacks what every use needs ([`Error::Unsupported`]).
    ///
    /// # Safety
    ///
    /// `device` was made on `adapter`, and not as single-threaded. While a
    /// recording is open the host leaves its immediate context alone but
    /// through [`Recording::raw`](crate::Recording::raw); the context's
    /// state is the layer's to change.
    pub unsafe fn adopt(adapter: &Adapter, device: &ID3D11Device, fast: bool) -> Result<Self> {
        // SAFETY: plain queries.
        let (level, context) = unsafe { (device.GetFeatureLevel(), device.GetImmediateContext()) };
        let context = context.map_err(Error::of("GetImmediateContext"))?;
        let level = FeatureLevel::from_raw(level.0.cast_unsigned())
            .filter(|l| l.raw() >= FeatureLevel::L11_0.raw())
            .ok_or(Error::Unsupported("feature level 11_0"))?;
        let mut probe = Probe::new(Api::D3D11, level, WANTED).with_adapter(adapter.info().clone());
        probe.fill(|feature, data, size| {
            // SAFETY: the struct `feature` names, of its size (numerobis's
            // table).
            unsafe { device.CheckFeatureSupport(D3D11_FEATURE(feature.cast_signed()), data, size) }
                .is_ok()
        });
        let plan = probe.plan();
        let context1: Option<ID3D11DeviceContext1> = fast.then(|| context.cast().ok()).flatten();
        let paths = if context1.is_some() {
            Paths::of(device)
        } else {
            Paths::default()
        };
        let formats = formats::Table::new(device);
        Ok(Self {
            shared: Rc::new(Shared {
                raw: device.clone(),
                annotation: context.cast().ok(),
                context1,
                adapter: adapter.clone(),
                features: formats.features(&plan),
                formats,
                plan,
                paths,
                timeline: Timeline::new(device, &context, fast),
                context,
                constants: Constants::default(),
                upload: Upload::default(),
                copied: RefCell::default(),
                bases: OnceCell::new(),
                pool: Pool::default(),
                blits: OnceCell::new(),
                fan: OnceCell::new(),
                registry: Registry::new(NEXT_DEVICE.fetch_add(1, SeqCst)),
                dead: RefCell::default(),
                deps: RefCell::default(),
                epoch: Cell::new(1),
                ended: RefCell::default(),
                done: Cell::new(0),
                depth: Cell::new(0),
                unsignalled: Cell::new(false),
                frames: Cell::new(0),
                lost: Cell::new(false),
                owner: Cell::new(0),
                serial: Cell::new(0),
                info: device.cast().ok(),
            }),
        })
    }

    #[must_use]
    pub fn raw(&self) -> &ID3D11Device {
        &self.shared.raw
    }

    /// The immediate context everything goes to. What the host does with
    /// it itself keeps to [`adopt`](Self::adopt)'s promise.
    #[must_use]
    pub fn context(&self) -> &ID3D11DeviceContext {
        &self.shared.context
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
                r.apis().contains(&Api::D3D11)
                    && r.interfaces()
                        .iter()
                        .any(|(on, _, id)| *on == "ID3D11Device" && answers(id))
            })
            .unwrap_or(Runtime::Microsoft)
    }

    /// What the device has, and why it lacks the rest.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.shared.plan
    }

    /// Whether uniforms bind as ranges of one buffer (Direct3D 11.1), else
    /// each is copied into a constant buffer.
    #[must_use]
    pub fn binds_ranges(&self) -> bool {
        self.shared.paths.constants
    }

    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.shared.lost.get()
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
        self.shared.epoch.get()
    }

    /// Whether everything recorded in `epoch` has finished.
    #[must_use]
    pub fn finished(&self, epoch: u64) -> bool {
        self.shared.finished(epoch)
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
        if self.lost.get() {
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
            self.lost.set(true);
        }
        e
    }

    /// A number of its own for a recording.
    pub fn next_serial(&self) -> u64 {
        self.serial.set(self.serial.get() + 1);
        self.serial.get()
    }

    /// The value reached once all commands so far have run.
    pub fn signal(&self) -> Result<u64> {
        self.alive()?;
        self.unsignalled.set(false);
        self.timeline.signal().map_err(|e| self.note(e))
    }

    /// The last value signalled.
    pub const fn signalled(&self) -> u64 {
        self.timeline.signalled()
    }

    /// Sends the driver all commands so far.
    pub fn flush(&self) {
        self.timeline.flush();
    }

    /// Presenting sent the driver all commands so far.
    pub fn presented(&self) {
        self.timeline.presented();
    }

    /// The last value the GPU reached.
    pub fn reached(&self) -> Result<u64> {
        self.alive()?;
        self.timeline.reached().map_err(|e| self.note(e))
    }

    /// Waits up to `timeout` for the GPU to reach `value`: whether it did.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<bool> {
        self.alive()?;
        self.timeline.wait(value, timeout).map_err(|e| self.note(e))
    }

    /// Waits for everything so far.
    pub fn wait_idle(&self) -> Result<()> {
        let value = self.signal()?;
        self.wait(value, Duration::MAX)?;
        self.poll();
        Ok(())
    }

    /// Something opens that may follow handles for as long as it is.
    pub fn enter(&self) {
        self.depth.set(self.depth.get() + 1);
    }

    /// It closed; the last one frees what was retired meanwhile. Direct3D
    /// itself keeps what the GPU still uses.
    pub fn leave(&self) {
        self.depth.set(self.depth.get() - 1);
        if self.depth.get() == 0 {
            let dead = self.dead.take();
            for d in dead {
                // SAFETY: retired, and nothing is open.
                unsafe { destroy(d) };
            }
        }
    }

    /// What is retired from now on goes under the next epoch; the one
    /// before is over once the GPU reaches what was signalled.
    pub fn next_epoch(&self) {
        let value = if self.unsignalled.get() {
            // On a lost device nothing is waited for.
            self.signal().unwrap_or(0)
        } else {
            self.timeline.signalled()
        };
        let epoch = self.epoch.get();
        self.ended.borrow_mut().push_back((epoch, value));
        self.epoch.set(epoch + 1);
    }

    /// Notes which epochs the GPU got done with.
    pub fn poll(&self) {
        let Ok(reached) = self.reached() else {
            return;
        };
        let mut ended = self.ended.borrow_mut();
        while let Some(&(epoch, value)) = ended.front() {
            if value > reached {
                break;
            }
            self.done.set(epoch);
            ended.pop_front();
        }
    }

    pub fn finished(&self, epoch: u64) -> bool {
        if epoch <= self.done.get() {
            return true;
        }
        self.poll();
        if epoch < self.epoch.get() {
            return epoch <= self.done.get();
        }
        // Without a ring no frame ends the epoch: idle, it is over.
        self.frames.get() == 0
            && self.depth.get() == 0
            && !self.unsignalled.get()
            && self
                .reached()
                .is_ok_and(|reached| reached >= self.timeline.signalled())
    }

    fn end(&self, id: Id, now: bool) -> bool {
        let Some(dead) = self.registry.remove(id) else {
            return false;
        };
        if now || self.depth.get() == 0 {
            // SAFETY: retired, and nothing is open.
            unsafe { destroy(dead) };
        } else {
            self.dead.borrow_mut().push(dead);
        }
        true
    }

    /// Ends `id` and everything that names it; `false` when it was ended
    /// before.
    pub fn retire(&self, id: Id) -> bool {
        self.retire_with(id, false)
    }

    /// The same for a window's image, freed at once: only recordings follow
    /// it, of which none may be open.
    pub fn release(&self, id: Id) -> Result<()> {
        // One is the frame it is asked in.
        if self.depth.get() > 1 {
            return Err(Error::Invalid(
                "a window's images change while a recording is open",
            ));
        }
        self.retire_with(id, true);
        Ok(())
    }

    fn retire_with(&self, id: Id, now: bool) -> bool {
        if !self.end(id, now) {
            return false;
        }
        let mut deps = self.deps.borrow_mut();
        deps.detach(id);
        let mut stack = deps.children.remove(&id).unwrap_or_default();
        while let Some(child) = stack.pop() {
            deps.detach(child);
            self.end(child, now);
            stack.extend(deps.children.remove(&child).unwrap_or_default());
        }
        true
    }

    /// Ends `child` with any of `parents`, all live.
    pub fn depend(&self, child: Id, parents: &[Id]) {
        let mut deps = self.deps.borrow_mut();
        for &p in parents {
            deps.children.entry(p).or_default().push(child);
        }
        deps.parents
            .entry(child)
            .or_default()
            .extend_from_slice(parents);
    }
}

/// Frees what `dead` holds.
///
/// # Safety
///
/// Given once, by the registry it was filed in; nothing follows its handle
/// any more.
unsafe fn destroy(dead: Dead<Kind>) {
    let raw = usize::try_from(dead.raw).expect("an address");
    macro_rules! boxed {
        ($t:ty) => {
            // SAFETY: boxed as this kind's data when it was filed.
            drop(unsafe { Box::from_raw(std::ptr::with_exposed_provenance_mut::<$t>(raw)) })
        };
    }
    match dead.kind {
        Kind::Buffer => boxed!(BufferData),
        Kind::Texture => boxed!(TextureData),
        Kind::TexelView => boxed!(TexelData),
        Kind::Sampler => boxed!(ID3D11SamplerState),
        Kind::Pipeline => boxed!(PipelineData),
        Kind::Set => boxed!(SetData),
        Kind::Target => boxed!(TargetData),
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let mut dead = self.dead.take();
        dead.extend(self.registry.drain());
        for d in dead {
            // SAFETY: the last owner: no frame or recording is left.
            unsafe { destroy(d) };
        }
        // SAFETY: a live context, which an adopted device keeps.
        unsafe { self.context.ClearState() };
    }
}
