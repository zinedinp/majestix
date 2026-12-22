//! The device: one GL context, what it offers (a numerobis
//! [`Plan`] with this layer's quirks), the handles it
//! made, and the frame epochs.
//!
//! - [`policy`]: the quirk table and the architecture from the PCI scan.
//! - `extra`: the entry points glow doesn't wrap.

mod extra;
pub mod policy;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, Ordering};

use glow::HasContext;
use majestix_core::desc::{BlockFormat, Family};
use majestix_core::{Id, Registry};
use numerobis::gl::{Api, Capability, GlVersion, Identity, Limits, Offer, Plan, VersionInfo};

use crate::handle::{Buffer, Kind, Pipeline, Query, Sampler, TexelView, Texture};
use crate::render::cache::{CacheStats, ProgramCache};
use crate::render::pipeline::PipelineData;
use crate::render::target::Target;
use crate::{Error, Result};
pub(crate) use extra::Extra;

/// How bad a debug message is, as `KHR_debug` grades it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Severity {
    High,
    Medium,
    Low,
    Notification,
}

/// A handle the device can retire.
pub trait Handle: sealed::Sealed + Copy {
    fn id(&self) -> Id;
}

mod sealed {
    pub trait Sealed {}
}

macro_rules! handle {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Handle for $t {
            fn id(&self) -> Id {
                self.id
            }
        }
    )*};
}
handle!(Buffer, Texture, TexelView, Sampler, Pipeline, Target, Query);

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// What the clones of a device share.
struct Shared {
    gl: glow::Context,
    plan: Plan,
    extra: Extra,
    registry: Registry<Kind>,
    /// The frame being recorded.
    epoch: Cell<u64>,
    /// The newest frame the GPU has finished.
    completed: Cell<u64>,
    pipelines: RefCell<HashMap<u32, Rc<PipelineData>>>,
    zero_to_one: bool,
    strings: Strings,
    /// The read and draw framebuffers of copies, clears and reads: made
    /// at the first, kept (a name and a driver object per use otherwise).
    scratch: Cell<Option<[glow::NativeFramebuffer; 2]>>,
    compression: Compression,
    /// Program binaries, once the host turns the cache on.
    programs: RefCell<ProgramCache>,
    /// `KHR_parallel_shader_compile`: links don't block until asked.
    parallel: bool,
}

/// Which block-compressed formats the context samples, from its version
/// and extensions (not capabilities of numerobis's: its list is closed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "one flag per family")]
pub(crate) struct Compression {
    /// BC1 to BC3 (S3TC), and their sRGB forms.
    pub s3tc: bool,
    pub s3tc_srgb: bool,
    /// BC4, BC5.
    pub rgtc: bool,
    /// BC6H, BC7.
    pub bptc: bool,
    /// ETC2 and EAC: ES 3.0 and GL 4.3 have them (desktop drivers often
    /// decode them on the CPU).
    pub etc2: bool,
    /// ASTC LDR.
    pub astc: bool,
}

impl Compression {
    fn of(version: GlVersion, extensions: &[String]) -> Self {
        let has = |ext: &str| extensions.iter().any(|e| e == ext);
        let gl =
            |major, minor| version.api == Api::Gl && version.at_least(GlVersion::gl(major, minor));
        let es =
            |major, minor| version.api == Api::Es && version.at_least(GlVersion::es(major, minor));
        let s3tc = has("GL_EXT_texture_compression_s3tc");
        Self {
            s3tc,
            s3tc_srgb: s3tc
                && (version.api == Api::Gl && has("GL_EXT_texture_sRGB")
                    || has("GL_EXT_texture_compression_s3tc_srgb")),
            rgtc: gl(3, 0)
                || has("GL_ARB_texture_compression_rgtc")
                || has("GL_EXT_texture_compression_rgtc"),
            bptc: gl(4, 2)
                || has("GL_ARB_texture_compression_bptc")
                || has("GL_EXT_texture_compression_bptc"),
            etc2: es(3, 0) || gl(4, 3) || has("GL_ARB_ES3_compatibility"),
            astc: es(3, 2) || has("GL_KHR_texture_compression_astc_ldr"),
        }
    }

    /// Whether it samples `format`.
    pub fn takes(self, format: BlockFormat) -> bool {
        let code = format.vk_code();
        match format.family() {
            Family::Bc if code <= BlockFormat::Bc3Srgb.vk_code() => {
                self.s3tc && (!format.is_srgb() || self.s3tc_srgb)
            }
            Family::Bc if code <= BlockFormat::Bc5Snorm.vk_code() => self.rgtc,
            Family::Bc => self.bptc,
            Family::Etc2 => self.etc2,
            Family::AstcLdr => self.astc,
            _ => false,
        }
    }
}

/// What the driver calls itself: `GL_VENDOR`, `GL_RENDERER`, `GL_VERSION`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Strings {
    pub vendor: String,
    pub renderer: String,
    pub version: String,
}

/// One GL context and everything made in it; clones share it.
///
/// The context must stay current on the thread that made the device for
/// as long as a clone lives; the device is neither `Send` nor `Sync`.
#[derive(Clone)]
pub struct Device {
    shared: Rc<Shared>,
}

impl Device {
    /// The device of the context current on this thread, its functions
    /// found through `loader` (glutin's `get_proc_address`, SDL's,
    /// `eglGetProcAddress`).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] below GL 3.3 or GLES 3.0, or when the
    /// version string can't be read.
    ///
    /// # Safety
    ///
    /// A GL context is current on this thread, `loader` returns its
    /// functions, and it stays current here until the device is dropped.
    pub unsafe fn new(loader: impl FnMut(&CStr) -> *const c_void) -> Result<Self> {
        // SAFETY: as the caller vouches.
        unsafe { Self::with_capabilities(loader, Capability::ALL) }
    }

    /// As [`new`](Self::new), using no capability beyond `only` even where
    /// the context offers it: to run the floor's paths on a driver that
    /// has more (`&[]` leaves only the GL 3.3 / GLES 3.0 floor).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Safety
    ///
    /// As [`new`](Self::new).
    pub unsafe fn with_capabilities(
        mut loader: impl FnMut(&CStr) -> *const c_void,
        only: &[Capability],
    ) -> Result<Self> {
        // SAFETY: the caller made the context current and vouches for the loader.
        let gl = unsafe { glow::Context::from_loader_function_cstr(&mut loader) };
        // SAFETY: plain queries on the current context.
        let (version, vendor, renderer) = unsafe {
            (
                gl.get_parameter_string(glow::VERSION),
                gl.get_parameter_string(glow::VENDOR),
                gl.get_parameter_string(glow::RENDERER),
            )
        };
        let info = VersionInfo::parse(&version)
            .ok_or_else(|| Error::Unsupported(format!("version string {version:?}")))?;
        let floor = match info.version.api {
            Api::Gl => GlVersion::gl(3, 3),
            Api::Es => GlVersion::es(3, 0),
        };
        if !info.version.at_least(floor) {
            return Err(Error::Unsupported(format!(
                "{} is below {floor} ({renderer})",
                info.version
            )));
        }
        let mut identity = Identity::new(&vendor, &renderer);
        policy::fill_architecture(&mut identity);
        let extensions: Vec<String> = gl.supported_extensions().iter().cloned().collect();
        let limits = limits(&gl, info.version, &extensions);
        let [vertex_images, fragment_images] = image_uniforms(&gl, info.version, &extensions);
        let compression = Compression::of(info.version, &extensions);
        let offer = Offer::new(info, identity, extensions.iter().map(String::as_str))
            .with_limits(limits)
            .with_image_uniforms(vertex_images, fragment_images);
        // Sync is the floor's own (GL 3.2, GLES 3.0); an empty list would
        // mean every capability to the plan.
        let wanted: Vec<Capability> = std::iter::once(Capability::Sync)
            .chain(only.iter().copied().filter(|&c| c != Capability::Sync))
            .collect();
        let plan = Plan::new(offer, &wanted, &policy::quirks());
        let extra = Extra::load(&plan, &mut loader);
        let zero_to_one = if let Some(clip_control) = extra.clip_control {
            // SAFETY: loaded for this context; valid enums.
            unsafe { clip_control(glow::LOWER_LEFT, glow::ZERO_TO_ONE) };
            true
        } else {
            false
        };
        let has = |ext: &str| extensions.iter().any(|e| e == ext);
        let parallel =
            has("GL_KHR_parallel_shader_compile") || has("GL_ARB_parallel_shader_compile");
        if parallel {
            // SAFETY: the extension's entry point; all the driver's threads.
            unsafe { gl.max_shader_compiler_threads(u32::MAX) };
        }
        let binaries = info.version.api == Api::Es
            || info.version.at_least(GlVersion::gl(4, 1))
            || has("GL_ARB_get_program_binary");
        // SAFETY: queries on the current context, where it keeps binaries.
        let formats = if binaries {
            unsafe { binary_formats(&gl) }
        } else {
            Vec::new()
        };
        let strings = Strings {
            vendor,
            renderer,
            version,
        };
        // SAFETY: state changes on the current context.
        unsafe {
            if info.version.api == Api::Gl {
                gl.enable(glow::TEXTURE_CUBE_MAP_SEAMLESS);
                gl.enable(glow::FRAMEBUFFER_SRGB);
            }
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        }
        Ok(Self {
            shared: Rc::new(Shared {
                gl,
                plan,
                extra,
                registry: Registry::new(NEXT_DEVICE.fetch_add(1, Ordering::Relaxed)),
                epoch: Cell::new(1),
                completed: Cell::new(0),
                pipelines: RefCell::new(HashMap::new()),
                zero_to_one,
                programs: RefCell::new(ProgramCache::new(formats, &strings)),
                strings,
                scratch: Cell::new(None),
                compression,
                parallel,
            }),
        })
    }

    pub(crate) fn gl(&self) -> &glow::Context {
        &self.shared.gl
    }

    pub(crate) fn compression(&self) -> Compression {
        self.shared.compression
    }

    pub(crate) fn program_cache(&self) -> &RefCell<ProgramCache> {
        &self.shared.programs
    }

    /// Whether the driver compiles and links on its own threads
    /// (`KHR_parallel_shader_compile`): what makes a
    /// [`PipelineBatch`](crate::render::PipelineBatch) worth it.
    #[must_use]
    pub fn compiles_in_parallel(&self) -> bool {
        self.shared.parallel
    }

    /// Turns on the program cache with `data`, what
    /// [`program_cache_bytes`](Self::program_cache_bytes) gave in an earlier
    /// run (empty the first time): programs it holds are loaded instead of
    /// compiled, new ones are added. Data of another driver, GPU or GL
    /// version is dropped. Again later, it starts over from `data`.
    ///
    /// Returns whether the cache is on: `false` where the driver keeps no
    /// binaries (no format, as some GLES drivers).
    #[allow(
        clippy::must_use_candidate,
        reason = "turning the cache on is the call; the answer is a hint"
    )]
    pub fn load_program_cache(&self, data: &[u8]) -> bool {
        let mut cache = self.shared.programs.borrow_mut();
        cache.load(data);
        cache.on()
    }

    /// What the program cache holds, for the host to save; empty while off.
    #[must_use]
    pub fn program_cache_bytes(&self) -> Vec<u8> {
        self.shared.programs.borrow().bytes()
    }

    /// How the program cache did since it was turned on.
    #[must_use]
    pub fn program_cache_stats(&self) -> CacheStats {
        self.shared.programs.borrow().stats
    }

    /// The video memory left, where the driver tells: through
    /// `GL_NVX_gpu_memory_info` (NVIDIA, Mesa), with what the whole GPU
    /// uses, else `GL_ATI_meminfo` (AMD), what is free alone. Queries
    /// only; `None` with neither.
    #[must_use]
    pub fn memory_budget(&self) -> Option<majestix_core::backend::Budget> {
        // The extensions' enums.
        const TOTAL_AVAILABLE_MEMORY_NVX: u32 = 0x9048;
        const CURRENT_AVAILABLE_VIDMEM_NVX: u32 = 0x9049;
        const TEXTURE_FREE_MEMORY_ATI: u32 = 0x87FC;
        let gl = self.gl();
        let offer = &self.plan().offer;
        let bytes = |kib: i32| u64::try_from(kib).ok().map(|k| k * 1024);
        if offer.has_extension("GL_NVX_gpu_memory_info") {
            // SAFETY: queries the extension defines, of one integer each.
            let (total, free) = unsafe {
                (
                    gl.get_parameter_i32(TOTAL_AVAILABLE_MEMORY_NVX),
                    gl.get_parameter_i32(CURRENT_AVAILABLE_VIDMEM_NVX),
                )
            };
            let (total, available) = (bytes(total)?, bytes(free)?);
            return Some(majestix_core::backend::Budget {
                available,
                used: Some(total.saturating_sub(available)),
            });
        }
        if offer.has_extension("GL_ATI_meminfo") {
            // The free pool, its largest block, and the same of the
            // auxiliary (host) pool, in KiB.
            let mut free = [0; 4];
            // SAFETY: a query the extension defines, of four integers.
            unsafe { gl.get_parameter_i32_slice(TEXTURE_FREE_MEMORY_ATI, &mut free) };
            return Some(majestix_core::backend::Budget {
                available: bytes(free[0])?,
                used: None,
            });
        }
        None
    }

    /// The device's read and draw framebuffers for one copy, clear or
    /// read: whoever binds one attaches what it needs and
    /// [`detach`](crate::device::detach)es it after, so no deleted texture is
    /// held by a framebuffer that isn't bound.
    pub(crate) fn scratch_framebuffers(&self) -> [glow::NativeFramebuffer; 2] {
        if let Some(both) = self.shared.scratch.get() {
            return both;
        }
        let gl = self.gl();
        // SAFETY: names of the current context, deleted with the device.
        let both = unsafe {
            [
                gl.create_framebuffer().expect("a framebuffer name"),
                gl.create_framebuffer().expect("a framebuffer name"),
            ]
        };
        self.shared.scratch.set(Some(both));
        both
    }

    pub(crate) fn extra(&self) -> &Extra {
        &self.shared.extra
    }

    pub(crate) fn pipelines(&self) -> &RefCell<HashMap<u32, Rc<PipelineData>>> {
        &self.shared.pipelines
    }

    /// What the driver calls itself.
    #[must_use]
    pub fn strings(&self) -> &Strings {
        &self.shared.strings
    }

    /// Whether `other` is a clone of this device.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.shared, &other.shared)
    }

    /// What the context offers and what this layer uses of it.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.shared.plan
    }

    /// Whether `cap` is granted (offered, and no quirk rules it out).
    #[must_use]
    pub fn has(&self, cap: Capability) -> bool {
        self.shared.plan.has(cap)
    }

    /// Clip-space depth runs 0 to 1 as in Vulkan (`glClipControl`). When
    /// not, shaders map it to GL's -1 to 1 themselves (SPIRV-Cross's
    /// `fixup_clipspace`), at the cost of depth precision.
    #[must_use]
    pub fn depth_zero_to_one(&self) -> bool {
        self.shared.zero_to_one
    }

    /// The limits read from the context.
    #[must_use]
    pub fn limits(&self) -> &Limits {
        &self.shared.plan.offer.limits
    }

    /// The glow context, for calls this layer doesn't wrap.
    ///
    /// # Safety
    ///
    /// Nothing the layer tracks (its objects, bindings it relies on between
    /// calls) may be deleted or left changed.
    #[must_use]
    pub unsafe fn raw(&self) -> &glow::Context {
        self.gl()
    }

    /// Routes `KHR_debug` messages to `callback`; nothing without the
    /// [`Capability::Debug`].
    ///
    /// # Panics
    ///
    /// Once the device has clones: set it right after [`new`](Self::new).
    pub fn set_debug_callback(
        &mut self,
        callback: impl Fn(Severity, &str) + Send + Sync + 'static,
    ) {
        if !self.has(Capability::Debug) {
            return;
        }
        let shared = Rc::get_mut(&mut self.shared).expect("debug callback set before cloning");
        // SAFETY: the context is current; the callback is 'static.
        unsafe {
            shared.gl.enable(glow::DEBUG_OUTPUT);
            shared.gl.enable(glow::DEBUG_OUTPUT_SYNCHRONOUS);
            shared
                .gl
                .debug_message_callback(move |_source, _ty, _id, severity, text| {
                    let severity = match severity {
                        glow::DEBUG_SEVERITY_HIGH => Severity::High,
                        glow::DEBUG_SEVERITY_MEDIUM => Severity::Medium,
                        glow::DEBUG_SEVERITY_LOW => Severity::Low,
                        _ => Severity::Notification,
                    };
                    callback(severity, text);
                });
        }
    }

    /// Names a handle in debuggers and debug messages.
    pub fn name(&self, handle: impl Into<Named>, name: &str) {
        if !self.has(Capability::Debug) {
            return;
        }
        let (identifier, raw) = match handle.into() {
            Named::Buffer(b) => (glow::BUFFER, b.raw.0),
            Named::Texture(t) => (glow::TEXTURE, t.raw.0),
            Named::Sampler(s) => (glow::SAMPLER, s.raw.0),
            Named::Pipeline(p) => (glow::PROGRAM, p.program.0),
            Named::Target(t) => (glow::FRAMEBUFFER, t.fbo.0),
        };
        // SAFETY: `raw` names a live object of that kind.
        unsafe { self.gl().object_label(identifier, raw.get(), Some(name)) };
    }

    /// Files a new object and returns its id.
    pub(crate) fn insert(&self, kind: Kind, raw: NonZeroU32) -> Id {
        self.shared
            .registry
            .insert(kind, u64::from(raw.get()), 0, 0)
    }

    /// Panics unless `id` is a live handle of this device: retired, or
    /// from another device, it may name a deleted or reused GL object.
    /// Whether `handle` is live: made by this device and not retired.
    #[must_use]
    pub fn is_live(&self, handle: impl Handle) -> bool {
        self.shared.registry.is_live(handle.id())
    }

    pub(crate) fn check(&self, id: Id, what: &str) {
        assert!(
            self.shared.registry.is_live(id),
            "stale or foreign {what} handle"
        );
    }

    /// Deletes `handle`'s object. GL keeps an object a command in flight
    /// uses alive by itself, so this happens now; the handle and its copies
    /// fail every check from here on.
    ///
    /// # Panics
    ///
    /// When the handle was already retired or is another device's.
    pub fn retire(&self, handle: impl Handle) {
        let id = handle.id();
        let dead = self
            .shared
            .registry
            .remove(id)
            .expect("retired twice or foreign");
        let name = u32::try_from(dead.raw)
            .ok()
            .and_then(NonZeroU32::new)
            .expect("registry holds GL names");
        // SAFETY: the registry held this live name of this kind; nothing
        // else deletes it.
        unsafe {
            match dead.kind {
                Kind::Buffer => self.gl().delete_buffer(glow::NativeBuffer(name)),
                Kind::Texture => self.gl().delete_texture(glow::NativeTexture(name)),
                Kind::Sampler => self.gl().delete_sampler(glow::NativeSampler(name)),
                Kind::Framebuffer => self.gl().delete_framebuffer(glow::NativeFramebuffer(name)),
                Kind::VertexArray => self.gl().delete_vertex_array(glow::NativeVertexArray(name)),
                Kind::Query => self.gl().delete_query(glow::NativeQuery(name)),
                Kind::Program => {
                    if let Some(data) = self.shared.pipelines.borrow_mut().remove(&id.slot())
                        && let Some(vao) = data.vao
                    {
                        self.gl().delete_vertex_array(vao);
                    }
                    self.gl().delete_program(glow::NativeProgram(name));
                }
            }
        }
    }

    /// The frame being recorded.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.shared.epoch.get()
    }

    /// Whether the GPU has finished every command of frame `epoch`.
    #[must_use]
    pub fn finished(&self, epoch: u64) -> bool {
        epoch <= self.shared.completed.get()
    }

    pub(crate) fn set_epoch(&self, epoch: u64) {
        self.shared.epoch.set(epoch);
    }

    pub(crate) fn complete(&self, epoch: u64) {
        if epoch > self.shared.completed.get() {
            self.shared.completed.set(epoch);
        }
    }

    /// The data of a live graphics or compute pipeline.
    pub(crate) fn pipeline(&self, pipeline: Pipeline) -> Rc<PipelineData> {
        self.check(pipeline.id, "pipeline");
        Rc::clone(
            self.shared
                .pipelines
                .borrow()
                .get(&pipeline.id.slot())
                .expect("live pipelines have data"),
        )
    }
}

/// Takes the texture at `point` off the framebuffer bound to `target`.
///
/// # Safety
///
/// A framebuffer of the current context is bound to `target`.
pub(crate) unsafe fn detach(gl: &glow::Context, target: u32, point: u32) {
    // SAFETY: the caller's promise; texture 0 detaches whatever is there.
    unsafe { gl.framebuffer_texture_2d(target, point, glow::TEXTURE_2D, None, 0) };
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(both) = self.scratch.take() {
            for fbo in both {
                // SAFETY: the device's own framebuffers, deleted once.
                unsafe { self.gl.delete_framebuffer(fbo) };
            }
        }
        let pipelines = std::mem::take(&mut *self.pipelines.borrow_mut());
        for data in pipelines.into_values() {
            if let Some(vao) = data.vao {
                // SAFETY: the device's own VAO, deleted once.
                unsafe { self.gl.delete_vertex_array(vao) };
            }
        }
        for dead in self.registry.drain() {
            let Some(name) = u32::try_from(dead.raw).ok().and_then(NonZeroU32::new) else {
                continue;
            };
            // SAFETY: live names of this device, deleted once each.
            unsafe {
                match dead.kind {
                    Kind::Buffer => self.gl.delete_buffer(glow::NativeBuffer(name)),
                    Kind::Texture => self.gl.delete_texture(glow::NativeTexture(name)),
                    Kind::Sampler => self.gl.delete_sampler(glow::NativeSampler(name)),
                    Kind::Framebuffer => {
                        self.gl.delete_framebuffer(glow::NativeFramebuffer(name));
                    }
                    Kind::VertexArray => {
                        self.gl.delete_vertex_array(glow::NativeVertexArray(name));
                    }
                    Kind::Query => self.gl.delete_query(glow::NativeQuery(name)),
                    Kind::Program => self.gl.delete_program(glow::NativeProgram(name)),
                }
            }
        }
    }
}

/// A handle [`Device::name`] can label.
#[derive(Debug, Clone, Copy)]
pub enum Named {
    Buffer(Buffer),
    Texture(Texture),
    Sampler(Sampler),
    Pipeline(Pipeline),
    Target(Target),
}

impl From<Buffer> for Named {
    fn from(h: Buffer) -> Self {
        Self::Buffer(h)
    }
}

impl From<Texture> for Named {
    fn from(h: Texture) -> Self {
        Self::Texture(h)
    }
}

impl From<Sampler> for Named {
    fn from(h: Sampler) -> Self {
        Self::Sampler(h)
    }
}

impl From<Pipeline> for Named {
    fn from(h: Pipeline) -> Self {
        Self::Pipeline(h)
    }
}

impl From<Target> for Named {
    fn from(h: Target) -> Self {
        Self::Target(h)
    }
}

/// The limits the plan reads, queried only where the context has them.
/// The program binary formats the driver loads; none where it keeps none.
unsafe fn binary_formats(gl: &glow::Context) -> Vec<u32> {
    // SAFETY: queries of the current context, the list as long as it says.
    unsafe {
        let count = gl.get_parameter_i32(glow::NUM_PROGRAM_BINARY_FORMATS);
        let Ok(len) = usize::try_from(count) else {
            return Vec::new();
        };
        if len == 0 {
            return Vec::new();
        }
        let mut formats = vec![0; len];
        gl.get_parameter_i32_slice(glow::PROGRAM_BINARY_FORMATS, &mut formats);
        formats.into_iter().map(i32::cast_unsigned).collect()
    }
}

/// `GL_MAX_VERTEX_IMAGE_UNIFORMS` and `GL_MAX_FRAGMENT_IMAGE_UNIFORMS`;
/// zero without image load and store.
fn image_uniforms(gl: &glow::Context, version: GlVersion, extensions: &[String]) -> [u32; 2] {
    let images = match version.api {
        Api::Gl => version.at_least(GlVersion::gl(4, 2)),
        Api::Es => version.at_least(GlVersion::es(3, 1)),
    } || extensions
        .iter()
        .any(|e| e == "GL_ARB_shader_image_load_store");
    if !images {
        return [0; 2];
    }
    [
        glow::MAX_VERTEX_IMAGE_UNIFORMS,
        glow::MAX_FRAGMENT_IMAGE_UNIFORMS,
    ]
    .map(|pname| {
        // SAFETY: valid with image load and store.
        let v = unsafe { gl.get_parameter_i32(pname) };
        u32::try_from(v).unwrap_or(0)
    })
}

fn limits(gl: &glow::Context, version: GlVersion, extensions: &[String]) -> Limits {
    let has = |ext: &str| extensions.iter().any(|e| e == ext);
    let at_least = |gl_v: (u8, u8), es_v: (u8, u8)| match version.api {
        Api::Gl => version.at_least(GlVersion::gl(gl_v.0, gl_v.1)),
        Api::Es => version.at_least(GlVersion::es(es_v.0, es_v.1)),
    };
    let storage = at_least((4, 3), (3, 1)) || has("GL_ARB_shader_storage_buffer_object");
    let texel_buffers =
        at_least((3, 1), (3, 2)) || has("GL_EXT_texture_buffer") || has("GL_OES_texture_buffer");
    // SAFETY: each query is valid where its condition holds.
    let get = |pname: u32| -> u32 {
        let v = unsafe { gl.get_parameter_i32(pname) };
        u32::try_from(v).unwrap_or(0)
    };
    Limits {
        vertex_storage_blocks: if storage {
            get(glow::MAX_VERTEX_SHADER_STORAGE_BLOCKS)
        } else {
            0
        },
        texture_buffer_texels: if texel_buffers {
            get(glow::MAX_TEXTURE_BUFFER_SIZE)
        } else {
            0
        },
        texture_size: get(glow::MAX_TEXTURE_SIZE),
        uniform_offset_alignment: get(glow::UNIFORM_BUFFER_OFFSET_ALIGNMENT),
        storage_offset_alignment: if storage {
            get(glow::SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT)
        } else {
            0
        },
    }
}
