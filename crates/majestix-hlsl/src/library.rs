//! With `spirv-cross-c-shared.dll` and `dxcompiler.dll`, for shaders that
//! only exist at run time; for shader model 5.0 the first and Windows'
//! `d3dcompiler_47.dll`. The host ships them; nothing is linked, so a
//! program without them only lacks this.

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::null_mut;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, DXC_CP_UTF8, DxcBuffer, IDxcBlob, IDxcCompiler3, IDxcOperationResult,
};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LoadLibraryExW,
};
use windows::core::{HSTRING, Interface, PCSTR, PCWSTR, s};

use crate::error::{Error, Result};
use crate::flat::{self, Flat, Numbered};
use crate::{BASES_REGISTER, Built, DXC_ARGS, Model, PUSH_SPACE, Stage, both, prepare};

type Handle = *mut c_void;

/// The functions of `spirv_cross_c.h` in use.
#[derive(Clone, Copy)]
struct Cross {
    context_create: unsafe extern "C" fn(*mut Handle) -> i32,
    context_destroy: unsafe extern "C" fn(Handle),
    last_error: unsafe extern "C" fn(Handle) -> *const c_char,
    parse: unsafe extern "C" fn(Handle, *const u32, usize, *mut Handle) -> i32,
    create_compiler: unsafe extern "C" fn(Handle, i32, Handle, i32, *mut Handle) -> i32,
    create_options: unsafe extern "C" fn(Handle, *mut Handle) -> i32,
    set_bool: unsafe extern "C" fn(Handle, u32, u8) -> i32,
    set_uint: unsafe extern "C" fn(Handle, u32, u32) -> i32,
    install_options: unsafe extern "C" fn(Handle, Handle) -> i32,
    compile: unsafe extern "C" fn(Handle, *mut *const c_char) -> i32,
}

/// `SPVC_BACKEND_HLSL`, `SPVC_CAPTURE_MODE_TAKE_OWNERSHIP`.
const HLSL: i32 = 2;
const TAKE: i32 = 1;
/// `SPVC_COMPILER_OPTION_*`.
mod option {
    pub const FLIP_VERTEX_Y: u32 = 0x100_0004;
    pub const SHADER_MODEL: u32 = 0x400_000D;
    pub const NONZERO_BASES: u32 = 0x400_0010;
}

/// Where SPIRV-Cross puts the bases below shader model 6.8. The C API can't
/// place it, as the command line can.
const BLOCK: &str = "cbuffer SPIRV_Cross_VertexInfo";

/// `DxcCreateInstance`.
type Create = unsafe extern "system" fn(
    *const windows::core::GUID,
    *const windows::core::GUID,
    *mut *mut c_void,
) -> windows::core::HRESULT;

const CROSS: &str = "spirv-cross-c-shared.dll";
const DXC: &str = "dxcompiler.dll";

/// The libraries, loaded for the rest of the process.
#[derive(Clone, Copy)]
pub struct Library {
    cross: Cross,
    /// None when only shader model 5.0 is wanted.
    dxc: Option<Create>,
}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Library").finish_non_exhaustive()
    }
}

/// `file` from `dir`, else from beside the program or the system's.
fn open(dir: Option<&Path>, file: &'static str) -> Result<HMODULE> {
    let there = dir.map(|d| d.join(file)).filter(|p| p.is_file());
    let (path, flags) = match there {
        Some(path) => (
            HSTRING::from(path.as_path()),
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        ),
        None => (HSTRING::from(file), LOAD_LIBRARY_SEARCH_DEFAULT_DIRS),
    };
    // SAFETY: runs the library's initialization; both are plain compilers.
    unsafe { LoadLibraryExW(&path, None, flags) }.map_err(|e| Error::Missing {
        what: file,
        why: e.message(),
    })
}

/// Function `name` of `module`.
///
/// # Safety
///
/// `F` is its type, a function pointer.
unsafe fn function<F: Copy>(module: HMODULE, name: PCSTR, file: &'static str) -> Result<F> {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: a live module and a C string.
    let found = unsafe { GetProcAddress(module, name) }.ok_or_else(|| Error::Missing {
        what: file,
        // SAFETY: the C string from above.
        why: format!("it has no {}", unsafe { name.display() }),
    })?;
    // SAFETY: a function pointer of type `F`, by the caller's promise.
    Ok(unsafe { std::mem::transmute_copy(&found) })
}

/// Ends a context, and with it everything made from it.
struct Context(Cross, Handle);

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: made by `context_create`, ended once.
        unsafe { (self.0.context_destroy)(self.1) };
    }
}

impl Library {
    /// Loads both from `dir`, else from beside the program.
    ///
    /// # Errors
    ///
    /// [`Error::Missing`] names the one that isn't there.
    pub fn load(dir: Option<&Path>) -> Result<Self> {
        let this = Self::load_flat(dir)?;
        let dxc = open(dir, DXC)?;
        // SAFETY: the signature of `dxcapi.h`.
        let dxc = unsafe { function(dxc, s!("DxcCreateInstance"), DXC) }?;
        Ok(Self {
            dxc: Some(dxc),
            ..this
        })
    }

    /// Loads what [`build_flat`](Self::build_flat) needs alone, SPIRV-Cross,
    /// likewise.
    ///
    /// # Errors
    ///
    /// As [`load`](Self::load).
    pub fn load_flat(dir: Option<&Path>) -> Result<Self> {
        let cross = open(dir, CROSS)?;
        // SAFETY: the signatures of `spirv_cross_c.h`.
        unsafe {
            Ok(Self {
                cross: Cross {
                    context_create: function(cross, s!("spvc_context_create"), CROSS)?,
                    context_destroy: function(cross, s!("spvc_context_destroy"), CROSS)?,
                    last_error: function(cross, s!("spvc_context_get_last_error_string"), CROSS)?,
                    parse: function(cross, s!("spvc_context_parse_spirv"), CROSS)?,
                    create_compiler: function(cross, s!("spvc_context_create_compiler"), CROSS)?,
                    create_options: function(
                        cross,
                        s!("spvc_compiler_create_compiler_options"),
                        CROSS,
                    )?,
                    set_bool: function(cross, s!("spvc_compiler_options_set_bool"), CROSS)?,
                    set_uint: function(cross, s!("spvc_compiler_options_set_uint"), CROSS)?,
                    install_options: function(
                        cross,
                        s!("spvc_compiler_install_compiler_options"),
                        CROSS,
                    )?,
                    compile: function(cross, s!("spvc_compiler_compile"), CROSS)?,
                },
                dxc: None,
            })
        }
    }

    /// `spirv` as DXIL.
    ///
    /// # Errors
    ///
    /// What a compiler said.
    pub fn build(&self, spirv: &[u32], stage: Stage) -> Result<Built> {
        let words = prepare(spirv);
        both(stage, |model| {
            let hlsl = self.hlsl(&words, stage, model)?;
            self.dxil(&hlsl, stage, model)
        })
    }

    /// `spirv` as DXIL for `model` alone, by a caller that knows its device.
    ///
    /// # Errors
    ///
    /// What a compiler said.
    pub fn build_for(&self, spirv: &[u32], stage: Stage, model: Model) -> Result<Vec<u8>> {
        let hlsl = self.hlsl(&prepare(spirv), stage, model)?;
        self.dxil(&hlsl, stage, model)
    }

    /// `spirv` for shader model 5.0.
    ///
    /// # Errors
    ///
    /// What a compiler said.
    pub fn build_flat(&self, spirv: &[u32], stage: Stage) -> Result<Flat> {
        let numbered = Numbered::new(spirv);
        let hlsl = self.cross(&numbered.words, stage, Model::FLAT)?;
        let placed = format!("{BLOCK} : register(b{})", numbered.bases());
        flat::build(&hlsl.replacen(BLOCK, &placed, 1), stage, &numbered)
    }

    fn hlsl(&self, words: &[u32], stage: Stage, model: Model) -> Result<String> {
        let hlsl = self.cross(words, stage, model)?;
        let placed = format!("{BLOCK} : register(b{BASES_REGISTER}, space{PUSH_SPACE})");
        Ok(crate::finish(&hlsl.replacen(BLOCK, &placed, 1), stage))
    }

    fn cross(&self, words: &[u32], stage: Stage, model: Model) -> Result<String> {
        let c = self.cross;
        let mut raw = null_mut();
        // SAFETY: an out pointer.
        if unsafe { (c.context_create)(&raw mut raw) } != 0 {
            return Err(Error::Cross("no context".to_owned()));
        }
        let context = Context(c, raw);
        let check = |result: i32| {
            if result == 0 {
                return Ok(());
            }
            // SAFETY: the live context's string, copied at once.
            let said = unsafe { CStr::from_ptr((c.last_error)(context.1)) };
            Err(Error::Cross(said.to_string_lossy().into_owned()))
        };
        let (mut ir, mut compiler, mut options) = (null_mut(), null_mut(), null_mut());
        let mut source = std::ptr::null();
        // SAFETY: handles of the live context, each made before it is
        // used; the words are read during the call.
        unsafe {
            check((c.parse)(raw, words.as_ptr(), words.len(), &raw mut ir))?;
            check((c.create_compiler)(raw, HLSL, ir, TAKE, &raw mut compiler))?;
            check((c.create_options)(compiler, &raw mut options))?;
            check((c.set_uint)(options, option::SHADER_MODEL, model.number()))?;
            if stage == Stage::Vertex {
                check((c.set_bool)(options, option::FLIP_VERTEX_Y, 1))?;
                check((c.set_bool)(options, option::NONZERO_BASES, 1))?;
            }
            check((c.install_options)(compiler, options))?;
            check((c.compile)(compiler, &raw mut source))?;
        }
        // SAFETY: the context's string, copied before it goes.
        let hlsl = unsafe { CStr::from_ptr(source) }.to_string_lossy();
        Ok(hlsl.into_owned())
    }

    fn dxil(&self, hlsl: &str, stage: Stage, model: Model) -> Result<Vec<u8>> {
        let failed = |e: windows::core::Error| Error::Compile(e.message());
        let create = self.dxc.ok_or_else(|| Error::Missing {
            what: DXC,
            why: "it wasn't loaded".to_owned(),
        })?;
        let mut raw = null_mut();
        // SAFETY: the class and an interface it has; the reference is ours.
        let compiler = unsafe {
            create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &raw mut raw)
                .ok()
                .map_err(failed)?;
            IDxcCompiler3::from_raw(raw)
        };
        let profile = model.profile(stage);
        let args: Vec<HSTRING> = ["-T", &profile, "-E", "main"]
            .into_iter()
            .chain(DXC_ARGS)
            .map(HSTRING::from)
            .collect();
        let args: Vec<PCWSTR> = args.iter().map(|a| PCWSTR(a.as_ptr())).collect();
        let source = DxcBuffer {
            Ptr: hlsl.as_ptr().cast(),
            Size: hlsl.len(),
            Encoding: DXC_CP_UTF8.0,
        };
        // SAFETY: the source and arguments live across the call; no
        // includes.
        unsafe {
            let result: IDxcOperationResult = compiler
                .Compile(&raw const source, Some(&args), None)
                .map_err(failed)?;
            if result.GetStatus().map_err(failed)?.is_err() {
                let said = result.GetErrorBuffer().map_err(failed)?;
                return Err(Error::Compile(
                    String::from_utf8_lossy(bytes(&said.into()))
                        .trim()
                        .to_owned(),
                ));
            }
            Ok(bytes(&result.GetResult().map_err(failed)?).to_vec())
        }
    }
}

fn bytes(blob: &IDxcBlob) -> &[u8] {
    // SAFETY: the blob's own bytes, which live as long as it.
    unsafe {
        let len = blob.GetBufferSize();
        if len == 0 {
            return &[];
        }
        std::slice::from_raw_parts(blob.GetBufferPointer().cast(), len)
    }
}
