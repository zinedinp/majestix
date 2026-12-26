//! `d3dcompiler_47.dll`, which Windows has: HLSL to shader model 5.0.

use crate::Stage;
use crate::error::{Error, Result};

const FILE: &str = "d3dcompiler_47.dll";

/// A register a shader uses: its letter and number.
type Used = (char, u32);

#[cfg(not(windows))]
pub fn compile(_: &str, _: Stage) -> Result<(Vec<u8>, Vec<Used>)> {
    Err(Error::Missing {
        what: FILE,
        why: "it is a part of Windows".to_owned(),
    })
}

/// `hlsl` as DXBC without its names, and the registers it uses.
#[cfg(windows)]
pub fn compile(hlsl: &str, stage: Stage) -> Result<(Vec<u8>, Vec<Used>)> {
    let compiler = system::Compiler::get()?;
    // Without strictness it takes `isnan` for false.
    let flags = system::OPTIMIZE | system::IEEE_STRICT;
    let made = compiler.compile(hlsl, stage, flags).or_else(|first| {
        // Flattening branches makes it fail on some that write.
        let kept = compiler.compile(hlsl, stage, flags | system::KEEP_BRANCHES);
        let looped = |_| {
            let hlsl = crate::loops::first_mips(hlsl).ok_or(first)?;
            compiler.compile(&hlsl, stage, flags)
        };
        kept.or_else(looped)
    })?;
    let used = registers(&made)?;
    Ok((compiler.strip(&made)?, used))
}

/// What `RDEF`, the names a compiler leaves, says is bound.
#[cfg(any(windows, test))]
fn registers(dxbc: &[u8]) -> Result<Vec<Used>> {
    const CUT: Error = Error::Container("cut short");
    let word = |bytes: &[u8], at: usize| {
        let four = bytes.get(at..).and_then(|b| b.first_chunk());
        four.map(|b| u32::from_le_bytes(*b)).ok_or(CUT)
    };
    let index = |w: u32| usize::try_from(w).map_err(|_| CUT);
    if !dxbc.starts_with(b"DXBC") {
        return Err(Error::Container("no DXBC"));
    }
    for i in 0..index(word(dxbc, 28)?)? {
        let part = index(word(dxbc, 32 + 4 * i)?)?;
        if dxbc.get(part..part + 4) != Some(b"RDEF") {
            continue;
        }
        let data = dxbc.get(part + 8..).ok_or(CUT)?;
        let (count, first) = (index(word(data, 8)?)?, index(word(data, 12)?)?);
        return (0..count)
            .map(|i| {
                // `D3D11_SHADER_INPUT_BIND_DESC`: the name first, the kind
                // second, the register sixth of eight words.
                let at = first + 32 * i;
                let class = match word(data, at + 4)? {
                    0 => 'b',
                    3 => 's',
                    4 | 6 | 8.. => 'u',
                    _ => 't',
                };
                Ok((class, word(data, at + 20)?))
            })
            .collect();
    }
    Err(Error::Container("no RDEF"))
}

#[cfg(windows)]
mod system {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;

    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LoadLibraryExW,
    };
    use windows::core::{HRESULT, HSTRING, Interface as _, PCSTR, s};

    use super::FILE;
    use crate::error::{Error, Result};
    use crate::{Model, Stage};

    /// `D3DCOMPILE_*`.
    pub const OPTIMIZE: u32 = 1 << 15;
    pub const IEEE_STRICT: u32 = 1 << 13;
    pub const KEEP_BRANCHES: u32 = 1 << 10;
    /// `D3DCOMPILER_STRIP_REFLECTION_DATA`, `_DEBUG_INFO`, `_TEST_BLOBS`.
    const STRIP: u32 = 1 | 2 | 4;

    type Compile = unsafe extern "system" fn(
        *const c_void,
        usize,
        PCSTR,
        *const c_void,
        *mut c_void,
        PCSTR,
        PCSTR,
        u32,
        u32,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HRESULT;
    type Strip = unsafe extern "system" fn(*const c_void, usize, u32, *mut *mut c_void) -> HRESULT;

    /// Its functions, loaded for the rest of the process.
    #[derive(Clone, Copy)]
    pub struct Compiler {
        compile: Compile,
        strip: Strip,
    }

    /// Takes what a call handed out.
    ///
    /// # Safety
    ///
    /// Null or an `ID3DBlob` whose reference is the caller's.
    unsafe fn blob(raw: *mut c_void) -> Option<ID3DBlob> {
        // SAFETY: as the caller promises.
        (!raw.is_null()).then(|| unsafe { ID3DBlob::from_raw(raw) })
    }

    fn bytes(blob: Option<ID3DBlob>) -> Vec<u8> {
        blob.map_or(Vec::new(), |b| {
            // SAFETY: the blob's own bytes, copied while it lives.
            unsafe {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            }
            .to_vec()
        })
    }

    impl Compiler {
        pub fn get() -> Result<Self> {
            static LOADED: OnceLock<Result<Compiler>> = OnceLock::new();
            LOADED.get_or_init(Self::load).clone()
        }

        fn load() -> Result<Self> {
            let missing = |why: String| Error::Missing { what: FILE, why };
            // SAFETY: a part of Windows, found where it is kept; its
            // initialization has no needs.
            let module = unsafe {
                LoadLibraryExW(&HSTRING::from(FILE), None, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
            }
            .map_err(|e| missing(e.message()))?;
            // SAFETY: a live module and C strings.
            let found = unsafe {
                (
                    GetProcAddress(module, s!("D3DCompile")),
                    GetProcAddress(module, s!("D3DStripShader")),
                )
            };
            let (Some(compile), Some(strip)) = found else {
                return Err(missing("it lacks its functions".to_owned()));
            };
            // SAFETY: the signatures of `d3dcompiler.h`.
            Ok(unsafe {
                Self {
                    compile: std::mem::transmute::<unsafe extern "system" fn() -> isize, Compile>(
                        compile,
                    ),
                    strip: std::mem::transmute::<unsafe extern "system" fn() -> isize, Strip>(
                        strip,
                    ),
                }
            })
        }

        pub fn compile(self, hlsl: &str, stage: Stage, flags: u32) -> Result<Vec<u8>> {
            let profile = format!("{}\0", Model::FLAT.profile(stage));
            let (mut code, mut said) = (null_mut(), null_mut());
            // SAFETY: the source and the terminated names live across the
            // call; no macros or includes.
            let done = unsafe {
                (self.compile)(
                    hlsl.as_ptr().cast(),
                    hlsl.len(),
                    PCSTR::null(),
                    null(),
                    null_mut(),
                    s!("main"),
                    PCSTR(profile.as_ptr()),
                    flags,
                    0,
                    &raw mut code,
                    &raw mut said,
                )
            };
            // SAFETY: handed out by the call.
            let (code, said) = unsafe { (blob(code), blob(said)) };
            if let Err(e) = done.ok() {
                let said = bytes(said);
                let said = String::from_utf8_lossy(&said);
                // Its warnings come first, by the dozen.
                let errors: Vec<_> = (said.trim_end_matches('\0').lines())
                    .filter(|l| !l.trim().is_empty() && !l.contains(": warning X"))
                    .collect();
                return Err(Error::Compile(if errors.is_empty() {
                    e.message()
                } else {
                    errors.join("\n")
                }));
            }
            Ok(bytes(code))
        }

        pub fn strip(self, code: &[u8]) -> Result<Vec<u8>> {
            let mut out = null_mut();
            // SAFETY: the code lives across the call.
            let done =
                unsafe { (self.strip)(code.as_ptr().cast(), code.len(), STRIP, &raw mut out) };
            // SAFETY: handed out by the call.
            let out = unsafe { blob(out) };
            done.ok().map_err(|e| Error::Compile(e.message()))?;
            Ok(bytes(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_no_container_is_refused() {
        assert!(registers(b"DXIL").is_err());
        assert!(registers(b"DXBC").is_err());
    }

    /// `isnan` survives, unused resources don't count, and what is left
    /// has no names.
    #[test]
    #[cfg(windows)]
    fn code_says_what_it_uses() {
        let hlsl = "Texture2D<float4> a : register(t0);
Texture2D<float4> unused : register(t1);
RWByteAddressBuffer w : register(u7);
cbuffer c : register(b2) { float4 k; };
float4 main(float4 at : SV_Position) : SV_Target {
    w.Store(0, 1);
    return isnan(k.x) ? 1 : a.Load(int3(at.xy, 0));
}";
        let (code, used) = compile(hlsl, Stage::Fragment).expect("compiled");
        let mut used = used;
        used.sort_unstable();
        assert_eq!(used, [('b', 2), ('t', 0), ('u', 7)]);
        assert!(registers(&code).is_err(), "names left");
        assert!(matches!(
            compile("nonsense", Stage::Vertex),
            Err(Error::Compile(_))
        ));
    }
}
