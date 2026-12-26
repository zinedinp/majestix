//! What a stage is given as: shader model 5.0 code with its registers.

use std::borrow::Cow;
use std::sync::Arc;

use majestix_core::backend::Shader;
use majestix_core::desc::Constant;
use majestix_hlsl::flat::Flat;

use crate::Direct3D11;
use crate::error::{Error, Result};

/// Makes a stage's code when a pipeline of it is made, for shaders that
/// only exist at run time. DXBC has no specialization constants, so each
/// set of values is a build of its own; one asked for twice is the
/// implementor's to keep.
pub trait Source: Send + Sync {
    /// The stage with `constants`, `(constant_id, value)`.
    ///
    /// # Errors
    ///
    /// What the translation says.
    fn build(&self, constants: &[(u32, Constant)]) -> majestix_hlsl::Result<Flat>;
}

/// A shader stage as majestix-hlsl builds it for shader model 5.0.
#[derive(Clone)]
pub struct Dxbc(Code);

#[derive(Clone)]
enum Code {
    /// What [`Flat::seal`] made.
    Sealed(&'static [u8]),
    Built(Arc<Flat>),
    Source(Arc<dyn Source>),
}

impl Dxbc {
    /// A stage built beforehand, as [`Flat::seal`] writes it.
    #[must_use]
    pub const fn new(sealed: &'static [u8]) -> Self {
        Self(Code::Sealed(sealed))
    }

    /// A stage `source` builds once its constants are known.
    #[must_use]
    pub fn from_source(source: Arc<dyn Source>) -> Self {
        Self(Code::Source(source))
    }

    pub(crate) fn open<'a>(shader: &Shader<'a, Direct3D11>) -> Result<Cow<'a, Flat>> {
        match &shader.code.0 {
            Code::Source(source) => Ok(Cow::Owned(source.build(shader.constants)?)),
            _ if !shader.constants.is_empty() => Err(Error::Invalid(
                "DXBC has no specialization constants: give the stage as a `Source`",
            )),
            Code::Sealed(bytes) => Ok(Cow::Owned(Flat::open(bytes)?)),
            Code::Built(flat) => Ok(Cow::Borrowed(flat)),
        }
    }
}

impl From<Flat> for Dxbc {
    fn from(flat: Flat) -> Self {
        Self(Code::Built(Arc::new(flat)))
    }
}

impl std::fmt::Debug for Dxbc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Code::Sealed(bytes) => write!(f, "Dxbc({} bytes)", bytes.len()),
            Code::Built(flat) => write!(f, "Dxbc({} bytes)", flat.code.len()),
            Code::Source(_) => f.write_str("Dxbc(source)"),
        }
    }
}
