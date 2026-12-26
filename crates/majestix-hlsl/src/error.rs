//! Why a translation failed.

/// What went wrong, with the tool's own words.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A tool or library isn't there.
    Missing { what: &'static str, why: String },
    /// SPIRV-Cross refused the SPIR-V.
    Cross(String),
    /// The HLSL compiler (DXC, or Windows' own) refused the HLSL.
    Compile(String),
    /// Not a shader container, or one cut short.
    Container(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { what, why } => write!(f, "{what} can't be used: {why}"),
            Self::Cross(e) => write!(f, "SPIRV-Cross: {e}"),
            Self::Compile(e) => write!(f, "the HLSL compiler: {e}"),
            Self::Container(e) => write!(f, "shader container: {e}"),
        }
    }
}

impl std::error::Error for Error {}
