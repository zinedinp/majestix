//! What can go wrong, as a value.

use std::fmt;

/// A GL failure the host can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The context is below the floor (GL 3.3 core, GLES 3.0) or its
    /// version string couldn't be read.
    Unsupported(String),
    /// A shader stage failed to compile: the stage and the driver's log.
    Compile { stage: &'static str, log: String },
    /// A program failed to link: the driver's log.
    Link(String),
    /// A framebuffer is incomplete: its status.
    Incomplete(u32),
    /// The driver refused to make an object.
    Create(String),
    /// A fence wait failed or the context was lost.
    Lost,
    /// The host's buffer swap failed: its message.
    Present(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "OpenGL context not usable: {why}"),
            Self::Compile { stage, log } => write!(f, "{stage} shader failed to compile: {log}"),
            Self::Link(log) => write!(f, "program failed to link: {log}"),
            Self::Incomplete(status) => write!(f, "framebuffer incomplete ({status:#x})"),
            Self::Create(what) => write!(f, "could not create {what}"),
            Self::Lost => f.write_str("the OpenGL context was lost"),
            Self::Present(why) => write!(f, "could not present: {why}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
