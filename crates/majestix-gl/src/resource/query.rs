//! Queries: timestamps (`glQueryCounter`) and counts between a begin and
//! an end, made one object per [`Query`] handle and read back without
//! waiting. Vulkan's query pools are the host's `Vec<Query>` here.
//!
//! Timestamps and elapsed time need [`Capability::TimerQuery`] (core 3.3),
//! the pipeline statistics [`Capability::PipelineStatistics`] (core 4.6 or
//! `GL_ARB_pipeline_statistics_query`); [`Device::counts`] says which a
//! context has. Times are nanoseconds, in all 64 bits.

use glow::HasContext;
use numerobis::gl::Capability;

use crate::handle::{Kind, Query};
use crate::{Device, Error, Result};

/// What a query counts between
/// [`Commands::begin_query`](crate::Commands::begin_query) and its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Counter {
    /// 1 when any sample passed the depth and stencil tests, else 0.
    AnySamplesPassed,
    /// Nanoseconds the GPU took.
    TimeElapsed,
    /// Vertices the input assembly read.
    VerticesSubmitted,
    /// Primitives the input assembly read.
    PrimitivesSubmitted,
    /// Vertex shader runs.
    VertexShaderInvocations,
    /// Primitives that reached clipping.
    ClippingInputPrimitives,
    /// Primitives clipping passed on (Vulkan's `CLIPPING_PRIMITIVES`).
    ClippingOutputPrimitives,
    /// Fragment shader runs.
    FragmentShaderInvocations,
    /// Compute shader runs.
    ComputeShaderInvocations,
}

impl Counter {
    /// The GL query target.
    pub(crate) const fn target(self) -> u32 {
        match self {
            Self::AnySamplesPassed => glow::ANY_SAMPLES_PASSED,
            Self::TimeElapsed => glow::TIME_ELAPSED,
            Self::VerticesSubmitted => glow::VERTICES_SUBMITTED,
            Self::PrimitivesSubmitted => glow::PRIMITIVES_SUBMITTED,
            Self::VertexShaderInvocations => glow::VERTEX_SHADER_INVOCATIONS,
            Self::ClippingInputPrimitives => glow::CLIPPING_INPUT_PRIMITIVES,
            Self::ClippingOutputPrimitives => glow::CLIPPING_OUTPUT_PRIMITIVES,
            Self::FragmentShaderInvocations => glow::FRAGMENT_SHADER_INVOCATIONS,
            Self::ComputeShaderInvocations => glow::COMPUTE_SHADER_INVOCATIONS,
        }
    }

    /// Its bit among the counters a recording has open: GL allows one
    /// query per target at a time.
    pub(crate) const fn bit(self) -> u16 {
        1 << self as u16
    }

    /// What the context needs for it; `None`: every context has it.
    const fn needs(self) -> Option<Capability> {
        match self {
            Self::AnySamplesPassed => None,
            Self::TimeElapsed => Some(Capability::TimerQuery),
            _ => Some(Capability::PipelineStatistics),
        }
    }
}

impl Device {
    /// A query object, for a timestamp or any [`Counter`] (GL types a
    /// query by its first use; this layer asks nothing more of it).
    ///
    /// # Errors
    ///
    /// When the driver makes no query object.
    pub fn create_query(&self) -> Result<Query> {
        // SAFETY: a fresh query name on the current context.
        let raw = unsafe { self.gl().create_query() }.map_err(Error::Create)?;
        Ok(Query {
            raw,
            id: self.insert(Kind::Query, raw.0),
        })
    }

    /// Whether queries of `counter` can be made.
    #[must_use]
    pub fn counts(&self, counter: Counter) -> bool {
        counter.needs().is_none_or(|c| self.has(c))
    }

    /// Whether timestamps can be written
    /// ([`Commands::write_timestamp`](crate::Commands::write_timestamp)).
    #[must_use]
    pub fn timestamps(&self) -> bool {
        self.has(Capability::TimerQuery)
    }

    /// The results of `queries`, in order, once the GPU has written them
    /// all; `None` while any is outstanding. Never waits: the GPU writes in
    /// order, so the last one's availability stands for all.
    ///
    /// # Panics
    ///
    /// For a stale or foreign query, or one never written.
    #[must_use]
    pub fn query_results(&self, queries: &[Query]) -> Option<Vec<u64>> {
        let last = queries.last()?;
        for q in queries {
            self.check(q.id, "query");
        }
        let gl = self.gl();
        // SAFETY: live queries of this device, each begun or written.
        unsafe {
            if gl.get_query_parameter_u32(last.raw, glow::QUERY_RESULT_AVAILABLE) == 0 {
                return None;
            }
            Some(
                queries
                    .iter()
                    .map(|q| gl.get_query_parameter_u64(q.raw, glow::QUERY_RESULT))
                    .collect(),
            )
        }
    }
}
