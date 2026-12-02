//! Barriers as usage transitions: what a resource was last used for and
//! what it is used for next. Vulkan lowers them to stages, access masks and
//! layouts, D3D12 to resource states, GL to `glMemoryBarrier` bits (only
//! after shader writes), D3D11 to nothing.

crate::flags! {
    /// How the GPU touches a resource.
    pub struct Access {
        VERTEX_READ = 1 << 0,
        INDEX_READ = 1 << 1,
        INDIRECT_READ = 1 << 2,
        UNIFORM_READ = 1 << 3,
        /// Storage buffers or images read in a shader.
        STORAGE_READ = 1 << 4,
        /// Storage buffers or images written in a shader.
        STORAGE_WRITE = 1 << 5,
        /// Textures sampled in a shader.
        SAMPLED_READ = 1 << 6,
        COLOR_WRITE = 1 << 7,
        DEPTH_WRITE = 1 << 8,
        DEPTH_READ = 1 << 9,
        COPY_READ = 1 << 10,
        COPY_WRITE = 1 << 11,
        HOST_READ = 1 << 12,
        HOST_WRITE = 1 << 13,
        /// Shown on screen.
        PRESENT = 1 << 14,
    }
}

impl Access {
    /// The writes: what a barrier has to make visible.
    pub const WRITES: Self = Self::STORAGE_WRITE
        .with(Self::COLOR_WRITE)
        .with(Self::DEPTH_WRITE)
        .with(Self::COPY_WRITE)
        .with(Self::HOST_WRITE);

    /// Some write.
    #[must_use]
    pub const fn writes(self) -> bool {
        self.intersects(Self::WRITES)
    }
}

/// One usage transition of a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Transition {
    pub before: Access,
    pub after: Access,
}

impl Transition {
    #[must_use]
    pub const fn new(before: Access, after: Access) -> Self {
        Self { before, after }
    }

    /// Whether anything has to wait: only writes need to be made visible
    /// or ordered (a write after reads, or anything after a write).
    #[must_use]
    pub const fn needs_barrier(self) -> bool {
        self.before.writes() || self.after.writes()
    }
}
