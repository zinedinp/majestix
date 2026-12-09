//! API-neutral descriptions: what a renderer asks for, in terms every
//! backend can lower (Vulkan, GL and GLES, D3D11, D3D12). Values are named
//! as Vulkan names them, so `majestix-vk` converts one to one.
//!
//! - [`format`](mod@format): texel and attribute formats.
//! - [`state`]: assembly, culling, depth, blending, vertex input, samplers.
//! - [`resource`]: buffer and texture usage, memory, copies, viewports.
//! - [`binding`]: set layouts, and their flat slots for GL and D3D11.
//! - [`access`]: barriers as usage transitions.
//! - [`pass`]: attachment load and store.
//! - [`shader`]: specialization constants.

pub mod access;
pub mod binding;
pub mod format;
pub mod pass;
pub mod resource;
pub mod shader;
pub mod state;

pub use access::{Access, Transition};
pub use binding::{BindingKind, FlatSlot, LayoutEntry, SlotClass, flatten};
pub use format::{Block, BlockFormat, Class, Family, Format, PixelFormat};
pub use pass::{ClearValue, Load, PassDesc, Store};
pub use resource::{
    BufferCopy, BufferDesc, BufferUsage, Dimension, Extent, Memory, Priority, Rect, Region,
    TextureDesc, TextureUsage, Viewport,
};
pub use shader::Constant;
pub use state::{
    AddressMode, Blend, BlendComponent, BlendOp, ColorMask, ColorTarget, Compare, Cull, DepthBias,
    DepthTest, Factor, Filter, FrontFace, IndexType, Rate, SamplerDesc, Topology, VertexAttribute,
    VertexBinding,
};
