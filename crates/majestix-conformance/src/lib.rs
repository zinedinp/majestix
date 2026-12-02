//! Nothing to use: `tests/backends.rs` runs the same cases on every
//! backend through `majestix-core`'s traits and checks they draw the same.
//!
//! The shaders are GLSL 450 in `shaders/`, compiled to SPIR-V for Vulkan
//! and translated by SPIRV-Cross for GL (`shaders/regen.py`), the way a
//! host feeds both.
