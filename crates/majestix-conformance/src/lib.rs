//! Nothing to use: the test binaries run the same cases on each backend
//! through `majestix-core`'s traits alone, one binary per backend
//! (`tests/vulkan.rs`, `tests/opengl.rs`, `tests/directx11.rs`,
//! `tests/directx12.rs`, features of the same names), the cases themselves generic in `tests/cases`.
//!
//! The shaders are GLSL 450 in `shaders/src`, compiled to SPIR-V for Vulkan
//! (`shaders/vulkan`), translated by SPIRV-Cross for GL (`shaders/opengl`)
//! and by majestix-hlsl for Direct3D (`shaders/directx11`,
//! `shaders/directx12`) with `shaders/regen.py`, the way a host feeds them.

// The test binaries use these; named here so the library target doesn't
// count them as unused.
#[cfg(feature = "directx11")]
use majestix_dx11 as _;
#[cfg(feature = "directx12")]
use majestix_dx12 as _;
#[cfg(feature = "vulkan")]
use majestix_vk as _;
#[cfg(feature = "opengl")]
use {glutin as _, glutin_winit as _, majestix_gl as _, raw_window_handle as _, winit as _};
use {majestix_core as _, numerobis as _};
