# majestix

Safe graphics call layers that share one set of rules: handles that cannot
outlive the GPU's use of them, destruction through a retire queue, frames,
typestate command recording.

| Crate | What it is |
|---|---|
| [`majestix-core`](crates/majestix-core) | the shared logic, API-neutral descriptions and backend traits, no graphics API |
| [`majestix-vk`](crates/majestix-vk) | Vulkan 1.0+ over ash |
| [`majestix-gl`](crates/majestix-gl) | OpenGL 3.3+ and OpenGL ES 3.0+ over glow |
| [`majestix-conformance`](crates/majestix-conformance) | the same cases on every backend (not published) |

Each backend depends on `majestix-core` alone, so a host builds only the
backends it ships. Which API a device should use is decided from
[numerobis](https://crates.io/crates/numerobis)' facts.

## One renderer, several backends

`majestix_core::backend` holds the traits a renderer generic over
`B: Backend` calls: devices, frames, recording, mapped and readback rings,
staging, presenting. Each backend implements them on its own types
(`majestix_vk::Vulkan`, `majestix_gl::OpenGl`), so a call is the backend's
own method; nothing is dispatched at run time. The backends' inherent APIs
stay for what only one of them has.

Shaders are SPIR-V for Vulkan and GLSL for GL: SPIRV-Cross from the same
SPIR-V, with sets, bindings and push constants named as
`majestix_gl::render::program` describes.

## Testing

`cargo test --workspace` runs the GPU tests where a driver is: Vulkan under
the validation layer when installed, GL in a hidden window. Without a
driver a backend is skipped. `majestix-conformance` runs one set of cases
through the traits on Vulkan (both routes) and GL (4.6, 3.3, and 3.3 with
the floor's capabilities only) and checks they draw alike; its shaders are
regenerated with `crates/majestix-conformance/shaders/regen.py`.
