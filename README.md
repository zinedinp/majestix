# majestix

Safe graphics call layers that share one set of rules: handles that cannot
outlive the GPU's use of them, destruction through a retire queue, frames,
typestate command recording.

| Crate | What it is |
|---|---|
| [`majestix-core`](crates/majestix-core) | the shared logic, API-neutral descriptions and backend traits, no graphics API |
| [`majestix-vk`](crates/majestix-vk) | Vulkan 1.0+ over ash |
| [`majestix-gl`](crates/majestix-gl) | OpenGL 3.3+ and OpenGL ES 3.0+ over glow |
| [`majestix-dx12`](crates/majestix-dx12) | Direct3D 12 from feature level 11_0 up |
| [`majestix-dx11`](crates/majestix-dx11) | Direct3D 11 from feature level 11_0 up, for GPUs with neither Vulkan nor Direct3D 12 |
| [`majestix-display`](crates/majestix-display) | what a monitor, its OS and compositor say about HDR and colour |
| [`majestix-dxgi`](crates/majestix-dxgi) | DXGI adapters, memory budget and swap chains, for the Direct3D backends and Vulkan's HDR10+ route |
| [`majestix-hlsl`](crates/majestix-hlsl) | SPIR-V to DXIL and DXBC through SPIRV-Cross, DXC and FXC, at build or run time |
| [`majestix-conformance`](crates/majestix-conformance) | the same cases on every backend (not published) |

Each backend depends on `majestix-core` and what it needs of the small
crates above, so a host builds only the backends it ships. Which API a device should use is decided from
[numerobis](https://crates.io/crates/numerobis)' facts.

## One renderer, several backends

`majestix_core::backend` holds the traits a renderer generic over
`B: Backend` calls: devices, frames, recording, mapped and readback rings,
staging, presenting. Each backend implements them on its own types
(`majestix_vk::Vulkan`, `majestix_gl::OpenGl`,
`majestix_dx12::Direct3D12`, `majestix_dx11::Direct3D11`), so a call is the
backend's own method; nothing is dispatched at run time. The backends' inherent APIs
stay for what only one of them has.

Shaders are SPIR-V for Vulkan and, from the same SPIR-V, GLSL for GL
(SPIRV-Cross, with sets, bindings and push constants named as
`majestix_gl::render::program` describes) DXIL for Direct3D 12 and
DXBC for Direct3D 11 (`majestix-hlsl`).

## Testing

`cargo test --workspace` runs the GPU tests where a driver is: Vulkan under
the validation layer when installed, GL in a hidden window, Direct3D 12 and 11
on the card and on WARP under the debug layer. Without a
driver a backend is skipped. `majestix-conformance` runs one set of cases
through the traits on Vulkan (both routes), GL (4.6, 3.3, and 3.3 with
the floor's capabilities only) and Direct3D 12 and 11 (every path, then
the floor) and checks they draw alike; its shaders are
regenerated with `crates/majestix-conformance/shaders/regen.py`.
