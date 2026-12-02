# majestix

Safe graphics call layers that share one set of rules: handles that cannot
outlive the GPU's use of them, destruction through a retire queue, frames,
typestate command recording.

| Crate | What it is |
|---|---|
| [`majestix-core`](crates/majestix-core) | the shared logic and API-neutral descriptions, no graphics API |
| [`majestix-vk`](crates/majestix-vk) | Vulkan 1.0+ over ash |
| [`majestix-gl`](crates/majestix-gl) | OpenGL 3.3+ and OpenGL ES 3.0+ over glow |

Each backend depends on `majestix-core` alone, so a host builds only the
backends it ships. Which API a device should use is decided from
[numerobis](https://crates.io/crates/numerobis)' facts.
