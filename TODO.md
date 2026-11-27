# TODO

What Melon's renderer needs before it can move onto `majestix-vk`, read
against its Vulkan calls (about 900 `unsafe` blocks, two renderers on a
Vulkan 1.0 floor). Most important first.

## Next: one memory manager

Melon runs `renderer/blur.rs`, `pipeline_cache.rs`, the swapchain
(`Presenter`) and the frame ring (`Frames`) through majestix-vk, adopted
with `Device::adopt`; about 1000 `unsafe` blocks are left (674 in
`src/renderer`, 348 in melon-base's `gfx`). melon-base's memory modules
do what majestix does and fold into it in this order, each closing one
gap:

1. **Rings that grow.** `staging.rs` and `ui_vertices.rs` are mapped
   buffers per frame in flight that grow on demand (`Staging::ensure`)
   and shrink after a burst (`Staging::trim`); `Mapped` has a fixed
   length. `Mapped::reserve(len)` (a larger buffer, the old one retired
   under the current epoch) and a trim after quiet frames cover both, and
   `gui_uniforms.rs` with them.
2. **Textures.** `suballoc.rs` (images in shared blocks, a dedicated
   allocation past half a block) is what majestix's blocks do already;
   `texture.rs` moves to `create_image`, `texture_update.rs`'s uploads to
   copies from the staging ring inside the frame.
3. **Descriptor pools.** `descriptor_pools.rs` grows by doubling and
   merges back into one pool on a reload; majestix grows by 256 sets and
   never frees a pool (pool compaction below).
4. **Residency.** `residency.rs` puts meshes in the BAR when the CPU maps
   all of VRAM (`MemoryUse::DeviceMapped`) and keeps new buffers within the
   budget, which needs the budget per heap (below).
5. **Mesh blocks in the BAR** (`renderer/mesh_arena.rs`). Melon writes
   VRAM it maps where its free list says, while the GPU reads other
   ranges of the same block. `Mapped` hands out a frame's whole range
   only; an arena that hands out ranges freed for a finished epoch would
   cover it.

## Queries

- **Pipeline statistics.** `renderer/gpu_timer.rs` begins and ends a
  `PIPELINE_STATISTICS` query around the frame and reads it on the host;
  `create_query_pool` refuses that type (no statistics flags), and there
  is no `begin_query` / `end_query`. Occlusion queries come with them.

## numerobis

- **Timeline semaphores**, routed by the plan like the barriers: `Frames`
  waits on fences, submits signal binary semaphores only.
- **The copy bounds** (`format::copy_end`) are data plus logic too and
  could move beside `format::block` once a second host needs them.

## Descriptor sets

- **Texel buffers and immutable samplers.** `create_descriptor_set`
  panics on `*_TEXEL_BUFFER` (no buffer views yet), and `Binding` has no
  immutable samplers.
- **More than four dynamic buffers in a set** panic; the limits are kept
  inline in the `Copy` handle.
- **Pool compaction.** Pools grow by 256 sets and are never destroyed
  before the device; a pool whose sets were all freed could go.
- **Layout compatibility at bind.** A set bound with a pipeline layout
  whose set layout differs is the validation layer's to catch.

## Pipelines

- **Specialization constants, tessellation and geometry stages,
  multisampled pipelines with sample shading**: `Graphics` has none.

## Swapchain

- **HDR metadata** (`vkSetHdrMetadataEXT`) for the `Hdr10` output, from
  numerobis's `HdrMetadata`.
- **`VK_EXT_swapchain_maintenance1`** present fences, so a recreate no
  longer waits for the device to go idle.

## Memory

- **Budget per heap.** `available_vram` looks at the largest device-local
  heap only; the BAR heap has a budget of its own.
- **Defragmentation.** Blocks are freed when empty, never compacted.

## Later

Melon calls none of these today (checked against `Melon-Client/src` and
`crates`).

- **Queue family transfers.** Barriers always pass
  `QUEUE_FAMILY_IGNORED`: no async compute or dedicated transfer queue
  without release and acquire pairs.
- **Recording on several threads**: secondary command buffers, or several
  primaries per frame from per-thread pools.
- **Bindless**: descriptor indexing (update-after-bind, partially bound)
  needs sets whose slots change one at a time, freed per epoch; or buffer
  device addresses.
- **Mesh shader draws** (`vkCmdDrawMeshTasksEXT`), routed by the plan.
- **Queue labels** (`vkQueueBeginDebugUtilsLabelEXT`) beside the command
  buffer ones.
- **CI** with lavapipe or SwiftShader for the GPU tests, and a benchmark
  of the liveness check's cost per command.
