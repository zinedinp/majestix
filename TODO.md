# TODO

What Melon's renderer needs before it can move onto `majestix-vk`, read
against its Vulkan calls (about 900 `unsafe` blocks, two renderers on a
Vulkan 1.0 floor). Most important first.

## Next

- **A pilot port in Melon** (`renderer/blur.rs`: a pass, a pipeline, a
  copy of the swapchain image), to see the API in a real frame before
  generating wrappers from `vk.xml`. Melon adopts its device with
  `Device::adopt` and moves one module at a time.
- **Mesh blocks in the BAR.** Melon writes VRAM it maps (resizable BAR)
  where its free list says, while the GPU reads other ranges of the same
  block. `Mapped` hands out a frame's whole range only; an arena that
  hands out ranges freed for a finished epoch would cover it.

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
- **Pipeline caches**: taken, but nothing creates or saves one yet
  (`adopt_handle` only).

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

Melon calls none of these today (checked against `Melon-Client/crates`).

- **Queries beyond timestamps**: `begin_query` / `end_query` (occlusion,
  pipeline statistics) and their results, typed.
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
