# majestix-vk

A safe Vulkan call layer over [ash](https://crates.io/crates/ash), for a
renderer whose `unsafe` Vulkan calls all rest on the same three rules:

1. every handle comes from the one device and outlives its uses;
2. nothing a frame in flight reads is changed or destroyed before that
   frame's fence;
3. a command buffer is recorded by one thread at a time.

The layer makes them hold by construction, without per-command reference
counting:

- **Handles are `Copy`** and carry their device and generation. Every
  command checks them with one atomic load, in release builds too: a stale
  handle panics instead of reaching the driver.
- **Destruction only through a retire queue.** `Device::retire` files a
  handle under the frame being recorded and destroys it once that frame has
  finished. What depends on it goes with it (a buffer's descriptor sets, a
  swapchain's images).
- **Command buffers as typestate.** A `Recording` takes copies, barriers
  and dispatches, `begin_pass` gives an `InPass` that takes draws. Ranges
  are checked against the buffer or image they lie in.
- **Memory in shared blocks** per memory type and priority
  (`VK_EXT_memory_priority`), host-visible ones mapped, a block of its own
  where the driver asks for one; past a heap's budget, host memory first.
  `Mapped` hands out the `&mut [T]` of the frame being recorded only.
- **Arenas and staging.** An `Arena` hands out ranges of one long-lived
  buffer, written once (straight into resizable-BAR or unified memory,
  else copied from a `Staging` buffer that grows and shrinks per frame
  slot), and reuses a freed range once the frames that read it are done.
- **Descriptor sets written once**, checked against their layout, bound
  with their dynamic offsets checked.
- **One code path per feature on a Vulkan 1.0 floor.** The device comes
  from a [numerobis](https://crates.io/crates/numerobis) `Plan`; barriers,
  passes and pipelines follow its routes (`synchronization2` or
  `vkCmdPipelineBarrier`, dynamic rendering or render passes).
- **Swapchains** (`Presenter`) acquire, present and recreate by numerobis's
  policy.
- **Debug names and labels** through `VK_EXT_debug_utils`, no-ops without
  it.

What stays the host's job: image layouts and barriers between passes
(correctness, not memory safety), what shaders read, and the calls the
layer doesn't wrap yet, through `Device::raw` and `Commands::raw`, which
stay `unsafe`.

## Use

The host creates the instance and the device from a numerobis plan, then
hands the device over:

```rust,ignore
let plan = probe.plan(); // numerobis::vulkan::Probe, see the example
// ... vkCreateDevice with plan.extensions() and plan.device_chain()
let device = unsafe { Device::adopt(&instance, physical, raw, plan, &[(family, 1)])? };
let queue = device.queue(family, 0)?;
let mut frames = Frames::new(&device, &queue, 2)?;

let frame = frames.begin()?; // waits for this slot's last fence
let mut rec = frame.record()?;
{
    let mut pass = rec.begin_pass(&target, &[clear]);
    pass.bind_pipeline(pipeline);
    pass.draw(3, 1, 0, 0);
}
frame.submit(&queue, [rec.finish()?], &[], &[])?;
device.retire(old_buffer); // destroyed once this frame is done
```

[`examples/triangle.rs`](examples/triangle.rs) goes from the instance to
pixels: the plan, a pass, a pipeline with a descriptor set and push
constants, one frame, the image read back to a PPM file.

```sh
cargo run --example triangle
```

## Tests

`cargo test` runs the unit tests and, with a Vulkan driver, the GPU tests:
each on both routes (dynamic rendering and `synchronization2`, and neither),
under the Khronos validation layer when it is installed, failing on any
validation error. The swapchain test opens a hidden Win32 window and runs
on Windows only. Without a driver the GPU tests pass with a note.

## License

MIT or Apache-2.0, at your option.
