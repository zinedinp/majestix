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
- **Work outside the frames.** `Device::submit` records and submits
  without waiting; the `Submission` it returns is waited for with a
  timeout or polled. Each has a command pool and fence of its own, so any
  number are in flight from any number of threads, and they pin the retire
  queue while they run: compute needs no frame ring. `Device::submit_after`
  and `Frame::after` chain submissions and frames on the GPU (timeline
  semaphores where granted; else a barrier on the same queue, the CPU
  across queues). `Device::read` and `Device::write` reach mapped buffers
  outside the frames, and `Mapped` rings too live in memory that isn't
  coherent (flushed and invalidated for them).
- **GPU time.** `write_timestamp2`, `Device::reset_queries` from the host
  (`hostQueryReset`), `Queue::elapsed` turning two timestamps into a
  `Duration` across the counter's wrap.
- **Loss and limits as errors.** A lost device fails every call that
  reaches the GPU with `Error::DeviceLost`; a `MemoryPolicy` caps a
  device's share of VRAM and fails instead of spilling to host memory;
  `try_*` forms of the commands that take computed ranges return errors.
- **Swapchains** (`Presenter`) acquire, present and recreate by numerobis's
  policy.
- **Debug names and labels** through `VK_EXT_debug_utils`, no-ops without
  it.

What stays the host's job: image layouts and barriers between passes
(correctness, not memory safety), what shaders read, and the calls the
layer doesn't wrap yet, through `Device::raw` and `Commands::raw`, which
stay `unsafe`.

## Features

All on by default; a compute host without a window takes
`default-features = false` and leaves out the window handle crates,
`windows` and Wayland's:

| Feature | What | Pulls in |
|---|---|---|
| `window` | `Instance::surface` from raw window handles | `ash-window`, `raw-window-handle` |
| `display` | `present::display`: EDID, HDR range, modes and native mode, the GPU driving a monitor, a watch for display changes | `keinbonus`, `windows`/`windows-sys` (Windows) |
| `wayland` | how a Wayland compositor shows an output (with `display`) | `wayland-client`, `wayland-protocols` (Linux) |
| `dxgi` | HDR10+ through a DXGI swapchain | `windows` (Windows) |

Swapchains (`Presenter`) stay without any of them, on
`Instance::headless_surface` or a surface from `window`.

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

Compute without a frame ring:

```rust,ignore
let job = device.submit(&queue, |rec| {
    rec.try_fill_buffer(out, 0, vk::WHOLE_SIZE, 0)?;
    // ... barriers, dispatches, a copy into a `MemoryUse::Readback` buffer
    rec.barrier(&Barriers { memory: &[MemoryBarrier::TO_HOST], ..Default::default() });
    Ok(())
})?;
job.wait(Duration::from_secs(60))?; // Error::Timeout or Error::DeviceLost, no panic
device.read(&job, readback, 0, &mut results)?;
```

[`examples/triangle.rs`](examples/triangle.rs) goes from the instance to
pixels: the plan, a pass, a pipeline with a descriptor set and push
constants, one frame, the image read back to a PPM file.

```sh
cargo run --example triangle
```