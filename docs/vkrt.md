# `vkrt`: C++23 Vulkan 1.3 Compute Runtime

See [README](../README.md) for quick examples, [vkstream](vkstream.md) for streaming data larger than VRAM, and [examples/vkrt_demo/demo.cpp](../examples/vkrt_demo/demo.cpp) for the full runnable walkthrough.

## Scope

`vkrt` is a minimal GPU compute runtime: it compiles/launches Slang shaders, manages GPU memory, and records command batches on Vulkan 1.3 with zero `<vulkan/...>` headers in your code.
It is **not** a graphics engine — there are no swapchains, render passes, descriptor sets, or manual push-constant byte math.

## Public Types Legend

**Rule of thumb:** start with `vkrt::eval` + `HostIO` for simple calls; switch to `Buffer<T>` + `ScopedBatch` once data stays on the GPU across many launches.

| Type / Function | Header | What it is & why you use it |
| :--- | :--- | :--- |
| `ComputeDevice` | [device.hpp](../include/vkrt/device.hpp) | Your GPU handle. Opens the best Vulkan 1.3 GPU, allocates memory, launches shaders, and runs copies. |
| `Buffer<T>`, `RawBuffer` | [buffer.hpp](../include/vkrt/buffer.hpp) | Owns GPU memory (`alloc_device<T>`) or fast-transfer CPU RAM (`alloc_host<T>`). Use `upload()` / `download()` to move data. |
| `BufferSlice` | [buffer.hpp](../include/vkrt/buffer.hpp) | Lightweight view of part of a buffer (`.slice(offset, count)`). Passed to `copy()`, `fill()`, and `launch_indirect()`. |
| `DevicePtr<T>` | [buffer.hpp](../include/vkrt/buffer.hpp) | Type-safe 64-bit GPU pointer for shader structs (catches wrong element types or raw integers at compile time). |
| `DeviceView<T, Rank>` | [buffer.hpp](../include/vkrt/buffer.hpp) | GPU pointer + N-D `shape[Rank]` (default `Rank = 1`) matching Slang's `DeviceView<T, Rank>` struct byte-for-byte. |
| `ScratchArena`, `ArenaScope`, `ArenaView<T>` | [arena.hpp](../include/vkrt/arena.hpp) | One pre-allocated GPU slab that hands out temporary arrays instantly by moving a pointer — no slow per-step Vulkan allocations. |
| `Batch`, `ScopedBatch` | [device.hpp](../include/vkrt/device.hpp) | Bundles multiple launches, copies, and fills into one GPU submission. `ScopedBatch` also resets temporary arena memory at `}`. |
| `HostIO`, `vkrt::eval` | [eval.hpp](../include/vkrt/eval.hpp) | Easiest entry point: `io.in(vec)` uploads CPU data, `io.out(vec)` reserves GPU output and downloads it when `eval` finishes. |
| `Grid` | [kernel.hpp](../include/vkrt/kernel.hpp) | How many thread groups `(x, y, z)` to launch; usually computed via `kMyKernel.grid_linear_2d(count)`. |
| `Kernel`, `KernelSpec` | [kernel.hpp](../include/vkrt/kernel.hpp) | Auto-generated object (`kMyKernel`) holding the compiled shader, thread-group size, and typed `launch()` (also emits `<Kernel>Args`). |

## Usage Snippets

Short snippets covering every item in the legend above (for complete programs, see [examples/vkrt_demo/demo.cpp](../examples/vkrt_demo/demo.cpp)).

### 1. Device & Generated Kernel (`ComputeDevice`, `Kernel`, `KernelSpec`, `Grid`, `vkrt::eval`, `HostIO`)

At build time, `spv_header_gen` creates `<build>/generated_shaders/<lib>/<kernel>_spv.hpp` containing your C++ parameter structs and `k<Kernel>` (a `Kernel` / `KernelSpec`). For simple one-off calls, `vkrt::eval` + `HostIO` handles all uploads and downloads for you:

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby_spv.hpp" // Gives you DemoAxpbyIn_t, DemoAxpbyOut_t, DemoAxpbyArgs, kDemoAxpby

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(count);
(void)vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    kDemoAxpby.launch(dev, grid, {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}}, {.dst = io.out(out)});
});
```

### 2. Buffers, Pointers & Slang Views (`Buffer<T>`, `RawBuffer`, `BufferSlice`, `DevicePtr<T>`, `DeviceView<T, Rank>`)

Buffers own GPU memory; the other types are cheap views you pass around — `BufferSlice` for GPU copy/fill commands, and `DevicePtr<T>` / `DeviceView<T, Rank>` for shader arguments:

```cpp
vkrt::Buffer<float> buf = dev.alloc_device<float>(rows * cols);
vkrt::RawBuffer raw = dev.alloc_raw_device(1024);            // Untyped byte buffer

vkrt::BufferSlice part   = buf.slice(offset, count);         // Sub-range [offset, offset + count)
vkrt::DevicePtr<float> p = buf;                              // Typed 64-bit GPU pointer
auto view1d = buf.view();                                    // vkrt::DeviceView<float, 1>
auto view2d = vkrt::DeviceView<float, 2>::from(buf, rows, cols); // 2D GPU view
```

### 3. Scratch Memory & Batches (`ScratchArena`, `ArenaScope`, `ArenaView<T>`, `ScopedBatch`, `Batch`)

Allocating new GPU buffers in a loop is slow. Instead, `vkrt` lets you carve instant temporary arrays (`ArenaView<T>`) out of one pre-allocated `ScratchArena` and group commands into a `Batch`. Pick one of these three patterns:

**3a. Automatic sync batch (`ScopedBatch`) — best default for loops:**
Use this when you want temporary GPU memory for one step and it is fine to wait for the GPU at `}`. It submits all commands, waits, and resets the scratch memory safely in the right order.

```cpp
{
    vkrt::ScopedBatch guard = dev.scoped_batch();
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // Instant temp array (zero-filled)
    dev.fill(buf, 0u);
    dev.copy(tmp.slice(0, count), buf.slice(0, count));
} // Submits GPU work, waits until done, then frees `tmp`
```

**3b. Custom arena across batches (`ScratchArena` + `ArenaScope` + `Batch`) — when temps outlive one submit:**
Use this when temporary data must survive across multiple `Batch` submissions, or when you want a custom-sized arena instead of the 16 MiB default. Keeping `ArenaScope` outside `Batch` lets you submit work without wiping `tmp` yet.

```cpp
vkrt::ScratchArena arena = dev.create_arena(32ULL << 20); // Your own 32 MiB scratch slab
{
    vkrt::ArenaScope scope = arena.scope();               // Memory stays valid until this `}`
    vkrt::ArenaView<float> tmp = scope.alloc<float>(count);
    {
        vkrt::Batch batch = dev.batch();
        kDemoAxpby.launch(dev, grid, args); // Writes into `tmp`
    } // Submits and waits here, but `tmp` is STILL valid
    {
        vkrt::Batch batch = dev.batch();
        dev.copy(tmp, buf);                 // Second batch reads the same `tmp`
    }
} // ArenaScope ends -> rewinds `tmp`
```

**3c. Non-blocking submit (`Batch::submit_async`) — when the CPU should not wait:**
Use this when the CPU should keep working (preparing the next step or streaming data) while the GPU computes. You must keep `ArenaScope` alive until `dev.wait_compute(step)` finishes — otherwise the arena would reset while the GPU is still reading `tmp`.

```cpp
vkrt::ScratchArena& arena = dev.default_arena(); // Or your own dev.create_arena(...)
{
    vkrt::ArenaScope scope = arena.scope();
    vkrt::ArenaView<float> tmp = scope.alloc<float>(count);
    std::uint64_t step = 0;
    {
        vkrt::Batch batch = dev.batch();
        kDemoAxpby.launch(dev, grid, args);
        step = batch.submit_async(); // Starts GPU work and returns to CPU right away
    }
    // ... CPU can do other work here ...
    dev.wait_compute(step); // Wait before `}` rewinds `tmp`
}
```

### 4. GPU-Driven Grid & Async DMA (`launch_indirect`, `alloc_host`, `transfer_async`)

Use `launch_indirect` when another kernel wrote `[x, y, z]` into VRAM, and `alloc_host<T>` + `transfer_async` to copy over PCIe in the background (timeline steps must strictly increase):

```cpp
vkrt::Buffer<std::uint32_t> indirect_grid = dev.alloc_device<std::uint32_t>(3, /*indirect=*/true);
kMyKernel.launch_indirect(dev, indirect_grid, {.src = buf}, {.dst = buf});

vkrt::Buffer<float> pinned = dev.alloc_host<float>(count);
const std::array<vkrt::TransferCopy, 1> copies{{{pinned, buf}}}; // {src, dst}
const std::uint64_t step = dev.transfer_step() + 1ULL;
(void)dev.transfer_async(copies, step); // Starts background DMA copy
dev.wait_transfer_on_gpu(step);         // Next compute launch waits on GPU; CPU keeps going
```
