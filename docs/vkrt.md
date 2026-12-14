# `vkrt`: C++23 Vulkan 1.3 Compute Runtime

Standalone Vulkan 1.3 compute runtime behind a strict Vulkan header firewall. Public headers never include `<vulkan/vulkan_raii.hpp>`, and the library links only against `Vulkan::Vulkan`.

## Building Blocks

* **`ComputeDevice`** ([device.hpp](../include/vkrt/device.hpp)): Manages the GPU and queues, creates buffers and arenas (`alloc_device<T>`, `alloc_host<T>`, `create_arena`, `default_arena`), runs kernels (`launch`, `launch_indirect`), manages batches (`batch()`, `scoped_batch()`, `scoped_batch(arena)`), and performs transfers (`copy`, `fill`, `transfer_async`).
* **`Buffer<T>` and `BufferSlice`** ([buffer.hpp](../include/vkrt/buffer.hpp)): Move only RAII buffer with typed 64 bit GPU pointers (`DevicePtr<T>` and `DevicePtr<const T>`). Raw `uint64_t` addresses do not implicitly convert to `DevicePtr<T>`. Provides `upload` and `download`, and implicitly converts lvalues to `BufferSlice`, `DevicePtr<T>`, or `slang::Span<T>`.
* **`ScratchArena`, `ArenaScope`, and `ScopedBatch`** ([arena.hpp](../include/vkrt/arena.hpp), [device.hpp](../include/vkrt/device.hpp)): Linear bump allocator (256 byte aligned) inside a VRAM slab. `ArenaView<T>` gives instant temporary allocations with `.slice(off, count)` and implicit conversion to `BufferSlice`, `DevicePtr<T>`, and `slang::Span<T>`. `dev.scoped_batch()` and `dev.scoped_batch(arena)` flush GPU work first and rewind the arena automatically on scope exit.
* **`KernelSpec<Blocks...>` and `slang_abi.hpp`** ([kernel.hpp](../include/vkrt/kernel.hpp), [slang_abi.hpp](../include/vkrt/slang_abi.hpp)): Generated structs from SPIR-V with compile time scalar layout checks (up to 160 bytes), `<Struct>_t` aliases, `<Name>Args` aggregates, workgroup sizes from `[numthreads]`, and typed `kernel.launch(dev, grid, ...)`.
* **`eval` and `Batch`** ([eval.hpp](../include/vkrt/eval.hpp)): Symmetrical RAII `Batch` for fast loops, plus `HostIO` (`io.in(...)` and `io.out(...)`) returning `ArenaView<T>` for simple host to GPU calls.

## Example 1: Generated Kernel Header (`spv_header_gen`)

`spv_header_gen` reads the compiled `.spv` binary at build time (`0..N` `uniform` structs up to 160 bytes). It writes the matching C++ structs with typed `DevicePtr<T>` fields, `<Struct>_t` aliases (`DemoAxpbyIn_t`, `DemoAxpbyOut_t`), the `<Name>Args` aggregate (`DemoAxpbyArgs`), `offsetof` checks, and the kernel object `kDemoAxpby`.

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby_spv.hpp" // Generates DemoAxpbyIn_t, DemoAxpbyOut_t, DemoAxpbyArgs, kDemoAxpby
```

## Example 2: Easy Mode (`vkrt::eval` and `HostIO`)

Use this for prototypes, tests, or simple tools without manual GPU buffers. `io.in(...)` uploads host data and `io.out(...)` reserves output memory and downloads it after the batch finishes. Both return `ArenaView<T>`, which converts directly to both `DevicePtr<T>` (`FloatPtr`) and `slang::Span<T>`.

```cpp
vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();

std::vector<float> a(4096, 1.0f);
std::vector<float> b(4096, 2.0f);
std::vector<float> out(4096, 0.0f);

const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(4096u);
const bool ok = vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    kDemoAxpby.launch(dev, grid,
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = io.out(out)});
});
```

## Example 3: Fast Mode (`ScratchArena` and `ScopedBatch`)

Use this for tight loops with persistent VRAM buffers and zero allocation overhead. All dispatches, `fill`, and `copy` calls share one command buffer. `ScopedBatch` flushes the GPU first and rewinds `tmp` when the scope ends. For async submits, use `Batch::submit_async()` with a separate `ArenaScope`.

```cpp
vkrt::Buffer<float> buf_a = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_b = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_out = dev.alloc_device<float>(count);
(void)buf_a.upload(a);
(void)buf_b.upload(b);

{
    vkrt::ScopedBatch guard = dev.scoped_batch(); // Or dev.scoped_batch(arena) for a custom arena
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // Optional 4 byte fill

    DemoAxpbyArgs args{};
    args.input  = {.a = buf_a, .b = buf_b, .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = tmp};
    kDemoAxpby.launch(dev, grid, args);
    dev.copy(tmp, buf_out); // Full copy via implicit BufferSlice
    // Partial copy using element offset and count:
    // dev.copy(tmp.slice(off_elems, len_elems), buf_out.slice(off_elems, len_elems));
} // GPU flush and arena rewind happen here

std::vector<float> result(count);
(void)buf_out.download(result);
```

## Example 4: Indirect Dispatch and Async Transfer

```cpp
// Indirect dispatch using BufferSlice:
vkrt::Buffer<std::uint32_t> indirect_args = dev.alloc_device<std::uint32_t>(3, /*indirect=*/true);
kMyKernel.launch_indirect(dev, indirect_args, {.src = buf_a}, {.dst = buf_out});

// Async DMA on dedicated transfer queue plus GPU wait:
vkrt::Buffer<float> pinned = dev.alloc_host<float>(count);
const std::array<vkrt::TransferCopy, 1> copies{{{pinned, buf_a}}};
(void)dev.transfer_async(copies, /*timeline_step=*/1ULL);
dev.wait_transfer_on_gpu(1ULL);
```

## Build and Run Demo

```bash
cmake -B build && cmake --build build --target vkrt_demo -j8
./build/vkrt_demo
```
