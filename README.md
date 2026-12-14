# `vkslang`

**CUDA style C++23 GPU compute on Vulkan 1.3 and Slang with zero Vulkan boilerplate.**

`vkslang` lets you write GPU compute shaders in [Slang](https://shader-slang.org/) and run them from clean C++23 on NVIDIA, AMD, and Intel GPUs. You do not need descriptor sets, manual push constant offsets, or `<vulkan/...>` headers in your app code.

**Documentation:**
* [`vkrt`](docs/vkrt.md) — Scope, public type legend, and advanced compute/DMA snippets ([full demo](examples/vkrt_demo/demo.cpp))
* [`vkstream`](docs/vkstream.md) — Scope, public type legend, and streaming/tiling snippets ([full demo](examples/vkstream_demo/demo.cpp))

## What `vkslang` Does

* **Portable GPU compute:** Run fast compute shaders on NVIDIA, AMD, and Intel Vulkan 1.3 GPUs (ML inference, linear algebra, simulations, signal processing) without CUDA lock-in.
* **Type-safe shader launches:** Write `0..N` `uniform` structs in Slang (up to 160 bytes). At build time, `spv_header_gen` reads the compiled shader and generates matching C++23 structs (`<Struct>_t`), a `<Kernel>Args` struct, layout checks, and a ready-to-use `Kernel` object.
* **Fast hot paths:** Uses 64-bit GPU pointers directly, `ScratchArena` for instant temporary GPU memory, and `Batch` to send many GPU commands in one go.
* **Data larger than VRAM:** `vkstream` adds background CPU-to-GPU streaming, automatic VRAM caching (LRU / PingPong / LFU), tensor tiling, and multi-GPU work sharing.

## Quick Examples

**1. Shader (`demo.slang`) + Easy Mode (`vkrt::eval`):** best for quick tests — automatically uploads CPU vectors and downloads the result:
```slang
public struct DemoAxpbyIn  { public float* a; public float* b; public float2 alpha_beta; };
public struct DemoAxpbyOut { public DeviceView<float> dst; };

[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID, uint local_id : SV_GroupIndex,
                uniform DemoAxpbyIn input, uniform DemoAxpbyOut output) {
    let i = (group_id.y * 65535u + group_id.x) * 256u + local_id;
    if (i >= output.dst.shape[0]) return;
    output.dst.data[i] = input.alpha_beta.x * input.a[i] + input.alpha_beta.y * input.b[i];
}
```

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby_spv.hpp" // Generated from demo.slang (DemoAxpbyArgs, kDemoAxpby, ...)

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(count); // Enough thread groups for `count` items

vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    // io.in() uploads CPU data; io.out() reserves GPU output and downloads it when done.
    kDemoAxpby.launch(dev, grid,
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = io.out(out)});
});
```

**2. Fast Mode (`vkrt::Buffer<T>` + `vkrt::ScopedBatch`):** keep data on the GPU across many runs and reuse instant scratch memory ([full demo](examples/vkrt_demo/demo.cpp)):

```cpp
vkrt::Buffer<float> gpu_a = dev.alloc_device<float>(count);
vkrt::Buffer<float> gpu_b = dev.alloc_device<float>(count);
vkrt::Buffer<float> gpu_out = dev.alloc_device<float>(count);
(void)gpu_a.upload(a);
(void)gpu_b.upload(b);

{
    vkrt::ScopedBatch guard = dev.scoped_batch();
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // Instant temporary GPU array

    DemoAxpbyArgs args{};
    args.input  = {.a = gpu_a, .b = gpu_b, .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = tmp};
    kDemoAxpby.launch(dev, grid, args);
    dev.copy(tmp, gpu_out);
} // Runs the batch, waits for the GPU, and frees `tmp` in 0 ns
```

**3. Data Larger Than VRAM (`vkstream::StreamCache` + `SlotGuard`):** keep 8 blocks in CPU RAM and automatically swap them through 4 VRAM cache slots ([full demo](examples/vkstream_demo/demo.cpp)):

```cpp
#include <vkstream/vkstream.hpp>

vkstream::StreamCache cache;
cache.init(dev, block_views, {.policy = vkstream::EvictionPolicy::Lru}); // Keep recently used blocks
(void)cache.add_slab_slots(4u, block_bytes, vkstream::SlotClass::General);

cache.begin_step();
for (vkstream::UnitId id : access_order) {
    // Loads block `id` into VRAM if missing, and locks its slot until `}`
    vkstream::SlotGuard slot{cache, id};
    use_device_ptr(slot.ptr<float>()); // Typed 64-bit GPU pointer for your shader
}
```

## Components

| Target | Headers / Files | Purpose | Docs |
| :--- | :--- | :--- | :--- |
| `vkslang::vkrt` | `<vkrt/*.hpp>` | Vulkan 1.3 compute runtime (`ComputeDevice`, `Buffer<T>`, `ScratchArena`, `Batch`, `eval`) behind a strict Vulkan header firewall | [docs/vkrt.md](docs/vkrt.md) |
| `vkslang::vkstream` | `<vkstream/*.hpp>` | Pipelined DMA (`DmaPipe`), slabbed VRAM cache (`StreamCache`, `HostStagingPool`, `SlotGuard`), and tensor tiling (`tiled.hpp`) | [docs/vkstream.md](docs/vkstream.md) |
| `vkslang::spv_header_gen` + CMake | `cmake/slang.cmake`, `cmake/build_slots.cmake` | Declarative Slang builds (`add_slang_library`, `add_format`, `add_kernel`), SPIR-V reflection into C++23 headers, and RAM aware build job limits | [examples/vkrt_demo](examples/vkrt_demo) |

## Requirements

* C++23 compiler (GCC 13+ or Clang 17+) and CMake 3.26 or newer
* Vulkan 1.3 SDK (`Vulkan::Vulkan`)
* `slangc` (Shader Slang) plus optional `spirv-opt` and `spirv-val`
* Optional: OpenMP (speeds up `vkstream::DmaPipe` host copies)

## Build and Run Demos

```bash
cmake -B build && cmake --build build -j8
./build/vkrt_demo
./build/vkstream_demo
```

See [examples/vkrt_demo/demo.cpp](examples/vkrt_demo/demo.cpp) and [examples/vkstream_demo/demo.cpp](examples/vkstream_demo/demo.cpp) for full walkthroughs.

## Integration

### Git Submodule (`add_subdirectory`)

```cmake
add_subdirectory(third_party/vkslang)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vkslang/cmake")
include(build_slots)
include(slang)

add_slang_library(my_shaders ROOT "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
add_kernel(my_shaders my_entry)

target_link_libraries(my_app PRIVATE vkslang::vkrt vkslang::vkstream my_shaders)
```

### Installed Package (`find_package`)

```bash
cmake --install build --prefix /usr/local
```

```cmake
find_package(vkslang REQUIRED) # provides vkslang::vkrt, vkslang::vkstream, vkslang::spv_header_gen, and Slang CMake helpers
target_link_libraries(my_app PRIVATE vkslang::vkrt vkslang::vkstream)
```

## License

MIT. See [LICENSE](LICENSE).
