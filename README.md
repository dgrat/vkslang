# `vkslang`

**CUDA-like C++23 GPU compute on Vulkan 1.3 and Slang, with zero Vulkan boilerplate.**

`vkslang` lets you write GPU compute shaders in [Slang](https://shader-slang.org/) and launch them from clean C++23 across NVIDIA, AMD, and Intel GPUs. No descriptor sets, no manual push-constant offsets, and no `<vulkan/...>` headers in your application code.

## What is `vkslang` good for?

- **Vendor-neutral GPU compute:** Run high-throughput compute kernels on any Vulkan 1.3 GPU (ML inference, linear algebra, simulations, image/signal processing, custom data pipelines) without being locked into CUDA.
- **Type-safe shader launches:** Write `0..N` `uniform` structs in Slang (up to 160 B). At build time, `spv_header_gen` reflects the compiled SPIR-V into C++23 structs (`<Struct>_t`), a named `<Kernel>Args` aggregate, `static_assert` layout checks, and a ready-to-call `Kernel`.
- **Zero-overhead hot paths:** Uses 64-bit Buffer Device Address (BDA) pointers, `ScratchArena` (0 ns temporary GPU memory), and RAII `Batch` command recording.
- **Datasets larger than VRAM:** Built-in `vkstream` library handles pipelined host-to-GPU DMA, automatic LRU/PingPong VRAM caching, N-D tensor tiling, and multi-GPU work-stealing.

## Quick Taste

**Shader (`demo.slang`):**
```slang
public struct DemoAxpbyIn  { public float* a; public float* b; public float2 alpha_beta; };
public struct DemoAxpbyOut { public Span<float> dst; };

[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID, uint local_id : SV_GroupIndex,
                uniform DemoAxpbyIn input, uniform DemoAxpbyOut output) {
    let i = (group_id.y * 65535u + group_id.x) * 256u + local_id;
    if (i >= output.dst.len) return;
    output.dst.data[i] = input.alpha_beta.x * input.a[i] + input.alpha_beta.y * input.b[i];
}
```

**C++ (`demo.cpp`):**
```cpp
#include <vkrt/eval.hpp>
#include "demo_axpby_spv.hpp" // Auto-generated from demo.slang

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
vkrt::ScratchArena arena = dev.create_arena(1ULL << 20);
const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(count);

vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
    // Style 1 (inline): pass uniform structs directly
    kDemoAxpby.launch(dev, grid,
                      {.a = stager.in(a), .b = stager.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = stager.out_span(out)});

    // Style 2 (dynamic): populate named shader parameters via generated `<Kernel>Args`
    DemoAxpbyArgs args{};
    args.input  = {.a = stager.in(a), .b = stager.in(b), .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = stager.out_span(out)};
    kDemoAxpby.launch(dev, grid, args);
});
```

## Components

| Target | Headers / Files | Purpose | Docs |
| :--- | :--- | :--- | :--- |
| `vkslang::vkrt` | `<vkrt/*.hpp>` | Vulkan 1.3 compute runtime (`ComputeDevice`, `Buffer<T>`, `ScratchArena`, `Batch`, `eval`) behind a strict Vulkan header firewall | [docs/vkrt.md](docs/vkrt.md) |
| `vkslang::vkstream` | `<vkstream/*.hpp>` | Pipelined DMA (`DmaPipe`), slabbed VRAM cache (`StreamCache`, `HostStagingPool`, `SlotGuard`), and N-D tiling / multi-GPU (`tiled.hpp`) | [docs/vkstream.md](docs/vkstream.md) |
| `vkslang::spv_header_gen` + CMake | `cmake/slang.cmake`, `cmake/build_slots.cmake` | Declarative Slang builds (`add_slang_library`, `add_format`, `add_kernel`), SPIR-V reflection into C++23 headers, and RAM-aware compile slot caps | [examples/vkrt_demo](examples/vkrt_demo) |

## Requirements

- C++23 compiler (GCC 13+ or Clang 17+) and CMake >= 3.26
- Vulkan 1.3 SDK (`Vulkan::Vulkan`)
- `slangc` (Shader Slang) + optional `spirv-opt` / `spirv-val`
- Optional: OpenMP (speeds up `vkstream::DmaPipe` host staging copies)

## Build & Run Demos

```bash
cmake -B build && cmake --build build -j8
./build/vkrt_demo
./build/vkstream_demo
```

See [examples/vkrt_demo/demo.cpp](examples/vkrt_demo/demo.cpp) and [examples/vkstream_demo/demo.cpp](examples/vkstream_demo/demo.cpp) for commented, beginner-friendly walkthroughs.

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
