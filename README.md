# `vkslang`

**CUDA style C++23 GPU compute on Vulkan 1.3 and Slang with zero Vulkan boilerplate.**

`vkslang` lets you write GPU compute shaders in [Slang](https://shader-slang.org/) and run them from clean C++23 on NVIDIA, AMD, and Intel GPUs. You do not need descriptor sets, manual push constant offsets, or `<vulkan/...>` headers in your app code.

## What `vkslang` Does

* **Portable GPU compute:** Run fast compute kernels on any Vulkan 1.3 GPU for ML inference, linear algebra, simulations, or signal processing without CUDA lock in.
* **Type safe shader launches:** Write `0..N` `uniform` structs in Slang up to 160 bytes. At build time, `spv_header_gen` reads the compiled SPIR-V and generates C++23 structs (`<Struct>_t`) with typed `DevicePtr<T>` fields, a named `<Kernel>Args` struct, `static_assert` layout checks, and a ready to use `Kernel` object.
* **Zero overhead hot paths:** Uses typed 64 bit Buffer Device Address (BDA) pointers, `ScratchArena` for instant temporary GPU memory, and RAII `Batch` command recording.
* **Data larger than VRAM:** The `vkstream` library adds pipelined host to GPU DMA, automatic LRU and PingPong VRAM caching, N dimensional tensor tiling, and multi GPU work stealing.

## Quick Example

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
#include <vkrt/vkrt.hpp>
#include "demo_axpby_spv.hpp" // Generated from demo.slang

vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(count);

vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    // io.in() and io.out() return ArenaView<T>, which converts to DevicePtr<T> or Span<T>.
    kDemoAxpby.launch(dev, grid,
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = io.out(out)});

    // Or fill the generated <Kernel>Args struct directly:
    DemoAxpbyArgs args{};
    args.input  = {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = io.out(out)};
    kDemoAxpby.launch(dev, grid, args);
});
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
