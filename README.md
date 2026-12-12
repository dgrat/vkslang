# `vkslang` — C++23 Vulkan 1.3 Compute Runtime, Streaming & Slang CMake Toolchain

Standalone, domain-agnostic GPU compute toolkit combining:

- **`vkslang::vkrt`** (`<vkrt/*.hpp>`) — CUDA-like C++23 Vulkan 1.3 compute runtime behind a strict Vulkan header firewall (zero `<vulkan/...>` includes in public headers; 64-bit BDA `DevicePtr<T>`, `ScratchArena`, `Batch`, `eval`, `KernelSpec<In, Out>`). See [docs/vkrt.md](docs/vkrt.md).
- **`vkslang::vkstream`** (`<vkstream/*.hpp>`) — Pipelined host-to-VRAM DMA (`DmaPipe`), slabbed VRAM caching (`HostStagingPool`, `StreamCache`, `SlotGuard`, `ScopedExpansion`), and N-D tensor tiling / multi-GPU work-stealing (`tiled.hpp`). See [docs/vkstream.md](docs/vkstream.md).
- **`vkslang::spv_header_gen` + CMake Slang Toolchain** (`cmake/slang.cmake`, `cmake/build_slots.cmake`) — Declarative Slang shader compilation (`add_slang_library`, `add_format`, `add_kernel`), automatic SPIR-V reflection into C++23 `(In, Out)` structs + `KernelSpec` headers, and RAM/core-aware compile slot limiting.

## Requirements

- C++23 compiler (GCC 13+ or Clang 17+), CMake >= 3.26
- Vulkan 1.3 SDK (`Vulkan::Vulkan`)
- `slangc` (Shader Slang) + optional `spirv-opt` / `spirv-val` for compiling Slang shaders
- Optional: OpenMP (accelerates `vkstream::DmaPipe` host staging copies)

## Build & Run Demos

```bash
cmake -B build && cmake --build build -j8
./build/vkrt_demo
./build/vkstream_demo
```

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
find_package(vkslang REQUIRED) # exposes vkslang::vkrt, vkslang::vkstream, vkslang::spv_header_gen + add_slang_library/add_kernel
target_link_libraries(my_app PRIVATE vkslang::vkrt vkslang::vkstream)
```
