# `vkrt`: CUDA-like C++23 Vulkan 1.3 Compute Runtime

Eigenständige, modell-agnostische Vulkan-1.3-Compute-Runtime hinter einer strikten Vulkan-Header-Firewall (kein `<vulkan/vulkan_raii.hpp>` in öffentlichen Headern). Linkt nur gegen `Vulkan::Vulkan`.

## Bausteine

- **`ComputeDevice`** ([device.hpp](device.hpp)): Device-/Queue-Verwaltung, `alloc_device<T>`, `alloc_host<T>`, `create_arena`, `launch(KernelSpec, ...)`, `launch_indirect`, `batch()`, `copy`, `fill`, `transfer_async`.
- **`Buffer<T>` & `BufferSlice`** ([buffer.hpp](buffer.hpp)): Move-only RAII-Buffer mit 64-Bit-BDA (`DevicePtr<T>` / `DevicePtr<const T>`), `upload`/`download` und opaker `const BufferImpl* impl()` (0 ns Overhead für `copy`/`fill`/`indirect`, kein `friend`, keine BDA-Registry).
- **`ScratchArena` & `ArenaScope`** ([arena.hpp](arena.hpp)): Linearer Bump-Suballocator (256-B-Alignment) über einen VRAM-Slab: 0 ns temporäre Allokation, automatisches Zurücksetzen am Scope-Ende.
- **`KernelSpec<Blocks...>`** ([kernel.hpp](kernel.hpp)) & **`slang_abi.hpp`** ([slang_abi.hpp](slang_abi.hpp)): Automatisch aus SPIR-V generierte `0..N` `uniform`-Structs + `consteval` Scalar-Block-Layout (`<= 160 B`), `<Struct>_t`-Type-Aliases, `<Name>Args`-Aggregat mit Shader-Parameternamen, Workgroup-Größe aus `[numthreads]` und typisiertes `kernel.launch(dev, grid, ...)`.
- **`eval` & `Batch`** ([eval.hpp](eval.hpp)): Symmetrischer RAII-`Batch` für den Hotpath + `ArenaStager` (`stager.in(...)` / `stager.out_span(...)`) für "Input rein → Result raus".

---

## Beispiel 1: Automatisch generierter Kernel-Header (`spv_header_gen`)

`spv_header_gen` reflektiert beim Shader-Build direkt das kompilierte `.spv`-Binary (`0..N` `uniform`-Structs bis `160 B`) und erzeugt die Slang-Structs samt `<Struct>_t`-Aliases (`DemoAxpbyIn_t`, `DemoAxpbyOut_t`), das benannte Parameter-Aggregat `DemoAxpbyArgs` (`input`, `output`, …), `offsetof`-`static_assert`s sowie das Kernel-Objekt `kDemoAxpby`.

```cpp
#include <vkrt/eval.hpp>
#include "demo_axpby_spv.hpp" // generiert: DemoAxpbyIn_t, DemoAxpbyOut_t, DemoAxpbyArgs, kDemoAxpby
```

---

## Beispiel 2: Modus A ("Input rein -> Result raus" mit `vkrt::eval` + `ArenaStager`)

Für Prototypen, Tests oder Pack-Helfer ohne manuelles Buffer-Management. `vkrt::eval` legt `stager.in(...)` und `stager.out_span(...)` temporär in der `ScratchArena` an, lädt hoch, dispatcht, lädt zurück und setzt die Arena automatisch zurück.

```cpp
vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
vkrt::ScratchArena arena = dev.create_arena(4ULL << 20);

std::vector<float> a(4096, 1.0f);
std::vector<float> b(4096, 2.0f);
std::vector<float> out(4096, 0.0f);

const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(4096u);
const bool ok = vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
    kDemoAxpby.launch(dev, grid,
                      {.a = stager.in(a), .b = stager.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = stager.out_span(out)});
});
```

---

## Beispiel 3: Modus B (Zero-Overhead Hotpath mit `ScratchArena` + `Batch`)

Für Decode/Prefill ohne Allokations- oder Sync-Overhead zwischen Kernels: alle Dispatches, `fill` und `copy` laufen in einem Command Buffer; `ArenaScope` gibt temporäre Zwischenpuffer in 0 ns frei.

```cpp
vkrt::Buffer<float> buf_a = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_b = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_out = dev.alloc_device<float>(count);
(void)buf_a.upload(a);
(void)buf_b.upload(b);

{
    vkrt::ArenaScope scope = arena.scope();
    vkrt::ArenaView<float> tmp = scope.alloc<float>(count);

    vkrt::Batch batch = dev.batch(); // begin_batch() ... flush_batch() im Destruktor
    dev.fill(tmp.slice, 0u);
    DemoAxpbyArgs args{};
    args.input  = {.a = buf_a.addr(), .b = buf_b.addr(), .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = {tmp.slice.addr, count}};
    kDemoAxpby.launch(dev, grid, args);
    dev.copy(tmp.slice, buf_out.slice());
} // <- GPU-Flush + Arena-Rewind automatisch

std::vector<float> result(count);
(void)buf_out.download(result);
```

---

## Beispiel 4: Indirekter Dispatch & Async-Transfer

```cpp
// Indirekter Dispatch über BufferSlice (kein roher vk::Buffer nötig):
vkrt::Buffer<std::uint32_t> indirect_args = dev.alloc_device<std::uint32_t>(3, /*indirect=*/true);
kMyKernel.launch_indirect(dev, indirect_args.slice(), {.src = buf_a.addr()}, {.dst = buf_out.addr()});

// Async-DMA auf dedizierter Transfer-Queue + GPU-seitiges Warten:
vkrt::Buffer<float> pinned = dev.alloc_host<float>(count);
const std::array<vkrt::TransferCopy, 1> copies{{{pinned.slice(), buf_a.slice()}}};
(void)dev.transfer_async(copies, /*timeline_step=*/1ULL);
dev.wait_transfer_on_gpu(1ULL);
```

---

## Demo bauen & ausführen

```bash
cmake -B build && cmake --build build --target vkrt_demo -j8
./build/vkrt_demo
```
