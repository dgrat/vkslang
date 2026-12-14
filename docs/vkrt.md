# `vkrt`: CUDA-like C++23 Vulkan 1.3 Compute Runtime

Eigenständige, modell-agnostische Vulkan-1.3-Compute-Runtime hinter einer strikten Vulkan-Header-Firewall (kein `<vulkan/vulkan_raii.hpp>` in öffentlichen Headern). Linkt nur gegen `Vulkan::Vulkan`.

## Bausteine

- **`ComputeDevice`** ([device.hpp](device.hpp)): Device-/Queue-Verwaltung, `alloc_device<T>`, `alloc_host<T>`, `create_arena`, `default_arena`, `launch(KernelSpec, ...)`, `launch_indirect`, `batch()`, `scoped_batch()`, `scoped_batch(arena)`, `copy`, `fill`, `transfer_async`.
- **`Buffer<T>` & `BufferSlice`** ([buffer.hpp](buffer.hpp)): Move-only RAII-Buffer mit 64-Bit-BDA (`DevicePtr<T>` / `DevicePtr<const T>`), `upload`/`download`, impliziter Konvertierung nach `BufferSlice`/`slang::Span<T>` (`.span()` / `.slice()`) und opaker `const BufferImpl* impl()` (0 ns Overhead für `copy`/`fill`/`indirect`, kein `friend`, keine BDA-Registry).
- **`ScratchArena`, `ArenaScope` & `ScopedBatch`** ([arena.hpp](arena.hpp), [device.hpp](device.hpp)): Linearer Bump-Suballocator (256-B-Alignment) über einen VRAM-Slab: 0 ns temporäre Allokation (`ArenaView<T>` mit elementbasiertem `.slice(off, count)` & impliziter Konvertierung nach `BufferSlice` / `slang::Span<T>`), automatisches Zurücksetzen am Scope-Ende; `dev.scoped_batch()` (lazy 16-MiB-Default-Arena) bzw. `dev.scoped_batch(arena)` kombiniert `Batch` + `ArenaScope` synchron in fester Reihenfolge.
- **`KernelSpec<Blocks...>`** ([kernel.hpp](kernel.hpp)) & **`slang_abi.hpp`** ([slang_abi.hpp](slang_abi.hpp)): Automatisch aus SPIR-V generierte `0..N` `uniform`-Structs + `consteval` Scalar-Block-Layout (`<= 160 B`), `<Struct>_t`-Type-Aliases, `<Name>Args`-Aggregat mit Shader-Parameternamen, Workgroup-Größe aus `[numthreads]` und typisiertes `kernel.launch(dev, grid, ...)`.
- **`eval` & `Batch`** ([eval.hpp](eval.hpp)): Symmetrischer RAII-`Batch` für den Hotpath + `HostIO` (`io.in(...)` / `io.out_span(...)`) für "Input rein → Result raus".

---

## Beispiel 1: Automatisch generierter Kernel-Header (`spv_header_gen`)

`spv_header_gen` reflektiert beim Shader-Build direkt das kompilierte `.spv`-Binary (`0..N` `uniform`-Structs bis `160 B`) und erzeugt die Slang-Structs samt `<Struct>_t`-Aliases (`DemoAxpbyIn_t`, `DemoAxpbyOut_t`), das benannte Parameter-Aggregat `DemoAxpbyArgs` (`input`, `output`, …), `offsetof`-`static_assert`s sowie das Kernel-Objekt `kDemoAxpby`.

```cpp
#include <vkrt/vkrt.hpp>
#include "demo_axpby_spv.hpp" // generiert: DemoAxpbyIn_t, DemoAxpbyOut_t, DemoAxpbyArgs, kDemoAxpby
```

---

## Beispiel 2: Modus A ("Input rein -> Result raus" mit `vkrt::eval` + `HostIO`)

Für Prototypen, Tests oder Pack-Helfer ohne manuelles Buffer-Management. `vkrt::eval` legt `io.in(...)` und `io.out_span(...)` temporär in der `ScratchArena` an, lädt hoch, dispatcht, lädt zurück und setzt die Arena automatisch zurück.

```cpp
vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();

std::vector<float> a(4096, 1.0f);
std::vector<float> b(4096, 2.0f);
std::vector<float> out(4096, 0.0f);

const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(4096u);
const bool ok = vkrt::eval(dev, [&](vkrt::HostIO& io) noexcept {
    kDemoAxpby.launch(dev, grid,
                      {.a = io.in(a), .b = io.in(b), .alpha_beta = {2.5f, -0.75f}},
                      {.dst = io.out_span(out)});
});
```

---

## Beispiel 3: Modus B (Zero-Overhead Hotpath mit `ScratchArena` + `ScopedBatch`)

Für Decode/Prefill ohne Allokations- oder Sync-Overhead zwischen Kernels: alle Dispatches, `fill` und `copy` laufen in einem Command Buffer; `ScopedBatch` (`dev.scoped_batch()` / `dev.scoped_batch(arena)`) flusht zuerst synchron die GPU und gibt `tmp` danach in 0 ns frei. Für asynchrone Submits (`Batch::submit_async()`) stehen weiterhin getrennte `ArenaScope` + `Batch` zur Verfügung.

```cpp
vkrt::Buffer<float> buf_a = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_b = dev.alloc_device<float>(count);
vkrt::Buffer<float> buf_out = dev.alloc_device<float>(count);
(void)buf_a.upload(a);
(void)buf_b.upload(b);

{
    vkrt::ScopedBatch guard = dev.scoped_batch(); // oder dev.scoped_batch(arena) für eigenes Budget
    vkrt::ArenaView<float> tmp = guard.alloc<float>(count, 0.0f); // optionales 4-B-Fill

    DemoAxpbyArgs args{};
    args.input  = {.a = buf_a.addr(), .b = buf_b.addr(), .alpha_beta = {2.5f, -0.75f}};
    args.output = {.dst = tmp};
    kDemoAxpby.launch(dev, grid, args);
    dev.copy(tmp, buf_out); // Voll-Kopie via implizitem BufferSlice
    // Teil-Kopie (Element-Offset + Länge):
    // dev.copy(tmp.slice(off_elems, len_elems), buf_out.slice(off_elems, len_elems));
} // <- GPU-Flush + Arena-Rewind automatisch

std::vector<float> result(count);
(void)buf_out.download(result);
```

---

## Beispiel 4: Indirekter Dispatch & Async-Transfer

```cpp
// Indirekter Dispatch über BufferSlice (kein roher vk::Buffer nötig):
vkrt::Buffer<std::uint32_t> indirect_args = dev.alloc_device<std::uint32_t>(3, /*indirect=*/true);
kMyKernel.launch_indirect(dev, indirect_args, {.src = buf_a.addr()}, {.dst = buf_out.addr()});

// Async-DMA auf dedizierter Transfer-Queue + GPU-seitiges Warten:
vkrt::Buffer<float> pinned = dev.alloc_host<float>(count);
const std::array<vkrt::TransferCopy, 1> copies{{{pinned, buf_a}}};
(void)dev.transfer_async(copies, /*timeline_step=*/1ULL);
dev.wait_transfer_on_gpu(1ULL);
```

---

## Demo bauen & ausführen

```bash
cmake -B build && cmake --build build --target vkrt_demo -j8
./build/vkrt_demo
```
