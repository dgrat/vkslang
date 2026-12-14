# `vkstream`: VRAM Streaming, Caching, and Tiling

See [README](../README.md) for quick examples, [vkrt](vkrt.md) for the underlying GPU runtime, and [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp) for the full runnable walkthrough.

## Scope

`vkstream` is built for datasets and model weights that are larger than GPU VRAM: it streams chunks over PCIe, caches hot blocks in fixed VRAM slots, and splits large tensors into small strips or 2D tiles.
It is **not** a shader library or file/network loader — it expects byte spans or arrays already in host RAM (or `mmap`) and calls your own `vkrt` kernels on each piece.

## Public Types & Helpers Legend

| Type / Helper | Header | What it is & why you use it |
| :--- | :--- | :--- |
| `DmaPipe` | [dma_pipe.hpp](../include/vkstream/dma_pipe.hpp) | Fast 2-buffer uploader. Splits big RAM blocks into 16 MiB chunks so CPU copies and PCIe transfers overlap (skips staging on shared-memory GPUs). |
| `HostStagingPool` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Copies read-only RAM blocks into GPU-friendly pinned memory once, so `StreamCache` can pull them straight into VRAM without extra CPU copies. |
| `StreamCache` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Fixed-size VRAM cache indexed by `UnitId` (`uint32_t`). Loads missing blocks on demand and replaces old ones when full. |
| `StreamCacheConfig`, `EvictionPolicy`, `SlotClass` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Cache settings: choose how full slots are replaced (`Lru` = oldest, `PingPong` = alternating, `Lfu` = least used) and `General` vs `Dedicated` slots. |
| `SlotGuard` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Safety lock for one block: loads it if missing, gives you `.addr()`, and auto-unlocks at `}` so nothing replaces it while your shader runs. |
| `ScopedExpansion` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Temporarily borrows extra free VRAM for more cache slots during a heavy step, then gives that VRAM back at `}`. |
| `CacheStats` | [stream_cache.hpp](../include/vkstream/stream_cache.hpp) | Simple counters from `cache.stats()` (`hits`, `misses`, `bytes_streamed`, `vram_bytes`, slot counts) to check cache efficiency. |
| `HostView<T, Rank>` | [tiled.hpp](../include/vkstream/tiled.hpp) | Lightweight N-D shape wrapper over a flat CPU array (mirrors `vkrt::DeviceView<T, Rank>`) — no copying, just slice math. |
| `compute_strip`, `stream`, `stream_in` | [tiled.hpp](../include/vkstream/tiled.hpp) | Figures out how many outer slices fit your VRAM budget (`compute_strip`), then loops upload → your GPU work → download (`stream` / `stream_in`). |
| `Tile2D`, `upload_tile`, `download_tile` | [tiled.hpp](../include/vkstream/tiled.hpp) | Coordinates and helpers to move rectangular 2D sub-blocks when a matrix is too wide or tall to fit in VRAM. |
| `stream_multi_gpu` | [tiled.hpp](../include/vkstream/tiled.hpp) | Splits a list of work items across 1..N GPUs; each GPU automatically grabs the next free chunk until all work is done. |

## Usage Snippets

Short snippets covering every item in the legend above (for complete programs, see [examples/vkstream_demo/demo.cpp](../examples/vkstream_demo/demo.cpp)).

### 1. Fast Bulk Upload (`DmaPipe`)

A single giant copy leaves the GPU waiting. `DmaPipe` splits big uploads (tens of MiB+) into chunks so the CPU prepares chunk `N+1` while chunk `N` travels over PCIe (timeline steps must strictly increase):

```cpp
vkstream::DmaPipe pipe{dev};
const std::uint64_t steps = pipe.required_steps(host_blob.size(), vram_dst);
const std::uint64_t first = dev.transfer_step() + 1ULL;
const std::uint64_t last  = first + steps - 1ULL;
if (pipe.stream_async(host_blob, vram_dst, first, last)) {
    dev.wait_transfer_on_gpu(last); // Next compute launch waits on GPU; CPU keeps going
}
```

### 2. VRAM Cache (`HostStagingPool`, `StreamCache`, `StreamCacheConfig`, `EvictionPolicy`, `SlotClass`, `SlotGuard`, `ScopedExpansion`, `CacheStats`)

When you have many reusable blocks (like model layers) that do not all fit in VRAM, `StreamCache` keeps hot blocks on the GPU and swaps cold ones in automatically:

```cpp
vkstream::HostStagingPool pinned;
(void)pinned.stage(dev, units, hot_order, host_budget); // Pin hot RAM blocks once for faster copies

vkstream::StreamCache cache;
vkstream::StreamCacheConfig cfg{.policy = vkstream::EvictionPolicy::Lru};
cache.init(dev, units, cfg, &pinned);
(void)cache.add_slab_slots(4u, max_unit_bytes, vkstream::SlotClass::General);
cache.prewarm(hot_order); // Preload hot blocks so the first step isn't cold

{
    vkstream::ScopedExpansion extra{cache, free_vram_budget, max_unit_bytes}; // Extra VRAM, freed at }
    cache.begin_step();
    cache.prefetch(upcoming_ids);        // Start loading next blocks in the background
    vkstream::SlotGuard slot{cache, id}; // Loads on miss, locks slot until }
    use_device_addr(slot.addr());
}
vkstream::CacheStats st = cache.stats(); // Check st.hits, st.misses, st.bytes_streamed
```

### 3. Tensor & Accumulator Striping (`HostView`, `compute_strip`, `stream`, `stream_in`)

When a tensor is bigger than VRAM, process it a few outer slices at a time (`gpu_in` / `gpu_out` only need room for `strip` slices). Use `stream` to download results per strip, or `stream_in` when you accumulate on GPU:

```cpp
vkstream::HostView<const float, 3> in_3d{host_in.data(), slices, rows, cols};
vkstream::HostView<float, 3>       out_3d{host_out.data(), slices, rows, cols};
const std::uint32_t strip = vkstream::compute_strip(in_3d, vram_budget); // How many slices fit
vkrt::Buffer<float> gpu_in  = dev.alloc_device<float>(std::size_t{strip} * in_3d.slice_elems());
vkrt::Buffer<float> gpu_out = dev.alloc_device<float>(std::size_t{strip} * out_3d.slice_elems());

(void)vkstream::stream(in_3d, out_3d, strip, gpu_in, gpu_out,
                       [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept { /* launch kernel */ });
(void)vkstream::stream_in(in_3d, strip, gpu_in,
                          [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept { /* accumulate */ });
```

### 4. 2D Matrix Tiles (`HostView<T, 2>`, `Tile2D`, `upload_tile`, `download_tile`)

When a 2D matrix is too wide or tall for VRAM, cut out one rectangle (`Tile2D`) at a time — `upload_tile` / `download_tile` pack and unpack non-contiguous rows for you:

```cpp
vkstream::HostView<float, 2> host_mat{mat.data(), rows, cols};
vkstream::Tile2D tile{.row_beg = 0, .rows = tile_r, .col_beg = 0, .cols = tile_c};
std::vector<float> scratch; // Reused internally when tile width < matrix width
(void)vkstream::upload_tile<float>(host_mat, tile, gpu_tile, scratch);
// ... run kernel on gpu_tile ...
(void)vkstream::download_tile<float>(gpu_tile, host_mat, tile, scratch);
```

### 5. Multi-GPU Work Sharing (`stream_multi_gpu`)

If the machine has multiple GPUs, pass one per-GPU state struct per device (`gpu_slots`). Each GPU calls `steal` in a loop to grab the next unfinished chunk until `total_items` is done:

```cpp
// gpu_slots: one custom struct per GPU opened via ComputeDevice::create(i)
(void)vkstream::stream_multi_gpu(std::span{gpu_slots}, total_items, /*enable_multi_gpu=*/true,
                                 [&](auto& slot, auto& steal) noexcept -> bool {
    return steal(/*chunk_cap=*/16u, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        return process_range(slot, beg, len);
    });
});
```
