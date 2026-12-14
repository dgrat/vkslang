# `vkstream`: C++23 VRAM Streaming and Tiling over `vkrt`

Standalone streaming, caching, and tiling layer over `vkrt`. It links only against `vkrt` with no application or Vulkan header dependencies.

## Why `vkstream` Exists

* **Data larger than VRAM:** Large models or datasets often do not fit into GPU memory at once, so chunks must stream from host RAM or mapped files.
* **Single copies slow down PCIe:** Single threaded `memcpy` can lag behind PCIe speed, and stopping the GPU for each transfer wastes compute time.
* **Reusable streaming helpers:** Instead of writing chunk math, staging buffers, and cache eviction logic in every app, `vkstream` provides these tools in one place.

## How It Works

1. **Pipelined DMA (`DmaPipe`):** Splits large blobs into 16 MiB chunks and alternates between two staging buffers using parallel host copies and the GPU transfer queue. While chunk 1 moves over PCIe, the CPU prepares chunk 2. On unified memory or ReBAR GPUs, staging copies are skipped.
2. **VRAM Cache (`HostStagingPool` and `StreamCache`):**
   * `HostStagingPool` packs frequently used blocks (`UnitId`) into 64 byte aligned pinned host slabs so the GPU can DMA them directly without CPU `memcpy`.
   * `StreamCache` manages fixed VRAM slots (`Lru`, `PingPong`, or `Lfu` eviction). Hits return the 64 bit GPU address right away. Misses start an async transfer and make the GPU wait on a timeline semaphore.
   * `prefetch(...)` and `SlotGuard(..., next)` overlap the next transfer with active GPU work. `ScopedExpansion` temporarily borrows free VRAM for extra slots and frees them when the scope ends.
3. **Automatic Striping (`tiled.hpp`):** When a tensor does not fit in VRAM, `compute_strip` calculates how many outer slices fit inside a memory budget. `stream` uploads, runs your compute callback, and downloads strip by strip. `Tile2D` handles 2D submatrices, and `stream_multi_gpu` splits work across multiple GPUs using work stealing.

## Building Blocks

* **`DmaPipe`** ([dma_pipe.hpp](../include/vkstream/dma_pipe.hpp)): Pipelined 2 slot PingPong DMA (16 MiB chunks, parallel `memcpy`, and `transfer_async` via timeline semaphores) plus a fast path for unified memory.
* **`HostStagingPool`** ([stream_cache.hpp](../include/vkstream/stream_cache.hpp)): Packs host blobs 64 byte aligned into pinned `HOST_CACHED` slabs up to 1 GiB for zero copy DMA.
* **`StreamCache`, `SlotGuard`, and `ScopedExpansion`** ([stream_cache.hpp](../include/vkstream/stream_cache.hpp)): Slabbed VRAM cache with O(1) `UnitId` lookup, `Lru`, `PingPong`, and `Lfu` eviction, async prefetch, lazy batch submit, and temporary RAII pool growth.
* **`tiled.hpp`** ([tiled.hpp](../include/vkstream/tiled.hpp)): N dimensional `TensorSpan<T, Rank>` (including `MatrixSpan<T>`), `compute_strip`, `stream`, `stream_in`, `Tile2D` (`upload_tile` and `download_tile`), and `stream_multi_gpu`.

## Example 1: Pipelined Host to VRAM DMA (`DmaPipe`)

```cpp
// 1. Open GPU and create a DMA pipe with 2 ping pong staging buffers.
vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
vkstream::DmaPipe pipe{dev};

// 2. Allocate host data and destination VRAM buffer.
std::vector<std::byte> host_blob(64ULL << 20); // 64 MiB in RAM
vkrt::RawBuffer vram_dst = dev.alloc_raw_device(host_blob.size());

// 3. Query how many 16 MiB steps are needed (4 for 64 MiB, 1 on UMA).
//    vram_dst converts implicitly to BufferSlice.
const std::uint64_t steps = pipe.required_steps(host_blob.size(), vram_dst);

// 4. Start pipelined transfer using timeline steps 1..steps.
if (pipe.stream_async(host_blob, vram_dst, 1ULL, steps)) {
    // 5. Make the GPU wait for transfer step without blocking the CPU.
    dev.wait_transfer_on_gpu(steps);
}
```

## Example 2: `StreamCache`, `SlotGuard`, and `ScopedExpansion`

```cpp
// 1. Initialize cache with host unit spans and eviction policy.
vkstream::StreamCache cache;
cache.init(dev, unit_spans, {.policy = vkstream::EvictionPolicy::Lru});

// 2. Add 16 fixed VRAM slots sized for the largest unit.
(void)cache.add_slab_slots(16u, max_unit_bytes, vkstream::SlotClass::General);

// 3. Optionally prewarm hot units so the cache does not start cold.
cache.prewarm(hot_unit_ids);

{
    // 4. Borrow free VRAM for extra slots; freed automatically at scope exit.
    vkstream::ScopedExpansion extra{cache, free_extra_vram, max_unit_bytes};

    // 5. Begin step and prefetch upcoming units asynchronously.
    cache.begin_step();
    cache.prefetch(upcoming_unit_ids);

    for (vkstream::UnitId id : active_units) {
        // 6. Acquire block id:
        //    Hit: returns 64 bit GPU address immediately.
        //    Miss: uploads and makes the GPU wait on the transfer semaphore.
        vkstream::SlotGuard slot{cache, id};
        use_device_addr(slot.addr());
    }
} // ScopedExpansion frees temporary slots here
```

## Example 3: Tensor Tiling (`TensorSpan`, `stream`, `Tile2D`, and `stream_multi_gpu`)

```cpp
// 1. Describe tensors in host RAM (rank deduced from argument count, here 3D).
vkstream::TensorSpan<const float, 3> in_3d{host_in.data(), num_seqs, seq_len, dim};
vkstream::TensorSpan<float, 3>       out_3d{host_out.data(), num_seqs, seq_len, dim};

// 2. Compute how many outer slices fit inside vram_budget.
const std::uint32_t strip = vkstream::compute_strip(in_3d, vram_budget);

// 3. Allocate one reusable input and output strip buffer in VRAM.
vkrt::Buffer<float> d_in  = dev.alloc_device<float>(std::size_t{strip} * in_3d.slice_elems());
vkrt::Buffer<float> d_out = dev.alloc_device<float>(std::size_t{strip} * out_3d.slice_elems());

// 4. Stream the full 3D tensor strip by strip: upload, compute, then download.
const bool ok = vkstream::stream(
    in_3d, out_3d, strip, d_in, d_out,
    [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept {
        const std::size_t elems = std::size_t{len} * in_3d.slice_elems();
        vkrt::Batch batch = dev.batch();
        dev.copy(d_in.slice(0, elems), d_out.slice(0, elems));
    });
```

## Build and Run Demo

```bash
cmake -B build && cmake --build build --target vkstream_demo -j8
./build/vkstream_demo
```
