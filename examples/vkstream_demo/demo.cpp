// =============================================================================
// vkstream_demo — Simple examples for GPU streaming, VRAM caching, and tiling
//
// Purpose:
//   Shows how to process datasets that are larger than GPU memory (VRAM) without
//   writing manual staging buffers, eviction logic, or chunk loops.
//
// This demo walks through 3 short, independent building blocks:
//   1. DmaPipe:     Stream a large block (32 MiB) from CPU RAM to GPU VRAM in
//                   pipelined chunks so CPU copies and PCIe transfers overlap.
//   2. StreamCache: Keep 8 data blocks in CPU RAM while only renting 4 "parking
//                   spots" (slots) in VRAM — an automatic LRU cache keeps hot
//                   blocks resident and streams cold ones on demand.
//   3. Tiling:      Automatically slice a large 3D tensor into strips that fit
//                   a tiny VRAM budget, stream each strip through the GPU, and
//                   collect the output back into CPU RAM.
// =============================================================================

#include <vkstream/vkstream.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    // Step 0: Open the GPU (same as in vkrt_demo).
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vkstream_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // =========================================================================
    // Example 1: DmaPipe — Fast pipelined upload from CPU RAM to GPU VRAM
    // =========================================================================
    // DmaPipe splits large transfers into 16 MiB chunks and alternates between
    // two staging buffers (Ping/Pong): while chunk 1 flies over PCIe to the GPU,
    // the CPU is already preparing chunk 2.
    {
        constexpr std::size_t kBlobBytes = 32ULL << 20; // 32 MiB

        // Create test data in normal CPU RAM (every byte is set to 42).
        std::vector<std::byte> host_data(kBlobBytes, std::byte{42});

        // Allocate the destination buffer in GPU VRAM.
        vkrt::RawBuffer gpu_dst = dev.alloc_raw_device(kBlobBytes);

        // Create a DMA pipeline for our GPU.
        vkstream::DmaPipe pipe{dev};

        // Ask how many pipeline steps 32 MiB will take (here: 2 chunks of 16 MiB).
        const std::uint64_t steps = pipe.required_steps(kBlobBytes, gpu_dst.slice());

        // Start the pipelined transfer (timeline steps 1 .. steps).
        if (!pipe.stream_async(host_data, gpu_dst.slice(), 1ULL, steps)) {
            std::fprintf(stderr, "Example 1 (DmaPipe) failed.\n");
            return 1;
        }

        // Tell the GPU: "Do not start compute work until transfer step `steps` has
        // finished arriving!" (The CPU does NOT block here.)
        dev.wait_transfer_on_gpu(steps);

        // Quick sanity check: download and verify our 42s actually arrived on the GPU.
        std::vector<std::byte> check(kBlobBytes);
        if (!gpu_dst.download(check) || check.front() != std::byte{42} || check.back() != std::byte{42}) {
            std::fprintf(stderr, "Example 1: data verification failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 1. DmaPipe (32 MiB RAM -> GPU): OK\n");
    }

    // =========================================================================
    // Example 2: StreamCache — Automatic LRU cache when data exceeds VRAM
    // =========================================================================
    // Suppose you have 8 blocks (2 MiB each = 16 MiB) in CPU RAM, but you only
    // want to spend 4 VRAM slots (= 8 MiB) on the GPU.
    // StreamCache manages those 4 "parking spots" automatically:
    //   - Block already in VRAM? -> "Hit" (0 wait, instant 64-bit GPU address!)
    //   - Block not in VRAM?     -> "Miss" (evicts least-recently-used block & streams it in)
    {
        constexpr std::uint32_t kNumBlocks = 8u;
        constexpr std::size_t kBlockBytes  = 2ULL << 20; // 2 MiB per block

        // Create 8 blocks in CPU RAM; block `id` is filled with byte value `id`.
        std::vector<std::vector<std::byte>> ram_blocks(kNumBlocks);
        std::vector<std::span<const std::byte>> block_views(kNumBlocks);
        for (std::uint32_t id = 0; id < kNumBlocks; ++id) {
            ram_blocks[id].assign(kBlockBytes, static_cast<std::byte>(id));
            block_views[id] = ram_blocks[id];
        }

        // Initialize the cache and register where all 8 blocks live in CPU RAM.
        vkstream::StreamCache cache;
        cache.init(dev, block_views, {.policy = vkstream::EvictionPolicy::Lru});

        // Allocate 4 fixed VRAM slots (4 * 2 MiB = 8 MiB VRAM total).
        (void)cache.add_slab_slots(4u, kBlockBytes, vkstream::SlotClass::General);

        // Access pattern: blocks 0..3 are hot (used repeatedly), 4 and 5 are cold.
        const std::vector<vkstream::UnitId> access_order = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1};

        cache.begin_step();
        for (vkstream::UnitId id : access_order) {
            // `SlotGuard` ensures block `id` is in VRAM (streaming it in on a miss)
            // and pins the slot until the end of this loop iteration (`}`).
            vkstream::SlotGuard slot{cache, id};
            if (slot.addr() == 0ULL) {
                std::fprintf(stderr, "Example 2: failed to load block %u.\n", id);
                return 1;
            }
            // In a real app, you would pass `slot.addr()` directly to your GPU shader!
        }

        const vkstream::CacheStats st = cache.stats();
        std::printf("[vkstream_demo] 2. StreamCache (8 blocks, 4 VRAM slots): hits=%llu, misses=%llu -> OK\n",
                    static_cast<unsigned long long>(st.hits),
                    static_cast<unsigned long long>(st.misses));
    }

    // =========================================================================
    // Example 3: Tiling — Stream a 3D tensor through a tiny VRAM budget
    // =========================================================================
    // When a big tensor (here: 16 slices of 64 x 256 floats = 1 MiB) does not fit
    // into our VRAM budget (artificially tiny here: 256 KiB), `vkstream::stream`
    // cuts it into strips along the outer dimension and loops automatically:
    //   For each strip:  1) Upload to GPU  ->  2) Your GPU work  ->  3) Download back
    {
        constexpr std::uint32_t kSlices = 16u; // Outer axis (we slice along this axis)
        constexpr std::uint32_t kRows   = 64u;
        constexpr std::uint32_t kCols   = 256u;
        constexpr std::size_t kTotal    = std::size_t{kSlices} * kRows * kCols;

        // Input and output arrays in normal CPU RAM:
        std::vector<float> host_in(kTotal);
        std::vector<float> host_out(kTotal, 0.0f);
        for (std::size_t i = 0; i < kTotal; ++i) host_in[i] = static_cast<float>(i % 1000u);

        // `TensorSpan` simply attaches a 3D shape (16 x 64 x 256) to our flat vectors.
        vkstream::TensorSpan<const float, 3u> in_3d{host_in.data(), kSlices, kRows, kCols};
        vkstream::TensorSpan<float, 3u>       out_3d{host_out.data(), kSlices, kRows, kCols};

        // Compute how many slices fit into 256 KiB VRAM at once.
        // (1 slice = 64 * 256 * 4 B = 64 KiB -> 256 KiB holds 4 slices per strip.)
        constexpr std::size_t kTinyVramBudget = 256ULL << 10;
        const std::uint32_t strip = vkstream::compute_strip(in_3d, kTinyVramBudget);

        // Allocate ONE small input buffer and ONE small output buffer on the GPU
        // sized for `strip` slices. These two buffers are reused for all 16 slices!
        vkrt::Buffer<float> gpu_in  = dev.alloc_device<float>(std::size_t{strip} * in_3d.slice_elems());
        vkrt::Buffer<float> gpu_out = dev.alloc_device<float>(std::size_t{strip} * out_3d.slice_elems());

        // Stream the entire 3D tensor through the GPU strip by strip:
        const bool ok = vkstream::stream(
            in_3d, out_3d, strip, gpu_in.slice(), gpu_out.slice(),
            [&](std::uint32_t /*start_slice*/, std::uint32_t num_slices) noexcept {
                // This callback runs once per strip on the GPU.
                // Instead of launching a custom shader, we just copy gpu_in -> gpu_out:
                const std::size_t bytes = std::size_t{num_slices} * in_3d.slice_bytes();
                vkrt::Batch batch = dev.batch();
                dev.copy(gpu_in.slice(0u, bytes), gpu_out.slice(0u, bytes));
            });

        if (!ok || std::memcmp(host_in.data(), host_out.data(), in_3d.bytes()) != 0) {
            std::fprintf(stderr, "Example 3 (Tiling) failed.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 3. Tiling (16 slices in %u-slice strips): OK\n", strip);
    }

    std::printf("[vkstream_demo] OK\n");
    return 0;
}
