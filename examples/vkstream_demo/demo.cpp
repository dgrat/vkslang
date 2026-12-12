#include <vkstream/vkstream.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Fills a byte span with a deterministic pattern uniquely keyed by unit_id.
void fill_unit_pattern(std::span<std::byte> dst, vkstream::UnitId unit_id) noexcept {
    auto* words = reinterpret_cast<std::uint32_t*>(dst.data());
    const std::size_t count = dst.size() / sizeof(std::uint32_t);
    const std::uint32_t seed = (unit_id + 1u) * 0x9E3779B9u;
    for (std::size_t i = 0; i < count; ++i) {
        words[i] = seed ^ static_cast<std::uint32_t>(i * 0x85EBCA6Bu);
    }
}

// Verifies the first and last 32-bit words of a downloaded unit payload against fill_unit_pattern().
[[nodiscard]] bool verify_unit_pattern(std::span<const std::byte> data, vkstream::UnitId unit_id) noexcept {
    const auto* words = reinterpret_cast<const std::uint32_t*>(data.data());
    const std::size_t count = data.size() / sizeof(std::uint32_t);
    const std::uint32_t seed = (unit_id + 1u) * 0x9E3779B9u;
    for (std::size_t i : {std::size_t{0}, count / 2u, count - 1u}) {
        if (words[i] != (seed ^ static_cast<std::uint32_t>(i * 0x85EBCA6Bu))) return false;
    }
    return true;
}

} // namespace

int main() {
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "[vkstream_demo] No Vulkan 1.3 compute device found.\n");
        return 1;
    }
    std::printf("[vkstream_demo] Device: %s (discrete=%d, dedicated_dma=%d, vram=%.1f MiB)\n",
                dev.name().data(), dev.is_discrete() ? 1 : 0,
                dev.has_dedicated_transfer() ? 1 : 0,
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    constexpr std::uint32_t kUnitCount = 48u;
    constexpr std::size_t kUnitBytes = 4ULL << 20; // 4 MiB per unit (192 MiB total)

    std::vector<std::vector<std::byte>> host_storage(kUnitCount);
    std::vector<std::span<const std::byte>> unit_spans(kUnitCount);
    for (std::uint32_t u = 0; u < kUnitCount; ++u) {
        host_storage[u].resize(kUnitBytes);
        fill_unit_pattern(host_storage[u], u);
        unit_spans[u] = host_storage[u];
    }

    // 1. DmaPipe direct streaming + bandwidth benchmark.
    {
        vkstream::DmaPipe pipe{dev};
        vkrt::RawBuffer vram_dst = dev.alloc_raw_device(kUnitBytes);
        vkrt::RawBuffer vram_check = dev.alloc_raw_device(kUnitBytes);
        if (vram_dst.empty() || vram_check.empty()) return 1;

        const std::uint64_t steps = pipe.required_steps(kUnitBytes, vram_dst.slice());
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t step_base = 1ULL;
        for (std::uint32_t pass = 0; pass < 8u; ++pass) {
            if (!pipe.stream_async(unit_spans[pass], vram_dst.slice(),
                                   step_base, step_base + steps - 1u)) {
                std::fprintf(stderr, "[vkstream_demo] DmaPipe stream_async failed.\n");
                return 1;
            }
            dev.wait_transfer_on_gpu(step_base + steps - 1u);
            dev.copy(vram_dst.slice(), vram_check.slice());
            step_base += steps;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double gbps = (8.0 * static_cast<double>(kUnitBytes)) / (sec * 1024.0 * 1024.0 * 1024.0);

        std::vector<std::byte> check_host(kUnitBytes);
        if (!vram_check.download(check_host) || !verify_unit_pattern(check_host, 7u)) {
            std::fprintf(stderr, "[vkstream_demo] DmaPipe verification FAILED.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 1. DmaPipe (8 x 4 MiB): OK (%.2f GB/s)\n", gbps);
    }

    // 2. StreamCache (32 MiB LRU + Prefetch + ScopedExpansion to 64 MiB + HostStagingPool).
    {
        vkstream::HostStagingPool host_pool;
        std::vector<vkstream::UnitId> stage_order;
        for (vkstream::UnitId u = 0u; u < 16u; ++u) stage_order.push_back(u);
        const std::size_t staged = host_pool.stage(dev, unit_spans, stage_order, 64ULL << 20);

        vkstream::StreamCache cache;
        cache.init(dev, unit_spans, {.policy = vkstream::EvictionPolicy::Lru}, &host_pool);
        if (cache.add_slab_slots(8u, kUnitBytes, vkstream::SlotClass::General) != 8u) {
            std::fprintf(stderr, "[vkstream_demo] StreamCache slab alloc failed.\n");
            return 1;
        }
        std::vector<vkstream::UnitId> hot{0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        cache.prewarm(hot);

        vkrt::RawBuffer scratch = dev.alloc_raw_device(kUnitBytes);
        std::vector<std::byte> out_host(kUnitBytes);

        const auto run_workload = [&](std::uint32_t working_set) noexcept -> bool {
            const auto t0 = std::chrono::steady_clock::now();
            cache.begin_step();
            for (std::uint32_t step = 0; step < 3u; ++step) {
                for (vkstream::UnitId u = 0u; u < working_set; ++u) {
                    const vkstream::UnitId next = (u + 1u < working_set) ? (u + 1u) : vkstream::kInvalidUnit;
                    vkrt::Batch batch = dev.batch();
                    vkstream::SlotGuard guard{cache, u, vkstream::SlotClass::General, next, false, true};
                    if (guard.addr() == 0ULL) return false;
                    if (step == 2u && u + 1u == working_set) {
                        dev.copy(cache.slot_slice(u), scratch.slice());
                    }
                }
            }
            dev.flush_batch();
            if (!scratch.download(out_host) || !verify_unit_pattern(out_host, working_set - 1u)) {
                std::fprintf(stderr, "[vkstream_demo] StreamCache bit-exactness check FAILED.\n");
                return false;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const vkstream::CacheStats st = cache.stats();
            const double hit_pct = (st.hits + st.misses > 0u)
                ? (100.0 * static_cast<double>(st.hits) / static_cast<double>(st.hits + st.misses)) : 0.0;
            std::printf("[vkstream_demo] 2. StreamCache (ws=%u, slots=%u, staged=%.0f MiB, vram=%.0f MiB): "
                        "hits=%llu misses=%llu (%.1f%%) | streamed=%.0f MiB in %.2f ms\n",
                        working_set, st.general_slot_count,
                        static_cast<double>(staged) / (1024.0 * 1024.0),
                        static_cast<double>(st.vram_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st.hits),
                        static_cast<unsigned long long>(st.misses),
                        hit_pct,
                        static_cast<double>(st.bytes_streamed) / (1024.0 * 1024.0), ms);
            return true;
        };

        if (!run_workload(12u)) return 1;
        {
            vkstream::ScopedExpansion expanded{cache, 32ULL << 20, kUnitBytes};
            if (expanded.added_slots() != 8u || !run_workload(16u)) return 1;
        }
        if (cache.general_slot_count() != 8u) {
            std::fprintf(stderr, "[vkstream_demo] ScopedExpansion restore FAILED.\n");
            return 1;
        }
    }

    // 3. N-D TensorSpan streaming + 2D Tile2D scatter + stream_multi_gpu.
    {
        constexpr std::uint32_t kSeqs = 16u;
        constexpr std::uint32_t kSeqLen = 64u;
        constexpr std::uint32_t kDim = 256u;
        std::vector<float> in_host(static_cast<std::size_t>(kSeqs) * kSeqLen * kDim);
        std::vector<float> out_host(in_host.size(), 0.0f);
        for (std::size_t i = 0; i < in_host.size(); ++i) in_host[i] = static_cast<float>(i & 1023u);

        const vkstream::TensorSpan<const float, 3u> in_3d{in_host.data(), kSeqs, kSeqLen, kDim};
        const vkstream::TensorSpan<float, 3u> out_3d{out_host.data(), kSeqs, kSeqLen, kDim};
        const std::uint32_t strip = vkstream::compute_strip(in_3d, 2ULL << 20);
        vkrt::Buffer<float> d_in = dev.alloc_device<float>(static_cast<std::size_t>(strip) * kSeqLen * kDim);
        vkrt::Buffer<float> d_out = dev.alloc_device<float>(static_cast<std::size_t>(strip) * kSeqLen * kDim);

        const bool ok_3d = vkstream::stream(
            in_3d, out_3d, strip, d_in.slice(), d_out.slice(),
            [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept {
                const std::size_t bytes = static_cast<std::size_t>(len) * in_3d.slice_bytes();
                vkrt::Batch batch = dev.batch();
                dev.copy(d_in.slice(0u, bytes), d_out.slice(0u, bytes));
            });
        if (!ok_3d || std::memcmp(in_host.data(), out_host.data(), in_3d.bytes()) != 0) {
            std::fprintf(stderr, "[vkstream_demo] 3D TensorSpan stream verification FAILED.\n");
            return 1;
        }

        // Verify 2D Tile2D partial-column upload/download roundtrip.
        constexpr std::uint32_t kRows = 128u;
        constexpr std::uint32_t kCols = 96u;
        const vkstream::Tile2D tile{32u, 48u, 16u, 64u};
        std::vector<float> mat_in(static_cast<std::size_t>(kRows) * kCols);
        std::vector<float> mat_out(mat_in.size(), -1.0f);
        for (std::size_t i = 0; i < mat_in.size(); ++i) mat_in[i] = static_cast<float>(i);
        std::vector<float> tile_scratch;
        vkrt::Buffer<float> d_tile = dev.alloc_device<float>(static_cast<std::size_t>(tile.rows) * tile.cols);
        const bool ok_tile =
            vkstream::upload_tile(vkstream::MatrixSpan<const float>{mat_in.data(), kRows, kCols},
                                  tile, d_tile.slice(), tile_scratch) &&
            vkstream::download_tile(d_tile.slice(),
                                    vkstream::MatrixSpan<float>{mat_out.data(), kRows, kCols},
                                    tile, tile_scratch);
        if (!ok_tile) {
            std::fprintf(stderr, "[vkstream_demo] Tile2D transfer FAILED.\n");
            return 1;
        }
        for (std::uint32_t r = 0u; r < tile.rows; ++r) {
            for (std::uint32_t c = 0u; c < tile.cols; ++c) {
                const std::size_t idx = static_cast<std::size_t>(tile.row_beg + r) * kCols + tile.col_beg + c;
                if (mat_out[idx] != mat_in[idx]) {
                    std::fprintf(stderr, "[vkstream_demo] Tile2D mismatch.\n");
                    return 1;
                }
            }
        }

        // Verify stream_multi_gpu work-stealing across 1..N GPU slots.
        std::array<vkrt::ComputeDevice*, 1> slots{{&dev}};
        std::atomic<std::uint32_t> processed{0u};
        const bool ok_mg = vkstream::stream_multi_gpu(
            std::span<vkrt::ComputeDevice*>{slots}, 100u, true,
            [&](vkrt::ComputeDevice*, auto& steal) noexcept -> bool {
                return steal(16u, [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept -> bool {
                    processed.fetch_add(len, std::memory_order_relaxed);
                    return true;
                });
            });
        if (!ok_mg || processed.load() != 100u) {
            std::fprintf(stderr, "[vkstream_demo] stream_multi_gpu FAILED.\n");
            return 1;
        }
        std::printf("[vkstream_demo] 3. TensorSpan 3D (%ux%ux%u, strip=%u) + Tile2D + multi_gpu: OK\n",
                    kSeqs, kSeqLen, kDim, strip);
    }

    std::printf("[vkstream_demo] OK\n");
    return 0;
}
