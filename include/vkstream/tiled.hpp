#pragma once

#include <vkrt/buffer.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

namespace vkstream {

// Lightweight non-owning N-dimensional row-major host view (mirrors vkrt::DeviceView<T, Rank>).
template <typename T, std::size_t Rank = 1u>
    requires (Rank >= 1u)
struct HostView {
    T* data = nullptr;
    std::array<std::uint32_t, Rank> shape{};

    constexpr HostView() noexcept = default;

    // Constructs an N-D host view from a base pointer and Rank dimension extents.
    template <std::convertible_to<std::uint32_t>... Dims>
        requires (sizeof...(Dims) == Rank)
    constexpr HostView(T* ptr, Dims... dims) noexcept
        : data(ptr), shape{static_cast<std::uint32_t>(dims)...} {}

    // Allows implicit widening from HostView<T, Rank> to HostView<const T, Rank>.
    constexpr operator HostView<const T, Rank>() const noexcept
        requires (!std::is_const_v<T>)
    {
        HostView<const T, Rank> out{};
        out.data = data;
        out.shape = shape;
        return out;
    }

    [[nodiscard]] constexpr std::uint32_t extent(std::size_t axis) const noexcept { return shape[axis]; }
    [[nodiscard]] constexpr std::uint32_t outer() const noexcept { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t len() const noexcept requires (Rank == 1u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t rows() const noexcept requires (Rank == 2u) { return shape[0]; }
    [[nodiscard]] constexpr std::uint32_t cols() const noexcept requires (Rank == 2u) { return shape[1]; }

    // Returns the number of elements in one outer (Dim 0) slice.
    [[nodiscard]] constexpr std::size_t slice_elems() const noexcept {
        std::size_t n = 1u;
        for (std::size_t axis = 1u; axis < Rank; ++axis) n *= shape[axis];
        return n;
    }

    // Returns the byte size of one outer (Dim 0) slice.
    [[nodiscard]] constexpr std::size_t slice_bytes() const noexcept {
        return slice_elems() * sizeof(T);
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return static_cast<std::size_t>(shape[0]) * slice_elems();
    }

    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return size() * sizeof(T); }
    [[nodiscard]] constexpr bool empty() const noexcept { return data == nullptr || size() == 0u; }
    [[nodiscard]] constexpr std::span<T> as_span() const noexcept { return {data, size()}; }

    // Returns a contiguous span over outer slices [first, first + count) along Dim 0.
    [[nodiscard]] constexpr std::span<T> slices(std::uint32_t first, std::uint32_t count) const noexcept {
        assert(first <= shape[0] && count <= shape[0] - first && "HostView::slices out of bounds");
        const std::size_t stride = slice_elems();
        return {data + static_cast<std::size_t>(first) * stride, static_cast<std::size_t>(count) * stride};
    }

    // Returns a narrowed HostView over outer slices [first, first + count) along Dim 0.
    [[nodiscard]] constexpr HostView sub(std::uint32_t first, std::uint32_t count) const noexcept {
        assert(first <= shape[0] && count <= shape[0] - first && "HostView::sub out of bounds");
        HostView out = *this;
        out.data = data + static_cast<std::size_t>(first) * slice_elems();
        out.shape[0] = count;
        return out;
    }

    // Adapts any external 2D view exposing .data, .rows, .cols members.
    template <typename View>
        requires (Rank == 2u)
    [[nodiscard]] static constexpr HostView from_matrix(const View& view) noexcept {
        return {view.data, view.rows, view.cols};
    }
};

template <typename T, std::convertible_to<std::uint32_t>... Dims>
HostView(T*, Dims...) -> HostView<T, sizeof...(Dims)>;

// Iterates [0, total) in chunk-sized intervals invoking fn(beg, len).
template <typename Fn>
void for_chunks(std::uint32_t total, std::uint32_t chunk, Fn&& fn) noexcept {
    assert(chunk > 0u && "for_chunks requires positive chunk size");
    for (std::uint32_t beg = 0u; beg < total; beg += chunk) {
        fn(beg, std::min(chunk, total - beg));
    }
}

// Computes an aligned outer-slice strip size bounded by vram_budget (at least min(total, align)).
[[nodiscard]] constexpr std::uint32_t compute_strip(std::uint32_t total,
                                                    std::size_t bytes_per_slice,
                                                    std::size_t vram_budget,
                                                    std::uint32_t align = 1u) noexcept {
    if (total == 0u) return 0u;
    const std::uint32_t step = (align > 0u) ? align : 1u;
    const std::size_t block_bytes = std::max<std::size_t>(1u, bytes_per_slice) * step;
    const std::size_t blocks = std::max<std::size_t>(1u, vram_budget / block_bytes);
    return std::min<std::uint32_t>(total, static_cast<std::uint32_t>(blocks * step));
}

// Convenience overload deriving total and bytes_per_slice directly from an N-D HostView.
template <typename T, std::size_t Rank>
[[nodiscard]] constexpr std::uint32_t compute_strip(HostView<T, Rank> view,
                                                    std::size_t vram_budget,
                                                    std::uint32_t align = 1u) noexcept {
    return compute_strip(view.outer(), view.slice_bytes(), vram_budget, align);
}

// Streams Dim-0 slices of host_in in strip chunks through in_gpu -> compute(beg, len) -> out_gpu -> host_out.
template <typename TIn, std::size_t RankIn, typename TOut, std::size_t RankOut, typename ComputeFn>
[[nodiscard]] bool stream(HostView<const TIn, RankIn> host_in,
                          HostView<TOut, RankOut> host_out,
                          std::uint32_t strip,
                          vkrt::BufferSlice in_gpu,
                          vkrt::BufferSlice out_gpu,
                          ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    assert(host_in.outer() == host_out.outer() && "stream outer dimension mismatch");
    bool ok = true;
    for_chunks(host_in.outer(), strip, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        if (!ok) return;
        if (!in_gpu.upload(host_in.slices(beg, len))) {
            ok = false;
            return;
        }
        if constexpr (std::is_same_v<std::invoke_result_t<ComputeFn, std::uint32_t, std::uint32_t>, bool>) {
            if (!compute(beg, len)) {
                ok = false;
                return;
            }
        } else {
            compute(beg, len);
        }
        if (!out_gpu.download(host_out.slices(beg, len))) ok = false;
    });
    return ok;
}

// Upload-only variant of stream() for GPU accumulators (e.g. Grams, histograms) downloaded once at the end.
template <typename TIn, std::size_t Rank, typename ComputeFn>
[[nodiscard]] bool stream_in(HostView<const TIn, Rank> host_in,
                             std::uint32_t strip,
                             vkrt::BufferSlice in_gpu,
                             ComputeFn&& compute) noexcept {
    if (host_in.empty()) return true;
    bool ok = true;
    for_chunks(host_in.outer(), strip, [&](std::uint32_t beg, std::uint32_t len) noexcept {
        if (!ok) return;
        if (!in_gpu.upload(host_in.slices(beg, len))) {
            ok = false;
            return;
        }
        if constexpr (std::is_same_v<std::invoke_result_t<ComputeFn, std::uint32_t, std::uint32_t>, bool>) {
            if (!compute(beg, len)) ok = false;
        } else {
            compute(beg, len);
        }
    });
    return ok;
}

// Rectangular 2D submatrix coordinates for upload_tile / download_tile.
struct Tile2D {
    std::uint32_t row_beg = 0u;
    std::uint32_t rows = 0u;
    std::uint32_t col_beg = 0u;
    std::uint32_t cols = 0u;
};

// Uploads a 2D submatrix tile to gpu (zero-copy when full width, otherwise packs via scratch).
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] bool upload_tile(HostView<const T, 2u> host,
                               Tile2D tile,
                               vkrt::BufferSlice gpu,
                               std::vector<T>& scratch) noexcept {
    assert(tile.row_beg <= host.rows() && tile.rows <= host.rows() - tile.row_beg &&
           tile.col_beg <= host.cols() && tile.cols <= host.cols() - tile.col_beg && "upload_tile out of bounds");
    if (tile.rows == 0u || tile.cols == 0u) return true;
    if (tile.col_beg == 0u && tile.cols == host.cols()) {
        return gpu.upload(host.slices(tile.row_beg, tile.rows));
    }
    const std::size_t elems = static_cast<std::size_t>(tile.rows) * tile.cols;
    if (scratch.size() < elems) scratch.resize(elems);
    for (std::uint32_t r = 0u; r < tile.rows; ++r) {
        std::memcpy(scratch.data() + static_cast<std::size_t>(r) * tile.cols,
                    host.data + static_cast<std::size_t>(tile.row_beg + r) * host.cols() + tile.col_beg,
                    static_cast<std::size_t>(tile.cols) * sizeof(T));
    }
    return gpu.upload(std::span<const T>{scratch.data(), elems});
}

// Downloads a packed 2D tile from gpu into host[tile] (zero-copy when full width, otherwise scatters rows).
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] bool download_tile(vkrt::BufferSlice gpu,
                                 HostView<T, 2u> host,
                                 Tile2D tile,
                                 std::vector<T>& scratch) noexcept {
    assert(tile.row_beg <= host.rows() && tile.rows <= host.rows() - tile.row_beg &&
           tile.col_beg <= host.cols() && tile.cols <= host.cols() - tile.col_beg && "download_tile out of bounds");
    if (tile.rows == 0u || tile.cols == 0u) return true;
    if (tile.col_beg == 0u && tile.cols == host.cols()) {
        return gpu.download(host.slices(tile.row_beg, tile.rows));
    }
    const std::size_t elems = static_cast<std::size_t>(tile.rows) * tile.cols;
    if (scratch.size() < elems) scratch.resize(elems);
    const std::span<T> dst_span{scratch.data(), elems};
    if (!gpu.download(dst_span)) return false;
    for (std::uint32_t r = 0u; r < tile.rows; ++r) {
        std::memcpy(host.data + static_cast<std::size_t>(tile.row_beg + r) * host.cols() + tile.col_beg,
                    scratch.data() + static_cast<std::size_t>(r) * tile.cols,
                    static_cast<std::size_t>(tile.cols) * sizeof(T));
    }
    return true;
}

// Runs worker(slot, steal) across 1..N GPU slots with atomic work-stealing and automatic failure propagation.
template <typename Slot, typename WorkerFn>
[[nodiscard]] bool stream_multi_gpu(std::span<Slot> slots,
                                    std::uint32_t total_items,
                                    bool enable_multi_gpu,
                                    WorkerFn&& worker) noexcept {
    if (slots.empty() || total_items == 0u) return true;
    std::atomic<std::uint32_t> next_item{0u};
    std::atomic<bool> all_ok{true};

    auto run_slot = [&](Slot& slot) noexcept {
        auto steal = [&](std::uint32_t chunk_cap, auto&& on_chunk) noexcept -> bool {
            assert(chunk_cap > 0u && "stream_multi_gpu requires positive chunk_cap");
            while (all_ok.load(std::memory_order_relaxed)) {
                const std::uint32_t beg = next_item.fetch_add(chunk_cap, std::memory_order_relaxed);
                if (beg >= total_items) break;
                const std::uint32_t len = std::min(chunk_cap, total_items - beg);
                if (!on_chunk(beg, len)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return false;
                }
            }
            return all_ok.load(std::memory_order_relaxed);
        };

        if constexpr (std::is_same_v<std::invoke_result_t<WorkerFn, Slot&, decltype(steal)&>, bool>) {
            if (!worker(slot, steal)) all_ok.store(false, std::memory_order_relaxed);
        } else {
            worker(slot, steal);
        }
    };

    std::vector<std::jthread> workers;
    if (enable_multi_gpu && slots.size() > 1u) {
        workers.reserve(slots.size() - 1u);
        for (std::size_t idx = 1u; idx < slots.size(); ++idx) {
            workers.emplace_back(run_slot, std::ref(slots[idx]));
        }
    }
    run_slot(slots[0]);
    return all_ok.load(std::memory_order_relaxed);
}

} // namespace vkstream
