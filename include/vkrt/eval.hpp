#pragma once

#include <vkrt/arena.hpp>
#include <vkrt/device.hpp>
#include <vkrt/kernel.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <span>
#include <type_traits>

namespace vkrt {

// Scoped host-to-GPU I/O stager supporting structured (In, Out) kernel launches inside vkrt::eval.
class HostIO final {
public:
    HostIO(ComputeDevice& dev, ArenaScope& scope) noexcept : _dev(dev), _scope(scope) {}

    HostIO(const HostIO&) = delete;
    HostIO& operator=(const HostIO&) = delete;

    // Uploads a contiguous host range into the scratch arena (converts to DevicePtr<T>, DeviceView<T>, BufferSlice).
    template <std::ranges::contiguous_range R>
        requires std::is_trivially_copyable_v<std::ranges::range_value_t<R>>
    [[nodiscard]] auto in(const R& host_data) noexcept -> ArenaView<std::remove_cv_t<std::ranges::range_value_t<R>>> {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<const Elem> span_in{host_data};
        const bool was_batching = _dev.is_batching();
        ArenaView<Elem> view = _scope.alloc<Elem>(span_in.size());
        if ((view.empty() && !span_in.empty()) || !view.slice().upload(span_in)) {
            _ok = false;
            return {};
        }
        if (was_batching) _dev.begin_batch();
        return view;
    }

    // Allocates an output slice in the scratch arena and schedules post-batch download.
    template <std::ranges::contiguous_range R>
        requires (!std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] auto out(R&& host_dst) noexcept -> ArenaView<std::remove_cv_t<std::ranges::range_value_t<R>>> {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<Elem> span_out{host_dst};
        const ArenaView<Elem> view = _scope.alloc<Elem>(span_out.size());
        if ((view.empty() && !span_out.empty()) || _download_count >= _downloads.size()) {
            _ok = false;
            return {};
        }
        _downloads[_download_count++] = {std::as_writable_bytes(span_out), view.slice()};
        return view;
    }

    // Downloads all scheduled output buffers after compute batch completion.
    [[nodiscard]] bool finish_downloads() const noexcept {
        if (!_ok) return false;
        for (std::size_t idx = 0; idx < _download_count; ++idx) {
            if (!_downloads[idx].src_slice.download(_downloads[idx].host_dst)) return false;
        }
        return true;
    }

    [[nodiscard]] bool ok() const noexcept { return _ok; }

private:
    static constexpr std::size_t kMaxStagedOutputs = 16u;

    struct PendingDownload {
        std::span<std::byte> host_dst{};
        BufferSlice src_slice{};
    };

    ComputeDevice& _dev;
    ArenaScope& _scope;
    std::array<PendingDownload, kMaxStagedOutputs> _downloads{};
    std::size_t _download_count = 0;
    bool _ok = true;
};

// Runs a structured kernel callback inside a scoped ScratchArena + Batch with automatic host staging.
template <typename Fn>
    requires std::invocable<Fn, HostIO&>
[[nodiscard]] bool eval(ComputeDevice& dev, ScratchArena& arena, Fn&& fn) noexcept {
    if (!dev || arena.empty()) return false;
    ArenaScope scope = arena.scope();
    HostIO io{dev, scope};
    {
        Batch batch = dev.batch();
        fn(io);
    }
    return io.finish_downloads();
}

// Convenience overload using the device's lazy default ScratchArena (allocates 16 MiB on first use).
template <typename Fn>
    requires std::invocable<Fn, HostIO&>
[[nodiscard]] bool eval(ComputeDevice& dev, Fn&& fn,
                        std::size_t min_arena_bytes = kDefaultArenaBytes) noexcept {
    if (!dev) return false;
    return eval(dev, dev.default_arena(min_arena_bytes), std::forward<Fn>(fn));
}

} // namespace vkrt
