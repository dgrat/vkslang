#pragma once

#include <vkrt/arena.hpp>
#include <vkrt/device.hpp>
#include <vkrt/kernel.hpp>
#include <vkrt/slang_abi.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>

namespace vkrt {

// Uploads a host span into a temporary ArenaView inside scope.
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] ArenaView<T> stage_in(ScratchArena& arena, ArenaScope& scope, std::span<const T> host_data) noexcept {
    ArenaView<T> view = scope.alloc<T>(host_data.size());
    if (view.empty()) return {};
    if (!arena.slab().upload(std::as_bytes(host_data), view.slice().offset)) return {};
    return view;
}

// Scoped host-to-GPU I/O stager supporting structured (In, Out) kernel launches inside vkrt::eval.
class HostIO final {
public:
    HostIO(ScratchArena& arena, ArenaScope& scope) noexcept : _arena(arena), _scope(scope) {}

    HostIO(const HostIO&) = delete;
    HostIO& operator=(const HostIO&) = delete;

    // Uploads a contiguous host range into the scratch arena and returns its 64-bit BDA.
    template <std::ranges::contiguous_range R>
        requires std::is_trivially_copyable_v<std::ranges::range_value_t<R>>
    [[nodiscard]] std::uint64_t in(const R& host_data) noexcept {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<const Elem> span_in{host_data};
        const ArenaView<Elem> view = stage_in<Elem>(_arena, _scope, span_in);
        if (view.empty() && !span_in.empty()) _ok = false;
        return view.addr();
    }

    // Uploads a contiguous host range into the scratch arena and returns a Slang Span<Elem>.
    template <std::ranges::contiguous_range R>
        requires std::is_trivially_copyable_v<std::ranges::range_value_t<R>>
    [[nodiscard]] auto in_span(const R& host_data) noexcept {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<const Elem> span_in{host_data};
        return slang::Span<Elem>{in(span_in), static_cast<std::uint32_t>(span_in.size())};
    }

    // Allocates an output slice in the scratch arena, schedules post-batch download, and returns its 64-bit BDA.
    template <std::ranges::contiguous_range R>
        requires (!std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] std::uint64_t out(R&& host_dst) noexcept {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<Elem> span_out{host_dst};
        const ArenaView<Elem> view = _scope.alloc<Elem>(span_out.size());
        if ((view.empty() && !span_out.empty()) || _download_count >= _downloads.size()) {
            _ok = false;
            return 0ULL;
        }
        _downloads[_download_count++] = {std::as_writable_bytes(span_out), view.slice().offset};
        return view.addr();
    }

    // Allocates an output slice in the scratch arena, schedules download, and returns a Slang Span<Elem>.
    template <std::ranges::contiguous_range R>
        requires (!std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] auto out_span(R&& host_dst) noexcept {
        using Elem = std::remove_cv_t<std::ranges::range_value_t<R>>;
        const std::span<Elem> span_out{host_dst};
        return slang::Span<Elem>{out(span_out), static_cast<std::uint32_t>(span_out.size())};
    }

    // Downloads all scheduled output buffers after compute batch completion.
    [[nodiscard]] bool finish_downloads() const noexcept {
        if (!_ok) return false;
        for (std::size_t idx = 0; idx < _download_count; ++idx) {
            if (!_arena.slab().download(_downloads[idx].host_dst, _downloads[idx].arena_offset)) return false;
        }
        return true;
    }

    [[nodiscard]] bool ok() const noexcept { return _ok; }

private:
    static constexpr std::size_t kMaxStagedOutputs = 16u;

    struct PendingDownload {
        std::span<std::byte> host_dst{};
        std::size_t arena_offset = 0;
    };

    ScratchArena& _arena;
    ArenaScope& _scope;
    std::array<PendingDownload, kMaxStagedOutputs> _downloads{};
    std::size_t _download_count = 0;
    bool _ok = true;
};

// Backward-compatible alias for HostIO.
using ArenaStager = HostIO;

// Runs a structured kernel callback inside a scoped ScratchArena + Batch with automatic host staging.
template <typename Fn>
    requires std::invocable<Fn, HostIO&>
[[nodiscard]] bool eval(ComputeDevice& dev, ScratchArena& arena, Fn&& fn) noexcept {
    if (!dev || arena.empty()) return false;
    ArenaScope scope = arena.scope();
    HostIO io{arena, scope};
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
