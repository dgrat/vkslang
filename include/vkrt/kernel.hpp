#pragma once

#include <vkrt/buffer.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>

namespace vkrt {

class ComputeDevice;

// Maximum push-constant payload supported by the runtime (fits Vulkan 1.3 drivers with margin).
inline constexpr std::uint32_t kMaxPushBytes = 160u;

// Constrains kernel uniform arguments to 32-bit+ trivially copyable scalar-layout types.
template <typename T>
concept PushArg = std::is_trivially_copyable_v<T> && (sizeof(T) >= 4u);

// Constrains top-level kernel push-constant blocks to structured In/Out parameter structs.
template <typename T>
concept PushStruct = PushArg<T> && std::is_class_v<T>;

// 3D compute workgroup dispatch grid.
struct Grid {
    std::uint32_t x = 1u;
    std::uint32_t y = 1u;
    std::uint32_t z = 1u;

    // Computes a 1D grid covering count elements with block_size threads per workgroup.
    [[nodiscard]] static constexpr Grid linear(std::uint32_t count, std::uint32_t block_size) noexcept {
        return {(count + block_size - 1u) / block_size, 1u, 1u};
    }

    // Computes a 2D grid covering count elements without exceeding Vulkan's 65535 X-dimension limit.
    [[nodiscard]] static constexpr Grid linear_2d(std::uint32_t count, std::uint32_t block_size) noexcept {
        constexpr std::uint32_t kMaxGridX = 65535u;
        const std::uint32_t total_wg = (count + block_size - 1u) / block_size;
        return {std::min(total_wg, kMaxGridX), (total_wg + kMaxGridX - 1u) / kMaxGridX, 1u};
    }
};

// Optional profiler metadata attached to a kernel dispatch.
struct ProfTag {
    std::uint64_t bytes = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
};

// Optional barrier and profiler metadata attached to a single kernel dispatch.
struct DispatchOpts {
    bool barrier_after = true;
    bool include_indirect = false;
    ProfTag prof{};
};

namespace detail {

template <typename T>
concept HasScalarLayout = requires {
    { T::kScalarBytes } -> std::convertible_to<std::uint32_t>;
    { T::kScalarAlign } -> std::convertible_to<std::uint32_t>;
};

} // namespace detail

// Returns the unpadded Vulkan scalar-block byte size of PushArg T.
template <PushArg T>
[[nodiscard]] consteval std::uint32_t scalar_bytes() noexcept {
    if constexpr (detail::HasScalarLayout<T>) {
        static_assert(T::kScalarBytes <= sizeof(T), "kScalarBytes cannot exceed C++ sizeof(T)");
        return static_cast<std::uint32_t>(T::kScalarBytes);
    } else {
        return static_cast<std::uint32_t>(sizeof(T));
    }
}

// Returns the Vulkan scalar-block byte alignment of PushArg T.
template <PushArg T>
[[nodiscard]] consteval std::uint32_t scalar_align() noexcept {
    if constexpr (detail::HasScalarLayout<T>) {
        static_assert(T::kScalarAlign <= alignof(T), "kScalarAlign cannot exceed C++ alignof(T)");
        return static_cast<std::uint32_t>(T::kScalarAlign);
    } else {
        return static_cast<std::uint32_t>(alignof(T));
    }
}

// Computes per-argument byte offsets in Vulkan scalar block layout at compile time.
template <PushArg... Args>
[[nodiscard]] consteval std::array<std::uint32_t, sizeof...(Args)> push_offsets() noexcept {
    std::array<std::uint32_t, sizeof...(Args)> offsets{};
    std::uint32_t cursor = 0u;
    std::size_t idx = 0;
    auto place = [&]<typename T>() noexcept {
        constexpr std::uint32_t align = scalar_align<T>();
        cursor = (cursor + align - 1u) & ~(align - 1u);
        offsets[idx++] = cursor;
        cursor += scalar_bytes<T>();
    };
    (place.template operator()<Args>(), ...);
    return offsets;
}

// Computes the total Vulkan scalar block push-constant size for Args... at compile time.
template <PushArg... Args>
[[nodiscard]] consteval std::uint32_t push_layout_bytes() noexcept {
    std::uint32_t cursor = 0u;
    auto advance = [&]<typename T>() noexcept {
        constexpr std::uint32_t align = scalar_align<T>();
        cursor = (cursor + align - 1u) & ~(align - 1u);
        cursor += scalar_bytes<T>();
    };
    (advance.template operator()<Args>(), ...);
    return cursor;
}

// Compile-time-sized scalar-layout push-constant buffer (zero runtime alignment math).
struct ScalarPush {
    alignas(8) std::array<std::byte, kMaxPushBytes> data{};
    std::uint32_t size = 0u;

    // Packs typed arguments directly into their compile-time scalar-block offsets.
    template <PushArg... Args>
    [[nodiscard]] static ScalarPush pack(const Args&... args) noexcept {
        constexpr std::uint32_t kTotal = push_layout_bytes<Args...>();
        static_assert(kTotal <= kMaxPushBytes, "Push constants exceed kMaxPushBytes (160 B)");
        constexpr auto kOffsets = push_offsets<Args...>();
        ScalarPush out{};
        out.size = kTotal;
        auto write_all = [&]<std::size_t... Is>(std::index_sequence<Is...>) noexcept {
            ((std::memcpy(out.data.data() + kOffsets[Is], &args, scalar_bytes<Args>())), ...);
        };
        write_all(std::index_sequence_for<Args...>{});
        return out;
    }
};

// Shared compile-time metadata and grid helpers for all structured KernelSpec specializations.
template <typename Derived, PushStruct... Blocks>
struct KernelSpecBase {
    static constexpr std::uint32_t kPushBytes = push_layout_bytes<Blocks...>();
    static constexpr std::array<std::uint32_t, sizeof...(Blocks)> kOffsets = push_offsets<Blocks...>();
    static_assert(kPushBytes <= kMaxPushBytes, "KernelSpec push constants exceed kMaxPushBytes (160 B)");

    std::span<const std::uint32_t> spirv{};
    const char* name = "kernel";
    bool pin_subgroup = true;
    Grid workgroup{1u, 1u, 1u};

    // Returns a copy of this spec with subgroup-size pinning disabled (for subgroup-free SIMT kernels).
    [[nodiscard]] constexpr Derived unpinned() const noexcept { return {{spirv, name, false, workgroup}}; }

    // Computes a 1D workgroup grid covering count threads using this kernel's [numthreads(X, 1, 1)].
    [[nodiscard]] constexpr Grid grid_1d(std::uint32_t count) const noexcept { return Grid::linear(count, workgroup.x); }

    // Computes a 2D-wrapped linear grid covering count threads using this kernel's [numthreads(X, 1, 1)].
    [[nodiscard]] constexpr Grid grid_linear_2d(std::uint32_t count) const noexcept { return Grid::linear_2d(count, workgroup.x); }
};

// Compile-time kernel descriptor restricted exclusively to structured (In, Out) or in-place (Out) blocks.
template <PushStruct... Blocks>
struct KernelSpec;

// Specialization for standard (In, Out) compute kernels with named IntelliSense parameters.
template <PushStruct In, PushStruct Out>
struct KernelSpec<In, Out> : KernelSpecBase<KernelSpec<In, Out>, In, Out> {
    // Dispatches this (input, output) compute kernel directly on grid.
    void launch(ComputeDevice& dev, Grid grid, const In& input, const Out& output) const noexcept;
    void launch(ComputeDevice& dev, Grid grid, DispatchOpts opts, const In& input, const Out& output) const noexcept;
    void launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice, const In& input, const Out& output) const noexcept;
    void launch_indirect(ComputeDevice& dev, BufferSlice indirect_slice, DispatchOpts opts,
                         const In& input, const Out& output) const noexcept;
};

// Specialization for pure single-buffer in-place compute kernels taking only an output struct.
template <PushStruct Out>
struct KernelSpec<Out> : KernelSpecBase<KernelSpec<Out>, Out> {
    // Dispatches this single-block in-place compute kernel directly on grid.
    void launch(ComputeDevice& dev, Grid grid, const Out& output) const noexcept;
    void launch(ComputeDevice& dev, Grid grid, DispatchOpts opts, const Out& output) const noexcept;
};

// Untyped low-level dispatch hook implemented inside device.cpp behind the Vulkan firewall.
void dispatch_raw(ComputeDevice& dev, std::uint32_t slot, const ScalarPush& push,
                  Grid grid, BufferSlice indirect_slice, DispatchOpts opts) noexcept;

} // namespace vkrt
