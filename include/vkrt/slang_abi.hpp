#pragma once

#include <vkrt/kernel.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace vkrt::slang {

// 4-byte-aligned vector PODs matching Vulkan -fvk-use-scalar-layout.
struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

struct Uint2 {
    std::uint32_t x = 0u;
    std::uint32_t y = 0u;
};

struct Uint3 {
    std::uint32_t x = 0u;
    std::uint32_t y = 0u;
    std::uint32_t z = 0u;
};

struct Uint4 {
    std::uint32_t x = 0u;
    std::uint32_t y = 0u;
    std::uint32_t z = 0u;
    std::uint32_t w = 0u;
};

struct Int2 {
    std::int32_t x = 0;
    std::int32_t y = 0;
};

struct Int3 {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;
};

struct Int4 {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;
    std::int32_t w = 0;
};

static_assert(sizeof(Float2) == 8u && alignof(Float2) == 4u);
static_assert(sizeof(Float3) == 12u && alignof(Float3) == 4u);
static_assert(sizeof(Float4) == 16u && alignof(Float4) == 4u);
static_assert(sizeof(Uint2) == 8u && alignof(Uint2) == 4u);
static_assert(sizeof(Uint3) == 12u && alignof(Uint3) == 4u);
static_assert(sizeof(Uint4) == 16u && alignof(Uint4) == 4u);
static_assert(sizeof(Int2) == 8u && alignof(Int2) == 4u);
static_assert(sizeof(Int3) == 12u && alignof(Int3) == 4u);
static_assert(sizeof(Int4) == 16u && alignof(Int4) == 4u);

// Typed 64-bit PhysicalStorageBuffer pointer aliases (explicit from raw uint64_t).
// DeviceAddr and DeviceView<T, Rank> are defined in <vkrt/buffer.hpp> and re-exposed in vkrt::slang.
using FloatPtr   = DevicePtr<float>;
using Float2Ptr  = DevicePtr<Float2>;
using Float3Ptr  = DevicePtr<Float3>;
using Float4Ptr  = DevicePtr<Float4>;
using HalfPtr    = DevicePtr<std::uint16_t>;
using Bf16Ptr    = DevicePtr<std::uint16_t>;
using U8Ptr      = DevicePtr<std::uint8_t>;
using U16Ptr     = DevicePtr<std::uint16_t>;
using U32Ptr     = DevicePtr<std::uint32_t>;
using I32Ptr     = DevicePtr<std::int32_t>;
using U64Ptr     = DevicePtr<std::uint64_t>;
using Uvec2Ptr   = DevicePtr<Uint2>;
using Uvec3Ptr   = DevicePtr<Uint3>;
using Uvec4Ptr   = DevicePtr<Uint4>;

} // namespace vkrt::slang

namespace vkrt {

// Sequential aligned sub-allocator for GPU BDA workspace & slab layouts.
struct SlabLayout {
    static constexpr std::size_t kDefaultAlign = 64u;
    std::uint64_t base_addr = 0;
    std::size_t total_bytes = 0;

    // Reserves byte_len bytes aligned up to `align` and returns the absolute BDA (or offset if base_addr == 0).
    [[nodiscard]] constexpr std::uint64_t alloc_bytes(std::size_t byte_len,
                                                      std::size_t align = kDefaultAlign) noexcept {
        const std::uint64_t addr = base_addr + total_bytes;
        total_bytes += (byte_len + align - 1u) & ~(align - 1u);
        return addr;
    }

    // Reserves `count` typed elements with default alignment and returns their BDA / offset.
    template <typename T>
    [[nodiscard]] constexpr std::uint64_t alloc(std::size_t count) noexcept {
        return alloc_bytes(count * sizeof(T));
    }

    // Reserves a [rows x cols] 2D view and returns its bound DeviceView<T, 2>.
    template <typename T = float>
    [[nodiscard]] constexpr DeviceView<T, 2u> tensor(std::uint32_t rows, std::uint32_t cols) noexcept {
        return {alloc_bytes(static_cast<std::size_t>(rows) * cols * sizeof(T)), {rows, cols}};
    }
};

// Backward-compatible alias for SlabLayout.
using BumpLayout = SlabLayout;

} // namespace vkrt
