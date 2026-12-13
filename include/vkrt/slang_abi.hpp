#pragma once

#include <vkrt/kernel.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace vkrt::slang {

// Readable 64-bit PhysicalStorageBuffer pointer aliases preserving pointee types in IntelliSense.
using DeviceAddr = std::uint64_t;
using FloatPtr   = std::uint64_t;
using Float2Ptr  = std::uint64_t;
using Float3Ptr  = std::uint64_t;
using Float4Ptr  = std::uint64_t;
using HalfPtr    = std::uint64_t;
using Bf16Ptr    = std::uint64_t;
using U8Ptr      = std::uint64_t;
using U16Ptr     = std::uint64_t;
using U32Ptr     = std::uint64_t;
using I32Ptr     = std::uint64_t;
using U64Ptr     = std::uint64_t;
using Uvec2Ptr   = std::uint64_t;
using Uvec3Ptr   = std::uint64_t;
using Uvec4Ptr   = std::uint64_t;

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

// 1D contiguous BDA span matching Slang Span<T> (12 B scalar layout, no tail padding).
template <typename T = float>
struct Span {
    static constexpr std::uint32_t kScalarBytes = 12u;
    static constexpr std::uint32_t kScalarAlign = 8u;
    DeviceAddr data = 0;
    std::uint32_t len = 0u;
};

// 2D row-major BDA matrix view matching Slang MatrixView<T> (16 B scalar layout).
template <typename T = float>
struct MatrixView {
    static constexpr std::uint32_t kScalarBytes = 16u;
    static constexpr std::uint32_t kScalarAlign = 8u;
    DeviceAddr data = 0;
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;

    [[nodiscard]] constexpr bool empty() const noexcept { return data == 0 || rows == 0u || cols == 0u; }
    [[nodiscard]] constexpr std::size_t elems() const noexcept { return static_cast<std::size_t>(rows) * cols; }

    template <typename U = T>
    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        return elems() * sizeof(U);
    }

    // Returns a GPU sub-view over contiguous rows [first_row, first_row + row_count).
    template <typename U = T>
    [[nodiscard]] constexpr MatrixView row_range(std::uint32_t first_row, std::uint32_t row_count) const noexcept {
        assert(first_row <= rows && row_count <= rows - first_row && "MatrixView row_range out of bounds");
        return {data + static_cast<std::uint64_t>(first_row) * cols * sizeof(U), row_count, cols};
    }

    // Builds a bounds-checked 2D GPU view rooted at a vkrt::BufferSlice (+ optional byte offset).
    template <typename U = T>
    [[nodiscard]] static constexpr MatrixView from(BufferSlice slice, std::uint32_t row_count,
                                                   std::uint32_t col_count, std::size_t byte_offset = 0) noexcept {
        assert(byte_offset <= slice.bytes &&
               static_cast<std::size_t>(row_count) * col_count * sizeof(U) <= slice.bytes - byte_offset &&
               "MatrixView::from out of slice bounds");
        return {slice.addr + byte_offset, row_count, col_count};
    }
};

static_assert(sizeof(MatrixView<float>) == 16u && std::is_trivially_copyable_v<MatrixView<float>>);
static_assert(offsetof(Span<float>, data) == 0u && offsetof(Span<float>, len) == 8u);
static_assert(offsetof(MatrixView<float>, data) == 0u && offsetof(MatrixView<float>, rows) == 8u &&
              offsetof(MatrixView<float>, cols) == 12u);

} // namespace vkrt::slang

namespace vkrt {

// Sequential aligned sub-allocator for GPU BDA workspace & slab layouts.
struct BumpLayout {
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

    // Reserves a [rows x cols] 2D matrix view and returns its bound MatrixView<T>.
    template <typename T = float>
    [[nodiscard]] constexpr slang::MatrixView<T> tensor(std::uint32_t rows, std::uint32_t cols) noexcept {
        return {alloc_bytes(static_cast<std::size_t>(rows) * cols * sizeof(T)), rows, cols};
    }
};

} // namespace vkrt
