#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>

namespace vkrt {

namespace slang {

// 64-bit PhysicalStorageBuffer device address matching Slang pointer layout.
using DeviceAddr = std::uint64_t;

// 1D contiguous BDA span matching Slang Span<T> (12 B scalar layout, no tail padding).
template <typename T = float>
struct Span {
    static constexpr std::uint32_t kScalarBytes = 12u;
    static constexpr std::uint32_t kScalarAlign = 8u;
    DeviceAddr data = 0;
    std::uint32_t len = 0u;
};

static_assert(offsetof(Span<float>, data) == 0u && offsetof(Span<float>, len) == 8u);
static_assert(std::is_aggregate_v<Span<float>> && std::is_trivially_copyable_v<Span<float>>);

} // namespace slang

struct BufferImpl;

// Typed 64-bit GPU Buffer Device Address (0 overhead, compile-time element & const safety).
template <typename T>
struct DevicePtr {
    std::uint64_t raw = 0;

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return raw != 0ULL; }

    // Allows implicit widening from DevicePtr<T> to DevicePtr<const T>.
    constexpr operator DevicePtr<const T>() const noexcept
        requires (!std::is_const_v<T>)
    {
        return DevicePtr<const T>{raw};
    }

    // Advances the device pointer by count elements of T.
    [[nodiscard]] constexpr DevicePtr operator+(std::size_t count) const noexcept {
        return DevicePtr{raw + count * sizeof(T)};
    }
};

static_assert(sizeof(DevicePtr<float>) == 8 && alignof(DevicePtr<float>) == 8);
static_assert(std::is_trivially_copyable_v<DevicePtr<float>>);

// Non-owning sub-range of a GPU buffer carrying the opaque BufferImpl* for copy/fill/indirect/transfer ops.
struct BufferSlice {
    const BufferImpl* impl = nullptr;
    std::size_t offset = 0;
    std::size_t bytes = 0;
    std::uint64_t addr = 0;

    [[nodiscard]] constexpr bool empty() const noexcept { return bytes == 0 || impl == nullptr; }

    // Returns a typed device pointer at the start of this slice.
    template <typename T>
    [[nodiscard]] constexpr DevicePtr<T> ptr() const noexcept {
        return DevicePtr<T>{addr};
    }

    // Carves a sub-range from this slice (length == 0 selects the remainder).
    [[nodiscard]] constexpr BufferSlice subslice(std::size_t byte_offset, std::size_t byte_len = 0) const noexcept {
        assert(byte_offset <= bytes && "BufferSlice subslice offset out of bounds");
        const std::size_t avail = bytes - byte_offset;
        const std::size_t len = (byte_len == 0) ? avail : byte_len;
        assert(len <= avail && "BufferSlice subslice length out of bounds");
        return BufferSlice{impl, offset + byte_offset, len, addr + byte_offset};
    }

    // Returns the persistent CPU mapping for host-visible slices (nullptr for VRAM-only buffers).
    [[nodiscard]] std::byte* mapped_bytes() const noexcept;
    [[nodiscard]] bool is_coherent() const noexcept;
    [[nodiscard]] bool is_cached() const noexcept;

    // Copies host bytes into this slice synchronously.
    [[nodiscard]] bool upload(std::span<const std::byte> src, std::size_t dst_offset = 0) const noexcept;

    // Copies any contiguous range of trivially-copyable elements into this slice synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool upload(const R& src, std::size_t dst_offset = 0) const noexcept {
        return upload(std::as_bytes(std::span{src}), dst_offset);
    }

    // Copies bytes from this slice back into a host span synchronously.
    [[nodiscard]] bool download(std::span<std::byte> dst, std::size_t src_offset = 0) const noexcept;

    // Copies elements from this slice back into any mutable contiguous range synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  !std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool download(R&& dst, std::size_t src_offset = 0) const noexcept {
        return download(std::as_writable_bytes(std::span{dst}), src_offset);
    }
};

// Move-only RAII owner of a raw Vulkan buffer + memory allocation behind the Vulkan firewall.
class RawBuffer {
public:
    RawBuffer() noexcept = default;
    RawBuffer(std::unique_ptr<BufferImpl> impl, std::uint64_t device_addr, std::size_t byte_len) noexcept;

    [[nodiscard]] std::uint64_t addr() const noexcept { return _addr; }
    [[nodiscard]] std::size_t bytes() const noexcept { return _bytes; }
    [[nodiscard]] bool empty() const noexcept { return _bytes == 0 || !_impl; }
    // Exposes the opaque backend handle for internal copy/fill/indirect ops without friend declarations.
    [[nodiscard]] const BufferImpl* impl() const noexcept { return _impl.get(); }
    // Returns the persistent CPU mapping for host-visible buffers (nullptr for VRAM-only allocations).
    [[nodiscard]] std::byte* mapped_bytes() noexcept;
    [[nodiscard]] const std::byte* mapped_bytes() const noexcept;
    [[nodiscard]] bool is_coherent() const noexcept;
    [[nodiscard]] bool is_cached() const noexcept;

    // Returns a non-owning sub-slice of this buffer (length == 0 selects the remainder).
    [[nodiscard]] BufferSlice slice(std::size_t byte_offset = 0, std::size_t byte_len = 0) const noexcept {
        assert(byte_offset <= _bytes && "BufferSlice offset out of bounds");
        const std::size_t avail = _bytes - byte_offset;
        const std::size_t len = (byte_len == 0) ? avail : byte_len;
        assert(len <= avail && "BufferSlice length out of bounds");
        return BufferSlice{_impl.get(), byte_offset, len, _addr + byte_offset};
    }

    // Implicitly views an lvalue RawBuffer as a full-range BufferSlice (rvalues deleted to prevent dangling).
    operator BufferSlice() const & noexcept { return slice(); }
    operator BufferSlice() const && = delete;

    // Copies host bytes into this buffer synchronously.
    [[nodiscard]] bool upload(std::span<const std::byte> src, std::size_t dst_offset = 0) noexcept {
        return slice().upload(src, dst_offset);
    }

    // Copies any contiguous range of trivially-copyable elements into this buffer synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool upload(const R& src, std::size_t dst_offset = 0) noexcept {
        return slice().upload(src, dst_offset);
    }

    // Copies bytes from this buffer back into a host span synchronously.
    [[nodiscard]] bool download(std::span<std::byte> dst, std::size_t src_offset = 0) const noexcept {
        return slice().download(dst, src_offset);
    }

    // Copies elements from this buffer back into any mutable contiguous range synchronously.
    template <std::ranges::contiguous_range R>
        requires (!std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, std::byte> &&
                  !std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<R>>> &&
                  std::is_trivially_copyable_v<std::ranges::range_value_t<R>>)
    [[nodiscard]] bool download(R&& dst, std::size_t src_offset = 0) const noexcept {
        return slice().download(std::forward<R>(dst), src_offset);
    }

private:
    struct ImplDeleter {
        // Releases the underlying Vulkan buffer and device memory allocation.
        void operator()(BufferImpl* ptr) const noexcept;
    };

    std::unique_ptr<BufferImpl, ImplDeleter> _impl{};
    std::uint64_t _addr = 0;
    std::size_t _bytes = 0;
};

// Move-only typed RAII GPU buffer with zero-overhead DevicePtr<T> access and typed host transfers.
template <typename T>
    requires std::is_trivially_copyable_v<T>
class Buffer {
public:
    Buffer() noexcept = default;
    explicit Buffer(RawBuffer raw) noexcept : _raw(std::move(raw)) {}

    [[nodiscard]] std::uint64_t addr() const noexcept { return _raw.addr(); }
    [[nodiscard]] std::size_t size() const noexcept { return _raw.bytes() / sizeof(T); }
    [[nodiscard]] std::size_t bytes() const noexcept { return _raw.bytes(); }
    [[nodiscard]] bool empty() const noexcept { return _raw.empty(); }
    [[nodiscard]] const BufferImpl* impl() const noexcept { return _raw.impl(); }
    [[nodiscard]] const RawBuffer& raw() const noexcept { return _raw; }
    [[nodiscard]] RawBuffer& raw() noexcept { return _raw; }

    [[nodiscard]] DevicePtr<T> ptr(std::size_t elem_offset = 0) noexcept {
        assert(elem_offset <= size() && "DevicePtr offset out of bounds");
        return DevicePtr<T>{_raw.addr() + elem_offset * sizeof(T)};
    }

    [[nodiscard]] DevicePtr<const T> cptr(std::size_t elem_offset = 0) const noexcept {
        assert(elem_offset <= size() && "DevicePtr offset out of bounds");
        return DevicePtr<const T>{_raw.addr() + elem_offset * sizeof(T)};
    }

    // Returns a host-mapped typed span (empty when not host-visible).
    [[nodiscard]] std::span<T> mapped() noexcept {
        std::byte* base = _raw.mapped_bytes();
        return base ? std::span<T>{reinterpret_cast<T*>(base), size()} : std::span<T>{};
    }

    // Returns a BufferSlice covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] BufferSlice slice(std::size_t elem_offset = 0, std::size_t elem_count = 0) const noexcept {
        return _raw.slice(elem_offset * sizeof(T), elem_count * sizeof(T));
    }

    // Returns a Slang Span<T> covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] slang::Span<std::remove_cv_t<T>> span(std::size_t elem_offset = 0,
                                                        std::size_t elem_count = 0) const noexcept {
        const std::size_t total = size();
        assert(elem_offset <= total && "Buffer::span offset out of bounds");
        const std::size_t avail = total - elem_offset;
        const std::size_t len = (elem_count == 0) ? avail : elem_count;
        assert(len <= avail && len <= UINT32_MAX && "Buffer::span length out of bounds");
        return {_raw.addr() + elem_offset * sizeof(T), static_cast<std::uint32_t>(len)};
    }

    // Implicitly views an lvalue Buffer<T> as a BufferSlice, DevicePtr<T>, or Slang Span<T> (rvalues deleted).
    operator BufferSlice() const & noexcept { return slice(); }
    operator BufferSlice() const && = delete;
    operator DevicePtr<std::remove_cv_t<T>>() const & noexcept { return DevicePtr<std::remove_cv_t<T>>{_raw.addr()}; }
    operator DevicePtr<std::remove_cv_t<T>>() const && = delete;
    operator slang::Span<std::remove_cv_t<T>>() const & noexcept { return span(); }
    operator slang::Span<std::remove_cv_t<T>>() const && = delete;

    // Uploads elements from host memory synchronously.
    [[nodiscard]] bool upload(std::span<const T> src, std::size_t elem_offset = 0) noexcept {
        return _raw.upload(std::as_bytes(src), elem_offset * sizeof(T));
    }

    // Downloads elements back into host memory synchronously.
    [[nodiscard]] bool download(std::span<T> dst, std::size_t elem_offset = 0) const noexcept {
        return _raw.download(std::as_writable_bytes(dst), elem_offset * sizeof(T));
    }

private:
    RawBuffer _raw{};
};

static_assert(std::is_convertible_v<const RawBuffer&, BufferSlice>);
static_assert(!std::is_convertible_v<RawBuffer&&, BufferSlice>);
static_assert(std::is_convertible_v<const Buffer<float>&, BufferSlice>);
static_assert(!std::is_convertible_v<Buffer<float>&&, BufferSlice>);
static_assert(std::is_convertible_v<const Buffer<float>&, DevicePtr<float>>);
static_assert(!std::is_convertible_v<Buffer<float>&&, DevicePtr<float>>);
static_assert(!std::is_convertible_v<std::uint64_t, DevicePtr<float>>);
static_assert(std::is_convertible_v<const Buffer<float>&, slang::Span<float>>);
static_assert(!std::is_convertible_v<Buffer<float>&&, slang::Span<float>>);

} // namespace vkrt
