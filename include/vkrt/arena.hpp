#pragma once

#include <vkrt/buffer.hpp>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace vkrt {

// Alignment for arena sub-allocations (matches Vulkan minStorageBufferOffsetAlignment ceiling).
inline constexpr std::size_t kArenaAlignBytes = 256u;

// Typed non-owning sub-allocation carved from a ScratchArena.
template <typename T>
    requires std::is_trivially_copyable_v<T>
class ArenaView {
public:
    constexpr ArenaView() noexcept = default;
    constexpr ArenaView(BufferSlice slice, std::size_t count) noexcept : _slice(slice), _count(count) {}

    [[nodiscard]] constexpr bool empty() const noexcept { return _count == 0 || _slice.empty(); }
    [[nodiscard]] constexpr std::uint64_t addr() const noexcept { return _slice.addr; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return _count; }
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return _slice.bytes; }
    [[nodiscard]] constexpr DevicePtr<T> ptr(std::size_t elem_offset = 0) const noexcept {
        assert(elem_offset <= _count && "ArenaView::ptr offset out of bounds");
        return DevicePtr<T>{_slice.addr + elem_offset * sizeof(T)};
    }
    [[nodiscard]] constexpr DevicePtr<const T> cptr(std::size_t elem_offset = 0) const noexcept {
        assert(elem_offset <= _count && "ArenaView::cptr offset out of bounds");
        return DevicePtr<const T>{_slice.addr + elem_offset * sizeof(T)};
    }

    // Returns a BufferSlice covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] constexpr BufferSlice slice(std::size_t elem_offset = 0, std::size_t elem_count = 0) const noexcept {
        return _slice.subslice(elem_offset * sizeof(T), elem_count * sizeof(T));
    }

    // Returns a 1D DeviceView<T> covering [elem_offset, elem_offset + elem_count) (0 = remainder).
    [[nodiscard]] constexpr DeviceView<std::remove_cv_t<T>, 1u> view(std::size_t elem_offset = 0,
                                                                     std::size_t elem_count = 0) const noexcept {
        assert(elem_offset <= _count && "ArenaView::view offset out of bounds");
        const std::size_t avail = _count - elem_offset;
        const std::size_t len = (elem_count == 0) ? avail : elem_count;
        assert(len <= avail && len <= UINT32_MAX && "ArenaView::view length out of bounds");
        return {_slice.addr + elem_offset * sizeof(T), {static_cast<std::uint32_t>(len)}};
    }

    // Implicitly views an ArenaView<T> as a BufferSlice, DevicePtr<T>, or 1D DeviceView<T>.
    constexpr operator BufferSlice() const noexcept { return _slice; }
    constexpr operator DevicePtr<std::remove_cv_t<T>>() const noexcept {
        return DevicePtr<std::remove_cv_t<T>>{_slice.addr};
    }
    constexpr operator DeviceView<std::remove_cv_t<T>, 1u>() const noexcept { return view(); }

private:
    BufferSlice _slice{};
    std::size_t _count = 0;
};

static_assert(std::is_convertible_v<ArenaView<float>, BufferSlice>);
static_assert(std::is_convertible_v<ArenaView<float>, DevicePtr<float>>);
static_assert(std::is_convertible_v<ArenaView<float>, DeviceView<float>>);

class ScratchArena;

// Non-movable RAII scope that saves and restores a ScratchArena bump cursor symmetrically.
class ArenaScope final {
public:
    explicit ArenaScope(ScratchArena& arena) noexcept;
    ~ArenaScope() noexcept;

    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&&) = delete;
    ArenaScope& operator=(ArenaScope&&) = delete;

    // Allocates count elements of T from the arena with 256-byte alignment (0 ns bump).
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] ArenaView<T> alloc(std::size_t count) noexcept;

private:
    ScratchArena& _arena;
    std::size_t _saved_offset = 0;
};

// Linear bump sub-allocator over one pre-allocated GPU slab for zero-overhead temporary buffers.
class ScratchArena {
public:
    ScratchArena() noexcept = default;
    explicit ScratchArena(RawBuffer slab) noexcept : _slab(std::move(slab)) {}

    [[nodiscard]] bool empty() const noexcept { return _slab.empty(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return _slab.bytes(); }
    [[nodiscard]] std::size_t used() const noexcept { return _cursor; }
    [[nodiscard]] std::size_t peak() const noexcept { return _peak; }
    [[nodiscard]] RawBuffer& slab() noexcept { return _slab; }
    [[nodiscard]] const RawBuffer& slab() const noexcept { return _slab; }

    // Opens a scoped bump frame that automatically rewinds the cursor on destruction.
    [[nodiscard]] ArenaScope scope() noexcept { return ArenaScope{*this}; }

    // Carves a 256-byte-aligned sub-slice from the slab (returns empty slice on overflow).
    [[nodiscard]] BufferSlice alloc_bytes(std::size_t byte_len) noexcept {
        if (byte_len == 0 || _slab.empty()) return {};
        const std::size_t aligned = (_cursor + kArenaAlignBytes - 1u) & ~(kArenaAlignBytes - 1u);
        if (aligned > _slab.bytes() || byte_len > _slab.bytes() - aligned) return {};
        _cursor = aligned + byte_len;
        if (_cursor > _peak) _peak = _cursor;
        return _slab.slice(aligned, byte_len);
    }

    // Rewinds the bump cursor to a previously saved mark.
    void rewind(std::size_t saved_offset) noexcept {
        assert(saved_offset <= _cursor && "Arena rewind target exceeds current cursor");
        _cursor = saved_offset;
    }

private:
    RawBuffer _slab{};
    std::size_t _cursor = 0;
    std::size_t _peak = 0;
};

// Declarative 256-byte-aligned sub-allocation planner for ScratchArena.
class ArenaLayout final {
public:
    static constexpr std::size_t kMaxSlots = 16u;

    // Registers dst to receive a byte_len-sized slice when bind() runs (zeros dst when byte_len==0).
    void add(BufferSlice& dst, std::size_t byte_len) noexcept {
        assert(_count < kMaxSlots && "ArenaLayout exceeded kMaxSlots");
        if (byte_len == 0u) {
            dst = {};
            return;
        }
        _total_bytes = (_total_bytes + kArenaAlignBytes - 1u) & ~(kArenaAlignBytes - 1u);
        _entries[_count++] = {&dst, byte_len};
        _total_bytes += byte_len;
    }

    // Returns the total 256-byte-aligned arena capacity required for all registered slices.
    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return _total_bytes; }

    // Carves all registered slices from arena in registration order.
    [[nodiscard]] bool bind(ScratchArena& arena) const noexcept {
        if (_total_bytes == 0u) return true;
        if (arena.empty()) return false;
        for (std::size_t i = 0; i < _count; ++i) {
            *_entries[i].target = arena.alloc_bytes(_entries[i].bytes);
            if (_entries[i].target->empty()) return false;
        }
        return true;
    }

private:
    struct Entry {
        BufferSlice* target = nullptr;
        std::size_t bytes = 0u;
    };

    std::array<Entry, kMaxSlots> _entries{};
    std::size_t _count = 0u;
    std::size_t _total_bytes = 0u;
};

inline ArenaScope::ArenaScope(ScratchArena& arena) noexcept
    : _arena(arena), _saved_offset(arena.used()) {}

inline ArenaScope::~ArenaScope() noexcept {
    _arena.rewind(_saved_offset);
}

template <typename T>
    requires std::is_trivially_copyable_v<T>
inline ArenaView<T> ArenaScope::alloc(std::size_t count) noexcept {
    if (count == 0) return {};
    const BufferSlice sl = _arena.alloc_bytes(count * sizeof(T));
    if (sl.empty()) return {};
    return ArenaView<T>{sl, count};
}

} // namespace vkrt
