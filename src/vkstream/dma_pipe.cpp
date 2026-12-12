#include <vkstream/dma_pipe.hpp>

#include <algorithm>
#include <cassert>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace vkstream {

// Constructs a pipelined DMA streamer bound to dev.
DmaPipe::DmaPipe(vkrt::ComputeDevice& dev, std::size_t chunk_bytes) noexcept {
    init(dev, chunk_bytes);
}

// Waits for any in-flight staging transfers before releasing Ping/Pong buffers.
DmaPipe::~DmaPipe() noexcept {
    wait_idle();
}

// Binds the pipe to a compute device and resets staging state.
void DmaPipe::init(vkrt::ComputeDevice& dev, std::size_t chunk_bytes) noexcept {
    wait_idle();
    _dev = &dev;
    _chunk_bytes = std::max<std::size_t>(kDefaultAlignBytes, chunk_bytes);
    _stage = {};
    _stage_step = {0u, 0u};
    _next_stage = 0u;
}

// Returns how many timeline steps stream_async() will signal for byte_len into dst.
std::uint64_t DmaPipe::required_steps(std::size_t byte_len, vkrt::BufferSlice dst) const noexcept {
    const bool direct_coherent = (dst.mapped_bytes() != nullptr && dst.is_coherent());
    if (byte_len == 0u || direct_coherent) return 1ULL;
    return std::max<std::uint64_t>(1ULL, div_ceil(byte_len, _chunk_bytes));
}

// Streams arbitrary host bytes into dst via Ping/Pong pinned staging or direct UMA memcpy.
bool DmaPipe::stream_async(std::span<const std::byte> host_src,
                           vkrt::BufferSlice dst,
                           std::uint64_t first_step,
                           std::uint64_t final_step,
                           std::uint64_t wait_compute_step) noexcept {
    assert(_dev != nullptr && "DmaPipe used before init()");
    if (host_src.empty()) return _dev->transfer_async({}, final_step, 0u);
    assert(dst.bytes >= host_src.size() && "DmaPipe destination slice smaller than host source");

    // On UMA/ReBAR coherent slots, wait for prior compute and copy directly via parallel memcpy.
    if (dst.mapped_bytes() != nullptr && dst.is_coherent()) {
        if (wait_compute_step > 0u) _dev->wait_compute(wait_compute_step);
        parallel_copy(dst.mapped_bytes(), host_src);
        return _dev->transfer_async({}, final_step, 0u);
    }

    const std::size_t stage_cap = std::min(host_src.size(), _chunk_bytes);
    for (std::size_t s = 0; s < 2u; ++s) {
        if (_stage[s].bytes() >= stage_cap) continue;
        if (_stage_step[s] > 0u) {
            _dev->wait_transfer(_stage_step[s]);
            _stage_step[s] = 0u;
        }
        _stage[s] = _dev->alloc_raw_host(stage_cap);
        if (_stage[s].empty() || _stage[s].mapped_bytes() == nullptr) {
            (void)_dev->transfer_async({}, final_step, 0u);
            return false;
        }
    }

    std::uint64_t cur_step = first_step;
    for (std::size_t off = 0; off < host_src.size(); off += _chunk_bytes, ++cur_step) {
        const std::size_t chunk_len = std::min(_chunk_bytes, host_src.size() - off);
        const std::size_t buf_slot = _next_stage & 1u;
        ++_next_stage;
        if (_stage_step[buf_slot] > 0u) _dev->wait_transfer(_stage_step[buf_slot]);

        parallel_copy(_stage[buf_slot].mapped_bytes(), host_src.subspan(off, chunk_len));
        const vkrt::TransferCopy cp{_stage[buf_slot].slice(0u, chunk_len), dst.subslice(off, chunk_len)};
        if (!_dev->transfer_async(std::span<const vkrt::TransferCopy>{&cp, 1u}, cur_step, wait_compute_step)) {
            if (cur_step < final_step) (void)_dev->transfer_async({}, final_step, 0u);
            return false;
        }
        _stage_step[buf_slot] = cur_step;
    }
    return true;
}

// Submits a single zero-copy DMA from a pre-staged pinned host slice into dst.
bool DmaPipe::copy_async(vkrt::BufferSlice pinned_src,
                         vkrt::BufferSlice dst,
                         std::uint64_t signal_step,
                         std::uint64_t wait_compute_step) noexcept {
    const std::array<vkrt::TransferCopy, 1> copies{{{pinned_src, dst}}};
    return copy_batch_async(copies, signal_step, wait_compute_step);
}

// Submits a batch of pre-staged DMA copies under one timeline semaphore signal.
bool DmaPipe::copy_batch_async(std::span<const vkrt::TransferCopy> copies,
                               std::uint64_t signal_step,
                               std::uint64_t wait_compute_step) noexcept {
    assert(_dev != nullptr && "DmaPipe used before init()");
    return _dev->transfer_async(copies, signal_step, wait_compute_step);
}

// Waits for any in-flight staging transfers to finish before releasing or reusing staging slabs.
void DmaPipe::wait_idle() noexcept {
    if (_dev == nullptr) return;
    for (std::size_t s = 0; s < 2u; ++s) {
        if (_stage_step[s] > 0u) {
            _dev->wait_transfer(_stage_step[s]);
            _stage_step[s] = 0u;
        }
    }
}

// Copies large host blobs across threads to saturate multi-channel memory and PCIe 4/5 bandwidth.
void DmaPipe::parallel_copy(void* dst, std::span<const std::byte> src) noexcept {
    if (src.empty()) return;
#ifdef _OPENMP
    constexpr std::size_t kParallelChunk = 2ULL << 20;
    const std::size_t chunks = div_ceil(src.size(), kParallelChunk);
    #pragma omp parallel for schedule(static) if (chunks > 1)
    for (std::size_t idx = 0; idx < chunks; ++idx) {
        const std::size_t off = idx * kParallelChunk;
        std::memcpy(static_cast<std::byte*>(dst) + off, src.data() + off,
                    std::min(kParallelChunk, src.size() - off));
    }
#else
    std::memcpy(dst, src.data(), src.size());
#endif
}

} // namespace vkstream
