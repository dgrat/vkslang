#pragma once

#define VULKAN_HPP_NO_CONSTRUCTORS 1
#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace vkrt {

struct DeviceImpl;

// Optional timestamp + copy-roofline profiler (enabled by VKRT_PROFILE=1).
class Profiler final {
public:
    static constexpr std::uint32_t kMaxDispatches = 2048u;
    static constexpr std::uint32_t kWarmupSubmits = 5u;

    // Creates a profiler instance when enabled via environment and supported by physical device limits.
    [[nodiscard]] static std::unique_ptr<Profiler> create(DeviceImpl& dev) noexcept;

    // Prints aggregated per-kernel timing and critical-path share to stderr on shutdown.
    ~Profiler() noexcept;

    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;
    Profiler(Profiler&&) = delete;
    Profiler& operator=(Profiler&&) = delete;

    // Resets the timestamp query pool at the start of a profiled step.
    void on_begin_cmd(vk::raii::CommandBuffer& cmd) noexcept;

    // Records a TopOfPipe timestamp before a kernel dispatch.
    void on_dispatch_begin(vk::raii::CommandBuffer& cmd, const char* name,
                           std::uint64_t bytes, std::uint32_t rows, std::uint32_t cols) noexcept;

    // Records a BottomOfPipe timestamp immediately after a kernel dispatch.
    void on_dispatch_end(vk::raii::CommandBuffer& cmd) noexcept;

    // Captures the timestamp of the first GPU submit within a profiled step.
    void on_submit() noexcept;

    // Collects query results after compute queue idle and folds them into per-shape aggregates.
    void on_wait_idle(vk::raii::Device& device) noexcept;

private:
    struct Rec {
        const char* name = nullptr;
        std::uint64_t bytes = 0;
        std::uint32_t rows = 0;
        std::uint32_t cols = 0;
    };

    struct Agg {
        const char* name = nullptr;
        std::uint32_t rows = 0;
        std::uint32_t cols = 0;
        double ns = 0.0;
        double crit_ns = 0.0;
        std::uint64_t bytes = 0;
        std::uint64_t calls = 0;
    };

    Profiler() noexcept = default;

    float _tick_ns = 0.0f;
    vk::raii::QueryPool _pool{nullptr};
    std::uint32_t _count = 0;
    std::uint32_t _last_qidx = 0;
    std::uint32_t _submits = 0;
    double _copy_gbs = 0.0;
    std::array<Rec, kMaxDispatches> _recs{};
    std::array<Agg, 128> _agg{};
    std::uint32_t _agg_count = 0;
    double _span_ns = 0.0;
    double _lead_ns = 0.0;
    double _window_ns = 0.0;
    double _host_ns = 0.0;
    std::uint64_t _host_samples = 0;
    std::chrono::steady_clock::time_point _t_begin{};
    std::chrono::steady_clock::time_point _t_first_submit{};
    std::chrono::steady_clock::time_point _t_done{};
};

} // namespace vkrt
