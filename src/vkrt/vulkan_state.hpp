#pragma once

#define VULKAN_HPP_NO_CONSTRUCTORS 1
#include <vulkan/vulkan_raii.hpp>

#include <vkrt/device.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vkrt {

class Profiler;
struct DeviceImpl;

struct BufferImpl {
    DeviceImpl* dev = nullptr;
    vk::raii::Buffer buffer{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    void* mapped_ptr = nullptr;
    bool is_coherent = false;
    bool is_cached = false;
};

struct PipelineSlot {
    std::span<const std::uint32_t> spirv{};
    const char* name = nullptr;
    std::uint32_t push_bytes = 0u;
    bool pin_subgroup = true;
    bool compile_failed = false;
    vk::raii::ShaderModule shader{nullptr};
    vk::raii::PipelineLayout layout{nullptr};
    vk::raii::Pipeline pipeline{nullptr};
};

struct DeviceImpl {
    static constexpr std::size_t kComputeCmdCount = 4;
    static constexpr std::size_t kTransferCmdCount = 16;
    static constexpr std::size_t kKernelLutSize = 512;

    std::string device_name;
    DeviceKind kind = DeviceKind::Other;
    bool has_mem_budget = false;
    [[nodiscard]] bool is_discrete() const noexcept { return kind == DeviceKind::Discrete; }
    bool has_coopmat = false;
    bool has_coopmat_fp32 = false;
    std::uint32_t subgroup_size = 32u;
    std::uint32_t max_shared_mem = 0u;
    std::size_t usable_vram_bytes = 0;
    std::size_t free_host_bytes = 0;

    vk::raii::PhysicalDevice phys_device{nullptr};
    vk::PhysicalDeviceMemoryProperties mem_props{};
    std::uint32_t compute_family = 0;
    std::uint32_t transfer_family = 0;

    vk::raii::Device device{nullptr};
    vk::raii::Queue compute_queue{nullptr};
    vk::raii::Queue transfer_queue{nullptr};
    bool transfer_queue_shared = false;

    vk::raii::CommandPool compute_pool{nullptr};
    std::array<vk::raii::CommandBuffer, kComputeCmdCount> compute_cmds{nullptr, nullptr, nullptr, nullptr};
    std::array<std::uint64_t, kComputeCmdCount> compute_cmd_step{};
    std::size_t compute_cmd_idx = 0;
    bool recording_batch = false;
    bool compute_in_flight = false;
    vk::raii::Semaphore compute_timeline{nullptr};
    std::atomic<std::uint64_t> compute_step{0};

    vk::raii::CommandPool transfer_pool{nullptr};
    std::array<vk::raii::CommandBuffer, kTransferCmdCount> transfer_cmds{
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    vk::raii::Semaphore transfer_timeline{nullptr};
    vk::raii::Semaphore chunk_timeline{nullptr};
    std::uint64_t chunk_step = 0;
    std::atomic<std::uint64_t> highest_transfer_step{0};
    std::uint64_t compute_wait_step = 0;

    BufferImpl sync_staging{};
    std::size_t sync_staging_bytes = 0;
    ScratchArena default_arena{};

    std::vector<PipelineSlot> pipelines{};
    vk::raii::PipelineCache pipeline_cache{nullptr};
    std::string cache_path{};
    bool pipelines_dirty = false;
    std::array<const std::uint32_t*, kKernelLutSize> lut_keys{};
    std::array<std::uint32_t, kKernelLutSize> lut_slots{};
    std::unique_ptr<Profiler> profiler{};
};

// Allocates a raw Vulkan buffer + memory with optional host mapping and 64-bit BDA.
[[nodiscard]] bool allocate_raw_buffer(DeviceImpl& dev, std::size_t byte_len,
                                       vk::BufferUsageFlags usage,
                                       vk::MemoryPropertyFlags required_props,
                                       vk::MemoryPropertyFlags preferred_props,
                                       bool need_device_addr,
                                       BufferImpl& out_buf,
                                       std::uint64_t* out_addr = nullptr,
                                       vk::MemoryPropertyFlags avoid_props = {}) noexcept;

// Ends the active compute command buffer, submits it behind any pending transfer, and waits until idle.
[[nodiscard]] bool submit_compute_and_wait(DeviceImpl& dev) noexcept;

} // namespace vkrt
