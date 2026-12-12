#include <vkrt/eval.hpp>
#include "demo_axpby_spv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Compile-time ABI checks for vkrt::ScalarPush, DevicePtr<T>, and generated kDemoAxpby.
static_assert(vkrt::PushArg<vkrt::DevicePtr<const float>>);
static_assert(vkrt::PushArg<vkrt::DevicePtr<float>>);
static_assert(!vkrt::PushArg<bool>, "Sub-32-bit types must be rejected by PushArg");
static_assert(!vkrt::PushArg<std::uint16_t>, "Sub-32-bit types must be rejected by PushArg");
static_assert(decltype(kDemoAxpby)::kPushBytes == 36u, "demo_axpby push-constant size must match Slang 36 B layout");

// Returns the maximum absolute difference between two float spans.
[[nodiscard]] float max_abs_err(std::span<const float> lhs, std::span<const float> rhs) noexcept {
    float err = 0.0f;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const float d = std::fabs(lhs[i] - rhs[i]);
        if (d > err) err = d;
    }
    return err;
}

} // namespace

int main() {
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "[vkrt_demo] No Vulkan 1.3 compute device found.\n");
        return 1;
    }
    std::printf("[vkrt_demo] Device: %s (discrete=%d, subgroup=%u, vram=%.1f MiB)\n",
                dev.name().data(), dev.is_discrete() ? 1 : 0, dev.subgroup_size(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    constexpr std::uint32_t kCount = 4096u;
    constexpr float kAlpha = 2.5f;
    constexpr float kBeta = -0.75f;
    std::vector<float> a_host(kCount);
    std::vector<float> b_host(kCount);
    std::vector<float> ref(kCount);
    for (std::uint32_t i = 0; i < kCount; ++i) {
        a_host[i] = static_cast<float>(i) * 0.25f - 10.0f;
        b_host[i] = static_cast<float>(i % 97u) * 0.5f + 1.0f;
        ref[i] = kAlpha * a_host[i] + kBeta * b_host[i];
    }

    vkrt::ScratchArena arena = dev.create_arena(1ULL << 20);

    // Mode A: "Input -> Result" auto-staging via vkrt::eval + ArenaStager.
    std::vector<float> out_mode_a(kCount, 0.0f);
    const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(kCount);
    if (!vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
            kDemoAxpby.launch(dev, grid,
                              {.a = stager.in(a_host), .b = stager.in(b_host), .alpha_beta = {kAlpha, kBeta}},
                              {.dst = stager.out_span(out_mode_a)});
        })) {
        std::fprintf(stderr, "[vkrt_demo] Mode A eval failed.\n");
        return 1;
    }
    const float err_a = max_abs_err(out_mode_a, ref);
    std::printf("[vkrt_demo] Mode A (eval auto-stage): max_err=%.2e, arena_used=%zu B, arena_peak=%zu B\n",
                static_cast<double>(err_a), arena.used(), arena.peak());

    // Mode B: Zero-overhead hotpath (persistent Buffer<T> + ScratchArena + Batch + copy/fill).
    vkrt::Buffer<float> buf_a = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> buf_b = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> buf_out = dev.alloc_device<float>(kCount);
    if (!buf_a.upload(a_host) || !buf_b.upload(b_host)) {
        std::fprintf(stderr, "[vkrt_demo] Buffer upload failed.\n");
        return 1;
    }

    {
        vkrt::ArenaScope scope = arena.scope();
        vkrt::ArenaView<float> tmp = scope.alloc<float>(kCount);
        vkrt::Batch batch = dev.batch();
        dev.fill(tmp.slice, 0u);
        kDemoAxpby.launch(dev, grid,
                          {.a = buf_a.addr(), .b = buf_b.addr(), .alpha_beta = {kAlpha, kBeta}},
                          {.dst = {tmp.slice.addr, kCount}});
        dev.copy(tmp.slice, buf_out.slice());
    }

    std::vector<float> out_mode_b(kCount, 0.0f);
    if (!buf_out.download(out_mode_b)) {
        std::fprintf(stderr, "[vkrt_demo] Buffer download failed.\n");
        return 1;
    }
    const float err_b = max_abs_err(out_mode_b, ref);
    std::printf("[vkrt_demo] Mode B (arena + batch):   max_err=%.2e, arena_used=%zu B, arena_peak=%zu B\n",
                static_cast<double>(err_b), arena.used(), arena.peak());

    if (err_a > 1e-5f || err_b > 1e-5f || arena.used() != 0u) {
        std::fprintf(stderr, "[vkrt_demo] Verification FAILED.\n");
        return 1;
    }
    std::printf("[vkrt_demo] OK\n");
    return 0;
}
