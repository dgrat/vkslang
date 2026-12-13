// =============================================================================
// vkrt_demo: "Hello World" for GPU compute with vkrt + Slang
//
// Purpose:
//   Runs `out[i] = 2.5 * a[i] + (-0.75) * b[i]` on a Vulkan 1.3 GPU from plain
//   C++23, with zero Vulkan headers or manual descriptor setup.
//
// Two execution paths & two parameter styles shown:
//   - Way 1 (Easy): CPU vectors in -> GPU runs -> CPU vector out (`vkrt::eval`),
//                   passing uniform structs inline (`{...}, {...}`).
//   - Way 2 (Fast): Persistent GPU buffers + `ScratchArena` + `Batch`,
//                   populating `DemoAxpbyArgs` fields dynamically.
// =============================================================================

#include <vkrt/eval.hpp>      // Runtime API (no Vulkan headers needed)
#include "demo_axpby_spv.hpp" // Auto-generated at build time from demo.slang

// Generated header location:
//   <build_dir>/generated_shaders/vkrt_demo_shaders/demo_axpby_spv.hpp
//   (pattern: <build_dir>/generated_shaders/<slang_lib>/<kernel>_spv.hpp)
//
// Generated C++ types from `demo.slang`:
//   using DemoAxpbyIn_t  = vkrt::slang::DemoAxpbyIn;  // { FloatPtr a; FloatPtr b; Float2 alpha_beta; }
//   using DemoAxpbyOut_t = vkrt::slang::DemoAxpbyOut; // { Span<float> dst; }
//   struct DemoAxpbyArgs { DemoAxpbyIn input; DemoAxpbyOut output; };
//   inline constexpr vkrt::Kernel<DemoAxpbyArgs, DemoAxpbyIn_t, DemoAxpbyOut_t> kDemoAxpby = ...;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Compares GPU output against CPU reference to verify correctness.
static float max_diff(std::span<const float> gpu, std::span<const float> cpu) noexcept {
    float worst = 0.0f;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        worst = std::fmax(worst, std::fabs(gpu[i] - cpu[i]));
    }
    return worst;
}

int main() {
    // Step 1: Open the best Vulkan 1.3 compute GPU on this machine.
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vkrt_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // Step 2: Prepare input arrays and a CPU reference in host RAM.
    constexpr std::uint32_t kCount = 4096u;
    constexpr float kAlpha = 2.5f;
    constexpr float kBeta  = -0.75f;

    std::vector<float> a(kCount);
    std::vector<float> b(kCount);
    std::vector<float> expected(kCount);
    for (std::uint32_t i = 0; i < kCount; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 10.0f;
        expected[i] = kAlpha * a[i] + kBeta * b[i];
    }

    // Pre-allocate 1 MiB of temporary GPU scratch memory so we avoid slow
    // per-call Vulkan allocations.
    vkrt::ScratchArena arena = dev.create_arena(1ULL << 20);

    // Compute how many 256-thread workgroups are needed to cover `kCount` items.
    const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(kCount);

    // -------------------------------------------------------------------------
    // Way 1 (Easy): Auto-stage CPU data with `vkrt::eval`
    // -------------------------------------------------------------------------
    // Use this for simple tools or one-off calls: `stager.in()` uploads inputs,
    // `stager.out_span()` downloads results, and the arena resets when done.
    std::vector<float> out_easy(kCount, 0.0f);
    const bool ok_easy = vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
        // Parameter style 1 (inline): pass each uniform struct directly as `{ ... }`,
        // or named as `{.input = {...}, .output = {...}}` (see Way 2 for dynamic `Args`).
        kDemoAxpby.launch(dev, grid,
                          {.a = stager.in(a), .b = stager.in(b), .alpha_beta = {kAlpha, kBeta}},
                          {.dst = stager.out_span(out_easy)});
    });
    if (!ok_easy) {
        std::fprintf(stderr, "Way 1 (vkrt::eval) failed.\n");
        return 1;
    }
    std::printf("[vkrt_demo] Way 1 (easy): out[0]=%.2f, out[10]=%.2f | max_err=%.2e\n",
                out_easy[0], out_easy[10], static_cast<double>(max_diff(out_easy, expected)));

    // -------------------------------------------------------------------------
    // Way 2 (Fast): Persistent GPU buffers + ScratchArena + Batch
    // -------------------------------------------------------------------------
    // Keep data in VRAM across many dispatches to avoid repeated PCIe copies.
    vkrt::Buffer<float> gpu_a   = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> gpu_b   = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> gpu_out = dev.alloc_device<float>(kCount);

    if (!gpu_a.upload(a) || !gpu_b.upload(b)) {
        std::fprintf(stderr, "Upload to GPU failed.\n");
        return 1;
    }

    {
        // RAII scope: `scope` rewinds `gpu_tmp` in 0 ns when leaving `{ ... }`,
        // so temporary VRAM cannot leak.
        vkrt::ArenaScope scope = arena.scope();
        vkrt::ArenaView<float> gpu_tmp = scope.alloc<float>(kCount);

        // RAII batch: groups fill, launch, and copy into one GPU submit to cut
        // driver overhead; the destructor submits and waits at `}`.
        vkrt::Batch batch = dev.batch();
        dev.fill(gpu_tmp.slice, 0u);

        // Parameter style 2 (dynamic `Args`): populate or update named shader parameters
        // (`args.input`, `args.output`, or `DemoAxpbyIn_t` / `DemoAxpbyOut_t`) at runtime.
        DemoAxpbyArgs args{};
        args.input.a          = gpu_a.addr();
        args.input.b          = gpu_b.addr();
        args.input.alpha_beta = {kAlpha, kBeta};
        args.output.dst       = {gpu_tmp.slice.addr, kCount};
        kDemoAxpby.launch(dev, grid, args);

        dev.copy(gpu_tmp.slice, gpu_out.slice());
    } // RAII cleanup: `batch` submits & syncs first, then `scope` frees `gpu_tmp`.

    // Download the final result once from GPU to CPU.
    std::vector<float> out_fast(kCount, 0.0f);
    if (!gpu_out.download(out_fast)) {
        std::fprintf(stderr, "Download from GPU failed.\n");
        return 1;
    }
    std::printf("[vkrt_demo] Way 2 (fast): out[0]=%.2f, out[10]=%.2f | max_err=%.2e\n",
                out_fast[0], out_fast[10], static_cast<double>(max_diff(out_fast, expected)));

    if (max_diff(out_easy, expected) > 1e-5f || max_diff(out_fast, expected) > 1e-5f) {
        std::fprintf(stderr, "[vkrt_demo] ERROR: results do not match reference!\n");
        return 1;
    }
    std::printf("[vkrt_demo] OK\n");
    return 0;
}
