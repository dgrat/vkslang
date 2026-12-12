// =============================================================================
// vkrt_demo — "Hello World" for GPU compute with vkrt + Slang
//
// Purpose:
//   Shows how to run a Slang compute shader on a Vulkan 1.3 GPU from plain C++23
//   without touching a single Vulkan header, descriptor set, or pipeline object.
//   The GPU computes: out[i] = 2.5 * a[i] + (-0.75) * b[i] for 4096 floats.
//
// It demonstrates the two ways to use vkrt:
//   - Way 1 (Easy): CPU vectors in -> GPU computes -> CPU vector out (`vkrt::eval`).
//   - Way 2 (Fast): Data stays on the GPU + multiple GPU commands are submitted
//                   together in one batch with zero per-call allocation overhead.
// =============================================================================

#include <vkrt/eval.hpp>      // The vkrt runtime (zero Vulkan headers required!)
#include "demo_axpby_spv.hpp" // Auto-generated at build time from demo.slang

// Generated header location & contents:
//   `spv_header_gen` writes this file into the CMake build tree at:
//     <build_dir>/generated_shaders/vkrt_demo_shaders/demo_axpby_spv.hpp
//   (more generally: <build_dir>/generated_shaders/<slang_library_target>/<kernel>_spv.hpp)
//
//   From `demo.slang`, it automatically reflects the `In` and `Out` structs into
//   namespace `vkrt::slang` along with the typed kernel launcher `kDemoAxpby`:
//     namespace vkrt::slang {
//         struct DemoAxpbyIn  { FloatPtr a; FloatPtr b; Float2 alpha_beta; };
//         struct DemoAxpbyOut { Span<float> dst; };
//     }
//     inline constexpr vkrt::KernelSpec<vkrt::slang::DemoAxpbyIn, vkrt::slang::DemoAxpbyOut> kDemoAxpby = ...;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Helper: returns the largest difference between the GPU result and our CPU reference.
static float max_diff(std::span<const float> gpu, std::span<const float> cpu) noexcept {
    float worst = 0.0f;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        worst = std::fmax(worst, std::fabs(gpu[i] - cpu[i]));
    }
    return worst;
}

int main() {
    // -------------------------------------------------------------------------
    // Step 1: Open the GPU
    // -------------------------------------------------------------------------
    // Automatically picks the best Vulkan 1.3 compute GPU in the system.
    // If `!dev`, no compatible Vulkan 1.3 GPU was found.
    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vkrt_demo] GPU: %s (free VRAM: %.0f MiB)\n",
                dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // -------------------------------------------------------------------------
    // Step 2: Prepare test data in normal CPU RAM
    // -------------------------------------------------------------------------
    constexpr std::uint32_t kCount = 4096u;
    constexpr float kAlpha = 2.5f;
    constexpr float kBeta  = -0.75f;

    std::vector<float> a(kCount);
    std::vector<float> b(kCount);
    std::vector<float> expected(kCount); // Reference values to verify the GPU result
    for (std::uint32_t i = 0; i < kCount; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 10.0f;
        expected[i] = kAlpha * a[i] + kBeta * b[i];
    }

    // A "ScratchArena" is a reusable chunk of temporary GPU memory (1 MiB here).
    // Instead of slowly allocating/freeing GPU buffers over and over, we carve out
    // temporary slices in 0 ns and rewind the whole arena in one step when done.
    vkrt::ScratchArena arena = dev.create_arena(1ULL << 20);

    // How many workgroups does the shader need to cover `kCount` elements?
    // The shader uses 256 threads/group -> grid_linear_2d computes 4096 / 256 = 16 groups.
    const vkrt::Grid grid = kDemoAxpby.grid_linear_2d(kCount);

    // -------------------------------------------------------------------------
    // Way 1 (Easy): "Input in -> Result out" using vkrt::eval
    // -------------------------------------------------------------------------
    // Best for quick tools, tests, or one-off GPU jobs:
    //   - `stager.in(a)` automatically uploads your CPU vector into the GPU arena.
    //   - `stager.out_span(out_easy)` reserves GPU space and automatically downloads
    //     the result back into `out_easy` once the shader finishes.
    //   - When `vkrt::eval` returns, the arena is automatically reset to 0 bytes used.
    std::vector<float> out_easy(kCount, 0.0f);
    const bool ok_easy = vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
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
    // When running many shaders in a row (e.g. a simulation or neural network),
    // you don't want to copy over PCIe every time. Allocate persistent GPU buffers:
    vkrt::Buffer<float> gpu_a   = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> gpu_b   = dev.alloc_device<float>(kCount);
    vkrt::Buffer<float> gpu_out = dev.alloc_device<float>(kCount);

    // Upload inputs once (CPU -> GPU):
    if (!gpu_a.upload(a) || !gpu_b.upload(b)) {
        std::fprintf(stderr, "Upload to GPU failed.\n");
        return 1;
    }

    {
        // `ArenaScope`: anything allocated via `scope.alloc` is freed in 0 ns
        // at the closing `}` (it just resets an offset pointer).
        vkrt::ArenaScope scope = arena.scope();
        vkrt::ArenaView<float> gpu_tmp = scope.alloc<float>(kCount);

        // `Batch`: records multiple GPU commands (fill, launch, copy) into ONE submission.
        // At the closing `}`, the destructor submits the whole batch and waits for completion.
        vkrt::Batch batch = dev.batch();
        dev.fill(gpu_tmp.slice, 0u); // Zero-initialize the temporary GPU buffer

        // You can either pass `{...}` inline (like in Way 1) or construct the generated
        // `vkrt::slang::DemoAxpbyIn` / `DemoAxpbyOut` structs as explicit variables:
        const vkrt::slang::DemoAxpbyIn in{
            .a = gpu_a.addr(),
            .b = gpu_b.addr(),
            .alpha_beta = {kAlpha, kBeta},
        };
        const vkrt::slang::DemoAxpbyOut out{
            .dst = {gpu_tmp.slice.addr, kCount},
        };
        kDemoAxpby.launch(dev, grid, in, out);

        dev.copy(gpu_tmp.slice, gpu_out.slice()); // Copy result from temp buffer to gpu_out
    } // <- Batch is submitted & synced, and `gpu_tmp` is automatically freed here!

    // Download final result once (GPU -> CPU):
    std::vector<float> out_fast(kCount, 0.0f);
    if (!gpu_out.download(out_fast)) {
        std::fprintf(stderr, "Download from GPU failed.\n");
        return 1;
    }
    std::printf("[vkrt_demo] Way 2 (fast): out[0]=%.2f, out[10]=%.2f | max_err=%.2e\n",
                out_fast[0], out_fast[10], static_cast<double>(max_diff(out_fast, expected)));

    // Final check: verify both ways match our CPU reference.
    if (max_diff(out_easy, expected) > 1e-5f || max_diff(out_fast, expected) > 1e-5f) {
        std::fprintf(stderr, "[vkrt_demo] ERROR: results do not match reference!\n");
        return 1;
    }
    std::printf("[vkrt_demo] OK\n");
    return 0;
}
