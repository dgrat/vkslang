// =============================================================================
// Purpose:
//   Minimal "Hello World" GPU compute shader written in Slang.
//   It computes a simple element-wise formula in parallel across the GPU:
//       dst[i] = alpha * a[i] + beta * b[i]
//
// How it connects to C++:
//   At build time, CMake compiles this file to SPIR-V (GPU machine code) AND
//   runs `spv_header_gen` to auto-generate "demo_axpby_spv.hpp". That header
//   contains matching C++ structs (DemoAxpbyIn, DemoAxpbyOut) and the ready-to-
//   launch kernel object `kDemoAxpby` — no manual descriptor sets or bindings!
// =============================================================================

// Number of GPU threads that run together in one workgroup (256 is a good default).
static const uint kThreadsPerGroup = 256u;

// A "Span" is simply a raw GPU pointer plus how many elements it points to
// (just like std::span in C++).
public struct Span<T> {
    public T*   data;
    public uint len;
};

// Read-only inputs passed from C++ directly via push constants.
// `a` and `b` are real 64-bit GPU memory addresses; `alpha_beta` are two floats.
//
// Rules for fields inside `In` and `Out` structs:
//   1. Every field must be at least 32 bits wide (`float`, `uint`, `int`, `T*`,
//      `float2`, `Span<T>`, ...). Do NOT use `bool` or 16-bit types here
//      (use `uint` flags instead) — C++ `PushArg` / `spv_header_gen` enforce this.
//   2. Combined size of `In` + `Out` must be <= 160 bytes (`vkrt::kMaxPushBytes`),
//      because both structs are sent directly as Vulkan push constants.
//   3. Note: `In` = read-only vs. `Out` = writable is an architectural convention
//      (enforced on the CPU side by `stager.in()` vs. `stager.out_span()`).
public struct DemoAxpbyIn {
    public float* a;
    public float* b;
    public float2 alpha_beta; // .x = alpha, .y = beta
};

// Writable output passed from C++ (where the shader stores its results).
public struct DemoAxpbyOut {
    public Span<float> dst;
};

// GPU compute entry point.
// Every dispatched workgroup runs this function on 256 threads at the same time.
//
// Strict `vkslang` / `spv_header_gen` entry-point contract (enforced at build time!):
//   - You MUST pass either:
//       * 2 `uniform` struct parameters: `(uniform MyIn input, uniform MyOut output)`
//         -> generates `kMyKernel.launch(dev, grid, input, output)`
//       * 1 `uniform` struct parameter:  `(uniform MyOut output)` (for in-place kernels)
//         -> generates `kMyKernel.launch(dev, grid, output)`
//   - 0 parameters, 3+ parameters, or loose non-struct uniforms (like `uniform uint n`)
//     are rejected by `spv_header_gen` and will fail the build.
//   - Register this function name in CMake with `add_kernel(<lib> demo_axpby)`.
[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID,     // Which workgroup we are in (x, y, z)
                uint local_id  : SV_GroupIndex,  // Which thread inside the group (0..255)
                uniform DemoAxpbyIn input,
                uniform DemoAxpbyOut output) {
    // 1. Compute the unique array index `i` that THIS thread is responsible for.
    //    (Using group_id.y * 65535 + group_id.x supports huge arrays > 16M elements.)
    let i = (group_id.y * 65535u + group_id.x) * kThreadsPerGroup + local_id;

    // 2. Bounds check: workgroups always launch in multiples of 256 threads.
    //    If the array length isn't a multiple of 256, extra threads must exit early
    //    so they don't read or write past the end of the buffer.
    if (i >= output.dst.len) return;

    // 3. The actual math — runs for all `i` simultaneously on the GPU!
    output.dst.data[i] = input.alpha_beta.x * input.a[i]
                       + input.alpha_beta.y * input.b[i];
}
