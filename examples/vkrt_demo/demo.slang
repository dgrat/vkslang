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
