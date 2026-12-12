static const uint kDemoThreads = 256u;

public struct Span<T> {
    public T*   data;
    public uint len;
};

public struct DemoAxpbyIn {
    public float* a;
    public float* b;
    public float2 alpha_beta;
};

public struct DemoAxpbyOut {
    public Span<float> dst;
};

// Standalone elementwise linear combination dst[i] = alpha * a[i] + beta * b[i] (36 B push constants).
[shader("compute")][numthreads(256, 1, 1)]
void demo_axpby(uint3 group_id : SV_GroupID, uint local_id : SV_GroupIndex,
                uniform DemoAxpbyIn input, uniform DemoAxpbyOut output) {
    let idx = (group_id.y * 65535u + group_id.x) * kDemoThreads + local_id;
    if (idx >= output.dst.len) return;
    let av = (uint64_t(input.a) != 0ull) ? input.a[idx] : 0.0;
    let bv = (uint64_t(input.b) != 0ull) ? input.b[idx] : 0.0;
    output.dst.data[idx] = input.alpha_beta.x * av + input.alpha_beta.y * bv;
}
