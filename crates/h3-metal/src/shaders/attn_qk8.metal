// fw_attn_qk8: the INT8 Q.K^T rounding of dense attention, emulated in f32
// (h3_core::vsa::attn_qk8_round). Port of h3-wgpu/src/shaders/attn_qk8.wgsl.
// mode 0: one threadgroup per KV head, kmean[h][c] = mean of K over the keys.
// mode 1: one threadgroup per (64-row tile, head) of Q: qs = max|q| / 127
// over the tile, q8 = round(q * (1/qs))*qs. mode 2: the same for K per
// (tile, KV head) on k - kmean. Rounding ties to even, clamped to +-127.
// mode 3 / 4 (FP8 P.V, h3_core::vsa::attn_v8_round): with k = V, kmean its
// per-channel mean (mode 0 on V) and q8 unused: mode 3, one threadgroup per
// KV head, writes vscale[h] = max|v - mean| / 448 into k8[h]; mode 4, one
// threadgroup per (64-row tile, KV head), writes the unitless E4M3 codes of
// (v - mean) / vscale into q8 (reads the scale from k8[h]).
// Params: heads, kvh, sq, sk, d, mode.
kernel void fw_attn_qk8(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *kmean [[buffer(3)]],
    device float *q8 [[buffer(4)]],
    device float *k8 [[buffer(5)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float red[256];
    if (p[5] == 0u) {
        uint h = wid.x;
        if (tid.x >= p[4]) { return; }
        float acc = 0.0f;
        for (uint tok = 0u; tok < p[3]; tok++) {
            acc = acc + k[(h * p[3] + tok) * p[4] + tid.x];
        }
        kmean[h * p[4] + tid.x] = precise::divide(acc, float(max(p[3], 1u)));
        return;
    }
    if (p[5] == 3u) {
        uint h = wid.x;
        float mx = 0.0f;
        for (uint i = tid.x; i < p[3] * p[4]; i += 256u) {
            mx = fmax(mx, fabs(k[h * p[3] * p[4] + i] - kmean[h * p[4] + i % p[4]]));
        }
        red[tid.x] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid.x < s) { red[tid.x] = fmax(red[tid.x], red[tid.x + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid.x == 0u) { k8[h] = red[0] / 448.0f; }
        return;
    }
    if (p[5] == 4u) {
        uint t = wid.x;
        uint h = wid.y;
        uint row0 = t * 64u;
        uint rows = min(64u, p[3] - row0);
        uint base = (h * p[3] + row0) * p[4];
        float sc = k8[h];
        float inv = 0.0f;
        if (sc > 0.0f) { inv = precise::divide(1.0f, sc); }
        for (uint i = tid.x; i < rows * p[4]; i += 256u) {
            uint c = i % p[4];
            q8[base + i] = e4m3_decode(e4m3_sat((k[base + i] - kmean[h * p[4] + c]) * inv));
        }
        return;
    }
    uint t = wid.x;
    uint h = wid.y;
    uint rows_total = (p[5] == 1u) ? p[2] : p[3];
    uint row0 = t * 64u;
    uint rows = min(64u, rows_total - row0);
    uint base = (h * rows_total + row0) * p[4];
    uint total = rows * p[4];
    float mx = 0.0f;
    for (uint i = tid.x; i < total; i += 256u) {
        uint c = i % p[4];
        float v = 0.0f;
        if (p[5] == 1u) { v = q[base + i]; } else { v = k[base + i] - kmean[h * p[4] + c]; }
        mx = fmax(mx, fabs(v));
    }
    red[tid.x] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid.x < s) { red[tid.x] = fmax(red[tid.x], red[tid.x + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sc = precise::divide(red[0], 127.0f);
    for (uint i = tid.x; i < total; i += 256u) {
        uint c = i % p[4];
        float v = 0.0f;
        if (p[5] == 1u) { v = q[base + i]; } else { v = k[base + i] - kmean[h * p[4] + c]; }
        float r = 0.0f;
        if (sc > 0.0f) { r = clamp(rint(v * precise::divide(1.0f, sc)), -127.0f, 127.0f) * sc; }
        if (p[5] == 1u) { q8[base + i] = r; } else { k8[base + i] = r; }
    }
}
