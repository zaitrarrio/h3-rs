// fw_attention: one threadgroup = 64 query rows of one head, one thread
// per row; K/V stream through threadgroup memory BK keys at a time with an
// online softmax. Port of h3-wgpu/src/shaders/attention.wgsl (the fallback
// kernel; Metal v1 does not port flash3 — see docs/metal.md). GQA (query
// head h reads KV head h / group) and the causal mask (j > i + sk - sq).
// Output has heads merged ([sq, heads*d]). Params: heads, group, sq, sk,
// d, scale bits, causal, first head, first 64-row tile (the host splits a
// long call into chunks, one command buffer each, under the GPU watchdog).
// head_dim <= 128. BK = 16.
kernel void fw_attention(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 wid [[threadgroup_position_in_grid]])
{
    threadgroup float ks[2048];
    threadgroup float vs[2048];
    uint h = wid.y + p[7];
    uint kh = h / p[1];
    uint i = (wid.x + p[8]) * 64u + lid.x;
    bool live = i < p[2];
    uint d = p[4];
    float qr[128];
    float acc[128];
    for (uint c = 0u; c < 128u; c++) { qr[c] = 0.0f; acc[c] = 0.0f; }
    if (live) {
        for (uint c = 0u; c < d; c++) { qr[c] = q[(h * p[2] + i) * d + c] * ubits(p[5]); }
    }
    uint limit = p[3];
    if (p[6] != 0u && live) { limit = min(p[3], i + 1u + p[3] - p[2]); }
    float m = -3.0e38f;
    float l = 0.0f;
    float s[16];
    for (uint j0 = 0u; j0 < p[3]; j0 += 16u) {
        uint nk = min(16u, p[3] - j0);
        for (uint e = lid.x; e < 16u * d; e += 64u) {
            uint jj = e / d;
            float kv = 0.0f;
            float vv = 0.0f;
            if (jj < nk) {
                uint g = (kh * p[3] + j0 + jj) * d + (e % d);
                kv = k[g];
                vv = v[g];
            }
            ks[e] = kv;
            vs[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live && j0 < limit) {
            uint nkk = min(nk, limit - j0);
            float mt = m;
            for (uint jj = 0u; jj < nkk; jj++) {
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], ks[jj * d + c], dot); }
                s[jj] = dot;
                mt = fmax(mt, dot);
            }
            float corr = exp(m - mt);
            l = l * corr;
            for (uint c = 0u; c < d; c++) { acc[c] = acc[c] * corr; }
            for (uint jj = 0u; jj < nkk; jj++) {
                float pj = exp(s[jj] - mt);
                l = l + pj;
                for (uint c = 0u; c < d; c++) { acc[c] = fma(pj, vs[jj * d + c], acc[c]); }
            }
            m = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        float inv = 1.0f / l;
        for (uint c = 0u; c < d; c++) { out[(i * p[0] + h) * d + c] = acc[c] * inv; }
    }
}

// fw_attention_sg: one simdgroup per query row, eight rows per threadgroup
// (256 threads); lane l holds head dims 4l..4l+3 of q and of the output
// accumulator in registers (float4, never an indexed array: the per-thread
// qr[128] / acc[128] of fw_attention live in memory and made one 288p call
// run past a virtual Mac's GPU watchdog). Scores are simd_sum reductions;
// K / V stream through threadgroup memory BK keys at a time with an online
// softmax, key by key. Same params as fw_attention (p[8] counts 8-row
// tiles); head_dim <= 128.
kernel void fw_attention_sg(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 wid [[threadgroup_position_in_grid]])
{
    threadgroup float4 ks[16 * 32];
    threadgroup float4 vs[16 * 32];
    uint h = wid.y + p[7];
    uint kh = h / p[1];
    uint sq = p[2];
    uint sk = p[3];
    uint d = p[4];
    uint i = (wid.x + p[8]) * 8u + sg;
    bool live = i < sq;
    uint c0 = lane * 4u;
    float sc = ubits(p[5]);
    float4 qv = float4(0.0f);
    if (live) {
        uint b = (h * sq + i) * d;
        qv.x = c0 < d ? q[b + c0] * sc : 0.0f;
        qv.y = c0 + 1u < d ? q[b + c0 + 1u] * sc : 0.0f;
        qv.z = c0 + 2u < d ? q[b + c0 + 2u] * sc : 0.0f;
        qv.w = c0 + 3u < d ? q[b + c0 + 3u] * sc : 0.0f;
    }
    uint limit = sk;
    if (p[6] != 0u && live) { limit = min(sk, i + 1u + sk - sq); }
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint j0 = 0u; j0 < sk; j0 += 16u) {
        uint nk = min(16u, sk - j0);
        for (uint e = tid; e < 16u * 32u; e += 256u) {
            uint jj = e / 32u;
            uint cc = (e % 32u) * 4u;
            float4 kv = float4(0.0f);
            float4 vv = float4(0.0f);
            if (jj < nk) {
                uint g = (kh * sk + j0 + jj) * d;
                if (cc < d) { kv.x = k[g + cc]; vv.x = v[g + cc]; }
                if (cc + 1u < d) { kv.y = k[g + cc + 1u]; vv.y = v[g + cc + 1u]; }
                if (cc + 2u < d) { kv.z = k[g + cc + 2u]; vv.z = v[g + cc + 2u]; }
                if (cc + 3u < d) { kv.w = k[g + cc + 3u]; vv.w = v[g + cc + 3u]; }
            }
            ks[e] = kv;
            vs[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live && j0 < limit) {
            uint nkk = min(nk, limit - j0);
            for (uint jj = 0u; jj < nkk; jj++) {
                float s = simd_sum(dot(qv, ks[jj * 32u + lane]));
                float mn = fmax(m, s);
                float corr = exp(m - mn);
                float pj = exp(s - mn);
                l = l * corr + pj;
                acc = acc * corr + pj * vs[jj * 32u + lane];
                m = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        float inv = 1.0f / l;
        uint b = (i * p[0] + h) * d;
        if (c0 < d) { out[b + c0] = acc.x * inv; }
        if (c0 + 1u < d) { out[b + c0 + 1u] = acc.y * inv; }
        if (c0 + 2u < d) { out[b + c0 + 2u] = acc.z * inv; }
        if (c0 + 3u < d) { out[b + c0 + 3u] = acc.w * inv; }
    }
}
