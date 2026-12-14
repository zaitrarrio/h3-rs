// VSA kernels. fw_vsa_pool and fw_vsa_coarse are ports of
// h3-wgpu/src/shaders/vsa_pool.wgsl and vsa_coarse.wgsl; fw_vsa_qk8 of
// vsa_qk8.wgsl. fw_vsa_fine is Metal's fine stage: where wgpu runs the
// flash3 kernel in mode 1, Metal runs one thread per (query row, head) with
// an online softmax over the selected tiles' tokens (the flash kernel's
// gate term is the same `elementwise` op 20 the dense path uses, run after).
// Params for fw_vsa_fine: heads, seq, d, scale bits, pv8, tile, nb.
// Buffers: q, k, v, out, slot, sel, rowslot, vmean, vscale.

// fw_vsa_pool: tile means. One threadgroup per (tile, head); thread c < d
// averages column c of q, k, v over the tile's real tokens (slot stride
// `tile`, `bsz` real rows). Params: heads, seq, d, nb, tile.
kernel void fw_vsa_pool(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    device uint *slot [[buffer(4)]],
    device uint *bsz [[buffer(5)]],
    device float *pooled [[buffer(6)]], // [3][heads][nb][d]
    uint2 wid [[threadgroup_position_in_grid]],
    uint2 c [[thread_position_in_threadgroup]])
{
    uint t = wid.x;
    uint h = wid.y;
    if (c.x >= p[2]) { return; }
    uint n = bsz[t];
    float sq = 0.0f;
    float sk = 0.0f;
    float sv = 0.0f;
    for (uint i = 0u; i < n; i++) {
        uint idx = (h * p[1] + slot[t * p[4] + i]) * p[2] + c.x;
        sq = sq + q[idx];
        sk = sk + k[idx];
        sv = sv + v[idx];
    }
    float inv = 1.0f / float(max(n, 1u));
    uint o = (h * p[3] + t) * p[2] + c.x;
    uint plane = p[0] * p[3] * p[2];
    pooled[o] = sq * inv;
    pooled[plane + o] = sk * inv;
    pooled[2u * plane + o] = sv * inv;
}

// fw_vsa_coarse: one threadgroup per (query tile, head).
//   scores over all key tiles (mean q . mean k . scale); softmax ->
//   coarse[h][qt] = sum p . mean v (the gated pooled branch); then the
//   key-tile selection written as sel[(h*nb + qt)*(nb + 1)] = count, tile
//   ids after: a prefix query tile keeps every tile; a video query keeps
//   every prefix tile and, per region (start, end, topk), the top-k by
//   score, ties to the lower index — the set of `h3_core::vsa::select`.
// Params: heads, d, nb, nprefix, nregions, scale bits.
kernel void fw_vsa_coarse(
    constant uint *p [[buffer(0)]],
    device float *pooled [[buffer(1)]],
    device float *coarse [[buffer(2)]],
    device uint *sel [[buffer(3)]],
    device uint *regions [[buffer(4)]], // [nregions][4]: start, end, topk, _
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 wid [[threadgroup_position_in_grid]])
{
    threadgroup float sc[4096];
    threadgroup atomic_uint keep[128];
    threadgroup float red[256];
    threadgroup atomic_uint cnt;
    uint qt = wid.x;
    uint h = wid.y;
    uint plane = p[0] * p[2] * p[1];
    uint qb = (h * p[2] + qt) * p[1];
    if (tid.x < 128u) { atomic_store_explicit(&keep[tid.x], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -3.0e38f;
    for (uint kt = tid.x; kt < p[2]; kt += 256u) {
        uint kb = plane + (h * p[2] + kt) * p[1];
        float dot = 0.0f;
        for (uint c = 0u; c < p[1]; c++) { dot = fma(pooled[qb + c], pooled[kb + c], dot); }
        float s = dot * ubits(p[5]);
        sc[kt] = s;
        mx = fmax(mx, s);
    }
    red[tid.x] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid.x < st) { red[tid.x] = fmax(red[tid.x], red[tid.x + st]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0.0f;
    for (uint kt = tid.x; kt < p[2]; kt += 256u) { z = z + exp(sc[kt] - m); }
    red[tid.x] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid.x < st) { red[tid.x] = red[tid.x] + red[tid.x + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float zt = red[0];
    if (tid.x < p[1]) {
        float o = 0.0f;
        for (uint kt = 0u; kt < p[2]; kt++) {
            o = fma(exp(sc[kt] - m), pooled[2u * plane + (h * p[2] + kt) * p[1] + tid.x], o);
        }
        coarse[qb + tid.x] = o / zt;
    }
    // Float -> u32 with the same order.
    auto okey = [](float x) {
        uint b = as_type<uint>(x);
        return ((b & 0x80000000u) != 0u) ? ~b : (b | 0x80000000u);
    };
    // Selection.
    if (qt < p[3]) {
        for (uint kt = tid.x; kt < p[2]; kt += 256u) {
            atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed);
        }
    } else {
        for (uint kt = tid.x; kt < p[3]; kt += 256u) {
            atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed);
        }
        for (uint r = 0u; r < p[4]; r++) {
            uint start = regions[r * 4u];
            uint end = regions[r * 4u + 1u];
            uint topk = regions[r * 4u + 2u];
            if (topk >= end - start) {
                for (uint kt = start + tid.x; kt < end; kt += 256u) {
                    atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed);
                }
                continue;
            }
            // Largest key T with count(key >= T) >= topk, bit by bit from the top.
            uint t = 0u;
            for (int bit = 31; bit >= 0; bit--) {
                uint cand = t | (1u << uint(bit));
                if (tid.x == 0u) { atomic_store_explicit(&cnt, 0u, memory_order_relaxed); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint local = 0u;
                for (uint kt = start + tid.x; kt < end; kt += 256u) { if (okey(sc[kt]) >= cand) { local++; } }
                atomic_fetch_add_explicit(&cnt, local, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&cnt, memory_order_relaxed) >= topk) { t = cand; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint kt = start + tid.x; kt < end; kt += 256u) {
                if (okey(sc[kt]) > t) {
                    atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid.x == 0u) {
                uint n = 0u;
                for (uint kt = start; kt < end; kt++) { if (okey(sc[kt]) > t) { n++; } }
                for (uint kt = start; kt < end && n < topk; kt++) {
                    if (okey(sc[kt]) == t) {
                        atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed);
                        n++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.x == 0u) {
        uint base = (h * p[2] + qt) * (p[2] + 1u);
        uint n = 0u;
        for (uint kt = 0u; kt < p[2]; kt++) {
            if ((atomic_load_explicit(&keep[kt >> 5u], memory_order_relaxed) & (1u << (kt & 31u))) != 0u) {
                sel[base + 1u + n] = kt;
                n++;
            }
        }
        sel[base] = n;
    }
}

// fw_vsa_qk8: the INT8 Q.K^T rounding of the VSA fine stage, emulated in
// f32 (h3_core::vsa::qk8_round). mode 0: one threadgroup per head,
// kmean[h][c] = mean of K over the sequence. mode 1: one threadgroup per
// (tile, head): the scales max|q| / 127 and max|k - kmean| / 127 over the
// tile's real tokens, then q8 = round(q * (1/qs))*qs and
// k8 = round((k - kmean) * (1/ks))*ks (ties to even, clamped to +-127) for
// those tokens. Params: heads, seq, d, nb, te, mode.
kernel void fw_vsa_qk8(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device uint *slot [[buffer(3)]],
    device uint *bsz [[buffer(4)]],
    device float *kmean [[buffer(5)]],
    device float *q8 [[buffer(6)]],
    device float *k8 [[buffer(7)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float redq[256];
    threadgroup float redk[256];
    if (p[5] == 0u) {
        uint h = wid.x;
        if (tid.x >= p[2]) { return; }
        float acc = 0.0f;
        for (uint tok = 0u; tok < p[1]; tok++) {
            acc = acc + k[(h * p[1] + tok) * p[2] + tid.x];
        }
        kmean[h * p[2] + tid.x] = precise::divide(acc, float(p[1]));
        return;
    }
    uint t = wid.x;
    uint h = wid.y;
    uint n = bsz[t];
    uint total = n * p[2];
    float qm = 0.0f;
    float km = 0.0f;
    for (uint i = tid.x; i < total; i += 256u) {
        uint tok = slot[t * p[4] + i / p[2]];
        uint c = i % p[2];
        uint idx = (h * p[1] + tok) * p[2] + c;
        qm = fmax(qm, fabs(q[idx]));
        km = fmax(km, fabs(k[idx] - kmean[h * p[2] + c]));
    }
    redq[tid.x] = qm;
    redk[tid.x] = km;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid.x < s) {
            redq[tid.x] = fmax(redq[tid.x], redq[tid.x + s]);
            redk[tid.x] = fmax(redk[tid.x], redk[tid.x + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float qs = precise::divide(redq[0], 127.0f);
    float ks = precise::divide(redk[0], 127.0f);
    for (uint i = tid.x; i < total; i += 256u) {
        uint tok = slot[t * p[4] + i / p[2]];
        uint c = i % p[2];
        uint idx = (h * p[1] + tok) * p[2] + c;
        float qv = 0.0f;
        float kv = 0.0f;
        if (qs > 0.0f) { qv = clamp(rint(q[idx] * precise::divide(1.0f, qs)), -127.0f, 127.0f) * qs; }
        if (ks > 0.0f) { kv = clamp(rint((k[idx] - kmean[h * p[2] + c]) * precise::divide(1.0f, ks)), -127.0f, 127.0f) * ks; }
        q8[idx] = qv;
        k8[idx] = kv;
    }
}

// fw_vsa_fine: one thread per (query row, head), online softmax over the
// selected tiles' tokens. q/k/v are [heads, seq, d]; out is [seq, heads*d].
// With pv8 the P.V half follows the attn_pv8 oracle (log2 scores, ceil
// max, E4M3 P, V codes + mean + scale); without it, a plain online
// softmax. Params: heads, seq, d, scale bits, pv8, tile, nb.
kernel void fw_vsa_fine(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    device uint *slot [[buffer(5)]],
    device uint *sel [[buffer(6)]],
    device uint *rowslot [[buffer(7)]],
    device float *vmean [[buffer(8)]],
    device float *vscale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint h = gid.y;
    if (i >= p[1]) { return; }
    uint d = p[2];
    uint tile = p[5];
    uint nb = p[6];
    uint qt = rowslot[i] / tile;
    uint base = (h * nb + qt) * (nb + 1u);
    uint cnt = sel[base];
    float qr[128];
    float acc[128];
    for (uint c = 0u; c < d; c++) {
        qr[c] = q[(h * p[1] + i) * d + c];
        acc[c] = 0.0f;
    }
    if (p[4] != 0u) {
        // FP8 P.V: two passes over the kept keys in log2 units.
        float sl2 = ubits(p[3]) * 1.4426950408889634f;
        float m = -1e30f;
        for (uint j = 0u; j < cnt; j++) {
            uint kt = sel[base + 1u + j];
            for (uint s = 0u; s < tile; s++) {
                uint tok = slot[kt * tile + s];
                if (tok == 0xffffffffu) { continue; }
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], k[(h * p[1] + tok) * d + c], dot); }
                m = fmax(m, dot * sl2);
            }
        }
        float mi = ceil(m);
        float l = 0.0f;
        for (uint j = 0u; j < cnt; j++) {
            uint kt = sel[base + 1u + j];
            for (uint s = 0u; s < tile; s++) {
                uint tok = slot[kt * tile + s];
                if (tok == 0xffffffffu) { continue; }
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], k[(h * p[1] + tok) * d + c], dot); }
                float pr = exp2(dot * sl2 - mi + 6.0f);
                l = l + pr;
                float p8 = e4m3_decode(e4m3_sat(pr));
                for (uint c = 0u; c < d; c++) { acc[c] = fma(p8, v[(h * p[1] + tok) * d + c], acc[c]); }
            }
        }
        float inv = 0.0f;
        if (l > 0.0f) { inv = vscale[h] / l; }
        for (uint c = 0u; c < d; c++) { out[(i * p[0] + h) * d + c] = acc[c] * inv + vmean[h * d + c]; }
        return;
    }
    float scale = ubits(p[3]);
    for (uint c = 0u; c < d; c++) { qr[c] = qr[c] * scale; }
    float m = -3.0e38f;
    float l = 0.0f;
    for (uint j = 0u; j < cnt; j++) {
        uint kt = sel[base + 1u + j];
        for (uint s = 0u; s < tile; s++) {
            uint tok = slot[kt * tile + s];
            if (tok == 0xffffffffu) { continue; }
            float dot = 0.0f;
            for (uint c = 0u; c < d; c++) { dot = fma(qr[c], k[(h * p[1] + tok) * d + c], dot); }
            float mt = fmax(m, dot);
            float corr = exp(m - mt);
            l = l * corr;
            for (uint c = 0u; c < d; c++) { acc[c] = acc[c] * corr; }
            float pj = exp(dot - mt);
            l = l + pj;
            for (uint c = 0u; c < d; c++) { acc[c] = fma(pj, v[(h * p[1] + tok) * d + c], acc[c]); }
            m = mt;
        }
    }
    float inv = 0.0f;
    if (l > 0.0f) { inv = 1.0f / l; }
    for (uint c = 0u; c < d; c++) { out[(i * p[0] + h) * d + c] = acc[c] * inv; }
}
