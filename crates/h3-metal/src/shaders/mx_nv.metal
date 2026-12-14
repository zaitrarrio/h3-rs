// MXFP8 / NVFP4 activation-rounding kernels. Ports of
// h3-wgpu/src/shaders/mx_act.wgsl, nv_amax.wgsl and nv_act.wgsl.

// fw_mx_act: the activation side of MXFP8 W8A8 (h3_core::quant::Mxfp8::
// round_rows). One thread per 32-column block: round the block to bf16
// (what the device stores), take the block maximum, pick the E8M0 scale
// that keeps it within 448, quantize each value to E4M3 (round to nearest
// even, saturate) and write the decoded value.
// Params: blocks, x_off.
kernel void fw_mx_act(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint blk = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (blk >= p[0]) { return; }
    uint base = blk * 32u;
    float amax = 0.0f;
    for (uint j = 0u; j < 32u; j++) {
        float v = fabs(bf16_round(x[p[1] + base + j]));
        if (v > amax || v != v) { amax = v; }
    }
    // E8M0 from the block max: the smallest power of two with amax * 2^-e <= 448.
    int bits = int(as_type<uint>(amax));
    int e0 = ((bits >> 23) & 0xFF) - 135;
    float threshold = as_type<float>(uint((e0 + 135) << 23) | 0x600000u);
    int e = e0;
    if (amax > threshold) { e = e + 1; }
    e = max(e, -127);
    float inv = as_type<float>(uint((127 - e) << 23));
    float scale = as_type<float>(uint((e + 127) << 23));
    for (uint j = 0u; j < 32u; j++) {
        float v = bf16_round(x[p[1] + base + j]);
        out[base + j] = e4m3_decode(e4m3_sat(v * inv)) * scale;
    }
}

// fw_nv_amax: one pass of max |bf16(x)| (the NVFP4 activation recipe's
// tensor maximum, h3_core::quant::Nvfp4::round_rows). Threadgroup g reduces
// elements [g*chunk, (g+1)*chunk) of x[x_off..x_off + n] into part[g]; run
// it again on the partials (`round` = 0 there: they are already bf16)
// until one is left. A tree in threadgroup memory, no atomics.
// Params: n, x_off, chunk, round, out_off.
kernel void fw_nv_amax(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device float *part [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float red[256];
    uint g = tg.y * grid.x + tg.x;
    uint start = g * p[2];
    uint end = min(start + p[2], p[0]);
    float m = 0.0f;
    for (uint i = start + tid.x; i < end; i += 256u) {
        float v = x[p[1] + i];
        if (p[3] != 0u) { v = bf16_round(v); }
        v = fabs(v);
        if (v > m || v != v) { m = v; }
    }
    red[tid.x] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid.x < s) {
            float o = red[tid.x + s];
            if (o > red[tid.x] || o != o) { red[tid.x] = o; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid.x == 0u) { part[p[4] + g] = red[0]; }
}

// fw_nv_act: the activation side of NVFP4 W4A4 (h3_core::quant::Nvfp4::
// round_rows). One thread per 16-column block: round to bf16, take the
// block maximum, its E4M3 scale `e4m3(amax_b / 6 * encode)` with
// encode = 2688 / amax (the tensor maximum in amax[0], from fw_nv_amax),
// each value's E2M1 code `e2m1(v * (encode / scale))`, and write the
// decoded value `e2m1 * scale * decode`; with p[2] set (the bits of a fixed
// encode scale, Nvfp4::act_scale) encode = p[2] and decode = 1 / encode.
// Params: blocks, x_off, fixed encode bits.
kernel void fw_nv_act(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device float *amax [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint blk = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (blk >= p[0]) { return; }
    uint base = blk * 16u;
    float enc = 0.0f;
    float dec = 0.0f;
    if (p[2] != 0u) {
        // A fixed encode scale (Nvfp4::act_scale, nvfp4_fixed): decode = 1 / encode.
        enc = as_type<float>(p[2]);
        dec = div_rn(1.0f, enc);
    } else {
        float t_max = amax[0];
        if (t_max > 0.0f && t_max < 3.4e38f) { enc = div_rn(2688.0f, t_max); dec = div_rn(t_max, 2688.0f); }
    }
    float bmax = 0.0f;
    for (uint j = 0u; j < 16u; j++) {
        float v = fabs(bf16_round(x[p[1] + base + j]));
        if (v > bmax || v != v) { bmax = v; }
    }
    float sf = e4m3_decode(e4m3_sat(div_rn(bmax, 6.0f) * enc));
    float t = 0.0f;
    if (sf > 0.0f) { t = div_rn(enc, sf); }
    for (uint j = 0u; j < 16u; j++) {
        float v = bf16_round(x[p[1] + base + j]);
        float q = 0.0f;
        if (sf > 0.0f) { q = e2m1_value(v * t); }
        out[base + j] = q * sf * dec;
    }
}
