// Shared helpers, prepended to every Metal shader source by the Rust side
// (the WGSL twin is `h3-wgpu/src/shaders/common.wgsl`). Params arrive as a
// `constant uint *p` word array — floats as bits — so no struct layout has
// to agree between Rust and MSL.
#include <metal_stdlib>
using namespace metal;

inline float tanh_safe(float u) {
    // tanh via exp, clamped: WGSL tanh overflows to NaN on some drivers.
    float e = exp(-2.0f * fabs(u));
    return sign(u) * (1.0f - e) / (1.0f + e);
}
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
}
// erf, Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7).
inline float erf_approx(float x) {
    float s = sign(x);
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118f));
}
inline float silu(float x) {
    return x / (1.0f + exp(-x));
}
// Epilogue activation codes: 0 none, 1 gelu_tanh, 2 gelu_erf, 3 silu.
inline float act_f(float v, uint a) {
    if (a == 1u) { return gelu_tanh(v); }
    if (a == 2u) { return gelu_erf(v); }
    if (a == 3u) { return silu(v); }
    return v;
}
// f32 -> bf16 -> f32, round to nearest even (what the device stores).
inline float bf16_round(float v) {
    uint u = as_type<uint>(v);
    uint lsb = (u >> 16u) & 1u;
    u = u + 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}
// E4M3 code of v (cvt.rn.satfinite): returns the byte in the low 8 bits.
inline uint e4m3_sat(float v) {
    uint u = as_type<uint>(v);
    uint sign = (u >> 24u) & 0x80u;
    uint a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) { return sign | 0x7Fu; }
    if (a >= 0x43E00000u) { return sign | 0x7Eu; }
    if (a < 0x3C800000u) {
        uint m = (uint)rint(as_type<float>(a) * 512.0f);
        return sign | m;
    }
    int e = int(a >> 23u) - 127;
    uint m = (a >> 20u) & 7u;
    uint rem = a & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) == 1u)) {
        m = m + 1u;
        if (m == 8u) { m = 0u; e = e + 1; }
    }
    return sign | (uint(e + 7) << 3u) | m;
}
inline float e4m3_decode(uint b) {
    float sign = 1.0f;
    if ((b & 0x80u) != 0u) { sign = -1.0f; }
    int e = int((b >> 3u) & 0xFu);
    float m = float(b & 7u);
    if (e == 0) { return sign * m * (1.0f / 512.0f); }
    // The power of two by bitcast, not exp2 (fast math need not return it
    // exactly; nv_act.wgsl's twin): an off scale flips the E2M1 ties that a
    // unit activation scale makes common.
    return sign * (1.0f + m / 8.0f) * as_type<float>(uint(e - 7 + 127) << 23u);
}
// E2M1 value of v: round to nearest even, saturate at +-6 (cvt.rn.satfinite.e2m1x2).
inline float e2m1_value(float v) {
    float a = fabs(v);
    float q = 6.0f;
    if (a != a || a <= 0.25f) { q = 0.0f; }
    else if (a < 0.75f) { q = 0.5f; }
    else if (a <= 1.25f) { q = 1.0f; }
    else if (a < 1.75f) { q = 1.5f; }
    else if (a <= 2.5f) { q = 2.0f; }
    else if (a < 3.5f) { q = 3.0f; }
    else if (a <= 5.0f) { q = 4.0f; }
    if (v < 0.0f) { q = -q; }
    return q;
}
// a / b correctly rounded (round to nearest even), like Rust's `/` and
// CUDA's __fdiv_rn. Long division of the 24-bit significands for positive
// normal operands with a normal quotient; anything else falls back to `/`.
inline float div_rn(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    int ea = int(ua >> 23u);
    int eb = int(ub >> 23u);
    if (ea == 0 || eb == 0 || ea >= 255 || eb >= 255) { return a / b; }
    uint mb = (ub & 0x7FFFFFu) | 0x800000u;
    uint r = (ua & 0x7FFFFFu) | 0x800000u;
    int e = ea - eb + 127;
    if (r < mb) { r = r << 1u; e = e - 1; }
    // 25 quotient bits (24 + a guard bit), the remainder as the sticky bit.
    uint q = 0u;
    for (uint i = 0u; i < 25u; i++) {
        q = q << 1u;
        if (r >= mb) { r = r - mb; q = q | 1u; }
        r = r << 1u;
    }
    uint guard = q & 1u;
    q = q >> 1u;
    if (guard == 1u && (r != 0u || (q & 1u) == 1u)) { q = q + 1u; }
    if (q == 0x1000000u) { q = 0x800000u; e = e + 1; }
    if (e <= 0 || e >= 255) { return a / b; }
    return as_type<float>((uint(e) << 23u) | (q & 0x7FFFFFu));
}
inline float ubits(uint u) { return as_type<float>(u); }
// Weight loaders shared by the GEMM / conv kernels (the Rust side defines
// LOAD_W(i) per storage kind, expanding to one of these).
inline float load_w_f32(device uint *w, uint i) { return as_type<float>(w[i]); }
inline float load_w_f16(device uint *w, uint i) {
    half2 v = as_type<half2>(w[i >> 1u]);
    return ((i & 1u) == 0u) ? (float)v.x : (float)v.y;
}
inline float load_w_q8(device uint *w, device float *wscale, uint i, uint group) {
    uint b = (w[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
    int8_t code = (int8_t)b;
    return (float)code * wscale[i / group];
}
inline float load_w_q4(device uint *w, device float2 *wsz, uint i, uint group) {
    uint c = (w[i >> 3u] >> ((i & 7u) * 4u)) & 15u;
    float2 g = wsz[i / group];
    return (float(c) - g.y) * g.x;
}
