/*! ---
name: metal_q4_decode_common
description: "Shared Apple Metal MSL 4-bit affine decode helpers: zero-shift power-of-2 nibble unpack, bf16x2 scale/bias decode, and NaN-preserving SwiGLU/GeGLU activations."
--- */

constant float4 Q4_POW2_SCALE = float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f);
constant float Q4_SQRT_2_OVER_PI = 0.7978845608028654f;
constant float Q4_GELU_TANH_COEFF = 0.044715f;
constant float Q4_TANH_CLAMP = 10.0f;
constant float Q4_SIGMOID_CLAMP = 80.0f;

// Exact 0-ULP IEEE-754 FP32 dot product of 8 LSB-first 4-bit nibbles against
// pre-scaled activations `v0 * Q4_POW2_SCALE` and `v1 * Q4_POW2_SCALE`.
inline float q4_dot_u32_prescaled(uint w, float4 x0_s, float4 x1_s) {
    const ushort lo = ushort(w);
    const ushort hi = ushort(w >> 16u);
    const float4 q0 = float4(
        float(lo & ushort(0x000Fu)),
        float(lo & ushort(0x00F0u)),
        float(lo & ushort(0x0F00u)),
        float(lo & ushort(0xF000u))
    );
    const float4 q1 = float4(
        float(hi & ushort(0x000Fu)),
        float(hi & ushort(0x00F0u)),
        float(hi & ushort(0x0F00u)),
        float(hi & ushort(0xF000u))
    );
    return dot(q0, x0_s) + dot(q1, x1_s);
}

inline float q4_dot_u2_prescaled(
    uint2 w,
    float4 x0_s,
    float4 x1_s,
    float4 x2_s,
    float4 x3_s
) {
    return q4_dot_u32_prescaled(w.x, x0_s, x1_s) + q4_dot_u32_prescaled(w.y, x2_s, x3_s);
}

inline float q4_x_sum16(float4 v0, float4 v1, float4 v2, float4 v3) {
    const float4 s = (v0 + v1) + (v2 + v3);
    return (s.x + s.y) + (s.z + s.w);
}

inline float2 q4_unpack_bf16x2(uint sb) {
    return float2(as_type<float>(sb << 16u), as_type<float>(sb & 0xFFFF0000u));
}

inline float q4_unpack_bf16_at_byte(uint word, uint byte_off) {
    const uint bits = (word >> ((byte_off & 2u) * 8u)) & 0xFFFFu;
    return as_type<float>(bits << 16u);
}

// Bitwise IEEE-754 checks are immune to Metal fast-math optimizations so Trap T1 guards always fire.
inline bool q4_is_nan_f32(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool q4_is_non_finite_f32(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) >= 0x7F800000u;
}

inline float4 q4_silu_f4(float4 v) {
    return v / (1.0f + exp(-v));
}

inline float4 q4_geglu_gate_f4(float4 v) {
    const float4 inner = Q4_SQRT_2_OVER_PI * (v + Q4_GELU_TANH_COEFF * v * v * v);
    const float4 cx = clamp(inner, -Q4_TANH_CLAMP, Q4_TANH_CLAMP);
    return v / (1.0f + exp(-2.0f * cx));
}

inline float q4_clamped_swiglu_f32(float raw_gate, float raw_up, float lim) {
    const bool clamp_on = lim > 0.0f;
    const float safe_lim = fmax(lim, 0.0f);
    const float gv = clamp_on
        ? (q4_is_nan_f32(raw_gate) ? raw_gate : fmin(raw_gate, safe_lim))
        : raw_gate;
    const float uv = clamp_on
        ? (q4_is_nan_f32(raw_up) ? raw_up : clamp(raw_up, -safe_lim, safe_lim))
        : raw_up;
    const float sig_in = q4_is_nan_f32(gv) ? gv : clamp(gv, -Q4_SIGMOID_CLAMP, Q4_SIGMOID_CLAMP);
    return (gv / (1.0f + exp(-sig_in))) * uv;
}

inline float4 q4_clamped_swiglu_f4(float4 g, float4 u, float lim) {
    return float4(
        q4_clamped_swiglu_f32(g.x, u.x, lim),
        q4_clamped_swiglu_f32(g.y, u.y, lim),
        q4_clamped_swiglu_f32(g.z, u.z, lim),
        q4_clamped_swiglu_f32(g.w, u.w, lim)
    );
}
