/*! ---
name: activation
description: "Common activation functions for ferrisLM WGSL kernels"
types:
  - Scalar = enum(f32, f16)
--- */

const ERF_P: f32 = 0.3275911;
const ERF_A1: f32 = 0.254829592;
const ERF_A2: f32 = -0.284496736;
const ERF_A3: f32 = 1.421413741;
const ERF_A4: f32 = -1.453152027;
const ERF_A5: f32 = 1.061405429;
const SQRT_2_INV: f32 = 0.7071067811865475; // 1 / sqrt(2)
const SQRT_2_OVER_PI: f32 = 0.7978845608028654; // sqrt(2 / pi)
const GELU_TANH_COEFF: f32 = 0.044715;

// Abramowitz & Stegun 7.1.26 rational approximation for erf(x)
fn erf_approx_f32(x: f32) -> f32 {
    let sign = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + ERF_P * ax);
    let poly = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let y = 1.0 - poly * exp(-ax * ax);
    return sign * y;
}

fn gelu_erf(x: Scalar) -> Scalar {
    let xf = f32(x);
    return Scalar(0.5 * xf * (1.0 + erf_approx_f32(xf * SQRT_2_INV)));
}

fn tanh_approx_f32(x: f32) -> f32 {
    let cx = clamp(x, -10.0, 10.0);
    let exp2x = exp(2.0 * cx);
    return (exp2x - 1.0) / (exp2x + 1.0);
}

fn gelu_tanh(x: Scalar) -> Scalar {
    let xf = f32(x);
    let inner = SQRT_2_OVER_PI * (xf + GELU_TANH_COEFF * xf * xf * xf);
    return Scalar(0.5 * xf * (1.0 + tanh_approx_f32(inner)));
}

fn sigmoid_f32(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn silu_f32(x: f32) -> f32 {
    return x * sigmoid_f32(x);
}

fn dsilu_f32(x: f32) -> f32 {
    let s = sigmoid_f32(x);
    return s * (1.0 + x * (1.0 - s));
}

fn silu(x: Scalar) -> Scalar {
    return Scalar(silu_f32(f32(x)));
}

fn sigmoid(x: Scalar) -> Scalar {
    return Scalar(sigmoid_f32(f32(x)));
}

fn bf16_lo_to_f32(word: u32) -> f32 {
    return bitcast<f32>((word & 0xFFFFu) << 16u);
}

fn bf16_hi_to_f32(word: u32) -> f32 {
    return bitcast<f32>(word & 0xFFFF0000u);
}

fn decode_bf16_word(word: u32, idx: u32) -> f32 {
    let half_bits = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return bitcast<f32>(half_bits << 16u);
}

fn bf16_pair_to_vec2(packed: u32) -> vec2<f32> {
    return vec2<f32>(bf16_lo_to_f32(packed), bf16_hi_to_f32(packed));
}

fn f32_to_bf16_u16(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let lsb = (bits >> 16u) & 1u;
    let rounded = bits + 0x7FFFu + lsb;
    return (rounded >> 16u) & 0xFFFFu;
}

fn vec2_to_bf16_pair(v: vec2<f32>) -> u32 {
    return f32_to_bf16_u16(v.x) | (f32_to_bf16_u16(v.y) << 16u);
}

fn is_nan(v: Scalar) -> bool {
//!match Scalar
//!case f16
    return v != v;
//!case f32
    let u = bitcast<u32>(v);
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
//!endmatch
}

fn is_nan_f32(v: f32) -> bool {
    let u = bitcast<u32>(v);
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}
