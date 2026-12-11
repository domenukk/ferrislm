/*! ---
name: mxfp4_core
description: "Bit-exact branchless OCP MXFP4 (E2M1 4-bit signed float + E8M0 shared exponent) decode and 8-element dot helpers shared by qmv_mxfp4_fp8 and moe_mxfp4."
--- */

const MXFP4_E2M1_ONE_HALF_BITS: u32 = 0x3F000000u;
const MXFP4_E8M0_ZERO_SUBNORMAL_BITS: u32 = 0x00400000u;
const MXFP4_E8M0_MAX_EXP: u32 = 254u;

/// Branchless bit-exact decode of 4 packed 4-bit `E2M1` codes into `vec4<f32>`.
///
/// Exact table: `0..7 -> {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`, bit 3 negates non-zero values.
fn decode_e2m1_vec4(codes: vec4<u32>) -> vec4<f32> {
    let m = codes & vec4<u32>(7u);
    let sign = (codes & vec4<u32>(8u)) << vec4<u32>(28u);
    let normal_bits = vec4<u32>(MXFP4_E2M1_ONE_HALF_BITS) + (m << vec4<u32>(22u));
    let mag_bits = select(normal_bits, vec4<u32>(MXFP4_E2M1_ONE_HALF_BITS), m == vec4<u32>(1u));
    let bits = select(sign | mag_bits, vec4<u32>(0u), m == vec4<u32>(0u));
    return bitcast<vec4<f32>>(bits);
}

/// Branchless bit-exact decode of one 4-bit `E2M1` code (`0..16`).
fn decode_e2m1(code: u32) -> f32 {
    let m = code & 7u;
    let sign = (code & 8u) << 28u;
    let normal_bits = MXFP4_E2M1_ONE_HALF_BITS + (m << 22u);
    let mag_bits = select(normal_bits, MXFP4_E2M1_ONE_HALF_BITS, m == 1u);
    let bits = select(sign | mag_bits, 0u, m == 0u);
    return bitcast<f32>(bits);
}

/// Bit-exact decode of an 8-bit `E8M0` shared exponent byte into its `f32` power-of-two scale,
/// matching `flm_quant::e8m0_to_f32` (`0 -> 2^-127`, `1..=254 -> 2^(b - 127)`, `255 -> 2^127`).
fn decode_e8m0(byte_val: u32) -> f32 {
    let b = byte_val & 0xFFu;
    let clamped = min(b, MXFP4_E8M0_MAX_EXP);
    let bits = select(clamped << 23u, MXFP4_E8M0_ZERO_SUBNORMAL_BITS, b == 0u);
    return bitcast<f32>(bits);
}

/// Dot product of 8 packed `E2M1` nibbles inside one `u32` word with two `vec4<f32>` activations.
fn mx_dot_word_x8(word: u32, x_lo: vec4<f32>, x_hi: vec4<f32>) -> f32 {
    let lo_codes = vec4<u32>(
        word & 0x0Fu,
        (word >> 4u) & 0x0Fu,
        (word >> 8u) & 0x0Fu,
        (word >> 12u) & 0x0Fu,
    );
    let hi_codes = vec4<u32>(
        (word >> 16u) & 0x0Fu,
        (word >> 20u) & 0x0Fu,
        (word >> 24u) & 0x0Fu,
        (word >> 28u) & 0x0Fu,
    );
    return dot(decode_e2m1_vec4(lo_codes), x_lo) + dot(decode_e2m1_vec4(hi_codes), x_hi);
}
