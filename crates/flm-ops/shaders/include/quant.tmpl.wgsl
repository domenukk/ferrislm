/*! ---
name: quant
description: "Shared Q8_1 integer dot-product helpers (q8_dot4_fallback, q8_dot8_word) for 4-bit weight words against Q8_1 activations, shared by qgemv_core.tmpl.wgsl and qmm_small_m_core.tmpl.wgsl."
params:
  - HAS_PACKED_DOT4 = bool
--- */

fn q8_dot4_fallback(w_i8x4: u32, x_i8x4: u32) -> i32 {
    let x_s32 = bitcast<i32>(x_i8x4);
    let w0 = i32(w_i8x4 & 0xFFu);
    let w1 = i32((w_i8x4 >> 8u) & 0xFFu);
    let w2 = i32((w_i8x4 >> 16u) & 0xFFu);
    let w3 = i32((w_i8x4 >> 24u) & 0xFFu);
    let x0 = extractBits(x_s32, 0u, 8u);
    let x1 = extractBits(x_s32, 8u, 8u);
    let x2 = extractBits(x_s32, 16u, 8u);
    let x3 = extractBits(x_s32, 24u, 8u);
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
}

fn q8_dot8_word(w_u32: u32, x_i8x4_lo: u32, x_i8x4_hi: u32) -> i32 {
    let even_nibbles = w_u32 & 0x0F0F0F0Fu;
    let odd_nibbles = (w_u32 >> 4u) & 0x0F0F0F0Fu;
    let w_i8x4_lo = (even_nibbles & 0x00FFu)
        | ((odd_nibbles & 0x00FFu) << 8u)
        | (((even_nibbles >> 8u) & 0x00FFu) << 16u)
        | (((odd_nibbles >> 8u) & 0x00FFu) << 24u);
    let w_i8x4_hi = ((even_nibbles >> 16u) & 0x00FFu)
        | (((odd_nibbles >> 16u) & 0x00FFu) << 8u)
        | (((even_nibbles >> 24u) & 0x00FFu) << 16u)
        | (((odd_nibbles >> 24u) & 0x00FFu) << 24u);
//!if HAS_PACKED_DOT4
    return dot4I8Packed(w_i8x4_lo, x_i8x4_lo) + dot4I8Packed(w_i8x4_hi, x_i8x4_hi);
//!else
    return q8_dot4_fallback(w_i8x4_lo, x_i8x4_lo) + q8_dot4_fallback(w_i8x4_hi, x_i8x4_hi);
//!endif
}
