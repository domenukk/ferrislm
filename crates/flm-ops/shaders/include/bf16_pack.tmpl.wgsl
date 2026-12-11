/*! ---
name: bf16_pack
description: "Shared F32 to round-to-nearest-even BF16 u16/u32 packing helpers for WGSL kernels."
--- */

/// Converts an `f32` value into a round-to-nearest-even 16-bit BF16 code stored in the low 16 bits of a `u32`.
fn f32_to_bf16_rne_u16(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return ((bits >> 16u) | 0x0040u) & 0xFFFFu;
    }
    let lsb = (bits >> 16u) & 1u;
    let rounded = bits + 0x7FFFu + lsb;
    return (rounded >> 16u) & 0xFFFFu;
}

/// Packs two `f32` values into a single `u32` word containing two 16-bit BF16 values (`v0` in low 16 bits, `v1` in high 16 bits).
fn pack_f32_pair_to_bf16_u32(v0: f32, v1: f32) -> u32 {
    return f32_to_bf16_rne_u16(v0) | (f32_to_bf16_rne_u16(v1) << 16u);
}
