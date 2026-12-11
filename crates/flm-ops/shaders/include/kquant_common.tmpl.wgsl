/*! ---
name: kquant_common
description: "Parameter-free helpers shared by every K-quant / I-quant decoder (qgemv_core MMV bodies, kquant_block, mmq): the 16-entry IQ4_NL / IQ4_XS non-linear codebook and the 12-byte 6-bit packed (scale, min) header unpack used by Q4_K and Q5_K super-blocks (L137.B.1, L148.A.1)."
--- */

/// `kvalues_iq4nl` Gaussian-quantile codebook shared by `IQ4_NL` and `IQ4_XS` (`ggml-common.h`).
const K_IQ4_NL: array<i32, 16> = array<i32, 16>(
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
);

/// Unpacks 6-bit `(scale_j, min_j)` for a `Q4_K` / `Q5_K` sub-block `j in 0..7` from the 12-byte
/// packed `scales[0..11]` header (`w0 = scales[0..3]`, `w1 = scales[4..7]`, `w2 = scales[8..11]`),
/// mirroring `flm_quant::get_scale_min_k4`.
fn unpack_q4_k_scale_min(j: u32, w0: u32, w1: u32, w2: u32) -> vec2<u32> {
    if (j < 4u) {
        let shift = j * 8u;
        let sc = (w0 >> shift) & 63u;
        let m = (w1 >> shift) & 63u;
        return vec2<u32>(sc, m);
    }
    let shift_hi = (j - 4u) * 8u;
    let byte_j_plus_4 = (w2 >> shift_hi) & 0xFFu;
    let byte_j_minus_4 = (w0 >> shift_hi) & 0xFFu;
    let byte_j = (w1 >> shift_hi) & 0xFFu;
    let sc = (byte_j_plus_4 & 0xFu) | ((byte_j_minus_4 >> 6u) << 4u);
    let m = (byte_j_plus_4 >> 4u) | ((byte_j >> 6u) << 4u);
    return vec2<u32>(sc, m);
}

/// Maps a 4-bit `IQ4_NL` / `IQ4_XS` nibble (`0..15`) through the 16-entry non-linear `K_IQ4_NL` LUT (`L110.F.1`).
fn decode_iq4_nl_nibble(nibble: u32) -> f32 {
    return f32(K_IQ4_NL[nibble & 0xFu]);
}

/// Portable IEEE-754 binary16 -> binary32 decode for packed K-quant / I-quant scale headers.
fn flm_f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        return select(
            bitcast<f32>(s),
            (1.0 - 2.0 * f32(h >> 15u)) * f32(m) * 5.960464477539063e-8,
            m != 0u,
        );
    }
    if (e == 31u) {
        return bitcast<f32>(s | 0x7F800000u | (m << 13u));
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

/// Portable replacement for `unpack2x16float` without runtime WGSL string substitution.
fn flm_unpack2x16float(v: u32) -> vec2<f32> {
    return vec2<f32>(flm_f16_to_f32(v & 0xFFFFu), flm_f16_to_f32((v >> 16u) & 0xFFFFu));
}
