/*! ---
name: nvfp4
description: "Shared NVFP4 (GGML_TYPE_NVFP4) block geometry constants, FP8 UE4M3 half-scale decoder (0x00/0x7F/0x80/0xFF -> 0.0 matching CPU nvfp4.rs), and branchless doubled FP4 E2M1 decoder shared by inkling_moe_nvfp4 and strata_nvfp4_gemv. Contract: pure."
--- */

const NVFP4_BLOCK_ELEMS: u32 = 64u;
const NVFP4_BLOCK_WORDS: u32 = 9u;
const NVFP4_SUBBLOCKS: u32 = 4u;
const NVFP4_SUB_ELEMS: u32 = 16u;
const NVFP4_E2M1_LUT_LEN: u32 = 16u;
const NVFP4_UE4M3_MAG_MASK: u32 = 0x7Fu;
const NVFP4_UE4M3_NAN: u32 = 0x7Fu;
const NVFP4_UE4M3_SUBNORMAL_HALF: f32 = 0.0009765625;
const NVFP4_UE4M3_EXP_OFFSET_HALF: u32 = 119u;

/// Decodes one `FP8 UE4M3` sub-block scale byte to `ue4m3(b & 0x7F) * 0.5`.
///
/// Matches `flm_quant::nvfp4::ue4m3_to_f32`: masks `& 0x7Fu` and returns `0.0` for `0x00`,
/// `0x7F`, `0x80`, and `0xFF` (`±0` and `±NaN`).
fn nvfp4_ue4m3_half(raw_byte: u32) -> f32 {
    let b = raw_byte & NVFP4_UE4M3_MAG_MASK;
    if (b == 0u || b == NVFP4_UE4M3_NAN) {
        return 0.0;
    }
    let e = (b >> 3u) & 0x0Fu;
    let m = b & 0x07u;
    if (e == 0u) {
        return f32(m) * NVFP4_UE4M3_SUBNORMAL_HALF;
    }
    return bitcast<f32>(((e + NVFP4_UE4M3_EXP_OFFSET_HALF) << 23u) | (m << 20u));
}

/// Branchless doubled signed `FP4 E2M1` decode (`{0, 1, 2, 3, 4, 6, 8, 12}` with sign in bit 3).
fn nvfp4_e2m1_doubled(code: u32) -> f32 {
    let b0 = (code & 1u) != 0u;
    let b1 = (code & 2u) != 0u;
    let b2 = (code & 4u) != 0u;
    let lo = select(select(0.0, 1.0, b0), select(2.0, 3.0, b0), b1);
    let hi = select(select(4.0, 6.0, b0), select(8.0, 12.0, b0), b1);
    let mag = select(lo, hi, b2);
    return select(mag, -mag, (code & 8u) != 0u);
}
