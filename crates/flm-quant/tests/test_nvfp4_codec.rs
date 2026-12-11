// verification-level: V0
//! Gate R unit & reference-vector tests for `GGML_TYPE_NVFP4` (`40`) codec (`Track L198.B-2`).

#![forbid(unsafe_code)]

use flm_common::Result;
use flm_quant::{
    BlockNvfp4, GgufTensorType, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_SHIFT,
    NVFP4_FP4_E2M1_LUT, NVFP4_GGML_TYPE_ID, NVFP4_PACKED_BYTES, NVFP4_SUBBLOCK_ELEMS,
    NVFP4_SUBBLOCK_PACKED_BYTES, NVFP4_SUBBLOCKS_PER_BLOCK, NVFP4_UE4M3_MAX_CODE,
    NVFP4_UE4M3_MAX_FINITE, NVFP4_UE4M3_NAN_CODE, NVFP4_UE4M3_SUBNORMAL_STEP, dequant_gguf_tensor,
    dequant_nvfp4_row, dequant_nvfp4_row_scaled, dot_nvfp4_f32, f32_to_ue4m3,
    gguf_blocks::{dequantize_block, vec_dot_gguf},
    nvfp4_row_bytes, quantize_nvfp4_row, quantize_nvfp4_row_to_vec, ue4m3_to_f32,
    ue4m3_to_f32_strict,
};

const ZERO_U8: u8 = 0;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const UE4M3_ONE_CODE: u8 = 0x38;
const UE4M3_TWO_CODE: u8 = 0x40;
const UE4M3_HALF_CODE: u8 = 0x30;
const UE4M3_SUB_THREE_CODE: u8 = 0x03;
const UE4M3_EXP15_320_CODE: u8 = 0x7A;
const UE4M3_EXP15_256_CODE: u8 = 0x78;
const UE4M3_SIGN_BIT_ZERO_CODE: u8 = 0x80;
const UE4M3_NEG_NAN_CODE: u8 = 0xFF;
const EXPECTED_SUB_THREE_F32: f32 = 3.0 * NVFP4_UE4M3_SUBNORMAL_STEP;
const EXPECTED_HALF_F32: f32 = 0.5;
const EXPECTED_TWO_F32: f32 = 2.0;
const EXPECTED_256_F32: f32 = 256.0;
const EXPECTED_320_F32: f32 = 320.0;
const OVERFLOW_SCALE_F32: f32 = 1_000.0;
const NEG_SCALE_F32: f32 = -4.0;
const DOT_REL_TOL: f32 = 1.0e-5;
const DOT_ABS_TOL: f32 = 1.0e-4;
const SIN_ROW_BLOCKS: usize = 4;
const SIN_ROW_ELEMS: usize = SIN_ROW_BLOCKS * NVFP4_BLOCK_ELEMS;
const SIN_MAX_RMSE: f32 = 0.16;
const INKLING_DOWN_EXPS_ELEMS: usize = 1152 * 2304 * 128;
const INKLING_DOWN_EXPS_BYTES: usize = 191_102_976;
const INKLING_BLK0_SCALE0: f32 = 8.990_181e-5;
const INKLING_BLK0_RAW: [u8; NVFP4_BLOCK_BYTES] = [
    0x6e, 0x6b, 0x6b, 0x6d, 0x3a, 0xa5, 0x6e, 0x72, 0xda, 0x94, 0x7a, 0xfe, 0x57, 0x52, 0xab, 0x42,
    0xed, 0xe2, 0x10, 0x6e, 0xf5, 0x6f, 0xed, 0xbd, 0x9d, 0x80, 0x9f, 0x66, 0x84, 0xf3, 0x3e, 0x7e,
    0x69, 0x56, 0x6e, 0x72,
];
const INKLING_BLK0_ABS_BOUND: f32 = 0.25;
const MISALIGNED_ELEMS: usize = 63;
const SHORT_BYTES: usize = NVFP4_BLOCK_BYTES - 1;
const EXTRA_BYTES: usize = NVFP4_BLOCK_BYTES + 1;
const OUTER_SCALE: f32 = 0.125;

#[test]
fn test_nvfp4_wire_constants_and_gguf_enum() -> Result<()> {
    assert_eq!(size_of::<BlockNvfp4>(), NVFP4_BLOCK_BYTES);
    assert_eq!(NVFP4_BLOCK_ELEMS, 64);
    assert_eq!(NVFP4_SUBBLOCK_ELEMS, 16);
    assert_eq!(NVFP4_SUBBLOCKS_PER_BLOCK, 4);
    assert_eq!(NVFP4_SUBBLOCK_PACKED_BYTES, 8);
    assert_eq!(NVFP4_PACKED_BYTES, 32);
    assert_eq!(NVFP4_BLOCK_BYTES, 36);

    let parsed = GgufTensorType::from_u32(NVFP4_GGML_TYPE_ID)?;
    assert_eq!(parsed, GgufTensorType::Nvfp4);
    assert_eq!(parsed.to_u32(), NVFP4_GGML_TYPE_ID);
    assert_eq!(
        parsed.block_traits(),
        (NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_SHIFT, NVFP4_BLOCK_BYTES)
    );
    assert_eq!(
        parsed.byte_len_for_numel(INKLING_DOWN_EXPS_ELEMS)?,
        INKLING_DOWN_EXPS_BYTES
    );
    assert_eq!(
        nvfp4_row_bytes(INKLING_DOWN_EXPS_ELEMS)?,
        INKLING_DOWN_EXPS_BYTES
    );
    Ok(())
}

#[test]
fn test_ue4m3_decode_encode_boundaries_and_strict() -> Result<()> {
    assert_eq!(ue4m3_to_f32(ZERO_U8).to_bits(), ZERO_F32.to_bits());
    assert_eq!(
        ue4m3_to_f32(NVFP4_UE4M3_NAN_CODE).to_bits(),
        ZERO_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_SIGN_BIT_ZERO_CODE).to_bits(),
        ZERO_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_NEG_NAN_CODE).to_bits(),
        ZERO_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_SUB_THREE_CODE).to_bits(),
        EXPECTED_SUB_THREE_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_HALF_CODE).to_bits(),
        EXPECTED_HALF_F32.to_bits()
    );
    assert_eq!(ue4m3_to_f32(UE4M3_ONE_CODE).to_bits(), ONE_F32.to_bits());
    assert_eq!(
        ue4m3_to_f32(UE4M3_TWO_CODE).to_bits(),
        EXPECTED_TWO_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_EXP15_256_CODE).to_bits(),
        EXPECTED_256_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(UE4M3_EXP15_320_CODE).to_bits(),
        EXPECTED_320_F32.to_bits()
    );
    assert_eq!(
        ue4m3_to_f32(NVFP4_UE4M3_MAX_CODE).to_bits(),
        NVFP4_UE4M3_MAX_FINITE.to_bits()
    );

    // Every valid finite UE4M3 byte 0x00..=0x7E must round-trip identically.
    for code in ZERO_U8..=NVFP4_UE4M3_MAX_CODE {
        let decoded = ue4m3_to_f32_strict(code)?;
        assert!(decoded.is_finite() && decoded >= ZERO_F32);
        assert_eq!(
            f32_to_ue4m3(decoded),
            code,
            "UE4M3 round-trip mismatch for code 0x{code:02x} (decoded={decoded})"
        );
    }

    assert!(ue4m3_to_f32_strict(NVFP4_UE4M3_NAN_CODE).is_err());
    assert!(ue4m3_to_f32_strict(UE4M3_SIGN_BIT_ZERO_CODE).is_err());
    assert!(ue4m3_to_f32_strict(UE4M3_NEG_NAN_CODE).is_err());
    assert_eq!(f32_to_ue4m3(OVERFLOW_SCALE_F32), NVFP4_UE4M3_MAX_CODE);
    assert_eq!(f32_to_ue4m3(NEG_SCALE_F32), ZERO_U8);
    assert_eq!(f32_to_ue4m3(f32::NAN), ZERO_U8);
    assert_eq!(f32_to_ue4m3(f32::INFINITY), ZERO_U8);
    Ok(())
}

#[test]
fn test_nvfp4_llamacpp_reference_split_half_vector_and_dispatch() -> Result<()> {
    // Subblock 0: scale 1.0, packed bytes 0..8 hold lo=j (0..8), hi=j+8 (8..16).
    // Subblock 1: scale 2.0, all bytes 0xF7 (lo=+6.0, hi=-6.0).
    // Subblock 2: scale 0.5, alternating 0xA2 (lo=+1.0, hi=-1.0).
    // Subblock 3: scale 3/512 (subnormal), lo=1 (+0.5), hi=9 (-0.5).
    let mut qs = [ZERO_U8; NVFP4_PACKED_BYTES];
    let (qs_first_half, qs_second_half) = qs.split_at_mut(2 * NVFP4_SUBBLOCK_PACKED_BYTES);
    let (sub_a, sub_b) = qs_first_half.split_at_mut(NVFP4_SUBBLOCK_PACKED_BYTES);
    let (sub_c, sub_d) = qs_second_half.split_at_mut(NVFP4_SUBBLOCK_PACKED_BYTES);
    for (j, (((byte_a, byte_b), byte_c), byte_d)) in sub_a
        .iter_mut()
        .zip(sub_b.iter_mut())
        .zip(sub_c.iter_mut())
        .zip(sub_d.iter_mut())
        .enumerate()
    {
        let [j_u8, ..] = j.to_le_bytes();
        *byte_a = j_u8 | ((j_u8 + 8) << 4);
        *byte_b = 0xF7;
        *byte_c = 0xA2;
        *byte_d = 0x91;
    }
    let block = BlockNvfp4 {
        d: [
            UE4M3_ONE_CODE,
            UE4M3_TWO_CODE,
            UE4M3_HALF_CODE,
            UE4M3_SUB_THREE_CODE,
        ],
        qs,
    };
    let raw = block.to_bytes();

    let mut expected = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    let (exp_first_half, exp_second_half) = expected.split_at_mut(2 * NVFP4_SUBBLOCK_ELEMS);
    let (exp_a, exp_b) = exp_first_half.split_at_mut(NVFP4_SUBBLOCK_ELEMS);
    let (exp_c, exp_d) = exp_second_half.split_at_mut(NVFP4_SUBBLOCK_ELEMS);
    {
        let (first_lo, first_hi) = exp_a.split_at_mut(NVFP4_SUBBLOCK_PACKED_BYTES);
        let (lut_lo, lut_hi) = NVFP4_FP4_E2M1_LUT.split_at(NVFP4_SUBBLOCK_PACKED_BYTES);
        for (dst, &v) in first_lo.iter_mut().zip(lut_lo.iter()) {
            *dst = v * ONE_F32;
        }
        for (dst, &v) in first_hi.iter_mut().zip(lut_hi.iter()) {
            *dst = v * ONE_F32;
        }
    }
    let fill_halves = |slice: &mut [f32], low_val: f32, high_val: f32| {
        let (low_part, high_part) = slice.split_at_mut(NVFP4_SUBBLOCK_PACKED_BYTES);
        low_part.fill(low_val);
        high_part.fill(high_val);
    };
    fill_halves(exp_b, 6.0 * EXPECTED_TWO_F32, -6.0 * EXPECTED_TWO_F32);
    fill_halves(
        exp_c,
        ONE_F32 * EXPECTED_HALF_F32,
        -ONE_F32 * EXPECTED_HALF_F32,
    );
    fill_halves(
        exp_d,
        EXPECTED_HALF_F32 * EXPECTED_SUB_THREE_F32,
        -EXPECTED_HALF_F32 * EXPECTED_SUB_THREE_F32,
    );

    let mut out_row = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequant_nvfp4_row(&raw, &mut out_row)?;
    let mut out_gguf = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequant_gguf_tensor(GgufTensorType::Nvfp4, &raw, &mut out_gguf)?;
    let mut out_blk = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequantize_block(GgufTensorType::Nvfp4, &raw, &mut out_blk)?;

    for (((&r, &g), &b), &e) in out_row
        .iter()
        .zip(out_gguf.iter())
        .zip(out_blk.iter())
        .zip(expected.iter())
    {
        assert_eq!(r.to_bits(), e.to_bits());
        assert_eq!(g.to_bits(), e.to_bits());
        assert_eq!(b.to_bits(), e.to_bits());
    }

    let mut out_scaled = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequant_nvfp4_row_scaled(&raw, OUTER_SCALE, &mut out_scaled)?;
    for (&s, &e) in out_scaled.iter().zip(expected.iter()) {
        assert_eq!(s.to_bits(), (e * OUTER_SCALE).to_bits());
    }

    let mut acts = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    for (idx, slot) in acts.iter_mut().enumerate() {
        let idx_u16 =
            u16::try_from(idx).map_err(|err| flm_common::Error::Quant(err.to_string()))?;
        *slot = (f32::from(idx_u16) * 0.13 - 1.7).cos();
    }
    let ref_dot: f32 = expected.iter().zip(acts.iter()).map(|(&w, &x)| w * x).sum();
    let nv_dot = dot_nvfp4_f32(&raw, &acts)?;
    let gguf_dot = vec_dot_gguf(GgufTensorType::Nvfp4, &raw, &acts)?;
    assert!((nv_dot - ref_dot).abs() <= DOT_ABS_TOL + DOT_REL_TOL * ref_dot.abs());
    assert!((gguf_dot - ref_dot).abs() <= DOT_ABS_TOL + DOT_REL_TOL * ref_dot.abs());
    Ok(())
}

#[test]
fn test_nvfp4_quantize_round_trip_grid_and_signal() -> Result<()> {
    let mut grid = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    for (slot, &level) in grid.iter_mut().zip(NVFP4_FP4_E2M1_LUT.iter().cycle()) {
        *slot = level * EXPECTED_TWO_F32;
    }
    let packed = quantize_nvfp4_row_to_vec(&grid)?;
    assert_eq!(packed.len(), NVFP4_BLOCK_BYTES);
    let mut decoded = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequant_nvfp4_row(&packed, &mut decoded)?;
    for (idx, (&dec, &orig)) in decoded.iter().zip(grid.iter()).enumerate() {
        assert_eq!(
            dec.to_bits(),
            orig.to_bits(),
            "exact E2M1 grid value at index {idx} failed round-trip"
        );
    }

    let mut signal = vec![ZERO_F32; SIN_ROW_ELEMS];
    for (idx, slot) in signal.iter_mut().enumerate() {
        let idx_u16 =
            u16::try_from(idx).map_err(|err| flm_common::Error::Quant(err.to_string()))?;
        *slot = (f32::from(idx_u16) * 0.17).sin() * 1.5;
    }
    let mut raw_sig = vec![ZERO_U8; SIN_ROW_BLOCKS * NVFP4_BLOCK_BYTES];
    quantize_nvfp4_row(&signal, &mut raw_sig)?;
    let mut rec_sig = vec![ZERO_F32; SIN_ROW_ELEMS];
    dequant_nvfp4_row(&raw_sig, &mut rec_sig)?;
    let mse: f32 = signal
        .iter()
        .zip(rec_sig.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f32>()
        / 256.0;
    let rmse = mse.sqrt();
    assert!(rmse < SIN_MAX_RMSE, "NVFP4 sinusoidal RMSE {rmse} too high");
    Ok(())
}

#[test]
fn test_nvfp4_inkling_real_block0_sample_is_finite_and_bounded() -> Result<()> {
    let block = BlockNvfp4::from_bytes(&INKLING_BLK0_RAW)?;
    for &scale_byte in &block.d {
        let scale = ue4m3_to_f32_strict(scale_byte)?;
        assert!(scale.is_finite() && scale > ZERO_F32);
    }
    let mut scaled = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    dequant_nvfp4_row_scaled(&INKLING_BLK0_RAW, INKLING_BLK0_SCALE0, &mut scaled)?;
    let mut any_nonzero = false;
    for &val in &scaled {
        assert!(val.is_finite());
        assert!(val.abs() <= INKLING_BLK0_ABS_BOUND);
        if val != ZERO_F32 {
            any_nonzero = true;
        }
    }
    assert!(any_nonzero);
    Ok(())
}

#[test]
fn test_nvfp4_strict_length_and_finiteness_validation() {
    let mut misaligned_out = vec![ZERO_F32; MISALIGNED_ELEMS];
    assert!(nvfp4_row_bytes(MISALIGNED_ELEMS).is_err());
    assert!(dequant_nvfp4_row(&INKLING_BLK0_RAW, &mut misaligned_out).is_err());

    let mut out = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    assert!(dequant_nvfp4_row(&[ZERO_U8; SHORT_BYTES], &mut out).is_err());
    assert!(dequant_nvfp4_row(&[ZERO_U8; EXTRA_BYTES], &mut out).is_err());
    assert!(dot_nvfp4_f32(&[ZERO_U8; SHORT_BYTES], &out).is_err());
    assert!(dot_nvfp4_f32(&INKLING_BLK0_RAW, &misaligned_out).is_err());
    assert!(dequant_nvfp4_row_scaled(&INKLING_BLK0_RAW, f32::NAN, &mut out).is_err());
    assert!(dequant_nvfp4_row_scaled(&INKLING_BLK0_RAW, f32::INFINITY, &mut out).is_err());

    let mut bad_src = [ZERO_F32; NVFP4_BLOCK_ELEMS];
    if let Some(slot) = bad_src.get_mut(7) {
        *slot = f32::NAN;
    }
    assert!(quantize_nvfp4_row_to_vec(&bad_src).is_err());
    if let Some(slot) = bad_src.get_mut(7) {
        *slot = f32::NEG_INFINITY;
    }
    assert!(quantize_nvfp4_row_to_vec(&bad_src).is_err());
    assert!(BlockNvfp4::from_bytes(&[ZERO_U8; SHORT_BYTES]).is_err());
    assert!(BlockNvfp4::from_bytes(&[ZERO_U8; EXTRA_BYTES]).is_err());
}
