// verification-level: V2
//! Standalone all-tier parity tests for `L196.C` `BF16` (`VDPBF16PS`/`BFDOT`), `GDN` `S = 128`,
//! `gdn_l2_norm_heads`, and `hc_mix_accum_stream` SIMD kernels.

use flm_cpu_kernels::{
    CpuKernelTable, CpuKernelTier, GDN_FAST_STATE_DIM, GdnHeadStepParams, active_table,
    gdn_l2_norm_heads_portable, gdn_update_head_s128_scalar, qmv_tile8_bf16_bf16_for_tier,
};

const BF16_LANES_8: usize = 8;
const TEST_BF16_COLS: usize = 337;
const TEST_NORM_ROWS: usize = 4;
const TEST_NORM_COLS: usize = 128;
const TEST_HC_WIDTH: usize = 263;
const TEST_EPS: f32 = 1.0e-6;
const TEST_POST_SCALE: f32 = 0.088_388_35;
const TEST_INV_HC: f32 = 0.25;
const TEST_DEC: f32 = 0.87;
const TEST_BETA: f32 = 0.31;
const PARITY_TOL_BF16: f32 = 1.0e-4;
const PARITY_TOL_GDN: f32 = 2.0e-5;
const PARITY_TOL_NORM: f32 = 1.0e-5;

fn synth_val(seed: usize, idx: usize) -> f32 {
    let raw = seed
        .wrapping_mul(1_315_423_911)
        .wrapping_add(idx.wrapping_mul(2_654_435_761));
    let raw_bytes = raw.to_le_bytes();
    let bucket = u16::from_le_bytes([raw_bytes[0], raw_bytes[1] & 0x03]);
    (f32::from(bucket) - 512.0) * 0.0045
}

fn encode_bf16_row(row: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len() * 2);
    for &v in row {
        let bits = half::bf16::from_f32(v).to_bits();
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[test]
fn l196c_bf16_tile8_and_quantize_match_portable_reference() {
    let table = active_table();
    let x_f32: Vec<f32> = (0..TEST_BF16_COLS).map(|c| synth_val(17, c)).collect();
    let mut x_bf16 = vec![0u16; TEST_BF16_COLS];
    table.quantize_f32_to_bf16(&x_f32, &mut x_bf16);
    for (idx, (&src, &got_bits)) in x_f32.iter().zip(&x_bf16).enumerate() {
        let expected_bits = half::bf16::from_f32(src).to_bits();
        assert_eq!(
            got_bits, expected_bits,
            "quantize_f32_to_bf16 bit mismatch at col {idx}"
        );
    }

    let row_storage: Vec<Vec<u8>> = (0..BF16_LANES_8)
        .map(|r| {
            let vals: Vec<f32> = (0..TEST_BF16_COLS).map(|c| synth_val(101 + r, c)).collect();
            encode_bf16_row(&vals)
        })
        .collect();
    let row_refs: [&[u8]; BF16_LANES_8] =
        core::array::from_fn(|r| row_storage.get(r).map_or(&[][..], Vec::as_slice));

    let expected = qmv_tile8_bf16_bf16_for_tier(CpuKernelTier::Scalar, row_refs, &x_bf16);
    let got = table.qmv_tile8_bf16_bf16(row_refs, &x_bf16);
    for (lane, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= PARITY_TOL_BF16,
            "qmv_tile8_bf16_bf16 lane {lane} mismatch: got={g} expected={e} diff={diff}"
        );
    }
}

#[test]
fn l196c_gdn_s128_l2_norm_and_hc_mix_accum_match_scalar() {
    let table = active_table();
    let scalar_table = CpuKernelTable::for_tier(CpuKernelTier::Scalar);

    let mut state_ref: Vec<f32> = (0..GDN_FAST_STATE_DIM * GDN_FAST_STATE_DIM)
        .map(|i| synth_val(7, i))
        .collect();
    let mut state_got = state_ref.clone();
    let q_h: Vec<f32> = (0..GDN_FAST_STATE_DIM).map(|i| synth_val(11, i)).collect();
    let k_h: Vec<f32> = (0..GDN_FAST_STATE_DIM).map(|i| synth_val(13, i)).collect();
    let v_h: Vec<f32> = (0..GDN_FAST_STATE_DIM).map(|i| synth_val(19, i)).collect();
    let z_h: Vec<f32> = (0..GDN_FAST_STATE_DIM).map(|i| synth_val(23, i)).collect();
    let norm_w: Vec<f32> = (0..GDN_FAST_STATE_DIM)
        .map(|i| 0.75 + synth_val(29, i) * 0.1)
        .collect();
    let norm_bytes: &[u8] = bytemuck::cast_slice(&norm_w);
    let params = GdnHeadStepParams {
        q_h: &q_h,
        k_h: &k_h,
        v_h: &v_h,
        z_h: &z_h,
        dec: TEST_DEC,
        beta: TEST_BETA,
        ssm_norm_bytes: norm_bytes,
        eps: TEST_EPS,
    };
    let mut y_ref = vec![0.0f32; GDN_FAST_STATE_DIM];
    let mut y_got = vec![0.0f32; GDN_FAST_STATE_DIM];
    gdn_update_head_s128_scalar(&mut state_ref, params, &mut y_ref);
    table.gdn_update_head_s128(&mut state_got, params, &mut y_got);

    for (idx, (&g, &e)) in y_got.iter().zip(&y_ref).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= PARITY_TOL_GDN,
            "gdn_update_head_s128 y[{idx}] mismatch: got={g} ref={e} diff={diff}"
        );
    }
    for (idx, (&g, &e)) in state_got.iter().zip(&state_ref).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= PARITY_TOL_GDN,
            "gdn_update_head_s128 state[{idx}] mismatch: got={g} ref={e} diff={diff}"
        );
    }

    let mut norm_ref: Vec<f32> = (0..TEST_NORM_ROWS * TEST_NORM_COLS)
        .map(|i| synth_val(31, i))
        .collect();
    let mut norm_got = norm_ref.clone();
    gdn_l2_norm_heads_portable(
        &mut norm_ref,
        TEST_NORM_ROWS,
        TEST_NORM_COLS,
        TEST_EPS,
        TEST_POST_SCALE,
    );
    table.gdn_l2_norm_heads(
        &mut norm_got,
        TEST_NORM_ROWS,
        TEST_NORM_COLS,
        TEST_EPS,
        TEST_POST_SCALE,
    );
    for (idx, (&g, &e)) in norm_got.iter().zip(&norm_ref).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= PARITY_TOL_NORM,
            "gdn_l2_norm_heads[{idx}] mismatch: got={g} ref={e} diff={diff}"
        );
    }

    let xn_s: Vec<f32> = (0..TEST_HC_WIDTH).map(|i| synth_val(37, i)).collect();
    let up_s: Vec<f32> = (0..TEST_HC_WIDTH).map(|i| synth_val(41, i)).collect();
    let mut acc_ref = vec![0.125f32; TEST_HC_WIDTH];
    let mut acc_got = acc_ref.clone();
    scalar_table.hc_mix_accum_stream(&xn_s, &up_s, TEST_INV_HC, &mut acc_ref);
    table.hc_mix_accum_stream(&xn_s, &up_s, TEST_INV_HC, &mut acc_got);
    for (idx, (&g, &e)) in acc_got.iter().zip(&acc_ref).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= PARITY_TOL_NORM,
            "hc_mix_accum_stream[{idx}] mismatch: got={g} ref={e} diff={diff}"
        );
    }
}
