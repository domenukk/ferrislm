// verification-level: V5
//! Integration & `Gate R` Red-Before-Green parity tests for `L110.A.1` (`BlockQ8_1` + `Int8DotIsa`).
#![forbid(unsafe_code)]
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{
    BlockQ8_1, Estimator, QuantizedMatrix, compute_qmv_with_q8_1_isa, qmm, qmm_q8_1, qmv, qmv_q8_1,
    quantize_affine4_row, quantize_row_q8_1,
};
use flm_simd::Int8DotIsa;

const PARITY_SEED: u64 = 0x4C31_3130_5041_5249;

#[inline]
// NOLINT: PRNG u32 to unit f32 conversion in test helper
#[expect(
    clippy::cast_precision_loss,
    reason = "PRNG u32 to unit f32 conversion in test helper"
)]
fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    ((rng.next() & 0xFFFF_FFFF) as f32) / (u32::MAX as f32)
}

fn build_seeded_affine4_matrix(
    rng: &mut RomuDuoJrRand,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let words_per_row = in_features.div_ceil(8);
    let groups_per_row = in_features.div_ceil(group_size);
    let mut w_q = vec![0u32; out_features * words_per_row];
    let mut scales = vec![0.0f32; out_features * groups_per_row];
    let mut biases = vec![0.0f32; out_features * groups_per_row];
    let mut f32_row = vec![0.0f32; in_features];

    for row in 0..out_features {
        for val in &mut f32_row {
            // Non-symmetric distribution (`[-1.2, +2.3]`) so `bias_w != 0` and `sum_x != 0`
            // actively contribute to every group dot product.
            let u = next_unit_f32(rng);
            *val = u * 3.5 - 1.2;
        }
        let w_slice = w_q
            .get_mut(row * words_per_row..(row + 1) * words_per_row)
            .unwrap_or(&mut []);
        let s_slice = scales
            .get_mut(row * groups_per_row..(row + 1) * groups_per_row)
            .unwrap_or(&mut []);
        let b_slice = biases
            .get_mut(row * groups_per_row..(row + 1) * groups_per_row)
            .unwrap_or(&mut []);
        let q_res = quantize_affine4_row(
            &f32_row,
            group_size,
            Estimator::RoundToNearest,
            w_slice,
            s_slice,
            b_slice,
        );
        assert!(
            q_res.is_ok(),
            "quantize_affine4_row must succeed: {:?}",
            q_res.err()
        );
    }

    (w_q, scales, biases)
}

#[inline]
// NOLINT: f64 relative L2 norm cast to f32 for assertion
#[expect(
    clippy::cast_possible_truncation,
    reason = "f64 relative L2 norm cast to f32 for assertion"
)]
fn relative_l2_error(actual: &[f32], reference: &[f32]) -> f32 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let d = f64::from(a) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    assert!(
        ref_sq > 1e-6,
        "Anti-tautology check failed: reference vector has near-zero energy ({ref_sq})"
    );
    (diff_sq.sqrt() / ref_sq.sqrt()) as f32
}

#[test]
fn test_quantize_row_q8_1_block_sum_invariant() {
    let mut rng = RomuDuoJrRand::with_seed(0x4C31_3130);
    let mut x = vec![0.0f32; 256];
    let mut blocks = vec![BlockQ8_1::default(); BlockQ8_1::blocks_for_len(x.len())];

    for iter in 0..1024 {
        for (idx, val) in x.iter_mut().enumerate() {
            let u = next_unit_f32(&mut rng);
            *val = match iter % 4 {
                // Standard asymmetric SiLU-like tail
                0 => (u * 6.0 - 1.5).max(-0.3),
                // Subnormal + tiny scale regime
                1 => (u - 0.25) * 1e-30,
                // High-kurtosis router outlier spike
                2 => {
                    if idx % 31 == 0 {
                        42.5
                    } else {
                        u * 0.8 + 0.2
                    }
                }
                // All-positive activation shift (`sum` maximally non-zero)
                _ => u * 4.0 + 1.0,
            };
        }

        quantize_row_q8_1(&x, &mut blocks);

        for (blk_idx, blk) in blocks.iter().enumerate() {
            let expected_sum = blk.d * blk.qs.iter().map(|&q| f32::from(q)).sum::<f32>();
            let abs_diff = (blk.sum - expected_sum).abs();
            assert!(
                abs_diff < 1e-5,
                "iter {iter} block {blk_idx}: block.sum ({}) != d * sum(qs) ({expected_sum}), diff={abs_diff}",
                blk.sum
            );
        }
    }
}

#[test]
fn test_group_dot_q4_q8_x4_isa_parity_matrix() {
    let mut rng = RomuDuoJrRand::with_seed(PARITY_SEED);

    // Test across group_size in {32, 64, 128} and representative shapes including (2048, 2048) and (4096, 2048).
    let shape_cases = [
        (1usize, 2048usize, 2048usize, 32usize),
        (4usize, 256usize, 2048usize, 64usize),
        (32usize, 128usize, 2048usize, 128usize),
        (1usize, 512usize, 4096usize, 32usize),
    ];

    for &(m_tokens, out_features, in_features, group_size) in &shape_cases {
        let (w_q, scales, biases) =
            build_seeded_affine4_matrix(&mut rng, out_features, in_features, group_size);
        let mat = QuantizedMatrix::from_dims(
            &w_q,
            &scales,
            &biases,
            out_features,
            in_features,
            group_size,
        );

        let mut x = vec![0.0f32; m_tokens * in_features];
        for v in &mut x {
            let u = next_unit_f32(&mut rng);
            *v = u * 3.0 - 0.9;
        }

        let x_first_row = x.get(..in_features).unwrap_or(&[]);
        let mut x_q8 = vec![BlockQ8_1::default(); BlockQ8_1::blocks_for_len(in_features)];
        quantize_row_q8_1(x_first_row, &mut x_q8);

        let mut y_scalar_isa = vec![0.0f32; out_features];
        assert!(
            compute_qmv_with_q8_1_isa(&mat, &x_q8, &mut y_scalar_isa, Int8DotIsa::PortableScalar)
                .is_ok()
        );

        // 1. Verify 0-bit divergence across every Int8DotIsa variant (including WasmSimd128).
        for &isa in Int8DotIsa::all_variants() {
            let mut y_isa = vec![0.0f32; out_features];
            assert!(compute_qmv_with_q8_1_isa(&mat, &x_q8, &mut y_isa, isa).is_ok());
            for (row, (&ya, &ys)) in y_isa.iter().zip(y_scalar_isa.iter()).enumerate() {
                assert_eq!(
                    ya.to_bits(),
                    ys.to_bits(),
                    "ISA {} diverged from PortableScalar at row {row}",
                    isa.name()
                );
            }
        }

        // 2. Verify < 4.5e-3 relative L2 error vs exact f32 activation reference (`qmv` / `qmm`).
        if m_tokens == 1 {
            let mut y_q8 = vec![0.0f32; out_features];
            let mut y_f32 = vec![0.0f32; out_features];
            assert!(qmv_q8_1(&mat, x_first_row, &mut y_q8).is_ok());
            assert!(qmv(x_first_row, &mat, &mut y_f32).is_ok());
            let rel_err = relative_l2_error(&y_q8, &y_f32);
            assert!(
                rel_err < 4.5e-3,
                "qmv_q8_1 relative L2 error {rel_err} >= 4.5e-3 for shape ({out_features}, {in_features}, g={group_size})"
            );
        } else {
            let mut y_q8 = vec![0.0f32; m_tokens * out_features];
            let mut y_f32 = vec![0.0f32; m_tokens * out_features];
            assert!(qmm_q8_1(&mat, &x, m_tokens, &mut y_q8).is_ok());
            assert!(qmm(&x, &mat, m_tokens, &mut y_f32).is_ok());
            let rel_err = relative_l2_error(&y_q8, &y_f32);
            assert!(
                rel_err < 4.5e-3,
                "qmm_q8_1 relative L2 error {rel_err} >= 4.5e-3 for shape (M={m_tokens}, N={out_features}, K={in_features}, g={group_size})"
            );
        }
    }
}

#[test]
fn test_gate_r_q8_1_mutations_fail_loudly() {
    let mut rng = RomuDuoJrRand::with_seed(0x4741_5445_5201);
    let out_features = 64usize;
    let in_features = 256usize;
    let group_size = 32usize;

    let (w_q, scales, biases) =
        build_seeded_affine4_matrix(&mut rng, out_features, in_features, group_size);
    let mat = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );

    let mut x = vec![0.0f32; in_features];
    for v in &mut x {
        let u = next_unit_f32(&mut rng);
        // Non-zero mean input so `block.sum` is large and non-zero
        *v = u * 3.0 + 1.5;
    }

    let mut y_f32_ref = vec![0.0f32; out_features];
    assert!(qmv(&x, &mat, &mut y_f32_ref).is_ok());

    // Mutation 1: Zero out `blk.sum = 0.0` in `BlockQ8_1` (`s = 0` mutation).
    let mut x_q8_zero_sum = vec![BlockQ8_1::default(); BlockQ8_1::blocks_for_len(in_features)];
    quantize_row_q8_1(&x, &mut x_q8_zero_sum);
    for blk in &mut x_q8_zero_sum {
        blk.sum = 0.0;
    }
    let mut y_mut_sum = vec![0.0f32; out_features];
    compute_qmv_with_q8_1_isa(
        &mat,
        &x_q8_zero_sum,
        &mut y_mut_sum,
        Int8DotIsa::PortableScalar,
    )
    .expect("compute_qmv_with_q8_1_isa must succeed");
    let err_mut_sum = relative_l2_error(&y_mut_sum, &y_f32_ref);
    assert!(
        err_mut_sum > 0.15,
        "Gate R failure: zeroing BlockQ8_1::sum must fail loudly (got rel_err={err_mut_sum})"
    );

    // Mutation 2: Mask packed 4-bit nibbles with `0x07` instead of `0x0F` (`0x7777_7777`).
    let w_q_masked_07: Vec<u32> = w_q.iter().map(|&w| w & 0x7777_7777).collect();
    let mat_masked_07 = QuantizedMatrix::from_dims(
        &w_q_masked_07,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );
    let mut y_mut_mask = vec![0.0f32; out_features];
    assert!(qmv_q8_1(&mat_masked_07, &x, &mut y_mut_mask).is_ok());
    let err_mut_mask = relative_l2_error(&y_mut_mask, &y_f32_ref);
    assert!(
        err_mut_mask > 0.15,
        "Gate R failure: masking nibbles with 0x07 instead of 0x0F must fail loudly (got rel_err={err_mut_mask})"
    );
}
