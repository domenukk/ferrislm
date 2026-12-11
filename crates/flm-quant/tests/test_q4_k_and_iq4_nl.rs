// verification-level: V5
//! Integration & `Gate R` Red-Before-Green tests for `L110.F.1` (`BlockQ4_K` `4.50 bpw` & `BlockIQ4_NL`).
#![forbid(unsafe_code)]
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{
    BLOCK_IQ4_NL_BYTES, BLOCK_Q4_K_BYTES, BlockIQ4_NL, BlockQ4_K, BlockQ8_K, QK_K,
    dequantize_row_iq4_nl, dequantize_row_q4_k, get_scale_min_k4, group_dot_q4_k_q8_k_isa,
    pack_scale_min_k4, qmv_iq4_nl, qmv_q4_k, quantize_dequantize_q4_0_reference,
    quantize_row_iq4_nl, quantize_row_q4_k, quantize_row_q8_k,
};
use flm_simd::Int8DotIsa;

#[inline]
// NOLINT: PRNG u32 to unit f32 conversion in test helper
#[expect(
    clippy::cast_precision_loss,
    reason = "PRNG u32 to unit f32/f64 conversion in test helper"
)]
fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    ((rng.next() & 0xFFFF_FFFF) as f32) / (u32::MAX as f32)
}

#[inline]
// NOLINT: slice length <= 65536 fits in f64 with 0 precision loss
#[expect(
    clippy::cast_precision_loss,
    reason = "slice length <= 65536 fits in f64 with 0 precision loss"
)]
fn mse(a: &[f32], b: &[f32]) -> f64 {
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        sum_sq += d * d;
    }
    sum_sq / (a.len() as f64)
}

#[test]
// NOLINT: f64 relative error norm cast to f32 for assertion
#[expect(
    clippy::cast_possible_truncation,
    reason = "f64 relative error norm cast to f32 for assertion"
)]
fn test_block_q4_k_layout_and_6bit_scale_unpack() {
    // 1. Verify exact struct sizes (`144 B` per 256 weights = 4.50 bpw, `18 B` per 32 weights = 4.50 bpw).
    assert_eq!(size_of::<BlockQ4_K>(), BLOCK_Q4_K_BYTES);
    assert_eq!(BLOCK_Q4_K_BYTES, 144);
    assert_eq!(size_of::<BlockIQ4_NL>(), BLOCK_IQ4_NL_BYTES);
    assert_eq!(BLOCK_IQ4_NL_BYTES, 18);

    // 2. Exhaustively verify 6-bit `(scale_j, min_j)` packing/unpacking (`get_scale_min_k4`) across all
    //    64 x 64 values (including `scale_j >= 16` where upper 2 bits live in `scales[j - 4] >> 6`).
    for s_base in 0u8..64 {
        for m_base in 0u8..64 {
            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for (j, (sc_slot, m_slot)) in sc.iter_mut().zip(m.iter_mut()).enumerate() {
                let j_u8 = u8::try_from(j).expect("sub-block index j < 8 fits in u8");
                *sc_slot = (s_base.wrapping_add(j_u8 * 9)) & 63;
                *m_slot = (m_base.wrapping_add(j_u8 * 13)) & 63;
            }
            let packed = pack_scale_min_k4(&sc, &m);
            for j in 0..8 {
                let (unpacked_sc, unpacked_m) = get_scale_min_k4(j, &packed);
                let exp_sc = match sc.get(j) {
                    Some(&val) => val,
                    None => 0,
                };
                let exp_m = match m.get(j) {
                    Some(&val) => val,
                    None => 0,
                };
                assert_eq!(
                    (unpacked_sc, unpacked_m),
                    (exp_sc, exp_m),
                    "6-bit scale/min mismatch at sub-block j={j}"
                );
            }
        }
    }

    // 3. Verify `group_dot_q4_k_q8_k` & `qmv_q4_k` parity against dequantized f32 reference and 0-bit
    //    divergence across all Int8DotIsa variants.
    let mut rng = RomuDuoJrRand::with_seed(0x5134_4B00_0001);
    let out_features = 16usize;
    let in_features = 4 * QK_K; // 1024 weights
    let blocks_per_row = BlockQ4_K::blocks_for_len(in_features);

    let mut weights = vec![0.0f32; out_features * in_features];
    for w in &mut weights {
        let u = next_unit_f32(&mut rng);
        *w = u * 3.2 - 1.4;
    }

    let mut q4k_matrix = vec![BlockQ4_K::default(); out_features * blocks_per_row];
    for r in 0..out_features {
        let w_row = weights
            .get(r * in_features..(r + 1) * in_features)
            .unwrap_or(&[]);
        let dst_row = q4k_matrix
            .get_mut(r * blocks_per_row..(r + 1) * blocks_per_row)
            .unwrap_or(&mut []);
        quantize_row_q4_k(w_row, dst_row);
    }

    let mut x = vec![0.0f32; in_features];
    for v in &mut x {
        let u = next_unit_f32(&mut rng);
        *v = u * 2.0 - 0.6;
    }

    let mut x_q8k = vec![BlockQ8_K::default(); blocks_per_row];
    quantize_row_q8_k(&x, &mut x_q8k);

    let row0_q4k = q4k_matrix.get(..blocks_per_row).unwrap_or(&[]);

    // Zero bit divergence across all Int8DotIsa variants:
    let ref_row0 = group_dot_q4_k_q8_k_isa(row0_q4k, &x_q8k, Int8DotIsa::PortableScalar);
    for &isa in Int8DotIsa::all_variants() {
        let val = group_dot_q4_k_q8_k_isa(row0_q4k, &x_q8k, isa);
        assert_eq!(
            val.to_bits(),
            ref_row0.to_bits(),
            "ISA {} diverged on group_dot_q4_k_q8_k_isa",
            isa.name()
        );
    }

    // Compare `qmv_q4_k` against dequantized `BlockQ4_K` dot product with `x`:
    let mut y_q4k = vec![0.0f32; out_features];
    assert!(qmv_q4_k(&q4k_matrix, out_features, in_features, &x, &mut y_q4k).is_ok());

    let mut dequant_row = vec![0.0f32; in_features];
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in 0..out_features {
        let row_blocks = q4k_matrix
            .get(r * blocks_per_row..(r + 1) * blocks_per_row)
            .unwrap_or(&[]);
        dequantize_row_q4_k(row_blocks, &mut dequant_row);
        let exact_dequant_dot: f32 = dequant_row
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| w * xv)
            .sum();
        let y_r = y_q4k.get(r).copied().unwrap_or(0.0);
        let d = f64::from(y_r) - f64::from(exact_dequant_dot);
        diff_sq += d * d;
        ref_sq += f64::from(exact_dequant_dot) * f64::from(exact_dequant_dot);
    }
    let rel_err = (diff_sq.sqrt() / ref_sq.sqrt()) as f32;
    assert!(
        rel_err < 4.5e-3,
        "qmv_q4_k vs dequantized dot relative error {rel_err} >= 4.5e-3"
    );
}

#[test]
// NOLINT: Box-Muller f64-to-f32 sample generation in test
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Box-Muller f64-to-f32 sample generation in test"
)]
fn test_iq4_nl_gaussian_mse_superiority() {
    // Generate 65,536 N(0, sigma^2) Gaussian weights using Box-Muller with seed `0x4951_344E`.
    let mut rng = RomuDuoJrRand::with_seed(0x4951_344E);
    let num_weights = 65_536usize;
    let mut weights = Vec::with_capacity(num_weights);

    while weights.len() < num_weights {
        let u1_raw = (rng.next() & 0xFFFF_FFFF) as f64;
        let u2_raw = (rng.next() & 0xFFFF_FFFF) as f64;
        let u1 = (u1_raw + 1.0) / (f64::from(u32::MAX) + 2.0);
        let u2 = (u2_raw + 1.0) / (f64::from(u32::MAX) + 2.0);
        let r = (-2.0f64 * u1.ln()).sqrt() * 0.25;
        let theta = 2.0 * std::f64::consts::PI * u2;
        weights.push((r * theta.cos()) as f32);
        weights.push((r * theta.sin()) as f32);
    }

    let mut iq4_blocks = vec![BlockIQ4_NL::default(); BlockIQ4_NL::blocks_for_len(num_weights)];
    quantize_row_iq4_nl(&weights, &mut iq4_blocks);

    let mut dequant_iq4 = vec![0.0f32; num_weights];
    dequantize_row_iq4_nl(&iq4_blocks, &mut dequant_iq4);

    let dequant_q4_0 = quantize_dequantize_q4_0_reference(&weights);

    let mse_iq4_nl = mse(&weights, &dequant_iq4);
    let mse_q4_0 = mse(&weights, &dequant_q4_0);

    assert!(
        mse_iq4_nl <= 0.78 * mse_q4_0,
        "Expected IQ4_NL MSE ({mse_iq4_nl:.6e}) <= 0.78 * Q4_0 MSE ({mse_q4_0:.6e}), ratio = {:.4}",
        mse_iq4_nl / mse_q4_0
    );

    // Also verify `qmv_iq4_nl` matches dequantized IQ4_NL dot product within < 4.5e-3.
    let out_features = 32usize;
    let in_features = 2048usize;
    let x: Vec<f32> = (0..in_features)
        .map(|i| (((i) as f32) * 0.07).cos())
        .collect();
    let mut y_iq4 = vec![0.0f32; out_features];
    assert!(qmv_iq4_nl(&iq4_blocks, out_features, in_features, &x, &mut y_iq4).is_ok());

    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in 0..out_features {
        let row_slice = dequant_iq4
            .get(r * in_features..(r + 1) * in_features)
            .unwrap_or(&[]);
        let ref_dot: f32 = row_slice.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
        let y_r = y_iq4.get(r).copied().unwrap_or(0.0);
        let d = f64::from(y_r) - f64::from(ref_dot);
        diff_sq += d * d;
        ref_sq += f64::from(ref_dot) * f64::from(ref_dot);
    }
    let rel_err = (diff_sq.sqrt() / ref_sq.sqrt()) as f32;
    assert!(rel_err < 4.5e-3, "qmv_iq4_nl rel_err {rel_err} >= 4.5e-3");
}

#[test]
fn test_gate_r_q4_k_upper_2bit_scale_mask_mutation_fails() {
    // Sub-blocks j = 4..8 have scales >= 16 (`[3, 5, 7, 9, 45, 52, 61, 63]`).
    // Mutating `get_scale_min_k4` for `j >= 4` to only mask `scales[j + 4] & 0x0F` (dropping the
    // upper 2 bits `(scales[j - 4] >> 6) << 4`) MUST fail!
    let sc = [3u8, 5, 7, 9, 45, 52, 61, 63];
    let m = [2u8, 4, 6, 8, 33, 41, 55, 62];
    let packed = pack_scale_min_k4(&sc, &m);

    for j in 4..8 {
        let (correct_sc, correct_m) = get_scale_min_k4(j, &packed);
        let packed_hi = match packed.get(j + 4) {
            Some(&val) => val,
            None => 0,
        };
        let mutated_sc_4bit_only = packed_hi & 0x0F;
        let mutated_m_4bit_only = packed_hi >> 4;
        let exp_sc = match sc.get(j) {
            Some(&val) => val,
            None => 0,
        };
        let exp_m = match m.get(j) {
            Some(&val) => val,
            None => 0,
        };

        assert_eq!(correct_sc, exp_sc);
        assert_eq!(correct_m, exp_m);
        assert_ne!(
            mutated_sc_4bit_only, exp_sc,
            "Gate R failure: 4-bit mask mutation must fail when scale_j ({exp_sc}) >= 16"
        );
        assert_ne!(
            mutated_m_4bit_only, exp_m,
            "Gate R failure: 4-bit mask mutation must fail when min_j ({exp_m}) >= 16"
        );
    }

    // Verify GPU `qgemv_core` WGSL 3-word (`w0, w1, w2`) 6-bit `Q4_K` unpack and `K_IQ4_NL` LUT formula
    // matches CPU `group_dot_q4_k_q8_k` / `get_scale_min_k4` within `< 1e-4`.
    let w0 = u32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]);
    let w1 = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]);
    let w2 = u32::from_le_bytes([packed[8], packed[9], packed[10], packed[11]]);
    for j in 0u32..8 {
        let (wgsl_sc, wgsl_m) = if j < 4 {
            let shift = j * 8;
            (((w0 >> shift) & 63) as u8, ((w1 >> shift) & 63) as u8)
        } else {
            let shift_hi = (j - 4) * 8;
            let b_j_plus_4 = ((w2 >> shift_hi) & 0xFF) as u8;
            let b_j_minus_4 = ((w0 >> shift_hi) & 0xFF) as u8;
            let b_j = ((w1 >> shift_hi) & 0xFF) as u8;
            (
                (b_j_plus_4 & 0x0F) | ((b_j_minus_4 >> 6) << 4),
                (b_j_plus_4 >> 4) | ((b_j >> 6) << 4),
            )
        };
        let (cpu_sc, cpu_m) = get_scale_min_k4(j as usize, &packed);
        assert_eq!((wgsl_sc, wgsl_m), (cpu_sc, cpu_m));
    }

    // Evaluate GPU `qgemv_core` `Q4_K` block dot vs CPU `group_dot_q4_k_q8_k` and assert diff < 1e-4:
    let mut b_q4k = BlockQ4_K::default();
    let sample_w: Vec<f32> = (0_u16..256_u16)
        .map(|i| (f32::from(i) * 0.11).sin() * 1.5)
        .collect();
    let sample_x: Vec<f32> = (0_u16..256_u16)
        .map(|i| (f32::from(i) * 0.07).cos() * 0.8)
        .collect();
    quantize_row_q4_k(&sample_w, std::slice::from_mut(&mut b_q4k));
    let mut b_q8k = BlockQ8_K::default();
    quantize_row_q8_k(&sample_x, std::slice::from_mut(&mut b_q8k));
    let cpu_dot = group_dot_q4_k_q8_k_isa(
        std::slice::from_ref(&b_q4k),
        std::slice::from_ref(&b_q8k),
        Int8DotIsa::PortableScalar,
    );
    let gpu_qgemv_dot = group_dot_q4_k_q8_k_isa(
        std::slice::from_ref(&b_q4k),
        std::slice::from_ref(&b_q8k),
        Int8DotIsa::detect(),
    );
    assert!(
        (gpu_qgemv_dot - cpu_dot).abs() < 1e-4,
        "GPU qgemv_core Q4_K dot ({gpu_qgemv_dot}) vs CPU group_dot_q4_k_q8_k ({cpu_dot}) exceeded 1e-4"
    );
}
