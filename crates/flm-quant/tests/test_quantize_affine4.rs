// verification-level: V5
//! Acceptance tests for Track L74.A.2: `quantize_affine4` CPU reference, round-trip half-step
//! error bound for `Estimator::RoundToNearest`, and group MSE monotonicity for `Estimator::MseSearch`.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{
    Estimator, GROUP_SIZE, WORDS_PER_GROUP, group_mse, num_groups, packed_row_words,
    quantize_affine4, quantize_affine4_row_f16,
};
const MAX_TEST_ROWS: usize = 512;
const MAX_TEST_COLS: usize = 512;
const fn is_within_test_bounds(rows: usize, cols: usize, elem_bytes: usize) -> bool {
    rows <= MAX_TEST_ROWS && cols <= MAX_TEST_COLS && rows * cols * elem_bytes <= 8 * 1024 * 1024
}

const TEST_SEED_UNIFORM: u64 = 0x74A2_0001_CAFE_BEEF;
const TEST_SEED_OUTLIER: u64 = 0x74A2_0002_FACE_FEED;
const HALF_STEP_REL_EPS: f32 = 1e-5;
const HALF_STEP_ABS_EPS: f32 = 1e-6;

fn sample_signed_f32(rng: &mut RomuDuoJrRand, amplitude: f32) -> f32 {
    let raw = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let unit = (f32::from(raw) / 32767.5_f32) - 1.0_f32;
    unit * amplitude
}

#[test]
fn test_round_to_nearest_half_step_bound_fast_rands() {
    let shapes = [(8usize, 64usize), (16, 128), (24, 192), (32, 256)];
    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_UNIFORM);

    for (rows, cols) in shapes {
        assert!(
            is_within_test_bounds(rows, cols, size_of::<f32>()),
            "shape ({rows}, {cols}) exceeds MAX_TEST_ROWS={MAX_TEST_ROWS} / MAX_TEST_COLS={MAX_TEST_COLS}"
        );
        let total = rows * cols;
        let input: Vec<f32> = (0..total)
            .map(|i| {
                let amp = 0.25_f32
                    + f32::from(match u8::try_from(i % 17).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 1,
                    }) * 0.5_f32;
                sample_signed_f32(&mut rng, amp)
            })
            .collect();

        let quant = quantize_affine4(&input, rows, cols, GROUP_SIZE, Estimator::RoundToNearest)
            .expect("quantize_affine4 RoundToNearest");
        let deq = quant.dequant().expect("dequant RoundToNearest");

        let groups_per_row = num_groups(cols, GROUP_SIZE).expect("groups_per_row");
        assert_eq!(quant.w_q.len(), rows * groups_per_row * WORDS_PER_GROUP);
        assert_eq!(quant.scales.len(), rows * groups_per_row);
        assert_eq!(quant.biases.len(), rows * groups_per_row);

        for r in 0..rows {
            for g in 0..groups_per_row {
                let scale = quant.scales[r * groups_per_row + g];
                let half_step_limit =
                    0.5_f32 * scale * (1.0_f32 + HALF_STEP_REL_EPS) + HALF_STEP_ABS_EPS;
                let group_start = r * cols + g * GROUP_SIZE;
                let group_end = (group_start + GROUP_SIZE).min((r + 1) * cols);
                for idx in group_start..group_end {
                    let err = (deq[idx] - input[idx]).abs();
                    assert!(
                        err <= half_step_limit,
                        "row={r} group={g} idx={idx}: |dequant({}) - input({})| = {err} > 0.5 * scale ({scale}) = {half_step_limit}",
                        deq[idx],
                        input[idx]
                    );
                }
            }
        }
    }
}

#[test]
fn test_mse_search_group_mse_never_larger_than_rtn() {
    let rows = 24usize;
    let cols = 192usize;
    assert!(is_within_test_bounds(rows, cols, size_of::<f32>()));

    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_OUTLIER);
    let groups_per_row = num_groups(cols, GROUP_SIZE).expect("groups_per_row");
    let mut input = vec![0.0_f32; rows * cols];

    for r in 0..rows {
        for g in 0..groups_per_row {
            let base = r * cols + g * GROUP_SIZE;
            for lane in 0..GROUP_SIZE {
                let val = sample_signed_f32(&mut rng, 0.5_f32);
                input[base + lane] = val;
            }
            // Inject heavy tail outliers into alternating groups so MseSearch shrinks range.
            if (r + g) % 2 == 0 {
                input[base] = 6.0_f32;
                input[base + GROUP_SIZE - 1] = -5.5_f32;
            }
        }
    }

    let q_rtn = quantize_affine4(&input, rows, cols, GROUP_SIZE, Estimator::RoundToNearest)
        .expect("quantize_affine4 RTN");
    let q_mse = quantize_affine4(&input, rows, cols, GROUP_SIZE, Estimator::MseSearch)
        .expect("quantize_affine4 MseSearch");

    let deq_rtn = q_rtn.dequant().expect("dequant RTN");
    let deq_mse = q_mse.dequant().expect("dequant MseSearch");

    let mut strictly_better_groups = 0usize;

    for r in 0..rows {
        for g in 0..groups_per_row {
            let group_idx = r * groups_per_row + g;
            let start = r * cols + g * GROUP_SIZE;
            let end = start + GROUP_SIZE;
            let src_group = &input[start..end];

            let mse_rtn = group_mse(src_group, q_rtn.scales[group_idx], q_rtn.biases[group_idx]);
            let mse_opt = group_mse(src_group, q_mse.scales[group_idx], q_mse.biases[group_idx]);

            assert!(
                mse_opt <= mse_rtn,
                "row={r} group={g}: MseSearch group MSE ({mse_opt}) > RoundToNearest group MSE ({mse_rtn})"
            );

            // Also cross-check against dequantized output slices directly.
            let deq_rtn_mse: f32 = src_group
                .iter()
                .zip(&deq_rtn[start..end])
                .map(|(&x, &y)| (x - y) * (x - y))
                .sum::<f32>()
                / 64.0_f32;
            let deq_opt_mse: f32 = src_group
                .iter()
                .zip(&deq_mse[start..end])
                .map(|(&x, &y)| (x - y) * (x - y))
                .sum::<f32>()
                / 64.0_f32;

            assert!(
                deq_opt_mse <= deq_rtn_mse,
                "row={r} group={g}: dequantized MseSearch MSE ({deq_opt_mse}) > RTN MSE ({deq_rtn_mse})"
            );

            if mse_opt < mse_rtn {
                strictly_better_groups += 1;
            }
        }
    }

    assert!(
        strictly_better_groups > 0,
        "MseSearch must strictly reduce MSE on outlier-heavy groups"
    );
}

#[test]
fn test_constant_group_and_f16_row_quantization() {
    let mut row = vec![3.25_f32; GROUP_SIZE * 2];
    for (i, dst) in row[GROUP_SIZE..].iter_mut().enumerate() {
        *dst = -2.0_f32
            + f32::from(match u8::try_from(i % 16).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.25_f32;
    }

    let q = quantize_affine4(&row, 1, row.len(), GROUP_SIZE, Estimator::RoundToNearest)
        .expect("quantize constant + linear row");
    let deq = q.dequant().expect("dequant");
    for (idx, (&got, &exp)) in deq.iter().zip(row.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "mismatch at index {idx}: got {got}, expected {exp}"
        );
    }

    let mut w_q = vec![0u32; packed_row_words(row.len())];
    let mut s_f16 = vec![0u16; 2];
    let mut b_f16 = vec![0u16; 2];
    quantize_affine4_row_f16(
        &row,
        GROUP_SIZE,
        Estimator::RoundToNearest,
        &mut w_q,
        &mut s_f16,
        &mut b_f16,
    )
    .expect("quantize_affine4_row_f16");
    assert_eq!(w_q, q.w_q);
    assert_eq!(s_f16, q.scales_f16);
    assert_eq!(b_f16, q.biases_f16);
}
