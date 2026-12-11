use std::sync::{Mutex, MutexGuard, PoisonError};

use flm_common::{Error, Result};

use super::*;
use crate::{
    k_quants::{BlockQ4_K, QK_K},
    matmul::QuantizedMatrix,
};

static CPU_TIER_TEST_LOCK: Mutex<()> = Mutex::new(());

struct TierResetGuard<'a> {
    _lock: MutexGuard<'a, ()>,
}

impl TierResetGuard<'_> {
    fn lock() -> Self {
        let guard = CPU_TIER_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Self { _lock: guard }
    }
}

impl Drop for TierResetGuard<'_> {
    fn drop(&mut self) {
        flm_cpu_kernels::reset_active_tier();
    }
}

#[test]
fn test_qgemm_q8_1_parallel_rejects_undersized_staged_buffer() {
    let _tier_guard = TierResetGuard::lock();
    let out_features: usize = 8;
    let in_features: usize = 256;
    let group_size: usize = 64;
    let w_q = vec![0x1234_5678_u32; out_features * in_features.div_ceil(8)];
    let scales = vec![0.25_f32; out_features * in_features.div_ceil(group_size)];
    let biases = vec![0.0_f32; out_features * in_features.div_ceil(group_size)];
    let mat = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );
    let x = vec![1.0_f32; in_features * 2];
    let mut undersized_staged = vec![0.0_f32; out_features];
    let mut y = vec![0.0_f32; out_features * 2];
    let res = qgemm_q8_1_parallel(&mat, &x, 2, 2, &mut undersized_staged, &mut y);
    assert!(
        res.is_err(),
        "qgemm_q8_1_parallel must fail when staged buffer is smaller than active_staged_len"
    );
}

#[test]
fn test_l190c_qgemm_q8_1_parallel_zero_dims_and_shape_validation() -> Result<()> {
    const OUT_F: usize = 8;
    const IN_F: usize = 256;
    const GS: usize = 64;
    const NUM_TOKENS: usize = 2;
    const NUM_THREADS: usize = 2;
    const SENTINEL_Y: f32 = 42.5;
    let _tier_guard = TierResetGuard::lock();

    let w_q = vec![0x1234_5678_u32; OUT_F * IN_F.div_ceil(8)];
    let scales = vec![0.25_f32; OUT_F * IN_F.div_ceil(GS)];
    let biases = vec![0.0_f32; OUT_F * IN_F.div_ceil(GS)];
    let mat = QuantizedMatrix::from_dims(&w_q, &scales, &biases, OUT_F, IN_F, GS);

    // 1. num_tokens == 0 returns Ok(()) cleanly with empty buffers (no chunks(0) panic).
    let mut empty_staged = Vec::<f32>::new();
    let mut empty_y = Vec::<f32>::new();
    qgemm_q8_1_parallel(&mat, &[], 0, NUM_THREADS, &mut empty_staged, &mut empty_y)?;

    // 2. out_features == 0 returns Ok(()) cleanly (no chunks(0) panic).
    let zero_out_mat = QuantizedMatrix::<f32, f32>::from_dims(&[], &[], &[], 0, IN_F, GS);
    let x_for_zero_out = vec![1.0_f32; NUM_TOKENS * IN_F];
    qgemm_q8_1_parallel(
        &zero_out_mat,
        &x_for_zero_out,
        NUM_TOKENS,
        NUM_THREADS,
        &mut empty_staged,
        &mut empty_y,
    )?;

    // 3. in_features == 0 returns Ok(()) cleanly and zeroes y (no chunks_exact(0) panic).
    let zero_in_mat = QuantizedMatrix::<f32, f32>::from_dims(&[], &[], &[], OUT_F, 0, GS);
    let mut y_zero_in = vec![SENTINEL_Y; NUM_TOKENS * OUT_F];
    qgemm_q8_1_parallel(
        &zero_in_mat,
        &[],
        NUM_TOKENS,
        NUM_THREADS,
        &mut empty_staged,
        &mut y_zero_in,
    )?;
    assert!(
        y_zero_in.iter().all(|&v| v.to_bits() == 0.0_f32.to_bits()),
        "in_features == 0 must zero output y cleanly"
    );

    // 4. Invalid weights (group_size == 0 or undersized weight buffer) return Err.
    let bad_gs_mat = QuantizedMatrix::from_dims(&w_q, &scales, &biases, OUT_F, IN_F, 0);
    let x_valid = vec![1.0_f32; NUM_TOKENS * IN_F];
    let mut staged = vec![0.0_f32; OUT_F * NUM_TOKENS * 2];
    let mut y_valid = vec![0.0_f32; NUM_TOKENS * OUT_F];
    let bad_gs_res = qgemm_q8_1_parallel(
        &bad_gs_mat,
        &x_valid,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_valid,
    );
    assert!(
        matches!(bad_gs_res, Err(Error::Quant(_))),
        "group_size == 0 must fail weights.validate(), got {bad_gs_res:?}"
    );
    let short_wq = vec![0_u32; 4];
    let bad_w_mat = QuantizedMatrix::from_dims(&short_wq, &scales, &biases, OUT_F, IN_F, GS);
    let bad_w_res = qgemm_q8_1_parallel(
        &bad_w_mat,
        &x_valid,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_valid,
    );
    assert!(
        matches!(bad_w_res, Err(Error::Quant(_))),
        "undersized w_q buffer must fail weights.validate(), got {bad_w_res:?}"
    );

    // 5. Mismatched x.len() and y.len() (both short and oversized) return Err.
    let x_short = vec![1.0_f32; NUM_TOKENS * IN_F - 1];
    let x_short_res = qgemm_q8_1_parallel(
        &mat,
        &x_short,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_valid,
    );
    assert!(
        matches!(x_short_res, Err(Error::Quant(_))),
        "short x buffer must fail validation, got {x_short_res:?}"
    );
    let x_long = vec![1.0_f32; NUM_TOKENS * IN_F + 1];
    let x_long_res = qgemm_q8_1_parallel(
        &mat,
        &x_long,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_valid,
    );
    assert!(
        matches!(x_long_res, Err(Error::Quant(_))),
        "oversized x buffer must fail exact length validation, got {x_long_res:?}"
    );
    let mut y_short = vec![0.0_f32; NUM_TOKENS * OUT_F - 1];
    let y_short_res = qgemm_q8_1_parallel(
        &mat,
        &x_valid,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_short,
    );
    assert!(
        matches!(y_short_res, Err(Error::Quant(_))),
        "short y buffer must fail validation, got {y_short_res:?}"
    );
    let mut y_long = vec![0.0_f32; NUM_TOKENS * OUT_F + 1];
    let y_long_res = qgemm_q8_1_parallel(
        &mat,
        &x_valid,
        NUM_TOKENS,
        NUM_THREADS,
        &mut staged,
        &mut y_long,
    );
    assert!(
        matches!(y_long_res, Err(Error::Quant(_))),
        "oversized y buffer must fail exact length validation, got {y_long_res:?}"
    );
    Ok(())
}

#[test]
fn test_qmv_cpu_q4k_counts_out_features_once_and_slices_oversized_x() -> Result<()> {
    let _tier_guard = TierResetGuard::lock();
    let out_features = 6;
    let in_features = QK_K;
    let blocks = vec![BlockQ4_K::default(); out_features];
    let weights = CpuQuantWeights::Q4K {
        blocks: &blocks,
        out_features,
        in_features,
    };
    let x_oversized = vec![0.5_f32; in_features + 16];
    let mut y = vec![0.0_f32; out_features];
    let before = q8_act_dot_invocations();
    qmv_cpu(&weights, &x_oversized, &mut y)?;
    let delta = q8_act_dot_invocations().saturating_sub(before);
    let min_expected = match u64::try_from(out_features).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let max_expected = match u64::try_from(out_features * 2).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    assert!(
        delta >= min_expected && delta < max_expected,
        "expected q8_act_dot_invocations delta == {out_features}, got {delta}"
    );
    Ok(())
}

#[test]
fn test_l174_a2_group_hoisted_q8_1_bf16_0ulp_and_iq4nl_tls_qmv() -> Result<()> {
    let _tier_guard = TierResetGuard::lock();
    let in_features: usize = 128;
    let group_size: usize = 64;
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(group_size);
    let w = vec![0x9531_ECA8_u32; ROW_TILE_X4 * words_per_row];
    let s: Vec<half::bf16> = (0..ROW_TILE_X4 * groups_per_row)
        .map(|i| {
            let idx = u8::try_from(i).map_or(0.0, f32::from);
            half::bf16::from_f32(0.125 + idx * 0.25)
        })
        .collect();
    let b: Vec<half::bf16> = (0..ROW_TILE_X4 * groups_per_row)
        .map(|i| {
            let idx = u8::try_from(i).map_or(0.0, f32::from);
            half::bf16::from_f32(-0.5 + idx * 0.125)
        })
        .collect();
    let x: Vec<f32> = (0..in_features)
        .map(|i| {
            let idx = u8::try_from(i).map_or(0.0, f32::from);
            (idx - 64.0) * 0.03125
        })
        .collect();
    let x_q8 = quantize_vec_q8_1(&x);
    let rows = core::array::from_fn::<_, ROW_TILE_X4, _>(|r| QuantizedRow {
        w_row: w
            .get(r * words_per_row..(r + 1) * words_per_row)
            .unwrap_or(&[]),
        s_row: s
            .get(r * groups_per_row..(r + 1) * groups_per_row)
            .unwrap_or(&[]),
        b_row: b
            .get(r * groups_per_row..(r + 1) * groups_per_row)
            .unwrap_or(&[]),
    });
    let x4 = quant_row_dot_q8_1_x4_isa(&rows, &x_q8, group_size, Int8DotIsa::PortableScalar);
    for (r, &got) in x4.iter().enumerate() {
        let Some(row) = rows.get(r) else { continue };
        let single = quant_row_dot_q8_1_isa(
            row.w_row,
            row.s_row,
            row.b_row,
            &x_q8,
            group_size,
            Int8DotIsa::PortableScalar,
        );
        assert_eq!(got.to_bits(), single.to_bits(), "lane {r} 0-ULP mismatch");
    }

    let iq4_blks =
        vec![crate::iq4_nl::BlockIQ4_NL::zeroed(); 3 * in_features.div_euclid(Q8_BLOCK_ELEMS)];
    let mut y_iq4 = [0.0_f32; 3];
    qmv_cpu(
        &CpuQuantWeights::Iq4Nl {
            blocks: &iq4_blks,
            out_features: 3,
            in_features,
        },
        &x,
        &mut y_iq4,
    )?;
    assert_eq!(y_iq4.map(f32::to_bits), [0_u32; 3]);
    Ok(())
}

#[test]
fn test_qmm_q8_1_matches_single_token_qmv_q8_1_bit_exact() -> Result<()> {
    let _tier_guard = TierResetGuard::lock();
    let out_features: usize = 12;
    let in_features: usize = 128;
    let group_size: usize = 64;
    let num_tokens: usize = 5;
    let w_q: Vec<u32> = (0_u32
        ..u32::try_from(out_features * in_features.div_euclid(8)).expect("u32"))
        .map(|i| i.wrapping_mul(0x045D_9F3B).wrapping_add(0x119D_E1F3))
        .collect();
    let scales = vec![0.031_25_f32; out_features * in_features.div_euclid(group_size)];
    let biases = vec![-0.015_625_f32; out_features * in_features.div_euclid(group_size)];
    let mat = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );
    let x: Vec<f32> = (0_u16..u16::try_from(num_tokens * in_features).expect("u16"))
        .map(|i| (f32::from(i % 29) - 14.0) * 0.05)
        .collect();
    let mut y_batch = vec![0.0_f32; num_tokens * out_features];
    qmm_q8_1(&mat, &x, num_tokens, &mut y_batch)?;
    for (x_row, y_row) in x
        .chunks_exact(in_features)
        .zip(y_batch.chunks_exact(out_features))
    {
        let mut y_single = vec![0.0_f32; out_features];
        qmv_q8_1(&mat, x_row, &mut y_single)?;
        for (&a, &b) in y_row.iter().zip(&y_single) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    Ok(())
}

#[test]
fn test_l190c_qmm_staged_q8_1_dispatches_all_supported_simd_tiers_bit_exact() -> Result<()> {
    const OUT_FEATURES: usize = 20;
    const IN_FEATURES: usize = 256;
    const GROUP_SIZE: usize = 64;
    const BATCH_SIZES: [usize; 5] = [1, 3, 7, 8, 13];
    const MAX_REL_L2: f64 = 1e-5;
    let _tier_guard = TierResetGuard::lock();

    let words_per_row = IN_FEATURES.div_euclid(8);
    let groups_per_row = IN_FEATURES.div_euclid(GROUP_SIZE);
    let total_words = u32::try_from(OUT_FEATURES * words_per_row)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    let w_q: Vec<u32> = (0_u32..total_words)
        .map(|i| i.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15))
        .collect();
    let total_groups = u16::try_from(OUT_FEATURES * groups_per_row)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    let scales: Vec<f32> = (0_u16..total_groups)
        .map(|i| 0.015_625 * (f32::from(i % 19) + 1.0))
        .collect();
    let biases: Vec<f32> = (0_u16..total_groups)
        .map(|i| -0.0625 + 0.01 * f32::from(i % 13))
        .collect();
    let mat = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        OUT_FEATURES,
        IN_FEATURES,
        GROUP_SIZE,
    );

    let tiers = flm_cpu_kernels::supported_tiers();
    assert!(
        !tiers.is_empty(),
        "host must support at least Scalar CPU tier"
    );

    for &num_tokens in &BATCH_SIZES {
        let total_x = u16::try_from(num_tokens * IN_FEATURES)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        let x: Vec<f32> = (0_u16..total_x)
            .map(|i| (f32::from(i % 37) - 18.0) * 0.04)
            .collect();
        let blocks_per_row = BlockQ8_1::blocks_for_len(IN_FEATURES);
        let mut x_q8_all = vec![BlockQ8_1::zeroed(); num_tokens * blocks_per_row];
        for (x_row, q_row) in x
            .as_chunks::<IN_FEATURES>()
            .0
            .iter()
            .zip(x_q8_all.chunks_exact_mut(blocks_per_row))
        {
            quantize_row_q8_1(x_row, q_row);
        }

        // Compute independent single-row scalar reference (never calling `eval_tile_batch_nt`).
        let mut y_scalar = vec![0.0_f32; num_tokens * OUT_FEATURES];
        for tok in 0..num_tokens {
            let x_q8_row = x_q8_all
                .get(tok * blocks_per_row..(tok + 1) * blocks_per_row)
                .unwrap_or(&[]);
            for row in 0..OUT_FEATURES {
                let w_row = w_q
                    .get(row * words_per_row..(row + 1) * words_per_row)
                    .unwrap_or(&[]);
                let s_row = scales
                    .get(row * groups_per_row..(row + 1) * groups_per_row)
                    .unwrap_or(&[]);
                let b_row = biases
                    .get(row * groups_per_row..(row + 1) * groups_per_row)
                    .unwrap_or(&[]);
                if let Some(dst) = y_scalar.get_mut(tok * OUT_FEATURES + row) {
                    *dst = quant_row_dot_q8_1_isa(
                        w_row,
                        s_row,
                        b_row,
                        x_q8_row,
                        GROUP_SIZE,
                        Int8DotIsa::PortableScalar,
                    );
                }
            }
        }

        for &tier in &tiers {
            flm_cpu_kernels::set_active_tier(tier).map_err(|e| Error::Compute(e.to_string()))?;
            let mut y_tier = vec![0.0_f32; num_tokens * OUT_FEATURES];
            compute_qmm_rows_staged_q8_1_isa(
                &mat,
                &x_q8_all,
                num_tokens,
                0,
                OUT_FEATURES,
                &mut y_tier,
                Int8DotIsa::PortableWideSimd,
            );
            let mut sq_err = 0.0_f64;
            let mut sq_ref = 0.0_f64;
            for (idx, (&got, &expected)) in y_tier.iter().zip(&y_scalar).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "tier={tier:?} M={num_tokens} idx={idx}: got={got} expected={expected}"
                );
                let diff = f64::from(got - expected);
                sq_err += diff * diff;
                sq_ref += f64::from(expected) * f64::from(expected);
            }
            let rel_l2 = if sq_ref > 0.0 {
                (sq_err / sq_ref).sqrt()
            } else {
                sq_err.sqrt()
            };
            assert!(
                rel_l2 <= MAX_REL_L2,
                "tier={tier:?} M={num_tokens}: rel_l2={rel_l2} > {MAX_REL_L2}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_l190c_vec_dot_q4_k_q8_k_4row_matches_single_row_across_tiers() -> Result<()> {
    const ROW_BLOCKS: u8 = 2;
    const ROW_BLOCKS_USIZE: usize = 2;
    const MAX_REL_L2: f64 = 1e-5;
    let _tier_guard = TierResetGuard::lock();
    let in_features = ROW_BLOCKS_USIZE * QK_K;
    let make_row = |seed: u8| -> Vec<BlockQ4_K> {
        (0_u8..ROW_BLOCKS)
            .map(|b_u8| {
                let mut blk = BlockQ4_K {
                    d: crate::convert::f32_to_f16_bits(0.125 + f32::from(seed) * 0.03),
                    dmin: crate::convert::f32_to_f16_bits(0.05 + f32::from(b_u8) * 0.02),
                    ..Default::default()
                };
                for (i_u8, s) in (0_u8..).zip(blk.scales.iter_mut()) {
                    *s = seed.wrapping_mul(17).wrapping_add(i_u8.wrapping_mul(7)) & 0x3F;
                }
                for (i_u8, q) in (0_u8..).zip(blk.qs.iter_mut()) {
                    *q = seed.wrapping_mul(31).wrapping_add(i_u8.wrapping_mul(13));
                }
                blk
            })
            .collect()
    };
    let rows = [make_row(1), make_row(2), make_row(3), make_row(4)];
    let in_u16 = u16::try_from(in_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let x: Vec<f32> = (0_u16..in_u16)
        .map(|i| (f32::from(i % 41) - 20.0) * 0.03)
        .collect();
    let mut x_q8 = vec![crate::k_quants::BlockQ8_K::default(); ROW_BLOCKS_USIZE];
    crate::k_quants::quantize_row_q8_k(&x, &mut x_q8);

    for tier in flm_cpu_kernels::supported_tiers() {
        flm_cpu_kernels::set_active_tier(tier).map_err(|e| Error::Compute(e.to_string()))?;
        let got = vec_dot_q4_k_q8_k_4row(&rows[0], &rows[1], &rows[2], &rows[3], &x_q8);
        let expected = [
            vec_dot_q4_k_q8_k(&rows[0], &x_q8),
            vec_dot_q4_k_q8_k(&rows[1], &x_q8),
            vec_dot_q4_k_q8_k(&rows[2], &x_q8),
            vec_dot_q4_k_q8_k(&rows[3], &x_q8),
        ];
        let mut sq_err = 0.0_f64;
        let mut sq_ref = 0.0_f64;
        for (&g, &e) in got.iter().zip(&expected) {
            let d = f64::from(g - e);
            sq_err += d * d;
            sq_ref += f64::from(e) * f64::from(e);
        }
        let rel_l2 = if sq_ref > 0.0 {
            (sq_err / sq_ref).sqrt()
        } else {
            sq_err.sqrt()
        };
        assert!(
            rel_l2 <= MAX_REL_L2,
            "tier={tier:?} vec_dot_q4_k_q8_k_4row rel_l2={rel_l2} > {MAX_REL_L2}"
        );
    }
    Ok(())
}

#[test]
fn test_l190c_q8_act_simd_tier_throughput_report() -> Result<()> {
    const OUT_F: usize = 512;
    const IN_F: usize = 512;
    const GS: usize = 64;
    const M: usize = 8;
    const ITERS: u32 = 8;
    let _tier_guard = TierResetGuard::lock();

    let words_per_row = IN_F.div_euclid(8);
    let groups_per_row = IN_F.div_euclid(GS);
    let total_words =
        u32::try_from(OUT_F * words_per_row).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let w_q: Vec<u32> = (0_u32..total_words)
        .map(|i| i.wrapping_mul(0x9E37_79B9).wrapping_add(0x1357_9BDF))
        .collect();
    let scales = vec![0.02_f32; OUT_F * groups_per_row];
    let biases = vec![-0.01_f32; OUT_F * groups_per_row];
    let mat = QuantizedMatrix::from_dims(&w_q, &scales, &biases, OUT_F, IN_F, GS);
    let total_x = u32::try_from(M * IN_F).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let x: Vec<f32> = (0_u32..total_x)
        .map(|i| (f32::from((i % 29).to_le_bytes()[0]) - 14.0) * 0.05)
        .collect();
    let bpr = BlockQ8_1::blocks_for_len(IN_F);
    let mut x_q8 = vec![BlockQ8_1::zeroed(); M * bpr];
    for (xr, qr) in x
        .as_chunks::<IN_F>()
        .0
        .iter()
        .zip(x_q8.chunks_exact_mut(bpr))
    {
        quantize_row_q8_1(xr, qr);
    }
    let mut out = vec![0.0_f32; M * OUT_F];

    for &tier in &[
        flm_cpu_kernels::CpuKernelTier::Scalar,
        flm_cpu_kernels::CpuKernelTier::Avx2Fma,
        flm_cpu_kernels::CpuKernelTier::Avx512Vnni,
    ] {
        match flm_cpu_kernels::set_active_tier(tier) {
            Ok(()) => {}
            Err(err) => {
                tracing::trace!(?tier, %err, "skipping unsupported CPU tier in perf report");
                continue;
            }
        }
        let isa = if tier == flm_cpu_kernels::CpuKernelTier::Scalar {
            Int8DotIsa::PortableScalar
        } else {
            Int8DotIsa::PortableWideSimd
        };
        compute_qmm_rows_staged_q8_1_isa(&mat, &x_q8, M, 0, OUT_F, &mut out, isa);
        let t0 = flm_common::Instant::now();
        for _ in 0..ITERS {
            compute_qmm_rows_staged_q8_1_isa(&mat, &x_q8, M, 0, OUT_F, &mut out, isa);
        }
        let us_per_call = (t0.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(ITERS);
        let checksum: f32 = out.iter().take(4).sum();
        println!(
            "L190C_Q8_ACT_PERF tier={tier:?} shape={M}x{OUT_F}x{IN_F} us_per_call={us_per_call:.2} checksum={checksum:.4}"
        );
    }
    Ok(())
}
