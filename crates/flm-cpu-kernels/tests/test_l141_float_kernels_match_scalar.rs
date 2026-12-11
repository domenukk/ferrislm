// verification-level: V5
//! Integration acceptance tests for `L141.B.3`: Float host kernels per tier (`vec_dot_f32`,
//! `rmsnorm`, `softmax`, `silu`, `silu_mul`, `gelu`, `rope`).
//!
//! Verifies that every supported tier in [`CpuKernelTier::ALL`] matches the portable scalar
//! reference within the documented ULP and relative/absolute tolerance bounds across:
//! 1. Pseudo-random normal inputs across aligned and unaligned/odd lengths (`1, 3, 7, 15, 31, 33, 65`);
//! 2. IEEE-754 subnormal inputs (`f32::from_bits(1..=0x007F_FFFF)`);
//! 3. IEEE-754 infinities (`f32::INFINITY`, `f32::NEG_INFINITY`) and extreme magnitudes.
#![cfg(test)]

use flm_cpu_kernels::{CpuFeatureSet, CpuKernelTable, CpuKernelTier};

/// Maximum ULP bound for algebraic/FMA and transcendental SIMD float kernels.
const MAX_ULP_BOUND: u32 = 16;

/// Absolute fallback tolerance near zero where ULP steps are subnormal/tiny.
const ABS_TOL_NEAR_ZERO: f32 = 1e-5;

/// Relative tolerance for multi-element reductions (`vec_dot_f32`, `rmsnorm`, `softmax`).
const REL_TOL_REDUCTION: f32 = 1e-5;

/// Odd and prime lengths not divisible by 4 (NEON), 8 (AVX2), or 16 (AVX-512), plus aligned sizes.
const TEST_LENGTHS: [usize; 14] = [1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65, 127];

const fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn lcg_f32(state: &mut u64, min: f32, max: f32) -> f32 {
    let bytes = lcg_next(state).to_le_bytes();
    let bits = u16::from_le_bytes([bytes[6], bytes[7]]);
    let unit = f32::from(bits) / f32::from(u16::MAX);
    min + unit * (max - min)
}

const fn float_to_ordered_u32(f: f32) -> u32 {
    let bits = f.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

const fn ulp_distance(a: f32, b: f32) -> u32 {
    let a_bits = a.to_bits();
    let b_bits = b.to_bits();
    if a_bits == b_bits || (a_bits.trailing_zeros() >= 31 && b_bits.trailing_zeros() >= 31) {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_infinite() || b.is_infinite() {
        return u32::MAX;
    }
    float_to_ordered_u32(a).abs_diff(float_to_ordered_u32(b))
}

fn assert_float_close(
    tier: CpuKernelTier,
    kernel: &str,
    len: usize,
    idx: usize,
    got: f32,
    expected: f32,
) {
    if expected.is_nan() {
        assert!(
            got.is_nan(),
            "tier {tier} {kernel} (len={len}, idx={idx}): expected NaN, got {got}"
        );
        return;
    }
    if expected.is_infinite() {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "tier {tier} {kernel} (len={len}, idx={idx}): expected {expected}, got {got}"
        );
        return;
    }
    assert!(
        got.is_finite(),
        "tier {tier} {kernel} (len={len}, idx={idx}): expected finite {expected}, got {got}"
    );

    let ulp = ulp_distance(got, expected);
    let abs_diff = (got - expected).abs();
    let rel_diff = abs_diff / (expected.abs().max(1.0_f32));

    assert!(
        ulp <= MAX_ULP_BOUND || abs_diff <= ABS_TOL_NEAR_ZERO || rel_diff <= REL_TOL_REDUCTION,
        "tier {tier} {kernel} mismatch (len={len}, idx={idx}): got={got} (0x{:08x}), expected={expected} (0x{:08x}), ulp={ulp}, abs_diff={abs_diff}",
        got.to_bits(),
        expected.to_bits()
    );
}

fn supported_tiers_from_all() -> Vec<CpuKernelTier> {
    let features = CpuFeatureSet::detect();
    CpuKernelTier::ALL
        .into_iter()
        .filter(|&tier| features.supports_tier(tier) && tier.is_supported())
        .collect()
}

#[test]
fn test_random_float_kernels_match_scalar_across_all_tiers_and_odd_lengths() {
    let scalar = CpuKernelTable::scalar();
    let tiers = supported_tiers_from_all();
    assert!(!tiers.is_empty(), "at least Scalar tier must be supported");

    let mut rng = 0x141_B003_A001_u64;

    for &tier in &tiers {
        let table = CpuKernelTable::for_tier(tier);

        for &len in &TEST_LENGTHS {
            for trial in 0..8 {
                let mut x = Vec::with_capacity(len);
                let mut y = Vec::with_capacity(len);
                let mut w = Vec::with_capacity(len);
                for _ in 0..len {
                    x.push(lcg_f32(&mut rng, -4.0_f32, 4.0_f32));
                    y.push(lcg_f32(&mut rng, -3.0_f32, 3.0_f32));
                    w.push(lcg_f32(&mut rng, 0.25_f32, 2.0_f32));
                }

                // 1. vec_dot_f32
                let dot_got = (table.vec_dot_f32)(&x, &y);
                let dot_exp = (scalar.vec_dot_f32)(&x, &y);
                assert_float_close(tier, "vec_dot_f32", len, trial, dot_got, dot_exp);

                // 2. rmsnorm
                let mut rms_got = vec![-999.0_f32; len];
                let mut rms_exp = vec![-999.0_f32; len];
                (table.rmsnorm)(&mut rms_got, &x, &w, 1e-5_f32);
                (scalar.rmsnorm)(&mut rms_exp, &x, &w, 1e-5_f32);
                for i in 0..len {
                    assert_float_close(tier, "rmsnorm", len, i, rms_got[i], rms_exp[i]);
                }

                // 3. softmax
                let mut sm_got = x.clone();
                let mut sm_exp = x.clone();
                (table.softmax)(&mut sm_got);
                (scalar.softmax)(&mut sm_exp);
                for i in 0..len {
                    assert_float_close(tier, "softmax", len, i, sm_got[i], sm_exp[i]);
                }

                // 4. silu
                let mut silu_got = vec![-999.0_f32; len];
                let mut silu_exp = vec![-999.0_f32; len];
                (table.silu)(&mut silu_got, &x);
                (scalar.silu)(&mut silu_exp, &x);
                for i in 0..len {
                    assert_float_close(tier, "silu", len, i, silu_got[i], silu_exp[i]);
                }

                // 5. silu_mul
                let mut smul_got = vec![-999.0_f32; len];
                let mut smul_exp = vec![-999.0_f32; len];
                (table.silu_mul)(&mut smul_got, &x, &y);
                (scalar.silu_mul)(&mut smul_exp, &x, &y);
                for i in 0..len {
                    assert_float_close(tier, "silu_mul", len, i, smul_got[i], smul_exp[i]);
                }

                // 5b. silu_mul_inplace and exp_shifted (softmax numerator)
                let mut inplace_got = x.clone();
                let mut inplace_exp = x.clone();
                (table.silu_mul_inplace)(&mut inplace_got, &y);
                (scalar.silu_mul_inplace)(&mut inplace_exp, &y);
                for i in 0..len {
                    assert_float_close(
                        tier,
                        "silu_mul_inplace",
                        len,
                        i,
                        inplace_got[i],
                        inplace_exp[i],
                    );
                }
                let shift = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut numerator_got = x.clone();
                let mut numerator_want = x.clone();
                let numerator_sum_got = (table.exp_shifted)(&mut numerator_got, shift);
                let numerator_sum_want = (scalar.exp_shifted)(&mut numerator_want, shift);
                assert_float_close(
                    tier,
                    "exp_shifted(sum)",
                    len,
                    trial,
                    numerator_sum_got,
                    numerator_sum_want,
                );
                for i in 0..len {
                    assert_float_close(
                        tier,
                        "exp_shifted",
                        len,
                        i,
                        numerator_got[i],
                        numerator_want[i],
                    );
                }

                // 6. gelu
                let mut gelu_got = vec![-999.0_f32; len];
                let mut gelu_exp = vec![-999.0_f32; len];
                (table.gelu)(&mut gelu_got, &x);
                (scalar.gelu)(&mut gelu_exp, &x);
                for i in 0..len {
                    assert_float_close(tier, "gelu", len, i, gelu_got[i], gelu_exp[i]);
                }

                // 7. rope (test both copy tail and pair rotation tail across head_dim sizes)
                let head_dim = if len >= 18 {
                    14_usize
                } else if len >= 6 {
                    6_usize
                } else {
                    2_usize
                };
                let n_heads = match len.checked_div(head_dim) {
                    Some(q) if q > 0 => q,
                    _ => 1,
                };
                let half_dim = head_dim >> 1;
                let mut cos = Vec::with_capacity(half_dim);
                let mut sin = Vec::with_capacity(half_dim);
                for _ in 0..half_dim {
                    let angle = lcg_f32(&mut rng, -std::f32::consts::PI, std::f32::consts::PI);
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
                let mut rope_got = vec![-999.0_f32; len];
                let mut rope_exp = vec![-999.0_f32; len];
                (table.rope)(&mut rope_got, &x, &cos, &sin, n_heads, head_dim);
                (scalar.rope)(&mut rope_exp, &x, &cos, &sin, n_heads, head_dim);
                for i in 0..len {
                    assert_float_close(tier, "rope", len, i, rope_got[i], rope_exp[i]);
                }
            }
        }
    }
}

#[test]
fn test_subnormal_inputs_match_scalar() {
    let scalar = CpuKernelTable::scalar();
    let tiers = supported_tiers_from_all();
    let odd_lengths = [1_usize, 3, 7, 15, 31, 33, 65];

    let subnormals = [
        f32::from_bits(0x0000_0001),
        -f32::from_bits(0x0000_0001),
        f32::from_bits(0x0000_1234),
        -f32::from_bits(0x0000_5678),
        f32::from_bits(0x007F_FFFF),
        -f32::from_bits(0x007F_FFFF),
        0.0_f32,
        -0.0_f32,
    ];

    for &tier in &tiers {
        let table = CpuKernelTable::for_tier(tier);

        for &len in &odd_lengths {
            let mut x = Vec::with_capacity(len);
            let mut y = Vec::with_capacity(len);
            let mut w = Vec::with_capacity(len);
            for i in 0..len {
                x.push(subnormals[i % subnormals.len()]);
                y.push(subnormals[(i + 3) % subnormals.len()]);
                w.push(1.0_f32 + subnormals[(i + 1) % subnormals.len()]);
            }

            let dot_got = (table.vec_dot_f32)(&x, &y);
            let dot_exp = (scalar.vec_dot_f32)(&x, &y);
            assert_float_close(tier, "vec_dot_f32(subnormal)", len, 0, dot_got, dot_exp);

            let mut rms_got = vec![-1.0_f32; len];
            let mut rms_exp = vec![-1.0_f32; len];
            (table.rmsnorm)(&mut rms_got, &x, &w, 1e-5_f32);
            (scalar.rmsnorm)(&mut rms_exp, &x, &w, 1e-5_f32);
            for i in 0..len {
                assert_float_close(tier, "rmsnorm(subnormal)", len, i, rms_got[i], rms_exp[i]);
            }

            let mut sm_got = x.clone();
            let mut sm_exp = x.clone();
            (table.softmax)(&mut sm_got);
            (scalar.softmax)(&mut sm_exp);
            for i in 0..len {
                assert_float_close(tier, "softmax(subnormal)", len, i, sm_got[i], sm_exp[i]);
            }

            let mut silu_got = vec![-1.0_f32; len];
            let mut silu_exp = vec![-1.0_f32; len];
            (table.silu)(&mut silu_got, &x);
            (scalar.silu)(&mut silu_exp, &x);
            for i in 0..len {
                assert_float_close(tier, "silu(subnormal)", len, i, silu_got[i], silu_exp[i]);
            }

            let mut smul_got = vec![-1.0_f32; len];
            let mut smul_exp = vec![-1.0_f32; len];
            (table.silu_mul)(&mut smul_got, &x, &y);
            (scalar.silu_mul)(&mut smul_exp, &x, &y);
            for i in 0..len {
                assert_float_close(
                    tier,
                    "silu_mul(subnormal)",
                    len,
                    i,
                    smul_got[i],
                    smul_exp[i],
                );
            }

            let mut gelu_got = vec![-1.0_f32; len];
            let mut gelu_exp = vec![-1.0_f32; len];
            (table.gelu)(&mut gelu_got, &x);
            (scalar.gelu)(&mut gelu_exp, &x);
            for i in 0..len {
                assert_float_close(tier, "gelu(subnormal)", len, i, gelu_got[i], gelu_exp[i]);
            }

            let head_dim = if len >= 14 { 14_usize } else { 2_usize };
            let cos = vec![0.866_025_4_f32; head_dim >> 1];
            let sin = vec![0.5_f32; head_dim >> 1];
            let mut rope_got = vec![-1.0_f32; len];
            let mut rope_exp = vec![-1.0_f32; len];
            (table.rope)(&mut rope_got, &x, &cos, &sin, 1, head_dim);
            (scalar.rope)(&mut rope_exp, &x, &cos, &sin, 1, head_dim);
            for i in 0..len {
                assert_float_close(tier, "rope(subnormal)", len, i, rope_got[i], rope_exp[i]);
            }
        }
    }
}

#[test]
fn test_infinities_and_special_values_match_scalar() {
    let scalar = CpuKernelTable::scalar();
    let tiers = supported_tiers_from_all();
    let odd_lengths = [1_usize, 3, 7, 15, 31, 33, 65];

    for &tier in &tiers {
        let table = CpuKernelTable::for_tier(tier);

        for &len in &odd_lengths {
            let mut x_inf = vec![0.5_f32; len];
            x_inf[0] = f32::INFINITY;
            if len > 2 {
                x_inf[len - 1] = f32::NEG_INFINITY;
            }
            let y_pos = vec![1.25_f32; len];

            // 1. vec_dot_f32 with +inf only
            let mut x_pos_inf = vec![1.0_f32; len];
            x_pos_inf[len - 1] = f32::INFINITY;
            let dot_got = (table.vec_dot_f32)(&x_pos_inf, &y_pos);
            let dot_exp = (scalar.vec_dot_f32)(&x_pos_inf, &y_pos);
            assert_float_close(tier, "vec_dot_f32(inf)", len, 0, dot_got, dot_exp);

            // 2. rmsnorm with infinities
            let w = vec![1.0_f32; len];
            let mut rms_got = vec![0.0_f32; len];
            let mut rms_exp = vec![0.0_f32; len];
            (table.rmsnorm)(&mut rms_got, &x_pos_inf, &w, 1e-5_f32);
            (scalar.rmsnorm)(&mut rms_exp, &x_pos_inf, &w, 1e-5_f32);
            for i in 0..len {
                assert_float_close(tier, "rmsnorm(inf)", len, i, rms_got[i], rms_exp[i]);
            }

            // 3. softmax with -inf masked logits
            let mut sm_neg_inf = vec![0.25_f32; len];
            sm_neg_inf[len - 1] = f32::NEG_INFINITY;
            let mut sm_got = sm_neg_inf.clone();
            let mut sm_exp = sm_neg_inf;
            (table.softmax)(&mut sm_got);
            (scalar.softmax)(&mut sm_exp);
            for i in 0..len {
                assert_float_close(tier, "softmax(-inf)", len, i, sm_got[i], sm_exp[i]);
            }

            // 4. silu with +inf and -inf
            let mut silu_got = vec![0.0_f32; len];
            let mut silu_exp = vec![0.0_f32; len];
            (table.silu)(&mut silu_got, &x_inf);
            (scalar.silu)(&mut silu_exp, &x_inf);
            for i in 0..len {
                assert_float_close(tier, "silu(inf)", len, i, silu_got[i], silu_exp[i]);
            }

            // 5. silu_mul with +inf and -inf
            let mut smul_got = vec![0.0_f32; len];
            let mut smul_exp = vec![0.0_f32; len];
            (table.silu_mul)(&mut smul_got, &x_inf, &y_pos);
            (scalar.silu_mul)(&mut smul_exp, &x_inf, &y_pos);
            for i in 0..len {
                assert_float_close(tier, "silu_mul(inf)", len, i, smul_got[i], smul_exp[i]);
            }

            // 6. gelu with +inf and -inf
            let mut gelu_got = vec![0.0_f32; len];
            let mut gelu_exp = vec![0.0_f32; len];
            (table.gelu)(&mut gelu_got, &x_inf);
            (scalar.gelu)(&mut gelu_exp, &x_inf);
            for i in 0..len {
                assert_float_close(tier, "gelu(inf)", len, i, gelu_got[i], gelu_exp[i]);
            }

            // 7. rope with +inf
            let head_dim = if len >= 14 { 14_usize } else { 2_usize };
            let cos = vec![0.866_025_4_f32; head_dim >> 1];
            let sin = vec![0.5_f32; head_dim >> 1];
            let mut rope_got = vec![-1.0_f32; len];
            let mut rope_exp = vec![-1.0_f32; len];
            (table.rope)(&mut rope_got, &x_pos_inf, &cos, &sin, 1, head_dim);
            (scalar.rope)(&mut rope_exp, &x_pos_inf, &cos, &sin, 1, head_dim);
            for i in 0..len {
                assert_float_close(tier, "rope(inf)", len, i, rope_got[i], rope_exp[i]);
            }
        }
    }
}

#[test]
fn test_exp_kernels_cover_full_range_and_keep_nan() {
    const SWEEP_MIN: f32 = -100.0;
    const SWEEP_STEP: f32 = 0.173;
    const SWEEP_POINTS: u16 = 1_157;
    let scalar = CpuKernelTable::scalar();
    let sweep: Vec<f32> = (0..SWEEP_POINTS)
        .map(|i| SWEEP_MIN + SWEEP_STEP * f32::from(i))
        .collect();
    let ones = vec![1.0_f32; sweep.len()];
    for tier in supported_tiers_from_all() {
        let table = CpuKernelTable::for_tier(tier);
        let mut exp_got = sweep.clone();
        let mut exp_exp = sweep.clone();
        let sum_got = (table.exp_shifted)(&mut exp_got, 0.0);
        let sum_exp = (scalar.exp_shifted)(&mut exp_exp, 0.0);
        assert_float_close(
            tier,
            "exp_shifted(sweep sum)",
            sweep.len(),
            0,
            sum_got,
            sum_exp,
        );
        for (i, (&got, &want)) in exp_got.iter().zip(&exp_exp).enumerate() {
            assert_float_close(tier, "exp_shifted(sweep)", sweep.len(), i, got, want);
        }
        let mut silu_got = sweep.clone();
        let mut silu_exp = sweep.clone();
        (table.silu_mul_inplace)(&mut silu_got, &ones);
        (scalar.silu_mul_inplace)(&mut silu_exp, &ones);
        for (i, (&got, &want)) in silu_got.iter().zip(&silu_exp).enumerate() {
            assert_float_close(tier, "silu_mul_inplace(sweep)", sweep.len(), i, got, want);
        }

        for len in [1_usize, 7, 8, 9, 17] {
            let mut poisoned = vec![0.5_f32; len];
            poisoned[len - 1] = f32::NAN;
            let mut gated = poisoned.clone();
            (table.silu_mul_inplace)(&mut gated, &vec![1.0_f32; len]);
            assert!(
                gated[len - 1].is_nan(),
                "tier {tier} silu_mul_inplace drops NaN (len {len})"
            );
            let sum = (table.exp_shifted)(&mut poisoned, 0.0);
            assert!(
                sum.is_nan(),
                "tier {tier} exp_shifted sum drops NaN (len {len})"
            );
        }
    }
}

/// Asserts `got` matches an `f64` dot product within `f32` rounding of its absolute term sum.
fn assert_dot_close(tier: CpuKernelTier, kernel: &str, case: &str, got: f32, terms: &[(f32, f32)]) {
    let want: f64 = terms
        .iter()
        .map(|&(a, b)| f64::from(a) * f64::from(b))
        .sum();
    let magnitude: f64 = terms
        .iter()
        .map(|&(a, b)| (f64::from(a) * f64::from(b)).abs())
        .sum();
    let tolerance = f64::from(REL_TOL_REDUCTION) * magnitude.max(1.0);
    assert!(
        (f64::from(got) - want).abs() <= tolerance,
        "tier {tier} {kernel} ({case}): got {got}, want {want}, tolerance {tolerance}"
    );
}

#[test]
fn test_attention_span_kernels_match_reference_across_tiers() {
    const HEAD_DIMS: [usize; 4] = [1, 7, 64, 96];
    const SPANS: [usize; 9] = [1, 5, 8, 9, 31, 32, 33, 40, 77];
    const LEADING_POSITIONS: usize = 3;
    const ROW_PADDING: usize = 5;
    let mut rng = 0x141_A77E_0001_u64;
    for tier in supported_tiers_from_all() {
        let table = CpuKernelTable::for_tier(tier);
        for head_dim in HEAD_DIMS {
            for span in SPANS {
                let case = format!("head_dim={head_dim}, span={span}");
                let plane_len = LEADING_POSITIONS + span;
                let q: Vec<f32> = (0..head_dim)
                    .map(|_idx| lcg_f32(&mut rng, -1.0, 1.0))
                    .collect();
                let keys_t: Vec<f32> = (0..head_dim * plane_len)
                    .map(|_idx| lcg_f32(&mut rng, -2.0, 2.0))
                    .collect();
                let mut scores = vec![f32::NAN; span];
                (table.score_span)(&mut scores, &q, &keys_t, plane_len, LEADING_POSITIONS);
                for (pos, &got) in scores.iter().enumerate() {
                    let terms: Vec<(f32, f32)> = q
                        .iter()
                        .enumerate()
                        .map(|(dim, &q_dim)| {
                            (q_dim, keys_t[dim * plane_len + LEADING_POSITIONS + pos])
                        })
                        .collect();
                    assert_dot_close(tier, "score_span", &case, got, &terms);
                }

                let row_stride = head_dim + ROW_PADDING;
                let weights: Vec<f32> = (0..span).map(|_idx| lcg_f32(&mut rng, 0.0, 1.0)).collect();
                let rows: Vec<f32> = (0..(span - 1) * row_stride + head_dim)
                    .map(|_idx| lcg_f32(&mut rng, -3.0, 3.0))
                    .collect();
                let mut out = vec![f32::NAN; head_dim];
                (table.weighted_row_sum)(&mut out, &weights, &rows, row_stride);
                for (col, &got) in out.iter().enumerate() {
                    let terms: Vec<(f32, f32)> = weights
                        .iter()
                        .enumerate()
                        .map(|(row, &w)| (w, rows[row * row_stride + col]))
                        .collect();
                    assert_dot_close(tier, "weighted_row_sum", &case, got, &terms);
                }
            }
        }
    }
}

#[test]
fn test_attention_span_kernels_handle_short_buffers_like_scalar() {
    const HEAD_DIM: usize = 4;
    const SPAN: usize = 16;
    let scalar = CpuKernelTable::scalar();
    let q = vec![1.0_f32; HEAD_DIM];
    let keys_t = vec![0.5_f32; HEAD_DIM * SPAN - 1];
    let weights = vec![1.0_f32; SPAN];
    let rows = vec![2.0_f32; (SPAN - 1) * HEAD_DIM + HEAD_DIM - 1];
    for tier in supported_tiers_from_all() {
        let table = CpuKernelTable::for_tier(tier);
        let mut got = vec![f32::NAN; SPAN];
        let mut want = vec![f32::NAN; SPAN];
        (table.score_span)(&mut got, &q, &keys_t, SPAN, 0);
        (scalar.score_span)(&mut want, &q, &keys_t, SPAN, 0);
        assert_eq!(got, want, "tier {tier} score_span short keys");
        let mut got = vec![f32::NAN; HEAD_DIM];
        let mut want = vec![f32::NAN; HEAD_DIM];
        (table.weighted_row_sum)(&mut got, &weights, &rows, HEAD_DIM);
        (scalar.weighted_row_sum)(&mut want, &weights, &rows, HEAD_DIM);
        assert_eq!(got, want, "tier {tier} weighted_row_sum short rows");
    }
}

#[test]
fn test_cross_isa_portable_simd_and_quantize_block_portable_match_scalar() {
    use flm_cpu_kernels::{
        Q8_BLOCK_ELEMS,
        kernels::quant_q8_1::{quantize_block_portable, quantize_block_scalar},
    };

    let scalar = CpuKernelTable::scalar();
    // On x86_64, CpuKernelTier::NeonDotprod dispatches through the `wide` 8-lane SIMD `*_portable`
    // implementations in `avx2_math.rs`; on aarch64/wasm32, CpuKernelTier::Avx2Fma does the same.
    let cross_isa_tier = if cfg!(target_arch = "aarch64") {
        CpuKernelTier::Avx2Fma
    } else {
        CpuKernelTier::NeonDotprod
    };
    let table = CpuKernelTable::for_tier(cross_isa_tier);
    let mut rng = 0x141_C0DE_51D0_u64;

    for len in [1_usize, 3, 7, 8, 15, 31, 33] {
        let x: Vec<f32> = std::iter::repeat_with(|| lcg_f32(&mut rng, -3.5, 3.5))
            .take(len)
            .collect();
        let y: Vec<f32> = std::iter::repeat_with(|| lcg_f32(&mut rng, -2.5, 2.5))
            .take(len)
            .collect();
        let w: Vec<f32> = std::iter::repeat_with(|| lcg_f32(&mut rng, 0.2, 1.8))
            .take(len)
            .collect();
        let qi_a: Vec<i8> = std::iter::repeat_with(|| {
            let b = lcg_next(&mut rng).to_le_bytes()[3].cast_signed();
            b.clamp(-100, 100)
        })
        .take(len)
        .collect();
        let qi_b: Vec<i8> = std::iter::repeat_with(|| {
            let b = lcg_next(&mut rng).to_le_bytes()[4].cast_signed();
            b.clamp(-100, 100)
        })
        .take(len)
        .collect();

        assert_float_close(
            cross_isa_tier,
            "portable vec_dot_f32",
            len,
            0,
            (table.vec_dot_f32)(&x, &y),
            (scalar.vec_dot_f32)(&x, &y),
        );
        assert_eq!(
            (table.vec_dot_i8)(&qi_a, &qi_b),
            (scalar.vec_dot_i8)(&qi_a, &qi_b),
            "portable vec_dot_i8 mismatch at len={len}"
        );

        let mut rms_got = vec![0.0_f32; len];
        let mut rms_exp = vec![0.0_f32; len];
        (table.rmsnorm)(&mut rms_got, &x, &w, 1e-5);
        (scalar.rmsnorm)(&mut rms_exp, &x, &w, 1e-5);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable rmsnorm",
                len,
                i,
                rms_got[i],
                rms_exp[i],
            );
        }

        let mut sm_got = x.clone();
        let mut sm_exp = x.clone();
        (table.softmax)(&mut sm_got);
        (scalar.softmax)(&mut sm_exp);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable softmax",
                len,
                i,
                sm_got[i],
                sm_exp[i],
            );
        }

        let mut silu_got = vec![0.0_f32; len];
        let mut silu_exp = vec![0.0_f32; len];
        (table.silu)(&mut silu_got, &x);
        (scalar.silu)(&mut silu_exp, &x);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable silu",
                len,
                i,
                silu_got[i],
                silu_exp[i],
            );
        }

        let mut smul_got = vec![0.0_f32; len];
        let mut smul_exp = vec![0.0_f32; len];
        (table.silu_mul)(&mut smul_got, &x, &y);
        (scalar.silu_mul)(&mut smul_exp, &x, &y);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable silu_mul",
                len,
                i,
                smul_got[i],
                smul_exp[i],
            );
        }

        let mut gelu_got = vec![0.0_f32; len];
        let mut gelu_exp = vec![0.0_f32; len];
        (table.gelu)(&mut gelu_got, &x);
        (scalar.gelu)(&mut gelu_exp, &x);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable gelu",
                len,
                i,
                gelu_got[i],
                gelu_exp[i],
            );
        }

        let mut gated_gelu_got = x.clone();
        let mut gated_gelu_exp = x;
        (table.geglu_mul_inplace)(&mut gated_gelu_got, &y);
        (scalar.geglu_mul_inplace)(&mut gated_gelu_exp, &y);
        for i in 0..len {
            assert_float_close(
                cross_isa_tier,
                "portable geglu_mul_inplace",
                len,
                i,
                gated_gelu_got[i],
                gated_gelu_exp[i],
            );
        }
    }

    // Verify quantize_block_portable matches quantize_block_scalar on normal, zero, and NaN/Inf inputs
    let mut normal_block = [0.0_f32; Q8_BLOCK_ELEMS];
    for slot in &mut normal_block {
        *slot = lcg_f32(&mut rng, -6.0, 6.0);
    }
    let q_port = quantize_block_portable(&normal_block);
    let q_scal = quantize_block_scalar(&normal_block);
    assert_eq!(q_port.d.to_bits(), q_scal.d.to_bits());
    assert_eq!(q_port.sum.to_bits(), q_scal.sum.to_bits());
    assert_eq!(q_port.qs, q_scal.qs);

    let zero_block = [0.0_f32; Q8_BLOCK_ELEMS];
    let q_zero = quantize_block_portable(&zero_block);
    assert_eq!(q_zero.d.to_bits(), 0.0_f32.to_bits());
    assert_eq!(q_zero.sum.to_bits(), 0.0_f32.to_bits());
    assert_eq!(q_zero.qs, [0i8; Q8_BLOCK_ELEMS]);

    let mut non_finite_block = normal_block;
    non_finite_block[0] = f32::NAN;
    non_finite_block[7] = f32::INFINITY;
    non_finite_block[15] = f32::NEG_INFINITY;
    let q_nf_port = quantize_block_portable(&non_finite_block);
    let q_nf_scal = quantize_block_scalar(&non_finite_block);
    assert_eq!(q_nf_port.d.to_bits(), q_nf_scal.d.to_bits());
    assert_eq!(q_nf_port.sum.to_bits(), q_nf_scal.sum.to_bits());
    assert_eq!(q_nf_port.qs, q_nf_scal.qs);
    assert_eq!(q_nf_port.qs[0], 0);
    assert_eq!(q_nf_port.qs[7], 0);
    assert_eq!(q_nf_port.qs[15], 0);
}
