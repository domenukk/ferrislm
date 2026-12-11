//! Precision tolerances and distance metrics per `docs/design/conformance_and_benchmarks.md` §9.3.

/// Relative L2 tolerance between Rust CPU f32 and Rust GPU f32 (same math, different accumulation).
pub const TOL_CPU_GPU_F32: f64 = 1e-5;

/// Relative L2 tolerance for QMV and GEMM between CPU and GPU (`L83.A.2`).
///
/// Accounts for reduction trees in workgroup shared memory versus CPU scalar float addition
/// (`docs/design/conformance_and_benchmarks.md` §9.3).
pub const TOL_QMV_CPU_GPU_F32: f64 = 8e-3;

/// Relative L2 tolerance for RoPE transcendental functions (sin/cos) between CPU f64/f32 and GPU hardware intrinsics.
pub const TOL_ROPE_CPU_GPU_F32: f64 = 1e-4;

/// Relative L2 tolerance between Rust CPU f16 and Rust GPU f16 (`docs/design/conformance_and_benchmarks.md` §9.3).
pub const TOL_CPU_GPU_F16: f64 = 1e-3;

/// Relative L2 tolerance between Rust f32 and MLX bf16 for a single operation.
pub const TOL_MLX_OP_BF16: f64 = 5e-3;

/// Relative L2 tolerance between Rust f32 and MLX bf16 across the full 24-layer forward pass on
/// logits.
pub const TOL_MLX_FORWARD_LOGITS: f64 = 2e-2;

/// Minimum greedy token match count out of 64 tokens.
pub const TOL_GREEDY_TOKENS_MIN_64: usize = 62;

/// Maximum absolute tolerance for dequantization of a real expert tensor (must match exactly).
pub const TOL_DEQUANT_REAL_EXPERT_MAX_ABS: f32 = 0.0;

/// Relative L2 tolerance for streaming vs resident model execution equivalence (`docs/design/conformance_and_benchmarks.md` §9.6).
pub const TOL_STREAMING_EQUIVALENCE: f64 = 1e-6;

/// Relative L2 tolerance between absorbed MLA decode and standard expanded MLA decode (`docs/design/numerics_and_quant.md` §6.9.3, L24.5).
pub const TOL_MLA_FORM_EQUIVALENCE: f64 = 1e-4;

/// Relative L2 tolerance between GPU Split-K absorbed MLA decode and naive decode over long sequence splits (`docs/design/numerics_and_quant.md` §6.9.3, L75.H.4).
pub const TOL_MLA_SPLITK_GPU: f64 = 1e-2;

/// Minimum top-8 set agreement ratio for Tier-1 requantised coprocessors vs CPU reference (`docs/coprocessor.md` §2).
pub const TOL_COPROCESSOR_TOP8_AGREEMENT_MIN: f64 = 0.95;

/// Minimum relative hit rate ratio of Tier-1 coprocessor predictions compared to Tier-3 baseline (`docs/coprocessor.md` §2).
pub const TOL_COPROCESSOR_HIT_RATE_BASELINE_RATIO_MIN: f64 = 1.0;

/// Compute relative L2 distance: `||a - b||_2 / (||b||_2 + 1e-12)`.
///
/// # Panics
/// Panics if `a.len != b.len`.
#[must_use]
pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "Vectors must have matching length");
    let mut sum_diff_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;

    for (&val_a, &val_b) in a.iter().zip(b.iter()) {
        let diff = (f64::from(val_a)) - (f64::from(val_b));
        sum_diff_sq += diff * diff;
        sum_ref_sq += (f64::from(val_b)) * (f64::from(val_b));
    }

    sum_diff_sq.sqrt() / (sum_ref_sq.sqrt() + 1e-12)
}

/// Compute maximum absolute difference between two slices: `max(|a_i - b_i|)`.
///
/// # Panics
/// Panics if `a.len != b.len`.
#[must_use]
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Vectors must have matching length");
    let mut max_diff = 0.0f32;
    for (&val_a, &val_b) in a.iter().zip(b.iter()) {
        let diff = (val_a - val_b).abs();
        if !diff.is_finite() {
            return f32::NAN;
        }
        if diff > max_diff {
            max_diff = diff;
        }
    }
    max_diff
}

/// Check if two slices are within a relative L2 tolerance without panicking.
#[must_use]
pub fn is_within_tolerance(a: &[f32], b: &[f32], tol: f64) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let diff = rel_l2(a, b);
    diff.is_finite() && diff <= tol
}

/// Assert that the relative L2 distance between `actual` and `expected` is within `tol`.
///
/// # Panics
/// Panics if slice lengths differ or if `rel_l2(actual, expected) > tol`.
#[track_caller]
pub fn assert_rel_l2(actual: &[f32], expected: &[f32], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "assert_rel_l2: slice lengths differ (actual={}, expected={})",
        actual.len(),
        expected.len()
    );
    let diff = rel_l2(actual, expected);
    assert!(
        diff.is_finite() && diff <= tol,
        "assert_rel_l2 failed: rel_l2 is {diff:.6e}, which exceeds tolerance {tol:.6e}"
    );
}

/// Compute relative L2 distance between two f16 slices: `||a - b||_2 / (||b||_2 + 1e-12)`.
///
/// # Panics
/// Panics if `a.len != b.len`.
#[must_use]
pub fn rel_l2_f16(a: &[half::f16], b: &[half::f16]) -> f64 {
    assert_eq!(a.len(), b.len(), "Vectors must have matching length");
    let mut sum_diff_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;

    for (&val_a, &val_b) in a.iter().zip(b.iter()) {
        let diff = f64::from(val_a.to_f32()) - f64::from(val_b.to_f32());
        sum_diff_sq += diff * diff;
        sum_ref_sq += f64::from(val_b.to_f32()) * f64::from(val_b.to_f32());
    }

    sum_diff_sq.sqrt() / (sum_ref_sq.sqrt() + 1e-12)
}

/// Assert that the relative L2 distance between `actual` and `expected` f16 slices is within `tol`.
///
/// # Panics
/// Panics if slice lengths differ or if `rel_l2_f16(actual, expected) > tol`.
#[track_caller]
pub fn assert_rel_l2_f16(actual: &[half::f16], expected: &[half::f16], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "assert_rel_l2_f16: slice lengths differ (actual={}, expected={})",
        actual.len(),
        expected.len()
    );
    let diff = rel_l2_f16(actual, expected);
    assert!(
        diff.is_finite() && diff <= tol,
        "assert_rel_l2_f16 failed: rel_l2 is {diff:.6e}, which exceeds tolerance {tol:.6e}"
    );
}

/// Assert that the maximum absolute difference between `actual` and `expected` is within `tol`.
///
/// # Panics
/// Panics if slice lengths differ or if `max_abs_diff(actual, expected) > tol`.
#[track_caller]
pub fn assert_max_abs(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "assert_max_abs: slice lengths differ (actual={}, expected={})",
        actual.len(),
        expected.len()
    );
    let diff = max_abs_diff(actual, expected);
    assert!(
        diff.is_finite() && diff <= tol,
        "assert_max_abs failed: max_abs is {diff:.6e}, which exceeds tolerance {tol:.6e}"
    );
}

/// Macro assertion for relative L2 tolerance check.
#[macro_export]
macro_rules! assert_rel_l2 {
    ($actual:expr, $expected:expr, $tol:expr $(,)?) => {
        $crate::tolerance::assert_rel_l2($actual, $expected, $tol);
    };
    ($actual:expr, $expected:expr, $tol:expr, $($arg:tt)+) => {
        let act: &[_] = $actual;
        let exp: &[_] = $expected;
        assert_eq!(
            act.len(),
            exp.len(),
            "assert_rel_l2: slice lengths differ: {}",
            format_args!($($arg)+)
        );
        let diff = $crate::tolerance::rel_l2(act, exp);
        assert!(
            diff.is_finite() && diff <= $tol,
            "assert_rel_l2 failed: rel_l2 is {diff:.6e} > {}: {}",
            $tol,
            format_args!($($arg)+)
        );
    };
}

/// Macro assertion for maximum absolute difference check.
#[macro_export]
macro_rules! assert_max_abs {
    ($actual:expr, $expected:expr, $tol:expr $(,)?) => {
        $crate::tolerance::assert_max_abs($actual, $expected, $tol);
    };
    ($actual:expr, $expected:expr, $tol:expr, $($arg:tt)+) => {
        let act: &[_] = $actual;
        let exp: &[_] = $expected;
        assert_eq!(
            act.len(),
            exp.len(),
            "assert_max_abs: slice lengths differ: {}",
            format_args!($($arg)+)
        );
        let diff = $crate::tolerance::max_abs_diff(act, exp);
        assert!(
            diff.is_finite() && diff <= $tol,
            "assert_max_abs failed: max_abs is {diff:.6e} > {}: {}",
            $tol,
            format_args!($($arg)+)
        );
    };
}

/// Compute set agreement (Jaccard index) between two slices of expert indices: `|a ∩ b| / |a ∪ b|`.
#[must_use]
pub fn set_agreement(a: &[usize], b: &[usize]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.iter().filter(|x| b.contains(x)).count();
    let union_count = a.len() + b.iter().filter(|y| !a.contains(y)).count();
    if union_count == 0 {
        return 1.0;
    }
    let i_f = u32::try_from(intersection).map_or_else(|_err| f64::from(u32::MAX), f64::from);
    let u_f = u32::try_from(union_count).map_or_else(|_err| f64::from(u32::MAX), f64::from);
    i_f / u_f
}

/// Assert that the set agreement between predicted and reference indices meets or exceeds tolerance.
///
/// # Panics
/// Panics if `set_agreement(actual, reference) < min_ratio`.
#[track_caller]
pub fn assert_set_agreement(actual: &[usize], reference: &[usize], min_ratio: f64) {
    let ratio = set_agreement(actual, reference);
    assert!(
        ratio.is_finite() && ratio >= min_ratio,
        "assert_set_agreement failed: agreement ratio {ratio:.4} < required minimum {min_ratio:.4}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_abs_diff_propagates_nan_and_non_finite_values() {
        assert!(max_abs_diff(&[1.0, f32::NAN, 3.0], &[1.0, 2.0, 3.0]).is_nan());
        assert!(max_abs_diff(&[1.0, 2.0, 3.0], &[1.0, 2.0, f32::NAN]).is_nan());
        assert!(max_abs_diff(&[f32::INFINITY, 2.0], &[1.0, 2.0]).is_nan());
        assert!(max_abs_diff(&[1.0, 2.0], &[1.0, f32::NEG_INFINITY]).is_nan());
        let finite = max_abs_diff(&[1.0, 2.5, -3.0], &[1.0, 2.0, -3.25]);
        assert!((finite - 0.5).abs() < 1e-6);
    }

    #[test]
    fn is_within_tolerance_rejects_nan() {
        assert!(!is_within_tolerance(&[1.0, f32::NAN], &[1.0, 1.0], 1.0));
        assert!(!is_within_tolerance(&[1.0, 1.0], &[1.0, f32::NAN], 1.0));
        assert!(is_within_tolerance(&[1.0, 2.0], &[1.0, 2.0], 1e-6));
    }

    #[test]
    #[should_panic(expected = "assert_max_abs failed")]
    fn assert_max_abs_panics_on_nan() {
        assert_max_abs(&[0.0, f32::NAN], &[0.0, 0.0], 1.0);
    }
}
