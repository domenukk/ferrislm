// verification-level: V5
//! Integration tests for tolerance assertion utilities and metrics.
#![cfg(test)]

use flm_testkit::{
    assert_max_abs, assert_rel_l2,
    tolerance::{
        TOL_COPROCESSOR_HIT_RATE_BASELINE_RATIO_MIN, TOL_COPROCESSOR_TOP8_AGREEMENT_MIN,
        TOL_CPU_GPU_F32, assert_max_abs as fn_assert_max_abs, assert_rel_l2 as fn_assert_rel_l2,
        assert_set_agreement, is_within_tolerance, max_abs_diff, rel_l2, set_agreement,
    },
};

#[test]
fn identical_vectors_yield_zero_rel_l2() {
    let a = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(rel_l2(&a, &a), 0.0);
    assert_eq!(max_abs_diff(&a, &a), 0.0);
    assert!(is_within_tolerance(&a, &a, 1e-12));
    fn_assert_rel_l2(&a, &a, 0.0);
    fn_assert_max_abs(&a, &a, 0.0);
    assert_rel_l2!(&a, &a, 0.0);
    assert_max_abs!(&a, &a, 0.0);
}

#[test]
fn small_perturbation_within_tolerance() {
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [1.000_001, 2.000_002, 3.000_003, 4.000_004];
    assert!(rel_l2(&a, &b) < TOL_CPU_GPU_F32);
    fn_assert_rel_l2(&a, &b, TOL_CPU_GPU_F32);
    fn_assert_max_abs(&a, &b, 1e-5);
    assert_rel_l2!(
        &a,
        &b,
        TOL_CPU_GPU_F32,
        "Perturbed vectors must be within GPU tolerance"
    );
    assert_max_abs!(
        &a,
        &b,
        1e-5,
        "Perturbed vectors must be within max abs tolerance"
    );
}

#[test]
#[should_panic(expected = "assert_rel_l2 failed")]
fn assert_rel_l2_panics_on_large_diff() {
    let a = [1.0, 2.0];
    let b = [2.0, 4.0];
    fn_assert_rel_l2(&a, &b, 1e-5);
}

#[test]
#[should_panic(expected = "assert_max_abs failed")]
fn assert_max_abs_panics_on_large_diff() {
    let a = [1.0, 2.0];
    let b = [1.5, 2.0];
    fn_assert_max_abs(&a, &b, 0.1);
}

#[test]
#[should_panic(expected = "assert_rel_l2: slice lengths differ")]
fn assert_rel_l2_panics_on_length_mismatch() {
    let a = [1.0, 2.0];
    let b = [1.0, 2.0, 3.0];
    fn_assert_rel_l2(&a, &b, 1.0);
}

#[test]
fn test_coprocessor_set_agreement_and_tolerances() {
    const {
        assert!(TOL_COPROCESSOR_TOP8_AGREEMENT_MIN >= 0.95);
        assert!(TOL_COPROCESSOR_HIT_RATE_BASELINE_RATIO_MIN >= 1.0);
    }

    let empty: [usize; 0] = [];
    assert!((set_agreement(&empty, &empty) - 1.0).abs() < f64::EPSILON);

    let a = [1, 2, 3, 4, 5, 6, 7, 8];
    let b = [1, 2, 3, 4, 5, 6, 7, 8];
    assert!((set_agreement(&a, &b) - 1.0).abs() < f64::EPSILON);
    assert_set_agreement(&a, &b, TOL_COPROCESSOR_TOP8_AGREEMENT_MIN);

    let partial_b = [1, 2, 3, 4, 5, 6, 7, 9];
    let ratio = set_agreement(&a, &partial_b);
    assert!((ratio - (7.0 / 9.0)).abs() < 1e-6);
}
