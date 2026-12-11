// verification-level: V5
//! Verification test for L85.A.2:
//! - `flm_simd::group_dot_u4` wired into `flm_quant::matmul::compute_full_group_dot`
//! - `flm_quant::matmul::enter_outer_parallel_scope` suppresses nested thread pools
#![cfg(test)]

use flm_quant::matmul::{
    active_parallel_scopes, compute_full_group_dot, dot_product_nibbles_chunk,
    enter_outer_parallel_scope,
};

#[test]
fn test_simd_group_dot_u4_and_outer_parallel_scope_guard() {
    let mut x_group = [0.0f32; 32];
    for (idx, val) in x_group.iter_mut().enumerate() {
        let idx_f32 = f32::from(u8::try_from(idx).expect("idx < 32"));
        *val = (idx_f32 * 0.25) - 1.5;
    }
    let w_group: [u32; 4] = [0x1234_5678, 0x9ABC_DEF0, 0x0F1E_2D3C, 0x4B5A_6978];

    let simd_dot = compute_full_group_dot(&x_group, &w_group);
    let expected_dot = dot_product_nibbles_chunk(&x_group[0..8].try_into().unwrap(), w_group[0])
        + dot_product_nibbles_chunk(&x_group[8..16].try_into().unwrap(), w_group[1])
        + dot_product_nibbles_chunk(&x_group[16..24].try_into().unwrap(), w_group[2])
        + dot_product_nibbles_chunk(&x_group[24..32].try_into().unwrap(), w_group[3]);

    assert!(
        (simd_dot - expected_dot).abs() <= 1e-5,
        "compute_full_group_dot ({simd_dot}) diverged from nibble chunk sum ({expected_dot})"
    );

    assert_eq!(active_parallel_scopes(), 0);
    {
        let _guard = enter_outer_parallel_scope();
        assert_eq!(active_parallel_scopes(), 1);
    }
    assert_eq!(active_parallel_scopes(), 0);
}
