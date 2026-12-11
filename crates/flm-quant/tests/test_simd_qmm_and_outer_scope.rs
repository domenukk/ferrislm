// verification-level: V5
//! `L85.A.2` verification: `flm_simd::group_dot_u4` bit-exact parity inside `compute_full_group_dot`
//! and `enter_outer_parallel_scope` suppression of nested `16 x 16` worker forks in `qmm`.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{
    format::NIBBLES_PER_U32,
    matmul::{
        QuantizedMatrix, QuantizedShape, active_parallel_scopes, compute_full_group_dot,
        dot_product_nibbles_chunk, enter_outer_parallel_scope, peak_matmul_workers, qmm,
        reset_peak_matmul_workers, try_enter_parallel_matmul_scope,
    },
};

fn scalar_reference_group_dot(x_group: &[f32], w_group: &[u32]) -> f32 {
    let (x_chunks, _) = x_group.as_chunks::<8>();
    let (w_chunks, w_rem) = w_group.as_chunks::<4>();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut x_iter = x_chunks.iter();
    for &[w0, w1, w2, w3] in w_chunks {
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) =
            (x_iter.next(), x_iter.next(), x_iter.next(), x_iter.next())
        {
            s0 += dot_product_nibbles_chunk(x0, w0);
            s1 += dot_product_nibbles_chunk(x1, w1);
            s2 += dot_product_nibbles_chunk(x2, w2);
            s3 += dot_product_nibbles_chunk(x3, w3);
        }
    }
    for (&w, x_c) in w_rem.iter().zip(x_iter) {
        s0 += dot_product_nibbles_chunk(x_c, w);
    }
    (s0 + s1) + (s2 + s3)
}

#[test]
fn test_simd_group_dot_u4_parity_with_compute_full_group_dot() {
    let mut rng = RomuDuoJrRand::with_seed(0x85A2_0001_CAFE_F00D);
    for &group_size in &[64usize, 128, 256] {
        let words_per_group = group_size.div_euclid(NIBBLES_PER_U32);
        for _trial in 0..32 {
            let x: Vec<f32> = (0..group_size)
                .map(|_unused| {
                    let raw_u16 = u16::try_from(rng.next() & 0xFFFF).unwrap_or(1);
                    (f32::from(raw_u16) / f32::from(u16::MAX)) * 2.0 - 1.0
                })
                .collect();
            let w: Vec<u32> = (0..words_per_group)
                .map(|_unused| u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1))
                .collect();

            let simd_direct = flm_simd::group_dot_u4(&x, &w);
            let full_group = compute_full_group_dot(&x, &w);
            let scalar_ref = scalar_reference_group_dot(&x, &w);

            assert_eq!(
                full_group.to_bits(),
                simd_direct.to_bits(),
                "compute_full_group_dot must delegate bit-identically to flm_simd::group_dot_u4"
            );
            assert!(
                (full_group - scalar_ref).abs() <= 1e-4,
                "SIMD vs scalar nibble dot mismatch: full_group={full_group}, scalar_ref={scalar_ref}"
            );
        }
    }
}

#[test]
fn test_enter_outer_parallel_scope_suppresses_nested_qmm_threads() {
    let out_features = 512usize;
    let in_features = 1024usize;
    let group_size = 64usize;
    let batch_m = 8usize;

    let shape = QuantizedShape::new(out_features, in_features, group_size);
    let w_q = vec![0x7531_ECA8u32; shape.total_words()];
    let scales = vec![0.05f32; shape.total_groups()];
    let biases = vec![-0.1f32; shape.total_groups()];
    let mat = QuantizedMatrix::new(&w_q, &scales, &biases, shape);

    let x = vec![0.25f32; batch_m * in_features];
    let mut y_scoped = vec![0.0f32; batch_m * out_features];
    let mut y_unscoped = vec![0.0f32; batch_m * out_features];

    {
        let _outer_guard = enter_outer_parallel_scope();
        assert!(
            active_parallel_scopes() >= 1,
            "active_parallel_scopes must be >= 1 while outer guard is held"
        );
        assert!(
            try_enter_parallel_matmul_scope().is_none(),
            "try_enter_parallel_matmul_scope must return None when outer parallel scope is active"
        );

        reset_peak_matmul_workers();
        qmm(&x, &mat, batch_m, &mut y_scoped).expect("qmm inside outer scope must succeed");
        assert_eq!(
            peak_matmul_workers(),
            0,
            "qmm inside enter_outer_parallel_scope() must not spawn inner matmul worker threads"
        );
    }

    assert_eq!(
        active_parallel_scopes(),
        0,
        "active_parallel_scopes must return to 0 after dropping guard"
    );
    qmm(&x, &mat, batch_m, &mut y_unscoped).expect("qmm outside outer scope must succeed");
    assert_eq!(
        y_scoped, y_unscoped,
        "qmm output under outer parallel scope must match unscoped qmm bit-identically"
    );
}
