// verification-level: V5
//! GGUF `Q4_0` → [`Q4_0x8Matrix`] repacking must be lossless and its GEMV/GEMM correct:
//! every dequantized weight is bit-identical to the GGUF reference dequantizer, GEMV tracks the
//! GGUF `Q4_0` reference dot product, and GEMM over any token count equals per-token GEMV.
#![forbid(unsafe_code)]
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{BLOCK_Q4_0_BYTES, GgufTensorType, Q4_0x8Matrix, dequant_gguf_tensor};
use half::f16;

const Q4_0_BLOCK_ELEMS: usize = 32;
const SEED: u64 = 0x5134_0000_0000_0001;
/// Odd row count exercises the zero-padded final 8-row tile.
const OUT_FEATURES: usize = 13;
const IN_FEATURES: usize = 256;
/// Large enough (> 128 KiB of weights) to take the thread-pool path, with a partial last tile.
const LARGE_OUT_FEATURES: usize = 1_036;
const LARGE_IN_FEATURES: usize = 512;
/// Scales covering normal, negative, subnormal, zero, and large magnitudes.
const EDGE_SCALES: [f32; 6] = [0.012_5, -0.031_25, 1.0e-7, 0.0, 8_192.0, 3.0e-3];
/// `Q8_1` activation quantization bounds GEMV error relative to the output magnitude.
const QMV_RELATIVE_TOLERANCE: f32 = 2.0e-2;
/// Token counts covering every micro-kernel group size (1..=4) and mixed remainders.
const TOKEN_COUNTS: [usize; 6] = [1, 2, 3, 4, 7, 9];
/// Prefill-sized batches whose narrow matrices are split by token as well as by output column.
const SPLIT_TOKEN_COUNTS: [usize; 3] = [33, 70, 128];
/// Pool size of the token-split test (enough threads that `LARGE_*` has too few column blocks).
const SPLIT_POOL_THREADS: usize = 8;

fn random_q4_0_tensor(rng: &mut RomuDuoJrRand, out_features: usize, in_features: usize) -> Vec<u8> {
    let num_blocks = out_features * in_features.div_euclid(Q4_0_BLOCK_ELEMS);
    let mut raw = Vec::with_capacity(num_blocks * BLOCK_Q4_0_BYTES);
    for block_idx in 0..num_blocks {
        let scale: f32 = EDGE_SCALES[block_idx.rem_euclid(EDGE_SCALES.len())];
        raw.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        for _ in 0..BLOCK_Q4_0_BYTES - 2 {
            raw.push(rng.next().to_le_bytes()[0]);
        }
    }
    raw
}

fn random_activations(rng: &mut RomuDuoJrRand, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let [lo, hi, ..] = rng.next().to_le_bytes();
            let unit = f32::from(u16::from_le_bytes([lo, hi])) / f32::from(u16::MAX);
            unit.mul_add(2.0, -1.0)
        })
        .collect()
}

#[test]
fn q4_0x8_dequantizes_bit_identically_to_gguf_reference() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    let raw = random_q4_0_tensor(&mut rng, OUT_FEATURES, IN_FEATURES);
    let mut reference = vec![0.0f32; OUT_FEATURES * IN_FEATURES];
    dequant_gguf_tensor(GgufTensorType::Q4_0, &raw, &mut reference).expect("reference dequant");

    let matrix = Q4_0x8Matrix::from_gguf_bytes(&raw, OUT_FEATURES, IN_FEATURES).expect("repack");
    assert_eq!(matrix.resident_weight_bytes(), raw.len());
    let mut row_out = vec![0.0f32; IN_FEATURES];
    for (row, expected) in reference.as_chunks::<IN_FEATURES>().0.iter().enumerate() {
        matrix.dequant_row(row, &mut row_out).expect("row dequant");
        for (col, (got, want)) in row_out.iter().zip(expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "row {row} col {col}: tile {got} != GGUF reference {want}"
            );
        }
    }
    assert!(matrix.dequant_row(OUT_FEATURES, &mut row_out).is_err());
}

#[test]
fn q4_0x8_gemv_tracks_gguf_reference_dot() {
    let mut rng = RomuDuoJrRand::with_seed(SEED ^ 0xA5A5);
    let raw = random_q4_0_tensor(&mut rng, OUT_FEATURES, IN_FEATURES);
    let x = random_activations(&mut rng, IN_FEATURES);
    let mut deq = vec![0.0f32; OUT_FEATURES * IN_FEATURES];
    dequant_gguf_tensor(GgufTensorType::Q4_0, &raw, &mut deq).expect("reference dequant");
    let reference: Vec<f32> = deq
        .as_chunks::<IN_FEATURES>()
        .0
        .iter()
        .map(|row| row.iter().zip(&x).map(|(&w, &xi)| w * xi).sum())
        .collect();

    let matrix = Q4_0x8Matrix::from_gguf_bytes(&raw, OUT_FEATURES, IN_FEATURES).expect("repack");
    let mut got = vec![0.0f32; OUT_FEATURES];
    matrix.qmv(&x, &mut got).expect("tile qmv");

    let scale = reference.iter().fold(1.0f32, |acc, v| acc.max(v.abs()));
    for (row, (g, r)) in got.iter().zip(&reference).enumerate() {
        assert!(
            (g - r).abs() <= QMV_RELATIVE_TOLERANCE * scale,
            "row {row}: tile qmv {g} vs GGUF reference {r} (output scale {scale})"
        );
    }
}

fn assert_gemm_equals_per_token_gemv(
    out_features: usize,
    in_features: usize,
    seed: u64,
    token_counts: &[usize],
) {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let raw = random_q4_0_tensor(&mut rng, out_features, in_features);
    let matrix = Q4_0x8Matrix::from_gguf_bytes(&raw, out_features, in_features).expect("repack");
    for &tokens in token_counts {
        let x = random_activations(&mut rng, tokens * in_features);
        let mut batched = vec![0.0f32; tokens * out_features];
        matrix.qmm(&x, tokens, &mut batched).expect("qmm");
        let mut single = vec![0.0f32; out_features];
        for (t, (x_tok, y_tok)) in x
            .chunks_exact(in_features)
            .zip(batched.chunks_exact(out_features))
            .enumerate()
        {
            matrix.qmv(x_tok, &mut single).expect("qmv");
            for (row, (b, s)) in y_tok.iter().zip(&single).enumerate() {
                assert_eq!(
                    b.to_bits(),
                    s.to_bits(),
                    "{tokens} tokens: token {t} row {row}: {b} vs {s}"
                );
            }
        }
    }
}

#[test]
fn q4_0x8_gemm_equals_per_token_gemv() {
    assert_gemm_equals_per_token_gemv(OUT_FEATURES, IN_FEATURES, SEED ^ 0x5A5A, &TOKEN_COUNTS);
}

#[test]
fn q4_0x8_parallel_gemm_equals_per_token_gemv() {
    assert_gemm_equals_per_token_gemv(
        LARGE_OUT_FEATURES,
        LARGE_IN_FEATURES,
        SEED ^ 0x3C3C,
        &TOKEN_COUNTS,
    );
}

/// Work items that split a narrow matrix by token (each covering a token range of a column block)
/// must still produce every token's row bit-identically to a single-token product.
#[test]
fn q4_0x8_token_split_gemm_equals_per_token_gemv() {
    let pool = flm_common::parallelism::reconfigure_global_cpu_thread_pool(SPLIT_POOL_THREADS);
    assert_eq!(pool.num_threads(), SPLIT_POOL_THREADS, "pool size");
    assert_gemm_equals_per_token_gemv(
        LARGE_OUT_FEATURES,
        LARGE_IN_FEATURES,
        SEED ^ 0x7E7E,
        &SPLIT_TOKEN_COUNTS,
    );
}

#[test]
fn q4_0x8_rejects_bad_shapes() {
    let raw = vec![0u8; BLOCK_Q4_0_BYTES * 3];
    assert!(Q4_0x8Matrix::from_gguf_bytes(&raw, 2, Q4_0_BLOCK_ELEMS).is_err());
    assert!(Q4_0x8Matrix::from_gguf_bytes(&raw, 3, Q4_0_BLOCK_ELEMS + 1).is_err());
    assert!(Q4_0x8Matrix::from_gguf_bytes(&[], 0, 0).is_err());
    let matrix = Q4_0x8Matrix::from_gguf_bytes(&raw, 3, Q4_0_BLOCK_ELEMS).expect("3 rows");
    let mut y = vec![0.0f32; 2];
    assert!(
        matrix.qmv(&[0.0; Q4_0_BLOCK_ELEMS], &mut y).is_err(),
        "short output must fail"
    );
}

/// `SwiGLU` reference applied elementwise (`silu(gate) * up`).
fn swiglu_reference(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
}

/// `qmm_group` (one quantization, one dispatch) and `qmm_glu` (fused gate/up/activation) must be
/// bit-identical to separate `qmm` calls, for small (single block) and pool-split matrices.
#[test]
fn q4_0x8_grouped_and_glu_products_equal_separate_qmm() {
    let mut rng = RomuDuoJrRand::with_seed(SEED ^ 0x6A6A);
    for (out_features, in_features) in [
        (OUT_FEATURES, IN_FEATURES),
        (LARGE_OUT_FEATURES, LARGE_IN_FEATURES),
    ] {
        let narrow_out = out_features.div_ceil(3);
        let mats = [out_features, narrow_out, out_features].map(|rows| {
            Q4_0x8Matrix::from_gguf_bytes(
                &random_q4_0_tensor(&mut rng, rows, in_features),
                rows,
                in_features,
            )
            .expect("repack")
        });
        for &tokens in &TOKEN_COUNTS {
            let x = random_activations(&mut rng, tokens * in_features);
            let separate = mats.each_ref().map(|m| {
                let mut y = vec![0.0f32; tokens * m.out_features()];
                m.qmm(&x, tokens, &mut y).expect("qmm");
                y
            });
            let mut grouped = mats
                .each_ref()
                .map(|m| vec![0.0f32; tokens * m.out_features()]);
            let [g0, g1, g2] = &mut grouped;
            Q4_0x8Matrix::qmm_group(mats.each_ref(), &x, tokens, [g0.as_mut_slice(), g1, g2])
                .expect("qmm_group");
            for (idx, (g, s)) in grouped.iter().zip(&separate).enumerate() {
                let same = g.iter().zip(s).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{tokens} tokens: grouped output {idx} differs from qmm"
                );
            }

            let [gate, _, up] = &mats;
            let mut fused = vec![0.0f32; tokens * out_features];
            Q4_0x8Matrix::qmm_glu(gate, up, &x, tokens, &swiglu_reference, &mut fused)
                .expect("qmm_glu");
            let [gate_y, _, up_y] = &separate;
            let mut expected = gate_y.clone();
            swiglu_reference(&mut expected, up_y);
            let same = fused
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(
                same,
                "{tokens} tokens: fused GLU differs from swiglu(qmm, qmm)"
            );
        }
    }
}

#[test]
fn q4_0x8_grouped_products_reject_mismatched_shapes() {
    let raw = vec![0u8; BLOCK_Q4_0_BYTES * 8];
    let wide = Q4_0x8Matrix::from_gguf_bytes(&raw, 2, 4 * Q4_0_BLOCK_ELEMS).expect("wide");
    let narrow = Q4_0x8Matrix::from_gguf_bytes(&raw, 4, 2 * Q4_0_BLOCK_ELEMS).expect("narrow");
    let x = vec![0.0f32; 4 * Q4_0_BLOCK_ELEMS];
    let (mut a, mut b) = (vec![0.0f32; 2], vec![0.0f32; 4]);
    assert!(
        Q4_0x8Matrix::qmm_group([&wide, &narrow], &x, 1, [&mut a, &mut b]).is_err(),
        "different in_features must fail"
    );
    assert!(
        Q4_0x8Matrix::qmm_glu(&wide, &narrow, &x, 1, &swiglu_reference, &mut a).is_err(),
        "gate/up shape mismatch must fail"
    );
    let mut short = vec![0.0f32; 1];
    assert!(
        Q4_0x8Matrix::qmm_glu(&wide, &wide, &x, 1, &swiglu_reference, &mut short).is_err(),
        "short GLU output must fail"
    );
}
