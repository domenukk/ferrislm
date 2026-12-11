// verification-level: V5
#![forbid(unsafe_code)]
//! Verification suite for `L137.B.2` (`docs/design/llama_cpp_parity.md` §3.3–§3.5, §3.7, §6.4, §8.4):
//! 1. Complete K-quant / I-quant / ternary family (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`).
//! 2. Importance-matrix (`imatrix`) calibration (`TapKind::ImatrixSecondMoment`, `.imatrix.gguf` roundtrip, and `test_imatrix_weighted_error_monotone`).
//! 3. Split-GGUF shard set discovery (`model-00001-of-0000N.gguf`) and multi-shard tensor routing in `GgufMappedStore`.
//! 4. Closed-form pre-load `FitPlan::solve` (`Fits | FitsReduced | DoesNotFit` with `ExtraModel` draft support and `test_fit_plan_never_overcommits`).
#![cfg(test)]

use std::mem::size_of;

use flm_common::{
    memory_budget::{ExtraModel, FitPlan, FitStatus, FitTarget},
    plan::{AttentionKind, LayerPlan, MlpKind},
    policy::{DeviceProfile, KvPrecision, MemoryArchitecture, MemoryPressure, MemoryProfile},
    spec::{
        ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, ExpertLayout,
        GqaSpec, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
        RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SoftmaxTopKSpec, StreamOptions,
    },
    types::{ExpertCount, HeadCount, LayerIdx},
};
use flm_quant::{
    BlockIQ4_NL, BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_1,
    BlockQ8_K, BlockTQ1_0, BlockTQ2_0, CalibrationTapTable, ImportanceMatrix, ImportanceRow, QK_K,
    TapKind, TapPoint, TinyCheckpointModel, collect_imatrix_from_tiny_checkpoint,
    dequantize_row_iq4_nl, dequantize_row_iq4_xs, dequantize_row_q2_k, dequantize_row_q3_k,
    dequantize_row_q4_k, dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_tq1_0,
    dequantize_row_tq2_0, evaluate_kquant_and_iquant_imatrix_suite, group_dot_iq4_nl_q8_1,
    group_dot_iq4_xs_q8_k, group_dot_q2_k_q8_k, group_dot_q3_k_q8_k, group_dot_q4_k_q8_k,
    group_dot_q5_k_q8_k, group_dot_q6_k_q8_k, group_dot_tq1_0_q8_k, group_dot_tq2_0_q8_k,
    qmv_iq4_nl, qmv_iq4_xs, qmv_q2_k, qmv_q3_k, qmv_q4_k, qmv_q5_k, qmv_q6_k, qmv_tq1_0, qmv_tq2_0,
    quantize_row_iq4_nl_with_imatrix, quantize_row_iq4_xs_with_imatrix,
    quantize_row_q2_k_with_imatrix, quantize_row_q3_k_with_imatrix, quantize_row_q4_k_with_imatrix,
    quantize_row_q5_k_with_imatrix, quantize_row_q6_k_with_imatrix, quantize_row_q8_1,
    quantize_row_q8_k, quantize_row_tq1_0_with_imatrix, quantize_row_tq2_0_with_imatrix,
    quantize_tiny_checkpoint_with_imatrix, weighted_reconstruction_sq_err,
};
use flm_safetensors::gguf::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufTensorType,
    discover_split_gguf_shards,
};

fn usize_to_f32(v: usize) -> f32 {
    f32::from(match u16::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn reference_matvec(weights: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows);
    for row in weights.chunks_exact(cols).take(rows) {
        let mut sum = 0.0_f32;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            sum = w.mul_add(xv, sum);
        }
        out.push(sum);
    }
    out
}

fn assert_kquant_block_sizes_and_gguf_types() {
    assert_eq!(size_of::<BlockQ2_K>(), 84);
    assert_eq!(size_of::<BlockQ3_K>(), 110);
    assert_eq!(size_of::<BlockQ4_K>(), 144);
    assert_eq!(size_of::<BlockQ5_K>(), 176);
    assert_eq!(size_of::<BlockQ6_K>(), 210);
    assert_eq!(size_of::<BlockIQ4_NL>(), 18);
    assert_eq!(size_of::<BlockIQ4_XS>(), 136);
    assert_eq!(size_of::<BlockTQ1_0>(), 54);
    assert_eq!(size_of::<BlockTQ2_0>(), 66);

    assert_eq!(
        GgufTensorType::from_u32(10).expect("Q2_K"),
        GgufTensorType::Q2K
    );
    assert_eq!(
        GgufTensorType::from_u32(11).expect("Q3_K"),
        GgufTensorType::Q3K
    );
    assert_eq!(
        GgufTensorType::from_u32(12).expect("Q4_K"),
        GgufTensorType::Q4K
    );
    assert_eq!(
        GgufTensorType::from_u32(13).expect("Q5_K"),
        GgufTensorType::Q5K
    );
    assert_eq!(
        GgufTensorType::from_u32(14).expect("Q6_K"),
        GgufTensorType::Q6K
    );
    assert_eq!(
        GgufTensorType::from_u32(20).expect("IQ4_NL"),
        GgufTensorType::Iq4Nl
    );
    assert_eq!(
        GgufTensorType::from_u32(23).expect("IQ4_XS"),
        GgufTensorType::Iq4Xs
    );
    assert_eq!(
        GgufTensorType::from_u32(34).expect("TQ1_0"),
        GgufTensorType::Tq1_0
    );
    assert_eq!(
        GgufTensorType::from_u32(35).expect("TQ2_0"),
        GgufTensorType::Tq2_0
    );

    assert_eq!(
        GgufTensorType::Q2K
            .byte_len_for_numel(512)
            .expect("Q2K len"),
        2 * 84
    );
    assert_eq!(
        GgufTensorType::Q3K
            .byte_len_for_numel(512)
            .expect("Q3K len"),
        2 * 110
    );
    assert_eq!(
        GgufTensorType::Q5K
            .byte_len_for_numel(512)
            .expect("Q5K len"),
        2 * 176
    );
    assert_eq!(
        GgufTensorType::Q6K
            .byte_len_for_numel(512)
            .expect("Q6K len"),
        2 * 210
    );
    assert_eq!(
        GgufTensorType::Iq4Xs
            .byte_len_for_numel(512)
            .expect("IQ4XS len"),
        2 * 136
    );
    assert_eq!(
        GgufTensorType::Tq1_0
            .byte_len_for_numel(512)
            .expect("TQ1_0 len"),
        2 * 54
    );
    assert_eq!(
        GgufTensorType::Tq2_0
            .byte_len_for_numel(512)
            .expect("TQ2_0 len"),
        2 * 66
    );
}

#[test]
fn test_kquants_iquants_and_ternary_roundtrip_and_qmv_parity() {
    assert_kquant_block_sizes_and_gguf_types();

    let rows = 4_usize;
    let cols = 512_usize;
    let total = rows * cols;
    let total_sb = total.div_euclid(QK_K);
    let total_b32 = total.div_euclid(32);
    let mut weights = Vec::with_capacity(total);
    for idx in 0..total {
        let t = usize_to_f32(idx);
        weights.push((t * 0.071).sin() * 1.25 - (t * 0.037).cos() * 0.65);
    }
    let mut x = Vec::with_capacity(cols);
    for idx in 0..cols {
        let t = usize_to_f32(idx);
        x.push((t * 0.053).cos() * 0.8 + (t * 0.019).sin() * 0.3);
    }
    let y_ref = reference_matvec(&weights, &x, rows, cols);
    let uniform_w = vec![1.0_f32; total];

    let mut x_q8k = vec![BlockQ8_K::default(); cols.div_euclid(QK_K)];
    quantize_row_q8_k(&x, &mut x_q8k);
    let mut x_q8_1 = vec![BlockQ8_1::default(); cols.div_euclid(32)];
    quantize_row_q8_1(&x, &mut x_q8_1);

    let mut b_q2 = vec![BlockQ2_K::zeroed(); total_sb];
    let mut b_q3 = vec![BlockQ3_K::zeroed(); total_sb];
    let mut b_q4 = vec![BlockQ4_K::zeroed(); total_sb];
    let mut b_q5 = vec![BlockQ5_K::zeroed(); total_sb];
    let mut b_q6 = vec![BlockQ6_K::zeroed(); total_sb];
    let mut b_iq4nl = vec![BlockIQ4_NL::zeroed(); total_b32];
    let mut b_iq4xs = vec![BlockIQ4_XS::zeroed(); total_sb];

    quantize_row_q2_k_with_imatrix(&weights, None, &mut b_q2);
    quantize_row_q3_k_with_imatrix(&weights, None, &mut b_q3);
    quantize_row_q4_k_with_imatrix(&weights, None, &mut b_q4);
    quantize_row_q5_k_with_imatrix(&weights, None, &mut b_q5);
    quantize_row_q6_k_with_imatrix(&weights, None, &mut b_q6);
    quantize_row_iq4_nl_with_imatrix(&weights, None, &mut b_iq4nl);
    quantize_row_iq4_xs_with_imatrix(&weights, None, &mut b_iq4xs);

    let mut deq_q2 = vec![0.0_f32; total];
    let mut deq_q3 = vec![0.0_f32; total];
    let mut deq_q4 = vec![0.0_f32; total];
    let mut deq_q5 = vec![0.0_f32; total];
    let mut deq_q6 = vec![0.0_f32; total];
    let mut deq_iq4nl = vec![0.0_f32; total];
    let mut deq_iq4xs = vec![0.0_f32; total];

    dequantize_row_q2_k(&b_q2, &mut deq_q2);
    dequantize_row_q3_k(&b_q3, &mut deq_q3);
    dequantize_row_q4_k(&b_q4, &mut deq_q4);
    dequantize_row_q5_k(&b_q5, &mut deq_q5);
    dequantize_row_q6_k(&b_q6, &mut deq_q6);
    dequantize_row_iq4_nl(&b_iq4nl, &mut deq_iq4nl);
    dequantize_row_iq4_xs(&b_iq4xs, &mut deq_iq4xs);

    let err_q2 = weighted_reconstruction_sq_err(&weights, &deq_q2, &uniform_w);
    let err_q3 = weighted_reconstruction_sq_err(&weights, &deq_q3, &uniform_w);
    let err_q4 = weighted_reconstruction_sq_err(&weights, &deq_q4, &uniform_w);
    let err_q5 = weighted_reconstruction_sq_err(&weights, &deq_q5, &uniform_w);
    let err_q6 = weighted_reconstruction_sq_err(&weights, &deq_q6, &uniform_w);
    let err_iq4xs = weighted_reconstruction_sq_err(&weights, &deq_iq4xs, &uniform_w);

    assert!(
        err_q6 < err_q5 && err_q5 < err_q4 && err_q4 < err_q3 && err_q3 < err_q2,
        "K-quant MSE must improve monotonically with bit-width: q6={err_q6}, q5={err_q5}, q4={err_q4}, q3={err_q3}, q2={err_q2}"
    );
    assert!(
        cosine_similarity(&weights, &deq_iq4xs) > 0.99,
        "IQ4_XS cosine similarity must exceed 0.99 (err={err_iq4xs})"
    );

    let mut y_q2 = vec![0.0_f32; rows];
    let mut y_q3 = vec![0.0_f32; rows];
    let mut y_q4 = vec![0.0_f32; rows];
    let mut y_q5 = vec![0.0_f32; rows];
    let mut y_q6 = vec![0.0_f32; rows];
    let mut y_iq4nl = vec![0.0_f32; rows];
    let mut y_iq4xs = vec![0.0_f32; rows];

    qmv_q2_k(&b_q2, rows, cols, &x, &mut y_q2).expect("qmv_q2_k");
    qmv_q3_k(&b_q3, rows, cols, &x, &mut y_q3).expect("qmv_q3_k");
    qmv_q4_k(&b_q4, rows, cols, &x, &mut y_q4).expect("qmv_q4_k");
    qmv_q5_k(&b_q5, rows, cols, &x, &mut y_q5).expect("qmv_q5_k");
    qmv_q6_k(&b_q6, rows, cols, &x, &mut y_q6).expect("qmv_q6_k");
    qmv_iq4_nl(&b_iq4nl, rows, cols, &x, &mut y_iq4nl).expect("qmv_iq4_nl");
    qmv_iq4_xs(&b_iq4xs, rows, cols, &x, &mut y_iq4xs).expect("qmv_iq4_xs");

    let sb_per_row = cols.div_euclid(QK_K);
    let b32_per_row = cols.div_euclid(32);
    let dot0_q2 = group_dot_q2_k_q8_k(b_q2.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_q3 = group_dot_q3_k_q8_k(b_q3.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_q4 = group_dot_q4_k_q8_k(b_q4.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_q5 = group_dot_q5_k_q8_k(b_q5.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_q6 = group_dot_q6_k_q8_k(b_q6.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_iq4nl = group_dot_iq4_nl_q8_1(b_iq4nl.get(..b32_per_row).expect("row0"), &x_q8_1);
    let dot0_iq4xs = group_dot_iq4_xs_q8_k(b_iq4xs.get(..sb_per_row).expect("row0"), &x_q8k);

    assert_eq!(
        y_q2.first().copied().map(f32::to_bits),
        Some(dot0_q2.to_bits())
    );
    assert_eq!(
        y_q3.first().copied().map(f32::to_bits),
        Some(dot0_q3.to_bits())
    );
    assert_eq!(
        y_q4.first().copied().map(f32::to_bits),
        Some(dot0_q4.to_bits())
    );
    assert_eq!(
        y_q5.first().copied().map(f32::to_bits),
        Some(dot0_q5.to_bits())
    );
    assert_eq!(
        y_q6.first().copied().map(f32::to_bits),
        Some(dot0_q6.to_bits())
    );
    assert_eq!(
        y_iq4nl.first().copied().map(f32::to_bits),
        Some(dot0_iq4nl.to_bits())
    );
    assert_eq!(
        y_iq4xs.first().copied().map(f32::to_bits),
        Some(dot0_iq4xs.to_bits())
    );

    assert!(cosine_similarity(&y_ref, &y_q6) > 0.999);
    assert!(cosine_similarity(&y_ref, &y_q5) > 0.998);
    assert!(cosine_similarity(&y_ref, &y_q4) > 0.995);
    assert!(cosine_similarity(&y_ref, &y_iq4xs) > 0.995);
    assert!(cosine_similarity(&y_ref, &y_q3) > 0.985);
    assert!(cosine_similarity(&y_ref, &y_q2) > 0.94);
}

#[test]
fn test_ternary_tq1_0_and_tq2_0_roundtrip_and_qmv_parity() {
    let rows = 4_usize;
    let cols = 512_usize;
    let total = rows * cols;
    let total_sb = total.div_euclid(QK_K);
    let sb_per_row = cols.div_euclid(QK_K);
    let mut weights = Vec::with_capacity(total);
    for idx in 0..total {
        let t = usize_to_f32(idx);
        weights.push((t * 0.071).sin() * 1.25 - (t * 0.037).cos() * 0.65);
    }
    let mut x = Vec::with_capacity(cols);
    for idx in 0..cols {
        let t = usize_to_f32(idx);
        x.push((t * 0.053).cos() * 0.8 + (t * 0.019).sin() * 0.3);
    }
    let mut x_q8k = vec![BlockQ8_K::default(); sb_per_row];
    quantize_row_q8_k(&x, &mut x_q8k);

    let ternary_scale = 0.5_f32;
    let mut ternary_weights = Vec::with_capacity(total);
    for &w in &weights {
        let trit = if w > 0.35 {
            ternary_scale
        } else if w < -0.35 {
            -ternary_scale
        } else {
            0.0
        };
        ternary_weights.push(trit);
    }
    let y_ternary_ref = reference_matvec(&ternary_weights, &x, rows, cols);
    let mut b_tq1 = vec![BlockTQ1_0::zeroed(); total_sb];
    let mut b_tq2 = vec![BlockTQ2_0::zeroed(); total_sb];
    quantize_row_tq1_0_with_imatrix(&ternary_weights, None, &mut b_tq1);
    quantize_row_tq2_0_with_imatrix(&ternary_weights, None, &mut b_tq2);
    let mut deq_tq1 = vec![0.0_f32; total];
    let mut deq_tq2 = vec![0.0_f32; total];
    dequantize_row_tq1_0(&b_tq1, &mut deq_tq1);
    dequantize_row_tq2_0(&b_tq2, &mut deq_tq2);
    for ((&orig, &d1), &d2) in ternary_weights.iter().zip(&deq_tq1).zip(&deq_tq2) {
        assert!(
            (orig - d1).abs() < 1e-3,
            "TQ1_0 mismatch: orig={orig}, deq={d1}"
        );
        assert!(
            (orig - d2).abs() < 1e-3,
            "TQ2_0 mismatch: orig={orig}, deq={d2}"
        );
    }
    let mut y_tq1 = vec![0.0_f32; rows];
    let mut y_tq2 = vec![0.0_f32; rows];
    qmv_tq1_0(&b_tq1, rows, cols, &x, &mut y_tq1).expect("qmv_tq1_0");
    qmv_tq2_0(&b_tq2, rows, cols, &x, &mut y_tq2).expect("qmv_tq2_0");
    let dot0_tq1 = group_dot_tq1_0_q8_k(b_tq1.get(..sb_per_row).expect("row0"), &x_q8k);
    let dot0_tq2 = group_dot_tq2_0_q8_k(b_tq2.get(..sb_per_row).expect("row0"), &x_q8k);
    assert_eq!(
        y_tq1.first().copied().map(f32::to_bits),
        Some(dot0_tq1.to_bits())
    );
    assert_eq!(
        y_tq2.first().copied().map(f32::to_bits),
        Some(dot0_tq2.to_bits())
    );
    assert!(cosine_similarity(&y_ternary_ref, &y_tq1) > 0.999);
    assert!(cosine_similarity(&y_ternary_ref, &y_tq2) > 0.999);
}

#[test]
fn test_imatrix_weighted_error_monotone() {
    let n = 512_usize;
    let n_sb = n.div_euclid(QK_K);
    let n_b32 = n.div_euclid(32);
    let mut row = Vec::with_capacity(n);
    let mut importance = Vec::with_capacity(n);
    for idx in 0..n {
        let t = usize_to_f32(idx);
        // Outlier channels every 16th index have distinct magnitudes and 250x activation second moment.
        if idx % 16 == 0 {
            row.push((t * 0.17).sin() * 2.4 - 0.85);
            importance.push(250.0_f32);
        } else {
            row.push((t * 0.31).cos() * 0.9 + 0.35);
            importance.push(1.0_f32);
        }
    }
    let imp_row = ImportanceRow::new(importance.clone(), 1).expect("ImportanceRow::new");

    let suite_unweighted =
        evaluate_kquant_and_iquant_imatrix_suite(&row, None).expect("unweighted suite");
    let suite_weighted =
        evaluate_kquant_and_iquant_imatrix_suite(&row, Some(&importance)).expect("weighted suite");

    let mut deq_u = vec![0.0_f32; n];
    let mut deq_w = vec![0.0_f32; n];

    let mut q2_u = vec![BlockQ2_K::zeroed(); n_sb];
    let mut q2_w = vec![BlockQ2_K::zeroed(); n_sb];
    quantize_row_q2_k_with_imatrix(&row, None, &mut q2_u);
    quantize_row_q2_k_with_imatrix(&row, Some(&imp_row), &mut q2_w);
    dequantize_row_q2_k(&q2_u, &mut deq_u);
    dequantize_row_q2_k(&q2_w, &mut deq_w);
    let err_q2_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_q2_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_q2_w <= err_q2_u,
        "Q2_K imatrix weighted error ({err_q2_w}) must be <= unweighted ({err_q2_u})"
    );

    let mut q3_u = vec![BlockQ3_K::zeroed(); n_sb];
    let mut q3_w = vec![BlockQ3_K::zeroed(); n_sb];
    quantize_row_q3_k_with_imatrix(&row, None, &mut q3_u);
    quantize_row_q3_k_with_imatrix(&row, Some(&imp_row), &mut q3_w);
    dequantize_row_q3_k(&q3_u, &mut deq_u);
    dequantize_row_q3_k(&q3_w, &mut deq_w);
    let err_q3_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_q3_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_q3_w <= err_q3_u,
        "Q3_K imatrix weighted error ({err_q3_w}) must be <= unweighted ({err_q3_u})"
    );

    let mut q4_u = vec![BlockQ4_K::zeroed(); n_sb];
    let mut q4_w = vec![BlockQ4_K::zeroed(); n_sb];
    quantize_row_q4_k_with_imatrix(&row, None, &mut q4_u);
    quantize_row_q4_k_with_imatrix(&row, Some(&imp_row), &mut q4_w);
    dequantize_row_q4_k(&q4_u, &mut deq_u);
    dequantize_row_q4_k(&q4_w, &mut deq_w);
    let err_q4_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_q4_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_q4_w < err_q4_u,
        "Q4_K imatrix weighted error ({err_q4_w}) must be strictly < unweighted ({err_q4_u})"
    );

    let mut q5_u = vec![BlockQ5_K::zeroed(); n_sb];
    let mut q5_w = vec![BlockQ5_K::zeroed(); n_sb];
    quantize_row_q5_k_with_imatrix(&row, None, &mut q5_u);
    quantize_row_q5_k_with_imatrix(&row, Some(&imp_row), &mut q5_w);
    dequantize_row_q5_k(&q5_u, &mut deq_u);
    dequantize_row_q5_k(&q5_w, &mut deq_w);
    let err_q5_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_q5_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_q5_w <= err_q5_u,
        "Q5_K imatrix weighted error ({err_q5_w}) must be <= unweighted ({err_q5_u})"
    );

    let mut q6_u = vec![BlockQ6_K::zeroed(); n_sb];
    let mut q6_w = vec![BlockQ6_K::zeroed(); n_sb];
    quantize_row_q6_k_with_imatrix(&row, None, &mut q6_u);
    quantize_row_q6_k_with_imatrix(&row, Some(&imp_row), &mut q6_w);
    dequantize_row_q6_k(&q6_u, &mut deq_u);
    dequantize_row_q6_k(&q6_w, &mut deq_w);
    let err_q6_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_q6_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_q6_w <= err_q6_u,
        "Q6_K imatrix weighted error ({err_q6_w}) must be <= unweighted ({err_q6_u})"
    );

    let mut iq4nl_u = vec![BlockIQ4_NL::zeroed(); n_b32];
    let mut iq4nl_w = vec![BlockIQ4_NL::zeroed(); n_b32];
    quantize_row_iq4_nl_with_imatrix(&row, None, &mut iq4nl_u);
    quantize_row_iq4_nl_with_imatrix(&row, Some(&imp_row), &mut iq4nl_w);
    dequantize_row_iq4_nl(&iq4nl_u, &mut deq_u);
    dequantize_row_iq4_nl(&iq4nl_w, &mut deq_w);
    let err_iq4nl_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_iq4nl_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_iq4nl_w <= err_iq4nl_u,
        "IQ4_NL imatrix weighted error ({err_iq4nl_w}) must be <= unweighted ({err_iq4nl_u})"
    );

    let mut iq4xs_u = vec![BlockIQ4_XS::zeroed(); n_sb];
    let mut iq4xs_w = vec![BlockIQ4_XS::zeroed(); n_sb];
    quantize_row_iq4_xs_with_imatrix(&row, None, &mut iq4xs_u);
    quantize_row_iq4_xs_with_imatrix(&row, Some(&imp_row), &mut iq4xs_w);
    dequantize_row_iq4_xs(&iq4xs_u, &mut deq_u);
    dequantize_row_iq4_xs(&iq4xs_w, &mut deq_w);
    let err_iq4xs_u = weighted_reconstruction_sq_err(&row, &deq_u, &importance);
    let err_iq4xs_w = weighted_reconstruction_sq_err(&row, &deq_w, &importance);
    assert!(
        err_iq4xs_w <= err_iq4xs_u,
        "IQ4_XS imatrix weighted error ({err_iq4xs_w}) must be <= unweighted ({err_iq4xs_u})"
    );

    assert_eq!(suite_unweighted.len(), 9);
    assert_eq!(suite_weighted.len(), 9);

    // End-to-end TinyCheckpointModel imatrix collection, .imatrix.gguf roundtrip, and calibrated quantization.
    let tmp = tempfile::tempdir().expect("tempdir");
    let src_path = tmp.path().join("tiny_bf16.safetensors");
    let imatrix_path = tmp.path().join("tiny.imatrix.gguf");
    let dst_path = tmp.path().join("tiny_imatrix_q4.safetensors");
    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 256, 512, 77)
        .expect("write_tiny_bf16_fixture");

    let corpus: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let collected =
        collect_imatrix_from_tiny_checkpoint(&src_path, &corpus).expect("collect_imatrix");
    assert_eq!(collected.chunk_size, 16);
    assert!(collected.chunk_count >= 1);
    assert_eq!(collected.entries.len(), 5);

    collected
        .write_imatrix_gguf(&imatrix_path)
        .expect("write_imatrix_gguf");
    let reloaded = ImportanceMatrix::load_imatrix_gguf(&imatrix_path).expect("load_imatrix_gguf");
    assert_eq!(reloaded.datasets, collected.datasets);
    assert_eq!(reloaded.chunk_count, collected.chunk_count);
    assert_eq!(reloaded.chunk_size, collected.chunk_size);
    assert_eq!(reloaded.entries.len(), collected.entries.len());
    for (name, orig_row) in &collected.entries {
        let loaded_row: &ImportanceRow = reloaded
            .row_for_tensor(name)
            .expect("row_for_tensor must resolve exact tensor name");
        assert_eq!(loaded_row.values.len(), orig_row.values.len());
        for (&a, &b) in loaded_row.values.iter().zip(&orig_row.values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Verify TapPoint::ImatrixSecondMoment direct tap accumulation parity.
    let mut tap_table = CalibrationTapTable::new_for_corpus(&[1, 2]);
    tap_table.install_tap(TapPoint::new(
        "custom.proj",
        "custom_stage",
        4,
        TapKind::ImatrixSecondMoment,
    ));
    tap_table
        .record_activation("custom.proj", &[2.0, -3.0, 0.5, 4.0])
        .expect("record_activation");
    let acc = tap_table
        .imatrix_accumulator("custom.proj")
        .expect("imatrix_accumulator");
    assert_eq!(acc.sample_count, 1);
    assert_eq!(acc.second_moments, vec![4.0, 9.0, 0.25, 16.0]);
    assert_eq!(tap_table.imatrix_accumulators.len(), 1);

    let mse_map = quantize_tiny_checkpoint_with_imatrix(&src_path, &dst_path, &reloaded)
        .expect("quantize_tiny_checkpoint_with_imatrix");
    assert!(!mse_map.is_empty());
    let loaded_q =
        TinyCheckpointModel::load_from_safetensors(&dst_path).expect("load quantized checkpoint");
    assert_eq!(loaded_q.hidden_size, 256);
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len_u64 = u64::try_from(bytes.len()).unwrap_or(0);
    buf.extend_from_slice(&len_u64.to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn build_split_gguf_shard_bytes(
    split_no: u16,
    split_count: u16,
    tensor_name: &str,
    values: &[f32],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
    out.extend_from_slice(&1_u64.to_le_bytes()); // tensor_count = 1
    out.extend_from_slice(&2_u64.to_le_bytes()); // kv_count = 2

    push_gguf_str(&mut out, "split.no");
    out.extend_from_slice(&2_u32.to_le_bytes()); // UINT16
    out.extend_from_slice(&split_no.to_le_bytes());

    push_gguf_str(&mut out, "split.count");
    out.extend_from_slice(&2_u32.to_le_bytes()); // UINT16
    out.extend_from_slice(&split_count.to_le_bytes());

    push_gguf_str(&mut out, tensor_name);
    out.extend_from_slice(&1_u32.to_le_bytes()); // n_dims = 1
    let dim0 = match u64::try_from(values.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    out.extend_from_slice(&dim0.to_le_bytes());
    out.extend_from_slice(&GgufTensorType::F32.to_u32().to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes()); // offset = 0

    let rem = out.len() % GGUF_DEFAULT_ALIGNMENT;
    if rem != 0 {
        out.resize(out.len() + (GGUF_DEFAULT_ALIGNMENT - rem), 0);
    }
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_split_gguf_multi_shard_discovery_and_tensor_routing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let shard1 = tmp.path().join("model-00001-of-00003.gguf");
    let shard2 = tmp.path().join("model-00002-of-00003.gguf");
    let shard3 = tmp.path().join("model-00003-of-00003.gguf");

    let vals1 = [1.25_f32, -2.5, 3.75, 4.0];
    let vals2 = [10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let vals3 = [-0.5_f32, 0.25];

    std::fs::write(
        &shard1,
        build_split_gguf_shard_bytes(0, 3, "blk.0.attn_q.weight", &vals1),
    )
    .expect("write shard1");
    std::fs::write(
        &shard2,
        build_split_gguf_shard_bytes(1, 3, "blk.0.ffn_gate.weight", &vals2),
    )
    .expect("write shard2");
    std::fs::write(
        &shard3,
        build_split_gguf_shard_bytes(2, 3, "output.weight", &vals3),
    )
    .expect("write shard3");

    let discovered = discover_split_gguf_shards(&shard2).expect("discover_split_gguf_shards");
    assert_eq!(
        discovered,
        vec![shard1.clone(), shard2.clone(), shard3.clone()]
    );

    let store = GgufMappedStore::open(&shard2).expect("open split GGUF from middle shard");
    assert_eq!(store.shard_count(), 3);
    assert_eq!(store.tensors().len(), 3);

    let desc1 = store.tensors().get("blk.0.attn_q.weight").expect("desc1");
    let desc2 = store.tensors().get("blk.0.ffn_gate.weight").expect("desc2");
    let desc3 = store.tensors().get("output.weight").expect("desc3");
    assert_eq!(desc1.shard_idx, 0);
    assert_eq!(desc2.shard_idx, 1);
    assert_eq!(desc3.shard_idx, 2);

    let bytes1 = store.tensor_bytes("blk.0.attn_q.weight").expect("bytes1");
    let bytes2 = store.tensor_bytes("blk.0.ffn_gate.weight").expect("bytes2");
    let bytes3 = store.tensor_bytes("output.weight").expect("bytes3");
    let expected1: Vec<u8> = vals1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expected2: Vec<u8> = vals2.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expected3: Vec<u8> = vals3.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(bytes1, expected1.as_slice());
    assert_eq!(bytes2, expected2.as_slice());
    assert_eq!(bytes3, expected3.as_slice());

    let mmap_store = GgufMappedStore::open_mmap(&shard1).expect("open_mmap split GGUF");
    assert_eq!(mmap_store.shard_count(), 3);
    assert_eq!(
        mmap_store
            .tensor_bytes("blk.0.ffn_gate.weight")
            .expect("mmap bytes2"),
        expected2.as_slice()
    );

    // Removing shard 3 must fail loudly during discovery.
    std::fs::remove_file(&shard3).expect("remove shard3");
    let missing_err = GgufMappedStore::open(&shard1);
    assert!(missing_err.is_err(), "Missing shard must return an error");
}

fn build_test_model_spec(is_moe: bool) -> ModelSpec {
    let q_heads = HeadCount::new(16);
    let kv_heads = HeadCount::new(4);
    let num_layers = 12_usize;
    let mut layers = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(layer_idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: if is_moe { MlpKind::Moe } else { MlpKind::Dense },
            mlp_cfg: CfgIdx::new(0),
        });
    }
    let mlp_spec = if is_moe {
        MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(16),
            top_k: ExpertCount::new(4),
            shared: None,
            intermediate: 1024,
            act: ActKind::Swiglu,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::ContiguousBundle,
        })
    } else {
        MlpSpec::Dense(DenseMlpSpec {
            intermediate: 4096,
            act: ActKind::Swiglu,
        })
    };
    ModelSpec {
        arch: if is_moe {
            ArchId::QWEN3_MOE
        } else {
            ArchId::QWEN3
        },
        dims: Dims {
            hidden_size: 1024,
            vocab_size: 16_384,
            num_hidden_layers: num_layers,
            max_position_embeddings: 32_768,
            tie_word_embeddings: true,
        },
        layers,
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads,
            kv_heads,
            head_dim: 64,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![mlp_spec],
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-6,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: if is_moe {
            ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
        } else {
            ResidencyPolicy::Resident
        },
        quirks: ArchQuirks::for_arch(ArchId::QWEN3),
    }
}

#[test]
fn test_fit_plan_never_overcommits() {
    let dense_model = build_test_model_spec(false);
    let moe_model = build_test_model_spec(true);

    // 1. Property test across 256 deterministic pseudo-random device profiles & targets.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for case_idx in 0..256_u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let model = if case_idx % 2 == 0 {
            &dense_model
        } else {
            &moe_model
        };
        let budget_mb = (state % 8192).saturating_add(16); // 16 MiB .. 8208 MiB
        let budget_bytes = budget_mb * 1024 * 1024;
        let safety_margin = ((state >> 16) % 64) * 1024 * 1024;
        let arch = if (state >> 24) & 1 == 0 {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        };
        let pressure = match (state >> 28) % 3 {
            0 => MemoryPressure::Normal,
            1 => MemoryPressure::Moderate,
            _ => MemoryPressure::Critical,
        };
        let profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: budget_bytes.saturating_mul(2),
                available_budget_bytes: budget_bytes,
                device_local_budget_bytes: budget_bytes,
                pressure,
                architecture: arch,
                reclaimable_breakdown: None,
            },
            ..DeviceProfile::default()
        };
        let target_kv = match (state >> 32) % 3 {
            0 => KvPrecision::F32,
            1 => KvPrecision::Bf16,
            _ => KvPrecision::Fp8E4m3,
        };
        let mut target = FitTarget::for_model(model);
        target.target_context_len = 16_384;
        target.min_context_len = 512;
        target.target_prefill_chunk = 2048;
        target.min_prefill_chunk = 16;
        target.target_kv_precision = target_kv;
        target.safety_margin_bytes = safety_margin;
        if (state >> 40) & 1 == 1 {
            target.extra_models.push(ExtraModel {
                weight_bytes: 32 * 1024 * 1024,
                kv_bytes_per_token: 256,
                shares_model: (state >> 41) & 1 == 1,
            });
        }

        let plan = FitPlan::solve(&profile, model, &target);
        let expected_sum = plan
            .resident_weight_bytes
            .saturating_add(plan.extra_models_bytes)
            .saturating_add(plan.kv_cache_bytes)
            .saturating_add(plan.io_staging_bytes)
            .saturating_add(plan.expert_cache_bytes);
        assert_eq!(
            plan.total_planned_bytes, expected_sum,
            "total_planned_bytes must equal exact sum of component allocations"
        );
        assert_eq!(
            plan.available_bytes,
            budget_bytes.saturating_sub(safety_margin)
        );

        match &plan.status {
            FitStatus::Fits => {
                assert!(
                    plan.total_planned_bytes <= plan.available_bytes,
                    "FitPlan reported Fits when total_planned_bytes ({}) > available_bytes ({})",
                    plan.total_planned_bytes,
                    plan.available_bytes
                );
                assert_eq!(plan.context_len, target.target_context_len);
                assert_eq!(plan.prefill_chunk, target.target_prefill_chunk);
                assert_eq!(plan.kv_precision, target.target_kv_precision);
            }
            FitStatus::FitsReduced {
                step_downs_applied, ..
            } => {
                assert!(
                    plan.total_planned_bytes <= plan.available_bytes,
                    "FitPlan reported FitsReduced when total_planned_bytes ({}) > available_bytes ({})",
                    plan.total_planned_bytes,
                    plan.available_bytes
                );
                assert!(
                    !step_downs_applied.is_empty(),
                    "FitsReduced must record at least one applied step-down"
                );
            }
            FitStatus::DoesNotFit {
                shortfall_bytes,
                required_bytes,
                available_bytes,
            } => {
                assert!(
                    *required_bytes > *available_bytes,
                    "DoesNotFit must have required_bytes ({required_bytes}) > available_bytes ({available_bytes})"
                );
                assert_eq!(*shortfall_bytes, required_bytes - available_bytes);
            }
        }
    }

    // 2. Deterministic verification of Fits, FitsReduced cascade stages, and DoesNotFit.
    let mut target = FitTarget::for_model(&moe_model);
    target.target_context_len = 16_384;
    target.target_prefill_chunk = 2048;
    target.target_kv_precision = KvPrecision::F32;

    let high_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_budget_bytes: 8 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 8 * 1024 * 1024 * 1024,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan_fits = FitPlan::solve(&high_profile, &moe_model, &target);
    assert_eq!(plan_fits.status, FitStatus::Fits);

    // Budget just below the unreduced `plan_fits.total_planned_bytes` forces `FitsReduced`.
    let reduced_budget = plan_fits
        .total_planned_bytes
        .saturating_sub(64 * 1024 * 1024);
    let mid_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_budget_bytes: reduced_budget,
            device_local_budget_bytes: reduced_budget,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan_reduced = FitPlan::solve(&mid_profile, &moe_model, &target);
    assert!(
        matches!(plan_reduced.status, FitStatus::FitsReduced { .. }),
        "Expected FitsReduced at budget {reduced_budget}, got {:?}",
        plan_reduced.status
    );
    assert!(plan_reduced.total_planned_bytes <= plan_reduced.available_bytes);
    assert!(
        plan_reduced.context_len >= 8192 && plan_reduced.prefill_chunk >= 512,
        "MoE FitPlan must trim soft expert cache before crushing context_len ({}) below 8192 or prefill_chunk ({}) below 512",
        plan_reduced.context_len,
        plan_reduced.prefill_chunk
    );

    // Tiny budget (1 MiB) forces `DoesNotFit` with positive shortfall.
    let tiny_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 64 * 1024 * 1024,
            available_budget_bytes: 1024 * 1024,
            device_local_budget_bytes: 1024 * 1024,
            pressure: MemoryPressure::Critical,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan_fail = FitPlan::solve(&tiny_profile, &moe_model, &target);
    match plan_fail.status {
        FitStatus::DoesNotFit {
            shortfall_bytes,
            required_bytes,
            available_bytes,
        } => {
            assert_eq!(available_bytes, 1024 * 1024);
            assert!(required_bytes > available_bytes);
            assert_eq!(shortfall_bytes, required_bytes - available_bytes);
        }
        other => panic!("Expected DoesNotFit on 1 MiB budget, got {other:?}"),
    }
}
