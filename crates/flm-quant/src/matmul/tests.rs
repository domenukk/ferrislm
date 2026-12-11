use super::*;
use crate::dequant::dequant;

#[test]
fn test_dot_product_nibbles_chunk() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // nibbles: [1, 2, 3, 4, 5, 6, 7, 8]
    let word = 0x8765_4321;
    let dot = dot_product_nibbles_chunk(&x, word);
    // 1*1 + 2*2 + 3*3 + 4*4 + 5*5 + 6*6 + 7*7 + 8*8 = 1+4+9+16+25+36+49+64 = 204
    assert!((dot - 204.0).abs() < 1e-6);
}

#[test]
fn test_dot_product_nibbles_partial() {
    let x = [2.0, 3.0, 4.0];
    let word = 0x8765_4321;
    let dot = dot_product_nibbles_partial(&x, word);
    // 2*1 + 3*2 + 4*3 = 2 + 6 + 12 = 20
    assert!((dot - 20.0).abs() < 1e-6);
}

#[test]
fn test_quantized_shape_properties() {
    let shape = QuantizedShape::new(4, 68, 64);
    assert_eq!(shape.words_per_row(), 9); // ceil(68 / 8)
    assert_eq!(shape.groups_per_row(), 2); // ceil(68 / 64)
    assert_eq!(shape.words_per_group(), 8); // ceil(64 / 8)
    assert_eq!(shape.full_groups(), 1);
    assert_eq!(shape.total_words(), 36);
    assert_eq!(shape.total_groups(), 8);
}

#[test]
fn test_qmv_against_dequant_matmul() {
    let out_f = 4;
    let in_f = 64;
    let group_size = 64;

    let scales = vec![0.1f32; out_f];
    let biases = vec![-0.5f32; out_f];
    let w_q = vec![0x1234_5678u32; out_f * 8];
    let x: Vec<f32> = (0..in_f)
        .map(|i| u16::try_from(i).map_or(0.0_f32, |val| f32::from(val) * 0.01_f32))
        .collect();

    let matrix = QuantizedMatrix::from_dims(&w_q, &scales, &biases, out_f, in_f, group_size);
    let mut y = vec![0.0f32; out_f];
    qmv(&x, &matrix, &mut y).unwrap();

    // Check against explicit dequantization + dot product
    let deq_w = dequant(&w_q, &scales, &biases, out_f, in_f, group_size).unwrap();
    for o in 0..out_f {
        let row = &deq_w[o * in_f..(o + 1) * in_f];
        let expected: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        assert!(
            (y[o] - expected).abs() < 1e-4,
            "Mismatch at row {o}: got {}, expected {expected}",
            y[o]
        );
    }
}

#[test]
fn test_stacked_weights_expert_matrix() {
    let num_experts = 2;
    let out_f = 2;
    let in_f = 16;
    let group_size = 16;
    let shape = QuantizedShape::new(out_f, in_f, group_size);
    let w_q = vec![1u32; num_experts * shape.total_words()];
    let scales = vec![2.0f32; num_experts * shape.total_groups()];
    let biases = vec![3.0f32; num_experts * shape.total_groups()];

    let stacked = StackedQuantizedWeights::new(&w_q, &scales, &biases, num_experts, shape);
    assert!(stacked.validate().is_ok());

    let exp0 = stacked.expert_matrix(ExpertId::new(0)).unwrap();
    assert_eq!(exp0.w_q.len(), shape.total_words());
    assert_eq!(exp0.scales.len(), shape.total_groups());

    let out_of_bounds = stacked.expert_matrix(ExpertId::new(5));
    assert!(out_of_bounds.is_err());
}

#[test]
fn test_simd_qmv_scalar_reference_parity() {
    let (out_f, in_f, group_size) = (5, 115, 24);
    let shape = QuantizedShape::new(out_f, in_f, group_size);
    let w_q: Vec<u32> = (0..shape.total_words())
        .map(|i| 0x9A8B_7C6D_u32.wrapping_add(u32::try_from(i).expect("fits in u32") * 0x0101_0101))
        .collect();
    let scales: Vec<f32> = (0..shape.total_groups())
        .map(|i| 0.05 + (u16::try_from(i % 7).map_or(0.0, f32::from)) * 0.02)
        .collect();
    let biases: Vec<f32> = (0..shape.total_groups())
        .map(|i| -0.3 + (u16::try_from(i % 5).map_or(0.0, f32::from)) * 0.04)
        .collect();
    let x: Vec<f32> = (0..in_f)
        .map(|i| (u16::try_from(i % 13).map_or(0.0, f32::from) - 6.0) * 0.15)
        .collect();
    let matrix = QuantizedMatrix::new(&w_q, &scales, &biases, shape);
    let mut y_simd = vec![0.0f32; out_f];
    qmv(&x, &matrix, &mut y_simd).unwrap();
    let deq_w = dequant(&w_q, &scales, &biases, out_f, in_f, group_size).unwrap();
    for (o, (row, &ys)) in deq_w.chunks_exact(in_f).zip(&y_simd).enumerate() {
        let y_scalar: f32 = x.iter().zip(row).map(|(&a, &b)| a * b).sum();
        assert!(
            (ys - y_scalar).abs() < 1e-5,
            "SIMD vs scalar mismatch at row {o}"
        );
    }
}

#[test]
fn test_qmm_parallel_and_single_thread_bit_exact_parity() {
    let (out_f, in_f, group_size, num_tokens) = (128, 512, 64, 8);
    let shape = QuantizedShape::new(out_f, in_f, group_size);
    let w_q: Vec<u32> = (0..shape.total_words())
        .map(|i| {
            0x1357_9BDF_u32.wrapping_add(u32::try_from(i).expect("u32").wrapping_mul(0x0102_0304))
        })
        .collect();
    let scales: Vec<f32> = (0..shape.total_groups())
        .map(|i| 0.03 + (u16::try_from(i % 11).map_or(0.0, f32::from)) * 0.01)
        .collect();
    let biases: Vec<f32> = (0..shape.total_groups())
        .map(|i| -0.2 + (u16::try_from(i % 7).map_or(0.0, f32::from)) * 0.03)
        .collect();
    let x: Vec<f32> = (0..num_tokens * in_f)
        .map(|i| (u16::try_from(i % 19).map_or(0.0, f32::from) - 9.0) * 0.11)
        .collect();
    let matrix = QuantizedMatrix::new(&w_q, &scales, &biases, shape);

    let mut y_ref = vec![0.0f32; num_tokens * out_f];
    for t in 0..num_tokens {
        qmv(
            &x[t * in_f..(t + 1) * in_f],
            &matrix,
            &mut y_ref[t * out_f..(t + 1) * out_f],
        )
        .expect("qmv");
    }

    let mut y_qmm = vec![0.0f32; num_tokens * out_f];
    qmm(&x, &matrix, num_tokens, &mut y_qmm).expect("qmm");
    assert_eq!(y_qmm, y_ref, "qmm must match qmv bit-for-bit");

    let mut y_single = vec![0.0f32; num_tokens * out_f];
    qmm_single_thread(&x, &matrix, num_tokens, &mut y_single).expect("qmm_single_thread");
    assert_eq!(
        y_single, y_ref,
        "qmm_single_thread must match qmv bit-for-bit"
    );
}
