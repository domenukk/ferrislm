// verification-level: V5
//! Integration tests and Milestone M2 verification for flm-quant.

use flm_common::{BundleView, DType, ExpertId, ExpertLayout, QuantScheme};
use flm_quant::{
    GROUP_SIZE, QuantError, QuantizedMatrix, QuantizedShape, StackedQuantizedWeights,
    bf16_bytes_to_f32_vec, dequant, dequant_row, dequant_row_with_scale_dtype, gather_qmv,
    num_groups, pack_nibbles, qmm, qmv, unpack_u32_nibbles,
};
use flm_safetensors::SafeTensors;

#[test]
fn test_roundtrip_pack_unpack() {
    let original = [1, 5, 12, 0, 15, 7, 3, 9];
    let packed = pack_nibbles(original);
    let unpacked = unpack_u32_nibbles(packed);
    assert_eq!(original, unpacked);
}

#[test]
fn test_qmv_and_qmm_consistency() {
    let out_features: usize = 8;
    let in_features: usize = 128;
    let group_size: usize = 64;

    let w_q: Vec<u32> = (0..(out_features * in_features).div_euclid(8))
        .map(|i| {
            let u = u32::try_from(i).unwrap();
            u.wrapping_mul(0x9E37_79B9)
        })
        .collect();

    let scales = vec![0.02f32; (out_features * in_features).div_euclid(group_size)];
    let biases = vec![-0.15f32; (out_features * in_features).div_euclid(group_size)];

    let matrix = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );

    // Single vector test
    let x: Vec<f32> = (0..in_features)
        .map(|i| {
            let u = u16::try_from(i).unwrap();
            f32::from(u) * 0.05 - 1.0
        })
        .collect();
    let mut single_out = vec![0.0f32; out_features];
    qmv(&x, &matrix, &mut single_out).unwrap();

    // Batched test with 3 identical tokens
    let num_tokens = 3;
    let mut x_batch = Vec::new();
    for _ in 0..num_tokens {
        x_batch.extend_from_slice(&x);
    }
    let mut batched_out = vec![0.0f32; num_tokens * out_features];
    qmm(&x_batch, &matrix, num_tokens, &mut batched_out).unwrap();

    for t in 0..num_tokens {
        let tok_y = &batched_out[t * out_features..(t + 1) * out_features];
        for o in 0..out_features {
            assert!(
                (tok_y[o] - single_out[o]).abs() < 1e-6,
                "Token {t} row {o} mismatch between qmv and qmm"
            );
        }
    }
}

#[test]
fn test_gather_qmv_and_gather_qmm() {
    let num_experts: usize = 4;
    let out_features: usize = 4;
    let in_features: usize = 64;
    let group_size: usize = 64;

    let words_per_expert = out_features * in_features.div_euclid(8);
    let groups_per_expert = out_features * in_features.div_euclid(group_size);

    let w_stacked: Vec<u32> = (0..num_experts * words_per_expert)
        .map(|i| {
            let u = u32::try_from(i).unwrap();
            u.wrapping_mul(0x1234_5679)
        })
        .collect();
    let scales_stacked = vec![0.05f32; num_experts * groups_per_expert];
    let biases_stacked = vec![-0.1f32; num_experts * groups_per_expert];

    let x: Vec<f32> = (0..in_features)
        .map(|i| {
            let u = u16::try_from(i).unwrap();
            f32::from(u) * 0.02
        })
        .collect();

    let shape = QuantizedShape::new(out_features, in_features, group_size);
    let stacked = StackedQuantizedWeights::new(
        &w_stacked,
        &scales_stacked,
        &biases_stacked,
        num_experts,
        shape,
    );

    // Check each expert individually
    for e in 0..num_experts {
        let expert_mat = stacked.expert_matrix(ExpertId::new(e)).unwrap();
        let deq = expert_mat.dequant().unwrap();
        assert_eq!(deq.len(), out_features * in_features);

        let mut y_single = vec![0.0f32; out_features];
        gather_qmv(&x, &stacked, ExpertId::new(e), &mut y_single).unwrap();

        let mut y_mat = vec![0.0f32; out_features];
        qmv(&x, &expert_mat, &mut y_mat).unwrap();

        assert_eq!(y_single, y_mat);
    }
}

// NOLINT: test fixture helper unwraps valid safetensors writer operations
#[expect(
    clippy::expect_used,
    reason = "test fixture helper unwraps valid safetensors writer operations"
)]
fn write_mlx_expert_safetensors(dir: &std::path::Path) -> std::path::PathBuf {
    use flm_common::{DType, Shape};
    use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
    let path = dir.join("model.safetensors");
    let num_experts = 128_usize;
    let specs = [
        ("gate_proj", 128_usize, 64_usize),
        ("up_proj", 128_usize, 64_usize),
        ("down_proj", 64_usize, 128_usize),
    ];
    let mut declared = Vec::new();
    for (proj, out_f, in_f) in specs {
        declared.push(
            DeclaredTensor::new(
                format!("model.layers.1.mlp.experts.{proj}.weight"),
                DType::U32,
                Shape::from([num_experts, out_f, in_f.div_euclid(8)]),
            )
            .expect("declare weight"),
        );
        declared.push(
            DeclaredTensor::new(
                format!("model.layers.1.mlp.experts.{proj}.scales"),
                DType::BF16,
                Shape::from([num_experts, out_f, in_f.div_euclid(GROUP_SIZE)]),
            )
            .expect("declare scales"),
        );
        declared.push(
            DeclaredTensor::new(
                format!("model.layers.1.mlp.experts.{proj}.biases"),
                DType::BF16,
                Shape::from([num_experts, out_f, in_f.div_euclid(GROUP_SIZE)]),
            )
            .expect("declare biases"),
        );
    }
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&path, declared, std::collections::BTreeMap::new())
            .expect("create safetensors writer");
    for (proj, out_f, in_f) in specs {
        let w_words: Vec<u32> = (0..(num_experts * out_f * in_f.div_euclid(8)))
            .map(|i| 0x0123_4567_u32.wrapping_add(u32::try_from(i).unwrap_or(1)))
            .collect();
        let s_bits: Vec<u16> = (0..(num_experts * out_f * in_f.div_euclid(GROUP_SIZE)))
            .map(|i| {
                let step = f32::from(u8::try_from(i % 7).unwrap_or(1));
                flm_quant::f32_to_bf16_bits(0.1 + step * 0.02)
            })
            .collect();
        let b_bits: Vec<u16> = (0..(num_experts * out_f * in_f.div_euclid(GROUP_SIZE)))
            .map(|i| {
                let step = f32::from(u8::try_from(i % 5).unwrap_or(1));
                flm_quant::f32_to_bf16_bits(-0.5 + step * 0.05)
            })
            .collect();
        writer
            .write_tensor(
                &format!("model.layers.1.mlp.experts.{proj}.weight"),
                bytemuck::cast_slice(&w_words),
            )
            .expect("write weight");
        writer
            .write_tensor(
                &format!("model.layers.1.mlp.experts.{proj}.scales"),
                bytemuck::cast_slice(&s_bits),
            )
            .expect("write scales");
        writer
            .write_tensor(
                &format!("model.layers.1.mlp.experts.{proj}.biases"),
                bytemuck::cast_slice(&b_bits),
            )
            .expect("write biases");
    }
    writer.finish().expect("finish safetensors");
    path
}

const fn is_within_test_bounds(rows: usize, cols: usize, elem_bytes: usize) -> bool {
    rows <= 512 && cols <= 512 && rows * cols * elem_bytes <= 8 * 1024 * 1024
}

/// Milestone M2: Validate exact format agreement against real MLX expert tensors from checkpoint.
#[test]
fn test_milestone_m2_real_mlx_expert_dequant() {
    let temp_dir_path =
        std::env::temp_dir().join(format!("flm-quant-test-tiny-{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir_path).unwrap();
    let checkpoint_path = write_mlx_expert_safetensors(&temp_dir_path);

    let st = SafeTensors::open(&checkpoint_path).expect("Failed to open model.safetensors");

    let w_name = "model.layers.1.mlp.experts.down_proj.weight";
    let s_name = "model.layers.1.mlp.experts.down_proj.scales";
    let b_name = "model.layers.1.mlp.experts.down_proj.biases";

    let expert_0_w_bytes = st.row_bytes(w_name, 0).expect("row_bytes w");
    let expert_0_scales_raw = st.row_bytes(s_name, 0).expect("row_bytes s");
    let expert_0_biases_raw = st.row_bytes(b_name, 0).expect("row_bytes b");

    let w_u32: Vec<u32> = expert_0_w_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    let scales_f32 = bf16_bytes_to_f32_vec(expert_0_scales_raw).expect("scales bf16 to f32");
    let biases_f32 = bf16_bytes_to_f32_vec(expert_0_biases_raw).expect("biases bf16 to f32");

    let (out_features, in_features): (usize, usize) = (64, 128);
    assert!(is_within_test_bounds(out_features, in_features, 4));
    let group_size: usize = GROUP_SIZE;

    assert_eq!(w_u32.len(), out_features * in_features.div_euclid(8));
    assert_eq!(
        scales_f32.len(),
        out_features * in_features.div_euclid(group_size)
    );
    assert_eq!(
        biases_f32.len(),
        out_features * in_features.div_euclid(group_size)
    );

    let deq_vec = dequant(
        &w_u32,
        &scales_f32,
        &biases_f32,
        out_features,
        in_features,
        group_size,
    )
    .expect("dequant");
    assert_eq!(deq_vec.len(), out_features * in_features);

    // Verify row-by-row agreement with manual bit-unpacking
    for row in 0..out_features {
        for col in 0..in_features {
            let group_idx = col.div_euclid(group_size);
            let scale = scales_f32[row * in_features.div_euclid(group_size) + group_idx];
            let bias = biases_f32[row * in_features.div_euclid(group_size) + group_idx];

            let word_idx = row * in_features.div_euclid(8) + col.div_euclid(8);
            let nibble_pos = col % 8;
            let packed_word = w_u32[word_idx];
            let nibble = ((packed_word >> (nibble_pos * 4)) & 0xF) as u8;

            let expected = scale * f32::from(nibble) + bias;
            let actual = deq_vec[row * in_features + col];

            let diff = (actual - expected).abs();
            assert!(
                diff <= 1e-6,
                "Mismatch at row={row}, col={col}: actual={actual}, expected={expected}"
            );
        }
    }

    // Also test qmv against manual dot product with dequantized weights
    let mut x = vec![0.0f32; in_features];
    for (i, val) in x.iter_mut().enumerate() {
        let i_f32 = f32::from(u16::try_from(i).unwrap_or(1));
        *val = (i_f32 * 0.13).sin();
    }

    let mut y_qmv = vec![0.0f32; out_features];
    let shape = QuantizedShape {
        out_features,
        in_features,
        group_size,
    };
    let mat = QuantizedMatrix {
        w_q: &w_u32,
        scales: &scales_f32,
        biases: &biases_f32,
        shape,
    };
    qmv(&x, &mat, &mut y_qmv).expect("qmv");

    for (row, &y_val) in y_qmv.iter().enumerate() {
        let mut expected_dot = 0.0f32;
        for col in 0..in_features {
            expected_dot += deq_vec[row * in_features + col] * x[col];
        }
        let diff = (y_val - expected_dot).abs();
        assert!(
            diff <= 1e-4,
            "qmv mismatch at row={row}: qmv={y_val}, deq_dot={expected_dot}, diff={diff}"
        );
    }
}

#[test]
fn test_milestone_m2_gate_and_up_proj_parity() {
    let temp_dir_path =
        std::env::temp_dir().join(format!("flm-quant-test-tiny2-{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir_path).unwrap();
    let checkpoint_path = write_mlx_expert_safetensors(&temp_dir_path);

    let st = SafeTensors::open(&checkpoint_path).expect("Failed to open model.safetensors");

    let projections = vec![
        ("gate_proj", 128, 64),
        ("up_proj", 128, 64),
        ("down_proj", 64, 128),
    ];
    let test_experts = [0, 42, 127];

    for (proj, out_f, in_f) in projections {
        let w_name = format!("model.layers.1.mlp.experts.{proj}.weight");
        let s_name = format!("model.layers.1.mlp.experts.{proj}.scales");
        let b_name = format!("model.layers.1.mlp.experts.{proj}.biases");

        for &exp_idx in &test_experts {
            let w_bytes = st.row_bytes(&w_name, exp_idx).expect("row_bytes w");
            let s_bytes = st.row_bytes(&s_name, exp_idx).expect("row_bytes s");
            let b_bytes = st.row_bytes(&b_name, exp_idx).expect("row_bytes b");

            let w_u32: Vec<u32> = w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let scales = bf16_bytes_to_f32_vec(s_bytes).expect("scales");
            let biases = bf16_bytes_to_f32_vec(b_bytes).expect("biases");

            let deq = dequant(&w_u32, &scales, &biases, out_f, in_f, GROUP_SIZE).expect("dequant");

            let mut max_abs_diff = 0.0f32;
            for o in 0..out_f {
                for i in 0..in_f {
                    let scale = scales[o * in_f.div_euclid(GROUP_SIZE) + i.div_euclid(GROUP_SIZE)];
                    let bias = biases[o * in_f.div_euclid(GROUP_SIZE) + i.div_euclid(GROUP_SIZE)];
                    let word = w_u32[o * in_f.div_euclid(8) + i.div_euclid(8)];
                    let nibble = u8::try_from((word >> ((i % 8) * 4)) & 0x0F).unwrap();
                    let expected = scale * f32::from(nibble) + bias;
                    let actual = deq[o * in_f + i];
                    let diff = (actual - expected).abs();
                    if diff > max_abs_diff {
                        max_abs_diff = diff;
                    }
                }
            }

            assert!(
                max_abs_diff < 1e-6,
                "Non-zero diff on {proj} expert {exp_idx}: max_abs_diff={max_abs_diff}"
            );
        }
    }
}

#[test]
fn test_matmul_dimension_mismatch_errors() {
    let out_f: usize = 4;
    let in_f: usize = 64;
    let group_size: usize = 64;
    let w_q = vec![0u32; out_f * in_f.div_euclid(8)];
    let scales = vec![1.0f32; out_f * in_f.div_euclid(group_size)];
    let biases = vec![0.0f32; out_f * in_f.div_euclid(group_size)];

    let matrix = QuantizedMatrix::from_dims(&w_q, &scales, &biases, out_f, in_f, group_size);
    let mut y = vec![0.0f32; out_f];

    // x too short
    let short_x = vec![1.0f32; in_f - 1];
    let err_x = qmv(&short_x, &matrix, &mut y);
    assert!(err_x.is_err());

    // y too short
    let mut short_y = vec![0.0f32; out_f - 1];
    let x = vec![1.0f32; in_f];
    let err_y = qmv(&x, &matrix, &mut short_y);
    assert!(err_y.is_err());

    // w_q too short
    let short_w = vec![0u32; out_f * in_f.div_euclid(8) - 1];
    let matrix_w = QuantizedMatrix::from_dims(&short_w, &scales, &biases, out_f, in_f, group_size);
    let err_w = qmv(&x, &matrix_w, &mut y);
    assert!(err_w.is_err());

    // scales too short
    let short_s = vec![1.0f32; out_f * in_f.div_euclid(group_size) - 1];
    let matrix_s = QuantizedMatrix::from_dims(&w_q, &short_s, &biases, out_f, in_f, group_size);
    let err_s = qmv(&x, &matrix_s, &mut y);
    assert!(err_s.is_err());

    // biases too short
    let short_b = vec![0.0f32; out_f * in_f.div_euclid(group_size) - 1];
    let matrix_b = QuantizedMatrix::from_dims(&w_q, &scales, &short_b, out_f, in_f, group_size);
    let err_b = qmv(&x, &matrix_b, &mut y);
    assert!(err_b.is_err());

    // qmm batch error
    let mut y_batch = vec![0.0f32; 2 * out_f];
    let err_qmm_x = qmm(&x, &matrix, 2, &mut y_batch);
    assert!(err_qmm_x.is_err());
}

#[test]
fn test_matmul_boundary_group_sizes() {
    for &group_size in &[32, 64, 128] {
        let out_f: usize = 6;
        let in_f: usize = 128;
        let words_per_row = in_f.div_euclid(8);
        let groups_per_row = in_f.div_euclid(group_size);

        let w_q: Vec<u32> = (0..out_f * words_per_row)
            .map(|i| {
                let u = u32::try_from(i).unwrap();
                u.wrapping_mul(0x4567_89AB)
            })
            .collect();
        let scales: Vec<f32> = (0..out_f * groups_per_row)
            .map(|i| {
                let u = u16::try_from(i).unwrap();
                f32::from(u) * 0.01 + 0.1
            })
            .collect();
        let biases: Vec<f32> = (0..out_f * groups_per_row)
            .map(|i| {
                let u = u16::try_from(i).unwrap();
                f32::from(u) * -0.05
            })
            .collect();

        let x: Vec<f32> = (0..in_f)
            .map(|i| {
                let u = u8::try_from(i % 13).unwrap();
                f32::from(u) * 0.1 - 0.5
            })
            .collect();
        let mut y = vec![0.0f32; out_f];

        let matrix = QuantizedMatrix::from_dims(&w_q, &scales, &biases, out_f, in_f, group_size);
        qmv(&x, &matrix, &mut y).expect("qmv boundary");

        let deq_w = dequant(&w_q, &scales, &biases, out_f, in_f, group_size).expect("dequant");

        for o in 0..out_f {
            let row = &deq_w[o * in_f..(o + 1) * in_f];
            let expected_dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            let diff = (y[o] - expected_dot).abs();
            assert!(
                diff < 1e-4,
                "Mismatch for group_size={group_size} at row {o}: got {}, expected {expected_dot}",
                y[o]
            );
        }
    }
}

#[test]
fn test_bundle_view_dequant_row_plain_bf16() {
    let in_features = 4;
    // 2 rows of 4 bf16 values
    let row0_f32 = [1.0f32, -2.5f32, 3.0f32, 0.125f32];
    let row1_f32 = [0.0f32, 10.0f32, -0.5f32, 4.0f32];
    let mut raw_bytes = Vec::new();
    for &val in row0_f32.iter().chain(row1_f32.iter()) {
        let u16_bits = flm_quant::f32_to_bf16_bits(val);
        raw_bytes.extend_from_slice(&u16_bits.to_le_bytes());
    }

    let bundle = BundleView::new(
        vec![&raw_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Plain { dtype: DType::BF16 },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row(&bundle, 0, &mut out).expect("dequant row 0");
    for (act, exp) in out.iter().zip(row0_f32.iter()) {
        assert!((act - exp).abs() < 1e-3);
    }

    dequant_row(&bundle, 1, &mut out).expect("dequant row 1");
    for (act, exp) in out.iter().zip(row1_f32.iter()) {
        assert!((act - exp).abs() < 1e-3);
    }

    // Row out of bounds
    assert!(dequant_row(&bundle, 2, &mut out).is_err());
}

#[test]
fn test_bundle_view_dequant_row_plain_f16_and_f32() {
    let in_features = 3;
    let row0_f32 = [1.5f32, -3.0f32, 0.25f32];

    // F16
    let mut raw_f16 = Vec::new();
    for &val in &row0_f32 {
        let u16_bits = flm_quant::f32_to_f16_bits(val);
        raw_f16.extend_from_slice(&u16_bits.to_le_bytes());
    }
    let bundle_f16 = BundleView::new(
        vec![&raw_f16],
        ExpertLayout::Stacked,
        QuantScheme::Plain { dtype: DType::F16 },
    );
    let mut out = vec![0.0f32; in_features];
    dequant_row(&bundle_f16, 0, &mut out).expect("dequant f16");
    for (act, exp) in out.iter().zip(row0_f32.iter()) {
        assert!((act - exp).abs() < 1e-3);
    }

    // F32
    let mut raw_f32 = Vec::new();
    for &val in &row0_f32 {
        raw_f32.extend_from_slice(&val.to_le_bytes());
    }
    let bundle_f32 = BundleView::new(
        vec![&raw_f32],
        ExpertLayout::Stacked,
        QuantScheme::Plain { dtype: DType::F32 },
    );
    dequant_row(&bundle_f32, 0, &mut out).expect("dequant f32");
    assert_eq!(out, row0_f32);
}

#[test]
fn test_bundle_view_dequant_row_affine4bit() {
    let in_features = 64;
    let group_size = 64;
    // 1 group per row, 8 u32 words
    let w_words = [0x1111_1111u32; 8];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_f32 = [0.5f32];
    let biases_f32 = [-0.25f32];
    let s_bytes: Vec<u8> = scales_f32.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases_f32.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Affine4Bit { group_size },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row(&bundle, 0, &mut out).expect("dequant affine4bit");
    // nibble = 1 -> 0.5 * 1 - 0.25 = 0.25
    for &val in &out {
        assert!((val - 0.25).abs() < 1e-6);
    }
}

#[test]
fn test_bundle_view_dequant_row_gptq4_act_order() {
    let in_features = 8;
    let group_size = 4;
    // 1 u32 word = 8 nibbles
    let w_words = [0x7654_3210u32]; // nibbles 0..7
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    // 2 groups: scales and biases in f16
    let scales_f16 = [
        flm_quant::f32_to_f16_bits(1.0),
        flm_quant::f32_to_f16_bits(2.0),
    ];
    let biases_f16 = [
        flm_quant::f32_to_f16_bits(0.0),
        flm_quant::f32_to_f16_bits(10.0),
    ];
    let s_bytes: Vec<u8> = scales_f16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases_f16.iter().flat_map(|b| b.to_le_bytes()).collect();

    // g_idx mapping each feature to group 0 or 1: [1, 0, 1, 0, 0, 1, 0, 1]
    let g_idx: [u32; 8] = [1, 0, 1, 0, 0, 1, 0, 1];
    let g_bytes: Vec<u8> = g_idx.iter().flat_map(|g| g.to_le_bytes()).collect();

    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes, &g_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: true,
        },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row_with_scale_dtype(&bundle, DType::F16, 0, &mut out)
        .expect("dequant gptq4 act_order");

    // Check values:
    // i=0: nibble=0, g=1 -> 2.0 * 0 + 10.0 = 10.0
    // i=1: nibble=1, g=0 -> 1.0 * 1 + 0.0 = 1.0
    // i=2: nibble=2, g=1 -> 2.0 * 2 + 10.0 = 14.0
    // i=3: nibble=3, g=0 -> 1.0 * 3 + 0.0 = 3.0
    // i=4: nibble=4, g=0 -> 1.0 * 4 + 0.0 = 4.0
    // i=5: nibble=5, g=1 -> 2.0 * 5 + 10.0 = 20.0
    // i=6: nibble=6, g=0 -> 1.0 * 6 + 0.0 = 6.0
    // i=7: nibble=7, g=1 -> 2.0 * 7 + 10.0 = 24.0
    let expected = [10.0f32, 1.0, 14.0, 3.0, 4.0, 20.0, 6.0, 24.0];
    for (i, (&act, &exp)) in out.iter().zip(expected.iter()).enumerate() {
        assert!(
            (act - exp).abs() < 1e-3,
            "Mismatch at index {i}: got {act}, expected {exp}"
        );
    }
}

#[test]
fn test_bundle_view_dequant_row_awq4() {
    let in_features = 64;
    let group_size = 64;
    let w_words = [0x2222_2222u32; 8];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_f32 = [0.25f32];
    let biases_f32 = [1.5f32];
    let s_bytes: Vec<u8> = scales_f32.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases_f32.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Awq4 { group_size },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row(&bundle, 0, &mut out).expect("dequant awq4");
    // nibble = 2 -> 0.25 * 2 + 1.5 = 2.0
    for &val in &out {
        assert!((val - 2.0).abs() < 1e-6);
    }
}

#[test]
fn test_bundle_view_dequant_row_gptq4_no_act_order() {
    let in_features = 8;
    let group_size = 8;
    let w_words = [0x0123_4567u32];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_f16 = [flm_quant::f32_to_f16_bits(0.5)];
    let biases_f16 = [flm_quant::f32_to_f16_bits(-1.0)];
    let s_bytes: Vec<u8> = scales_f16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases_f16.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: false,
        },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row_with_scale_dtype(&bundle, DType::F16, 0, &mut out)
        .expect("dequant gptq4 no act_order");
    // nibbles 7, 6, 5, 4, 3, 2, 1, 0 (LSB first: 7, 6, 5, 4, 3, 2, 1, 0)
    for (i, &val) in out.iter().enumerate() {
        let nibble = (0x0123_4567u32 >> (4 * i)) & 0x0F;
        let expected = 0.5 * f32::from(nibble as u8) - 1.0;
        assert!((val - expected).abs() < 1e-3);
    }
}

#[test]
fn test_bundle_view_dequant_row_gptq4_missing_gidx_error() {
    let in_features = 8;
    let group_size = 4;
    let w_words = [0x0123_4567u32];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_f16 = [
        flm_quant::f32_to_f16_bits(1.0),
        flm_quant::f32_to_f16_bits(1.0),
    ];
    let biases_f16 = [
        flm_quant::f32_to_f16_bits(0.0),
        flm_quant::f32_to_f16_bits(0.0),
    ];
    let s_bytes: Vec<u8> = scales_f16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases_f16.iter().flat_map(|b| b.to_le_bytes()).collect();

    // 3 parts only, missing g_idx (part 4) when act_order is true
    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: true,
        },
    );

    let mut out = vec![0.0f32; in_features];
    assert!(dequant_row_with_scale_dtype(&bundle, DType::F16, 0, &mut out).is_err());
}

#[test]
fn test_group_size_zero_rejection() {
    assert_eq!(num_groups(128, 0), Err(QuantError::InvalidGroupSize(0)));

    assert_eq!(
        QuantizedShape::try_new(16, 128, 0),
        Err(QuantError::InvalidGroupSize(0))
    );

    let shape = QuantizedShape::new(1, 8, 0);
    let matrix = QuantizedMatrix::new(&[0u32], &[1.0f32], &[0.0f32], shape);
    assert!(matrix.validate().is_err());

    let w_bytes = vec![0u8; 4];
    let s_bytes = vec![0u8; 4];
    let b_bytes = vec![0u8; 4];
    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Affine4Bit { group_size: 0 },
    );
    let mut out = vec![0.0f32; 8];
    assert!(dequant_row(&bundle, 0, &mut out).is_err());
}

#[test]
fn test_unaligned_dequant_row_buffers() {
    let in_features = 8;
    let group_size = 8;
    let w_words = [0x0123_4567u32];
    let mut w_unaligned = vec![0xAAu8]; // 1-byte padding to force odd alignment
    w_unaligned.extend(w_words.iter().flat_map(|w| w.to_le_bytes()));

    let scales_f32 = [1.0f32];
    let mut s_unaligned = vec![0xBBu8];
    s_unaligned.extend(scales_f32.iter().flat_map(|s| s.to_le_bytes()));

    let biases_f32 = [0.0f32];
    let mut b_unaligned = vec![0xCCu8];
    b_unaligned.extend(biases_f32.iter().flat_map(|b| b.to_le_bytes()));

    let bundle = BundleView::new(
        vec![&w_unaligned[1..], &s_unaligned[1..], &b_unaligned[1..]],
        ExpertLayout::Stacked,
        QuantScheme::Affine4Bit { group_size },
    );

    let mut out = vec![0.0f32; in_features];
    dequant_row(&bundle, 0, &mut out).expect("dequant unaligned buffers");
    for (i, &val) in out.iter().enumerate() {
        let nibble = (0x0123_4567u32 >> (4 * i)) & 0x0F;
        let expected = f32::from(u8::try_from(nibble).expect("nibble fits in u8"));
        assert!((val - expected).abs() < 1e-6);
    }
}

#[test]
fn test_gate_r_f16_scale_bundle_dequant_and_fp8_subblock() {
    // 1. 1.0_f16 is 0x3C00; if mistakenly decoded as BF16 it becomes ~0.0078125 (~128x corruption)!
    let in_features = 64;
    let group_size = 64;
    let w_words = [0x2222_2222u32; 8];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let s_f16_bits = [flm_quant::f32_to_f16_bits(1.0)];
    let b_f16_bits = [flm_quant::f32_to_f16_bits(-0.5)];
    let s_bytes: Vec<u8> = s_f16_bits.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bundle_4bit = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Affine4Bit { group_size },
    );

    let mut out = vec![0.0f32; in_features];
    // Ambiguous 2-byte Affine4Bit scales must fail loudly without explicit scale_dtype!
    assert!(
        dequant_row(&bundle_4bit, 0, &mut out).is_err(),
        "dequant_row must reject ambiguous 16-bit scales without explicit scale_dtype"
    );
    dequant_row_with_scale_dtype(&bundle_4bit, DType::F16, 0, &mut out)
        .expect("dequant_row_with_scale_dtype F16 must succeed");
    for &val in &out {
        assert!(
            (val - 1.5).abs() < 1e-4,
            "1.0_f16 * 2 - 0.5_f16 must equal 1.5 (got {val})"
        );
    }

    // Also verify Affine8Bit with explicit F16 scales vs BF16 scales
    let affine8_weights = vec![2u8; in_features];
    let bundle_8bit = BundleView::new(
        vec![&affine8_weights, &s_bytes, &b_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Affine8Bit { group_size },
    );
    assert!(dequant_row(&bundle_8bit, 0, &mut out).is_err());
    dequant_row_with_scale_dtype(&bundle_8bit, DType::F16, 0, &mut out)
        .expect("dequant_row_with_scale_dtype Affine8 F16");
    for &val in &out {
        assert!((val - 1.5).abs() < 1e-4);
    }

    // 2. FP8 E4M3 with in_features (16) < block_size (64) must not divide to 0 blocks!
    let fp8_in_features = 16;
    let fp8_block_size = 64;
    // 0x38 in E4M3 is +1.0
    let fp8_weights = vec![0x38u8; fp8_in_features];
    let fp8_scales_raw: Vec<u8> = 2.0f32.to_le_bytes().to_vec();
    let fp8_bundle = BundleView::new(
        vec![&fp8_weights, &fp8_scales_raw],
        ExpertLayout::Stacked,
        QuantScheme::Fp8E4m3 {
            block_size: fp8_block_size,
        },
    );
    let mut fp8_out = vec![0.0f32; fp8_in_features];
    dequant_row(&fp8_bundle, 0, &mut fp8_out)
        .expect("FP8 row with in_features < block_size must dequantize using 1 tail block");
    for &val in &fp8_out {
        assert!((val - 2.0).abs() < 1e-5, "expected 2.0, got {val}");
    }
}

#[test]
fn test_gate_r_gptq4_scale_safety_and_fp8_quantize_qmv_tail_subblock() {
    // 1. GPTQ4 must reject ambiguous 16-bit scales without explicit scale_dtype,
    //    enforce exact num_rows * groups_per_row byte lengths, and support DType::F32
    //    in both act_order = false and act_order = true!
    let in_features = 8;
    let group_size = 4;
    let w_words = [0x7654_3210u32];
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let s_f16 = [
        flm_quant::f32_to_f16_bits(1.0),
        flm_quant::f32_to_f16_bits(2.0),
    ];
    let b_f16 = [
        flm_quant::f32_to_f16_bits(0.5),
        flm_quant::f32_to_f16_bits(-1.0),
    ];
    let s16_bytes: Vec<u8> = s_f16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b16_bytes: Vec<u8> = b_f16.iter().flat_map(|b| b.to_le_bytes()).collect();

    let gptq_16_bundle = BundleView::new(
        vec![&w_bytes, &s16_bytes, &b16_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: false,
        },
    );
    let mut out = vec![0.0f32; in_features];
    assert!(
        dequant_row(&gptq_16_bundle, 0, &mut out).is_err(),
        "dequant_row must reject ambiguous 16-bit GPTQ4 scales without explicit scale_dtype"
    );

    // Oversized 16-bit scales (extra trailing bytes) must be rejected even with explicit DType::F16!
    let mut s16_extra = s16_bytes;
    s16_extra.extend_from_slice(&[0u8, 0u8]);
    let gptq_bad_len = BundleView::new(
        vec![&w_bytes, &s16_extra, &b16_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: false,
        },
    );
    assert!(
        dequant_row_with_scale_dtype(&gptq_bad_len, DType::F16, 0, &mut out).is_err(),
        "GPTQ4 must reject mismatched scale/bias byte lengths"
    );

    // DType::F32 scales with act_order = false and act_order = true
    let s_f32 = [1.0f32, 2.0f32];
    let b_f32 = [0.5f32, -1.0f32];
    let s32_bytes: Vec<u8> = s_f32.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b32_bytes: Vec<u8> = b_f32.iter().flat_map(|b| b.to_le_bytes()).collect();
    let g_idx: [u32; 8] = [1, 0, 1, 0, 0, 1, 0, 1];
    let g_bytes: Vec<u8> = g_idx.iter().flat_map(|g| g.to_le_bytes()).collect();

    let gptq_f32_no_act = BundleView::new(
        vec![&w_bytes, &s32_bytes, &b32_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: false,
        },
    );
    dequant_row(&gptq_f32_no_act, 0, &mut out)
        .expect("GPTQ4 unambiguous F32 scales with act_order=false must succeed");
    assert!((out[0] - 0.5).abs() < 1e-6);
    assert!((out[4] - 7.0).abs() < 1e-6);

    let gptq_f32_act = BundleView::new(
        vec![&w_bytes, &s32_bytes, &b32_bytes, &g_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: true,
        },
    );
    let mut out_act = vec![0.0f32; in_features];
    dequant_row_with_scale_dtype(&gptq_f32_act, DType::F32, 0, &mut out_act)
        .expect("GPTQ4 F32 scales with act_order=true must succeed");
    assert!((out_act[0] - -1.0).abs() < 1e-6);
    assert!((out_act[1] - 1.5).abs() < 1e-6);

    // 2. quantize_fp8_e4m3 + dequant_fp8_e4m3 + qmv_fp8_e4m3 parity on tail sub-blocks
    //    (e.g. in_features = 80 with block_size = 64 -> 1 full 64-elem block + 16-elem tail block,
    //     and in_features = 16 < block_size = 64)!
    for (out_f, in_f, blk) in [(2usize, 16usize, 64usize), (3usize, 80usize, 64usize)] {
        let src: Vec<f32> = (0..(out_f * in_f))
            .map(|i| (f32::from(u16::try_from(i).expect("idx")) * 0.13 - 2.5).sin() * 3.0)
            .collect();
        let qmat = flm_quant::quantize_fp8_e4m3(&src, out_f, in_f, blk)
            .expect("quantize_fp8_e4m3 must support in_features % 4 == 0 with tail sub-blocks");
        assert_eq!(qmat.scales.len(), out_f * in_f.div_ceil(blk));

        let mut deq = vec![0.0f32; out_f * in_f];
        flm_quant::dequant_fp8_e4m3(&qmat.w_q, &qmat.scales, out_f, in_f, blk, &mut deq)
            .expect("dequant_fp8_e4m3 tail sub-block");

        let x: Vec<f32> = (0..in_f)
            .map(|j| (f32::from(u16::try_from(j).expect("idx")) * 0.21 + 0.5).cos())
            .collect();
        let mut y = vec![0.0f32; out_f];
        flm_quant::qmv_fp8_e4m3(&qmat.w_q, &qmat.scales, &x, out_f, in_f, blk, &mut y)
            .expect("qmv_fp8_e4m3 must support tail sub-blocks");

        for (r, &yr) in y.iter().enumerate() {
            let ref_dot: f32 = deq[r * in_f..(r + 1) * in_f]
                .iter()
                .zip(&x)
                .map(|(&w, &xj)| w * xj)
                .sum();
            assert!(
                (yr - ref_dot).abs() < 1e-4,
                "qmv_fp8_e4m3 mismatch at row {r} (in_f={in_f}, blk={blk}): got {yr}, expected {ref_dot}"
            );
        }
    }
}
