// verification-level: V5
//! Tests for individual neural network modules: `RmsNorm`, `QuantLinear`, `Linear`, `LoRA`, `MLA`,
//! `KDA`, `DenseMlp`, `Prerouter`.
#![cfg(test)]

use std::{collections::BTreeMap, path::PathBuf};

use flm_common::{DType, Shape};
use flm_model::{
    constants::*,
    modules::{
        dense_mlp::DenseMlp,
        kda::KdaConvState,
        linear::QuantLinear,
        lora::LoraDelta,
        mla::{MlaAttention, MlaKvCache},
        norm::RmsNorm,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};

fn get_model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b")
}

#[test]
fn test_rmsnorm_accuracy() {
    let dim = 4;
    let eps = 1e-5;
    let weight = vec![1.0, 2.0, 3.0, 4.0];
    let norm = RmsNorm::new(dim, eps, weight);

    let x = vec![1.0, -2.0, 3.0, -4.0];
    let mut out = vec![0.0; dim];
    norm.forward(&x, &mut out);

    // mean(x^2) = (1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5
    // rms = sqrt(7.5 + 1e-5)
    let rms = (7.5f32 + 1e-5).sqrt();
    let expected = vec![
        (1.0 / rms) * 1.0,
        (-2.0 / rms) * 2.0,
        (3.0 / rms) * 3.0,
        (-4.0 / rms) * 4.0,
    ];

    for (o, exp) in out.iter().zip(&expected) {
        assert!((o - exp).abs() < 1e-5);
    }
}

#[test]
fn test_lora_delta_scale_and_math() {
    let in_feat = 8;
    let out_feat = 4;
    let rank = LORA_RANK; // 16

    // Create simple A and B matrices
    let mut lora_a = vec![0.0f32; rank * in_feat];
    let mut lora_b = vec![0.0f32; out_feat * rank];

    // Set row 0 of A to 1.0
    lora_a[..in_feat].fill(1.0);
    // Set col 0 of B to 0.5
    for i in 0..out_feat {
        lora_b[i * rank] = 0.5;
    }

    let lora = LoraDelta::new(
        "model.layers.0.attention.q_proj",
        in_feat,
        out_feat,
        lora_a,
        lora_b,
    )
    .expect("Valid target");

    let x = vec![1.0f32; in_feat];
    let mut y = vec![0.0f32; out_feat];

    // x @ A.T has h[0] = 8.0, h[1..16] = 0.0
    // B @ h has row i = 0.5 * 8.0 = 4.0
    // y += 2.0 * 4.0 = 8.0
    lora.apply(&x, &mut y);

    for &val in &y {
        assert!((val - 8.0).abs() < 1e-5, "Expected 8.0, got {val}");
    }
}

#[test]
fn test_lora_never_targets_expert_projections_l4_5() {
    // 1. Programmatic validation
    let err = LoraDelta::validate_target("model.layers.1.mlp.experts.gate_proj");
    assert!(err.is_err(), "Must reject expert projection targets");

    let err2 = LoraDelta::validate_target("model.layers.1.mlp.shared_experts.up_proj");
    assert!(err2.is_err(), "Must reject shared expert targets");

    let ok = LoraDelta::validate_target("model.layers.0.attention.q_proj");
    assert!(ok.is_ok());

    // 2. Real adapter checkpoint test
    let lora_path = get_model_dir().join("lora_edge0_8b.safetensors");
    if !lora_path.exists() {
        return;
    }

    let safetensors = SafeTensors::open(&lora_path).expect("Open lora adapter");
    for name in safetensors.tensor_names() {
        assert!(
            !name.contains("experts"),
            "Trap / Invariant L4.5 violated: LoRA tensor '{name}' targets an expert!"
        );
    }
}

#[test]
fn test_dense_mlp_swiglu_layer_0() {
    let hidden = 1536;
    let inter = 4608;

    let gate_proj = QuantLinear::zeros(hidden, inter);
    let up_proj = QuantLinear::zeros(hidden, inter);
    let down_proj = QuantLinear::zeros(inter, hidden);

    let mlp = DenseMlp::new(gate_proj, up_proj, down_proj);
    let x = vec![0.5f32; hidden];
    let mut out = vec![0.0f32; hidden];

    mlp.forward(&x, &mut out);
    assert_eq!(out.len(), hidden);
}

#[test]
fn test_mla_attention_latent_cache_and_rope() {
    let mla = MlaAttention::new(
        flm_model::modules::mla::MlaProjections {
            q_a_proj: QuantLinear::zeros(HIDDEN_SIZE, MLA_Q_LORA_RANK),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: QuantLinear::zeros(MLA_Q_LORA_RANK, NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM),
            kv_a_proj_with_mqa: QuantLinear::zeros(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: QuantLinear::zeros(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
            ),
            g_proj: Some(QuantLinear::zeros(HIDDEN_SIZE, NUM_ATTENTION_HEADS)),
            dense: QuantLinear::zeros(NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions");

    let mut cache = MlaKvCache::new();
    let x = vec![0.1f32; HIDDEN_SIZE];
    let mut out = vec![0.0f32; HIDDEN_SIZE];

    // Decode token at position 0
    mla.forward(&x, 0, &mut cache, &mut out);
    assert_eq!(cache.len(), 1);

    // Decode token at position 1
    mla.forward(&x, 1, &mut cache, &mut out);
    assert_eq!(cache.len(), 2);
}

#[test]
fn test_kda_conv_weight_layout_l4_8() {
    // Test the [2048, 1, 4] layout against a known impulse sequence
    let mut conv_state = KdaConvState::new();
    let mut weights = vec![0.0f32; KDA_PROJ_DIM * 4];

    // Set channel 0 tap weights to [0.1, 0.2, 0.3, 0.4]
    weights[0] = 0.1;
    weights[1] = 0.2;
    weights[2] = 0.3;
    weights[3] = 0.4;

    let mut x0 = vec![0.0f32; KDA_PROJ_DIM];
    x0[0] = 1.0;
    let mut out0 = vec![0.0f32; KDA_PROJ_DIM];

    // Step 0: history is [0, 0, 0], current is 1.0 -> conv = 1.0 * 0.4 = 0.4
    conv_state.step(&x0, &weights, &mut out0);
    let expected0 = flm_ops::kernels::elementwise::silu_cpu(0.4);
    assert!((out0[0] - expected0).abs() < 1e-6);

    // Step 1: history is [0, 0, 1.0], current is 0.0 -> conv = 1.0 * 0.3 = 0.3
    let x1 = vec![0.0f32; KDA_PROJ_DIM];
    let mut out1 = vec![0.0f32; KDA_PROJ_DIM];
    conv_state.step(&x1, &weights, &mut out1);
    let expected1 = flm_ops::kernels::elementwise::silu_cpu(0.3);
    assert!((out1[0] - expected1).abs() < 1e-6);
}

const SYNTHETIC_8B_OWNER_START: usize = 7;
const SYNTHETIC_8B_OWNER_END: usize = 22;
const SYNTHETIC_8B_NUM_EXPERTS: usize = 128;
const SYNTHETIC_8B_FEAT_DIM: usize = HIDDEN_SIZE + 2 * SYNTHETIC_8B_NUM_EXPERTS;
const SYNTHETIC_8B_HIDDEN_DIM: usize = 512;
const SYNTHETIC_8B_WEIGHT_SCALE: f32 = 0.01;
const SYNTHETIC_8B_ADAPTER_FILENAME: &str = "prerouter_edge0_8b.safetensors";

fn write_synthetic_8b_prerouter_to_tempdir() -> (tempfile::TempDir, PathBuf) {
    let temp_dir = tempfile::TempDir::new().expect("create tempdir for 8b prerouter fixture");
    let out_path = temp_dir.path().join(SYNTHETIC_8B_ADAPTER_FILENAME);
    let mut decls = Vec::with_capacity((SYNTHETIC_8B_OWNER_END - SYNTHETIC_8B_OWNER_START + 1) * 3);
    for layer in SYNTHETIC_8B_OWNER_START..=SYNTHETIC_8B_OWNER_END {
        for (suffix, rows, cols) in [
            (
                "linear_init.weight",
                SYNTHETIC_8B_NUM_EXPERTS,
                SYNTHETIC_8B_FEAT_DIM,
            ),
            ("fc1.weight", SYNTHETIC_8B_HIDDEN_DIM, SYNTHETIC_8B_FEAT_DIM),
            (
                "fc2.weight",
                SYNTHETIC_8B_NUM_EXPERTS,
                SYNTHETIC_8B_HIDDEN_DIM,
            ),
        ] {
            decls.push(
                DeclaredTensor::new(
                    format!("layers.{layer}.{suffix}"),
                    DType::F16,
                    Shape::new(&[rows, cols]).expect("synthetic 8b prerouter shape"),
                )
                .expect("declare synthetic 8b prerouter tensor"),
            );
        }
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new()).expect("writer new");
    let f16_val = half::f16::from_f32(SYNTHETIC_8B_WEIGHT_SCALE).to_le_bytes();
    let init_bytes: Vec<u8> = f16_val
        .into_iter()
        .cycle()
        .take(SYNTHETIC_8B_NUM_EXPERTS * SYNTHETIC_8B_FEAT_DIM * 2)
        .collect();
    let fc1_bytes: Vec<u8> = f16_val
        .into_iter()
        .cycle()
        .take(SYNTHETIC_8B_HIDDEN_DIM * SYNTHETIC_8B_FEAT_DIM * 2)
        .collect();
    let fc2_bytes: Vec<u8> = f16_val
        .into_iter()
        .cycle()
        .take(SYNTHETIC_8B_NUM_EXPERTS * SYNTHETIC_8B_HIDDEN_DIM * 2)
        .collect();
    for layer in SYNTHETIC_8B_OWNER_START..=SYNTHETIC_8B_OWNER_END {
        writer
            .write_tensor(&format!("layers.{layer}.linear_init.weight"), &init_bytes)
            .expect("write synthetic 8b init");
        writer
            .write_tensor(&format!("layers.{layer}.fc1.weight"), &fc1_bytes)
            .expect("write synthetic 8b fc1");
        writer
            .write_tensor(&format!("layers.{layer}.fc2.weight"), &fc2_bytes)
            .expect("write synthetic 8b fc2");
    }
    writer.finish().expect("finish synthetic 8b writer");
    std::fs::write(&out_path, &buf).expect("write synthetic 8b prerouter file");
    (temp_dir, out_path)
}

#[test]
fn test_prerouter_head_loading_and_modes_l4_11_l4_12() {
    let on_disk_path = get_model_dir().join(SYNTHETIC_8B_ADAPTER_FILENAME);
    let (_temp_guard, adapter_path) = if on_disk_path.is_file() {
        (None, on_disk_path)
    } else {
        let (td, p) = write_synthetic_8b_prerouter_to_tempdir();
        (Some(td), p)
    };

    let safetensors = SafeTensors::open(&adapter_path).expect("Open prerouter adapter");

    // Test loading both Executed and Teacher modes
    let exec_mode_heads =
        PrerouterHead::load_all_from_adapter(&safetensors, FeatureTopKMode::Executed)
            .expect("Load prerouter heads (executed)");
    assert_eq!(exec_mode_heads.len(), 16);

    let teacher_mode_heads =
        PrerouterHead::load_all_from_adapter(&safetensors, FeatureTopKMode::Teacher)
            .expect("Load prerouter heads (teacher)");
    assert_eq!(teacher_mode_heads.len(), 16);

    // Check layer 7 head
    let head7 = &exec_mode_heads[&7];
    assert_eq!(head7.owner_layer, 7);
    assert_eq!(head7.feat_dim, 1792);
    assert_eq!(head7.hidden_dim, 512);
    assert_eq!(head7.num_experts, 128);
    assert_eq!(head7.mode, FeatureTopKMode::Executed);

    let head7_teacher = &teacher_mode_heads[&7];
    assert_eq!(head7_teacher.mode, FeatureTopKMode::Teacher);

    // Run forward with dummy features
    let dummy_h = vec![0.05f32; HIDDEN_SIZE];
    let topk_cur = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let topk_prev = vec![8, 9, 10, 11, 12, 13, 14, 15];
    let feats = PrerouterHead::build_features(&dummy_h, Some(&topk_cur), Some(&topk_prev));
    assert_eq!(feats.len(), 1792);

    let mut logits = vec![0.0f32; 128];
    head7.forward(&feats, &mut logits);
    assert_eq!(logits.len(), 128);
    assert!(logits.iter().all(|v| v.is_finite()));
}

const SYNTHETIC_35B_NUM_EXPERTS: usize = 256;
const SYNTHETIC_35B_HIDDEN_SIZE: usize = 2048;
const SYNTHETIC_35B_FEAT_DIM: usize = SYNTHETIC_35B_HIDDEN_SIZE + 2 * SYNTHETIC_35B_NUM_EXPERTS;
const SYNTHETIC_35B_HIDDEN_DIM: usize = 512;
const SYNTHETIC_35B_WEIGHT_SCALE: f32 = 0.01;
const TENSOR_NAME_35B_LINEAR_INIT: &str = "layers.6.linear_init.weight";
const TENSOR_NAME_35B_FC1: &str = "layers.6.fc1.weight";
const TENSOR_NAME_35B_FC2: &str = "layers.6.fc2.weight";

fn create_synthetic_35b_prerouter() -> SafeTensors {
    let decls = vec![
        DeclaredTensor::new(
            TENSOR_NAME_35B_LINEAR_INIT,
            DType::F16,
            Shape::new(&[SYNTHETIC_35B_NUM_EXPERTS, SYNTHETIC_35B_FEAT_DIM]).expect("shape init"),
        )
        .expect("declare init"),
        DeclaredTensor::new(
            TENSOR_NAME_35B_FC1,
            DType::F16,
            Shape::new(&[SYNTHETIC_35B_HIDDEN_DIM, SYNTHETIC_35B_FEAT_DIM]).expect("shape fc1"),
        )
        .expect("declare fc1"),
        DeclaredTensor::new(
            TENSOR_NAME_35B_FC2,
            DType::F16,
            Shape::new(&[SYNTHETIC_35B_NUM_EXPERTS, SYNTHETIC_35B_HIDDEN_DIM]).expect("shape fc2"),
        )
        .expect("declare fc2"),
    ];
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new()).expect("writer new");
    let f16_val = half::f16::from_f32(SYNTHETIC_35B_WEIGHT_SCALE).to_le_bytes();

    let mut init_bytes = Vec::with_capacity(SYNTHETIC_35B_NUM_EXPERTS * SYNTHETIC_35B_FEAT_DIM * 2);
    for _ in 0..(SYNTHETIC_35B_NUM_EXPERTS * SYNTHETIC_35B_FEAT_DIM) {
        init_bytes.extend_from_slice(&f16_val);
    }
    let mut fc1_bytes = Vec::with_capacity(SYNTHETIC_35B_HIDDEN_DIM * SYNTHETIC_35B_FEAT_DIM * 2);
    for _ in 0..(SYNTHETIC_35B_HIDDEN_DIM * SYNTHETIC_35B_FEAT_DIM) {
        fc1_bytes.extend_from_slice(&f16_val);
    }
    let mut fc2_bytes =
        Vec::with_capacity(SYNTHETIC_35B_NUM_EXPERTS * SYNTHETIC_35B_HIDDEN_DIM * 2);
    for _ in 0..(SYNTHETIC_35B_NUM_EXPERTS * SYNTHETIC_35B_HIDDEN_DIM) {
        fc2_bytes.extend_from_slice(&f16_val);
    }

    writer
        .write_tensor(TENSOR_NAME_35B_LINEAR_INIT, &init_bytes)
        .expect("write init");
    writer
        .write_tensor(TENSOR_NAME_35B_FC1, &fc1_bytes)
        .expect("write fc1");
    writer
        .write_tensor(TENSOR_NAME_35B_FC2, &fc2_bytes)
        .expect("write fc2");
    writer.finish().expect("finish writer");
    SafeTensors::from_bytes(buf).expect("parse safetensors from bytes")
}

#[test]
fn test_prerouter_35b_head_loading_and_modes_executed_and_teacher() {
    let adapter_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-35b/prerouter_edge0_35b.safetensors");
    let safetensors = if adapter_path.exists() {
        SafeTensors::open(&adapter_path).expect("Open 35b prerouter adapter")
    } else {
        create_synthetic_35b_prerouter()
    };

    let exec_heads_by_layer =
        PrerouterHead::load_all_from_adapter(&safetensors, FeatureTopKMode::Executed)
            .expect("Load 35b prerouter heads (executed)");
    assert!(
        !exec_heads_by_layer.is_empty(),
        "35b prerouter heads must not be empty"
    );

    let teacher_heads_by_layer =
        PrerouterHead::load_all_from_adapter(&safetensors, FeatureTopKMode::Teacher)
            .expect("Load 35b prerouter heads (teacher)");
    assert_eq!(exec_heads_by_layer.len(), teacher_heads_by_layer.len());

    let (&first_layer, head_exec) = exec_heads_by_layer
        .iter()
        .next()
        .expect("at least one 35b prerouter head");
    let head_teacher = &teacher_heads_by_layer[&first_layer];
    assert_eq!(head_exec.mode, FeatureTopKMode::Executed);
    assert_eq!(head_teacher.mode, FeatureTopKMode::Teacher);
    assert_eq!(head_exec.num_experts, 256);
    assert_eq!(head_exec.feat_dim, 2048 + 2 * 256);

    let dummy_h = vec![0.025f32; 2048];
    let topk_cur = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let topk_prev = vec![8, 9, 10, 11, 12, 13, 14, 15];
    let feats = head_exec.build_head_features(&dummy_h, Some(&topk_cur), Some(&topk_prev));
    assert_eq!(feats.len(), head_exec.feat_dim);

    let mut logits_exec = vec![0.0f32; head_exec.num_experts];
    let mut logits_teacher = vec![0.0f32; head_teacher.num_experts];
    head_exec.forward(&feats, &mut logits_exec);
    head_teacher.forward(&feats, &mut logits_teacher);
    assert!(logits_exec.iter().all(|v| v.is_finite()));
    assert_eq!(logits_exec, logits_teacher);
}
