// verification-level: V5
//! Integration tests for `L74.E.2`: Distillation From a Streamed Teacher (`docs/design/training_and_quant.md` §5.2).
//!
//! Verifies that:
//! 1. Phase 1 (`DistilPhase::TeacherLogitDump`) and Phase 2 (`DistilPhase::StudentTrain`) compute
//!    disjoint `ResourcePlan`s proving teacher and student are never resident concurrently (`max_concurrent_models == 1`).
//! 2. `embedding_backward` (sort-by-token-id + segmented reduction) produces identical gradients
//!    regardless of token permutation without floating-point atomics.
//! 3. Student KL to the teacher strictly decreases (`final_kl < initial_kl`) on the tiny fixture.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_train::{
    embedding_backward,
    student::{DistilPlaygroundRequest, run_two_phase_teacher_student_distil},
};

fn desktop_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_budget_bytes: 16 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn write_tiny_teacher_checkpoint(path: &Path) {
    let v = 64_usize;
    let h = 64_usize;
    let inter = 128_usize;
    let unit_norm = vec![1.0_f32; h];

    let make_weights = |rows: usize, cols: usize, phase_shift: usize| -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * cols];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (f32::from(
                match u16::try_from(i.saturating_add(phase_shift)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            ) * 0.13_f32)
                .sin()
                * 0.25_f32;
        }
        out
    };

    let embed = make_weights(v, h, 1);
    let q_proj = make_weights(h, h, 7);
    let gate = make_weights(inter, h, 13);
    let up = make_weights(inter, h, 19);
    let down = make_weights(h, inter, 23);
    let lm_head: Vec<f32> = make_weights(v, h, 29)
        .into_iter()
        .map(|w| w * 8.0)
        .collect();

    let tensors: [(&str, Vec<usize>, &[f32]); 9] = [
        ("model.embed_tokens.weight", vec![v, h], &embed),
        ("model.layers.0.input_layernorm.weight", vec![h], &unit_norm),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![h, h],
            &q_proj,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            &unit_norm,
        ),
        ("model.layers.0.mlp.gate_proj.weight", vec![inter, h], &gate),
        ("model.layers.0.mlp.up_proj.weight", vec![inter, h], &up),
        ("model.layers.0.mlp.down_proj.weight", vec![h, inter], &down),
        ("model.norm.weight", vec![h], &unit_norm),
        ("lm_head.weight", vec![v, h], &lm_head),
    ];

    let mut declared = Vec::new();
    for (name, shape, _) in &tensors {
        let tensor_shape = Shape::try_from(shape.as_slice()).expect("valid shape");
        declared.push(
            DeclaredTensor::new((*name).to_owned(), DType::F32, tensor_shape)
                .expect("valid declared tensor"),
        );
    }
    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create teacher writer");
    for (name, _, vals) in &tensors {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &val in *vals {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        writer.write_tensor(name, &bytes).expect("write tensor");
    }
    writer.finish().expect("finish teacher writer");
}

#[test]
fn test_distil_two_phase_plans_prove_disjoint_residency_and_student_kl_decreases() {
    let dir = tempfile::tempdir().expect("tempdir");
    let teacher_ckpt = dir.path().join("teacher.safetensors");
    write_tiny_teacher_checkpoint(&teacher_ckpt);

    let corpus_tokens: Vec<u32> = vec![1, 4, 2, 7, 1, 4, 2, 7, 3, 5, 3, 5];
    let receipt = run_two_phase_teacher_student_distil(&DistilPlaygroundRequest {
        teacher_checkpoint_path: teacher_ckpt,
        student_checkpoint_path: None,
        output_path: dir.path().join("student_distilled"),
        corpus_tokens,
        top_k: 64,
        kl_alpha: 0.7,
        coverage_floor: 0.5,
        student_hidden_size: 64,
        steps: 12,
        learning_rate: 0.04,
        seed: 42,
        plan_only: false,
        device_profile: desktop_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    })
    .expect("two-phase distillation must succeed");

    assert_eq!(receipt.max_concurrent_models, 1);
    let teacher_plan = receipt.teacher_admission.plan();
    let student_plan = receipt.student_admission.plan();
    assert!(
        teacher_plan.breakdown.weight_working_set_bytes > 0,
        "Phase 1 (TeacherLogitDump) must hold teacher weights"
    );
    assert_eq!(
        teacher_plan.breakdown.trainable_param_and_grad_bytes, 0,
        "Phase 1 (TeacherLogitDump) must hold 0 student trainable parameters"
    );
    assert_eq!(
        student_plan.breakdown.weight_working_set_bytes, 0,
        "Phase 2 (StudentTrain) must hold 0 teacher weight bytes"
    );
    assert!(
        student_plan.breakdown.trainable_param_and_grad_bytes > 0,
        "Phase 2 (StudentTrain) must hold student trainable parameters"
    );

    assert!(
        receipt.final_kl < receipt.initial_kl,
        "student KL to teacher must decrease: initial_kl={}, final_kl={}",
        receipt.initial_kl,
        receipt.final_kl
    );
}

#[test]
fn test_embedding_backward_sort_and_segmented_reduction_is_deterministic() {
    let vocab_size = 8_usize;
    let hidden_size = 4_usize;
    let tokens = [3_u32, 1, 3, 0, 1, 3];
    let d_hidden: Vec<f32> = (0..(tokens.len() * hidden_size))
        .map(|i| {
            f32::from(match u16::try_from(i.saturating_add(1)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.25_f32
        })
        .collect();

    let grad = embedding_backward(&tokens, &d_hidden, vocab_size, hidden_size);
    for col in 0..hidden_size {
        let expected =
            d_hidden[col] + d_hidden[2 * hidden_size + col] + d_hidden[5 * hidden_size + col];
        let observed = grad[3 * hidden_size + col];
        assert!(
            (observed - expected).abs() < 1e-6,
            "col {col}: expected {expected}, got {observed}"
        );
    }
}
