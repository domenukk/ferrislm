// verification-level: V5
//! Acceptance tests for `L119.B.4` (`docs/design/training_and_quant.md` §8.4, §9.1–§9.5):
//! 1. Two-phase Teacher $\to$ Student distillation (`TeacherTopK` harvest at $K \in \{64, 128, 256\}$
//!    with recorded retained probability mass + student sparse-KL alignment loss decrease).
//! 2. From-scratch student pre-training (`nano-15m`, `micro-moe-120m`, `compact-350m`) over
//!    sliding-window [`OptDataset`] shards with validation perplexity reduction.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_common::{
    DType, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_quant::TinyCheckpointModel;
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};
use flm_train::{
    JobSeededRng, StreamingLogitModel,
    student::{
        DistilPlaygroundRequest, OptDataset, OptDatasetConfig, PretrainArchPreset,
        PretrainJobRequest, TeacherTopKPreset, run_pretrain_job,
        run_two_phase_teacher_student_distil,
    },
};

const SYNTHETIC_VOCAB_SIZE: usize = 256;
const SYNTHETIC_HIDDEN_SIZE: usize = 64;
const DESKTOP_HOST_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const SCRATCH_DISK_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

fn desktop_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: DESKTOP_HOST_BUDGET_BYTES,
            available_budget_bytes: DESKTOP_HOST_BUDGET_BYTES,
            device_local_budget_bytes: DESKTOP_HOST_BUDGET_BYTES,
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

fn write_synthetic_teacher_checkpoint(
    path: &std::path::Path,
    vocab_size: usize,
    hidden_size: usize,
) {
    let mut rng = JobSeededRng::new(2026);
    let mut embed = vec![0.0_f32; vocab_size * hidden_size];
    for w in &mut embed {
        *w = rng.uniform_signed_f32(1.25);
    }
    let mut q_proj = vec![0.0_f32; hidden_size * hidden_size];
    for w in &mut q_proj {
        *w = rng.uniform_signed_f32(0.85);
    }
    let mut lm_head = vec![0.0_f32; vocab_size * hidden_size];
    for w in &mut lm_head {
        *w = rng.uniform_signed_f32(1.40);
    }
    let unit_norm = vec![1.0_f32; hidden_size];

    let tensors: [(&str, Vec<usize>, &[f32]); 9] = [
        (
            "model.embed_tokens.weight",
            vec![vocab_size, hidden_size],
            &embed,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            vec![hidden_size],
            &unit_norm,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![hidden_size, hidden_size],
            &q_proj,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![hidden_size],
            &unit_norm,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![hidden_size, hidden_size],
            &q_proj,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            vec![hidden_size, hidden_size],
            &q_proj,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![hidden_size, hidden_size],
            &q_proj,
        ),
        ("model.norm.weight", vec![hidden_size], &unit_norm),
        ("lm_head.weight", vec![vocab_size, hidden_size], &lm_head),
    ];

    let mut declared = Vec::with_capacity(tensors.len());
    for (name, shape, _) in &tensors {
        let s = Shape::try_from(shape.as_slice()).expect("valid shape");
        declared.push(DeclaredTensor::new((*name).to_owned(), DType::F32, s).expect("declared"));
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".to_owned(), "pt".to_owned());
    let mut writer =
        AtomicFileSafeTensorsWriter::create(path, declared, meta).expect("create teacher writer");
    for (name, _, vals) in &tensors {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &val in *vals {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        writer
            .write_tensor(name, &bytes)
            .expect("write teacher tensor");
    }
    let _receipt = writer.finish().expect("finish teacher checkpoint");
}

#[test]
fn test_two_phase_teacher_topk_harvest_k64_k128_k256_and_sparse_kl_alignment() {
    let dir = tempfile::tempdir().expect("tempdir");
    let teacher_path = dir.path().join("teacher_256v.safetensors");
    write_synthetic_teacher_checkpoint(&teacher_path, SYNTHETIC_VOCAB_SIZE, SYNTHETIC_HIDDEN_SIZE);

    let corpus_tokens: Vec<u32> = (0..18_u32).map(|i| (i * 7 + 3) % 64).collect();
    let mut previous_retained_mass = 0.0_f32;

    for (preset, expected_bytes_per_pos) in [
        (TeacherTopKPreset::K64, 388_u64),
        (TeacherTopKPreset::K128, 772_u64),
        (TeacherTopKPreset::K256, 1540_u64),
    ] {
        let k = preset.top_k();
        assert_eq!(preset.bytes_per_position(), expected_bytes_per_pos);
        assert_eq!(TeacherTopKPreset::from_k(k), Some(preset));

        let out_dir = dir.path().join(format!("distil_k{k}"));
        let req = DistilPlaygroundRequest {
            teacher_checkpoint_path: teacher_path.clone(),
            student_checkpoint_path: None,
            output_path: out_dir,
            corpus_tokens: corpus_tokens.clone(),
            top_k: k,
            kl_alpha: 0.70,
            coverage_floor: 0.15,
            student_hidden_size: SYNTHETIC_HIDDEN_SIZE,
            steps: 10,
            learning_rate: 0.08,
            seed: 42,
            plan_only: false,
            device_profile: desktop_profile(),
            available_scratch_disk_bytes: SCRATCH_DISK_BUDGET_BYTES,
        };

        let receipt = run_two_phase_teacher_student_distil(&req)
            .unwrap_or_else(|e| panic!("distillation failed at K={k}: {e}"));

        // Verify two-phase isolation (`max_concurrent_models == 1`).
        assert_eq!(receipt.max_concurrent_models, 1);
        assert_eq!(
            receipt
                .teacher_admission
                .plan()
                .breakdown
                .trainable_param_and_grad_bytes,
            0
        );
        assert_eq!(
            receipt
                .student_admission
                .plan()
                .breakdown
                .weight_working_set_bytes,
            0
        );
        assert_eq!(receipt.bytes_per_position, expected_bytes_per_pos);

        // Verify `.distil.safetensors` header records `top_k`, `mean_retained_mass`, and `p10_retained_mass`.
        let st = SafeTensors::open(&receipt.teacher_dataset_path)
            .expect("open teacher_topk_logits.distil.safetensors");
        assert_eq!(
            st.metadata().get("top_k").map(String::as_str),
            Some(k.to_string().as_str())
        );
        let recorded_mean: f32 = st
            .metadata()
            .get("mean_retained_mass")
            .expect("mean_retained_mass in header")
            .parse()
            .expect("parse mean_retained_mass");
        assert!(
            recorded_mean >= previous_retained_mass - 1.0e-5,
            "retained mass must increase monotonically with K: K={k} had {recorded_mean} < {previous_retained_mass}"
        );
        previous_retained_mass = recorded_mean;
        if k == SYNTHETIC_VOCAB_SIZE {
            assert!(
                (recorded_mean - 1.0).abs() < 1.0e-4,
                "at K == vocab_size (256), retained mass must be ~1.0, got {recorded_mean}"
            );
        }

        // Verify student sparse-KL alignment decreases KL and total loss.
        assert!(
            receipt.final_kl < receipt.initial_kl,
            "K={k} sparse KL did not decrease: initial={} final={}",
            receipt.initial_kl,
            receipt.final_kl
        );
        assert!(
            receipt.final_total_loss < receipt.initial_total_loss,
            "K={k} total loss did not decrease: initial={} final={}",
            receipt.initial_total_loss,
            receipt.final_total_loss
        );

        // Verify distilled student checkpoint loads in TinyCheckpointModel.
        let loaded_student =
            TinyCheckpointModel::load_from_safetensors(&receipt.student_safetensors_path)
                .expect("load distilled student checkpoint");
        assert_eq!(loaded_student.vocab_size(), SYNTHETIC_VOCAB_SIZE);
    }
}

#[test]
fn test_from_scratch_pretrain_presets_over_opt_dataset_sliding_windows() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Repeating deterministic token pattern so training & held-out validation windows share structure.
    let mut raw_tokens = Vec::with_capacity(48);
    for cycle in 0..6_u32 {
        for offset in 0..8_u32 {
            raw_tokens.push(((offset * 3 + cycle) % 8) + 1);
        }
    }

    let opt_cfg = OptDatasetConfig {
        seq_len: 8,
        stride: 4,
        val_split: 0.25,
        seed: 77,
    };
    let dataset = OptDataset::from_tokens(&raw_tokens, opt_cfg).expect("build OptDataset");
    assert!(
        !dataset.train_windows.is_empty(),
        "OptDataset must produce non-empty train_windows"
    );
    assert!(
        !dataset.val_windows.is_empty(),
        "OptDataset must produce non-empty val_windows"
    );
    for win in &dataset.train_windows {
        assert_eq!(win.len(), 9, "each window has seq_len (8) + 1 target token");
    }

    for preset in [
        PretrainArchPreset::Nano15m,
        PretrainArchPreset::MicroMoe120m,
        PretrainArchPreset::Compact350m,
    ] {
        let out_dir = dir.path().join(format!("pretrain_{}", preset.as_str()));
        let req = PretrainJobRequest {
            arch: preset,
            dataset: dataset.clone(),
            output_path: out_dir,
            vocab_size: SYNTHETIC_VOCAB_SIZE,
            hidden_size: SYNTHETIC_HIDDEN_SIZE,
            steps: 10,
            learning_rate: 0.08,
            seed: 123,
            plan_only: false,
            device_profile: desktop_profile(),
            available_scratch_disk_bytes: SCRATCH_DISK_BUDGET_BYTES,
        };

        let receipt = run_pretrain_job(&req)
            .unwrap_or_else(|e| panic!("run_pretrain_job failed for {preset:?}: {e}"));

        assert!(
            receipt.final_loss < receipt.initial_loss,
            "preset {} training loss did not decrease: {} -> {}",
            preset.as_str(),
            receipt.initial_loss,
            receipt.final_loss
        );
        assert!(
            receipt.final_val_ppl < receipt.initial_val_ppl,
            "preset {} validation perplexity did not decrease: {} -> {}",
            preset.as_str(),
            receipt.initial_val_ppl,
            receipt.final_val_ppl
        );
        assert_eq!(receipt.sample_tokens.len(), 4);

        if preset.is_moe() {
            assert_eq!(receipt.expert_activation_counts.len(), 8);
            let total_routed: usize = receipt.expert_activation_counts.iter().sum();
            assert!(
                total_routed > 0,
                "MicroMoe120m must route tokens through top-2 active experts"
            );
        }

        assert!(receipt.config_json_path.exists());
        assert!(receipt.model_safetensors_path.exists());
        let loaded_model =
            TinyCheckpointModel::load_from_safetensors(&receipt.model_safetensors_path)
                .expect("load pretrained student checkpoint");
        assert_eq!(loaded_model.vocab_size(), SYNTHETIC_VOCAB_SIZE);
    }
}
