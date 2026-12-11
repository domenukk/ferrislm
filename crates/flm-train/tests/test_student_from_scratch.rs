// verification-level: V5
//! Integration tests for `L74.E.3`: Small Dense Student From Scratch (`docs/design/training_and_quant.md` §5.3).
//!
//! Verifies that:
//! 1. Desktop-class hardware (`>= 8 GiB` budget) is required for admission; mobile (`2 GiB`) and
//!    `RamBudgetClass::BackgroundService` profiles are refused at plan time.
//! 2. Every `StudentInitScheme` (`XavierNormal`, `KaimingNormal`, `ScaledResidual`) initializes
//!    deterministically from `JobSeededRng`.
//! 3. A tiny dense student trains from scratch via `run_pretrain_job`, exports HF-compatible
//!    `config.json` + `model.safetensors`, reloads in `TinyCheckpointModel` unchanged, and quantizes
//!    end-to-end through `quantize_checkpoint` (`L74.B.1`).
#![cfg(test)]

use flm_common::{
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
    resource_plan::{Admission, DEFAULT_QUANTIZE_ROW_BLOCK, RefusalReason},
};
use flm_quant::{
    QuantizationPolicyTable, QuantizeJobRequest, TinyCheckpointModel, quantize_checkpoint,
};
use flm_train::{
    JobSeededRng, PretrainArchPreset, PretrainJobRequest, StudentInitScheme, StudentScratchRequest,
    plan_student_from_scratch, run_pretrain_job,
    student::{OptDataset, OptDatasetConfig},
};

fn desktop_16gb_profile() -> DeviceProfile {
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

fn mobile_2gb_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 2 * 1024 * 1024 * 1024,
            available_budget_bytes: 2 * 1024 * 1024 * 1024,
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

#[test]
fn test_student_from_scratch_trains_exports_reloads_and_quantizes_through_l74_b1() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Verify mobile (< 8 GiB) and background-service profiles are refused at plan time
    let mobile_req = StudentScratchRequest {
        output_dir: dir.path().join("mobile_student"),
        init_scheme: StudentInitScheme::XavierNormal,
        vocab_size: 64,
        hidden_size: 64,
        intermediate_size: 128,
        tie_word_embeddings: false,
        corpus_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
        steps: 4,
        learning_rate: 0.02,
        seed: 42,
        resume_from: None,
        is_background_service: false,
        device_profile: mobile_2gb_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };
    match plan_student_from_scratch(&mobile_req) {
        Admission::Refused { reason, .. } => {
            assert_eq!(reason, RefusalReason::HostMemoryExceeded);
        }
        other @ Admission::Admitted(_) => {
            panic!("expected Admission::Refused on mobile 2 GiB tier, got {other:?}")
        }
    }

    let bg_req = StudentScratchRequest {
        is_background_service: true,
        device_profile: desktop_16gb_profile(),
        ..mobile_req
    };
    let bg_admission = plan_student_from_scratch(&bg_req);
    assert!(!bg_admission.is_admitted());

    // 2. Verify deterministic initialization across all 3 StudentInitScheme variants
    for scheme in [
        StudentInitScheme::XavierNormal,
        StudentInitScheme::KaimingNormal,
        StudentInitScheme::ScaledResidual,
    ] {
        let mut rng_a = JobSeededRng::new(77);
        let mut rng_b = JobSeededRng::new(77);
        let mat_a = scheme.sample_matrix(64, 64, 2, true, &mut rng_a);
        let mat_b = scheme.sample_matrix(64, 64, 2, true, &mut rng_b);
        assert_eq!(mat_a, mat_b);
    }

    // 3. Train tiny dense student via run_pretrain_job, reload in TinyCheckpointModel, and quantize
    let dataset = OptDataset::from_tokens(
        &[2, 5, 9, 12, 2, 5, 9, 12, 2, 5, 9, 12, 2, 5, 9, 12],
        OptDatasetConfig {
            seq_len: 4,
            stride: 2,
            val_split: 0.25,
            seed: 77,
        },
    )
    .expect("build OptDataset");
    let student_dir = dir.path().join("student_export");
    let receipt = run_pretrain_job(&PretrainJobRequest {
        arch: PretrainArchPreset::Nano15m,
        dataset,
        output_path: student_dir,
        vocab_size: 64,
        hidden_size: 64,
        steps: 10,
        learning_rate: 0.02,
        seed: 77,
        plan_only: false,
        device_profile: desktop_16gb_profile(),
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    })
    .expect("desktop student pretraining must succeed");
    assert!(
        receipt.final_loss < receipt.initial_loss,
        "student loss must decrease: initial={}, final={}",
        receipt.initial_loss,
        receipt.final_loss
    );
    assert!(receipt.config_json_path.is_file());
    assert!(receipt.model_safetensors_path.is_file());

    let loaded_student =
        TinyCheckpointModel::load_from_safetensors(&receipt.model_safetensors_path)
            .expect("TinyCheckpointModel must load exported student checkpoint unchanged");
    assert_eq!(loaded_student.vocab_size, 64);
    assert_eq!(loaded_student.hidden_size, 64);
    let greedy_tokens = loaded_student
        .greedy_generate(2_u32, 4)
        .expect("greedy_generate on exported student");
    assert_eq!(greedy_tokens.len(), 4);

    let quant_dst = dir.path().join("student_quantized.safetensors");
    let quant_req = QuantizeJobRequest {
        src_path: receipt.model_safetensors_path,
        dst_path: quant_dst.clone(),
        policy: QuantizationPolicyTable::default(),
        tie_word_embeddings: false,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: false,
        command_line: "flm quantize student".to_owned(),
        device_profile: desktop_16gb_profile(),
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    };
    let quant_receipt =
        quantize_checkpoint(&quant_req).expect("quantize_checkpoint on student must succeed");
    assert!(quant_receipt.verified_tensor_count > 0);

    let reloaded_quant = TinyCheckpointModel::load_from_safetensors(&quant_dst)
        .expect("TinyCheckpointModel must load quantized student");
    assert_eq!(reloaded_quant.vocab_size, 64);
}
