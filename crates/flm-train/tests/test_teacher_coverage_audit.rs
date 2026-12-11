// verification-level: V5
//! Acceptance tests for `L82.C` (Audited Teacher Coverage, `coverage_floor` enforcement,
//! mixed-$k$ refusal, and $\text{positions} \times (6k + 4)$ `scratch_disk_bytes` term)
//! and `L82.D` (async `enqueue_read` / `poll_read` step readback).
#![cfg(test)]

use flm_common::{
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, DEFAULT_JOB_HEADROOM_BYTES, DistilJobParams, DistilPhase,
    },
};
use flm_quant::TinyCheckpointModel;
use flm_safetensors::SafeTensors;
use flm_train::{
    DEFAULT_TEACHER_TOP_K, TeacherLogitDataset, TeacherPositionRecord, compute_retained_mass_stats,
    plan_distil_job_with_scratch_term, run_teacher_logit_dump_with_coverage_floor,
    teacher_scratch_disk_bytes,
};

#[test]
fn test_coverage_statistics_written_and_exact_on_known_distribution() {
    assert_eq!(DEFAULT_TEACHER_TOP_K, 128);

    let temp = tempfile::tempdir().expect("create tempdir");
    let ds_path = temp.path().join("known_coverage.safetensors");

    let records = vec![
        TeacherPositionRecord {
            target_token_id: 1,
            topk_indices: vec![1, 2, 3, 4],
            topk_logits: vec![2.0, 1.5, 1.0, 0.5],
            tail_mass: 0.40,
        },
        TeacherPositionRecord {
            target_token_id: 2,
            topk_indices: vec![2, 3, 4, 5],
            topk_logits: vec![2.2, 1.4, 0.9, 0.4],
            tail_mass: 0.30,
        },
        TeacherPositionRecord {
            target_token_id: 3,
            topk_indices: vec![3, 4, 5, 6],
            topk_logits: vec![2.5, 1.3, 0.8, 0.3],
            tail_mass: 0.20,
        },
        TeacherPositionRecord {
            target_token_id: 4,
            topk_indices: vec![4, 5, 6, 7],
            topk_logits: vec![3.0, 1.2, 0.7, 0.2],
            tail_mass: 0.10,
        },
        TeacherPositionRecord {
            target_token_id: 5,
            topk_indices: vec![5, 6, 7, 8],
            topk_logits: vec![4.0, 1.1, 0.6, 0.1],
            tail_mass: 0.00,
        },
    ];
    let retained: Vec<f32> = records.iter().map(|r| 1.0 - r.tail_mass).collect();
    let (mean, p10, min_val) = compute_retained_mass_stats(&retained);
    assert!((mean - 0.80).abs() < 1e-6);
    assert!((p10 - 0.64).abs() < 1e-6);
    assert!((min_val - 0.60).abs() < 1e-6);

    let ds = TeacherLogitDataset {
        vocab_size: 32,
        top_k: 4,
        records,
        mean_retained_mass: mean,
        p10_retained_mass: p10,
    };
    let _receipt = ds
        .write_to_safetensors(&ds_path)
        .expect("write known dataset");

    let st = SafeTensors::open(&ds_path).expect("open safetensors");
    let meta_mean: f32 = st
        .metadata()
        .get("mean_retained_mass")
        .expect("mean_retained_mass in metadata")
        .parse()
        .expect("parse mean_retained_mass");
    let meta_p10: f32 = st
        .metadata()
        .get("p10_retained_mass")
        .expect("p10_retained_mass in metadata")
        .parse()
        .expect("parse p10_retained_mass");
    assert!((meta_mean - 0.80).abs() < 1e-5);
    assert!((meta_p10 - 0.64).abs() < 1e-5);

    let reloaded =
        TeacherLogitDataset::load_from_safetensors(&ds_path).expect("reload safetensors");
    assert!((reloaded.mean_retained_mass - 0.80).abs() < 1e-5);
    assert!((reloaded.p10_retained_mass - 0.64).abs() < 1e-5);
}

#[test]
fn test_below_floor_teacher_run_fails_naming_larger_k() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let teacher_path = temp.path().join("teacher.safetensors");
    let out_ds_path = temp.path().join("teacher_dump.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&teacher_path, 32, 64, 128, 777)
        .expect("write teacher checkpoint");

    let corpus: [u32; 8] = [0, 3, 7, 11, 15, 19, 23, 27];

    let err =
        run_teacher_logit_dump_with_coverage_floor(&teacher_path, &corpus, 2, 0.90, &out_ds_path)
            .expect_err("top_k=2 must fail coverage_floor=0.90");

    let required_k = match err {
        flm_train::JobError::CoverageFloorViolated {
            achieved_coverage,
            min_coverage_floor,
            current_k,
            suggested_k,
        } => {
            assert!(achieved_coverage < min_coverage_floor);
            assert_eq!(current_k, 2);
            assert!(
                suggested_k > 2 && suggested_k <= 32,
                "suggested_k ({suggested_k}) must be strictly greater than failing top_k=2"
            );
            suggested_k
        }
        other => panic!("expected JobError::CoverageFloorViolated, got: {other:?}"),
    };

    let (_ds, _w_receipt, audit) = run_teacher_logit_dump_with_coverage_floor(
        &teacher_path,
        &corpus,
        required_k,
        0.90,
        &out_ds_path,
    )
    .expect("running with required_k named by audit must pass");
    assert!(audit.mean_retained_mass >= 0.90);
    assert!(audit.p10_retained_mass >= 0.90);
}

#[test]
fn test_mixed_k_datasets_cannot_be_mixed() {
    let ds_k8 = TeacherLogitDataset {
        vocab_size: 32,
        top_k: 8,
        records: vec![TeacherPositionRecord {
            target_token_id: 1,
            topk_indices: vec![0; 8],
            topk_logits: vec![1.0; 8],
            tail_mass: 0.05,
        }],
        mean_retained_mass: 0.95,
        p10_retained_mass: 0.95,
    };
    let ds_k16 = TeacherLogitDataset {
        vocab_size: 32,
        top_k: 16,
        records: vec![TeacherPositionRecord {
            target_token_id: 2,
            topk_indices: vec![0; 16],
            topk_logits: vec![1.0; 16],
            tail_mass: 0.01,
        }],
        mean_retained_mass: 0.99,
        p10_retained_mass: 0.99,
    };

    let merged_ok = TeacherLogitDataset::merge_compatible(&[ds_k8.clone(), ds_k8.clone()], Some(8))
        .expect("compatible shards with top_k=8 must merge");
    assert_eq!(merged_ok.top_k, 8);
    assert_eq!(merged_ok.records.len(), 2);

    let mixed_err = TeacherLogitDataset::merge_compatible(&[ds_k8.clone(), ds_k16], None)
        .expect_err("mixing top_k=8 and top_k=16 datasets must fail");
    assert!(matches!(
        mixed_err,
        flm_train::JobError::MixedTopKDatasets {
            expected_k: 8,
            actual_k: 16,
            ..
        }
    ));

    let mismatch_err = TeacherLogitDataset::merge_compatible(&[ds_k8], Some(16))
        .expect_err("dataset with header top_k=8 must be refused when student expects top_k=16");
    assert!(matches!(
        mismatch_err,
        flm_train::JobError::MixedTopKDatasets {
            expected_k: 16,
            actual_k: 8,
            ..
        }
    ));
}

#[test]
fn test_plan_scratch_term_matches_bytes_written() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let teacher_path = temp.path().join("teacher_scratch.safetensors");
    let ds_path = temp.path().join("dump_scratch.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&teacher_path, 32, 64, 128, 1234)
        .expect("write teacher");

    let corpus: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let top_k = 8usize;
    let positions = (corpus.len() - 1) as u64;
    let expected_scratch = teacher_scratch_disk_bytes(positions, top_k);
    assert_eq!(expected_scratch, 10 * (6 * 8 + 4));

    let header = ArchiveHeaderSummary {
        header_bytes: 4096,
        tensor_count: 9,
        total_tensor_bytes: 65_536,
        non_expert_tensor_bytes: 65_536,
        expert_tensor_bytes: 0,
        largest_tensor_bytes: 16_384,
        largest_row_block_bytes: 4096,
        inferred_vocab_size: 32,
        inferred_hidden_size: 64,
        inferred_num_layers: 1,
    };
    let params = DistilJobParams {
        phase: DistilPhase::TeacherLogitDump,
        student_param_count: 8192,
        student_layers: 1,
        student_hidden_size: 64,
        max_seq_len: corpus.len(),
        top_k,
        corpus_tokens: corpus.len() as u64,
    };

    let dev_profile = DeviceProfile {
        memory: flm_common::MemoryProfile {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_budget_bytes: 8 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 8 * 1024 * 1024 * 1024,
            pressure: flm_common::MemoryPressure::Normal,
            architecture: flm_common::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: flm_common::StorageProfile::default(),
        compute: flm_common::ComputeProfile::default(),
        limits: flm_common::DeviceLimits::default(),
        thermal: flm_common::ThermalProfile::default(),
    };

    let admission = plan_distil_job_with_scratch_term(
        &header,
        &params,
        &dev_profile,
        1024 * 1024,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    let Admission::Admitted(plan) = admission else {
        panic!("expected Admitted plan, got {admission:?}");
    };
    assert_eq!(plan.scratch_disk_bytes, expected_scratch);
    assert_eq!(plan.breakdown.scratch_disk_bytes, expected_scratch);

    let (ds, _receipt, _audit) =
        run_teacher_logit_dump_with_coverage_floor(&teacher_path, &corpus, top_k, 0.0, &ds_path)
            .expect("dump teacher logits");
    assert_eq!(ds.scratch_disk_bytes(), plan.scratch_disk_bytes);

    let st = SafeTensors::open(&ds_path).expect("open written safetensors");
    let target_len = st
        .tensor_bytes("target_token_ids")
        .expect("target_token_ids")
        .len();
    let idx_len = st.tensor_bytes("topk_indices").expect("topk_indices").len();
    let logit_len = st.tensor_bytes("topk_logits").expect("topk_logits").len();
    let actual_payload_bytes = (target_len + idx_len + logit_len) as u64;
    assert_eq!(
        actual_payload_bytes, plan.scratch_disk_bytes,
        "actual written (target_token_ids + topk_indices + topk_logits) bytes ({actual_payload_bytes}) must equal planned positions * (6k + 4) ({})",
        plan.scratch_disk_bytes
    );
}
