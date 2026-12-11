// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L74.0.2`: `JobResourceLimits` + Watchdog via `ExecutionControlHandle`
//! (`crates/flm-agent/src/execution_control.rs`, `docs/design/training_and_quant.md` §2.2).
//!
//! Verifies:
//! 1. Every admitted job derives [`JobResourceLimits`] (`{ max_host_bytes, max_device_bytes, max_scratch_bytes }`)
//!    from its [`ResourcePlan`] plus [`DEFAULT_RESOURCE_SLACK_FRACTION`] / [`DEFAULT_RESOURCE_SLACK_BYTES`].
//! 2. Crossing a cap pauses the job (`ExecutionState::Paused`), writes its step checkpoint to disk,
//!    transitions to `ExecutionState::KilledOom`, and terminates with `JobError::ResourceCapExceeded { observed, cap, .. }`
//!    with the checkpoint file guaranteed present before the terminal error is returned.
//! 3. `flm-testkit` [`MemoryGuard`] (`mem_guard`) never trips during the test.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    Admission, DType, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_testkit::MemoryGuard;
use flm_train::{
    DEFAULT_RESOURCE_SLACK_BYTES, DEFAULT_RESOURCE_SLACK_FRACTION, DURABLE_LEDGER_FILENAME,
    DurableJobLedger, ExecutionControlHandle, ExecutionState, FinetuneJobRequest,
    FinetuneJobStatus, FinetuneStepCheckpoint, JobError, JobResourceLimits,
    STEP_CHECKPOINT_FILENAME, plan_finetune_job, run_finetune_job_controlled,
};

fn desktop_profile_for_test() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 4 * 1024 * 1024 * 1024,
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

fn write_tiny_base_checkpoint(path: &Path) {
    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight",
            DType::BF16,
            Shape::from([32, 64]),
        )
        .expect("declare embed"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight",
            DType::BF16,
            Shape::from([64, 64]),
        )
        .expect("declare q_proj 0"),
        DeclaredTensor::new(
            "model.layers.1.self_attn.q_proj.weight",
            DType::BF16,
            Shape::from([64, 64]),
        )
        .expect("declare q_proj 1"),
        DeclaredTensor::new("lm_head.weight", DType::BF16, Shape::from([32, 64]))
            .expect("declare lm_head"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create writer");
    writer
        .write_tensor("model.embed_tokens.weight", &vec![0u8; 32 * 64 * 2])
        .expect("write embed");
    writer
        .write_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            &vec![0u8; 64 * 64 * 2],
        )
        .expect("write q_proj 0");
    writer
        .write_tensor(
            "model.layers.1.self_attn.q_proj.weight",
            &vec![0u8; 64 * 64 * 2],
        )
        .expect("write q_proj 1");
    writer
        .write_tensor("lm_head.weight", &vec![0u8; 32 * 64 * 2])
        .expect("write lm_head");
    let _receipt = writer.finish().expect("finish writer");
}

#[test]
fn test_execution_control_watchdog_orders_pause_checkpoint_then_error_within_mem_guard() {
    let mem_guard = MemoryGuard::new(64 * 1024 * 1024, "test_execution_control_watchdog");

    let tmp = tempfile::tempdir().expect("tempdir");
    let base_ckpt = tmp.path().join("base.safetensors");
    write_tiny_base_checkpoint(&base_ckpt);
    let dataset_jsonl = tmp.path().join("train.jsonl");
    std::fs::write(
        &dataset_jsonl,
        "{\"input_ids\":[1,2,3,4],\"labels\":[5,6,7,8]}\n",
    )
    .expect("write dataset jsonl");

    let req_plan = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(dataset_jsonl),
        output_adapter_dir: tmp.path().join("out_adapter"),
        job_dir: tmp.path().join("job_watchdog"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 4,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile_for_test(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };

    // 1. Verify JobResourceLimits derivation from ResourcePlan + named slack constants.
    let admission = plan_finetune_job(&req_plan).expect("plan_finetune_job must succeed");
    assert!(matches!(admission, Admission::Admitted(_)));
    let plan = *admission.plan();
    let derived_limits = JobResourceLimits::from_plan(&plan);
    const {
        assert!(DEFAULT_RESOURCE_SLACK_FRACTION > 0.0);
    }
    assert_eq!(
        derived_limits.max_host_bytes,
        plan.host_bytes_peak + DEFAULT_RESOURCE_SLACK_BYTES
    );
    assert_eq!(
        derived_limits.max_device_bytes,
        plan.device_bytes_peak + DEFAULT_RESOURCE_SLACK_BYTES
    );
    assert_eq!(
        derived_limits.max_scratch_bytes,
        plan.scratch_disk_bytes + DEFAULT_RESOURCE_SLACK_BYTES
    );

    // 2. Verify direct watchdog ordering: Paused while writing checkpoint -> KilledOom -> Err returned.
    let tiny_limits = JobResourceLimits {
        max_host_bytes: 2048,
        max_device_bytes: 2048,
        max_scratch_bytes: 2048,
    };
    let handle = ExecutionControlHandle::from_job_limits(tiny_limits);
    assert_eq!(handle.state(), ExecutionState::Running);

    let marker_file = tmp.path().join("ordering_proof_checkpoint.marker");
    let direct_res: Result<(), String> =
        handle.watchdog_check_job_resources(8192, 1024, 1024, |violation| {
            // Must be Paused BEFORE and DURING checkpoint write!
            assert_eq!(handle.state(), ExecutionState::Paused);
            std::fs::write(&marker_file, format!("observed={}", violation.observed))
                .expect("write marker");
            assert!(marker_file.exists());
            Ok(format!(
                "cap exceeded: {} > {}",
                violation.observed, violation.cap
            ))
        });
    assert!(direct_res.is_err());
    assert!(
        marker_file.exists(),
        "checkpoint file must be on disk before terminal error is returned"
    );
    assert_eq!(handle.state(), ExecutionState::KilledOom);

    // 3. Run end-to-end finetune job with deliberately tiny caps under ExecutionControlHandle.
    let job_handle = ExecutionControlHandle::from_job_limits(tiny_limits);
    let mut req_tiny_cap = req_plan;
    req_tiny_cap.resource_limits = Some(tiny_limits);

    let err = run_finetune_job_controlled(&req_tiny_cap, Some(&job_handle), None, None)
        .expect_err("job exceeding tiny cap must terminate with JobError::ResourceCapExceeded");

    match err {
        JobError::ResourceCapExceeded {
            observed,
            cap,
            checkpoint_path,
        } => {
            assert_eq!(cap, 2048);
            assert!(observed > cap, "observed {observed} must exceed cap {cap}");
            assert!(
                checkpoint_path.exists(),
                "step checkpoint must exist on disk before ResourceCapExceeded is returned"
            );
            assert_eq!(
                checkpoint_path,
                req_tiny_cap.job_dir.join(STEP_CHECKPOINT_FILENAME)
            );
            let ckpt_raw = std::fs::read_to_string(&checkpoint_path).expect("read step checkpoint");
            let ckpt: FinetuneStepCheckpoint =
                serde_json::from_str(&ckpt_raw).expect("parse step checkpoint");
            assert_eq!(ckpt.completed_step, 1);

            let ledger_path = req_tiny_cap.job_dir.join(DURABLE_LEDGER_FILENAME);
            assert!(ledger_path.exists());
            let ledger_raw = std::fs::read_to_string(&ledger_path).expect("read ledger");
            let ledger: DurableJobLedger = serde_json::from_str(&ledger_raw).expect("parse ledger");
            assert_eq!(ledger.status, FinetuneJobStatus::ResourceCapExceeded);
        }
        other => panic!("expected JobError::ResourceCapExceeded, got {other:?}"),
    }

    assert_eq!(job_handle.state(), ExecutionState::KilledOom);
    mem_guard.assert_within_budget();
}
