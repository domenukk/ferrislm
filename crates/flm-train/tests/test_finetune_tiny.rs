// verification-level: V5
//! Integration tests for `L74.D.4`: `ExecutionClass::TrainLora`, `flm finetune`, durable step-checkpointing,
//! `kill -9` / mid-run interruption + `--resume` bitwise trajectory parity, `JobError::ResourceCapExceeded`
//! watchdog ordering, offline PEFT golden agreement, and per-conversation adapter activation (`docs/design/training_and_quant.md` §4.8–§4.10).
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, ExecutionClass, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_train::{
    ConversationAdapterStore, FinetuneJobRequest, FinetuneJobStatus, JobError, JobResourceLimits,
    MIN_RECORDED_LOSS_DECREASE_MARGIN, PEFT_GOLDEN_LOSS_TOLERANCE, PEFT_TINY_GOLDEN_LOSS_CURVE,
    list_adapters_in_dir, run_finetune_job,
};

fn desktop_device_profile() -> DeviceProfile {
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

fn write_tiny_checkpoint(path: &Path) {
    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight",
            DType::BF16,
            Shape::from([64, 64]),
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
        DeclaredTensor::new("lm_head.weight", DType::BF16, Shape::from([64, 64]))
            .expect("declare lm_head"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create writer");
    writer
        .write_tensor("model.embed_tokens.weight", &vec![0u8; 64 * 64 * 2])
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
        .write_tensor("lm_head.weight", &vec![0u8; 64 * 64 * 2])
        .expect("write lm_head");
    writer.finish().expect("finish writer");
}

fn write_tiny_dataset_jsonl(path: &Path) {
    std::fs::write(path, "{\"input_ids\":[1,2,3,4],\"labels\":[5,6,7,8]}\n")
        .expect("write tiny dataset jsonl");
}

#[test]
fn test_finetune_tiny_loss_decrease_peft_golden_and_kill9_resume_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let base_ckpt = dir.path().join("base.safetensors");
    write_tiny_checkpoint(&base_ckpt);
    let dataset_jsonl = dir.path().join("train.jsonl");
    write_tiny_dataset_jsonl(&dataset_jsonl);

    // 1. Full uninterrupted 8-step QLoRA run
    let full_req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(dataset_jsonl),
        output_adapter_dir: dir.path().join("out_full"),
        job_dir: dir.path().join("job_full"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned()],
        max_seq_len: 32,
        micro_batch_size: 1,
        steps: 8,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_device_profile(),
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    };
    let mut none_req = full_req.clone();
    none_req.dataset_jsonl_path = None;
    assert!(
        matches!(run_finetune_job(&none_req), Err(JobError::Dataset(_))),
        "dataset_jsonl_path: None must return Err(JobError::Dataset(_))"
    );

    let full_receipt = run_finetune_job(&full_req).expect("uninterrupted finetune must succeed");
    assert_eq!(full_receipt.execution_class, ExecutionClass::TrainLora);
    assert_eq!(full_receipt.status, FinetuneJobStatus::Completed);
    assert_eq!(full_receipt.completed_steps, 8);
    assert_eq!(full_receipt.loss_history.len(), 8);

    // Verify loss decrease by at least MIN_RECORDED_LOSS_DECREASE_MARGIN
    let loss_drop = full_receipt.initial_loss - full_receipt.final_loss;
    assert!(
        loss_drop >= MIN_RECORDED_LOSS_DECREASE_MARGIN,
        "expected loss decrease >= {MIN_RECORDED_LOSS_DECREASE_MARGIN}, got {loss_drop} (initial={}, final={})",
        full_receipt.initial_loss,
        full_receipt.final_loss
    );

    // Verify offline PEFT golden agreement within PEFT_GOLDEN_LOSS_TOLERANCE
    for (step_idx, (&observed, &golden)) in full_receipt
        .loss_history
        .iter()
        .zip(PEFT_TINY_GOLDEN_LOSS_CURVE.iter())
        .enumerate()
    {
        let diff = (observed - golden).abs();
        assert!(
            diff <= PEFT_GOLDEN_LOSS_TOLERANCE,
            "step {}: observed loss {observed:.7} deviates from PEFT golden {golden:.7} by {diff:.7} (> {PEFT_GOLDEN_LOSS_TOLERANCE}); full_history={:?}",
            step_idx + 1,
            full_receipt.loss_history
        );
    }

    // 2. Simulate `kill -9` / interruption at step 4 (`stop_after_step = Some(4)`), then `--resume`
    let interrupted_job_dir = dir.path().join("job_interrupted");
    let interrupted_req = FinetuneJobRequest {
        output_adapter_dir: dir.path().join("out_resumed"),
        job_dir: interrupted_job_dir.clone(),
        stop_after_step: Some(4),
        ..full_req.clone()
    };
    let paused_receipt =
        run_finetune_job(&interrupted_req).expect("interrupted run at step 4 must checkpoint");
    assert_eq!(paused_receipt.status, FinetuneJobStatus::Paused);
    assert_eq!(paused_receipt.completed_steps, 4);
    assert!(paused_receipt.step_checkpoint_path.is_file());
    assert!(paused_receipt.durable_ledger_path.is_file());

    let resume_req = FinetuneJobRequest {
        output_adapter_dir: dir.path().join("out_resumed"),
        job_dir: interrupted_job_dir,
        stop_after_step: None,
        resume_from: Some(paused_receipt.step_checkpoint_path),
        ..full_req
    };
    let resumed_receipt =
        run_finetune_job(&resume_req).expect("resumed run from step 4 must complete to step 8");
    assert_eq!(resumed_receipt.status, FinetuneJobStatus::Completed);
    assert_eq!(resumed_receipt.resumed_from_step, Some(4));
    assert_eq!(resumed_receipt.completed_steps, 8);

    // Bitwise-identical (`0.0` bit diff) loss trajectory across all 8 steps!
    for (step_idx, (&uninterrupted, &resumed)) in full_receipt
        .loss_history
        .iter()
        .zip(resumed_receipt.loss_history.iter())
        .enumerate()
    {
        assert_eq!(
            uninterrupted.to_bits(),
            resumed.to_bits(),
            "step {}: resumed loss {resumed} differs from uninterrupted loss {uninterrupted}",
            step_idx + 1
        );
    }
}

#[test]
fn test_finetune_resource_cap_exceeded_writes_checkpoint_before_termination_and_adapter_activation()
{
    let dir = tempfile::tempdir().expect("tempdir");
    let base_ckpt = dir.path().join("base.safetensors");
    write_tiny_checkpoint(&base_ckpt);
    let dataset_jsonl = dir.path().join("train.jsonl");
    write_tiny_dataset_jsonl(&dataset_jsonl);

    // Deliberately tiny JobResourceLimits cap (1024 bytes) to trigger ResourceCapExceeded watchdog
    let cap_job_dir = dir.path().join("job_cap");
    let cap_req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(dataset_jsonl),
        output_adapter_dir: dir.path().join("out_cap"),
        job_dir: cap_job_dir,
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned()],
        max_seq_len: 32,
        micro_batch_size: 1,
        steps: 4,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: Some(JobResourceLimits {
            max_host_bytes: 1024,
            max_device_bytes: 1024,
            max_scratch_bytes: 1024,
        }),
        device_profile: desktop_device_profile(),
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    };

    let err = run_finetune_job(&cap_req).expect_err("crossing JobResourceLimits must return Err");
    match err {
        JobError::ResourceCapExceeded {
            observed,
            cap,
            checkpoint_path,
        } => {
            assert!(observed > cap);
            assert_eq!(cap, 1024);
            assert!(
                checkpoint_path.is_file(),
                "step checkpoint file must exist on disk before ResourceCapExceeded is returned"
            );
        }
        other => panic!("expected JobError::ResourceCapExceeded, got {other:?}"),
    }

    // Also verify `flm adapter list|activate|deactivate` per-conversation lifecycle
    let adapters_root = dir.path().join("adapters_catalog");
    let adapter_one = adapters_root.join("my_lora");
    let ok_req = FinetuneJobRequest {
        output_adapter_dir: adapter_one.clone(),
        job_dir: dir.path().join("job_ok"),
        resource_limits: None,
        ..cap_req
    };
    let _ok_receipt = run_finetune_job(&ok_req).expect("valid finetune must export PEFT adapter");

    let discovered = list_adapters_in_dir(&adapters_root).expect("list_adapters_in_dir");
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].name, "my_lora");
    assert_eq!(discovered[0].rank, 4);

    let store_dir = dir.path().join("store");
    let mut store = ConversationAdapterStore::load_from_dir(&store_dir).expect("load store");
    let activated = store
        .activate("conv-123", &adapter_one)
        .expect("activate adapter for conv-123");
    store.save_to_dir(&store_dir).expect("save store");
    assert_eq!(activated.name, "my_lora");

    let reloaded = ConversationAdapterStore::load_from_dir(&store_dir).expect("reload store");
    assert!(reloaded.active_by_conversation.contains_key("conv-123"));
}

#[test]
fn test_finetune_missing_dataset_jsonl_fails_loudly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let base_ckpt = dir.path().join("base.safetensors");
    write_tiny_checkpoint(&base_ckpt);

    let req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(dir.path().join("nonexistent_dataset.jsonl")),
        output_adapter_dir: dir.path().join("out_missing_ds"),
        job_dir: dir.path().join("job_missing_ds"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned()],
        max_seq_len: 32,
        micro_batch_size: 1,
        steps: 2,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_device_profile(),
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    };

    let err = run_finetune_job(&req)
        .expect_err("explicitly configured nonexistent dataset_jsonl_path must fail loudly");
    assert!(
        matches!(err, JobError::Io(_)),
        "expected JobError::Io, got {err:?}"
    );
}
