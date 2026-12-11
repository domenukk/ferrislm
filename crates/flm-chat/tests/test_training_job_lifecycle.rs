// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L74.0.3`: Foreground-Only Jobs on Mobile, Background-Service Refusal,
//! & Thermal / Battery / Memory-Pressure Pausing (`docs/design/training_and_quant.md` §2.4).
//!
//! Verifies:
//! 1. `RamBudgetClass::BackgroundService` refuses training (`Finetune`) and quantization (`Quantize`)
//!    jobs at plan time with `Admission::Refused { reason: RefusalReason::BackgroundServiceForbidden, .. }`.
//! 2. `DeviceStatusPolicy` drives `ThermalState::Critical` -> paused at step boundary (checkpoint written)
//!    -> `ThermalState::Nominal` -> resumed from step checkpoint with an identical loss trajectory (`0.0` bit diff)
//!    compared to an unpaused run.
//! 3. Low battery without charger (`BatteryStatus { level_percent: 12, is_charging: false }`) and
//!    `MemoryPressure::Critical` callbacks pause at the step boundary and resume cleanly.
#![cfg(test)]

use std::{collections::BTreeMap, fmt::Write, path::Path, sync::Arc};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig,
    app_quantize::{
        BatteryStatus, DevicePauseReason, DeviceStatusPolicy, DeviceStatusSnapshot,
        ExecutionControlHandle, ExecutionState, FinetuneJobRequest, FinetuneJobStatus,
        plan_and_admit_job_for_class,
    },
};
use flm_common::{
    Admission, ArchiveHeaderSummary, DEFAULT_JOB_HEADROOM_BYTES, DEFAULT_QUANTIZE_ROW_BLOCK, DType,
    JobSpec, QuantizeJobParams, RamBudgetClass, RefusalReason, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile, ThermalState,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};

const MOCK_CONTEXT_LENGTH: u32 = 2048;

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock generation uncalled".to_owned()) })
    }
}

fn mobile_foreground_profile() -> DeviceProfile {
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
    let receipt = writer.finish().expect("finish writer");
    assert!(receipt.total_bytes > 0);
}

#[tokio::test]
async fn test_training_job_lifecycle_background_refusal_and_thermal_pause_resume_identity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let app_dir = tmp.path().join("app_state");
    std::fs::create_dir_all(&app_dir).expect("create app_dir");
    let app = ChatApp::open(ChatConfig::new(&app_dir), Arc::new(MockBackend::new()))
        .await
        .expect("open ChatApp");

    let base_ckpt = tmp.path().join("base.safetensors");
    write_tiny_base_checkpoint(&base_ckpt);

    let dataset_path = tmp.path().join("dataset.jsonl");
    let mut dataset_content = String::new();
    for i in 0..16 {
        writeln!(
            dataset_content,
            "{{\"input_ids\": [{}, {}, {}, {}], \"labels\": [{}, {}, {}, {}]}}",
            (i % 16) + 1,
            ((i + 1) % 16) + 1,
            ((i + 2) % 16) + 1,
            ((i + 3) % 16) + 1,
            ((i + 1) % 16) + 1,
            ((i + 2) % 16) + 1,
            ((i + 3) % 16) + 1,
            ((i + 4) % 16) + 1,
        )
        .expect("write dataset row");
    }
    std::fs::write(&dataset_path, dataset_content).expect("write dataset");

    let baseline_req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt.clone(),
        dataset_jsonl_path: Some(dataset_path),
        output_adapter_dir: tmp.path().join("out_baseline"),
        job_dir: tmp.path().join("job_baseline"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 8,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: mobile_foreground_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };

    // 1. Background service refusal for BOTH training (Finetune) and quantization (Quantize).
    let fg_admission = app
        .plan_finetune_for_budget_class(&baseline_req, RamBudgetClass::ForegroundInteractive)
        .expect("plan foreground finetune");
    assert!(matches!(fg_admission, Admission::Admitted(_)));

    let bg_finetune_admission = app
        .plan_finetune_for_budget_class(&baseline_req, RamBudgetClass::BackgroundService)
        .expect("plan background finetune");
    assert!(
        matches!(
            bg_finetune_admission,
            Admission::Refused {
                reason: RefusalReason::BackgroundServiceForbidden,
                ..
            }
        ),
        "RamBudgetClass::BackgroundService must refuse finetune jobs at plan time, got {bg_finetune_admission:?}"
    );

    let ckpt_bytes = std::fs::read(&base_ckpt).expect("read base ckpt");
    let header_summary =
        ArchiveHeaderSummary::parse_header_only(&ckpt_bytes, DEFAULT_QUANTIZE_ROW_BLOCK)
            .expect("parse header");
    let bg_quantize_admission = plan_and_admit_job_for_class(
        &header_summary,
        None,
        false,
        &JobSpec::Quantize(QuantizeJobParams::default()),
        &mobile_foreground_profile(),
        flm_common::JobBudgetEnvelope {
            available_scratch_disk_bytes: 512 * 1024 * 1024,
            safety_headroom_bytes: DEFAULT_JOB_HEADROOM_BYTES,
            budget_class: RamBudgetClass::BackgroundService,
        },
    );
    assert!(
        matches!(
            bg_quantize_admission,
            Admission::Refused {
                reason: RefusalReason::BackgroundServiceForbidden,
                ..
            }
        ),
        "RamBudgetClass::BackgroundService must refuse quantize jobs at plan time, got {bg_quantize_admission:?}"
    );

    // 2. Uninterrupted 8-step foreground baseline run under Nominal thermal state.
    let policy = DeviceStatusPolicy::default();
    let nominal_schedule = vec![DeviceStatusSnapshot::default(); 8];
    let baseline_receipt = app
        .finetune_with_device_policy(&baseline_req, None, &policy, &nominal_schedule)
        .expect("uninterrupted baseline run must succeed");
    assert_eq!(baseline_receipt.status, FinetuneJobStatus::Completed);
    assert_eq!(baseline_receipt.completed_steps, 8);
    assert_eq!(baseline_receipt.loss_history.len(), 8);

    // 3. Lifecycle run: ThermalState::Nominal for steps 1..=2, ThermalState::Critical at step 3 -> pauses at step 3!
    let mut thermal_schedule = vec![DeviceStatusSnapshot::default(); 8];
    thermal_schedule[2].thermal_state = ThermalState::Critical;

    let lifecycle_job_dir = tmp.path().join("job_lifecycle");
    let lifecycle_out_dir = tmp.path().join("out_lifecycle");
    let mut paused_req = baseline_req;
    paused_req.job_dir = lifecycle_job_dir.clone();
    paused_req.output_adapter_dir = lifecycle_out_dir;

    let control_handle = ExecutionControlHandle::default();
    let paused_receipt = app
        .finetune_with_device_policy(
            &paused_req,
            Some(&control_handle),
            &policy,
            &thermal_schedule,
        )
        .expect("thermal pause run must return Paused receipt cleanly");

    assert_eq!(paused_receipt.status, FinetuneJobStatus::Paused);
    assert_eq!(paused_receipt.completed_steps, 3);
    assert_eq!(
        paused_receipt.pause_reason,
        Some(DevicePauseReason::ThermalThrottling(ThermalState::Critical))
    );
    assert_eq!(control_handle.state(), ExecutionState::Paused);
    assert!(paused_receipt.step_checkpoint_path.exists());

    // 4. Thermal state returns to Nominal -> resume from step 3 checkpoint and finish steps 4..=8.
    control_handle.resume();
    assert_eq!(control_handle.state(), ExecutionState::Running);

    let mut resume_req = paused_req;
    resume_req.resume_from = Some(lifecycle_job_dir);

    let resumed_receipt = app
        .finetune_with_device_policy(
            &resume_req,
            Some(&control_handle),
            &policy,
            &nominal_schedule,
        )
        .expect("resumed run under Nominal thermal state must complete");

    assert_eq!(resumed_receipt.status, FinetuneJobStatus::Completed);
    assert_eq!(resumed_receipt.resumed_from_step, Some(3));
    assert_eq!(resumed_receipt.completed_steps, 8);

    // Loss trajectory must be bit-for-bit identical (0.0 diff) to the uninterrupted baseline run!
    for (step_idx, (&base_loss, &resumed_loss)) in baseline_receipt
        .loss_history
        .iter()
        .zip(resumed_receipt.loss_history.iter())
        .enumerate()
    {
        assert_eq!(
            base_loss.to_bits(),
            resumed_loss.to_bits(),
            "step {} loss after thermal pause/resume ({resumed_loss}) must match baseline ({base_loss}) bit-for-bit",
            step_idx + 1
        );
    }

    // 5. Verify DeviceStatusPolicy also pauses on low battery without charger and on memory pressure.
    let low_battery_snapshot = DeviceStatusSnapshot {
        thermal_state: ThermalState::Nominal,
        memory_pressure: MemoryPressure::Normal,
        battery: BatteryStatus {
            level_percent: 12,
            is_charging: false,
        },
        budget_class: RamBudgetClass::ForegroundInteractive,
    };
    assert_eq!(
        policy.evaluate_step_boundary(&low_battery_snapshot),
        flm_chat::app_quantize::StepBoundaryDecision::Pause(
            DevicePauseReason::LowBatteryUnplugged {
                level_percent: 12,
                min_required_percent: 20,
            }
        )
    );

    let mem_pressure_snapshot = DeviceStatusSnapshot {
        thermal_state: ThermalState::Nominal,
        memory_pressure: MemoryPressure::Critical,
        battery: BatteryStatus::default(),
        budget_class: RamBudgetClass::ForegroundInteractive,
    };
    assert_eq!(
        policy.evaluate_step_boundary(&mem_pressure_snapshot),
        flm_chat::app_quantize::StepBoundaryDecision::Pause(DevicePauseReason::MemoryPressure(
            MemoryPressure::Critical
        ))
    );
}
