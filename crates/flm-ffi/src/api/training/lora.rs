//! `LoRA` Fine-Tuning API endpoints for `AdaptersScreen` (`L139.A.2`, `L166.A.3`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::studio::{
    DEFAULT_STUDIO_HOST_BUDGET_BYTES, DEFAULT_STUDIO_SCRATCH_DISK_BYTES, TrainingStudioError,
    TrainingStudioJobRequestDto, build_studio_device_and_header, execute_finetune_request,
    plan_training_studio_job, resolve_existing_checkpoint_path, resolve_existing_dataset_path,
};

/// Request DTO passed from `AdaptersScreen` to `plan_lora_finetune` and `start_lora_finetune_job` (`L139.A.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoraFinetuneRequestDto {
    /// Target adapter identifier (`"code-review-lora"`).
    pub adapter_name: String,
    /// Path to JSONL training dataset.
    pub dataset_jsonl_path: String,
    /// Base model identifier (`"qwen2.5-coder-1.5b-instruct-q4_k_m"`) or checkpoint path.
    #[serde(alias = "base_checkpoint_path")]
    pub base_model_id: String,
    /// `LoRA` rank $r$ (`4`, `8`, `16`, or `32`).
    pub rank: usize,
    /// `LoRA` scaling factor $\alpha$.
    pub alpha: f32,
    /// Optimization step count (`10`, `25`, `50`, `100`, or `250`).
    pub steps: usize,
    /// Learning rate (`0.05` default).
    pub learning_rate: f32,
    /// Optional host RAM budget override in bytes.
    pub host_budget_bytes: Option<u64>,
}

impl Default for LoraFinetuneRequestDto {
    fn default() -> Self {
        Self {
            adapter_name: "code-review-lora".to_owned(),
            dataset_jsonl_path: "data/train.jsonl".to_owned(),
            base_model_id: "qwen2.5-coder-1.5b-instruct-q4_k_m".to_owned(),
            rank: 16,
            alpha: 32.0,
            steps: 25,
            learning_rate: 0.05,
            host_budget_bytes: None,
        }
    }
}

/// Pre-flight resource plan DTO returned by [`plan_lora_finetune`] (`L139.A.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraFinetunePlanDto {
    /// Target adapter identifier.
    pub adapter_name: String,
    /// Dataset JSONL path.
    pub dataset_jsonl_path: String,
    /// True if admitted within memory and disk budgets.
    pub admitted: bool,
    /// Refusal reason if `admitted == false`.
    pub refusal_reason: Option<String>,
    /// Estimated peak host memory in bytes.
    pub estimated_peak_memory_bytes: u64,
    /// Estimated peak device memory in bytes.
    pub device_peak_bytes: u64,
    /// Required scratch disk space in bytes.
    pub scratch_disk_bytes: u64,
    /// Concise status badge string.
    pub summary_badge: String,
}

/// Execution receipt DTO returned by [`start_lora_finetune_job`] (`L139.A.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraFinetuneJobStatusDto {
    /// Deterministic fine-tune job identifier.
    pub job_id: String,
    /// Target adapter identifier.
    pub adapter_name: String,
    /// Job execution status (`"completed"` or `"refused"`).
    pub status: String,
    /// Human-readable status summary.
    pub message: String,
    /// Estimated peak host memory in bytes.
    pub estimated_peak_memory_bytes: u64,
    /// Completed optimization steps.
    pub completed_steps: usize,
    /// Initial loss metric.
    pub initial_loss: f32,
    /// Final loss metric.
    pub final_loss: f32,
    /// Output adapter path.
    pub output_path: String,
}

fn validate_lora_adapter_name(raw_name: &str) -> Result<String, String> {
    let adapter_name = raw_name.trim();
    if adapter_name.is_empty()
        || adapter_name == "."
        || adapter_name == ".."
        || adapter_name.contains(['/', '\\', '\0'])
    {
        return Err(TrainingStudioError::InvalidRequest {
            detail: format!(
                "adapter_name '{adapter_name}' must be a non-empty single path component without '/', '\\', or '..'"
            ),
        }
        .to_string());
    }
    Ok(adapter_name.to_owned())
}

fn format_lora_job_status(
    plan: LoraFinetunePlanDto,
    rank: usize,
    alpha: f32,
    ft_receipt: &flm_train::FinetuneJobReceipt,
) -> LoraFinetuneJobStatusDto {
    let status_str = match ft_receipt.status {
        flm_train::FinetuneJobStatus::Completed => "completed",
        flm_train::FinetuneJobStatus::Paused => "paused",
        flm_train::FinetuneJobStatus::Running => "running",
        flm_train::FinetuneJobStatus::ResourceCapExceeded => "resource_cap_exceeded",
        flm_train::FinetuneJobStatus::Cancelled => "cancelled",
    };
    LoraFinetuneJobStatusDto {
        job_id: format!("lora-{}-r{}", plan.adapter_name, rank.max(1)),
        adapter_name: plan.adapter_name,
        status: status_str.to_owned(),
        message: format!(
            "Completed {} steps on '{}' (loss {:.3} -> {:.3}, alpha={alpha:.1})",
            ft_receipt.completed_steps,
            plan.dataset_jsonl_path,
            ft_receipt.initial_loss,
            ft_receipt.final_loss,
        ),
        estimated_peak_memory_bytes: plan.estimated_peak_memory_bytes,
        completed_steps: ft_receipt.completed_steps,
        initial_loss: ft_receipt.initial_loss,
        final_loss: ft_receipt.final_loss,
        output_path: ft_receipt.output_adapter_dir.to_string_lossy().into_owned(),
    }
}

/// Compute a pre-flight [`LoraFinetunePlanDto`] for `AdaptersScreen` (`L139.A.2`).
///
/// # Errors
/// Returns an error string if `adapter_name` or `dataset_jsonl_path` is empty, or if the
/// checkpoint does not exist on disk.
#[flutter_rust_bridge::frb(ignore)]
pub fn plan_lora_finetune(req: LoraFinetuneRequestDto) -> Result<LoraFinetunePlanDto, String> {
    let adapter_name = validate_lora_adapter_name(&req.adapter_name)?;
    let dataset_path = req.dataset_jsonl_path.trim();
    if dataset_path.is_empty() {
        return Err(TrainingStudioError::InvalidRequest {
            detail: "dataset_jsonl_path must not be empty".to_owned(),
        }
        .to_string());
    }
    let studio_plan = plan_training_studio_job(TrainingStudioJobRequestDto {
        workflow: "fine_tune_checkpoint".to_owned(),
        model_id: req.base_model_id,
        param_filter: "attn-router-lora".to_owned(),
        lora_rank: req.rank.max(1),
        seq_len: 1024,
        steps: req.steps.max(1),
        learning_rate: req.learning_rate,
        output_path: format!("adapters/{adapter_name}.safetensors"),
        host_budget_bytes: req.host_budget_bytes,
        ..TrainingStudioJobRequestDto::default()
    })?;
    Ok(LoraFinetunePlanDto {
        adapter_name,
        dataset_jsonl_path: dataset_path.to_owned(),
        admitted: studio_plan.admitted,
        refusal_reason: studio_plan.refusal_reason,
        estimated_peak_memory_bytes: studio_plan.host_peak_bytes,
        device_peak_bytes: studio_plan.device_peak_bytes,
        scratch_disk_bytes: studio_plan.scratch_disk_bytes,
        summary_badge: studio_plan.summary_badge,
    })
}

/// Start an on-device `LoRA` fine-tuning job from `AdaptersScreen` (`L139.A.2`, `L166.A.3`).
///
/// # Errors
/// Returns a typed error string if the checkpoint or dataset does not exist on disk,
/// pre-flight planning is refused, or `flm_train` execution fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn start_lora_finetune_job(
    req: LoraFinetuneRequestDto,
) -> Result<LoraFinetuneJobStatusDto, String> {
    let adapter_name = validate_lora_adapter_name(&req.adapter_name)?;
    let base_checkpoint_path = resolve_existing_checkpoint_path(Some(&req.base_model_id))
        .ok_or_else(|| {
            TrainingStudioError::CheckpointNotFound {
                path: req.base_model_id.clone(),
            }
            .to_string()
        })?;
    let dataset_path = resolve_existing_dataset_path(&req.dataset_jsonl_path).ok_or_else(|| {
        TrainingStudioError::DatasetNotFound {
            path: req.dataset_jsonl_path.clone(),
        }
        .to_string()
    })?;
    let plan = plan_lora_finetune(req.clone())?;
    if !plan.admitted {
        return Err(TrainingStudioError::ResourcePlanRefused {
            reason: plan
                .refusal_reason
                .unwrap_or_else(|| "insufficient budget".to_owned()),
        }
        .to_string());
    }

    let host_budget = req
        .host_budget_bytes
        .unwrap_or(DEFAULT_STUDIO_HOST_BUDGET_BYTES);
    let (device_profile, _) = build_studio_device_and_header(host_budget, Some(&req.base_model_id))
        .map_err(|e| e.to_string())?;
    let base_out_dir = match crate::state::get_app() {
        Ok(ref app) => app.store_dir().join("adapters").join(&adapter_name),
        Err(_not_init) => std::env::temp_dir()
            .join("flm_adapters")
            .join(&adapter_name),
    };
    let lr = if req.learning_rate.is_finite() {
        req.learning_rate.clamp(1.0e-4, 1.0)
    } else {
        0.05
    };
    let alpha = if req.alpha.is_finite() && req.alpha > 0.0 {
        req.alpha
    } else {
        32.0
    };
    let ft_receipt = execute_finetune_request(
        base_checkpoint_path,
        dataset_path,
        base_out_dir,
        (req.rank, alpha, 1024, req.steps, lr),
        device_profile,
        DEFAULT_STUDIO_SCRATCH_DISK_BYTES,
    )?;
    Ok(format_lora_job_status(plan, req.rank, alpha, &ft_receipt))
}

#[cfg(test)]
mod tests {
    use super::{super::studio::*, *};

    #[tokio::test]
    async fn test_missing_checkpoint_and_dataset_return_typed_errors() {
        let missing_ckpt_err = build_studio_device_and_header(
            DEFAULT_STUDIO_HOST_BUDGET_BYTES,
            Some("/nonexistent/ckpt.safetensors"),
        )
        .expect_err("missing checkpoint must return Err");
        assert!(matches!(
            missing_ckpt_err,
            TrainingStudioError::CheckpointNotFound { .. }
        ));
        let missing_distil_err = start_training_studio_job(TrainingStudioJobRequestDto {
            workflow: "teacher_student_distil".to_owned(),
            model_id: "/nonexistent/student.safetensors".to_owned(),
            teacher_model_id: Some("/nonexistent/teacher.safetensors".to_owned()),
            ..TrainingStudioJobRequestDto::default()
        })
        .await
        .expect_err("missing distil checkpoint must return Err");
        assert_ne!(missing_distil_err, "");

        let missing_lora_err = start_lora_finetune_job(LoraFinetuneRequestDto {
            adapter_name: "missing-test".to_owned(),
            base_model_id: "/nonexistent/base.safetensors".to_owned(),
            dataset_jsonl_path: "/nonexistent/train.jsonl".to_owned(),
            ..LoraFinetuneRequestDto::default()
        })
        .await
        .expect_err("missing lora inputs must return Err");
        assert_ne!(missing_lora_err, "");
    }

    #[tokio::test]
    async fn test_studio_distil_and_pretrain_plan_and_start() {
        let temp = tempfile::tempdir().expect("tempdir");
        let corpus_file = temp.path().join("corpus.txt");
        std::fs::write(
            &corpus_file,
            "Rust systems programming with deterministic gradient descent and bounded memory.\n"
                .repeat(2),
        )
        .expect("write corpus");

        const TEST_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;
        for arch in ["nano-15m", "micro-moe-120m", "compact-350m"] {
            let out_dir = temp.path().join(format!("pretrain_{arch}"));
            let req = TrainingStudioJobRequestDto {
                workflow: "pretrain_from_scratch".to_owned(),
                model_id: corpus_file.to_string_lossy().into_owned(),
                pretrain_arch: Some(arch.to_owned()),
                seq_len: 4,
                steps: 4,
                learning_rate: 0.08,
                output_path: out_dir.to_string_lossy().into_owned(),
                host_budget_bytes: Some(TEST_BUDGET_BYTES),
                scratch_disk_budget_bytes: Some(TEST_BUDGET_BYTES),
                ..TrainingStudioJobRequestDto::default()
            };
            let receipt = start_training_studio_job(req)
                .await
                .expect("pretrain start");
            assert!(receipt.plan.admitted);
            assert!(receipt.plan.cli_command_preview.contains(arch));
            assert!(receipt.final_metric < receipt.initial_metric);
            assert!(std::path::Path::new(&receipt.output_path).is_file());
        }

        let teacher_dir = temp.path().join("pretrain_nano-15m");
        let teacher_vocab_size = 256_usize;
        let mut prev_mass: Option<f32> = None;
        for (k, expected_bytes) in [(64_usize, 388_u64), (128, 772), (256, 1540)] {
            let out_st = temp.path().join(format!("distil_k{k}/sidecar.safetensors"));
            let req = TrainingStudioJobRequestDto {
                workflow: "teacher_student_distil".to_owned(),
                model_id: teacher_dir.to_string_lossy().into_owned(),
                teacher_model_id: Some(teacher_dir.to_string_lossy().into_owned()),
                teacher_top_k: k,
                steps: 8,
                learning_rate: 0.12,
                output_path: out_st.to_string_lossy().into_owned(),
                host_budget_bytes: Some(TEST_BUDGET_BYTES),
                scratch_disk_budget_bytes: Some(TEST_BUDGET_BYTES),
                ..TrainingStudioJobRequestDto::default()
            };
            let plan = plan_training_studio_job(req.clone()).expect("distil plan");
            assert!(plan.admitted);
            assert_eq!(plan.teacher_bytes_per_position, expected_bytes);
            assert!(plan.cli_command_preview.contains(&format!("--top-k {k}")));

            let receipt = start_training_studio_job(req).await.expect("distil start");
            assert_eq!(receipt.status, "completed");
            assert!(receipt.final_metric < receipt.initial_metric);
            let mass = receipt
                .retained_teacher_mass
                .expect("distil run must report retained_teacher_mass");
            assert!(
                (0.0..=1.0).contains(&mass) && mass > 0.0,
                "retained_teacher_mass {mass} must lie in (0.0, 1.0] for K={k}"
            );
            if let Some(prev) = prev_mass {
                assert!(
                    mass + 1.0e-5 >= prev,
                    "retained_teacher_mass must be monotonic across K: {mass} < {prev} at K={k}"
                );
            }
            if k == teacher_vocab_size {
                assert!(
                    (mass - 1.0).abs() <= 1.0e-4,
                    "retained_teacher_mass at K == vocab_size ({k}) must be ~1.0, got {mass}"
                );
            }
            prev_mass = Some(mass);
            assert!(out_st.is_file());
        }

        let nan_out = temp.path().join("pretrain_nan_lr");
        let nan_receipt = start_training_studio_job(TrainingStudioJobRequestDto {
            workflow: "pretrain_from_scratch".to_owned(),
            model_id: corpus_file.to_string_lossy().into_owned(),
            pretrain_arch: Some("nano-15m".to_owned()),
            seq_len: 4,
            steps: 4,
            learning_rate: f32::NAN,
            kl_blend_alpha: f32::NAN,
            output_path: nan_out.to_string_lossy().into_owned(),
            host_budget_bytes: Some(TEST_BUDGET_BYTES),
            scratch_disk_budget_bytes: Some(TEST_BUDGET_BYTES),
            ..TrainingStudioJobRequestDto::default()
        })
        .await
        .expect("nan lr must be sanitized");
        assert!(nan_receipt.final_metric.is_finite());
        assert!(nan_receipt.initial_metric.is_finite());
    }

    #[tokio::test]
    async fn test_plan_and_start_lora_reject_path_traversal_adapter_names() {
        for bad_name in [
            "",
            "   ",
            ".",
            "..",
            "../escape",
            "sub/adapter",
            "sub\\adapter",
            "bad\0name",
        ] {
            let plan_err = plan_lora_finetune(LoraFinetuneRequestDto {
                adapter_name: bad_name.to_owned(),
                ..LoraFinetuneRequestDto::default()
            })
            .expect_err("plan_lora_finetune must reject bad adapter_name");
            assert_ne!(plan_err, "");

            let start_err = start_lora_finetune_job(LoraFinetuneRequestDto {
                adapter_name: bad_name.to_owned(),
                ..LoraFinetuneRequestDto::default()
            })
            .await
            .expect_err("start_lora_finetune_job must reject bad adapter_name");
            assert_ne!(start_err, "");
        }
    }
}
