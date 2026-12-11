#![forbid(unsafe_code)]
//! Shared On-Device Training, Post-Training & Teacher-Student Studio domain logic (`L119.B.4`, `L181.A`,
//! `docs/design/training_and_quant.md` §9.1–§9.4).

pub mod inspection;
pub mod workflow;

use std::{path::PathBuf, sync::Arc};

pub use inspection::{
    InspectedStudioCheckpoint, build_studio_device_and_header_with_env,
    inspect_studio_checkpoint_on_disk, probe_studio_device_profile,
    resolve_existing_checkpoint_path_with_env, resolve_existing_dataset_path_with_env,
};
use serde::{Deserialize, Serialize};
pub use workflow::{
    execute_studio_finetune_with_env, plan_training_studio_job_with_env,
    start_training_studio_job_with_env,
};

/// Default host RAM budget fallback (`8 GiB`) used only when neither an explicit request budget nor OS memory probing is available.
pub const DEFAULT_STUDIO_HOST_BUDGET_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Default scratch disk budget (`8 GiB`) when no explicit scratch disk override is supplied.
pub const DEFAULT_STUDIO_SCRATCH_DISK_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Default teacher rollout token positions (`41,200`) for distillation scratch planning.
pub const DEFAULT_STUDIO_ROLLOUT_POSITIONS: u64 = 41_200;

const MIN_LEARNING_RATE: f32 = 1.0e-4;
const MAX_LEARNING_RATE: f32 = 1.0;
const DEFAULT_STUDIO_LEARNING_RATE: f32 = 0.08;
const DEFAULT_STUDIO_KL_ALPHA: f32 = 0.70;
const DEFAULT_STUDIO_LORA_RANK: usize = 16;
const DEFAULT_STUDIO_SEQ_LEN: usize = 1024;
const DEFAULT_STUDIO_TEACHER_TOP_K: usize = 128;
const DEFAULT_STUDIO_STEPS: usize = 8;

const TEACHER_POS_BYTES_PER_TOPK: u64 = 6;
const TEACHER_POS_HEADER_BYTES: u64 = 4;

/// Host runtime environment context supplied by FFI, CLI, or embedded callers when planning or executing Studio jobs (`L181.A`).
#[derive(Clone, Default)]
pub struct StudioEnvironment {
    /// Active workspace directory for resolving relative paths.
    pub workdir: Option<PathBuf>,
    /// Shared store directory (`models/`, `adapters/`).
    pub store_dir: Option<PathBuf>,
    /// Currently mounted local model directory, if any.
    pub mounted_model_dir: Option<PathBuf>,
    /// Active GPU compute device (`Vulkan` / `WebGPU`), if initialized.
    pub compute_device: Option<Arc<dyn gpu_compute::ComputeDevice>>,
}

impl std::fmt::Debug for StudioEnvironment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StudioEnvironment")
            .field("workdir", &self.workdir)
            .field("store_dir", &self.store_dir)
            .field("mounted_model_dir", &self.mounted_model_dir)
            .field(
                "has_compute_device",
                &self.compute_device.as_ref().map(|d| d.name()),
            )
            .finish()
    }
}

/// Studio workflow tab identifier (`ModelTrainingStudioSheet`, `docs/design/training_and_quant.md` §9.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrainingStudioWorkflowKind {
    /// Tab 1: `Post-Train from Chats` (`flm finetune --from-conversations`).
    PostTrainChats,
    /// Tab 2: `Teacher -> Student Lab` (`flm distil`).
    TeacherStudentDistil,
    /// Tab 3: `Fine-Tune (QLoRA / MoE / LOMO)` (`flm finetune`).
    FineTuneCheckpoint,
    /// Tab 4: `Pre-Train from Scratch` (`flm pretrain`).
    PretrainFromScratch,
}

impl TrainingStudioWorkflowKind {
    /// Parse a workflow identifier string from `ModelTrainingStudioSheet`.
    ///
    /// # Errors
    /// Returns an error string if `raw` is not one of the four Studio workflows.
    pub fn parse_id(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "post_train_chats" | "post-train-chats" | "chats" => Ok(Self::PostTrainChats),
            "teacher_student_distil" | "teacher-student-distil" | "distil" => {
                Ok(Self::TeacherStudentDistil)
            }
            "fine_tune_checkpoint" | "fine-tune-checkpoint" | "finetune" => {
                Ok(Self::FineTuneCheckpoint)
            }
            "pretrain_from_scratch" | "pretrain-from-scratch" | "pretrain" => {
                Ok(Self::PretrainFromScratch)
            }
            other => Err(format!(
                "unsupported TrainingStudioWorkflowKind '{other}' (expected 'post_train_chats', 'teacher_student_distil', 'fine_tune_checkpoint', or 'pretrain_from_scratch')"
            )),
        }
    }

    /// Canonical string identifier matching `TrainingStudioWorkflowTab.id` in Flutter.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PostTrainChats => "post_train_chats",
            Self::TeacherStudentDistil => "teacher_student_distil",
            Self::FineTuneCheckpoint => "fine_tune_checkpoint",
            Self::PretrainFromScratch => "pretrain_from_scratch",
        }
    }
}

/// Request DTO passed from `ModelTrainingStudioSheet` to `plan_training_studio_job` and `start_training_studio_job` (`L119.B.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingStudioJobRequestDto {
    /// Studio workflow tab (`"post_train_chats"`, `"teacher_student_distil"`, `"fine_tune_checkpoint"`, or `"pretrain_from_scratch"`).
    pub workflow: String,
    /// Base or Student model identifier / path.
    pub model_id: String,
    /// Optional Teacher model identifier / path for `"teacher_student_distil"`.
    pub teacher_model_id: Option<String>,
    /// `ParamFilterMode` slug (`"attn-router-lora"`, `"sparse-expert-lora"`, or `"lomo-full"`).
    pub param_filter: String,
    /// Optional conversation trajectory curation filter (`"passing_tools_diffs"`, `"ensemble_winners_orpo"`, or `"starred_turns"`).
    pub post_train_filter: Option<String>,
    /// Optional post-training objective (`"sft"`, `"orpo"`, or `"dpo"`).
    pub post_train_mode: Option<String>,
    /// Optional from-scratch architecture preset (`"nano-15m"`, `"micro-moe-120m"`, or `"compact-350m"`).
    pub pretrain_arch: Option<String>,
    /// `LoRA` rank $r$ (`16` default).
    pub lora_rank: usize,
    /// Sequence window length (`1024` default).
    pub seq_len: usize,
    /// Teacher top-$K$ truncation count (`64`, `128`, or `256`).
    pub teacher_top_k: usize,
    /// Sparse KL blend weight $\alpha \in [0, 1]$ (`0.7` default).
    pub kl_blend_alpha: f32,
    /// Number of optimization steps (`8` default for quick studio jobs).
    pub steps: usize,
    /// Learning rate (`0.08` default).
    pub learning_rate: f32,
    /// Output adapter or model checkpoint path.
    pub output_path: String,
    /// Optional host RAM budget override in bytes.
    pub host_budget_bytes: Option<u64>,
    /// Optional scratch disk budget override in bytes.
    pub scratch_disk_budget_bytes: Option<u64>,
}

impl Default for TrainingStudioJobRequestDto {
    fn default() -> Self {
        Self {
            workflow: TrainingStudioWorkflowKind::TeacherStudentDistil
                .as_str()
                .to_owned(),
            model_id: "qwen2.5-coder-1.5b-instruct-q4_k_m".to_owned(),
            teacher_model_id: None,
            param_filter: "attn-router-lora".to_owned(),
            post_train_filter: Some("passing_tools_diffs".to_owned()),
            post_train_mode: Some("sft".to_owned()),
            pretrain_arch: Some("micro-moe-120m".to_owned()),
            lora_rank: DEFAULT_STUDIO_LORA_RANK,
            seq_len: DEFAULT_STUDIO_SEQ_LEN,
            teacher_top_k: DEFAULT_STUDIO_TEACHER_TOP_K,
            kl_blend_alpha: DEFAULT_STUDIO_KL_ALPHA,
            steps: DEFAULT_STUDIO_STEPS,
            learning_rate: DEFAULT_STUDIO_LEARNING_RATE,
            output_path: "models/student_distilled.flm".to_owned(),
            host_budget_bytes: None,
            scratch_disk_budget_bytes: None,
        }
    }
}

impl TrainingStudioJobRequestDto {
    /// Clamps finite learning rates into `[1e-4, 1.0]` and replaces `NaN`/`Inf` with `0.08`.
    #[must_use]
    pub const fn sanitized_learning_rate(&self) -> f32 {
        if self.learning_rate.is_finite() {
            self.learning_rate
                .clamp(MIN_LEARNING_RATE, MAX_LEARNING_RATE)
        } else {
            DEFAULT_STUDIO_LEARNING_RATE
        }
    }

    /// Clamps finite KL blend weights into `[0.0, 1.0]` and replaces `NaN`/`Inf` with `0.70`.
    #[must_use]
    pub const fn sanitized_kl_blend_alpha(&self) -> f32 {
        if self.kl_blend_alpha.is_finite() {
            self.kl_blend_alpha.clamp(0.0, 1.0)
        } else {
            DEFAULT_STUDIO_KL_ALPHA
        }
    }
}

/// Pre-flight resource plan DTO returned by [`plan_training_studio_job_with_env`] (`L119.B.4`, §9.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingStudioPlanDto {
    /// Canonical workflow tab ID.
    pub workflow: String,
    /// True if the job fits within the device host RAM, VRAM, and scratch disk budgets.
    pub admitted: bool,
    /// Populated with a human-readable refusal reason if `admitted == false`.
    pub refusal_reason: Option<String>,
    /// Peak host RAM working set in bytes.
    pub host_peak_bytes: u64,
    /// Peak device VRAM working set in bytes.
    pub device_peak_bytes: u64,
    /// Required scratch disk footprint in bytes.
    pub scratch_disk_bytes: u64,
    /// Per-position teacher top-$K$ storage footprint ($6K + 4$ bytes: `388`, `772`, or `1540`).
    pub teacher_bytes_per_position: u64,
    /// Equivalent `flm` CLI command preview string.
    pub cli_command_preview: String,
    /// Concise badge string for the `ModelTrainingStudioSheet` header bar.
    pub summary_badge: String,
}

/// Execution receipt DTO returned by [`start_training_studio_job_with_env`] (`L119.B.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingStudioJobReceiptDto {
    /// Deterministic studio job identifier.
    pub job_id: String,
    /// Canonical workflow tab ID.
    pub workflow: String,
    /// Pre-flight resource plan evaluated before execution.
    pub plan: TrainingStudioPlanDto,
    /// Execution status (`"completed"` or `"refused"`).
    pub status: String,
    /// Completed optimization steps.
    pub completed_steps: usize,
    /// Initial loss or sparse KL divergence before optimization.
    pub initial_metric: f32,
    /// Final loss or sparse KL divergence after optimization (`final_metric < initial_metric`).
    pub final_metric: f32,
    /// Recorded teacher top-$K$ retained probability mass $(1 - \text{tail\_mass})$ for distillation runs.
    pub retained_teacher_mass: Option<f32>,
    /// Output checkpoint or adapter path.
    pub output_path: String,
}

/// Typed error returned by Training Studio and `LoRA` fine-tuning planning/execution (`L166.A.3`, `L181.A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum TrainingStudioError {
    /// Required base, student, or teacher checkpoint path does not exist on disk.
    #[error("checkpoint not found on disk: '{path}'")]
    CheckpointNotFound {
        /// Missing checkpoint path or model identifier.
        path: String,
    },
    /// Checkpoint path exists on disk, but its header or `config.json` is missing, empty, or malformed.
    #[error("invalid or unreadable checkpoint header at '{path}': {detail}")]
    InvalidCheckpointHeader {
        /// Checkpoint path.
        path: String,
        /// Diagnostic detail.
        detail: String,
    },
    /// Required training dataset or corpus path does not exist on disk.
    #[error("training dataset or corpus not found on disk: '{path}'")]
    DatasetNotFound {
        /// Missing dataset or corpus path.
        path: String,
    },
    /// Invalid request configuration parameter.
    #[error("invalid training studio request: {detail}")]
    InvalidRequest {
        /// Diagnostic detail.
        detail: String,
    },
    /// Pre-flight `ResourcePlan` refused the job.
    #[error("training job refused by pre-flight ResourcePlan: {reason}")]
    ResourcePlanRefused {
        /// Refusal reason.
        reason: String,
    },
    /// Underlying `flm_train` execution failure.
    #[error("training execution failed: {detail}")]
    ExecutionFailed {
        /// Diagnostic detail.
        detail: String,
    },
}

/// Compute the per-position byte footprint `6 * K + 4` for `TeacherLogitDataset` (`388 B` at `K = 64`, `772 B` at `K = 128`, `1540 B` at `K = 256`).
#[must_use]
pub const fn compute_teacher_bytes_per_position(top_k: usize) -> u64 {
    TEACHER_POS_BYTES_PER_TOPK
        .saturating_mul(top_k as u64)
        .saturating_add(TEACHER_POS_HEADER_BYTES)
}
