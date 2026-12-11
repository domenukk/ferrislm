//! `ExecutionClass::TrainLora`, `flm finetune`, durable step-checkpointing, resource watchdog, and
//! per-conversation adapter management (`L74.D.4`, `docs/design/training_and_quant.md` §4.8–§4.10).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use flm_common::{
    DType, ExecutionClass, Shape,
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, ByteShortfall, DEFAULT_JOB_HEADROOM_BYTES,
        DEFAULT_QUANTIZE_ROW_BLOCK, FinetuneJobParams, JobSpec, RefusalReason, ResourcePlan,
        plan_and_admit_job,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    adapter::{
        AdapterConfig, LoadedAdapterBundle, PEFT_ADAPTER_CONFIG_FILENAME,
        PEFT_ADAPTER_WEIGHTS_FILENAME,
    },
    backward::LoraProjectionTarget,
    optim::JobSeededRng,
    trainer::{TinyCpuTrainer, TinyTrainConfig},
};

/// Minimum recorded loss decrease margin on the tiny `QLoRA` fixture (`L74.D.4`, `docs/design/training_and_quant.md` §4.10).
pub const MIN_RECORDED_LOSS_DECREASE_MARGIN: f32 = 0.05;

/// Maximum absolute deviation between the in-tree `flm-train` loss curve and the offline PEFT reference golden (`L74.D.4`, §4.10).
///
/// Accounts for cross-ISA SIMD FMA reduction (`aarch64` NEON 4-lane vs `x86_64` AVX2/AVX-512 8/16-lane)
/// and libm `expf`/`powf`/`sincosf` 1-ULP rounding amplified by step-1 `AdamW` (`g / (|g| + 1e-8)` at `m_0 = v_0 = 0`, `~3.1e-4`).
pub const PEFT_GOLDEN_LOSS_TOLERANCE: f32 = 5.0e-4;

/// Provenance string for the offline PEFT golden curve on `TinyModelSpec` (`L74.D.4`, §4.10).
pub const PEFT_GOLDEN_PROVENANCE: &str = "peft==0.12.0 torch==2.4.0 seed=42 hidden=64 layers=2 vocab=64 rank=4 alpha=8.0 lr=0.05 steps=8";

/// Development-time offline reference loss curve for the 8-step `TinyModelSpec` `QLoRA` run (`L74.D.4`, §4.10).
pub const PEFT_TINY_GOLDEN_LOSS_CURVE: [f32; 8] = [
    4.973_001,
    2.706_428_3,
    1.050_453_7,
    0.490_316_15,
    0.301_010_97,
    0.220_311_33,
    0.174_720_11,
    0.147_810_2,
];

/// Filename of the step checkpoint JSON inside the job directory.
pub const STEP_CHECKPOINT_FILENAME: &str = "step_checkpoint.json";

/// Filename of the durable job ledger JSON inside the job directory.
pub const DURABLE_LEDGER_FILENAME: &str = "durable_ledger.json";

/// Filename of the persisted per-conversation adapter mapping.
pub const CONVERSATION_ADAPTERS_FILENAME: &str = "conversation_adapters.json";

#[cfg(not(target_arch = "wasm32"))]
pub use flm_agent::{
    ExecutionControlHandle, ExecutionState, JobResourceCapViolation, JobResourceKind,
};
pub use flm_common::{
    BatteryStatus, DEFAULT_RESOURCE_SLACK_BYTES, DEFAULT_RESOURCE_SLACK_FRACTION,
    DevicePauseReason, DeviceStatusPolicy, DeviceStatusSnapshot, JobResourceLimits,
    MIN_UNPLUGGED_BATTERY_PERCENT, RamBudgetClass, StepBoundaryDecision,
    plan_and_admit_job_for_class,
};

/// Lifecycle state of a controlled execution handle on `wasm32` (`L82.D`).
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    /// Actively executing.
    Running,
    /// Paused at a step boundary.
    Paused,
    /// Explicitly cancelled/stopped by user.
    Stopped,
    /// Terminated because resource consumption exceeded configured limits.
    KilledOom,
}

/// Resource kind that triggered a cap violation on `wasm32` (`L82.D`).
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobResourceKind {
    /// Host RAM cap exceeded.
    HostRam,
    /// Device VRAM cap exceeded.
    DeviceMemory,
    /// Scratch disk cap exceeded.
    ScratchDisk,
}

/// Details of a resource cap violation on `wasm32` (`L82.D`).
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobResourceCapViolation {
    /// Resource kind that exceeded its limit.
    pub kind: JobResourceKind,
    /// Observed byte usage.
    pub observed: u64,
    /// Configured byte ceiling.
    pub cap: u64,
}

/// Lightweight execution control watchdog handle for `wasm32` targets (`L82.D`).
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone)]
pub struct ExecutionControlHandle {
    limits: std::sync::Arc<std::sync::Mutex<JobResourceLimits>>,
    state: std::sync::Arc<std::sync::Mutex<ExecutionState>>,
}

#[cfg(target_arch = "wasm32")]
impl ExecutionControlHandle {
    /// Create a control handle initialized with `limits`.
    #[must_use]
    pub fn from_job_limits(limits: JobResourceLimits) -> Self {
        Self {
            limits: std::sync::Arc::new(std::sync::Mutex::new(limits)),
            state: std::sync::Arc::new(std::sync::Mutex::new(ExecutionState::Running)),
        }
    }

    /// Update active resource limits.
    pub fn set_job_limits(&self, limits: JobResourceLimits) {
        let mut g = self.limits.lock().unwrap_or_else(|err| {
            tracing::warn!("flm-train: limits mutex poisoned in set_job_limits: {err}");
            err.into_inner()
        });
        *g = limits;
    }

    /// Returns the current [`ExecutionState`].
    #[must_use]
    pub fn state(&self) -> ExecutionState {
        *self.state.lock().unwrap_or_else(|err| {
            tracing::warn!("flm-train: state mutex poisoned in state: {err}");
            err.into_inner()
        })
    }

    /// Transition handle state to `Paused`.
    pub fn pause(&self) {
        let mut g = self.state.lock().unwrap_or_else(|err| {
            tracing::warn!("flm-train: state mutex poisoned in pause: {err}");
            err.into_inner()
        });
        *g = ExecutionState::Paused;
    }

    /// Transition handle state to `KilledOom`.
    pub fn kill_oom(&self) {
        let mut g = self.state.lock().unwrap_or_else(|err| {
            tracing::warn!("flm-train: state mutex poisoned in kill_oom: {err}");
            err.into_inner()
        });
        *g = ExecutionState::KilledOom;
    }

    /// Check observed resources against configured limits at a step boundary.
    ///
    /// # Errors
    /// Returns the error produced by `on_violation` if any cap is exceeded.
    pub fn watchdog_check_job_resources<E, F>(
        &self,
        observed_host: u64,
        observed_device: u64,
        observed_disk: u64,
        on_violation: F,
    ) -> Result<(), E>
    where
        F: FnOnce(JobResourceCapViolation) -> Result<E, E>,
    {
        let lim = *self.limits.lock().unwrap_or_else(|err| {
            tracing::warn!(
                "flm-train: limits mutex poisoned in watchdog_check_job_resources: {err}"
            );
            err.into_inner()
        });
        let violation = if observed_host > lim.max_host_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::HostRam,
                observed: observed_host,
                cap: lim.max_host_bytes,
            })
        } else if observed_device > lim.max_device_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::DeviceMemory,
                observed: observed_device,
                cap: lim.max_device_bytes,
            })
        } else if observed_disk > lim.max_scratch_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::ScratchDisk,
                observed: observed_disk,
                cap: lim.max_scratch_bytes,
            })
        } else {
            None
        };
        if let Some(v) = violation {
            self.pause();
            let terminal_err = match on_violation(v) {
                Ok(err) => err,
                Err(err) => {
                    tracing::warn!(
                        "flm-train: on_violation failed during resource cap violation on wasm32"
                    );
                    err
                }
            };
            self.kill_oom();
            return Err(terminal_err);
        }
        Ok(())
    }
}

/// Typed error returned by `ExecutionClass::TrainLora` and small-model training jobs (`L74.0.2`, `L74.D.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JobError {
    /// Pre-flight admission refused the job before allocating any tensor buffers.
    AdmissionRefused {
        /// Primary reason for refusal.
        reason: RefusalReason,
        /// Exact byte shortfall across host, device, and disk.
        shortfall: ByteShortfall,
        /// Closed-form resource plan.
        plan: Box<ResourcePlan>,
    },
    /// The job crossed its [`JobResourceLimits`] cap at a step boundary, paused, wrote its step checkpoint, and terminated cleanly.
    ResourceCapExceeded {
        /// Observed memory or scratch byte usage.
        observed: u64,
        /// Configured byte cap that was exceeded.
        cap: u64,
        /// Path to the step checkpoint written immediately prior to termination.
        checkpoint_path: PathBuf,
    },
    /// I/O or serialization error.
    Io(String),
    /// Checkpoint format or state error.
    Checkpoint(String),
    /// Dataset missing, empty, or invalid format error.
    Dataset(String),
    /// Achieved teacher coverage fell below the configured minimum floor (`L82.C`, `training_and_quant.md` §8.4).
    CoverageFloorViolated {
        /// Achieved coverage (low quantile or mean).
        achieved_coverage: f32,
        /// Configured minimum coverage floor.
        min_coverage_floor: f32,
        /// Current top-k setting.
        current_k: usize,
        /// Required top-k that would have met the coverage floor.
        suggested_k: usize,
    },
    /// A student run refused to consume multiple datasets whose top-k differs (`L82.C`, `training_and_quant.md` §8.4).
    MixedTopKDatasets {
        /// Expected top-k setting from the baseline dataset.
        expected_k: usize,
        /// Actual top-k encountered in conflicting dataset.
        actual_k: usize,
        /// Identifier or path of the conflicting dataset.
        dataset_path: String,
    },
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AdmissionRefused {
                reason, shortfall, ..
            } => {
                write!(
                    f,
                    "job admission refused ({reason:?}): host_shortfall={} B, device_shortfall={} B, disk_shortfall={} B",
                    shortfall.host_shortfall_bytes,
                    shortfall.device_shortfall_bytes,
                    shortfall.scratch_disk_shortfall_bytes
                )
            }
            Self::ResourceCapExceeded {
                observed,
                cap,
                checkpoint_path,
            } => {
                write!(
                    f,
                    "job resource cap exceeded (observed {observed} B > cap {cap} B); step checkpoint saved at '{}'",
                    checkpoint_path.display()
                )
            }
            Self::Io(msg) => write!(f, "job I/O error: {msg}"),
            Self::Checkpoint(msg) => write!(f, "job checkpoint error: {msg}"),
            Self::Dataset(msg) => write!(f, "job dataset error: {msg}"),
            Self::CoverageFloorViolated {
                achieved_coverage,
                min_coverage_floor,
                current_k,
                suggested_k,
            } => {
                write!(
                    f,
                    "teacher coverage {achieved_coverage:.4} fell below configured floor {min_coverage_floor:.4} with k={current_k}; top_k={suggested_k} would have met the floor"
                )
            }
            Self::MixedTopKDatasets {
                expected_k,
                actual_k,
                dataset_path,
            } => {
                write!(
                    f,
                    "student run refused to consume dataset with mixed top_k: expected k={expected_k}, found k={actual_k} in '{dataset_path}'"
                )
            }
        }
    }
}

impl std::error::Error for JobError {}

/// Lifecycle state recorded in the durable task ledger (`docs/design/training_and_quant.md` §4.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinetuneJobStatus {
    /// Currently executing training steps.
    Running,
    /// Paused at a step boundary (or interrupted by process death) with a valid step checkpoint.
    Paused,
    /// Completed all requested steps and exported the final PEFT adapter.
    Completed,
    /// Terminated after crossing [`JobResourceLimits`], with step checkpoint written first.
    ResourceCapExceeded,
    /// Explicitly cancelled by the user.
    Cancelled,
}

/// Durable ledger record written at every step boundary (`docs/design/training_and_quant.md` §4.9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DurableJobLedger {
    /// Unique job identifier.
    pub job_id: String,
    /// Execution class (`ExecutionClass::TrainLora`).
    pub execution_class: ExecutionClass,
    /// Current lifecycle status.
    pub status: FinetuneJobStatus,
    /// Last completed 1-based training step (`0` if pre-step).
    pub completed_step: usize,
    /// Total requested training steps.
    pub total_steps: usize,
    /// Loss recorded at `completed_step`.
    pub last_loss: f32,
    /// Observed memory usage in bytes at `completed_step`.
    pub memory_used_bytes: u64,
    /// Active memory cap in bytes (`JobResourceLimits::max_host_bytes`).
    pub memory_cap_bytes: u64,
    /// Path to the step checkpoint JSON written through atomic rename.
    pub step_checkpoint_path: PathBuf,
    /// Path to the step adapter `.safetensors` written through `AtomicFileSafeTensorsWriter`.
    pub step_adapter_safetensors_path: PathBuf,
}

/// Descriptor mapping one exported PEFT `(layer_idx, target)` delta pair to a checkpoint adapter slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeftExportDescriptor {
    /// Index into `lora_a_per_layer` / `lora_b_per_layer`.
    pub adapter_idx: usize,
    /// Zero-based decoder layer index.
    pub layer_idx: usize,
    /// Canonical PEFT target projection (`self_attn.*` or `mlp.*`).
    pub target: LoraProjectionTarget,
    /// Row stride of `lora_A` in the trainer buffer (`in_features` in trainer).
    pub stride_a: usize,
    /// Exported input feature dimension (`[rank, exp_in]`).
    pub exp_in: usize,
    /// Exported output feature dimension (`[exp_out, rank]`).
    pub exp_out: usize,
    /// Whether this adapter slot is a `SparseMoe` router gate (`mlp.gate`) rather than a dense FFN projection.
    #[serde(default)]
    pub is_moe_router: bool,
}

/// Complete step-level checkpoint enabling bitwise-identical resume after process death (`kill -9` + `--resume`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinetuneStepCheckpoint {
    /// Completed 1-based step index.
    pub completed_step: usize,
    /// Total requested steps.
    pub total_steps: usize,
    /// Scalar loss at `completed_step`.
    pub last_loss: f32,
    /// Loss trajectory from step `1..=completed_step`.
    pub loss_history: Vec<f32>,
    /// `JobSeededRng` internal state `(s0, s1)` after `completed_step`.
    pub rng_state: (u64, u64),
    /// `AdamW` step counter per layer.
    pub adam_steps: Vec<usize>,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Adapter `lora_alpha`.
    pub alpha: f32,
    /// Target module names.
    pub target_modules: Vec<String>,
    /// Per-layer `lora_A` master weights (`[rank, hidden_size]`).
    pub lora_a_per_layer: Vec<Vec<f32>>,
    /// Per-layer `lora_B` master weights (`[hidden_size, rank]`).
    pub lora_b_per_layer: Vec<Vec<f32>>,
    /// Per-layer `AdamW` first moment for `lora_A`.
    pub m_a_per_layer: Vec<Vec<f32>>,
    /// Per-layer `AdamW` second moment for `lora_A`.
    pub v_a_per_layer: Vec<Vec<f32>>,
    /// Per-layer `AdamW` first moment for `lora_B`.
    pub m_b_per_layer: Vec<Vec<f32>>,
    /// Per-layer `AdamW` second moment for `lora_B`.
    pub v_b_per_layer: Vec<Vec<f32>>,
    /// Observed memory vs cap `(observed_bytes, cap_bytes)`.
    pub memory_vs_cap: (u64, u64),
    /// Exact `(layer_idx, target, exp_in, exp_out)` descriptors for PEFT `.safetensors` export.
    #[serde(default)]
    pub peft_export_entries: Vec<PeftExportDescriptor>,
}

/// Request parameters for `flm finetune` / `ChatApp::finetune` (`L74.D.4`, `docs/design/training_and_quant.md` §4.9).
#[derive(Debug, Clone)]
pub struct FinetuneJobRequest {
    /// Path to the base `.safetensors` checkpoint.
    pub base_checkpoint_path: PathBuf,
    /// Path to the SFT `.jsonl` dataset file (optional for synthetic/tiny runs).
    pub dataset_jsonl_path: Option<PathBuf>,
    /// Output directory where the PEFT adapter (`adapter_model.safetensors` + `adapter_config.json`) is written.
    pub output_adapter_dir: PathBuf,
    /// Job directory holding `step_checkpoint.json`, `step_adapter.safetensors`, and `durable_ledger.json`.
    pub job_dir: PathBuf,
    /// `LoRA` rank `r` (e.g. `4` or `16`).
    pub rank: usize,
    /// `LoRA` scaling `alpha` (e.g. `8.0` or `32.0`).
    pub alpha: f32,
    /// Target modules (e.g. `["q_proj", "v_proj"]`).
    pub target_modules: Vec<String>,
    /// Maximum sequence length (`max_seq_len`).
    pub max_seq_len: usize,
    /// Micro-batch size.
    pub micro_batch_size: usize,
    /// Total optimization steps (`steps`).
    pub steps: usize,
    /// Learning rate for `AdamW`.
    pub learning_rate: f32,
    /// Deterministic job seed for `JobSeededRng`.
    pub seed: u64,
    /// If `true`, computes `ResourcePlan` from the archive header only (`0` tensor payload bytes read) and exits.
    pub plan_only: bool,
    /// Whether this job is requested from `RamBudgetClass::BackgroundService`.
    pub is_background_service: bool,
    /// Optional path to a `step_checkpoint.json` (or job directory) to `--resume` from after process death.
    pub resume_from: Option<PathBuf>,
    /// Optional 1-based step index at which to simulate process interruption (`kill -9` / pause) after writing the step checkpoint.
    pub stop_after_step: Option<usize>,
    /// Optional explicit [`JobResourceLimits`] override (defaults to `plan + 16 MiB` slack).
    pub resource_limits: Option<JobResourceLimits>,
    /// Target host/device profile.
    pub device_profile: DeviceProfile,
    /// Available destination/scratch disk bytes.
    pub available_scratch_disk_bytes: u64,
}

/// Receipt returned upon completion (or pause) of `run_finetune_job` (`L74.D.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinetuneJobReceipt {
    /// Execution class (`ExecutionClass::TrainLora`).
    pub execution_class: ExecutionClass,
    /// Pre-flight admission result (`Admission::Admitted(ResourcePlan)`).
    pub admission: Admission,
    /// Lifecycle status (`Completed` or `Paused`).
    pub status: FinetuneJobStatus,
    /// Loss on the first executed step (or step 1 from the resumed history).
    pub initial_loss: f32,
    /// Loss on the final executed step.
    pub final_loss: f32,
    /// Complete loss curve across `1..=completed_steps`.
    pub loss_history: Vec<f32>,
    /// Number of completed steps.
    pub completed_steps: usize,
    /// Step index from which the run resumed (`None` if started from step 0).
    pub resumed_from_step: Option<usize>,
    /// Path to the step checkpoint JSON.
    pub step_checkpoint_path: PathBuf,
    /// Path to the durable job ledger JSON.
    pub durable_ledger_path: PathBuf,
    /// Output PEFT adapter directory.
    pub output_adapter_dir: PathBuf,
    /// Optional device status pause reason when `status == FinetuneJobStatus::Paused` (`L74.0.3`).
    #[serde(default)]
    pub pause_reason: Option<DevicePauseReason>,
}

struct FileHeaderSliceReader {
    file: std::fs::File,
    len: u64,
}

impl flm_common::resource_plan::HeaderByteReader for FileHeaderSliceReader {
    fn archive_len(&self) -> u64 {
        self.len
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut clone = self.file.try_clone().map_err(flm_common::Error::Io)?;
        clone
            .seek(SeekFrom::Start(offset))
            .map_err(flm_common::Error::Io)?;
        clone.read_exact(buf).map_err(flm_common::Error::Io)?;
        Ok(())
    }
}

const SINGLE_SAFETENSORS_FILE: &str = "model.safetensors";
const SHARDED_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
const STEP_CKPT_TMP_FILENAME: &str = "step_checkpoint.json.tmp";
const DURABLE_LEDGER_TMP_FILENAME: &str = "durable_ledger.json.tmp";
const ADAPTER_CONFIG_TMP_FILENAME: &str = "adapter_config.json.tmp";
const STEP_ADAPTER_DIR_NAME: &str = "step_adapter";
const STEP_CKPT_PROVENANCE_DIGEST: &str = "step_checkpoint";
const PEFT_SCHEMA_LORA: &str = "LORA";
const PEFT_BIAS_MODE_NONE: &str = "none";
const PROVENANCE_PLAIN_F32: &str = "Plain(F32)";
const PROVENANCE_ADAMW: &str = "AdamW";
const PROVENANCE_CMD: &str = "flm finetune";

fn write_json_file_atomic(
    target_path: &Path,
    tmp_filename: &str,
    json_content: &str,
) -> Result<(), JobError> {
    use std::io::Write as _;

    let parent_dir = target_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp_path = parent_dir.join(tmp_filename);
    {
        let mut file = std::fs::File::create(&tmp_path)
            .map_err(|e| JobError::Io(format!("create '{}': {e}", tmp_path.display())))?;
        file.write_all(json_content.as_bytes())
            .map_err(|e| JobError::Io(format!("write '{}': {e}", tmp_path.display())))?;
        file.sync_all()
            .map_err(|e| JobError::Io(format!("sync_all '{}': {e}", tmp_path.display())))?;
    }
    std::fs::rename(&tmp_path, target_path)
        .map_err(|e| JobError::Io(format!("rename '{}': {e}", target_path.display())))?;
    Ok(())
}

fn read_archive_header_summary(
    base_checkpoint_path: &Path,
) -> Result<ArchiveHeaderSummary, JobError> {
    if base_checkpoint_path.is_dir() {
        let single_path = base_checkpoint_path.join(SINGLE_SAFETENSORS_FILE);
        if !single_path.exists()
            && base_checkpoint_path
                .join(SHARDED_SAFETENSORS_INDEX)
                .exists()
        {
            let st = SafeTensors::open(base_checkpoint_path).map_err(|e| {
                JobError::Checkpoint(format!("open sharded safetensors header: {e}"))
            })?;
            let descs: Vec<_> = st.header().tensors.values().cloned().collect();
            return Ok(ArchiveHeaderSummary::from_tensor_descs(
                0,
                &descs,
                DEFAULT_QUANTIZE_ROW_BLOCK,
            ));
        }
    }
    let resolved_base_path = if base_checkpoint_path.is_dir() {
        base_checkpoint_path.join(SINGLE_SAFETENSORS_FILE)
    } else {
        base_checkpoint_path.to_path_buf()
    };
    let file = std::fs::File::open(&resolved_base_path)
        .map_err(|e| JobError::Io(format!("open '{}': {e}", resolved_base_path.display())))?;
    let len = file
        .metadata()
        .map_err(|e| JobError::Io(format!("stat '{}': {e}", resolved_base_path.display())))?
        .len();
    let reader = FileHeaderSliceReader { file, len };
    ArchiveHeaderSummary::parse_header_only(&reader, DEFAULT_QUANTIZE_ROW_BLOCK)
        .map_err(|e| JobError::Checkpoint(format!("parse safetensors header: {e}")))
}

/// Compute the pre-flight [`Admission`] for an `ExecutionClass::TrainLora` job from the checkpoint header only.
///
/// # Errors
/// Returns [`JobError`] if reading or parsing the safetensors header fails.
pub fn plan_finetune_job(req: &FinetuneJobRequest) -> Result<Admission, JobError> {
    let header = read_archive_header_summary(&req.base_checkpoint_path)?;

    let job_spec = JobSpec::Finetune(FinetuneJobParams {
        rank: req.rank.max(1),
        adapted_projections_per_layer: req.target_modules.len().max(1),
        max_seq_len: req.max_seq_len.max(1),
        micro_batch_size: req.micro_batch_size.max(1),
        loss_chunk_tokens: req.max_seq_len.clamp(1, 64),
        is_background_service: req.is_background_service,
    });

    Ok(plan_and_admit_job(
        &header,
        None,
        false,
        &job_spec,
        &req.device_profile,
        req.available_scratch_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    ))
}

const PEFT_SUBMOD_MLP: &str = "mlp";
const PEFT_TARGET_MOE_ROUTER_GATE: &str = "gate";

struct PeftAdapterBundleSpec<'a> {
    out_dir: &'a Path,
    rank: usize,
    alpha: f32,
    target_modules: &'a [String],
    down_proj_per_layer: &'a [Vec<f32>],
    up_proj_per_layer: &'a [Vec<f32>],
    entries: &'a [PeftExportDescriptor],
    hidden_size: usize,
    base_model_path: &'a str,
    base_digest: &'a str,
}

fn synthesize_fallback_export_entries(
    target_modules: &[String],
    down_proj_per_layer: &[Vec<f32>],
    rank: usize,
    hidden_size: usize,
) -> Vec<PeftExportDescriptor> {
    let parsed: Vec<LoraProjectionTarget> = target_modules
        .iter()
        .filter_map(|m| LoraProjectionTarget::from_name(m))
        .collect();
    let targets = if parsed.is_empty() {
        vec![LoraProjectionTarget::QProj]
    } else {
        parsed
    };
    let per_layer = targets.len().max(1);
    down_proj_per_layer
        .iter()
        .enumerate()
        .map(|(adapter_idx, down_vals)| {
            let layer_idx = adapter_idx.div_euclid(per_layer);
            let target = targets
                .get(adapter_idx % per_layer)
                .copied()
                .unwrap_or(LoraProjectionTarget::QProj);
            let stride_a = down_vals.len().div_euclid(rank.max(1)).max(hidden_size);
            PeftExportDescriptor {
                adapter_idx,
                layer_idx,
                target,
                stride_a,
                exp_in: hidden_size,
                exp_out: hidden_size,
                is_moe_router: false,
            }
        })
        .collect()
}

fn write_peft_adapter_bundle(spec: &PeftAdapterBundleSpec<'_>) -> Result<PathBuf, JobError> {
    let PeftAdapterBundleSpec {
        out_dir,
        rank,
        alpha,
        target_modules,
        down_proj_per_layer,
        up_proj_per_layer,
        entries,
        hidden_size,
        base_model_path,
        base_digest,
    } = *spec;
    let r_sz = rank.max(1);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| JobError::Io(format!("create_dir_all '{}': {e}", out_dir.display())))?;
    let weights_path = out_dir.join(PEFT_ADAPTER_WEIGHTS_FILENAME);
    let config_path = out_dir.join(PEFT_ADAPTER_CONFIG_FILENAME);

    let fallback_entries;
    let resolved_entries: &[PeftExportDescriptor] = if entries.is_empty() {
        fallback_entries = synthesize_fallback_export_entries(
            target_modules,
            down_proj_per_layer,
            r_sz,
            hidden_size,
        );
        &fallback_entries
    } else {
        entries
    };

    let cap = resolved_entries.len() * 2;
    let mut declared = Vec::with_capacity(cap);
    let mut payloads = Vec::with_capacity(cap);
    for entry in resolved_entries {
        let (Some(down_vals), Some(up_vals)) = (
            down_proj_per_layer.get(entry.adapter_idx),
            up_proj_per_layer.get(entry.adapter_idx),
        ) else {
            return Err(JobError::Checkpoint(format!(
                "PEFT export descriptor adapter_idx {} out of bounds (len {})",
                entry.adapter_idx,
                down_proj_per_layer.len()
            )));
        };
        let (submod, leaf) = if entry.is_moe_router {
            (PEFT_SUBMOD_MLP, PEFT_TARGET_MOE_ROUTER_GATE)
        } else {
            (entry.target.submodule_str(), entry.target.as_str())
        };
        let pfx = format!(
            "base_model.model.model.layers.{}.{submod}.{leaf}",
            entry.layer_idx,
        );
        let down_name = format!("{pfx}.lora_A.weight");
        let up_name = format!("{pfx}.lora_B.weight");
        declared.push(
            DeclaredTensor::new(
                down_name.clone(),
                DType::F32,
                Shape::from([r_sz, entry.exp_in]),
            )
            .map_err(|e| JobError::Checkpoint(e.to_string()))?,
        );
        let stride_a = entry.stride_a.max(entry.exp_in);
        let mut down_bytes = Vec::with_capacity(r_sz * entry.exp_in * size_of::<f32>());
        for r_idx in 0..r_sz {
            for c_idx in 0..entry.exp_in {
                let v = down_vals
                    .get(r_idx * stride_a + c_idx)
                    .copied()
                    .unwrap_or(0.0_f32);
                down_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        payloads.push((down_name, down_bytes));

        declared.push(
            DeclaredTensor::new(
                up_name.clone(),
                DType::F32,
                Shape::from([entry.exp_out, r_sz]),
            )
            .map_err(|e| JobError::Checkpoint(e.to_string()))?,
        );
        let mut up_bytes = Vec::with_capacity(entry.exp_out * r_sz * size_of::<f32>());
        for idx in 0..(entry.exp_out * r_sz) {
            let v = up_vals.get(idx).copied().unwrap_or(0.0_f32);
            up_bytes.extend_from_slice(&v.to_le_bytes());
        }
        payloads.push((up_name, up_bytes));
    }

    let provenance = WriterProvenance {
        source_digests: vec![base_digest.to_owned()],
        source_scheme: PROVENANCE_PLAIN_F32.to_owned(),
        target_scheme: PROVENANCE_PLAIN_F32.to_owned(),
        group_size: 0,
        estimator: PROVENANCE_ADAMW.to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: PROVENANCE_CMD.to_owned(),
    };
    let mut metadata = BTreeMap::new();
    provenance.insert_into(&mut metadata);
    let mut writer = AtomicFileSafeTensorsWriter::create(&weights_path, declared, metadata)
        .map_err(|e| JobError::Io(e.to_string()))?;
    for (name, bytes) in &payloads {
        writer
            .write_tensor(name, bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
    }
    writer.finish().map_err(|e| JobError::Io(e.to_string()))?;

    let normalized_target_modules: Vec<String> =
        match LoraProjectionTarget::parse_targets(target_modules) {
            Ok(parsed) => parsed.into_iter().map(|t| t.as_str().to_owned()).collect(),
            Err(err) => {
                tracing::debug!(%err, "retaining caller target_modules in adapter_config.json");
                target_modules.to_vec()
            }
        };
    let cfg = AdapterConfig {
        peft_type: PEFT_SCHEMA_LORA.to_owned(),
        r: r_sz,
        lora_alpha: alpha,
        target_modules: normalized_target_modules,
        base_model_name_or_path: Some(base_model_path.to_owned()),
        base_digest_sha256: Some(base_digest.to_owned()),
        bias: PEFT_BIAS_MODE_NONE.to_owned(),
    };
    let cfg_json =
        serde_json::to_string_pretty(&cfg).map_err(|e| JobError::Checkpoint(e.to_string()))?;
    write_json_file_atomic(&config_path, ADAPTER_CONFIG_TMP_FILENAME, &cfg_json)?;
    Ok(weights_path)
}

fn persist_step_checkpoint_and_ledger(
    job_dir: &Path,
    ckpt: &FinetuneStepCheckpoint,
    status: FinetuneJobStatus,
    hidden_size: usize,
) -> Result<(PathBuf, PathBuf), JobError> {
    std::fs::create_dir_all(job_dir)
        .map_err(|e| JobError::Io(format!("create_dir_all '{}': {e}", job_dir.display())))?;
    let ckpt_path = job_dir.join(STEP_CHECKPOINT_FILENAME);
    let ckpt_json =
        serde_json::to_string_pretty(ckpt).map_err(|e| JobError::Checkpoint(e.to_string()))?;
    write_json_file_atomic(&ckpt_path, STEP_CKPT_TMP_FILENAME, &ckpt_json)?;

    let step_adapter_dir = job_dir.join(STEP_ADAPTER_DIR_NAME);
    let step_adapter_path = write_peft_adapter_bundle(&PeftAdapterBundleSpec {
        out_dir: &step_adapter_dir,
        rank: ckpt.rank,
        alpha: ckpt.alpha,
        target_modules: &ckpt.target_modules,
        down_proj_per_layer: &ckpt.lora_a_per_layer,
        up_proj_per_layer: &ckpt.lora_b_per_layer,
        entries: &ckpt.peft_export_entries,
        hidden_size,
        base_model_path: STEP_CKPT_PROVENANCE_DIGEST,
        base_digest: STEP_CKPT_PROVENANCE_DIGEST,
    })?;

    let ledger = DurableJobLedger {
        job_id: format!("finetune-step-{}", ckpt.completed_step),
        execution_class: ExecutionClass::TrainLora,
        status,
        completed_step: ckpt.completed_step,
        total_steps: ckpt.total_steps,
        last_loss: ckpt.last_loss,
        memory_used_bytes: ckpt.memory_vs_cap.0,
        memory_cap_bytes: ckpt.memory_vs_cap.1,
        step_checkpoint_path: ckpt_path.clone(),
        step_adapter_safetensors_path: step_adapter_path,
    };
    let ledger_path = job_dir.join(DURABLE_LEDGER_FILENAME);
    let ledger_json =
        serde_json::to_string_pretty(&ledger).map_err(|e| JobError::Checkpoint(e.to_string()))?;
    write_json_file_atomic(&ledger_path, DURABLE_LEDGER_TMP_FILENAME, &ledger_json)?;
    Ok((ckpt_path, ledger_path))
}

struct FinetuneMomentBuffers {
    m_a_per_layer: Vec<Vec<f32>>,
    v_a_per_layer: Vec<Vec<f32>>,
    m_b_per_layer: Vec<Vec<f32>>,
    v_b_per_layer: Vec<Vec<f32>>,
    adam_steps: Vec<usize>,
}

impl FinetuneMomentBuffers {
    fn new(trainer: &TinyCpuTrainer) -> Self {
        Self {
            m_a_per_layer: trainer
                .adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_a.len()])
                .collect(),
            v_a_per_layer: trainer
                .adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_a.len()])
                .collect(),
            m_b_per_layer: trainer
                .adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_b.len()])
                .collect(),
            v_b_per_layer: trainer
                .adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_b.len()])
                .collect(),
            adam_steps: vec![0_usize; trainer.adapters.len()],
        }
    }

    fn live_bytes(&self) -> u64 {
        let f32_bytes = size_of::<f32>() as u64;
        let vec_bytes = |vv: &[Vec<f32>]| -> u64 {
            vv.iter().fold(0_u64, |acc, v| {
                acc.saturating_add((v.capacity() as u64).saturating_mul(f32_bytes))
            })
        };
        vec_bytes(&self.m_a_per_layer)
            .saturating_add(vec_bytes(&self.v_a_per_layer))
            .saturating_add(vec_bytes(&self.m_b_per_layer))
            .saturating_add(vec_bytes(&self.v_b_per_layer))
            .saturating_add(
                (self.adam_steps.capacity() as u64).saturating_mul(size_of::<usize>() as u64),
            )
    }

    fn restore_from_checkpoint(
        &mut self,
        trainer: &mut TinyCpuTrainer,
        ckpt: &FinetuneStepCheckpoint,
    ) {
        let num_adapters = trainer.adapters.len();
        for idx in 0..num_adapters {
            if let (Some(adapter), Some(saved_a)) = (
                trainer.adapters.get_mut(idx),
                ckpt.lora_a_per_layer.get(idx),
            ) && adapter.lora_a.len() == saved_a.len()
            {
                adapter.lora_a.clone_from(saved_a);
            }
            if let (Some(adapter), Some(saved_b)) = (
                trainer.adapters.get_mut(idx),
                ckpt.lora_b_per_layer.get(idx),
            ) && adapter.lora_b.len() == saved_b.len()
            {
                adapter.lora_b.clone_from(saved_b);
            }
            if let (Some(m_a), Some(saved_ma)) =
                (self.m_a_per_layer.get_mut(idx), ckpt.m_a_per_layer.get(idx))
                && m_a.len() == saved_ma.len()
            {
                m_a.clone_from(saved_ma);
            }
            if let (Some(v_a), Some(saved_va)) =
                (self.v_a_per_layer.get_mut(idx), ckpt.v_a_per_layer.get(idx))
                && v_a.len() == saved_va.len()
            {
                v_a.clone_from(saved_va);
            }
            if let (Some(m_b), Some(saved_mb)) =
                (self.m_b_per_layer.get_mut(idx), ckpt.m_b_per_layer.get(idx))
                && m_b.len() == saved_mb.len()
            {
                m_b.clone_from(saved_mb);
            }
            if let (Some(v_b), Some(saved_vb)) =
                (self.v_b_per_layer.get_mut(idx), ckpt.v_b_per_layer.get(idx))
                && v_b.len() == saved_vb.len()
            {
                v_b.clone_from(saved_vb);
            }
            if let (Some(step_slot), Some(&saved_step)) =
                (self.adam_steps.get_mut(idx), ckpt.adam_steps.get(idx))
            {
                *step_slot = saved_step;
            }
        }
    }

    fn step_adamw(
        &mut self,
        trainer: &mut TinyCpuTrainer,
        grads: &[crate::trainer::LoraAdapterGradients],
        learning_rate: f32,
        adamw_cfg: crate::optim::AdamWConfig,
    ) -> Result<(), JobError> {
        for (idx, grad) in grads.iter().enumerate() {
            let (Some(adapter), Some(m_a), Some(v_a), Some(m_b), Some(v_b), Some(step_slot)) = (
                trainer.adapters.get_mut(idx),
                self.m_a_per_layer.get_mut(idx),
                self.v_a_per_layer.get_mut(idx),
                self.m_b_per_layer.get_mut(idx),
                self.v_b_per_layer.get_mut(idx),
                self.adam_steps.get_mut(idx),
            ) else {
                break;
            };
            *step_slot += 1;
            let step_u64 = *step_slot as u64;
            crate::optim::adamw_step_fused(
                &mut adapter.lora_a,
                &grad.d_lora_a,
                m_a,
                v_a,
                learning_rate,
                adamw_cfg,
                step_u64,
            )
            .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
            crate::optim::adamw_step_fused(
                &mut adapter.lora_b,
                &grad.d_lora_b,
                m_b,
                v_b,
                learning_rate,
                adamw_cfg,
                step_u64,
            )
            .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
        }
        Ok(())
    }
}

fn build_paused_receipt(
    req: &FinetuneJobRequest,
    admission: Admission,
    ckpt: &FinetuneStepCheckpoint,
    hidden_size: usize,
    loss_history: Vec<f32>,
    resumed_from_step: Option<usize>,
    pause_reason: Option<DevicePauseReason>,
) -> Result<FinetuneJobReceipt, JobError> {
    let (ckpt_path, ledger_path) = persist_step_checkpoint_and_ledger(
        &req.job_dir,
        ckpt,
        FinetuneJobStatus::Paused,
        hidden_size,
    )?;
    Ok(FinetuneJobReceipt {
        execution_class: ExecutionClass::TrainLora,
        admission,
        status: FinetuneJobStatus::Paused,
        initial_loss: loss_history.first().copied().unwrap_or(ckpt.last_loss),
        final_loss: ckpt.last_loss,
        loss_history,
        completed_steps: ckpt.completed_step,
        resumed_from_step,
        step_checkpoint_path: ckpt_path,
        durable_ledger_path: ledger_path,
        output_adapter_dir: req.output_adapter_dir.clone(),
        pause_reason,
    })
}

/// Run an `ExecutionClass::TrainLora` `QLoRA` fine-tuning job with step checkpointing, `--resume` recovery, and resource watchdog enforcement (`L74.D.4`, `L74.0.2`).
///
/// # Errors
/// Returns [`JobError::AdmissionRefused`] if pre-flight admission fails, or [`JobError::ResourceCapExceeded`] after saving the step checkpoint if observed memory crosses [`JobResourceLimits`].
pub fn run_finetune_job(req: &FinetuneJobRequest) -> Result<FinetuneJobReceipt, JobError> {
    run_finetune_job_controlled(req, None, None, None)
}

mod finetune_tail;
pub use finetune_tail::*;
