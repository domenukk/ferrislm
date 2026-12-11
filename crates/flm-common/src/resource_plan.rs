//! Closed-form pre-flight resource planner and admission gate (`docs/design/training_and_quant.md` §2.1, `L74.0.1`).
//!
//! Computes exact host RAM, device memory, and scratch-disk byte estimates for `quantize`, `finetune`,
//! `train-head`, and `distil` jobs from **only** the safetensors archive header, job parameters, and
//! [`DeviceProfile`] / [`FeasibilityFloor`], admitting or refusing with an exact [`ByteShortfall`] and
//! per-term [`PlanBreakdown`] before any tensor payload byte is read or allocated.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    DType, Error, Result, Shape, TensorDesc,
    policy::{
        DEFAULT_IO_THREADS, DeviceProfile, FeasibilityFloor, MemoryArchitecture, MemoryPressure,
        SessionShape, ThermalState, compute_feasibility_floor,
    },
    spec::ModelSpec,
};

/// Default OS safety headroom reserved below `DeviceProfile::memory::available_budget_bytes` (`64 MiB`).
pub const DEFAULT_JOB_HEADROOM_BYTES: u64 = 64 * 1024 * 1024;

/// Streaming writer chunk and staging buffer size (`64 KiB`).
pub const WRITER_STREAM_BUFFER_BYTES: u64 = 64 * 1024;

/// Default row block height used by streaming quantization (`256` rows).
pub const DEFAULT_QUANTIZE_ROW_BLOCK: usize = 256;

/// Size in bytes of an `f32` master parameter, gradient, or activation element.
pub const F32_ELEM_BYTES: u64 = 4;

/// Multiplier for `AdamW` trainable parameter state: `f32` master weight + `f32` grad + `f32` `m` + `f32` `v` = 4 words (`16` bytes/param), split as `2` words (`master + grad`) and `2` words (`m + v`).
pub const MASTER_AND_GRAD_WORDS_PER_PARAM: u64 = 2;

/// Number of `f32` optimizer moment tensors per trainable parameter in `AdamW` (`m` and `v`).
pub const ADAMW_MOMENT_WORDS_PER_PARAM: u64 = 2;

/// Safetensors header length prefix size (`8` bytes little-endian `u64`).
pub const SAFETENSORS_HEADER_LEN_PREFIX_BYTES: usize = size_of::<u64>();

/// Safetensors header length prefix size (`8` bytes little-endian `u64`).
pub const HEADER_PREFIX_LEN: usize = SAFETENSORS_HEADER_LEN_PREFIX_BYTES;

/// Strongly-typed 8-byte safetensors header length prefix (`0..8`) decoded via `bytemuck::Pod`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SafetensorsHeaderPrefix {
    header_json_len_le: [u8; SAFETENSORS_HEADER_LEN_PREFIX_BYTES],
}

impl SafetensorsHeaderPrefix {
    /// Parse the 8-byte safetensors header length prefix from the start of `bytes`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if `bytes` has fewer than [`SAFETENSORS_HEADER_LEN_PREFIX_BYTES`] bytes.
    pub fn parse_prefix(bytes: &[u8]) -> Result<Self> {
        let slice = bytes
            .get(..SAFETENSORS_HEADER_LEN_PREFIX_BYTES)
            .ok_or_else(|| {
                Error::Header(format!(
                    "File too small for safetensors: {} bytes < {SAFETENSORS_HEADER_LEN_PREFIX_BYTES}",
                    bytes.len()
                ))
            })?;
        let parsed = bytemuck::try_from_bytes::<Self>(slice).map_err(|err| {
            Error::Header(format!(
                "Failed to parse 8-byte safetensors header length prefix: {err}"
            ))
        })?;
        Ok(*parsed)
    }

    /// Returns the decoded 64-bit JSON header length in bytes.
    #[must_use]
    pub const fn header_json_len(self) -> u64 {
        u64::from_le_bytes(self.header_json_len_le)
    }

    /// Returns the byte offset (`8 + header_json_len`) where the tensor data section begins.
    #[must_use]
    pub const fn data_section_offset(self) -> u64 {
        self.header_json_len()
            .saturating_add(SAFETENSORS_HEADER_LEN_PREFIX_BYTES as u64)
    }
}

/// Maximum header length accepted by the pre-flight header reader (`100 MiB`).
pub const MAX_PREFLIGHT_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Trait for reading only the header region of a safetensors archive without touching tensor payload bytes.
pub trait HeaderByteReader {
    /// Total length of the archive in bytes.
    fn archive_len(&self) -> u64;

    /// Read exact bytes at `offset` into `buf`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] or [`Error::Io`] if out of bounds.
    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;
}

impl HeaderByteReader for [u8] {
    fn archive_len(&self) -> u64 {
        self.len() as u64
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset)
            .map_err(|err| Error::Header(format!("Header offset overflow: {err}")))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| Error::Header("Header slice end overflow".to_owned()))?;
        let slice = self.get(start..end).ok_or_else(|| {
            Error::Header(format!(
                "Header read {start}..{end} out of bounds for slice of len {}",
                self.len()
            ))
        })?;
        buf.copy_from_slice(slice);
        Ok(())
    }
}

impl HeaderByteReader for Vec<u8> {
    fn archive_len(&self) -> u64 {
        self.as_slice().archive_len()
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.as_slice().read_header_at(offset, buf)
    }
}

#[derive(Debug, Deserialize)]
struct RawHeaderTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// Summary of an archive's tensor geometry extracted strictly from its JSON header (`0..8 + header_len`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveHeaderSummary {
    /// Total bytes occupied by the 8-byte prefix and JSON header (`payload_base`).
    pub header_bytes: u64,
    /// Number of declared tensors in the header.
    pub tensor_count: usize,
    /// Total payload bytes across all tensors declared in the header.
    pub total_tensor_bytes: u64,
    /// Total payload bytes of non-expert tensors (attention, norms, embeddings, `lm_head`, shared MLP).
    pub non_expert_tensor_bytes: u64,
    /// Total payload bytes of routed MoE expert tensors (`.experts.` or `.switch_mlp.`).
    pub expert_tensor_bytes: u64,
    /// Largest single tensor byte length in the archive.
    pub largest_tensor_bytes: u64,
    /// Largest byte length of a `DEFAULT_QUANTIZE_ROW_BLOCK`-row slice across all tensors.
    pub largest_row_block_bytes: u64,
    /// Largest vocabulary dimension observed in 2D tensors, if any.
    pub inferred_vocab_size: usize,
    /// Inferred hidden dimension from 1D norms or 2D projections.
    pub inferred_hidden_size: usize,
    /// Number of transformer layers inferred from `model.layers.<idx>.` prefixes.
    pub inferred_num_layers: usize,
}

impl ArchiveHeaderSummary {
    /// Parse **only** the 8-byte prefix and JSON header (`0..8 + header_len`) from `reader`.
    ///
    /// Never reads any byte at or beyond `payload_base = 8 + header_len` (`0` tensor payload bytes touched).
    ///
    /// # Errors
    /// Returns [`Error::Header`] if the header prefix or JSON is malformed.
    pub fn parse_header_only<R: HeaderByteReader + ?Sized>(
        reader: &R,
        row_block_rows: usize,
    ) -> Result<Self> {
        let total_len = reader.archive_len();
        if total_len < HEADER_PREFIX_LEN as u64 {
            return Err(Error::Header(format!(
                "Archive too small ({total_len} bytes < {HEADER_PREFIX_LEN})"
            )));
        }

        let mut prefix_bytes = [0u8; SAFETENSORS_HEADER_LEN_PREFIX_BYTES];
        reader.read_header_at(0, &mut prefix_bytes)?;
        let prefix = SafetensorsHeaderPrefix::parse_prefix(&prefix_bytes)?;
        let header_len_u64 = prefix.header_json_len();
        let header_len = usize::try_from(header_len_u64)
            .map_err(|err| Error::Header(format!("Header length overflows usize: {err}")))?;
        if header_len > MAX_PREFLIGHT_HEADER_BYTES {
            return Err(Error::Header(format!(
                "Header length {header_len} exceeds preflight limit {MAX_PREFLIGHT_HEADER_BYTES}"
            )));
        }

        let payload_base_u64 = (HEADER_PREFIX_LEN as u64)
            .checked_add(header_len_u64)
            .ok_or_else(|| Error::Header("Payload base offset overflow".to_owned()))?;
        if payload_base_u64 > total_len {
            return Err(Error::Header(format!(
                "Header end {payload_base_u64} exceeds archive length {total_len}"
            )));
        }

        let mut header_json_buf = vec![0u8; header_len];
        reader.read_header_at(HEADER_PREFIX_LEN as u64, &mut header_json_buf)?;

        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_json_buf)
            .map_err(|err| Error::Header(format!("Invalid safetensors header JSON: {err}")))?;

        let mut descs = Vec::with_capacity(raw_map.len());
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawHeaderTensorEntry = serde_json::from_value(val).map_err(|err| {
                Error::Header(format!("Malformed header entry for '{name}': {err}"))
            })?;
            let dtype = DType::from_safetensors_str(&entry.dtype).ok_or_else(|| {
                Error::Header(format!("Unsupported dtype '{}' in '{name}'", entry.dtype))
            })?;
            let shape = Shape::new(&entry.shape)
                .map_err(|err| Error::Header(format!("Invalid shape in '{name}': {err}")))?;
            let begin = usize::try_from(entry.data_offsets.0).map_err(|err| {
                Error::Header(format!("Offset begin overflow in '{name}': {err}"))
            })?;
            let end = usize::try_from(entry.data_offsets.1)
                .map_err(|err| Error::Header(format!("Offset end overflow in '{name}': {err}")))?;
            descs.push(TensorDesc::new(name, dtype, shape, (begin, end)));
        }

        Ok(Self::from_tensor_descs(
            payload_base_u64,
            &descs,
            row_block_rows,
        ))
    }

    /// Build a summary from already-parsed [`TensorDesc`] headers without touching payload bytes.
    #[must_use]
    pub fn from_tensor_descs(
        header_bytes: u64,
        descs: &[TensorDesc],
        row_block_rows: usize,
    ) -> Self {
        let effective_block_rows = row_block_rows.max(1);
        let mut total_tensor_bytes: u64 = 0;
        let mut non_expert_tensor_bytes: u64 = 0;
        let mut expert_tensor_bytes: u64 = 0;
        let mut largest_tensor_bytes: u64 = 0;
        let mut largest_row_block_bytes: u64 = 0;
        let mut inferred_vocab_size: usize = 256;
        let mut inferred_hidden_size: usize = 64;
        let mut max_layer_idx: Option<usize> = None;

        for desc in descs {
            let byte_len = desc.byte_size() as u64;
            total_tensor_bytes = total_tensor_bytes.saturating_add(byte_len);
            if byte_len > largest_tensor_bytes {
                largest_tensor_bytes = byte_len;
            }

            let is_expert = desc.name.contains(".experts.") || desc.name.contains(".switch_mlp.");
            if is_expert {
                expert_tensor_bytes = expert_tensor_bytes.saturating_add(byte_len);
            } else {
                non_expert_tensor_bytes = non_expert_tensor_bytes.saturating_add(byte_len);
            }

            let rows = desc.shape.first().copied().unwrap_or(1).max(1);
            let bytes_per_row = byte_len.div_ceil(rows as u64);
            let block_rows = rows.min(effective_block_rows) as u64;
            let row_block_bytes = bytes_per_row.saturating_mul(block_rows);
            if row_block_bytes > largest_row_block_bytes {
                largest_row_block_bytes = row_block_bytes;
            }

            if desc.shape.len() == 1
                && let Some(&dim) = desc.shape.first()
                && dim > inferred_hidden_size
            {
                inferred_hidden_size = dim;
            }
            if (desc.name.contains("embed") || desc.name.contains("lm_head"))
                && let Some(&v_rows) = desc.shape.first()
                && v_rows > inferred_vocab_size
            {
                inferred_vocab_size = v_rows;
            }
            if let Some(rest) = desc.name.strip_prefix("model.layers.")
                && let Some(idx_str) = rest.split('.').next()
                && let Ok(layer_idx) = idx_str.parse::<usize>()
            {
                max_layer_idx = Some(max_layer_idx.map_or(layer_idx, |prev| prev.max(layer_idx)));
            }
        }

        let inferred_num_layers = max_layer_idx.map_or(1, |idx| idx + 1);

        Self {
            header_bytes,
            tensor_count: descs.len(),
            total_tensor_bytes,
            non_expert_tensor_bytes,
            expert_tensor_bytes,
            largest_tensor_bytes,
            largest_row_block_bytes,
            inferred_vocab_size,
            inferred_hidden_size,
            inferred_num_layers,
        }
    }
}

/// RAM budget class governing whether heavy jobs (`quantize`, `finetune`, `train-head`, `distil`) may run (`docs/design/training_and_quant.md` §2.4, `L74.0.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RamBudgetClass {
    /// Interactive foreground session on desktop or mobile (eligible for heavy jobs if within `DeviceProfile` budget).
    #[default]
    ForegroundInteractive,
    /// Headless mobile/OS background service (`BGTaskScheduler` / `WorkManager`, `<= 64 MiB` ceiling; heavy jobs refused at plan time).
    BackgroundService,
}

/// Parameters for a streaming `quantize` job (`docs/design/training_and_quant.md` §2.3, §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizeJobParams {
    /// Number of rows processed per streaming block (`DEFAULT_QUANTIZE_ROW_BLOCK` = 256).
    pub row_block_rows: usize,
    /// Numerator of target storage bits per element (e.g. `9` for 4.5 bpw group-64 `Affine4`).
    pub target_bpw_num: u64,
    /// Denominator of target storage bits per element (e.g. `2` for 4.5 bpw, with 16-bit source = 16).
    pub source_bpw_den: u64,
    /// Whether the device quantization kernel (`--device`) is enabled.
    pub use_device_kernel: bool,
    /// Whether this job was requested from a background service (`RamBudgetClass::BackgroundService`).
    #[serde(default)]
    pub is_background_service: bool,
}

impl Default for QuantizeJobParams {
    fn default() -> Self {
        Self {
            row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
            target_bpw_num: 9,
            source_bpw_den: 32,
            use_device_kernel: false,
            is_background_service: false,
        }
    }
}

/// Parameters for a `QLoRA` / Recover-LoRA `finetune` job (`docs/design/training_and_quant.md` §2.3, §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinetuneJobParams {
    /// `LoRA` adapter rank `r` (e.g. `16`).
    pub rank: usize,
    /// Number of adapted linear projections per layer (e.g. `4` for attention projections).
    pub adapted_projections_per_layer: usize,
    /// Maximum sequence length (`max_seq_len`) admitted for the forward/backward tape.
    pub max_seq_len: usize,
    /// Micro-batch size (`1` for mobile/laptop tiers).
    pub micro_batch_size: usize,
    /// Position chunk size for `chunked_cross_entropy` so full `seq * vocab` logits are never allocated.
    pub loss_chunk_tokens: usize,
    /// Whether this job was requested from a background service (`RamBudgetClass::BackgroundService`).
    pub is_background_service: bool,
}

impl Default for FinetuneJobParams {
    fn default() -> Self {
        Self {
            rank: 16,
            adapted_projections_per_layer: 4,
            max_seq_len: 512,
            micro_batch_size: 1,
            loss_chunk_tokens: 64,
            is_background_service: false,
        }
    }
}

/// Parameters for an in-tree prerouter lookahead `train-head` job (`docs/design/training_and_quant.md` §5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainHeadJobParams {
    /// Number of MoE layers receiving a speculative prerouter head (e.g. `16`).
    pub num_heads: usize,
    /// Input feature dimension (`hidden + 2 * num_experts`, e.g. `1792`).
    pub input_dim: usize,
    /// Bottleneck hidden dimension of the 2-layer head (`128`).
    pub bottleneck_dim: usize,
    /// Output expert count (`128`).
    pub num_experts: usize,
    /// Token batch size per training step.
    pub batch_tokens: usize,
}

impl Default for TrainHeadJobParams {
    fn default() -> Self {
        Self {
            num_heads: 16,
            input_dim: 1792,
            bottleneck_dim: 128,
            num_experts: 128,
            batch_tokens: 128,
        }
    }
}

/// Phase of a two-stage `distil` job (`docs/design/training_and_quant.md` §2.3, §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DistilPhase {
    /// Phase 1: Streamed teacher runs inference and writes per-position top-k logits to disk.
    TeacherLogitDump,
    /// Phase 2: Dense student trains from the on-disk top-k teacher logit dataset.
    StudentTrain,
}

/// Parameters for a `distil` job (`docs/design/training_and_quant.md` §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistilJobParams {
    /// Active phase (teacher and student are never resident simultaneously).
    pub phase: DistilPhase,
    /// Total parameter count of the dense student model.
    pub student_param_count: u64,
    /// Number of layers in the dense student model.
    pub student_layers: usize,
    /// Hidden size of the dense student model.
    pub student_hidden_size: usize,
    /// Sequence length per training example.
    pub max_seq_len: usize,
    /// Number of top-k teacher logits stored per token position.
    pub top_k: usize,
    /// Total tokens in the distillation corpus (for scratch dataset disk estimation).
    pub corpus_tokens: u64,
}

/// Closed enum of Track L74 jobs governed by the pre-flight resource planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobSpec {
    /// Streaming model quantization (`flm quantize`).
    Quantize(QuantizeJobParams),
    /// `QLoRA` / Recover-LoRA adapter fine-tuning (`flm finetune`).
    Finetune(FinetuneJobParams),
    /// Speculative prerouter lookahead head training (`flm train-head`).
    TrainHead(TrainHeadJobParams),
    /// Two-phase teacher-to-student distillation (`flm distil`).
    Distil(DistilJobParams),
}

/// Per-component byte breakdown of a [`ResourcePlan`] so every admission or refusal is self-explanatory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanBreakdown {
    /// Bytes used to read and hold the archive header.
    pub header_bytes: u64,
    /// Frozen base weights or row-block working set bytes.
    pub weight_working_set_bytes: u64,
    /// Trainable master parameters (`f32`) and their gradients (`f32`).
    pub trainable_param_and_grad_bytes: u64,
    /// Optimizer state (`AdamW` first and second `f32` moments).
    pub optimizer_state_bytes: u64,
    /// Per-layer checkpointed activations plus intra-layer recompute scratch (`f32`).
    pub activation_working_set_bytes: u64,
    /// Position-chunked logit and loss reduction scratch (`loss_chunk_tokens * vocab_size * 4`).
    pub chunked_logits_bytes: u64,
    /// Streaming writer and I/O staging buffers.
    pub io_staging_bytes: u64,
    /// Output archive, step checkpoint, or teacher-logit scratch dataset disk bytes.
    pub scratch_disk_bytes: u64,
    /// Resident inference floor reserved when an inference session shares the device.
    pub inference_floor_bytes: u64,
    /// Named OS safety headroom reserved below the budget ceiling.
    pub safety_headroom_bytes: u64,
}

/// Exact byte shortfall across host RAM, device memory, and scratch disk when a job is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteShortfall {
    /// Bytes by which `host_bytes_peak` exceeds `effective_host_cap_bytes` (`0` if within budget).
    pub host_shortfall_bytes: u64,
    /// Bytes by which `device_bytes_peak` exceeds `effective_device_cap_bytes` (`0` if within budget).
    pub device_shortfall_bytes: u64,
    /// Bytes by which `scratch_disk_bytes` exceeds `available_scratch_disk_bytes` (`0` if within budget).
    pub scratch_disk_shortfall_bytes: u64,
    /// Effective host byte cap (`available_budget_bytes - safety_headroom_bytes - inference_floor_bytes`).
    pub effective_host_cap_bytes: u64,
    /// Effective device byte cap (`device_budget_bytes - safety_headroom_bytes - inference_floor_bytes`).
    pub effective_device_cap_bytes: u64,
    /// Available scratch disk bytes on the target filesystem.
    pub available_scratch_disk_bytes: u64,
}

/// Typed refusal reason returned when a job cannot be admitted (`docs/design/training_and_quant.md` §2.1, §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RefusalReason {
    /// Host RAM requirement exceeds effective host budget.
    HostMemoryExceeded,
    /// Device memory requirement exceeds effective device budget.
    DeviceMemoryExceeded,
    /// Scratch/output disk requirement exceeds available disk space.
    ScratchDiskExceeded,
    /// More than one resource cap (host, device, or disk) was exceeded simultaneously.
    MultipleCapsExceeded,
    /// Job was requested under a background service budget class (`RamBudgetClass::BackgroundService`).
    BackgroundServiceForbidden,
    /// Device is in critical memory pressure or critical thermal throttling state.
    DevicePressureCritical,
}

/// Closed-form pre-flight resource estimate (`docs/design/training_and_quant.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePlan {
    /// Peak host RAM bytes required by the job.
    pub host_bytes_peak: u64,
    /// Peak device memory bytes required by the job.
    pub device_bytes_peak: u64,
    /// Scratch and output disk bytes required by the job.
    pub scratch_disk_bytes: u64,
    /// Resident inference floor bytes preserved for an active session (`0` if standalone).
    pub inference_floor_bytes: u64,
    /// Per-component breakdown of all byte terms.
    pub breakdown: PlanBreakdown,
}

/// Outcome of the pre-flight resource admission check (`docs/design/training_and_quant.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Admission {
    /// The job fits within host, device, and disk caps with safety headroom to spare.
    Admitted(ResourcePlan),
    /// The job is refused before allocating any tensor buffers, carrying the exact shortfall and breakdown.
    Refused {
        /// Computed resource plan.
        plan: ResourcePlan,
        /// Exact shortfalls against host, device, and disk budgets.
        shortfall: ByteShortfall,
        /// Primary reason for refusal.
        reason: RefusalReason,
        /// Per-term breakdown explaining the resource demand.
        breakdown: PlanBreakdown,
    },
}

impl Admission {
    /// Returns `true` if the job was admitted.
    #[must_use]
    pub const fn is_admitted(&self) -> bool {
        matches!(self, Self::Admitted(_))
    }

    /// Returns the underlying [`ResourcePlan`] regardless of whether it was admitted or refused.
    #[must_use]
    pub const fn plan(&self) -> &ResourcePlan {
        match self {
            Self::Admitted(p) | Self::Refused { plan: p, .. } => p,
        }
    }
}

/// Compute a closed-form [`ResourcePlan`] and evaluate [`Admission`] against `device` and `available_scratch_disk_bytes`.
#[must_use]
pub fn plan_and_admit_job(
    header: &ArchiveHeaderSummary,
    model_spec: Option<&ModelSpec>,
    session_resident: bool,
    job: &JobSpec,
    device: &DeviceProfile,
    available_scratch_disk_bytes: u64,
    safety_headroom_bytes: u64,
) -> Admission {
    let inference_floor_bytes = match (model_spec, session_resident) {
        (Some(spec), true) => {
            let mem_cfg = crate::policy::MemoryConfig::default();
            let shape = SessionShape::from_memory_config(&mem_cfg);
            let floor: FeasibilityFloor =
                compute_feasibility_floor(spec, &shape, DEFAULT_IO_THREADS);
            floor.total_floor_bytes
        }
        _ => 0,
    };

    let breakdown = compute_breakdown(header, job, inference_floor_bytes, safety_headroom_bytes);
    let active_compute_bytes = breakdown
        .weight_working_set_bytes
        .saturating_add(breakdown.trainable_param_and_grad_bytes)
        .saturating_add(breakdown.optimizer_state_bytes)
        .saturating_add(breakdown.activation_working_set_bytes)
        .saturating_add(breakdown.chunked_logits_bytes);

    let host_bytes_peak = breakdown
        .header_bytes
        .saturating_add(active_compute_bytes)
        .saturating_add(breakdown.io_staging_bytes);

    let device_bytes_peak = match job {
        JobSpec::Quantize(q) if !q.use_device_kernel => 0,
        _ => active_compute_bytes,
    };

    let plan = ResourcePlan {
        host_bytes_peak,
        device_bytes_peak,
        scratch_disk_bytes: breakdown.scratch_disk_bytes,
        inference_floor_bytes,
        breakdown,
    };

    let shortfall = compute_shortfall(
        &plan,
        device,
        available_scratch_disk_bytes,
        safety_headroom_bytes,
    );
    evaluate_job_admission(plan, job, device, shortfall)
}

fn compute_shortfall(
    plan: &ResourcePlan,
    device: &DeviceProfile,
    available_scratch_disk_bytes: u64,
    safety_headroom_bytes: u64,
) -> ByteShortfall {
    let effective_host_cap_bytes = device
        .memory
        .available_budget_bytes
        .saturating_sub(safety_headroom_bytes)
        .saturating_sub(plan.inference_floor_bytes);

    let raw_device_budget = match device.memory.architecture {
        MemoryArchitecture::Unified => device.memory.available_budget_bytes,
        MemoryArchitecture::Discrete => device
            .limits
            .max_storage_buffer_range
            .max(device.memory.available_budget_bytes),
    };
    let effective_device_cap_bytes = raw_device_budget
        .saturating_sub(safety_headroom_bytes)
        .saturating_sub(plan.inference_floor_bytes);

    let host_shortfall_bytes = plan
        .host_bytes_peak
        .saturating_sub(effective_host_cap_bytes);
    let device_shortfall_bytes = plan
        .device_bytes_peak
        .saturating_sub(effective_device_cap_bytes);
    let scratch_disk_shortfall_bytes = plan
        .scratch_disk_bytes
        .saturating_sub(available_scratch_disk_bytes);

    ByteShortfall {
        host_shortfall_bytes,
        device_shortfall_bytes,
        scratch_disk_shortfall_bytes,
        effective_host_cap_bytes,
        effective_device_cap_bytes,
        available_scratch_disk_bytes,
    }
}

fn evaluate_job_admission(
    plan: ResourcePlan,
    job: &JobSpec,
    device: &DeviceProfile,
    shortfall: ByteShortfall,
) -> Admission {
    let breakdown = plan.breakdown;
    if matches!(
        job,
        JobSpec::Quantize(QuantizeJobParams {
            is_background_service: true,
            ..
        }) | JobSpec::Finetune(FinetuneJobParams {
            is_background_service: true,
            ..
        })
    ) {
        return Admission::Refused {
            plan,
            shortfall,
            reason: RefusalReason::BackgroundServiceForbidden,
            breakdown,
        };
    }

    if device.memory.pressure == MemoryPressure::Critical
        || device.thermal.state == ThermalState::Critical
    {
        return Admission::Refused {
            plan,
            shortfall,
            reason: RefusalReason::DevicePressureCritical,
            breakdown,
        };
    }

    let exceeded_count = u8::from(shortfall.host_shortfall_bytes > 0)
        + u8::from(shortfall.device_shortfall_bytes > 0)
        + u8::from(shortfall.scratch_disk_shortfall_bytes > 0);

    if exceeded_count > 0 {
        let reason = if exceeded_count > 1 {
            RefusalReason::MultipleCapsExceeded
        } else if shortfall.host_shortfall_bytes > 0 {
            RefusalReason::HostMemoryExceeded
        } else if shortfall.device_shortfall_bytes > 0 {
            RefusalReason::DeviceMemoryExceeded
        } else {
            RefusalReason::ScratchDiskExceeded
        };
        return Admission::Refused {
            plan,
            shortfall,
            reason,
            breakdown,
        };
    }

    Admission::Admitted(plan)
}

/// Disk and memory class budget envelope for [`plan_and_admit_job_for_class`] (`L74.0.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobBudgetEnvelope {
    /// Available scratch disk space in bytes.
    pub available_scratch_disk_bytes: u64,
    /// Safety headroom reserved from device/host memory in bytes.
    pub safety_headroom_bytes: u64,
    /// Foreground vs. background execution class (`L74.0.3`).
    pub budget_class: RamBudgetClass,
}

/// Evaluate [`Admission`] under an explicit [`RamBudgetClass`] (`L74.0.3`, `docs/design/training_and_quant.md` §2.4).
///
/// When `budget_class == RamBudgetClass::BackgroundService`, every heavy Track L74 job (`quantize`, `finetune`,
/// `train-head`, `distil`) is immediately refused at plan time with [`RefusalReason::BackgroundServiceForbidden`].
#[must_use]
pub fn plan_and_admit_job_for_class(
    header: &ArchiveHeaderSummary,
    model_spec: Option<&ModelSpec>,
    session_resident: bool,
    job: &JobSpec,
    device: &DeviceProfile,
    envelope: JobBudgetEnvelope,
) -> Admission {
    let available_scratch_disk_bytes = envelope.available_scratch_disk_bytes;
    let safety_headroom_bytes = envelope.safety_headroom_bytes;
    let budget_class = envelope.budget_class;
    let base = plan_and_admit_job(
        header,
        model_spec,
        session_resident,
        job,
        device,
        available_scratch_disk_bytes,
        safety_headroom_bytes,
    );
    if budget_class == RamBudgetClass::BackgroundService {
        let plan = *base.plan();
        let effective_host_cap_bytes = device
            .memory
            .available_budget_bytes
            .saturating_sub(safety_headroom_bytes)
            .saturating_sub(plan.inference_floor_bytes);
        let effective_device_cap_bytes = device
            .memory
            .available_budget_bytes
            .saturating_sub(safety_headroom_bytes)
            .saturating_sub(plan.inference_floor_bytes);
        let shortfall = ByteShortfall {
            host_shortfall_bytes: plan
                .host_bytes_peak
                .saturating_sub(effective_host_cap_bytes),
            device_shortfall_bytes: plan
                .device_bytes_peak
                .saturating_sub(effective_device_cap_bytes),
            scratch_disk_shortfall_bytes: plan
                .scratch_disk_bytes
                .saturating_sub(available_scratch_disk_bytes),
            effective_host_cap_bytes,
            effective_device_cap_bytes,
            available_scratch_disk_bytes,
        };
        return Admission::Refused {
            plan,
            shortfall,
            reason: RefusalReason::BackgroundServiceForbidden,
            breakdown: plan.breakdown,
        };
    }
    base
}

/// Named fractional slack (`10 %`) added above [`ResourcePlan`] peaks when deriving [`JobResourceLimits`] (`L74.0.2`).
pub const DEFAULT_RESOURCE_SLACK_FRACTION: f64 = 0.10;

/// Minimum byte slack (`16 MiB`) added above [`ResourcePlan`] peaks when deriving [`JobResourceLimits`] (`L74.0.2`).
pub const DEFAULT_RESOURCE_SLACK_BYTES: u64 = 16 * 1024 * 1024;

/// Hard resource caps enforced while a training or quantization job is executing (`L74.0.2`, `docs/design/training_and_quant.md` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobResourceLimits {
    /// Maximum host RAM bytes the job may consume before the watchdog pauses, checkpoints, and terminates.
    pub max_host_bytes: u64,
    /// Maximum device memory bytes the job may consume before the watchdog pauses, checkpoints, and terminates.
    pub max_device_bytes: u64,
    /// Maximum scratch disk bytes the job may consume before the watchdog pauses, checkpoints, and terminates.
    pub max_scratch_bytes: u64,
}

impl JobResourceLimits {
    /// Unlimited caps (`u64::MAX` across host, device, and scratch disk).
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_host_bytes: u64::MAX,
            max_device_bytes: u64::MAX,
            max_scratch_bytes: u64::MAX,
        }
    }

    /// Derive [`JobResourceLimits`] from an admitted [`ResourcePlan`] plus [`DEFAULT_RESOURCE_SLACK_FRACTION`] / [`DEFAULT_RESOURCE_SLACK_BYTES`].
    #[must_use]
    pub fn from_plan(plan: &ResourcePlan) -> Self {
        Self::from_plan_with_slack(
            plan,
            DEFAULT_RESOURCE_SLACK_FRACTION,
            DEFAULT_RESOURCE_SLACK_BYTES,
        )
    }

    /// Derive [`JobResourceLimits`] from `plan` with explicit fractional and minimum byte slack.
    #[must_use]
    pub fn from_plan_with_slack(
        plan: &ResourcePlan,
        slack_fraction: f64,
        min_slack_bytes: u64,
    ) -> Self {
        let clamped_fraction = slack_fraction.max(0.0);
        let add_slack = |peak: u64| -> u64 {
            let frac_slack = flm_config::f64_to_u64_saturating(
                (flm_config::u64_to_f64(peak) * clamped_fraction).ceil(),
            );
            peak.saturating_add(frac_slack.max(min_slack_bytes))
        };
        Self {
            max_host_bytes: add_slack(plan.host_bytes_peak),
            max_device_bytes: add_slack(plan.device_bytes_peak),
            max_scratch_bytes: add_slack(plan.scratch_disk_bytes),
        }
    }
}

/// Default minimum battery percentage (`20 %`) required to continue a job when unplugged (`L74.0.3`, §2.4).
pub const MIN_UNPLUGGED_BATTERY_PERCENT: u8 = 20;

/// Battery charge and charger state consulted at every step boundary (`L74.0.3`, `docs/design/training_and_quant.md` §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatteryStatus {
    /// Battery charge percentage (`0..=100`).
    pub level_percent: u8,
    /// Whether the device is connected to external power / charger.
    pub is_charging: bool,
}

impl Default for BatteryStatus {
    fn default() -> Self {
        Self {
            level_percent: 100,
            is_charging: true,
        }
    }
}

/// Live device telemetry snapshot evaluated at step boundaries (`L74.0.3`, `docs/design/training_and_quant.md` §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DeviceStatusSnapshot {
    /// Current thermal state (`Nominal`, `Fair`, `Serious`, `Critical`).
    pub thermal_state: ThermalState,
    /// Current OS memory pressure (`Normal`, `Warning`, `Critical`).
    pub memory_pressure: MemoryPressure,
    /// Current battery level and charger state.
    pub battery: BatteryStatus,
    /// Active RAM budget class (`ForegroundInteractive` vs `BackgroundService`).
    pub budget_class: RamBudgetClass,
}

/// Typed reason a running job was paused at a step boundary by [`DeviceStatusPolicy`] (`L74.0.3`, §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DevicePauseReason {
    /// Device thermal state reached `Serious` or `Critical`.
    ThermalThrottling(ThermalState),
    /// Battery dropped below threshold while unplugged from charger.
    LowBatteryUnplugged {
        /// Observed battery percentage.
        level_percent: u8,
        /// Minimum required battery percentage when unplugged.
        min_required_percent: u8,
    },
    /// OS delivered a `Warning` or `Critical` memory-pressure callback.
    MemoryPressure(MemoryPressure),
    /// App transitioned to `RamBudgetClass::BackgroundService`.
    BackgroundTransition,
}

/// Step-boundary decision produced by [`DeviceStatusPolicy`] (`L74.0.3`, §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepBoundaryDecision {
    /// Proceed with the next training/quantization step.
    Continue,
    /// Pause at this step boundary, persist the step checkpoint, and wait until conditions return to `Nominal`.
    Pause(DevicePauseReason),
}

/// Policy evaluated at every step boundary to pause jobs on thermal, battery, or memory pressure (`L74.0.3`, §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceStatusPolicy {
    /// Minimum battery percentage required when not connected to a charger (`MIN_UNPLUGGED_BATTERY_PERCENT`).
    pub min_unplugged_battery_percent: u8,
}

impl Default for DeviceStatusPolicy {
    fn default() -> Self {
        Self {
            min_unplugged_battery_percent: MIN_UNPLUGGED_BATTERY_PERCENT,
        }
    }
}

impl DeviceStatusPolicy {
    /// Evaluate `snapshot` at a step boundary (`L74.0.3`).
    #[must_use]
    pub const fn evaluate_step_boundary(
        &self,
        snapshot: &DeviceStatusSnapshot,
    ) -> StepBoundaryDecision {
        if matches!(snapshot.budget_class, RamBudgetClass::BackgroundService) {
            return StepBoundaryDecision::Pause(DevicePauseReason::BackgroundTransition);
        }
        if matches!(
            snapshot.thermal_state,
            ThermalState::Throttled | ThermalState::Critical
        ) {
            return StepBoundaryDecision::Pause(DevicePauseReason::ThermalThrottling(
                snapshot.thermal_state,
            ));
        }
        if !snapshot.battery.is_charging
            && snapshot.battery.level_percent < self.min_unplugged_battery_percent
        {
            return StepBoundaryDecision::Pause(DevicePauseReason::LowBatteryUnplugged {
                level_percent: snapshot.battery.level_percent,
                min_required_percent: self.min_unplugged_battery_percent,
            });
        }
        if matches!(
            snapshot.memory_pressure,
            MemoryPressure::Moderate | MemoryPressure::Critical
        ) {
            return StepBoundaryDecision::Pause(DevicePauseReason::MemoryPressure(
                snapshot.memory_pressure,
            ));
        }
        StepBoundaryDecision::Continue
    }
}

fn compute_breakdown(
    header: &ArchiveHeaderSummary,
    job: &JobSpec,
    inference_floor_bytes: u64,
    safety_headroom_bytes: u64,
) -> PlanBreakdown {
    match *job {
        JobSpec::Quantize(params) => {
            // Streaming quantization holds only 1 row block + output quantized block + writer buffer
            let row_block_bytes = header.largest_row_block_bytes.max(4096);
            let quantized_block_bytes = row_block_bytes
                .saturating_mul(params.target_bpw_num)
                .div_ceil(params.source_bpw_den.max(1));
            let weight_working_set_bytes = row_block_bytes.saturating_add(quantized_block_bytes);
            let scratch_disk_bytes = header.header_bytes.saturating_add(
                header
                    .total_tensor_bytes
                    .saturating_mul(params.target_bpw_num)
                    .div_ceil(params.source_bpw_den.max(1)),
            );

            PlanBreakdown {
                header_bytes: header.header_bytes,
                weight_working_set_bytes,
                trainable_param_and_grad_bytes: 0,
                optimizer_state_bytes: 0,
                activation_working_set_bytes: 0,
                chunked_logits_bytes: 0,
                io_staging_bytes: WRITER_STREAM_BUFFER_BYTES,
                scratch_disk_bytes,
                inference_floor_bytes,
                safety_headroom_bytes,
            }
        }
        JobSpec::Finetune(params) => {
            compute_finetune_breakdown(header, params, inference_floor_bytes, safety_headroom_bytes)
        }
        JobSpec::TrainHead(params) => {
            let heads = params.num_heads as u64;
            let in_dim = params.input_dim as u64;
            let mid_dim = params.bottleneck_dim as u64;
            let out_dim = params.num_experts as u64;
            let batch = params.batch_tokens.max(1) as u64;

            let params_per_head = in_dim
                .saturating_mul(mid_dim)
                .saturating_add(mid_dim.saturating_mul(out_dim));
            let total_head_params = heads.saturating_mul(params_per_head);
            let trainable_param_and_grad_bytes = total_head_params
                .saturating_mul(MASTER_AND_GRAD_WORDS_PER_PARAM)
                .saturating_mul(F32_ELEM_BYTES);
            let optimizer_state_bytes = total_head_params
                .saturating_mul(ADAMW_MOMENT_WORDS_PER_PARAM)
                .saturating_mul(F32_ELEM_BYTES);
            let activation_working_set_bytes = batch
                .saturating_mul(in_dim.saturating_add(mid_dim).saturating_add(out_dim))
                .saturating_mul(F32_ELEM_BYTES);
            let scratch_disk_bytes =
                trainable_param_and_grad_bytes.saturating_add(optimizer_state_bytes);

            PlanBreakdown {
                header_bytes: header.header_bytes,
                weight_working_set_bytes: 0,
                trainable_param_and_grad_bytes,
                optimizer_state_bytes,
                activation_working_set_bytes,
                chunked_logits_bytes: 0,
                io_staging_bytes: WRITER_STREAM_BUFFER_BYTES,
                scratch_disk_bytes,
                inference_floor_bytes,
                safety_headroom_bytes,
            }
        }
        JobSpec::Distil(params) => {
            compute_distil_breakdown(header, params, inference_floor_bytes, safety_headroom_bytes)
        }
    }
}

fn compute_finetune_breakdown(
    header: &ArchiveHeaderSummary,
    params: FinetuneJobParams,
    inference_floor_bytes: u64,
    safety_headroom_bytes: u64,
) -> PlanBreakdown {
    let layers = header.inferred_num_layers as u64;
    let hidden = header.inferred_hidden_size as u64;
    let vocab = header.inferred_vocab_size as u64;
    let rank = params.rank as u64;
    let projs = params.adapted_projections_per_layer as u64;
    let seq_len = (params.max_seq_len * params.micro_batch_size.max(1)) as u64;
    let chunk_tokens = params.loss_chunk_tokens.max(1) as u64;

    // Each adapted projection has lora_A [r, hidden] and lora_B [hidden, r] -> 2 * r * hidden params
    let lora_params_total = layers
        .saturating_mul(projs)
        .saturating_mul(2)
        .saturating_mul(rank)
        .saturating_mul(hidden);
    let trainable_param_and_grad_bytes = lora_params_total
        .saturating_mul(MASTER_AND_GRAD_WORDS_PER_PARAM)
        .saturating_mul(F32_ELEM_BYTES);
    let optimizer_state_bytes = lora_params_total
        .saturating_mul(ADAMW_MOMENT_WORDS_PER_PARAM)
        .saturating_mul(F32_ELEM_BYTES);

    // Gradient checkpointing saves 1 hidden state per layer boundary + 2 intra-layer recompute buffers
    let boundary_saved_bytes = layers
        .saturating_mul(seq_len)
        .saturating_mul(hidden)
        .saturating_mul(F32_ELEM_BYTES);
    let recompute_scratch_bytes = 2u64
        .saturating_mul(seq_len)
        .saturating_mul(hidden)
        .saturating_mul(F32_ELEM_BYTES);
    let activation_working_set_bytes = boundary_saved_bytes.saturating_add(recompute_scratch_bytes);

    // Chunked cross-entropy logits: chunk_tokens * vocab * 4 bytes (never seq_len * vocab)
    let chunked_logits_bytes = chunk_tokens
        .saturating_mul(vocab)
        .saturating_mul(F32_ELEM_BYTES);

    // Adapter checkpoint + step optimizer state on disk
    let scratch_disk_bytes = trainable_param_and_grad_bytes.saturating_add(optimizer_state_bytes);

    PlanBreakdown {
        header_bytes: header.header_bytes,
        weight_working_set_bytes: header.non_expert_tensor_bytes,
        trainable_param_and_grad_bytes,
        optimizer_state_bytes,
        activation_working_set_bytes,
        chunked_logits_bytes,
        io_staging_bytes: WRITER_STREAM_BUFFER_BYTES,
        scratch_disk_bytes,
        inference_floor_bytes,
        safety_headroom_bytes,
    }
}

const fn compute_distil_breakdown(
    header: &ArchiveHeaderSummary,
    params: DistilJobParams,
    inference_floor_bytes: u64,
    safety_headroom_bytes: u64,
) -> PlanBreakdown {
    // Each token stores top_k * (u32 token_id + bf16 logit) + f32 tail_mass = top_k * 6 + 4 bytes (`L82.C`, `training_and_quant.md` §8.4)
    let bytes_per_token_record = (params.top_k as u64).saturating_mul(6).saturating_add(4);
    let dataset_disk_bytes = params.corpus_tokens.saturating_mul(bytes_per_token_record);

    match params.phase {
        DistilPhase::TeacherLogitDump => PlanBreakdown {
            header_bytes: header.header_bytes,
            weight_working_set_bytes: header.non_expert_tensor_bytes,
            trainable_param_and_grad_bytes: 0,
            optimizer_state_bytes: 0,
            activation_working_set_bytes: (params.max_seq_len as u64)
                .saturating_mul(header.inferred_hidden_size as u64)
                .saturating_mul(F32_ELEM_BYTES),
            chunked_logits_bytes: 0,
            io_staging_bytes: WRITER_STREAM_BUFFER_BYTES,
            scratch_disk_bytes: dataset_disk_bytes,
            inference_floor_bytes,
            safety_headroom_bytes,
        },
        DistilPhase::StudentTrain => {
            let trainable_param_and_grad_bytes = params
                .student_param_count
                .saturating_mul(MASTER_AND_GRAD_WORDS_PER_PARAM)
                .saturating_mul(F32_ELEM_BYTES);
            let optimizer_state_bytes = params
                .student_param_count
                .saturating_mul(ADAMW_MOMENT_WORDS_PER_PARAM)
                .saturating_mul(F32_ELEM_BYTES);
            let activation_working_set_bytes = (params.student_layers as u64)
                .saturating_mul(params.max_seq_len as u64)
                .saturating_mul(params.student_hidden_size as u64)
                .saturating_mul(F32_ELEM_BYTES);
            let scratch_disk_bytes = dataset_disk_bytes
                .saturating_add(trainable_param_and_grad_bytes)
                .saturating_add(optimizer_state_bytes);

            // Teacher weights are NOT resident during StudentTrain (`weight_working_set_bytes == 0`).
            PlanBreakdown {
                header_bytes: header.header_bytes,
                weight_working_set_bytes: 0,
                trainable_param_and_grad_bytes,
                optimizer_state_bytes,
                activation_working_set_bytes,
                chunked_logits_bytes: 0,
                io_staging_bytes: WRITER_STREAM_BUFFER_BYTES,
                scratch_disk_bytes,
                inference_floor_bytes,
                safety_headroom_bytes,
            }
        }
    }
}
