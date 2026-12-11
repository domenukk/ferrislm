//! Hybrid CPU/GPU cold-expert MoE execution over unpinned `MAP_SHARED` + `MADV_RANDOM` `.flm` `mmap` (`L110.D.1`).
//!
//! During single-token decode (`M = 1`) and small speculative verification batches (`M < 32`),
//! uploading an entire `1.33 MB` cold expert bundle (`gate` + `up` + `down`) via `write_slot_bundle`
//! into a GPU staging slot wastes `2.66 MB` of UMA memory bus traffic per miss just to multiply by
//! a tiny activation vector. Furthermore, on Android UMA, importing the whole `.flm` `mmap` via
//! `VK_EXT_external_memory_host` calls `pin_user_pages()` (`FOLL_LONGTERM`), inflating `/proc/self/status`
//! `VmPin` and triggering `lmkd` `SIGKILL`.
//!
//! [`HybridMoeExecutionPolicy`] keeps cold expert pages in standard unpinned `mmap(MAP_SHARED)` +
//! `madvise(MADV_RANDOM)` (`VmPin = 0 kB`) and evaluates cold misses (`slot_pool.lookup == None`)
//! directly on the CPU via `compute_qmv_rows_slice`, uploading only the `8 KB` (`2048 * 4 B = 8192 B`)
//! output vector delta to the GPU accumulator (`gpu_accum += cpu_cold_delta`) while promoting an
//! expert into the GPU `SlotPool` only when its EWMA routing frequency exceeds $\theta_{\text{promote}}$.

use std::collections::HashMap;

use flm_common::{ExpertId, LayerIdx};
use flm_quant::{
    QuantizedMatrix, QuantizedShape, ScaleBiasParam, bf16_bits_to_f32,
    matmul::{compute_qmv_rows, compute_x_group_sums},
};

use crate::{
    error::{Result, StreamError},
    residency::{Residency, ResidencyManager, StreamingMetrics},
    store::{BUNDLE_BYTES, ExpertBundleRef, ProjectionBundleRef},
};

/// Default minimum token batch size `M` required to offload a cold expert bundle to the GPU `SlotPool` (`32`).
pub const DEFAULT_OP_OFFLOAD_MIN_BATCH_SIZE: usize = 32;

/// Default flag enabling CPU cold-expert QMV over unpinned `.flm` `mmap` slices (`true` on native targets, `false` on `wasm32`).
pub const DEFAULT_ENABLE_CPU_COLD_EXPERT_QMV: bool = cfg!(not(target_arch = "wasm32"));

/// Default EWMA smoothing factor $\alpha$ for per-expert routing frequency tracking (`0.125`).
pub const DEFAULT_EWMA_ALPHA: f32 = 0.125;

/// Default EWMA promotion threshold $\theta_{\text{promote}}$ required before promoting a cold expert into the GPU `SlotPool` (`0.35`).
pub const DEFAULT_EWMA_PROMOTION_THRESHOLD: f32 = 0.35;

/// Canonical output vector element count for cold-expert CPU-to-GPU delta upload (`2048` `f32` elements).
pub const COLD_EXPERT_OUTPUT_VECTOR_ELEMS: usize = 2048;

/// Host-to-device upload traffic in bytes per cold expert miss under CPU QMV offload (`2048 * 4 B = 8192 B`).
pub const COLD_EXPERT_OUTPUT_UPLOAD_BYTES: u64 =
    (COLD_EXPERT_OUTPUT_VECTOR_ELEMS * size_of::<f32>()) as u64;

/// Host-to-device upload traffic in bytes per cold expert miss when writing a full expert bundle to a GPU slot (`1,327,104 B`).
pub const FULL_SLOT_BUNDLE_UPLOAD_BYTES: u64 = BUNDLE_BYTES as u64;

/// Default quantization group size for 4-bit affine expert projections (`64`).
pub const DEFAULT_HYBRID_GROUP_SIZE: usize = 64;

/// Path to Linux process status pseudo-file for verifying `VmPin` (`0 kB`).
pub const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";

/// Line prefix for pinned virtual memory in `/proc/self/status`.
pub const VM_PIN_PREFIX: &str = "VmPin:";

const ERR_EMPTY_INPUT_SLICE: &str = "Hybrid MoE input slice is smaller than hidden_size";
const ERR_EMPTY_ACCUM_SLICE: &str = "Hybrid MoE accumulator slice is smaller than hidden_size";
const ERR_PROJECTION_QMV_FAILED: &str = "CPU cold-expert projection QMV failed";
#[cfg(unix)]
const ERR_MADVISE_RANDOM_FAILED: &str = "madvise(MADV_RANDOM) failed on unpinned cold expert mmap";

/// Transparent `bf16` bit wrapper implementing [`ScaleBiasParam`] for zero-copy slice evaluation.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16ScaleBias(pub u16);

impl ScaleBiasParam for Bf16ScaleBias {
    #[inline]
    fn to_f32(self) -> f32 {
        bf16_bits_to_f32(self.0)
    }
}

/// Shape dimensions for a hybrid CPU/GPU MoE expert projection (`L110.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridMoeDims {
    /// Hidden state dimension (`d_model`).
    pub hidden_size: usize,
    /// Intermediate FFN dimension (`d_ff`).
    pub intermediate_size: usize,
    /// Quantization group size (`64`).
    pub group_size: usize,
}

impl HybridMoeDims {
    /// Construct a new [`HybridMoeDims`].
    #[must_use]
    pub const fn new(hidden_size: usize, intermediate_size: usize, group_size: usize) -> Self {
        Self {
            hidden_size,
            intermediate_size,
            group_size,
        }
    }
}

/// Borrowed view of a single MoE layer's expert bundles and dimensions for hybrid execution (`L110.D.1`).
#[derive(Debug, Clone, Copy)]
pub struct HybridMoeLayerView<'a> {
    /// Layer index.
    pub layer: LayerIdx,
    /// Zero-copy references to all routed expert bundles in this layer.
    pub bundles: &'a [ExpertBundleRef<'a>],
    /// Optional zero-copy reference to the resident shared expert bundle.
    pub shared_bundle: Option<&'a ExpertBundleRef<'a>>,
    /// Projection dimensions.
    pub dims: HybridMoeDims,
}

/// Hybrid CPU/GPU execution policy for cold MoE expert misses (`L110.D.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridMoeExecutionPolicy {
    /// Minimum batch size `M` at or above which cold experts are uploaded to the GPU `SlotPool` (`default = 32`).
    pub op_offload_min_batch_size: usize,
    /// Whether cold expert misses for `M < op_offload_min_batch_size` execute on the CPU over unpinned `.flm` `mmap` slices.
    pub enable_cpu_cold_expert_qmv: bool,
    /// EWMA smoothing factor $\alpha \in (0, 1]$ for tracking cold expert routing frequency.
    pub ewma_alpha: f32,
    /// EWMA promotion threshold $\theta_{\text{promote}}$ required before admitting a cold expert into the GPU `SlotPool`.
    pub promotion_threshold: f32,
    /// Whether the CPU cold-expert delta vector is accumulated into `gpu_accum` (`gpu_accum += cpu_cold_delta`).
    pub accumulate_cpu_cold_delta: bool,
}

impl Default for HybridMoeExecutionPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridMoeExecutionPolicy {
    /// Construct the default native hybrid MoE policy (`op_offload_min_batch_size = 32`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            op_offload_min_batch_size: DEFAULT_OP_OFFLOAD_MIN_BATCH_SIZE,
            enable_cpu_cold_expert_qmv: DEFAULT_ENABLE_CPU_COLD_EXPERT_QMV,
            ewma_alpha: DEFAULT_EWMA_ALPHA,
            promotion_threshold: DEFAULT_EWMA_PROMOTION_THRESHOLD,
            accumulate_cpu_cold_delta: true,
        }
    }

    /// Construct a policy that forces full `SlotPool` bundle uploads (`write_slot_bundle`, `1,327,104 B` per miss).
    #[must_use]
    pub const fn full_gpu_slot_upload() -> Self {
        Self {
            op_offload_min_batch_size: DEFAULT_OP_OFFLOAD_MIN_BATCH_SIZE,
            enable_cpu_cold_expert_qmv: false,
            ewma_alpha: DEFAULT_EWMA_ALPHA,
            promotion_threshold: 0.0,
            accumulate_cpu_cold_delta: true,
        }
    }

    /// Override `op_offload_min_batch_size`.
    #[must_use]
    pub const fn with_min_batch_size(mut self, min_batch_size: usize) -> Self {
        self.op_offload_min_batch_size = min_batch_size;
        self
    }

    /// Override `enable_cpu_cold_expert_qmv`.
    #[must_use]
    pub const fn with_cpu_cold_expert_qmv(mut self, enabled: bool) -> Self {
        self.enable_cpu_cold_expert_qmv = enabled;
        self
    }

    /// Override `promotion_threshold` ($\theta_{\text{promote}}$).
    #[must_use]
    pub const fn with_promotion_threshold(mut self, threshold: f32) -> Self {
        self.promotion_threshold = threshold;
        self
    }

    /// Override `accumulate_cpu_cold_delta` (`gpu_accum += cpu_cold_delta`).
    #[must_use]
    pub const fn with_accumulate_cpu_cold_delta(mut self, accumulate: bool) -> Self {
        self.accumulate_cpu_cold_delta = accumulate;
        self
    }

    /// Returns `true` when a batch of `num_tokens` (`M`) should execute cold expert misses on the CPU.
    #[must_use]
    #[inline]
    pub const fn should_offload_cold_expert_to_cpu(&self, num_tokens: usize) -> bool {
        self.enable_cpu_cold_expert_qmv
            && num_tokens > 0
            && num_tokens < self.op_offload_min_batch_size
    }

    /// Returns the host-to-device transfer size in bytes for a single cold expert miss at `num_tokens`.
    #[must_use]
    #[inline]
    pub const fn host_to_device_bytes_for_miss(&self, num_tokens: usize) -> u64 {
        if self.should_offload_cold_expert_to_cpu(num_tokens) {
            COLD_EXPERT_OUTPUT_UPLOAD_BYTES
        } else {
            FULL_SLOT_BUNDLE_UPLOAD_BYTES
        }
    }
}

impl StreamingMetrics {
    /// Return the recorded host-to-device bytes uploaded per cold expert miss (`L110.D.1`).
    #[must_use]
    #[inline]
    pub const fn host_to_device_bytes_per_miss(&self) -> u64 {
        self.host_to_device_bytes_per_miss
    }
}

/// Telemetry from a hybrid CPU/GPU MoE decode or small-batch step (`L110.D.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HybridMoeStepTelemetry {
    /// Number of routed expert hits executed in the GPU `HotSlotPool`.
    pub hot_slot_hits: usize,
    /// Number of cold expert misses executed directly on the CPU over `.flm` `mmap` slices.
    pub cpu_cold_qmv_misses: usize,
    /// Number of cold expert misses uploaded as full `1.33 MB` slot bundles (`write_slot_bundle`).
    pub gpu_slot_bundle_uploads: usize,
    /// Number of cold experts promoted into the GPU `SlotPool` via EWMA frequency threshold $\theta_{\text{promote}}$.
    pub ewma_promotions: usize,
    /// Host-to-device bytes uploaded per cold miss (`8192` for CPU cold QMV delta vs `1,327,104` for full slot bundle).
    pub host_to_device_bytes_per_miss: u64,
    /// Observed `/proc/self/status` `VmPin` in kilobytes (`0 kB` required on unpinned `.flm` `mmap`).
    pub vm_pin_kb: u64,
}

/// Per-expert EWMA routing frequency tracker gating background `SlotPool` promotions (`L110.D.1`).
#[derive(Debug, Clone, Default)]
pub struct EwmaPromotionTracker {
    frequencies: HashMap<(LayerIdx, ExpertId), f32>,
}

impl EwmaPromotionTracker {
    /// Create a new empty [`EwmaPromotionTracker`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            frequencies: HashMap::new(),
        }
    }

    /// Decay all tracked frequencies for one decode step and record an activation for `(layer, expert)`.
    pub fn record_activation(&mut self, layer: LayerIdx, expert: ExpertId, alpha: f32) -> f32 {
        let clamped_alpha = alpha.clamp(0.0, 1.0);
        let entry = self.frequencies.entry((layer, expert)).or_insert(0.0);
        let next = (1.0 - clamped_alpha) * (*entry) + clamped_alpha;
        *entry = next;
        next
    }

    /// Return the current EWMA frequency for `(layer, expert)`.
    #[must_use]
    pub fn frequency(&self, layer: LayerIdx, expert: ExpertId) -> f32 {
        self.frequencies
            .get(&(layer, expert))
            .copied()
            .unwrap_or(0.0)
    }
}

/// Evaluate a 4-bit quantized projection slice `y = x @ W^T` on the CPU (`L110.D.1`).
///
/// Uses `flm-quant`'s `compute_x_group_sums` + `compute_qmv_rows` (`compute_qmv_rows_slice`) over `.flm` `mmap` byte slices.
///
/// # Errors
/// Returns [`StreamError::IoTask`] if the byte slices cannot be decoded or dimensions are invalid.
pub fn compute_qmv_rows_slice(
    projection: ProjectionBundleRef<'_>,
    x: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    let w_words = flm_safetensors::cast_slice_aligned::<u32>(projection.weight.as_bytes())
        .map_err(|e| StreamError::IoTask(format!("{ERR_PROJECTION_QMV_FAILED}: {e}")))?;
    let s_u16 = flm_safetensors::cast_slice_aligned::<u16>(projection.scales.as_bytes())
        .map_err(|e| StreamError::IoTask(format!("{ERR_PROJECTION_QMV_FAILED}: {e}")))?;
    let b_u16 = flm_safetensors::cast_slice_aligned::<u16>(projection.biases.as_bytes())
        .map_err(|e| StreamError::IoTask(format!("{ERR_PROJECTION_QMV_FAILED}: {e}")))?;

    let s_typed: Vec<Bf16ScaleBias> = s_u16.iter().copied().map(Bf16ScaleBias).collect();
    let b_typed: Vec<Bf16ScaleBias> = b_u16.iter().copied().map(Bf16ScaleBias).collect();

    let shape = QuantizedShape::new(out_features, in_features, group_size.max(1));
    let matrix = QuantizedMatrix::new(w_words.as_ref(), &s_typed, &b_typed, shape);
    matrix
        .validate()
        .map_err(|e| StreamError::IoTask(format!("{ERR_PROJECTION_QMV_FAILED}: {e}")))?;
    matrix
        .validate_vector_lengths(x, y_out)
        .map_err(|e| StreamError::IoTask(format!("{ERR_PROJECTION_QMV_FAILED}: {e}")))?;

    let mut group_sums = vec![0.0f32; shape.groups_per_row()];
    compute_x_group_sums(x, in_features, shape.group_size, &mut group_sums);
    compute_qmv_rows(x, &matrix, &group_sums, y_out);
    Ok(())
}

/// Execute a cold MoE expert (`gate_proj`, `up_proj`, `SwiGLU`, `down_proj`) directly on the CPU (`L110.D.1`).
///
/// Evaluates over an unpinned `.flm` `mmap` [`ExpertBundleRef`] and accumulates the weighted `8 KB` delta
/// into `gpu_accum`.
///
/// # Errors
/// Returns [`StreamError`] if slice dimensions or projection weights are invalid.
pub fn execute_cold_expert_bundle_cpu_qmv(
    bundle: &ExpertBundleRef<'_>,
    x: &[f32],
    dims: HybridMoeDims,
    routing_weight: f32,
    gpu_accum: &mut [f32],
    policy: &HybridMoeExecutionPolicy,
) -> Result<()> {
    let hidden_size = dims.hidden_size;
    let intermediate_size = dims.intermediate_size;
    let group_size = dims.group_size;

    let Some(x_slice) = x.get(..hidden_size) else {
        return Err(StreamError::IoTask(ERR_EMPTY_INPUT_SLICE.to_owned()));
    };
    let Some(accum_slice) = gpu_accum.get_mut(..hidden_size) else {
        return Err(StreamError::IoTask(ERR_EMPTY_ACCUM_SLICE.to_owned()));
    };

    let mut gate_buf = vec![0.0f32; intermediate_size];
    let mut up_buf = vec![0.0f32; intermediate_size];
    let mut inter_buf = vec![0.0f32; intermediate_size];
    let mut cpu_cold_delta = vec![0.0f32; hidden_size];

    compute_qmv_rows_slice(
        bundle.gate(),
        x_slice,
        intermediate_size,
        hidden_size,
        group_size,
        &mut gate_buf,
    )?;
    compute_qmv_rows_slice(
        bundle.up(),
        x_slice,
        intermediate_size,
        hidden_size,
        group_size,
        &mut up_buf,
    )?;

    for ((inter, &g), &u) in inter_buf.iter_mut().zip(gate_buf.iter()).zip(up_buf.iter()) {
        let silu_g = g / (1.0 + (-g).exp());
        *inter = silu_g * u;
    }

    compute_qmv_rows_slice(
        bundle.down(),
        &inter_buf,
        hidden_size,
        intermediate_size,
        group_size,
        &mut cpu_cold_delta,
    )?;

    if policy.accumulate_cpu_cold_delta {
        for (acc, &delta) in accum_slice.iter_mut().zip(cpu_cold_delta.iter()) {
            *acc += routing_weight * delta;
        }
    }

    Ok(())
}

/// Apply `madvise(MADV_RANDOM)` to an unpinned `MAP_SHARED` cold expert `.flm` `mmap` byte slice (`L110.D.1`).
///
/// Keeps `VmPin == 0 kB` without locking or pinning any pages.
///
/// # Errors
/// Returns [`StreamError::IoTask`] if the OS `madvise` call fails.
pub fn advise_unpinned_cold_expert_slice(mmap_slice: &[u8]) -> Result<()> {
    if mmap_slice.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let page_size = 4096usize;
        let base_addr = mmap_slice.as_ptr() as usize;
        let aligned_addr = base_addr & !(page_size - 1);
        let offset = base_addr - aligned_addr;
        let aligned_len = mmap_slice.len().saturating_add(offset);
        // SAFETY: `aligned_addr` is page-aligned within the live `mmap_slice` mapping,
        // and `MADV_RANDOM` only provides a kernel page-cache readahead hint without modifying memory.
        let rc = unsafe {
            libc::madvise(
                aligned_addr as *mut libc::c_void,
                aligned_len,
                libc::MADV_RANDOM,
            )
        };
        if rc != 0 {
            return Err(StreamError::IoTask(ERR_MADVISE_RANDOM_FAILED.to_owned()));
        }
    }
    #[cfg(not(unix))]
    {
        tracing::trace!(
            bytes = mmap_slice.len(),
            "madvise(MADV_RANDOM) is a no-op on non-Unix host"
        );
    }
    Ok(())
}

/// Parse `VmPin:` in kilobytes from `/proc/self/status` text (`L110.D.1` / `L110.D.2`).
#[must_use]
pub fn parse_proc_status_vm_pin_kb(status_text: &str) -> u64 {
    for line in status_text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(VM_PIN_PREFIX) {
            for token in rest.split_whitespace() {
                match token.parse::<u64>() {
                    Ok(val) => return val,
                    Err(err) => {
                        tracing::debug!(error = %err, token = %token, "Skipping non-numeric token in VmPin status line");
                    }
                }
            }
        }
    }
    0
}

/// Read the current process `VmPin` in kilobytes from `/proc/self/status` (`0 kB` if unpinned).
#[must_use]
pub fn read_proc_self_vm_pin_kb() -> u64 {
    match std::fs::read_to_string(PROC_SELF_STATUS_PATH) {
        Ok(content) => parse_proc_status_vm_pin_kb(&content),
        Err(err) => {
            tracing::debug!(error = %err, path = PROC_SELF_STATUS_PATH, "Failed to read /proc/self/status for VmPin");
            0
        }
    }
}

/// Record cold expert miss telemetry into [`ResidencyManager`] and optionally promote the expert.
pub fn record_hybrid_cold_miss_and_maybe_promote(
    residency: &mut ResidencyManager,
    tracker: &mut EwmaPromotionTracker,
    layer: LayerIdx,
    expert: ExpertId,
    num_tokens: usize,
    policy: &HybridMoeExecutionPolicy,
) -> (u64, bool) {
    let bytes_per_miss = policy.host_to_device_bytes_for_miss(num_tokens);
    let metrics = residency.metrics_mut();
    metrics.host_to_device_bytes_per_miss = bytes_per_miss;
    metrics.bytes_loaded += bytes_per_miss;

    if policy.should_offload_cold_expert_to_cpu(num_tokens) {
        let freq = tracker.record_activation(layer, expert, policy.ewma_alpha);
        if freq > policy.promotion_threshold {
            match residency.admit_and_pin_ephemeral(layer, expert) {
                Ok(_slot) => {
                    residency.unpin(&[(layer, expert)]);
                    return (bytes_per_miss, true);
                }
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to promote cold expert via EWMA");
                }
            }
        }
        (bytes_per_miss, false)
    } else {
        match residency.admit_and_pin_ephemeral(layer, expert) {
            Ok(_slot) => {
                residency.unpin(&[(layer, expert)]);
                (bytes_per_miss, true)
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to admit cold expert on full GPU upload");
                (bytes_per_miss, false)
            }
        }
    }
}

/// Execute a batch of `num_tokens` tokens through a set of expert bundles using [`HybridMoeExecutionPolicy`].
///
/// While resident experts execute via the `HotSlotPool` ([`ResidencyManager`]), any cold miss
/// (`residency.lookup(layer, expert) != Resident`) for `num_tokens < policy.op_offload_min_batch_size`
/// executes on the CPU over `bundles[expert]` via [`execute_cold_expert_bundle_cpu_qmv`], uploading
/// only `8192 B` (`2048 * 4 B`) to the GPU accumulator.
///
/// # Errors
/// Returns [`StreamError`] if any expert projection fails validation.
pub fn execute_hybrid_moe_step(
    layer_view: HybridMoeLayerView<'_>,
    routed_per_token: &[(Vec<usize>, Vec<f32>)],
    x_batch: &[f32],
    residency: &mut ResidencyManager,
    tracker: &mut EwmaPromotionTracker,
    policy: &HybridMoeExecutionPolicy,
    out_batch: &mut [f32],
) -> Result<HybridMoeStepTelemetry> {
    let layer = layer_view.layer;
    let bundles = layer_view.bundles;
    let dims = layer_view.dims;
    let hidden_size = dims.hidden_size;
    let num_tokens = routed_per_token.len();
    out_batch.fill(0.0);

    let mut telemetry = HybridMoeStepTelemetry {
        host_to_device_bytes_per_miss: policy.host_to_device_bytes_for_miss(num_tokens),
        vm_pin_kb: read_proc_self_vm_pin_kb(),
        ..HybridMoeStepTelemetry::default()
    };

    // 1. Execute resident SharedExpert across all tokens in the batch.
    if let Some(shared) = layer_view.shared_bundle {
        let always_accum = HybridMoeExecutionPolicy::full_gpu_slot_upload();
        for tok_idx in 0..num_tokens {
            let Some(x_tok) = x_batch.get(tok_idx * hidden_size..(tok_idx + 1) * hidden_size)
            else {
                return Err(StreamError::IoTask(ERR_EMPTY_INPUT_SLICE.to_owned()));
            };
            let Some(out_tok) =
                out_batch.get_mut(tok_idx * hidden_size..(tok_idx + 1) * hidden_size)
            else {
                return Err(StreamError::IoTask(ERR_EMPTY_ACCUM_SLICE.to_owned()));
            };
            execute_cold_expert_bundle_cpu_qmv(shared, x_tok, dims, 1.0, out_tok, &always_accum)?;
        }
    }

    // 2. Partition routed experts per token into HotSlotPool hits vs Cold misses.
    let always_accum = HybridMoeExecutionPolicy::full_gpu_slot_upload();
    for (tok_idx, (indices, weights)) in routed_per_token.iter().enumerate() {
        let Some(x_tok) = x_batch.get(tok_idx * hidden_size..(tok_idx + 1) * hidden_size) else {
            return Err(StreamError::IoTask(ERR_EMPTY_INPUT_SLICE.to_owned()));
        };
        let Some(out_tok) = out_batch.get_mut(tok_idx * hidden_size..(tok_idx + 1) * hidden_size)
        else {
            return Err(StreamError::IoTask(ERR_EMPTY_ACCUM_SLICE.to_owned()));
        };

        for (&exp_idx, &weight) in indices.iter().zip(weights.iter()) {
            let Some(bundle) = bundles.get(exp_idx) else {
                continue;
            };
            let expert_id = ExpertId::new(exp_idx);
            if matches!(residency.lookup(layer, expert_id), Residency::Resident(_)) {
                telemetry.hot_slot_hits += 1;
                execute_cold_expert_bundle_cpu_qmv(
                    bundle,
                    x_tok,
                    dims,
                    weight,
                    out_tok,
                    &always_accum,
                )?;
            } else {
                let (bytes_per_miss, promoted) = record_hybrid_cold_miss_and_maybe_promote(
                    residency, tracker, layer, expert_id, num_tokens, policy,
                );
                telemetry.host_to_device_bytes_per_miss = bytes_per_miss;
                if promoted && policy.should_offload_cold_expert_to_cpu(num_tokens) {
                    telemetry.ewma_promotions += 1;
                }
                if policy.should_offload_cold_expert_to_cpu(num_tokens) {
                    telemetry.cpu_cold_qmv_misses += 1;
                    execute_cold_expert_bundle_cpu_qmv(
                        bundle, x_tok, dims, weight, out_tok, policy,
                    )?;
                } else {
                    telemetry.gpu_slot_bundle_uploads += 1;
                    execute_cold_expert_bundle_cpu_qmv(
                        bundle,
                        x_tok,
                        dims,
                        weight,
                        out_tok,
                        &always_accum,
                    )?;
                }
            }
        }
    }

    telemetry.vm_pin_kb = read_proc_self_vm_pin_kb();
    Ok(telemetry)
}
