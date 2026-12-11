//! Layer-range pipeline execution seam (`docs/design/llama_cpp_parity.md` §2.7, `L148.B.1`).
//!
//! A [`LayerRangeExecutor`] runs a contiguous `[start, end)` transformer layer range over a
//! `[batch_tokens, hidden_size]` residual activation. [`LocalLayerRangeExecutor`] executes the
//! range on the in-process model and is the worker side of `POST /v1/flm/layer-range/forward`;
//! the HTTP client executor (`RemoteLayerRangeDevice`) lives above the engine in `flm-runtime`
//! because the engine stays HTTP- and `tokio`-free (AGENTS.md §0.15).
//! [`LayerRangePipeline`] composes executors according to a [`crate::device::DevicePlacementPlan`]
//! so remote ranges enter the same [`crate::device::Stage`] schedule as local ones.

mod aux_state;
mod pipeline;
mod wire;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

pub use aux_state::{
    AUX_STATE_WIRE_MAGIC, AUX_STATE_WIRE_VERSION, Gemma4PleSlice, HEADER_FLM_AUX_BYTES,
    LayerRangeAuxiliaryState, MAX_AUX_DONOR_KV_SLICES, MAX_AUX_WIRE_BYTES, SharedKvDonorSlice,
    downstream_needed_donors, estimate_gemma4_aux_wire_bytes,
};
use flm_common::{Error, Result};
use flm_model::model::{LayerState, Model, ModelState};
pub use pipeline::LayerRangePipeline;
pub use wire::{
    ActivationDType, CHECKPOINT_DROP_ALL_SLOTS, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE,
    HEADER_BATCH_TOKENS, HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_SESSION,
    HEADER_FLM_SPEC_SNAPSHOTS, HEADER_FLM_SPEC_SNAPSHOTS_ENABLED, HEADER_FLM_TOKENS,
    HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER, LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS,
    LAYER_RANGE_BASE_TIMEOUT_SECS, LAYER_RANGE_HEAD_MIN_TIMEOUT,
    LAYER_RANGE_PER_LAYER_TIMEOUT_SECS, LAYER_RANGE_PER_STAGE_TIMEOUT_SECS,
    LAYER_RANGE_PREFILL_LAYER_TOKEN_DIVISOR, LAYER_RANGE_PREFILL_TOKEN_CAP, LayerRangeExecutor,
    LayerRangeWireHeader, MAX_CHECKPOINT_SLOTS_PER_SESSION, Q8_0_WIRE_BLOCK_BYTES,
    Q8_0_WIRE_BLOCK_ELEMS, compute_layer_range_request_timeout, total_chain_layers,
};

use super::{
    LayerRange, RemoteLayerRangeRequest, RemoteLayerRangeResponse,
    execute_local_layer_range_forward,
};
pub use super::{
    layer_range_gpu::{
        CheckpointStateSignature, DEFAULT_GPU_PREWAKE_BUDGET_MS, GPU_PREWAKE_SCRATCH_BYTES,
        GpuLayerRangeResources, HEADER_FLM_RING_HOPS, MAX_GPU_PREWAKE_BUDGET_MS,
        MIN_GPU_PREWAKE_BUDGET_MS, RingHopSpec, round_clamped_f32_to_i8,
        validate_layer_range_request,
    },
    layer_range_speculative::{
        INTERNAL_OVERLAP_CHECKPOINT_SLOT, OVERLAP_CHECKPOINT_SLOT, OverlappedVerifyOutcome,
        SpeculativePipelineVerifyResult, forward_single_layer_tokens_with_kda_snapshots,
    },
};

/// Alias naming [`LocalLayerRangeExecutor`] when configured with device-resident GPU execution.
pub type GpuLayerRangeExecutor = LocalLayerRangeExecutor;

/// Reusable per-layer scratch activations sized for `M * D` elements.
#[derive(Debug, Default)]
pub struct LayerScratch {
    pub(in crate::device) h_norm: Vec<f32>,
    pub(in crate::device) h_attn: Vec<f32>,
    pub(in crate::device) m_in: Vec<f32>,
    pub(in crate::device) h_mlp: Vec<f32>,
    pub(in crate::device) ple_tok: Vec<f32>,
    pub(in crate::device) ple_proj: Vec<f32>,
    pub(in crate::device) ple_gate: Vec<f32>,
}

impl LayerScratch {
    /// Sizes every buffer to exactly `elems` so callers borrow whole slices without indexing.
    pub fn resize_to(&mut self, elems: usize) {
        for buf in [
            &mut self.h_norm,
            &mut self.h_attn,
            &mut self.m_in,
            &mut self.h_mlp,
        ] {
            if buf.len() != elems {
                buf.resize(elems, 0.0);
            }
        }
    }
}

/// Default session identifier when `x-flm-session` is omitted.
const DEFAULT_SESSION_ID: &str = "default";

/// Runs one decoder layer in place over `h` (`[num_tokens, hidden_size]`).
///
/// Uses the CPU reference modules, mirroring the single-device decode path so a partitioned run is
/// bit-identical to an unpartitioned one.
///
/// # Errors
/// Returns [`Error::Config`] if `layer_idx` is out of bounds, unsupported, or inactive under a
/// sparse [`flm_model::loader::ActiveLayerMask`].
pub fn forward_layer_tokens(
    model: &Model,
    layer_idx: usize,
    model_state: &mut ModelState,
    h: &mut [f32],
    num_tokens: usize,
    scratch: &mut LayerScratch,
) -> Result<()> {
    let Some(layer_state) = model_state.layers.get_mut(layer_idx) else {
        return Err(Error::Config(format!(
            "layer {layer_idx}: missing execution state"
        )));
    };
    forward_single_layer_tokens_with_kda_snapshots(
        model,
        layer_idx,
        layer_state,
        h,
        num_tokens,
        scratch,
        None,
    )
}

/// Executes layer `layer_idx` over `[num_tokens, hidden_size]` activations for one `layer_state` (`L148.B.2`).
///
/// # Errors
/// Returns [`Error::Config`] if `layer_idx` is missing, incompatible, or inactive.
pub fn forward_single_layer_tokens(
    model: &Model,
    layer_idx: usize,
    layer_state: &mut LayerState,
    h: &mut [f32],
    num_tokens: usize,
    scratch: &mut LayerScratch,
) -> Result<()> {
    forward_single_layer_tokens_with_kda_snapshots(
        model,
        layer_idx,
        layer_state,
        h,
        num_tokens,
        scratch,
        None,
    )
}

/// Sized execution state for a contiguous layer range `[range.start, range.end)` (`L148.B.2`).
#[derive(Debug)]
pub struct RangeModelState {
    /// Layer states sized for `range.len()` only.
    pub layers: Vec<LayerState>,
    /// Donor layer states for cross-shard shared-KV references (`src_idx < range.start`, `L162.E.1`).
    pub donor_layers: std::collections::BTreeMap<usize, LayerState>,
    /// Per-position KDA recurrent + short-conv state snapshots (`seq_pos -> Vec<(local_idx, snapshot)>`)
    /// enabling exact `O(1)` rollback of stateful KDA layers (`L162.F.4`).
    pub kda_snapshots: std::collections::BTreeMap<
        usize,
        Vec<(usize, flm_model::modules::kda::KdaSpeculativeStepSnapshot)>,
    >,
    /// The layer range served.
    pub range: LayerRange,
    /// Per-layer flag (`true` when the layer shares another layer's KV cache and has no own KV).
    pub shared_kv_mask: Vec<bool>,
    /// KV cache precision configured for this range state.
    pub kv_precision: flm_common::KvPrecision,
    /// Fitted maximum context length in tokens (`min(model.max_position_embeddings, policy.kv_pages)`).
    pub max_context_tokens: usize,
}

impl RangeModelState {
    /// Returns mutable reference to the layer state for global `layer_idx`.
    pub fn get_layer_mut(&mut self, layer_idx: usize) -> Option<&mut LayerState> {
        let local_idx = layer_idx.checked_sub(self.range.start)?;
        self.layers.get_mut(local_idx)
    }
}

#[derive(Debug)]
pub(in crate::device) struct LocalLayerRangeSession {
    range_state: RangeModelState,
    seq_pos: usize,
    scratch: LayerScratch,
    checkpoints: super::layer_range_gpu::SessionCheckpointStore,
}

impl LocalLayerRangeSession {
    fn rewind_to(&mut self, target_pos: usize) -> Result<()> {
        if target_pos == 0 {
            self.range_state.reset_in_place();
            self.seq_pos = 0;
        } else if target_pos < self.seq_pos {
            self.range_state.truncate_to(target_pos)?;
            self.seq_pos = target_pos;
        } else if target_pos > self.seq_pos {
            return Err(Error::InvalidArgument(format!(
                "seq_pos {target_pos} exceeds the worker sequence position {}",
                self.seq_pos
            )));
        }
        Ok(())
    }
}

fn lock_session(
    session_arc: &Mutex<LocalLayerRangeSession>,
) -> Result<std::sync::MutexGuard<'_, LocalLayerRangeSession>> {
    session_arc
        .lock()
        .map_err(|e| Error::Compute(format!("layer-range session lock poisoned: {e}")))
}

/// In-process [`LayerRangeExecutor`] over a loaded [`Model`]: the worker side of
/// `POST /v1/flm/layer-range/forward`.
#[derive(Debug)]
pub struct LocalLayerRangeExecutor {
    pub(in crate::device) model: Arc<Model>,
    pub(in crate::device) range: LayerRange,
    pub(in crate::device) policy: flm_common::policy::ExecutionPolicy,
    pub(in crate::device) gpu: Option<GpuLayerRangeResources>,
    pub(in crate::device) gpu_prewake_enabled: AtomicBool,
    pub(in crate::device) max_sessions: usize,
    pub(in crate::device) sessions:
        Mutex<super::layer_range_gpu::SessionLruMap<LocalLayerRangeSession>>,
}

fn range_uses_streamed_gpu_moe(model: &Model, range: LayerRange) -> Result<bool> {
    if model.context.as_any().is::<flm_ops::CpuDevice>() {
        return Ok(false);
    }
    let has_empty_routed_experts = model.expert_store.is_some()
        && model
            .layers
            .iter()
            .take(range.end)
            .skip(range.start)
            .any(|layer| {
                matches!(
                    &layer.mlp,
                    flm_model::model::MlpModule::Moe(moe) if moe.experts.is_empty()
                )
            });
    let weights = if has_empty_routed_experts {
        model.ensure_graph_weights_with_residency(
            flm_model::model::graph_weights::ExpertResidency::Streaming,
        )?
    } else {
        model.ensure_graph_weights()?
    };
    for idx in range.start..range.end {
        let lw = weights.layer(flm_common::LayerIdx::new(idx))?;
        if matches!(
            &lw.mlp,
            flm_model::model::graph_weights::MlpWeights::Moe(moe) if moe.is_streaming
        ) {
            return Ok(true);
        }
    }
    Ok(false)
}

impl LocalLayerRangeExecutor {
    /// Creates an executor serving `range` of `model`, allocating KV state under `policy`.
    ///
    /// When `range` contains GPU `StreamedMoe` layers (`moe.is_streaming == true`), automatically
    /// reuses the model's cached streaming [`flm_stream::SlotPool`] / `ResidencyManager` / `IoPool`
    /// (or initializes a bounded pool under `policy`) and attaches a [`super::layer_range_gpu::ShardSlotPool`]
    /// via [`Self::new_with_streaming`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `range` is empty, exceeds the model's layer count, or covers
    /// any layer that is inactive on `model`.
    pub fn new(
        model: Arc<Model>,
        range: LayerRange,
        policy: flm_common::policy::ExecutionPolicy,
    ) -> Result<Self> {
        let num_layers = model.layers.len();
        if range.is_empty() || range.end > num_layers {
            return Err(Error::Config(format!(
                "layer range [{}, {}) is not a non-empty sub-range of 0..{num_layers}",
                range.start, range.end
            )));
        }
        for layer_idx in range.start..range.end {
            if let Some(layer) = model.layers.get(layer_idx)
                && !layer.is_active()
            {
                return Err(Error::Config(format!(
                    "layer {layer_idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
                )));
            }
        }
        if range_uses_streamed_gpu_moe(&model, range)? {
            let cached = if let Some(existing) =
                crate::state::lookup_cached_model_streaming_resources(&model)
            {
                Some(existing)
            } else {
                let init = crate::stream_init::init_streamed_layer_range_resources(&model, &policy);
                init.slot_pool.map(|slot_pool| {
                    let resources = crate::state::CachedModelStreamingResources {
                        slot_pool,
                        residency_template: init.residency_template,
                        io_pool: init.io_pool,
                    };
                    if init.is_fully_resident {
                        crate::state::seed_cached_model_streaming_resources(
                            &model,
                            resources.clone(),
                        );
                    }
                    resources
                })
            };
            if let Some(resources) = cached {
                tracing::info!(
                    start = range.start,
                    end = range.end,
                    slots = resources.slot_pool.num_slots(),
                    has_io_pool = resources.io_pool.is_some(),
                    "Auto-attached bounded ShardSlotPool for local streamed-MoE LayerRangeExecutor"
                );
                return Self::new_with_streaming(
                    model,
                    range,
                    policy,
                    Some(resources.slot_pool),
                    resources.residency_template,
                    resources.io_pool,
                );
            }
        }
        let gpu = GpuLayerRangeResources::try_new(&model, range)?;
        if gpu.is_some() {
            super::layer_range_gpu::evict_all_resident_shard_mmap_pages(&model);
        }
        Ok(Self {
            model,
            range,
            policy,
            gpu,
            gpu_prewake_enabled: AtomicBool::new(false),
            max_sessions: flm_config::placement::DEFAULT_MAX_WORKER_SESSIONS,
            sessions: Mutex::new(super::layer_range_gpu::SessionLruMap::default()),
        })
    }

    /// Returns the fitted maximum context length (in tokens) enforced by `self.policy` and `self.model`.
    #[must_use]
    pub fn fitted_max_context_tokens(&self) -> usize {
        let model_max = self.model.config.max_position_embeddings.max(1);
        let policy_kv_tokens = self
            .policy
            .kv_pages
            .max_pages()
            .saturating_mul(self.policy.kv_pages.tokens_per_page());
        if policy_kv_tokens > 0 {
            model_max.min(policy_kv_tokens)
        } else {
            model_max
        }
    }

    /// Opts this worker in (`true`) or out (`false`, the default) of bounded GPU DVFS pre-wake probes.
    #[must_use]
    pub fn with_gpu_prewake(self, enabled: bool) -> Self {
        self.gpu_prewake_enabled.store(enabled, Ordering::Relaxed);
        self
    }

    /// Updates the opt-in GPU pre-wake flag at runtime without reallocating buffers.
    pub fn set_gpu_prewake(&self, enabled: bool) {
        self.gpu_prewake_enabled.store(enabled, Ordering::Relaxed);
    }

    /// Returns `true` when opt-in GPU pre-wake probes are enabled on this worker.
    #[must_use]
    pub fn is_gpu_prewake_enabled(&self) -> bool {
        self.gpu_prewake_enabled.load(Ordering::Relaxed)
    }

    /// Returns the number of opt-in GPU pre-wake dispatches executed so far (`0` when disabled).
    #[must_use]
    pub fn gpu_prewake_dispatches(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, GpuLayerRangeResources::prewake_dispatches_total)
    }

    /// Returns `true` when the `4 MiB` GPU pre-wake scratch buffer has been lazily allocated.
    #[must_use]
    pub fn has_gpu_prewake_scratch(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(GpuLayerRangeResources::has_prewake_scratch)
    }

    fn lock_existing_session(
        &self,
        session_id: Option<&str>,
    ) -> Result<Option<Arc<Mutex<LocalLayerRangeSession>>>> {
        let key = session_id.unwrap_or(DEFAULT_SESSION_ID);
        let sessions = self
            .sessions
            .lock()
            .map_err(|e| Error::Compute(format!("layer-range session map lock poisoned: {e}")))?;
        Ok(sessions.get(key))
    }

    /// Returns the number of checkpoint slots currently stored for `session_id`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if a session mutex is poisoned.
    pub fn checkpoint_slot_count(&self, session_id: Option<&str>) -> Result<usize> {
        match self.lock_existing_session(session_id)? {
            Some(arc) => Ok(lock_session(&arc)?.checkpoints.len()),
            None => Ok(0),
        }
    }

    /// Sets the maximum number of concurrent session KV/recurrent state slots retained before
    /// least-recently-used idle eviction (clamped to `>= 1`).
    #[must_use]
    pub fn with_max_sessions(mut self, max_sessions: usize) -> Self {
        let cap = max_sessions.max(1);
        self.max_sessions = cap;
        match self.sessions.lock() {
            Ok(mut guard) => guard.evict_idle_down_to(cap),
            Err(err) => {
                tracing::warn!(error = %err, "Layer-range session map lock poisoned in with_max_sessions");
            }
        }
        self
    }

    /// Returns the configured LRU session cap for this worker shard.
    #[must_use]
    pub const fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    /// Returns the number of session state slots currently retained on this worker.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the session mutex is poisoned.
    pub fn active_session_count(&self) -> Result<usize> {
        let sessions = self
            .sessions
            .lock()
            .map_err(|e| Error::Compute(format!("layer-range session map lock poisoned: {e}")))?;
        Ok(sessions.len())
    }

    /// Forces this executor to use the CPU reference/SIMD forward path even if `model.context` is a GPU.
    #[must_use]
    pub fn with_cpu_only(mut self) -> Self {
        self.gpu = None;
        self
    }

    /// Returns `true` when GPU / Vulkan execution is active for this layer range (`L162.F.1`).
    #[must_use]
    pub const fn is_gpu_enabled(&self) -> bool {
        self.gpu.is_some()
    }

    /// Returns the attached per-shard `ShardSlotPool` assignable slot capacity, or `None` when
    /// running statically resident or on CPU.
    #[must_use]
    pub fn slot_pool_capacity(&self) -> Option<usize> {
        self.gpu
            .as_ref()
            .and_then(GpuLayerRangeResources::slot_pool_capacity)
    }

    /// Returns `true` when an on-demand `IoPool` `ShardDemandPager` is attached to this executor.
    #[must_use]
    pub fn has_demand_pager(&self) -> bool {
        self.gpu
            .as_ref()
            .and_then(GpuLayerRangeResources::demand_pager)
            .is_some()
    }

    /// Returns the number of layer-range forward passes executed on the GPU (`L162.F.1`).
    #[must_use]
    pub fn gpu_forwards_total(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, GpuLayerRangeResources::gpu_forwards_total)
    }

    /// Device weight byte footprint of active layers uploaded to the GPU (`0` when CPU-only).
    #[must_use]
    pub fn active_layer_device_bytes(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, GpuLayerRangeResources::active_layer_device_bytes)
    }

    /// Resident weight byte footprint of active decoder layers on the underlying model (`L162.C.1`).
    #[must_use]
    pub fn active_layer_weight_bytes(&self) -> usize {
        self.model.active_layer_weight_bytes()
    }

    /// The execution policy used by this executor.
    #[must_use]
    pub const fn policy(&self) -> &flm_common::policy::ExecutionPolicy {
        &self.policy
    }

    /// Sequence position the next default-session request must continue from.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the session mutex is poisoned.
    pub fn seq_pos(&self) -> Result<usize> {
        self.seq_pos_for_session(DEFAULT_SESSION_ID)
    }

    /// Sequence position the next request for `session_id` must continue from (`L148.B.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the session mutex is poisoned.
    pub fn seq_pos_for_session(&self, session_id: &str) -> Result<usize> {
        match self.lock_existing_session(Some(session_id))? {
            Some(arc) => Ok(lock_session(&arc)?.seq_pos),
            None => Ok(0),
        }
    }
}

impl LayerRangeExecutor for LocalLayerRangeExecutor {
    fn served_range(&self) -> LayerRange {
        self.range
    }

    fn fitted_max_context(&self) -> Option<usize> {
        Some(self.fitted_max_context_tokens())
    }

    fn evaluate_head_gpu(
        &self,
        model_instance_id: u64,
        hidden: &[f32],
        batch_tokens: usize,
        all_steps: bool,
        out_logits: &mut [f32],
    ) -> Result<bool> {
        if self.model.instance_id() != model_instance_id {
            return Ok(false);
        }
        let Some(ref gpu) = self.gpu else {
            return Ok(false);
        };
        if all_steps {
            gpu.evaluate_head_batch_gpu(&self.model, hidden, batch_tokens, out_logits)
        } else {
            let hidden_size = self.model.config.hidden_size;
            let last_start = batch_tokens.saturating_sub(1).saturating_mul(hidden_size);
            let last_hidden = hidden
                .get(last_start..last_start.saturating_add(hidden_size))
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "activation holds {} elements; last position needs {}..{}",
                        hidden.len(),
                        last_start,
                        last_start.saturating_add(hidden_size)
                    ))
                })?;
            gpu.evaluate_head_gpu(&self.model, last_hidden, out_logits)
        }
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> Result<RemoteLayerRangeResponse> {
        let (resp, _aux) =
            self.forward_layer_range_with_aux(req, &LayerRangeAuxiliaryState::default())?;
        Ok(resp)
    }

    fn forward_layer_range_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        validate_layer_range_request(req, self.range, self.model.config.hidden_size)?;
        let fitted_max = self.fitted_max_context_tokens();
        let required_end = req.seq_pos.saturating_add(req.batch_tokens);
        if required_end > fitted_max {
            return Err(Error::InvalidShape(format!(
                "layer-range request seq_pos ({}) + batch_tokens ({}) = {required_end} exceeds fitted max_context ({fitted_max})",
                req.seq_pos, req.batch_tokens
            )));
        }
        let session_key = req
            .session_id
            .as_deref()
            .unwrap_or(DEFAULT_SESSION_ID)
            .to_owned();
        let session_arc = {
            let mut sessions = self.sessions.lock().map_err(|e| {
                Error::Compute(format!("layer-range session map lock poisoned: {e}"))
            })?;
            sessions.get_or_insert_with(session_key, self.max_sessions, || LocalLayerRangeSession {
                range_state: RangeModelState::for_range(&self.model, &self.policy, self.range),
                seq_pos: 0,
                scratch: LayerScratch::default(),
                checkpoints: super::layer_range_gpu::SessionCheckpointStore::default(),
            })
        };
        let mut session = lock_session(&session_arc)?;
        session.rewind_to(req.seq_pos)?;
        let LocalLayerRangeSession {
            range_state,
            seq_pos,
            scratch,
            checkpoints: _,
        } = &mut *session;
        let model = Arc::clone(&self.model);
        let batch_tokens = req.batch_tokens;
        let (resp, out_aux) = if model.gemma4_ext.is_some() {
            if let Some(ref gpu) = self.gpu {
                gpu.forward_gemma4_range_gpu_with_aux(
                    &model,
                    req,
                    aux,
                    self.range.device,
                    range_state,
                )?
            } else {
                super::layer_range_speculative::forward_gemma4_layer_range_with_aux(
                    &model,
                    req,
                    aux,
                    self.range.device,
                    range_state,
                    scratch,
                )?
            }
        } else if let Some(ref gpu) = self.gpu {
            (
                gpu.forward_range_gpu(&model, req, self.range.device, range_state)?,
                LayerRangeAuxiliaryState::default(),
            )
        } else {
            let req_seq_pos = req.seq_pos;
            let range_start = self.range.start;
            let mut kda_step_snaps = Vec::new();
            let resp = execute_local_layer_range_forward(req, self.range.device, |l_idx, _, h| {
                let Some(layer_state) = range_state.get_layer_mut(l_idx) else {
                    return Err(Error::Config(format!(
                        "layer {l_idx}: outside range {:?}",
                        self.range
                    )));
                };
                kda_step_snaps.clear();
                forward_single_layer_tokens_with_kda_snapshots(
                    &model,
                    l_idx,
                    layer_state,
                    h,
                    batch_tokens,
                    scratch,
                    Some(&mut kda_step_snaps),
                )?;
                if !kda_step_snaps.is_empty() {
                    let local_idx = l_idx.saturating_sub(range_start);
                    range_state.record_kda_layer_snapshots(local_idx, req_seq_pos, &kda_step_snaps);
                }
                Ok(())
            })?;
            (resp, LayerRangeAuxiliaryState::default())
        };
        *seq_pos = seq_pos.saturating_add(batch_tokens);
        drop(session);
        Ok((resp, out_aux))
    }

    fn worker_info(&self) -> Option<super::layer_range_prefill::LayerRangeWorkerInfo> {
        let active_sessions = match self.active_session_count() {
            Ok(count) => count,
            Err(err) => {
                tracing::warn!(error = %err, "Failed reading active worker session count");
                0
            }
        };
        Some(super::layer_range_prefill::LayerRangeWorkerInfo {
            start_layer: self.range.start,
            end_layer: self.range.end,
            active_layer_weight_bytes: self.active_layer_weight_bytes() as u64,
            active_sessions,
            max_sessions: self.max_sessions,
            gpu_enabled: self.is_gpu_enabled(),
            max_ring_hops: 0,
        })
    }

    fn save_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> Result<()> {
        if slot == CHECKPOINT_DROP_ALL_SLOTS {
            return Err(Error::InvalidArgument(
                "slot u16::MAX is reserved for CHECKPOINT_DROP_ALL_SLOTS".to_owned(),
            ));
        }
        let Some(session_arc) = self.lock_existing_session(session_id)? else {
            return Err(Error::InvalidArgument(format!(
                "cannot save checkpoint slot {slot}: unknown layer-range session '{}'",
                session_id.unwrap_or(DEFAULT_SESSION_ID)
            )));
        };
        let mut session = lock_session(&session_arc)?;
        let sig = CheckpointStateSignature::new(
            self.range,
            self.model.config.hidden_size,
            session.range_state.kv_precision,
        );
        let seq_pos = session.seq_pos;
        let snap = session.range_state.capture_checkpoint(seq_pos, sig)?;
        session.checkpoints.insert(slot, snap);
        drop(session);
        Ok(())
    }

    fn load_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> Result<bool> {
        if slot == CHECKPOINT_DROP_ALL_SLOTS {
            return Ok(false);
        }
        let Some(session_arc) = self.lock_existing_session(session_id)? else {
            return Ok(false);
        };
        let mut session = lock_session(&session_arc)?;
        let LocalLayerRangeSession {
            range_state,
            seq_pos,
            checkpoints,
            ..
        } = &mut *session;
        let Some(saved) = checkpoints.get_touch(slot) else {
            return Ok(false);
        };
        let sig = CheckpointStateSignature::new(
            self.range,
            self.model.config.hidden_size,
            range_state.kv_precision,
        );
        let gpu_ctx = self
            .gpu
            .is_some()
            .then_some((&self.model.context, self.fitted_max_context_tokens()));
        *seq_pos = range_state.restore_checkpoint(saved, sig, gpu_ctx)?;
        drop(session);
        Ok(true)
    }

    fn drop_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> Result<()> {
        if let Some(session_arc) = self.lock_existing_session(session_id)? {
            lock_session(&session_arc)?.checkpoints.drop_slot(slot);
        }
        Ok(())
    }

    fn rollback_session(&self, session_id: Option<&str>, seq_pos: usize) -> Result<()> {
        if let Some(session_arc) = self.lock_existing_session(session_id)? {
            lock_session(&session_arc)?.rewind_to(seq_pos)?;
        }
        Ok(())
    }

    fn reset_session(&self, session_id: Option<&str>) -> Result<()> {
        if let Some(session_arc) = self.lock_existing_session(session_id)? {
            lock_session(&session_arc)?.rewind_to(0)?;
        }
        Ok(())
    }

    fn is_gpu_prewake_enabled(&self) -> bool {
        self.gpu_prewake_enabled.load(Ordering::Relaxed)
    }

    fn prewake_gpu(&self, budget_ms: u16) -> bool {
        if !self.gpu_prewake_enabled.load(Ordering::Relaxed) {
            return false;
        }
        let Some(ref gpu) = self.gpu else {
            return false;
        };
        gpu.prewake_gpu(&self.model.context, budget_ms)
    }
}
