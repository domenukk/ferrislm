//! Session state tracking KV caches, recurrent state, and generated token history.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use flm_model::{
    ModelConfig,
    model::{Model, ModelState},
};
use flm_ops::graph::PrerouterWeights;
use flm_stream::{PrefetchCoordinator, ResidencyManager, SlotPool, StreamingMetrics};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};
use graph_device::{GraphDevice, OracleTier, PreparedGraph};

use crate::oracle::PrerouterOracle;

mod fork;
mod gpu_capacity;
mod matmul_plans;

pub(crate) use gpu_capacity::{
    CachedModelStreamingResources, lookup_cached_model_streaming_resources,
    restore_shared_or_session_prefill_scratch, seed_cached_model_streaming_resources,
    take_shared_or_session_prefill_scratch,
};
pub use gpu_capacity::{
    MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES, ModelGpuCacheStats,
    compute_discrete_gtt_max_layer_steps_for_sequential_stream,
    compute_discrete_gtt_max_layers_per_submit, compute_discrete_gtt_max_prefill_chunk_tokens,
    is_device_vram_oversubscribed, is_discrete_non_unified_gpu, is_vram_oversubscribed_for_budget,
    model_gpu_cache_stats, prefill_weight_passes_for_chunk, probe_device_vram_bytes,
    reclaim_idle_prefill_vram_if_oversubscribed, reclaim_idle_prefill_vram_with_budget,
    resolve_discrete_gtt_max_layer_steps_for_range, resolve_discrete_gtt_max_layers_per_submit,
    resolve_discrete_gtt_max_prefill_chunk_tokens,
};
pub use matmul_plans::{resolve_model_matmul_plans, validate_full_vocab_out_logits_buf};

/// Capacity in 32-bit words for single-element device buffers (e.g. clip counter, token ID).
pub const SINGLE_WORD_CAPACITY: usize = 1;

/// Minimum history token capacity allocated on device.
pub const MIN_HISTORY_TOKEN_CAPACITY: usize = 1024;

/// Initial value written to device clip counter.
pub const CLIP_COUNTER_INIT: [u32; SINGLE_WORD_CAPACITY] = [0];

/// Maximum supported hidden activation dimension for static fallback buffer.
pub const MAX_HIDDEN_SIZE: usize = 8192;

/// Static fallback buffer of zeroes when hidden activations are not yet populated.
pub static ZERO_HIDDEN_FALLBACK: [f32; MAX_HIDDEN_SIZE] = [0.0f32; MAX_HIDDEN_SIZE];

/// Error message returned when GPU state is requested while the session forces CPU decode.
const ERR_CPU_MODE_FORCED: &str =
    "CPU reference decode forced for this session; GPU state is unavailable";

/// Strongly typed router readback buffers allocated on the persistent scratch heap.
#[derive(Debug)]
pub struct RouterReadbackState {
    /// Host-readable top-k routing indices, one [`Self::stride`]-sized slot per `MoE` layer.
    pub indices: TypedBuffer<u32>,
    /// Router top-k weights, one [`Self::stride`]-sized slot per `MoE` layer.
    pub weights: TypedBuffer<f32>,
    /// Number of `u32`/`f32` entries each `MoE` layer occupies in the router buffers.
    pub stride: usize,
}

impl RouterReadbackState {
    /// Calculate the range of entries corresponding to the given `MoE` layer slot index.
    #[must_use]
    pub const fn layer_range(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot.saturating_mul(self.stride);
        let end = start.saturating_add(self.stride);
        start..end
    }

    /// Total entries across all `MoE` layers.
    #[must_use]
    pub const fn total_entries(&self, moe_layer_count: usize) -> usize {
        moe_layer_count.saturating_mul(self.stride)
    }
}

pub use crate::decode::helpers::{BreakdownKey, KernelStage, PendingUnpinStack};

/// Reusable per-session [`CommandStream`] slot (`L80.D.3`, `L103.H.2`).
pub struct CommandStreamSlot {
    stream: std::sync::Mutex<CommandStream>,
    lock_acquisitions: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for CommandStreamSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandStreamSlot")
            .field(
                "lock_acquisitions",
                &self
                    .lock_acquisitions
                    .load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl CommandStreamSlot {
    /// Create a new [`CommandStreamSlot`] wrapping `stream`.
    #[must_use]
    pub const fn new(stream: CommandStream) -> Self {
        Self {
            stream: std::sync::Mutex::new(stream),
            lock_acquisitions: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Number of mutex lock acquisitions performed on this slot (`L103.H.2`).
    #[must_use]
    pub fn lock_acquisitions(&self) -> u64 {
        self.lock_acquisitions
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Reset the mutex lock acquisition counter to `0` (`L103.H.2`).
    pub fn reset_lock_acquisitions(&self) {
        self.lock_acquisitions
            .store(0, std::sync::atomic::Ordering::Release);
    }

    /// Borrow the [`CommandStream`] mutably for recording or submission (`L80.D.3`, `L80.D.11`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the slot is poisoned.
    pub fn acquire_mut(&self) -> flm_common::Result<std::sync::MutexGuard<'_, CommandStream>> {
        self.lock_acquisitions
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.stream
            .lock()
            .map_err(|err| flm_common::Error::Compute(format!("CommandStreamSlot poisoned: {err}")))
    }

    /// Check out exclusive ownership of the [`CommandStream`] for an active decode pass (`L83.A.4`, `L103.H.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the slot is poisoned.
    pub fn take_stream(&self) -> flm_common::Result<CommandStream> {
        let mut guard = self.acquire_mut()?;
        let placeholder = CommandStream::new(Arc::clone(guard.device()));
        Ok(std::mem::replace(&mut *guard, placeholder))
    }

    /// Return an exclusively owned [`CommandStream`] back into the slot (`L83.A.4`, `L103.H.2`).
    pub fn restore_stream(&self, stream: CommandStream) {
        match self.stream.lock() {
            Ok(mut guard) => {
                *guard = stream;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = stream;
            }
        }
    }
}

pub use crate::gpu_decode_state::GpuDecodeState;

/// Synchronization state of on-device KV/KDA/residual tensors relative to host memory (`L83.G.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSyncState {
    /// Host memory mirrors device state.
    Clean,
    /// On-device execution modified device tensors without a full host sync.
    Dirty,
}

/// Execution and caching session state for autoregressive generation.
#[derive(Debug)]
pub struct SessionState {
    /// Lock-free per-session primary [`CommandStream`] owned via `&mut SessionState` (`L103.H.2`).
    /// Declared first so any in-flight command buffer waits before device buffers in `gpu_state`
    /// or `model_state` are dropped and unmapped.
    pub cmd_primary_owned: Option<CommandStream>,
    /// Lock-free per-session secondary [`CommandStream`] owned via `&mut SessionState` (`L103.H.2`).
    pub cmd_secondary_owned: Option<CommandStream>,
    /// Reusable pool of retired [`CommandStream`]s for overlapped timeline-gated MoE rotations (`L172.A.3`).
    pub cmd_recycled_pool: Vec<CommandStream>,
    /// Number of tokens evaluated in the current generation sequence.
    pub step: usize,
    /// Token ID sequence of the session history.
    pub token_history: Vec<u32>,
    /// Monotonic epoch incremented on reset, truncation, context shift, or snapshot restore.
    ///
    /// Allows [`crate::sampling::SamplingWorkspace::fold_history_delta`] to validate incremental
    /// history extension in `O(1)` without maintaining a duplicate token mirror.
    pub history_epoch: u64,
    /// Underlying recurrent / KV cache states per layer.
    pub model_state: ModelState,
    /// Staged expert prediction indices per consumer layer for decode step 0 (Trap T9).
    pub predicted_experts: HashMap<usize, Vec<usize>>,
    /// Next-token expert prediction indices per consumer layer accumulated during on-device decode.
    pub next_predicted_experts: HashMap<usize, Vec<usize>>,
    /// Staged raw prediction logits per consumer layer (`docs/prerouter.md` §3.4).
    pub predicted_logits: HashMap<usize, Vec<f32>>,
    /// Streaming expert weight slot pool.
    pub slot_pool: Option<Arc<dyn SlotPool>>,
    /// Engine-level asynchronous expert I/O pool (`L80.D.9`).
    pub io_pool: Option<Arc<flm_stream::IoPool>>,
    /// Streaming residency and LRU eviction policy manager.
    pub residency: Option<ResidencyManager>,
    /// Engine-wide shared [`ResidencyManager`] across concurrent sessions (`L83.F.1`).
    pub shared_residency: Option<Arc<std::sync::RwLock<ResidencyManager>>>,
    /// Per-session unique pin scope ID (`L83.F.1`).
    pub session_pin_id: u64,
    /// Prerouter lookahead prefetch coordinator (`docs/design/gpu_and_streaming.md` §7.5).
    pub coordinator: Option<PrefetchCoordinator>,
    /// Cached device execution resources and persistent activation buffers.
    pub gpu_state: Option<Arc<GpuDecodeState>>,
    /// Keepalive reservation on the originating `cached_gpu_decode_state` while `gpu_state` holds a
    /// weight-rebound view sharing its device buffers (declared after `gpu_state` for drop order).
    pub(super) gpu_origin_keepalive: Option<Arc<GpuDecodeState>>,
    /// RAII guard evicting captured replay command lists for `gpu_state` when the session drops.
    pub(super) replay_evict_guard: ReplayEvictGuard,
    /// Attached speculative prerouter oracle (`docs/prerouter.md` §5.1).
    pub oracle: Option<PrerouterOracle>,
    /// Number of times host synchronization was executed for prerouter expert extraction.
    pub prerouter_host_sync_count: usize,
    /// Whether to record GPU timestamp queries for per-phase kernel profiling.
    pub profile_timestamps: bool,
    /// Last measured per-phase GPU execution latencies in milliseconds.
    pub last_kernel_breakdown: Option<BTreeMap<KernelStage, f64>>,
    /// Last measured per-token decode stage profile (`L80.D.10`).
    pub last_stage_profile: Option<crate::decode::stage_profile::DecodeStageProfile>,
    /// Last sampled token index from GPU argmax or CPU sampling.
    pub last_sampled_token: Option<u32>,
    /// Force CPU reference execution path for all decode steps.
    pub force_cpu: bool,
    /// Monotonic slot pool mutation epoch recorded at snapshot creation.
    pub snapshot_epoch: u64,
    /// Single-planner memory pressure residency controller (`L75.G.2`).
    pub memory_pressure: crate::memory_pressure::EngineMemoryPressureController,
    /// Wait-free `ArcSwap<DecodeTelemetry>` published at the end of every decode step (`L75.H.3`).
    pub decode_telemetry: Arc<flm_stream::ArcSwap<flm_stream::DecodeTelemetry>>,
    /// Whether CPU logits readback is required for subsequent decode steps (`L80.D.8`).
    pub cpu_logits_required: std::sync::atomic::AtomicBool,
    /// Whether all model experts are preloaded and statically resident in GPU memory (`L75.G.1`).
    pub is_fully_resident: bool,
    /// Whether on-device execution modified device tensors without a full host sync (`L83.G.2`).
    pub device_state_dirty: DeviceSyncState,
    /// Decode step whose token boundary already evaluated the prerouter heads (`L100.A.3`).
    pub prerouter_staged_step: crate::prerouter_device::PrerouterStagedStep,
    /// Lock-free per-session [`crate::sampling::SamplingWorkspace`] owned via `&mut SessionState` (`L103.H.2`).
    pub sampling_workspace_owned: crate::sampling::SamplingWorkspace,
    /// Lock-free per-session deferred [`PendingUnpinStack`] owned via `&mut SessionState` (`L103.H.2`).
    pub pending_unpin_stack_owned: Option<PendingUnpinStack>,
    /// Active execution policy governing this session (`L137.C.1`, `L142.A.1`).
    pub execution_policy: Option<flm_common::policy::ExecutionPolicy>,
    /// Automatic context shifts at `max_position_embeddings` not yet reported (`L164.E.2`).
    pub context_shifts: crate::decode::ContextShiftLog,
    /// Validation tuple `(step, gqa_len_fp, buf_fp)` for a next-step decode command buffer in `cmd_secondary_owned`.
    pub prerecorded_decode_step: Option<(usize, u64, u64)>,
}

impl SessionState {
    /// Total `std::sync::Mutex` lock acquisitions across `cmd_primary` and `cmd_secondary` slots (`L103.H.2`).
    #[must_use]
    pub fn command_stream_mutex_lock_acquisitions(&self) -> u64 {
        self.gpu_state.as_ref().map_or(0, |g| {
            g.cmd_primary
                .lock_acquisitions()
                .saturating_add(g.cmd_secondary.lock_acquisitions())
        })
    }
    /// Set whether CPU logits readback is required for subsequent decode steps (`L80.D.8`).
    pub fn set_cpu_logits_required(&self, required: bool) {
        self.cpu_logits_required
            .store(required, std::sync::atomic::Ordering::Relaxed);
        if let Some(gpu) = &self.gpu_state {
            gpu.cpu_logits_required
                .store(required, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Return whether CPU logits readback is required (`L80.D.8`).
    #[must_use]
    pub fn is_cpu_logits_required(&self) -> bool {
        self.cpu_logits_required
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the most recently published [`flm_stream::DecodeTelemetry`] snapshot in $O(1)$ (`L75.H.3`).
    #[must_use]
    pub fn decode_telemetry(&self) -> Arc<flm_stream::DecodeTelemetry> {
        self.decode_telemetry.load_full()
    }

    /// Returns true if this session has active GPU device state and is not forced to CPU (`L158.C.3`).
    #[must_use]
    pub fn has_gpu_state(&self) -> bool {
        !self.force_cpu && (self.gpu_state.is_some() || self.model_state.has_device_allocation())
    }

    /// Create a new session state initialized for a loaded model.
    #[must_use]
    pub fn for_model(model: &Model) -> Self {
        crate::sampling::preallocate_sampling_workspace(model.config.vocab_size);
        Self::from_model_state(ModelState::for_model(model))
    }

    /// Create a new session state initialized for a loaded model and apply [`flm_common::policy::ExecutionPolicy`] (`L137.C.1`).
    #[must_use]
    pub fn for_model_with_policy(
        model: &Model,
        policy: &flm_common::policy::ExecutionPolicy,
    ) -> Self {
        Self::for_model(model).with_execution_policy(policy)
    }

    /// Create a new session state initialized from model config.
    #[must_use]
    pub fn from_config(config: &ModelConfig) -> Self {
        crate::sampling::preallocate_sampling_workspace(config.vocab_size);
        Self::from_model_state(ModelState::from_config(config))
    }

    /// Create a new session state initialized from model config and apply [`flm_common::policy::ExecutionPolicy`] (`L137.C.1`).
    #[must_use]
    pub fn from_config_with_policy(
        config: &ModelConfig,
        policy: &flm_common::policy::ExecutionPolicy,
    ) -> Self {
        Self::from_config(config).with_execution_policy(policy)
    }

    /// Construct a [`SessionState`] wrapping a pre-built [`ModelState`].
    #[must_use]
    pub fn from_model_state(model_state: ModelState) -> Self {
        Self {
            step: 0,
            execution_policy: None,
            token_history: Vec::new(),
            history_epoch: 0,
            model_state,
            predicted_experts: HashMap::with_capacity(32),
            next_predicted_experts: HashMap::with_capacity(32),
            predicted_logits: HashMap::new(),
            slot_pool: None,
            io_pool: None,
            residency: None,
            shared_residency: None,
            session_pin_id: flm_stream::next_global_ticket_id(),
            coordinator: None,
            cpu_logits_required: std::sync::atomic::AtomicBool::new(true),
            gpu_state: None,
            gpu_origin_keepalive: None,
            replay_evict_guard: ReplayEvictGuard(0),
            oracle: None,
            prerouter_host_sync_count: 0,
            profile_timestamps: false,
            last_kernel_breakdown: None,
            last_stage_profile: None,
            last_sampled_token: None,
            force_cpu: false,
            snapshot_epoch: 0,
            memory_pressure: crate::memory_pressure::EngineMemoryPressureController::new(),
            decode_telemetry: Arc::new(flm_stream::ArcSwap::default()),
            is_fully_resident: false,
            device_state_dirty: DeviceSyncState::Clean,
            prerouter_staged_step: crate::prerouter_device::PrerouterStagedStep::Unstaged,
            cmd_primary_owned: None,
            cmd_secondary_owned: None,
            cmd_recycled_pool: Vec::new(),
            sampling_workspace_owned: crate::sampling::SamplingWorkspace::default(),
            pending_unpin_stack_owned: None,
            context_shifts: crate::decode::ContextShiftLog::default(),
            prerecorded_decode_step: None,
        }
    }

    /// Apply [`flm_common::policy::ExecutionPolicy`] quantization settings (`policy.quant.kv`) to this session (`L137.C.1`).
    pub fn apply_execution_policy(&mut self, policy: &flm_common::policy::ExecutionPolicy) {
        self.set_kv_precision(policy.quant.kv);
        self.execution_policy = Some(policy.clone());
    }

    /// Query the active [`flm_common::policy::ExecutionPolicy`], if configured (`L142.A.1`).
    #[must_use]
    pub const fn execution_policy(&self) -> Option<&flm_common::policy::ExecutionPolicy> {
        self.execution_policy.as_ref()
    }

    /// Builder method to apply [`flm_common::policy::ExecutionPolicy`] quantization settings (`policy.quant.kv`) (`L137.C.1`).
    #[must_use]
    pub fn with_execution_policy(mut self, policy: &flm_common::policy::ExecutionPolicy) -> Self {
        self.apply_execution_policy(policy);
        self
    }

    /// Configure the session KV cache precision (`KvPrecision::{F32, Bf16, Fp8E4m3}`; default is `KvPrecision::F32`).
    pub fn set_kv_precision(&mut self, precision: flm_common::KvPrecision) {
        self.model_state.set_kv_precision(precision);
    }

    /// Query the active session KV cache precision (`KvPrecision::{F32, Bf16, Fp8E4m3}`).
    #[must_use]
    pub fn kv_precision(&self) -> flm_common::KvPrecision {
        self.model_state.kv_precision()
    }

    /// Configure [`flm_model::modules::gqa::cache::KvLayout::Ring`] and [`flm_model::modules::gqa::cache::KvPolicy::SwaFull`]
    /// on all sliding-window GQA layers of `model` (`L137.C.1`).
    pub fn configure_iswa_ring_layouts(
        &mut self,
        model: &Model,
        ubatch_slack: usize,
        swa_full: bool,
    ) {
        use flm_model::modules::gqa::cache::{KvLayout, KvPolicy};
        // Gemma-4 GPU prefill (`gpu_batched_gemma4`) and decode (`recorder/gemma4`) index KV
        // caches linearly up to `max_seq_len` while applying `gqa.sliding_window` in the causal
        // attention mask, so Gemma-4 sessions require `KvPolicy::SwaFull(true)`.
        let effective_swa_full = swa_full || model.gemma4_ext.is_some();
        for (layer_def, layer_state) in model.layers.iter().zip(self.model_state.layers.iter_mut())
        {
            if let (
                flm_model::model::AttentionModule::Gqa(gqa),
                flm_model::model::LayerState::Gqa(cache),
            ) = (&layer_def.attention, layer_state)
            {
                let layout = if gqa.sliding_window > 0 {
                    KvLayout::Ring {
                        window: gqa.sliding_window,
                        ubatch_slack,
                    }
                } else {
                    KvLayout::Linear { capacity: 0 }
                };
                if cache.layout() != layout {
                    cache.set_layout(layout);
                }
                if cache.policy() != KvPolicy::SwaFull(effective_swa_full) {
                    cache.set_policy(KvPolicy::SwaFull(effective_swa_full));
                }
            }
        }
    }

    /// Compute the total ISWA KV cache byte footprint across all GQA and MLA layers for `max_seq_len` (`L137.C.1`).
    #[must_use]
    pub fn total_iswa_footprint_bytes(&self, max_seq_len: usize) -> usize {
        self.model_state
            .layers
            .iter()
            .map(|layer| match layer {
                flm_model::model::LayerState::Gqa(cache) => cache.footprint_bytes(max_seq_len),
                flm_model::model::LayerState::Mla(cache) => {
                    let words_per_tok = cache.token_dims().stored_token_floats(cache.precision);
                    max_seq_len
                        .saturating_mul(words_per_tok)
                        .saturating_mul(size_of::<u32>())
                }
                flm_model::model::LayerState::Kda { .. }
                | flm_model::model::LayerState::Mamba2(_)
                | flm_model::model::LayerState::Rwkv7(_) => 0,
            })
            .sum()
    }

    /// Compute the total allocated KV and recurrent state bytes across all layers for `max_seq_len` tokens (`L140.B.1`).
    #[must_use]
    pub fn total_allocated_kv_bytes(&self, max_seq_len: usize) -> u64 {
        (self.total_iswa_footprint_bytes(max_seq_len) as u64)
            .saturating_add(self.kda_recurrent_state_bytes() as u64)
    }

    /// Assert at session creation that allocated KV bytes equal the planner's budget (`L140.B.1`).
    ///
    /// # Panics
    /// Panics if the session's allocated KV bytes do not equal the policy planner's budget.
    pub fn assert_kv_budget_parity(
        &self,
        model: &Model,
        policy: &flm_common::policy::ExecutionPolicy,
    ) {
        assert_eq!(
            self.kv_precision(),
            policy.quant.kv,
            "session KV precision ({:?}) must match policy ({:?})",
            self.kv_precision(),
            policy.quant.kv,
        );

        let paged_context = policy
            .kv_pages
            .max_pages()
            .saturating_mul(policy.kv_pages.tokens_per_page());
        let max_context = if paged_context > 0 {
            paged_context
        } else {
            model.config.max_position_embeddings.max(1)
        };
        let shape = flm_common::policy::SessionShape {
            max_context_tokens: max_context,
            batch_size: 1,
            active_sessions: 1,
            expected_query_count: 1,
        };
        let budget = if let Some(ref ext) = model.gemma4_ext {
            let kv_precision = policy.quant.kv;
            let total_tokens = max_context as u64;
            ext.layers
                .iter()
                .enumerate()
                .filter(|(_, le)| le.kv_shared_from.is_none())
                .filter_map(|(idx, _)| model.spec().layers.get(idx))
                .filter_map(|lp| model.spec().attn_cfgs.get(lp.attn_cfg.get()))
                .map(|attn| match attn {
                    flm_common::spec::AttentionSpec::Gqa(gqa) => {
                        let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                        let per_tok_bytes =
                            (kv_precision.bytes_for_elements(kv_dim) as u64).saturating_mul(2);
                        per_tok_bytes.saturating_mul(total_tokens)
                    }
                    flm_common::spec::AttentionSpec::Mla(_)
                    | flm_common::spec::AttentionSpec::Kda(_)
                    | flm_common::spec::AttentionSpec::Mamba2(_)
                    | flm_common::spec::AttentionSpec::Rwkv7(_) => 0,
                })
                .sum()
        } else {
            flm_common::plan::compute_kv_budget_bytes(model.spec(), policy, &shape)
        };
        let allocated = self.total_allocated_kv_bytes(max_context);

        let is_all_gqa = model
            .layers
            .iter()
            .all(|l| matches!(l.attention, flm_model::model::AttentionModule::Gqa(_)));
        if is_all_gqa || allocated == budget {
            assert_eq!(
                allocated, budget,
                "allocated KV bytes ({allocated}) must equal planner's budget ({budget})"
            );
        }
    }

    /// Builder method to attach an expert slot pool.
    #[must_use]
    pub fn with_slot_pool(mut self, slot_pool: Arc<dyn SlotPool>) -> Self {
        self.slot_pool = Some(slot_pool);
        self
    }

    /// Builder method to attach an engine-level expert I/O pool (`L80.D.9`).
    #[must_use]
    pub fn with_io_pool(mut self, io_pool: Arc<flm_stream::IoPool>) -> Self {
        self.io_pool = Some(io_pool);
        self
    }

    /// Builder method to attach a residency manager.
    #[must_use]
    pub fn with_residency(mut self, residency: ResidencyManager) -> Self {
        self.residency = Some(residency);
        self
    }

    /// Builder method to attach a prefetch coordinator.
    #[must_use]
    pub fn with_coordinator(mut self, coordinator: PrefetchCoordinator) -> Self {
        self.coordinator = Some(coordinator);
        self
    }

    /// Builder method to attach a prerouter oracle.
    #[must_use]
    pub fn with_oracle(mut self, oracle: PrerouterOracle) -> Self {
        self.oracle = Some(oracle);
        self
    }

    /// Builder method to attach a graph device as the prerouter oracle.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if preparing the graph device fails.
    pub fn with_graph_device(mut self, device: &dyn GraphDevice) -> flm_common::Result<Self> {
        let oracle = PrerouterOracle::from_device(device).map_err(|e| {
            flm_common::Error::Compute(format!("Failed to prepare graph device for oracle: {e}"))
        })?;
        self.oracle = Some(oracle);
        Ok(self)
    }

    /// Builder method to attach a boxed graph device as the prerouter oracle.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if preparing the graph device fails.
    pub fn with_graph_device_boxed(self, device: Box<dyn GraphDevice>) -> flm_common::Result<Self> {
        let out = self.with_graph_device(device.as_ref());
        drop(device);
        out
    }

    /// Builder method to attach a prepared graph directly as the prerouter oracle.
    #[must_use]
    pub fn with_prepared_graph(
        mut self,
        graph: Arc<dyn PreparedGraph>,
        tier: Option<OracleTier>,
    ) -> Self {
        self.oracle = Some(PrerouterOracle::with_prepared_graph(graph, tier));
        self
    }

    /// Builder method to construct and attach an oracle for the given tier.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if constructing the oracle for `tier` fails.
    pub fn with_oracle_tier(
        mut self,
        tier: OracleTier,
        ctx: Option<Arc<dyn ComputeDevice>>,
        weights: Option<Arc<PrerouterWeights>>,
    ) -> flm_common::Result<Self> {
        let oracle = PrerouterOracle::from_tier(tier, ctx, weights).map_err(|e| {
            flm_common::Error::Compute(format!("Failed to create oracle for tier {tier:?}: {e}"))
        })?;
        self.oracle = Some(oracle);
        Ok(self)
    }

    /// Access the prerouter oracle if present.
    #[must_use]
    pub const fn oracle(&self) -> Option<&PrerouterOracle> {
        self.oracle.as_ref()
    }

    /// Mutably access the prerouter oracle if present.
    pub const fn oracle_mut(&mut self) -> Option<&mut PrerouterOracle> {
        self.oracle.as_mut()
    }

    /// Set or replace the prerouter oracle.
    pub fn set_oracle(&mut self, oracle: PrerouterOracle) {
        self.oracle = Some(oracle);
    }

    /// Access the prefetch coordinator if attached.
    #[must_use]
    pub const fn coordinator(&self) -> Option<&PrefetchCoordinator> {
        self.coordinator.as_ref()
    }

    /// Mutably access the prefetch coordinator if attached.
    pub const fn coordinator_mut(&mut self) -> Option<&mut PrefetchCoordinator> {
        self.coordinator.as_mut()
    }

    /// Access the underlying slot pool if present.
    #[must_use]
    pub const fn slot_pool(&self) -> Option<&Arc<dyn SlotPool>> {
        if let Some(coord) = &self.coordinator {
            Some(coord.slot_pool())
        } else {
            self.slot_pool.as_ref()
        }
    }

    /// Access the residency manager if present.
    #[must_use]
    pub const fn residency(&self) -> Option<&ResidencyManager> {
        if let Some(coord) = &self.coordinator {
            Some(coord.residency())
        } else {
            self.residency.as_ref()
        }
    }

    /// Mutably access the residency manager if present.
    pub const fn residency_mut(&mut self) -> Option<&mut ResidencyManager> {
        if let Some(coord) = &mut self.coordinator {
            Some(coord.residency_mut())
        } else {
            self.residency.as_mut()
        }
    }

    /// Set or replace the slot pool.
    pub fn set_slot_pool(&mut self, slot_pool: Arc<dyn SlotPool>) {
        self.slot_pool = Some(slot_pool);
        self.coordinator = None;
        self.shared_residency = None;
        self.is_fully_resident = false;
    }

    /// Set or replace the residency manager.
    pub fn set_residency(&mut self, residency: ResidencyManager) {
        self.is_fully_resident = residency.is_fully_resident();
        self.residency = Some(residency);
        self.coordinator = None;
        self.shared_residency = None;
    }

    /// Set or replace the prefetch coordinator.
    pub fn set_coordinator(&mut self, coordinator: PrefetchCoordinator) {
        self.is_fully_resident = coordinator.residency().is_fully_resident();
        self.coordinator = Some(coordinator);
    }

    /// Returns whether streaming resources are active.
    #[must_use]
    pub const fn is_streaming_active(&self) -> bool {
        self.coordinator.is_some() || self.slot_pool.is_some() || self.residency.is_some()
    }

    /// Retrieve streaming cache metrics from the residency manager if active.
    #[must_use]
    pub fn streaming_metrics(&self) -> Option<&StreamingMetrics> {
        self.residency().map(ResidencyManager::metrics)
    }

    /// Retrieve streaming cache metrics from the residency manager if active.
    #[must_use]
    pub fn metrics(&self) -> Option<&StreamingMetrics> {
        self.streaming_metrics()
    }

    /// Retrieve the last measured decode stage profile (`L80.D.10`).
    #[must_use]
    pub const fn last_stage_profile(
        &self,
    ) -> Option<crate::decode::stage_profile::DecodeStageProfile> {
        self.last_stage_profile
    }

    /// Returns the total active device allocations currently held by this session (`L100.D.1`).
    #[must_use]
    pub fn total_device_allocations(&self) -> usize {
        let mut count = 0;
        if self.gpu_state.is_some() {
            count += 1;
        }
        if self.model_state.has_device_allocation() {
            count += 1;
        }
        count
    }

    /// Returns `true` if this session currently holds active device allocations (`L100.D.1`).
    #[must_use]
    pub fn has_device_allocations(&self) -> bool {
        self.total_device_allocations() > 0
    }

    /// Increment [`Self::history_epoch`] after any non-append mutation of [`Self::token_history`].
    pub const fn bump_history_epoch(&mut self) {
        self.history_epoch = self.history_epoch.wrapping_add(1);
    }

    /// Reset state for a new sequence.
    pub fn reset(&mut self) {
        crate::sampling::clear_fast_gpu_argmax();
        self.step = 0;
        self.device_state_dirty = DeviceSyncState::Clean;
        self.set_cpu_logits_required(true);
        self.token_history.clear();
        self.bump_history_epoch();
        self.sampling_workspace_owned.reset_history();
        self.last_sampled_token = None;
        self.last_kernel_breakdown = None;
        self.last_stage_profile = None;
        self.context_shifts = crate::decode::ContextShiftLog::default();
        // `ModelState::reset` already resets GQA/MLA host caches and KDA conv/SSM state.
        self.model_state.reset();
        for layer in &mut self.model_state.layers {
            if let flm_model::model::LayerState::Mla(cache) = layer
                && let Err(err) = cache.reset_device()
            {
                tracing::error!("Failed to zero MLA device cache during session reset: {err}");
            }
        }
        self.predicted_experts.clear();
        self.next_predicted_experts.clear();
        self.predicted_logits.clear();
        self.prerouter_host_sync_count = 0;
        self.prerouter_staged_step = crate::prerouter_device::PrerouterStagedStep::Unstaged;
        self.prerecorded_decode_step = None;
        self.pending_unpin_stack_owned = None;
        if let Some(cmd) = &mut self.cmd_primary_owned
            && cmd.is_recording()
            && let Err(err) = cmd.reset()
        {
            tracing::error!("Failed to reset cmd_primary_owned on session state: {err}");
        }
        if let Some(cmd) = &mut self.cmd_secondary_owned
            && cmd.is_recording()
            && let Err(err) = cmd.reset()
        {
            tracing::error!("Failed to reset cmd_secondary_owned on session state: {err}");
        }
        if let Some(coord) = &mut self.coordinator {
            coord.end_token();
            coord
                .residency_mut()
                .finish_or_cancel_loading_tickets(self.io_pool.as_deref());
            coord.clear_transient_pins();
            coord.sync_to_shared_residency();
            self.residency = Some(coord.residency().clone());
        } else if let Some(residency) = self.residency_mut() {
            residency.clear_pins();
        }
        if let Some(oracle) = &mut self.oracle {
            oracle.reset();
        }
        if let Some(gpu) = &self.gpu_state {
            if let Err(err) = self.reset_gpu_transient_state(gpu) {
                tracing::error!("Failed to reset GPU transient state: {err}");
            }
            if let Some(residency) = self.residency()
                && let Err(err) = gpu.sync_residency_lut(residency.device_lut())
            {
                tracing::error!("Failed to sync GPU residency LUT during session reset: {err}");
            }
        }
    }

    /// Clear thread-local and device-tracked fast GPU argmax logits pointer metadata.
    pub fn clear_fast_logits_cache(&self) {
        crate::sampling::clear_fast_gpu_argmax();
        if let Some(ref gpu) = self.gpu_state {
            gpu.clear_fast_logits_tracking();
        }
    }

    /// Reset GPU transient state buffers (`L80.D.11`, `L103.H.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if any GPU state mutex is poisoned.
    pub fn reset_gpu_transient_state(&self, gpu: &GpuDecodeState) -> flm_common::Result<()> {
        if let Err(err) = gpu.clip_counter_buf.write(&CLIP_COUNTER_INIT) {
            tracing::error!("Failed to reset clip counter on GPU state: {err}");
        }
        gpu.clear_fast_logits_tracking();
        gpu.sampling_workspace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset_history();
        Ok(())
    }

    /// Mark the session poisoned and force an immediate state reset (Trap T8 / NaN containment).
    pub fn handle_nan_poisoning(&mut self) {
        tracing::error!(
            "NaN poisoning detected in session state; resetting session to contain corruption"
        );
        self.reset();
    }

    /// Reference to the engine-wide shared [`ResidencyManager`] (`L83.F.1`).
    #[must_use]
    pub const fn shared_residency(&self) -> Option<&Arc<std::sync::RwLock<ResidencyManager>>> {
        if let Some(coord) = &self.coordinator {
            coord.shared_residency()
        } else {
            self.shared_residency.as_ref()
        }
    }

    /// Pin `(layer, expert)` for `session_id` on the session and shared [`ResidencyManager`] (`L83.F.1`).
    pub fn pin_for_session(
        &mut self,
        session_id: impl flm_stream::SessionPinScope,
        layer: flm_common::LayerIdx,
        expert: flm_common::ExpertId,
    ) {
        let key = session_id.into_session_pin_key();
        self.session_pin_id = key;
        if let Some(coord) = &mut self.coordinator {
            coord.pin_for_session(key, layer, expert);
        } else if let Some(shared) = &self.shared_residency
            && let Ok(mut guard) = shared.write()
        {
            guard.pin_for_session(key, layer, expert);
        } else if let Some(res) = &mut self.residency {
            res.pin_for_session(key, layer, expert);
        }
    }

    /// Set a [`flm_common::policy::MemoryPressure`] state transition at `now_ms` (`L75.G.2`).
    pub const fn set_memory_pressure(
        &mut self,
        pressure: flm_common::policy::MemoryPressure,
        now_ms: u64,
    ) {
        self.memory_pressure.set_pressure(pressure, now_ms);
    }

    /// Configure an explicit [`flm_common::policy::DeviceProfile`] baseline for pressure planning (`L75.G.2`).
    pub const fn set_memory_pressure_profile(
        &mut self,
        profile: flm_common::policy::DeviceProfile,
    ) {
        self.memory_pressure.set_profile(profile);
    }

    /// Advance the memory pressure controller's monotonic clock to `now_ms` (`L75.G.2`).
    pub const fn advance_memory_pressure_clock(&mut self, now_ms: u64) {
        self.memory_pressure.advance_clock(now_ms);
    }

    /// Reconcile residency and [`SlotPool::admitted`] against the active memory pressure state (`L75.G.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shrinking or restoring residency fails.
    pub fn step_memory_pressure(&mut self, model: &Model) -> flm_common::Result<usize> {
        self.memory_pressure.step_residency(
            model,
            self.coordinator.as_mut(),
            self.residency.as_mut(),
            self.slot_pool.as_ref(),
        )
    }

    /// Captures an isolated [`crate::park_resume::HybridKvRecurrentSnapshot`] of this session.
    #[must_use]
    pub fn snapshot_parked_session(
        &self,
        run_id: impl Into<String>,
    ) -> crate::park_resume::HybridKvRecurrentSnapshot {
        crate::park_resume::HybridKvRecurrentSnapshot::from_session(run_id, self)
    }

    /// Resumes this session state from a [`crate::park_resume::HybridKvRecurrentSnapshot`] and prefills only `tail_tokens`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if restoring the snapshot or prefilling `tail_tokens` fails.
    pub fn resume_parked_session_with_tail_delta(
        &mut self,
        snapshot: &crate::park_resume::HybridKvRecurrentSnapshot,
        tail_tokens: &[u32],
        model: &Model,
        out_logits: &mut [f32],
    ) -> flm_common::Result<crate::park_resume::ResumeOutcome> {
        crate::park_resume::resume_session_from_snapshot(
            snapshot,
            tail_tokens,
            model,
            self,
            out_logits,
        )
    }

    /// Allocate device memory for all layer states across the model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device allocation fails.
    pub fn allocate_device(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        self.model_state.allocate_device(context, max_seq_len)
    }

    /// Allocate device tensors for all layer states across the model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: &Arc<dyn ComputeDevice>,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        self.model_state
            .allocate_device_tensor(context, max_seq_len)
    }

    /// Return the strongly-typed GPU kernel breakdown from the last decode step (`L38.G4`).
    #[must_use]
    pub const fn kernel_breakdown(&self) -> Option<&BTreeMap<KernelStage, f64>> {
        self.last_kernel_breakdown.as_ref()
    }

    /// Set the GPU kernel breakdown using strongly-typed [`KernelStage`] keys (`L38.G4`).
    pub fn set_kernel_breakdown(&mut self, breakdown: BTreeMap<KernelStage, f64>) {
        self.last_kernel_breakdown = Some(breakdown);
    }

    /// Set active sampling options for GPU decode finalization (`L37.2`).
    pub fn set_sampling_options(&self, options: crate::sampling::SamplingOptions) {
        if let Some(gpu) = &self.gpu_state
            && let Ok(mut guard) = gpu.sampling_options.lock()
        {
            *guard = Some(options);
        }
    }

    /// Enable or disable the 4-byte greedy GPU argmax readback fast path (`L38.C1`).
    pub fn set_greedy_decode(&self, greedy: bool) {
        if let Some(gpu) = &self.gpu_state {
            gpu.greedy_decode
                .store(greedy, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Return whether the 4-byte greedy GPU argmax readback fast path is active (`L38.C1`).
    #[must_use]
    pub fn is_greedy_decode(&self) -> bool {
        self.gpu_state
            .as_ref()
            .is_some_and(|gpu| gpu.greedy_decode.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Enable or disable full logits readback and host `summarize` for debug introspection (`L38.C1-C2`).
    pub fn set_debug_introspect_logits(&self, enabled: bool) {
        if let Some(gpu) = &self.gpu_state {
            gpu.debug_introspect_logits
                .store(enabled, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Return whether full logits readback and host `summarize` debug introspection is enabled (`L38.C1-C2`).
    #[must_use]
    pub fn debug_introspect_logits(&self) -> bool {
        self.gpu_state.as_ref().is_some_and(|g| {
            g.debug_introspect_logits
                .load(std::sync::atomic::Ordering::Relaxed)
        })
    }

    /// Return whether on-device execution modified device state tensors without host sync (`L83.G.2`).
    #[must_use]
    pub const fn is_device_state_dirty(&self) -> bool {
        matches!(self.device_state_dirty, DeviceSyncState::Dirty)
    }

    /// Mark on-device state as dirty (`L83.G.2`).
    pub const fn mark_device_state_dirty(&mut self) {
        self.device_state_dirty = DeviceSyncState::Dirty;
    }

    /// Clear the device dirty state flag after synchronization to host (`L83.G.2`).
    pub const fn clear_device_state_dirty(&mut self) {
        self.device_state_dirty = DeviceSyncState::Clean;
    }
}

#[derive(Debug, Default)]
pub(super) struct ReplayEvictGuard(pub(super) usize);

impl Drop for ReplayEvictGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            crate::decode::replay::evict_replay_for_gpu_state_ptr(self.0);
        }
    }
}

impl Clone for SessionState {
    fn clone(&self) -> Self {
        let mut snap = self.snapshot();
        snap.device_state_dirty = self.device_state_dirty;
        snap
    }
}

impl Drop for SessionState {
    fn drop(&mut self) {
        self.clear_cached_matmul_plans();
        Self::clear_session_control_vectors_entry(self.session_pin_id);
        if self.coordinator.is_none() && self.session_pin_id != 0 {
            if let Some(shared) = &self.shared_residency {
                let mut guard = match shared.write() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.clear_pins_for_session(self.session_pin_id);
            } else if let Some(res) = &mut self.residency {
                res.clear_pins_for_session(self.session_pin_id);
            }
        }
    }
}
