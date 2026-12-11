#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod constrained;
pub mod context_shift;
pub mod control_vector;
pub mod decode;
pub mod device;
pub mod device_anchor_ring;
/// Perplexity and evaluation harness (`L111.A.4`).
pub mod eval {
    pub mod kld;
    pub mod kv_cache_bench;
    pub mod perplexity;
    pub mod tasks;
    pub use perplexity::*;
}
pub mod gpu_decode_state;
pub mod grammar;
pub mod memory_pressure;
pub mod oracle;
pub mod park_resume;
pub mod prefill;
pub mod prerouter_cascade;
pub mod prerouter_device;
pub mod prerouter_step;
pub mod pressure;
pub mod reasoning_governor;
pub mod sampling;
pub mod speculative;
pub mod state;
pub mod state_machine;
pub mod strata_exec;
pub mod stream_init;
pub mod verify;
pub mod warmup;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub use flm_model::modules::audio::{
    AudioSpeechDecoder, DISCRETE_AUDIO_BOS_TAG, DISCRETE_AUDIO_EOS_TAG,
    encode_audio_bytes_to_discrete_tokens, format_discrete_audio_tokens,
    parse_discrete_audio_tokens,
};

/// Total count of device memory readbacks performed across session forks/snapshots (`L153.B.5`).
pub static FLM_DEVICE_READBACKS_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Return the total number of device memory readbacks performed (`L153.B.5`).
#[must_use]
pub fn device_readbacks_total() -> u64 {
    FLM_DEVICE_READBACKS_TOTAL.load(Ordering::SeqCst)
}

/// Reset the device memory readback counter to zero (`L153.B.5`).
pub fn reset_device_readbacks_total() {
    FLM_DEVICE_READBACKS_TOTAL.store(0, Ordering::SeqCst);
}

/// Record a device memory readback (`L153.B.5`).
pub fn record_device_readback() {
    FLM_DEVICE_READBACKS_TOTAL.fetch_add(1, Ordering::SeqCst);
}

pub use constrained::{
    AllowedTokensMask, ArraySchema, AutomatonState, CompiledSchema, ConstraintState,
    GrammarGateState, GrammarPhase, IntegerSchema, JsonAutomaton, NumberSchema, ObjectSchema,
    SchemaConstraint, SchemaConstraintCache, SchemaNode, StringSchema, ThinkingDfa, VocabTokens,
};
pub use context_shift::{
    ContextShiftError, ContextShiftReport, FullAttentionChunkData, FullAttentionChunkSnapshot,
    SameBatchSpan, TwoHorizonSwaCache, compute_discard_span, gather_ring_cols,
    rotate_session_chunk_keys, shift_context_window, shift_session_context_window,
};
pub use control_vector::{
    ControlVectorBuffer, ControlVectorLayerRange, ControlVectorSpec, DIRECTION_TENSOR_PREFIX,
    active_control_vectors, apply_layer_epilogue_add_rmsnorm, forward_with_control_vectors,
    forward_with_control_vectors_and_layer_residuals,
};
pub use decode::{
    DecodeStageProfile, KernelStage, decode_step, decode_step_profiled,
    decode_step_with_stage_profile,
};
pub use device::{
    DeviceBackendKind, DevicePreference, backend_kind_of, create_cpu_device, detect_best_device,
    select_compute_device, select_compute_device_by_name,
};
use flm_common::{GenerationConfig, Result};
pub use flm_model::{
    ArchRegistry, LayerState, ModelConfig, QuantLinear,
    loader::ActiveLayerMask,
    model::{AttentionModule, Model},
    vision::{
        MediaCacheConfig, MediaCacheError, MediaCacheKey, MediaCacheMetrics, MediaEmbeddingCache,
        MediaSlotHit, MediaSlotIndex, MediaSlotReservation, MediaSlotResolution,
    },
};
pub use flm_stream::{
    PrefetchCoordinator, ResidencyManager, SlotPool, StreamManager, StreamMode, StreamOptions,
    SubmitKind,
};
use flm_tokenizer::Tokenizer;
pub use gpu_compute::{
    BufferDesc, BufferHandle, ComputeDevice, ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError,
    DeviceKindHint, KernelSpec, MailboxSupport, MemoryUsage, SubgroupSupport, UploadStrategy,
};
pub use grammar::*;
pub use graph_device::{
    BackendId, Deadline, GraphDevice, GraphError, OracleTier, PreparedGraph, Ticket,
};
pub use half::bf16;
pub use oracle::{PrerouterOracle, PrerouterRoutingConfig};
pub use park_resume::{
    CancellableParkOperation, DEFAULT_RADIX_KV_SNAPSHOT_PREFIX, HybridKvRecurrentSnapshot,
    MAX_HOT_WAKE_LATENCY_MICROS, ParkProgress, ParkResumePhase, ParkedEngineState,
    RadixKvSnapshotId, ResumeOutcome, compute_deterministic_snapshot_id,
    resume_session_from_snapshot,
};
pub use prefill::{
    AdaptiveChunkAdjustment, AdaptiveChunkConfig, AdaptiveChunkStepOutcome,
    AdaptivePrefillChunkController, FLM_PREFILL_HOST_SYNCS_TOTAL, GpuPrefillScratch,
    GrammarConstraintSpec, PREFILL_SCRATCH_ROLE_COUNT, PrefillChunkSize, PrepareAndPrefillResult,
    PrepareAndPrefillTimings, StreamedPrefillMode, compute_session_resident_ratio,
    expected_active_experts, inc_prefill_host_syncs, is_prefill_prerouter_enabled, prefill,
    prefill_async, prefill_host_syncs_total, prefill_intermediate_chunk, prefill_plan,
    prefill_with_streamed_mode, reset_prefill_host_syncs_total, reset_streamed_prefill_counters,
    resolve_session_streamed_prefill_mode, should_use_ondemand_streamed_prefill,
    streamed_prefill_expert_uploads_total, streamed_prefill_ondemand_layers_total,
    streamed_prefill_whole_layer_layers_total,
};
pub use prerouter_device::{
    prefill_prerouter_head_evals_total, reset_prefill_prerouter_head_evals_total,
};
pub use reasoning_governor::{
    AWAIT_THINK_OPEN_MAX_TOKENS, DEFAULT_REASONING_BUDGET_LARGE, DEFAULT_REASONING_BUDGET_SMALL,
    DEFAULT_REASONING_BUDGET_TINY, DecodeStream, FORCED_CHANNEL_CLOSE_SUFFIX,
    FORCED_THINK_CLOSE_PREFIX, FORCED_THINK_CLOSE_SUFFIX, ForceCloseReason, GovernorAction,
    ModelParamShape, PROMPT_TAIL_PROBE_TOKENS, REASONING_ANSWER_RESERVE_TOKENS, ReasoningGovernor,
    STREAMING_REASONING_CAP_CHAT, STREAMING_REASONING_CAP_HUGE_CPU, STREAMING_REASONING_CAP_TOOLS,
    SUPPRESS_EOS_LOGIT, THINK_MARKER_PAIRS, ThinkMarkerPair, collect_eos_token_ids,
    default_reasoning_budget_for_params, forced_close_text_for_marker, forced_think_close_text,
    is_visible_answer_text, resolve_reasoning_budget, streaming_reasoning_cap, suppress_eos_logits,
    think_pair_opened_by_prompt_tail,
};
pub use sampling::{
    FnLogitsProcessor, LogitSamplerPipeline, LogitsProcessor, SampleOutput, SamplingOptions,
    SamplingParams, SamplingWorkspace, apply_repetition_penalty, mask_logits, sample_categorical,
    sample_greedy, sample_token, sample_token_step, sample_token_with_output,
    sample_token_with_processor,
};
pub use speculative::{
    AcceptanceModel, BASE_PROBE_INTERVAL, CostModel, DEFAULT_ACCEPTANCE_EWMA_ALPHA,
    DEFAULT_ACCEPTANCE_MIN_SAMPLES, DEFAULT_COST_CLAMP_FRACTION, DEFAULT_COST_EWMA_ALPHA,
    DEFAULT_INITIAL_ACCEPTANCE_RATE, DEFAULT_THINKING_CLOSE_TAG, Drafter, MAX_PROBE_INTERVAL,
    MTP_PENDING_FLUSH_TOKENS, MtpDrafter, MtpLookaheadPair, NON_EXPERT_WEIGHT_MIB_PER_ROUND,
    PromptLookupDrafter, QuarantinedExpertEntry, ROUTED_EXPERT_WEIGHT_MIB_PER_ROUND, SlotPinClass,
    SpeculativeDepthController, SpeculativeExecutionParams, SpeculativeMetrics, SpeculativeOptions,
    SpeculativeRoundResult, SpeculativeSlotQuarantine, SpeculativeTokenGenerator,
    SpeculativeVerifyWorkspace, StagedSpeculativePrerouterRoutes, compute_class_s_max_depth,
    compute_expert_union_ratio, encode_mtp_lookahead_key, execute_speculative_round,
};
pub use state::{GpuDecodeState, ModelGpuCacheStats, SessionState, model_gpu_cache_stats};
pub use state_machine::{
    AsyncTokenGenerator, DEFAULT_YIELD_BUDGET_MS, DecodeStateMachine, DecodeStep,
    DeviceAsyncCompletion, ERR_YIELD_BUDGET_ABORTED, GpuCompletion, LogitsMut,
    NativePollCompletion, NativePoller, StepOutput, YieldBudget, YieldNow, decode_step_async,
    decode_step_async_with_waiter, decode_step_native, drivers::GovernedAsyncGenerateRequest,
    prefill_intermediate_step_native,
};
pub use stream_init::load_memory_config_from_dir;
pub use verify::{
    GPU_PARITY_REL_L2_TOLERANCE, LayerGpuVerificationPair, LayerParityReport,
    LayerReferenceOutputs, LayerVerifier,
};

/// High-level Flm inference engine coordinating Model, `SessionState`, and Tokenizer.
#[derive(Debug)]
pub struct Engine {
    /// Full model graph.
    pub model: Arc<Model>,
    /// Tokenizer instance.
    pub tokenizer: Arc<dyn Tokenizer>,
    /// Default generation configuration.
    pub default_gen_config: GenerationConfig,
    /// Streaming options controlling slot pool and prefetch configuration.
    pub stream_options: StreamOptions,
    /// Shared GPU slot pool for streamed expert weights.
    pub slot_pool: Option<Arc<dyn SlotPool>>,
    /// Shared persistent background I/O worker pool for expert streaming.
    pub io_pool: Option<Arc<flm_stream::IoPool>>,
    /// Pre-populated residency manager template if experts are preloaded into GPU memory.
    pub residency_template: Option<ResidencyManager>,
    /// Engine-wide shared [`ResidencyManager`] across concurrent sessions (`L83.F.1`).
    pub shared_residency: Option<Arc<std::sync::RwLock<ResidencyManager>>>,
    /// Live engine-wide residency manager preserving warm `SlotPool` expert mappings across sessions and prompts.
    pub live_residency: std::sync::Mutex<Option<ResidencyManager>>,
    /// Whether 100% of routed experts fit in `slot_pool` and are permanently resident.
    pub is_fully_resident: bool,
    /// Attached speculative prerouter oracle (DESIGN §22).
    pub oracle: Option<PrerouterOracle>,
    /// Force CPU reference execution path for all decode steps.
    pub force_cpu: bool,
    /// Configured chunk size for prompt prefill.
    pub prefill_chunk_size: PrefillChunkSize,
    /// Dynamic memory pressure residency controller (`L80.C.2`).
    pub memory_controller: std::sync::Mutex<memory_pressure::EngineMemoryPressureController>,
    /// Underlying execution policy governing KV precision, paging, and residency (`L140.B.1`).
    pub policy: flm_common::policy::ExecutionPolicy,
}

/// Streaming token generator iterator yielding tokens one at a time.
#[derive(Debug)]
pub struct TokenGenerator<'a> {
    engine: &'a Engine,
    session: SessionState,
    logits: Vec<f32>,
    remaining_tokens: usize,
    /// Request sampling options with the base seed already resolved.
    options: SamplingOptions,
    eos_id: u32,
    is_first: bool,
    finished: bool,
    schema_constraint: Option<SchemaConstraint>,
    logits_processor: Option<Arc<std::sync::Mutex<dyn LogitsProcessor>>>,
}

impl TokenGenerator<'_> {
    /// Borrow the current session state.
    #[must_use]
    pub const fn session(&self) -> &SessionState {
        &self.session
    }
    /// Mutably borrow the current session state.
    pub const fn session_mut(&mut self) -> &mut SessionState {
        &mut self.session
    }
    /// Number of tokens remaining in budget.
    #[must_use]
    pub const fn remaining_tokens(&self) -> usize {
        self.remaining_tokens
    }
    /// Current token history.
    #[must_use]
    pub fn token_history(&self) -> &[u32] {
        &self.session.token_history
    }
    /// Attach a schema constraint to this token generator.
    #[must_use]
    pub fn with_schema_constraint(mut self, constraint: SchemaConstraint) -> Self {
        self.session.set_cpu_logits_required(true);
        self.schema_constraint = Some(constraint);
        self
    }
    /// Attach a custom logits processor to this token generator.
    #[must_use]
    pub fn with_logits_processor(
        mut self,
        processor: Arc<std::sync::Mutex<dyn LogitsProcessor>>,
    ) -> Self {
        self.session.set_cpu_logits_required(true);
        self.logits_processor = Some(processor);
        self
    }
}

impl Iterator for TokenGenerator<'_> {
    type Item = Result<u32>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished || self.remaining_tokens == 0 {
            return None;
        }

        let options = self
            .options
            .for_step(self.is_first, self.engine.first_token_greedy());
        let needs_cpu_logits = self.schema_constraint.is_some()
            || self.logits_processor.is_some()
            || sampling::InlineSamplingPlan::requires_host_logits(&options);
        if needs_cpu_logits && let Some(gpu) = &self.session.gpu_state {
            gpu.cpu_logits_required.store(true, Ordering::Relaxed);
            if gpu.last_fast_logits_ptr.load(Ordering::Relaxed) != 0 {
                if let Err(err) = gpu.out_logits_buf.read_into(&mut self.logits) {
                    self.finished = true;
                    return Some(Err(flm_common::Error::Compute(format!(
                        "Failed to read logits for CPU constraint: {err}"
                    ))));
                }
                gpu.last_fast_logits_ptr.store(0, Ordering::Relaxed);
            }
        }
        let token = match self.session.sample_token_step_with_workspace(
            &mut self.logits,
            &self.session.token_history,
            &options,
            self.schema_constraint.as_ref(),
            self.logits_processor.as_deref(),
        ) {
            Ok(t) => {
                tracing::debug!(
                    token_id = t,
                    remaining = self.remaining_tokens,
                    is_first = self.is_first,
                    "Sampled next token"
                );
                t
            }
            Err(e) => {
                self.finished = true;
                self.session.handle_nan_poisoning();
                return Some(Err(e));
            }
        };

        self.is_first = false;
        self.remaining_tokens -= 1;

        if token == self.eos_id || self.engine.tokenizer.is_eos(token) {
            self.finished = true;
            return None;
        }

        let next_options = self
            .options
            .for_step(false, self.engine.first_token_greedy());
        let next_needs_cpu = self.schema_constraint.is_some()
            || self.logits_processor.is_some()
            || sampling::InlineSamplingPlan::requires_host_logits(&next_options);
        self.session.set_cpu_logits_required(next_needs_cpu);
        self.session.set_sampling_options(next_options);
        if let Err(e) = decode_step(
            &self.engine.model,
            token,
            &mut self.session,
            &mut self.logits,
        ) {
            self.finished = true;
            if matches!(e, flm_common::Error::NanPoisoning(_)) {
                self.session.handle_nan_poisoning();
            }
            return Some(Err(e));
        }
        if !self.session.prerouter_staged_for_current_step() {
            self.session.stage_prerouter(&self.engine.model);
        }
        Some(Ok(token))
    }
}
impl Drop for TokenGenerator<'_> {
    fn drop(&mut self) {
        self.engine.update_live_residency(&self.session);
    }
}

impl Engine {
    /// Return the execution policy governing this engine (`L140.B.1`).
    #[must_use]
    pub const fn policy(&self) -> &flm_common::policy::ExecutionPolicy {
        &self.policy
    }

    /// Reference to the engine-wide shared [`ResidencyManager`] (`L83.F.1`).
    #[must_use]
    pub const fn shared_residency(&self) -> Option<&Arc<std::sync::RwLock<ResidencyManager>>> {
        self.shared_residency.as_ref()
    }

    /// Returns a clone of the live engine-wide [`ResidencyManager`] reflecting all currently warm `SlotPool` slots.
    #[must_use]
    pub fn current_residency(&self) -> Option<ResidencyManager> {
        if let Some(ref shared) = self.shared_residency
            && let Ok(guard) = shared.read()
        {
            return Some(guard.clone());
        }
        match self.live_residency.lock() {
            Ok(guard) => {
                if let Some(ref live) = *guard {
                    return Some(live.clone());
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "live_residency mutex poisoned in current_residency");
            }
        }
        self.residency_template.clone()
    }

    /// Updates the live engine-wide [`ResidencyManager`] from a completed or yielded [`SessionState`].
    pub fn update_live_residency(&self, state: &SessionState) {
        let latest = state
            .coordinator
            .as_ref()
            .map(|c| c.residency().clone())
            .or_else(|| state.residency.clone());
        if let Some(mut res) = latest {
            res.finish_or_cancel_loading_tickets(self.io_pool.as_deref());
            res.clear_pins();
            if let Some(ref shared) = self.shared_residency
                && let Ok(mut guard) = shared.write()
            {
                res.advance_sync_generation_past(guard.sync_generation());
                res.set_active_session_pin_id(0);
                guard.clone_from(&res);
            }
            match self.live_residency.lock() {
                Ok(mut guard) => {
                    *guard = Some(res);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "live_residency mutex poisoned in update_live_residency");
                }
            }
        }
    }

    /// Sets the cross-layer speculative MoE expert prefetch strategy (`L103.H.3`).
    pub const fn set_moe_prefetch_strategy(&mut self, strategy: flm_stream::MoePrefetchStrategy) {
        self.stream_options.strategy = strategy;
    }

    /// Return the live Tier-2 positional-read RAM bundle cache telemetry snapshot, if active (`L185.C`).
    #[must_use]
    pub fn pread_cache_stats(&self) -> Option<flm_stream::PreadBundleCacheStats> {
        if let Some(pool) = self.io_pool.as_deref()
            && let Some((hits, misses, resident_entries)) = pool.pread_cache_stats()
            && let Some(max_entries) = pool.pread_cache_max_entries()
        {
            return Some(flm_stream::PreadBundleCacheStats {
                hits,
                misses,
                resident_entries,
                max_entries,
                slot_bytes: pool.slot_pool().slot_bytes(),
            });
        }
        self.current_residency()
            .and_then(|res| res.pread_cache_stats())
    }

    /// Total GPU device buffer bytes allocated by the model graph weights and expert slot pool.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let gw_bytes = self
            .model
            .cached_graph_weights
            .get()
            .map_or(0, |gw| gw.device_bytes());
        let pool_bytes = self.slot_pool.as_ref().map_or(0, |p| {
            (p.total_slots() as u64).saturating_mul(p.stride_bytes() as u64)
        });
        gw_bytes.saturating_add(pool_bytes)
    }

    /// Return the streaming options configured for this engine.
    #[must_use]
    pub const fn stream_options(&self) -> &StreamOptions /* ref */ {
        &self.stream_options
    }

    /// Derive a strongly-typed [`flm_common::ExecutionPlan`] for this engine's model and session shape (`L80.C.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::PlanShortfall`] if host capabilities cannot satisfy model requirements.
    pub fn derive_execution_plan(
        &self,
        shape: &flm_common::SessionShape,
    ) -> Result<flm_common::ExecutionPlan> {
        self.model.derive_execution_plan(shape)
    }

    /// Return the slot pool used by this engine, if active.
    #[must_use]
    pub const fn slot_pool(&self) -> Option<&Arc<dyn SlotPool>> {
        self.slot_pool.as_ref()
    }

    /// Builder method to override or attach a custom [`SlotPool`] for testing or custom host memory.
    #[must_use]
    pub fn with_slot_pool(mut self, slot_pool: Arc<dyn SlotPool>) -> Self {
        let res = ResidencyManager::new_with_topology(
            slot_pool.num_slots(),
            &stream_init::model_layer_expert_counts(&self.model),
        );
        self.shared_residency = Some(Arc::new(std::sync::RwLock::new(res.clone())));
        self.live_residency = std::sync::Mutex::new(Some(res));
        self.slot_pool = Some(slot_pool);
        self
    }

    /// Re-run [`flm_common::policy::plan_with_config`] under `pressure` and shrink the engine's [`SlotPool`]
    /// admitted ceiling to the planned capacity (`L75.G.2`, `L80.C.2`).
    #[must_use]
    pub fn apply_memory_pressure(&self, pressure: flm_common::policy::MemoryPressure) -> usize {
        let now_ms = flm_common::Clock::now_epoch_ms();
        self.apply_memory_pressure_at(pressure, now_ms)
    }

    /// Set a memory pressure state transition at `now_ms` and reconcile slot pool admitted capacity (`L80.C.2`).
    #[must_use]
    pub fn apply_memory_pressure_at(
        &self,
        pressure: flm_common::policy::MemoryPressure,
        now_ms: u64,
    ) -> usize {
        let mut controller = match self.memory_controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!(error = %poisoned, "Engine memory controller mutex poisoned");
                poisoned.into_inner()
            }
        };
        controller.set_pressure(pressure, now_ms);
        let mut shared_guard = self.shared_residency.as_ref().map(|rw| {
            rw.write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        match controller.step_residency(
            &self.model,
            None,
            shared_guard.as_deref_mut(),
            self.slot_pool.as_ref(),
        ) {
            Ok(admitted) => admitted,
            Err(err) => {
                tracing::error!(error = %err, "Failed to reconcile memory pressure step residency on engine");
                0
            }
        }
    }

    /// Notify the engine's [`memory_pressure::EnginePressureFastPath`] of UI visibility changes (`L110.H.1`).
    pub fn set_background_ui_hidden(&self, hidden: bool) {
        let mut controller = match self.memory_controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        controller.set_background_ui_hidden(hidden);
    }

    /// Poll OS memory pressure via [`memory_pressure::EnginePressureFastPath`] and reconcile `shared_residency` + `SlotPool` (`L110.H.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shrinking residency fails.
    pub fn poll_pressure_fast_path(&self) -> Result<memory_pressure::DecodeStepPressureOutcome> {
        let fp = {
            let mut controller = match self.memory_controller.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            controller.ensure_fast_path()
        };
        let mut fp_guard = match fp.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut shared_guard = self.shared_residency.as_ref().map(|rw| {
            rw.write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        fp_guard.poll_and_reconcile_decode_step(
            None,
            shared_guard.as_deref_mut(),
            self.slot_pool.as_ref(),
        )
    }

    /// Advance the monotonic clock on the engine memory controller (`L80.C.2`).
    pub fn advance_memory_pressure_clock(&self, now_ms: u64) {
        let mut controller = match self.memory_controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!(error = %poisoned, "Engine memory controller mutex poisoned");
                poisoned.into_inner()
            }
        };
        controller.advance_clock(now_ms);
    }

    /// Return the timestamp (ms) since when Normal pressure has been active on the memory controller (`L80.C.2`).
    #[must_use]
    pub fn memory_pressure_normal_since_ms(&self) -> Option<u64> {
        let controller = match self.memory_controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!(error = %poisoned, "Engine memory controller mutex poisoned");
                poisoned.into_inner()
            }
        };
        controller.normal_since_ms()
    }

    /// Reconcile memory pressure and restore base slot pool capacity after [`flm_common::policy::PRESSURE_RECOVERY_MS`] (`L80.C.2`).
    #[must_use]
    pub fn step_memory_pressure(&self) -> usize {
        let now_ms = flm_common::Clock::now_epoch_ms();
        self.step_memory_pressure_at(now_ms)
    }

    /// Reconcile memory pressure at `now_ms` (`L80.C.2`).
    #[must_use]
    pub fn step_memory_pressure_at(&self, now_ms: u64) -> usize {
        let mut controller = match self.memory_controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!(error = %poisoned, "Engine memory controller mutex poisoned");
                poisoned.into_inner()
            }
        };
        controller.advance_clock(now_ms);
        let mut shared_guard = self.shared_residency.as_ref().map(|rw| {
            rw.write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        match controller.step_residency(
            &self.model,
            None,
            shared_guard.as_deref_mut(),
            self.slot_pool.as_ref(),
        ) {
            Ok(admitted) => admitted,
            Err(err) => {
                tracing::error!(error = %err, "Failed to reconcile memory pressure step residency on engine");
                0
            }
        }
    }

    /// Restore the engine's [`SlotPool`] admitted ceiling back to its baseline capacity (`L75.G.2`).
    #[must_use]
    pub fn restore_base_slot_pool_cap(&self) -> usize {
        self.set_background_ui_hidden(false);
        if let Some(ref shared) = self.shared_residency {
            let mut guard = shared
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Err(err) = guard.restore_base_slot_pool_cap() {
                tracing::warn!(error = %err, "Failed to restore base slot pool cap on shared_residency");
            }
        }
        if let Some(pool) = &self.slot_pool {
            let cap = pool.num_slots();
            pool.set_admitted(cap);
            cap
        } else {
            self.stream_options.slots
        }
    }

    /// Attach a prerouter oracle for speculative lookahead routing.
    #[must_use]
    pub fn with_oracle(mut self, oracle: PrerouterOracle) -> Self {
        self.oracle = Some(oracle);
        self
    }

    /// Builder method to attach a graph device as the prerouter oracle.
    ///
    /// # Errors
    /// Returns `Error` if graph preparation fails.
    pub fn with_graph_device(mut self, device: &dyn GraphDevice) -> Result<Self> {
        let oracle = PrerouterOracle::from_device(device).map_err(|e| {
            flm_common::Error::Compute(format!("Failed to prepare graph device for oracle: {e}"))
        })?;
        self.oracle = Some(oracle);
        Ok(self)
    }

    /// Builder method to attach a boxed graph device as the prerouter oracle.
    ///
    /// # Errors
    /// Returns `Error` if graph preparation fails.
    pub fn with_graph_device_boxed(self, device: Box<dyn GraphDevice>) -> Result<Self> {
        let dev = Arc::<dyn GraphDevice>::from(device);
        self.with_graph_device(dev.as_ref())
    }

    /// Builder method to attach a prepared graph directly as the prerouter oracle.
    #[must_use]
    pub fn with_prepared_graph(
        mut self,
        graph: Arc<dyn PreparedGraph>,
        tier: Option<OracleTier>,
    ) -> Self {
        let oracle = PrerouterOracle::with_prepared_graph(graph, tier);
        self.oracle = Some(oracle);
        self
    }

    /// Builder method to construct and attach an oracle for the given tier.
    ///
    /// # Errors
    /// Returns `Error` if oracle construction fails.
    pub fn with_oracle_tier(
        mut self,
        tier: OracleTier,
        weights: Option<Arc<flm_ops::graph::PrerouterWeights>>,
    ) -> Result<Self> {
        let ctx = Some(Arc::clone(&self.model.context));
        let mut oracle = if let Some(explicit_weights) = weights {
            PrerouterOracle::from_tier(tier, ctx, Some(explicit_weights)).map_err(|e| {
                flm_common::Error::Compute(format!(
                    "Failed to create oracle for tier {tier:?}: {e}"
                ))
            })?
        } else {
            let mut layer_weights = Vec::new();
            for (owner_idx, layer) in self.model.layers.iter().enumerate() {
                if let Some(head) = layer.prerouter.as_ref() {
                    let consumer_layer = owner_idx.saturating_add(1);
                    let head_weights = Arc::new(flm_ops::graph::PrerouterWeights {
                        feat_dim: head.feat_dim,
                        hidden_dim: head.hidden_dim,
                        num_experts: head.num_experts,
                        w_init: head.linear_init.weight.clone(),
                        w_fc1: head.fc1.weight.clone(),
                        w_fc2: head.fc2.weight.clone(),
                    });
                    layer_weights.push((consumer_layer, head_weights));
                }
            }
            if layer_weights.is_empty() {
                return Err(flm_common::Error::MissingPrerouterWeights(
                    "model has no prerouter weights".into(),
                ));
            }
            let built =
                PrerouterOracle::from_tier_with_layer_weights(tier, ctx.as_ref(), layer_weights)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!(
                            "Failed to create per-layer oracle for tier {tier:?}: {e}"
                        ))
                    })?;
            let is_gpu_backend = !self.force_cpu
                && backend_kind_of(self.model.context.as_ref()) != DeviceBackendKind::Cpu;
            if is_gpu_backend {
                built.as_default_fallback()
            } else {
                built
            }
        };
        oracle.set_routing_config(PrerouterRoutingConfig::from_config(&self.model.config));
        self.oracle = Some(oracle);
        Ok(self)
    }

    /// Return the prerouter oracle configured for this engine, if active.
    #[must_use]
    pub const fn oracle(&self) -> Option<&PrerouterOracle> {
        self.oracle.as_ref()
    }
    /// Return a mutable reference to the prerouter oracle, if active.
    #[must_use]
    pub const fn oracle_mut(&mut self) -> Option<&mut PrerouterOracle> {
        self.oracle.as_mut()
    }
    /// Set or replace the prerouter oracle.
    pub fn set_oracle(&mut self, oracle: Option<PrerouterOracle>) {
        self.oracle = oracle;
    }
    /// Disable both host and on-device prerouter head evaluation and boundary lookahead (`--no-prerouter`, `L188.B`).
    pub fn disable_prerouter(&mut self) {
        self.oracle = None;
        self.stream_options.prefetch_depth = 0;
    }
    /// Builder method to force CPU reference decode.
    #[must_use]
    pub const fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }
    /// Builder method to configure the prefill chunk size.
    #[must_use]
    pub const fn with_prefill_chunk_size(mut self, prefill_chunk_size: PrefillChunkSize) -> Self {
        self.prefill_chunk_size = prefill_chunk_size;
        self
    }
    /// Create an [`AdaptivePrefillChunkController`] bounded by this engine's memory budget (`L153.H.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the engine memory budget chunk bound is invalid.
    pub fn adaptive_prefill_chunk_controller(&self) -> Result<AdaptivePrefillChunkController> {
        let cfg = AdaptiveChunkConfig::from_memory_budget(
            &self.policy.memory_budget,
            prefill::DEFAULT_TARGET_CHUNK_LATENCY_MS,
        )?;
        AdaptivePrefillChunkController::new(cfg)
    }
    /// Return or lazily initialize the shared GPU kernels and device weights.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel compilation or weight upload fails.
    pub fn ensure_gpu_resources(
        &self,
    ) -> Result<(
        Arc<flm_ops::KernelRegistry>,
        Arc<flm_model::model::GraphWeights>,
    )> {
        let kernels = self.model.ensure_kernels()?;
        let residency = if self.slot_pool.is_some() {
            flm_model::model::graph_weights::ExpertResidency::Streaming
        } else {
            flm_model::model::graph_weights::ExpertResidency::Static
        };
        let weights = self.model.ensure_graph_weights_with_residency(residency)?;
        Ok((kernels, weights))
    }
    /// Preload model weights onto the GPU before the first inference request.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU upload fails.
    pub fn preload_gpu(&self) -> Result<()> {
        if !self.force_cpu {
            let (_kernels, weights) = self.ensure_gpu_resources()?;
            tracing::debug!("Preloaded GPU resources: {} layers", weights.layer_count());
        }
        Ok(())
    }
    /// Return whether all model experts are preloaded and resident in the slot pool.
    #[must_use]
    pub const fn is_fully_resident(&self) -> bool {
        self.is_fully_resident
    }

    /// Create an initialized session state bound to this engine's model, slot pool,
    /// residency manager, and shared GPU resources.
    ///
    /// # Errors
    /// Returns an error if GPU session resource allocation fails.
    pub fn create_session(&self) -> Result<SessionState> {
        let mut session = SessionState::for_model_with_policy(&self.model, &self.policy);
        session.configure_iswa_ring_layouts(&self.model, 0, false);
        session.assert_kv_budget_parity(&self.model, &self.policy);
        session.force_cpu = self.force_cpu;
        if let Some(cv) = self.control_vectors() {
            session.set_control_vectors(Some(cv));
        }
        session.is_fully_resident = self.is_fully_resident;
        session.shared_residency = self.shared_residency.as_ref().map(Arc::clone);
        session.io_pool = self.io_pool.as_ref().map(Arc::clone);
        if let Some(oracle) = &self.oracle {
            session.oracle = Some(oracle.clone());
        }
        if let Some(pool) = &self.slot_pool
            && !self
                .oracle
                .as_ref()
                .is_some_and(PrerouterOracle::is_fault_injected)
        {
            session.slot_pool = Some(Arc::clone(pool));
            let mut residency = self
                .current_residency()
                .unwrap_or_else(|| ResidencyManager::new(pool.num_slots()));
            let is_all_resident = self.is_fully_resident;
            let io_pool = if is_all_resident {
                None
            } else {
                session.io_pool.as_ref().map(Arc::clone)
            };
            if residency.loading_count() > 0 {
                residency.finish_or_cancel_loading_tickets(self.io_pool.as_deref());
            }
            let mut coordinator = PrefetchCoordinator::with_optional_io(
                residency,
                io_pool,
                Arc::clone(pool),
                &self.stream_options,
            );
            if self.model.config.num_experts_per_tok > 0
                && let Err(err) =
                    coordinator.set_routing_top_k(self.model.config.num_experts_per_tok)
            {
                tracing::warn!(
                    top_k = self.model.config.num_experts_per_tok,
                    error = %err,
                    "Failed setting coordinator routing_top_k"
                );
            }
            if self.oracle.is_none() && self.stream_options.prefetch_depth == 0 {
                coordinator.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
            } else {
                coordinator.set_prerouter_consumer_layers(
                    self.model
                        .layers
                        .iter()
                        .enumerate()
                        .filter_map(|(owner, l)| {
                            l.prerouter
                                .is_some()
                                .then_some(flm_common::LayerIdx::new(owner + 1))
                        }),
                );
            }
            if !is_all_resident && self.model.config.num_experts_per_tok > 0 {
                let hot_k = self.model.config.num_experts_per_tok.div_euclid(2).max(1);
                coordinator
                    .residency_mut()
                    .configure_hot_experts(flm_stream::HotExpertConfig::with_hot_per_layer(hot_k));
            }
            if let Some(ref shared) = self.shared_residency {
                coordinator.set_shared_residency(Arc::clone(shared), session.session_pin_id);
            }
            session.residency = Some(coordinator.residency().clone());
            if is_all_resident {
                coordinator.set_mode(StreamMode::Resident);
            } else if self.stream_options.mode != StreamMode::Verify {
                coordinator.set_mode(self.stream_options.mode);
            } else if self.model.has_prerouter() || self.oracle.is_some() {
                coordinator.set_mode(StreamMode::Verify);
            }
            session.coordinator = Some(coordinator);
        }
        if !self.force_cpu && !self.model.context.is_lost() {
            session.ensure_gpu_state(&self.model)?;
        }
        Ok(session)
    }

    /// Return the cumulative number of Trap T1 clip guard clamp/NaN triggers recorded by the model (`L83.G.2`).
    #[must_use]
    pub fn clip_guard_fire_count(&self) -> usize {
        self.model.clip_guard_fire_count()
    }

    /// Return the active [`StreamedPrefillMode`] configured for this engine (`L192.C`).
    #[must_use]
    pub fn streamed_prefill_mode(&self) -> StreamedPrefillMode {
        prefill::ondemand::lookup_engine_streamed_prefill_mode(
            &self.model,
            self.slot_pool.as_ref(),
            self.stream_options.prefill_whole_layer,
        )
    }

    /// Configure the engine's [`StreamedPrefillMode`] for multi-token streamed-MoE prefill (`L192.C`).
    pub fn set_streamed_prefill_mode(&mut self, mode: StreamedPrefillMode) {
        self.stream_options.prefill_whole_layer = mode != StreamedPrefillMode::OnDemand;
        prefill::ondemand::register_engine_streamed_prefill_mode(
            &self.model,
            self.slot_pool.as_ref(),
            mode,
        );
    }

    /// Builder setting this engine's [`StreamedPrefillMode`] (`L192.C`).
    #[must_use]
    pub fn with_streamed_prefill_mode(mut self, mode: StreamedPrefillMode) -> Self {
        self.set_streamed_prefill_mode(mode);
        self
    }

    /// Builder toggling on-demand streamed-MoE prefill (`true` -> [`StreamedPrefillMode::OnDemand`],
    /// `false` -> [`StreamedPrefillMode::Auto`]; `L188.F`, `L192.C`).
    #[must_use]
    pub fn with_prefill_ondemand(self, ondemand: bool) -> Self {
        self.with_streamed_prefill_mode(StreamedPrefillMode::from_ondemand_flag(ondemand))
    }

    /// Reset `state` and restore any displaced [`SlotPool`] slots to `residency_template` (`L192.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if rewriting displaced template slots or syncing the
    /// device residency LUT fails.
    pub fn reset_session_and_residency_to_template(
        &self,
        state: &mut SessionState,
    ) -> Result<usize> {
        let mut restored_slots = 0_usize;
        if let Some(coord) = state.coordinator.as_mut() {
            coord.settle_in_flight_tickets();
        }
        state.reset();
        if let Some(ref gpu) = state.gpu_state {
            state.model_state.sync_to_device()?;
            gpu.reset_for_session_reuse()?;
        }
        if let (Some(pool), Some(template)) =
            (self.slot_pool.as_ref(), self.residency_template.as_ref())
        {
            let mut fresh = template.clone();
            fresh.reset_metrics();
            fresh.clear_pins();
            if !self.is_fully_resident
                && let Some(current) = state
                    .coordinator
                    .as_ref()
                    .map(PrefetchCoordinator::residency)
                    .or(state.residency.as_ref())
            {
                restored_slots = prefill::ondemand::restore_displaced_template_slots(
                    &self.model,
                    pool.as_ref(),
                    self.io_pool.as_deref(),
                    &fresh,
                    current,
                )?;
            }
            if let Some(coord) = state.coordinator.as_mut() {
                coord.residency_mut().clone_from(&fresh);
                coord.residency_mut().reset_metrics();
            }
            state.residency = Some(fresh.clone());
            if let Some(ref shared) = self.shared_residency {
                let mut guard = shared
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                fresh.advance_sync_generation_past(guard.sync_generation());
                guard.clone_from(&fresh);
            }
            let mut live_guard = self
                .live_residency
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *live_guard = Some(fresh.clone());
            drop(live_guard);
            if let Some(ref gpu) = state.gpu_state {
                gpu.sync_residency_lut(fresh.device_lut())?;
            }
        }
        Ok(restored_slots)
    }

    /// Prefill a multimodal or text prompt plan into the given session state (`docs/design/multimodal_tokenizer.md` §2, Track L68.B.1).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if plan validation or forward evaluation fails.
    pub fn prefill_plan(
        &self,
        plan: &flm_tokenizer::plan::PromptPlan,
        state: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _mode_guard =
            prefill::ondemand::ScopedStreamedPrefillMode::enter(self.streamed_prefill_mode());
        let res = prefill_plan(
            &self.model,
            plan,
            state,
            chunk_size.or(Some(self.prefill_chunk_size)),
            out_logits,
        );
        self.update_live_residency(state);
        res
    }

    /// Prefill prompt tokens into the given session state.
    ///
    /// Wraps [`Engine::prefill_plan`] using a text-only [`flm_tokenizer::plan::PromptPlan::from_tokens`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if prefill fails.
    pub fn prefill(
        &self,
        tokens: &[u32],
        state: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let plan = flm_tokenizer::plan::PromptPlan::from_tokens(tokens.to_vec());
        self.prefill_plan(&plan, state, chunk_size, out_logits)
    }

    /// Create a streaming token generator initialized with a prompt plan (`docs/design/multimodal_tokenizer.md` §2).
    ///
    /// # Errors
    /// Returns `Error` if tokenizer initialization or prefill fails.
    pub fn generator_with_plan(
        &self,
        plan: &flm_tokenizer::plan::PromptPlan,
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
    ) -> Result<TokenGenerator<'_>> {
        let config = cfg_override.unwrap_or(&self.default_gen_config);
        let max_gen = max_tokens.or(config.max_new_tokens).unwrap_or(128);

        tracing::debug!(
            force_cpu = self.force_cpu,
            "Creating session state for token generator"
        );
        let mut session = self.create_session()?;
        let mut logits = vec![0.0f32; self.model.config.vocab_size];
        let options =
            SamplingOptions::from_generation_config(config, seed, greedy).with_resolved_seed();
        let first_step_options = options.for_step(true, self.first_token_greedy());
        let steady_options = options.for_step(false, self.first_token_greedy());
        session.set_sampling_options(first_step_options);
        session.set_cpu_logits_required(true);

        tracing::debug!(prompt_len = plan.len(), "Running prefill with prompt plan");
        let t_prefill = flm_common::Clock::now();
        self.prefill_plan(
            plan,
            &mut session,
            Some(self.prefill_chunk_size),
            &mut logits,
        )?;
        session.set_cpu_logits_required(sampling::InlineSamplingPlan::requires_host_logits(
            &steady_options,
        ));
        tracing::debug!(elapsed = ?t_prefill.elapsed(), "Prefill completed successfully");

        Ok(TokenGenerator {
            engine: self,
            session,
            logits,
            remaining_tokens: max_gen,
            options,
            eos_id: self.eos_token_id()?,
            is_first: true,
            finished: false,
            schema_constraint: None,
            logits_processor: None,
        })
    }

    /// Create a streaming token generator initialized with a prompt.
    ///
    /// # Errors
    /// Returns an error if session creation, prefill, or EOS token resolution fails.
    pub fn generator(
        &self,
        prompt_tokens: &[u32],
        cfg_override: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
    ) -> Result<TokenGenerator<'_>> {
        let plan = flm_tokenizer::plan::PromptPlan::from_tokens(prompt_tokens.to_vec());
        self.generator_with_plan(&plan, cfg_override, max_tokens, seed, greedy)
    }

    /// End-of-sequence token id declared by the loaded tokenizer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the tokenizer declares no EOS token: generation
    /// could never stop on its own, so requests are refused instead of guessing an id.
    pub fn eos_token_id(&self) -> Result<u32> {
        self.tokenizer.eos_token_id().ok_or_else(|| {
            flm_common::Error::Config(
                "Tokenizer declares no EOS token (eos_token_id); cannot bound generation"
                    .to_owned(),
            )
        })
    }

    /// Whether the loaded architecture forces a greedy first generated token (Trap T2,
    /// [`flm_common::ArchQuirks::first_token_greedy`]).
    #[must_use]
    pub fn first_token_greedy(&self) -> bool {
        self.model.spec().quirks.first_token_greedy
    }
}

mod engine_generate;
mod engine_init;
