//! Prefill phase processing prompt tokens and multimodal prompt plans.

pub mod adaptive_chunk;
pub(crate) mod batched_gemm;
pub mod budget_prefill;
/// Zero-copy chunk planner and borrowed slice views (`L152.D.3`).
pub mod chunk_planner;
/// Host-side GEMM-batched chunked prefill driver and parity tests.
pub mod chunked;
/// Layer-looped multi-token GPU prefill executor (`L83.A.1`).
pub mod counters;
pub mod gpu_batched;
pub(crate) mod gpu_batched_gemma4;
pub(crate) mod gpu_batched_gqa;
pub(crate) mod gpu_batched_kda;
pub(crate) mod gpu_batched_mla;
pub(crate) mod gpu_batched_mlp;
mod gpu_batched_tail;
pub(crate) mod guards;
pub mod multimodal;
/// Adaptive streamed-MoE prefill crossover, whole-layer CSR staging, and boundary-only lookahead (`L192.C`).
pub mod ondemand;

use std::num::NonZeroUsize;

pub use adaptive_chunk::*;
pub use batched_gemm::{batched_kquant_gemms_total, reset_batched_kquant_gemms_total};
pub use budget_prefill::*;
pub use chunk_planner::{PrefillChunkPlanner, TensorView, TokenSlice};
pub use chunked::{
    ActivePrefillCancelGuard, ChunkedPrefill, CsrExpertBuckets, MAX_CANCELLATION_CHUNK_TOKENS,
    PrefillCancelOutcome, PrefillRegime, SMALL_M_MAX_BATCH, release_session_slot_pins,
    release_transient_slot_pins,
};
pub use counters::{
    FLM_PREFILL_HOST_SYNCS_TOTAL, inc_prefill_host_syncs, prefill_host_syncs_total,
    reset_prefill_host_syncs_total,
};
use flm_model::model::Model;
pub use flm_stream::{StreamManager, SubmitKind};
pub use gpu_batched::{
    GpuPrefillScratch, PREFILL_SCRATCH_ROLE_COUNT, PrefillAttentionMode,
    get_prefill_attention_mode, prefill_attention_dispatch_groups_total,
    reset_prefill_attention_dispatch_groups_total, set_prefill_attention_mode,
};
pub use gpu_batched_gemma4::clear_gemma4_prefill_batch_pool;
pub use gpu_batched_gqa::{
    GQA_BATCH_TOKENS, batched_gqa_blocks_total, reset_batched_gqa_blocks_total,
};
pub use gpu_batched_kda::{
    KDA_BATCH_TOKENS, batched_kda_blocks_total, kda_batch_gpu_buf_calls_total,
    reset_batched_kda_blocks_total, reset_kda_batch_gpu_buf_calls_total,
};
pub use gpu_batched_mla::{
    MLA_BATCH_TOKENS, batched_dsa_sparse_waves_total, batched_mla_blocks_total,
    batched_mla_expanded_blocks_total, reset_batched_dsa_sparse_waves_total,
    reset_batched_mla_blocks_total, reset_batched_mla_expanded_blocks_total,
};
pub use gpu_batched_mlp::{
    DENSE_BATCH_TOKENS, batched_dense_blocks_total, batched_router_chunks_total,
    last_resolved_prefill_mlp_plan, moe_csr_blocks_total, prefill_mlp_dispatch_groups_total,
    reset_batched_dense_blocks_total, reset_batched_router_chunks_total,
    reset_moe_csr_blocks_total, reset_prefill_mlp_dispatch_groups_total, resolve_prefill_mlp_plan,
};
pub use multimodal::{
    MediaSegmentScatter, PromptPlanGatherScatter, assemble_prompt_plan_embeddings,
    assemble_prompt_plan_embeddings_gpu, collect_prompt_plan_gather_and_scatter,
    encode_media_slot_embeddings, encode_media_slot_gpu_tensor, gpu_multimodal_assemble_call_count,
    gpu_multimodal_llm_prefill_call_count, gpu_multimodal_prefill_call_count, prefill_plan,
    prefill_plan_with_gpu_media, prefill_plan_with_gpu_media_mrope, prefill_plan_with_media,
    reset_gpu_multimodal_prefill_call_count,
};
pub use ondemand::{
    FULL_RESIDENCY_RATIO, ONDEMAND_QMV_DISPATCH_WEIGHT, STREAMED_PREFILL_MODE_AUTO,
    STREAMED_PREFILL_MODE_ONDEMAND, STREAMED_PREFILL_MODE_WHOLE_LAYER, StreamedPrefillMode,
    WHOLE_LAYER_CACHE_THRASH_WEIGHT, WHOLE_LAYER_CSR_OVERHEAD_FRACTION,
    compute_session_resident_ratio, expected_active_experts, is_prefill_prerouter_enabled,
    reset_streamed_prefill_counters, resolve_session_streamed_prefill_mode,
    should_use_ondemand_streamed_prefill, streamed_prefill_expert_uploads_total,
    streamed_prefill_ondemand_layers_total, streamed_prefill_whole_layer_layers_total,
};

use crate::state::SessionState;

/// Strongly-typed prefill chunk size parameter (Golden Rule 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkSize(NonZeroUsize);

impl PrefillChunkSize {
    /// Default prefill chunk size from policy (`MemoryBudget.prefill_chunk` / `2048` tokens) (`L80.D.10`).
    pub const DEFAULT: Self =
        Self(NonZeroUsize::MIN.saturating_add(flm_common::MemoryBudget::DEFAULT_PREFILL_CHUNK - 1));

    /// Create a [`PrefillChunkSize`] from a [`flm_common::MemoryBudget`] (`L80.D.10`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `budget.prefill_chunk == 0`.
    pub fn from_budget(budget: &flm_common::MemoryBudget) -> flm_common::Result<Self> {
        Self::new(budget.prefill_chunk)
    }

    /// Create a new chunk size, returning an error if `size == 0`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `size == 0`.
    pub fn new(size: usize) -> flm_common::Result<Self> {
        NonZeroUsize::new(size).map(Self).ok_or_else(|| {
            flm_common::Error::Config("Prefill chunk size must be non-zero".to_owned())
        })
    }

    /// Return the inner `usize` chunk size.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

impl Default for PrefillChunkSize {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<usize> for PrefillChunkSize {
    type Error = flm_common::Error;

    fn try_from(size: usize) -> flm_common::Result<Self> {
        Self::new(size)
    }
}

/// Grammar constraint specification for asynchronous pre-prefill vocabulary bitmask compilation (`L106.E.2`).
#[derive(Debug, Clone)]
pub enum GrammarConstraintSpec {
    /// JSON Schema string (`{"type": "object", ...}`).
    JsonSchema(String),
    /// Pre-parsed [`crate::CompiledSchema`].
    Compiled(crate::CompiledSchema),
    /// Generic JSON object grammar (`{...}`).
    JsonObject,
    /// GBNF grammar specification string (`L143.C.1`).
    Gbnf(String),
}

/// Monotonic phase timestamps recorded during [`crate::Engine::prepare_and_prefill`] (`L106.E.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrepareAndPrefillTimings {
    /// Monotonic timestamp when background grammar bitmask compilation started.
    pub t_grammar_compile_start: flm_common::Instant,
    /// Monotonic timestamp when BPE prompt tokenization started.
    pub t_tokenize_start: flm_common::Instant,
    /// Monotonic timestamp when GPU/CPU prompt prefill started.
    pub t_prefill_start: flm_common::Instant,
    /// Monotonic timestamp when prompt prefill completed.
    pub t_prefill_end: flm_common::Instant,
    /// Monotonic timestamp when background grammar compilation resolved after prefill.
    pub t_grammar_resolved: flm_common::Instant,
}

/// Output of [`crate::Engine::prepare_and_prefill`] (`L106.E.2`).
#[derive(Debug)]
pub struct PrepareAndPrefillResult {
    /// Encoded prompt token IDs.
    pub tokens: Vec<u32>,
    /// Compiled [`crate::SchemaConstraint`] awaited after prefill prior to decode step `0`.
    pub grammar_constraint: Option<crate::SchemaConstraint>,
    /// Monotonic phase timestamps proving `t_grammar_compile_start < t_tokenize_start < t_prefill_start`.
    pub timings: PrepareAndPrefillTimings,
}

fn advance_monotonic_past(anchor: flm_common::Instant) -> flm_common::Instant {
    loop {
        let now = flm_common::Clock::now();
        if now > anchor {
            return now;
        }
        std::hint::spin_loop();
    }
}

impl crate::Engine {
    /// Spawn JSON Schema / GBNF vocabulary bitmask compilation on a background task **before**
    /// BPE tokenization, media decoding, and GPU prefill, awaiting the compiled [`crate::SchemaConstraint`]
    /// handle only after `prefill` completes prior to decode step `0` (`L106.E.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if grammar compilation, tokenization, or prompt prefill fails.
    pub fn prepare_and_prefill(
        &self,
        prompt: &str,
        grammar_spec: Option<GrammarConstraintSpec>,
        state: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
    ) -> flm_common::Result<PrepareAndPrefillResult> {
        let tokenizer_for_bg = std::sync::Arc::clone(&self.tokenizer);
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel::<flm_common::Instant>(1);

        let bg_handle = std::thread::spawn(
            move || -> flm_common::Result<Option<crate::SchemaConstraint>> {
                let t_start = flm_common::Clock::now();
                if let Err(err) = started_tx.send(t_start) {
                    tracing::debug!(error = %err, "prepare_and_prefill start timestamp receiver dropped");
                }
                let Some(spec) = grammar_spec else {
                    return Ok(None);
                };
                let constraint = match spec {
                    GrammarConstraintSpec::JsonSchema(ref s) => {
                        crate::SchemaConstraint::from_str(s, tokenizer_for_bg.as_ref())?
                    }
                    GrammarConstraintSpec::Compiled(schema) => {
                        crate::SchemaConstraint::new(schema, tokenizer_for_bg.as_ref())
                    }
                    GrammarConstraintSpec::JsonObject => {
                        crate::SchemaConstraint::json_object(tokenizer_for_bg.as_ref())
                    }
                    GrammarConstraintSpec::Gbnf(ref s) => {
                        crate::SchemaConstraint::from_gbnf_str(s, tokenizer_for_bg.as_ref())?
                    }
                };
                let mask = constraint.current_mask();
                std::hint::black_box(&mask);
                Ok(Some(constraint))
            },
        );

        let t_grammar_compile_start = match started_rx.recv() {
            Ok(ts) => ts,
            Err(err) => {
                tracing::warn!(error = %err, "background grammar task start signal failed; using current clock");
                flm_common::Clock::now()
            }
        };

        let t_tokenize_start = advance_monotonic_past(t_grammar_compile_start);
        let tokens = self.tokenizer.encode(prompt, true)?;
        let plan = flm_tokenizer::plan::PromptPlan::from_tokens(tokens.clone());

        let t_prefill_start = advance_monotonic_past(t_tokenize_start);
        self.prefill_plan(
            &plan,
            state,
            chunk_size.or(Some(self.prefill_chunk_size)),
            out_logits,
        )?;
        let t_prefill_end = advance_monotonic_past(t_prefill_start);

        let grammar_constraint = match bg_handle.join() {
            Ok(res) => res?,
            Err(panic_payload) => {
                tracing::error!(?panic_payload, "Prefill worker thread panicked");
                return Err(flm_common::Error::Compute(
                    "Background grammar bitmask compilation thread panicked".to_owned(),
                ));
            }
        };
        let t_grammar_resolved = flm_common::Clock::now().max(t_prefill_end);

        Ok(PrepareAndPrefillResult {
            tokens,
            grammar_constraint,
            timings: PrepareAndPrefillTimings {
                t_grammar_compile_start,
                t_tokenize_start,
                t_prefill_start,
                t_prefill_end,
                t_grammar_resolved,
            },
        })
    }
}

pub(crate) fn derive_effective_prefill_chunk_size(
    model: &Model,
    chunk_size: Option<PrefillChunkSize>,
) -> PrefillChunkSize {
    chunk_size.unwrap_or_else(|| {
        let cwd = std::env::current_dir().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "current_dir failed in prefill; using '.'");
            std::path::PathBuf::from(".")
        });
        let mem_cfg = crate::stream_init::load_memory_config_from_dir(cwd.as_path());
        let pressure = flm_common::sys_mem::detect_memory_pressure();
        match crate::stream_init::derive_policy_for_model(model, pressure, &mem_cfg) {
            Ok(p) => match PrefillChunkSize::from_budget(&p.memory_budget) {
                Ok(cs) => cs,
                Err(e) => {
                    tracing::debug!(error = %e, "PrefillChunkSize::from_budget failed; using default");
                    PrefillChunkSize::DEFAULT
                }
            },
            Err(e) => {
                tracing::debug!(error = %e, "derive_policy_for_model failed; using default");
                PrefillChunkSize::DEFAULT
            }
        }
    })
}

/// Process an intermediate sub-chunk of prompt tokens during chunked/sliced prefill.
///
/// # Errors
/// Returns [`flm_common::Error`] if model forward evaluation encounters an error.
pub fn prefill_intermediate_chunk(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
) -> flm_common::Result<()> {
    state.last_sampled_token = None;
    if tokens.is_empty() {
        return Ok(());
    }

    if model.context.is_lost() {
        return Err(flm_common::Error::DeviceLost(
            "Vulkan compute device is lost".to_owned(),
        ));
    }

    let effective_chunk_size = derive_effective_prefill_chunk_size(model, chunk_size);

    state.token_history.reserve(tokens.len());

    let is_gpu_device = !state.force_cpu && !guards::is_cpu_device(model);
    if is_gpu_device {
        let max_pos = model.config.max_position_embeddings;
        let required_seq_len = state.step.saturating_add(tokens.len());
        if max_pos > 0 && required_seq_len > max_pos {
            return Err(flm_common::Error::InvalidShape(format!(
                "GPU prefill token sequence length ({required_seq_len}) exceeds max_position_embeddings ({max_pos})"
            )));
        }
        let gpu_hidden = state.ensure_gpu_capacity(model, tokens.len())?.h_buf.len();
        tracing::trace!(gpu_hidden, "ensured GPU capacity for intermediate prefill");
        ChunkedPrefill::new(effective_chunk_size)
            .run_gpu_batched_intermediate(model, tokens, state)?;
        state.device_state_dirty = crate::state::DeviceSyncState::Dirty;
        return Ok(());
    }

    if state.gpu_state.is_some()
        && state.step > 0
        && state.device_state_dirty == crate::state::DeviceSyncState::Dirty
    {
        inc_prefill_host_syncs();
        state.model_state.sync_from_device(state.step)?;
        state.device_state_dirty = crate::state::DeviceSyncState::Clean;
    }

    ChunkedPrefill::new(effective_chunk_size).run_intermediate(model, tokens, state)?;
    if state.model_state.has_nan_after_step(tokens.len()) {
        state.handle_nan_poisoning();
        return Err(flm_common::Error::NanPoisoning(
            "NaN detected in model state during intermediate prefill chunk".to_owned(),
        ));
    }
    if state.gpu_state.is_some() {
        let max_context = model.config.max_position_embeddings.max(1);
        state.model_state.ensure_device_capacity(
            model.context.as_ref(),
            state.step.max(1).min(max_context),
            state.step,
            max_context,
        )?;
        state.model_state.sync_to_device()?;
        state.device_state_dirty = crate::state::DeviceSyncState::Clean;
    }
    Ok(())
}

/// Process prompt tokens in chunks and update session state.
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error.
pub fn prefill(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    prefill_tokens_internal(model, tokens, state, chunk_size, out_logits)
}

/// Process prompt tokens in chunks under an explicit [`StreamedPrefillMode`] (`L192.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error.
pub fn prefill_with_streamed_mode(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    mode: StreamedPrefillMode,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let _mode_guard = ondemand::ScopedStreamedPrefillMode::enter(mode);
    prefill_tokens_internal(model, tokens, state, chunk_size, out_logits)
}

pub(crate) fn prefill_tokens_internal(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_logits.as_ptr() as usize);
    state.last_sampled_token = None;
    if tokens.is_empty() {
        return Ok(());
    }

    if model.context.is_lost() {
        return Err(flm_common::Error::DeviceLost(
            "Vulkan compute device is lost".to_owned(),
        ));
    }

    if out_logits.len() != model.config.vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "Output logits buffer length ({}) does not match model vocab size ({})",
            out_logits.len(),
            model.config.vocab_size
        )));
    }

    crate::decode::shift_context_at_position_limit(
        model,
        state,
        crate::decode::ContextShiftTrigger::Prefill,
        tokens.len(),
    )?;

    let effective_chunk_size = derive_effective_prefill_chunk_size(model, chunk_size);

    state.token_history.reserve(tokens.len());
    let prev_cpu_logits_required = state.is_cpu_logits_required();
    state.set_cpu_logits_required(true);

    let is_gpu_device = !state.force_cpu && !guards::is_cpu_device(model);
    guards::ensure_within_max_positions(model, state.step, tokens.len())?;
    if is_gpu_device {
        let gpu_hidden = state.ensure_gpu_capacity(model, tokens.len())?.h_buf.len();
        tracing::trace!(gpu_hidden, "ensured GPU capacity for batched prefill");
        ChunkedPrefill::new(effective_chunk_size)
            .run_gpu_batched(model, tokens, state, out_logits)?;
        state.set_cpu_logits_required(prev_cpu_logits_required);
        state.device_state_dirty = crate::state::DeviceSyncState::Dirty;
        if !state.is_resident_mode_fully_resident()
            && is_prefill_prerouter_enabled(state)
            && !state.is_prerouter_staged()
            && model.has_prerouter()
        {
            if let Some(ref gpu) = state.gpu_state {
                state
                    .model_state
                    .last_hidden
                    .resize(model.config.hidden_size, 0.0);
                if let Err(err) = gpu.h_buf.read_into(&mut state.model_state.last_hidden) {
                    tracing::warn!(
                        error = %err,
                        "Failed to read back final prefill hidden state for prerouter staging"
                    );
                }
            }
            state.stage_prerouter(model);
            let prefetched = state.trigger_prerouter_prefetch_all_with_model(model)?;
            tracing::trace!(prefetched, "triggered GPU prefill prerouter prefetch");
        }
        let prerouter_required = model.has_prerouter()
            && state.is_streaming_active()
            && is_prefill_prerouter_enabled(state)
            && !state
                .oracle
                .as_ref()
                .is_some_and(crate::oracle::PrerouterOracle::is_fault_injected);
        if prerouter_required && !state.is_prerouter_staged() {
            return Err(flm_common::Error::InvalidShape(
                "Prerouter predictions were not staged after final prefill token".to_owned(),
            ));
        }
        return Ok(());
    }

    if state.gpu_state.is_some() && state.step > 0 {
        inc_prefill_host_syncs();
        state.model_state.sync_from_device(state.step)?;
    }

    let run_res = ChunkedPrefill::new(effective_chunk_size).run(model, tokens, state, out_logits);
    state.set_cpu_logits_required(prev_cpu_logits_required);
    run_res?;

    if (!out_logits.is_empty()
        && out_logits
            .iter()
            .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY))
        || state.model_state.has_nan_after_step(tokens.len())
    {
        state.handle_nan_poisoning();
        return Err(flm_common::Error::NanPoisoning(
            "NaN detected in logits or model state during prefill".to_owned(),
        ));
    }

    if state.gpu_state.is_some() {
        let max_context = model.config.max_position_embeddings.max(1);
        state.model_state.ensure_device_capacity(
            model.context.as_ref(),
            state.step.max(1).min(max_context),
            state.step,
            max_context,
        )?;
        state.model_state.sync_to_device()?;
        if let Some(ref gpu) = state.gpu_state
            && let Some(hidden) = state
                .model_state
                .current_hidden_slice(model.config.hidden_size)
            && !hidden.is_empty()
            && let Err(err) = gpu.h_buf.write(hidden)
        {
            tracing::error!("Failed to sync GPU h_buf from host hidden state: {err}");
        }
    } else if !state.force_cpu {
        guards::ensure_gpu_state_after_host_prefill(model, state)?;
        state.model_state.release_shared_kv_follower_buffers(model);
    }

    if is_prefill_prerouter_enabled(state) {
        state.stage_prerouter(model);
        state.prefetch_from_prefill(model)?;
        let prefetched = state.trigger_prerouter_prefetch_all_with_model(model)?;
        tracing::trace!(prefetched, "triggered host prefill prerouter prefetch");
    }
    let prerouter_required = model.has_prerouter()
        && state.is_streaming_active()
        && is_prefill_prerouter_enabled(state)
        && !state
            .oracle
            .as_ref()
            .is_some_and(crate::oracle::PrerouterOracle::is_fault_injected);
    if prerouter_required && !state.is_prerouter_staged() {
        return Err(flm_common::Error::InvalidShape(
            "Prerouter predictions were not staged after final prefill token".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_model::{ModelConfig, model::Model};
    use flm_testkit::TinyModelSpec;
    use gpu_compute::{
        ReadbackTicket,
        buffer::{BufferDesc, DeviceBuffer},
        caps::{DeviceCaps, MemoryUsage},
        device::ComputeDevice,
        error::DeviceError,
        kernel::{ComputeKernel, KernelSpec},
        recorder::CommandRecorder,
    };

    #[derive(Debug)]
    struct TestGpuDevice(flm_ops::CpuDevice);

    impl ComputeDevice for TestGpuDevice {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn name(&self) -> &'static str {
            "test-gpu"
        }
        fn caps(&self) -> &DeviceCaps {
            self.0.caps()
        }
        fn memory_usage(&self) -> Option<MemoryUsage> {
            self.0.memory_usage()
        }
        fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
            self.0.alloc(desc)
        }
        fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
            self.0.compile(spec)
        }
        fn compile_count(&self) -> usize {
            self.0.compile_count()
        }
        fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
            self.0.recorder()
        }
        fn enqueue_read(
            &self,
            buf: &dyn DeviceBuffer,
            off: usize,
            len: usize,
        ) -> Result<ReadbackTicket, DeviceError> {
            self.0.enqueue_read(buf, off, len)
        }
        fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
            self.0.poll_read(ticket)
        }
    }

    #[test]
    fn test_gpu_prefill_exceeding_max_position_embeddings_fails_loudly() -> flm_common::Result<()> {
        let mut config =
            ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        config.max_position_embeddings = 8;
        let device: Arc<dyn ComputeDevice> = Arc::new(TestGpuDevice(flm_ops::CpuDevice::new()));
        let model = Model::zeros(device, &config);
        let mut state = crate::state::SessionState::from_config(&config);
        state.force_cpu = false;
        let mut logits = vec![0.0_f32; config.vocab_size];
        let res = super::prefill(&model, &[1_u32; 9], &mut state, None, &mut logits);
        assert!(matches!(res, Err(flm_common::Error::InvalidShape(_))));
        assert_eq!(state.step, 0);
        Ok(())
    }
}
