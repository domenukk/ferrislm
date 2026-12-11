//! Multi-session decode batching, parallel slot scheduling, and batch size telemetry (`L140.B.2`).

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::{
    error::RuntimeError,
    types::{FinishReason, ResidencySignature, TokenEvent},
    worker::{
        decode,
        types::{ActiveSliceTask, WorkerState},
    },
};

/// Telemetry snapshot of observed multi-session decode batch sizes (`L140.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeBatchSizeSnapshot {
    /// Number of decode batches of size <= 1.
    pub bucket_1: u64,
    /// Number of decode batches of size <= 2.
    pub bucket_2: u64,
    /// Number of decode batches of size <= 4.
    pub bucket_4: u64,
    /// Number of decode batches of size <= 8.
    pub bucket_8: u64,
    /// Total number of decode batches stepped.
    pub count: u64,
    /// Sum of all decode batch sizes stepped.
    pub sum: u64,
}

impl DecodeBatchSizeSnapshot {
    /// Return the number of batches with batch size strictly greater than one (`batch_size > 1`).
    #[must_use]
    pub const fn batches_greater_than_one(&self) -> u64 {
        self.count.saturating_sub(self.bucket_1)
    }

    /// Return the total number of batches recorded.
    #[must_use]
    pub const fn batches_total(&self) -> u64 {
        self.count
    }
}

static HISTOGRAM_BUCKET_1: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM_BUCKET_2: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM_BUCKET_4: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM_BUCKET_8: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM_COUNT: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM_SUM: AtomicU64 = AtomicU64::new(0);
static COALESCED_SUBAGENT_WAVE_REPORTS_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_COALESCED_WAVE_KERNEL_TAG: AtomicUsize = AtomicUsize::new(0);

const WAVE_KERNEL_TAG_NONE: usize = 0;
const WAVE_KERNEL_TAG_GPU_GATHER_QMM: usize = 1;
const WAVE_KERNEL_TAG_CPU_MOE_REFERENCE: usize = 2;
const WAVE_KERNEL_TAG_UNBOUND_SYNTHETIC: usize = 3;

fn record_coalesced_wave_kernel_tag(shader_kernel: &'static str) {
    let tag = if shader_kernel == super::coalesced_batch::GATHER_QMM_SMALL_M_SHADER_NAME {
        WAVE_KERNEL_TAG_GPU_GATHER_QMM
    } else if shader_kernel == super::coalesced_batch::KERNEL_CPU_MOE_REFERENCE {
        WAVE_KERNEL_TAG_CPU_MOE_REFERENCE
    } else {
        WAVE_KERNEL_TAG_UNBOUND_SYNTHETIC
    };
    LAST_COALESCED_WAVE_KERNEL_TAG.store(tag, Ordering::Release);
    COALESCED_SUBAGENT_WAVE_REPORTS_COUNT.fetch_add(1, Ordering::Release);
}

/// Return the cumulative count of coalesced subagent waves (`L173.D.2`).
///
/// Counts waves evaluated via [`super::BatchCoalescingWindow::execute_coalesced_subagent_wave`].
#[must_use]
pub fn coalesced_subagent_wave_reports_count() -> u64 {
    COALESCED_SUBAGENT_WAVE_REPORTS_COUNT.load(Ordering::Acquire)
}

/// Return the canonical `shader_kernel` identifier reported by the most recent coalesced subagent wave, if any (`L173.D.2`).
#[must_use]
pub fn last_coalesced_wave_shader_kernel() -> Option<&'static str> {
    match LAST_COALESCED_WAVE_KERNEL_TAG.load(Ordering::Acquire) {
        WAVE_KERNEL_TAG_GPU_GATHER_QMM => {
            Some(super::coalesced_batch::GATHER_QMM_SMALL_M_SHADER_NAME)
        }
        WAVE_KERNEL_TAG_CPU_MOE_REFERENCE => Some(super::coalesced_batch::KERNEL_CPU_MOE_REFERENCE),
        WAVE_KERNEL_TAG_UNBOUND_SYNTHETIC => Some(super::coalesced_batch::KERNEL_UNBOUND_SYNTHETIC),
        WAVE_KERNEL_TAG_NONE => None,
        other => {
            tracing::warn!(tag = other, "Unexpected coalesced wave kernel tag");
            None
        }
    }
}

/// Record an observed multi-session decode batch size in the telemetry histogram (`L140.B.2`).
pub fn record_decode_batch_size(batch_size: usize) {
    let batch_u64 = match u64::try_from(batch_size) {
        Ok(v) => v,
        Err(err) => {
            tracing::error!(error = %err, batch_size, "batch_size overflowed u64");
            return;
        }
    };
    if batch_size <= 1 {
        HISTOGRAM_BUCKET_1.fetch_add(1, Ordering::Relaxed);
    }
    if batch_size <= 2 {
        HISTOGRAM_BUCKET_2.fetch_add(1, Ordering::Relaxed);
    }
    if batch_size <= 4 {
        HISTOGRAM_BUCKET_4.fetch_add(1, Ordering::Relaxed);
    }
    if batch_size <= 8 {
        HISTOGRAM_BUCKET_8.fetch_add(1, Ordering::Relaxed);
    }
    HISTOGRAM_COUNT.fetch_add(1, Ordering::Relaxed);
    HISTOGRAM_SUM.fetch_add(batch_u64, Ordering::Relaxed);
}

/// Return an atomic snapshot of the observed multi-session decode batch size histogram (`L140.B.2`).
#[must_use]
pub fn decode_batch_size_snapshot() -> DecodeBatchSizeSnapshot {
    DecodeBatchSizeSnapshot {
        bucket_1: HISTOGRAM_BUCKET_1.load(Ordering::Relaxed),
        bucket_2: HISTOGRAM_BUCKET_2.load(Ordering::Relaxed),
        bucket_4: HISTOGRAM_BUCKET_4.load(Ordering::Relaxed),
        bucket_8: HISTOGRAM_BUCKET_8.load(Ordering::Relaxed),
        count: HISTOGRAM_COUNT.load(Ordering::Relaxed),
        sum: HISTOGRAM_SUM.load(Ordering::Relaxed),
    }
}

/// Reset the multi-session decode batch size telemetry histogram.
pub fn reset_decode_batch_size_histogram() {
    HISTOGRAM_BUCKET_1.store(0, Ordering::Relaxed);
    HISTOGRAM_BUCKET_2.store(0, Ordering::Relaxed);
    HISTOGRAM_BUCKET_4.store(0, Ordering::Relaxed);
    HISTOGRAM_BUCKET_8.store(0, Ordering::Relaxed);
    HISTOGRAM_COUNT.store(0, Ordering::Relaxed);
    HISTOGRAM_SUM.store(0, Ordering::Relaxed);
}

static MAX_BATCH_SIZE_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Configure the maximum decode batch size override for multi-session coalescing (`Gate R`, `L140.B.2`).
pub fn set_max_batch_size(max_batch: usize) {
    MAX_BATCH_SIZE_OVERRIDE.store(max_batch, Ordering::Release);
}

/// Return the configured maximum decode batch size, defaulting to [`super::slice::MAX_DECODE_BATCH`].
#[must_use]
pub fn get_max_batch_size() -> usize {
    let val = MAX_BATCH_SIZE_OVERRIDE.load(Ordering::Acquire);
    if val > 0 {
        val
    } else {
        super::slice::MAX_DECODE_BATCH
    }
}

/// Reset any runtime maximum decode batch size override back to default.
pub fn reset_max_batch_size() {
    MAX_BATCH_SIZE_OVERRIDE.store(0, Ordering::Release);
}

const MAX_SLOT_ROPE_POS: usize = 0x7FFF_FFFF;
const SLOT_BASE_STRIDE_TOKENS: u32 = 4096;

/// Execute a single coalesced multi-session decode batch ($B \in [1, \text{MAX\_DECODE\_BATCH}]$) (`L137.C.2`, `L140.B.2`).
///
/// Records observed batch size into telemetry histogram `flm_decode_batch_size`.
///
/// # Errors
/// Returns [`RuntimeError`] if `slots` is empty, exceeds `MAX_DECODE_BATCH`, or decode fails.
pub fn step_multi_session_decode_batch(
    engine: &flm_engine::Engine,
    slots: &mut [super::slice::MultiSessionDecodeSlot<'_>],
) -> Result<super::slice::MultiSessionDecodeBatchReport, RuntimeError> {
    record_decode_batch_size(slots.len());
    super::slice::execute_multi_session_decode_batch(engine, slots)
}

/// Execute a single coalesced multi-session decode batch in-place without cloning `out_logits` (`L174.C.2`).
///
/// Records observed batch size into telemetry histogram `flm_decode_batch_size` and reuses `branch_scratch`.
///
/// # Errors
/// Returns [`RuntimeError`] if `slots` is empty, exceeds `MAX_DECODE_BATCH`, or decode fails.
pub fn step_multi_session_decode_batch_in_place<'b>(
    window: &super::slice::BatchCoalescingWindow,
    engine: &flm_engine::Engine,
    slots: &'b mut [super::slice::MultiSessionDecodeSlot<'_>],
    branch_scratch: &mut Vec<flm_engine::decode::HeterogeneousBranchSlot<'b>>,
) -> Result<super::coalesced_batch::MultiSessionDecodeInPlaceReport, RuntimeError> {
    record_decode_batch_size(slots.len());
    window.step_decode_batch_in_place(engine, slots, branch_scratch)
}

/// Evaluate an $M$-row coalesced subagent MoE wave (`M in 2..=8`) through the engine's bound
/// [`super::slice::BatchCoalescingWindow`] and record honest kernel telemetry (`L173.D.2`).
///
/// # Errors
/// Returns [`RuntimeError`] if `session_hidden_states.len()` is outside `2..=8`, `model_id` is empty,
/// or bound-model execution fails.
pub fn execute_coalesced_subagent_decode_wave(
    engine: &flm_engine::Engine,
    model_id: &str,
    session_hidden_states: &[Vec<f32>],
) -> Result<super::coalesced_batch::CoalescedWaveExecutionReport, RuntimeError> {
    let window = super::coalescing_window_for_engine(engine);
    execute_coalesced_subagent_decode_wave_with_window(&window, model_id, session_hidden_states)
}

const PREFILLED_WAVE_CMD_CHANNEL_CAP: usize = 16;
const PREFILLED_WAVE_EVENT_CHANNEL_CAP: usize = 64;
const MAX_PREFILLED_WAVE_EVENT_CHANNEL_CAP: usize = 131_072;
const ERR_PREFILLED_WAVE_EMPTY: &str = "prefilled coalesced wave requires at least one request";
const ERR_PREFILLED_WAVE_PROMPT_EMPTY: &str =
    "prefilled coalesced wave request must provide non-empty prompt_tokens";
const ERR_PREFILLED_WAVE_SESSION_ID_MISSING: &str =
    "prefilled coalesced wave request must specify a session_id";
const ERR_PREFILLED_WAVE_ENGINE_LOCK_POISONED: &str = "prefilled wave engine lock poisoned";

fn execute_coalesced_subagent_decode_wave_with_window(
    window: &super::slice::BatchCoalescingWindow,
    model_id: &str,
    session_hidden_states: &[Vec<f32>],
) -> Result<super::coalesced_batch::CoalescedWaveExecutionReport, RuntimeError> {
    record_decode_batch_size(session_hidden_states.len());
    let report = window.execute_coalesced_subagent_wave(model_id, session_hidden_states)?;
    record_coalesced_wave_kernel_tag(report.shader_kernel);
    Ok(report)
}

fn prefill_wave_requests_into_queue(
    engine: &flm_engine::Engine,
    lora_manager: &crate::lora::AdapterHotSwapManager,
    session_registry: &mut crate::session::SessionRegistry,
    requests: Vec<crate::types::GenerateRequest>,
    initial_credits: isize,
) -> Result<
    (
        std::collections::VecDeque<ActiveSliceTask>,
        Vec<tokio::sync::mpsc::Receiver<TokenEvent>>,
    ),
    RuntimeError,
> {
    let vocab_size = engine.model.config.vocab_size.max(1);
    let base_fp = crate::prefix_cache::ConfigFingerprint::from_config_with_adapter(
        &engine.model.config,
        crate::prefix_cache::AdapterIdentity::None,
        None,
        engine.model.config.max_position_embeddings,
    );
    let mut round_robin_queue = std::collections::VecDeque::with_capacity(requests.len());
    let mut event_receivers = Vec::with_capacity(requests.len());

    for req in requests {
        let sid = req.session_id.clone().ok_or_else(|| {
            RuntimeError::InvalidRequest(ERR_PREFILLED_WAVE_SESSION_ID_MISSING.to_owned())
        })?;
        let prompt_tokens = req.prompt_tokens.as_deref().ok_or_else(|| {
            RuntimeError::InvalidRequest(ERR_PREFILLED_WAVE_PROMPT_EMPTY.to_owned())
        })?;
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::InvalidRequest(
                ERR_PREFILLED_WAVE_PROMPT_EMPTY.to_owned(),
            ));
        }

        let binding = lora_manager
            .bind_for_request(&engine.model, req.lora_adapters.as_deref())
            .map_err(|err| RuntimeError::InvalidRequest(err.to_string()))?;
        let req_adapter_identity = binding.adapter_identity(Some(prompt_tokens));
        let req_fp = match req.config_fingerprint {
            Some(explicit_fp) => explicit_fp.with_mixed_adapter(req_adapter_identity),
            None if req_adapter_identity.is_active() => {
                crate::prefix_cache::ConfigFingerprint::from_config_with_adapter(
                    &engine.model.config,
                    req_adapter_identity,
                    None,
                    engine.model.config.max_position_embeddings,
                )
            }
            None => base_fp,
        };

        let active_model = binding
            .model_for_context(&engine.model, prompt_tokens)
            .map_err(|err| RuntimeError::Engine(err.to_string()))?;
        let mut st = flm_engine::SessionState::for_model(&active_model);
        st.force_cpu = engine.force_cpu;
        let mut logits = vec![0.0_f32; vocab_size];
        flm_engine::prefill(&active_model, prompt_tokens, &mut st, None, &mut logits)
            .map_err(|err| RuntimeError::Engine(err.to_string()))?;

        session_registry.insert_or_update_scoped(
            &sid,
            req.scope.clone(),
            req_fp,
            st,
            logits,
            Vec::new(),
        );
        let lease_acquired = session_registry.acquire_lease(&sid);
        let max_tokens = req
            .max_tokens
            .unwrap_or(crate::config::DEFAULT_MAX_NEW_TOKENS);
        let prompt_tokens_len = prompt_tokens.len();
        let event_cap = max_tokens
            .saturating_mul(2)
            .saturating_add(PREFILLED_WAVE_CMD_CHANNEL_CAP)
            .clamp(
                PREFILLED_WAVE_EVENT_CHANNEL_CAP,
                MAX_PREFILLED_WAVE_EVENT_CHANNEL_CAP,
            );
        let (event_tx, event_rx) = tokio::sync::mpsc::channel(event_cap);

        round_robin_queue.push_back(ActiveSliceTask {
            req: Box::new(req),
            event_tx,
            cancel_token: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            session_id: sid,
            prompt_tokens_len,
            generated_count: 0,
            reused_tokens: 0,
            fp: req_fp,
            max_tokens,
            stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
            credits: initial_credits,
            lease_acquired,
            prior_snapshot: None,
            prior_gpu_meta: None,
        });
        event_receivers.push(event_rx);
    }
    Ok((round_robin_queue, event_receivers))
}

/// Prefill `requests` and drive their initial `generated_count == 0` coalesced decode quanta.
///
/// Seeds a [`crate::session::SessionRegistry`] with prefilled sessions and executes
/// `process_round_robin_queue` (`try_execute_coalesced_decode_batch_quantum`).
///
/// # Errors
/// Returns [`RuntimeError`] if `requests` is empty, any request lacks `session_id` or non-empty
/// `prompt_tokens`, or model prefill fails.
pub fn execute_prefilled_coalesced_subagent_wave(
    engine: &std::sync::Arc<flm_engine::Engine>,
    options: &crate::config::RuntimeOptions,
    requests: Vec<crate::types::GenerateRequest>,
) -> Result<Vec<Vec<TokenEvent>>, RuntimeError> {
    if requests.is_empty() {
        return Err(RuntimeError::InvalidRequest(
            ERR_PREFILLED_WAVE_EMPTY.to_owned(),
        ));
    }
    let quantum_tokens = crate::scheduler::QuantumPolicy::from_scheduling(options.scheduling)
        .quantum_tokens()
        .max(1);
    let initial_credits = match isize::try_from(quantum_tokens).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };

    let mut session_registry = crate::session::SessionRegistry::new(
        options.effective_max_sessions(),
        options.session_idle_ttl,
    )
    .with_tiering(options.state_tiering.clone());
    let lora_manager = std::sync::Arc::new(crate::lora::AdapterHotSwapManager::new());

    let (round_robin_queue, event_receivers) = prefill_wave_requests_into_queue(
        engine,
        &lora_manager,
        &mut session_registry,
        requests,
        initial_credits,
    )?;

    let shared_engine = std::sync::Arc::new(std::sync::RwLock::new(std::sync::Arc::clone(engine)));
    let mut engine_local = shared_engine
        .read()
        .map(|g| std::sync::Arc::clone(&g))
        .map_err(|poison_err| {
            RuntimeError::LockPoisoned(format!(
                "{ERR_PREFILLED_WAVE_ENGINE_LOCK_POISONED}: {poison_err}"
            ))
        })?;
    let stats = crate::stats::StatsCollector::new();
    let in_flight = std::sync::Arc::new(AtomicUsize::new(round_robin_queue.len()));
    let flight_recorder = std::sync::Arc::new(crate::telemetry::FlightRecorder::new(
        crate::telemetry::DEFAULT_FLIGHT_RECORDER_CAPACITY,
    ));
    let prefill_tracker = std::sync::Arc::new(super::types::PrefillAdmissionTracker::new(
        options.effective_prefill_slots(),
    ));
    let prefill_queue = super::types::PrefillAdmissionQueue::new(
        options.effective_prefill_slots(),
        std::sync::Arc::clone(&prefill_tracker),
    );
    let (_cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel(PREFILLED_WAVE_CMD_CHANNEL_CAP);

    let cached_base_template = super::types::CachedBaseChatTemplate::for_engine(&engine_local);
    let mut worker_state = WorkerState {
        engine: &mut engine_local,
        shared_engine: &shared_engine,
        cached_base_template,
        session_registry: &mut session_registry,
        options,
        stats: &stats,
        in_flight: &in_flight,
        memory_pressure: crate::types::MemoryPressure::Normal,
        thermal_state: crate::types::ThermalState::Nominal,
        prefill_queue,
        round_robin_queue,
        flight_recorder: &flight_recorder,
        lora_manager: &lora_manager,
    };

    let completed_cleanly = super::slice::process_round_robin_queue(&mut worker_state, &mut cmd_rx);
    tracing::trace!(
        completed_cleanly,
        "Completed prefilled coalesced subagent wave"
    );

    let mut all_events = Vec::with_capacity(event_receivers.len());
    for mut rx in event_receivers {
        let mut session_events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            session_events.push(ev);
        }
        all_events.push(session_events);
    }
    Ok(all_events)
}

struct ActiveDecodeSession {
    task: ActiveSliceTask,
    session: flm_engine::SessionState,
    logits: Vec<f32>,
    anchors: Vec<crate::session::AnchorSnapshot>,
    sig: ResidencySignature,
    prefix_hash: crate::prefix_cache::PrefixHash,
    hashed_history_len: usize,
    eos_id: u32,
    finished: Option<FinishReason>,
    last_sampled_token: u32,
    sampling: decode::SliceSampling,
}

fn select_coalesced_decode_wave(worker_state: &mut WorkerState<'_>) -> Vec<ActiveSliceTask> {
    let max_batch_setting = get_max_batch_size();
    let max_allowed = max_batch_setting.min(super::slice::MAX_DECODE_BATCH);
    let parallel_slots = match worker_state.options.scheduling {
        crate::config::Scheduling::ResidencyAffinity { max_concurrent, .. } => max_concurrent,
        _ => worker_state.options.effective_prefill_slots(),
    }
    .max(worker_state.options.effective_prefill_slots())
    .min(worker_state.options.effective_max_sessions())
    .max(1);
    let slot_ceiling = max_allowed.min(parallel_slots);
    // A one-session "batch" only adds the lockstep path's per-token KV/recurrent-state host
    // readback; lone and time-sliced streams decode faster through `execute_slice_task`.
    if slot_ceiling < super::coalesced_batch::MIN_COALESCED_BATCH_M {
        return Vec::new();
    }

    let max_context = worker_state
        .engine
        .model
        .config
        .max_position_embeddings
        .max(1);
    let shape = flm_common::policy::SessionShape {
        max_context_tokens: max_context,
        batch_size: slot_ceiling,
        active_sessions: slot_ceiling,
        expected_query_count: 1,
    };
    let per_session_kv = flm_common::plan::compute_kv_budget_bytes(
        worker_state.engine.model.spec(),
        &worker_state.engine.policy,
        &shape,
    );
    let slots_u64 = match u64::try_from(slot_ceiling) {
        Ok(slots) => slots,
        Err(err) => {
            tracing::debug!(error = %err, slot_ceiling, "slot_ceiling overflowed u64; defaulting to 1");
            1_u64
        }
    };
    let target_batch_kv = per_session_kv.saturating_mul(slots_u64);
    let aggregate_kv_capacity = worker_state.engine.policy.memory_budget.kv_cache.max;
    let kv_budget = if aggregate_kv_capacity > 0 {
        aggregate_kv_capacity
    } else {
        target_batch_kv
    };

    let mut matching_indices = Vec::with_capacity(slot_ceiling);
    let mut accumulated_kv: u64 = 0;
    let mut batch_adapter_identity: Option<crate::prefix_cache::AdapterIdentity> = None;
    for (idx, task) in worker_state.round_robin_queue.iter().enumerate() {
        if task.credits <= 0 || task.cancel_token.load(Ordering::Acquire) {
            continue;
        }
        let has_lora_binding = match task.req.lora_adapters.as_deref() {
            Some(list) => list.iter().any(|entry| entry.scale != 0.0),
            None => worker_state.lora_manager.has_effective_active_adapters(),
        };
        if has_lora_binding {
            if matching_indices.is_empty() {
                break;
            }
            continue;
        }
        let task_adapter =
            crate::prefix_cache::AdapterIdentity::from_digest(task.fp.adapter_digest());
        if let Some(ref active_batch_adapter) = batch_adapter_identity {
            if !crate::lora::can_coalesce_adapter_sets(active_batch_adapter, &task_adapter, false) {
                continue;
            }
        } else {
            batch_adapter_identity = Some(task_adapter);
        }
        let session_kv = worker_state
            .session_registry
            .get(&task.session_id)
            .and_then(|e| e.hot_state())
            .map_or(per_session_kv, |(st, _)| {
                st.total_allocated_kv_bytes(max_context)
            });
        if kv_budget > 0
            && !matching_indices.is_empty()
            && accumulated_kv.saturating_add(session_kv) > kv_budget
        {
            break;
        }
        accumulated_kv = accumulated_kv.saturating_add(session_kv);
        matching_indices.push(idx);
        if matching_indices.len() == slot_ceiling {
            break;
        }
    }
    if matching_indices.len() < super::coalesced_batch::MIN_COALESCED_BATCH_M {
        return Vec::new();
    }

    let mut wave_tasks = Vec::with_capacity(matching_indices.len());
    for &idx in matching_indices.iter().rev() {
        if let Some(task) = worker_state.round_robin_queue.remove(idx) {
            wave_tasks.push(task);
        }
    }
    wave_tasks.reverse();
    wave_tasks
}

fn prepare_active_decode_sessions(
    worker_state: &mut WorkerState<'_>,
    wave_tasks: Vec<ActiveSliceTask>,
) -> Vec<ActiveDecodeSession> {
    let mut active_sessions: Vec<ActiveDecodeSession> = Vec::with_capacity(wave_tasks.len());
    for task in wave_tasks {
        if task.cancel_token.load(Ordering::Acquire) {
            super::slice::rollback_queued_slice_task(worker_state, task);
            continue;
        }

        let prior_hash_meta = worker_state
            .session_registry
            .get(&task.session_id)
            .map(|e| (e.prefix_hash, e.tiered_state.history_len()));

        let (session, logits, anchors, sig) =
            match super::slice::acquire_hot_session(worker_state, &task.session_id) {
                Ok(quad) => quad,
                Err(err) => {
                    super::slice::fail_popped_slice_task(worker_state, task, None, Some(err));
                    continue;
                }
            };
        let hashed_history_len = session.token_history.len();
        let prefix_hash = match prior_hash_meta {
            Some((prior_hash, prior_len)) if prior_len == hashed_history_len && prior_len > 0 => {
                prior_hash
            }
            _ => crate::prefix_cache::PrefixHash::from_tokens(&session.token_history),
        };

        let eos_id = match decode::resolve_request_eos(worker_state.engine, &task.event_tx) {
            Ok(id) => id,
            Err(_reason) => {
                super::slice::fail_popped_slice_task(worker_state, task, Some(session), None);
                continue;
            }
        };

        let request_options = decode::request_sampling_options(&task.req).with_resolved_seed();
        let first_token_greedy = worker_state.engine.first_token_greedy();
        let sampling_first = request_options.for_step(true, first_token_greedy);
        let sampling_steady = request_options.for_step(false, first_token_greedy);
        let schema_constraint = match task.req.grammar_schema.as_deref() {
            Some(s) => match flm_engine::SchemaConstraint::from_str(
                s,
                worker_state.engine.tokenizer.as_ref(),
            ) {
                Ok(c) => Some(c),
                Err(err) => {
                    let err_msg = format!("Failed to compile request grammar schema: {err}");
                    tracing::error!(
                        error = %err,
                        schema = %s,
                        "Failed to compile request grammar schema in batch decode; failing loudly"
                    );
                    super::slice::fail_popped_slice_task(
                        worker_state,
                        task,
                        Some(session),
                        Some(RuntimeError::InvalidRequest(err_msg)),
                    );
                    continue;
                }
            },
            None => None,
        };

        active_sessions.push(ActiveDecodeSession {
            task,
            session,
            logits,
            anchors,
            sig,
            prefix_hash,
            hashed_history_len,
            eos_id,
            finished: None,
            last_sampled_token: 0,
            sampling: decode::SliceSampling {
                first: sampling_first,
                steady: sampling_steady,
                schema_constraint,
            },
        });
    }
    active_sessions
}

/// Emit `token` for `item` (`forced` when the reasoning governor force-fed it), then mark it
/// finished on emission failure, cancellation, or length.
fn emit_batch_step_token(
    engine: &flm_engine::Engine,
    item: &mut ActiveDecodeSession,
    token: u32,
    forced: bool,
) {
    let mut args = decode::DecodeSliceArgs {
        engine,
        req: &item.task.req,
        session: &mut item.session,
        logits: &mut item.logits,
        event_tx: &item.task.event_tx,
        cancel_token: &item.task.cancel_token,
        slice_tokens: 1,
        max_tokens: item.task.max_tokens,
        stream_decoder: &mut item.task.stream_decoder,
        lora_manager: None,
    };
    if let Err(reason) = decode::emit_decoded_step_token(&mut args, token, forced) {
        item.finished = Some(reason);
        return;
    }
    if item.task.cancel_token.load(Ordering::Relaxed) {
        item.finished = Some(FinishReason::Cancelled);
        return;
    }
    if (item.task.generated_count as usize) >= item.task.max_tokens {
        item.finished = Some(FinishReason::Length);
    }
}

/// Request CPU logits from the next batched forward only when `item`'s next sample needs them:
/// schema-constrained sampling, or end-of-turn suppression right after a think block closed.
fn keep_cpu_logits_for_next_sample(item: &ActiveDecodeSession) {
    let needs_cpu_logits = item.sampling.schema_constraint.is_some()
        || item.task.stream_decoder.needs_post_think_eos_suppression();
    item.session.set_cpu_logits_required(needs_cpu_logits);
}

fn recycle_vec_allocation<T, U>(mut vec: Vec<T>) -> Vec<U> {
    vec.clear();
    vec.into_iter()
        .filter_map(|item| {
            drop(item);
            None
        })
        .collect()
}

fn sample_and_emit_quantum_step(
    engine: &flm_engine::Engine,
    active_sessions: &mut [ActiveDecodeSession],
) {
    for item in active_sessions.iter_mut() {
        if item.finished.is_some() {
            continue;
        }
        if let Some(fault_message) = decode::take_decode_step_panic_fault() {
            std::panic::resume_unwind(Box::new(fault_message));
        }
        // Tokens force-fed by the reasoning governor (think-close marker) bypass sampling.
        if let Some(forced_token) = item.task.stream_decoder.next_forced_token() {
            item.task.generated_count = item.task.generated_count.saturating_add(1);
            item.last_sampled_token = forced_token;
            emit_batch_step_token(engine, item, forced_token, true);
            keep_cpu_logits_for_next_sample(item);
            continue;
        }
        let is_first = item.task.generated_count == 0;
        if is_first || item.sampling.schema_constraint.is_some() {
            item.session.set_cpu_logits_required(true);
        }
        item.session.set_sampling_options(item.sampling.steady);
        let sampled = {
            let mut args = decode::DecodeSliceArgs {
                engine,
                req: &item.task.req,
                session: &mut item.session,
                logits: &mut item.logits,
                event_tx: &item.task.event_tx,
                cancel_token: &item.task.cancel_token,
                slice_tokens: 1,
                max_tokens: item.task.max_tokens,
                stream_decoder: &mut item.task.stream_decoder,
                lora_manager: None,
            };
            decode::sample_step_token(&mut args, is_first, item.eos_id, &item.sampling, None)
        };
        let token = match sampled {
            Ok(t) => t,
            Err(reason) => {
                item.finished = Some(reason);
                continue;
            }
        };
        item.task.generated_count = item.task.generated_count.saturating_add(1);
        item.last_sampled_token = token;

        if token == item.eos_id
            || item.task.req.stop_tokens.contains(&token)
            || engine.tokenizer.is_eos(token)
        {
            item.finished = Some(FinishReason::Stop);
            continue;
        }

        emit_batch_step_token(engine, item, token, false);
        keep_cpu_logits_for_next_sample(item);
    }
}

fn run_decode_quantum_steps(
    engine: &flm_engine::Engine,
    active_sessions: &mut [ActiveDecodeSession],
    step_tokens: usize,
) -> usize {
    let window = super::coalescing_window_for_engine(engine);
    let initial_cap = active_sessions.len().min(super::slice::MAX_DECODE_BATCH);
    let mut slots_alloc: Vec<super::slice::MultiSessionDecodeSlot<'static>> =
        Vec::with_capacity(initial_cap);
    let mut branch_alloc: Vec<flm_engine::decode::HeterogeneousBranchSlot<'static>> =
        Vec::with_capacity(initial_cap);
    let mut steps_dispatched = 0_usize;

    for _step_idx in 0..step_tokens {
        sample_and_emit_quantum_step(engine, active_sessions);

        let continuing_count = active_sessions
            .iter()
            .filter(|s| s.finished.is_none())
            .count();
        if continuing_count == 0 {
            break;
        }

        let step_result = {
            let mut slots: Vec<super::slice::MultiSessionDecodeSlot<'_>> =
                recycle_vec_allocation(slots_alloc);
            let mut branch_scratch: Vec<flm_engine::decode::HeterogeneousBranchSlot<'_>> =
                recycle_vec_allocation(branch_alloc);
            for (b, item) in active_sessions
                .iter_mut()
                .filter(|s| s.finished.is_none())
                .enumerate()
            {
                let rope_pos =
                    match u32::try_from(item.session.step.min(MAX_SLOT_ROPE_POS)).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 1,
                    };
                let base_offset = match u32::try_from(b) {
                    Ok(b_u32) => b_u32.saturating_mul(SLOT_BASE_STRIDE_TOKENS),
                    Err(err) => {
                        tracing::debug!(error = %err, b, "slot index overflowed u32");
                        0
                    }
                };
                slots.push(super::slice::MultiSessionDecodeSlot {
                    session_id: item.task.session_id.clone(),
                    token: flm_common::TokenId::new(item.last_sampled_token),
                    pos: rope_pos,
                    ring_capacity: 0,
                    base_offset,
                    state: &mut item.session,
                    out_logits: &mut item.logits,
                });
            }
            steps_dispatched = steps_dispatched.saturating_add(1);
            let res = step_multi_session_decode_batch_in_place(
                &window,
                engine,
                &mut slots,
                &mut branch_scratch,
            );
            branch_alloc = recycle_vec_allocation(branch_scratch);
            slots_alloc = recycle_vec_allocation(slots);
            res
        };

        if let Err(err) = step_result {
            tracing::error!(error = %err, "Multi-session decode batch step failed");
            for item in active_sessions.iter_mut() {
                if item.finished.is_none() {
                    if !decode::send_event_bounded(
                        &item.task.event_tx,
                        TokenEvent::Failed(err.clone()),
                        Some(&item.task.cancel_token),
                    ) {
                        tracing::trace!(
                            "Client receiver dropped or full on multi-session decode batch failure"
                        );
                    }
                    item.finished = Some(FinishReason::Error);
                }
            }
            break;
        }

        for item in active_sessions.iter_mut() {
            if item.finished.is_none() {
                item.task.credits = item.task.credits.saturating_sub(1);
            }
        }
    }
    steps_dispatched
}

/// Gather ready decode sessions each scheduler quantum into one batch and execute via
/// [`step_multi_session_decode_batch_in_place`], capped by fitted parallel-slot count and KV budget (`L140.B.2`, `L174.C.2`).
pub(crate) fn try_execute_coalesced_decode_batch_quantum(
    worker_state: &mut WorkerState<'_>,
    quantum: usize,
) -> Option<ResidencySignature> {
    if worker_state.round_robin_queue.is_empty() {
        return None;
    }

    let wave_tasks = select_coalesced_decode_wave(worker_state);
    if wave_tasks.is_empty() {
        return None;
    }

    let mut active_sessions = prepare_active_decode_sessions(worker_state, wave_tasks);
    if active_sessions.is_empty() {
        return None;
    }

    let is_initial_subagent_wave = active_sessions.len()
        >= super::coalesced_batch::MIN_COALESCED_BATCH_M
        && active_sessions.len() <= super::coalesced_batch::MAX_COALESCED_BATCH_M
        && active_sessions.iter().any(|s| s.task.generated_count == 0);
    let step_tokens = quantum.max(1);
    let mut last_sig = ResidencySignature::empty();
    let batch_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let steps_dispatched =
            run_decode_quantum_steps(worker_state.engine, &mut active_sessions, step_tokens);

        if is_initial_subagent_wave {
            if steps_dispatched == 0 {
                record_decode_batch_size(active_sessions.len());
            }
            let has_moe = worker_state
                .engine
                .model
                .layers
                .iter()
                .any(|l| matches!(l.mlp, flm_model::MlpModule::Moe(_)));
            let is_gpu = !worker_state.engine.force_cpu
                && crate::backend::resolve_engine_execution_path(worker_state.engine)
                    != flm_agent::ExecutionPath::CpuReference;
            let kernel_tag = if !has_moe {
                super::coalesced_batch::KERNEL_UNBOUND_SYNTHETIC
            } else if is_gpu {
                super::coalesced_batch::GATHER_QMM_SMALL_M_SHADER_NAME
            } else {
                super::coalesced_batch::KERNEL_CPU_MOE_REFERENCE
            };
            record_coalesced_wave_kernel_tag(kernel_tag);
        }
    }));
    if let Err(panic_payload) = batch_outcome {
        let message = crate::worker::extract_panic_message(panic_payload.as_ref());
        tracing::error!(
            batch_size = active_sessions.len(),
            panic = %message,
            "Runtime worker caught panic during coalesced decode batch; evicting batch sessions"
        );
        for item in active_sessions {
            crate::worker::cleanup_panicked_slice_task(
                worker_state,
                item.session,
                &item.task,
                message.clone(),
            );
        }
        return Some(ResidencySignature::empty());
    }

    let context_lost = worker_state.engine.model.context.is_lost();
    for mut item in active_sessions {
        let remaining_credits = item.task.credits;
        let (raw_finish_reason, raw_is_quantum_yield) = match item.finished {
            Some(reason) => (reason, false),
            None => (FinishReason::Length, true),
        };
        let (finish_reason, is_quantum_yield) = super::slice::coerce_lost_context_slice_outcome(
            context_lost,
            &item.task.event_tx,
            raw_finish_reason,
            raw_is_quantum_yield,
        );
        let mut out_prior_snapshot = item.task.prior_snapshot.take();
        let mut out_prior_gpu_meta = item.task.prior_gpu_meta.take();

        if !context_lost
            && (finish_reason == FinishReason::Cancelled || finish_reason == FinishReason::Error)
        {
            if finish_reason == FinishReason::Cancelled {
                super::slice::ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
            }
            super::slice::restore_cancelled_gpu_or_cpu_session(
                worker_state.session_registry,
                worker_state.stats,
                super::slice::CancelledSessionRollback {
                    session_id: &item.task.session_id,
                    scope: item.task.req.scope.clone(),
                    fp: item.task.fp,
                    session: item.session,
                    prior_snapshot: out_prior_snapshot.take(),
                    prior_gpu_meta: out_prior_gpu_meta.take(),
                },
            );
        } else if finish_reason != FinishReason::Error
            && !context_lost
            && super::prepare::EphemeralPrefixPolicy::for_request(
                item.task.req.session_id.as_ref(),
                item.task.req.mode,
            )
            .persist_session
        {
            flm_engine::prefill::chunked::release_session_slot_pins(&mut item.session);
            if is_quantum_yield
                && (item.task.generated_count as usize) < item.task.max_tokens
                && let Some(entry) = worker_state.session_registry.get_mut(&item.task.session_id)
            {
                let updated_prefix_hash = if let Some(appended) =
                    item.session.token_history.get(item.hashed_history_len..)
                {
                    item.prefix_hash.extend_tokens(appended)
                } else {
                    crate::prefix_cache::PrefixHash::from_tokens(&item.session.token_history)
                };
                entry.tiered_state =
                    crate::tiered_state::TieredSessionState::new_hot(item.session, item.logits);
                entry.anchors = item.anchors;
                entry.prefix_hash = updated_prefix_hash;
                let mut next_sig = item.sig;
                if let Some((st, _)) = entry.hot_state() {
                    next_sig.update_from_model_state(&st.model_state);
                }
                entry.residency_signature = next_sig;
                entry.recompute_estimated_memory();
                last_sig = next_sig;
                if !item.task.lease_acquired {
                    item.task.lease_acquired = worker_state
                        .session_registry
                        .acquire_lease(&item.task.session_id);
                }
                super::slice::update_registry_stats(
                    worker_state.session_registry,
                    worker_state.stats,
                );
            } else {
                let yields_more =
                    is_quantum_yield && (item.task.generated_count as usize) < item.task.max_tokens;
                if !yields_more {
                    out_prior_snapshot = None;
                    out_prior_gpu_meta = None;
                }
                worker_state.session_registry.insert_or_update_scoped(
                    &item.task.session_id,
                    item.task.req.scope.clone(),
                    item.task.fp,
                    item.session,
                    item.logits,
                    item.anchors,
                );
                if let Some(entry) = worker_state.session_registry.get_mut(&item.task.session_id) {
                    entry.residency_signature = item.sig;
                }
                if yields_more && !item.task.lease_acquired {
                    item.task.lease_acquired = worker_state
                        .session_registry
                        .acquire_lease(&item.task.session_id);
                }
                super::slice::update_registry_stats(
                    worker_state.session_registry,
                    worker_state.stats,
                );
            }
        } else {
            if finish_reason == FinishReason::Cancelled {
                super::slice::ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
            }
            out_prior_snapshot = None;
            out_prior_gpu_meta = None;
            flm_engine::prefill::chunked::release_session_slot_pins(&mut item.session);
        }

        super::slice::handle_slice_completion(
            worker_state,
            item.task.event_tx,
            item.task.cancel_token,
            item.task.req,
            super::slice::SliceOutcome {
                session_id: item.task.session_id,
                prompt_tokens_len: item.task.prompt_tokens_len,
                generated_count: item.task.generated_count,
                reused_tokens: item.task.reused_tokens,
                fp: item.task.fp,
                max_gen: item.task.max_tokens,
                finish_reason,
                is_quantum_yield,
                stream_decoder: item.task.stream_decoder,
                credits: remaining_credits,
                lease_acquired: item.task.lease_acquired,
                prior_snapshot: out_prior_snapshot,
                prior_gpu_meta: out_prior_gpu_meta,
            },
        );
    }

    Some(last_sig)
}
