//! Single-pass cancellable and interleaved chunked prefill preparation (`L174.C.2`).

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_engine::{
    PrefillChunkSize, SessionState,
    prefill::chunked::{ActivePrefillCancelGuard, MAX_CANCELLATION_CHUNK_TOKENS},
};
use tokio::sync::mpsc;

use super::{
    ABORTED_CHUNKED_PREFILL_COUNT, CancelledSessionRollback, PREFILL_TOKENS_EXECUTED_COUNT,
    PRUNED_PREFILL_QUEUE_COUNT, capture_prior_gpu_rollback_meta, prune_cancelled_prefill_queue_raw,
    restore_cancelled_gpu_or_cpu_session,
};
use crate::{
    error::RuntimeError,
    scheduler::ChunkedPrefillPolicy,
    session::AnchorSnapshot,
    stats::StatsCollector,
    types::{FinishReason, ReuseOutcome, SessionExecutionMode, SessionId, TokenEvent},
    worker::{
        after_interleaved_prefill_chunk, can_interleave_prefill_chunks,
        decode::{emit_cancelled_done, emit_failed_error},
        prepare::{
            ResolvedInitialState, render_prompt_once_with_cache, resolve_initial_session_state,
        },
        types::{
            BreakdownParams, GenerationTask, PreparedSlicedTurn, WorkerCommand, WorkerContext,
            WorkerState, emit_prefill_and_breakdown_events,
        },
    },
};

pub(super) enum PrefillEnv<'a, 'b> {
    Worker(&'a mut WorkerState<'b>),
    Context(&'a mut WorkerContext<'b>),
}

impl PrefillEnv<'_, '_> {
    pub(super) fn with_ctx<R>(&mut self, f: impl FnOnce(&mut WorkerContext<'_>) -> R) -> R {
        match self {
            Self::Worker(ws) => {
                let mut ctx = ws.as_context();
                f(&mut ctx)
            }
            Self::Context(ctx) => f(ctx),
        }
    }

    pub(super) fn engine(&self) -> &flm_engine::Engine {
        match self {
            Self::Worker(ws) => ws.engine,
            Self::Context(ctx) => ctx.engine,
        }
    }

    pub(super) const fn options(&self) -> &crate::config::RuntimeOptions {
        match self {
            Self::Worker(ws) => ws.options,
            Self::Context(ctx) => ctx.options,
        }
    }

    pub(super) const fn stats(&self) -> &StatsCollector {
        match self {
            Self::Worker(ws) => ws.stats,
            Self::Context(ctx) => ctx.stats,
        }
    }

    pub(super) const fn stats_hz(&self) -> u32 {
        match self {
            Self::Worker(ws) => ws.options.stats_hz,
            Self::Context(ctx) => ctx.stats_hz,
        }
    }

    pub(super) const fn in_flight(&self) -> &Arc<AtomicUsize> {
        match self {
            Self::Worker(ws) => ws.in_flight,
            Self::Context(ctx) => ctx.in_flight,
        }
    }

    pub(super) fn spill_store(&self) -> crate::tiered_state::ColdSpillStore {
        match self {
            Self::Worker(ws) => ws.session_registry.spill_store().clone(),
            Self::Context(ctx) => ctx.session_registry.spill_store().clone(),
        }
    }

    pub(super) const fn registry_id(&self) -> u64 {
        match self {
            Self::Worker(ws) => ws.session_registry.registry_id(),
            Self::Context(ctx) => ctx.session_registry.registry_id(),
        }
    }

    pub(super) const fn lora_manager(&self) -> &Arc<crate::lora::AdapterHotSwapManager> {
        match self {
            Self::Worker(ws) => ws.lora_manager,
            Self::Context(ctx) => ctx.lora_manager,
        }
    }

    pub(super) fn can_interleave_chunks(
        &self,
        policy: &ChunkedPrefillPolicy,
        unprefilled: usize,
    ) -> bool {
        match self {
            Self::Worker(ws) => can_interleave_prefill_chunks(ws, policy, unprefilled),
            Self::Context(_) => false,
        }
    }
}

struct PrefillProgressTracker {
    session_id: SessionId,
    base_processed: usize,
    total_tokens: u32,
    prefill_start: Instant,
    last_stats_emit: Instant,
    stats_interval: Option<Duration>,
    chunks_executed: u32,
    interleave_chunks: bool,
}

/// Upper bound on tokens per prefill slice for stateful streaming-MoE sessions.
///
/// A 64-token slice already activates ~98% of experts in a 128-expert `top_k=8` layer, forcing one
/// full unplaced-expert disk pass per slice. Allowing up to `FitPlan`'s 1024-token medium-VRAM
/// chunk (`PREFILL_CHUNK_MEDIUM_VRAM`) keeps typical 500-1000 token agentic prompts inside a single
/// MoE streaming pass while bounding `GpuPrefillScratch` (~128 MiB on an 8B MoE) and preserving
/// in-chunk layer-boundary cancellation via [`ActivePrefillCancelGuard`].
const MAX_STREAMING_PREFILL_CHUNK_TOKENS: usize = 1024;
const DEFAULT_INTERLEAVE_SLO_MS: u64 = 50;
const DEFAULT_LEGACY_ANCHOR_CAP: usize = 4;
const MS_PER_SEC_F32: f32 = 1000.0;
const MIN_ELAPSED_MS: f32 = 0.001;
const MIN_ELAPSED_SECS: f32 = 1e-6;
const U16_SHIFT_BITS: u32 = 16;
const U16_LOW_MASK: u32 = 0xFFFF;
const U16_HIGH_SCALE: f32 = 65_536.0;

fn compute_prefill_throughput(token_count: u32, elapsed: Duration) -> (f32, f32) {
    let elapsed_ms = (elapsed.as_secs_f32() * MS_PER_SEC_F32).max(MIN_ELAPSED_MS);
    let clamped = token_count.max(1);
    let hi = match u16::try_from(clamped >> U16_SHIFT_BITS).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(clamped & U16_LOW_MASK).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let count_f32 = f32::from(hi).mul_add(U16_HIGH_SCALE, f32::from(lo));
    let tokens_per_sec = count_f32 / (elapsed_ms / MS_PER_SEC_F32).max(MIN_ELAPSED_SECS);
    (elapsed_ms, tokens_per_sec)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionPersistenceKind {
    Anonymous,
    Persistent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillBackendKind {
    Cpu,
    Accelerated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertPoolMode {
    Resident,
    Streaming,
}

fn resolve_prefill_sub_chunk_len(
    configured_chunk_tokens: usize,
    persistence: SessionPersistenceKind,
    backend: PrefillBackendKind,
    pool_mode: ExpertPoolMode,
) -> usize {
    match (persistence, backend, pool_mode) {
        (SessionPersistenceKind::Anonymous, _, _) | (_, PrefillBackendKind::Cpu, _) => {
            configured_chunk_tokens.clamp(1, MAX_CANCELLATION_CHUNK_TOKENS)
        }
        (
            SessionPersistenceKind::Persistent,
            PrefillBackendKind::Accelerated,
            ExpertPoolMode::Streaming,
        ) => configured_chunk_tokens.clamp(1, MAX_STREAMING_PREFILL_CHUNK_TOKENS),
        (
            SessionPersistenceKind::Persistent,
            PrefillBackendKind::Accelerated,
            ExpertPoolMode::Resident,
        ) => configured_chunk_tokens.max(1),
    }
}

fn compute_prefill_chunk_policy(
    engine: &flm_engine::Engine,
    task: &GenerationTask<'_>,
) -> (PrefillChunkSize, ChunkedPrefillPolicy) {
    let pool_mode = if !engine.is_fully_resident() && engine.slot_pool.is_some() {
        ExpertPoolMode::Streaming
    } else {
        ExpertPoolMode::Resident
    };
    let persistence =
        if task.req.mode == SessionExecutionMode::Anonymous || task.req.session_id.is_none() {
            SessionPersistenceKind::Anonymous
        } else {
            SessionPersistenceKind::Persistent
        };
    let backend = if engine.force_cpu {
        PrefillBackendKind::Cpu
    } else {
        PrefillBackendKind::Accelerated
    };
    let sub_chunk_len = resolve_prefill_sub_chunk_len(
        engine.prefill_chunk_size.get(),
        persistence,
        backend,
        pool_mode,
    );
    let sub_chunk_size = PrefillChunkSize::new(sub_chunk_len).unwrap_or(PrefillChunkSize::DEFAULT);
    let policy = ChunkedPrefillPolicy::new(
        sub_chunk_len,
        Duration::from_millis(DEFAULT_INTERLEAVE_SLO_MS),
    );
    (sub_chunk_size, policy)
}

struct SubChunkEval<'a> {
    full_prompt_tokens: &'a [u32],
    chunk_start_pos: usize,
    chunk: &'a [u32],
    sub_chunk_size: PrefillChunkSize,
    is_final_sub_chunk: bool,
    lora_binding: &'a crate::lora::LoraTurnBinding,
}

fn evaluate_prefill_sub_chunk(
    engine: &flm_engine::Engine,
    eval: &SubChunkEval<'_>,
    session: &mut SessionState,
    logits: &mut [f32],
    task: &GenerationTask<'_>,
) -> Result<(), FinishReason> {
    let (prefill_res, guard_cancelled) = {
        let cancel_guard = ActivePrefillCancelGuard::enter(Arc::clone(task.cancel_token));
        std::hint::black_box(&cancel_guard);
        let res = eval.lora_binding.prefill_chunk_with_lora(
            &engine.model,
            crate::lora::LoraPrefillChunk {
                full_prompt_tokens: eval.full_prompt_tokens,
                chunk_start_pos: eval.chunk_start_pos,
                chunk: eval.chunk,
                chunk_size: eval.sub_chunk_size,
                out_logits: if eval.is_final_sub_chunk {
                    Some(&mut *logits)
                } else {
                    None
                },
            },
            session,
        );
        (res, ActivePrefillCancelGuard::is_cancelled())
    };
    if let Err(err) = prefill_res {
        const ERR_SUBSTR_CANCELLED: &str = "cancelled";
        if task.cancel_token.load(Ordering::Acquire)
            || guard_cancelled
            || err.to_string().contains(ERR_SUBSTR_CANCELLED)
        {
            return Err(FinishReason::Cancelled);
        }
        let is_lost =
            matches!(err, flm_common::Error::DeviceLost(_)) || engine.model.context.is_lost();
        let runtime_err = if is_lost {
            RuntimeError::DeviceLost(format!("Device lost during prefill: {err}"))
        } else {
            RuntimeError::Engine(format!("Prefill error: {err}"))
        };
        let sent = crate::worker::decode::send_event_bounded(
            task.event_tx,
            TokenEvent::Failed(runtime_err),
            Some(task.cancel_token),
        );
        tracing::trace!(sent, "Emitted prefill failure event");
        return Err(FinishReason::Error);
    }
    Ok(())
}

fn emit_chunk_prefill_progress(
    stats: &StatsCollector,
    event_tx: &mpsc::Sender<TokenEvent>,
    processed_in_slice: usize,
    tracker: &mut PrefillProgressTracker,
) {
    let cumulative_processed =
        match u32::try_from(tracker.base_processed.saturating_add(processed_in_slice)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
    let (elapsed_ms, tokens_per_sec) =
        compute_prefill_throughput(cumulative_processed, tracker.prefill_start.elapsed());
    let progress_event = TokenEvent::prefill_progress(
        cumulative_processed,
        tracker.total_tokens,
        elapsed_ms,
        tokens_per_sec,
    );
    if let Err(send_err) = event_tx.try_send(progress_event) {
        tracing::trace!(
            error = %send_err,
            "Client channel full or closed on PrefillProgress"
        );
    }
    crate::worker::decode::check_and_emit_stats(
        event_tx,
        Some(stats),
        tracker.stats_interval,
        &mut tracker.last_stats_emit,
    );
}

struct PrefillSliceRequest<'a> {
    full_prompt_tokens: &'a [u32],
    tokens: &'a [u32],
    has_more_turn_tokens_after_slice: bool,
    session: &'a mut SessionState,
    logits: &'a mut [f32],
    lora_binding: &'a crate::lora::LoraTurnBinding,
}

fn prefill_slice_cancellable(
    env: &mut PrefillEnv<'_, '_>,
    mut command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    slice_req: PrefillSliceRequest<'_>,
    task: &GenerationTask<'_>,
    tracker: &mut PrefillProgressTracker,
) -> Result<u32, FinishReason> {
    let PrefillSliceRequest {
        full_prompt_tokens,
        tokens,
        has_more_turn_tokens_after_slice,
        session,
        logits,
        lora_binding,
    } = slice_req;
    if tokens.is_empty() {
        return Ok(0);
    }
    session.set_cpu_logits_required(!has_more_turn_tokens_after_slice);
    let (sub_chunk_size, prefill_policy) = compute_prefill_chunk_policy(env.engine(), task);

    let mut processed_in_slice = 0usize;
    let mut chunks_processed = 0u32;
    for (start, end) in prefill_policy.chunk_ranges(tokens.len()) {
        let Some(chunk) = tokens.get(start..end) else {
            break;
        };
        let chunk_idx = tracker.chunks_executed as usize;
        chunks_processed = chunks_processed.saturating_add(1);
        tracker.chunks_executed = tracker.chunks_executed.saturating_add(1);
        if let Some(rx) = command_rx.as_deref_mut()
            && prune_cancelled_prefill_queue_raw(env.in_flight(), env.stats(), rx) > 0
        {
            tracing::trace!("pruned cancelled prefill queue items during slice");
        }
        if task.cancel_token.load(Ordering::Acquire) {
            return Err(FinishReason::Cancelled);
        }
        let is_final_sub_chunk = end >= tokens.len();
        let chunk_start_pos = tracker.base_processed.saturating_add(start);
        evaluate_prefill_sub_chunk(
            env.engine(),
            &SubChunkEval {
                full_prompt_tokens,
                chunk_start_pos,
                chunk,
                sub_chunk_size,
                is_final_sub_chunk,
                lora_binding,
            },
            session,
            logits,
            task,
        )?;
        processed_in_slice = processed_in_slice.saturating_add(chunk.len());
        PREFILL_TOKENS_EXECUTED_COUNT.fetch_add(chunk.len() as u64, Ordering::Release);
        emit_chunk_prefill_progress(env.stats(), task.event_tx, processed_in_slice, tracker);

        if tracker.interleave_chunks
            && let (PrefillEnv::Worker(ws), Some(rx)) = (&mut *env, command_rx.as_deref_mut())
        {
            let has_more_chunks = !is_final_sub_chunk || has_more_turn_tokens_after_slice;
            if !after_interleaved_prefill_chunk(
                ws,
                rx,
                &tracker.session_id,
                chunk_idx,
                chunk.len(),
                has_more_chunks,
            ) {
                if env.engine().model.context.is_lost() {
                    let sent = crate::worker::decode::send_event_bounded(
                        task.event_tx,
                        TokenEvent::Failed(RuntimeError::DeviceLost(
                            "Device lost during interleaved decode step in chunked prefill"
                                .to_owned(),
                        )),
                        Some(task.cancel_token),
                    );
                    tracing::trace!(
                        sent,
                        "Emitted interleaved prefill device-loss failure event"
                    );
                    return Err(FinishReason::Error);
                }
                return Err(FinishReason::Cancelled);
            }
        } else if let Some(rx) = command_rx.as_deref_mut()
            && prune_cancelled_prefill_queue_raw(env.in_flight(), env.stats(), rx) > 0
        {
            tracing::trace!("pruned cancelled prefill queue items after chunk");
        }
        if task.cancel_token.load(Ordering::Acquire) {
            return Err(FinishReason::Cancelled);
        }
    }
    tracker.base_processed = tracker.base_processed.saturating_add(processed_in_slice);
    Ok(chunks_processed)
}

fn abort_prefill_on_error(
    ctx: &mut WorkerContext<'_>,
    task: &GenerationTask<'_>,
    reason: FinishReason,
    prompt_tokens_len: usize,
    mut resolved: ResolvedInitialState,
    initial_prior_snapshot: Option<(SessionState, Vec<f32>, Vec<AnchorSnapshot>)>,
    prior_gpu_meta: Option<(usize, Vec<f32>, Vec<AnchorSnapshot>)>,
) {
    let reused_tokens = resolved.reused_len;
    if reason == FinishReason::Cancelled {
        ABORTED_CHUNKED_PREFILL_COUNT.fetch_add(1, Ordering::Release);
    }
    if let Some((ref snap, ref snap_logits, _)) = initial_prior_snapshot {
        if let Err(err) = resolved.session.try_restore(snap) {
            tracing::warn!(error = %err, "Failed to restore prior session snapshot after prefill error");
            resolved.session.reset();
        } else {
            resolved.logits.copy_from_slice(snap_logits);
        }
    }
    if ctx.engine.model.context.is_lost() {
        flm_engine::prefill::chunked::release_session_slot_pins(&mut resolved.session);
        ctx.session_registry
            .restore_anchors(&resolved.session_id, resolved.existing_anchors);
    } else {
        restore_cancelled_gpu_or_cpu_session(
            ctx.session_registry,
            ctx.stats,
            CancelledSessionRollback {
                session_id: &resolved.session_id,
                scope: task.req.scope.clone(),
                fp: resolved.fingerprint,
                session: resolved.session,
                prior_snapshot: initial_prior_snapshot,
                prior_gpu_meta,
            },
        );
    }
    ctx.finish_in_flight();
    if reason == FinishReason::Cancelled {
        emit_cancelled_done(task.event_tx);
    } else {
        crate::worker::decode::emit_done_event(
            task.event_tx,
            reason,
            prompt_tokens_len,
            0,
            reused_tokens,
        );
    }
}

fn emit_cached_prefill_progress(
    event_tx: &mpsc::Sender<TokenEvent>,
    prompt_count: u32,
    ttft: Duration,
) {
    let (elapsed_ms, tokens_per_sec) = compute_prefill_throughput(prompt_count, ttft);
    if let Err(send_err) = event_tx.try_send(TokenEvent::prefill_progress(
        prompt_count,
        prompt_count,
        elapsed_ms,
        tokens_per_sec,
    )) {
        tracing::trace!(
            error = %send_err,
            "Client channel full or closed on cached PrefillProgress"
        );
    }
}

fn prefill_message_boundary_slices(
    env: &mut PrefillEnv<'_, '_>,
    mut command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
    prompt_and_boundaries: (&[u32], &[usize], usize),
    resolved: &mut ResolvedInitialState,
    lora_binding: &crate::lora::LoraTurnBinding,
    tracker: &mut PrefillProgressTracker,
) -> Result<(u32, usize), FinishReason> {
    let (prompt_tokens, boundary_indices, max_anchors) = prompt_and_boundaries;
    let mut current_offset = resolved.reused_len;
    let mut total_chunks_processed = 0u32;
    let spill_store = env.spill_store();
    for &boundary in boundary_indices {
        if boundary <= current_offset || boundary > prompt_tokens.len() {
            continue;
        }
        let slice = prompt_tokens.get(current_offset..boundary).unwrap_or(&[]);
        let chunks = prefill_slice_cancellable(
            env,
            command_rx.as_deref_mut(),
            PrefillSliceRequest {
                full_prompt_tokens: prompt_tokens,
                tokens: slice,
                has_more_turn_tokens_after_slice: boundary < prompt_tokens.len(),
                session: &mut resolved.session,
                logits: &mut resolved.logits,
                lora_binding,
            },
            task,
            tracker,
        )?;
        total_chunks_processed = total_chunks_processed.saturating_add(chunks);
        current_offset = boundary;
        if let Some(prefix) = prompt_tokens.get(..boundary) {
            resolved.session.token_history.clear();
            resolved.session.token_history.extend_from_slice(prefix);
        }
        if max_anchors > 0 && boundary < prompt_tokens.len() {
            crate::checkpoint::handle_anchor_eviction(
                &mut resolved.existing_anchors,
                max_anchors,
                &spill_store,
                &mut resolved.session,
                &resolved.logits,
            );
        }
    }
    Ok((total_chunks_processed, current_offset))
}

fn recover_uniform_prefill_logits(
    env: &mut PrefillEnv<'_, '_>,
    command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
    prompt_tokens: &[u32],
    resolved: &mut ResolvedInitialState,
    ctx_checkpoints: &mut Vec<crate::checkpoint::ContextCheckpoint>,
    (lora_binding, tracker): (&crate::lora::LoraTurnBinding, &mut PrefillProgressTracker),
) -> Result<u32, FinishReason> {
    if prompt_tokens.is_empty()
        || crate::checkpoint::has_non_uniform_finite_logits(&resolved.logits)
    {
        return Ok(0);
    }
    tracing::warn!(
        session_id = %resolved.session_id,
        reused_len = resolved.reused_len,
        "Session produced uniform/zero logits after prefill; resetting to fresh session state and re-prefilling"
    );
    match crate::worker::prepare::fresh_session_state(env.engine()) {
        Ok((fresh, fresh_logits)) => {
            resolved.session = fresh;
            resolved.session.set_cpu_logits_required(true);
            resolved.logits = fresh_logits;
            resolved.reused_len = 0;
            resolved.existing_anchors.clear();
            ctx_checkpoints.clear();
            tracker.base_processed = 0;
            tracker.interleave_chunks = false;
            prefill_slice_cancellable(
                env,
                command_rx,
                PrefillSliceRequest {
                    full_prompt_tokens: prompt_tokens,
                    tokens: prompt_tokens,
                    has_more_turn_tokens_after_slice: false,
                    session: &mut resolved.session,
                    logits: &mut resolved.logits,
                    lora_binding,
                },
                task,
                tracker,
            )
        }
        Err(err) => {
            tracing::error!(
                error = %err,
                session_id = %resolved.session_id,
                "Failed to allocate fresh session state for prefill recovery"
            );
            Ok(0)
        }
    }
}

fn persist_turn_pregen_checkpoints(
    env: &PrefillEnv<'_, '_>,
    task: &GenerationTask<'_>,
    prompt_tokens: &[u32],
    is_ephemeral: bool,
    resolved: &mut ResolvedInitialState,
    ctx_checkpoints: Vec<crate::checkpoint::ContextCheckpoint>,
) -> Result<(), FinishReason> {
    let mut checkpoints = ctx_checkpoints;
    resolved.session.token_history.clear();
    resolved
        .session
        .token_history
        .extend_from_slice(prompt_tokens);
    if !is_ephemeral && !prompt_tokens.is_empty() {
        crate::worker::prepare::capture_pregen_anchor_and_ckpt(
            &mut resolved.session,
            &resolved.logits,
            &mut resolved.existing_anchors,
            &mut checkpoints,
        );
    }
    if !is_ephemeral {
        let spill_store = env.spill_store();
        let reg_id = env.registry_id();
        if let Err(err) = crate::checkpoint::persist_pregen_anchor_to_disk(
            &spill_store,
            resolved.fingerprint,
            &mut resolved.session,
            &resolved.logits,
            &resolved.session_id,
            &mut checkpoints,
        ) {
            crate::checkpoint::store_scoped_session_ctx_checkpoints(
                reg_id,
                &task.req.scope,
                &resolved.session_id,
                checkpoints,
            );
            emit_failed_error(task.event_tx, RuntimeError::from(err));
            return Err(FinishReason::Error);
        }
        crate::checkpoint::store_scoped_session_ctx_checkpoints(
            reg_id,
            &task.req.scope,
            &resolved.session_id,
            checkpoints,
        );
    }
    Ok(())
}

fn execute_turn_prefill_phases(
    env: &mut PrefillEnv<'_, '_>,
    mut command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
    (prompt_tokens, message_boundaries, multimodal_plan): (
        &[u32],
        Vec<usize>,
        Option<&flm_tokenizer::PromptPlan>,
    ),
    resolved: &mut ResolvedInitialState,
    lora_binding: &crate::lora::LoraTurnBinding,
    prefill_start: Instant,
) -> Result<(u32, usize), FinishReason> {
    let reused_len = resolved.reused_len;
    let prompt_count = match u32::try_from(prompt_tokens.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let stats_hz = env.stats_hz();
    let stats_interval = (stats_hz > 0).then(|| Duration::from_secs_f64(1.0 / f64::from(stats_hz)));
    let (_, turn_chunk_policy) = compute_prefill_chunk_policy(env.engine(), task);
    let unprefilled_tokens = prompt_tokens.len().saturating_sub(reused_len);
    let interleave_chunks = env.can_interleave_chunks(&turn_chunk_policy, unprefilled_tokens);
    let mut tracker = PrefillProgressTracker {
        session_id: resolved.session_id.clone(),
        base_processed: reused_len,
        total_tokens: prompt_count,
        prefill_start,
        last_stats_emit: Instant::now(),
        stats_interval,
        chunks_executed: 0,
        interleave_chunks,
    };

    let is_streaming_pool = !env.engine().is_fully_resident() && env.engine().slot_pool.is_some();
    let configured_anchors = env.options().prefix_cache.max_anchors_per_session;
    let persist_session = crate::worker::prepare::EphemeralPrefixPolicy::for_request(
        task.req.session_id.as_ref(),
        task.req.mode,
    )
    .persist_session;
    let is_ephemeral = task.req.mode == SessionExecutionMode::Anonymous || !persist_session;
    let max_anchors = if is_ephemeral || is_streaming_pool {
        0
    } else if !resolved.session.force_cpu
        && (configured_anchors == 0 || configured_anchors == DEFAULT_LEGACY_ANCHOR_CAP)
    {
        flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY
    } else {
        configured_anchors
    };
    let boundary_indices = if max_anchors > 0 && !task.req.messages.is_empty() {
        message_boundaries
    } else {
        Vec::new()
    };
    let reg_id = env.registry_id();
    let mut ctx_checkpoints = if is_ephemeral {
        Vec::new()
    } else {
        crate::checkpoint::take_scoped_session_ctx_checkpoints(
            reg_id,
            &task.req.scope,
            &resolved.session_id,
        )
    };

    if let Some(plan) = multimodal_plan {
        if let Err(rt_err) = crate::worker::chat_conv::prefill_multimodal_prompt_plan(
            env.engine(),
            plan,
            &mut resolved.session,
            &mut resolved.logits,
        ) {
            if !is_ephemeral {
                crate::checkpoint::store_scoped_session_ctx_checkpoints(
                    reg_id,
                    &task.req.scope,
                    &resolved.session_id,
                    ctx_checkpoints,
                );
            }
            emit_failed_error(task.event_tx, rt_err);
            return Err(FinishReason::Error);
        }
        resolved.reused_len = 0;
        resolved.existing_anchors.clear();
        ctx_checkpoints.clear();
        let expanded_tokens = resolved.session.token_history.clone();
        PREFILL_TOKENS_EXECUTED_COUNT.fetch_add(expanded_tokens.len() as u64, Ordering::Release);
        let expanded_count = match u32::try_from(expanded_tokens.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        emit_cached_prefill_progress(task.event_tx, expanded_count, prefill_start.elapsed());
        persist_turn_pregen_checkpoints(
            env,
            task,
            &expanded_tokens,
            is_ephemeral,
            resolved,
            ctx_checkpoints,
        )?;
        return Ok((1, 0));
    }

    let (mut total_chunks_processed, current_offset) = match prefill_message_boundary_slices(
        env,
        command_rx.as_deref_mut(),
        task,
        (prompt_tokens, &boundary_indices, max_anchors),
        resolved,
        lora_binding,
        &mut tracker,
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            if !is_ephemeral {
                crate::checkpoint::store_scoped_session_ctx_checkpoints(
                    reg_id,
                    &task.req.scope,
                    &resolved.session_id,
                    ctx_checkpoints,
                );
            }
            return Err(reason);
        }
    };

    let remaining_tokens = prompt_tokens.get(current_offset..).unwrap_or(&[]);
    let final_chunks = match prefill_slice_cancellable(
        env,
        command_rx.as_deref_mut(),
        PrefillSliceRequest {
            full_prompt_tokens: prompt_tokens,
            tokens: remaining_tokens,
            has_more_turn_tokens_after_slice: false,
            session: &mut resolved.session,
            logits: &mut resolved.logits,
            lora_binding,
        },
        task,
        &mut tracker,
    ) {
        Ok(c) => c,
        Err(reason) => {
            if !is_ephemeral {
                crate::checkpoint::store_scoped_session_ctx_checkpoints(
                    reg_id,
                    &task.req.scope,
                    &resolved.session_id,
                    ctx_checkpoints,
                );
            }
            return Err(reason);
        }
    };
    total_chunks_processed = total_chunks_processed.saturating_add(final_chunks);

    let recovery_chunks = recover_uniform_prefill_logits(
        env,
        command_rx,
        task,
        prompt_tokens,
        resolved,
        &mut ctx_checkpoints,
        (lora_binding, &mut tracker),
    )?;
    total_chunks_processed = total_chunks_processed.saturating_add(recovery_chunks);

    persist_turn_pregen_checkpoints(
        env,
        task,
        prompt_tokens,
        is_ephemeral,
        resolved,
        ctx_checkpoints,
    )?;
    if remaining_tokens.is_empty() && boundary_indices.is_empty() {
        emit_cached_prefill_progress(task.event_tx, prompt_count, prefill_start.elapsed());
    }
    let effective_boundaries = (total_chunks_processed as usize)
        .saturating_sub(1)
        .max(boundary_indices.len());
    Ok((tracker.chunks_executed, effective_boundaries))
}

struct TurnTimingTelemetry {
    prepare_dur: Duration,
    lookup_dur: Duration,
    restore_dur: Duration,
    reuse_outcome: ReuseOutcome,
    prefill_start: Instant,
    prefill_compiles_before: u64,
    prefill_host_syncs_before: u64,
    chunks_executed: u32,
    effective_chunk_boundaries: usize,
}

fn finalize_prepared_turn_breakdown(
    env: &mut PrefillEnv<'_, '_>,
    task: &GenerationTask<'_>,
    prompt_tokens: Vec<u32>,
    resolved: ResolvedInitialState,
    prior_snapshot: Option<(SessionState, Vec<f32>, Vec<AnchorSnapshot>)>,
    prior_gpu_meta: Option<(usize, Vec<f32>, Vec<AnchorSnapshot>)>,
    timing: TurnTimingTelemetry,
) -> Option<PreparedSlicedTurn> {
    let reused_len = resolved.reused_len;
    let (initial_prior_snapshot, prior_gpu_meta) = if reused_len == 0 {
        (None, None)
    } else {
        (prior_snapshot, prior_gpu_meta)
    };
    let ttft = timing.prefill_start.elapsed();
    let (mount_dur, warm_up_wait_dur) = crate::worker::breakdown::take_pending_mount_and_warm_up();
    let first_sample_dur = env.with_ctx(|ctx| {
        ctx.stats.record_prefill(prompt_tokens.len(), ttft);
        crate::worker::breakdown::measure_first_sample(&resolved.logits)
    });
    let params = BreakdownParams {
        mount_dur,
        warm_up_wait_dur,
        prepare_dur: timing.prepare_dur,
        lookup_dur: timing.lookup_dur,
        restore_dur: timing.restore_dur,
        ttft,
        first_sample_dur,
        reuse_outcome: timing.reuse_outcome,
        prompt_len: prompt_tokens.len(),
        reused_len,
        chunks_count: timing.chunks_executed as usize,
        prefill_compiles_before: timing.prefill_compiles_before,
        prefill_host_syncs_before: timing.prefill_host_syncs_before,
    };
    if !emit_prefill_and_breakdown_events(task, timing.effective_chunk_boundaries, params) {
        let prompt_len = prompt_tokens.len();
        env.with_ctx(|ctx| {
            abort_prefill_on_error(
                ctx,
                task,
                FinishReason::Cancelled,
                prompt_len,
                resolved,
                initial_prior_snapshot,
                prior_gpu_meta,
            );
        });
        return None;
    }
    Some(PreparedSlicedTurn {
        prompt_tokens,
        session: resolved.session,
        logits: resolved.logits,
        session_id: resolved.session_id,
        anchors: resolved.existing_anchors,
        reused_len,
        fp: resolved.fingerprint,
        prior_snapshot: initial_prior_snapshot,
        prior_gpu_meta,
    })
}

pub(super) fn prepare_turn_with_env(
    env: &mut PrefillEnv<'_, '_>,
    mut command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
) -> Option<PreparedSlicedTurn> {
    if let Some(rx) = command_rx.as_deref_mut()
        && prune_cancelled_prefill_queue_raw(env.in_flight(), env.stats(), rx) > 0
    {
        tracing::trace!("pruned cancelled prefill queue items at turn prepare");
    }
    if task.cancel_token.load(Ordering::Acquire) {
        PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
        env.with_ctx(|ctx| ctx.finish_in_flight());
        emit_cancelled_done(task.event_tx);
        return None;
    }

    let prepare_start = Instant::now();
    let rendered_prompt = match env.with_ctx(|ctx| {
        render_prompt_once_with_cache(ctx.engine, ctx.cached_base_template, task.req)
    }) {
        Ok(rendered) => rendered,
        Err(err) => {
            env.with_ctx(|ctx| ctx.finish_in_flight());
            emit_failed_error(task.event_tx, RuntimeError::InvalidRequest(err));
            return None;
        }
    };
    let prompt_tokens = rendered_prompt.tokens;
    let multimodal_plan = rendered_prompt.multimodal_plan;
    if let Some(ref plan) = multimodal_plan
        && let Err(rt_err) =
            crate::worker::chat_conv::validate_multimodal_plan_for_model(&env.engine().model, plan)
    {
        env.with_ctx(|ctx| ctx.finish_in_flight());
        emit_failed_error(task.event_tx, rt_err);
        return None;
    }
    let prepare_dur = prepare_start.elapsed().max(Duration::from_nanos(1));

    if task.cancel_token.load(Ordering::Acquire) {
        PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
        env.with_ctx(|ctx| ctx.finish_in_flight());
        emit_cancelled_done(task.event_tx);
        return None;
    }

    let lora_binding = match env
        .lora_manager()
        .bind_for_request(&env.engine().model, task.req.lora_adapters.as_deref())
    {
        Ok(binding) => binding,
        Err(err) => {
            env.with_ctx(|ctx| ctx.finish_in_flight());
            emit_failed_error(task.event_tx, RuntimeError::InvalidRequest(err.to_string()));
            return None;
        }
    };

    let resolved_res = env.with_ctx(|ctx| {
        resolve_initial_session_state(
            ctx,
            task.req,
            task.turn_id,
            &prompt_tokens,
            &rendered_prompt.message_boundaries,
        )
    });
    let resolved_with_metrics = match resolved_res {
        Ok(res) => res,
        Err(err) => {
            env.with_ctx(|ctx| ctx.finish_in_flight());
            let rt_err = match err {
                flm_common::Error::Config(msg) | flm_common::Error::InvalidShape(msg) => {
                    RuntimeError::InvalidRequest(msg)
                }
                other => RuntimeError::from(other),
            };
            emit_failed_error(task.event_tx, rt_err);
            return None;
        }
    };
    let mut resolved = resolved_with_metrics.state;
    let moe_strategy = env.options().moe_prefetch_strategy;
    if let Some(coord) = resolved.session.coordinator_mut() {
        coord.set_strategy(moe_strategy);
    }
    let reused_len = resolved.reused_len;
    let is_gpu_session = !resolved.session.force_cpu
        && !env.engine().force_cpu
        && crate::backend::resolve_engine_execution_path(env.engine())
            != flm_agent::ExecutionPath::CpuReference;

    let had_prior_state = (reused_len > 0 || resolved.session.step > 0) && !is_gpu_session;
    let initial_prior_snapshot = if had_prior_state {
        match resolved.session.try_snapshot_mut() {
            Ok(snap) => Some((
                snap,
                resolved.logits.clone(),
                resolved.existing_anchors.clone(),
            )),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    session_id = %resolved.session_id,
                    "Failed to capture initial prior snapshot; skipping stale rollback state"
                );
                None
            }
        }
    } else {
        None
    };
    let prior_gpu_meta = capture_prior_gpu_rollback_meta(
        &mut resolved.session,
        reused_len,
        &resolved.logits,
        &resolved.existing_anchors,
    );

    env.with_ctx(|ctx| {
        crate::worker::prepare::demote_other_hot_sessions_for(ctx, task.req, &resolved.session_id);
    });

    let prefill_start = Instant::now();
    let prefill_compiles_before = gpu_compute::device::pipeline_compiles_total();
    let prefill_host_syncs_before = flm_engine::prefill_host_syncs_total();
    let prompt_count = match u32::try_from(prompt_tokens.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let cached_count = match u32::try_from(reused_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    if let Err(send_err) = task
        .event_tx
        .try_send(TokenEvent::prefill_started(prompt_count, cached_count))
    {
        tracing::trace!(error = %send_err, "Client channel full or closed on PrefillStarted");
    }

    let (chunks_executed, effective_chunk_boundaries) = match execute_turn_prefill_phases(
        env,
        command_rx,
        task,
        (
            &prompt_tokens,
            rendered_prompt.message_boundaries,
            multimodal_plan.as_ref(),
        ),
        &mut resolved,
        &lora_binding,
        prefill_start,
    ) {
        Ok(res) => res,
        Err(reason) => {
            let prompt_len = prompt_tokens.len();
            env.with_ctx(|ctx| {
                abort_prefill_on_error(
                    ctx,
                    task,
                    reason,
                    prompt_len,
                    resolved,
                    initial_prior_snapshot,
                    prior_gpu_meta,
                );
            });
            return None;
        }
    };

    let final_prompt_tokens = if multimodal_plan.is_some() {
        resolved.session.token_history.clone()
    } else {
        prompt_tokens
    };

    finalize_prepared_turn_breakdown(
        env,
        task,
        final_prompt_tokens,
        resolved,
        initial_prior_snapshot,
        prior_gpu_meta,
        TurnTimingTelemetry {
            prepare_dur,
            lookup_dur: resolved_with_metrics.prefix_lookup_dur,
            restore_dur: resolved_with_metrics.restore_dur,
            reuse_outcome: resolved_with_metrics.reuse_outcome,
            prefill_start,
            prefill_compiles_before,
            prefill_host_syncs_before,
            chunks_executed,
            effective_chunk_boundaries,
        },
    )
}

pub(crate) fn prepare_turn_cancellable(
    ctx: &mut WorkerContext<'_>,
    command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
) -> Option<PreparedSlicedTurn> {
    let mut env = PrefillEnv::Context(ctx);
    prepare_turn_with_env(&mut env, command_rx, task)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_prefill_sub_chunk_len_clamps_persistent_cpu_sessions() {
        let configured = 2048usize;
        assert_eq!(
            resolve_prefill_sub_chunk_len(
                configured,
                SessionPersistenceKind::Persistent,
                PrefillBackendKind::Cpu,
                ExpertPoolMode::Resident,
            ),
            MAX_CANCELLATION_CHUNK_TOKENS,
            "persistent CPU session must clamp 2048 to MAX_CANCELLATION_CHUNK_TOKENS (256)"
        );
        assert_eq!(
            resolve_prefill_sub_chunk_len(
                configured,
                SessionPersistenceKind::Persistent,
                PrefillBackendKind::Accelerated,
                ExpertPoolMode::Resident,
            ),
            configured,
            "persistent resident accelerated session must keep 2048"
        );
        assert_eq!(
            resolve_prefill_sub_chunk_len(
                configured,
                SessionPersistenceKind::Persistent,
                PrefillBackendKind::Accelerated,
                ExpertPoolMode::Streaming,
            ),
            MAX_STREAMING_PREFILL_CHUNK_TOKENS,
            "persistent streaming accelerated session must clamp 2048 to MAX_STREAMING_PREFILL_CHUNK_TOKENS (1024)"
        );
        assert_eq!(
            resolve_prefill_sub_chunk_len(
                configured,
                SessionPersistenceKind::Anonymous,
                PrefillBackendKind::Accelerated,
                ExpertPoolMode::Resident,
            ),
            MAX_CANCELLATION_CHUNK_TOKENS,
            "anonymous session must clamp 2048 to MAX_CANCELLATION_CHUNK_TOKENS (256)"
        );
    }
}
