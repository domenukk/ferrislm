//! TTFT breakdown telemetry construction helper (`L153.A.1`, `L153.F.1`).

#![forbid(unsafe_code)]

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use crate::types::{ReuseOutcome, TtftBreakdown};

static PENDING_MOUNT_NS: AtomicU64 = AtomicU64::new(0);
static PENDING_WARM_UP_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Record pending cold-mount and warm-up wait durations to attribute to the next in-flight turn (`L153.F.1`).
pub fn record_pending_mount_and_warm_up(mount: Duration, warm_up_wait: Duration) {
    let mount_ns = match u64::try_from(mount.as_nanos()) {
        Ok(ns) => ns,
        Err(err) => {
            tracing::warn!(error = %err, "mount duration in nanos exceeds u64 limit");
            u64::MAX
        }
    };
    let warm_ns = match u64::try_from(warm_up_wait.as_nanos()) {
        Ok(ns) => ns,
        Err(err) => {
            tracing::warn!(error = %err, "warm-up duration in nanos exceeds u64 limit");
            u64::MAX
        }
    };
    PENDING_MOUNT_NS.store(mount_ns, Ordering::Release);
    PENDING_WARM_UP_WAIT_NS.store(warm_ns, Ordering::Release);
}

/// Take any pending cold-mount and warm-up wait durations recorded for the current turn (`L153.F.1`).
#[must_use]
pub fn take_pending_mount_and_warm_up() -> (Duration, Duration) {
    let mount_ns = PENDING_MOUNT_NS.swap(0, Ordering::AcqRel);
    let warm_ns = PENDING_WARM_UP_WAIT_NS.swap(0, Ordering::AcqRel);
    (
        Duration::from_nanos(mount_ns),
        Duration::from_nanos(warm_ns),
    )
}

/// Run the initial first-token sample probe on the prepared prefill logits, returning elapsed
/// `first_sample` duration (`L153.F.1`).
///
/// Active `LoRA` / `aLoRA` layer and `lm_head` low-rank deltas are already evaluated into `logits`
/// during prefill (`L179.A`).
pub(crate) fn measure_first_sample(logits: &[f32]) -> Duration {
    let sample_start = Instant::now();
    if !logits.is_empty() {
        match flm_engine::sample_greedy(logits) {
            Ok(token) => {
                std::hint::black_box(token);
            }
            Err(sample_err) => {
                tracing::warn!(%sample_err, "sample_greedy probe failed in measure_first_sample");
            }
        }
    }
    sample_start.elapsed().max(Duration::from_nanos(1))
}

/// Parameters for constructing a [`TtftBreakdown`] across all worker prefill paths (`L153.F.1`).
#[derive(Debug, Clone)]
pub(crate) struct BreakdownParams {
    pub(crate) mount_dur: Duration,
    pub(crate) warm_up_wait_dur: Duration,
    pub(crate) prepare_dur: Duration,
    pub(crate) lookup_dur: Duration,
    pub(crate) restore_dur: Duration,
    pub(crate) ttft: Duration,
    pub(crate) first_sample_dur: Duration,
    pub(crate) reuse_outcome: ReuseOutcome,
    pub(crate) prompt_len: usize,
    pub(crate) reused_len: usize,
    pub(crate) chunks_count: usize,
    pub(crate) prefill_compiles_before: u64,
    pub(crate) prefill_host_syncs_before: u64,
}

/// Log the process-wide positional-read weight I/O accumulated since the previous phase summary
/// (`L170.B.1`). Silent when no checkpoint is streamed through `FilePreadSource`.
pub(crate) fn log_streamed_weight_io(phase: &'static str, tokens: usize, wall: Option<Duration>) {
    let io = flm_safetensors::take_pread_io_delta();
    if io.is_empty() {
        return;
    }
    tracing::info!(
        phase,
        tokens,
        wall_ms = wall.map(|d| d.as_millis()),
        cached_mib = io.cached_bytes >> 20,
        cached_thread_ms = io.cached_nanos.div_euclid(1_000_000),
        cached_mib_per_s = io.cached_mib_per_s(),
        nocache_mib = io.nocache_bytes >> 20,
        nocache_thread_ms = io.nocache_nanos.div_euclid(1_000_000),
        nocache_mib_per_s = io.nocache_mib_per_s(),
        reads = io.reads,
        "streamed weight I/O"
    );
}

pub(crate) fn construct_ttft_breakdown(params: BreakdownParams) -> TtftBreakdown {
    log_streamed_weight_io(
        "prefill",
        params.prompt_len.saturating_sub(params.reused_len),
        Some(params.ttft),
    );
    let prompt_count = match u32::try_from(params.prompt_len) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "prompt token count exceeds u32::MAX; saturating");
            u32::MAX
        }
    };
    let reused_count = match u32::try_from(params.reused_len) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "reused token count exceeds u32::MAX; saturating");
            u32::MAX
        }
    };
    let chunks_u32 = match u32::try_from(params.chunks_count) {
        Ok(c) => c.max(1),
        Err(err) => {
            tracing::warn!(error = %err, "prefill chunks count exceeds u32::MAX; saturating");
            1
        }
    };
    let prefill_compiles_delta = match u32::try_from(
        gpu_compute::device::pipeline_compiles_total()
            .saturating_sub(params.prefill_compiles_before),
    ) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "pipeline compiles delta exceeds u32::MAX; saturating");
            u32::MAX
        }
    };
    let prefill_host_syncs_delta = match u32::try_from(
        flm_engine::prefill_host_syncs_total().saturating_sub(params.prefill_host_syncs_before),
    ) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "host syncs delta exceeds u32::MAX; saturating");
            u32::MAX
        }
    };

    TtftBreakdown {
        mount: params.mount_dur,
        warm_up_wait: params.warm_up_wait_dur,
        prepare: params.prepare_dur,
        prefix_lookup: params.lookup_dur,
        restore: params.restore_dur,
        prefill: params.ttft,
        first_sample: params.first_sample_dur,
        prompt_tokens: prompt_count,
        reused_tokens: reused_count,
        reuse_outcome: params.reuse_outcome,
        pipeline_compiles: prefill_compiles_delta,
        host_syncs: prefill_host_syncs_delta,
        prefill_chunks: chunks_u32,
    }
}

pub(super) fn saturate_u32(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "token count exceeds u32::MAX; saturating");
            u32::MAX
        }
    }
}

pub(super) fn emit_prefill_event(
    stats: &crate::stats::StatsCollector,
    prompt_len: usize,
    reused_len: usize,
    ttft: Duration,
    event_tx: &tokio::sync::mpsc::Sender<crate::types::TokenEvent>,
    breakdown: Option<TtftBreakdown>,
) -> bool {
    let count = saturate_u32(prompt_len);
    let reused_count = saturate_u32(reused_len);
    stats.record_prefill(prompt_len, ttft);

    let prefill_event =
        crate::types::TokenEvent::prefilled(flm_agent::TokenCount::new(count), reused_count, ttft);
    if !super::decode::send_event_bounded(event_tx, prefill_event, None) {
        return false;
    }
    if let Some(b) = breakdown {
        let b_event = crate::types::TokenEvent::ttft_breakdown(b);
        if !super::decode::send_event_bounded(event_tx, b_event, None) {
            return false;
        }
    }
    true
}

pub(super) fn resolve_max_anchors(
    ctx: &super::types::WorkerContext<'_>,
    mode: crate::types::SessionExecutionMode,
    is_gpu: bool,
) -> usize {
    if mode == crate::types::SessionExecutionMode::Anonymous {
        0
    } else if is_gpu {
        if ctx.options.prefix_cache.max_anchors_per_session > 0
            && ctx.options.prefix_cache.max_anchors_per_session != 4
        {
            ctx.options.prefix_cache.max_anchors_per_session
        } else {
            flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY
        }
    } else {
        ctx.options.prefix_cache.max_anchors_per_session
    }
}

pub(super) fn resolve_effective_boundary_indices(
    ctx: &super::types::WorkerContext<'_>,
    req: &crate::types::GenerateRequest,
    precomputed_boundaries: &[usize],
    max_anchors: usize,
    reused_len: usize,
) -> Vec<usize> {
    let mut boundary_indices = if max_anchors > 0 && !req.messages.is_empty() {
        precomputed_boundaries.to_vec()
    } else {
        Vec::new()
    };
    if !ctx.engine.is_fully_resident() && ctx.engine.slot_pool.is_some() {
        if reused_len > 0 {
            boundary_indices.clear();
        } else if req
            .messages
            .first()
            .is_some_and(|m| m.role == flm_agent::Role::System)
        {
            boundary_indices.truncate(1);
        } else {
            boundary_indices.clear();
        }
    }
    boundary_indices
}

pub(super) fn capture_pregen_anchor_and_ckpt(
    session: &mut flm_engine::SessionState,
    logits: &[f32],
    anchors: &mut Vec<crate::session::AnchorSnapshot>,
    ctx_checkpoints: &mut Vec<crate::checkpoint::ContextCheckpoint>,
) {
    let mut used_device_anchor = false;
    let pregen_anchor = if session.gpu_state.is_some() {
        match session.capture_device_anchor(logits) {
            Ok(slot_idx) => {
                used_device_anchor = true;
                anchors.retain(|a| a.device_slot != Some(slot_idx));
                crate::session::AnchorSnapshot::new_device(
                    session.token_history.clone(),
                    slot_idx,
                    logits.to_vec(),
                    session,
                )
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to capture pregen device anchor; falling back to host");
                match session.try_snapshot_mut() {
                    Ok(snap) => crate::session::AnchorSnapshot::new_hot(snap, logits.to_vec()),
                    Err(sync_err) => {
                        tracing::warn!(
                            error = %sync_err,
                            "Skipping pregen host anchor because device sync failed"
                        );
                        return;
                    }
                }
            }
        }
    } else {
        match session.try_snapshot_mut() {
            Ok(snap) => crate::session::AnchorSnapshot::new_hot(snap, logits.to_vec()),
            Err(sync_err) => {
                tracing::warn!(
                    error = %sync_err,
                    "Skipping pregen host anchor because snapshot failed"
                );
                return;
            }
        }
    };
    let max_anchors = flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY.max(1);
    while anchors.len() >= max_anchors {
        anchors.remove(0);
    }
    anchors.push(pregen_anchor);
    if !used_device_anchor {
        let mut pregen_ckpt = crate::checkpoint::ContextCheckpoint::capture(session, logits);
        pregen_ckpt.clear_attention_kv();
        while ctx_checkpoints.len() >= crate::checkpoint::MAX_IN_MEMORY_CTX_CHECKPOINTS {
            ctx_checkpoints.remove(0);
        }
        ctx_checkpoints.push(pregen_ckpt);
    }
}

pub(super) struct PreparedPrefillTelemetry<'a> {
    pub(super) prefill_start: Instant,
    pub(super) prepare_dur: Duration,
    pub(super) lookup_dur: Duration,
    pub(super) restore_dur: Duration,
    pub(super) reuse_outcome: ReuseOutcome,
    pub(super) prompt_len: usize,
    pub(super) reused_len: usize,
    pub(super) boundary_indices: &'a [usize],
    pub(super) prefill_compiles_before: u64,
    pub(super) prefill_host_syncs_before: u64,
}

pub(super) fn emit_prepared_prefill_breakdown(
    ctx: &super::types::WorkerContext<'_>,
    telemetry: PreparedPrefillTelemetry<'_>,
    logits: &[f32],
    event_tx: &tokio::sync::mpsc::Sender<crate::types::TokenEvent>,
) -> bool {
    let ttft = telemetry.prefill_start.elapsed();
    let calculated_chunks = if telemetry.boundary_indices.is_empty() {
        let chunk_len = ctx.engine.prefill_chunk_size.get();
        telemetry.prompt_len.div_ceil(chunk_len).max(1)
    } else {
        telemetry.boundary_indices.len().saturating_add(1)
    };
    let (mount_dur, warm_up_wait_dur) = take_pending_mount_and_warm_up();
    let first_sample_dur = measure_first_sample(logits);
    let breakdown = construct_ttft_breakdown(BreakdownParams {
        mount_dur,
        warm_up_wait_dur,
        prepare_dur: telemetry.prepare_dur,
        lookup_dur: telemetry.lookup_dur,
        restore_dur: telemetry.restore_dur,
        ttft,
        first_sample_dur,
        reuse_outcome: telemetry.reuse_outcome,
        prompt_len: telemetry.prompt_len,
        reused_len: telemetry.reused_len,
        chunks_count: calculated_chunks,
        prefill_compiles_before: telemetry.prefill_compiles_before,
        prefill_host_syncs_before: telemetry.prefill_host_syncs_before,
    });
    emit_prefill_event(
        ctx.stats,
        telemetry.prompt_len,
        telemetry.reused_len,
        ttft,
        event_tx,
        Some(breakdown),
    )
}

pub(super) struct PrepareAbortSpec<'a> {
    pub(super) scope: &'a crate::types::PrincipalScope,
    pub(super) session_id: &'a crate::types::SessionId,
    pub(super) fp: crate::prefix_cache::ConfigFingerprint,
    pub(super) session: flm_engine::SessionState,
    pub(super) ctx_checkpoints: Vec<crate::checkpoint::ContextCheckpoint>,
    pub(super) prior: (
        Option<super::types::PriorSessionSnapshot>,
        Option<super::types::PriorGpuRollbackMeta>,
    ),
    pub(super) event_tx: &'a tokio::sync::mpsc::Sender<crate::types::TokenEvent>,
    pub(super) emit_cancel_done: bool,
}

pub(super) fn rollback_cancelled_prepare(
    ctx: &mut super::types::WorkerContext<'_>,
    scope: &crate::types::PrincipalScope,
    session_id: &crate::types::SessionId,
    fp: crate::prefix_cache::ConfigFingerprint,
    mut session: flm_engine::SessionState,
    ctx_checkpoints: Vec<crate::checkpoint::ContextCheckpoint>,
    (prior_snap, prior_gpu_meta): (
        Option<super::types::PriorSessionSnapshot>,
        Option<super::types::PriorGpuRollbackMeta>,
    ),
) {
    crate::checkpoint::store_scoped_session_ctx_checkpoints(
        ctx.session_registry.registry_id(),
        scope,
        session_id,
        ctx_checkpoints,
    );
    if ctx.engine.model.context.is_lost() {
        flm_engine::prefill::chunked::release_session_slot_pins(&mut session);
    } else {
        super::slice::restore_cancelled_gpu_or_cpu_session(
            ctx.session_registry,
            ctx.stats,
            super::slice::CancelledSessionRollback {
                session_id,
                scope: scope.clone(),
                fp,
                session,
                prior_snapshot: prior_snap,
                prior_gpu_meta,
            },
        );
    }
}

pub(super) fn abort_prepare_and_finish_in_flight(
    ctx: &mut super::types::WorkerContext<'_>,
    spec: PrepareAbortSpec<'_>,
) {
    rollback_cancelled_prepare(
        ctx,
        spec.scope,
        spec.session_id,
        spec.fp,
        spec.session,
        spec.ctx_checkpoints,
        spec.prior,
    );
    ctx.finish_in_flight();
    if spec.emit_cancel_done {
        super::decode::emit_cancelled_done(spec.event_tx);
    }
}

pub(super) fn persist_prepared_anchors_and_checkpoints(
    ctx: &super::types::WorkerContext<'_>,
    (mode, _max_anchors, remaining_tokens_len): (crate::types::SessionExecutionMode, usize, usize),
    (prompt_tokens, scope, session_id, fp): (
        &Vec<u32>,
        &crate::types::PrincipalScope,
        &crate::types::SessionId,
        crate::prefix_cache::ConfigFingerprint,
    ),
    (session, logits, anchors): (
        &mut flm_engine::SessionState,
        &[f32],
        &mut Vec<crate::session::AnchorSnapshot>,
    ),
    mut ctx_checkpoints: Vec<crate::checkpoint::ContextCheckpoint>,
    event_tx: &tokio::sync::mpsc::Sender<crate::types::TokenEvent>,
) -> bool {
    session.token_history.clone_from(prompt_tokens);
    if mode != crate::types::SessionExecutionMode::Anonymous && !prompt_tokens.is_empty() {
        capture_pregen_anchor_and_ckpt(session, logits, anchors, &mut ctx_checkpoints);
    }
    if ctx.options.prefix_cache.ctx_checkpoints > 0
        && mode != crate::types::SessionExecutionMode::Anonymous
        && remaining_tokens_len > 0
    {
        if let Err(err) = session.sync_device_to_host_if_dirty() {
            tracing::warn!(
                error = %err,
                session_id = %session_id,
                "Failed to sync dirty device state before push_context_checkpoint"
            );
        }
        crate::checkpoint::push_context_checkpoint(
            &mut ctx_checkpoints,
            ctx.options.prefix_cache.ctx_checkpoints,
            session,
            logits,
        );
    }
    if mode != crate::types::SessionExecutionMode::Anonymous {
        let reg_id = ctx.session_registry.registry_id();
        if let Err(err) = crate::checkpoint::persist_pregen_anchor_to_disk(
            ctx.session_registry.spill_store(),
            fp,
            session,
            logits,
            session_id,
            &mut ctx_checkpoints,
        ) {
            crate::checkpoint::store_scoped_session_ctx_checkpoints(
                reg_id,
                scope,
                session_id,
                ctx_checkpoints,
            );
            super::decode::emit_failed_error(event_tx, crate::error::RuntimeError::from(err));
            return false;
        }
        crate::checkpoint::store_scoped_session_ctx_checkpoints(
            reg_id,
            scope,
            session_id,
            ctx_checkpoints,
        );
    }
    true
}

pub(super) struct FinalizePreparedSessionArgs<'a> {
    pub(super) mode: crate::types::SessionExecutionMode,
    pub(super) scope: &'a crate::types::PrincipalScope,
    pub(super) max_anchors: usize,
    pub(super) remaining_tokens_len: usize,
    pub(super) prompt_tokens: &'a Vec<u32>,
    pub(super) event_tx: &'a tokio::sync::mpsc::Sender<crate::types::TokenEvent>,
    pub(super) telemetry: PreparedPrefillTelemetry<'a>,
    pub(super) outcome: super::types::PreparedSessionOutcome,
    pub(super) ctx_checkpoints: Vec<crate::checkpoint::ContextCheckpoint>,
}

pub(super) fn finalize_prepared_session(
    ctx: &mut super::types::WorkerContext<'_>,
    mut args: FinalizePreparedSessionArgs<'_>,
) -> Option<super::types::PreparedSessionOutcome> {
    let reg_id = ctx.session_registry.registry_id();
    let persisted_ok = persist_prepared_anchors_and_checkpoints(
        ctx,
        (args.mode, args.max_anchors, args.remaining_tokens_len),
        (
            args.prompt_tokens,
            args.scope,
            &args.outcome.session_id,
            args.outcome.fp,
        ),
        (
            &mut args.outcome.session,
            &args.outcome.logits,
            &mut args.outcome.anchors,
        ),
        args.ctx_checkpoints,
        args.event_tx,
    );
    let breakdown_ok = persisted_ok
        && emit_prepared_prefill_breakdown(
            ctx,
            args.telemetry,
            &args.outcome.logits,
            args.event_tx,
        );
    if !breakdown_ok {
        let saved_ckpts = if args.mode == crate::types::SessionExecutionMode::Anonymous {
            Vec::new()
        } else {
            crate::checkpoint::take_scoped_session_ctx_checkpoints(
                reg_id,
                args.scope,
                &args.outcome.session_id,
            )
        };
        abort_prepare_and_finish_in_flight(
            ctx,
            PrepareAbortSpec {
                scope: args.scope,
                session_id: &args.outcome.session_id,
                fp: args.outcome.fp,
                session: args.outcome.session,
                ctx_checkpoints: saved_ckpts,
                prior: (args.outcome.prior_snapshot, args.outcome.prior_gpu_meta),
                event_tx: args.event_tx,
                emit_cancel_done: persisted_ok,
            },
        );
        return None;
    }
    Some(args.outcome)
}
