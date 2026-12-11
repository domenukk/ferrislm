//! Resilient SSE retry backoff, quota classification, and stream flush loop.

#[cfg(not(target_arch = "wasm32"))]
use super::wait_for_abort;
use super::{
    Arc, AtomicBool, AttemptContext, ChatError, Duration, EventDeliverySink,
    FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS, FirstSignalSlot, LiveStreamLaunchSpec, LoopClock,
    Mutex, Ordering, RemoteBackendTelemetry, RemoteConnectionState, RemoteErrorClassification,
    ResumedAttemptSpec, ResumptionState, SinglePassSseFrameProcessor, StreamLoopParams, TokenEvent,
    VecDeque, classify_remote_error, execute_single_sse_attempt, prepare_resumed_attempt_request,
    send_first_signal, send_token_event_async,
};

struct RetryDecisionParams<'a> {
    spec: &'a LiveStreamLaunchSpec,
    is_flm_serve: bool,
    fast_local_failover_available: bool,
    first_signal: &'a FirstSignalSlot,
    event_sink: &'a EventDeliverySink,
    aborted: &'a Arc<AtomicBool>,
    abort_notify: &'a Arc<tokio::sync::Notify>,
    stream_finished: &'a Arc<AtomicBool>,
    yielded_tokens_count: u32,
    elapsed_ms: u64,
}

async fn schedule_retry_delay_or_fail(
    attempt: &mut u32,
    prev_delay_ms: &mut u64,
    retry_after_ms: Option<u64>,
    reason: String,
    params: &RetryDecisionParams<'_>,
) -> bool {
    if !params.is_flm_serve && params.yielded_tokens_count > 0 {
        let interrupted_msg = format!(
            "Mid-stream connection interrupted after {} tokens on stateless cloud provider (retry the turn to regenerate cleanly): {reason}",
            params.yielded_tokens_count
        );
        params
            .spec
            .telemetry
            .transition(RemoteConnectionState::Offline {
                reason: interrupted_msg.clone(),
            });
        signal_or_emit_error_async(
            params.first_signal,
            params.event_sink,
            params.aborted,
            params.abort_notify,
            params.stream_finished,
            interrupted_msg,
        )
        .await;
        return false;
    }

    if params.fast_local_failover_available
        && params.yielded_tokens_count == 0
        && let Some(ra_ms) = retry_after_ms
        && ra_ms > FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS
    {
        let fast_fb_reason = format!(
            "Offline: fast local failover triggered because Retry-After ({ra_ms} ms) exceeds {FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS} ms threshold: {reason}"
        );
        params.spec.telemetry.transition_with_reason(
            RemoteConnectionState::RateLimited {
                retry_after_ms: Some(ra_ms),
                attempt: attempt.saturating_add(1),
            },
            Some(fast_fb_reason.clone()),
        );
        signal_or_emit_error_async(
            params.first_signal,
            params.event_sink,
            params.aborted,
            params.abort_notify,
            params.stream_finished,
            fast_fb_reason,
        )
        .await;
        return false;
    }

    let next_attempt = attempt.saturating_add(1);
    let seed = params
        .elapsed_ms
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(u64::from(next_attempt));
    let Some(delay_ms) = params.spec.policy.compute_next_delay_ms(
        *attempt,
        *prev_delay_ms,
        params.elapsed_ms,
        retry_after_ms,
        seed,
    ) else {
        let offline_reason = format!(
            "Offline: retry budget exhausted after {} attempts ({} ms / {} ms): {reason}",
            *attempt, params.elapsed_ms, params.spec.policy.max_retry_duration_ms
        );
        params
            .spec
            .telemetry
            .transition(RemoteConnectionState::Offline {
                reason: offline_reason.clone(),
            });
        signal_or_emit_error_async(
            params.first_signal,
            params.event_sink,
            params.aborted,
            params.abort_notify,
            params.stream_finished,
            offline_reason,
        )
        .await;
        return false;
    };

    *attempt = next_attempt;
    *prev_delay_ms = delay_ms;

    if retry_after_ms.is_some() && params.yielded_tokens_count == 0 {
        params.spec.telemetry.transition_with_reason(
            RemoteConnectionState::RateLimited {
                retry_after_ms,
                attempt: *attempt,
            },
            Some(reason.clone()),
        );
    }
    params.spec.telemetry.transition_with_reason(
        RemoteConnectionState::Reconnecting {
            attempt: *attempt,
            max_attempts: params.spec.policy.max_attempts,
            next_retry_in_ms: delay_ms,
            elapsed_ms: params.elapsed_ms,
            max_retry_duration_ms: params.spec.policy.max_retry_duration_ms,
        },
        Some(reason),
    );

    if delay_ms > 0 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::select! {
                biased;
                () = wait_for_abort(Arc::clone(params.aborted), Arc::clone(params.abort_notify)) => {
                    return false;
                }
                () = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            flm_agent::agent_loop::cross_platform_sleep(Duration::from_millis(delay_ms)).await;
            if params.aborted.load(Ordering::Acquire) {
                return false;
            }
        }
    }
    true
}

async fn handle_failed_sse_attempt(
    err: ChatError,
    attempt: &mut u32,
    prev_delay_ms: &mut u64,
    params: RetryDecisionParams<'_>,
) -> bool {
    let remaining_deadline_ms = params.spec.policy.remaining_deadline_ms(params.elapsed_ms);
    let err_str = err.to_string();
    let transport_snap = params.spec.transport.latest_quota_snapshot();
    let classification = classify_remote_error(
        None,
        &err_str,
        transport_snap.as_ref(),
        remaining_deadline_ms,
    );
    params
        .spec
        .telemetry
        .record_quota_snapshot(classification.quota_snapshot().clone());

    match classification {
        RemoteErrorClassification::QuotaExhausted { reason, .. } => {
            params
                .spec
                .telemetry
                .transition(RemoteConnectionState::QuotaExhausted {
                    reason: reason.clone(),
                });
            signal_or_emit_error_async(
                params.first_signal,
                params.event_sink,
                params.aborted,
                params.abort_notify,
                params.stream_finished,
                reason,
            )
            .await;
            false
        }
        RemoteErrorClassification::NonRetryable { reason, .. } => {
            params
                .spec
                .telemetry
                .transition(RemoteConnectionState::Offline {
                    reason: reason.clone(),
                });
            signal_or_emit_error_async(
                params.first_signal,
                params.event_sink,
                params.aborted,
                params.abort_notify,
                params.stream_finished,
                reason,
            )
            .await;
            false
        }
        RemoteErrorClassification::ShortHorizonRateLimit {
            retry_after_ms,
            reason,
            ..
        }
        | RemoteErrorClassification::TransientRetryable {
            retry_after_ms,
            reason,
            ..
        } => {
            schedule_retry_delay_or_fail(attempt, prev_delay_ms, retry_after_ms, reason, &params)
                .await
        }
    }
}

struct AttemptFlushRefs<'a> {
    handoff_key: &'a str,
    saw_slow_ttft: bool,
    first_signal: &'a FirstSignalSlot,
    telemetry: &'a RemoteBackendTelemetry,
    event_sink: &'a EventDeliverySink,
    aborted: &'a Arc<AtomicBool>,
    abort_notify: &'a Arc<tokio::sync::Notify>,
    stream_finished: &'a Arc<AtomicBool>,
}

async fn flush_completed_attempt(
    processor: &mut SinglePassSseFrameProcessor,
    refs: AttemptFlushRefs<'_>,
) {
    refs.stream_finished.store(true, Ordering::Release);
    let mut trailing_events = VecDeque::new();
    processor.finish(&mut trailing_events);
    let captured_meta = processor.take_provider_reasoning_meta();
    if !captured_meta.is_empty() {
        flm_agent::types::record_step_provider_meta(refs.handoff_key, captured_meta);
    }
    send_first_signal(refs.first_signal, Ok(()));
    if !refs.saw_slow_ttft {
        refs.telemetry.transition(RemoteConnectionState::Connected);
    }
    while let Some(ev) = trailing_events.pop_front() {
        send_token_event_async(refs.event_sink, ev, refs.aborted, refs.abort_notify).await;
    }
    send_token_event_async(
        refs.event_sink,
        TokenEvent::Finish,
        refs.aborted,
        refs.abort_notify,
    )
    .await;
}

pub(super) async fn run_resilient_sse_stream_loop(params: StreamLoopParams) {
    let StreamLoopParams {
        spec,
        is_flm_serve,
        fast_local_failover_available,
        handoff_key,
        original_req,
        initial_http_req,
        event_sink,
        first_signal_tx,
        aborted,
        abort_notify,
        stream_finished,
        shared_completion_id,
    } = params;
    let first_signal = Arc::new(Mutex::new(Some(first_signal_tx)));
    let mut resumption = ResumptionState::default();
    let mut attempt: u32 = 0;
    let mut prev_delay_ms: u64 = spec.policy.base_delay_ms;
    let mut saw_slow_ttft = false;
    let clock = LoopClock::now();

    spec.telemetry.transition(RemoteConnectionState::Connecting);

    while !aborted.load(Ordering::Acquire) {
        if attempt > 0 && !resumption.has_committed_output() {
            resumption.reset_uncommitted_stream_ids();
        }
        let effective_is_flm_serve =
            resumption.supports_flm_serve_resumption(is_flm_serve, spec.explicit_flm_serve);
        let attempt_http_req = match prepare_resumed_attempt_request(&ResumedAttemptSpec {
            attempt,
            protocol: spec.protocol,
            endpoint_url: &spec.endpoint_url,
            model_id: &spec.model_id,
            api_key: spec.api_key.as_deref(),
            is_flm_serve: effective_is_flm_serve,
            explicit_flm_serve: spec.explicit_flm_serve,
            original_req: &original_req,
            initial_http_req: &initial_http_req,
            resumption: &resumption,
        }) {
            Ok(req) => req,
            Err(build_err) => {
                signal_or_emit_error_async(
                    &first_signal,
                    &event_sink,
                    &aborted,
                    &abort_notify,
                    &stream_finished,
                    build_err,
                )
                .await;
                return;
            }
        };

        let attempt_started_ms = clock.elapsed_ms();
        let mut attempt_ctx = AttemptContext {
            attempt,
            attempt_started_ms,
            emitted_first_token: false,
            saw_slow_ttft: &mut saw_slow_ttft,
            spec: &spec,
            resumption: &mut resumption,
            shared_completion_id: &shared_completion_id,
            first_signal: &first_signal,
            event_sink: &event_sink,
            aborted: &aborted,
            abort_notify: &abort_notify,
            clock,
        };
        let (final_res, mut processor) =
            execute_single_sse_attempt(attempt_http_req, effective_is_flm_serve, &mut attempt_ctx)
                .await;
        if aborted.load(Ordering::Acquire) {
            return;
        }
        if let Some(snap) = spec.transport.latest_quota_snapshot() {
            spec.telemetry.record_quota_snapshot(snap);
        }

        match final_res {
            Ok(_resp) => {
                flush_completed_attempt(
                    &mut processor,
                    AttemptFlushRefs {
                        handoff_key: &handoff_key,
                        saw_slow_ttft,
                        first_signal: &first_signal,
                        telemetry: &spec.telemetry,
                        event_sink: &event_sink,
                        aborted: &aborted,
                        abort_notify: &abort_notify,
                        stream_finished: &stream_finished,
                    },
                )
                .await;
                return;
            }
            Err(err) => {
                let post_attempt_is_flm_serve =
                    resumption.supports_flm_serve_resumption(is_flm_serve, spec.explicit_flm_serve);
                let elapsed_ms = clock.elapsed_ms();
                let retry_params = RetryDecisionParams {
                    spec: &spec,
                    is_flm_serve: post_attempt_is_flm_serve,
                    fast_local_failover_available,
                    first_signal: &first_signal,
                    event_sink: &event_sink,
                    aborted: &aborted,
                    abort_notify: &abort_notify,
                    stream_finished: &stream_finished,
                    yielded_tokens_count: resumption.yielded_tokens_count,
                    elapsed_ms,
                };
                if !handle_failed_sse_attempt(err, &mut attempt, &mut prev_delay_ms, retry_params)
                    .await
                {
                    return;
                }
            }
        }
    }
}

async fn signal_or_emit_error_async(
    first_signal: &FirstSignalSlot,
    event_sink: &EventDeliverySink,
    aborted: &Arc<AtomicBool>,
    abort_notify: &Arc<tokio::sync::Notify>,
    stream_finished: &Arc<AtomicBool>,
    error_message: String,
) {
    stream_finished.store(true, Ordering::Release);
    if !send_first_signal(first_signal, Err(error_message.clone())) {
        send_token_event_async(
            event_sink,
            TokenEvent::Error(error_message),
            aborted,
            abort_notify,
        )
        .await;
    }
}
