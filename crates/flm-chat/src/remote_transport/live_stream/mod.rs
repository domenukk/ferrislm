//! Bounded live SSE channel streaming and three-phase mobile watchdogs (`L104.B.1`).
//!
//! Coordinates `RemoteConnectionState` transitions, completion-ID-bound `Last-Event-ID`
//! resumption, and fast local failover.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicU64;
use std::{
    cell::Cell,
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    GenerateRequest,
    backend::{GenerationHandle, TokenEvent},
};

pub(crate) use super::live_telemetry::RemoteBackendTelemetry;
pub use super::live_telemetry::{
    ConnectionStateCallback, LiveRemoteGenerationHandle, RemoteTransportStatusEvent,
    publish_remote_transport_status, subscribe_remote_transport_status,
};
use super::{
    live_telemetry::{
        AbortOnDropGuard, BoundedStreamEventBuffer, EventDeliverySink, LiveHandleInit,
        wait_for_abort,
    },
    stream_frame::{
        FrameHandlerState, ResumedAttemptSpec, ResumptionState, SinglePassSseFrameProcessor,
        StreamAttemptProgress, parse_event_id_parts, prepare_resumed_attempt_request,
    },
};
use crate::{
    error::ChatError,
    remote_providers::{
        ApiProviderProtocol, build_provider_http_request_with_mode, is_flm_serve_endpoint,
    },
    remote_transport::{
        DEGRADED_MOBILE_TTFT_THRESHOLD_MS, FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS,
        HttpClientTransport, RemoteConnectionState, RemoteErrorClassification, RetryPolicy,
        SseFrame, classify_remote_error, compute_upload_and_ttft_timeout_ms,
    },
};

/// Bounded capacity (`512` events) for [`LiveRemoteGenerationHandle`]'s token delivery channel.
pub const LIVE_EVENT_CHANNEL_CAPACITY: usize = 512;

const LIVE_SSE_FRAME_CHANNEL_CAPACITY: usize = 64;

/// Header sent on Tier-1 (`flm-serve` `StreamReplayHub`) mid-stream reconnections (`L104.B.1`).
pub const HEADER_LAST_EVENT_ID: &str = "Last-Event-ID";

/// Header sent on Tier-1 mid-stream reconnections to identify the completion stream (`L104.C.1`).
pub const HEADER_FLM_RESUME_COMPLETION_ID: &str = "x-flm-resume-completion-id";

/// Response header carrying the upstream completion stream ID (`L104.C.1`).
pub const HEADER_FLM_COMPLETION_ID: &str = "x-flm-completion-id";

/// Alias response header carrying the upstream stream ID (`L104.C.1`).
pub const HEADER_FLM_STREAM_ID: &str = "x-flm-stream-id";

/// Session affinity header sent on `flm-serve` initial requests and mid-stream reconnections (`L104.C.1`).
pub const HEADER_FLM_SESSION: &str = "x-flm-session";

/// Maximum length of a sanitized `x-flm-session` header value (`flm-serve` `^[A-Za-z0-9_.-]{1,128}$`).
pub const MAX_FLM_SESSION_HEADER_LEN: usize = 128;

/// Sanitizes an arbitrary client/branch session identifier (such as `<uuid>:b_1:<hash>`) into
/// `flm-serve`'s strict `^[A-Za-z0-9_.-]{1,128}$` (no leading `.`) wire grammar (`L187.B`).
#[must_use]
pub fn sanitize_flm_session_header_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(trimmed.len().min(MAX_FLM_SESSION_HEADER_LEN));
    for (idx, ch) in trimmed.chars().enumerate() {
        if out.len() >= MAX_FLM_SESSION_HEADER_LEN {
            break;
        }
        let mapped = if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            ch
        } else if ch == '.' && idx > 0 {
            '.'
        } else {
            '_'
        };
        out.push(mapped);
    }
    (!out.is_empty()).then_some(out)
}

/// Header sent on `flm-serve` Tier-2 prefix continuation reconnections (`L104.B.1`).
pub const HEADER_FLM_RESUME_TOKENS: &str = "X-Flm-Resume-Tokens";

type FirstSignalSlot = Arc<Mutex<Option<tokio::sync::oneshot::Sender<Result<(), String>>>>>;

async fn send_token_event_async(
    sink: &EventDeliverySink,
    event: TokenEvent,
    aborted: &Arc<AtomicBool>,
    abort_notify: &Arc<tokio::sync::Notify>,
) {
    match sink {
        EventDeliverySink::Buffered(buf) => {
            if aborted.load(Ordering::Acquire) {
                abort_notify.notify_waiters();
                return;
            }
            buf.lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .push_bounded(event);
        }
        EventDeliverySink::Channel(tx) => {
            if aborted.load(Ordering::Acquire) {
                abort_notify.notify_waiters();
                return;
            }
            tokio::select! {
                biased;
                () = wait_for_abort(Arc::clone(aborted), Arc::clone(abort_notify)) => {}
                res = tx.send(event) => {
                    if res.is_err() {
                        tracing::trace!("live SSE receiver dropped before TokenEvent delivery");
                    }
                }
            }
        }
    }
}

fn send_first_signal(first_signal: &FirstSignalSlot, val: Result<(), String>) -> bool {
    let maybe_tx = first_signal
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .take();
    if let Some(tx) = maybe_tx {
        if tx.send(val).is_err() {
            tracing::trace!("first_signal receiver dropped");
        }
        true
    } else {
        false
    }
}

#[derive(Clone, Copy)]
struct LoopClock {
    #[cfg(not(target_arch = "wasm32"))]
    start_instant: tokio::time::Instant,
    #[cfg(target_arch = "wasm32")]
    start_epoch_ms: u64,
}

impl LoopClock {
    fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start_instant: tokio::time::Instant::now(),
            #[cfg(target_arch = "wasm32")]
            start_epoch_ms: flm_common::Clock::now_epoch_ms(),
        }
    }

    fn elapsed_ms(self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let d = self.start_instant.elapsed();
            d.as_secs()
                .saturating_mul(1000)
                .saturating_add(u64::from(d.subsec_millis()))
        }
        #[cfg(target_arch = "wasm32")]
        {
            flm_common::Clock::now_epoch_ms().saturating_sub(self.start_epoch_ms)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn wait_for_split_phase_timeout(
    clock: LoopClock,
    last_activity_ms: Arc<AtomicU64>,
    saw_response_headers: Arc<AtomicBool>,
    activity_notify: Arc<tokio::sync::Notify>,
    upload_and_ttft_timeout_ms: u64,
    chunk_idle_timeout_ms: u64,
) -> &'static str {
    loop {
        let active_limit_ms = if saw_response_headers.load(Ordering::Acquire) {
            chunk_idle_timeout_ms.max(1)
        } else {
            upload_and_ttft_timeout_ms.max(1)
        };
        let now_ms = clock.elapsed_ms();
        let last_ms = last_activity_ms.load(Ordering::Acquire);
        let idle_elapsed = now_ms.saturating_sub(last_ms);
        if idle_elapsed >= active_limit_ms {
            return if saw_response_headers.load(Ordering::Acquire) {
                "chunk_idle"
            } else {
                "upload_ttft"
            };
        }
        let remaining = Duration::from_millis(active_limit_ms.saturating_sub(idle_elapsed));
        let notified = activity_notify.notified();
        if tokio::time::timeout(remaining, notified).await.is_err() {
            let recheck_limit = if saw_response_headers.load(Ordering::Acquire) {
                chunk_idle_timeout_ms.max(1)
            } else {
                upload_and_ttft_timeout_ms.max(1)
            };
            let now_after = clock.elapsed_ms();
            let last_after = last_activity_ms.load(Ordering::Acquire);
            if now_after.saturating_sub(last_after) >= recheck_limit {
                return if saw_response_headers.load(Ordering::Acquire) {
                    "chunk_idle"
                } else {
                    "upload_ttft"
                };
            }
        }
    }
}

/// Configuration bundle for launching a live SSE remote generation stream (`L104.B.1`).
pub(crate) struct LiveStreamLaunchSpec {
    pub(crate) transport: Arc<dyn HttpClientTransport>,
    pub(crate) protocol: ApiProviderProtocol,
    pub(crate) endpoint_url: String,
    pub(crate) model_id: String,
    pub(crate) api_key: Option<String>,
    pub(crate) explicit_flm_serve: Option<bool>,
    pub(crate) policy: RetryPolicy,
    pub(crate) telemetry: RemoteBackendTelemetry,
    pub(crate) is_static_mock_transport: bool,
}

struct StreamLoopParams {
    spec: LiveStreamLaunchSpec,
    is_flm_serve: bool,
    fast_local_failover_available: bool,
    handoff_key: String,
    original_req: GenerateRequest,
    initial_http_req: crate::remote_transport::RemoteHttpRequest,
    event_sink: EventDeliverySink,
    first_signal_tx: tokio::sync::oneshot::Sender<Result<(), String>>,
    aborted: Arc<AtomicBool>,
    abort_notify: Arc<tokio::sync::Notify>,
    stream_finished: Arc<AtomicBool>,
    shared_completion_id: Arc<Mutex<Option<String>>>,
}

std::thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static FAST_LOCAL_FAILOVER_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn set_fast_local_failover_active(enabled: bool) -> bool {
    FAST_LOCAL_FAILOVER_ACTIVE.with(|cell| cell.replace(enabled))
}

fn is_fast_local_failover_active() -> bool {
    FAST_LOCAL_FAILOVER_ACTIVE.with(Cell::get)
}

/// Spawns a live bounded SSE generation task enforcing `RetryPolicy`, three-phase split timeouts,
/// `RemoteConnectionState` transitions, and safe mid-stream resumption (`L104.A.1`, `L104.B.1`, `L104.F.1`).
pub(crate) async fn start_live_remote_generation(
    spec: LiveStreamLaunchSpec,
    req: GenerateRequest,
) -> Result<Box<dyn GenerationHandle>, String> {
    start_remote_generation_with_mode(spec, req, false).await
}

pub(crate) async fn start_remote_generation_with_mode(
    spec: LiveStreamLaunchSpec,
    req: GenerateRequest,
    use_lossless_buffered_drain: bool,
) -> Result<Box<dyn GenerationHandle>, String> {
    let fast_local_failover_available = is_fast_local_failover_active();
    let handoff_key = flm_agent::types::active_or_new_step_handoff_key();
    let (resolved_proto, initial_http_req) = build_provider_http_request_with_mode(
        spec.protocol,
        &spec.endpoint_url,
        &spec.model_id,
        spec.api_key.as_deref(),
        &req,
        spec.explicit_flm_serve,
    )?;
    let is_flm_serve = is_flm_serve_endpoint(
        resolved_proto,
        &initial_http_req.url,
        &spec.model_id,
        spec.explicit_flm_serve,
    );
    #[cfg(not(target_arch = "wasm32"))]
    let completions_url = initial_http_req.url.clone();
    #[cfg(not(target_arch = "wasm32"))]
    let handle_api_key = spec.api_key.clone();
    #[cfg(not(target_arch = "wasm32"))]
    let handle_transport = Arc::clone(&spec.transport);

    let (event_tx, event_rx) =
        tokio::sync::mpsc::channel::<TokenEvent>(LIVE_EVENT_CHANNEL_CAPACITY);
    let (first_signal_tx, first_signal_rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
    let aborted = Arc::new(AtomicBool::new(false));
    let abort_notify = Arc::new(tokio::sync::Notify::new());
    let stream_finished = Arc::new(AtomicBool::new(false));
    let shared_completion_id = Arc::new(Mutex::new(None));
    let mut abort_guard = AbortOnDropGuard {
        aborted: Arc::clone(&aborted),
        abort_notify: Arc::clone(&abort_notify),
        armed: true,
    };

    let (buffered_slot, event_sink) = if use_lossless_buffered_drain {
        drop(event_tx);
        let buf = Arc::new(Mutex::new(BoundedStreamEventBuffer::default()));
        (Some(Arc::clone(&buf)), EventDeliverySink::Buffered(buf))
    } else {
        (None, EventDeliverySink::Channel(event_tx))
    };

    let params = StreamLoopParams {
        spec,
        is_flm_serve,
        fast_local_failover_available,
        handoff_key,
        original_req: req,
        initial_http_req,
        event_sink,
        first_signal_tx,
        aborted: Arc::clone(&aborted),
        abort_notify: Arc::clone(&abort_notify),
        stream_finished: Arc::clone(&stream_finished),
        shared_completion_id: Arc::clone(&shared_completion_id),
    };

    if use_lossless_buffered_drain {
        run_resilient_sse_stream_loop(params).await;
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        tokio::spawn(async move {
            run_resilient_sse_stream_loop(params).await;
        });
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            run_resilient_sse_stream_loop(params).await;
        });
    }

    let prefilled = match buffered_slot {
        Some(ref buf) => buf
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .take_events(),
        None => VecDeque::new(),
    };

    match first_signal_rx.await {
        Ok(Ok(())) => {
            abort_guard.disarm();
            let handle: Box<dyn GenerationHandle> =
                Box::new(LiveRemoteGenerationHandle::new(LiveHandleInit {
                    prefilled,
                    rx: event_rx,
                    aborted,
                    abort_notify,
                    stream_finished,
                    #[cfg(not(target_arch = "wasm32"))]
                    transport: handle_transport,
                    #[cfg(not(target_arch = "wasm32"))]
                    is_flm_serve,
                    #[cfg(not(target_arch = "wasm32"))]
                    completions_url,
                    #[cfg(not(target_arch = "wasm32"))]
                    api_key: handle_api_key,
                    #[cfg(not(target_arch = "wasm32"))]
                    shared_completion_id,
                }));
            Ok(handle)
        }
        Ok(Err(err_str)) => Err(err_str),
        Err(closed) => Err(format!(
            "Remote generation worker exited before starting stream: {closed}"
        )),
    }
}

struct AttemptContext<'a> {
    attempt: u32,
    attempt_started_ms: u64,
    emitted_first_token: bool,
    saw_slow_ttft: &'a mut bool,
    spec: &'a LiveStreamLaunchSpec,
    resumption: &'a mut ResumptionState,
    shared_completion_id: &'a Arc<Mutex<Option<String>>>,
    first_signal: &'a FirstSignalSlot,
    event_sink: &'a EventDeliverySink,
    aborted: &'a Arc<AtomicBool>,
    abort_notify: &'a Arc<tokio::sync::Notify>,
    clock: LoopClock,
}

fn strip_tier2_echo_with_cursor(
    state: &mut FrameHandlerState,
    mut chunk: String,
) -> Option<String> {
    let Some(ref prefix) = state.tier2_echo_prefix else {
        return Some(chunk);
    };
    let rem = prefix.get(state.tier2_echo_cursor..).unwrap_or("");
    if rem.is_empty() {
        state.tier2_echo_prefix = None;
        state.tier2_echo_cursor = 0;
        return Some(chunk);
    }
    if rem.starts_with(chunk.as_str()) {
        state.tier2_echo_cursor = state.tier2_echo_cursor.saturating_add(chunk.len());
        if state.tier2_echo_cursor >= prefix.len() {
            state.tier2_echo_prefix = None;
            state.tier2_echo_cursor = 0;
        }
        None
    } else if chunk.starts_with(rem) {
        let rem_len = rem.len();
        chunk.drain(..rem_len);
        state.tier2_echo_prefix = None;
        state.tier2_echo_cursor = 0;
        (!chunk.is_empty()).then_some(chunk)
    } else {
        state.tier2_echo_prefix = None;
        state.tier2_echo_cursor = 0;
        Some(chunk)
    }
}

async fn dispatch_frame_events_async(
    frame_events: &mut VecDeque<TokenEvent>,
    state: &mut FrameHandlerState,
    ctx: &mut AttemptContext<'_>,
) -> Result<(), ChatError> {
    while let Some(ev) = frame_events.pop_front() {
        match ev {
            TokenEvent::Content(raw_c) => {
                let Some(c) = strip_tier2_echo_with_cursor(state, raw_c) else {
                    continue;
                };
                record_first_token_mobile_state(ctx);
                ctx.resumption.partial_text.push_str(&c);
                ctx.resumption.yielded_tokens_count =
                    ctx.resumption.yielded_tokens_count.saturating_add(1);
                state.progress.yielded_in_attempt =
                    state.progress.yielded_in_attempt.saturating_add(1);
                send_token_event_async(
                    ctx.event_sink,
                    TokenEvent::Content(c),
                    ctx.aborted,
                    ctx.abort_notify,
                )
                .await;
            }
            TokenEvent::Reasoning(r) => {
                record_first_token_mobile_state(ctx);
                ctx.resumption.partial_reasoning.push_str(&r);
                ctx.resumption.yielded_tokens_count =
                    ctx.resumption.yielded_tokens_count.saturating_add(1);
                state.progress.yielded_in_attempt =
                    state.progress.yielded_in_attempt.saturating_add(1);
                send_token_event_async(
                    ctx.event_sink,
                    TokenEvent::Reasoning(r),
                    ctx.aborted,
                    ctx.abort_notify,
                )
                .await;
            }
            TokenEvent::Error(e) => {
                return Err(ChatError::BackendError { details: e });
            }
            other => {
                send_token_event_async(ctx.event_sink, other, ctx.aborted, ctx.abort_notify).await;
            }
        }
    }
    Ok(())
}

fn record_first_token_mobile_state(ctx: &mut AttemptContext<'_>) {
    if ctx.emitted_first_token {
        return;
    }
    ctx.emitted_first_token = true;
    let ttft_ms = ctx
        .clock
        .elapsed_ms()
        .saturating_sub(ctx.attempt_started_ms);
    if ttft_ms > DEGRADED_MOBILE_TTFT_THRESHOLD_MS {
        *ctx.saw_slow_ttft = true;
        ctx.spec
            .telemetry
            .transition(RemoteConnectionState::degraded_mobile_link(ttft_ms));
    }
}

async fn process_single_sse_frame_async(
    frame: &SseFrame,
    state: &mut FrameHandlerState,
    ctx: &mut AttemptContext<'_>,
) -> Result<(), ChatError> {
    if ctx.aborted.load(Ordering::Acquire) {
        return Err(ChatError::BackendError {
            details: "Generation aborted by caller".to_owned(),
        });
    }
    if frame.is_keepalive() {
        if let Some(cid) = frame.keepalive_completion_id() {
            state.saw_header_completion_id = true;
            if ctx.spec.explicit_flm_serve != Some(false) {
                ctx.resumption.server_supports_flm_replay = true;
            }
            ctx.resumption.validate_and_record_header_id(
                ctx.attempt,
                cid,
                ctx.shared_completion_id,
            )?;
        }
        send_first_signal(ctx.first_signal, Ok(()));
        ctx.spec
            .telemetry
            .transition(RemoteConnectionState::Connected);
        return Ok(());
    }
    if let Some(ev_id) = frame.event_id() {
        let (comp_opt, seq_opt) = parse_event_id_parts(ev_id);
        if comp_opt.is_some() && seq_opt.is_some() && ctx.spec.explicit_flm_serve != Some(false) {
            ctx.resumption.server_supports_flm_replay = true;
        }
        if let Some(comp_id) = comp_opt {
            ctx.resumption.validate_and_record_event_id_prefix(
                ctx.attempt,
                state.saw_header_completion_id,
                comp_id,
                ctx.shared_completion_id,
            )?;
            state.pending_event_id_prefix = Some(comp_id.to_owned());
        }
        if ctx.resumption.last_committed_event_id.as_deref() == Some(ev_id) {
            return Ok(());
        }
        if let Some(seq) = seq_opt {
            let same_completion = match (
                ctx.resumption.committed_event_id_prefix.as_deref(),
                comp_opt,
            ) {
                (Some(committed_pfx), Some(current_pfx)) => committed_pfx == current_pfx,
                (None, _) => true,
                (Some(_), None) => state.saw_header_completion_id,
            };
            if same_completion
                && let Some(committed) = ctx.resumption.last_committed_seq
                && seq <= committed
            {
                return Ok(());
            }
            state.pending_seq = Some(seq);
        }
        state.pending_event_id = Some(ev_id.to_owned());
    }

    let mut frame_events = VecDeque::new();
    state
        .processor
        .process_frame_single_pass(frame, &mut state.progress, &mut frame_events)?;
    if let Some(ref discovered) = state.progress.discovered_completion_id {
        ctx.resumption.validate_and_record_envelope_id(
            ctx.attempt,
            state.saw_header_completion_id,
            discovered,
            ctx.shared_completion_id,
        )?;
    }

    send_first_signal(ctx.first_signal, Ok(()));
    if !*ctx.saw_slow_ttft {
        ctx.spec
            .telemetry
            .transition(RemoteConnectionState::Connected);
    }

    dispatch_frame_events_async(&mut frame_events, state, ctx).await?;

    if let Some(tool_name) = state.processor.active_buffering_tool_name() {
        if state.announced_buffering_tool_name.as_deref() != Some(tool_name) {
            state.announced_buffering_tool_name = Some(tool_name.to_owned());
            ctx.spec.telemetry.announce_buffering_tool(tool_name);
        }
    } else {
        state.announced_buffering_tool_name = None;
    }

    if !state.processor.has_uncommitted_tool_calls() {
        ctx.resumption
            .last_committed_event_id
            .clone_from(&state.pending_event_id);
        ctx.resumption.last_committed_seq = state.pending_seq;
        if let Some(pfx) = state
            .pending_event_id_prefix
            .as_ref()
            .or(ctx.resumption.event_id_prefix.as_ref())
        {
            ctx.resumption.committed_event_id_prefix = Some(pfx.clone());
        }
    }

    Ok(())
}

fn finalize_attempt_stream_result(
    stream_res: Result<crate::remote_transport::RemoteHttpResponse, ChatError>,
    state: &mut FrameHandlerState,
    is_static_mock: bool,
    endpoint_url: String,
    yielded_tokens_count: u32,
) -> Result<crate::remote_transport::RemoteHttpResponse, ChatError> {
    match stream_res {
        Ok(resp) => {
            if !is_static_mock
                && (!state.progress.saw_any_frame
                    || (!state.progress.saw_completion_marker
                        && (state.processor.has_uncommitted_tool_calls()
                            || state.progress.saw_structured_streaming_frame)))
            {
                state.processor.discard_uncommitted_tool_calls();
                Err(ChatError::BackendUnreachable {
                    endpoint: endpoint_url,
                    reason: format!(
                        "SSE stream dropped prematurely after {yielded_tokens_count} tokens before [DONE] / finish_reason"
                    ),
                })
            } else {
                Ok(resp)
            }
        }
        Err(err) => {
            state.processor.discard_uncommitted_tool_calls();
            Err(err)
        }
    }
}

async fn execute_single_sse_attempt(
    attempt_http_req: crate::remote_transport::RemoteHttpRequest,
    is_flm_serve: bool,
    ctx: &mut AttemptContext<'_>,
) -> (
    Result<crate::remote_transport::RemoteHttpResponse, ChatError>,
    SinglePassSseFrameProcessor,
) {
    let is_tier2_resumption = is_flm_serve
        && ctx.attempt > 0
        && ctx.resumption.last_committed_event_id.is_none()
        && !ctx.resumption.partial_text.is_empty();
    let mut state = FrameHandlerState {
        tier2_echo_prefix: is_tier2_resumption.then(|| ctx.resumption.partial_text.clone()),
        tier2_echo_cursor: 0,
        processor: SinglePassSseFrameProcessor::new(),
        progress: StreamAttemptProgress::default(),
        pending_event_id: ctx.resumption.last_committed_event_id.clone(),
        pending_seq: ctx.resumption.last_committed_seq,
        pending_event_id_prefix: ctx.resumption.committed_event_id_prefix.clone(),
        saw_header_completion_id: false,
        announced_buffering_tool_name: None,
    };

    let endpoint_url = ctx.spec.endpoint_url.clone();
    let is_static_mock = ctx.spec.is_static_mock_transport;
    let transport = Arc::clone(&ctx.spec.transport);
    let upload_and_ttft_timeout_ms =
        compute_upload_and_ttft_timeout_ms(attempt_http_req.body_json.len());
    let idle_timeout_ms = ctx.spec.policy.stream_chunk_idle_timeout_ms;

    #[cfg(not(target_arch = "wasm32"))]
    let stream_res = {
        let now_ms_init = ctx.clock.elapsed_ms();
        let last_activity_ms = Arc::new(AtomicU64::new(now_ms_init));
        let saw_response_headers = Arc::new(AtomicBool::new(false));
        let activity_notify = Arc::new(tokio::sync::Notify::new());
        let (frame_tx, mut frame_rx) =
            tokio::sync::mpsc::channel::<SseFrame>(LIVE_SSE_FRAME_CHANNEL_CAPACITY);

        let stream_fut = async move {
            transport
                .stream_sse_backpressured(attempt_http_req, frame_tx)
                .await
        };
        tokio::pin!(stream_fut);

        let mut transport_outcome: Option<
            Result<crate::remote_transport::RemoteHttpResponse, ChatError>,
        > = None;
        loop {
            tokio::select! {
                biased;
                () = wait_for_abort(Arc::clone(ctx.aborted), Arc::clone(ctx.abort_notify)) => {
                    transport_outcome = Some(Err(ChatError::BackendError {
                        details: "Generation aborted by caller".to_owned(),
                    }));
                    break;
                }
                maybe_frame = frame_rx.recv(), if transport_outcome.is_none() => {
                    if let Some(frame) = maybe_frame {
                        last_activity_ms.store(ctx.clock.elapsed_ms(), Ordering::Release);
                        saw_response_headers.store(true, Ordering::Release);
                        activity_notify.notify_waiters();
                        if let Err(frame_err) = process_single_sse_frame_async(&frame, &mut state, ctx).await {
                            transport_outcome = Some(Err(frame_err));
                            break;
                        }
                    }
                }
                res = &mut stream_fut, if transport_outcome.is_none() => {
                    transport_outcome = Some(res);
                    while let Some(frame) = frame_rx.recv().await {
                        if let Err(frame_err) = process_single_sse_frame_async(&frame, &mut state, ctx).await {
                            transport_outcome = Some(Err(frame_err));
                            break;
                        }
                    }
                    break;
                }
                phase = wait_for_split_phase_timeout(
                    ctx.clock,
                    Arc::clone(&last_activity_ms),
                    Arc::clone(&saw_response_headers),
                    Arc::clone(&activity_notify),
                    upload_and_ttft_timeout_ms,
                    idle_timeout_ms,
                ) => {
                    let reason = if phase == "upload_ttft" {
                        format!("Remote upload/TTFT timeout ({upload_and_ttft_timeout_ms} ms) exceeded before response headers")
                    } else {
                        format!("SSE stream chunk idle timeout ({idle_timeout_ms} ms) exceeded on zombie socket")
                    };
                    transport_outcome = Some(Err(ChatError::BackendUnreachable {
                        endpoint: endpoint_url.clone(),
                        reason,
                    }));
                    break;
                }
            }
        }
        transport_outcome.unwrap_or_else(|| {
            Err(ChatError::BackendUnreachable {
                endpoint: endpoint_url.clone(),
                reason: "SSE transport exited without outcome".to_owned(),
            })
        })
    };

    #[cfg(target_arch = "wasm32")]
    let stream_res = {
        enum WasmStepOutcome {
            Aborted,
            Frame(Option<SseFrame>),
            TransportDone(Result<crate::remote_transport::RemoteHttpResponse, ChatError>),
        }

        let aborted_ref = Arc::clone(ctx.aborted);
        let abort_notify_ref = Arc::clone(ctx.abort_notify);
        let (frame_tx, mut frame_rx) =
            tokio::sync::mpsc::channel::<SseFrame>(LIVE_SSE_FRAME_CHANNEL_CAPACITY);
        let stream_fut = transport.stream_sse_backpressured(attempt_http_req, frame_tx);
        tokio::pin!(stream_fut);
        let mut saw_first_frame = false;
        let mut transport_done: Option<
            Result<crate::remote_transport::RemoteHttpResponse, ChatError>,
        > = None;
        loop {
            let active_limit_ms = if saw_first_frame {
                idle_timeout_ms.max(1)
            } else {
                upload_and_ttft_timeout_ms.max(1)
            };
            let step_timeout = Duration::from_millis(active_limit_ms);
            let step_fut = async {
                tokio::select! {
                    biased;
                    () = wait_for_abort(Arc::clone(&aborted_ref), Arc::clone(&abort_notify_ref)) => WasmStepOutcome::Aborted,
                    maybe_frame = frame_rx.recv(), if transport_done.is_none() => WasmStepOutcome::Frame(maybe_frame),
                    res = &mut stream_fut, if transport_done.is_none() => WasmStepOutcome::TransportDone(res),
                }
            };
            match flm_agent::agent_loop::cross_platform_timeout(step_timeout, step_fut).await {
                Ok(WasmStepOutcome::Aborted) => {
                    transport_done = Some(Err(ChatError::BackendError {
                        details: "Generation aborted by caller".to_owned(),
                    }));
                    break;
                }
                Ok(WasmStepOutcome::Frame(Some(frame))) => {
                    saw_first_frame = true;
                    if let Err(frame_err) =
                        process_single_sse_frame_async(&frame, &mut state, ctx).await
                    {
                        transport_done = Some(Err(frame_err));
                        break;
                    }
                }
                Ok(WasmStepOutcome::Frame(None)) => {}
                Ok(WasmStepOutcome::TransportDone(res)) => {
                    transport_done = Some(res);
                    while let Some(frame) = frame_rx.recv().await {
                        if let Err(frame_err) =
                            process_single_sse_frame_async(&frame, &mut state, ctx).await
                        {
                            transport_done = Some(Err(frame_err));
                            break;
                        }
                    }
                    break;
                }
                Err(flm_agent::agent_loop::CrossPlatformTimeoutElapsed) => {
                    let reason = if saw_first_frame {
                        format!(
                            "SSE stream chunk idle timeout ({active_limit_ms} ms) exceeded on wasm32"
                        )
                    } else {
                        format!(
                            "Remote upload/TTFT timeout ({active_limit_ms} ms) exceeded before response headers on wasm32"
                        )
                    };
                    transport_done = Some(Err(ChatError::BackendUnreachable {
                        endpoint: endpoint_url.clone(),
                        reason,
                    }));
                    break;
                }
            }
        }
        transport_done.unwrap_or_else(|| {
            Err(ChatError::BackendUnreachable {
                endpoint: endpoint_url.clone(),
                reason: "wasm32 SSE transport exited without outcome".to_owned(),
            })
        })
    };

    let final_res = finalize_attempt_stream_result(
        stream_res,
        &mut state,
        is_static_mock,
        endpoint_url,
        ctx.resumption.yielded_tokens_count,
    );

    (final_res, state.processor)
}

mod retry_loop;
use retry_loop::run_resilient_sse_stream_loop;
