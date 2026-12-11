//! Per-request SSE streaming worker driving runtime and backend token loops (`L174.D.1`).

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{StreamEvent, StreamingToolParser};
use tokio::sync::mpsc;

use super::stop_holdback::StopSequenceHoldback;
use crate::{
    api::{
        dto::{
            ChatCompletionChunkDeltaToolCall, ChunkDelta, FinishReason, FunctionCallDeltaPayload,
            PromptTokensDetails, UsageInfo,
        },
        prep::PreparedChat,
        replay_hub::ReplayStreamSlot,
        sse_buffer_pool::{
            PooledSseChunk, SseByteBuffer, SseChunkMetadata, format_flm_lifecycle_event_payload,
            format_sse_chat_delta_zero_alloc,
        },
    },
    detokenize::Utf8ByteDecoder,
    names,
    quota::TokenBudgetReservation,
    state::{ActiveKvReservationGuard, AppState},
};

const MILLIS_PER_SEC: f64 = 1000.0;
const GRACE_POLL_INTERVAL: Duration = Duration::from_millis(50);
const EVENT_FLM_STATS: &str = "flm.stats";
const EVENT_FLM_PREFILL_PROGRESS: &str = "flm.prefill_progress";
const EVENT_FLM_ACCEPTED: &str = "flm.accepted";
const EVENT_FLM_QUEUE_POSITION: &str = "flm.queue_position";
const EVENT_FLM_PREFILLED: &str = "flm.prefilled";
const EVENT_FLM_TTFT_BREAKDOWN: &str = "flm.ttft_breakdown";
const EVENT_FLM_PREFILL_STARTED: &str = "flm.prefill_started";
const EVENT_SSE_ERROR: &str = "error";

#[derive(Debug, serde::Serialize)]
struct SseStreamErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'static str,
}

#[derive(Debug, serde::Serialize)]
struct SseStreamErrorEnvelope<'a> {
    error: SseStreamErrorBody<'a>,
}

#[derive(Debug, serde::Serialize)]
struct RuntimeStatsLifecyclePayload<'a> {
    tokens_per_second: f32,
    ttft_ms: f32,
    inter_token_latency_ms: f32,
    active_sessions: usize,
    queue_depth: usize,
    stats: &'a flm_runtime::StatsFrame,
}

#[derive(Debug, serde::Serialize)]
struct PrefillProgressLifecyclePayload {
    processed_tokens: u32,
    prefilled_tokens: u32,
    total_tokens: u32,
    pct: f32,
    elapsed_ms: f32,
    tokens_per_sec: f32,
}

#[derive(Debug, serde::Serialize)]
struct QueueLifecyclePayload {
    queue_pos: u32,
    estimated_wait_ms: u64,
}

#[derive(Debug, serde::Serialize)]
struct PrefilledLifecyclePayload {
    prompt_tokens: u32,
    cached_tokens: u32,
    ttft_ms: f32,
    prefill_tokens_per_sec: f32,
}

#[derive(Debug, serde::Serialize)]
struct TtftBreakdownLifecyclePayload<'a> {
    breakdown: &'a flm_runtime::TtftBreakdown,
}

#[derive(Debug, serde::Serialize)]
struct PrefillStartedLifecyclePayload {
    total_tokens: u32,
    cached_tokens: u32,
}

pub(super) struct StreamWorkerInit {
    pub(super) state: Arc<AppState>,
    pub(super) prep: PreparedChat,
    pub(super) replay_slot: Arc<ReplayStreamSlot>,
    pub(super) cancel_token: Arc<AtomicBool>,
    pub(super) tracked_active: Arc<AtomicBool>,
    pub(super) kv_reservation: ActiveKvReservationGuard,
    pub(super) runtime_handle: Option<flm_runtime::GenerationHandle>,
    pub(super) budget_reservation: Option<TokenBudgetReservation>,
    pub(super) spec_draft_baseline: u64,
    pub(super) spec_accepted_baseline: u64,
}

pub(super) struct StreamWorker {
    state: Arc<AppState>,
    prep: PreparedChat,
    replay_slot: Arc<ReplayStreamSlot>,
    cancel_token: Arc<AtomicBool>,
    tracked_active: Arc<AtomicBool>,
    kv_reservation: ActiveKvReservationGuard,
    runtime_handle: Option<flm_runtime::GenerationHandle>,
    budget_reservation: Option<TokenBudgetReservation>,
    spec_draft_baseline: u64,
    spec_accepted_baseline: u64,
    decoder: Utf8ByteDecoder,
    stop_holdback: StopSequenceHoldback,
    hit_stop_sequence: bool,
    parser: StreamingToolParser,
    sse_buffer: SseByteBuffer,
    announced_tool_call_indices: std::collections::BTreeSet<usize>,
    has_tool_calls: bool,
    tokens_generated: usize,
    gen_start: std::time::Instant,
    first_token_ms: Option<f64>,
    stream_error: Option<String>,
    multimodal_accumulated_text: String,
}

impl Drop for StreamWorker {
    fn drop(&mut self) {
        self.cancel_token.store(true, Ordering::Release);
        crate::api::llamacpp::mark_active_stream_completed(&self.prep.completion_id);
        self.replay_slot.mark_completed();
        if self.tracked_active.swap(false, Ordering::AcqRel) {
            self.state.track_request_end();
        }
    }
}

impl StreamWorker {
    pub(super) fn new(init: StreamWorkerInit) -> Self {
        let initial_thinking = if init.runtime_handle.is_some() {
            false
        } else {
            crate::api::chat_non_stream::infer_thinking_from_prompt(&init.prep.prompt)
                == flm_tokenizer::chat_template::ThinkingOption::On
        };
        let active_backend: &dyn crate::backend::InferenceBackend = init
            .prep
            .resolved_backend
            .as_deref()
            .unwrap_or(&*init.state.backend);
        let dialect = match active_backend.chat_template_style() {
            Ok(style) => style.parser_dialect(),
            Err(err) => {
                tracing::debug!(error = %err, "chat_template_style unavailable for SSE stream parser");
                flm_agent::ParserDialect::Standard
            }
        };
        let parser = StreamingToolParser::new()
            .with_dialect(dialect)
            .with_initial_thinking(initial_thinking)
            .with_tools(init.prep.tool_specs.clone());
        let stop_holdback = StopSequenceHoldback::new(&init.prep.stop_sequences);
        Self {
            state: init.state,
            prep: init.prep,
            replay_slot: init.replay_slot,
            cancel_token: init.cancel_token,
            tracked_active: init.tracked_active,
            kv_reservation: init.kv_reservation,
            runtime_handle: init.runtime_handle,
            budget_reservation: init.budget_reservation,
            spec_draft_baseline: init.spec_draft_baseline,
            spec_accepted_baseline: init.spec_accepted_baseline,
            decoder: Utf8ByteDecoder::new(),
            stop_holdback,
            hit_stop_sequence: false,
            parser,
            sse_buffer: SseByteBuffer::new(),
            announced_tool_call_indices: std::collections::BTreeSet::new(),
            has_tool_calls: false,
            tokens_generated: 0,
            gen_start: std::time::Instant::now(),
            first_token_ms: None,
            stream_error: None,
            multimodal_accumulated_text: String::new(),
        }
    }

    const fn chunk_meta(&self) -> SseChunkMetadata<'_> {
        SseChunkMetadata::new(
            self.prep.completion_id.as_str(),
            self.prep.now,
            self.prep.chosen_model.as_str(),
        )
    }

    fn build_timings_snapshot(&self) -> crate::api::dto::ResponseTimings {
        let cache_n = match self.prep.cached_prefix_tokens.or_else(|| {
            crate::inference::with_active_lora_context(
                &self.state.lora_manager,
                self.prep.lora.as_deref(),
                || {
                    self.state
                        .backend
                        .last_cached_prefix_tokens(self.prep.session_id.as_deref())
                },
            )
        }) {
            Some(cached) => cached.min(self.prep.prompt_tokens_count),
            None => 0,
        };
        let prompt_n = self.prep.prompt_tokens_count.saturating_sub(cache_n);
        let elapsed_ms = self.gen_start.elapsed().as_secs_f64() * MILLIS_PER_SEC;
        let (prompt_ms, predicted_ms) = if self.tokens_generated > 0 {
            let prefill_span = self.first_token_ms.unwrap_or(elapsed_ms);
            let decode_ms = (elapsed_ms - prefill_span).max(0.0);
            (prefill_span, decode_ms)
        } else {
            let prefill_span = self.first_token_ms.unwrap_or(0.0);
            (prefill_span, 0.0)
        };
        let draft_delta = self
            .state
            .spec_draft_tokens_total()
            .saturating_sub(self.spec_draft_baseline);
        let accepted_delta = self
            .state
            .spec_accepted_tokens_total()
            .saturating_sub(self.spec_accepted_baseline);
        let draft_n = usize::try_from(draft_delta).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n usize conversion overflow");
            0
        });
        let draft_n_accepted = usize::try_from(accepted_delta).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n_accepted usize conversion overflow");
            0
        });
        crate::api::dto::ResponseTimings::from_counts(
            cache_n,
            prompt_n,
            prompt_ms,
            self.tokens_generated,
            predicted_ms,
            draft_n,
            draft_n_accepted,
        )
    }

    fn emit_chunk_delta(
        &mut self,
        delta: &ChunkDelta,
        finish_reason: Option<FinishReason>,
    ) -> bool {
        let timings = (self.prep.timings_per_token || finish_reason.is_some())
            .then(|| self.build_timings_snapshot());
        let meta = SseChunkMetadata::new(
            self.prep.completion_id.as_str(),
            self.prep.now,
            self.prep.chosen_model.as_str(),
        );
        let payload =
            self.sse_buffer
                .format_openai_chunk_json(&meta, delta, finish_reason, timings.as_ref());
        self.replay_slot.append_event(None, payload)
    }

    fn emit_content_delta(&mut self, content: &str) -> bool {
        if crate::api::chat_multimodal_out::requests_audio_output(&self.prep.output_modalities)
            || crate::api::chat_multimodal_out::requests_image_output(&self.prep.output_modalities)
        {
            self.multimodal_accumulated_text.push_str(content);
        }
        if self.prep.timings_per_token {
            let delta = ChunkDelta {
                role: None,
                content: Some(content.to_owned()),
                reasoning_content: None,
                tool_calls: None,
                audio: None,
                images: None,
            };
            return self.emit_chunk_delta(&delta, None);
        }
        if tracing::enabled!(tracing::Level::TRACE) {
            format_sse_chat_delta_zero_alloc(content, |compact_frame| {
                tracing::trace!(
                    frame_len = compact_frame.len(),
                    "formatted compact SSE content delta"
                );
            });
        }
        let meta = SseChunkMetadata::new(
            self.prep.completion_id.as_str(),
            self.prep.now,
            self.prep.chosen_model.as_str(),
        );
        let payload = self
            .sse_buffer
            .format_openai_content_delta_json(&meta, content);
        self.replay_slot.append_event(None, payload)
    }

    fn emit_reasoning_delta(&mut self, reasoning: &str) -> bool {
        if self.prep.timings_per_token {
            let delta = ChunkDelta {
                role: None,
                content: None,
                reasoning_content: Some(reasoning.to_owned()),
                tool_calls: None,
                audio: None,
                images: None,
            };
            return self.emit_chunk_delta(&delta, None);
        }
        let meta = SseChunkMetadata::new(
            self.prep.completion_id.as_str(),
            self.prep.now,
            self.prep.chosen_model.as_str(),
        );
        let payload = self
            .sse_buffer
            .format_openai_reasoning_delta_json(&meta, reasoning);
        self.replay_slot.append_event(None, payload)
    }

    fn emit_usage_chunk(&mut self) -> bool {
        let cached = match self.prep.cached_prefix_tokens {
            Some(tokens) => tokens.min(self.prep.prompt_tokens_count),
            None => 0,
        };
        let usage = UsageInfo {
            prompt_tokens: self.prep.prompt_tokens_count,
            completion_tokens: self.tokens_generated,
            total_tokens: self
                .prep
                .prompt_tokens_count
                .saturating_add(self.tokens_generated),
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: Some(cached),
            }),
        };
        let timings = self.build_timings_snapshot();
        let meta = SseChunkMetadata::new(
            self.prep.completion_id.as_str(),
            self.prep.now,
            self.prep.chosen_model.as_str(),
        );
        let payload = self
            .sse_buffer
            .format_openai_usage_chunk_json(&meta, &usage, Some(&timings));
        self.replay_slot.append_event(None, payload)
    }

    fn emit_stream_error(&self, err_msg: &str) -> bool {
        let envelope = SseStreamErrorEnvelope {
            error: SseStreamErrorBody {
                message: err_msg,
                error_type: names::ERROR_TYPE_SERVER,
            },
        };
        match serde_json::to_string(&envelope) {
            Ok(serialized) => self
                .replay_slot
                .append_event(Some(EVENT_SSE_ERROR), serialized),
            Err(err) => {
                tracing::error!(error = %err, "Failed to serialize SSE error event");
                false
            }
        }
    }

    fn handle_stream_events(&mut self, events: Vec<StreamEvent>) -> bool {
        for event in events {
            match event {
                StreamEvent::Content(text) => {
                    if !text.is_empty() && !self.emit_content_delta(&text) {
                        return false;
                    }
                }
                StreamEvent::Reasoning(r) => {
                    tracing::trace!(reasoning = %r, "Streaming reasoning chunk");
                    if !r.is_empty() && !self.emit_reasoning_delta(&r) {
                        return false;
                    }
                }
                StreamEvent::ToolCall(delta) => {
                    if !self.prep.tool_policy.is_enabled() {
                        continue;
                    }
                    if !self.prep.tool_policy.allows_parallel() && delta.index > 0 {
                        continue;
                    }
                    self.has_tool_calls = true;
                    let Some(tool_call) = build_incremental_tool_call_delta(
                        delta,
                        &mut self.announced_tool_call_indices,
                    ) else {
                        continue;
                    };
                    let chunk_delta = ChunkDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(vec![tool_call]),
                        audio: None,
                        images: None,
                    };
                    if !self.emit_chunk_delta(&chunk_delta, None) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn send_initial_chunk(&mut self) -> bool {
        let init_delta = ChunkDelta {
            role: Some(crate::api::dto::Role::Assistant),
            content: Some(String::new()),
            reasoning_content: None,
            tool_calls: None,
            audio: None,
            images: None,
        };
        self.emit_chunk_delta(&init_delta, None)
    }

    fn feed_decoded_token(&mut self, raw_token: &str) -> bool {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(self.gen_start.elapsed().as_secs_f64() * MILLIS_PER_SEC);
            self.prep.prefill_slot_permit = None;
        }
        self.tokens_generated = self.tokens_generated.saturating_add(1);
        self.kv_reservation.add_tokens(1);
        self.replay_slot
            .record_token_generated(self.tokens_generated);
        if let Some(decoded) = self.decoder.feed_token(raw_token) {
            let (safe, hit_stop) = self.stop_holdback.push(&decoded);
            if !safe.is_empty() {
                let events = self.parser.push(&safe);
                if !self.handle_stream_events(events) {
                    self.cancel_token.store(true, Ordering::Release);
                    return false;
                }
            }
            if hit_stop {
                self.hit_stop_sequence = true;
                self.replay_slot.mark_stop_sequence_reached();
                return false;
            }
        }
        true
    }

    async fn wait_while_paused_bounded(&self, request_deadline: tokio::time::Instant) -> bool {
        crate::api::llamacpp::wait_if_stream_paused_or_cancelled_bounded(
            &self.prep.completion_id,
            request_deadline,
            || self.cancel_token.load(Ordering::Acquire) || self.replay_slot.is_cancelled(),
        )
        .await
    }

    async fn stream_backend_tokens(
        &mut self,
        mut rx: mpsc::Receiver<PooledSseChunk>,
        request_timeout: Duration,
    ) -> bool {
        let mut hit_length_limit = false;
        let stale_drain_timeout = self.state.config.write_timeout;
        let mut request_deadline = tokio::time::Instant::now() + request_timeout;
        let timeout_fut = tokio::time::sleep_until(request_deadline);
        tokio::pin!(timeout_fut);
        let mut grace_tick = tokio::time::interval(GRACE_POLL_INTERVAL);

        loop {
            if !self.wait_while_paused_bounded(request_deadline).await {
                self.cancel_token.store(true, Ordering::Release);
                break;
            }
            if self.cancel_token.load(Ordering::Acquire) || self.replay_slot.is_cancelled() {
                self.cancel_token.store(true, Ordering::Release);
                break;
            }
            tokio::select! {
                biased;
                () = &mut timeout_fut => {
                    tracing::warn!("SSE stream timed out after {request_timeout:?}; signalling cancel");
                    self.cancel_token.store(true, Ordering::Release);
                    break;
                }
                _ = grace_tick.tick() => {
                    if self.replay_slot.is_cancelled() {
                        self.cancel_token.store(true, Ordering::Release);
                        break;
                    }
                }
                maybe_token = rx.recv() => {
                    let Some(raw_token) = maybe_token else {
                        break;
                    };
                    request_deadline = tokio::time::Instant::now() + request_timeout;
                    timeout_fut.as_mut().reset(request_deadline);
                    if !self
                        .replay_slot
                        .wait_if_live_ring_saturated_bounded(
                            stale_drain_timeout,
                            Some(request_deadline),
                        )
                        .await
                    {
                        self.cancel_token.store(true, Ordering::Release);
                        break;
                    }
                    if !self.feed_decoded_token(raw_token.as_str()) {
                        break;
                    }
                    if self.tokens_generated >= self.prep.max_tokens {
                        hit_length_limit = true;
                    }
                }
            }
        }
        hit_length_limit
    }

    fn send_flm_lifecycle_event<T: serde::Serialize>(
        &self,
        event_name: &'static str,
        payload: T,
    ) -> bool {
        let meta = self.chunk_meta();
        let fields = match serde_json::to_value(payload) {
            Ok(serde_json::Value::Object(map)) => map,
            Ok(other) => {
                tracing::error!(
                    event_name,
                    value = %other,
                    "flm lifecycle SSE payload did not serialize to a JSON object"
                );
                return true;
            }
            Err(err) => {
                tracing::error!(
                    error = %err,
                    event_name,
                    "Failed to serialize flm lifecycle SSE event"
                );
                return true;
            }
        };
        let serialized = format_flm_lifecycle_event_payload(&meta, event_name, fields);
        self.replay_slot.append_event(Some(event_name), serialized)
    }

    fn emit_runtime_stats_event(&self, frame: &flm_runtime::StatsFrame) -> bool {
        self.send_flm_lifecycle_event(
            EVENT_FLM_STATS,
            RuntimeStatsLifecyclePayload {
                tokens_per_second: frame.tokens_per_second,
                ttft_ms: frame.ttft_ms,
                inter_token_latency_ms: frame.inter_token_latency_ms,
                active_sessions: frame.active_sessions,
                queue_depth: frame.queue_depth,
                stats: frame,
            },
        )
    }

    fn emit_prefill_progress_event(
        &self,
        processed_tokens: u32,
        prefilled_tokens: u32,
        total_tokens: u32,
        pct: f32,
        elapsed_ms: f32,
        tokens_per_sec: f32,
    ) -> bool {
        self.send_flm_lifecycle_event(
            EVENT_FLM_PREFILL_PROGRESS,
            PrefillProgressLifecyclePayload {
                processed_tokens,
                prefilled_tokens,
                total_tokens,
                pct,
                elapsed_ms,
                tokens_per_sec,
            },
        )
    }

    fn emit_queue_event(&self, event_name: &'static str, queue_pos: u32, wait_ms: u64) -> bool {
        self.send_flm_lifecycle_event(
            event_name,
            QueueLifecyclePayload {
                queue_pos,
                estimated_wait_ms: wait_ms,
            },
        )
    }

    fn emit_prefilled_event(
        &mut self,
        prompt_tokens: u32,
        cached_tokens: u32,
        ttft_ms: f32,
        prefill_tokens_per_sec: f32,
    ) -> bool {
        self.prep.prefill_slot_permit = None;
        let effective_cached = self
            .prep
            .cached_prefix_tokens
            .map_or(cached_tokens as usize, |prev| {
                prev.max(cached_tokens as usize)
            });
        self.prep.cached_prefix_tokens = Some(effective_cached);
        let wire_cached_tokens = match u32::try_from(effective_cached) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "effective_cached u32 conversion overflow");
                u32::MAX
            }
        };
        if self.first_token_ms.is_none() && ttft_ms.is_finite() && ttft_ms > 0.0 {
            self.first_token_ms = Some(f64::from(ttft_ms));
        }
        self.send_flm_lifecycle_event(
            EVENT_FLM_PREFILLED,
            PrefilledLifecyclePayload {
                prompt_tokens,
                cached_tokens: wire_cached_tokens,
                ttft_ms,
                prefill_tokens_per_sec,
            },
        )
    }

    fn emit_ttft_breakdown_event(&self, breakdown: &flm_runtime::TtftBreakdown) -> bool {
        self.send_flm_lifecycle_event(
            EVENT_FLM_TTFT_BREAKDOWN,
            TtftBreakdownLifecyclePayload { breakdown },
        )
    }

    fn forward_runtime_reasoning_token(&mut self, text: &str, hit_length_limit: &mut bool) -> bool {
        if text.is_empty() {
            return true;
        }
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(self.gen_start.elapsed().as_secs_f64() * MILLIS_PER_SEC);
            self.prep.prefill_slot_permit = None;
        }
        self.tokens_generated = self.tokens_generated.saturating_add(1);
        self.kv_reservation.add_tokens(1);
        self.replay_slot
            .record_token_generated(self.tokens_generated);
        if !self.emit_reasoning_delta(text) {
            return false;
        }
        if self.tokens_generated >= self.prep.max_tokens {
            *hit_length_limit = true;
        }
        true
    }

    fn forward_runtime_lifecycle_event(
        &mut self,
        event: flm_runtime::TokenEvent,
        hit_length_limit: &mut bool,
    ) -> Option<bool> {
        match event {
            flm_runtime::TokenEvent::Accepted {
                queue_pos,
                estimated_wait_ms,
            } => Some(self.emit_queue_event(EVENT_FLM_ACCEPTED, queue_pos, estimated_wait_ms)),
            flm_runtime::TokenEvent::QueuePositionUpdate {
                queue_pos,
                estimated_wait_ms,
            } => {
                Some(self.emit_queue_event(EVENT_FLM_QUEUE_POSITION, queue_pos, estimated_wait_ms))
            }
            flm_runtime::TokenEvent::Queued { queue_pos } => {
                Some(self.emit_queue_event(EVENT_FLM_QUEUE_POSITION, queue_pos, 0))
            }
            flm_runtime::TokenEvent::PrefillStarted {
                total_tokens,
                cached_tokens,
            } => Some(self.send_flm_lifecycle_event(
                EVENT_FLM_PREFILL_STARTED,
                PrefillStartedLifecyclePayload {
                    total_tokens,
                    cached_tokens,
                },
            )),
            flm_runtime::TokenEvent::PrefillProgress {
                processed_tokens,
                prefilled_tokens,
                total_tokens,
                pct,
                elapsed_ms,
                tokens_per_sec,
            } => Some(self.emit_prefill_progress_event(
                processed_tokens,
                prefilled_tokens,
                total_tokens,
                pct,
                elapsed_ms,
                tokens_per_sec,
            )),
            flm_runtime::TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ttft_ms,
                prefill_tokens_per_sec,
                ..
            } => {
                let runtime_cached = cached_tokens as usize;
                let (prev_cached, effective) = match self.prep.cached_prefix_tokens {
                    Some(prev) => (prev, prev.max(runtime_cached)),
                    None => (0, runtime_cached),
                };
                self.prep.cached_prefix_tokens = Some(effective);
                if prev_cached == 0 && runtime_cached > 0 {
                    self.state.track_prefix_reuse(runtime_cached);
                }
                crate::inference::with_active_lora_context(
                    &self.state.lora_manager,
                    self.prep.lora.as_deref(),
                    || {
                        self.state.backend.record_cached_prefix_tokens(
                            self.prep.session_id.as_deref(),
                            effective,
                        );
                    },
                );
                Some(self.emit_prefilled_event(
                    prompt_tokens.get(),
                    cached_tokens,
                    ttft_ms,
                    prefill_tokens_per_sec,
                ))
            }
            flm_runtime::TokenEvent::Reasoning { text } => {
                Some(self.forward_runtime_reasoning_token(&text, hit_length_limit))
            }
            flm_runtime::TokenEvent::Delta { text, .. } | flm_runtime::TokenEvent::Token(text) => {
                let ok = self.feed_decoded_token(&text);
                if ok && self.tokens_generated >= self.prep.max_tokens {
                    *hit_length_limit = true;
                }
                Some(ok)
            }
            flm_runtime::TokenEvent::Stats(frame) => Some(self.emit_runtime_stats_event(&frame)),
            flm_runtime::TokenEvent::Done { reason, usage, .. } => {
                let runtime_cached = usage.cached_tokens.map_or(0, |c| c as usize);
                let effective = self
                    .prep
                    .cached_prefix_tokens
                    .map_or(runtime_cached, |prev| prev.max(runtime_cached));
                self.prep.cached_prefix_tokens = Some(effective);
                crate::inference::with_active_lora_context(
                    &self.state.lora_manager,
                    self.prep.lora.as_deref(),
                    || {
                        self.state.backend.record_cached_prefix_tokens(
                            self.prep.session_id.as_deref(),
                            effective,
                        );
                    },
                );
                if reason == flm_runtime::FinishReason::Length {
                    *hit_length_limit = true;
                }
                None
            }
            flm_runtime::TokenEvent::Finished { reason, .. } => {
                if reason == flm_runtime::FinishReason::Length {
                    *hit_length_limit = true;
                }
                None
            }
            flm_runtime::TokenEvent::TtftBreakdown { ref breakdown } => {
                Some(self.emit_ttft_breakdown_event(breakdown))
            }
            flm_runtime::TokenEvent::Yielded { .. } => Some(true),
            flm_runtime::TokenEvent::Failed(ref err) => {
                tracing::warn!(error = %err, "Runtime task failed in SSE stream");
                self.stream_error = Some(err.to_string());
                None
            }
        }
    }

    async fn stream_runtime_tokens(
        &mut self,
        mut handle: flm_runtime::GenerationHandle,
        request_timeout: Duration,
    ) -> bool {
        let mut hit_length_limit = false;
        let stale_drain_timeout = self.state.config.write_timeout;
        let mut request_deadline = tokio::time::Instant::now() + request_timeout;
        let timeout_fut = tokio::time::sleep_until(request_deadline);
        tokio::pin!(timeout_fut);
        let mut grace_tick = tokio::time::interval(GRACE_POLL_INTERVAL);

        loop {
            if !self.wait_while_paused_bounded(request_deadline).await {
                self.cancel_token.store(true, Ordering::Release);
                handle.cancel();
                break;
            }
            if self.cancel_token.load(Ordering::Acquire) || self.replay_slot.is_cancelled() {
                self.cancel_token.store(true, Ordering::Release);
                handle.cancel();
                break;
            }
            tokio::select! {
                biased;
                () = &mut timeout_fut => {
                    tracing::warn!("Runtime SSE stream timed out after {request_timeout:?}; cancelling handle");
                    self.cancel_token.store(true, Ordering::Release);
                    handle.cancel();
                    break;
                }
                _ = grace_tick.tick() => {
                    if self.replay_slot.is_cancelled() {
                        self.cancel_token.store(true, Ordering::Release);
                        handle.cancel();
                        break;
                    }
                }
                maybe_event = handle.recv() => {
                    let Some(event) = maybe_event else {
                        break;
                    };
                    request_deadline = tokio::time::Instant::now() + request_timeout;
                    timeout_fut.as_mut().reset(request_deadline);
                    if matches!(
                        event,
                        flm_runtime::TokenEvent::Reasoning { .. }
                            | flm_runtime::TokenEvent::Delta { .. }
                            | flm_runtime::TokenEvent::Token(_)
                    ) {
                        if !self.wait_while_paused_bounded(request_deadline).await {
                            self.cancel_token.store(true, Ordering::Release);
                            handle.cancel();
                            break;
                        }
                        if !self
                            .replay_slot
                            .wait_if_live_ring_saturated_bounded(
                                stale_drain_timeout,
                                Some(request_deadline),
                            )
                            .await
                        {
                            self.cancel_token.store(true, Ordering::Release);
                            handle.cancel();
                            break;
                        }
                    }
                    match self.forward_runtime_lifecycle_event(event, &mut hit_length_limit) {
                        Some(true) => {}
                        Some(false) => {
                            self.cancel_token.store(true, Ordering::Release);
                            handle.cancel();
                            break;
                        }
                        None => break,
                    }
                }
            }
        }
        self.runtime_handle = Some(handle);
        hit_length_limit
    }

    fn flush_decoder_and_parser(&mut self) {
        if !self.hit_stop_sequence {
            if let Some(trailing) = self.decoder.flush()
                && !trailing.is_empty()
            {
                let (safe, hit_stop) = self.stop_holdback.push(&trailing);
                if !safe.is_empty() {
                    let events = self.parser.push(&safe);
                    if !self.handle_stream_events(events) {
                        self.cancel_token.store(true, Ordering::Release);
                        return;
                    }
                }
                if hit_stop {
                    self.hit_stop_sequence = true;
                    self.replay_slot.mark_stop_sequence_reached();
                }
            }
            if !self.hit_stop_sequence {
                let (held_tail, hit_stop) = self.stop_holdback.finish();
                if hit_stop {
                    self.hit_stop_sequence = true;
                    self.replay_slot.mark_stop_sequence_reached();
                }
                if !held_tail.is_empty() {
                    let events = self.parser.push(&held_tail);
                    if !self.handle_stream_events(events) {
                        self.cancel_token.store(true, Ordering::Release);
                        return;
                    }
                }
            }
        }

        let events = self.parser.finish();
        if !self.handle_stream_events(events) {
            tracing::warn!("Failed to deliver final events to subscriber");
        }
    }

    fn finalize_stream(mut self, hit_length_limit: bool) {
        let client_cancelled = self.cancel_token.load(Ordering::Acquire) && !self.hit_stop_sequence;
        if let Some(err_msg) = self.stream_error.take() {
            if !client_cancelled && !self.emit_stream_error(&err_msg) {
                tracing::debug!(
                    completion_id = %self.prep.completion_id,
                    "subscriber disconnected before SSE error event"
                );
            }
        } else if !client_cancelled && !self.replay_slot.is_cancelled() {
            let mut multimodal_failed = false;
            if crate::api::chat_multimodal_out::requests_audio_output(&self.prep.output_modalities)
                || crate::api::chat_multimodal_out::requests_image_output(
                    &self.prep.output_modalities,
                )
            {
                match crate::api::chat_multimodal_out::synthesize_chat_multimodal_outputs_sync(
                    &self.state,
                    &self.prep,
                    &self.multimodal_accumulated_text,
                    Some(&self.multimodal_accumulated_text),
                ) {
                    Ok(mm) => {
                        if mm.audio.is_some() || mm.images.is_some() {
                            let mm_delta = ChunkDelta {
                                audio: mm.audio.map(
                                    crate::api::chat_multimodal_out::chat_audio_response_to_delta,
                                ),
                                images: mm.images,
                                ..ChunkDelta::default()
                            };
                            if !self.emit_chunk_delta(&mm_delta, None) {
                                tracing::debug!(
                                    completion_id = %self.prep.completion_id,
                                    "subscriber disconnected before multimodal output delta"
                                );
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "SSE multimodal output synthesis failed");
                        if !self.emit_stream_error(&err.to_string()) {
                            tracing::debug!("subscriber disconnected before multimodal error");
                        }
                        multimodal_failed = true;
                    }
                }
            }
            if !multimodal_failed {
                let finish_reason = if self.has_tool_calls {
                    FinishReason::ToolCalls
                } else if hit_length_limit && !self.hit_stop_sequence {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                };

                let term_delta = ChunkDelta::default();
                if !self.emit_chunk_delta(&term_delta, Some(finish_reason)) {
                    tracing::debug!(
                        completion_id = %self.prep.completion_id,
                        "subscriber disconnected before terminal chunk"
                    );
                }
                if self.prep.stream_mode.includes_usage() && !self.emit_usage_chunk() {
                    tracing::debug!(
                        completion_id = %self.prep.completion_id,
                        "subscriber disconnected before usage chunk"
                    );
                }
                if !self.replay_slot.append_event(None, names::SSE_DONE_PAYLOAD) {
                    tracing::debug!(
                        completion_id = %self.prep.completion_id,
                        "subscriber disconnected before DONE marker"
                    );
                }
            }
        }

        self.replay_slot.mark_completed();
        let final_timings = self.build_timings_snapshot();
        self.state.record_turn_timings(&final_timings, 0.0);
        if self.tokens_generated > 0 {
            let bounded_tokens = u32::try_from(self.tokens_generated).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "tokens_generated u32 conversion overflow");
                u32::MAX
            });
            let generated_f64 = f64::from(bounded_tokens);
            let itl_ms = if final_timings.predicted_ms > 0.0 {
                final_timings.predicted_ms / generated_f64
            } else {
                0.0
            };
            let decode_secs = final_timings.predicted_ms / MILLIS_PER_SEC;
            let tps = if decode_secs > 0.0 {
                generated_f64 / decode_secs
            } else {
                0.0
            };
            self.state
                .record_generation_metrics(final_timings.prompt_ms, itl_ms, tps);
        }
        self.state.track_completion_tokens(self.tokens_generated);
        let total_tokens = self
            .prep
            .prompt_tokens_count
            .saturating_add(self.tokens_generated);
        let total_u64 = total_tokens as u64;
        if let Some(ref mut reservation) = self.budget_reservation {
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                total_tokens = usage.total_tokens_used,
                "committed stream token budget"
            );
        } else if let Some(ref auth_key) = self.prep.authenticated_key {
            let usage = self.state.quota_tracker.record_tokens(auth_key, total_u64);
            tracing::trace!(
                total_tokens = usage.total_tokens_used,
                "recorded stream token usage"
            );
        }
    }

    pub(super) async fn run(mut self) {
        let request_timeout = crate::router::effective_request_timeout(&self.state);

        if !self.send_initial_chunk() {
            self.cancel_token.store(true, Ordering::Release);
            if let Some(ref handle) = self.runtime_handle {
                handle.cancel();
            }
            return;
        }

        let hit_limit = if let Some(handle) = self.runtime_handle.take() {
            self.stream_runtime_tokens(handle, request_timeout).await
        } else {
            let (token_rx, gen_handle) =
                super::spawn_backend_generation_task(&self.state, &self.prep, &self.cancel_token);
            let limit = self.stream_backend_tokens(token_rx, request_timeout).await;
            match gen_handle.await {
                Ok(Ok((full_output, prefilled_tokens))) => {
                    if let Some(actual) = prefilled_tokens
                        && actual > 0
                    {
                        self.prep.prompt_tokens_count = actual;
                    }
                    tracing::trace!(
                        output_len = full_output.len(),
                        "SSE generation task completed"
                    );
                }
                Ok(Err(e)) => {
                    tracing::warn!("SSE generation task failed: {e}");
                    self.stream_error = Some(e);
                }
                Err(e) => {
                    tracing::warn!("SSE generation task join failed: {e}");
                    self.stream_error = Some(format!("SSE generation task join failed: {e}"));
                }
            }
            limit
        };

        let client_cancelled = self.cancel_token.load(Ordering::Acquire) && !self.hit_stop_sequence;
        if self.stream_error.is_none() && !client_cancelled && !self.replay_slot.is_cancelled() {
            self.flush_decoder_and_parser();
        }

        self.finalize_stream(hit_limit);
    }
}

fn build_incremental_tool_call_delta(
    delta: flm_agent::ToolCallDelta,
    announced_indices: &mut std::collections::BTreeSet<usize>,
) -> Option<ChatCompletionChunkDeltaToolCall> {
    let has_non_empty_name = delta.name.as_deref().is_some_and(|n| !n.trim().is_empty());
    let is_first_for_idx = has_non_empty_name && announced_indices.insert(delta.index);
    let first_name = if is_first_for_idx { delta.name } else { None };
    let call_id = is_first_for_idx.then(|| delta.id.as_str().to_owned());
    let tool_type = is_first_for_idx.then(|| names::TOOL_TYPE_FUNCTION.to_owned());
    let arguments = (!delta.arguments_delta.is_empty()).then_some(delta.arguments_delta);
    if first_name.is_none() && arguments.is_none() {
        return None;
    }
    Some(ChatCompletionChunkDeltaToolCall {
        index: delta.index,
        id: call_id,
        tool_type,
        function: Some(FunctionCallDeltaPayload {
            name: first_name,
            arguments,
        }),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use flm_agent::{ToolCallDelta, ToolCallId};

    use super::build_incremental_tool_call_delta;

    fn make_delta(call_id: &ToolCallId, args_delta: &str) -> ToolCallDelta {
        ToolCallDelta {
            id: call_id.clone(),
            index: 0,
            name: Some("write_file".to_owned()),
            arguments_delta: args_delta.to_owned(),
            arguments_buffer: args_delta.to_owned(),
            is_complete: false,
            parsed_arguments: None,
        }
    }

    #[test]
    fn incremental_tool_call_delta_emits_header_only_once_per_index() {
        let mut announced = BTreeSet::new();
        let call_id = ToolCallId::new("call_0");

        let first = build_incremental_tool_call_delta(make_delta(&call_id, ""), &mut announced)
            .expect("first header chunk emitted");
        assert_eq!(first.id.as_deref(), Some("call_0"));
        assert_eq!(first.tool_type.as_deref(), Some("function"));
        let first_fn = first.function.expect("function payload");
        assert_eq!(first_fn.name.as_deref(), Some("write_file"));
        assert_eq!(first_fn.arguments, None);

        // Redundant empty-argument header chunk for the same index is suppressed.
        assert_eq!(
            build_incremental_tool_call_delta(make_delta(&call_id, ""), &mut announced),
            None
        );

        // Subsequent argument delta chunks omit id, type, and function.name per OpenAI SSE spec.
        let arg_chunk = build_incremental_tool_call_delta(
            make_delta(&call_id, "{\"path\":\"a.txt\"}"),
            &mut announced,
        )
        .expect("argument delta chunk emitted");
        assert_eq!(arg_chunk.id, None);
        assert_eq!(arg_chunk.tool_type, None);
        let arg_fn = arg_chunk.function.expect("function payload");
        assert_eq!(arg_fn.name, None);
        assert_eq!(arg_fn.arguments.as_deref(), Some("{\"path\":\"a.txt\"}"));
    }
}
