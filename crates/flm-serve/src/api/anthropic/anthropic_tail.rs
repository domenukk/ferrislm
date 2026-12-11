//! SSE Streaming emitter and background task for Anthropic Messages API.

#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    http::{HeaderValue, header},
    response::{IntoResponse, Response},
};
use flm_agent::{StreamEvent, StreamingToolParser};
use flm_tokenizer::chat_template::ToolSpec;
use serde::Serialize;

use crate::{
    api::{
        anthropic::AnthropicStreamConverter,
        stop_holdback::{StopHoldbackFilter, StopPushOutcome},
    },
    backend::InferenceBackend,
    detokenize::Utf8ByteDecoder,
    names,
    sse::CancelOnDrop,
    state::AppState,
};

pub(super) const EVENT_MESSAGE_START: &str = "message_start";
pub(super) const EVENT_CONTENT_BLOCK_START: &str = "content_block_start";
pub(super) const EVENT_CONTENT_BLOCK_DELTA: &str = "content_block_delta";
pub(super) const EVENT_CONTENT_BLOCK_STOP: &str = "content_block_stop";
pub(super) const EVENT_MESSAGE_DELTA: &str = "message_delta";
pub(super) const EVENT_MESSAGE_STOP: &str = "message_stop";
pub(super) const EVENT_ERROR: &str = "error";
pub(super) const ANTHROPIC_TYPE_MESSAGE: &str = "message";
const ANTHROPIC_ERROR_TYPE_API: &str = "api_error";
pub(super) const ANTHROPIC_THINKING_SIGNATURE: &str = "sig_ferrislm_v1";
const STOP_REASON_TOOL_USE: &str = "tool_use";
const STOP_REASON_STOP_SEQUENCE: &str = "stop_sequence";
const STOP_REASON_MAX_TOKENS: &str = "max_tokens";
const STOP_REASON_END_TURN: &str = "end_turn";
const DEFAULT_ANTHROPIC_TOOL_NAME: &str = "tool";
const MIME_TEXT_EVENT_STREAM: &str = "text/event-stream";
const ANTHROPIC_SSE_PING_FRAME: &[u8] = b"event: ping\ndata: {\"type\":\"ping\"}\n\n";
const DEFAULT_ANTHROPIC_PING_INTERVAL: Duration = Duration::from_secs(15);
const MIN_ANTHROPIC_PING_INTERVAL: Duration = Duration::from_millis(50);

fn resolve_anthropic_ping_interval(write_timeout: Duration) -> Duration {
    if write_timeout.is_zero() {
        return DEFAULT_ANTHROPIC_PING_INTERVAL;
    }
    let half_ms = match u64::try_from(write_timeout.as_millis().div_euclid(2)) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::debug!(error = %err, "write_timeout millis overflowed u64");
            15_000
        }
    };
    Duration::from_millis(half_ms)
        .min(DEFAULT_ANTHROPIC_PING_INTERVAL)
        .max(MIN_ANTHROPIC_PING_INTERVAL)
}

#[derive(Debug, Serialize)]
pub(super) struct EmptyJsonObject {}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicMessageStartUsage {
    pub(super) input_tokens: usize,
    pub(super) output_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicMessageStartBody<'a> {
    pub(super) id: &'a str,
    #[serde(rename = "type")]
    pub(super) message_type: &'static str,
    pub(super) role: &'static str,
    pub(super) model: &'a str,
    pub(super) content: [&'static str; 0],
    pub(super) stop_reason: Option<&'static str>,
    pub(super) stop_sequence: Option<&'static str>,
    pub(super) usage: AnthropicMessageStartUsage,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AnthropicSseContentBlock<'a> {
    Thinking {
        thinking: &'a str,
    },
    Text {
        text: &'a str,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: EmptyJsonObject,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum AnthropicSseBlockDelta<'a> {
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: &'a str },
    #[serde(rename = "signature_delta")]
    Signature { signature: &'a str },
    #[serde(rename = "text_delta")]
    Text { text: &'a str },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: &'a str },
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicMessageDeltaBody<'a> {
    pub(super) stop_reason: &'a str,
    pub(super) stop_sequence: Option<&'a str>,
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicMessageDeltaUsage {
    pub(super) output_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicSseErrorBody<'a> {
    #[serde(rename = "type")]
    pub(super) error_type: &'static str,
    pub(super) message: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AnthropicSseEvent<'a> {
    MessageStart {
        message: AnthropicMessageStartBody<'a>,
    },
    ContentBlockStart {
        index: usize,
        content_block: AnthropicSseContentBlock<'a>,
    },
    ContentBlockDelta {
        index: usize,
        delta: AnthropicSseBlockDelta<'a>,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: AnthropicMessageDeltaBody<'a>,
        usage: AnthropicMessageDeltaUsage,
    },
    MessageStop,
    Error {
        error: AnthropicSseErrorBody<'a>,
    },
}

impl AnthropicSseEvent<'_> {
    pub(super) const fn event_type(&self) -> &'static str {
        match self {
            Self::MessageStart { .. } => EVENT_MESSAGE_START,
            Self::ContentBlockStart { .. } => EVENT_CONTENT_BLOCK_START,
            Self::ContentBlockDelta { .. } => EVENT_CONTENT_BLOCK_DELTA,
            Self::ContentBlockStop { .. } => EVENT_CONTENT_BLOCK_STOP,
            Self::MessageDelta { .. } => EVENT_MESSAGE_DELTA,
            Self::MessageStop => EVENT_MESSAGE_STOP,
            Self::Error { .. } => EVENT_ERROR,
        }
    }
}

fn send_anthropic_sse_frame(
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, std::convert::Infallible>>,
    cancel_token: &AtomicBool,
    event: &AnthropicSseEvent<'_>,
) {
    if cancel_token.load(Ordering::Acquire) || tx.is_closed() {
        return;
    }
    let frame = AnthropicStreamConverter::format_sse_event(event);
    let item = Ok(axum::body::Bytes::from(frame));
    match crate::sse::send_blocking_with_bounded_backpressure(
        tx,
        item,
        crate::sse::STREAM_BACKPRESSURE_POLL_SLICE,
        crate::sse::MAX_STREAM_BACKPRESSURE_WAIT,
        || cancel_token.load(Ordering::Acquire) || tx.is_closed(),
    ) {
        crate::sse::BackpressureSendOutcome::Sent
        | crate::sse::BackpressureSendOutcome::Cancelled => {}
        crate::sse::BackpressureSendOutcome::Closed => {
            tracing::debug!("Anthropic SSE client disconnected");
            cancel_token.store(true, Ordering::Release);
        }
        crate::sse::BackpressureSendOutcome::TimedOut => {
            tracing::warn!("Anthropic SSE backpressure timed out; cancelling stalled stream");
            cancel_token.store(true, Ordering::Release);
        }
    }
}

pub(crate) struct AnthropicSseEmitter {
    tx: tokio::sync::mpsc::Sender<Result<axum::body::Bytes, std::convert::Infallible>>,
    cancel_token: Arc<AtomicBool>,
    next_block_index: usize,
    active_block_index: Option<usize>,
    text_block_open: bool,
    thinking_block_open: bool,
    saw_tool_calls: bool,
}

impl AnthropicSseEmitter {
    pub(crate) const fn new(
        tx: tokio::sync::mpsc::Sender<Result<axum::body::Bytes, std::convert::Infallible>>,
        cancel_token: Arc<AtomicBool>,
    ) -> Self {
        Self {
            tx,
            cancel_token,
            next_block_index: 0,
            active_block_index: None,
            text_block_open: false,
            thinking_block_open: false,
            saw_tool_calls: false,
        }
    }

    pub(crate) fn emit_message_start(&self, msg_id: &str, model: &str, input_tokens: usize) {
        send_anthropic_sse_frame(
            &self.tx,
            &self.cancel_token,
            &AnthropicSseEvent::MessageStart {
                message: AnthropicMessageStartBody {
                    id: msg_id,
                    message_type: ANTHROPIC_TYPE_MESSAGE,
                    role: names::ROLE_ASSISTANT,
                    model,
                    content: [],
                    stop_reason: None,
                    stop_sequence: None,
                    usage: AnthropicMessageStartUsage {
                        input_tokens,
                        output_tokens: 0,
                    },
                },
            },
        );
    }

    pub(crate) fn close_active_block(&mut self) {
        if let Some(idx) = self.active_block_index.take() {
            if self.thinking_block_open {
                send_anthropic_sse_frame(
                    &self.tx,
                    &self.cancel_token,
                    &AnthropicSseEvent::ContentBlockDelta {
                        index: idx,
                        delta: AnthropicSseBlockDelta::Signature {
                            signature: ANTHROPIC_THINKING_SIGNATURE,
                        },
                    },
                );
                self.thinking_block_open = false;
            }
            self.text_block_open = false;
            send_anthropic_sse_frame(
                &self.tx,
                &self.cancel_token,
                &AnthropicSseEvent::ContentBlockStop { index: idx },
            );
        }
    }

    pub(crate) fn handle_events(&mut self, events: Vec<StreamEvent>) {
        for ev in events {
            match ev {
                StreamEvent::Reasoning(think_chunk) if !think_chunk.is_empty() => {
                    let idx = if let (true, Some(active_idx)) =
                        (self.thinking_block_open, self.active_block_index)
                    {
                        active_idx
                    } else {
                        self.close_active_block();
                        let idx = self.next_block_index;
                        self.next_block_index = self.next_block_index.saturating_add(1);
                        self.active_block_index = Some(idx);
                        self.thinking_block_open = true;
                        send_anthropic_sse_frame(
                            &self.tx,
                            &self.cancel_token,
                            &AnthropicSseEvent::ContentBlockStart {
                                index: idx,
                                content_block: AnthropicSseContentBlock::Thinking { thinking: "" },
                            },
                        );
                        idx
                    };
                    send_anthropic_sse_frame(
                        &self.tx,
                        &self.cancel_token,
                        &AnthropicSseEvent::ContentBlockDelta {
                            index: idx,
                            delta: AnthropicSseBlockDelta::Thinking {
                                thinking: &think_chunk,
                            },
                        },
                    );
                }
                StreamEvent::Content(text_chunk) if !text_chunk.is_empty() => {
                    let idx = if let (true, Some(active_idx)) =
                        (self.text_block_open, self.active_block_index)
                    {
                        active_idx
                    } else {
                        self.close_active_block();
                        let idx = self.next_block_index;
                        self.next_block_index = self.next_block_index.saturating_add(1);
                        self.active_block_index = Some(idx);
                        self.text_block_open = true;
                        send_anthropic_sse_frame(
                            &self.tx,
                            &self.cancel_token,
                            &AnthropicSseEvent::ContentBlockStart {
                                index: idx,
                                content_block: AnthropicSseContentBlock::Text { text: "" },
                            },
                        );
                        idx
                    };
                    send_anthropic_sse_frame(
                        &self.tx,
                        &self.cancel_token,
                        &AnthropicSseEvent::ContentBlockDelta {
                            index: idx,
                            delta: AnthropicSseBlockDelta::Text { text: &text_chunk },
                        },
                    );
                }
                StreamEvent::ToolCall(tc) if tc.is_complete => {
                    self.close_active_block();
                    self.saw_tool_calls = true;
                    let idx = self.next_block_index;
                    self.next_block_index = self.next_block_index.saturating_add(1);
                    let call_id = format!("toolu_{:04x}", tc.index.saturating_add(1));
                    let name = tc
                        .name
                        .unwrap_or_else(|| DEFAULT_ANTHROPIC_TOOL_NAME.to_owned());
                    let args_str = tc
                        .parsed_arguments
                        .map_or_else(|| tc.arguments_buffer.clone(), |v| v.to_string());
                    send_anthropic_sse_frame(
                        &self.tx,
                        &self.cancel_token,
                        &AnthropicSseEvent::ContentBlockStart {
                            index: idx,
                            content_block: AnthropicSseContentBlock::ToolUse {
                                id: &call_id,
                                name: &name,
                                input: EmptyJsonObject {},
                            },
                        },
                    );
                    send_anthropic_sse_frame(
                        &self.tx,
                        &self.cancel_token,
                        &AnthropicSseEvent::ContentBlockDelta {
                            index: idx,
                            delta: AnthropicSseBlockDelta::InputJson {
                                partial_json: &args_str,
                            },
                        },
                    );
                    send_anthropic_sse_frame(
                        &self.tx,
                        &self.cancel_token,
                        &AnthropicSseEvent::ContentBlockStop { index: idx },
                    );
                }
                _ => {}
            }
        }
    }

    pub(crate) fn finish(
        &mut self,
        output_tokens: usize,
        max_tokens: usize,
        user_matched_stop: Option<&str>,
        stopped_on_internal_turn_close: bool,
    ) {
        self.close_active_block();
        let stop_reason = if self.saw_tool_calls {
            STOP_REASON_TOOL_USE
        } else if user_matched_stop.is_some() {
            STOP_REASON_STOP_SEQUENCE
        } else if stopped_on_internal_turn_close {
            STOP_REASON_END_TURN
        } else if output_tokens >= max_tokens {
            STOP_REASON_MAX_TOKENS
        } else {
            STOP_REASON_END_TURN
        };
        send_anthropic_sse_frame(
            &self.tx,
            &self.cancel_token,
            &AnthropicSseEvent::MessageDelta {
                delta: AnthropicMessageDeltaBody {
                    stop_reason,
                    stop_sequence: user_matched_stop,
                },
                usage: AnthropicMessageDeltaUsage { output_tokens },
            },
        );
        send_anthropic_sse_frame(
            &self.tx,
            &self.cancel_token,
            &AnthropicSseEvent::MessageStop,
        );
    }

    pub(crate) fn emit_error(&mut self, message: &str) {
        self.close_active_block();
        send_anthropic_sse_frame(
            &self.tx,
            &self.cancel_token,
            &AnthropicSseEvent::Error {
                error: AnthropicSseErrorBody {
                    error_type: ANTHROPIC_ERROR_TYPE_API,
                    message,
                },
            },
        );
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.tx.is_closed() || self.cancel_token.load(Ordering::Acquire)
    }
}

pub(crate) struct AnthropicStreamTask {
    pub(crate) prompt: String,
    pub(crate) prompt_plan: flm_tokenizer::PromptPlan,
    pub(crate) cfg: flm_common::GenerationConfig,
    pub(crate) max_tokens: usize,
    pub(crate) greedy: bool,
    pub(crate) tool_specs: Vec<ToolSpec>,
    pub(crate) stop_seqs: Vec<String>,
    pub(crate) internal_turn_close_marker: Option<String>,
    pub(crate) model: String,
    pub(crate) msg_id: String,
    pub(crate) input_tokens: usize,
    pub(crate) initial_thinking: bool,
    pub(crate) reasoning_budget: Option<usize>,
    pub(crate) budget_reservation: Option<crate::quota::TokenBudgetReservation>,
    pub(crate) resolved_backend: Option<Arc<dyn InferenceBackend>>,
}

pub(crate) fn spawn_anthropic_sse_stream(
    state: Arc<AppState>,
    mut task: AnthropicStreamTask,
) -> Response {
    let ping_interval = resolve_anthropic_ping_interval(state.config.write_timeout);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));
    let cancel_worker = Arc::clone(&cancel_token);
    let req_guard = crate::state::RequestGuard::new(Arc::clone(&state), Arc::clone(&cancel_worker));
    let (tx, rx) =
        tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(256);
    tokio::task::spawn_blocking(move || {
        let prefill_cancel_guard =
            flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(&cancel_worker));
        let mut emitter = AnthropicSseEmitter::new(tx, Arc::clone(&cancel_worker));
        emitter.emit_message_start(&task.msg_id, &task.model, task.input_tokens);
        let mut utf8_decoder = Utf8ByteDecoder::new();
        let mut parser = StreamingToolParser::new()
            .with_initial_thinking(task.initial_thinking)
            .with_tools(task.tool_specs.clone());
        let mut output_tokens = 0usize;
        let mut stop_filter = StopHoldbackFilter::new(task.stop_seqs.clone());
        let mut matched_stop: Option<String> = None;

        let infer_guard = state.acquire_inference_lock();
        state.track_prompt_tokens(task.input_tokens);
        let active_backend = task
            .resolved_backend
            .as_deref()
            .unwrap_or_else(|| state.backend.as_ref());
        let dfa =
            crate::api::reasoning_budget::model_has_thinking_channel(active_backend).then(|| {
                crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                    task.reasoning_budget,
                    active_backend,
                )
            });
        let gen_res = crate::api::reasoning_budget::with_active_thinking_dfa(dfa, || {
            active_backend.generate_stream_with_plan(
                &task.prompt,
                &crate::backend::StreamGenerationOptions {
                    prompt_plan: &task.prompt_plan,
                    config: Some(&task.cfg),
                    max_tokens: Some(task.max_tokens),
                    seed: None,
                    greedy: task.greedy,
                    tools: &task.tool_specs,
                    tool_choice: None,
                    session_id: None,
                },
                &mut |tok_str, tok_id| {
                    if tok_id == u32::MAX {
                        return Ok(false);
                    }
                    if state.is_shutting_down()
                        || cancel_worker.load(Ordering::Acquire)
                        || emitter.is_closed()
                    {
                        cancel_worker.store(true, Ordering::Release);
                        return Ok(false);
                    }
                    output_tokens = output_tokens.saturating_add(1);
                    if let Some(decoded) = utf8_decoder.feed_token(tok_str) {
                        match stop_filter.push(&decoded) {
                            StopPushOutcome::Continue { emit } => {
                                if !emit.is_empty() {
                                    emitter.handle_events(parser.push(&emit));
                                }
                            }
                            StopPushOutcome::Stopped {
                                prefix,
                                matched_stop: stop_seq,
                            } => {
                                if !prefix.is_empty() {
                                    emitter.handle_events(parser.push(&prefix));
                                }
                                matched_stop = Some(stop_seq);
                                return Ok(false);
                            }
                        }
                    }
                    if cancel_worker.load(Ordering::Acquire) || emitter.is_closed() {
                        cancel_worker.store(true, Ordering::Release);
                        return Ok(false);
                    }
                    Ok(output_tokens < task.max_tokens)
                },
            )
        });
        state.track_completion_tokens(output_tokens);
        drop(infer_guard);
        drop(prefill_cancel_guard);

        if let Some(ref mut reservation) = task.budget_reservation {
            let total_u64 = (task.input_tokens.saturating_add(output_tokens)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "committed anthropic streaming messages quota usage"
            );
        }
        if let Err(err) = gen_res {
            tracing::warn!(error = %err, "Anthropic stream generation returned error");
            if !cancel_worker.load(Ordering::Acquire) && !emitter.is_closed() {
                emitter.emit_error(&err);
            }
            drop(req_guard);
            return;
        }
        if !cancel_worker.load(Ordering::Acquire) && !emitter.is_closed() {
            if matched_stop.is_none() && !stop_filter.is_stopped() {
                if let Some(flushed_utf8) = utf8_decoder.flush() {
                    match stop_filter.push(&flushed_utf8) {
                        StopPushOutcome::Continue { emit } => {
                            if !emit.is_empty() {
                                emitter.handle_events(parser.push(&emit));
                            }
                        }
                        StopPushOutcome::Stopped {
                            prefix,
                            matched_stop: stop_seq,
                        } => {
                            if !prefix.is_empty() {
                                emitter.handle_events(parser.push(&prefix));
                            }
                            matched_stop = Some(stop_seq);
                        }
                    }
                }
                if matched_stop.is_none() {
                    match stop_filter.finish() {
                        StopPushOutcome::Continue { emit } => {
                            if !emit.is_empty() {
                                emitter.handle_events(parser.push(&emit));
                            }
                        }
                        StopPushOutcome::Stopped {
                            prefix,
                            matched_stop: stop_seq,
                        } => {
                            if !prefix.is_empty() {
                                emitter.handle_events(parser.push(&prefix));
                            }
                            matched_stop = Some(stop_seq);
                        }
                    }
                }
            }
            let (user_matched_stop, stopped_on_internal_turn_close) = match matched_stop.as_deref()
            {
                Some(seq) if task.internal_turn_close_marker.as_deref() == Some(seq) => {
                    (None, true)
                }
                Some(seq) => (Some(seq), false),
                None => (None, false),
            };
            emitter.handle_events(parser.finish());
            emitter.finish(
                output_tokens,
                task.max_tokens,
                user_matched_stop,
                stopped_on_internal_turn_close,
            );
        }
        drop(req_guard);
    });

    let body_stream = futures::stream::unfold(
        (rx, cancel_guard, ping_interval),
        |(mut rx, guard, interval)| async move {
            tokio::select! {
                biased;
                maybe_chunk = rx.recv() => maybe_chunk.map(|chunk| (chunk, (rx, guard, interval))),
                () = tokio::time::sleep(interval) => Some((
                    Ok(axum::body::Bytes::from_static(ANTHROPIC_SSE_PING_FRAME)),
                    (rx, guard, interval),
                )),
            }
        },
    );
    let mut res = axum::body::Body::from_stream(body_stream).into_response();
    res.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(MIME_TEXT_EVENT_STREAM),
    );
    res
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use axum::{body::Body, http::Request};
    use flm_common::GenerationConfig;
    use tower::ServiceExt;

    use crate::{
        api::anthropic::{AnthropicMessageContent, AnthropicMessageParam, MessagesRequest},
        backend::InferenceBackend,
        config::ServeConfig,
        router::build_router,
        state::AppState,
    };

    #[derive(Debug)]
    struct ScriptedAnthropicBackend {
        tokens: Vec<String>,
        saw_off_async_worker: Arc<AtomicBool>,
        async_tid: std::thread::ThreadId,
    }

    impl InferenceBackend for ScriptedAnthropicBackend {
        fn model_name(&self) -> &'static str {
            "scripted-anthropic-test"
        }

        fn chat_template_style(
            &self,
        ) -> Result<crate::backend::ChatTemplateStyle, crate::backend::ChatTemplateStyleError>
        {
            Ok(crate::backend::ChatTemplateStyle::ChatMl)
        }

        fn model_descriptor(&self) -> crate::backend::ModelDescriptor {
            crate::backend::ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            Some(4096)
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![11, 22, 33, 44])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok(self.tokens.concat())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
        }

        fn generate_stream(
            &self,
            _prompt: &str,
            _config: Option<&GenerationConfig>,
            _max_tokens: Option<usize>,
            _seed: Option<u64>,
            _greedy: bool,
            callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
        ) -> Result<String, String> {
            if std::thread::current().id() != self.async_tid {
                self.saw_off_async_worker.store(true, Ordering::Release);
            }
            let mut full = String::new();
            for (idx, tok) in self.tokens.iter().enumerate() {
                full.push_str(tok);
                let tok_id = u32::try_from(idx + 1).map_err(|e| e.to_string())?;
                if !callback(tok, tok_id)? {
                    break;
                }
            }
            Ok(full)
        }

        fn adapter_name(&self) -> String {
            crate::names::MOCK_ADAPTER_NAME.to_owned()
        }
    }

    fn make_messages_req(stream: bool, stop_sequences: Vec<String>) -> MessagesRequest {
        MessagesRequest {
            model: Some("scripted-anthropic-test".to_owned()),
            messages: vec![AnthropicMessageParam {
                role: "user".to_owned(),
                content: AnthropicMessageContent::Text("say hello".to_owned()),
            }],
            max_tokens: Some(32),
            system: None,
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: None,
            stream: Some(stream),
            stop_sequences: Some(stop_sequences),
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
        }
    }

    #[tokio::test]
    async fn test_anthropic_sse_stop_sequence_emits_closing_frames_and_tracks_metrics() {
        let saw_off = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(ScriptedAnthropicBackend {
            tokens: vec![
                "hello ".to_owned(),
                "world".to_owned(),
                "<ST".to_owned(),
                "OP>".to_owned(),
                "trailing-must-not-appear".to_owned(),
            ],
            saw_off_async_worker: Arc::clone(&saw_off),
            async_tid: std::thread::current().id(),
        });
        let state = Arc::new(AppState::new(backend, ServeConfig::default()));
        let app = build_router(Arc::clone(&state));

        let body = serde_json::to_string(&make_messages_req(true, vec!["<STOP>".to_owned()]))
            .expect("serialize request");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("build request");

        let resp = app.oneshot(req).await.expect("oneshot");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let raw_bytes = axum::body::to_bytes(resp.into_body(), 131_072)
            .await
            .expect("read SSE body");
        let sse = String::from_utf8(raw_bytes.to_vec()).expect("utf8 SSE");

        assert!(
            sse.contains("event: message_start\n"),
            "missing message_start: {sse}"
        );
        assert!(
            sse.contains("event: content_block_stop\n"),
            "stop-sequence match must emit content_block_stop: {sse}"
        );
        assert!(
            sse.contains("event: message_delta\n"),
            "stop-sequence match must emit message_delta: {sse}"
        );
        assert!(
            sse.contains("\"stop_reason\":\"stop_sequence\""),
            "message_delta must report stop_reason=stop_sequence: {sse}"
        );
        assert!(
            sse.contains("\"stop_sequence\":\"<STOP>\""),
            "message_delta must report matched stop_sequence: {sse}"
        );
        assert!(
            sse.contains("event: message_stop\n"),
            "stop-sequence match must emit message_stop: {sse}"
        );
        assert!(
            !sse.contains("trailing-must-not-appear"),
            "tokens after stop sequence must not leak into SSE stream: {sse}"
        );
        assert_eq!(state.total_requests.load(Ordering::Acquire), 1);
        assert_eq!(state.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(state.total_prompt_tokens.load(Ordering::Acquire), 4);
        assert_eq!(state.total_completion_tokens.load(Ordering::Acquire), 4);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_anthropic_non_stream_runs_on_blocking_pool_tracks_metrics_and_stop_window() {
        let saw_off = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(ScriptedAnthropicBackend {
            tokens: vec![
                "alpha ".to_owned(),
                "beta".to_owned(),
                "##E".to_owned(),
                "ND##".to_owned(),
                "ignored".to_owned(),
            ],
            saw_off_async_worker: Arc::clone(&saw_off),
            async_tid: std::thread::current().id(),
        });
        let state = Arc::new(AppState::new(backend, ServeConfig::default()));
        let app = build_router(Arc::clone(&state));

        let body = serde_json::to_string(&make_messages_req(false, vec!["##END##".to_owned()]))
            .expect("serialize request");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("build request");

        let resp = app.oneshot(req).await.expect("oneshot");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 65_536)
            .await
            .expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("parse json");

        assert!(
            saw_off.load(Ordering::Acquire),
            "non-streaming POST /v1/messages must execute generation on spawn_blocking worker thread"
        );
        assert_eq!(json["stop_reason"], "stop_sequence");
        assert_eq!(json["stop_sequence"], "##END##");
        assert_eq!(json["content"][0]["text"], "alpha beta");
        assert_eq!(state.total_requests.load(Ordering::Acquire), 1);
        assert_eq!(state.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(state.total_prompt_tokens.load(Ordering::Acquire), 4);
        assert_eq!(state.total_completion_tokens.load(Ordering::Acquire), 4);
    }
}
