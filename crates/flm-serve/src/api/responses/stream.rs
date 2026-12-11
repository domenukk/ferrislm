//! Streaming SSE emitter and background worker for `POST /v1/responses` (`L106.C.1`, `L174.D.1`).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    body::Bytes,
    http::{HeaderValue, header},
    response::{IntoResponse, Response},
};
use flm_agent::{StreamEvent, StreamingToolParser, ToolCallId};
use flm_tokenizer::{PromptPlan, ToolSpec};
use serde::Serialize;

use super::{CompletedResponseDto, ResponseUsageDto, build_response_output_items};
use crate::{
    detokenize::Utf8ByteDecoder, names, quota::TokenBudgetReservation, sse::CancelOnDrop,
    state::AppState,
};

const SSE_CHANNEL_CAPACITY: usize = 256;
const MIN_KEEPALIVE_MILLIS: u64 = 25;
const MIME_TEXT_EVENT_STREAM: &str = "text/event-stream";
const DEFAULT_TOOL_NAME: &str = "tool";

const EVENT_RESPONSE_CREATED: &str = "response.created";
const EVENT_RESPONSE_IN_PROGRESS: &str = "response.in_progress";
const EVENT_OUTPUT_ITEM_ADDED: &str = "response.output_item.added";
const EVENT_OUTPUT_ITEM_DONE: &str = "response.output_item.done";
const EVENT_CONTENT_PART_ADDED: &str = "response.content_part.added";
const EVENT_CONTENT_PART_DONE: &str = "response.content_part.done";
const EVENT_OUTPUT_TEXT_DELTA: &str = "response.output_text.delta";
const EVENT_OUTPUT_TEXT_DONE: &str = "response.output_text.done";
const EVENT_REASONING_SUMMARY_DELTA: &str = "response.reasoning_summary_text.delta";
const EVENT_REASONING_SUMMARY_DONE: &str = "response.reasoning_summary_text.done";
const EVENT_FUNCTION_CALL_ARGS_DELTA: &str = "response.function_call_arguments.delta";
const EVENT_FUNCTION_CALL_ARGS_DONE: &str = "response.function_call_arguments.done";
const EVENT_RESPONSE_COMPLETED: &str = "response.completed";
const EVENT_RESPONSE_FAILED: &str = "response.failed";
const EVENT_ERROR: &str = "error";

const OBJECT_RESPONSE: &str = "response";
const STATUS_IN_PROGRESS: &str = "in_progress";
const STATUS_COMPLETED: &str = "completed";
const STATUS_FAILED: &str = "failed";
const ITEM_TYPE_MESSAGE: &str = "message";
const ITEM_TYPE_REASONING: &str = "reasoning";
const ITEM_TYPE_FUNCTION_CALL: &str = "function_call";
const PART_TYPE_OUTPUT_TEXT: &str = "output_text";
const PART_TYPE_SUMMARY_TEXT: &str = "summary_text";
const SSE_EVENT_PREFIX: &str = "event: ";
const SSE_DATA_PREFIX: &str = "\ndata: ";
const SSE_FRAME_SUFFIX: &str = "\n\n";

#[derive(Debug, Serialize)]
struct ResponsesSseEnvelope<'a, T> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    #[serde(flatten)]
    body: &'a T,
}

#[derive(Debug, Serialize)]
struct ResponseWrapperBody<T> {
    response: T,
}

#[derive(Debug, Serialize)]
struct ResponseStreamErrorDetailDto<'a> {
    code: &'static str,
    message: &'a str,
}

#[derive(Debug, Serialize)]
struct ResponseErrorEventBody<'a> {
    code: &'static str,
    message: &'a str,
    error: ResponseStreamErrorDetailDto<'a>,
}

#[derive(Debug, Serialize)]
struct FailedResponseDto<'a> {
    id: &'a str,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    model: &'a str,
    error: ResponseStreamErrorDetailDto<'a>,
    output: &'static [&'static str],
    usage: ResponseUsageDto,
}

#[derive(Debug, Serialize)]
struct ResponseCreatedHeaderDto<'a> {
    id: &'a str,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    model: &'a str,
    output: &'static [&'static str],
}

#[derive(Debug, Serialize)]
struct ResponseInProgressHeaderDto<'a> {
    id: &'a str,
    object: &'static str,
    status: &'static str,
    model: &'a str,
}

#[derive(Debug, Serialize)]
struct OutputTextPartRef<'a> {
    #[serde(rename = "type")]
    part_type: &'static str,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct SummaryTextPartRef<'a> {
    #[serde(rename = "type")]
    part_type: &'static str,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct MessageStreamItemDto<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    item_type: &'static str,
    role: &'static str,
    status: &'static str,
    content: &'a [OutputTextPartRef<'a>],
}

#[derive(Debug, Serialize)]
struct ReasoningStreamItemDto<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    item_type: &'static str,
    status: &'static str,
    summary: &'a [SummaryTextPartRef<'a>],
}

#[derive(Debug, Serialize)]
struct OutputItemEventBody<T> {
    output_index: usize,
    item: T,
}

#[derive(Debug, Serialize)]
struct ContentPartEventBody<'a> {
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    part: OutputTextPartRef<'a>,
}

#[derive(Debug, Serialize)]
struct ReasoningSummaryTextDeltaBody<'a> {
    item_id: &'a str,
    output_index: usize,
    summary_index: usize,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct ReasoningSummaryTextDoneBody<'a> {
    item_id: &'a str,
    output_index: usize,
    summary_index: usize,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct OutputTextDeltaBody<'a> {
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct OutputTextDoneBody<'a> {
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct FunctionCallSseItem<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    item_type: &'static str,
    status: &'static str,
    call_id: &'a str,
    name: &'a str,
    arguments: &'a str,
}

#[derive(Debug, Serialize)]
struct FunctionCallItemEnvelope<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    output_index: usize,
    item: FunctionCallSseItem<'a>,
}

#[derive(Debug, Serialize)]
struct FunctionCallArgumentsDeltaEnvelope<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    call_id: &'a str,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct FunctionCallArgumentsDoneEnvelope<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    call_id: &'a str,
    name: &'a str,
    arguments: &'a str,
}

pub(super) struct ResponsesStreamLaunch {
    pub resp_id: String,
    pub req_seq: u64,
    pub model: String,
    pub created_at: u64,
    pub prompt: String,
    pub prompt_plan: PromptPlan,
    pub gen_cfg: flm_common::GenerationConfig,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub greedy: bool,
    pub initial_thinking: bool,
    pub input_tokens: usize,
    pub tool_specs: Vec<ToolSpec>,
    pub session_id: Option<String>,
    pub tenant_key: String,
    pub root_session_id: String,
    pub messages: Vec<flm_tokenizer::chat_template::ChatMessage>,
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
    pub budget_reservation: Option<TokenBudgetReservation>,
    pub resolved_backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
}

struct ResponsesSseEmitter {
    tx: tokio::sync::mpsc::Sender<Result<Bytes, Infallible>>,
    cancel_token: Arc<AtomicBool>,
    seq: u64,
    resp_id: String,
    rs_item_id: String,
    msg_item_id: String,
    model: String,
    created_at: u64,
    output_index: usize,
    reasoning_started: bool,
    reasoning_closed: bool,
    content_started: bool,
    reasoning_acc: String,
    content_acc: String,
    tool_names_by_id: HashMap<ToolCallId, String>,
    tool_calls_acc: Vec<(String, String, String)>,
    output_tokens: usize,
    disconnected: bool,
}

impl ResponsesSseEmitter {
    fn new(
        tx: tokio::sync::mpsc::Sender<Result<Bytes, Infallible>>,
        cancel_token: Arc<AtomicBool>,
        resp_id: String,
        model: String,
        created_at: u64,
    ) -> Self {
        let rs_item_id = format!("rs_{resp_id}");
        let msg_item_id = format!("msg_{resp_id}");
        Self {
            tx,
            cancel_token,
            seq: 0,
            resp_id,
            rs_item_id,
            msg_item_id,
            model,
            created_at,
            output_index: 0,
            reasoning_started: false,
            reasoning_closed: false,
            content_started: false,
            reasoning_acc: String::new(),
            content_acc: String::new(),
            tool_names_by_id: HashMap::new(),
            tool_calls_acc: Vec::new(),
            output_tokens: 0,
            disconnected: false,
        }
    }

    fn is_disconnected(&self) -> bool {
        self.disconnected || self.tx.is_closed() || self.cancel_token.load(Ordering::Acquire)
    }

    fn emit_header(&mut self) {
        emit_responses_sse(
            &self.tx,
            &mut self.seq,
            &mut self.disconnected,
            EVENT_RESPONSE_CREATED,
            &ResponseWrapperBody {
                response: ResponseCreatedHeaderDto {
                    id: &self.resp_id,
                    object: OBJECT_RESPONSE,
                    created_at: self.created_at,
                    status: STATUS_IN_PROGRESS,
                    model: &self.model,
                    output: &[],
                },
            },
        );
        emit_responses_sse(
            &self.tx,
            &mut self.seq,
            &mut self.disconnected,
            EVENT_RESPONSE_IN_PROGRESS,
            &ResponseWrapperBody {
                response: ResponseInProgressHeaderDto {
                    id: &self.resp_id,
                    object: OBJECT_RESPONSE,
                    status: STATUS_IN_PROGRESS,
                    model: &self.model,
                },
            },
        );
    }

    fn open_message_item_if_needed(&mut self) {
        if !self.content_started {
            self.content_started = true;
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_OUTPUT_ITEM_ADDED,
                &OutputItemEventBody {
                    output_index: self.output_index,
                    item: MessageStreamItemDto {
                        id: &self.msg_item_id,
                        item_type: ITEM_TYPE_MESSAGE,
                        role: names::ROLE_ASSISTANT,
                        status: STATUS_IN_PROGRESS,
                        content: &[],
                    },
                },
            );
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_CONTENT_PART_ADDED,
                &ContentPartEventBody {
                    item_id: &self.msg_item_id,
                    output_index: self.output_index,
                    content_index: 0,
                    part: OutputTextPartRef {
                        part_type: PART_TYPE_OUTPUT_TEXT,
                        text: "",
                    },
                },
            );
        }
    }

    fn close_reasoning_if_open(&mut self) {
        if self.reasoning_started && !self.reasoning_closed {
            self.reasoning_closed = true;
            let trimmed = self.reasoning_acc.trim();
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_REASONING_SUMMARY_DONE,
                &ReasoningSummaryTextDoneBody {
                    item_id: &self.rs_item_id,
                    output_index: self.output_index,
                    summary_index: 0,
                    text: trimmed,
                },
            );
            let summary_parts = [SummaryTextPartRef {
                part_type: PART_TYPE_SUMMARY_TEXT,
                text: trimmed,
            }];
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_OUTPUT_ITEM_DONE,
                &OutputItemEventBody {
                    output_index: self.output_index,
                    item: ReasoningStreamItemDto {
                        id: &self.rs_item_id,
                        item_type: ITEM_TYPE_REASONING,
                        status: STATUS_COMPLETED,
                        summary: &summary_parts,
                    },
                },
            );
            self.output_index = self.output_index.saturating_add(1);
        }
    }

    fn handle_events(&mut self, events: Vec<StreamEvent>) {
        for ev in events {
            match ev {
                StreamEvent::Reasoning(r) if !r.is_empty() => {
                    if !self.reasoning_started {
                        self.reasoning_started = true;
                        emit_responses_sse(
                            &self.tx,
                            &mut self.seq,
                            &mut self.disconnected,
                            EVENT_OUTPUT_ITEM_ADDED,
                            &OutputItemEventBody {
                                output_index: self.output_index,
                                item: ReasoningStreamItemDto {
                                    id: &self.rs_item_id,
                                    item_type: ITEM_TYPE_REASONING,
                                    status: STATUS_IN_PROGRESS,
                                    summary: &[],
                                },
                            },
                        );
                    }
                    self.reasoning_acc.push_str(&r);
                    emit_responses_sse(
                        &self.tx,
                        &mut self.seq,
                        &mut self.disconnected,
                        EVENT_REASONING_SUMMARY_DELTA,
                        &ReasoningSummaryTextDeltaBody {
                            item_id: &self.rs_item_id,
                            output_index: self.output_index,
                            summary_index: 0,
                            delta: &r,
                        },
                    );
                }
                StreamEvent::Content(c) if !c.is_empty() => {
                    self.close_reasoning_if_open();
                    self.open_message_item_if_needed();
                    self.content_acc.push_str(&c);
                    emit_responses_sse(
                        &self.tx,
                        &mut self.seq,
                        &mut self.disconnected,
                        EVENT_OUTPUT_TEXT_DELTA,
                        &OutputTextDeltaBody {
                            item_id: &self.msg_item_id,
                            output_index: self.output_index,
                            content_index: 0,
                            delta: &c,
                        },
                    );
                }
                StreamEvent::ToolCall(tc) => {
                    if let Some(ref name) = tc.name
                        && !name.is_empty()
                    {
                        self.tool_names_by_id.insert(tc.id.clone(), name.clone());
                    }
                    if tc.is_complete {
                        let call_id = format!("call_{:04x}", tc.index.saturating_add(1));
                        let name = tc
                            .name
                            .or_else(|| self.tool_names_by_id.get(&tc.id).cloned())
                            .unwrap_or_else(|| DEFAULT_TOOL_NAME.to_owned());
                        let args_str = tc
                            .parsed_arguments
                            .map_or_else(|| tc.arguments_buffer.clone(), |v| v.to_string());
                        self.tool_calls_acc.push((call_id, name, args_str));
                    }
                }
                StreamEvent::Reasoning(_) | StreamEvent::Content(_) => {}
            }
        }
    }

    fn emit_final_message_if_needed(&mut self, clean_content: &str) {
        if self.content_started || (!clean_content.is_empty() || self.tool_calls_acc.is_empty()) {
            let was_started = self.content_started;
            self.open_message_item_if_needed();
            if !was_started {
                emit_responses_sse(
                    &self.tx,
                    &mut self.seq,
                    &mut self.disconnected,
                    EVENT_OUTPUT_TEXT_DELTA,
                    &OutputTextDeltaBody {
                        item_id: &self.msg_item_id,
                        output_index: self.output_index,
                        content_index: 0,
                        delta: clean_content,
                    },
                );
            }
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_OUTPUT_TEXT_DONE,
                &OutputTextDoneBody {
                    item_id: &self.msg_item_id,
                    output_index: self.output_index,
                    content_index: 0,
                    text: clean_content,
                },
            );
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_CONTENT_PART_DONE,
                &ContentPartEventBody {
                    item_id: &self.msg_item_id,
                    output_index: self.output_index,
                    content_index: 0,
                    part: OutputTextPartRef {
                        part_type: PART_TYPE_OUTPUT_TEXT,
                        text: clean_content,
                    },
                },
            );
            let final_parts = [OutputTextPartRef {
                part_type: PART_TYPE_OUTPUT_TEXT,
                text: clean_content,
            }];
            emit_responses_sse(
                &self.tx,
                &mut self.seq,
                &mut self.disconnected,
                EVENT_OUTPUT_ITEM_DONE,
                &OutputItemEventBody {
                    output_index: self.output_index,
                    item: MessageStreamItemDto {
                        id: &self.msg_item_id,
                        item_type: ITEM_TYPE_MESSAGE,
                        role: names::ROLE_ASSISTANT,
                        status: STATUS_COMPLETED,
                        content: &final_parts,
                    },
                },
            );
            self.output_index = self.output_index.saturating_add(1);
        }
    }

    fn finish(&mut self, req_seq: u64, input_tokens: usize) {
        self.close_reasoning_if_open();
        let clean_content = self.content_acc.trim().to_owned();
        self.emit_final_message_if_needed(&clean_content);

        let mut tc_frames = String::new();
        push_tool_calls_sse(
            &mut tc_frames,
            &mut self.seq,
            &self.resp_id,
            self.output_index,
            &self.tool_calls_acc,
        );
        if !tc_frames.is_empty()
            && let Err(err) = self.tx.blocking_send(Ok(Bytes::from(tc_frames)))
        {
            tracing::debug!(error = %err, "Responses tool_calls SSE client disconnected");
        }

        let reasoning_opt =
            (!self.reasoning_acc.trim().is_empty()).then(|| self.reasoning_acc.trim().to_owned());
        let output_items = build_response_output_items(
            req_seq,
            reasoning_opt.as_deref(),
            &clean_content,
            &self.tool_calls_acc,
        );
        emit_responses_sse(
            &self.tx,
            &mut self.seq,
            &mut self.disconnected,
            EVENT_RESPONSE_COMPLETED,
            &ResponseWrapperBody {
                response: CompletedResponseDto {
                    id: &self.resp_id,
                    object: OBJECT_RESPONSE,
                    created_at: self.created_at,
                    status: STATUS_COMPLETED,
                    model: &self.model,
                    output: output_items,
                    output_text: &clean_content,
                    usage: ResponseUsageDto {
                        input: input_tokens,
                        output: self.output_tokens,
                        total: input_tokens.saturating_add(self.output_tokens),
                    },
                },
            },
        );
    }

    fn emit_failed(&mut self, err_msg: &str, input_tokens: usize) {
        emit_responses_sse(
            &self.tx,
            &mut self.seq,
            &mut self.disconnected,
            EVENT_ERROR,
            &ResponseErrorEventBody {
                code: names::ERROR_TYPE_SERVER,
                message: err_msg,
                error: ResponseStreamErrorDetailDto {
                    code: names::ERROR_TYPE_SERVER,
                    message: err_msg,
                },
            },
        );
        emit_responses_sse(
            &self.tx,
            &mut self.seq,
            &mut self.disconnected,
            EVENT_RESPONSE_FAILED,
            &ResponseWrapperBody {
                response: FailedResponseDto {
                    id: &self.resp_id,
                    object: OBJECT_RESPONSE,
                    created_at: self.created_at,
                    status: STATUS_FAILED,
                    model: &self.model,
                    error: ResponseStreamErrorDetailDto {
                        code: names::ERROR_TYPE_SERVER,
                        message: err_msg,
                    },
                    output: &[],
                    usage: ResponseUsageDto {
                        input: input_tokens,
                        output: self.output_tokens,
                        total: input_tokens.saturating_add(self.output_tokens),
                    },
                },
            },
        );
    }
}

fn emit_responses_sse<T: Serialize>(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, Infallible>>,
    seq: &mut u64,
    disconnected: &mut bool,
    event_type: &'static str,
    body: &T,
) {
    if *disconnected || tx.is_closed() {
        *disconnected = true;
        return;
    }
    let current = *seq;
    *seq = seq.saturating_add(1);
    let mut frame = String::new();
    append_serialized_sse_frame(
        &mut frame,
        event_type,
        &ResponsesSseEnvelope {
            event_type,
            sequence_number: current,
            body,
        },
    );
    let payload_msg = Ok(Bytes::from(frame));
    match crate::sse::send_blocking_with_bounded_backpressure(
        tx,
        payload_msg,
        crate::sse::STREAM_BACKPRESSURE_POLL_SLICE,
        crate::sse::MAX_STREAM_BACKPRESSURE_WAIT,
        || *disconnected || tx.is_closed(),
    ) {
        crate::sse::BackpressureSendOutcome::Sent => {}
        crate::sse::BackpressureSendOutcome::Cancelled => {
            *disconnected = true;
        }
        crate::sse::BackpressureSendOutcome::Closed => {
            tracing::debug!("Responses SSE client disconnected");
            *disconnected = true;
        }
        crate::sse::BackpressureSendOutcome::TimedOut => {
            tracing::warn!(
                "Responses SSE client backpressure timed out; disconnecting slow stream"
            );
            *disconnected = true;
        }
    }
}

fn append_serialized_sse_frame<T: Serialize>(
    frames: &mut String,
    event_type: &'static str,
    payload: &T,
) {
    match serde_json::to_string(payload) {
        Ok(json_body) => {
            frames.push_str(SSE_EVENT_PREFIX);
            frames.push_str(event_type);
            frames.push_str(SSE_DATA_PREFIX);
            frames.push_str(&json_body);
            frames.push_str(SSE_FRAME_SUFFIX);
        }
        Err(err) => {
            tracing::error!(error = %err, event_type, "Failed to serialize Responses tool SSE event");
        }
    }
}

pub(crate) fn push_tool_calls_sse(
    frames: &mut String,
    seq: &mut u64,
    resp_id: &str,
    mut output_index: usize,
    tool_calls: &[(String, String, String)],
) {
    for (idx, (call_id, name, args_str)) in tool_calls.iter().enumerate() {
        let item_id = format!("fc_{resp_id}_{idx}");

        let added_seq = *seq;
        *seq = seq.saturating_add(1);
        let added_ev = FunctionCallItemEnvelope {
            event_type: EVENT_OUTPUT_ITEM_ADDED,
            sequence_number: added_seq,
            output_index,
            item: FunctionCallSseItem {
                id: &item_id,
                item_type: ITEM_TYPE_FUNCTION_CALL,
                status: STATUS_IN_PROGRESS,
                call_id,
                name,
                arguments: "",
            },
        };
        append_serialized_sse_frame(frames, EVENT_OUTPUT_ITEM_ADDED, &added_ev);

        let delta_seq = *seq;
        *seq = seq.saturating_add(1);
        let delta_ev = FunctionCallArgumentsDeltaEnvelope {
            event_type: EVENT_FUNCTION_CALL_ARGS_DELTA,
            sequence_number: delta_seq,
            item_id: &item_id,
            output_index,
            call_id,
            delta: args_str,
        };
        append_serialized_sse_frame(frames, EVENT_FUNCTION_CALL_ARGS_DELTA, &delta_ev);

        let done_args_seq = *seq;
        *seq = seq.saturating_add(1);
        let done_args_ev = FunctionCallArgumentsDoneEnvelope {
            event_type: EVENT_FUNCTION_CALL_ARGS_DONE,
            sequence_number: done_args_seq,
            item_id: &item_id,
            output_index,
            call_id,
            name,
            arguments: args_str,
        };
        append_serialized_sse_frame(frames, EVENT_FUNCTION_CALL_ARGS_DONE, &done_args_ev);

        let done_item_seq = *seq;
        *seq = seq.saturating_add(1);
        let done_item_ev = FunctionCallItemEnvelope {
            event_type: EVENT_OUTPUT_ITEM_DONE,
            sequence_number: done_item_seq,
            output_index,
            item: FunctionCallSseItem {
                id: &item_id,
                item_type: ITEM_TYPE_FUNCTION_CALL,
                status: STATUS_COMPLETED,
                call_id,
                name,
                arguments: args_str,
            },
        };
        append_serialized_sse_frame(frames, EVENT_OUTPUT_ITEM_DONE, &done_item_ev);

        output_index = output_index.saturating_add(1);
    }
}

fn build_keepalive_sse_response(
    state: &AppState,
    rx: tokio::sync::mpsc::Receiver<Result<Bytes, Infallible>>,
    cancel_guard: CancelOnDrop,
) -> Response {
    let keepalive_interval = state
        .config
        .read_timeout
        .min(Duration::from_secs(
            crate::config::DEFAULT_SSE_KEEPALIVE_SECS,
        ))
        .max(Duration::from_millis(MIN_KEEPALIVE_MILLIS));
    let body_stream = futures::stream::unfold(
        (rx, keepalive_interval, cancel_guard),
        |(mut rx, interval, guard)| async move {
            match tokio::time::timeout(interval, rx.recv()).await {
                Ok(Some(chunk)) => Some((chunk, (rx, interval, guard))),
                Ok(None) => None,
                Err(idle_elapsed) => (!rx.is_closed()).then(|| {
                    tracing::trace!(elapsed = ?idle_elapsed, "Responses SSE keepalive tick");
                    let keepalive_frame =
                        Ok(Bytes::from_static(names::SSE_KEEPALIVE_MARKER.as_bytes()));
                    (keepalive_frame, (rx, interval, guard))
                }),
            }
        },
    );
    let mut res = axum::body::Body::from_stream(body_stream).into_response();
    res.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(MIME_TEXT_EVENT_STREAM),
    );
    res.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(names::MIME_CACHE_CONTROL_NO_CACHE),
    );
    res
}

pub(super) fn spawn_responses_sse_stream(
    state: &Arc<AppState>,
    mut launch: ResponsesStreamLaunch,
) -> Response {
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));
    let cancel_worker = Arc::clone(&cancel_token);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(SSE_CHANNEL_CAPACITY);
    let state_clone = Arc::clone(state);

    tokio::task::spawn_blocking(move || {
        let req_guard =
            crate::state::RequestGuard::new(Arc::clone(&state_clone), Arc::clone(&cancel_worker));
        let prefill_cancel_guard =
            flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(&cancel_worker));
        let mut emitter = ResponsesSseEmitter::new(
            tx,
            Arc::clone(&cancel_worker),
            launch.resp_id,
            launch.model,
            launch.created_at,
        );
        emitter.emit_header();
        if emitter.is_disconnected() {
            cancel_worker.store(true, Ordering::Release);
            drop(prefill_cancel_guard);
            drop(req_guard);
            return;
        }
        let mut utf8_decoder = Utf8ByteDecoder::new();
        let mut parser = StreamingToolParser::new()
            .with_initial_thinking(launch.initial_thinking)
            .with_tools(launch.tool_specs.clone());
        let infer_guard = state_clone.acquire_inference_lock();
        if emitter.is_disconnected() || state_clone.is_shutting_down() {
            cancel_worker.store(true, Ordering::Release);
            drop(infer_guard);
            drop(prefill_cancel_guard);
            drop(req_guard);
            return;
        }
        state_clone.track_prompt_tokens(launch.input_tokens);
        let active_backend = launch
            .resolved_backend
            .as_deref()
            .unwrap_or_else(|| state_clone.backend.as_ref());
        let turn_close_marker = match active_backend.chat_template_style() {
            Ok(style) => {
                let marker = style.turn_close_marker();
                (!marker.is_empty()).then(|| marker.to_owned())
            }
            Err(err) => {
                tracing::trace!(error = %err, "Responses stream turn close marker unavailable");
                None
            }
        };
        let mut stop_filter =
            crate::api::stop_holdback::StopHoldbackFilter::for_single_marker(turn_close_marker);
        let gen_res = crate::inference::with_active_lora_context(
            &state_clone.lora_manager,
            launch.lora.as_deref(),
            || {
                active_backend.generate_stream_with_plan(
                    &launch.prompt,
                    &crate::backend::StreamGenerationOptions {
                        prompt_plan: &launch.prompt_plan,
                        config: Some(&launch.gen_cfg),
                        max_tokens: Some(launch.max_tokens),
                        seed: launch.seed,
                        greedy: launch.greedy,
                        tools: &launch.tool_specs,
                        tool_choice: None,
                        session_id: launch.session_id.as_deref(),
                    },
                    &mut |piece: &str, tok_id: u32| {
                        if state_clone.is_shutting_down()
                            || emitter.is_disconnected()
                            || tok_id == u32::MAX
                        {
                            cancel_worker.store(true, Ordering::Release);
                            return Ok(false);
                        }
                        emitter.output_tokens = emitter.output_tokens.saturating_add(1);
                        let mut stop_now = false;
                        if let Some(valid_str) = utf8_decoder.feed_token(piece) {
                            match stop_filter.push(&valid_str) {
                                crate::api::stop_holdback::StopPushOutcome::Continue { emit } => {
                                    if !emit.is_empty() {
                                        emitter.handle_events(parser.push(&emit));
                                    }
                                }
                                crate::api::stop_holdback::StopPushOutcome::Stopped {
                                    prefix,
                                    ..
                                } => {
                                    stop_now = true;
                                    if !prefix.is_empty() {
                                        emitter.handle_events(parser.push(&prefix));
                                    }
                                }
                            }
                        }
                        if emitter.is_disconnected() {
                            cancel_worker.store(true, Ordering::Release);
                            return Ok(false);
                        }
                        Ok(!stop_now && emitter.output_tokens < launch.max_tokens)
                    },
                )
            },
        );
        state_clone.track_completion_tokens(emitter.output_tokens);
        drop(infer_guard);
        drop(prefill_cancel_guard);
        match gen_res {
            Ok(_) => {
                if !emitter.is_disconnected() && !stop_filter.is_stopped() {
                    if let Some(flushed) = utf8_decoder.flush() {
                        let chunk = match stop_filter.push(&flushed) {
                            crate::api::stop_holdback::StopPushOutcome::Continue { emit } => emit,
                            crate::api::stop_holdback::StopPushOutcome::Stopped {
                                prefix, ..
                            } => prefix,
                        };
                        if !chunk.is_empty() {
                            emitter.handle_events(parser.push(&chunk));
                        }
                    }
                    let tail = match stop_filter.finish() {
                        crate::api::stop_holdback::StopPushOutcome::Continue { emit } => emit,
                        crate::api::stop_holdback::StopPushOutcome::Stopped { prefix, .. } => {
                            prefix
                        }
                    };
                    if !tail.is_empty() {
                        emitter.handle_events(parser.push(&tail));
                    }
                }
                if !emitter.is_disconnected() {
                    emitter.handle_events(parser.finish());
                    super::chain_store::record_completed_response_chain(
                        &state_clone,
                        launch.tenant_key,
                        emitter.resp_id.clone(),
                        launch.root_session_id,
                        launch.messages,
                        emitter.content_acc.trim(),
                        &emitter.tool_calls_acc,
                    );
                    emitter.finish(launch.req_seq, launch.input_tokens);
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Responses stream generation returned error");
                if !emitter.is_disconnected() && !state_clone.is_shutting_down() {
                    emitter.emit_failed(&err, launch.input_tokens);
                }
            }
        }
        if let Some(ref mut reservation) = launch.budget_reservation {
            let total_u64 = (launch.input_tokens.saturating_add(emitter.output_tokens)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                total_tokens = usage.total_tokens_used,
                "committed Responses stream token budget"
            );
        }
        drop(req_guard);
    });

    build_keepalive_sse_response(state, rx, cancel_guard)
}
