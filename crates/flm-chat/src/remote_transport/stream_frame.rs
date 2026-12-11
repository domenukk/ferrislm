//! Single-pass SSE stream frame processor, progress tracking, provider signature/ID
//! capture, and mid-stream resumption request builder (`L104.B.1`, `L174.E.1`).

use std::collections::{BTreeMap, VecDeque};

use flm_agent::{
    ContentPart, GenerateRequest, Message, MessageMeta, Role,
    backend::TokenEvent,
    types::{
        AnthropicReasoningBlock, GeminiCallThoughtSignature, ProviderReasoningMeta, TokenCount,
    },
};
use serde::Serialize;
use serde_json::Value;

use super::sse::{
    DEFAULT_ERROR_CODE_SSE_EVENT, DEFAULT_ERROR_TYPE_STREAM, EMPTY_SSE_ERROR_FRAME_MESSAGE,
    SSE_DONE_MARKER, SseFrame, SseGeminiCandidate, UnifiedSseFrameEnvelope,
};
use crate::{
    error::ChatError,
    remote_providers::{
        ApiProviderProtocol, MidStreamSseError, build_provider_http_request_with_mode,
    },
    remote_transport::{
        HEADER_FLM_RESUME_COMPLETION_ID, HEADER_FLM_RESUME_TOKENS, HEADER_FLM_SESSION,
        HEADER_LAST_EVENT_ID, RemoteHttpRequest,
    },
    types::MessageId,
};

const CONTINUATION_PARTIAL_MSG_ID: &str = "msg_partial_assistant_continuation";
const EVENT_FLM_REPLAY_GAP: &str = "flm.replay_gap";

#[derive(Debug, Serialize)]
struct EmittedToolCallTagPayload<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'a str,
    arguments: &'a Value,
}

/// Formats a canonical `<tool_call>{"id":...,"name":...,"arguments":...}</tool_call>` tag block.
#[must_use]
pub(crate) fn format_tool_call_tag_block(
    id: Option<&str>,
    name: &str,
    arguments: &Value,
) -> Option<String> {
    let clean_id = id.map(str::trim).filter(|s| !s.is_empty());
    match serde_json::to_string(&EmittedToolCallTagPayload {
        id: clean_id,
        name,
        arguments,
    }) {
        Ok(serialized) => Some(format!("<tool_call>{serialized}</tool_call>")),
        Err(err) => {
            tracing::warn!(
                tool_name = name,
                error = %err,
                "failed serializing tool_call tag payload"
            );
            None
        }
    }
}

fn u64_to_usize_logged(val: u64) -> Option<usize> {
    match usize::try_from(val) {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::trace!(error = %err, "SSE content block index overflowed usize");
            None
        }
    }
}

/// Progress metadata tracked across a single SSE streaming attempt (`L104.B.1`, `L174.E.1`).
#[derive(Debug, Default)]
pub(crate) struct StreamAttemptProgress {
    pub(crate) saw_any_frame: bool,
    pub(crate) saw_structured_streaming_frame: bool,
    pub(crate) saw_completion_marker: bool,
    pub(crate) yielded_in_attempt: u32,
    pub(crate) discovered_completion_id: Option<String>,
    pub(crate) prompt_tokens: Option<u64>,
    pub(crate) completion_tokens: Option<u64>,
}

#[derive(Debug)]
enum AnthropicStreamingSlot {
    Thinking { thinking: String, signature: String },
    Redacted { data: String },
}

/// Single-pass SSE stream frame processor combining structural inspection, mid-stream error
/// detection, provider delta extraction, signature/redacted-thinking capture, and tool-call accumulation.
#[derive(Debug, Default)]
pub(crate) struct SinglePassSseFrameProcessor {
    tool_calls_by_index: BTreeMap<usize, (String, String, String)>,
    anthropic_by_index: BTreeMap<usize, AnthropicStreamingSlot>,
    gemini_thought_signature: Option<String>,
    gemini_call_thought_signatures: Vec<GeminiCallThoughtSignature>,
    next_gemini_call_index: usize,
    json_parse_count: usize,
    truncated_by_max_tokens: bool,
}

impl SinglePassSseFrameProcessor {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub(crate) fn has_uncommitted_tool_calls(&self) -> bool {
        !self.tool_calls_by_index.is_empty()
    }

    #[must_use]
    pub(crate) fn active_buffering_tool_name(&self) -> Option<&str> {
        self.tool_calls_by_index
            .values()
            .rev()
            .find_map(|(_, name, _)| {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            })
    }

    pub(crate) fn discard_uncommitted_tool_calls(&mut self) {
        self.tool_calls_by_index.clear();
        self.truncated_by_max_tokens = false;
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn truncated_by_max_tokens(&self) -> bool {
        self.truncated_by_max_tokens
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn json_parse_count(&self) -> usize {
        self.json_parse_count
    }

    #[must_use]
    pub(crate) fn take_provider_reasoning_meta(&mut self) -> ProviderReasoningMeta {
        let mut meta = ProviderReasoningMeta {
            anthropic_reasoning_blocks: Vec::new(),
            anthropic_thinking_blocks: Vec::new(),
            anthropic_redacted_thinking: Vec::new(),
            gemini_thought_signature: self.gemini_thought_signature.take(),
            gemini_call_thought_signatures: std::mem::take(
                &mut self.gemini_call_thought_signatures,
            ),
        };
        for (_idx, slot) in std::mem::take(&mut self.anthropic_by_index) {
            match slot {
                AnthropicStreamingSlot::Thinking {
                    thinking,
                    signature,
                } if !signature.is_empty() => {
                    meta.anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::Thinking {
                            thinking,
                            signature,
                        });
                }
                AnthropicStreamingSlot::Redacted { data } if !data.is_empty() => {
                    meta.anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::RedactedThinking { data });
                }
                _ => {}
            }
        }
        meta
    }

    pub(crate) fn finish(&mut self, events: &mut VecDeque<TokenEvent>) {
        for (_, (id, name, arguments_json)) in std::mem::take(&mut self.tool_calls_by_index) {
            let trimmed_name = name.trim();
            if trimmed_name.is_empty() {
                continue;
            }
            let explicit_id = (!id.trim().is_empty()).then_some(id.as_str());
            let trimmed_args = arguments_json.trim();
            let valid_obj = if self.truncated_by_max_tokens {
                tracing::warn!(
                    tool = trimmed_name,
                    "SSE stream hit max_tokens limit; flagging buffered tool call malformed instead of {{}}"
                );
                None
            } else if trimmed_args.is_empty() {
                Some(Value::Object(serde_json::Map::new()))
            } else {
                match serde_json::from_str::<Value>(trimmed_args) {
                    Ok(val) if val.is_object() => Some(val),
                    Ok(_non_obj) => {
                        tracing::warn!(
                            tool = trimmed_name,
                            "tool call arguments_json parsed as non-object; flagging malformed"
                        );
                        None
                    }
                    Err(err) => {
                        tracing::warn!(
                            tool = trimmed_name,
                            error = %err,
                            "tool call arguments_json truncated or invalid; flagging malformed instead of {{}}"
                        );
                        None
                    }
                }
            };
            let block = match valid_obj {
                Some(ref parsed_args) => {
                    format_tool_call_tag_block(explicit_id, trimmed_name, parsed_args)
                }
                None => Some(flm_agent::sdk::remote_wire::format_malformed_tool_call_tag(
                    explicit_id,
                    trimmed_name,
                )),
            };
            if let Some(tag) = block {
                events.push_back(TokenEvent::Content(tag));
            }
        }
    }

    pub(crate) fn process_frame_single_pass(
        &mut self,
        frame: &SseFrame,
        progress: &mut StreamAttemptProgress,
        events: &mut VecDeque<TokenEvent>,
    ) -> Result<(), ChatError> {
        progress.saw_any_frame = true;
        if frame
            .event_name()
            .is_some_and(|ev| ev.eq_ignore_ascii_case(EVENT_FLM_REPLAY_GAP))
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "HTTP 410 {EVENT_FLM_REPLAY_GAP}: upstream replay slot gap detected; refusing unsafe stream splice"
                ),
            });
        }
        let event_is_error = frame
            .event_name()
            .is_some_and(|ev| ev.eq_ignore_ascii_case("error"));
        let trimmed = frame.data.trim();
        if !event_is_error && (frame.is_done || trimmed == SSE_DONE_MARKER) {
            progress.saw_completion_marker = true;
            return Ok(());
        }
        if frame.event_id().is_some() {
            progress.saw_structured_streaming_frame = true;
        }
        if trimmed.is_empty() {
            return if event_is_error {
                Err(MidStreamSseError {
                    code: Some(DEFAULT_ERROR_CODE_SSE_EVENT.to_owned()),
                    error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                    message: EMPTY_SSE_ERROR_FRAME_MESSAGE.to_owned(),
                    status: None,
                }
                .into_chat_error())
            } else {
                Ok(())
            };
        }

        self.json_parse_count = self.json_parse_count.saturating_add(1);
        let env = match serde_json::from_str::<UnifiedSseFrameEnvelope>(trimmed) {
            Ok(env) => env,
            Err(err) => {
                tracing::debug!(error = %err, "SSE frame payload is malformed JSON");
                if event_is_error {
                    return Err(MidStreamSseError {
                        code: Some(DEFAULT_ERROR_CODE_SSE_EVENT.to_owned()),
                        error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                        message: trimmed.to_owned(),
                        status: None,
                    }
                    .into_chat_error());
                }
                return Err(ChatError::BackendUnreachable {
                    endpoint: "sse".to_owned(),
                    reason: format!("malformed JSON in SSE data frame: {err}"),
                });
            }
        };

        if let Some(sse_err) = env.extract_mid_stream_error(event_is_error, trimmed) {
            return Err(sse_err.into_chat_error());
        }
        Self::record_structure_metadata(&env, progress);
        self.dispatch_parsed_envelope(env, events);
        Ok(())
    }

    fn record_structure_metadata(
        env: &UnifiedSseFrameEnvelope,
        progress: &mut StreamAttemptProgress,
    ) {
        if progress.discovered_completion_id.is_none()
            && let Some(cid) = env.id.as_deref().map(str::trim)
            && !cid.is_empty()
        {
            progress.discovered_completion_id = Some(cid.to_owned());
        }
        if env.done == Some(true) {
            progress.saw_completion_marker = true;
        } else if env.done == Some(false) {
            progress.saw_structured_streaming_frame = true;
        }
        if let Some(usage) = env.usage.as_ref().or(env.usage_metadata.as_ref()) {
            progress.saw_structured_streaming_frame = true;
            if let Some(p) = usage
                .prompt_tokens
                .or(usage.input_tokens)
                .or(usage.prompt_token_count)
            {
                progress.prompt_tokens = Some(p);
            }
            if let Some(c) = usage
                .completion_tokens
                .or(usage.output_tokens)
                .or(usage.candidates_token_count)
            {
                progress.completion_tokens = Some(c);
            }
        }
        if let Some(ref choices) = env.choices {
            progress.saw_structured_streaming_frame = true;
            if choices
                .iter()
                .any(|c| c.finish_reason.as_deref().is_some_and(|r| !r.is_empty()))
            {
                progress.saw_completion_marker = true;
            }
        }
        if let Some(ref candidates) = env.candidates {
            progress.saw_structured_streaming_frame = true;
            if candidates
                .iter()
                .any(|c| c.finish_reason.as_deref().is_some_and(|r| !r.is_empty()))
            {
                progress.saw_completion_marker = true;
            }
        }
        if let Some(msg_type) = env.event_type.as_deref() {
            if msg_type.starts_with("message_") || msg_type.starts_with("content_block_") {
                progress.saw_structured_streaming_frame = true;
            }
            if msg_type == "message_stop"
                || (msg_type == "message_delta"
                    && env
                        .delta
                        .as_ref()
                        .is_some_and(|d| d.stop_reason.as_deref().is_some()))
            {
                progress.saw_completion_marker = true;
            }
        }
    }

    fn dispatch_parsed_envelope(
        &mut self,
        env: UnifiedSseFrameEnvelope,
        events: &mut VecDeque<TokenEvent>,
    ) {
        if let Some(should_flush) = self.try_dispatch_anthropic(&env, events) {
            if should_flush {
                self.finish(events);
            }
            return;
        }
        if let Some(candidates) = env.candidates {
            self.dispatch_gemini_candidates(candidates, events);
            return;
        }
        let should_finish_openai = self.accumulate_openai_tool_calls(&env);
        let (content, reasoning, _) = env.extract_flat_or_openai_delta();
        if let Some(r) = reasoning {
            events.push_back(TokenEvent::Reasoning(r));
        }
        if let Some(c) = content {
            events.push_back(TokenEvent::Content(c));
        }
        if should_finish_openai {
            self.finish(events);
        }
    }

    fn try_dispatch_anthropic(
        &mut self,
        env: &UnifiedSseFrameEnvelope,
        events: &mut VecDeque<TokenEvent>,
    ) -> Option<bool> {
        let msg_type = env.event_type.as_deref()?;
        match msg_type {
            "message_start" => {
                self.truncated_by_max_tokens = false;
                Some(false)
            }
            "ping" | "content_block_stop" => Some(false),
            "content_block_start" => {
                let idx = u64_to_usize_logged(env.index?)?;
                if let Some(ref cb) = env.content_block {
                    match cb.block_type.as_deref().unwrap_or("") {
                        "tool_use" => {
                            let id = cb.id.as_deref().unwrap_or("").to_owned();
                            let name = cb.name.as_deref().unwrap_or("").to_owned();
                            let initial_args = match cb.input.as_ref().and_then(Value::as_object) {
                                Some(m) if !m.is_empty() => Value::Object(m.clone()).to_string(),
                                _ => String::new(),
                            };
                            self.tool_calls_by_index
                                .insert(idx, (id, name, initial_args));
                        }
                        "thinking" => {
                            let init_t = cb.thinking.as_deref().unwrap_or("");
                            let init_s = cb.signature.as_deref().unwrap_or("");
                            self.anthropic_by_index.insert(
                                idx,
                                AnthropicStreamingSlot::Thinking {
                                    thinking: init_t.to_owned(),
                                    signature: init_s.to_owned(),
                                },
                            );
                            if !init_t.is_empty() {
                                events.push_back(TokenEvent::Reasoning(init_t.to_owned()));
                            }
                        }
                        "redacted_thinking" => {
                            if let Some(data) = cb.data.as_deref()
                                && !data.is_empty()
                            {
                                self.anthropic_by_index.insert(
                                    idx,
                                    AnthropicStreamingSlot::Redacted {
                                        data: data.to_owned(),
                                    },
                                );
                            }
                        }
                        "text" => {
                            if let Some(t) = cb.text.as_deref()
                                && !t.is_empty()
                            {
                                events.push_back(TokenEvent::Content(t.to_owned()));
                            }
                        }
                        _ => {}
                    }
                }
                Some(false)
            }
            "content_block_delta" => {
                let idx = u64_to_usize_logged(env.index?)?;
                if let Some(ref delta) = env.delta {
                    match delta.delta_type.as_deref().unwrap_or("") {
                        "text_delta" => {
                            if let Some(t) = delta.text.as_deref()
                                && !t.is_empty()
                            {
                                events.push_back(TokenEvent::Content(t.to_owned()));
                            }
                        }
                        "thinking_delta" => {
                            if let Some(t) = delta.thinking.as_deref()
                                && !t.is_empty()
                            {
                                let slot =
                                    self.anthropic_by_index.entry(idx).or_insert_with(|| {
                                        AnthropicStreamingSlot::Thinking {
                                            thinking: String::new(),
                                            signature: String::new(),
                                        }
                                    });
                                if let AnthropicStreamingSlot::Thinking { thinking, .. } = slot {
                                    thinking.push_str(t);
                                }
                                events.push_back(TokenEvent::Reasoning(t.to_owned()));
                            }
                        }
                        "signature_delta" => {
                            if let Some(sig) = delta.signature.as_deref()
                                && !sig.is_empty()
                            {
                                let slot =
                                    self.anthropic_by_index.entry(idx).or_insert_with(|| {
                                        AnthropicStreamingSlot::Thinking {
                                            thinking: String::new(),
                                            signature: String::new(),
                                        }
                                    });
                                if let AnthropicStreamingSlot::Thinking { signature, .. } = slot {
                                    signature.push_str(sig);
                                }
                            }
                        }
                        "input_json_delta" => {
                            if let Some(partial) = delta.partial_json.as_deref() {
                                self.tool_calls_by_index
                                    .entry(idx)
                                    .or_insert_with(|| {
                                        (String::new(), String::new(), String::new())
                                    })
                                    .2
                                    .push_str(partial);
                            }
                        }
                        _ => {}
                    }
                }
                Some(false)
            }
            "message_delta" => {
                let stop_reason = env.delta.as_ref().and_then(|d| d.stop_reason.as_deref());
                if stop_reason.is_some_and(|r| r.trim().eq_ignore_ascii_case("max_tokens")) {
                    self.truncated_by_max_tokens = true;
                }
                Some(stop_reason.is_some_and(|r| {
                    matches!(r.trim(), "tool_use" | "end_turn" | "stop_sequence")
                        || r.trim().eq_ignore_ascii_case("max_tokens")
                }))
            }
            "message_stop" => Some(true),
            _ => None,
        }
    }

    fn dispatch_gemini_candidates(
        &mut self,
        candidates: Vec<SseGeminiCandidate>,
        events: &mut VecDeque<TokenEvent>,
    ) {
        let mut saw_finish_reason = false;
        for cand in candidates {
            if let Some(reason) = cand
                .finish_reason
                .as_deref()
                .map(str::trim)
                .filter(|r| !r.is_empty())
            {
                saw_finish_reason = true;
                if reason.eq_ignore_ascii_case("max_tokens") {
                    self.truncated_by_max_tokens = true;
                }
            }
            let Some(parts) = cand.content.and_then(|c| c.parts) else {
                continue;
            };
            for part in parts {
                let is_thought = part.thought == Some(true);
                let sig_opt = part.thought_signature.into_non_empty();
                if part.function_call.is_none()
                    && let Some(ref sig) = sig_opt
                {
                    self.gemini_thought_signature = Some(sig.clone());
                }
                if let Some(text) = part.text.into_non_empty() {
                    events.push_back(if is_thought {
                        TokenEvent::Reasoning(text)
                    } else {
                        TokenEvent::Content(text)
                    });
                }
                if let Some(fc) = part.function_call
                    && let Some(name) = fc.name.into_non_empty()
                {
                    let call_idx = self.next_gemini_call_index;
                    self.next_gemini_call_index = self.next_gemini_call_index.saturating_add(1);
                    let call_id_opt = fc.id.into_non_empty();
                    if let Some(sig) = sig_opt {
                        self.gemini_call_thought_signatures
                            .push(GeminiCallThoughtSignature {
                                call_id: call_id_opt.clone(),
                                tool_name: name.clone(),
                                call_index: call_idx,
                                thought_signature: sig,
                            });
                    }
                    let args = fc
                        .args
                        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                    self.tool_calls_by_index.insert(
                        call_idx,
                        (
                            call_id_opt.unwrap_or_else(String::new),
                            name,
                            args.to_string(),
                        ),
                    );
                }
            }
        }
        if saw_finish_reason {
            self.finish(events);
        }
    }

    fn accumulate_openai_tool_calls(&mut self, env: &UnifiedSseFrameEnvelope) -> bool {
        let Some(ref choices) = env.choices else {
            return false;
        };
        if choices.iter().any(|c| {
            c.finish_reason.as_deref().is_some_and(|r| {
                let trimmed = r.trim();
                trimmed.eq_ignore_ascii_case("length") || trimmed.eq_ignore_ascii_case("max_tokens")
            })
        }) {
            self.truncated_by_max_tokens = true;
        }
        let Some(first) = choices.first() else {
            return false;
        };
        if let Some(delta) = first.delta.as_ref().or(first.message.as_ref())
            && let Some(ref tcs) = delta.tool_calls
        {
            for (pos, tc) in tcs.iter().enumerate() {
                let idx = match tc.index.map(usize::try_from) {
                    Some(Ok(v)) => v,
                    Some(Err(err)) => {
                        tracing::debug!(error = %err, "tool_calls index overflow");
                        pos
                    }
                    None => pos,
                };
                let entry = self
                    .tool_calls_by_index
                    .entry(idx)
                    .or_insert_with(|| (String::new(), String::new(), String::new()));
                if let Some(id) = tc.id.as_deref()
                    && !id.is_empty()
                {
                    id.clone_into(&mut entry.0);
                }
                if let Some(ref func) = tc.function {
                    if let Some(n) = func.name.as_deref() {
                        entry.1.push_str(n);
                    }
                    if let Some(a) = func.arguments.as_deref() {
                        entry.2.push_str(a);
                    }
                }
            }
        }
        first.finish_reason.as_deref().is_some_and(|r| {
            let trimmed = r.trim();
            matches!(trimmed, "tool_calls" | "stop")
                || trimmed.eq_ignore_ascii_case("length")
                || trimmed.eq_ignore_ascii_case("max_tokens")
        })
    }
}

/// Per-attempt handler state tracking `O(1)` cursor Tier-2 prefix echo suppression, single-pass SSE
/// decoding, and completion-ID-bound SSE `id:` cursor progression.
pub(crate) struct FrameHandlerState {
    pub(crate) tier2_echo_prefix: Option<String>,
    pub(crate) tier2_echo_cursor: usize,
    pub(crate) processor: SinglePassSseFrameProcessor,
    pub(crate) progress: StreamAttemptProgress,
    pub(crate) pending_event_id: Option<String>,
    pub(crate) pending_seq: Option<u64>,
    pub(crate) pending_event_id_prefix: Option<String>,
    pub(crate) saw_header_completion_id: bool,
    pub(crate) announced_buffering_tool_name: Option<String>,
}

/// Parses `(optional_completion_id, trailing_seq)` from an SSE `id: <completion_id>:<seq>` cursor.
#[must_use]
pub(crate) fn parse_event_id_parts(event_id: &str) -> (Option<&str>, Option<u64>) {
    let (comp_opt, seq_str) = match event_id.rsplit_once(':') {
        Some((cid, seq)) => {
            let trimmed_cid = cid.trim();
            ((!trimmed_cid.is_empty()).then_some(trimmed_cid), seq.trim())
        }
        None => (None, event_id.trim()),
    };
    let seq_opt = match seq_str.parse::<u64>() {
        Ok(seq) => Some(seq),
        Err(err) => {
            tracing::trace!(error = %err, "SSE event_id sequence was not numeric");
            None
        }
    };
    (comp_opt, seq_opt)
}

/// Two-tier mid-stream resumption state accumulated across SSE attempts (`L104.B.1`, `L187.B`).
#[derive(Default)]
pub(crate) struct ResumptionState {
    pub(crate) partial_text: String,
    pub(crate) partial_reasoning: String,
    pub(crate) yielded_tokens_count: u32,
    pub(crate) last_committed_event_id: Option<String>,
    pub(crate) last_committed_seq: Option<u64>,
    pub(crate) header_completion_id: Option<String>,
    pub(crate) event_id_prefix: Option<String>,
    pub(crate) committed_event_id_prefix: Option<String>,
    pub(crate) envelope_completion_id: Option<String>,
    pub(crate) server_supports_flm_replay: bool,
}

impl ResumptionState {
    /// Returns `true` once any output token, reasoning chunk, or resumable SSE cursor has been
    /// committed to the caller from an earlier attempt.
    #[must_use]
    pub(crate) const fn has_committed_output(&self) -> bool {
        self.last_committed_event_id.is_some()
            || self.yielded_tokens_count > 0
            || !self.partial_text.is_empty()
            || !self.partial_reasoning.is_empty()
    }

    /// Clears stale completion IDs captured on a failed attempt that emitted zero output so a
    /// fresh retry is not misclassified as a cross-completion `Last-Event-ID` splice.
    pub(crate) fn reset_uncommitted_stream_ids(&mut self) {
        self.header_completion_id = None;
        self.event_id_prefix = None;
        self.committed_event_id_prefix = None;
        self.envelope_completion_id = None;
    }

    /// Returns `true` when either static endpoint classification or upstream `StreamReplayHub`
    /// headers/event IDs prove Tier-1 `Last-Event-ID` resumption is supported (`L187.B`).
    #[must_use]
    pub(crate) const fn supports_flm_serve_resumption(
        &self,
        static_is_flm_serve: bool,
        explicit_flm_serve: Option<bool>,
    ) -> bool {
        if matches!(explicit_flm_serve, Some(false)) {
            return false;
        }
        static_is_flm_serve
            || (self.server_supports_flm_replay && self.last_committed_event_id.is_some())
    }

    #[must_use]
    pub(crate) fn primary_completion_id(&self) -> Option<&str> {
        self.header_completion_id
            .as_deref()
            .or(self.committed_event_id_prefix.as_deref())
            .or(self.event_id_prefix.as_deref())
            .or(self.envelope_completion_id.as_deref())
    }

    pub(crate) fn validate_and_record_header_id(
        &mut self,
        attempt: u32,
        raw_hdr_id: &str,
        shared_completion_id: &std::sync::Mutex<Option<String>>,
    ) -> Result<(), ChatError> {
        let clean = raw_hdr_id.trim();
        if clean.is_empty() {
            return Ok(());
        }
        if attempt > 0 {
            if let Some(ref expected_hdr) = self.header_completion_id {
                if expected_hdr != clean {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "HTTP 410 cross-completion header ID mismatch on Last-Event-ID resume (expected '{expected_hdr}', got '{clean}'); refusing to splice distinct completion stream"
                        ),
                    });
                }
            } else if let Some(expected_other) = self
                .committed_event_id_prefix
                .as_deref()
                .or(self.envelope_completion_id.as_deref())
                && expected_other != clean
            {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "HTTP 410 cross-completion ID mismatch on Last-Event-ID resume (expected '{expected_other}', got header '{clean}'); refusing to splice distinct completion stream"
                    ),
                });
            }
        }
        if self.header_completion_id.is_none() {
            self.header_completion_id = Some(clean.to_owned());
        }
        *shared_completion_id
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = Some(clean.to_owned());
        Ok(())
    }

    pub(crate) fn validate_and_record_event_id_prefix(
        &mut self,
        attempt: u32,
        saw_header_in_attempt: bool,
        raw_prefix: &str,
        shared_completion_id: &std::sync::Mutex<Option<String>>,
    ) -> Result<(), ChatError> {
        let clean = raw_prefix.trim();
        if clean.is_empty() {
            return Ok(());
        }
        if let Some(expected_pfx) = self
            .committed_event_id_prefix
            .as_deref()
            .or(self.event_id_prefix.as_deref())
            && expected_pfx != clean
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "HTTP 410 cross-completion SSE id prefix mismatch (expected '{expected_pfx}', got '{clean}'); refusing to splice distinct completion stream"
                ),
            });
        }
        if attempt > 0
            && self.event_id_prefix.is_none()
            && !saw_header_in_attempt
            && let Some(ref expected_hdr) = self.header_completion_id
            && expected_hdr != clean
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "HTTP 410 cross-completion SSE id mismatch against header ID (expected '{expected_hdr}', got '{clean}'); refusing to splice distinct completion stream"
                ),
            });
        }
        if self.event_id_prefix.is_none() {
            self.event_id_prefix = Some(clean.to_owned());
        }
        if self.header_completion_id.is_none() {
            *shared_completion_id
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = Some(clean.to_owned());
        }
        Ok(())
    }

    pub(crate) fn validate_and_record_envelope_id(
        &mut self,
        attempt: u32,
        saw_header_in_attempt: bool,
        raw_env_id: &str,
        shared_completion_id: &std::sync::Mutex<Option<String>>,
    ) -> Result<(), ChatError> {
        let clean = raw_env_id.trim();
        if clean.is_empty() {
            return Ok(());
        }
        if let Some(ref expected_env) = self.envelope_completion_id
            && expected_env != clean
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "HTTP 410 cross-completion JSON id mismatch (expected '{expected_env}', got '{clean}'); refusing to splice distinct completion stream"
                ),
            });
        }
        if attempt > 0
            && self.envelope_completion_id.is_none()
            && self.event_id_prefix.is_none()
            && !saw_header_in_attempt
            && let Some(ref expected_hdr) = self.header_completion_id
            && expected_hdr != clean
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "HTTP 410 cross-completion JSON id mismatch against header ID (expected '{expected_hdr}', got '{clean}'); refusing to splice distinct completion stream"
                ),
            });
        }
        if self.envelope_completion_id.is_none() {
            self.envelope_completion_id = Some(clean.to_owned());
        }
        if self.header_completion_id.is_none() && self.event_id_prefix.is_none() {
            *shared_completion_id
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = Some(clean.to_owned());
        }
        Ok(())
    }
}

fn build_tier2_continuation_request(
    original_req: &GenerateRequest,
    partial_text: &str,
    partial_reasoning: &str,
    yielded_tokens_count: u32,
) -> GenerateRequest {
    let mut resumed = original_req.clone();
    let mut content_parts = Vec::new();
    if !partial_reasoning.is_empty() {
        content_parts.push(ContentPart::Reasoning(partial_reasoning.to_owned()));
    }
    if !partial_text.is_empty() {
        content_parts.push(ContentPart::Text(partial_text.to_owned()));
    }
    if !content_parts.is_empty() {
        resumed.messages.push(Message {
            id: MessageId::new(CONTINUATION_PARTIAL_MSG_ID),
            role: Role::Assistant,
            content: content_parts,
            meta: MessageMeta::default(),
        });
    }
    if let Some(orig_max) = original_req.max_tokens {
        let remaining = orig_max.get().saturating_sub(yielded_tokens_count).max(1);
        resumed.max_tokens = Some(TokenCount::new(remaining));
    }
    resumed
}

/// Bundle of parameters used to build a resumed HTTP request (`L104.B.1`).
pub(crate) struct ResumedAttemptSpec<'a> {
    pub(crate) attempt: u32,
    pub(crate) protocol: ApiProviderProtocol,
    pub(crate) endpoint_url: &'a str,
    pub(crate) model_id: &'a str,
    pub(crate) api_key: Option<&'a str>,
    pub(crate) is_flm_serve: bool,
    pub(crate) explicit_flm_serve: Option<bool>,
    pub(crate) original_req: &'a GenerateRequest,
    pub(crate) initial_http_req: &'a RemoteHttpRequest,
    pub(crate) resumption: &'a ResumptionState,
}

pub(crate) fn prepare_resumed_attempt_request(
    params: &ResumedAttemptSpec<'_>,
) -> Result<RemoteHttpRequest, String> {
    if params.attempt == 0 {
        return Ok(params.initial_http_req.clone());
    }
    if !params.is_flm_serve {
        if params.resumption.yielded_tokens_count > 0 {
            return Err(
                "HTTP 400 Mid-stream connection interrupted after partial output on stateless cloud provider; refusing unsafe unsigned assistant prefill continuation."
                    .to_owned(),
            );
        }
        return Ok(params.initial_http_req.clone());
    }
    if let Some(ref evt_id) = params.resumption.last_committed_event_id {
        let mut req_with_cursor = params.initial_http_req.clone();
        req_with_cursor
            .headers
            .insert(HEADER_LAST_EVENT_ID.to_owned(), evt_id.clone());
        let comp_id_opt = params
            .resumption
            .primary_completion_id()
            .map(ToOwned::to_owned)
            .or_else(|| {
                evt_id
                    .rsplit_once(':')
                    .map(|(cid, _)| cid.trim().to_owned())
                    .filter(|cid| !cid.is_empty())
            });
        if let Some(comp_id) = comp_id_opt {
            req_with_cursor
                .headers
                .insert(HEADER_FLM_RESUME_COMPLETION_ID.to_owned(), comp_id);
        }
        if let Some(ref sid) = params.original_req.session_id
            && let Some(clean_sid) =
                super::live_stream::sanitize_flm_session_header_id(sid.as_str())
        {
            req_with_cursor
                .headers
                .insert(HEADER_FLM_SESSION.to_owned(), clean_sid);
        }
        return Ok(req_with_cursor);
    }
    if params.resumption.yielded_tokens_count > 0 {
        let cont_req = build_tier2_continuation_request(
            params.original_req,
            &params.resumption.partial_text,
            &params.resumption.partial_reasoning,
            params.resumption.yielded_tokens_count,
        );
        let (_proto, mut http_req) = build_provider_http_request_with_mode(
            params.protocol,
            params.endpoint_url,
            params.model_id,
            params.api_key,
            &cont_req,
            params.explicit_flm_serve,
        )?;
        http_req.headers.insert(
            HEADER_FLM_RESUME_TOKENS.to_owned(),
            params.resumption.yielded_tokens_count.to_string(),
        );
        if let Some(comp_id) = params.resumption.primary_completion_id() {
            http_req.headers.insert(
                HEADER_FLM_RESUME_COMPLETION_ID.to_owned(),
                comp_id.to_owned(),
            );
        }
        return Ok(http_req);
    }
    Ok(params.initial_http_req.clone())
}

#[cfg(test)]
mod stream_frame_tests {
    use super::*;

    #[test]
    fn single_pass_processor_parses_each_json_frame_strictly_once() {
        let mut proc = SinglePassSseFrameProcessor::new();
        let mut progress = StreamAttemptProgress::default();
        let mut events = VecDeque::new();

        let f1 = SseFrame {
            event: None,
            data: r#"{"id":"cmpl_42","choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}"#.to_owned(),
            is_done: false,
        };
        let f2 = SseFrame {
            event: None,
            data: r#"{"id":"cmpl_42","choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#.to_owned(),
            is_done: false,
        };
        proc.process_frame_single_pass(&f1, &mut progress, &mut events)
            .expect("f1 ok");
        proc.process_frame_single_pass(&f2, &mut progress, &mut events)
            .expect("f2 ok");

        assert_eq!(proc.json_parse_count(), 2);
        assert_eq!(
            progress.discovered_completion_id.as_deref(),
            Some("cmpl_42")
        );
        assert!(progress.saw_completion_marker);
        assert_eq!(progress.prompt_tokens, Some(10));
        assert_eq!(progress.completion_tokens, Some(2));
        assert_eq!(events.len(), 2);
        assert!(!proc.truncated_by_max_tokens());

        let f_len = SseFrame {
            event: None,
            data: r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"rm","arguments":""}}]},"finish_reason":"length"}]}"#.to_owned(),
            is_done: false,
        };
        proc.process_frame_single_pass(&f_len, &mut progress, &mut events)
            .expect("f_len ok");
        assert!(proc.truncated_by_max_tokens());
        proc.discard_uncommitted_tool_calls();
        assert!(!proc.truncated_by_max_tokens());
    }

    #[test]
    fn resumption_state_resets_uncommitted_ids_on_zero_output_retry_only() {
        let shared = std::sync::Mutex::new(None);
        let mut state = ResumptionState::default();
        assert!(
            state
                .validate_and_record_header_id(0, "cmpl_dead_0", &shared)
                .is_ok()
        );
        assert!(!state.has_committed_output());
        state.reset_uncommitted_stream_ids();
        assert!(
            state
                .validate_and_record_header_id(1, "cmpl_fresh_1", &shared)
                .is_ok(),
            "zero-output retry must accept a fresh completion ID without false HTTP 410"
        );

        state.yielded_tokens_count = 1;
        state.last_committed_event_id = Some("cmpl_fresh_1:1".to_owned());
        assert!(state.has_committed_output());
        let splice_err = state.validate_and_record_header_id(2, "cmpl_other_2", &shared);
        assert!(
            splice_err.is_err(),
            "post-output retry with a distinct completion ID must still fail loudly with HTTP 410"
        );
    }
}
