//! `Inkling-2-Mini` (`inkling2_loop`) streaming and batch control-token parser.
//!
//! Parses `Inkling-2` assistant output frames matching `tokenizer_config.json` `response_template`:
//! - `(?:<|message_model|>[^<]*)?<|content_thinking|>...<|end_message|>` -> [`StreamEvent::Reasoning`]
//! - `(?:<|message_model|>[^<]*)?<|content_(?:text|tool_error|invoke_tool_text)|>...<|end_message|>` -> [`StreamEvent::Content`]
//! - `(?:<|message_model|>[^<]*)?<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>` -> [`StreamEvent::ToolCall`]
//! - Strips `<|content_model_end_sampling|>` and never leaks partial `<|...|>` control tokens across
//!   arbitrary byte/token chunk boundaries.

#![forbid(unsafe_code)]

use flm_tokenizer::chat_template::dialects::inkling2::{
    INKLING2_CONTENT_INVOKE_TOOL_JSON, INKLING2_CONTENT_INVOKE_TOOL_TEXT, INKLING2_CONTENT_TEXT,
    INKLING2_CONTENT_THINKING, INKLING2_CONTENT_TOOL_ERROR, INKLING2_END_MESSAGE,
    INKLING2_MESSAGE_MODEL, INKLING2_MODEL_END_SAMPLING,
};
use serde::Deserialize;

use crate::{
    parser::{
        MalformedToolCallReason, StreamEvent, ToolCallDelta,
        dialects::tag_prefix_overlap_len,
        json_repair::{is_valid_or_namespaced_tool_name, repair_json},
    },
    types::ToolCallId,
};

const EMPTY_JSON_OBJ: &str = "{}";

const FRAME_START_MARKERS: &[&str] = &[
    INKLING2_MESSAGE_MODEL,
    INKLING2_CONTENT_THINKING,
    INKLING2_CONTENT_TEXT,
    INKLING2_CONTENT_TOOL_ERROR,
    INKLING2_CONTENT_INVOKE_TOOL_TEXT,
    INKLING2_CONTENT_INVOKE_TOOL_JSON,
    INKLING2_END_MESSAGE,
    INKLING2_MODEL_END_SAMPLING,
];

const HEADER_CHANNEL_MARKERS: &[(&str, Inkling2Channel)] = &[
    (INKLING2_CONTENT_THINKING, Inkling2Channel::Thinking),
    (INKLING2_CONTENT_TEXT, Inkling2Channel::Text),
    (INKLING2_CONTENT_TOOL_ERROR, Inkling2Channel::Text),
    (INKLING2_CONTENT_INVOKE_TOOL_TEXT, Inkling2Channel::Text),
    (INKLING2_CONTENT_INVOKE_TOOL_JSON, Inkling2Channel::ToolJson),
];

const CONTENT_END_MARKERS: &[&str] = &[
    INKLING2_END_MESSAGE,
    INKLING2_MODEL_END_SAMPLING,
    INKLING2_MESSAGE_MODEL,
];

/// Active `Inkling-2` content channel inside a `<|message_model|>` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inkling2Channel {
    /// `<|content_thinking|>` reasoning channel.
    Thinking,
    /// `<|content_text|>` / `<|content_tool_error|>` / `<|content_invoke_tool_text|>` visible text.
    Text,
    /// `<|content_invoke_tool_json|>` structured JSON tool call payload.
    ToolJson,
}

/// 3-state control-token FSM state for [`Inkling2StreamTracker`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Inkling2State {
    /// Waiting for `<|message_model|>` or a direct `<|content_*|>` frame opener.
    #[default]
    LookingForFrame,
    /// Consumed `<|message_model|>`, buffering optional recipient/function name until `<|content_*|>`.
    ParsingHeader,
    /// Streaming payload for `channel` until `<|end_message|>` or `<|content_model_end_sampling|>`.
    ParsingContent {
        /// Active content channel.
        channel: Inkling2Channel,
        /// Optional tool/function name that appeared between `<|message_model|>` and `<|content_invoke_tool_json|>`.
        header_fn_name: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct Inkling2ToolCallPayload {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    args: Option<serde_json::Value>,
    #[serde(default)]
    arguments: Option<serde_json::Value>,
}

/// Typed outcome of parsing one `Inkling-2` JSON tool call body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inkling2ToolParseOutcome {
    /// Successfully parsed tool name and JSON arguments object.
    Parsed {
        /// Validated tool name.
        name: String,
        /// Structured JSON object arguments.
        arguments: serde_json::Value,
        /// Canonical JSON string of `arguments`.
        arguments_json: String,
        /// Whether JSON repair was required.
        was_repaired: bool,
    },
    /// Tool call payload could not be parsed cleanly.
    Malformed {
        /// Candidate tool name if recoverable.
        name: Option<String>,
        /// Typed failure reason.
        reason: MalformedToolCallReason,
    },
}

fn find_earliest_marker<'a>(haystack: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &marker in markers {
        if let Some(pos) = haystack.find(marker)
            && best.is_none_or(|(best_pos, best_tag)| {
                pos < best_pos || (pos == best_pos && marker.len() > best_tag.len())
            })
        {
            best = Some((pos, marker));
        }
    }
    best
}

fn find_earliest_header_marker(haystack: &str) -> Option<(usize, &'static str, Inkling2Channel)> {
    let mut best: Option<(usize, &'static str, Inkling2Channel)> = None;
    for &(marker, channel) in HEADER_CHANNEL_MARKERS {
        if let Some(pos) = haystack.find(marker)
            && best.is_none_or(|(best_pos, _, _)| pos < best_pos)
        {
            best = Some((pos, marker, channel));
        }
    }
    best
}

/// Parses an `Inkling-2` `<|content_invoke_tool_json|>` payload (`{"name":...,"args":{...}}`)
/// into a typed [`Inkling2ToolParseOutcome`].
#[must_use]
pub fn parse_inkling2_tool_call_outcome(
    raw: &str,
    header_fn_name: Option<&str>,
) -> Inkling2ToolParseOutcome {
    let trimmed = raw.trim();
    let fallback_name = header_fn_name
        .map(str::trim)
        .filter(|s| !s.is_empty() && is_valid_or_namespaced_tool_name(s))
        .map(str::to_owned);

    if trimmed.is_empty() {
        return Inkling2ToolParseOutcome::Malformed {
            name: fallback_name,
            reason: MalformedToolCallReason::UnparseableArguments,
        };
    }

    let (parsed, was_repaired) = match serde_json::from_str::<Inkling2ToolCallPayload>(trimmed) {
        Ok(payload) => (payload, false),
        Err(first_err) => {
            let repaired = repair_json(trimmed);
            match serde_json::from_str::<Inkling2ToolCallPayload>(&repaired) {
                Ok(payload) => (payload, true),
                Err(repair_err) => {
                    tracing::debug!(
                        first_error = %first_err,
                        repair_error = %repair_err,
                        "Inkling-2 tool JSON payload failed parse and repair"
                    );
                    return Inkling2ToolParseOutcome::Malformed {
                        name: fallback_name,
                        reason: MalformedToolCallReason::UnparseableArguments,
                    };
                }
            }
        }
    };

    let resolved_name = parsed
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && is_valid_or_namespaced_tool_name(s))
        .map(str::to_owned)
        .or(fallback_name);

    let Some(name) = resolved_name else {
        return Inkling2ToolParseOutcome::Malformed {
            name: None,
            reason: MalformedToolCallReason::MissingName,
        };
    };

    let args_val = match parsed.args.or(parsed.arguments) {
        Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map),
        Some(serde_json::Value::Null) | None => serde_json::Value::Object(serde_json::Map::new()),
        Some(other) => {
            tracing::debug!(
                tool = %name,
                got = ?other,
                "Inkling-2 tool args must be a JSON object"
            );
            return Inkling2ToolParseOutcome::Malformed {
                name: Some(name),
                reason: MalformedToolCallReason::UnparseableArguments,
            };
        }
    };

    let arguments_json = match serde_json::to_string(&args_val) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, tool = %name, "failed serializing Inkling-2 tool args");
            EMPTY_JSON_OBJ.to_owned()
        }
    };

    Inkling2ToolParseOutcome::Parsed {
        name,
        arguments: args_val,
        arguments_json,
        was_repaired,
    }
}

/// Parses an `Inkling-2` `<|content_invoke_tool_json|>` payload into a completed [`ToolCallDelta`].
#[must_use]
pub fn parse_inkling2_tool_call_body(
    raw: &str,
    header_fn_name: Option<&str>,
    call_index: usize,
) -> Option<ToolCallDelta> {
    match parse_inkling2_tool_call_outcome(raw, header_fn_name) {
        Inkling2ToolParseOutcome::Parsed {
            name,
            arguments,
            arguments_json,
            ..
        } => Some(ToolCallDelta {
            id: ToolCallId::new(format!("call_{call_index}")),
            index: call_index,
            name: Some(name),
            arguments_delta: arguments_json.clone(),
            arguments_buffer: arguments_json,
            is_complete: true,
            parsed_arguments: Some(arguments),
        }),
        Inkling2ToolParseOutcome::Malformed { .. } => None,
    }
}

/// Incremental streaming parser state tracker for `Inkling-2-Mini` assistant streams.
#[derive(Debug, Clone, Default)]
pub struct Inkling2StreamTracker {
    /// Current 3-state FSM position.
    pub state: Inkling2State,
    /// Pending unparsed text buffer.
    pub buf: String,
    /// Buffered JSON body for an in-flight `<|content_invoke_tool_json|>` frame.
    pub tool_json_buf: String,
}

impl Inkling2StreamTracker {
    /// Creates a new [`Inkling2StreamTracker`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Inkling2State::LookingForFrame,
            buf: String::new(),
            tool_json_buf: String::new(),
        }
    }

    /// Returns `true` when the tracker is currently buffering an `Inkling-2` JSON tool call (`O(1)`).
    #[must_use]
    pub const fn is_in_tool_call(&self) -> bool {
        matches!(
            self.state,
            Inkling2State::ParsingContent {
                channel: Inkling2Channel::ToolJson,
                ..
            }
        )
    }

    /// Processes a newly arrived text chunk and appends emitted [`StreamEvent`]s.
    pub fn step(&mut self, chunk: &str, call_index: &mut usize, events: &mut Vec<StreamEvent>) {
        self.buf.push_str(chunk);

        loop {
            match self.state.clone() {
                Inkling2State::LookingForFrame => {
                    if !self.step_looking_for_frame(events) {
                        break;
                    }
                }
                Inkling2State::ParsingHeader => {
                    if !self.step_parsing_header() {
                        break;
                    }
                }
                Inkling2State::ParsingContent {
                    channel,
                    header_fn_name,
                } => {
                    if !self.step_parsing_content(
                        channel,
                        header_fn_name.as_deref(),
                        call_index,
                        events,
                    ) {
                        break;
                    }
                }
            }
        }
    }

    /// Flushes any remaining buffered payload at end-of-stream without leaking control tokens.
    pub fn finish(&mut self, call_index: &mut usize, events: &mut Vec<StreamEvent>) {
        let state = std::mem::replace(&mut self.state, Inkling2State::LookingForFrame);
        let rem = std::mem::take(&mut self.buf);
        match state {
            Inkling2State::LookingForFrame => {
                let cleaned = strip_dangling_control_tail(&rem);
                if !cleaned.is_empty() {
                    events.push(StreamEvent::Content(cleaned.to_owned()));
                }
            }
            Inkling2State::ParsingHeader => {
                // Unfinished `<|message_model|>{header}` without a content channel token is dropped.
            }
            Inkling2State::ParsingContent {
                channel,
                header_fn_name,
            } => {
                let cleaned = strip_dangling_control_tail(&rem);
                self.finish_content_segment(
                    cleaned,
                    channel,
                    header_fn_name.as_deref(),
                    call_index,
                    events,
                );
            }
        }
    }

    fn step_looking_for_frame(&mut self, events: &mut Vec<StreamEvent>) -> bool {
        if let Some((pos, marker)) = find_earliest_marker(&self.buf, FRAME_START_MARKERS) {
            if pos > 0
                && let Some(before) = self.buf.get(..pos)
                && !before.is_empty()
            {
                events.push(StreamEvent::Content(before.to_owned()));
            }
            self.buf.drain(..pos.saturating_add(marker.len()));
            match marker {
                INKLING2_MESSAGE_MODEL => {
                    self.state = Inkling2State::ParsingHeader;
                }
                INKLING2_CONTENT_THINKING => {
                    self.state = Inkling2State::ParsingContent {
                        channel: Inkling2Channel::Thinking,
                        header_fn_name: None,
                    };
                }
                INKLING2_CONTENT_TEXT
                | INKLING2_CONTENT_TOOL_ERROR
                | INKLING2_CONTENT_INVOKE_TOOL_TEXT => {
                    self.state = Inkling2State::ParsingContent {
                        channel: Inkling2Channel::Text,
                        header_fn_name: None,
                    };
                }
                INKLING2_CONTENT_INVOKE_TOOL_JSON => {
                    self.tool_json_buf.clear();
                    self.state = Inkling2State::ParsingContent {
                        channel: Inkling2Channel::ToolJson,
                        header_fn_name: None,
                    };
                }
                _ => {
                    // Control boundary tokens (`<|end_message|>`, `<|content_model_end_sampling|>`, etc.)
                    // are stripped cleanly without leaking into visible text.
                }
            }
            return true;
        }

        let overlap = tag_prefix_overlap_len(&self.buf, FRAME_START_MARKERS);
        let emit_len = self.buf.len().saturating_sub(overlap);
        if emit_len > 0 {
            let text = self.buf.get(..emit_len).unwrap_or("").to_owned();
            self.buf.drain(..emit_len);
            if !text.is_empty() {
                events.push(StreamEvent::Content(text));
            }
        }
        false
    }

    fn step_parsing_header(&mut self) -> bool {
        let earliest_channel = find_earliest_header_marker(&self.buf);
        let earliest_abort = find_earliest_marker(&self.buf, CONTENT_END_MARKERS);

        if let Some((abort_pos, abort_tag)) = earliest_abort
            && earliest_channel.is_none_or(|(ch_pos, _, _)| abort_pos < ch_pos)
        {
            self.buf.drain(..abort_pos.saturating_add(abort_tag.len()));
            self.state = if abort_tag == INKLING2_MESSAGE_MODEL {
                Inkling2State::ParsingHeader
            } else {
                Inkling2State::LookingForFrame
            };
            return true;
        }

        if let Some((ch_pos, ch_marker, channel)) = earliest_channel {
            let raw_header = self.buf.get(..ch_pos).unwrap_or("").trim();
            let header_fn_name = (!raw_header.is_empty()).then(|| raw_header.to_owned());
            self.buf.drain(..ch_pos.saturating_add(ch_marker.len()));
            if channel == Inkling2Channel::ToolJson {
                self.tool_json_buf.clear();
            }
            self.state = Inkling2State::ParsingContent {
                channel,
                header_fn_name,
            };
            return true;
        }

        false
    }

    fn step_parsing_content(
        &mut self,
        channel: Inkling2Channel,
        header_fn_name: Option<&str>,
        call_index: &mut usize,
        events: &mut Vec<StreamEvent>,
    ) -> bool {
        if let Some((end_pos, end_tag)) = find_earliest_marker(&self.buf, CONTENT_END_MARKERS) {
            let segment = self.buf.get(..end_pos).unwrap_or("").to_owned();
            self.buf.drain(..end_pos.saturating_add(end_tag.len()));
            self.finish_content_segment(&segment, channel, header_fn_name, call_index, events);
            self.state = if end_tag == INKLING2_MESSAGE_MODEL {
                Inkling2State::ParsingHeader
            } else {
                Inkling2State::LookingForFrame
            };
            return true;
        }

        if channel == Inkling2Channel::ToolJson {
            let overlap = tag_prefix_overlap_len(&self.buf, CONTENT_END_MARKERS);
            let take_len = self.buf.len().saturating_sub(overlap);
            if take_len > 0 {
                if let Some(prefix) = self.buf.get(..take_len) {
                    self.tool_json_buf.push_str(prefix);
                }
                self.buf.drain(..take_len);
            }
            return false;
        }

        let overlap = tag_prefix_overlap_len(&self.buf, CONTENT_END_MARKERS);
        let emit_len = self.buf.len().saturating_sub(overlap);
        if emit_len > 0 {
            let out = self.buf.get(..emit_len).unwrap_or("").to_owned();
            self.buf.drain(..emit_len);
            if !out.is_empty() {
                match channel {
                    Inkling2Channel::Thinking => events.push(StreamEvent::Reasoning(out)),
                    Inkling2Channel::Text => events.push(StreamEvent::Content(out)),
                    Inkling2Channel::ToolJson => {}
                }
            }
        }
        false
    }

    fn finish_content_segment(
        &mut self,
        segment: &str,
        channel: Inkling2Channel,
        header_fn_name: Option<&str>,
        call_index: &mut usize,
        events: &mut Vec<StreamEvent>,
    ) {
        match channel {
            Inkling2Channel::Thinking => {
                if !segment.is_empty() {
                    events.push(StreamEvent::Reasoning(segment.to_owned()));
                }
            }
            Inkling2Channel::Text => {
                if !segment.is_empty() {
                    events.push(StreamEvent::Content(segment.to_owned()));
                }
            }
            Inkling2Channel::ToolJson => {
                self.tool_json_buf.push_str(segment);
                let body = std::mem::take(&mut self.tool_json_buf);
                if let Some(delta) =
                    parse_inkling2_tool_call_body(&body, header_fn_name, *call_index)
                {
                    *call_index = call_index.saturating_add(1);
                    events.push(StreamEvent::ToolCall(delta));
                }
            }
        }
    }
}

fn strip_dangling_control_tail(text: &str) -> &str {
    let overlap = tag_prefix_overlap_len(text, FRAME_START_MARKERS);
    if overlap > 0 {
        let cut = text.len().saturating_sub(overlap);
        let tail = text.get(cut..).unwrap_or("");
        if tail.starts_with("<|") {
            return text.get(..cut).unwrap_or("");
        }
    }
    text
}

/// Strips `Inkling-2` control tokens and `<|content_thinking|>...<|end_message|>` frames from a
/// complete assistant string, returning clean visible text (used by batch parsers).
#[must_use]
pub fn strip_inkling2_frames_to_visible_text(text: &str) -> String {
    if !text.contains(INKLING2_MESSAGE_MODEL)
        && !text.contains(INKLING2_CONTENT_THINKING)
        && !text.contains(INKLING2_CONTENT_TEXT)
        && !text.contains(INKLING2_MODEL_END_SAMPLING)
        && !text.contains(INKLING2_END_MESSAGE)
    {
        return text.to_owned();
    }
    let mut tracker = Inkling2StreamTracker::new();
    let mut call_index = 0usize;
    let mut events = Vec::new();
    tracker.step(text, &mut call_index, &mut events);
    tracker.finish(&mut call_index, &mut events);
    let mut out = String::new();
    for ev in events {
        if let StreamEvent::Content(piece) = ev {
            out.push_str(&piece);
        }
    }
    out
}

/// Parses a complete `Inkling-2` assistant turn into `(reasoning_opt, visible_text, tool_deltas)`.
#[must_use]
pub fn parse_inkling2_complete(text: &str) -> (Option<String>, String, Vec<ToolCallDelta>) {
    let mut tracker = Inkling2StreamTracker::new();
    let mut call_index = 0usize;
    let mut events = Vec::new();
    tracker.step(text, &mut call_index, &mut events);
    tracker.finish(&mut call_index, &mut events);

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::new();
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(tc) => tools.push(tc),
        }
    }
    let reasoning_opt = (!reasoning.is_empty()).then_some(reasoning);
    (reasoning_opt, content, tools)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{
        ParserDialect, StreamingToolParser, TemplateDiffAnalyzer, coalesce_stream_events,
        verify_dialect_corpus,
    };

    #[test]
    fn inkling2_streaming_handles_thinking_text_tool_calls_and_arbitrary_splits() {
        let sample = concat!(
            "<|message_model|><|content_thinking|>Capital of France is Paris.<|end_message|>",
            "<|message_model|><|content_text|>The capital of France is Paris.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}",
            "<|end_message|>",
            "<|content_model_end_sampling|>"
        );

        for chunk_size in [1usize, 2, 3, 5, 7, 13, 29, sample.len()] {
            let mut parser = StreamingToolParser::new().with_dialect(ParserDialect::Inkling2Json);
            let mut events = Vec::new();
            for bytes in sample.as_bytes().chunks(chunk_size) {
                events.extend(parser.push_bytes(bytes));
            }
            events.extend(parser.finish());
            let coalesced = coalesce_stream_events(events);

            let mut reasoning = String::new();
            let mut content = String::new();
            let mut calls = Vec::new();
            for ev in coalesced {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCall(tc) => calls.push(tc),
                }
            }
            assert_eq!(
                reasoning, "Capital of France is Paris.",
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                content, "The capital of France is Paris.",
                "chunk_size={chunk_size}"
            );
            assert!(!content.contains("<|"), "leaked control tag in content");
            assert!(!reasoning.contains("<|"), "leaked control tag in reasoning");
            assert_eq!(calls.len(), 1, "chunk_size={chunk_size}");
            assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
            assert_eq!(
                calls[0].parsed_arguments,
                Some(serde_json::json!({"city": "Paris", "unit": "c"}))
            );
        }
    }

    #[test]
    fn inkling2_empty_thinking_at_effort_zero_emits_only_clean_text() {
        let sample = concat!(
            "<|message_model|><|content_thinking|><|end_message|>",
            "<|message_model|><|content_text|>Paris.<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        let mut parser = StreamingToolParser::new().with_dialect(ParserDialect::Inkling2Json);
        let mut events = parser.push(sample);
        events.extend(parser.finish());
        assert_eq!(events, vec![StreamEvent::Content("Paris.".to_owned())]);
    }

    #[test]
    fn inkling2_dialect_corpus_and_analyzer_verify() {
        let analyzer = TemplateDiffAnalyzer::new();
        let spec = analyzer
            .analyze_dialect(ParserDialect::Inkling2Json)
            .expect("analyze Inkling2Json dialect");
        assert!(spec.reasoning_open.is_some());
        assert!(spec.reasoning_close.is_some());
        let verified =
            verify_dialect_corpus(ParserDialect::Inkling2Json).expect("verify Inkling2Json corpus");
        assert!(verified >= 3);
        let agreed = analyzer
            .verify_corpus_agreement(ParserDialect::Inkling2Json)
            .expect("verify Inkling2Json corpus spec agreement");
        assert_eq!(agreed, verified);
    }
}
