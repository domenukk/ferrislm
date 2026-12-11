//! `OpenAI` Harmony (`gpt-oss`) 3-state control-token streaming FSM (`L106.B.1`).
//!
//! States:
//! 1. [`HarmonyState::LookingForMessageStart`]: scans for `<|start|>` (or an implicit stream-start
//!    header such as `<|channel|>...` / ` to=functions....` after a bare `<|start|>assistant` prompt),
//!    while stripping stray terminal control tokens (`<|return|>`, `<|endoftext|>`, `<|end|>`, `<|call|>`).
//! 2. [`HarmonyState::ParsingHeader`]: accumulates header up to `<|message|>`, extracting
//!    `role`, `<|channel|>{analysis|commentary|final}`, `<|constrain|>`, and
//!    `to=functions.<name>` / `recipient=functions.<name>`.
//! 3. [`HarmonyState::ParsingContent`]: streams content up to `<|end|>`, `<|call|>`, `<|return|>`,
//!    or `<|endoftext|>`:
//!    - `to=functions.<name>` -> [`StreamEvent::ToolCall`] (restoring original name via [`FunctionNameMap`]).
//!    - `channel == "analysis"` (without `to=`) -> [`StreamEvent::Reasoning`].
//!    - `channel == "final"` (or `"commentary"` without `to=`) -> [`StreamEvent::Content`].

use crate::{
    parser::{
        MalformedToolCall, MalformedToolCallReason, ParsedToolCall, StreamEvent, ToolCallDelta,
        ToolCallIdAllocator, ToolCallParse,
        dialects::{FunctionNameMap, tag_prefix_overlap_len, trailing_whitespace_len},
        json_repair::{
            ArgumentsOutcome, is_valid_or_namespaced_tool_name, parse_arguments_outcome,
        },
    },
    types::ToolCallId,
};

/// Harmony start-of-message control token.
pub const HARMONY_START: &str = "<|start|>";
/// Harmony header-to-content delimiter control token.
pub const HARMONY_MESSAGE: &str = "<|message|>";
/// Harmony channel control token.
pub const HARMONY_CHANNEL: &str = "<|channel|>";
/// Harmony constrain control token.
pub const HARMONY_CONSTRAIN: &str = "<|constrain|>";
/// Harmony end-of-message control token.
pub const HARMONY_END: &str = "<|end|>";
/// Harmony tool-call completion control token.
pub const HARMONY_CALL: &str = "<|call|>";
/// Harmony return/stop control token.
pub const HARMONY_RETURN: &str = "<|return|>";
/// Secondary end-of-text stop control token.
pub const HARMONY_ENDOFTEXT: &str = "<|endoftext|>";
/// Primary Harmony header recipient prefix (`to=functions.`).
pub const HARMONY_RECIPIENT_PREFIX_TO: &str = "to=functions.";
/// Alternate Harmony header recipient prefix (`recipient=functions.`).
pub const HARMONY_RECIPIENT_PREFIX_ALT: &str = "recipient=functions.";

const CHANNEL_ANALYSIS: &str = "analysis";
const CHANNEL_FINAL: &str = "final";
const CALL_ID_PREFIX: &str = "call_";
const EMPTY_JSON_OBJ: &str = "{}";

const HARMONY_END_DELIMITERS: &[&str] =
    &[HARMONY_END, HARMONY_CALL, HARMONY_RETURN, HARMONY_ENDOFTEXT];

const HARMONY_OUTSIDE_HOLD_TOKENS: &[&str] = &[
    HARMONY_START,
    HARMONY_CHANNEL,
    HARMONY_END,
    HARMONY_CALL,
    HARMONY_RETURN,
    HARMONY_ENDOFTEXT,
];

const HARMONY_OUTSIDE_DROP_TOKENS: &[&str] =
    &[HARMONY_RETURN, HARMONY_ENDOFTEXT, HARMONY_END, HARMONY_CALL];

/// Valid implicit header openers emitted immediately after a bare `<|start|>assistant` prompt.
const IMPLICIT_HEADER_PREFIXES: &[&str] = &[
    HARMONY_CHANNEL,
    "assistant<|channel|>",
    "assistant to=functions.",
    "assistant recipient=functions.",
    " to=functions.",
    "to=functions.",
    " recipient=functions.",
    "recipient=functions.",
];

/// 3-state Harmony control-token FSM state (`L106.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum HarmonyState {
    /// Waiting for `<|start|>` (or implicit stream-start header) to open a message frame.
    #[default]
    LookingForMessageStart,
    /// Accumulating role, channel, constraint, and recipient up to `<|message|>`.
    ParsingHeader,
    /// Streaming message payload up to `<|end|>`, `<|call|>`, `<|return|>`, or `<|endoftext|>`.
    ParsingContent {
        /// Parsed message channel (`"analysis"`, `"commentary"`, `"final"`).
        channel: String,
        /// Optional target function name from `to=functions.<name>`.
        recipient_fn: Option<String>,
        /// Whether leading whitespace inside this block is still being eaten.
        eating_leading_ws: bool,
    },
}

/// Incremental state tracker for the Harmony (`gpt-oss`) dialect (`L106.B.1`).
pub type HarmonyParser = HarmonyStreamTracker;

/// Incremental state tracker for the Harmony (`gpt-oss`) dialect.
#[derive(Debug, Clone)]
pub struct HarmonyStreamTracker {
    /// Current 3-state FSM position.
    pub state: HarmonyState,
    /// Pending unparsed text buffer.
    pub buf: String,
    /// Accumulated tool call argument payload for the active `to=functions.<name>` block.
    pub tool_args_buf: String,
    /// Whether no frame or visible content has been committed yet (allows implicit stream-start headers).
    at_stream_start: bool,
}

impl Default for HarmonyStreamTracker {
    fn default() -> Self {
        Self::new()
    }
}

enum HarmonyEmission<'a> {
    Events(&'a mut Vec<StreamEvent>),
    Outcome {
        allocate_id: ToolCallIdAllocator<'a>,
        out: &'a mut ToolCallParse,
    },
}

impl HarmonyEmission<'_> {
    fn push_content(&mut self, text: String) {
        match self {
            Self::Events(events) => events.push(StreamEvent::Content(text)),
            Self::Outcome { out, .. } => out.clean_text.push_str(&text),
        }
    }

    fn push_reasoning(&mut self, text: String) {
        if let Self::Events(events) = self {
            events.push(StreamEvent::Reasoning(text));
        }
    }
}

#[derive(Clone, Copy)]
struct ContentSegmentFinish<'a> {
    segment: &'a str,
    channel: &'a str,
    recipient_fn: Option<&'a str>,
    eating_leading_ws: bool,
    ended_with_call: bool,
}

impl HarmonyStreamTracker {
    /// Creates a new [`HarmonyStreamTracker`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: HarmonyState::LookingForMessageStart,
            buf: String::new(),
            tool_args_buf: String::new(),
            at_stream_start: true,
        }
    }

    /// Returns `true` when the tracker is currently buffering a Harmony tool-call frame (`O(1)`).
    #[must_use]
    pub const fn is_in_tool_call(&self) -> bool {
        matches!(
            self.state,
            HarmonyState::ParsingContent {
                recipient_fn: Some(_),
                ..
            }
        )
    }

    /// Processes newly appended text in `self.buf` and appends emitted [`StreamEvent`]s.
    pub fn step(
        &mut self,
        chunk: &str,
        fn_map: &FunctionNameMap,
        call_index: &mut usize,
        events: &mut Vec<StreamEvent>,
    ) {
        let mut sink = HarmonyEmission::Events(events);
        self.step_into(chunk, fn_map, call_index, &mut sink);
    }

    fn step_into(
        &mut self,
        chunk: &str,
        fn_map: &FunctionNameMap,
        call_index: &mut usize,
        sink: &mut HarmonyEmission<'_>,
    ) {
        self.buf.push_str(chunk);

        loop {
            match self.state.clone() {
                HarmonyState::LookingForMessageStart => {
                    if !self.step_looking_for_start(sink) {
                        break;
                    }
                }
                HarmonyState::ParsingHeader => {
                    if let Some(msg_pos) = self.buf.find(HARMONY_MESSAGE) {
                        let header = self.buf.get(..msg_pos).unwrap_or("");
                        let (channel, recipient_fn) = parse_harmony_header(header, fn_map);
                        self.buf
                            .drain(..msg_pos.saturating_add(HARMONY_MESSAGE.len()));
                        self.tool_args_buf.clear();
                        self.state = HarmonyState::ParsingContent {
                            channel,
                            recipient_fn,
                            eating_leading_ws: true,
                        };
                    } else {
                        break;
                    }
                }
                HarmonyState::ParsingContent {
                    ref channel,
                    ref recipient_fn,
                    eating_leading_ws,
                } => {
                    if !self.step_parsing_content(
                        channel,
                        recipient_fn.as_deref(),
                        eating_leading_ws,
                        call_index,
                        sink,
                    ) {
                        break;
                    }
                }
            }
        }
    }

    /// Returns `true` when state transitioned and the outer loop should continue.
    fn step_looking_for_start(&mut self, sink: &mut HarmonyEmission<'_>) -> bool {
        if self.buf.is_empty() {
            return false;
        }

        // Check earliest complete control token in outside state (`<|start|>` or drop tokens).
        let mut earliest_start = self.buf.find(HARMONY_START);
        let mut earliest_drop: Option<(usize, &str)> = None;
        for &tok in HARMONY_OUTSIDE_DROP_TOKENS {
            if let Some(pos) = self.buf.find(tok)
                && earliest_drop.is_none_or(|(best_pos, _)| pos < best_pos)
            {
                earliest_drop = Some((pos, tok));
            }
        }

        // Check implicit header start right at byte 0 (after bare `<|start|>assistant` prompt,
        // or if a channel frame opens directly with `<|channel|>`).
        if self.buf.starts_with(HARMONY_CHANNEL)
            || (self.at_stream_start
                && IMPLICIT_HEADER_PREFIXES
                    .iter()
                    .any(|&pfx| self.buf.starts_with(pfx)))
        {
            self.at_stream_start = false;
            self.state = HarmonyState::ParsingHeader;
            return true;
        }

        if let Some((drop_pos, drop_tok)) = earliest_drop
            && earliest_start.is_none_or(|sp| drop_pos < sp)
        {
            let before = self.buf.get(..drop_pos).unwrap_or("").trim();
            if !before.is_empty() {
                sink.push_content(before.to_owned());
            }
            self.buf.drain(..drop_pos.saturating_add(drop_tok.len()));
            self.at_stream_start = false;
            return !self.buf.is_empty();
        }

        if let Some(start_pos) = earliest_start.take() {
            let before = self.buf.get(..start_pos).unwrap_or("").trim();
            if !before.is_empty() {
                sink.push_content(before.to_owned());
            }
            self.buf
                .drain(..start_pos.saturating_add(HARMONY_START.len()));
            self.at_stream_start = false;
            self.state = HarmonyState::ParsingHeader;
            return true;
        }

        // Hold back if `self.buf` is still a strict prefix of any implicit stream-start header.
        if self.at_stream_start
            && IMPLICIT_HEADER_PREFIXES
                .iter()
                .any(|&pfx| pfx.starts_with(self.buf.as_str()))
        {
            return false;
        }
        // Hold back if `self.buf` is a strict prefix of `<|start|>` or `<|channel|>` at stream start.
        if self.at_stream_start
            && HARMONY_OUTSIDE_HOLD_TOKENS
                .iter()
                .any(|&tok| tok.starts_with(self.buf.as_str()))
        {
            return false;
        }

        self.at_stream_start = false;
        let overlap = tag_prefix_overlap_len(&self.buf, HARMONY_OUTSIDE_HOLD_TOKENS);
        let emit_len = self.buf.len().saturating_sub(overlap);
        if emit_len > 0 {
            let text = self.buf.get(..emit_len).unwrap_or("").to_owned();
            self.buf.drain(..emit_len);
            if !text.trim().is_empty() {
                sink.push_content(text);
            }
        }
        false
    }

    /// Returns `true` when state transitioned and the outer loop should continue.
    fn step_parsing_content(
        &mut self,
        channel: &str,
        recipient_fn: Option<&str>,
        eating_leading_ws: bool,
        call_index: &mut usize,
        sink: &mut HarmonyEmission<'_>,
    ) -> bool {
        let mut earliest_end: Option<(usize, &str)> = None;
        for &delim in HARMONY_END_DELIMITERS {
            if let Some(pos) = self.buf.find(delim)
                && earliest_end.is_none_or(|(best_pos, _)| pos < best_pos)
            {
                earliest_end = Some((pos, delim));
            }
        }

        if let Some((end_pos, delim)) = earliest_end {
            let segment = self.buf.get(..end_pos).unwrap_or("").to_owned();
            self.buf.drain(..end_pos.saturating_add(delim.len()));
            self.finish_content_segment(
                ContentSegmentFinish {
                    segment: &segment,
                    channel,
                    recipient_fn,
                    eating_leading_ws,
                    ended_with_call: delim == HARMONY_CALL,
                },
                call_index,
                sink,
            );
            self.state = HarmonyState::LookingForMessageStart;
            return true;
        }

        if recipient_fn.is_some() {
            // Hold tool call body until `<|call|>`, `<|end|>`, or `finish()` completes.
            return false;
        }

        if eating_leading_ws {
            let trimmed_len = self
                .buf
                .len()
                .saturating_sub(self.buf.trim_start_matches(char::is_whitespace).len());
            if trimmed_len > 0 {
                self.buf.drain(..trimmed_len);
            }
            if self.buf.is_empty() {
                return false;
            }
            self.state = HarmonyState::ParsingContent {
                channel: channel.to_owned(),
                recipient_fn: None,
                eating_leading_ws: false,
            };
        }

        let overlap = tag_prefix_overlap_len(&self.buf, HARMONY_END_DELIMITERS);
        let before_overlap = self
            .buf
            .get(..self.buf.len().saturating_sub(overlap))
            .unwrap_or("");
        // Hold trailing whitespace in both `analysis` and `final` so 1-byte streaming matches
        // single-shot batch parsing identically when trimmed before `<|end|>` / `<|return|>`.
        let ws_hold = trailing_whitespace_len(before_overlap);
        let hold_len = overlap.saturating_add(ws_hold);
        let emit_len = self.buf.len().saturating_sub(hold_len);
        if emit_len > 0 {
            let chunk_out = self.buf.get(..emit_len).unwrap_or("").to_owned();
            self.buf.drain(..emit_len);
            if channel == CHANNEL_ANALYSIS {
                sink.push_reasoning(chunk_out);
            } else {
                sink.push_content(chunk_out);
            }
        }
        false
    }

    /// Flushes any remaining buffered content at end-of-stream.
    pub fn finish(&mut self, call_index: &mut usize, events: &mut Vec<StreamEvent>) {
        let mut sink = HarmonyEmission::Events(events);
        self.finish_into(call_index, &mut sink);
    }

    fn finish_into(&mut self, call_index: &mut usize, sink: &mut HarmonyEmission<'_>) {
        match self.state.clone() {
            HarmonyState::ParsingContent {
                ref channel,
                ref recipient_fn,
                eating_leading_ws,
            } => {
                let rem = std::mem::take(&mut self.buf);
                self.finish_content_segment(
                    ContentSegmentFinish {
                        segment: &rem,
                        channel,
                        recipient_fn: recipient_fn.as_deref(),
                        eating_leading_ws,
                        ended_with_call: false,
                    },
                    call_index,
                    sink,
                );
                self.state = HarmonyState::LookingForMessageStart;
            }
            HarmonyState::LookingForMessageStart => {
                let rem = std::mem::take(&mut self.buf);
                let stripped = strip_harmony_control_tokens(&rem);
                let trimmed = stripped.trim();
                if !trimmed.is_empty() {
                    sink.push_content(trimmed.to_owned());
                }
            }
            HarmonyState::ParsingHeader => {
                // Incomplete control-token header at EOF is discarded rather than leaked as content.
                self.buf.clear();
                self.state = HarmonyState::LookingForMessageStart;
            }
        }
    }

    fn finish_content_segment(
        &mut self,
        ctx: ContentSegmentFinish<'_>,
        call_index: &mut usize,
        sink: &mut HarmonyEmission<'_>,
    ) {
        if let Some(tool_name) = ctx.recipient_fn {
            self.tool_args_buf.push_str(ctx.segment);
            let raw_args = self.tool_args_buf.trim().to_owned();
            self.tool_args_buf.clear();
            emit_harmony_tool_call(tool_name, &raw_args, call_index, sink);
            return;
        }

        if ctx.ended_with_call {
            let raw_trimmed = ctx.segment.trim();
            if let HarmonyEmission::Outcome { out, .. } = sink {
                out.malformed.push(MalformedToolCall::new(
                    None,
                    MalformedToolCallReason::MissingName,
                    raw_trimmed,
                ));
            } else {
                tracing::debug!(
                    "Harmony `<|call|>` frame had no valid `to=functions.<name>` recipient"
                );
            }
            return;
        }

        let cleaned = if ctx.eating_leading_ws {
            ctx.segment.trim_start_matches(char::is_whitespace)
        } else {
            ctx.segment
        };
        let trimmed = cleaned.trim_end_matches(char::is_whitespace);
        if trimmed.is_empty() {
            return;
        }
        if ctx.channel == CHANNEL_ANALYSIS {
            sink.push_reasoning(trimmed.to_owned());
        } else {
            sink.push_content(trimmed.to_owned());
        }
    }
}

fn emit_harmony_tool_call(
    tool_name: &str,
    raw_args: &str,
    call_index: &mut usize,
    sink: &mut HarmonyEmission<'_>,
) {
    if !is_valid_or_namespaced_tool_name(tool_name) {
        if let HarmonyEmission::Outcome { out, .. } = sink {
            out.malformed.push(MalformedToolCall::new(
                None,
                MalformedToolCallReason::MissingName,
                raw_args,
            ));
        } else {
            tracing::debug!(
                tool = tool_name,
                "Ignoring Harmony tool call with invalid name"
            );
        }
        return;
    }

    match parse_arguments_outcome(raw_args, raw_args) {
        ArgumentsOutcome::Parsed { value, repaired } if value.is_object() => {
            let canonical_args = match serde_json::to_string(&value) {
                Ok(encoded) => encoded,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        tool = tool_name,
                        "Harmony canonical tool args serialization failed"
                    );
                    EMPTY_JSON_OBJ.to_owned()
                }
            };
            let idx = *call_index;
            *call_index = call_index.saturating_add(1);
            match sink {
                HarmonyEmission::Events(events) => {
                    events.push(StreamEvent::ToolCall(ToolCallDelta {
                        id: ToolCallId::new(format!("{CALL_ID_PREFIX}{idx}")),
                        index: idx,
                        name: Some(tool_name.to_owned()),
                        arguments_delta: canonical_args.clone(),
                        arguments_buffer: canonical_args,
                        is_complete: true,
                        parsed_arguments: Some(value),
                    }));
                }
                HarmonyEmission::Outcome { allocate_id, out } => {
                    out.calls.push(ParsedToolCall {
                        id: allocate_id(idx),
                        index: idx,
                        name: tool_name.to_owned(),
                        arguments_raw: canonical_args,
                        arguments: value,
                        was_repaired: repaired,
                    });
                }
            }
        }
        ArgumentsOutcome::Parsed { value, .. } => {
            tracing::debug!(
                tool = tool_name,
                "Harmony tool call arguments parsed as non-object JSON"
            );
            match sink {
                HarmonyEmission::Events(events) => {
                    let idx = *call_index;
                    *call_index = call_index.saturating_add(1);
                    events.push(StreamEvent::ToolCall(ToolCallDelta {
                        id: ToolCallId::new(format!("{CALL_ID_PREFIX}{idx}")),
                        index: idx,
                        name: Some(tool_name.to_owned()),
                        arguments_delta: raw_args.to_owned(),
                        arguments_buffer: raw_args.to_owned(),
                        is_complete: true,
                        parsed_arguments: Some(value),
                    }));
                }
                HarmonyEmission::Outcome { out, .. } => {
                    out.malformed.push(MalformedToolCall::new(
                        Some(tool_name.to_owned()),
                        MalformedToolCallReason::ArgumentsNotObject,
                        raw_args,
                    ));
                }
            }
        }
        ArgumentsOutcome::Unrecoverable => {
            tracing::debug!(
                tool = tool_name,
                "Harmony tool call arguments unrecoverable after JSON repair"
            );
            match sink {
                HarmonyEmission::Events(events) => {
                    let idx = *call_index;
                    *call_index = call_index.saturating_add(1);
                    events.push(StreamEvent::ToolCall(ToolCallDelta {
                        id: ToolCallId::new(format!("{CALL_ID_PREFIX}{idx}")),
                        index: idx,
                        name: Some(tool_name.to_owned()),
                        arguments_delta: raw_args.to_owned(),
                        arguments_buffer: raw_args.to_owned(),
                        is_complete: true,
                        parsed_arguments: None,
                    }));
                }
                HarmonyEmission::Outcome { out, .. } => {
                    out.malformed.push(MalformedToolCall::new(
                        Some(tool_name.to_owned()),
                        MalformedToolCallReason::UnparseableArguments,
                        raw_args,
                    ));
                }
            }
        }
    }
}

fn strip_harmony_control_tokens(input: &str) -> String {
    const ALL_CONTROL_TOKENS: &[&str] = &[
        HARMONY_START,
        HARMONY_END,
        HARMONY_MESSAGE,
        HARMONY_CHANNEL,
        HARMONY_CONSTRAIN,
        HARMONY_CALL,
        HARMONY_RETURN,
        HARMONY_ENDOFTEXT,
    ];
    let mut cleaned = input.to_owned();
    for &tok in ALL_CONTROL_TOKENS {
        if cleaned.contains(tok) {
            cleaned = cleaned.replace(tok, "");
        }
    }
    cleaned
}

/// Returns `true` when `text` contains `OpenAI` Harmony control-token framing markers.
#[must_use]
pub fn contains_harmony_markers(text: &str) -> bool {
    let has_msg_frame = text.contains(HARMONY_MESSAGE)
        && (text.contains(HARMONY_START)
            || text.contains(HARMONY_CHANNEL)
            || text.contains(HARMONY_CALL)
            || text.contains(HARMONY_END)
            || text.contains(HARMONY_RETURN)
            || text.contains(HARMONY_RECIPIENT_PREFIX_TO)
            || text.contains(HARMONY_RECIPIENT_PREFIX_ALT));
    let has_call_frame = text.contains(HARMONY_CALL)
        && (text.contains(HARMONY_START)
            || text.contains(HARMONY_CHANNEL)
            || text.contains(HARMONY_RECIPIENT_PREFIX_TO)
            || text.contains(HARMONY_RECIPIENT_PREFIX_ALT));
    has_msg_frame || has_call_frame
}

pub(crate) fn earliest_harmony_opener_pos(text: &str) -> Option<usize> {
    if !contains_harmony_markers(text) {
        return None;
    }
    let trimmed = text.trim_start();
    let leading_ws = text.len().saturating_sub(trimmed.len());
    if IMPLICIT_HEADER_PREFIXES
        .iter()
        .any(|&pfx| text.starts_with(pfx) || trimmed.starts_with(pfx))
    {
        return Some(leading_ws);
    }
    [HARMONY_START, HARMONY_CHANNEL]
        .iter()
        .filter_map(|&tok| text.find(tok))
        .min()
}

/// Parses a complete `OpenAI` Harmony assistant response into a typed [`ToolCallParse`].
///
/// Surfaces unrecoverable arguments or missing tool names as [`MalformedToolCall`]
/// instead of substituting `{}`.
#[must_use]
pub fn parse_harmony_outcome(
    raw: &str,
    fn_map: &FunctionNameMap,
    start_index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
) -> ToolCallParse {
    let trimmed = raw.trim_start();
    let input = if !raw.starts_with(HARMONY_START)
        && IMPLICIT_HEADER_PREFIXES
            .iter()
            .any(|&pfx| trimmed.starts_with(pfx))
    {
        trimmed
    } else {
        raw
    };
    let mut tracker = HarmonyStreamTracker::new();
    let mut call_index = start_index;
    let mut out = ToolCallParse::default();
    let mut sink = HarmonyEmission::Outcome {
        allocate_id,
        out: &mut out,
    };
    tracker.step_into(input, fn_map, &mut call_index, &mut sink);
    tracker.finish_into(&mut call_index, &mut sink);
    out
}

/// Parses a complete `OpenAI` Harmony assistant response into `(reasoning_content, visible_content, tool_calls)`.
///
/// Reuses [`HarmonyStreamTracker`] as the single source of truth so non-streaming and streaming
/// endpoints produce identical channel separation and tool-call extraction.
#[must_use]
pub fn parse_harmony_complete(
    raw: &str,
    fn_map: &FunctionNameMap,
) -> (Option<String>, String, Vec<ToolCallDelta>) {
    let mut tracker = HarmonyStreamTracker::new();
    let mut call_index = 0usize;
    let mut events = Vec::new();
    tracker.step(raw, fn_map, &mut call_index, &mut events);
    tracker.finish(&mut call_index, &mut events);

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => {
                if !reasoning.is_empty() && !r.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(&r);
            }
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(tc) => tool_calls.push(tc),
        }
    }
    let reasoning_trimmed = reasoning.trim();
    let reasoning_opt = (!reasoning_trimmed.is_empty()).then(|| reasoning_trimmed.to_owned());
    (reasoning_opt, content, tool_calls)
}

fn parse_harmony_header(header: &str, fn_map: &FunctionNameMap) -> (String, Option<String>) {
    let mut channel = CHANNEL_FINAL.to_owned();
    let mut recipient_fn: Option<String> = None;

    if let Some(ch_pos) = header.find(HARMONY_CHANNEL) {
        let after_ch = header
            .get(ch_pos.saturating_add(HARMONY_CHANNEL.len())..)
            .unwrap_or("");
        let ch_token: String = after_ch
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !ch_token.is_empty() {
            channel = ch_token;
        }
    }

    for token in header.split(|c: char| c.is_whitespace() || c == '<' || c == '>') {
        let maybe_fn = token
            .strip_prefix(HARMONY_RECIPIENT_PREFIX_TO)
            .or_else(|| token.strip_prefix(HARMONY_RECIPIENT_PREFIX_ALT));
        if let Some(raw_fn) = maybe_fn {
            let clean_fn: String = raw_fn
                .chars()
                .take_while(|c| {
                    c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '/' || *c == '-'
                })
                .collect();
            if !clean_fn.is_empty() {
                recipient_fn = Some(fn_map.from_harmony(&clean_fn));
                break;
            }
        }
    }

    (channel, recipient_fn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_tool_calls_outcome;

    fn test_alloc(idx: usize) -> ToolCallId {
        ToolCallId::new(format!("call_{idx}"))
    }

    #[test]
    fn test_parse_tool_calls_outcome_harmony_valid_and_malformed() {
        let valid_turn = concat!(
            "<|channel|>analysis<|message|>Need to inspect Cargo.toml.<|end|>",
            "<|start|>assistant<|channel|>commentary to=functions.file_read <|constrain|>json",
            "<|message|>{\"path\":\"Cargo.toml\"}<|call|>",
            "<|start|>assistant<|channel|>final<|message|>Reading now.<|return|>"
        );
        let parsed = parse_tool_calls_outcome(valid_turn, 0, &test_alloc);
        assert_eq!(parsed.clean_text, "Reading now.");
        assert_eq!(parsed.malformed.len(), 0);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "file_read");
        assert_eq!(parsed.calls[0].arguments["path"], "Cargo.toml");
        assert!(!parsed.calls[0].was_repaired);

        let unrecoverable = concat!(
            "<|start|>assistant<|channel|>commentary to=functions.file_read <|constrain|>json",
            "<|message|>not valid json at all <<<!!!<|call|>"
        );
        let bad = parse_tool_calls_outcome(unrecoverable, 0, &test_alloc);
        assert!(
            bad.calls.is_empty(),
            "unrecoverable Harmony JSON must not silently substitute empty object: {:?}",
            bad.calls
        );
        assert_eq!(bad.malformed.len(), 1);
        assert_eq!(bad.malformed[0].name.as_deref(), Some("file_read"));
        assert_eq!(
            bad.malformed[0].reason,
            MalformedToolCallReason::UnparseableArguments
        );

        let non_object = concat!(
            "<|start|>assistant<|channel|>commentary to=functions.file_read",
            "<|message|>[1, 2, 3]<|call|>"
        );
        let arr_bad = parse_tool_calls_outcome(non_object, 0, &test_alloc);
        assert_eq!(arr_bad.calls.len(), 0);
        assert_eq!(arr_bad.malformed.len(), 1);
        assert_eq!(
            arr_bad.malformed[0].reason,
            MalformedToolCallReason::ArgumentsNotObject
        );

        let missing_name = "<|start|>assistant<|channel|>commentary<|message|>{\"x\":1}<|call|>";
        let no_name = parse_tool_calls_outcome(missing_name, 0, &test_alloc);
        assert_eq!(no_name.calls.len(), 0);
        assert_eq!(no_name.malformed.len(), 1);
        assert_eq!(
            no_name.malformed[0].reason,
            MalformedToolCallReason::MissingName
        );
    }

    #[test]
    fn test_standard_tool_call_containing_harmony_tokens_is_not_hijacked() {
        let std_turn = concat!(
            "Updating parser docs.\n",
            "<tool_call>{\"name\":\"edit_file\",\"arguments\":",
            "{\"old_str\":\"<|start|>assistant<|channel|>final<|message|>hi<|return|>\"}}</tool_call>"
        );
        let parsed = parse_tool_calls_outcome(std_turn, 0, &test_alloc);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "edit_file");
        assert_eq!(parsed.malformed.len(), 0);
    }
}
