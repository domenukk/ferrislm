//! Generic streaming parser engine driven by [`ToolCallParserSpec`] (`L143.B.1`).

use flm_tokenizer::chat_template::ToolSpec;

use super::ToolCallParserSpec;
use crate::{
    parser::{
        ParsedToolCall, StreamEvent, ToolCallDelta,
        dialects::{
            FunctionNameMap, TAG_DEEPSEEK_TOOL_SEP, parse_deepseek3_tool_call_body,
            parse_gemma4_tool_call_body, parse_ministral_tool_calls_body,
            parse_qwen3_coder_args_with_schema, tag_prefix_overlap_len, trailing_whitespace_len,
        },
        find_balanced_array_end,
        gcml::{
            TAG_GCML_INVOKE_OPEN_PREFIX, TAG_GCML_PARAM_OPEN_PREFIX, TAG_GCML_TOOL_CALLS_CLOSE,
            TAG_GCML_TOOL_CALLS_OPEN, parse_gcml_invoke_body,
        },
        json_repair::{
            extract_arguments_str, extract_name_from_raw, parse_xml_args_to_json_str, repair_json,
            strip_fences,
        },
        strip_think_tags,
    },
    types::ToolCallId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecParserState {
    Text,
    Reasoning,
    ToolCall,
}

/// Generic streaming parser engine driven by [`ToolCallParserSpec`] (`L143.B.1`).
#[derive(Debug, Clone)]
pub struct StreamingSpecParser {
    spec: ToolCallParserSpec,
    state: SpecParserState,
    pending_prefix: String,
    reasoning_hold_buf: String,
    tool_call_buffer: String,
    current_call_index: usize,
    tools: Vec<ToolSpec>,
    fn_name_map: FunctionNameMap,
    utf8_tail: Vec<u8>,
    eating_reasoning_ws: bool,
    eating_leading_reasoning_ws: bool,
}

impl StreamingSpecParser {
    /// Creates a new [`StreamingSpecParser`] configured with `spec`.
    #[must_use]
    pub const fn new(spec: ToolCallParserSpec) -> Self {
        Self {
            spec,
            state: SpecParserState::Text,
            pending_prefix: String::new(),
            reasoning_hold_buf: String::new(),
            tool_call_buffer: String::new(),
            current_call_index: 0,
            tools: Vec::new(),
            fn_name_map: FunctionNameMap::new(),
            utf8_tail: Vec::new(),
            eating_reasoning_ws: false,
            eating_leading_reasoning_ws: false,
        }
    }

    /// Configures available tool specifications for schema type coercion and validation.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.fn_name_map = FunctionNameMap::from_tools(&tools);
        self.tools = tools;
        self
    }

    /// Configures bidirectional tool name mapping for Harmony or MCP normalization.
    #[must_use]
    pub fn with_function_name_map(mut self, map: FunctionNameMap) -> Self {
        self.fn_name_map = map;
        self
    }

    /// Sets the initial 0-based tool call index.
    #[must_use]
    pub const fn with_call_index(mut self, index: usize) -> Self {
        self.current_call_index = index;
        self
    }

    /// Returns a reference to the active [`ToolCallParserSpec`].
    #[must_use]
    pub const fn spec(&self) -> &ToolCallParserSpec {
        &self.spec
    }

    /// Returns `true` when the spec parser is currently inside a tool call block (`O(1)`).
    #[must_use]
    pub const fn is_in_tool_call(&self) -> bool {
        matches!(self.state, SpecParserState::ToolCall)
    }

    /// Feeds raw UTF-8 byte chunks, buffering multi-byte codepoint splits cleanly.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        self.utf8_tail.extend_from_slice(bytes);
        let valid_len = match std::str::from_utf8(&self.utf8_tail) {
            Ok(_) => self.utf8_tail.len(),
            Err(err) => err.valid_up_to(),
        };
        if valid_len == 0 {
            return Vec::new();
        }
        let valid_slice = self.utf8_tail.get(..valid_len).unwrap_or(&[]);
        let valid_str = String::from_utf8_lossy(valid_slice).into_owned();
        self.utf8_tail.drain(..valid_len);
        self.push(&valid_str)
    }

    /// Feeds a new text chunk into the streaming parser, appending emitted events into `out`.
    pub fn push_into(&mut self, chunk: &str, out: &mut Vec<StreamEvent>) {
        let combined = if self.pending_prefix.is_empty() {
            std::borrow::Cow::Borrowed(chunk)
        } else {
            let mut s = std::mem::take(&mut self.pending_prefix);
            s.push_str(chunk);
            std::borrow::Cow::Owned(s)
        };

        let combined_str: &str = combined.as_ref();
        let mut cursor = 0;
        let len = combined_str.len();

        while cursor < len {
            match self.state {
                SpecParserState::Text => {
                    self.process_text_chunk(combined_str, &mut cursor, len, out);
                }
                SpecParserState::Reasoning => {
                    self.process_reasoning_chunk(combined_str, &mut cursor, len, out);
                }
                SpecParserState::ToolCall => {
                    self.process_tool_call_chunk(combined_str, &mut cursor, len, out);
                }
            }
        }
    }

    /// Feeds a new text chunk into the streaming parser and returns emitted events.
    pub fn push(&mut self, chunk: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.push_into(chunk, &mut events);
        events
    }

    /// Flushes any pending trailing buffers at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if !self.utf8_tail.is_empty() {
            let tail_str = String::from_utf8_lossy(&self.utf8_tail).into_owned();
            self.utf8_tail.clear();
            events.extend(self.push(&tail_str));
        }

        if !self.reasoning_hold_buf.is_empty() {
            let held = std::mem::take(&mut self.reasoning_hold_buf);
            let trimmed = held.trim_end_matches(char::is_whitespace);
            if !trimmed.is_empty() {
                events.push(StreamEvent::Reasoning(trimmed.to_owned()));
            }
        }

        if !self.pending_prefix.is_empty() {
            let prefix = std::mem::take(&mut self.pending_prefix);
            match self.state {
                SpecParserState::Text => {
                    let cleaned = strip_control_tokens(&prefix);
                    if !cleaned.is_empty() {
                        events.push(StreamEvent::Content(cleaned));
                    }
                }
                SpecParserState::Reasoning => {
                    let trimmed = prefix.trim_end_matches(char::is_whitespace);
                    if !trimmed.is_empty() {
                        events.push(StreamEvent::Reasoning(trimmed.to_owned()));
                    }
                }
                SpecParserState::ToolCall => {
                    self.tool_call_buffer.push_str(&prefix);
                }
            }
        }

        if self.state == SpecParserState::ToolCall && !self.tool_call_buffer.is_empty() {
            if let Some(delta) = self.parse_current_tool_call(&self.tool_call_buffer) {
                events.push(StreamEvent::ToolCall(delta));
                self.current_call_index = self.current_call_index.saturating_add(1);
            }
            self.tool_call_buffer.clear();
            self.state = SpecParserState::Text;
        }

        events
    }

    fn process_text_chunk(
        &mut self,
        combined: &str,
        cursor: &mut usize,
        len: usize,
        events: &mut Vec<StreamEvent>,
    ) {
        const WATCH_CONTAINERS: &[&str] = &[
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁calls▁end｜>",
            TAG_GCML_TOOL_CALLS_OPEN,
            TAG_GCML_TOOL_CALLS_CLOSE,
            "<|im_end|>",
            "<|role_end|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
            "<|start|>assistant<|message|>",
            "<|start|>assistant",
            "<|start|>",
        ];

        let Some(rest) = combined.get(*cursor..) else {
            *cursor = len;
            return;
        };

        if self.eating_reasoning_ws {
            let trimmed = rest.trim_start_matches(char::is_whitespace);
            let ws_len = rest.len().saturating_sub(trimmed.len());
            *cursor = (*cursor).saturating_add(ws_len);
            if *cursor >= len {
                return;
            }
            self.eating_reasoning_ws = false;
        }

        let Some(rest) = combined.get(*cursor..) else {
            *cursor = len;
            return;
        };

        // Skip outer conversation container markers (ChatML, Harmony, DeepSeek)
        if rest.starts_with("<|im_end|>") {
            *cursor = (*cursor).saturating_add("<|im_end|>".len());
            return;
        }
        if rest.starts_with("<|role_end|>") {
            *cursor = (*cursor).saturating_add("<|role_end|>".len());
            return;
        }
        if rest.starts_with("<|end|>") {
            *cursor = (*cursor).saturating_add("<|end|>".len());
            return;
        }
        if rest.starts_with("<｜tool▁calls▁begin｜>") {
            *cursor = (*cursor).saturating_add("<｜tool▁calls▁begin｜>".len());
            return;
        }
        if rest.starts_with("<｜tool▁calls▁end｜>") {
            *cursor = (*cursor).saturating_add("<｜tool▁calls▁end｜>".len());
            return;
        }
        if rest.starts_with(TAG_GCML_TOOL_CALLS_OPEN) {
            *cursor = (*cursor).saturating_add(TAG_GCML_TOOL_CALLS_OPEN.len());
            return;
        }
        if rest.starts_with(TAG_GCML_TOOL_CALLS_CLOSE) {
            *cursor = (*cursor).saturating_add(TAG_GCML_TOOL_CALLS_CLOSE.len());
            return;
        }

        // Harmony channel header: `<|start|>assistant<|channel|>...<|message|>`
        if rest.starts_with("<|start|>")
            && let Some(msg_pos) = rest.find("<|message|>")
            && !rest.get(..msg_pos).unwrap_or("").contains("to=")
            && !rest.get(..msg_pos).unwrap_or("").contains("analysis")
        {
            *cursor = (*cursor)
                .saturating_add(msg_pos)
                .saturating_add("<|message|>".len());
            return;
        }

        let next_reason = self
            .spec
            .reasoning_open
            .as_ref()
            .and_then(|ro| rest.find(ro));
        let next_call = rest.find(&self.spec.call_open);

        match (next_reason, next_call) {
            (None, None) => {
                let mut watch = vec![self.spec.call_open.as_str()];
                if let Some(ref ro) = self.spec.reasoning_open {
                    watch.push(ro.as_str());
                }
                watch.extend_from_slice(WATCH_CONTAINERS);
                let overlap = tag_prefix_overlap_len(rest, &watch);
                let consume_len = rest.len().saturating_sub(overlap);
                if consume_len > 0
                    && let Some(c) = rest.get(..consume_len)
                {
                    let cleaned = strip_control_tokens(c);
                    if !cleaned.is_empty() {
                        events.push(StreamEvent::Content(cleaned));
                    }
                }
                if overlap > 0
                    && let Some(rem) = rest.get(consume_len..)
                {
                    rem.clone_into(&mut self.pending_prefix);
                }
                *cursor = len;
            }
            (Some(r_pos), None) => {
                let ro_len = self.spec.reasoning_open.as_ref().map_or(0, String::len);
                if let Some(c) = rest.get(..r_pos)
                    && !c.is_empty()
                {
                    let cleaned = strip_control_tokens(c);
                    if !cleaned.is_empty() {
                        events.push(StreamEvent::Content(cleaned));
                    }
                }
                *cursor = (*cursor).saturating_add(r_pos).saturating_add(ro_len);
                self.state = SpecParserState::Reasoning;
                self.eating_leading_reasoning_ws = true;
            }
            (None, Some(c_pos)) => {
                let co_len = self.spec.call_open.len();
                if let Some(c) = rest.get(..c_pos)
                    && !c.is_empty()
                {
                    let cleaned = strip_control_tokens(c);
                    if !cleaned.is_empty() {
                        events.push(StreamEvent::Content(cleaned));
                    }
                }
                *cursor = (*cursor).saturating_add(c_pos).saturating_add(co_len);
                self.tool_call_buffer.clear();
                self.state = SpecParserState::ToolCall;
            }
            (Some(r_pos), Some(c_pos)) => {
                if r_pos < c_pos {
                    let ro_len = self.spec.reasoning_open.as_ref().map_or(0, String::len);
                    if let Some(c) = rest.get(..r_pos)
                        && !c.is_empty()
                    {
                        let cleaned = strip_control_tokens(c);
                        if !cleaned.is_empty() {
                            events.push(StreamEvent::Content(cleaned));
                        }
                    }
                    *cursor = (*cursor).saturating_add(r_pos).saturating_add(ro_len);
                    self.state = SpecParserState::Reasoning;
                    self.eating_leading_reasoning_ws = true;
                } else {
                    let co_len = self.spec.call_open.len();
                    if let Some(c) = rest.get(..c_pos)
                        && !c.is_empty()
                    {
                        let cleaned = strip_control_tokens(c);
                        if !cleaned.is_empty() {
                            events.push(StreamEvent::Content(cleaned));
                        }
                    }
                    *cursor = (*cursor).saturating_add(c_pos).saturating_add(co_len);
                    self.tool_call_buffer.clear();
                    self.state = SpecParserState::ToolCall;
                }
            }
        }
    }

    fn process_reasoning_chunk(
        &mut self,
        combined: &str,
        cursor: &mut usize,
        len: usize,
        events: &mut Vec<StreamEvent>,
    ) {
        let Some(rest) = combined.get(*cursor..) else {
            *cursor = len;
            return;
        };
        *cursor = len;
        self.reasoning_hold_buf.push_str(rest);

        let Some(ref close_tag) = self.spec.reasoning_close else {
            let emitted = std::mem::take(&mut self.reasoning_hold_buf);
            if !emitted.is_empty() {
                events.push(StreamEvent::Reasoning(emitted));
            }
            self.state = SpecParserState::Text;
            return;
        };

        if self.eating_leading_reasoning_ws {
            let ws_len = self.reasoning_hold_buf.len().saturating_sub(
                self.reasoning_hold_buf
                    .trim_start_matches(char::is_whitespace)
                    .len(),
            );
            if ws_len > 0 {
                self.reasoning_hold_buf.drain(..ws_len);
            }
            if !self.reasoning_hold_buf.is_empty() {
                self.eating_leading_reasoning_ws = false;
            }
        }

        if let Some(close_pos) = self.reasoning_hold_buf.find(close_tag.as_str()) {
            let before = self.reasoning_hold_buf.get(..close_pos).unwrap_or("");
            let trimmed = before.trim_end_matches(char::is_whitespace);
            if !trimmed.is_empty() {
                events.push(StreamEvent::Reasoning(trimmed.to_owned()));
            }
            let after = self
                .reasoning_hold_buf
                .get(close_pos.saturating_add(close_tag.len())..)
                .unwrap_or("")
                .to_owned();
            self.reasoning_hold_buf.clear();
            self.state = SpecParserState::Text;
            self.eating_reasoning_ws = true;
            self.eating_leading_reasoning_ws = false;
            if !after.is_empty() {
                let mut sub_cursor = 0;
                let sub_len = after.len();
                while sub_cursor < sub_len {
                    match self.state {
                        SpecParserState::Text => {
                            self.process_text_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                        SpecParserState::Reasoning => {
                            self.process_reasoning_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                        SpecParserState::ToolCall => {
                            self.process_tool_call_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                    }
                }
            }
            return;
        }

        let overlap = tag_prefix_overlap_len(&self.reasoning_hold_buf, &[close_tag.as_str()]);
        let before_overlap = self
            .reasoning_hold_buf
            .get(..self.reasoning_hold_buf.len().saturating_sub(overlap))
            .unwrap_or("");
        let trailing_ws = trailing_whitespace_len(before_overlap);
        let hold_len = overlap.saturating_add(trailing_ws);
        let consume_len = self.reasoning_hold_buf.len().saturating_sub(hold_len);
        if consume_len > 0
            && let Some(safe_part) = self.reasoning_hold_buf.get(..consume_len)
        {
            events.push(StreamEvent::Reasoning(safe_part.to_owned()));
            self.reasoning_hold_buf.drain(..consume_len);
        }
    }

    fn process_tool_call_chunk(
        &mut self,
        combined: &str,
        cursor: &mut usize,
        len: usize,
        events: &mut Vec<StreamEvent>,
    ) {
        let Some(rest) = combined.get(*cursor..) else {
            *cursor = len;
            return;
        };

        if self.spec.call_close.is_empty() || self.spec.call_close == "]" {
            self.tool_call_buffer.push_str(rest);
            *cursor = len;
            let trimmed = self.tool_call_buffer.trim_start();
            if trimmed.starts_with('[')
                && let Some(end_idx) = find_balanced_array_end(trimmed)
            {
                let leading_ws = self.tool_call_buffer.len().saturating_sub(trimmed.len());
                let consumed = leading_ws.saturating_add(end_idx);
                let remainder = self
                    .tool_call_buffer
                    .get(consumed..)
                    .unwrap_or("")
                    .to_owned();
                self.tool_call_buffer.truncate(consumed);
                if let Some(delta) = self.parse_current_tool_call(&self.tool_call_buffer) {
                    events.push(StreamEvent::ToolCall(delta));
                    self.current_call_index = self.current_call_index.saturating_add(1);
                }
                self.tool_call_buffer.clear();
                self.state = SpecParserState::Text;
                if !remainder.is_empty() {
                    let mut sub_cursor = 0;
                    let sub_len = remainder.len();
                    while sub_cursor < sub_len {
                        match self.state {
                            SpecParserState::Text => {
                                self.process_text_chunk(
                                    &remainder,
                                    &mut sub_cursor,
                                    sub_len,
                                    events,
                                );
                            }
                            SpecParserState::Reasoning => {
                                self.process_reasoning_chunk(
                                    &remainder,
                                    &mut sub_cursor,
                                    sub_len,
                                    events,
                                );
                            }
                            SpecParserState::ToolCall => {
                                self.process_tool_call_chunk(
                                    &remainder,
                                    &mut sub_cursor,
                                    sub_len,
                                    events,
                                );
                            }
                        }
                    }
                }
            }
            return;
        }

        let end_tag = &self.spec.call_close;
        if let Some(end_pos) = rest.find(end_tag.as_str()) {
            let abs_end_pos = (*cursor).saturating_add(end_pos);
            if let Some(chunk_text) = combined.get(*cursor..abs_end_pos) {
                self.tool_call_buffer.push_str(chunk_text);
            }
            *cursor = abs_end_pos.saturating_add(end_tag.len());
            if let Some(delta) = self.parse_current_tool_call(&self.tool_call_buffer) {
                events.push(StreamEvent::ToolCall(delta));
                self.current_call_index = self.current_call_index.saturating_add(1);
            }
            self.tool_call_buffer.clear();
            self.state = SpecParserState::Text;
        } else {
            let overlap = tag_prefix_overlap_len(rest, &[end_tag.as_str()]);
            let consume_len = rest.len().saturating_sub(overlap);
            if consume_len > 0
                && let Some(chunk_text) = rest.get(..consume_len)
            {
                self.tool_call_buffer.push_str(chunk_text);
            }
            if overlap > 0
                && let Some(rem) = rest.get(consume_len..)
            {
                rem.clone_into(&mut self.pending_prefix);
            }
            *cursor = len;
        }
    }

    fn parse_current_tool_call(&self, raw: &str) -> Option<ToolCallDelta> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }

        // Fast-path dialect parsers when specific structural markers are present
        if self.spec.call_open == TAG_GCML_INVOKE_OPEN_PREFIX
            || trimmed.contains(TAG_GCML_PARAM_OPEN_PREFIX)
        {
            return parse_gcml_invoke_body(trimmed, self.current_call_index);
        }
        if trimmed.contains("call:") && trimmed.contains('{') {
            return parse_gemma4_tool_call_body(trimmed, self.current_call_index);
        }
        if trimmed.contains(TAG_DEEPSEEK_TOOL_SEP) {
            return parse_deepseek3_tool_call_body(trimmed, self.current_call_index);
        }
        if trimmed.starts_with('[') {
            let calls = parse_ministral_tool_calls_body(trimmed, self.current_call_index);
            if let Some(first) = calls.into_iter().next() {
                return Some(first);
            }
        }

        // Spec-driven generic extraction
        let (name, args_raw) = self.extract_name_and_args_from_body(trimmed);
        let name_str = name?;

        let resolved_name = self.fn_name_map.from_harmony(&name_str);
        let canonical_args = self.parse_args_payload(&args_raw, Some(&resolved_name));
        let parsed_val = match serde_json::from_str::<serde_json::Value>(&canonical_args) {
            Ok(v) if !crate::parser::repair_discarded_content(&args_raw, &v) => Some(v),
            Ok(_) => {
                tracing::warn!(
                    args_raw,
                    "Spec parser: JSON repair discarded all non-empty arguments; leaving parsed_arguments as None"
                );
                None
            }
            Err(err) => {
                tracing::debug!(error = %err, "Spec parser: JSON parse error, repairing");
                let repaired = repair_json(&canonical_args);
                match serde_json::from_str::<serde_json::Value>(&repaired) {
                    Ok(v) if !crate::parser::repair_discarded_content(&args_raw, &v) => Some(v),
                    Ok(_) => None,
                    Err(repair_err) => {
                        tracing::warn!(error = %repair_err, "Spec parser: repaired JSON parse failed");
                        None
                    }
                }
            }
        };

        Some(ToolCallDelta {
            id: ToolCallId::new(format!("call_{}", self.current_call_index)),
            index: self.current_call_index,
            name: Some(resolved_name),
            arguments_delta: canonical_args.clone(),
            arguments_buffer: canonical_args,
            is_complete: true,
            parsed_arguments: parsed_val,
        })
    }

    fn extract_name_and_args_from_body(&self, body: &str) -> (Option<String>, String) {
        let name = if let Some(ref no) = self.spec.name_open {
            if let Some(no_pos) = body.find(no.as_str()) {
                let after = body.get(no_pos.saturating_add(no.len())..).unwrap_or("");
                let candidate = if let Some(ref nc) = self.spec.name_close {
                    if let Some(nc_pos) = after.find(nc.as_str()) {
                        after.get(..nc_pos).unwrap_or(after)
                    } else {
                        after
                    }
                } else {
                    after.split_whitespace().next().unwrap_or(after)
                };
                let trimmed = candidate.trim().trim_matches('"');
                let clean_name = trimmed.strip_prefix("functions.").unwrap_or(trimmed);
                if clean_name.is_empty() {
                    None
                } else {
                    Some(clean_name.to_owned())
                }
            } else {
                extract_name_from_raw(body)
            }
        } else {
            extract_name_from_raw(body).or_else(|| {
                if body.contains("<arg_key>") {
                    let first_line = body.lines().next().unwrap_or("").trim();
                    if !first_line.is_empty() && !first_line.starts_with('<') {
                        Some(first_line.to_owned())
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        };

        let args_raw = if body.contains("<parameter=") || body.contains("<arg_key>") {
            body.to_owned()
        } else {
            let extracted = extract_arguments_str(body);
            if !extracted.is_empty() {
                extracted
            } else if let Some(ref ao) = self.spec.args_open {
                if let Some(ao_pos) = body.find(ao.as_str()) {
                    let after_ao = body.get(ao_pos.saturating_add(ao.len())..).unwrap_or("");
                    if let Some(ref ac) = self.spec.args_close {
                        if let Some(ac_pos) = after_ao.find(ac.as_str()) {
                            if ao == "{" && ac == "}" {
                                body.get(
                                    ao_pos..=ao_pos.saturating_add(ao.len()).saturating_add(ac_pos),
                                )
                                .unwrap_or(after_ao)
                                .to_owned()
                            } else {
                                after_ao.get(..ac_pos).unwrap_or(after_ao).to_owned()
                            }
                        } else {
                            after_ao.to_owned()
                        }
                    } else {
                        after_ao.to_owned()
                    }
                } else {
                    extract_arguments_str(body)
                }
            } else {
                extract_arguments_str(body)
            }
        };

        (name, args_raw)
    }

    fn parse_args_payload(&self, args_raw: &str, func_name: Option<&str>) -> String {
        let trimmed = args_raw.trim();
        if trimmed.contains("<parameter=") {
            parse_qwen3_coder_args_with_schema(trimmed, func_name, &self.tools, true)
        } else if trimmed.contains("<arg_key>") {
            parse_xml_args_to_json_str(trimmed)
        } else {
            let cleaned = strip_fences(trimmed);
            match serde_json::from_str::<serde_json::Value>(cleaned) {
                Ok(_val) => cleaned.to_owned(),
                Err(parse_err) => {
                    tracing::debug!(error = %parse_err, "Initial JSON parse failed in parse_args_payload, attempting repair");
                    let repaired = repair_json(cleaned);
                    match serde_json::from_str::<serde_json::Value>(&repaired) {
                        Ok(val) => serde_json::to_string(&val).unwrap_or_else(|err| {
                            tracing::warn!(error = %err, "Failed to serialize repaired JSON value");
                            "{}".to_owned()
                        }),
                        Err(repair_err) => {
                            tracing::debug!(error = %repair_err, "JSON repair parse failed in parse_args_payload");
                            repaired
                        }
                    }
                }
            }
        }
    }
}

fn strip_control_tokens(s: &str) -> String {
    const TOKENS: &[&str] = &[
        "<|im_end|>",
        "<|role_end|>",
        "<|end|>",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        TAG_GCML_TOOL_CALLS_OPEN,
        TAG_GCML_TOOL_CALLS_CLOSE,
        "<|start|>assistant<|channel|>final<|message|>",
        "<|start|>assistant<|message|>",
        "<|start|>user<|message|>",
        "<|start|>assistant",
        "<|start|>",
        "<|call|>",
    ];
    let mut out = s.to_owned();
    for &tok in TOKENS {
        if out.contains(tok) {
            out = out.replace(tok, "");
        }
    }
    out
}

/// Parses streaming chunks or a full message string using a [`ToolCallParserSpec`] (`L143.B.1`).
#[must_use]
pub fn parse_with_spec(spec: &ToolCallParserSpec, text: &str) -> Vec<StreamEvent> {
    let mut parser = StreamingSpecParser::new(spec.clone());
    let mut events = parser.push(text);
    events.extend(parser.finish());
    events
}

/// Parses all tool calls from text using a [`ToolCallParserSpec`], returning remaining content and tool calls.
#[must_use]
pub fn parse_tool_calls_with_spec(
    spec: &ToolCallParserSpec,
    text: &str,
) -> (String, Vec<ParsedToolCall>) {
    let stripped = strip_think_tags(text);
    let mut clean_text = String::new();
    let mut tool_calls = Vec::new();
    let mut cursor = 0;
    let mut index = 0;

    while cursor < stripped.len() {
        let rest = stripped.get(cursor..).unwrap_or("");
        let Some(start_rel) = rest.find(&spec.call_open) else {
            break;
        };

        let start_pos = cursor.saturating_add(start_rel);
        if let Some(prefix) = stripped.get(cursor..start_pos) {
            clean_text.push_str(prefix);
        }

        let after_start = start_pos.saturating_add(spec.call_open.len());
        if let Some(end_rel) = stripped
            .get(after_start..)
            .and_then(|r| r.find(&spec.call_close))
        {
            let end_pos = after_start.saturating_add(end_rel);
            let raw_content = stripped.get(after_start..end_pos).unwrap_or("");
            let parser = StreamingSpecParser::new(spec.clone()).with_call_index(index);
            if let Some(delta) = parser.parse_current_tool_call(raw_content)
                && let Some(name) = delta.name
            {
                let was_repaired =
                    delta.parsed_arguments.is_some() && delta.arguments_buffer != raw_content;
                let arguments = delta
                    .parsed_arguments
                    .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
                tool_calls.push(ParsedToolCall {
                    id: delta.id,
                    index,
                    name,
                    arguments_raw: delta.arguments_buffer,
                    arguments,
                    was_repaired,
                });
                index = index.saturating_add(1);
            }
            cursor = end_pos.saturating_add(spec.call_close.len());
        } else {
            let raw_content = stripped.get(after_start..).unwrap_or("");
            let parser = StreamingSpecParser::new(spec.clone()).with_call_index(index);
            if let Some(delta) = parser.parse_current_tool_call(raw_content)
                && let Some(name) = delta.name
            {
                let was_repaired =
                    delta.parsed_arguments.is_some() && delta.arguments_buffer != raw_content;
                let arguments = delta
                    .parsed_arguments
                    .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
                tool_calls.push(ParsedToolCall {
                    id: delta.id,
                    index,
                    name,
                    arguments_raw: delta.arguments_buffer,
                    arguments,
                    was_repaired,
                });
            }
            cursor = stripped.len();
            break;
        }
    }

    if let Some(tail) = stripped.get(cursor..) {
        clean_text.push_str(tail);
    }

    (clean_text, tool_calls)
}
