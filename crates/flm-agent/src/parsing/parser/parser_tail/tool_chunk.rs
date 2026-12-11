#![forbid(unsafe_code)]
//! Streaming tool-call chunk scanning and JSON argument delta extraction.

use super::{
    JSON_KEY_ARGUMENTS_QUOTED, JSON_KEY_PARAMETERS_QUOTED, JsonStringScanState, ParserDialect,
    ParserState, StreamEvent, StreamingToolParser, TAG_ARG_KEY_END, TAG_ARG_KEY_START,
    TAG_ARG_VALUE_START, TAG_DEEPSEEK_TOOL_CALL_END, TAG_GCML_INVOKE_CLOSE,
    TAG_GEMMA4_TOOL_CALL_END, TAG_MINICPM_PARAM_START, TAG_TOOL_CALL_END, TAG_TOOL_CODE_END,
    TAG_TOOL_START, ToolCallDelta, extract_arguments_str, extract_name_from_raw,
    find_field_value_offset, is_ambiguous_tool_name_prefix, json_repair,
    parse_deepseek3_tool_call_body, parse_gcml_invoke_body, parse_gemma4_tool_call_body,
    parse_ministral_tool_calls_body, parse_or_repair_arguments, parse_qwen3_coder_args_streaming,
    tag_prefix_overlap_len,
};

impl StreamingToolParser {
    pub(crate) fn process_tool_call_chunk(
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

        // Ministral `[TOOL_CALLS][...]` closes when balanced JSON array `[`..`]` closes
        if self.active_tool_end_tag.is_empty() {
            self.tool_call_buffer.push_str(rest);
            *cursor = len;
            if let Some(consumed) = self.advance_ministral_array_scan() {
                let remainder = self
                    .tool_call_buffer
                    .get(consumed..)
                    .unwrap_or("")
                    .to_owned();
                self.tool_call_buffer.truncate(consumed);
                self.finish_dialect_tool_call(events);
                self.state = ParserState::Text;
                if !remainder.is_empty() {
                    let mut sub_cursor = 0;
                    let sub_len = remainder.len();
                    while sub_cursor < sub_len {
                        match self.state {
                            ParserState::Text => {
                                self.process_text_chunk(
                                    &remainder,
                                    &mut sub_cursor,
                                    sub_len,
                                    events,
                                );
                            }
                            ParserState::Thinking => {
                                self.process_thinking_chunk(
                                    &remainder,
                                    &mut sub_cursor,
                                    sub_len,
                                    events,
                                );
                            }
                            ParserState::ToolCall => {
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

        let end_tag = self.active_tool_end_tag;
        if let Some(end_pos) = rest.find(end_tag) {
            let abs_end_pos = (*cursor).saturating_add(end_pos);
            if let Some(chunk_text) = combined.get(*cursor..abs_end_pos) {
                self.tool_call_buffer.push_str(chunk_text);
            }
            *cursor = abs_end_pos.saturating_add(end_tag.len());
            self.finish_dialect_tool_call(events);
            self.state = ParserState::Text;
        } else {
            let overlap = tag_prefix_overlap_len(rest, &[end_tag]);
            let consume_len = rest.len().saturating_sub(overlap);
            if consume_len > 0
                && let Some(chunk_text) = rest.get(..consume_len)
            {
                self.tool_call_buffer.push_str(chunk_text);
                if self.dialect == ParserDialect::Standard && end_tag == TAG_TOOL_CALL_END {
                    self.process_tool_call_buffer(events, false);
                }
            }
            if overlap > 0
                && let Some(rem) = rest.get(consume_len..)
            {
                rem.clone_into(&mut self.pending_prefix);
            }
            *cursor = len;
        }
    }

    pub(crate) fn finish_dialect_tool_call(&mut self, events: &mut Vec<StreamEvent>) {
        if self.active_tool_end_tag == TAG_GEMMA4_TOOL_CALL_END
            || self.dialect == ParserDialect::Gemma4
        {
            if let Some(delta) =
                parse_gemma4_tool_call_body(&self.tool_call_buffer, self.current_call_index)
            {
                self.current_call_index = self.current_call_index.saturating_add(1);
                events.push(StreamEvent::ToolCall(delta));
            }
            self.tool_call_buffer.clear();
            self.current_call_id = None;
            return;
        }

        if self.active_tool_end_tag == TAG_DEEPSEEK_TOOL_CALL_END
            || self.dialect == ParserDialect::DeepSeek3
        {
            if let Some(delta) =
                parse_deepseek3_tool_call_body(&self.tool_call_buffer, self.current_call_index)
            {
                self.current_call_index = self.current_call_index.saturating_add(1);
                events.push(StreamEvent::ToolCall(delta));
            }
            self.tool_call_buffer.clear();
            self.current_call_id = None;
            return;
        }

        if self.active_tool_end_tag == TAG_GCML_INVOKE_CLOSE
            || self.dialect == ParserDialect::GigaChat4Gcml
        {
            if let Some(delta) =
                parse_gcml_invoke_body(&self.tool_call_buffer, self.current_call_index)
            {
                self.current_call_index = self.current_call_index.saturating_add(1);
                events.push(StreamEvent::ToolCall(delta));
            }
            self.tool_call_buffer.clear();
            self.current_call_id = None;
            return;
        }

        if self.active_tool_end_tag.is_empty() || self.dialect == ParserDialect::Ministral {
            let deltas =
                parse_ministral_tool_calls_body(&self.tool_call_buffer, self.current_call_index);
            self.current_call_index = self.current_call_index.saturating_add(deltas.len());
            for d in deltas {
                events.push(StreamEvent::ToolCall(d));
            }
            self.tool_call_buffer.clear();
            self.current_call_id = None;
            self.reset_ministral_scan();
            return;
        }

        self.process_tool_call_buffer(events, true);
    }

    pub(crate) fn advance_ministral_array_scan(&mut self) -> Option<usize> {
        let base = self.ministral_scan_cursor;
        let unscanned = self.tool_call_buffer.get(base..)?;
        if unscanned.is_empty() {
            return None;
        }
        for (rel_idx, ch) in unscanned.char_indices() {
            if !self.ministral_started {
                if ch.is_whitespace() {
                    continue;
                }
                if ch == '[' {
                    self.ministral_started = true;
                    self.ministral_depth = 1;
                    continue;
                }
                self.ministral_scan_cursor = usize::MAX;
                return None;
            }
            if self.ministral_escape {
                self.ministral_escape = false;
                continue;
            }
            if ch == '\\' && self.ministral_in_string {
                self.ministral_escape = true;
                continue;
            }
            if ch == '"' {
                self.ministral_in_string = !self.ministral_in_string;
                continue;
            }
            if !self.ministral_in_string {
                if ch == '[' {
                    self.ministral_depth = self.ministral_depth.saturating_add(1);
                } else if ch == ']' {
                    self.ministral_depth = self.ministral_depth.saturating_sub(1);
                    if self.ministral_depth == 0 {
                        let end_pos = base.saturating_add(rel_idx).saturating_add(1);
                        self.ministral_scan_cursor = end_pos;
                        return Some(end_pos);
                    }
                }
            }
        }
        self.ministral_scan_cursor = self.tool_call_buffer.len();
        None
    }

    pub(crate) fn discover_json_args_start(&mut self) {
        if self.json_args_start.is_some() {
            return;
        }
        if let Some(start_offset) =
            find_field_value_offset(&self.tool_call_buffer, JSON_KEY_ARGUMENTS_QUOTED).or_else(
                || find_field_value_offset(&self.tool_call_buffer, JSON_KEY_PARAMETERS_QUOTED),
            )
        {
            self.json_args_start = Some(start_offset);
            self.json_args_scan_pos = start_offset;
        } else if let Some(code_end_pos) = self.tool_call_buffer.find(TAG_TOOL_CODE_END) {
            let after_code_end = self
                .tool_call_buffer
                .get(code_end_pos.saturating_add(TAG_TOOL_CODE_END.len())..)
                .unwrap_or("");
            if let Some(tool_start_pos) = after_code_end.find(TAG_TOOL_START) {
                let args_start = code_end_pos
                    .saturating_add(TAG_TOOL_CODE_END.len())
                    .saturating_add(tool_start_pos)
                    .saturating_add(TAG_TOOL_START.len());
                let rest = self.tool_call_buffer.get(args_start..).unwrap_or("");
                let trimmed_rest = rest.trim_start();
                let ws_len = rest.len().saturating_sub(trimmed_rest.len());
                self.json_args_start = Some(args_start.saturating_add(ws_len));
                self.json_args_scan_pos = args_start.saturating_add(ws_len);
            }
        }
    }

    pub(crate) fn extract_streaming_arguments(
        &mut self,
        is_closing: bool,
    ) -> std::borrow::Cow<'_, str> {
        self.discover_json_args_start();

        if let Some(start_offset) = self.json_args_start {
            let buf_bytes = self.tool_call_buffer.as_bytes();
            if buf_bytes.get(start_offset) == Some(&b'{') {
                if self.json_args_end.is_none()
                    && self.json_args_scan_pos < self.tool_call_buffer.len()
                    && let Some(unscanned) = self.tool_call_buffer.get(self.json_args_scan_pos..)
                {
                    let base = self.json_args_scan_pos;
                    let mut reached_end = None;
                    for (rel_idx, ch) in unscanned.char_indices() {
                        match self.json_args_string_state {
                            JsonStringScanState::InStringEscaped => {
                                self.json_args_string_state = JsonStringScanState::InString;
                                continue;
                            }
                            JsonStringScanState::InString => {
                                if ch == '\\' {
                                    self.json_args_string_state =
                                        JsonStringScanState::InStringEscaped;
                                } else if ch == '"' {
                                    self.json_args_string_state = JsonStringScanState::Outside;
                                }
                                continue;
                            }
                            JsonStringScanState::Outside => {
                                if ch == '"' {
                                    self.json_args_string_state = JsonStringScanState::InString;
                                    continue;
                                }
                            }
                        }
                        match ch {
                            '{' => {
                                self.json_args_depth = self.json_args_depth.saturating_add(1);
                            }
                            '}' => {
                                self.json_args_depth = self.json_args_depth.saturating_sub(1);
                                if self.json_args_depth == 0 {
                                    reached_end =
                                        Some(base.saturating_add(rel_idx).saturating_add(1));
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    self.json_args_scan_pos = self.tool_call_buffer.len();
                    if let Some(end_idx) = reached_end {
                        self.json_args_end = Some(end_idx);
                    }
                }

                let slice = if let Some(end_idx) = self.json_args_end {
                    self.tool_call_buffer
                        .get(start_offset..end_idx)
                        .unwrap_or("")
                } else {
                    self.tool_call_buffer
                        .get(start_offset..)
                        .unwrap_or("")
                        .trim_end()
                };
                return std::borrow::Cow::Borrowed(slice);
            }
            return std::borrow::Cow::Borrowed(
                self.tool_call_buffer
                    .get(start_offset..)
                    .unwrap_or("")
                    .trim_end(),
            );
        }

        if self.tool_call_buffer.contains("<parameter=") {
            return std::borrow::Cow::Owned(parse_qwen3_coder_args_streaming(
                &self.tool_call_buffer,
                self.emitted_name.as_deref(),
                &self.tools,
                self.dialect == ParserDialect::Qwen3Coder || !self.tools.is_empty(),
                is_closing,
            ));
        }

        if self.tool_call_buffer.contains(TAG_MINICPM_PARAM_START) {
            return std::borrow::Cow::Owned(json_repair::parse_minicpm_xml_args_streaming(
                &self.tool_call_buffer,
                is_closing,
            ));
        }

        if self.tool_call_buffer.contains(TAG_ARG_KEY_START)
            || (self.tool_call_buffer.contains(TAG_ARG_KEY_END)
                && self.tool_call_buffer.contains(TAG_ARG_VALUE_START))
        {
            return std::borrow::Cow::Owned(json_repair::parse_xml_args_streaming(
                &self.tool_call_buffer,
                is_closing,
            ));
        }

        std::borrow::Cow::Owned(extract_arguments_str(&self.tool_call_buffer))
    }

    pub(crate) fn process_tool_call_buffer(
        &mut self,
        events: &mut Vec<StreamEvent>,
        is_closing: bool,
    ) {
        let Some(call_id) = self.current_call_id.clone() else {
            return;
        };

        // 1. Discover name if not yet emitted (with longest-prefix ambiguity buffering `L106.B.1`)
        if self.emitted_name.is_none()
            && let Some(candidate_name) = extract_name_from_raw(&self.tool_call_buffer)
        {
            let is_disambiguated = is_closing
                || is_tool_name_delimited(&self.tool_call_buffer, &candidate_name)
                || (self
                    .registered_tool_names
                    .iter()
                    .any(|n| n == &candidate_name)
                    && !is_ambiguous_tool_name_prefix(
                        &candidate_name,
                        &self.registered_tool_names,
                    ));
            if is_disambiguated {
                let resolved_name = self.fn_name_map.from_harmony(&candidate_name);
                if self.is_valid_streamed_tool_name(&resolved_name) {
                    self.emitted_name = Some(resolved_name);
                }
            }
        }

        if !is_closing && self.emitted_name.is_none() && !self.registered_tool_names.is_empty() {
            return;
        }

        let prev_emitted_args_offset = self.emitted_args_offset;
        let args_already_started = self.args_started;
        let has_emitted_name = self.emitted_name.is_some();

        let raw_args_cow = self.extract_streaming_arguments(is_closing);
        let total_args_len = raw_args_cow.len();

        let (delta, next_emitted_args_offset) = if total_args_len > prev_emitted_args_offset {
            let new_part = raw_args_cow
                .get(prev_emitted_args_offset..total_args_len)
                .unwrap_or("")
                .to_owned();
            (new_part, total_args_len)
        } else {
            (String::new(), prev_emitted_args_offset)
        };

        let should_emit = is_closing
            || has_emitted_name
            || !delta.is_empty()
            || (!args_already_started && !raw_args_cow.is_empty());

        let arguments_buffer_opt = should_emit.then(|| raw_args_cow.into_owned());
        self.emitted_args_offset = next_emitted_args_offset;

        if let Some(arguments_buffer) = arguments_buffer_opt {
            self.args_started = true;
            let parsed_arguments = is_closing
                .then(|| parse_or_repair_arguments(&arguments_buffer, &self.tool_call_buffer))
                .flatten();
            let delta_event = ToolCallDelta {
                id: call_id,
                index: self.current_call_index,
                name: self.emitted_name.clone(),
                arguments_delta: delta,
                arguments_buffer,
                is_complete: is_closing,
                parsed_arguments,
            };
            events.push(StreamEvent::ToolCall(delta_event));
        }

        if is_closing {
            self.current_call_index = self.current_call_index.saturating_add(1);
            self.current_call_id = None;
            self.tool_call_buffer.clear();
            self.reset_ministral_scan();
        }
    }
}

pub(crate) fn is_tool_name_delimited(buf: &str, name: &str) -> bool {
    if let Some(pos) = buf.find(name) {
        let after = buf.get(pos.saturating_add(name.len())..).unwrap_or("");
        if let Some(next_ch) = after.chars().next() {
            return !next_ch.is_ascii_alphanumeric() && next_ch != '_';
        }
    }
    false
}

/// Finds the index immediately following the closing bracket of a balanced JSON array in `s`.
#[must_use]
pub fn find_balanced_array_end(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_str {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if !in_str {
            if ch == '[' {
                depth = depth.saturating_add(1);
            } else if ch == ']' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx.saturating_add(1));
                }
            }
        }
    }
    None
}

pub(crate) fn is_prefix_of(candidate: &str, target: &str) -> bool {
    !candidate.is_empty() && target.starts_with(candidate) && candidate.len() < target.len()
}

pub(crate) fn is_prefix_of_any(candidate: &str, targets: &[&str]) -> bool {
    targets.iter().any(|target| is_prefix_of(candidate, target))
}
