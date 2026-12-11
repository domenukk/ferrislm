//! Submodule `parser_tail` extracted from `parser.rs` (`L113.B`).

pub(super) use super::*;

const TEXT_END_MARKERS: &[&str] = &[
    flm_tokenizer::chat_template::markers::CHATML_IM_END,
    flm_tokenizer::chat_template::markers::ROLE_BLOCK_END,
    flm_tokenizer::chat_template::markers::ENDOFTEXT_MARKER,
    flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_MESSAGE_SEP,
    flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_MESSAGE_SEP_MARKER,
    TAG_DEEPSEEK_TOOL_CALLS_BEGIN,
    TAG_DEEPSEEK_TOOL_CALLS_END,
    TAG_GCML_TOOL_CALLS_OPEN,
    TAG_GCML_TOOL_CALLS_CLOSE,
    TAG_TOOL_ASSISTANTSP_START,
    TAG_TOOL_CODE_END,
];

const TEXT_IMPLICIT_THINK_HEADERS: &[&str] = &[
    flm_tokenizer::chat_template::markers::CHATML_ASSISTANT_START_NL,
    flm_tokenizer::chat_template::markers::BAILING_ASSISTANT_START_NL,
];

const TEXT_TOOL_OPEN_TAGS: &[(&str, &str)] = &[
    (TAG_TOOL_CALL_START, TAG_TOOL_CALL_END),
    (TAG_TOOL_CODE_START, TAG_TOOL_ASSISTANTSP_START),
    (TAG_MINICPM_FUNC_START, TAG_MINICPM_FUNC_END),
    (TAG_GEMMA4_TOOL_CALL_START, TAG_GEMMA4_TOOL_CALL_END),
    (TAG_DEEPSEEK_TOOL_CALL_BEGIN, TAG_DEEPSEEK_TOOL_CALL_END),
    (TAG_GCML_INVOKE_OPEN_PREFIX, TAG_GCML_INVOKE_CLOSE),
    (TAG_MINISTRAL_TOOL_CALLS, ""),
];

const TEXT_ALL_WATCH_TAGS: &[&str] = &[
    TAG_TOOL_CALL_START,
    TAG_TOOL_CODE_START,
    TAG_TOOL_CODE_END,
    TAG_TOOL_START,
    TAG_TOOL_ASSISTANTSP_START,
    TAG_MINICPM_FUNC_START,
    TAG_MINICPM_FUNC_END,
    TAG_GEMMA4_TOOL_CALL_START,
    TAG_DEEPSEEK_TOOL_CALL_BEGIN,
    TAG_DEEPSEEK_TOOL_CALLS_BEGIN,
    TAG_DEEPSEEK_TOOL_CALLS_END,
    TAG_GCML_TOOL_CALLS_OPEN,
    TAG_GCML_TOOL_CALLS_CLOSE,
    TAG_GCML_INVOKE_OPEN_PREFIX,
    TAG_MINISTRAL_TOOL_CALLS,
    TAG_THINK_START,
    TAG_THINK_END,
    "<|think|>",
    "<|/think|>",
    TAG_GEMMA4_THOUGHT_START,
    TAG_GEMMA4_THOUGHT_START_NL,
    TAG_GEMMA4_THOUGHT_END,
    TAG_GEMMA4_CHANNEL_THOUGHT_START_NL,
    TAG_GEMMA4_CHANNEL_THOUGHT_START,
    TAG_GEMMA4_CHANNEL_THOUGHT_END,
    TAG_MINISTRAL_THINK_START,
    TAG_MINISTRAL_THINK_END,
    TAG_DEEPSEEK_THOUGHT_START,
    TAG_DEEPSEEK_THOUGHT_END,
    flm_tokenizer::chat_template::markers::CHATML_ASSISTANT_START_NL,
    flm_tokenizer::chat_template::markers::BAILING_ASSISTANT_START_NL,
    flm_tokenizer::chat_template::markers::CHATML_IM_END,
    flm_tokenizer::chat_template::markers::ROLE_BLOCK_END,
    flm_tokenizer::chat_template::markers::ENDOFTEXT_MARKER,
    flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_MESSAGE_SEP,
    flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_MESSAGE_SEP_MARKER,
];

impl StreamingToolParser {
    /// Creates a new `StreamingToolParser` in the initial `LookingForOpening` state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: ParserState::Text,
            thinking_fsm: ThinkingFsmState::LookingForOpening,
            dialect: ParserDialect::Standard,
            implicit_thinking: false,
            pending_prefix: String::new(),
            thinking_hold_buf: String::new(),
            tool_call_buffer: String::new(),
            active_tool_end_tag: TAG_TOOL_CALL_END,
            current_call_index: 0,
            current_call_id: None,
            emitted_name: None,
            emitted_args_offset: 0,
            args_started: false,
            json_args_start: None,
            json_args_scan_pos: 0,
            json_args_depth: 0,
            json_args_string_state: JsonStringScanState::Outside,
            json_args_end: None,
            ministral_scan_cursor: 0,
            ministral_depth: 0,
            ministral_in_string: false,
            ministral_escape: false,
            ministral_started: false,
            tools: Vec::new(),
            registered_tool_names: Vec::new(),
            fn_name_map: FunctionNameMap::new(),
            harmony_tracker: HarmonyStreamTracker::new(),
            inkling2_tracker: Inkling2StreamTracker::new(),
            utf8_tail: Vec::new(),
            parser_spec: None,
            spec_parser: None,
        }
    }

    /// Sets the initial state of the parser to `ThinkingStartedEatingWhitespace` if `initial_thinking` is true (`L106.A.1`).
    /// Used when the prompt template pre-fills `<think>\n` at the end of the user turn.
    #[must_use]
    pub const fn with_initial_thinking(mut self, initial_thinking: bool) -> Self {
        if initial_thinking {
            self.state = ParserState::Thinking;
            self.thinking_fsm = ThinkingFsmState::ThinkingStartedEatingWhitespace;
            self.implicit_thinking = true;
        }
        self
    }

    /// Configures the family-specific [`ParserDialect`] (`L106.B.1`).
    #[must_use]
    pub fn with_dialect(mut self, dialect: ParserDialect) -> Self {
        self.dialect = dialect;
        let analyzer = TemplateDiffAnalyzer::new();
        match analyzer.analyze_dialect(dialect) {
            Ok(spec) => {
                self.parser_spec = Some(spec);
            }
            Err(err) => {
                tracing::debug!(error = %err, "TemplateDiffAnalyzer: failed to derive spec for dialect, falling back to canonical");
                self.parser_spec = Some(ToolCallParserSpec::for_dialect(dialect));
            }
        }
        self
    }

    /// Configures an explicit [`ToolCallParserSpec`] to drive generic spec-based streaming parsing (`L143.B.1`).
    #[must_use]
    pub fn with_spec(mut self, spec: ToolCallParserSpec) -> Self {
        let sp = StreamingSpecParser::new(spec.clone())
            .with_tools(self.tools.clone())
            .with_function_name_map(self.fn_name_map.clone())
            .with_call_index(self.current_call_index);
        self.spec_parser = Some(sp);
        self.parser_spec = Some(spec);
        self
    }

    /// Returns the active [`ToolCallParserSpec`] if configured or derived.
    #[must_use]
    pub const fn spec(&self) -> Option<&ToolCallParserSpec> {
        self.parser_spec.as_ref()
    }

    /// Configures tool specifications for schema-driven type coercion (`Qwen3Coder`),
    /// `FunctionNameMap` normalization (`Harmony`), and longest-prefix disambiguation (`L106.B.1`).
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.fn_name_map = FunctionNameMap::from_tools(&tools);
        self.registered_tool_names = tools.iter().map(|t| t.name.clone()).collect();
        self.tools = tools;
        self
    }

    /// Configures registered tool names for longest-prefix ambiguity buffering (`L106.B.1`).
    #[must_use]
    pub fn with_registered_tool_names(mut self, names: Vec<String>) -> Self {
        for n in &names {
            self.fn_name_map.register_name(n);
        }
        self.registered_tool_names = names;
        self
    }

    /// Configures an explicit [`FunctionNameMap`] for Harmony tool name normalization.
    #[must_use]
    pub fn with_function_name_map(mut self, map: FunctionNameMap) -> Self {
        self.fn_name_map = map;
        self
    }

    /// Sets the starting tool call index for this parser stream.
    #[must_use]
    pub const fn with_call_index(mut self, index: usize) -> Self {
        self.current_call_index = index;
        self
    }

    /// Returns the current 5-state [`ThinkingFsmState`] (`L106.A.1`).
    #[must_use]
    pub const fn thinking_fsm_state(&self) -> ThinkingFsmState {
        self.thinking_fsm
    }

    /// Returns the active [`ParserDialect`] (`L106.B.1`).
    #[must_use]
    pub const fn dialect(&self) -> ParserDialect {
        self.dialect
    }

    /// Returns `true` when the streaming parser is currently inside a tool call block (`O(1)`).
    #[must_use]
    pub const fn is_in_tool_call(&self) -> bool {
        if let Some(ref sp) = self.spec_parser {
            return sp.is_in_tool_call();
        }
        match self.dialect {
            ParserDialect::Harmony => self.harmony_tracker.is_in_tool_call(),
            ParserDialect::Inkling2Json => self.inkling2_tracker.is_in_tool_call(),
            ParserDialect::Standard
            | ParserDialect::Gemma4
            | ParserDialect::Qwen3Coder
            | ParserDialect::DeepSeek3
            | ParserDialect::Ministral
            | ParserDialect::GigaChat4Gcml => matches!(self.state, ParserState::ToolCall),
        }
    }

    /// Returns the closing thinking delimiter for the configured dialect (`L106.A.2`).
    #[must_use]
    pub const fn thinking_close_delimiter(&self) -> &'static str {
        match self.dialect {
            ParserDialect::Standard | ParserDialect::Qwen3Coder | ParserDialect::GigaChat4Gcml => {
                TAG_THINK_END
            }
            ParserDialect::Gemma4 => TAG_GEMMA4_CHANNEL_THOUGHT_END,
            ParserDialect::DeepSeek3 => TAG_DEEPSEEK_THOUGHT_END,
            ParserDialect::Ministral => TAG_MINISTRAL_THINK_END,
            ParserDialect::Harmony => harmony::HARMONY_END,
            ParserDialect::Inkling2Json => {
                flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE
            }
        }
    }

    /// Verifies parser invariance on the built-in test corpus for the parser's active dialect (`L143.B.2`).
    ///
    /// # Errors
    /// Returns an error message if any entry fails to match expected tools or reasoning.
    pub fn verify_corpus_conformance(&self) -> Result<usize, String> {
        verify_dialect_corpus(self.dialect)
    }

    /// Feeds raw UTF-8 byte chunks (including chunks that split multi-byte UTF-8 codepoints)
    /// into the parser and returns emitted events (`L106.B.1`).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        if let Some(ref mut sp) = self.spec_parser {
            return sp.push_bytes(bytes);
        }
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

    /// Feeds a new text chunk into the streaming parser, appending emitted events into `out`
    /// without allocating a new [`Vec`] per token.
    pub fn push_into(&mut self, chunk: &str, out: &mut Vec<StreamEvent>) {
        if let Some(ref mut sp) = self.spec_parser {
            sp.push_into(chunk, out);
            return;
        }
        if self.dialect == ParserDialect::Harmony {
            self.harmony_tracker
                .step(chunk, &self.fn_name_map, &mut self.current_call_index, out);
            return;
        }
        if self.dialect == ParserDialect::Inkling2Json {
            self.inkling2_tracker
                .step(chunk, &mut self.current_call_index, out);
            return;
        }

        let combined = self.prepare_combined_input(chunk);
        let combined_str: &str = combined.as_ref();
        let mut cursor = 0;
        let len = combined_str.len();

        while cursor < len {
            match self.state {
                ParserState::Text => {
                    self.process_text_chunk(combined_str, &mut cursor, len, out);
                }
                ParserState::Thinking => {
                    self.process_thinking_chunk(combined_str, &mut cursor, len, out);
                }
                ParserState::ToolCall => {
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

    /// Signals end-of-stream and flushes any pending buffers or incomplete tool calls.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        if let Some(ref mut sp) = self.spec_parser {
            return sp.finish();
        }
        let mut events = Vec::new();
        if !self.utf8_tail.is_empty() {
            let tail_str = String::from_utf8_lossy(&self.utf8_tail).into_owned();
            self.utf8_tail.clear();
            self.push_into(&tail_str, &mut events);
        }

        if self.dialect == ParserDialect::Harmony {
            self.harmony_tracker
                .finish(&mut self.current_call_index, &mut events);
            return events;
        }
        if self.dialect == ParserDialect::Inkling2Json {
            self.inkling2_tracker
                .finish(&mut self.current_call_index, &mut events);
            return events;
        }

        if !self.thinking_hold_buf.is_empty() {
            let mut held = std::mem::take(&mut self.thinking_hold_buf);
            strip_inline_think_markers(&mut held, true);
            let trimmed = if self.thinking_fsm == ThinkingFsmState::ThinkingStartedEatingWhitespace
            {
                held.trim_matches(char::is_whitespace)
            } else {
                held.trim_end_matches(char::is_whitespace)
            };
            if !trimmed.is_empty() {
                events.push(StreamEvent::Reasoning(trimmed.to_owned()));
            }
        }

        if !self.pending_prefix.is_empty() {
            let prefix = std::mem::take(&mut self.pending_prefix);
            match self.state {
                ParserState::Text => {
                    events.push(StreamEvent::Content(prefix));
                }
                ParserState::Thinking => {
                    let trimmed = prefix.trim_end_matches(char::is_whitespace);
                    if !trimmed.is_empty() {
                        events.push(StreamEvent::Reasoning(trimmed.to_owned()));
                    }
                }
                ParserState::ToolCall => {
                    self.tool_call_buffer.push_str(&prefix);
                }
            }
        }

        if self.state == ParserState::ToolCall {
            self.finish_dialect_tool_call(&mut events);
            self.state = ParserState::Text;
        }

        events
    }

    pub(crate) fn prepare_combined_input<'a>(
        &mut self,
        chunk: &'a str,
    ) -> std::borrow::Cow<'a, str> {
        if self.pending_prefix.is_empty() {
            std::borrow::Cow::Borrowed(chunk)
        } else {
            let mut s = std::mem::take(&mut self.pending_prefix);
            s.push_str(chunk);
            std::borrow::Cow::Owned(s)
        }
    }

    pub(super) const fn reset_ministral_scan(&mut self) {
        self.ministral_scan_cursor = 0;
        self.ministral_depth = 0;
        self.ministral_in_string = false;
        self.ministral_escape = false;
        self.ministral_started = false;
    }

    /// Resets transient streaming state so the parser instance can be reused on a new turn.
    pub fn reset(&mut self) {
        self.state = ParserState::Text;
        self.thinking_fsm = if self.implicit_thinking {
            ThinkingFsmState::ThinkingStartedEatingWhitespace
        } else {
            ThinkingFsmState::LookingForOpening
        };
        if self.implicit_thinking {
            self.state = ParserState::Thinking;
        }
        self.pending_prefix.clear();
        self.thinking_hold_buf.clear();
        self.tool_call_buffer.clear();
        self.active_tool_end_tag = TAG_TOOL_CALL_END;
        self.current_call_index = 0;
        self.current_call_id = None;
        self.emitted_name = None;
        self.emitted_args_offset = 0;
        self.args_started = false;
        self.json_args_start = None;
        self.json_args_scan_pos = 0;
        self.json_args_depth = 0;
        self.json_args_string_state = JsonStringScanState::Outside;
        self.json_args_end = None;
        self.reset_ministral_scan();
        self.harmony_tracker = HarmonyStreamTracker::new();
        self.inkling2_tracker = Inkling2StreamTracker::new();
        self.utf8_tail.clear();
        if let Some(ref spec) = self.parser_spec
            && self.spec_parser.is_some()
        {
            self.spec_parser = Some(
                StreamingSpecParser::new(spec.clone())
                    .with_tools(self.tools.clone())
                    .with_function_name_map(self.fn_name_map.clone()),
            );
        }
    }

    pub(crate) fn start_tool_call_with_end(&mut self, end_tag: &'static str) {
        self.state = ParserState::ToolCall;
        self.thinking_fsm = ThinkingFsmState::ThinkingDone;
        self.active_tool_end_tag = end_tag;
        let call_id = ToolCallId::new(format!("call_{}", self.current_call_index));
        self.current_call_id = Some(call_id);
        self.tool_call_buffer.clear();
        self.emitted_name = None;
        self.emitted_args_offset = 0;
        self.args_started = false;
        self.json_args_start = None;
        self.json_args_scan_pos = 0;
        self.json_args_depth = 0;
        self.json_args_string_state = JsonStringScanState::Outside;
        self.json_args_end = None;
        self.reset_ministral_scan();
    }

    pub(crate) fn process_text_chunk(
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

        // State 4 of 5-state FSM: `ThinkingDoneEatingWhitespace`
        if self.thinking_fsm == ThinkingFsmState::ThinkingDoneEatingWhitespace {
            let trimmed = rest.trim_start_matches(char::is_whitespace);
            let eaten = rest.len().saturating_sub(trimmed.len());
            *cursor = (*cursor).saturating_add(eaten);
            if *cursor >= len {
                return;
            }
            self.thinking_fsm = ThinkingFsmState::ThinkingDone;
        }

        let Some(rest) = combined.get(*cursor..) else {
            *cursor = len;
            return;
        };

        // State 1 of 5-state FSM: `LookingForOpening`
        if self.thinking_fsm == ThinkingFsmState::LookingForOpening {
            let trimmed = rest.trim_start_matches(char::is_whitespace);
            if trimmed.is_empty() {
                rest.clone_into(&mut self.pending_prefix);
                *cursor = len;
                return;
            }
            if let Some(open_tag) = OPENING_THINK_TAGS
                .iter()
                .copied()
                .find(|t| trimmed.starts_with(t))
            {
                let ws_len = rest.len().saturating_sub(trimmed.len());
                *cursor = (*cursor)
                    .saturating_add(ws_len)
                    .saturating_add(open_tag.len());
                self.state = ParserState::Thinking;
                self.thinking_fsm = ThinkingFsmState::ThinkingStartedEatingWhitespace;
                self.implicit_thinking = false;
                return;
            }
            if let Some(hdr) = TEXT_IMPLICIT_THINK_HEADERS
                .iter()
                .copied()
                .find(|t| trimmed.starts_with(t))
            {
                let ws_len = rest.len().saturating_sub(trimmed.len());
                *cursor = (*cursor).saturating_add(ws_len).saturating_add(hdr.len());
                self.state = ParserState::Thinking;
                self.thinking_fsm = ThinkingFsmState::ThinkingStartedEatingWhitespace;
                self.implicit_thinking = true;
                return;
            }
            if let Some(close_tag) = CLOSING_THINK_TAGS
                .iter()
                .copied()
                .find(|t| trimmed.starts_with(t))
            {
                let ws_len = rest.len().saturating_sub(trimmed.len());
                *cursor = (*cursor)
                    .saturating_add(ws_len)
                    .saturating_add(close_tag.len());
                self.thinking_fsm = ThinkingFsmState::ThinkingDoneEatingWhitespace;
                return;
            }
            if is_prefix_of_any(trimmed, OPENING_THINK_TAGS)
                || is_prefix_of_any(trimmed, TEXT_IMPLICIT_THINK_HEADERS)
                || is_prefix_of_any(trimmed, CLOSING_THINK_TAGS)
            {
                if trimmed == flm_tokenizer::chat_template::markers::CHATML_ASSISTANT_START
                    || trimmed == flm_tokenizer::chat_template::markers::BAILING_ASSISTANT_START
                {
                    let ws_len = rest.len().saturating_sub(trimmed.len());
                    *cursor = (*cursor)
                        .saturating_add(ws_len)
                        .saturating_add(trimmed.len());
                    self.state = ParserState::Thinking;
                    self.thinking_fsm = ThinkingFsmState::ThinkingStartedEatingWhitespace;
                    self.implicit_thinking = true;
                    return;
                }
                rest.clone_into(&mut self.pending_prefix);
                *cursor = len;
                return;
            }
            // Non-whitespace byte cannot start an opening thinking tag -> enter ThinkingDone
            self.thinking_fsm = ThinkingFsmState::ThinkingDone;
        }

        // State 5 of 5-state FSM: `ThinkingDone`
        let next_special = rest.find(['<', '[']);
        if let Some(tag_pos) = next_special {
            let abs_tag_pos = (*cursor).saturating_add(tag_pos);
            if let Some(content) = combined.get(*cursor..abs_tag_pos).filter(|c| !c.is_empty()) {
                events.push(StreamEvent::Content(content.to_owned()));
            }
            *cursor = abs_tag_pos;
            let candidate = combined.get(*cursor..).unwrap_or("");
            if let Some(&(open_tok, end_tok)) = TEXT_TOOL_OPEN_TAGS
                .iter()
                .find(|(open, _)| candidate.starts_with(open))
            {
                *cursor = (*cursor).saturating_add(open_tok.len());
                self.start_tool_call_with_end(end_tok);
            } else if let Some(think_hdr) = OPENING_THINK_TAGS
                .iter()
                .chain(TEXT_IMPLICIT_THINK_HEADERS.iter())
                .copied()
                .find(|t| candidate.starts_with(t))
            {
                *cursor = (*cursor).saturating_add(think_hdr.len());
                self.state = ParserState::Thinking;
                self.thinking_fsm = ThinkingFsmState::ThinkingStartedEatingWhitespace;
                self.implicit_thinking = TEXT_IMPLICIT_THINK_HEADERS.contains(&think_hdr);
            } else if let Some(close_think) = CLOSING_THINK_TAGS
                .iter()
                .copied()
                .find(|t| candidate.starts_with(t))
            {
                *cursor = (*cursor).saturating_add(close_think.len());
                self.thinking_fsm = ThinkingFsmState::ThinkingDoneEatingWhitespace;
            } else if let Some(end_tok) = TEXT_END_MARKERS
                .iter()
                .copied()
                .find(|t| candidate.starts_with(t))
            {
                *cursor = (*cursor).saturating_add(end_tok.len());
            } else if is_prefix_of_any(candidate, TEXT_ALL_WATCH_TAGS) {
                candidate.clone_into(&mut self.pending_prefix);
                *cursor = len;
            } else {
                let ch_len = candidate.chars().next().map_or(1, char::len_utf8);
                let next_pos = (*cursor).saturating_add(ch_len);
                if let Some(c) = combined.get(*cursor..next_pos) {
                    events.push(StreamEvent::Content(c.to_owned()));
                }
                *cursor = next_pos;
            }
        } else {
            if let Some(content) = combined.get(*cursor..)
                && !content.is_empty()
            {
                events.push(StreamEvent::Content(content.to_owned()));
            }
            *cursor = len;
        }
    }

    pub(crate) fn process_thinking_chunk(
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
        self.thinking_hold_buf.push_str(rest);

        // 1. Check if any closing thinking tag has completed in `thinking_hold_buf` BEFORE
        // stripping inline markers so any opening tags after the closing tag stay intact for
        // `ParserState::Text` (e.g. a subsequent `<think>` or `<|thought>` block).
        let mut earliest_close: Option<(usize, &str)> = None;
        for &close_tag in CLOSING_THINK_TAGS {
            if let Some(pos) = self.thinking_hold_buf.find(close_tag)
                && earliest_close.is_none_or(|(best_pos, _)| pos < best_pos)
            {
                earliest_close = Some((pos, close_tag));
            }
        }

        if let Some((close_pos, close_tag)) = earliest_close {
            let mut before = self
                .thinking_hold_buf
                .get(..close_pos)
                .unwrap_or("")
                .to_owned();
            strip_inline_think_markers(&mut before, true);
            let trimmed_before =
                if self.thinking_fsm == ThinkingFsmState::ThinkingStartedEatingWhitespace {
                    before.trim_matches(char::is_whitespace)
                } else {
                    before.trim_end_matches(char::is_whitespace)
                };
            if !trimmed_before.is_empty() {
                events.push(StreamEvent::Reasoning(trimmed_before.to_owned()));
            }
            let after = self
                .thinking_hold_buf
                .get(close_pos.saturating_add(close_tag.len())..)
                .unwrap_or("")
                .to_owned();
            self.thinking_hold_buf.clear();
            self.state = ParserState::Text;
            self.thinking_fsm = ThinkingFsmState::ThinkingDoneEatingWhitespace;
            self.implicit_thinking = false;
            if !after.is_empty() {
                let mut sub_cursor = 0;
                let sub_len = after.len();
                while sub_cursor < sub_len {
                    match self.state {
                        ParserState::Text => {
                            self.process_text_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                        ParserState::Thinking => {
                            self.process_thinking_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                        ParserState::ToolCall => {
                            self.process_tool_call_chunk(&after, &mut sub_cursor, sub_len, events);
                        }
                    }
                }
            }
            return;
        }

        // 2. Check for implicit thinking transition directly into `<tool_call>` before stripping
        // so markers inside tool arguments are never touched.
        if self.implicit_thinking
            && let Some(tc_pos) = self.thinking_hold_buf.find(TAG_TOOL_CALL_START)
        {
            let mut before = self
                .thinking_hold_buf
                .get(..tc_pos)
                .unwrap_or("")
                .to_owned();
            strip_inline_think_markers(&mut before, true);
            let before_slice =
                if self.thinking_fsm == ThinkingFsmState::ThinkingStartedEatingWhitespace {
                    before.trim_start_matches(char::is_whitespace)
                } else {
                    before.as_str()
                };
            if !before_slice.is_empty() {
                events.push(StreamEvent::Reasoning(before_slice.to_owned()));
            }
            let after = self
                .thinking_hold_buf
                .get(tc_pos.saturating_add(TAG_TOOL_CALL_START.len())..)
                .unwrap_or("")
                .to_owned();
            self.thinking_hold_buf.clear();
            self.implicit_thinking = false;
            self.start_tool_call_with_end(TAG_TOOL_CALL_END);
            if !after.is_empty() {
                let mut sub_cursor = 0;
                let sub_len = after.len();
                self.process_tool_call_chunk(&after, &mut sub_cursor, sub_len, events);
            }
            return;
        }

        // Strip inline control and redundant opening-think markers from the active thinking buffer.
        strip_inline_think_markers(&mut self.thinking_hold_buf, false);

        // State 2 of 5-state FSM: `ThinkingStartedEatingWhitespace`
        if self.thinking_fsm == ThinkingFsmState::ThinkingStartedEatingWhitespace {
            let trimmed_len = self.thinking_hold_buf.len().saturating_sub(
                self.thinking_hold_buf
                    .trim_start_matches(char::is_whitespace)
                    .len(),
            );
            if trimmed_len > 0 {
                self.thinking_hold_buf.drain(..trimmed_len);
            }
            if self.thinking_hold_buf.is_empty()
                || is_prefix_of_any(&self.thinking_hold_buf, OPENING_THINK_TAGS)
                || is_prefix_of_any(&self.thinking_hold_buf, CONTROL_STRIP_IN_THINK)
            {
                return;
            }
            self.thinking_fsm = ThinkingFsmState::Thinking;
        }

        // State 3 of 5-state FSM: `Thinking` with `overlap_len + trailing_whitespace_len` holdback
        let overlap_len = if self.implicit_thinking {
            tag_prefix_overlap_len(&self.thinking_hold_buf, CLOSING_THINK_TAGS).max(
                tag_prefix_overlap_len(&self.thinking_hold_buf, &[TAG_TOOL_CALL_START]),
            )
        } else {
            closing_tag_prefix_overlap_len(&self.thinking_hold_buf)
        }
        .max(tag_prefix_overlap_len(
            &self.thinking_hold_buf,
            OPENING_THINK_TAGS,
        ))
        .max(tag_prefix_overlap_len(
            &self.thinking_hold_buf,
            CONTROL_STRIP_IN_THINK,
        ));
        let before_overlap = self
            .thinking_hold_buf
            .get(..self.thinking_hold_buf.len().saturating_sub(overlap_len))
            .unwrap_or("");
        let ws_len = trailing_whitespace_len(before_overlap);
        let hold_len = overlap_len.saturating_add(ws_len);
        let emit_len = self.thinking_hold_buf.len().saturating_sub(hold_len);
        if emit_len > 0 {
            let to_emit = self
                .thinking_hold_buf
                .get(..emit_len)
                .unwrap_or("")
                .to_owned();
            self.thinking_hold_buf.drain(..emit_len);
            events.push(StreamEvent::Reasoning(to_emit));
        }
    }
}

const CONTROL_STRIP_IN_THINK: &[&str] = &[
    flm_tokenizer::chat_template::markers::CHATML_IM_END,
    flm_tokenizer::chat_template::markers::ROLE_BLOCK_END,
    flm_tokenizer::chat_template::markers::ENDOFTEXT_MARKER,
];

fn strip_marker_slice(buf: &mut String, tags: &[&str], is_eof: bool) {
    for &strip_tok in tags {
        if !buf.contains(strip_tok) {
            continue;
        }
        let is_prefix_of_longer = !is_eof
            && tags
                .iter()
                .any(|&other| other.len() > strip_tok.len() && other.starts_with(strip_tok));
        if is_prefix_of_longer && buf.ends_with(strip_tok) {
            let prefix_len = buf.len().saturating_sub(strip_tok.len());
            if let Some(head) = buf.get(..prefix_len)
                && head.contains(strip_tok)
            {
                let mut rebuilt = head.replace(strip_tok, "");
                rebuilt.push_str(strip_tok);
                *buf = rebuilt;
            }
        } else {
            *buf = buf.replace(strip_tok, "");
        }
    }
}

fn strip_inline_think_markers(buf: &mut String, is_eof: bool) {
    strip_marker_slice(buf, OPENING_THINK_TAGS, is_eof);
    strip_marker_slice(buf, CONTROL_STRIP_IN_THINK, is_eof);
}

mod tool_chunk;
pub use tool_chunk::find_balanced_array_end;
use tool_chunk::is_prefix_of_any;

#[cfg(test)]
mod zero_copy_and_state_tests {
    use std::borrow::Cow;

    use super::*;

    #[test]
    fn test_prepare_combined_input_borrows_without_pending_prefix_and_push_into_tracks_tool_call() {
        let mut parser = StreamingToolParser::new();
        assert!(!parser.is_in_tool_call());

        let chunk = "plain streaming token";
        let combined = parser.prepare_combined_input(chunk);
        assert!(
            matches!(combined, Cow::Borrowed(_)),
            "prepare_combined_input must borrow when pending_prefix is empty"
        );
        assert!(std::ptr::eq(combined.as_ptr(), chunk.as_ptr()));

        let mut out = Vec::new();
        parser.push_into("Hello ", &mut out);
        assert!(!parser.is_in_tool_call());
        parser.push_into("<tool_call>{\"name\":\"clock\",\"arguments\":{", &mut out);
        assert!(parser.is_in_tool_call());
        parser.push_into("}}</tool_call>", &mut out);
        assert!(!parser.is_in_tool_call());
        assert!(
            out.iter()
                .any(|ev| matches!(ev, StreamEvent::Content(c) if c == "Hello "))
        );
        assert!(out.iter().any(|ev| matches!(
            ev,
            StreamEvent::ToolCall(delta) if delta.is_complete && delta.name.as_deref() == Some("clock")
        )));

        let mut harmony = StreamingToolParser::new().with_dialect(ParserDialect::Harmony);
        assert!(!harmony.is_in_tool_call());
        let mut h_out = Vec::new();
        harmony.push_into(
            "<|start|>assistant<|channel|>commentary to=functions.clock<|message|>{",
            &mut h_out,
        );
        assert!(harmony.is_in_tool_call());
        harmony.push_into("}<|call|>", &mut h_out);
        assert!(!harmony.is_in_tool_call());
    }
}
