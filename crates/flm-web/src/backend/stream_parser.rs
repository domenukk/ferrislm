//! Incremental UTF-8, `<think>` reasoning, and `<tool_call>` streaming parser for [`super::WebLocalBackend`].

use flm_agent::{
    ParserDialect, StreamEvent, StreamingToolParser, TAG_THINK_START, TokenEvent, ToolCallDelta,
    parser::{
        TAG_GEMMA4_CHANNEL_THOUGHT_START, TAG_GEMMA4_THOUGHT_START, TAG_GEMMA4_THOUGHT_START_NL,
    },
    stream::sanitize_stream_display_text,
};

/// Resolves the [`ParserDialect`] for `model_type` via [`flm_tokenizer::ChatTemplate::for_model_type`],
/// falling back to [`ParserDialect::Standard`] when `model_type` is absent or unrecognized.
#[must_use]
pub(crate) fn parser_dialect_for_model_type(model_type: Option<&str>) -> ParserDialect {
    let Some(raw_model_type) = model_type.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return ParserDialect::Standard;
    };
    match flm_tokenizer::ChatTemplate::for_model_type(raw_model_type) {
        Ok(template) => template.parser_dialect(),
        Err(err) => {
            tracing::debug!(
                model_type = raw_model_type,
                error = %err,
                "Falling back to Standard ParserDialect for unrecognized model_type"
            );
            ParserDialect::Standard
        }
    }
}

/// Returns `true` when `prompt_text` ends with a prefilled open-thought delimiter (`<think>`,
/// `Gemma4` `<|thought>`, `<|thought\n`, or `<|channel>thought`).
#[must_use]
pub fn prompt_ends_with_open_thought_tag(prompt_text: &str) -> bool {
    let trimmed = prompt_text.trim_end();
    trimmed.ends_with(TAG_THINK_START)
        || trimmed.ends_with(TAG_GEMMA4_THOUGHT_START)
        || trimmed.ends_with(TAG_GEMMA4_CHANNEL_THOUGHT_START)
        || prompt_text.ends_with(TAG_GEMMA4_THOUGHT_START_NL)
}

/// Incremental streaming parser for `flm-web` wrapping [`flm_tokenizer::Utf8StreamDecoder`]
/// and [`StreamingToolParser`] (`flm-agent`).
///
/// Buffers incomplete multi-byte UTF-8 prefixes across consecutive BPE tokens without emitting
/// `\u{FFFD}` replacement characters, emits `<think>...</think>` blocks as [`TokenEvent::Reasoning`],
/// and records structured [`ToolCallDelta`] invocations without re-serializing raw `<tool_call>` prose.
#[derive(Debug, Clone, Default)]
pub struct WebStreamTokenParser {
    utf8_decoder: flm_tokenizer::Utf8StreamDecoder,
    inner: StreamingToolParser,
    events_scratch: Vec<StreamEvent>,
    tool_calls: Vec<ToolCallDelta>,
}

impl WebStreamTokenParser {
    /// Creates a new [`WebStreamTokenParser`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_initial_thinking(false)
    }

    /// Creates a [`WebStreamTokenParser`] pre-seeded in the `<think>` state when the rendered
    /// prompt template already opened `<think>\n` at the end of the assistant header (`L106.A.1`).
    #[must_use]
    pub fn with_initial_thinking(initial_thinking: bool) -> Self {
        Self::with_dialect_and_initial_thinking(ParserDialect::Standard, initial_thinking)
    }

    /// Creates a [`WebStreamTokenParser`] configured for `dialect` (such as
    /// [`ParserDialect::Gemma4`] or [`ParserDialect::Qwen3Coder`]) and optional prefilled
    /// `initial_thinking` state.
    #[must_use]
    pub fn with_dialect_and_initial_thinking(
        dialect: ParserDialect,
        initial_thinking: bool,
    ) -> Self {
        Self {
            utf8_decoder: flm_tokenizer::Utf8StreamDecoder::new(),
            inner: StreamingToolParser::new()
                .with_dialect(dialect)
                .with_initial_thinking(initial_thinking),
            events_scratch: Vec::new(),
            tool_calls: Vec::new(),
        }
    }

    /// Returns the active [`ParserDialect`] configured on this parser.
    #[must_use]
    pub const fn dialect(&self) -> ParserDialect {
        self.inner.dialect()
    }

    /// Feeds raw BPE token bytes, buffering incomplete trailing multi-byte UTF-8 sequences across
    /// consecutive tokens until complete so split codepoints never emit `\u{FFFD}` (`L173`).
    pub fn push_token_bytes(&mut self, raw_bytes: &[u8], token_id: Option<u32>) -> Vec<TokenEvent> {
        let decoded = self.utf8_decoder.push_bytes(raw_bytes);
        if decoded.is_empty() {
            return Vec::new();
        }
        self.push_token(&decoded, token_id)
    }

    /// Feeds an already-decoded UTF-8 token chunk, appending resulting [`TokenEvent`] items into
    /// `out` while reusing this parser's internal `StreamEvent` scratch buffer.
    pub fn push_token_into(
        &mut self,
        text: &str,
        token_id: Option<u32>,
        out: &mut Vec<TokenEvent>,
    ) {
        if text.is_empty() {
            return;
        }
        self.events_scratch.clear();
        self.inner.push_into(text, &mut self.events_scratch);
        self.drain_scratch_events_into(token_id, out);
    }

    /// Feeds an already-decoded UTF-8 token chunk and returns any resulting [`TokenEvent`] items.
    pub fn push_token(&mut self, text: &str, token_id: Option<u32>) -> Vec<TokenEvent> {
        let mut out = Vec::new();
        self.push_token_into(text, token_id, &mut out);
        out
    }

    /// Flushes any buffered trailing UTF-8 bytes, text, reasoning, or tool calls at end-of-stream.
    pub fn finish(&mut self) -> Vec<TokenEvent> {
        let mut out = Vec::new();
        let utf8_tail = self.utf8_decoder.finish();
        if !utf8_tail.is_empty() {
            self.events_scratch.clear();
            self.inner.push_into(&utf8_tail, &mut self.events_scratch);
            self.drain_scratch_events_into(None, &mut out);
        }
        self.events_scratch.clear();
        self.events_scratch.extend(self.inner.finish());
        self.drain_scratch_events_into(None, &mut out);
        out
    }

    /// Returns all completed or incremental tool call deltas parsed during the stream.
    #[must_use]
    pub fn tool_calls(&self) -> &[ToolCallDelta] {
        &self.tool_calls
    }

    /// Consumes the parser and returns captured tool call deltas without cloning (`L181.C`).
    #[must_use]
    pub fn into_tool_calls(self) -> Vec<ToolCallDelta> {
        self.tool_calls
    }

    fn drain_scratch_events_into(&mut self, token_id: Option<u32>, out: &mut Vec<TokenEvent>) {
        out.reserve(self.events_scratch.len());
        for ev in self.events_scratch.drain(..) {
            match ev {
                StreamEvent::Content(text) => {
                    let clean = sanitize_stream_display_text(text);
                    if !clean.is_empty() {
                        out.push(TokenEvent::content_with_token_id(clean, token_id));
                    }
                }
                StreamEvent::Reasoning(reasoning) => {
                    let clean = sanitize_stream_display_text(reasoning);
                    if !clean.is_empty() {
                        out.push(TokenEvent::reasoning_with_token_id(clean, token_id));
                    }
                }
                StreamEvent::ToolCall(delta) => {
                    if let Some(existing) =
                        self.tool_calls.iter_mut().find(|c| c.index == delta.index)
                    {
                        *existing = delta;
                    } else {
                        self.tool_calls.push(delta);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parser_dialect_resolution_and_open_thought_detection() {
        assert_eq!(
            parser_dialect_for_model_type(Some("gemma4")),
            ParserDialect::Gemma4
        );
        assert_eq!(
            parser_dialect_for_model_type(Some("gemma4_text")),
            ParserDialect::Gemma4
        );
        assert_eq!(
            parser_dialect_for_model_type(Some("qwen3_5")),
            ParserDialect::Qwen3Coder
        );
        assert_eq!(
            parser_dialect_for_model_type(Some("qwen3_5_moe")),
            ParserDialect::Qwen3Coder
        );
        assert_eq!(
            parser_dialect_for_model_type(Some("qwen3")),
            ParserDialect::Standard
        );
        assert_eq!(parser_dialect_for_model_type(None), ParserDialect::Standard);
        assert_eq!(
            parser_dialect_for_model_type(Some("unrecognized_future_arch")),
            ParserDialect::Standard
        );

        assert!(prompt_ends_with_open_thought_tag(
            "<|im_start|>assistant\n<think>\n"
        ));
        assert!(prompt_ends_with_open_thought_tag(
            "<|turn>model\n<|thought>\n"
        ));
        assert!(prompt_ends_with_open_thought_tag(
            "<|turn>model\n<|thought\n"
        ));
        assert!(prompt_ends_with_open_thought_tag(
            "<|turn>model\n<|channel>thought\n"
        ));
        assert!(!prompt_ends_with_open_thought_tag("<|turn>model\n"));
        assert!(!prompt_ends_with_open_thought_tag(
            "<|im_start|>assistant\n"
        ));
    }

    #[test]
    fn test_gemma4_dialect_separates_thought_content_and_tool_calls() {
        let mut parser =
            WebStreamTokenParser::with_dialect_and_initial_thinking(ParserDialect::Gemma4, false);
        assert_eq!(parser.dialect(), ParserDialect::Gemma4);

        let mut emitted = Vec::new();
        for chunk in [
            "<|thought>\n",
            "Checking weather in Tokyo.\n",
            "<thought|>\n",
            "Looking that up now. ",
            "<|tool_call>",
            "call:weather_lookup{city: \"Tokyo\", days: 3}",
            "<tool_call|>",
        ] {
            emitted.extend(parser.push_token(chunk, Some(11)));
        }
        emitted.extend(parser.finish());

        let reasoning: String = emitted
            .iter()
            .filter_map(|ev| match ev {
                TokenEvent::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = emitted
            .iter()
            .filter_map(|ev| match ev {
                TokenEvent::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Checking weather in Tokyo.");
        assert!(
            content.contains("Looking that up now."),
            "content={content}"
        );
        assert!(!content.contains("<|thought>"), "content={content}");
        assert!(!content.contains("<|tool_call>"), "content={content}");
        assert_eq!(parser.tool_calls().len(), 1);
        assert_eq!(
            parser.tool_calls()[0].name.as_deref(),
            Some("weather_lookup")
        );
        assert!(parser.tool_calls()[0].is_complete);
    }

    #[test]
    fn test_gemma4_initial_thinking_and_qwen35_xml_tool_call() {
        let mut gemma_prefilled =
            WebStreamTokenParser::with_dialect_and_initial_thinking(ParserDialect::Gemma4, true);
        let mut gemma_events = Vec::new();
        for chunk in ["\nStep 1: 2 + 2 = 4.\n", "<thought|>\n", "The answer is 4."] {
            gemma_events.extend(gemma_prefilled.push_token(chunk, Some(12)));
        }
        gemma_events.extend(gemma_prefilled.finish());
        assert!(gemma_events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Reasoning(r) if r.contains("Step 1: 2 + 2 = 4.")
        )));
        assert!(gemma_events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Content(c) if c.contains("The answer is 4.")
        )));

        let mut qwen35 = WebStreamTokenParser::with_dialect_and_initial_thinking(
            ParserDialect::Qwen3Coder,
            false,
        );
        let mut qwen_events = Vec::new();
        for chunk in [
            "<think>\nNeed current time.\n</think>\n",
            "<tool_call>\n<function=clock>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>",
        ] {
            qwen_events.extend(qwen35.push_token(chunk, Some(13)));
        }
        qwen_events.extend(qwen35.finish());
        assert!(qwen_events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Reasoning(r) if r.contains("Need current time.")
        )));
        assert_eq!(qwen35.tool_calls().len(), 1);
        assert_eq!(qwen35.tool_calls()[0].name.as_deref(), Some("clock"));
        assert!(qwen35.tool_calls()[0].is_complete);
    }
}
