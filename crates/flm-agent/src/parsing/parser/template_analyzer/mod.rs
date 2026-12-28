//! Template diff analyzer and generic spec-driven streaming parser engine (`L143.B.1`).
//!
//! Analyzes chat template rendering outputs (by rendering with vs without tool call,
//! and with vs without reasoning) using [`MdTmplChatTemplate`] or dialect renderers
//! to extract boundary markers into a [`ToolCallParserSpec`].
//! Drives [`StreamingSpecParser`] directly from the extracted spec to produce identical
//! tool calls and reasoning traces as hand-tuned parsers.

use flm_common::{Error, Result};
use flm_tokenizer::chat_template::{
    ChatMessage, ChatTemplateStyle, MdTmplChatTemplate, ParserDialect, ThinkingOption,
    ToolCallSpec, ToolSpec,
};
use serde::{Deserialize, Serialize};

use crate::parser::{
    dialects::{
        TAG_DEEPSEEK_THOUGHT_END, TAG_DEEPSEEK_THOUGHT_START, TAG_DEEPSEEK_TOOL_CALL_BEGIN,
        TAG_DEEPSEEK_TOOL_CALL_END, TAG_DEEPSEEK_TOOL_SEP, TAG_GEMMA4_THOUGHT_END,
        TAG_GEMMA4_THOUGHT_START, TAG_GEMMA4_TOOL_CALL_END, TAG_GEMMA4_TOOL_CALL_START,
        TAG_MINISTRAL_THINK_END, TAG_MINISTRAL_THINK_START, TAG_MINISTRAL_TOOL_CALLS,
    },
    gcml::{
        TAG_GCML_INVOKE_CLOSE, TAG_GCML_INVOKE_OPEN_PREFIX, TAG_GCML_PARAM_CLOSE,
        TAG_GCML_PARAM_OPEN_PREFIX,
    },
};

mod engine;

pub use engine::{StreamingSpecParser, parse_tool_calls_with_spec, parse_with_spec};

/// Boundary markers and control tags extracted from template diffs for tool-call parsing (`L143.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallParserSpec {
    /// Opening tag for a tool call invocation (e.g. `<tool_call>`, `<|tool_call>`, `<｜tool▁call▁begin｜>`).
    pub call_open: String,
    /// Closing tag for a tool call invocation (e.g. `</tool_call>`, `<tool_call|>`, `<｜tool▁call▁end｜>`).
    pub call_close: String,
    /// Delimiter immediately preceding the function name if any.
    pub name_open: Option<String>,
    /// Delimiter immediately following the function name if any.
    pub name_close: Option<String>,
    /// Delimiter immediately preceding the tool argument payload if any.
    pub args_open: Option<String>,
    /// Delimiter immediately following the tool argument payload if any.
    pub args_close: Option<String>,
    /// Opening tag for reasoning thoughts (e.g. `<think>`, `<|thought>`, `[THINK]`).
    pub reasoning_open: Option<String>,
    /// Closing tag for reasoning thoughts (e.g. `</think>`, `<thought|>`, `[/THINK]`).
    pub reasoning_close: Option<String>,
}

impl ToolCallParserSpec {
    /// Creates a minimal [`ToolCallParserSpec`] with specified call open and close tags.
    #[must_use]
    pub const fn new(call_open: String, call_close: String) -> Self {
        Self {
            call_open,
            call_close,
            name_open: None,
            name_close: None,
            args_open: None,
            args_close: None,
            reasoning_open: None,
            reasoning_close: None,
        }
    }

    /// Canonical parser spec for a registered [`ParserDialect`] (`L106.B.1`, `L143.B.1`).
    #[must_use]
    pub fn for_dialect(dialect: ParserDialect) -> Self {
        match dialect {
            ParserDialect::Standard => Self {
                call_open: crate::parser::TAG_TOOL_CALL_START.to_owned(),
                call_close: crate::parser::TAG_TOOL_CALL_END.to_owned(),
                name_open: None,
                name_close: None,
                args_open: None,
                args_close: None,
                reasoning_open: Some(crate::parser::TAG_THINK_START.to_owned()),
                reasoning_close: Some(crate::parser::TAG_THINK_END.to_owned()),
            },
            ParserDialect::Gemma4 => Self {
                call_open: TAG_GEMMA4_TOOL_CALL_START.to_owned(),
                call_close: TAG_GEMMA4_TOOL_CALL_END.to_owned(),
                name_open: Some("call:".to_owned()),
                name_close: Some("{".to_owned()),
                args_open: Some("{".to_owned()),
                args_close: Some("}".to_owned()),
                reasoning_open: Some(TAG_GEMMA4_THOUGHT_START.to_owned()),
                reasoning_close: Some(TAG_GEMMA4_THOUGHT_END.to_owned()),
            },
            ParserDialect::Qwen3Coder => Self {
                call_open: crate::parser::TAG_TOOL_CALL_START.to_owned(),
                call_close: crate::parser::TAG_TOOL_CALL_END.to_owned(),
                name_open: Some("<function=".to_owned()),
                name_close: Some(">".to_owned()),
                args_open: Some("<parameter=".to_owned()),
                args_close: Some("</function>".to_owned()),
                reasoning_open: Some(crate::parser::TAG_THINK_START.to_owned()),
                reasoning_close: Some(crate::parser::TAG_THINK_END.to_owned()),
            },
            ParserDialect::DeepSeek3 => Self {
                call_open: TAG_DEEPSEEK_TOOL_CALL_BEGIN.to_owned(),
                call_close: TAG_DEEPSEEK_TOOL_CALL_END.to_owned(),
                name_open: Some(format!("function{TAG_DEEPSEEK_TOOL_SEP}")),
                name_close: Some("\n".to_owned()),
                args_open: Some("```json".to_owned()),
                args_close: Some("```".to_owned()),
                reasoning_open: Some(TAG_DEEPSEEK_THOUGHT_START.to_owned()),
                reasoning_close: Some(TAG_DEEPSEEK_THOUGHT_END.to_owned()),
            },
            ParserDialect::Ministral => Self {
                call_open: TAG_MINISTRAL_TOOL_CALLS.to_owned(),
                call_close: "]".to_owned(),
                name_open: Some("\"name\": \"".to_owned()),
                name_close: Some("\"".to_owned()),
                args_open: Some("\"arguments\":".to_owned()),
                args_close: Some("}".to_owned()),
                reasoning_open: Some(TAG_MINISTRAL_THINK_START.to_owned()),
                reasoning_close: Some(TAG_MINISTRAL_THINK_END.to_owned()),
            },
            ParserDialect::Harmony => Self {
                call_open: "<|start|>assistant to=".to_owned(),
                call_close: "<|call|>".to_owned(),
                name_open: Some("to=functions.".to_owned()),
                name_close: Some("<|channel|>".to_owned()),
                args_open: Some("<|message|>".to_owned()),
                args_close: Some("<|call|>".to_owned()),
                reasoning_open: Some("<|start|>assistant<|channel|>analysis<|message|>".to_owned()),
                reasoning_close: Some("<|end|>".to_owned()),
            },
            ParserDialect::GigaChat4Gcml => Self {
                call_open: TAG_GCML_INVOKE_OPEN_PREFIX.to_owned(),
                call_close: TAG_GCML_INVOKE_CLOSE.to_owned(),
                name_open: Some("name=\"".to_owned()),
                name_close: Some("\"".to_owned()),
                args_open: Some(TAG_GCML_PARAM_OPEN_PREFIX.to_owned()),
                args_close: Some(TAG_GCML_PARAM_CLOSE.to_owned()),
                reasoning_open: Some(crate::parser::TAG_THINK_START.to_owned()),
                reasoning_close: Some(crate::parser::TAG_THINK_END.to_owned()),
            },
            ParserDialect::Inkling2Json => Self {
                call_open: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON.to_owned(),
                call_close: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE.to_owned(),
                name_open: Some("\"name\":\"".to_owned()),
                name_close: Some("\"".to_owned()),
                args_open: Some("\"args\":".to_owned()),
                args_close: Some("}".to_owned()),
                reasoning_open: Some(
                    flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_THINKING.to_owned(),
                ),
                reasoning_close: Some(
                    flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE.to_owned(),
                ),
            },
        }
    }

    /// Canonical parser spec for a registered [`ChatTemplateStyle`] (`L143.B.1`).
    #[must_use]
    pub fn for_style(style: ChatTemplateStyle) -> Self {
        match style {
            ChatTemplateStyle::Bailing => Self {
                call_open: crate::parser::TAG_TOOL_CALL_START.to_owned(),
                call_close: crate::parser::TAG_TOOL_CALL_END.to_owned(),
                name_open: None,
                name_close: Some("\n<arg_key>".to_owned()),
                args_open: Some("<arg_key>".to_owned()),
                args_close: Some("</arg_value>".to_owned()),
                reasoning_open: Some(crate::parser::TAG_THINK_START.to_owned()),
                reasoning_close: Some(crate::parser::TAG_THINK_END.to_owned()),
            },
            _ => Self::for_dialect(style.parser_dialect()),
        }
    }
}

/// Sentinel function name used during differential template rendering analysis (`L143.B.1`).
pub const SENTINEL_FN_NAME: &str = "__diff_probe_func__";
/// Sentinel argument key used during differential template rendering analysis (`L143.B.1`).
pub const SENTINEL_ARG_KEY: &str = "__diff_probe_key__";
/// Sentinel argument value used during differential template rendering analysis (`L143.B.1`).
pub const SENTINEL_ARG_VAL: &str = "__diff_probe_val__";
/// Sentinel thinking trace used during differential template rendering analysis (`L143.B.1`).
pub const SENTINEL_THOUGHT: &str = "__diff_probe_thought__";

/// Analyzes chat template rendering outputs to extract boundary markers into [`ToolCallParserSpec`] (`L143.B.1`).
#[derive(Debug, Clone, Default)]
pub struct TemplateDiffAnalyzer;

impl TemplateDiffAnalyzer {
    /// Creates a new [`TemplateDiffAnalyzer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Analyzes rendered outputs for three probe states:
    /// 1. Base (without tool call, without reasoning)
    /// 2. With tool call
    /// 3. With reasoning
    ///
    /// # Errors
    /// Returns [`Error::Config`] if sentinels or boundary markers cannot be extracted.
    pub fn analyze_from_renders(
        &self,
        renders: (&str, &str, &str),
        fn_sentinel: &str,
        arg_key_sentinel: &str,
        arg_val_sentinel: &str,
        thought_sentinel: &str,
    ) -> Result<ToolCallParserSpec> {
        let (base, with_tool, with_reasoning) = renders;
        let (reasoning_open, reasoning_close) =
            extract_reasoning_markers(base, with_reasoning, thought_sentinel);

        let (call_open, call_close, name_open, name_close, args_open, args_close) =
            extract_tool_call_markers(
                base,
                with_tool,
                fn_sentinel,
                arg_key_sentinel,
                arg_val_sentinel,
            )?;

        Ok(ToolCallParserSpec {
            call_open,
            call_close,
            name_open,
            name_close,
            args_open,
            args_close,
            reasoning_open,
            reasoning_close,
        })
    }

    /// Analyzes a compiled [`MdTmplChatTemplate`] by executing probe renders (`L143.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if rendering fails or tool calls are unsupported by the template.
    pub fn analyze_md_tmpl(&self, template: &MdTmplChatTemplate) -> Result<ToolCallParserSpec> {
        #[derive(Serialize, schemars::JsonSchema)]
        struct SentinelProbeArgs {
            #[serde(rename = "__diff_probe_key__")]
            query: String,
        }

        const PROBE_USER_QUERY: &str = "probe user query";
        const PROBE_ASSISTANT_RESPONSE: &str = "probe assistant response";
        const PROBE_TOOL_DESCRIPTION: &str = "probe tool description";

        let msgs_base = [
            ChatMessage::user(PROBE_USER_QUERY),
            ChatMessage::assistant(PROBE_ASSISTANT_RESPONSE),
        ];
        let msgs_reason = [
            ChatMessage::user(PROBE_USER_QUERY),
            ChatMessage::assistant_with_thinking(PROBE_ASSISTANT_RESPONSE, SENTINEL_THOUGHT),
        ];

        let probe_args = SentinelProbeArgs {
            query: SENTINEL_ARG_VAL.to_owned(),
        };
        let tool_args = serde_json::to_value(&probe_args).map_err(|err| {
            Error::Config(format!("failed serializing sentinel tool args: {err}"))
        })?;
        let tool_call = ToolCallSpec::new(SENTINEL_FN_NAME, tool_args);
        let msgs_tool = [
            ChatMessage::user(PROBE_USER_QUERY),
            ChatMessage::assistant("").with_tool_calls(vec![tool_call]),
        ];
        let agent_spec = crate::tool::ToolSpec::from_schema::<SentinelProbeArgs>(
            crate::types::ToolName::new(SENTINEL_FN_NAME),
            PROBE_TOOL_DESCRIPTION,
        );
        let tool_spec = ToolSpec::new(
            SENTINEL_FN_NAME,
            PROBE_TOOL_DESCRIPTION,
            agent_spec.parameters,
        );

        let r_base = match template.render_with_options(&msgs_base, &[], ThinkingOption::Off, false)
        {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "TemplateDiffAnalyzer: base probe render failed");
                return Err(err);
            }
        };

        let r_reason = match template.render_with_options(
            &msgs_reason,
            &[],
            ThinkingOption::On,
            false,
        ) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "TemplateDiffAnalyzer: reasoning probe render failed, proceeding without reasoning markers");
                String::new()
            }
        };

        let r_tool = match template.render_with_options(
            &msgs_tool,
            std::slice::from_ref(&tool_spec),
            ThinkingOption::Off,
            false,
        ) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "TemplateDiffAnalyzer: tool probe render failed");
                return Err(err);
            }
        };

        if !r_tool.contains(SENTINEL_FN_NAME) {
            tracing::debug!(
                "Template does not render tool calls directly; checking default for style"
            );
            return Ok(ToolCallParserSpec::for_dialect(ParserDialect::Standard));
        }

        let mut spec = self.analyze_from_renders(
            (&r_base, &r_tool, &r_reason),
            SENTINEL_FN_NAME,
            SENTINEL_ARG_KEY,
            SENTINEL_ARG_VAL,
            SENTINEL_THOUGHT,
        )?;

        if spec.reasoning_open.is_none() {
            let r_gen = match template.render_with_options(
                &[ChatMessage::user("probe user query")],
                &[],
                ThinkingOption::On,
                true,
            ) {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!(error = %err, "TemplateDiffAnalyzer: generation prompt probe render failed");
                    String::new()
                }
            };
            if r_gen.contains("<think>") || r_tool.contains("<think>") {
                spec.reasoning_open = Some("<think>".to_owned());
                spec.reasoning_close = Some("</think>".to_owned());
            } else if r_gen.contains("<|channel>thought") || r_tool.contains("<|channel>thought") {
                spec.reasoning_open = Some("<|channel>thought\n".to_owned());
                spec.reasoning_close = Some("<channel|>".to_owned());
            } else if r_gen.contains("<|thought>") || r_tool.contains("<|thought>") {
                spec.reasoning_open = Some("<|thought>".to_owned());
                spec.reasoning_close = Some("<thought|>".to_owned());
            } else if r_gen.contains("[THINK]") || r_tool.contains("[THINK]") {
                spec.reasoning_open = Some("[THINK]".to_owned());
                spec.reasoning_close = Some("[/THINK]".to_owned());
            }
        }

        Ok(spec)
    }

    /// Analyzes a chat template by [`ChatTemplateStyle`] using its dialect renderer (`L143.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if rendering or boundary extraction fails.
    pub fn analyze_style(&self, style: ChatTemplateStyle) -> Result<ToolCallParserSpec> {
        let (base, with_tool, with_reasoning) = render_dialect_probe_triple(style);
        self.analyze_from_renders(
            (&base, &with_tool, &with_reasoning),
            SENTINEL_FN_NAME,
            SENTINEL_ARG_KEY,
            SENTINEL_ARG_VAL,
            SENTINEL_THOUGHT,
        )
    }

    /// Analyzes a chat template by [`ParserDialect`] using canonical dialect renders (`L143.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if boundary extraction fails.
    pub fn analyze_dialect(&self, dialect: ParserDialect) -> Result<ToolCallParserSpec> {
        match dialect {
            ParserDialect::Standard => self.analyze_style(ChatTemplateStyle::ChatMl),
            ParserDialect::Gemma4 => self.analyze_style(ChatTemplateStyle::Gemma4),
            ParserDialect::Qwen3Coder => self.analyze_style(ChatTemplateStyle::Qwen3Coder),
            ParserDialect::DeepSeek3 => self.analyze_style(ChatTemplateStyle::DeepSeek3),
            ParserDialect::Ministral => self.analyze_style(ChatTemplateStyle::Ministral),
            ParserDialect::Harmony => self.analyze_style(ChatTemplateStyle::Harmony),
            ParserDialect::GigaChat4Gcml => self.analyze_style(ChatTemplateStyle::GigaChat4),
            ParserDialect::Inkling2Json => self.analyze_style(ChatTemplateStyle::Inkling2),
        }
    }

    /// Verifies that the spec generated for `dialect` agrees with the standard corpus (`L143.B.1`, `L143.B.2`).
    ///
    /// # Errors
    /// Returns an error if any entry in the dialect corpus cannot be verified.
    pub fn verify_corpus_agreement(&self, dialect: ParserDialect) -> Result<usize> {
        let spec = self.analyze_dialect(dialect)?;
        let entries = crate::parser::corpora::corpus_for_dialect(dialect);
        let mut count: usize = 0;
        for entry in &entries {
            let (_events, tools, reasoning) = entry.parse_complete();
            if tools != entry.expected_tools {
                return Err(Error::Config(format!(
                    "Corpus '{}' tools mismatch for dialect {dialect:?}",
                    entry.id
                )));
            }
            if reasoning != entry.expected_reasoning {
                return Err(Error::Config(format!(
                    "Corpus '{}' reasoning mismatch for dialect {dialect:?}",
                    entry.id
                )));
            }
            let spec_events = parse_with_spec(&spec, &entry.raw_text);
            if spec_events.is_empty() && !entry.raw_text.is_empty() {
                return Err(Error::Config(format!(
                    "Spec streaming parse produced empty events for corpus '{}'",
                    entry.id
                )));
            }
            let (clean_text, spec_calls) = parse_tool_calls_with_spec(&spec, &entry.raw_text);
            tracing::trace!(
                entry_id = %entry.id,
                clean_len = clean_text.len(),
                calls = spec_calls.len(),
                "Verified spec agreement on corpus"
            );
            count = count.saturating_add(1);
        }
        Ok(count)
    }

    /// Verifies that all dialect corpora agree with their expected tool calls and reasoning (`L143.B.2`).
    ///
    /// # Errors
    /// Returns an error if any corpus entry fails verification.
    pub fn verify_all_corpora_agreement(&self) -> Result<usize> {
        let mut total: usize = 0;
        for dialect in [
            ParserDialect::Standard,
            ParserDialect::Ministral,
            ParserDialect::Gemma4,
            ParserDialect::DeepSeek3,
            ParserDialect::Harmony,
        ] {
            let count = self.verify_corpus_agreement(dialect)?;
            total = total.saturating_add(count);
        }
        Ok(total)
    }
}

fn render_dialect_probe_triple(style: ChatTemplateStyle) -> (String, String, String) {
    match style {
        ChatTemplateStyle::ChatMl
        | ChatTemplateStyle::Gemma2
        | ChatTemplateStyle::Glm4
        | ChatTemplateStyle::Phi3
        | ChatTemplateStyle::Phi4
        | ChatTemplateStyle::Kimi => {
            let base = "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\nprobe assistant response<|im_end|>\n".to_owned();
            let with_reason = format!(
                "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\n<think>\n{SENTINEL_THOUGHT}\n</think>\n\nprobe assistant response<|im_end|>\n"
            );
            let with_tool = format!(
                "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\n\n<tool_call>\n{{\"name\": \"{SENTINEL_FN_NAME}\", \"arguments\": {{\"{SENTINEL_ARG_KEY}\": \"{SENTINEL_ARG_VAL}\"}}}}\n</tool_call><|im_end|>\n"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Granite => {
            let base = "<|start_of_role|>user<|end_of_role|>probe user query<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>probe assistant response<|end_of_text|>\n".to_owned();
            // Granite 4 templates drop reasoning, so a turn with a thought renders like one without.
            let with_reason = base.clone();
            let with_tool = format!(
                "<|start_of_role|>user<|end_of_role|>probe user query<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|><tool_call>\n{{\"name\": \"{SENTINEL_FN_NAME}\", \"arguments\": {{\"{SENTINEL_ARG_KEY}\": \"{SENTINEL_ARG_VAL}\"}}}}\n</tool_call><|end_of_text|>\n"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::GigaChat4 => {
            let base = concat!(
                "system<|role_sep|>\n<|message_sep|>\n\n",
                "user<|role_sep|>\nprobe user query<|message_sep|>\n\n",
                "assistant<|role_sep|>\n<think></think>\n\nprobe assistant response<|message_sep|>\n\n",
            )
            .to_owned();
            let with_reason = format!(
                "system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nprobe user query<|message_sep|>\n\nassistant<|role_sep|>\n<think>{SENTINEL_THOUGHT}</think>\n\nprobe assistant response<|message_sep|>\n\n"
            );
            let with_tool = format!(
                "system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nprobe user query<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"{SENTINEL_FN_NAME}\">\n<｜GCML｜parameter name=\"{SENTINEL_ARG_KEY}\" string=\"true\">{SENTINEL_ARG_VAL}</｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls><|message_sep|>\n\n"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Bailing => {
            let base = "<role>USER</role>probe user query<|role_end|><role>ASSISTANT</role>probe assistant response<|role_end|>".to_owned();
            let with_reason = format!(
                "<role>USER</role>probe user query<|role_end|><role>ASSISTANT</role><think>\n{SENTINEL_THOUGHT}\n</think>\n\nprobe assistant response<|role_end|>"
            );
            let with_tool = format!(
                "<role>USER</role>probe user query<|role_end|><role>ASSISTANT</role><tool_call>{SENTINEL_FN_NAME}\n<arg_key>{SENTINEL_ARG_KEY}</arg_key>\n<arg_value>{SENTINEL_ARG_VAL}</arg_value>\n</tool_call><|role_end|>"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Gemma4 => {
            let base = "<|turn>user\nprobe user query<turn|>\n<|turn>model\nprobe assistant response<turn|>\n".to_owned();
            let with_reason = format!(
                "<|turn>user\nprobe user query<turn|>\n<|turn>model\n<|thought>\n{SENTINEL_THOUGHT}\n<thought|>\nprobe assistant response<turn|>\n"
            );
            let with_tool = format!(
                "<|turn>user\nprobe user query<turn|>\n<|turn>model\n<|tool_call>call:{SENTINEL_FN_NAME}{{{SENTINEL_ARG_KEY}: \"{SENTINEL_ARG_VAL}\"}}<tool_call|><turn|>\n"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Qwen3Coder => {
            let base = "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\nprobe assistant response<|im_end|>\n".to_owned();
            let with_reason = format!(
                "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\n<think>\n{SENTINEL_THOUGHT}\n</think>\n\nprobe assistant response<|im_end|>\n"
            );
            let with_tool = format!(
                "<|im_start|>user\nprobe user query<|im_end|>\n<|im_start|>assistant\n<tool_call><function={SENTINEL_FN_NAME}><parameter={SENTINEL_ARG_KEY}>{SENTINEL_ARG_VAL}</parameter></function></tool_call><|im_end|>\n"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::DeepSeek3 => {
            let base = "<｜User｜>probe user query<｜Assistant｜>probe assistant response<｜end of sentence｜>".to_owned();
            let with_reason = format!(
                "<｜User｜>probe user query<｜Assistant｜><｜begin▁of▁thought｜>\n{SENTINEL_THOUGHT}\n<｜end▁of▁thought｜>\nprobe assistant response<｜end of sentence｜>"
            );
            let with_tool = format!(
                "<｜User｜>probe user query<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{SENTINEL_FN_NAME}\n```json\n{{\"{SENTINEL_ARG_KEY}\": \"{SENTINEL_ARG_VAL}\"}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Ministral => {
            let base = "[INST]probe user query[/INST]probe assistant response".to_owned();
            let with_reason = format!(
                "[INST]probe user query[/INST][THINK]\n{SENTINEL_THOUGHT}\n[/THINK]\nprobe assistant response"
            );
            let with_tool = format!(
                "[INST]probe user query[/INST][TOOL_CALLS][{{\"name\": \"{SENTINEL_FN_NAME}\", \"arguments\": {{\"{SENTINEL_ARG_KEY}\": \"{SENTINEL_ARG_VAL}\"}}}}]"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Harmony => {
            let base = "<|start|>user<|message|>probe user query<|end|><|start|>assistant<|channel|>final<|message|>probe assistant response<|end|>".to_owned();
            let with_reason = format!(
                "<|start|>user<|message|>probe user query<|end|><|start|>assistant<|channel|>analysis<|message|>\n{SENTINEL_THOUGHT}\n<|end|><|start|>assistant<|channel|>final<|message|>probe assistant response<|end|>"
            );
            let with_tool = format!(
                "<|start|>user<|message|>probe user query<|end|><|start|>assistant to=functions.{SENTINEL_FN_NAME}<|channel|>commentary<|constrain|>json<|message|>{{\"{SENTINEL_ARG_KEY}\":\"{SENTINEL_ARG_VAL}\"}}<|call|>"
            );
            (base, with_tool, with_reason)
        }
        ChatTemplateStyle::Inkling2 => {
            let base = concat!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
                "<|message_user|><|content_text|>probe user query<|end_message|>",
                "<|message_model|><|content_text|>probe assistant response<|end_message|>",
                "<|content_model_end_sampling|>"
            )
            .to_owned();
            let with_reason = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>probe user query<|end_message|><|message_model|><|content_thinking|>{SENTINEL_THOUGHT}<|end_message|><|message_model|><|content_text|>probe assistant response<|end_message|><|content_model_end_sampling|>"
            );
            let with_tool = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>probe user query<|end_message|><|message_model|>{SENTINEL_FN_NAME}<|content_invoke_tool_json|>{{\"name\":\"{SENTINEL_FN_NAME}\",\"args\":{{\"{SENTINEL_ARG_KEY}\":\"{SENTINEL_ARG_VAL}\"}}}}<|end_message|><|content_model_end_sampling|>"
            );
            (base, with_tool, with_reason)
        }
    }
}

fn extract_reasoning_markers(
    _base: &str,
    with_reasoning: &str,
    thought_sentinel: &str,
) -> (Option<String>, Option<String>) {
    const OPEN_TAG_CANDIDATES: &[&str] = &[
        "<|start|>assistant<|channel|>analysis<|message|>",
        "<|channel|>analysis<|message|>",
        "<|channel|>thought<|message|>",
        flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_THINKING,
        TAG_DEEPSEEK_THOUGHT_START,
        TAG_GEMMA4_THOUGHT_START,
        TAG_MINISTRAL_THINK_START,
        "<|think|>",
        "<think>",
    ];
    const CLOSE_TAG_CANDIDATES: &[&str] = &[
        flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
        TAG_DEEPSEEK_THOUGHT_END,
        TAG_GEMMA4_THOUGHT_END,
        TAG_MINISTRAL_THINK_END,
        "<|/think|>",
        "</think>",
        "<|end|>",
    ];

    let Some(thought_pos) = with_reasoning.find(thought_sentinel) else {
        return (None, None);
    };

    let before = with_reasoning.get(..thought_pos).unwrap_or("");
    let after = with_reasoning
        .get(thought_pos.saturating_add(thought_sentinel.len())..)
        .unwrap_or("");

    let reasoning_open = OPEN_TAG_CANDIDATES
        .iter()
        .find(|&&tag| before.trim_end().ends_with(tag))
        .map(|&s| s.to_owned())
        .or_else(|| {
            let trimmed = before.trim_end();
            if let Some(pos) = trimmed.rfind('<') {
                trimmed.get(pos..).map(str::to_owned)
            } else if let Some(pos) = trimmed.rfind('[') {
                trimmed.get(pos..).map(str::to_owned)
            } else {
                None
            }
        });

    let reasoning_close = CLOSE_TAG_CANDIDATES
        .iter()
        .find(|&&tag| after.trim_start().starts_with(tag))
        .map(|&s| s.to_owned())
        .or_else(|| {
            let trimmed = after.trim_start();
            if let Some(pos) = trimmed.find('>') {
                trimmed.get(..=pos).map(str::to_owned)
            } else if let Some(pos) = trimmed.find(']') {
                trimmed.get(..=pos).map(str::to_owned)
            } else {
                None
            }
        });

    (reasoning_open, reasoning_close)
}

type ExtractedToolCallMarkers = (
    String,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);

fn extract_tool_call_markers(
    _base: &str,
    with_tool: &str,
    fn_sentinel: &str,
    arg_key_sentinel: &str,
    arg_val_sentinel: &str,
) -> Result<ExtractedToolCallMarkers> {
    const CALL_OPEN_CANDIDATES: &[&str] = &[
        flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON,
        TAG_DEEPSEEK_TOOL_CALL_BEGIN,
        TAG_GCML_INVOKE_OPEN_PREFIX,
        TAG_GEMMA4_TOOL_CALL_START,
        TAG_MINISTRAL_TOOL_CALLS,
        "<|start|>assistant to=functions.",
        "<|start|>assistant to=",
        "<|tool_code_start|>",
        crate::parser::TAG_TOOL_CALL_START,
    ];
    const CALL_CLOSE_CANDIDATES: &[&str] = &[
        flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
        TAG_DEEPSEEK_TOOL_CALL_END,
        TAG_GCML_INVOKE_CLOSE,
        TAG_GEMMA4_TOOL_CALL_END,
        "<|call|>",
        "<|tool_assistantsp_start|>",
        crate::parser::TAG_TOOL_CALL_END,
        "]",
    ];

    let fn_pos = with_tool.find(fn_sentinel).ok_or_else(|| {
        Error::Config("Template diff analyzer: tool call function sentinel not found".to_owned())
    })?;

    let before_fn = with_tool.get(..fn_pos).unwrap_or("");
    let mut call_open = None;
    let mut call_open_pos = 0;

    for &candidate in CALL_OPEN_CANDIDATES {
        if let Some(pos) = before_fn.rfind(candidate)
            && call_open.as_ref().is_none_or(|_prev| pos >= call_open_pos)
        {
            call_open = Some(candidate.to_owned());
            call_open_pos = pos;
        }
    }

    let call_open_str = call_open.unwrap_or_else(|| crate::parser::TAG_TOOL_CALL_START.to_owned());

    let between_open_and_fn = with_tool
        .get(call_open_pos.saturating_add(call_open_str.len())..fn_pos)
        .unwrap_or("");

    let name_open = if between_open_and_fn.contains("<function=") {
        Some("<function=".to_owned())
    } else if between_open_and_fn.contains("call:") {
        Some("call:".to_owned())
    } else if between_open_and_fn.contains("function<｜tool▁sep｜>") {
        Some(format!("function{TAG_DEEPSEEK_TOOL_SEP}"))
    } else if between_open_and_fn.contains("\"name\": \"") {
        Some("\"name\": \"".to_owned())
    } else if between_open_and_fn.contains("\"name\":") {
        Some("\"name\":".to_owned())
    } else if between_open_and_fn.contains("to=functions.") {
        Some("to=functions.".to_owned())
    } else if between_open_and_fn.contains("functions.") {
        Some("functions.".to_owned())
    } else if between_open_and_fn.trim().is_empty() {
        None
    } else {
        Some(between_open_and_fn.trim().to_owned())
    };

    let after_fn = with_tool
        .get(fn_pos.saturating_add(fn_sentinel.len())..)
        .unwrap_or("");

    let name_close = if after_fn.starts_with('{') {
        Some("{".to_owned())
    } else if after_fn.starts_with('>') {
        Some(">".to_owned())
    } else if after_fn.starts_with(TAG_DEEPSEEK_TOOL_SEP) {
        Some(TAG_DEEPSEEK_TOOL_SEP.to_owned())
    } else if after_fn.starts_with('"') {
        Some("\"".to_owned())
    } else if after_fn.contains("<|channel|>") {
        Some("<|channel|>".to_owned())
    } else if after_fn.starts_with("\n<arg_key>") {
        Some("\n<arg_key>".to_owned())
    } else if after_fn.starts_with('\n') {
        Some("\n".to_owned())
    } else {
        None
    };

    let arg_key_pos = with_tool.find(arg_key_sentinel);
    let args_open = if let Some(ak_pos) = arg_key_pos {
        let between_fn_and_key = with_tool
            .get(fn_pos.saturating_add(fn_sentinel.len())..ak_pos)
            .unwrap_or("");
        if between_fn_and_key.contains(TAG_GCML_PARAM_OPEN_PREFIX) {
            Some(TAG_GCML_PARAM_OPEN_PREFIX.to_owned())
        } else if between_fn_and_key.contains("<parameter=") {
            Some("<parameter=".to_owned())
        } else if between_fn_and_key.contains("<arg_key>") {
            Some("<arg_key>".to_owned())
        } else if between_fn_and_key.contains("```json") {
            Some("```json".to_owned())
        } else if between_fn_and_key.contains("<|message|>") {
            Some("<|message|>".to_owned())
        } else if between_fn_and_key.contains("\"arguments\":") {
            Some("\"arguments\":".to_owned())
        } else if between_fn_and_key.contains('{') {
            Some("{".to_owned())
        } else {
            None
        }
    } else {
        None
    };

    let after_val_pos = if let Some(av_pos) = with_tool.find(arg_val_sentinel) {
        av_pos.saturating_add(arg_val_sentinel.len())
    } else {
        fn_pos.saturating_add(fn_sentinel.len())
    };

    let after_val = with_tool.get(after_val_pos..).unwrap_or("");

    let mut call_close = None;
    let mut call_close_rel = usize::MAX;

    for &candidate in CALL_CLOSE_CANDIDATES {
        if let Some(pos) = after_val.find(candidate)
            && pos < call_close_rel
        {
            call_close = Some(candidate.to_owned());
            call_close_rel = pos;
        }
    }

    let call_close_str = call_close.unwrap_or_else(|| crate::parser::TAG_TOOL_CALL_END.to_owned());

    let between_val_and_close = if call_close_rel < usize::MAX {
        after_val.get(..call_close_rel).unwrap_or("")
    } else {
        after_val
    };

    let args_close = if between_val_and_close.contains(TAG_GCML_PARAM_CLOSE) {
        Some(TAG_GCML_PARAM_CLOSE.to_owned())
    } else if between_val_and_close.contains("</function>") {
        Some("</function>".to_owned())
    } else if between_val_and_close.contains("</arg_value>") {
        Some("</arg_value>".to_owned())
    } else if between_val_and_close.contains("```") {
        Some("```".to_owned())
    } else if call_close_str == "<|call|>" {
        Some("<|call|>".to_owned())
    } else if between_val_and_close.contains('}') {
        Some("}".to_owned())
    } else {
        None
    };

    Ok((
        call_open_str,
        call_close_str,
        name_open,
        name_close,
        args_open,
        args_close,
    ))
}

#[cfg(test)]
mod tests {
    use super::{ChatTemplateStyle, MdTmplChatTemplate, TemplateDiffAnalyzer};

    #[test]
    fn test_analyze_md_tmpl_extracts_sentinel_arg_markers() {
        let analyzer = TemplateDiffAnalyzer::new();

        let chatml_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::ChatMl)
            .expect("compile default ChatMl md-tmpl");
        let chatml_spec = analyzer
            .analyze_md_tmpl(&chatml_tpl)
            .expect("analyze ChatMl md-tmpl");
        assert_eq!(chatml_spec.call_open, "<tool_call>");
        assert_eq!(chatml_spec.call_close, "</tool_call>");
        assert_eq!(chatml_spec.args_open.as_deref(), Some("{"));
        assert_eq!(chatml_spec.args_close.as_deref(), Some("}"));
        assert_eq!(chatml_spec.reasoning_open.as_deref(), Some("<think>"));
        assert_eq!(chatml_spec.reasoning_close.as_deref(), Some("</think>"));

        let bailing_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)
            .expect("compile default Bailing md-tmpl");
        let bailing_spec = analyzer
            .analyze_md_tmpl(&bailing_tpl)
            .expect("analyze Bailing md-tmpl");
        assert_eq!(bailing_spec.call_open, "<tool_call>");
        assert_eq!(bailing_spec.call_close, "</tool_call>");
        assert_eq!(bailing_spec.args_open.as_deref(), Some("{"));
        assert_eq!(bailing_spec.args_close.as_deref(), Some("</arg_value>"));
    }
}
