//! Family-specific chat template dialect formatters (`L106.B.1`).

use flm_common::Result;

use crate::chat_template::{
    ChatMessage, ChatRole, ChatTemplateStyle, ParserDialect, ThinkingOption, ToolSpec, markers,
};

/// Wire syntax for tool-call system headers and assistant tool-call invocations.
///
/// Orthogonal to [`ChatTemplateStyle`] (which governs turn role framing such as `<|im_start|>`
/// vs `<role>`) and `supports_thinking` (which governs `<think>` reasoning blocks).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallFormat {
    /// Bailing V3 XML `<tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>`.
    #[default]
    BailingXml,
    /// Standard `ChatML` / Qwen2.5 / Qwen3 JSON `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`.
    ChatMlJson,
    /// Qwen3-Coder / Qwen3.5 / Qwen3.6 XML `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`.
    QwenXml,
    /// `MiniCPM` XML `<function name="name"><param name="k">v</param></function>`.
    MiniCpmXml,
    /// Gemma 4 `<|tool_call>call:name{k:v}<tool_call|>`.
    Gemma4,
    /// `DeepSeek` V3.1/V3.2 `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>`.
    DeepSeek3,
    /// Ministral `[TOOL_CALLS][{"name": ..., "arguments": ...}]`.
    Ministral,
    /// Harmony (`gpt-oss`) `<|start|>assistant<|channel|>commentary to=functions.name<|constrain|>json<|message|>{...}<|call|>`.
    Harmony,
    /// `GigaChat` 4 GCML `<｜GCML｜tool_calls>\n<｜GCML｜invoke name="...">...</｜GCML｜invoke>\n</｜GCML｜tool_calls>`.
    GigaChat4Gcml,
    /// `Inkling-2` JSON `<|message_model|>{fn}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`.
    Inkling2Json,
}

#[derive(serde::Serialize)]
struct DialectToolCallWire<'a> {
    name: &'a str,
    arguments: &'a serde_json::Value,
}

fn push_serialized_tool_call(name: &str, arguments: &serde_json::Value, out: &mut String) {
    let wire = DialectToolCallWire { name, arguments };
    match serde_json::to_string(&wire) {
        Ok(encoded) => out.push_str(&encoded),
        Err(err) => {
            tracing::error!(error = %err, tool = name, "failed serializing DialectToolCallWire");
        }
    }
}

impl ToolCallFormat {
    /// Returns the paired [`ParserDialect`] for this tool-call format.
    #[must_use]
    pub const fn parser_dialect(self) -> ParserDialect {
        match self {
            Self::BailingXml | Self::ChatMlJson | Self::MiniCpmXml => ParserDialect::Standard,
            Self::QwenXml => ParserDialect::Qwen3Coder,
            Self::Gemma4 => ParserDialect::Gemma4,
            Self::DeepSeek3 => ParserDialect::DeepSeek3,
            Self::Ministral => ParserDialect::Ministral,
            Self::Harmony => ParserDialect::Harmony,
            Self::GigaChat4Gcml => ParserDialect::GigaChat4Gcml,
            Self::Inkling2Json => ParserDialect::Inkling2Json,
        }
    }

    /// Returns the `ChatML` system tools footer for this format (`ChatMlJson`, `QwenXml`, or `MiniCpmXml`).
    #[must_use]
    pub const fn chatml_system_tools_footer(self) -> &'static str {
        match self {
            Self::QwenXml => CHATML_TOOLS_SYSTEM_FOOTER_QWEN3_CODER,
            Self::MiniCpmXml => CHATML_TOOLS_SYSTEM_FOOTER_MINICPM,
            _ => CHATML_TOOLS_SYSTEM_FOOTER_QWEN,
        }
    }

    /// Classifies a Jinja template string into a [`ToolCallFormat`] by its tool-call markers.
    #[must_use]
    pub fn classify_jinja(jinja: &str) -> Option<Self> {
        if jinja.contains(inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON) {
            return Some(Self::Inkling2Json);
        }
        if jinja.contains(gigachat4::GIGACHAT4_GCML_TOOL_CALLS_MARKER) {
            return Some(Self::GigaChat4Gcml);
        }
        if jinja.contains("<function=") && jinja.contains("<parameter=") {
            return Some(Self::QwenXml);
        }
        if jinja.contains("<function name=") && jinja.contains("<param name=") {
            return Some(Self::MiniCpmXml);
        }
        if jinja.contains("<arg_key>") && jinja.contains("<arg_value>") {
            return Some(Self::BailingXml);
        }
        if jinja.contains("<|tool_call>call:") {
            return Some(Self::Gemma4);
        }
        if jinja.contains(DEEPSEEK_TOOL_CALLS_BEGIN) {
            return Some(Self::DeepSeek3);
        }
        if jinja.contains(MINISTRAL_TOOL_CALLS) {
            return Some(Self::Ministral);
        }
        if jinja.contains("<|channel|>") && jinja.contains("<|message|>") {
            return Some(Self::Harmony);
        }
        if jinja.contains("<tool_call>") && jinja.contains("\"arguments\"") {
            return Some(Self::ChatMlJson);
        }
        None
    }

    /// Formats a structured `(name, arguments)` tool call into `out` following this dialect's wire format.
    pub fn format_call_into(self, name: &str, arguments: &serde_json::Value, out: &mut String) {
        match self {
            Self::BailingXml => {
                out.push_str(&crate::chat_template::format_tool_call(name, arguments));
            }
            Self::ChatMlJson => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("<tool_call>\n");
                push_serialized_tool_call(name, arguments, out);
                out.push_str("\n</tool_call>");
            }
            Self::QwenXml => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push_str("\n\n");
                }
                out.push_str("<tool_call>\n<function=");
                out.push_str(name);
                out.push_str(">\n");
                if let Some(obj) = arguments.as_object() {
                    for (k, v) in obj {
                        out.push_str("<parameter=");
                        out.push_str(k);
                        out.push_str(">\n");
                        if let Some(s) = v.as_str() {
                            out.push_str(s);
                        } else {
                            out.push_str(&v.to_string());
                        }
                        out.push_str("\n</parameter>\n");
                    }
                }
                out.push_str("</function>\n</tool_call>");
            }
            Self::MiniCpmXml => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("<function name=\"");
                out.push_str(name);
                out.push_str("\">");
                if let Some(obj) = arguments.as_object() {
                    for (k, v) in obj {
                        out.push_str("<param name=\"");
                        out.push_str(k);
                        out.push_str("\">");
                        if let Some(s) = v.as_str() {
                            if s.contains(['<', '&', '\n']) {
                                out.push_str("<![CDATA[");
                                out.push_str(s);
                                out.push_str("]]>");
                            } else {
                                out.push_str(s);
                            }
                        } else {
                            out.push_str(&v.to_string());
                        }
                        out.push_str("</param>");
                    }
                }
                out.push_str("</function>");
            }
            Self::Gemma4 => {
                gemma4::format_gemma4_tool_call_into(name, arguments, out);
            }
            Self::DeepSeek3 => {
                out.push_str(DEEPSEEK_TOOL_CALLS_BEGIN);
                out.push_str(DEEPSEEK_TOOL_CALL_BEGIN);
                out.push_str(name);
                out.push_str("\n```json\n");
                out.push_str(&arguments.to_string());
                out.push_str("\n```");
                out.push_str(DEEPSEEK_TOOL_CALL_END);
                out.push_str(DEEPSEEK_TOOL_CALLS_END);
            }
            Self::Ministral => {
                out.push_str(MINISTRAL_TOOL_CALLS);
                out.push('[');
                push_serialized_tool_call(name, arguments, out);
                out.push(']');
            }
            Self::Harmony => {
                harmony::format_harmony_tool_call_into(name, arguments, out);
            }
            Self::GigaChat4Gcml => {
                gigachat4::format_gigachat4_gcml_call_into(name, arguments, out);
            }
            Self::Inkling2Json => {
                inkling2::format_inkling2_tool_call_into(name, arguments, out);
            }
        }
    }

    /// Formats a `(name, arguments_json)` tool call into `out`, parsing `arguments_json` when structured.
    pub fn format_call_raw_args_into(self, name: &str, arguments_json: &str, out: &mut String) {
        match serde_json::from_str::<serde_json::Value>(arguments_json) {
            Ok(parsed) => self.format_call_into(name, &parsed, out),
            Err(err) => {
                tracing::debug!(error = %err, "format_call_raw_args_into: invalid JSON arguments, using empty object");
                let fallback = serde_json::Value::Object(serde_json::Map::new());
                self.format_call_into(name, &fallback, out);
            }
        }
    }
}

/// Formats the system header with tool specifications for Bailing V3.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_bailing_system_header(
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    out: &mut String,
) -> Result<()> {
    out.push_str(markers::ROLE_START);
    out.push_str(ChatRole::System.tag_name());
    out.push_str(markers::ROLE_NAME_END);

    let first_is_system = first_msg.is_some_and(|m| m.role == ChatRole::System);
    let first_raw = first_msg
        .filter(|m| m.role == ChatRole::System)
        .map(ChatMessage::text_cow);
    let first_text = first_raw
        .as_deref()
        .map(|raw| markers::sanitize_role_delimiters(ChatRole::System, raw));

    if !tools.is_empty() {
        let mut sorted_tools = tools.to_vec();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        if let Some(ref text) = first_text {
            out.push_str(text);
            out.push('\n');
        }
        out.push_str(markers::TOOLS_SYSTEM_HEADER);
        for tool in &sorted_tools {
            out.push('\n');
            markers::push_sanitized_serialized_tool_spec(tool, out)?;
        }
        out.push_str(markers::TOOLS_SYSTEM_FOOTER);

        let has_thinking = first_is_system
            && first_text.as_ref().is_some_and(|text| {
                text.contains(markers::DETAILED_THINKING_ON)
                    || text.contains(markers::DETAILED_THINKING_OFF)
            });
        if !has_thinking {
            out.push_str(markers::DETAILED_THINKING_PREFIX);
            out.push_str(thinking.as_str());
        }
        out.push_str(markers::ROLE_BLOCK_END);
    } else if first_is_system {
        if let Some(ref text) = first_text {
            if text.contains(markers::DETAILED_THINKING_ON)
                || text.contains(markers::DETAILED_THINKING_OFF)
            {
                out.push_str(text);
                out.push_str(markers::ROLE_BLOCK_END);
                out.push_str("\n    ");
            } else {
                out.push_str(text);
                out.push('\n');
                out.push_str(markers::DETAILED_THINKING_PREFIX);
                out.push_str(thinking.as_str());
                out.push_str(markers::ROLE_BLOCK_END);
                out.push_str("\n    ");
            }
        }
    } else {
        out.push_str(markers::DETAILED_THINKING_PREFIX);
        out.push_str(thinking.as_str());
        out.push_str(markers::ROLE_BLOCK_END);
    }
    Ok(())
}

const CHATML_SYSTEM_START: &str = "<|im_start|>system\n";
const CHATML_USER_START: &str = "<|im_start|>user\n";
const CHATML_ASSISTANT_START: &str = "<|im_start|>assistant\n";
const CHATML_USER_TOOL_START: &str = "<|im_start|>user\n<tool_response>\n";
const CHATML_USER_TOOL_END: &str = "\n</tool_response><|im_end|>\n";
const CHATML_IM_END_NL: &str = "<|im_end|>\n";
const CHATML_TOOLS_SYSTEM_PREFIX: &str =
    "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
const CHATML_TOOLS_SYSTEM_FOOTER_QWEN: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
const CHATML_TOOLS_SYSTEM_FOOTER_QWEN3_CODER: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const CHATML_TOOLS_SYSTEM_FOOTER_MINICPM: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
const CHATML_THINK_OPEN: &str = "<think>\n";
const CHATML_THINK_CLOSE: &str = "\n</think>\n\n";
const CHATML_THINK_EMPTY: &str = "<think>\n\n</think>\n\n";
const CHATML_THINK_END_TAG: &str = "</think>";
const CHATML_THINKING_ROLE_PREFIX: &str = "<|im_start|>assistant\n<think>\n";
const CHATML_THINKING_ROLE_SUFFIX: &str = "\n</think>\n\n<|im_end|>\n";
const GEMMA4_TURN_MODEL_NL: &str = "<|turn>model\n";
const DEEPSEEK_USER_PREFIX: &str = "<\u{ff5c}User\u{ff5c}>";
const DEEPSEEK_ASSISTANT_PREFIX: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const DEEPSEEK_EOS_SUFFIX: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const DEEPSEEK_TOOL_CALLS_BEGIN: &str = "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>";
const DEEPSEEK_TOOL_CALL_BEGIN: &str =
    "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>function<\u{ff5c}tool\u{2581}sep\u{ff5c}>";
const DEEPSEEK_TOOL_CALL_END: &str = "<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>";
const DEEPSEEK_TOOL_CALLS_END: &str = "<\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}>";
const DEEPSEEK_TOOL_OUTPUTS_BEGIN: &str = "<\u{ff5c}tool\u{2581}outputs\u{2581}begin\u{ff5c}><\u{ff5c}tool\u{2581}output\u{2581}begin\u{ff5c}>";
const DEEPSEEK_TOOL_OUTPUTS_END: &str = "<\u{ff5c}tool\u{2581}output\u{2581}end\u{ff5c}><\u{ff5c}tool\u{2581}outputs\u{2581}end\u{ff5c}>";
const MINISTRAL_SYS_OPEN: &str = "[SYSTEM_PROMPT]";
const MINISTRAL_SYS_CLOSE: &str = "[/SYSTEM_PROMPT]";
const MINISTRAL_TOOLS_OPEN: &str = "[AVAILABLE_TOOLS][";
const MINISTRAL_TOOLS_CLOSE: &str = "][/AVAILABLE_TOOLS]";
const MINISTRAL_INST_OPEN: &str = "[INST]";
const MINISTRAL_INST_CLOSE: &str = "[/INST]";
const MINISTRAL_THINK_OPEN: &str = "[THINK]";
const MINISTRAL_THINK_CLOSE: &str = "[/THINK]";
const MINISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";
const MINISTRAL_TOOL_RESULTS_OPEN: &str = "[TOOL_RESULTS]";
const MINISTRAL_TOOL_RESULTS_CLOSE: &str = "[/TOOL_RESULTS]";
const MINISTRAL_EOS: &str = "</s>";

/// Renders `ChatML` / Qwen format with tools.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_chatml_with_tools_into(
    style: ChatTemplateStyle,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    render_chatml_with_tools_and_thinking_cap_into(
        style,
        messages,
        tools,
        thinking,
        style != ChatTemplateStyle::Qwen3Coder,
        add_generation_prompt,
        out,
    )
}

/// Renders `ChatML` / Qwen format with tools and explicit checkpoint `supports_thinking` capability (`L165.A.2`).
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_chatml_with_tools_and_thinking_cap_into(
    style: ChatTemplateStyle,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    supports_thinking: bool,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    render_chatml_with_tools_and_format_into(
        style.default_tool_call_format(),
        messages,
        tools,
        thinking,
        supports_thinking,
        add_generation_prompt,
        out,
    )
}

/// Renders `ChatML` / Qwen format with tools, explicit [`ToolCallFormat`], and `supports_thinking` capability.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_chatml_with_tools_and_format_into(
    tool_call_format: ToolCallFormat,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    supports_thinking: bool,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
    render_chatml_header_with_format_into(tool_call_format, messages.first(), tools, out)?;

    let start_idx = usize::from(first_is_system);
    for msg in messages.get(start_idx..).unwrap_or(&[]) {
        let raw_text = msg.text_cow();
        let msg_text = markers::sanitize_role_delimiters(msg.role, &raw_text);
        match msg.role {
            ChatRole::System => {
                out.push_str(CHATML_SYSTEM_START);
                out.push_str(msg_text.trim());
                out.push_str(CHATML_IM_END_NL);
            }
            ChatRole::User => {
                out.push_str(CHATML_USER_START);
                out.push_str(msg_text.trim());
                out.push_str(CHATML_IM_END_NL);
            }
            ChatRole::Assistant => {
                out.push_str(CHATML_ASSISTANT_START);
                if let Some(ref reasoning) = msg.reasoning_content {
                    let clean_r =
                        markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning.trim());
                    out.push_str(CHATML_THINK_OPEN);
                    out.push_str(&clean_r);
                    out.push_str(CHATML_THINK_CLOSE);
                    out.push_str(&markers::escape_stray_think_tags(msg_text.trim()));
                } else if msg_text.contains(CHATML_THINK_END_TAG) {
                    let (think, body) = markers::extract_thinking(&msg_text);
                    let clean_think = md_tmpl_core::sanitize_tokens_str(think.trim());
                    out.push_str(CHATML_THINK_OPEN);
                    out.push_str(&clean_think);
                    out.push_str(CHATML_THINK_CLOSE);
                    out.push_str(&markers::escape_stray_think_tags(body.trim()));
                } else {
                    out.push_str(&markers::escape_stray_think_tags(msg_text.trim()));
                }
                if let Some(ref calls) = msg.tool_calls
                    && !calls.iter().any(|c| msg_text.contains(&c.name))
                {
                    for call in calls {
                        tool_call_format.format_call_into(&call.name, &call.arguments, out);
                    }
                }
                out.push_str(CHATML_IM_END_NL);
            }
            ChatRole::Thinking => {
                out.push_str(CHATML_THINKING_ROLE_PREFIX);
                out.push_str(msg_text.trim());
                out.push_str(CHATML_THINKING_ROLE_SUFFIX);
            }
            ChatRole::Tool => {
                out.push_str(CHATML_USER_TOOL_START);
                out.push_str(msg_text.trim());
                out.push_str(CHATML_USER_TOOL_END);
            }
        }
    }

    if add_generation_prompt {
        out.push_str(CHATML_ASSISTANT_START);
        if supports_thinking {
            match thinking {
                ThinkingOption::On => out.push_str(CHATML_THINK_OPEN),
                ThinkingOption::Off => out.push_str(CHATML_THINK_EMPTY),
            }
        }
    }
    Ok(())
}

/// Renders `ChatML` system header with tool declarations into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_chatml_header_into(
    style: ChatTemplateStyle,
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    render_chatml_header_with_format_into(style.default_tool_call_format(), first_msg, tools, out)
}

/// Renders `ChatML` system header with tool declarations for `tool_call_format` into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_chatml_header_with_format_into(
    tool_call_format: ToolCallFormat,
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    if !tools.is_empty() {
        out.push_str(CHATML_TOOLS_SYSTEM_PREFIX);
        for tool in tools {
            out.push('\n');
            markers::push_sanitized_serialized_tool_spec(tool, out)?;
        }
        out.push_str(tool_call_format.chatml_system_tools_footer());
        if let Some(first) = first_msg.filter(|m| m.role == ChatRole::System) {
            let raw_text = first.text_cow();
            let first_text = markers::sanitize_role_delimiters(ChatRole::System, &raw_text);
            let trimmed = first_text.trim();
            if !trimmed.is_empty() {
                out.push_str("\n\n");
                out.push_str(trimmed);
            }
        }
        out.push_str(CHATML_IM_END_NL);
    } else if let Some(first) = first_msg.filter(|m| m.role == ChatRole::System) {
        out.push_str(CHATML_SYSTEM_START);
        let raw_text = first.text_cow();
        let first_text = markers::sanitize_role_delimiters(ChatRole::System, &raw_text);
        out.push_str(first_text.trim());
        out.push_str(CHATML_IM_END_NL);
    }
    Ok(())
}

/// Renders `DeepSeek` V3 system header with optional tools into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_deepseek3_header_into(
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    if let Some(first) = first_msg.filter(|m| m.role == ChatRole::System) {
        let raw_text = first.text_cow();
        let clean = markers::sanitize_role_delimiters(ChatRole::System, &raw_text);
        out.push_str(clean.trim());
    }
    if !tools.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("## Tools\nYou have access to the following tools:\n");
        for tool in tools {
            out.push('\n');
            markers::push_sanitized_serialized_tool_spec(tool, out)?;
        }
    }
    Ok(())
}

/// Renders a single `DeepSeek` V3 non-system message turn into `out`.
pub fn render_deepseek3_turn_into(msg: &ChatMessage, body_text: &str, out: &mut String) {
    let clean = markers::sanitize_role_delimiters(msg.role, body_text);
    match msg.role {
        ChatRole::System => {
            out.push_str(clean.trim());
        }
        ChatRole::User => {
            out.push_str(DEEPSEEK_USER_PREFIX);
            out.push_str(clean.trim());
        }
        ChatRole::Assistant => {
            out.push_str(DEEPSEEK_ASSISTANT_PREFIX);
            if let Some(ref r) = msg.reasoning_content {
                out.push_str("<think>\n");
                out.push_str(r.trim());
                out.push_str("\n</think>");
            } else {
                out.push_str("</think>");
            }
            out.push_str(clean.trim());
            if let Some(ref calls) = msg.tool_calls
                && !calls.is_empty()
            {
                out.push_str(DEEPSEEK_TOOL_CALLS_BEGIN);
                for (i, call) in calls.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    out.push_str(DEEPSEEK_TOOL_CALL_BEGIN);
                    out.push_str(&call.name);
                    out.push_str("\n```json\n");
                    out.push_str(&call.arguments.to_string());
                    out.push_str("\n```");
                    out.push_str(DEEPSEEK_TOOL_CALL_END);
                }
                out.push_str(DEEPSEEK_TOOL_CALLS_END);
            }
            out.push_str(DEEPSEEK_EOS_SUFFIX);
        }
        ChatRole::Thinking => {
            out.push_str(DEEPSEEK_ASSISTANT_PREFIX);
            out.push_str("<think>\n");
            out.push_str(clean.trim());
            out.push_str("\n</think>");
            out.push_str(DEEPSEEK_EOS_SUFFIX);
        }
        ChatRole::Tool => {
            out.push_str(DEEPSEEK_TOOL_OUTPUTS_BEGIN);
            out.push_str(clean.trim());
            out.push_str(DEEPSEEK_TOOL_OUTPUTS_END);
        }
    }
}

/// Renders `DeepSeek` V3 format with tools into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_deepseek3_with_tools_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
    render_deepseek3_header_into(messages.first(), tools, out)?;
    let start_idx = usize::from(first_is_system);
    for msg in messages.get(start_idx..).unwrap_or(&[]) {
        let raw = msg.text_cow();
        render_deepseek3_turn_into(msg, &raw, out);
    }
    render_generation_prompt(
        ChatTemplateStyle::DeepSeek3,
        thinking,
        add_generation_prompt,
        out,
    );
    Ok(())
}

/// Renders Ministral system header with optional tools into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_ministral_header_into(
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    if let Some(first) = first_msg.filter(|m| m.role == ChatRole::System) {
        let raw = first.text_cow();
        let clean = markers::sanitize_role_delimiters(ChatRole::System, &raw);
        out.push_str(MINISTRAL_SYS_OPEN);
        out.push_str(clean.trim());
        out.push_str(MINISTRAL_SYS_CLOSE);
    }
    if !tools.is_empty() {
        out.push_str(MINISTRAL_TOOLS_OPEN);
        for (i, tool) in tools.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            markers::push_sanitized_serialized_tool_spec(tool, out)?;
        }
        out.push_str(MINISTRAL_TOOLS_CLOSE);
    }
    Ok(())
}

/// Renders a single Ministral non-system message turn into `out`.
pub fn render_ministral_turn_into(msg: &ChatMessage, body_text: &str, out: &mut String) {
    let clean = markers::sanitize_role_delimiters(msg.role, body_text);
    match msg.role {
        ChatRole::System => {
            out.push_str(MINISTRAL_SYS_OPEN);
            out.push_str(clean.trim());
            out.push_str(MINISTRAL_SYS_CLOSE);
        }
        ChatRole::User => {
            out.push_str(MINISTRAL_INST_OPEN);
            out.push_str(clean.trim());
            out.push_str(MINISTRAL_INST_CLOSE);
        }
        ChatRole::Assistant => {
            if let Some(ref r) = msg.reasoning_content {
                out.push_str(MINISTRAL_THINK_OPEN);
                out.push_str(r.trim());
                out.push_str(MINISTRAL_THINK_CLOSE);
            }
            out.push_str(clean.trim());
            if let Some(ref calls) = msg.tool_calls
                && !calls.is_empty()
            {
                out.push_str(MINISTRAL_TOOL_CALLS);
                out.push('[');
                for (i, call) in calls.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    push_serialized_tool_call(&call.name, &call.arguments, out);
                }
                out.push(']');
            }
            out.push_str(MINISTRAL_EOS);
        }
        ChatRole::Thinking => {
            out.push_str(MINISTRAL_THINK_OPEN);
            out.push_str(clean.trim());
            out.push_str(MINISTRAL_THINK_CLOSE);
            out.push_str(MINISTRAL_EOS);
        }
        ChatRole::Tool => {
            out.push_str(MINISTRAL_TOOL_RESULTS_OPEN);
            out.push_str(clean.trim());
            out.push_str(MINISTRAL_TOOL_RESULTS_CLOSE);
        }
    }
}

/// Renders Ministral format with tools into `out`.
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_ministral_with_tools_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
    render_ministral_header_into(messages.first(), tools, out)?;
    let start_idx = usize::from(first_is_system);
    for msg in messages.get(start_idx..).unwrap_or(&[]) {
        let raw = msg.text_cow();
        render_ministral_turn_into(msg, &raw, out);
    }
    render_generation_prompt(
        ChatTemplateStyle::Ministral,
        thinking,
        add_generation_prompt,
        out,
    );
    Ok(())
}

pub use harmony::{
    HarmonyReasoningEffort, render_harmony_header_into, render_harmony_header_with_effort_into,
    render_harmony_turn_into, render_harmony_with_tools_and_effort_into,
    render_harmony_with_tools_into,
};

/// Renders the assistant generation prompt into `out`.
pub fn render_generation_prompt(
    style: ChatTemplateStyle,
    thinking: ThinkingOption,
    add_generation_prompt: bool,
    out: &mut String,
) {
    render_generation_prompt_with_thinking_cap(
        style,
        thinking,
        !matches!(
            style,
            ChatTemplateStyle::Qwen3Coder
                | ChatTemplateStyle::Gemma4
                | ChatTemplateStyle::Gemma2
                | ChatTemplateStyle::Glm4
                | ChatTemplateStyle::Phi3
                | ChatTemplateStyle::Phi4
                | ChatTemplateStyle::Kimi
                | ChatTemplateStyle::Granite
        ),
        add_generation_prompt,
        out,
    );
}

/// Renders the assistant generation prompt into `out` honoring `supports_thinking` (`L165.A.2`).
pub fn render_generation_prompt_with_thinking_cap(
    style: ChatTemplateStyle,
    thinking: ThinkingOption,
    supports_thinking: bool,
    add_generation_prompt: bool,
    out: &mut String,
) {
    if add_generation_prompt {
        match style {
            ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder => {
                out.push_str(CHATML_ASSISTANT_START);
                if supports_thinking {
                    match thinking {
                        ThinkingOption::On => out.push_str(CHATML_THINK_OPEN),
                        ThinkingOption::Off => out.push_str(CHATML_THINK_EMPTY),
                    }
                }
            }
            ChatTemplateStyle::Gemma4 => {
                out.push_str(GEMMA4_TURN_MODEL_NL);
            }
            ChatTemplateStyle::Gemma2
            | ChatTemplateStyle::Glm4
            | ChatTemplateStyle::Phi3
            | ChatTemplateStyle::Phi4
            | ChatTemplateStyle::Kimi
            | ChatTemplateStyle::GigaChat4 => {
                extended::render_extended_generation_prompt(
                    style,
                    thinking,
                    supports_thinking,
                    out,
                );
            }
            ChatTemplateStyle::DeepSeek3 => {
                out.push_str(DEEPSEEK_ASSISTANT_PREFIX);
                match thinking {
                    ThinkingOption::On => out.push_str("<think>\n"),
                    ThinkingOption::Off => out.push_str("</think>"),
                }
            }
            ChatTemplateStyle::Ministral => {
                if thinking == ThinkingOption::On {
                    out.push_str(MINISTRAL_THINK_OPEN);
                }
            }
            ChatTemplateStyle::Harmony => {
                out.push_str(harmony::HARMONY_ASSIST_GEN_PROMPT);
            }
            ChatTemplateStyle::Granite => {
                out.push_str(granite::GRANITE_ASSISTANT_START);
            }
            ChatTemplateStyle::Inkling2 => {
                // Inkling-2 emits its own `<|message_model|><|content_thinking|>` / `<|content_text|>` turn headers.
            }
            ChatTemplateStyle::Bailing => {
                out.push_str(markers::ROLE_START);
                out.push_str(ChatRole::Assistant.tag_name());
                out.push_str(markers::ROLE_NAME_END);
                if supports_thinking {
                    match thinking {
                        ThinkingOption::On => out.push_str(markers::THINK_START),
                        ThinkingOption::Off => out.push_str(markers::THINK_EMPTY),
                    }
                }
            }
        }
    }
}

/// Opening XML tag for post-fork ensemble role injection (`Rule CoW-Role-Suffix`, `L112.A.2`).
pub const ENSEMBLE_ROLE_DIRECTIVE_OPEN: &str = "<ensemble_role_directive>\n";
/// Closing XML tag for post-fork ensemble role injection (`Rule CoW-Role-Suffix`, `L112.A.2`).
pub const ENSEMBLE_ROLE_DIRECTIVE_CLOSE: &str = "\n</ensemble_role_directive>\n";

/// Tokenized shared prefix `[0..T_shared]` and per-branch role suffixes `$\Delta_k$` (`Rule CoW-Role-Suffix`, `L112.A.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleRoleSuffixPlan {
    /// Shared formatted prompt up to `$T_{\text{shared}}$` (before `<ensemble_role_directive>` and `<role>ASSISTANT</role>`).
    pub shared_prefix_prompt: String,
    /// Shared prompt token IDs `[0..T_shared]` prefilled once across all `$K$` branches.
    pub shared_prefix_tokens: Vec<u32>,
    /// Formatted `<ensemble_role_directive>` + generation prompt suffix for each branch `$k$`.
    pub branch_suffix_prompts: Vec<String>,
    /// Tokenized suffix IDs `$\Delta_k$` (`$\approx 32\text{--}64$` tokens) appended after `SessionState::fork_cow()`.
    pub branch_suffix_tokens: Vec<Vec<u32>>,
}

/// Appends the multimodal turn opening prefix for `(style, role)` into `out`.
pub fn push_multimodal_msg_prefix(
    style: ChatTemplateStyle,
    role: ChatRole,
    in_tool_run: &mut bool,
    out: &mut String,
) {
    if extended::is_extended_style(style) {
        *in_tool_run = false;
        extended::push_extended_multimodal_prefix(style, role, out);
        return;
    }
    if style == ChatTemplateStyle::Granite {
        granite::push_granite_turn_open(role, in_tool_run, out);
        return;
    }
    match (style, role) {
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::System) => {
            out.push_str(CHATML_SYSTEM_START);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::User) => {
            out.push_str(CHATML_USER_START);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::Assistant) => {
            out.push_str(CHATML_ASSISTANT_START);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::Thinking) => {
            out.push_str(CHATML_THINKING_ROLE_PREFIX);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::Tool) => {
            out.push_str(CHATML_USER_TOOL_START);
        }
        (ChatTemplateStyle::Gemma4, ChatRole::System) => {
            out.push_str("<|turn>system\n");
        }
        (ChatTemplateStyle::Gemma4, ChatRole::User) => {
            out.push_str("<|turn>user\n");
        }
        (ChatTemplateStyle::Gemma4, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(GEMMA4_TURN_MODEL_NL);
        }
        (ChatTemplateStyle::Gemma4, ChatRole::Tool) => {
            out.push_str("<|tool_response>");
        }
        (_, ChatRole::Tool) => {
            if !*in_tool_run {
                out.push_str(markers::ROLE_START);
                out.push_str(markers::OBSERVATION_ROLE_NAME);
                out.push_str(markers::ROLE_NAME_END);
                *in_tool_run = true;
            }
            out.push('\n');
            out.push_str(markers::TOOL_RESPONSE_START);
            out.push('\n');
        }
        _ => {
            *in_tool_run = false;
            out.push_str(markers::ROLE_START);
            out.push_str(role.tag_name());
            out.push_str(markers::ROLE_NAME_END);
        }
    }
}

/// Appends the multimodal turn closing suffix for `(style, role)` into `out`.
pub fn push_multimodal_msg_suffix(
    style: ChatTemplateStyle,
    role: ChatRole,
    next_is_tool: bool,
    in_tool_run: &mut bool,
    out: &mut String,
) {
    if extended::is_extended_style(style) {
        extended::push_extended_multimodal_suffix(style, out);
        return;
    }
    if style == ChatTemplateStyle::Granite {
        granite::push_granite_turn_close(role, next_is_tool, out);
        return;
    }
    match (style, role) {
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::Thinking) => {
            out.push_str(CHATML_THINKING_ROLE_SUFFIX);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, ChatRole::Tool) => {
            out.push_str(CHATML_USER_TOOL_END);
        }
        (ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder, _) => {
            out.push_str(CHATML_IM_END_NL);
        }
        (ChatTemplateStyle::Gemma4, ChatRole::Tool) => {
            out.push_str("<tool_response|>");
        }
        (ChatTemplateStyle::Gemma4, _) => {
            out.push_str(markers::GEMMA4_TURN_CLOSE);
        }
        (_, ChatRole::Tool) => {
            out.push('\n');
            out.push_str(markers::TOOL_RESPONSE_END);
            if !next_is_tool {
                out.push_str(markers::ROLE_BLOCK_END);
                *in_tool_run = false;
            }
        }
        _ => out.push_str(markers::ROLE_BLOCK_END),
    }
}

/// Flushes `scratch.text_buf` into `plan` via `tokenizer.encode_into`, preserving zero steady-state allocations.
///
/// # Errors
/// Returns an error if tokenization fails.
pub fn flush_text_buf_into_plan(
    tokenizer: &dyn crate::bpe::Tokenizer,
    scratch: &mut crate::workspace::EncodeScratch,
    plan: &mut crate::plan::PromptPlan,
) -> Result<()> {
    if scratch.text_buf.is_empty() {
        return Ok(());
    }
    let text_buf = std::mem::take(&mut scratch.text_buf);
    let mut token_buf = std::mem::take(&mut scratch.token_buf);
    token_buf.clear();
    let options = if plan.is_empty() {
        crate::workspace::EncodeOptions::DEFAULT
    } else {
        crate::workspace::EncodeOptions::TEMPLATE_CONTINUATION
    };
    let encode_res = tokenizer.encode_into(&text_buf, options, scratch, &mut token_buf);
    match &encode_res {
        Ok(()) => plan.push_tokens(&token_buf),
        Err(err) => {
            tracing::trace!(error = %err, "flush_text_buf_into_plan encode failed");
        }
    }
    let mut restored_text = text_buf;
    restored_text.clear();
    scratch.text_buf = restored_text;
    scratch.token_buf = token_buf;
    encode_res
}

/// Extended family chat template dialect formatters (Gemma 2/3, GLM-4/5, Phi-3, Phi-4, Kimi, `GigaChat` 4).
pub mod extended;
/// Canonical Gemma 4 chat template dialect (function declarations, `<|"|>` literals, and intra-turn tool responses).
pub mod gemma4;
/// `GigaChat` 4 GCML tool-calling and TypeScript namespace formatting helpers.
pub mod gigachat4;
pub mod granite;
/// `OpenAI` Harmony (`gpt-oss`) chat template dialect and TypeScript tool namespace renderer.
pub mod harmony;
/// `Inkling-2-Mini` (`inkling2_loop`) chat template dialect and JSON tool-calling helpers.
pub mod inkling2;
mod model_tables;
pub(crate) use model_tables::{
    MODEL_TYPE_STYLE_TABLE, model_type_supports_thinking, model_type_tool_call_format, model_types,
};
