//! Extended family chat template dialect formatters (`L190.B`).
//!
//! Supports Gemma 2/3, GLM-4/5, Phi-3, Phi-4, Kimi, and `GigaChat` 4.

use flm_common::Result;

use super::ToolCallFormat;
pub use super::gigachat4::{
    GIGACHAT4_ASSISTANT_START, GIGACHAT4_DEFAULT_TOOL_NAME, GIGACHAT4_FUNCTION_DESCRIPTIONS_START,
    GIGACHAT4_FUNCTION_RESPONSE_CLOSE, GIGACHAT4_FUNCTION_RESPONSE_OPEN_PREFIX,
    GIGACHAT4_FUNCTION_RESULT_START, GIGACHAT4_GCML_INVOKE_CLOSE, GIGACHAT4_GCML_INVOKE_PREFIX,
    GIGACHAT4_GCML_PARAM_CLOSE, GIGACHAT4_GCML_PARAM_PREFIX, GIGACHAT4_GCML_TOOL_CALLS_CLOSE,
    GIGACHAT4_GCML_TOOL_CALLS_MARKER, GIGACHAT4_GCML_TOOL_CALLS_OPEN, GIGACHAT4_MESSAGE_SEP,
    GIGACHAT4_MESSAGE_SEP_MARKER, GIGACHAT4_ROLE_SEP, GIGACHAT4_ROLE_SEP_MARKER,
    GIGACHAT4_SYSTEM_START, GIGACHAT4_THINK_CLOSE_SEP, GIGACHAT4_THINK_CLOSE_TAG,
    GIGACHAT4_THINK_EMPTY, GIGACHAT4_THINK_EMPTY_SEP, GIGACHAT4_THINK_OPEN, GIGACHAT4_USER_START,
};
use crate::chat_template::{
    ChatMessage, ChatRole, ChatTemplateStyle, ThinkingOption, ToolSpec, markers,
};

/// Gemma 2 / Gemma 3 turn open prefix (`<start_of_turn>`).
pub const GEMMA2_TURN_OPEN: &str = "<start_of_turn>";
/// Gemma 2 / Gemma 3 user turn open header.
pub const GEMMA2_USER_START: &str = "<start_of_turn>user\n";
/// Gemma 2 / Gemma 3 model turn open header.
pub const GEMMA2_MODEL_START: &str = "<start_of_turn>model\n";
/// Gemma 2 / Gemma 3 turn close marker (`<end_of_turn>`).
pub const GEMMA2_TURN_CLOSE: &str = "<end_of_turn>";
/// Gemma 2 / Gemma 3 turn close marker with trailing newline.
pub const GEMMA2_TURN_CLOSE_NL: &str = "<end_of_turn>\n";

/// GLM-4 / GLM-5 prefix mask marker (`[gMASK]`).
pub const GLM4_GMASK_MARKER: &str = "[gMASK]";
/// GLM-4 / GLM-5 start-of-piece marker (`<sop>`).
pub const GLM4_SOP_MARKER: &str = "<sop>";
/// GLM-4 / GLM-5 prompt preamble (`[gMASK]<sop>`).
pub const GLM4_HEADER: &str = "[gMASK]<sop>";
/// GLM-4 / GLM-5 system role prefix.
pub const GLM4_SYSTEM_START: &str = "<|system|>\n";
/// GLM-4 / GLM-5 user role prefix.
pub const GLM4_USER_START: &str = "<|user|>\n";
/// GLM-4 / GLM-5 assistant role prefix.
pub const GLM4_ASSISTANT_START: &str = "<|assistant|>\n";
/// GLM-4 / GLM-5 tool observation role prefix.
pub const GLM4_OBSERVATION_START: &str = "<|observation|>\n";
/// GLM-4 / GLM-5 canonical turn-close / stop marker.
pub const GLM4_TURN_CLOSE_MARKER: &str = "<|user|>";

/// Phi-3 system role prefix.
pub const PHI3_SYSTEM_START: &str = "<|system|>\n";
/// Phi-3 user role prefix.
pub const PHI3_USER_START: &str = "<|user|>\n";
/// Phi-3 user role marker without newline.
pub const PHI3_USER_MARKER: &str = "<|user|>";
/// Phi-3 assistant role prefix.
pub const PHI3_ASSISTANT_START: &str = "<|assistant|>\n";
/// Phi-3 tool role prefix.
pub const PHI3_TOOL_START: &str = "<|tool|>\n";
/// Phi-3 turn-close marker (`<|end|>`).
pub const PHI3_END_MARKER: &str = "<|end|>";
/// Phi-3 turn-close marker with trailing newline.
pub const PHI3_END_NL: &str = "<|end|>\n";

/// Phi-4 role separator control token (`<|im_sep|>`).
pub const PHI4_IM_SEP_MARKER: &str = "<|im_sep|>";
/// Phi-4 system turn prefix.
pub const PHI4_SYSTEM_START: &str = "<|im_start|>system<|im_sep|>";
/// Phi-4 user turn prefix.
pub const PHI4_USER_START: &str = "<|im_start|>user<|im_sep|>";
/// Phi-4 assistant turn prefix.
pub const PHI4_ASSISTANT_START: &str = "<|im_start|>assistant<|im_sep|>";
/// Phi-4 tool turn prefix.
pub const PHI4_TOOL_START: &str = "<|im_start|>tool<|im_sep|>";
/// Phi-4 turn-close marker (`<|im_end|>`).
pub const PHI4_IM_END: &str = "<|im_end|>";

/// Kimi middle separator control token (`<|im_middle|>`).
pub const KIMI_IM_MIDDLE_MARKER: &str = "<|im_middle|>";
/// Kimi system turn prefix.
pub const KIMI_SYSTEM_START: &str = "<|im_system|>system<|im_middle|>";
/// Kimi user turn prefix.
pub const KIMI_USER_START: &str = "<|im_user|>user<|im_middle|>";
/// Kimi assistant turn prefix.
pub const KIMI_ASSISTANT_START: &str = "<|im_assistant|>assistant<|im_middle|>";
/// Kimi tool turn prefix.
pub const KIMI_TOOL_START: &str = "<|im_system|>tool<|im_middle|>";
/// Kimi turn-close marker (`<|im_end|>`).
pub const KIMI_IM_END: &str = "<|im_end|>";

const EXT_THINK_OPEN: &str = "<think>\n";
const EXT_THINK_CLOSE: &str = "\n</think>\n\n";
const TOOLS_BLOCK_HEADER: &str =
    "# Tools\n\nYou have access to the following functions:\n\n<tools>";

/// Returns `true` if `style` is one of the extended dialects (`Gemma2`, `Glm4`, `Phi3`, `Phi4`, `Kimi`, `GigaChat4`).
#[must_use]
pub const fn is_extended_style(style: ChatTemplateStyle) -> bool {
    matches!(
        style,
        ChatTemplateStyle::Gemma2
            | ChatTemplateStyle::Glm4
            | ChatTemplateStyle::Phi3
            | ChatTemplateStyle::Phi4
            | ChatTemplateStyle::Kimi
            | ChatTemplateStyle::GigaChat4
    )
}

fn format_system_and_tools_body(
    tool_call_format: ToolCallFormat,
    first_sys: Option<&ChatMessage>,
    tools: &[ToolSpec],
) -> Result<Option<String>> {
    if first_sys.is_none() && tools.is_empty() {
        return Ok(None);
    }
    let mut body = String::new();
    if let Some(sys) = first_sys {
        let raw = sys.text_cow();
        let clean = markers::sanitize_role_delimiters(ChatRole::System, &raw);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            body.push_str(trimmed);
        }
    }
    if !tools.is_empty() {
        if !body.is_empty() {
            body.push_str("\n\n");
        }
        body.push_str(TOOLS_BLOCK_HEADER);
        for tool in tools {
            body.push('\n');
            markers::push_sanitized_serialized_tool_spec(tool, &mut body)?;
        }
        body.push_str(tool_call_format.chatml_system_tools_footer());
    }
    Ok(Some(body))
}

fn push_extended_system_block_into(
    style: ChatTemplateStyle,
    sys_body: Option<&str>,
    out: &mut String,
) {
    match style {
        ChatTemplateStyle::Gemma2 => {
            if let Some(body) = sys_body {
                out.push_str(GEMMA2_USER_START);
                out.push_str(body);
                out.push_str(GEMMA2_TURN_CLOSE_NL);
            }
        }
        ChatTemplateStyle::Glm4 => {
            out.push_str(GLM4_HEADER);
            if let Some(body) = sys_body {
                out.push_str(GLM4_SYSTEM_START);
                out.push_str(body);
            }
        }
        ChatTemplateStyle::Phi3 => {
            if let Some(body) = sys_body {
                out.push_str(PHI3_SYSTEM_START);
                out.push_str(body);
                out.push_str(PHI3_END_NL);
            }
        }
        ChatTemplateStyle::Phi4 => {
            if let Some(body) = sys_body {
                out.push_str(PHI4_SYSTEM_START);
                out.push_str(body);
                out.push_str(PHI4_IM_END);
            }
        }
        ChatTemplateStyle::Kimi => {
            if let Some(body) = sys_body {
                out.push_str(KIMI_SYSTEM_START);
                out.push_str(body);
                out.push_str(KIMI_IM_END);
            }
        }
        ChatTemplateStyle::GigaChat4 => {
            out.push_str(GIGACHAT4_SYSTEM_START);
            if let Some(body) = sys_body {
                out.push_str(body);
            }
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
        _ => {}
    }
}

/// Renders the system header (and folded first user turn for Gemma 2/3) into `out`,
/// returning the index of the next message in `messages` to render.
///
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_extended_header_into(
    style: ChatTemplateStyle,
    tool_call_format: ToolCallFormat,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<usize> {
    let first_sys = messages.first().filter(|m| m.role == ChatRole::System);
    let first_is_system = first_sys.is_some();
    if style == ChatTemplateStyle::GigaChat4 {
        super::gigachat4::render_gigachat4_header_into(first_sys, tools, out);
        return Ok(usize::from(first_is_system));
    }
    let sys_body = format_system_and_tools_body(tool_call_format, first_sys, tools)?;

    if style == ChatTemplateStyle::Gemma2 {
        let Some(ref body) = sys_body else {
            return Ok(0);
        };
        if first_is_system
            && let Some(next_user) = messages.get(1).filter(|m| m.role == ChatRole::User)
        {
            let raw_u = next_user.text_cow();
            let clean_u = markers::sanitize_role_delimiters(ChatRole::User, &raw_u);
            out.push_str(GEMMA2_USER_START);
            if !body.is_empty() {
                out.push_str(body);
                out.push_str("\n\n");
            }
            out.push_str(clean_u.trim());
            out.push_str(GEMMA2_TURN_CLOSE_NL);
            return Ok(2);
        }
        if !first_is_system
            && let Some(first_user) = messages.first().filter(|m| m.role == ChatRole::User)
        {
            let raw_u = first_user.text_cow();
            let clean_u = markers::sanitize_role_delimiters(ChatRole::User, &raw_u);
            out.push_str(GEMMA2_USER_START);
            out.push_str(body);
            out.push_str("\n\n");
            out.push_str(clean_u.trim());
            out.push_str(GEMMA2_TURN_CLOSE_NL);
            return Ok(1);
        }
        push_extended_system_block_into(style, Some(body.as_str()), out);
        return Ok(usize::from(first_is_system));
    }

    if is_extended_style(style) {
        push_extended_system_block_into(style, sys_body.as_deref(), out);
        Ok(usize::from(first_is_system))
    } else {
        Ok(0)
    }
}

fn push_assistant_body(
    tool_call_format: ToolCallFormat,
    msg: &ChatMessage,
    clean_text: &str,
    out: &mut String,
) {
    if let Some(ref reasoning) = msg.reasoning_content {
        let clean_r = markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning.trim());
        out.push_str(EXT_THINK_OPEN);
        out.push_str(&clean_r);
        out.push_str(EXT_THINK_CLOSE);
    }
    out.push_str(clean_text.trim());
    if let Some(ref calls) = msg.tool_calls
        && !calls.iter().any(|c| clean_text.contains(&c.name))
    {
        for call in calls {
            tool_call_format.format_call_into(&call.name, &call.arguments, out);
        }
    }
}

/// Renders a single message turn for an extended dialect (`Gemma2`, `Glm4`, `Phi3`, `Phi4`, `Kimi`, `GigaChat4`).
pub fn render_extended_turn_into(
    style: ChatTemplateStyle,
    tool_call_format: ToolCallFormat,
    thinking: ThinkingOption,
    msg: &ChatMessage,
    body_text: &str,
    out: &mut String,
) {
    let clean = markers::sanitize_role_delimiters(msg.role, body_text);
    let trimmed = clean.trim();
    match style {
        ChatTemplateStyle::Gemma2 => match msg.role {
            ChatRole::System | ChatRole::User => {
                out.push_str(GEMMA2_USER_START);
                out.push_str(trimmed);
                out.push_str(GEMMA2_TURN_CLOSE_NL);
            }
            ChatRole::Assistant | ChatRole::Thinking => {
                out.push_str(GEMMA2_MODEL_START);
                push_assistant_body(tool_call_format, msg, &clean, out);
                out.push_str(GEMMA2_TURN_CLOSE_NL);
            }
            ChatRole::Tool => {
                out.push_str(GEMMA2_USER_START);
                out.push_str("<tool_response>\n");
                out.push_str(trimmed);
                out.push_str("\n</tool_response>");
                out.push_str(GEMMA2_TURN_CLOSE_NL);
            }
        },
        ChatTemplateStyle::Glm4 => match msg.role {
            ChatRole::System => {
                out.push_str(GLM4_SYSTEM_START);
                out.push_str(trimmed);
            }
            ChatRole::User => {
                out.push_str(GLM4_USER_START);
                out.push_str(trimmed);
            }
            ChatRole::Assistant => {
                out.push_str(GLM4_ASSISTANT_START);
                push_assistant_body(tool_call_format, msg, &clean, out);
            }
            ChatRole::Thinking => {
                out.push_str(GLM4_ASSISTANT_START);
                out.push_str(EXT_THINK_OPEN);
                out.push_str(trimmed);
                out.push_str(EXT_THINK_CLOSE);
            }
            ChatRole::Tool => {
                out.push_str(GLM4_OBSERVATION_START);
                out.push_str(trimmed);
            }
        },
        ChatTemplateStyle::Phi3 => match msg.role {
            ChatRole::System => {
                out.push_str(PHI3_SYSTEM_START);
                out.push_str(trimmed);
                out.push_str(PHI3_END_NL);
            }
            ChatRole::User => {
                out.push_str(PHI3_USER_START);
                out.push_str(trimmed);
                out.push_str(PHI3_END_NL);
            }
            ChatRole::Assistant | ChatRole::Thinking => {
                out.push_str(PHI3_ASSISTANT_START);
                push_assistant_body(tool_call_format, msg, &clean, out);
                out.push_str(PHI3_END_NL);
            }
            ChatRole::Tool => {
                out.push_str(PHI3_TOOL_START);
                out.push_str(trimmed);
                out.push_str(PHI3_END_NL);
            }
        },
        ChatTemplateStyle::Phi4 => match msg.role {
            ChatRole::System => {
                out.push_str(PHI4_SYSTEM_START);
                out.push_str(trimmed);
                out.push_str(PHI4_IM_END);
            }
            ChatRole::User => {
                out.push_str(PHI4_USER_START);
                out.push_str(trimmed);
                out.push_str(PHI4_IM_END);
            }
            ChatRole::Assistant | ChatRole::Thinking => {
                out.push_str(PHI4_ASSISTANT_START);
                push_assistant_body(tool_call_format, msg, &clean, out);
                out.push_str(PHI4_IM_END);
            }
            ChatRole::Tool => {
                out.push_str(PHI4_TOOL_START);
                out.push_str(trimmed);
                out.push_str(PHI4_IM_END);
            }
        },
        ChatTemplateStyle::Kimi => match msg.role {
            ChatRole::System => {
                out.push_str(KIMI_SYSTEM_START);
                out.push_str(trimmed);
                out.push_str(KIMI_IM_END);
            }
            ChatRole::User => {
                out.push_str(KIMI_USER_START);
                out.push_str(trimmed);
                out.push_str(KIMI_IM_END);
            }
            ChatRole::Assistant | ChatRole::Thinking => {
                out.push_str(KIMI_ASSISTANT_START);
                push_assistant_body(tool_call_format, msg, &clean, out);
                out.push_str(KIMI_IM_END);
            }
            ChatRole::Tool => {
                out.push_str(KIMI_TOOL_START);
                out.push_str(trimmed);
                out.push_str(KIMI_IM_END);
            }
        },
        ChatTemplateStyle::GigaChat4 => {
            super::gigachat4::render_gigachat4_turn_into(
                tool_call_format,
                thinking,
                msg,
                &clean,
                trimmed,
                out,
            );
        }
        _ => {}
    }
}

/// Renders the generation prompt suffix for an extended dialect.
pub fn render_extended_generation_prompt(
    style: ChatTemplateStyle,
    thinking: ThinkingOption,
    supports_thinking: bool,
    out: &mut String,
) {
    match style {
        ChatTemplateStyle::Gemma2 => out.push_str(GEMMA2_MODEL_START),
        ChatTemplateStyle::Glm4 => {
            out.push_str(GLM4_ASSISTANT_START);
            if supports_thinking && thinking == ThinkingOption::On {
                out.push_str(EXT_THINK_OPEN);
            }
        }
        ChatTemplateStyle::Phi3 => out.push_str(PHI3_ASSISTANT_START),
        ChatTemplateStyle::Phi4 => {
            out.push_str(PHI4_ASSISTANT_START);
            if supports_thinking && thinking == ThinkingOption::On {
                out.push_str(EXT_THINK_OPEN);
            }
        }
        ChatTemplateStyle::Kimi => {
            out.push_str(KIMI_ASSISTANT_START);
            if supports_thinking && thinking == ThinkingOption::On {
                out.push_str(EXT_THINK_OPEN);
            }
        }
        ChatTemplateStyle::GigaChat4 => {
            out.push_str(GIGACHAT4_ASSISTANT_START);
            if supports_thinking && thinking == ThinkingOption::On {
                out.push_str(GIGACHAT4_THINK_OPEN);
            } else {
                out.push_str(GIGACHAT4_THINK_EMPTY_SEP);
            }
        }
        _ => {}
    }
}

/// Strongly-typed rendering options for extended chat template dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtendedRenderOptions {
    /// Dialect style (`Gemma2`, `Glm4`, `Phi3`, `Phi4`, `Kimi`).
    pub style: ChatTemplateStyle,
    /// Tool call serialization wire format.
    pub tool_call_format: ToolCallFormat,
    /// Thinking / reasoning toggle.
    pub thinking: ThinkingOption,
    /// Whether the underlying checkpoint supports `<think>` blocks.
    pub supports_thinking: bool,
    /// Whether to append the assistant generation prompt suffix.
    pub add_generation_prompt: bool,
}

/// Renders a complete conversation with tools and optional generation prompt for an extended dialect.
///
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_extended_with_tools_into(
    opts: ExtendedRenderOptions,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    let start_idx =
        render_extended_header_into(opts.style, opts.tool_call_format, messages, tools, out)?;
    if opts.style == ChatTemplateStyle::GigaChat4 {
        super::gigachat4::render_gigachat4_messages_into(
            opts.tool_call_format,
            opts.thinking,
            messages,
            start_idx,
            out,
        );
    } else {
        for msg in messages.get(start_idx..).unwrap_or(&[]) {
            let raw = msg.text_cow();
            render_extended_turn_into(
                opts.style,
                opts.tool_call_format,
                opts.thinking,
                msg,
                &raw,
                out,
            );
        }
    }
    let skip_gigachat4_gen_prompt = opts.style == ChatTemplateStyle::GigaChat4
        && messages
            .last()
            .is_some_and(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Thinking));
    if opts.add_generation_prompt && !skip_gigachat4_gen_prompt {
        render_extended_generation_prompt(opts.style, opts.thinking, opts.supports_thinking, out);
    }
    Ok(())
}

/// Appends the multimodal turn opening prefix for an extended dialect.
pub fn push_extended_multimodal_prefix(style: ChatTemplateStyle, role: ChatRole, out: &mut String) {
    match (style, role) {
        (ChatTemplateStyle::Gemma2, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(GEMMA2_MODEL_START);
        }
        (ChatTemplateStyle::Gemma2, _) => out.push_str(GEMMA2_USER_START),
        (ChatTemplateStyle::Glm4, ChatRole::System) => out.push_str(GLM4_SYSTEM_START),
        (ChatTemplateStyle::Glm4, ChatRole::User) => out.push_str(GLM4_USER_START),
        (ChatTemplateStyle::Glm4, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(GLM4_ASSISTANT_START);
        }
        (ChatTemplateStyle::Glm4, ChatRole::Tool) => out.push_str(GLM4_OBSERVATION_START),
        (ChatTemplateStyle::Phi3, ChatRole::System) => out.push_str(PHI3_SYSTEM_START),
        (ChatTemplateStyle::Phi3, ChatRole::User) => out.push_str(PHI3_USER_START),
        (ChatTemplateStyle::Phi3, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(PHI3_ASSISTANT_START);
        }
        (ChatTemplateStyle::Phi3, ChatRole::Tool) => out.push_str(PHI3_TOOL_START),
        (ChatTemplateStyle::Phi4, ChatRole::System) => out.push_str(PHI4_SYSTEM_START),
        (ChatTemplateStyle::Phi4, ChatRole::User) => out.push_str(PHI4_USER_START),
        (ChatTemplateStyle::Phi4, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(PHI4_ASSISTANT_START);
        }
        (ChatTemplateStyle::Phi4, ChatRole::Tool) => out.push_str(PHI4_TOOL_START),
        (ChatTemplateStyle::Kimi, ChatRole::System) => out.push_str(KIMI_SYSTEM_START),
        (ChatTemplateStyle::Kimi, ChatRole::User) => out.push_str(KIMI_USER_START),
        (ChatTemplateStyle::Kimi, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(KIMI_ASSISTANT_START);
        }
        (ChatTemplateStyle::Kimi, ChatRole::Tool) => out.push_str(KIMI_TOOL_START),
        (ChatTemplateStyle::GigaChat4, ChatRole::System) => out.push_str(GIGACHAT4_SYSTEM_START),
        (ChatTemplateStyle::GigaChat4, ChatRole::User) => out.push_str(GIGACHAT4_USER_START),
        (ChatTemplateStyle::GigaChat4, ChatRole::Assistant | ChatRole::Thinking) => {
            out.push_str(GIGACHAT4_ASSISTANT_START);
        }
        (ChatTemplateStyle::GigaChat4, ChatRole::Tool) => {
            out.push_str(GIGACHAT4_FUNCTION_RESULT_START);
        }
        _ => {}
    }
}

/// Appends the multimodal turn closing suffix for an extended dialect.
pub fn push_extended_multimodal_suffix(style: ChatTemplateStyle, out: &mut String) {
    match style {
        ChatTemplateStyle::Gemma2 => out.push_str(GEMMA2_TURN_CLOSE_NL),
        ChatTemplateStyle::Phi3 => out.push_str(PHI3_END_NL),
        ChatTemplateStyle::Phi4 => out.push_str(PHI4_IM_END),
        ChatTemplateStyle::Kimi => out.push_str(KIMI_IM_END),
        ChatTemplateStyle::GigaChat4 => out.push_str(GIGACHAT4_MESSAGE_SEP),
        _ => {}
    }
}

/// Renders only the optional leading system message and tool declarations for multimodal plans.
///
/// # Errors
/// Returns an error if tool serialization fails.
pub fn render_extended_system_only_header_into(
    style: ChatTemplateStyle,
    tool_call_format: ToolCallFormat,
    first_sys: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) -> Result<()> {
    let sys_msg = first_sys.filter(|m| m.role == ChatRole::System);
    if style == ChatTemplateStyle::GigaChat4 {
        super::gigachat4::render_gigachat4_header_into(sys_msg, tools, out);
        return Ok(());
    }
    let sys_body = format_system_and_tools_body(tool_call_format, sys_msg, tools)?;
    push_extended_system_block_into(style, sys_body.as_deref(), out);
    Ok(())
}

const CHATML_IM_START_MARKER: &str = "<|im_start|>";
const CHATML_THINK_TAG: &str = "<think>";
const QWEN3_CODER_FUNCTION_TAG: &str = "<function=";
const DEEPSEEK_TOOL_CALLS_BEGIN_MARKER: &str = "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>";
const DEEPSEEK_USER_MARKER: &str = "<\u{ff5c}User\u{ff5c}>";
const MINISTRAL_TOOL_CALLS_MARKER: &str = "[TOOL_CALLS]";
const MINISTRAL_INST_OPEN: &str = "[INST]";
const HARMONY_CHANNEL_MARKER: &str = "<|channel|>";
const HARMONY_MESSAGE_MARKER: &str = "<|message|>";

/// Classify a Jinja or Ollama template string into a [`ChatTemplateStyle`] by its role markers.
#[must_use]
pub fn classify_template_markers(template: &str) -> Option<ChatTemplateStyle> {
    if super::inkling2::is_inkling2_template_text(template) {
        return Some(ChatTemplateStyle::Inkling2);
    }
    if super::granite::is_granite_template_text(template) {
        return Some(ChatTemplateStyle::Granite);
    }
    if template.contains(GIGACHAT4_ROLE_SEP_MARKER)
        && template.contains(GIGACHAT4_MESSAGE_SEP_MARKER)
    {
        return Some(ChatTemplateStyle::GigaChat4);
    }
    if template.contains(PHI4_IM_SEP_MARKER) {
        return Some(ChatTemplateStyle::Phi4);
    }
    if template.contains(KIMI_IM_MIDDLE_MARKER) {
        return Some(ChatTemplateStyle::Kimi);
    }
    if template.contains(CHATML_IM_START_MARKER)
        && template.contains(QWEN3_CODER_FUNCTION_TAG)
        && !template.contains(CHATML_THINK_TAG)
    {
        return Some(ChatTemplateStyle::Qwen3Coder);
    }
    if template.contains(CHATML_IM_START_MARKER) {
        return Some(ChatTemplateStyle::ChatMl);
    }
    if template.contains(markers::LLAMA3_START_HEADER)
        && template.contains(markers::LLAMA3_END_HEADER)
    {
        return Some(ChatTemplateStyle::ChatMl);
    }
    if template.contains(markers::GEMMA4_TURN_OPEN) {
        return Some(ChatTemplateStyle::Gemma4);
    }
    if template.contains(GEMMA2_TURN_OPEN) {
        return Some(ChatTemplateStyle::Gemma2);
    }
    if template.contains(GLM4_GMASK_MARKER) && template.contains(GLM4_SOP_MARKER) {
        return Some(ChatTemplateStyle::Glm4);
    }
    if template.contains(HARMONY_CHANNEL_MARKER) && template.contains(HARMONY_MESSAGE_MARKER) {
        return Some(ChatTemplateStyle::Harmony);
    }
    if template.contains(PHI3_USER_MARKER) && template.contains(PHI3_END_MARKER) {
        return Some(ChatTemplateStyle::Phi3);
    }
    if template.contains(DEEPSEEK_TOOL_CALLS_BEGIN_MARKER)
        || template.contains(DEEPSEEK_USER_MARKER)
    {
        return Some(ChatTemplateStyle::DeepSeek3);
    }
    if template.contains(MINISTRAL_TOOL_CALLS_MARKER) || template.contains(MINISTRAL_INST_OPEN) {
        return Some(ChatTemplateStyle::Ministral);
    }
    if template.contains(markers::ROLE_START) && template.contains(markers::ROLE_BLOCK_END) {
        return Some(ChatTemplateStyle::Bailing);
    }
    None
}

/// Renders a single Bailing turn into `rendered_turn` for `md-tmpl` context construction.
pub(crate) fn render_bailing_turn_for_md_tmpl(
    style: ChatTemplateStyle,
    msg: &ChatMessage,
    body_text: &str,
    next_msg: Option<&ChatMessage>,
    in_tool_run: &mut bool,
    rendered_turn: &mut String,
) {
    super::push_multimodal_msg_prefix(style, msg.role, in_tool_run, rendered_turn);
    let mut already_emitted_body = false;
    if msg.role == ChatRole::Assistant {
        if let Some(ref r) = msg.reasoning_content {
            let clean_r = markers::sanitize_role_delimiters(ChatRole::Thinking, r.trim());
            rendered_turn.push_str(markers::THINK_START);
            rendered_turn.push_str(&clean_r);
            rendered_turn.push_str(markers::THINK_END);
        } else if msg.text_cow().contains("</think>") {
            let text = msg.text_cow();
            let (think, body) = markers::extract_thinking(&text);
            let clean_think = md_tmpl_core::sanitize_tokens_str(think.trim());
            rendered_turn.push_str(markers::THINK_START);
            rendered_turn.push_str(&clean_think);
            rendered_turn.push_str(markers::THINK_END);
            let body_clean =
                markers::sanitize_role_delimiters(msg.role, body.trim_start_matches('\n'));
            rendered_turn.push_str(&markers::escape_stray_think_tags(&body_clean));
            already_emitted_body = true;
        } else {
            rendered_turn.push_str(markers::THINK_EMPTY);
        }
    }
    if !already_emitted_body {
        let clean_body = markers::sanitize_role_delimiters(msg.role, body_text);
        if msg.role == ChatRole::Assistant {
            rendered_turn.push_str(&markers::escape_stray_think_tags(&clean_body));
        } else {
            rendered_turn.push_str(&clean_body);
        }
    }
    if let Some(ref calls) = msg.tool_calls
        && !calls.iter().any(|c| body_text.contains(&c.name))
    {
        for call in calls {
            let formatted_call =
                crate::chat_template::format_tool_call(&call.name, &call.arguments);
            rendered_turn.push_str(&markers::strip_invisible_str(&formatted_call));
        }
    }
    super::push_multimodal_msg_suffix(
        style,
        msg.role,
        next_msg.is_some_and(|next| next.role == ChatRole::Tool),
        in_tool_run,
        rendered_turn,
    );
}

/// Renders a single `ChatML` / Qwen3-Coder turn into `rendered_turn` for `md-tmpl` context construction.
pub(crate) fn render_chatml_turn_for_md_tmpl(
    style: ChatTemplateStyle,
    tool_call_format: ToolCallFormat,
    msg: &ChatMessage,
    body_text: &str,
    next_msg: Option<&ChatMessage>,
    in_tool_run: &mut bool,
    rendered_turn: &mut String,
) {
    super::push_multimodal_msg_prefix(style, msg.role, in_tool_run, rendered_turn);
    let clean_body = markers::sanitize_role_delimiters(msg.role, body_text);
    rendered_turn.push_str(&clean_body);
    if let Some(ref calls) = msg.tool_calls
        && !calls.iter().any(|c| clean_body.contains(&c.name))
    {
        for call in calls {
            rendered_turn.push('\n');
            let mut call_buf = String::new();
            tool_call_format.format_call_into(&call.name, &call.arguments, &mut call_buf);
            rendered_turn.push_str(&markers::strip_invisible_str(&call_buf));
        }
    }
    super::push_multimodal_msg_suffix(
        style,
        msg.role,
        next_msg.is_some_and(|next| next.role == ChatRole::Tool),
        in_tool_run,
        rendered_turn,
    );
}

/// Renders a single Gemma 4 turn into `rendered_turn` for `md-tmpl` context construction.
pub(crate) fn render_gemma4_turn_for_md_tmpl(msg: &ChatMessage, rendered_turn: &mut String) {
    let raw_text = msg.text_cow();
    let clean_text = markers::sanitize_role_delimiters(msg.role, raw_text.trim());
    let trimmed = clean_text.trim();
    match msg.role {
        ChatRole::System => {
            rendered_turn.push_str("<|turn>system\n");
            rendered_turn.push_str(trimmed);
            rendered_turn.push_str(markers::GEMMA4_TURN_CLOSE);
        }
        ChatRole::User => {
            rendered_turn.push_str("<|turn>user\n");
            rendered_turn.push_str(trimmed);
            rendered_turn.push_str(markers::GEMMA4_TURN_CLOSE);
        }
        ChatRole::Assistant | ChatRole::Thinking => {
            rendered_turn.push_str("<|turn>model\n");
            rendered_turn.push_str(trimmed);
            rendered_turn.push_str(markers::GEMMA4_TURN_CLOSE);
        }
        ChatRole::Tool => {
            rendered_turn.push_str("<|tool_response>");
            rendered_turn.push_str(trimmed);
            rendered_turn.push_str("<tool_response|>");
        }
    }
}
