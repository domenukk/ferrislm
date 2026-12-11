//! `Inkling-2-Mini` (`inkling2_loop`) chat template dialect and JSON tool-calling formatter.
//!
//! Matches `thinkingmachines/Inkling-2-Mini`'s `chat_template.jinja`:
//! - Leading `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>` when tools are
//!   provided (compact sorted-key JSON array).
//! - Thinking effort system message `<|message_system|><|content_text|>Thinking effort level: {0|0.9}<|end_message|>`
//!   emitted immediately before the first non-`system` message (or at the end if all messages are
//!   `system`).
//! - Role headers `<|message_user|>`, `<|message_model|>`, `<|message_system|>`,
//!   `<|message_tool|>{fn_name}` with `<|content_text|>`, `<|content_thinking|>`,
//!   `<|content_image|><|unused_200054|>`, and `<|content_invoke_tool_json|>` bodies closed by
//!   `<|end_message|>`, and assistant turns closed by `<|content_model_end_sampling|>`.
//! - No trailing `<|message_model|>` generation prompt because the model emits its own role/channel
//!   headers on turn start.

use flm_common::{Error, Result};
use serde::Serialize;

use crate::chat_template::{
    ChatMessage, ChatRole, ContentPart, ThinkingOption, ToolCallSpec, ToolSpec, markers,
};

/// `Inkling-2` user role control token (`token_id = 200000`).
pub const INKLING2_MESSAGE_USER: &str = "<|message_user|>";
/// `Inkling-2` model/assistant role control token (`token_id = 200001`).
pub const INKLING2_MESSAGE_MODEL: &str = "<|message_model|>";
/// `Inkling-2` system role control token (`token_id = 200002`).
pub const INKLING2_MESSAGE_SYSTEM: &str = "<|message_system|>";
/// `Inkling-2` tool role control token (`token_id = 200003`).
pub const INKLING2_MESSAGE_TOOL: &str = "<|message_tool|>";
/// `Inkling-2` plain-text content channel token (`token_id = 200004`).
pub const INKLING2_CONTENT_TEXT: &str = "<|content_text|>";
/// `Inkling-2` image content channel token (`token_id = 200005`).
pub const INKLING2_CONTENT_IMAGE: &str = "<|content_image|>";
/// `Inkling-2` end-of-turn / EOS control token (`token_id = 200006`).
pub const INKLING2_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
/// `Inkling-2` thinking/reasoning content channel token (`token_id = 200008`).
pub const INKLING2_CONTENT_THINKING: &str = "<|content_thinking|>";
/// `Inkling-2` intra-turn message boundary token (`token_id = 200010`).
pub const INKLING2_END_MESSAGE: &str = "<|end_message|>";
/// `Inkling-2` tool error content channel token (`token_id = 200022`).
pub const INKLING2_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
/// `Inkling-2` structured XML/tool-declaration channel token (`token_id = 200024`).
pub const INKLING2_CONTENT_XML: &str = "<|content_xml|>";
/// `Inkling-2` JSON tool-invocation content channel token (`token_id = 200049`).
pub const INKLING2_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// `Inkling-2` image placeholder token emitted inside `<|content_image|>` blocks (`token_id = 200054`).
pub const INKLING2_IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
/// `Inkling-2` text tool-invocation content channel token (`token_id = 200057`).
pub const INKLING2_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";

/// `Inkling-2` tool declaration header prefix (`<|message_system|>tool_declare<|content_xml|>`).
pub const INKLING2_TOOL_DECLARE_HEADER: &str = "<|message_system|>tool_declare<|content_xml|>";
/// `Inkling-2` thinking-effort system message prefix.
pub const INKLING2_THINKING_EFFORT_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: ";

const INKLING2_TOOL_TYPE_FUNCTION: &str = "function";
const INKLING2_EFFORT_NONE_LABEL: &str = "none";
const INKLING2_EFFORT_MINIMAL_LABEL: &str = "minimal";
const INKLING2_EFFORT_LOW_LABEL: &str = "low";
const INKLING2_EFFORT_MEDIUM_LABEL: &str = "medium";
const INKLING2_EFFORT_HIGH_LABEL: &str = "high";
const INKLING2_EFFORT_XHIGH_LABEL: &str = "xhigh";
const INKLING2_EFFORT_MAX_LABEL: &str = "max";
const INKLING2_EFFORT_NONE_WIRE: &str = "0";
const INKLING2_EFFORT_MINIMAL_WIRE: &str = "0.1";
const INKLING2_EFFORT_LOW_WIRE: &str = "0.2";
const INKLING2_EFFORT_MEDIUM_WIRE: &str = "0.7";
const INKLING2_EFFORT_HIGH_WIRE: &str = "0.9";
const INKLING2_EFFORT_XHIGH_WIRE: &str = "0.99";

/// Explicit reasoning effort level supported by `Inkling-2-Mini`'s `chat_template.jinja`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inkling2ReasoningEffort {
    /// Disabled thinking (`"none"` -> `0`).
    None,
    /// Minimal thinking budget (`"minimal"` -> `0.1`).
    Minimal,
    /// Low thinking budget (`"low"` -> `0.2`).
    Low,
    /// Medium thinking budget (`"medium"` -> `0.7`).
    Medium,
    /// High / default thinking budget (`"high"` -> `0.9`).
    High,
    /// Maximum thinking budget (`"xhigh"` / `"max"` -> `0.99`).
    XHigh,
}

impl Inkling2ReasoningEffort {
    /// Maps a binary [`ThinkingOption`] (`Off` -> `None`/`0`, `On` -> `High`/`0.9`).
    #[must_use]
    pub const fn from_thinking_option(thinking: ThinkingOption) -> Self {
        match thinking {
            ThinkingOption::Off => Self::None,
            ThinkingOption::On => Self::High,
        }
    }

    /// Parses a named effort string (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `label` is not a recognized `Inkling-2` effort level.
    pub fn from_label(label: &str) -> Result<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            INKLING2_EFFORT_NONE_LABEL => Ok(Self::None),
            INKLING2_EFFORT_MINIMAL_LABEL => Ok(Self::Minimal),
            INKLING2_EFFORT_LOW_LABEL => Ok(Self::Low),
            INKLING2_EFFORT_MEDIUM_LABEL => Ok(Self::Medium),
            INKLING2_EFFORT_HIGH_LABEL => Ok(Self::High),
            INKLING2_EFFORT_XHIGH_LABEL | INKLING2_EFFORT_MAX_LABEL => Ok(Self::XHigh),
            unknown => Err(Error::Config(format!(
                "Unknown Inkling-2 reasoning_effort: '{unknown}'"
            ))),
        }
    }

    /// Wire representation emitted after `"Thinking effort level: "`.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::None => INKLING2_EFFORT_NONE_WIRE,
            Self::Minimal => INKLING2_EFFORT_MINIMAL_WIRE,
            Self::Low => INKLING2_EFFORT_LOW_WIRE,
            Self::Medium => INKLING2_EFFORT_MEDIUM_WIRE,
            Self::High => INKLING2_EFFORT_HIGH_WIRE,
            Self::XHigh => INKLING2_EFFORT_XHIGH_WIRE,
        }
    }
}

/// Canonical sorted-key wire schema (`description`, `name`, `parameters`, `type`) emitted inside
/// `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`.
#[derive(Serialize)]
struct Inkling2ToolDeclWire<'a> {
    description: &'a str,
    name: &'a str,
    parameters: serde_json::Value,
    #[serde(rename = "type")]
    tool_type: &'static str,
}

/// Canonical wire payload emitted inside `<|content_invoke_tool_json|>...<|end_message|>`.
///
/// Field declaration order (`name` then `args`) matches `chat_template.jinja` verbatim.
#[derive(Serialize)]
struct Inkling2InvokeToolWire<'a> {
    name: &'a str,
    args: serde_json::Value,
}

fn canonicalize_json_keys(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                let prev = out.insert(k.clone(), canonicalize_json_keys(v));
                debug_assert!(prev.is_none());
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonicalize_json_keys).collect())
        }
        other => other.clone(),
    }
}

/// Appends the `Inkling-2` thinking-effort system control message into `out`.
pub fn push_inkling2_thinking_effort_into(effort: Inkling2ReasoningEffort, out: &mut String) {
    out.push_str(INKLING2_THINKING_EFFORT_PREFIX);
    out.push_str(effort.as_wire_str());
    out.push_str(INKLING2_END_MESSAGE);
}

/// Appends the optional `Inkling-2` leading tool declaration block into `out`.
///
/// # Errors
/// Returns [`Error::Config`] if JSON serialization of the tool specifications fails.
pub fn render_inkling2_tool_declarations_into(tools: &[ToolSpec], out: &mut String) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        specs.push(Inkling2ToolDeclWire {
            description: tool.description.as_str(),
            name: tool.name.as_str(),
            parameters: canonicalize_json_keys(&tool.parameters),
            tool_type: INKLING2_TOOL_TYPE_FUNCTION,
        });
    }
    let json = serde_json::to_string(&specs).map_err(|err| {
        Error::Config(format!(
            "Failed to serialize Inkling-2 tool declarations: {err}"
        ))
    })?;
    let safe_json = markers::sanitize_serialized_tool_spec(&json);
    out.push_str(INKLING2_TOOL_DECLARE_HEADER);
    out.push_str(&safe_json);
    out.push_str(INKLING2_END_MESSAGE);
    Ok(())
}

/// Formats one `Inkling-2` JSON tool call block into `out`:
/// `<|message_model|>{name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`.
pub fn format_inkling2_tool_call_into(name: &str, arguments: &serde_json::Value, out: &mut String) {
    let clean_name = markers::strip_invisible_str(name);
    let args_obj = match arguments {
        serde_json::Value::Object(_) => canonicalize_json_keys(arguments),
        _ => serde_json::Value::Object(serde_json::Map::new()),
    };
    let wire = Inkling2InvokeToolWire {
        name: clean_name.as_ref(),
        args: args_obj,
    };
    let encoded = match serde_json::to_string(&wire) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!(error = %err, tool = name, "failed serializing Inkling2InvokeToolWire");
            return;
        }
    };
    out.push_str(INKLING2_MESSAGE_MODEL);
    out.push_str(&clean_name);
    out.push_str(INKLING2_CONTENT_INVOKE_TOOL_JSON);
    out.push_str(&encoded);
    out.push_str(INKLING2_END_MESSAGE);
}

fn resolve_tool_function_name<'a>(
    messages: &'a [ChatMessage],
    tool_call_id: Option<&str>,
) -> Option<&'a str> {
    let target_id = tool_call_id.filter(|id| !id.is_empty())?;
    let mut matched: Option<&'a str> = None;
    for prev in messages {
        if prev.role != ChatRole::Assistant {
            continue;
        }
        let Some(ref calls) = prev.tool_calls else {
            continue;
        };
        for tc in calls {
            if tc.id.as_deref() == Some(target_id) && !tc.name.is_empty() {
                matched = Some(tc.name.as_str());
            }
        }
    }
    matched
}

fn render_text_or_media_parts_into(
    role: ChatRole,
    rtok: &str,
    parts: &[ContentPart],
    out: &mut String,
) -> Result<()> {
    if parts.is_empty() {
        out.push_str(rtok);
        out.push_str(INKLING2_CONTENT_TEXT);
        out.push_str(INKLING2_END_MESSAGE);
        return Ok(());
    }
    let has_media = parts.iter().any(|p| !matches!(p, ContentPart::Text(_)));
    if !has_media {
        let mut combined = String::new();
        for part in parts {
            if let ContentPart::Text(t) = part {
                combined.push_str(t);
            }
        }
        let clean = markers::sanitize_role_delimiters(role, &combined);
        out.push_str(rtok);
        out.push_str(INKLING2_CONTENT_TEXT);
        out.push_str(&clean);
        out.push_str(INKLING2_END_MESSAGE);
        return Ok(());
    }
    for part in parts {
        match part {
            ContentPart::Text(t) => {
                let clean = markers::sanitize_role_delimiters(role, t);
                out.push_str(rtok);
                out.push_str(INKLING2_CONTENT_TEXT);
                out.push_str(&clean);
                out.push_str(INKLING2_END_MESSAGE);
            }
            ContentPart::Image(_) => {
                if !matches!(role, ChatRole::User | ChatRole::Tool) {
                    return Err(Error::Config(
                        "Inkling-2 image content is only supported for user and tool messages"
                            .to_owned(),
                    ));
                }
                out.push_str(rtok);
                out.push_str(INKLING2_CONTENT_IMAGE);
                out.push_str(INKLING2_IMAGE_PLACEHOLDER);
                out.push_str(INKLING2_END_MESSAGE);
            }
            ContentPart::Audio(_) => {
                return Err(Error::Config(
                    "Inkling-2 does not accept audio input".to_owned(),
                ));
            }
            ContentPart::Video(_) => {
                return Err(Error::Config(
                    "Inkling-2 does not accept video input in text chat template".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn render_assistant_message_into(msg: &ChatMessage, out: &mut String) {
    let has_reasoning = msg
        .reasoning_content
        .as_deref()
        .is_some_and(|r| !r.is_empty());
    if let Some(ref reasoning) = msg.reasoning_content
        && !reasoning.is_empty()
    {
        let clean_r = markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning);
        out.push_str(INKLING2_MESSAGE_MODEL);
        out.push_str(INKLING2_CONTENT_THINKING);
        out.push_str(&clean_r);
        out.push_str(INKLING2_END_MESSAGE);
    }

    let raw_text = msg.text_cow();
    let clean_text = markers::sanitize_role_delimiters(ChatRole::Assistant, &raw_text);
    let calls: &[ToolCallSpec] = msg.tool_calls.as_deref().unwrap_or(&[]);
    let has_calls = !calls.is_empty();

    if !clean_text.is_empty() || (!has_calls && !has_reasoning) {
        out.push_str(INKLING2_MESSAGE_MODEL);
        out.push_str(INKLING2_CONTENT_TEXT);
        out.push_str(&clean_text);
        out.push_str(INKLING2_END_MESSAGE);
    }

    for tc in calls {
        format_inkling2_tool_call_into(&tc.name, &tc.arguments, out);
    }

    out.push_str(INKLING2_MODEL_END_SAMPLING);
}

/// Renders a single `Inkling-2` message turn into `out`, resolving tool names from `all_messages`.
///
/// # Errors
/// Returns [`Error::Config`] if a message carries an unsupported media attachment (e.g. audio).
pub fn render_inkling2_single_message_into(
    msg: &ChatMessage,
    all_messages: &[ChatMessage],
    out: &mut String,
) -> Result<()> {
    match msg.role {
        ChatRole::System => {
            render_text_or_media_parts_into(
                ChatRole::System,
                INKLING2_MESSAGE_SYSTEM,
                &msg.content,
                out,
            )?;
        }
        ChatRole::User => {
            render_text_or_media_parts_into(
                ChatRole::User,
                INKLING2_MESSAGE_USER,
                &msg.content,
                out,
            )?;
        }
        ChatRole::Tool => {
            let mut rtok = String::from(INKLING2_MESSAGE_TOOL);
            if let Some(fn_name) =
                resolve_tool_function_name(all_messages, msg.tool_call_id.as_deref())
            {
                rtok.push_str(&markers::strip_invisible_str(fn_name));
            }
            render_text_or_media_parts_into(ChatRole::Tool, &rtok, &msg.content, out)?;
        }
        ChatRole::Assistant => {
            render_assistant_message_into(msg, out);
        }
        ChatRole::Thinking => {
            let raw = msg.text_cow();
            let clean = markers::sanitize_role_delimiters(ChatRole::Thinking, &raw);
            out.push_str(INKLING2_MESSAGE_MODEL);
            out.push_str(INKLING2_CONTENT_THINKING);
            out.push_str(&clean);
            out.push_str(INKLING2_END_MESSAGE);
        }
    }
    Ok(())
}

/// Renders a complete `Inkling-2` conversation with explicit [`Inkling2ReasoningEffort`].
///
/// # Errors
/// Returns [`Error::Config`] if tool serialization fails or an unsupported media part is supplied.
pub fn render_inkling2_with_effort_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: Inkling2ReasoningEffort,
    out: &mut String,
) -> Result<()> {
    render_inkling2_tool_declarations_into(tools, out)?;
    let mut effort_emitted = false;
    for msg in messages {
        if !effort_emitted && msg.role != ChatRole::System {
            push_inkling2_thinking_effort_into(effort, out);
            effort_emitted = true;
        }
        render_inkling2_single_message_into(msg, messages, out)?;
    }
    if !effort_emitted {
        push_inkling2_thinking_effort_into(effort, out);
    }
    Ok(())
}

/// Renders a complete `Inkling-2` conversation using [`ThinkingOption`] (`Off -> 0`, `On -> 0.9`).
///
/// # Errors
/// Returns [`Error::Config`] if tool serialization fails or an unsupported media part is supplied.
pub fn render_inkling2_with_tools_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    out: &mut String,
) -> Result<()> {
    render_inkling2_with_effort_into(
        messages,
        tools,
        Inkling2ReasoningEffort::from_thinking_option(thinking),
        out,
    )
}

/// Renders the `system_header` context field for `md-tmpl` (`tool_declare` block, plus trailing
/// effort message only when `messages` is empty).
///
/// # Errors
/// Returns [`Error::Config`] if tool serialization fails.
pub fn render_inkling2_header_for_md_tmpl(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    out: &mut String,
) -> Result<()> {
    render_inkling2_tool_declarations_into(tools, out)?;
    if messages.is_empty() {
        push_inkling2_thinking_effort_into(
            Inkling2ReasoningEffort::from_thinking_option(thinking),
            out,
        );
    }
    Ok(())
}

/// Renders the per-message `rendered` string for `messages[idx]` under `md-tmpl` so `md-tmpl`
/// matches [`render_inkling2_with_tools_into`] byte-for-byte.
#[must_use]
pub fn render_inkling2_indexed_turn_for_md_tmpl(
    thinking: ThinkingOption,
    messages: &[ChatMessage],
    idx: usize,
) -> String {
    let Some(msg) = messages.get(idx) else {
        return String::new();
    };
    let effort = Inkling2ReasoningEffort::from_thinking_option(thinking);
    let first_non_system_idx = messages.iter().position(|m| m.role != ChatRole::System);
    let mut out = String::new();
    if first_non_system_idx == Some(idx) {
        push_inkling2_thinking_effort_into(effort, &mut out);
    }
    if let Err(err) = render_inkling2_single_message_into(msg, messages, &mut out) {
        tracing::warn!(error = %err, idx, "Inkling-2 md-tmpl turn render encountered unsupported part");
    }
    if first_non_system_idx.is_none() && idx.saturating_add(1) == messages.len() {
        push_inkling2_thinking_effort_into(effort, &mut out);
    }
    out
}

/// Returns `true` when `template` contains canonical `Inkling-2` role/control markers.
#[must_use]
pub fn is_inkling2_template_text(template: &str) -> bool {
    template.contains(INKLING2_MODEL_END_SAMPLING)
        || (template.contains(INKLING2_MESSAGE_MODEL)
            && template.contains(INKLING2_CONTENT_THINKING))
}
