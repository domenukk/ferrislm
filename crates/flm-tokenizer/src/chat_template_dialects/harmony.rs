//! `OpenAI` Harmony (`gpt-oss-20b` / `gpt-oss-120b`) chat template dialect and TypeScript tool
//! namespace renderer.
//!
//! Matches the official `gpt-oss` Jinja template (`tokenizer.chat_template`):
//! - Mandatory leading `<|start|>system<|message|>...<|end|>` block with model identity,
//!   knowledge cutoff, `Reasoning: {low|medium|high}`, valid channels line, and optional
//!   commentary tool-routing notice (zero trailing newline between blocks).
//! - Optional `<|start|>developer<|message|>` block carrying `# Instructions` (from leading
//!   `system`/`developer` message) and/or `# Tools\n\n## functions\n\nnamespace functions { ... }`.
//! - User turns `<|start|>user<|message|>{content}<|end|>`.
//! - Prior assistant turns `<|start|>assistant<|channel|>final<|message|>{content}<|end|>` (CoT
//!   dropped on prior completed turns; retained on in-flight tool-call turns when no later final
//!   assistant turn exists).
//! - Tool calls `<|start|>assistant<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}<|call|>`
//!   and tool results `<|start|>functions.{name} to=assistant<|channel|>commentary<|message|>{output}<|end|>`.
//! - Bare generation prompt `<|start|>assistant` so the model emits
//!   `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`.

use std::{fmt, str::FromStr};

use flm_common::Result;
use serde::{Deserialize, Serialize};

use crate::chat_template::{
    ChatMessage, ChatRole, ThinkingOption, ToolCallSpec, ToolSpec, markers,
};

/// Harmony start-of-message control token (`<|start|>`).
pub const HARMONY_START: &str = "<|start|>";
/// Harmony end-of-message control token (`<|end|>` — closes a channel frame, NOT turn stop).
pub const HARMONY_END: &str = "<|end|>";
/// Harmony header-to-body delimiter control token (`<|message|>`).
pub const HARMONY_MESSAGE: &str = "<|message|>";
/// Harmony channel tag control token (`<|channel|>`).
pub const HARMONY_CHANNEL: &str = "<|channel|>";
/// Harmony output-format constraint control token (`<|constrain|>`).
pub const HARMONY_CONSTRAIN: &str = "<|constrain|>";
/// Harmony tool-call handoff stop token (`<|call|>`).
pub const HARMONY_CALL: &str = "<|call|>";
/// Harmony end-of-assistant-turn stop token (`<|return|>`).
pub const HARMONY_RETURN: &str = "<|return|>";
/// Secondary end-of-text stop token (`<|endoftext|>`).
pub const HARMONY_ENDOFTEXT: &str = "<|endoftext|>";

/// Harmony system frame open prefix (`<|start|>system<|message|>`).
pub const HARMONY_SYS_START: &str = "<|start|>system<|message|>";
/// Harmony developer frame open prefix (`<|start|>developer<|message|>`).
pub const HARMONY_DEV_START: &str = "<|start|>developer<|message|>";
/// Harmony user frame open prefix (`<|start|>user<|message|>`).
pub const HARMONY_USER_START: &str = "<|start|>user<|message|>";
/// Harmony generation prompt prefix (`<|start|>assistant`).
pub const HARMONY_ASSIST_GEN_PROMPT: &str = "<|start|>assistant";
/// Harmony assistant `analysis` channel open prefix.
pub const HARMONY_ASSIST_ANALYSIS_START: &str = "<|start|>assistant<|channel|>analysis<|message|>";
/// Harmony assistant `final` channel open prefix.
pub const HARMONY_ASSIST_FINAL_START: &str = "<|start|>assistant<|channel|>final<|message|>";
/// Harmony assistant `commentary` function call prefix (`<|start|>assistant<|channel|>commentary to=functions.`).
pub const HARMONY_ASSIST_TOOL_CALL_PREFIX: &str =
    "<|start|>assistant<|channel|>commentary to=functions.";
/// Harmony assistant `commentary` JSON constraint + message delimiter (` <|constrain|>json<|message|>`).
pub const HARMONY_ASSIST_TOOL_CALL_JSON_DELIM: &str = " <|constrain|>json<|message|>";
/// Harmony tool observation open prefix (`<|start|>functions.`).
pub const HARMONY_TOOL_RESULT_PREFIX: &str = "<|start|>functions.";
/// Harmony tool observation routing suffix (` to=assistant<|channel|>commentary<|message|>`).
pub const HARMONY_TOOL_RESULT_SUFFIX: &str = " to=assistant<|channel|>commentary<|message|>";

/// Default `gpt-oss` model identity line in the Harmony system header.
pub const HARMONY_MODEL_IDENTITY: &str =
    include_str!("../../prompts/harmony_model_identity.tmpl.md").trim_ascii();
/// Official `gpt-oss` knowledge cutoff line in the Harmony system header.
pub const HARMONY_KNOWLEDGE_CUTOFF: &str = "Knowledge cutoff: 2024-06";
/// Official `gpt-oss` valid channels declaration line in the Harmony system header.
pub const HARMONY_VALID_CHANNELS_LINE: &str =
    "# Valid channels: analysis, commentary, final. Channel must be included for every message.";
/// Official `gpt-oss` tool channel routing notice appended when `tools` is non-empty.
pub const HARMONY_TOOLS_COMMENTARY_LINE: &str =
    "\nCalls to these tools must go to the commentary channel: 'functions'.";

const HARMONY_REASONING_PREFIX: &str = "Reasoning: ";
const HARMONY_INSTRUCTIONS_HEADER: &str = "# Instructions\n\n";
const HARMONY_TOOLS_HEADER: &str = "# Tools\n\n";
const HARMONY_FUNCTIONS_NS_NAME: &str = "functions";
const HARMONY_DEFAULT_TOOL_NAME: &str = "tool";
const HARMONY_BLOCK_SEP: &str = "\n\n";
const HARMONY_MAX_INLINE_ARRAY_TYPE_LEN: usize = 50;

const EFFORT_LOW: &str = "low";
const EFFORT_MEDIUM: &str = "medium";
const EFFORT_HIGH: &str = "high";

const SCHEMA_KEY_TYPE: &str = "type";
const SCHEMA_KEY_ITEMS: &str = "items";
const SCHEMA_KEY_NULLABLE: &str = "nullable";
const SCHEMA_KEY_ONE_OF: &str = "oneOf";
const SCHEMA_KEY_ENUM: &str = "enum";
const SCHEMA_KEY_PROPERTIES: &str = "properties";
const SCHEMA_KEY_REQUIRED: &str = "required";
const SCHEMA_KEY_DESCRIPTION: &str = "description";
const SCHEMA_KEY_DEFAULT: &str = "default";

const SCHEMA_TYPE_ARRAY: &str = "array";
const SCHEMA_TYPE_STRING: &str = "string";
const SCHEMA_TYPE_NUMBER: &str = "number";
const SCHEMA_TYPE_INTEGER: &str = "integer";
const SCHEMA_TYPE_BOOLEAN: &str = "boolean";
const SCHEMA_TYPE_OBJECT: &str = "object";

const TS_TYPE_ANY: &str = "any";
const TS_TYPE_ANY_ARRAY: &str = "any[]";
const TS_TYPE_STRING: &str = "string";
const TS_TYPE_STRING_ARRAY: &str = "string[]";
const TS_TYPE_NUMBER: &str = "number";
const TS_TYPE_NUMBER_ARRAY: &str = "number[]";
const TS_TYPE_BOOLEAN: &str = "boolean";
const TS_TYPE_BOOLEAN_ARRAY: &str = "boolean[]";
const TS_TYPE_OBJECT: &str = "object";
const TS_NULLABLE_SUFFIX: &str = " | null";
const TS_UNION_SEP: &str = " | ";
const TS_DUPLICATE_OBJECT_UNION: &str = "object | object";
const EMPTY_JSON_OBJ: &str = "{}";

/// Strongly-typed reasoning effort level for the `OpenAI` Harmony (`gpt-oss`) template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HarmonyReasoningEffort {
    /// Minimal/low reasoning effort (`Reasoning: low`, also used when `enable_thinking: false`).
    Low,
    /// Default balanced reasoning effort (`Reasoning: medium`).
    #[default]
    Medium,
    /// Extended reasoning effort (`Reasoning: high`).
    High,
}

impl HarmonyReasoningEffort {
    /// Canonical lowercase wire string emitted in `Reasoning: <effort>`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => EFFORT_LOW,
            Self::Medium => EFFORT_MEDIUM,
            Self::High => EFFORT_HIGH,
        }
    }

    /// Maps a [`ThinkingOption`] to the corresponding Harmony reasoning effort
    /// (`Off` -> `Low`, `On` -> `Medium`).
    #[must_use]
    pub const fn from_thinking(thinking: ThinkingOption) -> Self {
        match thinking {
            ThinkingOption::Off => Self::Low,
            ThinkingOption::On => Self::Medium,
        }
    }

    /// Parses an `OpenAI`-compatible reasoning effort token (`"none"|"minimal"|"low"|"medium"|"high"|"max"`).
    #[must_use]
    pub fn parse_lossy(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "minimal" | "none" | "off" | "disabled" | "false" => Some(Self::Low),
            "medium" | "default" | "true" => Some(Self::Medium),
            "high" | "max" => Some(Self::High),
            _ => None,
        }
    }
}

impl fmt::Display for HarmonyReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HarmonyReasoningEffort {
    type Err = flm_common::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_lossy(s).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "Invalid Harmony reasoning_effort '{s}': expected 'low', 'medium', or 'high'"
            ))
        })
    }
}

fn push_sanitized(raw: &str, out: &mut String) {
    out.push_str(&markers::sanitize_serialized_tool_spec(raw));
}

fn render_typescript_type_into(param_spec: &serde_json::Value, out: &mut String) {
    let Some(map) = param_spec.as_object() else {
        out.push_str(TS_TYPE_ANY);
        return;
    };
    let is_nullable = map
        .get(SCHEMA_KEY_NULLABLE)
        .and_then(serde_json::Value::as_bool)
        == Some(true);

    if let Some(serde_json::Value::Array(type_arr)) = map.get(SCHEMA_KEY_TYPE)
        && !type_arr.is_empty()
    {
        for (idx, item) in type_arr.iter().enumerate() {
            if idx > 0 {
                out.push_str(TS_UNION_SEP);
            }
            if let Some(s) = item.as_str() {
                push_sanitized(s, out);
            } else {
                out.push_str(TS_TYPE_ANY);
            }
        }
        return;
    }

    if let Some(serde_json::Value::Array(variants)) = map.get(SCHEMA_KEY_ONE_OF)
        && !variants.is_empty()
    {
        let has_object_variant = variants.iter().any(|v| {
            v.get(SCHEMA_KEY_TYPE).and_then(serde_json::Value::as_str) == Some(SCHEMA_TYPE_OBJECT)
        });
        if has_object_variant && variants.len() > 1 {
            out.push_str(TS_TYPE_ANY);
            return;
        }
        for (idx, variant) in variants.iter().enumerate() {
            render_typescript_type_into(variant, out);
            if let Some(desc) = variant
                .get(SCHEMA_KEY_DESCRIPTION)
                .and_then(serde_json::Value::as_str)
                && !desc.is_empty()
            {
                out.push_str("// ");
                push_sanitized(desc, out);
            }
            if let Some(def) = variant.get(SCHEMA_KEY_DEFAULT) {
                out.push_str("// default: ");
                push_sanitized(&serialize_json_compact(def), out);
            }
            if idx + 1 < variants.len() {
                out.push_str(TS_UNION_SEP);
            }
        }
        return;
    }

    match map.get(SCHEMA_KEY_TYPE).and_then(serde_json::Value::as_str) {
        Some(SCHEMA_TYPE_ARRAY) => {
            if let Some(items) = map.get(SCHEMA_KEY_ITEMS) {
                match items
                    .get(SCHEMA_KEY_TYPE)
                    .and_then(serde_json::Value::as_str)
                {
                    Some(SCHEMA_TYPE_STRING) => out.push_str(TS_TYPE_STRING_ARRAY),
                    Some(SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER) => {
                        out.push_str(TS_TYPE_NUMBER_ARRAY);
                    }
                    Some(SCHEMA_TYPE_BOOLEAN) => out.push_str(TS_TYPE_BOOLEAN_ARRAY),
                    _ => {
                        let mut inner = String::new();
                        render_typescript_type_into(items, &mut inner);
                        if inner == TS_DUPLICATE_OBJECT_UNION
                            || inner.len() > HARMONY_MAX_INLINE_ARRAY_TYPE_LEN
                        {
                            out.push_str(TS_TYPE_ANY_ARRAY);
                        } else {
                            out.push_str(&inner);
                            out.push_str("[]");
                        }
                    }
                }
            } else {
                out.push_str(TS_TYPE_ANY_ARRAY);
            }
            if is_nullable {
                out.push_str(TS_NULLABLE_SUFFIX);
            }
        }
        Some(SCHEMA_TYPE_STRING) => {
            if let Some(serde_json::Value::Array(enums)) = map.get(SCHEMA_KEY_ENUM)
                && !enums.is_empty()
            {
                for (idx, item) in enums.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(TS_UNION_SEP);
                    }
                    out.push('"');
                    if let Some(s) = item.as_str() {
                        push_sanitized(s, out);
                    } else {
                        push_sanitized(&item.to_string(), out);
                    }
                    out.push('"');
                }
            } else {
                out.push_str(TS_TYPE_STRING);
                if is_nullable {
                    out.push_str(TS_NULLABLE_SUFFIX);
                }
            }
        }
        Some(SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER) => out.push_str(TS_TYPE_NUMBER),
        Some(SCHEMA_TYPE_BOOLEAN) => out.push_str(TS_TYPE_BOOLEAN),
        Some(SCHEMA_TYPE_OBJECT) => {
            if let Some(serde_json::Value::Object(props)) = map.get(SCHEMA_KEY_PROPERTIES)
                && !props.is_empty()
            {
                let required = collect_required_names(map);
                out.push_str("{\n");
                for (idx, (prop_name, prop_spec)) in props.iter().enumerate() {
                    push_sanitized(prop_name, out);
                    if !required.iter().any(|r| r == prop_name) {
                        out.push('?');
                    }
                    out.push_str(": ");
                    render_typescript_type_into(prop_spec, out);
                    if idx + 1 < props.len() {
                        out.push_str(", ");
                    }
                }
                out.push('}');
            } else {
                out.push_str(TS_TYPE_OBJECT);
            }
        }
        _ => out.push_str(TS_TYPE_ANY),
    }
}

fn collect_required_names(map: &serde_json::Map<String, serde_json::Value>) -> Vec<&str> {
    match map
        .get(SCHEMA_KEY_REQUIRED)
        .and_then(serde_json::Value::as_array)
    {
        Some(arr) => arr.iter().filter_map(serde_json::Value::as_str).collect(),
        None => Vec::new(),
    }
}

fn serialize_json_compact(val: &serde_json::Value) -> String {
    match serde_json::to_string(val) {
        Ok(encoded) => encoded,
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing Harmony JSON value");
            EMPTY_JSON_OBJ.to_owned()
        }
    }
}

/// Renders the TypeScript `namespace functions { ... }` block matching `gpt-oss`'s official Jinja template.
pub fn render_harmony_tool_namespace_into(tools: &[ToolSpec], out: &mut String) {
    out.push_str("## ");
    out.push_str(HARMONY_FUNCTIONS_NS_NAME);
    out.push_str(HARMONY_BLOCK_SEP);
    out.push_str("namespace ");
    out.push_str(HARMONY_FUNCTIONS_NS_NAME);
    out.push_str(" {\n\n");

    for tool in tools {
        out.push_str("// ");
        push_sanitized(&tool.description, out);
        out.push('\n');
        out.push_str("type ");
        push_sanitized(&tool.name, out);
        out.push_str(" = ");

        let props_opt = tool
            .parameters
            .get(SCHEMA_KEY_PROPERTIES)
            .and_then(serde_json::Value::as_object)
            .filter(|props| !props.is_empty());

        if let Some(props) = props_opt {
            let required = tool
                .parameters
                .as_object()
                .map_or_else(Vec::new, collect_required_names);
            out.push_str("(_: {\n");
            for (param_name, param_spec) in props {
                if let Some(desc) = param_spec
                    .get(SCHEMA_KEY_DESCRIPTION)
                    .and_then(serde_json::Value::as_str)
                    && !desc.is_empty()
                {
                    out.push_str("// ");
                    push_sanitized(desc, out);
                    out.push('\n');
                }
                push_sanitized(param_name, out);
                if !required.iter().any(|r| r == param_name) {
                    out.push('?');
                }
                out.push_str(": ");
                render_typescript_type_into(param_spec, out);
                if let Some(def) = param_spec.get(SCHEMA_KEY_DEFAULT) {
                    let has_enum = param_spec
                        .get(SCHEMA_KEY_ENUM)
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                    let has_one_of = param_spec
                        .get(SCHEMA_KEY_ONE_OF)
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                    if has_enum {
                        out.push_str(", // default: ");
                        if let Some(s) = def.as_str() {
                            push_sanitized(s, out);
                        } else {
                            push_sanitized(&serialize_json_compact(def), out);
                        }
                    } else if has_one_of {
                        out.push_str("// default: ");
                        if let Some(s) = def.as_str() {
                            push_sanitized(s, out);
                        } else {
                            push_sanitized(&serialize_json_compact(def), out);
                        }
                    } else {
                        out.push_str(", // default: ");
                        push_sanitized(&serialize_json_compact(def), out);
                    }
                }
                out.push_str(",\n");
            }
            out.push_str("}) => any;\n\n");
        } else {
            out.push_str("() => any;\n\n");
        }
    }

    out.push_str("} // namespace ");
    out.push_str(HARMONY_FUNCTIONS_NS_NAME);
}

/// Formats a single Harmony tool-call frame into `out`:
/// `<|start|>assistant<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}<|call|>`.
pub fn format_harmony_tool_call_into(name: &str, arguments: &serde_json::Value, out: &mut String) {
    out.push_str(HARMONY_ASSIST_TOOL_CALL_PREFIX);
    out.push_str(&markers::strip_invisible_str(name));
    out.push_str(HARMONY_ASSIST_TOOL_CALL_JSON_DELIM);
    match arguments {
        serde_json::Value::String(raw) => out.push_str(&markers::strip_invisible_str(raw)),
        other => out.push_str(&markers::strip_invisible_str(&serialize_json_compact(
            other,
        ))),
    }
    out.push_str(HARMONY_CALL);
}

/// Renders the mandatory Harmony `system` block and optional `developer` block (`# Instructions` + `# Tools`).
///
/// # Errors
/// Returns an error if formatting fails (currently infallible; signature matches sibling dialect headers).
pub fn render_harmony_header_with_effort_into(
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    effort: HarmonyReasoningEffort,
    out: &mut String,
) -> Result<()> {
    out.push_str(HARMONY_SYS_START);
    out.push_str(HARMONY_MODEL_IDENTITY);
    out.push('\n');
    out.push_str(HARMONY_KNOWLEDGE_CUTOFF);
    out.push_str(HARMONY_BLOCK_SEP);
    out.push_str(HARMONY_REASONING_PREFIX);
    out.push_str(effort.as_str());
    out.push_str(HARMONY_BLOCK_SEP);
    out.push_str(HARMONY_VALID_CHANNELS_LINE);
    if !tools.is_empty() {
        out.push_str(HARMONY_TOOLS_COMMENTARY_LINE);
    }
    out.push_str(HARMONY_END);

    let dev_instructions = first_msg
        .filter(|m| m.role == ChatRole::System)
        .map(|sys| {
            let raw = sys.text_cow();
            let clean = markers::sanitize_role_delimiters(ChatRole::System, &raw);
            clean.trim().to_owned()
        })
        .filter(|s| !s.is_empty());

    if dev_instructions.is_some() || !tools.is_empty() {
        out.push_str(HARMONY_DEV_START);
        if let Some(ref instr) = dev_instructions {
            out.push_str(HARMONY_INSTRUCTIONS_HEADER);
            out.push_str(instr);
        }
        if !tools.is_empty() {
            if dev_instructions.is_some() {
                out.push_str(HARMONY_BLOCK_SEP);
            }
            out.push_str(HARMONY_TOOLS_HEADER);
            render_harmony_tool_namespace_into(tools, out);
        }
        out.push_str(HARMONY_END);
    }
    Ok(())
}

/// Renders the Harmony header using [`ThinkingOption`] (`Off` -> `low`, `On` -> `medium`).
///
/// # Errors
/// Propagates errors from [`render_harmony_header_with_effort_into`].
pub fn render_harmony_header_into(
    first_msg: Option<&ChatMessage>,
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    out: &mut String,
) -> Result<()> {
    render_harmony_header_with_effort_into(
        first_msg,
        tools,
        HarmonyReasoningEffort::from_thinking(thinking),
        out,
    )
}

fn has_later_final_assistant_message(messages: &[ChatMessage], current_idx: usize) -> bool {
    let next_start = current_idx.saturating_add(1);
    messages
        .get(next_start..)
        .unwrap_or(&[])
        .iter()
        .any(|m| m.role == ChatRole::Assistant && m.tool_calls.as_ref().is_none_or(Vec::is_empty))
}

fn resolve_tool_name_for_message<'a>(
    msg: &ChatMessage,
    last_calls: &'a [ToolCallSpec],
    last_tool_name: Option<&'a str>,
) -> &'a str {
    if let Some(ref call_id) = msg.tool_call_id
        && let Some(matched) = last_calls
            .iter()
            .find(|c| c.id.as_deref() == Some(call_id.as_str()))
    {
        return matched.name.as_str();
    }
    last_tool_name.unwrap_or(HARMONY_DEFAULT_TOOL_NAME)
}

fn render_harmony_message_at_index_into(
    messages: &[ChatMessage],
    idx: usize,
    add_generation_prompt: bool,
    last_calls: &mut Vec<ToolCallSpec>,
    last_tool_name: &mut Option<String>,
    out: &mut String,
) {
    let Some(msg) = messages.get(idx) else {
        return;
    };
    let raw = msg.text_cow();
    let clean = markers::sanitize_role_delimiters(msg.role, &raw);
    let trimmed = clean.trim();
    let is_last = idx.saturating_add(1) == messages.len();

    match msg.role {
        ChatRole::System => {
            if !trimmed.is_empty() {
                out.push_str(HARMONY_DEV_START);
                out.push_str(HARMONY_INSTRUCTIONS_HEADER);
                out.push_str(trimmed);
                out.push_str(HARMONY_END);
            }
        }
        ChatRole::User => {
            out.push_str(HARMONY_USER_START);
            out.push_str(trimmed);
            out.push_str(HARMONY_END);
        }
        ChatRole::Assistant => {
            if let Some(ref calls) = msg.tool_calls
                && !calls.is_empty()
            {
                let future_final = has_later_final_assistant_message(messages, idx);
                if !future_final {
                    if let Some(ref reasoning) = msg.reasoning_content {
                        let clean_r =
                            markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning.trim());
                        let r_trimmed = clean_r.trim();
                        if !r_trimmed.is_empty() {
                            out.push_str(HARMONY_ASSIST_ANALYSIS_START);
                            out.push_str(r_trimmed);
                            out.push_str(HARMONY_END);
                        }
                    } else if !trimmed.is_empty() && !trimmed.starts_with(markers::TOOL_CALL_START)
                    {
                        out.push_str(HARMONY_ASSIST_ANALYSIS_START);
                        out.push_str(trimmed);
                        out.push_str(HARMONY_END);
                    }
                }
                for call in calls {
                    format_harmony_tool_call_into(&call.name, &call.arguments, out);
                    *last_tool_name = Some(call.name.clone());
                }
                last_calls.clone_from(calls);
                return;
            }
            if is_last
                && !add_generation_prompt
                && let Some(ref reasoning) = msg.reasoning_content
            {
                let clean_r =
                    markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning.trim());
                let r_trimmed = clean_r.trim();
                if !r_trimmed.is_empty() {
                    out.push_str(HARMONY_ASSIST_ANALYSIS_START);
                    out.push_str(r_trimmed);
                    out.push_str(HARMONY_END);
                }
            }
            out.push_str(HARMONY_ASSIST_FINAL_START);
            out.push_str(trimmed);
            out.push_str(HARMONY_END);
            last_calls.clear();
            *last_tool_name = None;
        }
        ChatRole::Thinking => {
            out.push_str(HARMONY_ASSIST_ANALYSIS_START);
            out.push_str(trimmed);
            out.push_str(HARMONY_END);
        }
        ChatRole::Tool => {
            let tool_name =
                resolve_tool_name_for_message(msg, last_calls, last_tool_name.as_deref());
            out.push_str(HARMONY_TOOL_RESULT_PREFIX);
            out.push_str(&markers::strip_invisible_str(tool_name));
            out.push_str(HARMONY_TOOL_RESULT_SUFFIX);
            out.push_str(trimmed);
            out.push_str(HARMONY_END);
        }
    }
}

/// Renders a single standalone Harmony turn (when conversation history context is unavailable).
pub fn render_harmony_turn_into(msg: &ChatMessage, body_text: &str, out: &mut String) {
    let mut single = msg.clone();
    single.content = vec![crate::chat_template::ContentPart::Text(
        body_text.to_owned(),
    )];
    let slice = [single];
    let mut last_calls = Vec::new();
    let mut last_tool_name = None;
    render_harmony_message_at_index_into(
        &slice,
        0,
        true,
        &mut last_calls,
        &mut last_tool_name,
        out,
    );
}

/// Renders the Harmony turn at `idx` with full conversation context (for `md-tmpl` parity).
#[must_use]
pub fn render_harmony_indexed_turn_for_md_tmpl(
    messages: &[ChatMessage],
    start_idx: usize,
    idx: usize,
    add_generation_prompt: bool,
) -> String {
    let mut last_calls = Vec::new();
    let mut last_tool_name = None;
    for prev_idx in start_idx..idx {
        if let Some(prev) = messages.get(prev_idx)
            && prev.role == ChatRole::Assistant
        {
            if let Some(ref calls) = prev.tool_calls
                && !calls.is_empty()
            {
                last_calls.clone_from(calls);
                last_tool_name = calls.last().map(|c| c.name.clone());
            } else {
                last_calls.clear();
                last_tool_name = None;
            }
        }
    }
    let mut out = String::new();
    render_harmony_message_at_index_into(
        messages,
        idx,
        add_generation_prompt,
        &mut last_calls,
        &mut last_tool_name,
        &mut out,
    );
    out
}

/// Renders a full Harmony (`gpt-oss`) conversation with tools and explicit [`HarmonyReasoningEffort`].
///
/// # Errors
/// Propagates errors from [`render_harmony_header_with_effort_into`].
pub fn render_harmony_with_tools_and_effort_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: HarmonyReasoningEffort,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
    render_harmony_header_with_effort_into(messages.first(), tools, effort, out)?;
    let start_idx = usize::from(first_is_system);
    let mut last_calls = Vec::new();
    let mut last_tool_name = None;
    for idx in start_idx..messages.len() {
        render_harmony_message_at_index_into(
            messages,
            idx,
            add_generation_prompt,
            &mut last_calls,
            &mut last_tool_name,
            out,
        );
    }
    if add_generation_prompt {
        out.push_str(HARMONY_ASSIST_GEN_PROMPT);
    }
    Ok(())
}

/// Renders a full Harmony (`gpt-oss`) conversation deriving effort from [`ThinkingOption`].
///
/// # Errors
/// Propagates errors from [`render_harmony_with_tools_and_effort_into`].
pub fn render_harmony_with_tools_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    thinking: ThinkingOption,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    render_harmony_with_tools_and_effort_into(
        messages,
        tools,
        HarmonyReasoningEffort::from_thinking(thinking),
        add_generation_prompt,
        out,
    )
}
