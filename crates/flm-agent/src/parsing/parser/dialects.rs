//! Family-specific streaming tool and thinking parser dialects (`L106.A.1`, `L106.B.1`).
//!
//! Implements the 5-state whitespace holdback helpers and dialect parsers for:
//! - [`ParserDialect::Gemma4`] (`<|thought>...<thought|>`, `<|tool_call>call:<name>{...}<tool_call|>`)
//! - [`ParserDialect::Qwen3Coder`] (`<tool_call><function=<name>><parameter=<key>><value></parameter></function></tool_call>`)
//! - [`ParserDialect::DeepSeek3`] (`<｜begin▁of▁thought｜>...<｜end▁of▁thought｜>`, `<｜tool▁calls▁begin｜>...`)
//! - [`ParserDialect::Ministral`] (`[THINK]...[/THINK]`, `[TOOL_CALLS][...]`)
//! - [`FunctionNameMap`] (`mcp.server/tool` <-> `mcp_server_tool`) and longest-prefix tool-name disambiguation.

pub use flm_tokenizer::chat_template::{ParserDialect, ToolSpec};

use crate::{
    parser::{StreamEvent, ToolCallDelta, repair_json},
    types::ToolCallId,
};

/// Gemma 4 opening thought tag.
pub const TAG_GEMMA4_THOUGHT_START: &str = "<|thought>";
/// Gemma 4 opening thought tag with newline.
pub const TAG_GEMMA4_THOUGHT_START_NL: &str = "<|thought\n";
/// Gemma 4 closing thought tag.
pub const TAG_GEMMA4_THOUGHT_END: &str = "<thought|>";
/// Gemma 4 channel opening thought tag (`<|channel>thought`).
pub const TAG_GEMMA4_CHANNEL_THOUGHT_START: &str = "<|channel>thought";
/// Gemma 4 channel opening thought tag with newline (`<|channel>thought\n`).
pub const TAG_GEMMA4_CHANNEL_THOUGHT_START_NL: &str = "<|channel>thought\n";
/// Gemma 4 channel closing thought tag (`<channel|>`).
pub const TAG_GEMMA4_CHANNEL_THOUGHT_END: &str = "<channel|>";
/// Gemma 4 opening tool call tag.
pub const TAG_GEMMA4_TOOL_CALL_START: &str = "<|tool_call>";
/// Gemma 4 closing tool call tag.
pub const TAG_GEMMA4_TOOL_CALL_END: &str = "<tool_call|>";
/// Gemma 4 raw string argument delimiter token (`<|"|>...<|"|>`).
pub const TAG_GEMMA4_STRING_QUOTE: &str = "<|\"|>";

/// `DeepSeek` V3/R1 opening thought tag.
pub const TAG_DEEPSEEK_THOUGHT_START: &str = "<｜begin▁of▁thought｜>";
/// `DeepSeek` V3/R1 closing thought tag.
pub const TAG_DEEPSEEK_THOUGHT_END: &str = "<｜end▁of▁thought｜>";
/// `DeepSeek` V3 opening tool calls block tag.
pub const TAG_DEEPSEEK_TOOL_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
/// `DeepSeek` V3 closing tool calls block tag.
pub const TAG_DEEPSEEK_TOOL_CALLS_END: &str = "<｜tool▁calls▁end｜>";
/// `DeepSeek` V3 single tool call opening tag.
pub const TAG_DEEPSEEK_TOOL_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
/// `DeepSeek` V3 single tool call closing tag.
pub const TAG_DEEPSEEK_TOOL_CALL_END: &str = "<｜tool▁call▁end｜>";
/// `DeepSeek` V3 tool separator tag.
pub const TAG_DEEPSEEK_TOOL_SEP: &str = "<｜tool▁sep｜>";

/// Ministral opening thought tag.
pub const TAG_MINISTRAL_THINK_START: &str = "[THINK]";
/// Ministral closing thought tag.
pub const TAG_MINISTRAL_THINK_END: &str = "[/THINK]";
/// Ministral tool calls tag.
pub const TAG_MINISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";

/// Bailing opening tool code tag.
pub const TAG_TOOL_CODE_START: &str = "<|tool_code_start|>";
/// Bailing closing tool code tag.
pub const TAG_TOOL_CODE_END: &str = "<|tool_code_end|>";
/// Bailing tool item start tag.
pub const TAG_TOOL_START: &str = "<|tool_start|>";
/// Bailing tool assistant response start tag.
pub const TAG_TOOL_ASSISTANTSP_START: &str = "<|tool_assistantsp_start|>";

const SCHEMA_TYPE_STRING: &str = "string";
const SCHEMA_TYPE_BOOLEAN: &str = "boolean";
const SCHEMA_TYPE_INTEGER: &str = "integer";
const SCHEMA_TYPE_NUMBER: &str = "number";
const SCHEMA_TYPE_ARRAY: &str = "array";
const SCHEMA_TYPE_OBJECT: &str = "object";
const SCALAR_TRUE: &str = "true";
const SCALAR_FALSE: &str = "false";
const SCALAR_NULL: &str = "null";
const SCALAR_NONE: &str = "none";
const JSON_ARRAY_OPEN: char = '[';
const JSON_ARRAY_CLOSE: char = ']';
const JSON_STRING_QUOTE: char = '"';
const JSON_STRING_ESCAPE: char = '\\';

/// Registered opening thinking tags across all dialects (`L106.A.1`).
pub const OPENING_THINK_TAGS: &[&str] = &[
    "<think>",
    "<|think|>",
    TAG_GEMMA4_THOUGHT_START,
    TAG_GEMMA4_THOUGHT_START_NL,
    TAG_GEMMA4_CHANNEL_THOUGHT_START_NL,
    TAG_GEMMA4_CHANNEL_THOUGHT_START,
    TAG_MINISTRAL_THINK_START,
    TAG_DEEPSEEK_THOUGHT_START,
];

/// Registered closing thinking tags across all dialects (`L106.A.1`).
pub const CLOSING_THINK_TAGS: &[&str] = &[
    "</think>",
    "<|/think|>",
    TAG_GEMMA4_THOUGHT_END,
    TAG_GEMMA4_CHANNEL_THOUGHT_END,
    TAG_MINISTRAL_THINK_END,
    TAG_DEEPSEEK_THOUGHT_END,
];

/// 5-state thinking whitespace-eating and trailing-holdback state machine (`L106.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingFsmState {
    /// Buffers suffix-prefix overlaps against registered opening tags; transitions to `ThinkingDone`
    /// on any non-whitespace byte that cannot start an opening tag.
    LookingForOpening,
    /// Drops all leading `char::is_whitespace` bytes immediately after the opening tag (or from token 0
    /// when `initial_thinking == true`) before transitioning to `Thinking`.
    ThinkingStartedEatingWhitespace,
    /// Holds `closing_tag_prefix_overlap_len(buf) + trailing_whitespace_len(&buf[..buf.len() - overlap_len])`
    /// and emits the preceding prefix as `StreamEvent::Reasoning`.
    Thinking,
    /// Drops all leading `char::is_whitespace` bytes immediately after the closing tag before entering `ThinkingDone`.
    ThinkingDoneEatingWhitespace,
    /// Emits `StreamEvent::Content` and parses tool calls.
    ThinkingDone,
}

/// Computes the longest suffix of `buf` that is a strict non-empty prefix of any tag in `tags`.
#[must_use]
pub fn tag_prefix_overlap_len(buf: &str, tags: &[&str]) -> usize {
    let mut max_overlap = 0usize;
    for &tag in tags {
        let max_k = buf.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            let start = buf.len().saturating_sub(k);
            if let Some(suffix) = buf.get(start..)
                && tag.starts_with(suffix)
            {
                if k > max_overlap {
                    max_overlap = k;
                }
                break;
            }
        }
    }
    max_overlap
}

/// Computes the longest suffix of `buf` that is a strict prefix of any closing thinking tag (`L106.A.1`).
#[must_use]
pub fn closing_tag_prefix_overlap_len(buf: &str) -> usize {
    tag_prefix_overlap_len(buf, CLOSING_THINK_TAGS)
}

/// Computes the byte length of trailing `char::is_whitespace` characters at the end of `s` (`L106.A.1`).
#[must_use]
pub fn trailing_whitespace_len(s: &str) -> usize {
    let trimmed = s.trim_end_matches(char::is_whitespace);
    s.len().saturating_sub(trimmed.len())
}

/// Bidirectional mapping between external tool names containing non-identifier characters
/// (such as `mcp.server/tool`) and Harmony identifier-safe names (`mcp_server_tool`) (`L106.B.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionNameMap {
    to_harmony_map: std::collections::BTreeMap<String, String>,
    from_harmony_map: std::collections::BTreeMap<String, String>,
}

impl FunctionNameMap {
    /// Creates an empty bidirectional [`FunctionNameMap`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            to_harmony_map: std::collections::BTreeMap::new(),
            from_harmony_map: std::collections::BTreeMap::new(),
        }
    }

    /// Builds a [`FunctionNameMap`] from a list of [`ToolSpec`] definitions.
    #[must_use]
    pub fn from_tools(tools: &[ToolSpec]) -> Self {
        let mut map = Self::new();
        for tool in tools {
            map.register_name(&tool.name);
        }
        map
    }

    /// Sanitizes an arbitrary tool name into a valid Harmony identifier (`[a-zA-Z0-9_]+`).
    #[must_use]
    pub fn sanitize_identifier(original: &str) -> String {
        let mut out = String::with_capacity(original.len());
        for ch in original.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        out
    }

    /// Registers `original` tool name into the bidirectional map.
    pub fn register_name(&mut self, original: &str) {
        let sanitized = Self::sanitize_identifier(original);
        self.to_harmony_map
            .insert(original.to_owned(), sanitized.clone());
        self.from_harmony_map.insert(sanitized, original.to_owned());
    }

    /// Registers `original` and returns its sanitized Harmony identifier.
    pub fn register(&mut self, original: &str) -> String {
        let sanitized = Self::sanitize_identifier(original);
        self.to_harmony_map
            .insert(original.to_owned(), sanitized.clone());
        self.from_harmony_map
            .insert(sanitized.clone(), original.to_owned());
        sanitized
    }

    /// Converts an original tool name to its Harmony identifier.
    #[must_use]
    pub fn to_harmony(&self, original: &str) -> String {
        self.to_harmony_map
            .get(original)
            .cloned()
            .unwrap_or_else(|| Self::sanitize_identifier(original))
    }

    /// Restores the original tool name from a Harmony identifier.
    #[must_use]
    pub fn from_harmony(&self, harmony_name: &str) -> String {
        self.from_harmony_map
            .get(harmony_name)
            .cloned()
            .unwrap_or_else(|| harmony_name.to_owned())
    }
}

/// Returns `true` if `candidate` is a strict prefix of another registered tool name (`L106.B.1`),
/// meaning the parser must wait for a delimiter byte before emitting `candidate`.
#[must_use]
pub fn is_ambiguous_tool_name_prefix(candidate: &str, registered_names: &[String]) -> bool {
    if candidate.is_empty() {
        return false;
    }
    registered_names
        .iter()
        .any(|name| name.as_str() != candidate && name.starts_with(candidate))
}

/// Coalesces adjacent `Content` and `Reasoning` events and merges incremental `ToolCall` deltas
/// into canonical events so differential chunk-size tests can compare `Vec<StreamEvent>` directly.
#[must_use]
pub fn coalesce_stream_events(events: impl IntoIterator<Item = StreamEvent>) -> Vec<StreamEvent> {
    let mut out: Vec<StreamEvent> = Vec::new();
    for ev in events {
        match ev {
            StreamEvent::Content(c) => {
                if c.is_empty() {
                    continue;
                }
                if let Some(StreamEvent::Content(prev)) = out.last_mut() {
                    prev.push_str(&c);
                } else {
                    out.push(StreamEvent::Content(c));
                }
            }
            StreamEvent::Reasoning(r) => {
                if r.is_empty() {
                    continue;
                }
                if let Some(StreamEvent::Reasoning(prev)) = out.last_mut() {
                    prev.push_str(&r);
                } else {
                    out.push(StreamEvent::Reasoning(r));
                }
            }
            StreamEvent::ToolCall(delta) => {
                if let Some(StreamEvent::ToolCall(prev)) = out.last_mut()
                    && prev.index == delta.index
                {
                    if prev.name.is_none() && delta.name.is_some() {
                        prev.name = delta.name;
                    }
                    prev.arguments_delta.push_str(&delta.arguments_delta);
                    if !delta.arguments_buffer.is_empty() {
                        prev.arguments_buffer = delta.arguments_buffer;
                    }
                    prev.is_complete |= delta.is_complete;
                    if delta.parsed_arguments.is_some() {
                        prev.parsed_arguments = delta.parsed_arguments;
                    }
                } else {
                    out.push(StreamEvent::ToolCall(delta));
                }
            }
        }
    }
    out
}

/// Parses a Gemma 4 tool call body: `call:<name>{<k>:<v>, ...}` (`L106.B.1`).
#[must_use]
pub fn parse_gemma4_tool_call_body(raw: &str, index: usize) -> Option<ToolCallDelta> {
    let trimmed = raw.trim();
    let after_call = trimmed
        .strip_prefix("call:")
        .unwrap_or(trimmed)
        .trim_start();
    let brace_pos = after_call.find('{')?;
    let name = after_call.get(..brace_pos)?.trim().to_owned();
    if !crate::parser::json_repair::is_valid_or_namespaced_tool_name(&name) {
        return None;
    }
    let body_with_braces = after_call.get(brace_pos..)?.trim();
    let inner = body_with_braces
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(body_with_braces);

    let parsed_obj = parse_gemma4_kv_map(inner);
    let args_val = serde_json::Value::Object(parsed_obj);
    let args_str = serde_json::to_string(&args_val).unwrap_or_else(|_err| "{}".to_owned());

    Some(ToolCallDelta {
        id: ToolCallId::new(format!("call_{index}")),
        index,
        name: Some(name),
        arguments_delta: args_str.clone(),
        arguments_buffer: args_str,
        is_complete: true,
        parsed_arguments: Some(args_val),
    })
}

fn parse_gemma4_kv_map(inner: &str) -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        let Some(colon_pos) = rest.find(':') else {
            break;
        };
        let raw_key = rest.get(..colon_pos).unwrap_or("").trim();
        let unquoted_gemma_key = raw_key
            .strip_prefix(TAG_GEMMA4_STRING_QUOTE)
            .and_then(|k| k.strip_suffix(TAG_GEMMA4_STRING_QUOTE))
            .unwrap_or(raw_key);
        let key = unquoted_gemma_key
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_owned();
        let after_colon = rest
            .get(colon_pos.saturating_add(1)..)
            .unwrap_or("")
            .trim_start();
        let (val, remainder) = parse_gemma4_value(after_colon);
        if !key.is_empty() {
            map.insert(key, val);
        }
        rest = remainder.trim_start();
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma.trim_start();
        }
    }
    map
}

fn parse_gemma4_array(inner: &str) -> Vec<serde_json::Value> {
    let mut items = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        let (val, remainder) = parse_gemma4_value(rest);
        items.push(val);
        rest = remainder.trim_start();
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma.trim_start();
        } else {
            break;
        }
    }
    items
}

fn find_gemma4_matching_delimiter(s: &str, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_json_str = false;
    let mut in_gemma_str = false;
    let mut escaped = false;
    let mut cursor = 0usize;
    while cursor < s.len() {
        let tail = s.get(cursor..)?;
        if !in_json_str && tail.starts_with(TAG_GEMMA4_STRING_QUOTE) {
            in_gemma_str = !in_gemma_str;
            cursor = cursor.saturating_add(TAG_GEMMA4_STRING_QUOTE.len());
            continue;
        }
        let ch = tail.chars().next()?;
        let ch_len = ch.len_utf8();
        if !in_gemma_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' && in_json_str {
                escaped = true;
            } else if ch == '"' {
                in_json_str = !in_json_str;
            } else if !in_json_str {
                if ch == open_ch {
                    depth = depth.saturating_add(1);
                } else if ch == close_ch {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(cursor);
                    }
                }
            }
        }
        cursor = cursor.saturating_add(ch_len);
    }
    None
}

fn parse_gemma4_value(s: &str) -> (serde_json::Value, &str) {
    const HYBRID_GEMMA4_OPEN: &str = "\"<|\"|>";
    // 0. Native Gemma 4 raw string delimiter `<|"|>...<|"|>` (and hybrid `"<|"|>...<|"|>"`)
    if let Some((after_open, strip_trailing_quote)) = s
        .strip_prefix(TAG_GEMMA4_STRING_QUOTE)
        .map(|rest| (rest, false))
        .or_else(|| s.strip_prefix(HYBRID_GEMMA4_OPEN).map(|rest| (rest, true)))
    {
        if let Some(end_pos) = after_open.find(TAG_GEMMA4_STRING_QUOTE) {
            let content = after_open.get(..end_pos).unwrap_or("");
            let after_close = after_open
                .get(end_pos.saturating_add(TAG_GEMMA4_STRING_QUOTE.len())..)
                .unwrap_or("");
            let rem = if strip_trailing_quote {
                after_close.strip_prefix('"').unwrap_or(after_close)
            } else {
                after_close
            };
            return (serde_json::Value::String(content.to_owned()), rem);
        }
        return (serde_json::Value::String(after_open.to_owned()), "");
    }
    // 1. Triple-quoted string `"""..."""`
    if let Some(after_open) = s.strip_prefix("\"\"\"") {
        if let Some(end_pos) = after_open.find("\"\"\"") {
            let content = after_open.get(..end_pos).unwrap_or("");
            let rem = after_open.get(end_pos.saturating_add(3)..).unwrap_or("");
            return (serde_json::Value::String(content.to_owned()), rem);
        }
        return (serde_json::Value::String(after_open.to_owned()), "");
    }
    // 2. Quoted string `"..."`
    if s.starts_with('"') {
        let mut escaped = false;
        for (idx, ch) in s.char_indices().skip(1) {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                continue;
            }
            if ch == '"' {
                let literal = s.get(..=idx).unwrap_or("\"\"");
                let rem = s.get(idx.saturating_add(1)..).unwrap_or("");
                let val =
                    serde_json::from_str::<serde_json::Value>(literal).unwrap_or_else(|_err| {
                        serde_json::Value::String(literal.trim_matches('"').to_owned())
                    });
                return (val, rem);
            }
        }
        return (
            serde_json::Value::String(s.trim_start_matches('"').to_owned()),
            "",
        );
    }
    // 3. Nested object or array (supports both strict JSON and Gemma 4 `{k:<|"|>v<|"|>}` syntax)
    if s.starts_with('{') || s.starts_with('[') {
        let open_ch = s.chars().next().unwrap_or('{');
        let close_ch = if open_ch == '{' { '}' } else { ']' };
        if let Some(end_idx) = find_gemma4_matching_delimiter(s, open_ch, close_ch) {
            let sub = s.get(..=end_idx).unwrap_or("");
            let rem = s.get(end_idx.saturating_add(1)..).unwrap_or("");
            let val = match serde_json::from_str::<serde_json::Value>(sub) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::trace!(error = %err, "parsing nested Gemma 4 container syntax");
                    let inner = s.get(1..end_idx).unwrap_or("");
                    if open_ch == '{' {
                        serde_json::Value::Object(parse_gemma4_kv_map(inner))
                    } else {
                        serde_json::Value::Array(parse_gemma4_array(inner))
                    }
                }
            };
            return (val, rem);
        }
    }
    // 4. Unquoted scalar up to `,` or end
    let end_pos = s.find(',').unwrap_or(s.len());
    let scalar = s.get(..end_pos).unwrap_or("").trim();
    let rem = s.get(end_pos..).unwrap_or("");
    let val = coerce_unquoted_pythonic_or_json_scalar(scalar);
    (val, rem)
}

fn strip_surrounding_quotes(raw: &str) -> &str {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        raw.get(1..raw.len().saturating_sub(1)).unwrap_or(raw)
    } else {
        raw
    }
}

fn coerce_unquoted_pythonic_or_json_scalar(scalar: &str) -> serde_json::Value {
    if scalar.eq_ignore_ascii_case(SCALAR_TRUE) {
        return serde_json::Value::Bool(true);
    }
    if scalar.eq_ignore_ascii_case(SCALAR_FALSE) {
        return serde_json::Value::Bool(false);
    }
    if scalar.eq_ignore_ascii_case(SCALAR_NULL) || scalar.eq_ignore_ascii_case(SCALAR_NONE) {
        return serde_json::Value::Null;
    }
    match serde_json::from_str::<serde_json::Value>(scalar) {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, "Unquoted scalar parsed as raw string");
            serde_json::Value::String(scalar.to_owned())
        }
    }
}

/// Formats `(key, value)` pairs in emission order as an open (`!is_closing`) or closed (`is_closing`)
/// JSON object string so incremental `arguments_delta` slices concatenate into valid JSON.
#[must_use]
pub fn format_streaming_json_entries(
    entries: &[(String, serde_json::Value)],
    is_closing: bool,
) -> String {
    if entries.is_empty() {
        return if is_closing {
            "{}".to_owned()
        } else {
            String::new()
        };
    }
    let mut out = String::from("{");
    for (idx, (key, val)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&serde_json::Value::String(key.clone()).to_string());
        out.push(':');
        out.push_str(&val.to_string());
    }
    if is_closing {
        out.push('}');
    }
    out
}

/// Parses Qwen3-Coder `<parameter=KEY>VALUE</parameter>` arguments with JSON Schema property type coercion (`L106.B.1`).
#[must_use]
pub fn parse_qwen3_coder_args_with_schema(
    raw: &str,
    func_name: Option<&str>,
    tools: &[ToolSpec],
    default_untyped_to_string: bool,
) -> String {
    parse_qwen3_coder_args_streaming(raw, func_name, tools, default_untyped_to_string, true)
}

/// Incremental streaming variant of [`parse_qwen3_coder_args_with_schema`]: omits the closing `}`
/// while `!is_closing` so concatenated SSE `arguments_delta` slices remain valid JSON.
#[must_use]
pub fn parse_qwen3_coder_args_streaming(
    raw: &str,
    func_name: Option<&str>,
    tools: &[ToolSpec],
    default_untyped_to_string: bool,
    is_closing: bool,
) -> String {
    let prop_types = func_name.and_then(|name| {
        tools
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| t.parameters.get("properties"))
            .and_then(serde_json::Value::as_object)
    });

    let mut entries: Vec<(String, serde_json::Value)> = Vec::new();
    let mut cursor = 0;

    while let Some(p_start_rel) = raw.get(cursor..).and_then(|r| r.find("<parameter=")) {
        let p_start = cursor
            .saturating_add(p_start_rel)
            .saturating_add("<parameter=".len());
        let Some(p_gt_rel) = raw.get(p_start..).and_then(|r| r.find('>')) else {
            break;
        };
        let p_gt = p_start.saturating_add(p_gt_rel);
        let key = raw.get(p_start..p_gt).unwrap_or("").trim().to_owned();

        let v_start = p_gt.saturating_add(1);
        let Some(v_end_rel) = raw.get(v_start..).and_then(|r| r.find("</parameter>")) else {
            break;
        };
        let v_end = v_start.saturating_add(v_end_rel);
        let val_str = raw.get(v_start..v_end).unwrap_or("").trim();

        let schema_type = prop_types
            .and_then(|props| props.get(&key))
            .and_then(|p| p.get("type"))
            .and_then(serde_json::Value::as_str);

        let val = coerce_qwen_parameter_value(val_str, schema_type, default_untyped_to_string);
        entries.push((key, val));
        cursor = v_end.saturating_add("</parameter>".len());
    }

    format_streaming_json_entries(&entries, is_closing)
}

fn coerce_qwen_parameter_value(
    val_str: &str,
    schema_type: Option<&str>,
    default_untyped_to_string: bool,
) -> serde_json::Value {
    let trimmed = val_str.trim();
    match schema_type {
        Some(SCHEMA_TYPE_STRING) => serde_json::Value::String(val_str.to_owned()),
        Some(SCHEMA_TYPE_BOOLEAN) => {
            let unquoted = strip_surrounding_quotes(trimmed).trim();
            if unquoted.eq_ignore_ascii_case(SCALAR_TRUE) {
                serde_json::Value::Bool(true)
            } else if unquoted.eq_ignore_ascii_case(SCALAR_FALSE) {
                serde_json::Value::Bool(false)
            } else {
                serde_json::Value::String(val_str.to_owned())
            }
        }
        Some(SCHEMA_TYPE_INTEGER) => {
            let unquoted = strip_surrounding_quotes(trimmed).trim();
            match serde_json::from_str::<serde_json::Value>(unquoted) {
                Ok(num_val) if num_val.is_i64() || num_val.is_u64() => return num_val,
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, "Unquoted integer probe failed");
                }
            }
            parse_or_repair_qwen_typed_value(val_str)
        }
        Some(SCHEMA_TYPE_NUMBER) => {
            let unquoted = strip_surrounding_quotes(trimmed).trim();
            match serde_json::from_str::<serde_json::Value>(unquoted) {
                Ok(num_val) if num_val.is_number() => return num_val,
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, "Unquoted number probe failed");
                }
            }
            parse_or_repair_qwen_typed_value(val_str)
        }
        Some(SCHEMA_TYPE_ARRAY | SCHEMA_TYPE_OBJECT) => parse_or_repair_qwen_typed_value(val_str),
        None | Some(_) => {
            if default_untyped_to_string {
                serde_json::Value::String(val_str.to_owned())
            } else {
                coerce_unquoted_pythonic_or_json_scalar(trimmed)
            }
        }
    }
}

fn parse_or_repair_qwen_typed_value(val_str: &str) -> serde_json::Value {
    match serde_json::from_str::<serde_json::Value>(val_str) {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, "Qwen typed parameter JSON parse failed; repairing");
            let repaired = repair_json(val_str);
            match serde_json::from_str::<serde_json::Value>(&repaired) {
                Ok(repaired_val) => repaired_val,
                Err(repair_err) => {
                    tracing::trace!(
                        error = %repair_err,
                        "Qwen repaired parameter parse failed; preserving string"
                    );
                    serde_json::Value::String(val_str.to_owned())
                }
            }
        }
    }
}

/// Parses a `DeepSeek` V3 single tool call body (`function<｜tool▁sep｜><name>` followed by a fenced JSON block, `L106.B.1`).
#[must_use]
pub fn parse_deepseek3_tool_call_body(raw: &str, index: usize) -> Option<ToolCallDelta> {
    let trimmed = raw.trim();
    let without_func_prefix = trimmed
        .strip_prefix("function")
        .and_then(|s| s.strip_prefix(TAG_DEEPSEEK_TOOL_SEP))
        .unwrap_or(trimmed);

    let (name, args_part) = if let Some(sep_pos) = without_func_prefix.find(TAG_DEEPSEEK_TOOL_SEP) {
        let n = without_func_prefix.get(..sep_pos)?.trim();
        let a = without_func_prefix
            .get(sep_pos.saturating_add(TAG_DEEPSEEK_TOOL_SEP.len())..)?
            .trim();
        (n, a)
    } else {
        let mut lines = without_func_prefix.lines();
        let first = lines.next()?.trim();
        let rest = without_func_prefix.get(first.len()..).unwrap_or("").trim();
        (first, rest)
    };

    if !crate::parser::json_repair::is_valid_or_namespaced_tool_name(name) {
        return None;
    }

    let after_prefix = args_part
        .strip_prefix("```json")
        .or_else(|| args_part.strip_prefix("```"))
        .unwrap_or(args_part)
        .trim();
    let cleaned_args = after_prefix
        .strip_suffix("```")
        .unwrap_or(after_prefix)
        .trim();

    let (parsed_arguments, canonical_str) = if cleaned_args.is_empty() {
        (
            Some(serde_json::Value::Object(serde_json::Map::new())),
            "{}".to_owned(),
        )
    } else {
        let parse_attempt = match serde_json::from_str::<serde_json::Value>(cleaned_args) {
            Ok(val) => Ok(val),
            Err(initial_err) => {
                tracing::trace!(error = %initial_err, "trying JSON repair on DeepSeek tool arguments");
                let repaired = repair_json(cleaned_args);
                serde_json::from_str::<serde_json::Value>(&repaired)
            }
        };
        match parse_attempt {
            Ok(val) => {
                let s = serde_json::to_string(&val).unwrap_or_else(|ser_err| {
                    tracing::debug!(error = %ser_err, "failed re-serializing repaired DeepSeek JSON arguments");
                    cleaned_args.to_owned()
                });
                (Some(val), s)
            }
            Err(err) => {
                tracing::debug!(error = %err, "DeepSeek tool arguments could not be parsed as JSON");
                (None, cleaned_args.to_owned())
            }
        }
    };

    Some(ToolCallDelta {
        id: ToolCallId::new(format!("call_{index}")),
        index,
        name: Some(name.to_owned()),
        arguments_delta: canonical_str.clone(),
        arguments_buffer: canonical_str,
        is_complete: true,
        parsed_arguments,
    })
}

/// Parses Ministral `[TOOL_CALLS][{"name": "...", "arguments": {...}}]` body (`L106.B.1`).
#[must_use]
pub fn parse_ministral_tool_calls_body(raw: &str, start_index: usize) -> Vec<ToolCallDelta> {
    let trimmed = raw.trim();
    let mut out = Vec::new();
    let arr_val = match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "ministral tool call JSON requires repair");
            let repaired = repair_json(trimmed);
            match serde_json::from_str::<serde_json::Value>(&repaired) {
                Ok(v) => v,
                Err(repair_err) => {
                    tracing::debug!(error = %repair_err, "repaired JSON still unparseable");
                    serde_json::Value::Null
                }
            }
        }
    };

    if let serde_json::Value::Array(items) = arr_val {
        for (offset, item) in items.into_iter().enumerate() {
            let Some(name) = item.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let args_val = item
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
            let args_str = serde_json::to_string(&args_val).unwrap_or_else(|err| {
                tracing::trace!(error = %err, "ministral tool call arguments serialization fallback");
                "{}".to_owned()
            });
            let idx = start_index.saturating_add(offset);
            out.push(ToolCallDelta {
                id: ToolCallId::new(format!("call_{idx}")),
                index: idx,
                name: Some(name.to_owned()),
                arguments_delta: args_str.clone(),
                arguments_buffer: args_str,
                is_complete: true,
                parsed_arguments: Some(args_val),
            });
        }
    }
    out
}

/// Skips leading whitespace in `s`, requires an opening `'['`, and returns the byte offset in `s`
/// immediately after the matching closing `']'` (handling quoted JSON strings and `\\` escapes).
#[must_use]
pub fn find_balanced_json_array_end(s: &str) -> Option<usize> {
    let trimmed = s.trim_start_matches(char::is_whitespace);
    if !trimmed.starts_with(JSON_ARRAY_OPEN) {
        return None;
    }
    let ws_len = s.len().saturating_sub(trimmed.len());
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (rel_idx, ch) in trimmed.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == JSON_STRING_ESCAPE && in_string {
            escaped = true;
            continue;
        }
        if ch == JSON_STRING_QUOTE {
            in_string = !in_string;
            continue;
        }
        if !in_string {
            if ch == JSON_ARRAY_OPEN {
                depth = depth.saturating_add(1);
            } else if ch == JSON_ARRAY_CLOSE {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(
                        ws_len
                            .saturating_add(rel_idx)
                            .saturating_add(JSON_ARRAY_CLOSE.len_utf8()),
                    );
                }
            }
        }
    }
    None
}

/// Strips all registered [`OPENING_THINK_TAGS`]..[`CLOSING_THINK_TAGS`] blocks
/// (including unclosed trailing thinking blocks) from `text`.
#[must_use]
pub fn strip_think_tags(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rest) = text.get(cursor..)
        && !rest.is_empty()
    {
        let next_open = OPENING_THINK_TAGS
            .iter()
            .filter_map(|&open_tag| rest.find(open_tag).map(|rel| (rel, open_tag)))
            .min_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())));
        let Some((start_rel, open_tag)) = next_open else {
            break;
        };
        let start_pos = cursor.saturating_add(start_rel);
        if let Some(prefix) = text.get(cursor..start_pos) {
            result.push_str(prefix);
        }
        let after_start = start_pos.saturating_add(open_tag.len());
        let next_close = text.get(after_start..).and_then(|after| {
            CLOSING_THINK_TAGS
                .iter()
                .filter_map(|&close_tag| after.find(close_tag).map(|rel| (rel, close_tag)))
                .min_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())))
        });
        if let Some((end_rel, close_tag)) = next_close {
            cursor = after_start
                .saturating_add(end_rel)
                .saturating_add(close_tag.len());
        } else {
            cursor = text.len();
            break;
        }
    }
    if let Some(tail) = text.get(cursor..) {
        result.push_str(tail);
    }
    for &close_tag in CLOSING_THINK_TAGS {
        if result.contains(close_tag) {
            result = result.replace(close_tag, "");
        }
    }
    result
}

#[cfg(test)]
mod pythonic_coercion_tests {
    use serde::Deserialize;

    use super::{ToolSpec, parse_gemma4_tool_call_body, parse_qwen3_coder_args_with_schema};

    #[derive(Debug, Deserialize, schemars::JsonSchema)]
    struct SampleToolArgs {
        dry_run: bool,
        force: bool,
        count: i64,
        threshold: f64,
    }

    #[test]
    fn test_qwen3_coder_schema_coerces_pythonic_booleans_and_quoted_numbers() {
        let agent_spec = crate::tool::ToolSpec::from_schema::<SampleToolArgs>(
            crate::types::ToolName::new("sample_tool"),
            "Sample test tool",
        );
        let tool = ToolSpec::new("sample_tool", "Sample test tool", agent_spec.parameters);
        let raw = concat!(
            "<parameter=dry_run>True</parameter>",
            "<parameter=force>\"False\"</parameter>",
            "<parameter=count>\"42\"</parameter>",
            "<parameter=threshold>\"3.5\"</parameter>",
        );
        let json_str = parse_qwen3_coder_args_with_schema(raw, Some("sample_tool"), &[tool], true);
        let parsed: SampleToolArgs = serde_json::from_str(&json_str)
            .expect("Qwen3-Coder schema args must deserialize into typed SampleToolArgs");
        assert!(parsed.dry_run);
        assert!(!parsed.force);
        assert_eq!(parsed.count, 42);
        assert!((parsed.threshold - 3.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_qwen3_coder_untyped_coerces_pythonic_scalars_when_enabled() {
        let raw = concat!(
            "<parameter=flag_a>True</parameter>",
            "<parameter=flag_b>False</parameter>",
            "<parameter=empty_a>None</parameter>",
            "<parameter=empty_b>null</parameter>",
        );
        let json_str = parse_qwen3_coder_args_with_schema(raw, None, &[], false);
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("Untyped Qwen args must be valid JSON");
        assert_eq!(parsed.get("flag_a"), Some(&serde_json::Value::Bool(true)));
        assert_eq!(parsed.get("flag_b"), Some(&serde_json::Value::Bool(false)));
        assert_eq!(parsed.get("empty_a"), Some(&serde_json::Value::Null));
        assert_eq!(parsed.get("empty_b"), Some(&serde_json::Value::Null));
    }

    #[test]
    fn test_gemma4_tool_call_body_coerces_pythonic_scalars() {
        let delta = parse_gemma4_tool_call_body(
            "call:search_files{recursive: True, include_hidden: False, filter: None, limit: 10}",
            0,
        )
        .expect("Gemma 4 tool call must parse");
        assert_eq!(delta.name.as_deref(), Some("search_files"));
        let args = delta.parsed_arguments.expect("parsed arguments present");
        assert_eq!(args.get("recursive"), Some(&serde_json::Value::Bool(true)));
        assert_eq!(
            args.get("include_hidden"),
            Some(&serde_json::Value::Bool(false))
        );
        assert_eq!(args.get("filter"), Some(&serde_json::Value::Null));
        assert_eq!(
            args.get("limit").and_then(serde_json::Value::as_i64),
            Some(10)
        );
    }
}
