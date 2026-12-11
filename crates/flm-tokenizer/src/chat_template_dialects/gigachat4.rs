//! `GigaChat` 4 chat template dialect and GCML tool-calling formatter (`L201`).
//!
//! Matches `GigaChat4ForCausalLM` `chat_template.jinja` (`v5.1`):
//! - Mandatory leading `system<|role_sep|>\n...<|message_sep|>\n\n` turn.
//! - Dedicated `function descriptions<|role_sep|>\nnamespace functions {\n...\n} // namespace functions\n\n<|message_sep|>\n\n` turn when tools are provided.
//! - Composite assistant turns `<think>...</think>\n\n{text}\n\n<｜GCML｜tool_calls>...</｜GCML｜tool_calls>`.
//! - Merged consecutive `ChatRole::Tool` replies inside a single `function result<|role_sep|>\n` turn wrapped in `<function_response name="...">...</function_response>`.

use std::collections::HashMap;

use super::ToolCallFormat;
use crate::chat_template::{
    ChatMessage, ChatRole, ThinkingOption, ToolCallSpec, ToolSpec, markers,
};

/// `GigaChat` 4 role separator marker substring (`<|role_sep|>`).
pub const GIGACHAT4_ROLE_SEP_MARKER: &str = "<|role_sep|>";
/// `GigaChat` 4 message separator marker substring (`<|message_sep|>`).
pub const GIGACHAT4_MESSAGE_SEP_MARKER: &str = "<|message_sep|>";
/// `GigaChat` 4 role separator special token (`<|role_sep|>\n`, token ID 128000).
pub const GIGACHAT4_ROLE_SEP: &str = "<|role_sep|>\n";
/// `GigaChat` 4 message separator special token (`<|message_sep|>\n\n`, token ID 128001).
pub const GIGACHAT4_MESSAGE_SEP: &str = "<|message_sep|>\n\n";
/// `GigaChat` 4 system turn prefix (`system<|role_sep|>\n`).
pub const GIGACHAT4_SYSTEM_START: &str = "system<|role_sep|>\n";
/// `GigaChat` 4 user turn prefix (`user<|role_sep|>\n`).
pub const GIGACHAT4_USER_START: &str = "user<|role_sep|>\n";
/// `GigaChat` 4 assistant turn prefix (`assistant<|role_sep|>\n`).
pub const GIGACHAT4_ASSISTANT_START: &str = "assistant<|role_sep|>\n";
/// `GigaChat` 4 function descriptions turn prefix (`function descriptions<|role_sep|>\n`).
pub const GIGACHAT4_FUNCTION_DESCRIPTIONS_START: &str = "function descriptions<|role_sep|>\n";
/// `GigaChat` 4 function result (tool) turn prefix (`function result<|role_sep|>\n`).
pub const GIGACHAT4_FUNCTION_RESULT_START: &str = "function result<|role_sep|>\n";
/// `GigaChat` 4 opening reasoning tag (`<think>`).
pub const GIGACHAT4_THINK_OPEN: &str = "<think>";
/// `GigaChat` 4 closing reasoning tag (`</think>`).
pub const GIGACHAT4_THINK_CLOSE_TAG: &str = "</think>";
/// `GigaChat` 4 closing reasoning tag with block separator (`</think>\n\n`).
pub const GIGACHAT4_THINK_CLOSE_SEP: &str = "</think>\n\n";
/// `GigaChat` 4 empty reasoning shell (`<think></think>`).
pub const GIGACHAT4_THINK_EMPTY: &str = "<think></think>";
/// `GigaChat` 4 empty reasoning shell with block separator (`<think></think>\n\n`).
pub const GIGACHAT4_THINK_EMPTY_SEP: &str = "<think></think>\n\n";

/// `GigaChat` 4 GCML marker substring used in Jinja classification (`｜GCML｜tool_calls`).
pub const GIGACHAT4_GCML_TOOL_CALLS_MARKER: &str = "\u{ff5c}GCML\u{ff5c}tool_calls";
/// `GigaChat` 4 GCML tool calls opening tag (`<｜GCML｜tool_calls>`).
pub const GIGACHAT4_GCML_TOOL_CALLS_OPEN: &str = "<\u{ff5c}GCML\u{ff5c}tool_calls>";
/// `GigaChat` 4 GCML tool calls closing tag (`</｜GCML｜tool_calls>`).
pub const GIGACHAT4_GCML_TOOL_CALLS_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}tool_calls>";
/// `GigaChat` 4 GCML invoke opening prefix (`<｜GCML｜invoke name="`).
pub const GIGACHAT4_GCML_INVOKE_PREFIX: &str = "<\u{ff5c}GCML\u{ff5c}invoke name=\"";
/// `GigaChat` 4 GCML invoke closing tag (`</｜GCML｜invoke>`).
pub const GIGACHAT4_GCML_INVOKE_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}invoke>";
/// `GigaChat` 4 GCML parameter opening prefix (`<｜GCML｜parameter name="`).
pub const GIGACHAT4_GCML_PARAM_PREFIX: &str = "<\u{ff5c}GCML\u{ff5c}parameter name=\"";
/// `GigaChat` 4 GCML parameter closing tag (`</｜GCML｜parameter>`).
pub const GIGACHAT4_GCML_PARAM_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}parameter>";
/// `GigaChat` 4 function response opening prefix (`<function_response name="`).
pub const GIGACHAT4_FUNCTION_RESPONSE_OPEN_PREFIX: &str = "<function_response name=\"";
/// `GigaChat` 4 function response closing tag (`</function_response>`).
pub const GIGACHAT4_FUNCTION_RESPONSE_CLOSE: &str = "</function_response>";
/// Fallback tool name when a `ChatRole::Tool` reply has no preceding tool call metadata.
pub const GIGACHAT4_DEFAULT_TOOL_NAME: &str = "tool";

const GIGACHAT4_BLOCK_SEP: &str = "\n\n";
const GIGACHAT4_NAMESPACE_OPEN: &str = "namespace functions {\n";
const GIGACHAT4_NAMESPACE_CLOSE: &str = "} // namespace functions\n\n";
const GIGACHAT4_INDENT_STEP: &str = "  ";
const GIGACHAT4_GCML_PARAM_STR_TRUE: &str = "\" string=\"true\">";
const GIGACHAT4_GCML_PARAM_STR_FALSE: &str = "\" string=\"false\">";
const GIGACHAT4_EMPTY_JSON_OBJ: &str = "{}";
const GIGACHAT4_KEY_ADDITIONAL_PROPERTIES: &str = "[key: string]";

const ADDITIONAL_JSON_SCHEMA_KEYS: &[&str] = &[
    "format",
    "maxItems",
    "maximum",
    "minItems",
    "minimum",
    "pattern",
    "minLength",
    "maxLength",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
];

fn push_sanitized_schema_str(raw: &str, out: &mut String) {
    out.push_str(&markers::sanitize_serialized_tool_spec(raw));
}

fn push_ts_const_literal(val: &serde_json::Value, out: &mut String) {
    match val {
        serde_json::Value::String(s) => {
            out.push('"');
            push_sanitized_schema_str(s, out);
            out.push('"');
        }
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => out.push_str("any"),
    }
}

fn resolve_json_pointer<'a>(
    root: &'a serde_json::Value,
    ref_str: &str,
) -> Option<&'a serde_json::Value> {
    let tail = ref_str.strip_prefix("#/")?;
    let mut current = root;
    for raw_seg in tail.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        match current {
            serde_json::Value::Object(map) => {
                current = map.get(&seg)?;
            }
            serde_json::Value::Array(arr) => {
                let idx = match seg.parse::<usize>() {
                    Ok(i) => i,
                    Err(err) => {
                        tracing::trace!(segment = %seg, error = %err, "non-integer JSON pointer array index");
                        return None;
                    }
                };
                current = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    current.is_object().then_some(current)
}

fn push_ts_union_branch(
    branch: &serde_json::Value,
    indent: &str,
    root: &serde_json::Value,
    ref_chain: &mut Vec<String>,
    out: &mut String,
) {
    out.push('(');
    json_schema_to_typescript(branch, indent, root, ref_chain, out);
    out.push(')');
}

fn push_ts_object_schema(
    map: &serde_json::Map<String, serde_json::Value>,
    indent: &str,
    root: &serde_json::Value,
    ref_chain: &mut Vec<String>,
    out: &mut String,
) {
    out.push_str("{\n");
    let mut pairs: Vec<(&str, &serde_json::Value)> = Vec::new();
    if let Some(serde_json::Value::Object(props)) = map.get("properties") {
        for (k, v) in props {
            pairs.push((k.as_str(), v));
        }
    }
    let any_schema = serde_json::Value::Object({
        let mut m = serde_json::Map::new();
        m.insert(
            "type".to_owned(),
            serde_json::Value::String("any".to_owned()),
        );
        m
    });
    if let Some(add_props) = map.get("additionalProperties") {
        if add_props.as_bool() == Some(true) {
            pairs.push((GIGACHAT4_KEY_ADDITIONAL_PROPERTIES, &any_schema));
        } else if add_props.is_object() {
            pairs.push((GIGACHAT4_KEY_ADDITIONAL_PROPERTIES, add_props));
        }
    }
    let required: Vec<&str> = match map.get("required").and_then(serde_json::Value::as_array) {
        Some(arr) => arr
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect::<Vec<_>>(),
        None => Vec::new(),
    };

    let next_indent = format!("{indent}{GIGACHAT4_INDENT_STEP}");
    for (key, val) in pairs {
        if let Some(val_obj) = val.as_object() {
            if let Some(desc) = val_obj
                .get("description")
                .and_then(serde_json::Value::as_str)
            {
                for line in desc.split('\n') {
                    if !line.trim().is_empty() {
                        out.push_str(indent);
                        out.push_str("// ");
                        push_sanitized_schema_str(line, out);
                        out.push('\n');
                    }
                }
            }
            for (add_key, add_val) in val_obj {
                if ADDITIONAL_JSON_SCHEMA_KEYS.contains(&add_key.as_str()) && !add_val.is_null() {
                    out.push_str(indent);
                    out.push_str("// ");
                    out.push_str(add_key);
                    out.push_str(": ");
                    if let Some(s) = add_val.as_str() {
                        out.push('"');
                        push_sanitized_schema_str(s, out);
                        out.push('"');
                    } else {
                        push_sanitized_schema_str(&add_val.to_string(), out);
                    }
                    out.push('\n');
                }
            }
        }
        let is_required = key == GIGACHAT4_KEY_ADDITIONAL_PROPERTIES || required.contains(&key);
        out.push_str(indent);
        push_sanitized_schema_str(key, out);
        if !is_required {
            out.push('?');
        }
        out.push_str(": ");
        json_schema_to_typescript(val, &next_indent, root, ref_chain, out);
        out.push(',');
        if let Some(val_obj) = val.as_object()
            && let Some(default_val) = val_obj
                .get("default")
                .or_else(|| val_obj.get("defalut_value"))
        {
            out.push_str(" // default: ");
            if let Some(s) = default_val.as_str() {
                out.push('"');
                push_sanitized_schema_str(s, out);
                out.push('"');
            } else {
                push_sanitized_schema_str(&default_val.to_string(), out);
            }
        }
        out.push('\n');
    }
    let closing_indent = indent.strip_suffix(GIGACHAT4_INDENT_STEP).unwrap_or("");
    out.push_str(closing_indent);
    out.push('}');
}

fn push_ts_array_schema(
    map: &serde_json::Map<String, serde_json::Value>,
    indent: &str,
    root: &serde_json::Value,
    ref_chain: &mut Vec<String>,
    out: &mut String,
) {
    if let Some(serde_json::Value::Array(prefix_items)) = map.get("prefixItems") {
        out.push('[');
        for (i, item) in prefix_items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            json_schema_to_typescript(item, indent, root, ref_chain, out);
        }
        out.push(']');
    } else if let Some(serde_json::Value::Array(tuple_items)) = map.get("items") {
        out.push('[');
        for (i, item) in tuple_items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            json_schema_to_typescript(item, indent, root, ref_chain, out);
        }
        out.push(']');
    } else if let Some(item_schema) = map.get("items").filter(|v| v.is_object()) {
        out.push('(');
        json_schema_to_typescript(item_schema, indent, root, ref_chain, out);
        out.push_str(")[]");
    } else {
        out.push_str("Array<any>");
    }
}

fn push_ts_type_union(
    types: &[serde_json::Value],
    map: &serde_json::Map<String, serde_json::Value>,
    indent: &str,
    root: &serde_json::Value,
    ref_chain: &mut Vec<String>,
    out: &mut String,
) {
    for (i, tval) in types.iter().enumerate() {
        if i > 0 {
            out.push_str(" | ");
        }
        out.push('(');
        match tval.as_str() {
            Some("null") => out.push_str("null"),
            Some("string") => push_ts_string_schema(map, out),
            Some(ty @ ("number" | "integer" | "int" | "float")) => {
                push_ts_number_schema(map, ty, out);
            }
            Some("boolean") => push_ts_bool_schema(map, out),
            Some("object" | "dict") => push_ts_object_schema(map, indent, root, ref_chain, out),
            Some("array") => push_ts_array_schema(map, indent, root, ref_chain, out),
            _ => out.push_str("any"),
        }
        out.push(')');
    }
}

fn push_ts_string_schema(map: &serde_json::Map<String, serde_json::Value>, out: &mut String) {
    if let Some(c) = map.get("const") {
        push_ts_const_literal(c, out);
    } else if let Some(serde_json::Value::Array(enums)) = map.get("enum")
        && !enums.is_empty()
    {
        let mut first = true;
        for en in enums {
            if let Some(s) = en.as_str() {
                if !first {
                    out.push_str(" | ");
                }
                first = false;
                out.push('"');
                push_sanitized_schema_str(s, out);
                out.push('"');
            }
        }
    } else if matches!(
        map.get("format").and_then(serde_json::Value::as_str),
        Some("date" | "date-time")
    ) {
        out.push_str("Date");
    } else {
        out.push_str("string");
    }
}

fn push_ts_number_schema(
    map: &serde_json::Map<String, serde_json::Value>,
    ty: &str,
    out: &mut String,
) {
    if let Some(c) = map.get("const") {
        push_ts_const_literal(c, out);
    } else if let Some(serde_json::Value::Array(enums)) = map.get("enum")
        && !enums.is_empty()
    {
        for (i, en) in enums.iter().enumerate() {
            if i > 0 {
                out.push_str(" | ");
            }
            push_sanitized_schema_str(&en.to_string(), out);
        }
    } else if matches!(ty, "integer" | "int") {
        out.push_str("integer");
    } else {
        out.push_str("number");
    }
}

fn push_ts_bool_schema(map: &serde_json::Map<String, serde_json::Value>, out: &mut String) {
    if let Some(serde_json::Value::Bool(b)) = map.get("const") {
        out.push_str(if *b { "true" } else { "false" });
    } else {
        out.push_str("boolean");
    }
}

fn json_schema_to_typescript(
    schema: &serde_json::Value,
    indent: &str,
    root: &serde_json::Value,
    ref_chain: &mut Vec<String>,
    out: &mut String,
) {
    let Some(map) = schema.as_object() else {
        out.push_str("any");
        return;
    };
    if let Some(ref_str) = map.get("$ref").and_then(serde_json::Value::as_str) {
        if ref_chain.iter().any(|r| r == ref_str) {
            out.push_str("any");
        } else if let Some(target) = resolve_json_pointer(root, ref_str) {
            ref_chain.push(ref_str.to_owned());
            json_schema_to_typescript(target, indent, root, ref_chain, out);
            let popped = ref_chain.pop();
            debug_assert!(popped.is_some());
        } else {
            out.push_str("any");
        }
        return;
    }
    if let Some(serde_json::Value::Array(branches)) = map.get("anyOf").or_else(|| map.get("oneOf"))
    {
        for (i, br) in branches.iter().enumerate() {
            if i > 0 {
                out.push_str(" | ");
            }
            push_ts_union_branch(br, indent, root, ref_chain, out);
        }
        return;
    }
    if let Some(serde_json::Value::Array(branches)) = map.get("allOf") {
        for (i, br) in branches.iter().enumerate() {
            if i > 0 {
                out.push_str(" & ");
            }
            push_ts_union_branch(br, indent, root, ref_chain, out);
        }
        return;
    }
    if let Some(serde_json::Value::Array(types)) = map.get("type") {
        push_ts_type_union(types, map, indent, root, ref_chain, out);
        return;
    }

    let ty = match map.get("type").and_then(serde_json::Value::as_str) {
        Some("dict") => Some("object"),
        other => other,
    };
    let has_props = map
        .get("properties")
        .is_some_and(serde_json::Value::is_object);

    if ty.is_none()
        && !has_props
        && let Some(c) = map.get("const")
    {
        push_ts_const_literal(c, out);
    } else if ty.is_none()
        && !has_props
        && let Some(serde_json::Value::Array(enums)) = map.get("enum")
        && !enums.is_empty()
    {
        for (i, en) in enums.iter().enumerate() {
            if i > 0 {
                out.push_str(" | ");
            }
            push_ts_const_literal(en, out);
        }
    } else if ty == Some("object") || (ty.is_none() && has_props) {
        push_ts_object_schema(map, indent, root, ref_chain, out);
    } else if ty == Some("string") {
        push_ts_string_schema(map, out);
    } else if let Some(num_ty @ ("number" | "integer" | "int" | "float")) = ty {
        push_ts_number_schema(map, num_ty, out);
    } else if ty == Some("boolean") {
        push_ts_bool_schema(map, out);
    } else if ty == Some("null") {
        out.push_str("null");
    } else if ty == Some("array") {
        push_ts_array_schema(map, indent, root, ref_chain, out);
    } else if map.get("not").is_some_and(serde_json::Value::is_object) {
        out.push_str("unknown");
    } else {
        out.push_str("any");
    }
}

/// Renders the `GigaChat` 4 `function descriptions` TypeScript namespace turn into `out`.
pub fn render_gigachat4_function_descriptions_into(tools: &[ToolSpec], out: &mut String) {
    if tools.is_empty() {
        return;
    }
    out.push_str(GIGACHAT4_FUNCTION_DESCRIPTIONS_START);
    out.push_str(GIGACHAT4_NAMESPACE_OPEN);
    let mut ref_chain = Vec::new();
    for tool in tools {
        if !tool.description.is_empty() {
            for line in tool.description.split('\n') {
                if !line.trim().is_empty() {
                    out.push_str("// ");
                    push_sanitized_schema_str(line, out);
                    out.push('\n');
                }
            }
        }
        out.push_str("type ");
        push_sanitized_schema_str(&tool.name, out);
        let has_non_empty_props = tool
            .parameters
            .get("properties")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|p| !p.is_empty());
        if has_non_empty_props {
            out.push_str(" = (_: ");
            ref_chain.clear();
            json_schema_to_typescript(
                &tool.parameters,
                GIGACHAT4_INDENT_STEP,
                &tool.parameters,
                &mut ref_chain,
                out,
            );
            out.push_str(") => any;\n\n");
        } else {
            out.push_str(" = () => any;\n\n");
        }
    }
    out.push_str(GIGACHAT4_NAMESPACE_CLOSE);
    out.push_str(GIGACHAT4_MESSAGE_SEP);
}

/// Renders the mandatory `GigaChat` 4 `system` turn followed by the optional `function descriptions` turn.
pub fn render_gigachat4_header_into(
    first_sys: Option<&ChatMessage>,
    tools: &[ToolSpec],
    out: &mut String,
) {
    out.push_str(GIGACHAT4_SYSTEM_START);
    if let Some(sys) = first_sys.filter(|m| m.role == ChatRole::System) {
        let raw = sys.text_cow();
        let clean = markers::sanitize_role_delimiters(ChatRole::System, &raw);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            out.push_str(trimmed);
        }
    }
    out.push_str(GIGACHAT4_MESSAGE_SEP);
    if !tools.is_empty() {
        render_gigachat4_function_descriptions_into(tools, out);
    }
}

/// Formats a single `GigaChat` 4 GCML `<｜GCML｜invoke>` block into `out`.
pub fn format_gigachat4_gcml_invoke_into(
    name: &str,
    arguments: &serde_json::Value,
    out: &mut String,
) {
    let parsed_str_args = match arguments {
        serde_json::Value::String(raw) => match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::debug!(error = %err, tool = name, "GCML string arguments not valid JSON object");
                None
            }
        },
        _ => None,
    };
    let effective_args = parsed_str_args.as_ref().unwrap_or(arguments);

    out.push_str(GIGACHAT4_GCML_INVOKE_PREFIX);
    out.push_str(&markers::strip_invisible_str(name));
    out.push_str("\">\n");
    if let Some(obj) = effective_args.as_object()
        && !obj.is_empty()
    {
        for (k, v) in obj {
            out.push_str(GIGACHAT4_GCML_PARAM_PREFIX);
            out.push_str(&markers::strip_invisible_str(k));
            if let Some(s) = v.as_str() {
                out.push_str(GIGACHAT4_GCML_PARAM_STR_TRUE);
                out.push_str(&markers::strip_invisible_str(s));
            } else {
                out.push_str(GIGACHAT4_GCML_PARAM_STR_FALSE);
                let serialized = match serde_json::to_string(v) {
                    Ok(json) => json,
                    Err(err) => {
                        tracing::warn!(error = %err, key = k, "GCML parameter JSON serialization failed");
                        GIGACHAT4_EMPTY_JSON_OBJ.to_owned()
                    }
                };
                out.push_str(&markers::strip_invisible_str(&serialized));
            }
            out.push_str(GIGACHAT4_GCML_PARAM_CLOSE);
            out.push('\n');
        }
    }
    out.push_str(GIGACHAT4_GCML_INVOKE_CLOSE);
}

/// Formats a single `GigaChat` 4 GCML `<｜GCML｜tool_calls>` block containing one invocation.
pub fn format_gigachat4_gcml_call_into(
    name: &str,
    arguments: &serde_json::Value,
    out: &mut String,
) {
    out.push_str(GIGACHAT4_GCML_TOOL_CALLS_OPEN);
    out.push('\n');
    format_gigachat4_gcml_invoke_into(name, arguments, out);
    out.push('\n');
    out.push_str(GIGACHAT4_GCML_TOOL_CALLS_CLOSE);
}

/// Formats one or more `GigaChat` 4 GCML invocations into a single `<｜GCML｜tool_calls>` block.
pub fn format_gigachat4_gcml_tool_calls_into(calls: &[ToolCallSpec], out: &mut String) {
    if calls.is_empty() {
        return;
    }
    out.push_str(GIGACHAT4_GCML_TOOL_CALLS_OPEN);
    out.push('\n');
    for (idx, call) in calls.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        format_gigachat4_gcml_invoke_into(&call.name, &call.arguments, out);
    }
    out.push('\n');
    out.push_str(GIGACHAT4_GCML_TOOL_CALLS_CLOSE);
}

/// Formats a `GigaChat` 4 assistant message body with `<think>`, optional text, and optional GCML tool calls.
pub fn push_gigachat4_assistant_body(
    tool_call_format: ToolCallFormat,
    thinking: ThinkingOption,
    msg: &ChatMessage,
    clean_text: &str,
    out: &mut String,
) {
    let (think_text, body_text) = if let Some(ref reasoning) = msg.reasoning_content {
        let think = if thinking == ThinkingOption::On {
            markers::sanitize_role_delimiters(ChatRole::Thinking, reasoning.trim()).into_owned()
        } else {
            String::new()
        };
        let body = markers::escape_stray_think_tags(clean_text.trim()).into_owned();
        (think, body)
    } else if clean_text.contains(GIGACHAT4_THINK_CLOSE_TAG) {
        let (raw_think, raw_body) = markers::extract_thinking(clean_text);
        let think = if thinking == ThinkingOption::On {
            md_tmpl_core::sanitize_tokens_str(raw_think.trim()).into_owned()
        } else {
            String::new()
        };
        let body = markers::escape_stray_think_tags(raw_body.trim()).into_owned();
        (think, body)
    } else {
        let body = markers::escape_stray_think_tags(clean_text.trim()).into_owned();
        (String::new(), body)
    };

    out.push_str(GIGACHAT4_THINK_OPEN);
    out.push_str(&think_text);
    out.push_str(GIGACHAT4_THINK_CLOSE_TAG);

    if !body_text.is_empty() {
        out.push_str(GIGACHAT4_BLOCK_SEP);
        out.push_str(&body_text);
    }

    if let Some(ref calls) = msg.tool_calls
        && !calls.is_empty()
    {
        if tool_call_format == ToolCallFormat::GigaChat4Gcml {
            if !body_text.contains(GIGACHAT4_GCML_TOOL_CALLS_OPEN) {
                out.push_str(GIGACHAT4_BLOCK_SEP);
                format_gigachat4_gcml_tool_calls_into(calls, out);
            }
        } else if !calls.iter().any(|c| body_text.contains(&c.name)) {
            out.push_str(GIGACHAT4_BLOCK_SEP);
            for call in calls {
                tool_call_format.format_call_into(&call.name, &call.arguments, out);
            }
        }
    }
}

/// Formats one tool response inside `<function_response name="...">...</function_response>`.
pub fn format_gigachat4_function_response_into(tool_name: &str, body: &str, out: &mut String) {
    if body.starts_with(GIGACHAT4_FUNCTION_RESPONSE_OPEN_PREFIX)
        && body.ends_with(GIGACHAT4_FUNCTION_RESPONSE_CLOSE)
    {
        out.push_str(body);
        return;
    }
    out.push_str(GIGACHAT4_FUNCTION_RESPONSE_OPEN_PREFIX);
    out.push_str(&markers::strip_invisible_str(tool_name));
    out.push_str("\">");
    out.push_str(body);
    out.push_str(GIGACHAT4_FUNCTION_RESPONSE_CLOSE);
}

/// Resolves `(tool_name, reply)` pairs for a consecutive run of `ChatRole::Tool` replies,
/// reordering by `tool_call_id` when all IDs match the preceding assistant `tool_calls`.
#[must_use]
pub fn resolve_gigachat4_tool_run<'a>(
    run: &'a [ChatMessage],
    prev_calls: &'a [ToolCallSpec],
) -> Vec<(&'a str, &'a ChatMessage)> {
    let all_calls_have_id = !prev_calls.is_empty()
        && prev_calls.len() == run.len()
        && prev_calls.iter().all(|c| c.id.is_some());
    if all_calls_have_id {
        let mut by_id: HashMap<&str, &'a ChatMessage> = HashMap::with_capacity(run.len());
        let mut all_unique_ids = true;
        for reply in run {
            if let Some(ref cid) = reply.tool_call_id {
                if by_id.insert(cid.as_str(), reply).is_some() {
                    all_unique_ids = false;
                    break;
                }
            } else {
                all_unique_ids = false;
                break;
            }
        }
        if all_unique_ids && by_id.len() == prev_calls.len() {
            let mut ordered = Vec::with_capacity(prev_calls.len());
            let mut all_matched = true;
            for call in prev_calls {
                if let Some(cid) = call.id.as_deref()
                    && let Some(&reply) = by_id.get(cid)
                {
                    ordered.push((call.name.as_str(), reply));
                } else {
                    all_matched = false;
                    break;
                }
            }
            if all_matched {
                return ordered;
            }
        }
    }

    let mut resolved = Vec::with_capacity(run.len());
    for (pos, reply) in run.iter().enumerate() {
        let matched_name = reply
            .tool_call_id
            .as_deref()
            .and_then(|cid| {
                prev_calls
                    .iter()
                    .find(|c| c.id.as_deref() == Some(cid))
                    .map(|c| c.name.as_str())
            })
            .or_else(|| prev_calls.get(pos).map(|c| c.name.as_str()))
            .unwrap_or(GIGACHAT4_DEFAULT_TOOL_NAME);
        resolved.push((matched_name, reply));
    }
    resolved
}

/// Renders a merged `GigaChat` 4 `function result` turn for a consecutive run of `ChatRole::Tool` replies.
pub fn render_gigachat4_tool_run_into(
    run: &[ChatMessage],
    prev_calls: &[ToolCallSpec],
    out: &mut String,
) {
    if run.is_empty() {
        return;
    }
    out.push_str(GIGACHAT4_FUNCTION_RESULT_START);
    let pairs = resolve_gigachat4_tool_run(run, prev_calls);
    for (idx, (tool_name, reply)) in pairs.into_iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let raw = reply.text_cow();
        let clean = markers::sanitize_role_delimiters(ChatRole::Tool, &raw);
        format_gigachat4_function_response_into(tool_name, clean.trim(), out);
    }
    out.push_str(GIGACHAT4_MESSAGE_SEP);
}

/// Renders a single non-merged `GigaChat` 4 turn into `out`.
pub fn render_gigachat4_turn_into(
    tool_call_format: ToolCallFormat,
    thinking: ThinkingOption,
    msg: &ChatMessage,
    clean: &str,
    trimmed: &str,
    out: &mut String,
) {
    match msg.role {
        ChatRole::System => {
            out.push_str(GIGACHAT4_SYSTEM_START);
            out.push_str(trimmed);
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
        ChatRole::User => {
            out.push_str(GIGACHAT4_USER_START);
            out.push_str(trimmed);
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
        ChatRole::Assistant => {
            out.push_str(GIGACHAT4_ASSISTANT_START);
            push_gigachat4_assistant_body(tool_call_format, thinking, msg, clean, out);
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
        ChatRole::Thinking => {
            out.push_str(GIGACHAT4_ASSISTANT_START);
            if thinking == ThinkingOption::On {
                out.push_str(GIGACHAT4_THINK_OPEN);
                out.push_str(trimmed);
                out.push_str(GIGACHAT4_THINK_CLOSE_SEP);
            } else {
                out.push_str(GIGACHAT4_THINK_EMPTY_SEP);
            }
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
        ChatRole::Tool => {
            out.push_str(GIGACHAT4_FUNCTION_RESULT_START);
            format_gigachat4_function_response_into(GIGACHAT4_DEFAULT_TOOL_NAME, trimmed, out);
            out.push_str(GIGACHAT4_MESSAGE_SEP);
        }
    }
}

/// Renders `messages[start_idx..]` in `GigaChat` 4 format, merging consecutive `ChatRole::Tool` replies.
pub fn render_gigachat4_messages_into(
    tool_call_format: ToolCallFormat,
    thinking: ThinkingOption,
    messages: &[ChatMessage],
    start_idx: usize,
    out: &mut String,
) {
    let slice = messages.get(start_idx..).unwrap_or(&[]);
    let mut prev_calls: &[ToolCallSpec] = &[];
    let mut idx = 0usize;
    while let Some(msg) = slice.get(idx) {
        if msg.role == ChatRole::Tool {
            let mut run_end = idx.saturating_add(1);
            while slice
                .get(run_end)
                .is_some_and(|next| next.role == ChatRole::Tool)
            {
                run_end = run_end.saturating_add(1);
            }
            if let Some(run) = slice.get(idx..run_end) {
                render_gigachat4_tool_run_into(run, prev_calls, out);
            }
            idx = run_end;
            continue;
        }
        if msg.role == ChatRole::Assistant
            && let Some(ref calls) = msg.tool_calls
            && !calls.is_empty()
        {
            prev_calls = calls.as_slice();
        }
        let raw = msg.text_cow();
        let clean = markers::sanitize_role_delimiters(msg.role, &raw);
        render_gigachat4_turn_into(tool_call_format, thinking, msg, &clean, clean.trim(), out);
        idx = idx.saturating_add(1);
    }
}

/// Emits the `GigaChat` 4 `<think>` prefix for a multimodal assistant message turn,
/// returning `true` if the assistant's text body was also already emitted.
pub fn push_gigachat4_multimodal_think_prefix(
    thinking: ThinkingOption,
    msg: &ChatMessage,
    out: &mut String,
) -> bool {
    if thinking == ThinkingOption::Off {
        if !msg.has_media() && msg.text_cow().contains(GIGACHAT4_THINK_CLOSE_TAG) {
            let text = msg.text_cow();
            let (_think, body) = markers::extract_thinking(&text);
            out.push_str(GIGACHAT4_THINK_EMPTY_SEP);
            let body_clean =
                markers::sanitize_role_delimiters(msg.role, body.trim_start_matches('\n'));
            out.push_str(&markers::escape_stray_think_tags(&body_clean));
            return true;
        }
        out.push_str(GIGACHAT4_THINK_EMPTY_SEP);
        return false;
    }
    if let Some(ref r) = msg.reasoning_content {
        let clean_r = markers::sanitize_role_delimiters(ChatRole::Thinking, r.trim());
        out.push_str(GIGACHAT4_THINK_OPEN);
        out.push_str(&clean_r);
        out.push_str(GIGACHAT4_THINK_CLOSE_SEP);
        false
    } else if !msg.has_media() && msg.text_cow().contains(GIGACHAT4_THINK_CLOSE_TAG) {
        let text = msg.text_cow();
        let (think, body) = markers::extract_thinking(&text);
        let clean_think = md_tmpl_core::sanitize_tokens_str(think.trim());
        out.push_str(GIGACHAT4_THINK_OPEN);
        out.push_str(&clean_think);
        out.push_str(GIGACHAT4_THINK_CLOSE_SEP);
        let body_clean = markers::sanitize_role_delimiters(msg.role, body.trim_start_matches('\n'));
        out.push_str(&markers::escape_stray_think_tags(&body_clean));
        true
    } else {
        out.push_str(GIGACHAT4_THINK_EMPTY_SEP);
        false
    }
}

/// Renders the per-message `rendered` string for `messages[idx]` under `md-tmpl` for `GigaChat` 4.
///
/// Emits a merged consecutive `ChatRole::Tool` run on the first tool message and empty strings on
/// subsequent tool messages in the same run.
#[must_use]
pub fn render_gigachat4_indexed_turn_for_md_tmpl(
    tool_call_format: ToolCallFormat,
    thinking: ThinkingOption,
    messages: &[ChatMessage],
    start_idx: usize,
    idx: usize,
) -> String {
    let Some(msg) = messages.get(idx) else {
        return String::new();
    };
    let mut out = String::new();
    if msg.role == ChatRole::Tool {
        if idx > start_idx
            && messages
                .get(idx - 1)
                .is_some_and(|prev| prev.role == ChatRole::Tool)
        {
            return out;
        }
        let prev_calls: &[ToolCallSpec] = messages
            .get(start_idx..idx)
            .unwrap_or(&[])
            .iter()
            .rev()
            .find_map(|m| {
                (m.role == ChatRole::Assistant)
                    .then_some(m.tool_calls.as_deref())
                    .flatten()
                    .filter(|c| !c.is_empty())
            })
            .unwrap_or(&[]);
        let mut run_end = idx.saturating_add(1);
        while messages
            .get(run_end)
            .is_some_and(|next| next.role == ChatRole::Tool)
        {
            run_end = run_end.saturating_add(1);
        }
        if let Some(run) = messages.get(idx..run_end) {
            render_gigachat4_tool_run_into(run, prev_calls, &mut out);
        }
        return out;
    }
    let raw = msg.text_cow();
    let clean = markers::sanitize_role_delimiters(msg.role, &raw);
    render_gigachat4_turn_into(
        tool_call_format,
        thinking,
        msg,
        &clean,
        clean.trim(),
        &mut out,
    );
    out
}
