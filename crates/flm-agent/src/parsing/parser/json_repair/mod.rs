//! JSON repair helpers for truncated, malformed, or unclosed tool call arguments.

const MARKDOWN_FENCE: &str = "```";
const JSON_FENCE_TAG: &str = "json";
const LITERAL_TRUE_SPACE: &str = " tru";
const LITERAL_TRUE_COLON: &str = ":tru";
const LITERAL_FALSE_SPACE: &str = " fal";
const LITERAL_FALSE_COLON: &str = ":fal";
const LITERAL_NULL_SPACE: &str = " nul";
const LITERAL_NULL_COLON: &str = ":nul";
const JSON_REPAIR_CAPACITY_SLACK: usize = 16;
const TAG_FUNCTION_EQ_START: &str = "<function=";
const TAG_PARAMETER_EQ_START: &str = "<parameter=";
const TAG_PARAMETER_END_CLOSE: &str = "</parameter>";
const TAG_NAME_OPEN: &str = "<name>";
const TAG_NAME_CLOSE: &str = "</name>";
const TAG_TOOL_NAME_OPEN: &str = "<tool_name>";
const TAG_TOOL_NAME_CLOSE: &str = "</tool_name>";
const PREFIX_CALL_COLON: &str = "call:";
const JSON_KEY_PARAMETERS: &str = "parameters";
const XML_BOOL_TRUE: &str = "true";
const XML_BOOL_FALSE: &str = "false";
const XML_NULL: &str = "null";
const XML_NONE: &str = "none";

pub(crate) fn strip_fences(input: &str) -> &str {
    let trimmed = input.trim();
    if trimmed.starts_with(MARKDOWN_FENCE) {
        let no_start = trimmed
            .trim_start_matches('`')
            .trim_start_matches(JSON_FENCE_TAG)
            .trim();
        no_start.trim_end_matches('`').trim()
    } else {
        trimmed
    }
}

fn balance_delimiters(input: &str) -> (String, Vec<char>) {
    let mut out = String::with_capacity(input.len().saturating_add(JSON_REPAIR_CAPACITY_SLACK));
    let mut in_string = false;
    let mut escaped = false;
    let mut stack = Vec::new();

    for ch in input.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
            continue;
        }

        if ch == '\\' && in_string {
            out.push(ch);
            escaped = true;
            continue;
        }

        if ch == '"' {
            in_string = !in_string;
            out.push(ch);
            continue;
        }

        if in_string {
            match ch {
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                _ => out.push(ch),
            }
            continue;
        }

        match ch {
            '{' => {
                stack.push('}');
                out.push(ch);
            }
            '[' => {
                stack.push(']');
                out.push(ch);
            }
            '}' | ']' => {
                let trimmed_len = out.trim_end().len();
                if out.get(..trimmed_len).is_some_and(|s| s.ends_with(',')) {
                    out.truncate(trimmed_len.saturating_sub(1));
                }
                if stack.last().copied() == Some(ch) {
                    let matched = stack.pop();
                    debug_assert_eq!(matched, Some(ch));
                }
                out.push(ch);
            }
            _ => {
                out.push(ch);
            }
        }
    }

    if in_string {
        if out.ends_with('\\') {
            let popped = out.pop();
            debug_assert_eq!(popped, Some('\\'));
        }
        out.push('"');
    }

    (out, stack)
}

fn fix_dangling_syntax(clean_tail: &mut String) {
    while clean_tail.ends_with(',') {
        let popped = clean_tail.pop();
        debug_assert_eq!(popped, Some(','));
        let trimmed = clean_tail.trim_end();
        clean_tail.truncate(trimmed.len());
    }

    if clean_tail.ends_with(':') {
        clean_tail.push_str(" null");
    }

    if clean_tail.ends_with(LITERAL_TRUE_SPACE) || clean_tail.ends_with(LITERAL_TRUE_COLON) {
        clean_tail.push('e');
    } else if clean_tail.ends_with(LITERAL_FALSE_SPACE) || clean_tail.ends_with(LITERAL_FALSE_COLON)
    {
        clean_tail.push_str("se");
    } else if clean_tail.ends_with(LITERAL_NULL_SPACE) || clean_tail.ends_with(LITERAL_NULL_COLON) {
        clean_tail.push('l');
    } else if clean_tail.ends_with('.') {
        clean_tail.push('0');
    }
}

fn finalize_json(mut clean_tail: String, mut stack: Vec<char>) -> String {
    while let Some(closing) = stack.pop() {
        while clean_tail.ends_with(',') {
            let popped = clean_tail.pop();
            debug_assert_eq!(popped, Some(','));
            let trimmed = clean_tail.trim_end();
            clean_tail.truncate(trimmed.len());
        }
        clean_tail.push(closing);
    }

    match serde_json::from_str::<serde_json::Value>(&clean_tail) {
        Ok(_) => return clean_tail,
        Err(err) => {
            tracing::trace!(error = %err, "clean_tail is not valid JSON; trying brace wrap");
        }
    }

    let wrapped = format!("{{{clean_tail}}}");
    match serde_json::from_str::<serde_json::Value>(&wrapped) {
        Ok(_) => return wrapped,
        Err(err) => {
            tracing::debug!(
                error = %err,
                "repair_json could not produce valid JSON after brace wrapping; returning empty object"
            );
        }
    }

    "{}".to_owned()
}

/// Repairs truncated, malformed, or unclosed JSON strings into valid parseable JSON.
///
/// Handles unclosed quotes, open brackets and braces, trailing commas,
/// missing values after colons, and incomplete boolean/null literals.
#[must_use]
pub fn repair_json(input: &str) -> String {
    let stripped = strip_fences(input);
    if stripped.is_empty() {
        return "{}".to_owned();
    }

    match serde_json::from_str::<serde_json::Value>(stripped) {
        Ok(_) => return stripped.to_owned(),
        Err(err) => {
            tracing::trace!(error = %err, "input is not valid JSON; running delimiter balance repair");
        }
    }

    let (out, stack) = balance_delimiters(stripped);
    let mut clean_tail = out.trim_end().to_owned();
    fix_dangling_syntax(&mut clean_tail);
    finalize_json(clean_tail, stack)
}

pub(crate) fn is_valid_or_namespaced_tool_name(candidate: &str) -> bool {
    if crate::types::is_valid_tool_name(candidate) {
        return true;
    }
    if candidate.contains(['.', ':', '/']) {
        let mut count = 0usize;
        for seg in candidate.split(['.', ':', '/']) {
            if !crate::types::is_valid_tool_name(seg) {
                return false;
            }
            count = count.saturating_add(1);
        }
        return count >= 2;
    }
    false
}

pub(super) fn extract_name_from_raw(raw: &str) -> Option<String> {
    let trimmed = strip_fences(raw).trim();
    if trimmed.is_empty() {
        return None;
    }

    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) => {
            if let Some(name) = val
                .get(super::JSON_KEY_NAME)
                .or_else(|| val.get(super::JSON_KEY_TOOL_NAME))
                .and_then(serde_json::Value::as_str)
            {
                let trimmed_name = name.trim();
                return (crate::types::is_valid_id_str(trimmed_name))
                    .then(|| trimmed_name.to_owned());
            }
            if let Some(name) = val
                .get(super::JSON_KEY_FUNCTION)
                .and_then(serde_json::Value::as_object)
                .and_then(|func| {
                    func.get(super::JSON_KEY_NAME)
                        .or_else(|| func.get(super::JSON_KEY_TOOL_NAME))
                })
                .and_then(serde_json::Value::as_str)
            {
                let trimmed_name = name.trim();
                return (crate::types::is_valid_id_str(trimmed_name))
                    .then(|| trimmed_name.to_owned());
            }
        }
        Err(err) => tracing::debug!(error = %err, "Repaired JSON candidate failed serde parse"),
    }

    if let Some(name) = extract_name_quoted_fallback(trimmed)
        && crate::types::is_valid_id_str(&name)
    {
        return Some(name);
    }

    if let Some(tool_start_pos) = trimmed.find(super::dialects::TAG_TOOL_START)
        && let Some(after) =
            trimmed.get(tool_start_pos.saturating_add(super::dialects::TAG_TOOL_START.len())..)
        && let Some(tool_end_pos) = after.find(super::dialects::TAG_TOOL_CODE_END)
        && let Some(raw_name) = after.get(..tool_end_pos)
    {
        let name = raw_name.trim();
        if is_valid_or_namespaced_tool_name(name) {
            return Some(name.to_owned());
        }
    }

    if let Some(func_pos) = trimmed.find(TAG_FUNCTION_EQ_START) {
        let after = trimmed.get(func_pos.saturating_add(TAG_FUNCTION_EQ_START.len())..)?;
        let end_pos = after.find('>')?;
        let name = after.get(..end_pos)?.trim();
        if is_valid_or_namespaced_tool_name(name) {
            return Some(name.to_owned());
        }
    }

    if let Some(name) = extract_minicpm_func_name(trimmed)
        && is_valid_or_namespaced_tool_name(&name)
    {
        return Some(name);
    }

    if let Some((leading_key, rest)) = trimmed.split_once(super::TAG_ARG_KEY_END) {
        let candidate_key = leading_key.trim();
        if !candidate_key.contains('<')
            && !candidate_key.contains('{')
            && matches!(
                candidate_key,
                super::JSON_KEY_TOOL_NAME | super::JSON_KEY_NAME | super::JSON_KEY_FUNCTION
            )
            && let Some(v_start) = rest.find(super::TAG_ARG_VALUE_START)
        {
            let after_v = rest.get(v_start.saturating_add(super::TAG_ARG_VALUE_START.len())..)?;
            if let Some(v_end) = after_v.find(super::TAG_ARG_VALUE_END) {
                let recovered = after_v.get(..v_end)?.trim();
                if is_valid_or_namespaced_tool_name(recovered) {
                    return Some(recovered.to_owned());
                }
            }
        }
    }

    for (open_tag, close_tag) in [
        (TAG_NAME_OPEN, TAG_NAME_CLOSE),
        (TAG_TOOL_NAME_OPEN, TAG_TOOL_NAME_CLOSE),
    ] {
        if let Some(open_pos) = trimmed.find(open_tag)
            && let Some(after) = trimmed.get(open_pos.saturating_add(open_tag.len())..)
            && let Some(close_pos) = after.find(close_tag)
            && let Some(raw_name) = after.get(..close_pos)
        {
            let name = raw_name.trim();
            if is_valid_or_namespaced_tool_name(name) {
                return Some(name.to_owned());
            }
        }
    }

    let has_orphaned_arg_value_close = trimmed.contains(super::TAG_ARG_VALUE_END)
        && !trimmed.contains(super::TAG_ARG_KEY_START)
        && !trimmed.contains(super::TAG_ARG_KEY_END);
    let has_orphaned_parameter_close =
        trimmed.contains(TAG_PARAMETER_END_CLOSE) && !trimmed.contains(TAG_PARAMETER_EQ_START);
    if has_orphaned_arg_value_close || has_orphaned_parameter_close {
        return None;
    }

    let lead_trimmed = raw.trim_start();
    if !lead_trimmed.starts_with(MARKDOWN_FENCE)
        && let Some(first_line_raw) = lead_trimmed.lines().next()
        && !lead_trimmed.contains('\n')
        && !first_line_raw.contains(['{', '<', '('])
        && first_line_raw.ends_with([' ', '\t'])
    {
        return None;
    }

    let first_line = trimmed.lines().next()?.trim();
    if !first_line.starts_with('{')
        && !first_line.starts_with('<')
        && !first_line.starts_with('`')
        && !first_line.is_empty()
    {
        let without_call = match first_line.strip_prefix(PREFIX_CALL_COLON) {
            Some(rest) => rest,
            None => first_line,
        };
        let before_delim = match without_call.split(['{', '<', '(']).next() {
            Some(head) => head,
            None => without_call,
        };
        let clean = before_delim.trim();
        if is_valid_or_namespaced_tool_name(clean) {
            return Some(clean.to_owned());
        }
    }

    None
}

fn unquoted_brace_depth_at(s: &str, target_offset: usize) -> usize {
    let prefix = match s.get(..target_offset) {
        Some(p) => p,
        None => s,
    };
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    for ch in prefix.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_string {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
            continue;
        }
        if !in_string {
            match ch {
                '{' => depth = depth.saturating_add(1),
                '}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    depth
}

fn extract_unescaped_quoted_literal(s: &str) -> Option<&str> {
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            return s.get(..idx);
        }
    }
    None
}

fn is_offset_inside_arguments_or_parameters(trimmed: &str, target_offset: usize) -> bool {
    for arg_key in [
        super::JSON_KEY_ARGUMENTS_QUOTED,
        super::JSON_KEY_PARAMETERS_QUOTED,
    ] {
        if let Some(val_start) = find_field_value_offset(trimmed, arg_key)
            && let Some(val_slice) = trimmed.get(val_start..)
            && val_slice.starts_with('{')
        {
            let obj_str = extract_object_substring(val_slice);
            let val_end = val_start.saturating_add(obj_str.len());
            if target_offset >= val_start && target_offset < val_end {
                return true;
            }
        }
    }
    false
}

fn find_shallowest_quoted_key_string(trimmed: &str, key: &str) -> Option<(usize, String)> {
    let mut search_from = 0;
    let mut best: Option<(usize, String)> = None;
    while let Some(rel_pos) = trimmed.get(search_from..).and_then(|s| s.find(key)) {
        let abs_pos = search_from.saturating_add(rel_pos);
        let after_key = abs_pos.saturating_add(key.len());
        search_from = after_key;
        if is_offset_inside_arguments_or_parameters(trimmed, abs_pos) {
            continue;
        }
        let Some(after) = trimmed.get(after_key..) else {
            break;
        };
        let Some(after_colon) = after.trim_start().strip_prefix(':') else {
            continue;
        };
        let Some(inner) = after_colon.trim_start().strip_prefix('"') else {
            continue;
        };
        let Some(raw_val) = extract_unescaped_quoted_literal(inner) else {
            continue;
        };
        let name = raw_val.trim();
        if name.is_empty() {
            continue;
        }
        let depth = unquoted_brace_depth_at(trimmed, abs_pos);
        if best
            .as_ref()
            .is_none_or(|(best_depth, _)| depth < *best_depth)
        {
            best = Some((depth, name.to_owned()));
            if depth <= 1 {
                break;
            }
        }
    }
    best
}

pub(super) fn extract_name_quoted_fallback(trimmed: &str) -> Option<String> {
    let name_cand = find_shallowest_quoted_key_string(trimmed, super::JSON_KEY_NAME_QUOTED);
    let tool_name_cand =
        find_shallowest_quoted_key_string(trimmed, super::JSON_KEY_TOOL_NAME_QUOTED);
    match (name_cand, tool_name_cand) {
        (Some((d_name, name)), Some((d_tool, tool_name))) => {
            if d_name <= d_tool {
                Some(name)
            } else {
                Some(tool_name)
            }
        }
        (Some((_, name)), None) | (None, Some((_, name))) => Some(name),
        (None, None) => None,
    }
}

pub(super) fn find_field_value_offset(raw: &str, key: &str) -> Option<usize> {
    let pos = raw.find(key)?;
    let after_key_offset = pos.saturating_add(key.len());
    let after = raw.get(after_key_offset..)?;
    let colon_pos = after.find(':')?;
    let after_colon_offset = after_key_offset.saturating_add(colon_pos).saturating_add(1);
    let val_part = raw.get(after_colon_offset..)?;
    let trimmed_val = val_part.trim_start();
    if trimmed_val.is_empty() {
        return None;
    }
    let leading_ws = val_part.len().saturating_sub(trimmed_val.len());
    Some(after_colon_offset.saturating_add(leading_ws))
}

pub(super) fn extract_field_value_substring<'a>(trimmed: &'a str, key: &str) -> Option<&'a str> {
    let pos = trimmed.find(key)?;
    let after = trimmed.get(pos.saturating_add(key.len())..)?;
    let colon_pos = after.find(':')?;
    let val_part = after.get(colon_pos.saturating_add(1)..)?;
    Some(val_part.trim_start())
}

pub(super) fn extract_arguments_str(raw: &str) -> String {
    let trimmed = strip_fences(raw).trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if let Some(val_trimmed) =
        extract_field_value_substring(trimmed, super::JSON_KEY_ARGUMENTS_QUOTED)
            .or_else(|| extract_field_value_substring(trimmed, super::JSON_KEY_PARAMETERS_QUOTED))
    {
        if val_trimmed.starts_with('{') {
            return extract_object_substring(val_trimmed);
        }
        if val_trimmed.starts_with('[')
            && let Some(end) = super::parser_tail::find_balanced_array_end(val_trimmed)
            && let Some(array) = val_trimmed.get(..end)
        {
            return array.to_owned();
        }
        return val_trimmed.to_owned();
    }

    if trimmed.contains(super::TAG_ARG_KEY_START)
        || (trimmed.contains(super::TAG_ARG_KEY_END)
            && trimmed.contains(super::TAG_ARG_VALUE_START))
    {
        return parse_xml_args_to_json_str(trimmed);
    }

    if let Some(code_end_pos) = trimmed.find(super::dialects::TAG_TOOL_CODE_END)
        && let Some(after) =
            trimmed.get(code_end_pos.saturating_add(super::dialects::TAG_TOOL_CODE_END.len())..)
        && let Some(tool_start_pos) = after.find(super::dialects::TAG_TOOL_START)
        && let Some(raw_args_part) =
            after.get(tool_start_pos.saturating_add(super::dialects::TAG_TOOL_START.len())..)
    {
        let args_part = raw_args_part.trim();
        if args_part.starts_with('{') {
            return extract_object_substring(args_part);
        }
        return args_part.to_owned();
    }

    if trimmed.contains(TAG_PARAMETER_EQ_START) {
        return super::parse_qwen3_coder_args_with_schema(trimmed, None, &[], false);
    }

    if trimmed.contains(super::TAG_MINICPM_PARAM_START) {
        return parse_minicpm_xml_args_to_json_str(trimmed);
    }

    if let Some(flat_args) = extract_flat_json_args(trimmed) {
        return flat_args;
    }

    String::new()
}

#[derive(serde::Deserialize, serde::Serialize)]
struct FlatToolCallEnvelope {
    #[serde(default, skip_serializing)]
    name: Option<String>,
    #[serde(default, skip_serializing)]
    tool_name: Option<String>,
    #[serde(flatten)]
    arguments: std::collections::BTreeMap<String, serde_json::Value>,
}

fn extract_flat_json_args(trimmed: &str) -> Option<String> {
    let (json_candidate, has_prefix_name) = if trimmed.starts_with('{') {
        (trimmed.to_owned(), false)
    } else if !trimmed.starts_with('<')
        && let Some(brace_pos) = trimmed.find('{')
        && let Some(json_tail) = trimmed.get(brace_pos..)
    {
        (extract_object_substring(json_tail), true)
    } else {
        return None;
    };
    let envelope = match serde_json::from_str::<FlatToolCallEnvelope>(&json_candidate) {
        Ok(env) => env,
        Err(direct_err) => {
            tracing::trace!(
                error = %direct_err,
                "Flat JSON tool call direct parse failed, attempting repair_json"
            );
            let repaired = repair_json(&json_candidate);
            match serde_json::from_str::<FlatToolCallEnvelope>(&repaired) {
                Ok(env) => env,
                Err(repair_err) => {
                    tracing::trace!(
                        error = %repair_err,
                        "Repaired flat JSON tool call parse failed"
                    );
                    return None;
                }
            }
        }
    };
    let has_tool_name = has_prefix_name
        || envelope
            .name
            .as_deref()
            .is_some_and(|n| !n.trim().is_empty())
        || envelope
            .tool_name
            .as_deref()
            .is_some_and(|n| !n.trim().is_empty());
    if !has_tool_name || envelope.arguments.is_empty() {
        return None;
    }
    if envelope.arguments.contains_key(super::JSON_KEY_ARGUMENTS)
        || envelope.arguments.contains_key(JSON_KEY_PARAMETERS)
    {
        return None;
    }
    match serde_json::to_string(&envelope.arguments) {
        Ok(json_str) => Some(json_str),
        Err(ser_err) => {
            tracing::warn!(error = %ser_err, "Failed serializing flat JSON tool call arguments");
            None
        }
    }
}

pub(super) fn extract_object_substring(s: &str) -> String {
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut end_index = s.len();

    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_string {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
            continue;
        }
        if !in_string {
            match ch {
                '{' => depth = depth.saturating_add(1),
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_index = idx.saturating_add(1);
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    match s.get(..end_index) {
        Some(sub) => sub.to_owned(),
        None => s.to_owned(),
    }
}

mod xml_args;
pub use xml_args::*;
