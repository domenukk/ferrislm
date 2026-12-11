#![forbid(unsafe_code)]
//! XML/Qwen/MiniCPM argument map extraction and `ArgumentsOutcome` repair.

use super::{
    TAG_PARAMETER_END_CLOSE, TAG_PARAMETER_EQ_START, XML_BOOL_FALSE, XML_BOOL_TRUE, XML_NONE,
    XML_NULL, repair_json,
};

pub(crate) fn parse_xml_args_to_json_str(raw: &str) -> String {
    parse_xml_args_streaming(raw, true)
}

pub(crate) fn parse_xml_args_streaming(raw: &str, is_closing: bool) -> String {
    let mut entries: Vec<(String, serde_json::Value)> = Vec::new();
    let mut cursor = 0;
    let trimmed_start = raw.trim_start();
    if let Some((leading_key, rest)) = trimmed_start.split_once(super::super::TAG_ARG_KEY_END) {
        let candidate_key = leading_key.trim();
        if !candidate_key.contains('<')
            && !candidate_key.contains('{')
            && matches!(
                candidate_key,
                super::super::JSON_KEY_TOOL_NAME
                    | super::super::JSON_KEY_NAME
                    | super::super::JSON_KEY_FUNCTION
            )
            && let Some(v_end_rel) = rest.find(super::super::TAG_ARG_VALUE_END)
        {
            let prefix_ws = raw.len().saturating_sub(trimmed_start.len());
            cursor = prefix_ws
                .saturating_add(leading_key.len())
                .saturating_add(super::super::TAG_ARG_KEY_END.len())
                .saturating_add(v_end_rel)
                .saturating_add(super::super::TAG_ARG_VALUE_END.len());
        }
    }

    while let Some(k_start_rel) = raw
        .get(cursor..)
        .and_then(|r| r.find(super::super::TAG_ARG_KEY_START))
    {
        let k_start = cursor
            .saturating_add(k_start_rel)
            .saturating_add(super::super::TAG_ARG_KEY_START.len());
        let Some(k_end_rel) = raw
            .get(k_start..)
            .and_then(|r| r.find(super::super::TAG_ARG_KEY_END))
        else {
            break;
        };
        let k_end = k_start.saturating_add(k_end_rel);
        let Some(key_slice) = raw.get(k_start..k_end) else {
            break;
        };
        let key = key_slice.trim().to_owned();

        let after_key = k_end.saturating_add(super::super::TAG_ARG_KEY_END.len());
        let Some(v_start_rel) = raw
            .get(after_key..)
            .and_then(|r| r.find(super::super::TAG_ARG_VALUE_START))
        else {
            break;
        };
        let v_start = after_key
            .saturating_add(v_start_rel)
            .saturating_add(super::super::TAG_ARG_VALUE_START.len());
        let Some(v_end_rel) = raw
            .get(v_start..)
            .and_then(|r| r.find(super::super::TAG_ARG_VALUE_END))
        else {
            break;
        };
        let v_end = v_start.saturating_add(v_end_rel);
        let Some(val_slice) = raw.get(v_start..v_end) else {
            break;
        };
        let val_str = val_slice.trim();
        let val = parse_unquoted_xml_scalar(val_str);
        entries.push((key, val));

        cursor = v_end.saturating_add(super::super::TAG_ARG_VALUE_END.len());
    }

    super::super::format_streaming_json_entries(&entries, is_closing)
}

/// Parses Qwen-style `<parameter=key>value</parameter>` XML tool arguments into a JSON object string.
#[must_use]
pub fn parse_qwen_xml_args_to_json_str(raw: &str) -> String {
    super::super::parse_qwen3_coder_args_streaming(raw, None, &[], false, true)
}

pub(crate) fn parse_nameless_xml_args_string_map(
    raw: &str,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut map = serde_json::Map::new();
    let mut cursor = 0usize;
    while let Some(k_start_rel) = raw
        .get(cursor..)
        .and_then(|r| r.find(super::super::TAG_ARG_KEY_START))
    {
        let k_start = cursor
            .saturating_add(k_start_rel)
            .saturating_add(super::super::TAG_ARG_KEY_START.len());
        let Some(k_end_rel) = raw
            .get(k_start..)
            .and_then(|r| r.find(super::super::TAG_ARG_KEY_END))
        else {
            break;
        };
        let k_end = k_start.saturating_add(k_end_rel);
        let key = raw.get(k_start..k_end)?.trim().to_owned();
        let after_key = k_end.saturating_add(super::super::TAG_ARG_KEY_END.len());
        let Some(v_start_rel) = raw
            .get(after_key..)
            .and_then(|r| r.find(super::super::TAG_ARG_VALUE_START))
        else {
            break;
        };
        let v_start = after_key
            .saturating_add(v_start_rel)
            .saturating_add(super::super::TAG_ARG_VALUE_START.len());
        let Some(v_end_rel) = raw
            .get(v_start..)
            .and_then(|r| r.find(super::super::TAG_ARG_VALUE_END))
        else {
            break;
        };
        let v_end = v_start.saturating_add(v_end_rel);
        let val_str = raw.get(v_start..v_end)?.trim();
        if !key.is_empty() {
            map.insert(key, serde_json::Value::String(val_str.to_owned()));
        }
        cursor = v_end.saturating_add(super::super::TAG_ARG_VALUE_END.len());
    }

    let mut q_cursor = 0usize;
    while let Some(p_start_rel) = raw
        .get(q_cursor..)
        .and_then(|r| r.find(TAG_PARAMETER_EQ_START))
    {
        let p_start = q_cursor
            .saturating_add(p_start_rel)
            .saturating_add(TAG_PARAMETER_EQ_START.len());
        let Some(p_gt_rel) = raw.get(p_start..).and_then(|r| r.find('>')) else {
            break;
        };
        let p_gt = p_start.saturating_add(p_gt_rel);
        let key = raw.get(p_start..p_gt)?.trim().to_owned();
        let v_start = p_gt.saturating_add(1);
        let Some(v_end_rel) = raw
            .get(v_start..)
            .and_then(|r| r.find(TAG_PARAMETER_END_CLOSE))
        else {
            break;
        };
        let v_end = v_start.saturating_add(v_end_rel);
        let val_str = raw.get(v_start..v_end)?.trim();
        if !key.is_empty() {
            map.insert(key, serde_json::Value::String(val_str.to_owned()));
        }
        q_cursor = v_end.saturating_add(TAG_PARAMETER_END_CLOSE.len());
    }

    (!map.is_empty()).then_some(map)
}

pub(super) fn extract_minicpm_func_name(trimmed: &str) -> Option<String> {
    let attr_slice = if let Some(pos) = trimmed.find(super::super::TAG_MINICPM_FUNC_START) {
        trimmed.get(pos.saturating_add(super::super::TAG_MINICPM_FUNC_START.len())..)?
    } else if (trimmed.starts_with('"') || trimmed.starts_with('\'')) && trimmed.contains('>') {
        trimmed
    } else {
        return None;
    };
    let gt_pos = attr_slice.find('>')?;
    let name = attr_slice
        .get(..gt_pos)?
        .trim()
        .trim_end_matches('/')
        .trim()
        .trim_matches(['"', '\''])
        .trim();
    (!name.is_empty()).then(|| name.to_owned())
}

fn parse_unquoted_xml_scalar(val_trimmed: &str) -> serde_json::Value {
    if val_trimmed.eq_ignore_ascii_case(XML_BOOL_TRUE) {
        return serde_json::Value::Bool(true);
    }
    if val_trimmed.eq_ignore_ascii_case(XML_BOOL_FALSE) {
        return serde_json::Value::Bool(false);
    }
    if val_trimmed.eq_ignore_ascii_case(XML_NULL) || val_trimmed.eq_ignore_ascii_case(XML_NONE) {
        return serde_json::Value::Null;
    }
    if ((val_trimmed.starts_with('{') && val_trimmed.ends_with('}'))
        || (val_trimmed.starts_with('[') && val_trimmed.ends_with(']'))
        || (val_trimmed.starts_with('"') && val_trimmed.ends_with('"') && val_trimmed.len() >= 2))
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(val_trimmed)
    {
        return parsed;
    }
    let digits = match val_trimmed.strip_prefix('-') {
        Some(rest) => rest,
        None => val_trimmed,
    };
    let is_canonical_int = !digits.is_empty()
        && (digits == "0" || !digits.starts_with('0'))
        && digits.bytes().all(|b| b.is_ascii_digit());
    if is_canonical_int && let Ok(num) = val_trimmed.parse::<i64>() {
        return serde_json::Value::Number(num.into());
    }
    serde_json::Value::String(val_trimmed.to_owned())
}

pub(crate) fn parse_minicpm_xml_args_to_json_str(raw: &str) -> String {
    parse_minicpm_xml_args_streaming(raw, true)
}

pub(crate) fn parse_minicpm_xml_args_streaming(raw: &str, is_closing: bool) -> String {
    let mut entries: Vec<(String, serde_json::Value)> = Vec::new();
    let mut cursor = 0;

    while let Some(p_start_rel) = raw
        .get(cursor..)
        .and_then(|r| r.find(super::super::TAG_MINICPM_PARAM_START))
    {
        let p_start = cursor
            .saturating_add(p_start_rel)
            .saturating_add(super::super::TAG_MINICPM_PARAM_START.len());
        let Some(p_gt_rel) = raw.get(p_start..).and_then(|r| r.find('>')) else {
            break;
        };
        let p_gt = p_start.saturating_add(p_gt_rel);
        let Some(key_raw) = raw.get(p_start..p_gt) else {
            break;
        };
        let key = key_raw.trim().trim_matches(['"', '\'']).trim().to_owned();

        let v_start = p_gt.saturating_add(1);
        let Some(v_end_rel) = raw
            .get(v_start..)
            .and_then(|r| r.find(super::super::TAG_MINICPM_PARAM_END))
        else {
            break;
        };
        let v_end = v_start.saturating_add(v_end_rel);
        let Some(val_raw) = raw.get(v_start..v_end) else {
            break;
        };
        let val_trimmed = val_raw.trim();
        let val = if let Some(cdata_body) = val_trimmed
            .strip_prefix(super::super::CDATA_OPEN)
            .and_then(|s| s.strip_suffix(super::super::CDATA_CLOSE))
        {
            serde_json::Value::String(cdata_body.to_owned())
        } else {
            parse_unquoted_xml_scalar(val_trimmed)
        };
        if !key.is_empty() {
            entries.push((key, val));
        }
        cursor = v_end.saturating_add(super::super::TAG_MINICPM_PARAM_END.len());
    }

    super::super::format_streaming_json_entries(&entries, is_closing)
}

pub(crate) fn parse_or_repair_arguments(
    raw_args: &str,
    full_call: &str,
) -> Option<serde_json::Value> {
    match parse_arguments_outcome(raw_args, full_call) {
        ArgumentsOutcome::Parsed { value, .. } => Some(value),
        ArgumentsOutcome::Unrecoverable => {
            tracing::warn!(
                raw_args,
                "streaming tool call arguments unrecoverable after repair; leaving parsed_arguments as None"
            );
            None
        }
    }
}

pub(crate) fn extract_arguments_object(val: &serde_json::Value) -> Option<serde_json::Value> {
    if val.is_object() {
        return Some(val.clone());
    }
    val.as_str()
        .and_then(|s| match serde_json::from_str::<serde_json::Value>(s) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(error = %err, "Nested string is not valid JSON object");
                None
            }
        })
        .filter(serde_json::Value::is_object)
}

/// Typed result of parsing (and if needed repairing) a tool call's arguments payload (`L164.B.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ArgumentsOutcome {
    /// Arguments parsed, possibly after JSON repair.
    Parsed {
        /// Parsed arguments value (an object unless the model emitted another JSON kind).
        value: serde_json::Value,
        /// Whether JSON repair was needed.
        repaired: bool,
    },
    /// Arguments text is present but not valid JSON even after repair.
    Unrecoverable,
}

pub(crate) fn parse_arguments_outcome(raw_args: &str, full_call: &str) -> ArgumentsOutcome {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        let full_obj = match serde_json::from_str::<serde_json::Value>(full_call.trim()) {
            Ok(full_val) => full_val
                .get(super::super::JSON_KEY_ARGUMENTS)
                .cloned()
                .and_then(|args| extract_arguments_object(&args)),
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "Full call is not valid JSON during empty raw_args check"
                );
                None
            }
        };
        if let Some(obj) = full_obj {
            return ArgumentsOutcome::Parsed {
                value: obj,
                repaired: false,
            };
        }
        return ArgumentsOutcome::Parsed {
            value: serde_json::Value::Object(serde_json::Map::new()),
            repaired: false,
        };
    }

    // 1. Try directly parsing raw_args
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) => {
            let value = match extract_arguments_object(&val) {
                Some(obj) => obj,
                None => val,
            };
            let full_trimmed = full_call.trim();
            let repaired = if full_trimmed.starts_with('{') {
                match serde_json::from_str::<serde_json::Value>(full_trimmed) {
                    Ok(_) => false,
                    Err(err) => {
                        tracing::trace!(error = %err, "Full JSON tool call required repair");
                        true
                    }
                }
            } else {
                false
            };
            return ArgumentsOutcome::Parsed { value, repaired };
        }
        Err(parse_err) => {
            tracing::trace!(
                error = %parse_err,
                "Direct JSON parse of raw_args failed, attempting repair"
            );
        }
    }

    // 2. Try repairing raw_args
    let repaired_args = repair_json(trimmed);
    match serde_json::from_str::<serde_json::Value>(&repaired_args) {
        Ok(value) if repair_discarded_content(trimmed, &value) => {
            tracing::trace!("JSON repair of raw_args discarded all content; trying full call");
        }
        Ok(value) => {
            return ArgumentsOutcome::Parsed {
                value,
                repaired: true,
            };
        }
        Err(repair_err) => {
            tracing::trace!(
                error = %repair_err,
                "Repaired raw_args parse failed, attempting full call repair"
            );
        }
    }

    // 3. Try repairing full call
    let repaired_full = repair_json(full_call.trim());
    let full_obj = match serde_json::from_str::<serde_json::Value>(&repaired_full) {
        Ok(full_val) => full_val
            .get(super::super::JSON_KEY_ARGUMENTS)
            .cloned()
            .and_then(|args| extract_arguments_object(&args)),
        Err(err) => {
            tracing::trace!(error = %err, "Repaired full call parse failed");
            None
        }
    };
    match full_obj {
        Some(value) if !repair_discarded_content(trimmed, &value) => ArgumentsOutcome::Parsed {
            value,
            repaired: true,
        },
        Some(_) | None => ArgumentsOutcome::Unrecoverable,
    }
}

/// `true` when repair turned a non-empty arguments payload into an empty object, i.e. every
/// argument the model wrote was silently dropped (`L164.B.1`).
pub(crate) fn repair_discarded_content(raw_args: &str, repaired: &serde_json::Value) -> bool {
    let inner = raw_args
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim();
    !inner.is_empty() && repaired.as_object().is_some_and(serde_json::Map::is_empty)
}

#[cfg(test)]
mod duplicate_key_tests {
    use super::{
        super::{extract_name_from_raw, extract_name_quoted_fallback},
        parse_minicpm_xml_args_to_json_str, parse_xml_args_to_json_str,
    };

    #[test]
    fn test_xml_and_minicpm_pythonic_scalar_coercion() {
        let xml_raw = "run_task\n<arg_key>dry_run</arg_key><arg_value>True</arg_value><arg_key>force</arg_key><arg_value>False</arg_value><arg_key>filter</arg_key><arg_value>None</arg_value><arg_key>retries</arg_key><arg_value>3</arg_value>";
        let xml_json: serde_json::Value =
            serde_json::from_str(&parse_xml_args_to_json_str(xml_raw))
                .expect("XML Pythonic scalars must produce valid JSON");
        assert_eq!(
            xml_json.get("dry_run"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(xml_json.get("force"), Some(&serde_json::Value::Bool(false)));
        assert_eq!(xml_json.get("filter"), Some(&serde_json::Value::Null));
        assert_eq!(
            xml_json.get("retries").and_then(serde_json::Value::as_i64),
            Some(3)
        );

        let minicpm_raw = r#"<function name="run_task"><param name="dry_run">True</param><param name="force">False</param><param name="filter">None</param><param name="extra">NULL</param></function>"#;
        let minicpm_json: serde_json::Value =
            serde_json::from_str(&parse_minicpm_xml_args_to_json_str(minicpm_raw))
                .expect("MiniCPM Pythonic scalars must produce valid JSON");
        assert_eq!(
            minicpm_json.get("dry_run"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(
            minicpm_json.get("force"),
            Some(&serde_json::Value::Bool(false))
        );
        assert_eq!(minicpm_json.get("filter"), Some(&serde_json::Value::Null));
        assert_eq!(minicpm_json.get("extra"), Some(&serde_json::Value::Null));
    }

    #[test]
    fn test_parse_xml_args_duplicate_key_does_not_panic_and_keeps_last_value() {
        let raw = "get_weather\n<arg_key>city</arg_key><arg_value>Zurich</arg_value><arg_key>city</arg_key><arg_value>Bern</arg_value>";
        let json_str = parse_xml_args_to_json_str(raw);
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("duplicate XML arg keys must yield valid JSON");
        assert_eq!(
            parsed.get("city").and_then(serde_json::Value::as_str),
            Some("Bern")
        );
    }

    #[test]
    fn test_extract_name_quoted_fallback_prefers_top_level_and_ignores_value_literals() {
        assert_eq!(
            extract_name_quoted_fallback(
                r#"{"arguments": {"name": "nested_arg"}, "tool_name": "shell""#
            )
            .as_deref(),
            Some("shell")
        );
        assert_eq!(
            extract_name_from_raw(r#"{"arguments": {"name": "nested_arg"}, "name": "read_file"}"#)
                .as_deref(),
            Some("read_file")
        );
        assert_eq!(
            extract_name_from_raw(
                r#"{"arguments": {"name": "arg"}, "function": {"name": "real"}}"#
            )
            .as_deref(),
            Some("real")
        );
        assert_eq!(
            extract_name_from_raw(r#"{"arguments": {"name": "arg"}, "function": {"name": "real""#)
                .as_deref(),
            Some("real")
        );
        assert_eq!(
            extract_name_quoted_fallback(
                r#"{"field": "name", "other": "wrong_val", "tool_name": "search_code""#
            )
            .as_deref(),
            Some("search_code")
        );
        assert_eq!(
            extract_name_quoted_fallback(r#"{"name": "", "tool_name": "fallback_tool""#).as_deref(),
            Some("fallback_tool")
        );
    }
}
