//! `GigaChat` 4 GCML tool-call streaming and batch parser (`L201`).
//!
//! Parses `<｜GCML｜tool_calls>` wrappers, `<｜GCML｜invoke name="...">` invocations, and
//! typed `<｜GCML｜parameter name="..." string="true|false">...</｜GCML｜parameter>` entries.

#![forbid(unsafe_code)]

use crate::{
    parser::{
        MalformedToolCallReason, ToolCallDelta,
        json_repair::{is_valid_or_namespaced_tool_name, repair_json},
    },
    types::ToolCallId,
};

/// `GigaChat` 4 GCML opening tool-calls wrapper tag (`<｜GCML｜tool_calls>`).
pub const TAG_GCML_TOOL_CALLS_OPEN: &str = "<\u{ff5c}GCML\u{ff5c}tool_calls>";
/// `GigaChat` 4 GCML closing tool-calls wrapper tag (`</｜GCML｜tool_calls>`).
pub const TAG_GCML_TOOL_CALLS_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}tool_calls>";
/// `GigaChat` 4 GCML opening invoke tag prefix (`<｜GCML｜invoke `).
pub const TAG_GCML_INVOKE_OPEN_PREFIX: &str = "<\u{ff5c}GCML\u{ff5c}invoke ";
/// `GigaChat` 4 GCML closing invoke tag (`</｜GCML｜invoke>`).
pub const TAG_GCML_INVOKE_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}invoke>";
/// `GigaChat` 4 GCML opening parameter tag prefix (`<｜GCML｜parameter `).
pub const TAG_GCML_PARAM_OPEN_PREFIX: &str = "<\u{ff5c}GCML\u{ff5c}parameter ";
/// `GigaChat` 4 GCML closing parameter tag (`</｜GCML｜parameter>`).
pub const TAG_GCML_PARAM_CLOSE: &str = "</\u{ff5c}GCML\u{ff5c}parameter>";

const ATTR_NAME: &str = "name";
const ATTR_STRING: &str = "string";
const BOOL_TRUE_LOWER: &str = "true";
const BOOL_FALSE_LOWER: &str = "false";
const PYTHON_TRUE: &str = "True";
const PYTHON_FALSE: &str = "False";
const PYTHON_NONE: &str = "None";
const EMPTY_JSON_OBJ: &str = "{}";

/// Typed outcome of parsing one `<｜GCML｜invoke ...>...</｜GCML｜invoke>` body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GcmlInvokeParseOutcome {
    /// Successfully parsed tool name and JSON arguments object.
    Parsed {
        /// Validated tool name.
        name: String,
        /// Structured JSON object arguments.
        arguments: serde_json::Value,
        /// Canonical JSON string of `arguments`.
        arguments_json: String,
        /// Whether any non-string parameter required JSON repair.
        was_repaired: bool,
    },
    /// Invocation could not be parsed cleanly.
    Malformed {
        /// Extracted tool name if available before the failure.
        name: Option<String>,
        /// Typed failure reason.
        reason: MalformedToolCallReason,
    },
}

fn find_tag_close_gt(input: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '>' {
            return Some(idx);
        }
    }
    None
}

fn extract_xml_attr<'a>(attrs: &'a str, target_name: &str) -> Option<&'a str> {
    let mut rest = attrs.trim();
    while !rest.is_empty() {
        let eq_pos = rest.find('=')?;
        let key_part = rest.get(..eq_pos)?.trim();
        let attr_key = key_part.split_whitespace().last().unwrap_or("");
        let after_eq = rest.get(eq_pos.saturating_add(1)..)?.trim_start();
        let (val, remainder) =
            if let Some(quote) = after_eq.chars().next().filter(|&c| c == '"' || c == '\'') {
                let quoted_body = after_eq.get(quote.len_utf8()..)?;
                let end_q = quoted_body.find(quote)?;
                let v = quoted_body.get(..end_q)?;
                let rem = quoted_body
                    .get(end_q.saturating_add(quote.len_utf8())..)
                    .unwrap_or("");
                (v, rem)
            } else {
                let end_tok = after_eq.find(char::is_whitespace).unwrap_or(after_eq.len());
                let v = after_eq.get(..end_tok)?;
                let rem = after_eq.get(end_tok..).unwrap_or("");
                (v, rem)
            };
        if attr_key.eq_ignore_ascii_case(target_name) {
            return Some(val);
        }
        rest = remainder.trim_start();
    }
    None
}

fn parse_gcml_non_string_value(raw_val: &str) -> Option<(serde_json::Value, bool)> {
    let trimmed = raw_val.trim();
    if trimmed.is_empty() {
        return None;
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(v) => Some((v, false)),
        Err(first_err) => {
            if trimmed == PYTHON_TRUE {
                return Some((serde_json::Value::Bool(true), true));
            }
            if trimmed == PYTHON_FALSE {
                return Some((serde_json::Value::Bool(false), true));
            }
            if trimmed == PYTHON_NONE {
                return Some((serde_json::Value::Null, true));
            }
            if !trimmed.starts_with(['{', '[', '"', '\'']) {
                tracing::debug!(
                    first_error = %first_err,
                    raw = trimmed,
                    "GCML string=\"false\" parameter is not a JSON value"
                );
                return None;
            }
            let repaired = repair_json(trimmed);
            match serde_json::from_str::<serde_json::Value>(&repaired) {
                Ok(v) => Some((v, true)),
                Err(repair_err) => {
                    tracing::debug!(
                        first_error = %first_err,
                        repair_error = %repair_err,
                        raw = trimmed,
                        "GCML string=\"false\" parameter failed JSON parse and repair"
                    );
                    None
                }
            }
        }
    }
}

/// Extracts a candidate tool name from a partial or malformed GCML invoke block.
#[must_use]
pub fn extract_gcml_candidate_name(raw: &str) -> Option<String> {
    let body = raw
        .trim_start()
        .strip_prefix(TAG_GCML_INVOKE_OPEN_PREFIX)
        .unwrap_or(raw);
    let header = match find_tag_close_gt(body) {
        Some(gt) => body.get(..gt).unwrap_or(body),
        None => body,
    };
    let name = extract_xml_attr(header, ATTR_NAME)?.trim();
    is_valid_or_namespaced_tool_name(name).then(|| name.to_owned())
}

/// Parses a single `<｜GCML｜invoke ...>...</｜GCML｜invoke>` body into a typed [`GcmlInvokeParseOutcome`].
#[must_use]
pub fn parse_gcml_invoke_outcome(raw: &str) -> GcmlInvokeParseOutcome {
    let trimmed_start = raw.trim_start();
    let without_open = trimmed_start
        .strip_prefix(TAG_GCML_INVOKE_OPEN_PREFIX)
        .unwrap_or(trimmed_start);
    let Some(gt_pos) = find_tag_close_gt(without_open) else {
        return GcmlInvokeParseOutcome::Malformed {
            name: extract_gcml_candidate_name(raw),
            reason: MalformedToolCallReason::MissingName,
        };
    };
    let header_attrs = without_open.get(..gt_pos).unwrap_or("");
    let Some(raw_name) = extract_xml_attr(header_attrs, ATTR_NAME).map(str::trim) else {
        return GcmlInvokeParseOutcome::Malformed {
            name: None,
            reason: MalformedToolCallReason::MissingName,
        };
    };
    if !is_valid_or_namespaced_tool_name(raw_name) {
        return GcmlInvokeParseOutcome::Malformed {
            name: None,
            reason: MalformedToolCallReason::MissingName,
        };
    }
    let name = raw_name.to_owned();
    let inner = without_open
        .get(gt_pos.saturating_add(1)..)
        .unwrap_or("")
        .strip_suffix(TAG_GCML_INVOKE_CLOSE)
        .unwrap_or_else(|| without_open.get(gt_pos.saturating_add(1)..).unwrap_or(""));

    let mut args_map = serde_json::Map::new();
    let mut was_repaired = false;
    let mut cursor = 0usize;
    while let Some(rest) = inner.get(cursor..) {
        let Some(param_rel) = rest.find(TAG_GCML_PARAM_OPEN_PREFIX) else {
            break;
        };
        let after_prefix = cursor
            .saturating_add(param_rel)
            .saturating_add(TAG_GCML_PARAM_OPEN_PREFIX.len());
        let param_tail = inner.get(after_prefix..).unwrap_or("");
        let Some(param_gt) = find_tag_close_gt(param_tail) else {
            return GcmlInvokeParseOutcome::Malformed {
                name: Some(name),
                reason: MalformedToolCallReason::UnparseableArguments,
            };
        };
        let param_attrs = param_tail.get(..param_gt).unwrap_or("");
        let Some(param_name) = extract_xml_attr(param_attrs, ATTR_NAME)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return GcmlInvokeParseOutcome::Malformed {
                name: Some(name),
                reason: MalformedToolCallReason::UnparseableArguments,
            };
        };
        let string_flag = extract_xml_attr(param_attrs, ATTR_STRING).map(str::trim);
        let val_start = after_prefix.saturating_add(param_gt).saturating_add(1);
        let after_val_open = inner.get(val_start..).unwrap_or("");
        let Some(close_rel) = after_val_open.find(TAG_GCML_PARAM_CLOSE) else {
            return GcmlInvokeParseOutcome::Malformed {
                name: Some(name),
                reason: MalformedToolCallReason::UnparseableArguments,
            };
        };
        let raw_val = after_val_open.get(..close_rel).unwrap_or("");
        let parsed_val = if string_flag.is_some_and(|s| s.eq_ignore_ascii_case(BOOL_TRUE_LOWER)) {
            serde_json::Value::String(raw_val.to_owned())
        } else if string_flag.is_some_and(|s| s.eq_ignore_ascii_case(BOOL_FALSE_LOWER)) {
            let Some((val, repaired)) = parse_gcml_non_string_value(raw_val) else {
                return GcmlInvokeParseOutcome::Malformed {
                    name: Some(name),
                    reason: MalformedToolCallReason::UnparseableArguments,
                };
            };
            was_repaired |= repaired;
            val
        } else {
            match serde_json::from_str::<serde_json::Value>(raw_val.trim()) {
                Ok(val) => val,
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        param = param_name,
                        "untyped GCML parameter parsed as string"
                    );
                    serde_json::Value::String(raw_val.to_owned())
                }
            }
        };
        args_map.insert(param_name.to_owned(), parsed_val);
        cursor = val_start
            .saturating_add(close_rel)
            .saturating_add(TAG_GCML_PARAM_CLOSE.len());
    }

    let arguments = serde_json::Value::Object(args_map);
    let arguments_json = match serde_json::to_string(&arguments) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, tool = %name, "failed serializing GCML tool arguments");
            EMPTY_JSON_OBJ.to_owned()
        }
    };
    GcmlInvokeParseOutcome::Parsed {
        name,
        arguments,
        arguments_json,
        was_repaired,
    }
}

/// Parses a single `<｜GCML｜invoke ...>...</｜GCML｜invoke>` body into a streaming [`ToolCallDelta`].
#[must_use]
pub fn parse_gcml_invoke_body(raw: &str, index: usize) -> Option<ToolCallDelta> {
    match parse_gcml_invoke_outcome(raw) {
        GcmlInvokeParseOutcome::Parsed {
            name,
            arguments,
            arguments_json,
            ..
        } => Some(ToolCallDelta {
            id: ToolCallId::new(format!("call_{index}")),
            index,
            name: Some(name),
            arguments_delta: arguments_json.clone(),
            arguments_buffer: arguments_json,
            is_complete: true,
            parsed_arguments: Some(arguments),
        }),
        GcmlInvokeParseOutcome::Malformed { name, reason } => {
            tracing::debug!(?name, ?reason, "GCML invoke body failed to parse");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{
        ParserDialect, StreamEvent, StreamingToolParser, TemplateDiffAnalyzer,
        coalesce_stream_events, parse_tool_calls, parse_tool_calls_outcome, verify_dialect_corpus,
    };

    #[test]
    fn parses_gcml_typed_parameters_preserving_string_true_and_json_false() {
        let raw = concat!(
            "<think>Need weather and numeric flags.</think>\n\n",
            "<｜GCML｜tool_calls>\n",
            "<｜GCML｜invoke name=\"get_weather\">\n",
            "<｜GCML｜parameter name=\"city\" string=\"true\">Zurich</｜GCML｜parameter>\n",
            "<｜GCML｜parameter name=\"zip_code\" string=\"true\">8001</｜GCML｜parameter>\n",
            "<｜GCML｜parameter name=\"days\" string=\"false\">3</｜GCML｜parameter>\n",
            "<｜GCML｜parameter name=\"metric\" string=\"false\">true</｜GCML｜parameter>\n",
            "<｜GCML｜parameter name=\"tags\" string=\"false\">[\"rain\",\"sun\"]</｜GCML｜parameter>\n",
            "</｜GCML｜invoke>\n",
            "<｜GCML｜invoke name=\"get_time\">\n",
            "</｜GCML｜invoke>\n",
            "</｜GCML｜tool_calls>"
        );

        // 1. Batch parser
        let (clean, calls) = parse_tool_calls(raw);
        assert!(
            clean.trim().is_empty(),
            "clean text must be empty: {clean:?}"
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], serde_json::json!("Zurich"));
        assert_eq!(
            calls[0].arguments["zip_code"],
            serde_json::json!("8001"),
            "string=\"true\" numeric text must remain a JSON string"
        );
        assert_eq!(calls[0].arguments["days"], serde_json::json!(3));
        assert_eq!(calls[0].arguments["metric"], serde_json::json!(true));
        assert_eq!(
            calls[0].arguments["tags"],
            serde_json::json!(["rain", "sun"])
        );
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments, serde_json::json!({}));

        // 2. Streaming parser across byte-by-byte UTF-8 chunks (splitting 3-byte U+FF5C `｜`)
        let mut parser = StreamingToolParser::new().with_dialect(ParserDialect::GigaChat4Gcml);
        let mut streamed = Vec::new();
        for b in raw.as_bytes() {
            streamed.extend(parser.push_bytes(std::slice::from_ref(b)));
        }
        streamed.extend(parser.finish());
        let coalesced = coalesce_stream_events(streamed);

        let reasoning: String = coalesced
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Reasoning(r) => Some(r.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Need weather and numeric flags.");

        let streamed_calls: Vec<_> = coalesced
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(streamed_calls.len(), 2);
        assert_eq!(streamed_calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            streamed_calls[0].parsed_arguments,
            Some(calls[0].arguments.clone())
        );
        assert_eq!(streamed_calls[1].name.as_deref(), Some("get_time"));
        assert_eq!(
            streamed_calls[1].parsed_arguments,
            Some(serde_json::json!({}))
        );
    }

    #[test]
    fn reports_malformed_gcml_non_string_parameter_and_passes_analyzer_and_corpus() {
        let bad = concat!(
            "<｜GCML｜tool_calls>\n",
            "<｜GCML｜invoke name=\"calc\">\n",
            "<｜GCML｜parameter name=\"x\" string=\"false\">not valid json {{{</｜GCML｜parameter>\n",
            "</｜GCML｜invoke>\n",
            "</｜GCML｜tool_calls>"
        );
        let outcome = parse_tool_calls_outcome(bad, 0, &|idx| ToolCallId::new(format!("c_{idx}")));
        assert_eq!(outcome.calls.len(), 0);
        assert_eq!(outcome.malformed.len(), 1);
        assert_eq!(outcome.malformed[0].name.as_deref(), Some("calc"));
        assert_eq!(
            outcome.malformed[0].reason,
            MalformedToolCallReason::UnparseableArguments
        );

        let analyzer = TemplateDiffAnalyzer::new();
        let spec = analyzer
            .analyze_dialect(ParserDialect::GigaChat4Gcml)
            .expect("analyze GigaChat4Gcml dialect");
        assert_eq!(spec.call_open, TAG_GCML_INVOKE_OPEN_PREFIX);
        assert_eq!(spec.call_close, TAG_GCML_INVOKE_CLOSE);
        assert_eq!(spec.reasoning_open.as_deref(), Some("<think>"));
        assert_eq!(spec.reasoning_close.as_deref(), Some("</think>"));

        let verified = verify_dialect_corpus(ParserDialect::GigaChat4Gcml)
            .expect("verify GigaChat4Gcml corpus");
        assert!(verified >= 4);
        let agreed = analyzer
            .verify_corpus_agreement(ParserDialect::GigaChat4Gcml)
            .expect("verify GigaChat4Gcml corpus spec agreement");
        assert_eq!(agreed, verified);
    }
}
