#![forbid(unsafe_code)]
//! Single and arrayed JSON/XML tool-call extraction helpers.

use super::{
    ArgumentsOutcome, JSON_OBJECT_START, MalformedToolCall, MalformedToolCallReason,
    ParsedToolCall, TAG_ARG_KEY_START, TAG_TOOL_CALL_START, ToolCallIdAllocator, ToolCallParse,
    extract_arguments_str, extract_name_from_raw, parse_arguments_outcome,
    parse_tool_calls_outcome, positional_tool_call_id, repair_json, strip_fences,
};

/// Parses all tool calls from a complete text string starting with a custom index offset.
///
/// Malformed blocks are reported with `tracing::warn!` and excluded; use
/// [`parse_tool_calls_outcome`] to receive them as typed [`MalformedToolCall`]s.
#[must_use]
pub fn parse_tool_calls_with_offset(
    text: &str,
    start_index: usize,
) -> (String, Vec<ParsedToolCall>) {
    let outcome = parse_tool_calls_outcome(text, start_index, &positional_tool_call_id);
    for malformed in &outcome.malformed {
        tracing::warn!(
            reason = malformed.reason.as_str(),
            name = ?malformed.name,
            excerpt = %malformed.raw_excerpt,
            "malformed tool call excluded from legacy parse_tool_calls result"
        );
    }
    (outcome.clean_text, outcome.calls)
}

/// Parses all tool calls from a complete text string, returning remaining content and tool calls.
#[must_use]
pub fn parse_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    parse_tool_calls_with_offset(text, 0)
}

/// Parses one block (single call or JSON array batch) into `outcome`, returning the next free index.
pub(super) fn parse_one_or_batch_tool_calls(
    raw: &str,
    start_index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    let trimmed = strip_fences(raw);
    if trimmed.starts_with('[') {
        let parsed_arr = serde_json::from_str::<serde_json::Value>(trimmed).or_else(|err| {
            tracing::debug!(error = %err, "batch tool call array needs JSON repair");
            serde_json::from_str::<serde_json::Value>(&repair_json(trimmed))
        });
        match parsed_arr {
            Ok(serde_json::Value::Array(items)) if !items.is_empty() => {
                let mut idx = start_index;
                for item in items {
                    let item_raw = item.to_string();
                    idx = push_single_tool_call(&item_raw, idx, allocate_id, outcome);
                }
                return idx;
            }
            Ok(other) => {
                tracing::debug!(
                    kind = ?std::mem::discriminant(&other),
                    "bracketed tool call block is not a non-empty JSON array; parsing as single call"
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "Candidate JSON array tool call failed serde parse");
            }
        }
    }
    if trimmed.contains(TAG_TOOL_CALL_START) {
        let mut candidates = Vec::new();
        for segment in trimmed.split(TAG_TOOL_CALL_START) {
            let seg = strip_fences(segment).trim();
            if seg.is_empty() {
                continue;
            }
            match parse_single_tool_call(seg, start_index, allocate_id) {
                Ok(mut call) => {
                    call.was_repaired = true;
                    candidates.push(call);
                }
                Err(err) => {
                    tracing::debug!(error = ?err, "Skipping unparseable split tool_call segment");
                }
            }
        }
        if candidates.len() > 1
            && candidates
                .iter()
                .any(|c| c.arguments.as_object().is_some_and(|m| !m.is_empty()))
        {
            candidates.retain(|c| c.arguments.as_object().is_some_and(|m| !m.is_empty()));
        }
        if !candidates.is_empty() {
            let mut idx = start_index;
            for mut call in candidates {
                call.id = allocate_id(idx);
                call.index = idx;
                outcome.calls.push(call);
                idx = idx.saturating_add(1);
            }
            return idx;
        }
    }
    push_single_tool_call(trimmed, start_index, allocate_id, outcome)
}

pub(super) fn push_single_tool_call(
    raw: &str,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    match parse_single_tool_call(raw, index, allocate_id) {
        Ok(call) => {
            outcome.calls.push(call);
            index.saturating_add(1)
        }
        Err(malformed) => {
            outcome.malformed.push(malformed);
            index
        }
    }
}

pub(super) fn parse_single_tool_call(
    raw: &str,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
) -> Result<ParsedToolCall, MalformedToolCall> {
    let raw = if let Some(nested_pos) = raw.rfind(TAG_TOOL_CALL_START)
        && let Some(prefix) = raw.get(..nested_pos)
        && !prefix.contains(JSON_OBJECT_START)
        && !prefix.contains(TAG_ARG_KEY_START)
        && let Some(inner) = raw.get(nested_pos + TAG_TOOL_CALL_START.len()..)
    {
        inner.trim()
    } else {
        raw
    };
    let Some(name) = extract_name_from_raw(raw) else {
        return Err(MalformedToolCall::new(
            None,
            MalformedToolCallReason::MissingName,
            raw,
        ));
    };
    let raw_args = extract_arguments_str(raw);
    let (arguments, was_repaired) = match parse_arguments_outcome(&raw_args, raw) {
        ArgumentsOutcome::Parsed { value, repaired } if value.is_object() => (value, repaired),
        ArgumentsOutcome::Parsed { .. } => {
            return Err(MalformedToolCall::new(
                Some(name),
                MalformedToolCallReason::ArgumentsNotObject,
                raw,
            ));
        }
        ArgumentsOutcome::Unrecoverable => {
            return Err(MalformedToolCall::new(
                Some(name),
                MalformedToolCallReason::UnparseableArguments,
                raw,
            ));
        }
    };

    Ok(ParsedToolCall {
        id: allocate_id(index),
        index,
        name,
        arguments_raw: raw_args,
        arguments,
        was_repaired,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{tool::ToolSpec, types::ToolName};

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    pub(super) struct SampleFileReadArgs {
        pub(super) path: String,
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    pub(super) struct SampleFileWriteArgs {
        pub(super) path: String,
        pub(super) content: String,
    }

    fn sample_fs_specs() -> Vec<ToolSpec> {
        vec![
            ToolSpec::from_schema::<SampleFileReadArgs>(ToolName::new("file_read"), "Read file"),
            ToolSpec::from_schema::<SampleFileWriteArgs>(ToolName::new("file_write"), "Write file"),
        ]
    }

    #[test]
    fn recovers_corrupted_tool_name_via_unique_schema_match() {
        let raw = "<tool_call>\n`\\ime\n{\"path\": \"/tmp/l170_probe.txt\", \"content\": \"ok\"}\n</tool_call>";
        let mut outcome = parse_tool_calls_outcome(raw, 0, &positional_tool_call_id);
        assert_eq!(outcome.calls.len(), 0);
        assert_eq!(outcome.malformed.len(), 1);

        let specs = sample_fs_specs();
        outcome.try_recover_unmatched_tool_calls(&specs, 0, &positional_tool_call_id);
        assert_eq!(outcome.malformed.len(), 0);
        assert_eq!(outcome.calls.len(), 1);
        assert_eq!(outcome.calls[0].name, "file_write");
        let typed_write: SampleFileWriteArgs =
            serde_json::from_value(outcome.calls[0].arguments.clone())
                .expect("write args must deserialize");
        assert_eq!(typed_write.path, "/tmp/l170_probe.txt");
        assert_eq!(typed_write.content, "ok");
        let sample_read = SampleFileReadArgs {
            path: typed_write.path,
        };
        assert_eq!(sample_read.path, "/tmp/l170_probe.txt");
    }

    #[test]
    fn parses_prefix_line_tool_call_with_flat_json_arguments() {
        let raw = "<tool_call>\nfile_write\n{\"path\": \"/tmp/a.txt\", \"content\": \"hello\"}\n</tool_call>";
        let outcome = parse_tool_calls_outcome(raw, 0, &positional_tool_call_id);
        assert_eq!(outcome.malformed.len(), 0);
        assert_eq!(outcome.calls.len(), 1);
        assert_eq!(outcome.calls[0].name, "file_write");
        assert_eq!(outcome.calls[0].arguments["path"], "/tmp/a.txt");
        assert_eq!(outcome.calls[0].arguments["content"], "hello");
    }

    #[test]
    fn recovers_namespace_prefixed_and_nested_tool_calls() {
        let probe_path = concat!("/", "home/user/l170_probe.txt");
        let raw = format!(
            "<tool_call>file_write **content** stub\n\n<tool_call>file_system_tracked_file_write\n<arg_key>path</arg_key>\n<arg_value>{probe_path}</arg_value>\n<arg_key>content</arg_key>\n<arg_value>ok</arg_value>\n</tool_call>"
        );
        let mut outcome = parse_tool_calls_outcome(&raw, 0, &positional_tool_call_id);
        assert_eq!(outcome.malformed.len(), 0);
        assert_eq!(outcome.calls.len(), 1);
        assert_eq!(outcome.calls[0].name, "file_system_tracked_file_write");

        let specs = sample_fs_specs();
        outcome.try_recover_unmatched_tool_calls(&specs, 0, &positional_tool_call_id);
        assert_eq!(outcome.calls[0].name, "file_write");
        assert_eq!(outcome.calls[0].arguments["path"], probe_path);
        assert_eq!(outcome.calls[0].arguments["content"], "ok");

        let stub_raw = "<tool_call>tool_underbound_attitude\n\n<tool_call>file_write\n<arg_key>path</arg_key>\n<arg_value>l170_probe.txt</arg_value>\n<arg_key>content</arg_key>\n<arg_value>ok</arg_value>\n</tool_call>";
        let mut stub_outcome = parse_tool_calls_outcome(stub_raw, 0, &positional_tool_call_id);
        stub_outcome.try_recover_unmatched_tool_calls(&specs, 0, &positional_tool_call_id);
        assert_eq!(stub_outcome.calls.len(), 1);
        assert_eq!(stub_outcome.calls[0].name, "file_write");
        assert_eq!(stub_outcome.calls[0].arguments["path"], "l170_probe.txt");
    }

    #[test]
    fn parses_minicpm_xml_function_and_cdata_tool_calls() {
        let raw_read =
            r#"<function name="read_file"><param name="path">hello.txt</param></function>"#;
        let read_outcome = parse_tool_calls_outcome(raw_read, 0, &positional_tool_call_id);
        assert_eq!(read_outcome.malformed.len(), 0);
        assert_eq!(read_outcome.calls.len(), 1);
        assert_eq!(read_outcome.calls[0].name, "read_file");
        assert_eq!(read_outcome.calls[0].arguments["path"], "hello.txt");

        let raw_cdata = "<function name=\"write_file\"><param name=\"path\">notes.txt</param><param name=\"content\"><![CDATA[line 1 <tag>\nline 2 & more]]></param></function>";
        let cdata_outcome = parse_tool_calls_outcome(raw_cdata, 0, &positional_tool_call_id);
        assert_eq!(cdata_outcome.malformed.len(), 0);
        assert_eq!(cdata_outcome.calls.len(), 1);
        assert_eq!(cdata_outcome.calls[0].name, "write_file");
        assert_eq!(cdata_outcome.calls[0].arguments["path"], "notes.txt");
        assert_eq!(
            cdata_outcome.calls[0].arguments["content"],
            "line 1 <tag>\nline 2 & more"
        );
    }

    #[test]
    fn streams_multi_param_qwen_and_minicpm_xml_into_valid_concatenated_json() {
        let cases = [
            (
                "<tool_call><function=write_file><parameter=path>z.txt</parameter><parameter=content>alpha</parameter></function></tool_call>",
                "write_file",
                "z.txt",
                "alpha",
            ),
            (
                "<function name=\"write_file\"><param name=\"path\">z.txt</param><param name=\"content\"><![CDATA[alpha\nbeta]]></param></function>",
                "write_file",
                "z.txt",
                "alpha\nbeta",
            ),
            (
                "<tool_call>write_file\n<arg_key>path</arg_key><arg_value>z.txt</arg_value><arg_key>content</arg_key><arg_value>alpha</arg_value></tool_call>",
                "write_file",
                "z.txt",
                "alpha",
            ),
        ];

        for (stream_src, expected_name, expected_path, expected_content) in cases {
            let mut parser = crate::parser::StreamingToolParser::new();
            let mut concatenated_deltas = String::new();
            let mut discovered_name: Option<String> = None;

            for byte in stream_src.as_bytes() {
                for ev in parser.push_bytes(std::slice::from_ref(byte)) {
                    if let crate::parser::StreamEvent::ToolCall(delta) = ev {
                        if discovered_name.is_none() && delta.name.is_some() {
                            discovered_name = delta.name;
                        }
                        concatenated_deltas.push_str(&delta.arguments_delta);
                    }
                }
            }
            for ev in parser.finish() {
                if let crate::parser::StreamEvent::ToolCall(delta) = ev {
                    if discovered_name.is_none() && delta.name.is_some() {
                        discovered_name = delta.name;
                    }
                    concatenated_deltas.push_str(&delta.arguments_delta);
                }
            }

            assert_eq!(discovered_name.as_deref(), Some(expected_name));
            let parsed: serde_json::Value = serde_json::from_str(&concatenated_deltas)
                .expect("concatenated streaming arguments_delta must be valid JSON");
            assert_eq!(parsed["path"], expected_path);
            assert_eq!(parsed["content"], expected_content);
        }
    }
}
