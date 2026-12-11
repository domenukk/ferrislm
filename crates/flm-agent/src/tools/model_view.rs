//! Model-facing view of first-party tool results.
//!
//! First-party tools return one JSON object that serves both the UI (diff viewers, file cards,
//! actor badges, edit-ledger bookkeeping) and the model. The conversation keeps the full object
//! for the UI; `model_facing_tool_output` drops the presentational keys before a result is
//! rendered into a prompt, so a small `file_write` costs the model a few dozen tokens instead of
//! several hundred (the diff, hunk list, and file content would otherwise appear several times).

use std::borrow::Cow;

use serde_json::{Map, Value};

use crate::{ContentPart, Message};

/// Key every first-party file tool result carries; results without it or a first-party
/// visualization (MCP servers, plugins, plain text) are passed to the model unchanged.
pub const FIRST_PARTY_RESULT_MARKER_KEY: &str = "actor_badge";

/// `kind` tags of [`super::visualization::ToolVisualizationPayload`]; a top-level `visualization`
/// with one of them also marks a first-party result (shell results carry no actor badge).
pub const FIRST_PARTY_VISUALIZATION_KINDS: [&str; 4] =
    ["file_view", "file_diff", "shell_command", "subagent_tree"];

/// Presentational keys of first-party tool results, removed at the top level and inside `files`
/// entries.
pub const UI_ONLY_TOOL_RESULT_KEYS: [&str; 11] = [
    "visualization",
    "unified_diff",
    "hunks",
    "actor_badge",
    "agent_id",
    "can_revert",
    "ledger_seq",
    "formatter",
    "formatter_ran",
    "formatted",
    "max_line_drift",
];

/// SHA-256 hex characters kept for the model, which passes them back as `expected_sha256`.
pub const MODEL_SHA256_PREFIX_CHARS: usize = 16;

// Edit tools match `expected_sha256` by prefix only from `SHORT_SHA256_HEX_LEN` characters on.
const _: () = assert!(MODEL_SHA256_PREFIX_CHARS >= super::fs::ledger::SHORT_SHA256_HEX_LEN);

const SHA256_KEY: &str = "sha256";
const FILES_KEY: &str = "files";
const VISUALIZATION_KEY: &str = "visualization";
const VISUALIZATION_KIND_KEY: &str = "kind";
const COMBINED_OUTPUT_KEY: &str = "combined_output";
const STDOUT_KEY: &str = "stdout";
const STDERR_KEY: &str = "stderr";
const BLOCK_ID_KEY: &str = "block_id";
const ENGINE_KEY: &str = "engine";

fn is_first_party_result(map: &Map<String, Value>) -> bool {
    map.contains_key(FIRST_PARTY_RESULT_MARKER_KEY)
        || map
            .get(VISUALIZATION_KEY)
            .and_then(|visualization| visualization.get(VISUALIZATION_KIND_KEY))
            .and_then(Value::as_str)
            .is_some_and(|kind| FIRST_PARTY_VISUALIZATION_KINDS.contains(&kind))
}

fn is_terminal_exec_result(map: &Map<String, Value>) -> bool {
    map.contains_key(COMBINED_OUTPUT_KEY)
        && map.contains_key(BLOCK_ID_KEY)
        && map.contains_key(ENGINE_KEY)
        && (map.contains_key(STDOUT_KEY) || map.contains_key(STDERR_KEY))
}

fn strip_ui_keys(map: &mut Map<String, Value>) {
    for key in UI_ONLY_TOOL_RESULT_KEYS {
        map.remove(key);
    }
    if let Some(Value::String(sha)) = map.get_mut(SHA256_KEY)
        && sha.len() > MODEL_SHA256_PREFIX_CHARS
        && sha.is_char_boundary(MODEL_SHA256_PREFIX_CHARS)
    {
        sha.truncate(MODEL_SHA256_PREFIX_CHARS);
    }
}

/// Model-facing form of a tool result `output`.
///
/// Strips presentational keys and shortens SHA-256 digests on first-party JSON results, removes
/// redundant `combined_output` from `TerminalExecResult`, and leaves anything else unchanged.
///
/// The transformation is deterministic, so re-rendering a conversation produces identical prompt
/// tokens and keeps the KV-cache prefix reusable across steps and turns.
#[must_use]
pub fn model_facing_tool_output(output: &str) -> Cow<'_, str> {
    if !output.trim_start().starts_with('{')
        || !(output.contains(FIRST_PARTY_RESULT_MARKER_KEY)
            || output.contains(VISUALIZATION_KEY)
            || output.contains(COMBINED_OUTPUT_KEY))
    {
        return Cow::Borrowed(output);
    }
    let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(output) else {
        return Cow::Borrowed(output);
    };
    let first_party = is_first_party_result(&map);
    let terminal_exec = is_terminal_exec_result(&map);
    if !first_party && !terminal_exec {
        return Cow::Borrowed(output);
    }
    if first_party {
        strip_ui_keys(&mut map);
        let drop_files = match map.get_mut(FILES_KEY) {
            Some(Value::Array(files)) => {
                for file in files.iter_mut() {
                    if let Value::Object(entry) = file {
                        strip_ui_keys(entry);
                    }
                }
                files.is_empty()
            }
            _ => false,
        };
        if drop_files {
            map.remove(FILES_KEY);
        }
    }
    if terminal_exec {
        let removed_combined = map.remove(COMBINED_OUTPUT_KEY);
        debug_assert!(removed_combined.is_some());
    }
    match serde_json::to_string(&Value::Object(map)) {
        Ok(compact) => Cow::Owned(compact),
        Err(err) => {
            tracing::debug!(error = %err, "Keeping the full tool result after model-view serialization failed");
            Cow::Borrowed(output)
        }
    }
}

/// `output` unchanged when it fits in `max_bytes`, else its [`model_facing_tool_output`] form.
///
/// Callers truncate the returned text to `max_bytes` afterwards. Compacting first means an
/// oversized first-party result loses its presentational keys instead of being cut mid-JSON, so
/// the model still gets a parseable result with the fields it acts on.
#[must_use]
pub fn fit_tool_output(output: &str, max_bytes: usize) -> Cow<'_, str> {
    if output.len() <= max_bytes {
        return Cow::Borrowed(output);
    }
    model_facing_tool_output(output)
}

/// Replace every tool result in `message` with its [`model_facing_tool_output`] form.
pub fn compact_tool_results_for_model(message: &mut Message) {
    for part in &mut message.content {
        if let ContentPart::ToolResult { output, .. } = part {
            let compact = match model_facing_tool_output(output) {
                Cow::Owned(compact) => Some(compact),
                Cow::Borrowed(_) => None,
            };
            if let Some(compact) = compact {
                *output = compact;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_facing_tool_output_strips_terminal_exec_combined_output_and_keeps_foreign_json() {
        let terminal_json = serde_json::json!({
            "block_id": 7,
            "engine": "flm_box",
            "command": "cargo test",
            "status": "succeeded",
            "exit_code": 0,
            "stdout": "ok\n",
            "stderr": "",
            "combined_output": "ok\n",
            "duration_ms": 12,
            "diagnostics": []
        })
        .to_string();

        let compacted = model_facing_tool_output(&terminal_json);
        assert!(matches!(compacted, Cow::Owned(_)));
        let parsed: Value = serde_json::from_str(&compacted).expect("valid JSON");
        assert!(parsed.get("combined_output").is_none());
        assert_eq!(parsed["stdout"], "ok\n");
        assert!(matches!(
            model_facing_tool_output(&compacted),
            Cow::Borrowed(_)
        ));

        let foreign = r#"{"combined_output":"keep","stdout":"x"}"#;
        assert!(matches!(
            model_facing_tool_output(foreign),
            Cow::Borrowed(_)
        ));
    }
}
