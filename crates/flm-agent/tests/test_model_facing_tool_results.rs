// verification-level: V5
//! Model-facing tool results: the UI keeps the full first-party payload (diffs, hunks, badges,
//! ledger bookkeeping) while the model receives only the facts it acts on.
#![cfg(test)]

use std::{
    borrow::Cow,
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{
    ContentPart, Decision, Message, MessageId, MessageMeta, ParsedToolCall, Role,
    SharedWorkspaceContext, TOOL_RESULT_MAX_BYTES, ToolCallId, WorkspaceContext,
    agent_loop::{AgentLoop, FinishReason},
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    hardening::execute_single_hardened,
    permission::Permission,
    policy::Policy,
    registry::ToolRegistry,
    tool::{FunctionTool, ToolSpec},
    tools::model_view::{
        MODEL_SHA256_PREFIX_CHARS, compact_tool_results_for_model, fit_tool_output,
        model_facing_tool_output,
    },
    types::{TokenCount, ToolName},
};
use serde_json::{Value, json};

/// `file_write` result captured on an iPhone 16 Pro run (10-byte file).
const DEVICE_FILE_WRITE_RESULT: &str = r#"{"path":"l172_route_probe.txt","bytes_written":10,"status":"written","unified_diff":"--- a/l172_route_probe.txt\n+++ b/l172_route_probe.txt\n@@ -1,0 +1,1 @@\n+route-ok-7\n","lines_added":1,"lines_removed":0,"sha256":"0cde5515dd6b2c53ef19dd6644be441cefcf24e58a628a287dc2bef2d1cdcddb","ledger_seq":1,"actor_badge":"🤖 Main Agent · file_write","append":false,"files_modified":1,"hunks_applied":1,"max_line_drift":0,"files":[],"visualization":{"kind":"file_diff","path":"l172_route_probe.txt","before_content":"","after_content":"route-ok-7","unified_diff":"--- a/l172_route_probe.txt\n+++ b/l172_route_probe.txt\n@@ -1,0 +1,1 @@\n+route-ok-7\n","hunks":[{"header":"@@ -1,0 +1,1 @@","lines":[{"kind":"added","line_number_before":null,"line_number_after":1,"text":"route-ok-7"}]}],"lines_added":1,"lines_removed":0,"can_revert":true,"actor_badge":"🤖 Main Agent · file_write","agent_id":"main","sha256":"0cde5515","ledger_seq":1},"formatter_ran":false,"formatted":false}"#;

/// `file_read` result captured on the same run.
const DEVICE_FILE_READ_RESULT: &str = r#"{"path":"l172_route_probe.txt","content":"route-ok-7","bytes_read":10,"total_bytes":10,"truncated":false,"sha256":"0cde5515dd6b2c53ef19dd6644be441cefcf24e58a628a287dc2bef2d1cdcddb","ledger_seq":2,"actor_badge":"🤖 Main Agent · file_read","visualization":{"kind":"file_view","path":"l172_route_probe.txt","content":"route-ok-7","start_line":1,"end_line":1,"total_lines":1,"language":null,"truncated":false,"actor_badge":"🤖 Main Agent · file_read","agent_id":"main","sha256":"0cde5515","ledger_seq":2}}"#;

const SHA_PREFIX: &str = "0cde5515dd6b2c53";

fn compact_json(output: &str) -> Value {
    serde_json::from_str(&model_facing_tool_output(output)).expect("compact result is JSON")
}

#[test]
fn file_write_result_keeps_only_model_facts() {
    assert_eq!(SHA_PREFIX.len(), MODEL_SHA256_PREFIX_CHARS);
    assert_eq!(
        compact_json(DEVICE_FILE_WRITE_RESULT),
        json!({
            "path": "l172_route_probe.txt",
            "bytes_written": 10,
            "status": "written",
            "lines_added": 1,
            "lines_removed": 0,
            "sha256": SHA_PREFIX,
            "append": false,
            "files_modified": 1,
            "hunks_applied": 1,
        })
    );
}

#[test]
fn file_read_result_keeps_content_and_read_metadata() {
    assert_eq!(
        compact_json(DEVICE_FILE_READ_RESULT),
        json!({
            "path": "l172_route_probe.txt",
            "content": "route-ok-7",
            "bytes_read": 10,
            "total_bytes": 10,
            "truncated": false,
            "sha256": SHA_PREFIX,
        })
    );
}

#[test]
fn compact_results_are_a_fraction_of_the_ui_payload() {
    for full in [DEVICE_FILE_WRITE_RESULT, DEVICE_FILE_READ_RESULT] {
        let compact = model_facing_tool_output(full);
        assert!(
            compact.len() * 3 < full.len(),
            "{} -> {} bytes",
            full.len(),
            compact.len()
        );
    }
}

#[test]
fn compaction_is_deterministic_and_idempotent() {
    let first = model_facing_tool_output(DEVICE_FILE_WRITE_RESULT).into_owned();
    let second = model_facing_tool_output(DEVICE_FILE_WRITE_RESULT).into_owned();
    assert_eq!(first, second, "re-rendering yields identical prompt text");
    assert!(
        matches!(model_facing_tool_output(&first), Cow::Borrowed(text) if text == first),
        "an already compact result passes through unchanged"
    );
}

#[test]
fn non_first_party_and_non_json_results_pass_through() {
    for output in [
        r#"{"hunks":[1,2],"visualization":"chart","unified_diff":"keep"}"#,
        "plain text tool output",
        "",
        r#"{"actor_badge": "truncated"#,
        r#"["actor_badge"]"#,
    ] {
        assert!(
            matches!(model_facing_tool_output(output), Cow::Borrowed(text) if text == output),
            "{output:?}"
        );
    }
}

#[test]
fn file_entries_lose_presentational_keys_and_errors_survive() {
    let patch = json!({
        "actor_badge": "🤖 Main Agent · apply_patch",
        "status": "applied",
        "files": [
            {"path": "a.rs", "unified_diff": "--- a\n+++ b", "hunks_applied": 2, "visualization": {}},
            {"path": "b.rs", "error": "hunk 3 did not match", "ledger_seq": 9},
        ],
    })
    .to_string();
    assert_eq!(
        compact_json(&patch),
        json!({
            "status": "applied",
            "files": [
                {"path": "a.rs", "hunks_applied": 2},
                {"path": "b.rs", "error": "hunk 3 did not match"},
            ],
        })
    );
}

#[test]
fn message_compaction_rewrites_only_tool_results() {
    let mut message = Message {
        id: MessageId::new("tool-step"),
        role: Role::Tool,
        content: vec![
            ContentPart::Text("note".to_owned()),
            ContentPart::ToolResult {
                id: ToolCallId::new("call_1"),
                output: DEVICE_FILE_WRITE_RESULT.to_owned(),
                is_error: false,
            },
            ContentPart::ToolResult {
                id: ToolCallId::new("call_2"),
                output: "permission denied".to_owned(),
                is_error: true,
            },
        ],
        meta: MessageMeta::default(),
    };

    compact_tool_results_for_model(&mut message);

    let expected_write = model_facing_tool_output(DEVICE_FILE_WRITE_RESULT).into_owned();
    assert_eq!(message.content.len(), 3);
    assert!(matches!(message.content.first(), Some(ContentPart::Text(note)) if note == "note"));
    assert!(matches!(
        message.content.get(1),
        Some(ContentPart::ToolResult { id, output, is_error: false })
            if id.as_str() == "call_1" && *output == expected_write
    ));
    assert!(matches!(
        message.content.get(2),
        Some(ContentPart::ToolResult { id, output, is_error: true })
            if id.as_str() == "call_2" && output == "permission denied"
    ));
}

/// Backend that records every request and replays scripted text responses.
#[derive(Debug, Clone)]
struct RecordingBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<VecDeque<&'static str>>>,
    requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl RecordingBackend {
    fn new(responses: &[&'static str]) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses.iter().copied().collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[derive(Debug)]
struct ScriptedHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let event = self.events.pop_front();
        Box::pin(std::future::ready(event))
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for RecordingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests.lock().expect("requests lock").push(req);
        let text = self.responses.lock().expect("responses lock").pop_front();
        let mut events = VecDeque::new();
        if let Some(text) = text {
            events.push_back(TokenEvent::Content(text.to_owned()));
        }
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle { events });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn first_tool_result(messages: &[Message]) -> Option<String> {
    messages
        .iter()
        .flat_map(|m| m.content.iter())
        .find_map(|part| match part {
            ContentPart::ToolResult { output, .. } => Some(output.clone()),
            _ => None,
        })
}

#[tokio::test]
async fn agent_loop_sends_compact_tool_results_and_keeps_full_history() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let workspace = WorkspaceContext::new(env!("CARGO_TARGET_TMPDIR"))
        .expect("CARGO_TARGET_TMPDIR is a valid workspace root");
    registry.set_workspace_context(SharedWorkspaceContext::new(workspace));
    let first_party: Value =
        serde_json::from_str(DEVICE_FILE_WRITE_RESULT).expect("fixture is JSON");
    let tool = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("fake_write"),
            "Writes a file",
            ToolSpec::empty_parameters(),
        ),
        Permission::Pure,
        move |_args| Ok(first_party.clone()),
    );
    assert!(registry.register(tool).is_ok());
    let backend = RecordingBackend::new(&[
        "<tool_call>{\"name\": \"fake_write\", \"arguments\": {}}</tool_call>",
        "Done.",
    ]);

    let outcome = AgentLoop::new(registry)
        .run(&backend, vec![Message::new(Role::User, "write the probe")])
        .await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let history_output =
        first_tool_result(&outcome.messages).expect("the history keeps the tool result");
    assert!(
        history_output.contains("visualization"),
        "the conversation history keeps the full UI payload"
    );
    let (request_count, model_output) = {
        let requests = backend.requests.lock().expect("requests lock");
        (
            requests.len(),
            requests
                .get(1)
                .and_then(|req| first_tool_result(&req.messages)),
        )
    };
    assert_eq!(request_count, 2, "one call per step");
    let model_output = model_output.expect("the second step sends the tool result to the model");
    assert_eq!(model_output, model_facing_tool_output(&history_output));
    assert!(!model_output.contains("visualization"));
    assert!(!model_output.contains("actor_badge"));
}

#[test]
fn shell_results_drop_the_duplicated_visualization_stream() {
    let shell = json!({
        "command": "ls",
        "exit_code": 0,
        "stdout": "a.txt\nb.txt\n",
        "stderr": "",
        "truncated": false,
        "visualization": {
            "kind": "shell_command",
            "command": "ls",
            "exit_code": 0,
            "stdout": "a.txt\nb.txt\n",
            "stderr": "",
        },
    })
    .to_string();
    assert_eq!(
        compact_json(&shell),
        json!({
            "command": "ls",
            "exit_code": 0,
            "stdout": "a.txt\nb.txt\n",
            "stderr": "",
            "truncated": false,
        })
    );

    let foreign = r#"{"visualization":{"kind":"chart","series":[1,2]},"hunks":3}"#;
    assert!(
        matches!(model_facing_tool_output(foreign), Cow::Borrowed(text) if text == foreign),
        "unknown visualization kinds (MCP, plugins) pass through"
    );
}

/// A first-party `file_read`-shaped result whose UI-only preview pushes it past the tool-result
/// cap; `content` is what the model keeps.
fn oversized_first_party_read(content: &str) -> Value {
    json!({
        "actor_badge": "🤖 Main Agent · file_read",
        "path": "big.txt",
        "content": content,
        "truncated": false,
        "visualization": {
            "kind": "file_view",
            "path": "big.txt",
            "content": "x".repeat(TOOL_RESULT_MAX_BYTES),
        },
    })
}

fn render(value: &Value) -> String {
    serde_json::to_string(value).expect("fixture serializes")
}

#[test]
fn fit_tool_output_compacts_only_results_over_the_cap() {
    assert!(
        matches!(
            fit_tool_output(DEVICE_FILE_WRITE_RESULT, TOOL_RESULT_MAX_BYTES),
            Cow::Borrowed(text) if text == DEVICE_FILE_WRITE_RESULT
        ),
        "a result within the cap keeps its UI payload"
    );

    let full = render(&oversized_first_party_read("route-ok-7"));
    assert!(full.len() > TOOL_RESULT_MAX_BYTES);
    let fitted = fit_tool_output(&full, TOOL_RESULT_MAX_BYTES);
    assert!(fitted.len() <= TOOL_RESULT_MAX_BYTES);
    assert_eq!(
        serde_json::from_str::<Value>(&fitted).expect("the fitted result is still JSON"),
        json!({ "path": "big.txt", "content": "route-ok-7", "truncated": false })
    );

    let foreign = format!(r#"{{"blob":"{}"}}"#, "y".repeat(TOOL_RESULT_MAX_BYTES));
    assert!(
        matches!(fit_tool_output(&foreign, TOOL_RESULT_MAX_BYTES), Cow::Borrowed(text) if text == foreign),
        "results without a first-party marker are left for plain truncation"
    );
}

async fn run_hardened(result: Value, call_id: &str) -> flm_agent::hardening::HardenedToolOutput {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let tool = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("fake_read"),
            "Reads a file",
            ToolSpec::empty_parameters(),
        ),
        Permission::Pure,
        move |_args| Ok(result.clone()),
    );
    assert!(registry.register(tool).is_ok());
    let call = ParsedToolCall {
        id: ToolCallId::new(call_id),
        index: 0,
        name: "fake_read".to_owned(),
        arguments_raw: "{}".to_owned(),
        arguments: json!({}),
        was_repaired: false,
    };
    execute_single_hardened(&registry, &call, Decision::Approve, None).await
}

#[tokio::test]
async fn hardened_dispatch_compacts_an_oversized_first_party_result_instead_of_cutting_it() {
    let full = oversized_first_party_read("route-ok-7");
    let expected = model_facing_tool_output(&render(&full)).into_owned();

    let out = run_hardened(full, "call_big_read").await;

    assert!(!out.is_error, "{}", out.output);
    assert!(
        !out.was_truncated,
        "the compact form fits, so nothing is cut"
    );
    assert_eq!(out.output, expected);
    assert!(serde_json::from_str::<Value>(&out.output).is_ok());
}

#[tokio::test]
async fn hardened_dispatch_truncates_the_compact_form_when_even_that_is_too_large() {
    let content = "z".repeat(TOOL_RESULT_MAX_BYTES * 2);
    let out = run_hardened(oversized_first_party_read(&content), "call_huge_read").await;

    assert!(!out.is_error, "{}", out.output);
    assert!(out.was_truncated);
    assert!(out.output.len() <= TOOL_RESULT_MAX_BYTES);
    assert!(out.output.contains("[truncated "));
    assert!(
        !out.output.contains("actor_badge"),
        "presentational keys are dropped before truncation spends the budget on them"
    );
    assert!(out.output.contains(r#""content":"zzz"#));
}
