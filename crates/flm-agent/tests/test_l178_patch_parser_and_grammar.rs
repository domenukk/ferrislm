// verification-level: V5
#![forbid(unsafe_code)]
//! Verification suite for `L178.A.1`:
//! 1. `apply_patch` robustness (`\ No newline at end of file` tracking + phantom empty line
//!    suppression, unprefixed context lines, `@@ -0,0 +1... @@`, trailing empty context retry, and
//!    single-unique-remove fallback).
//! 2. Malformed tool call recovery (nameless XML `<arg_key>` / `<parameter=`, orphaned `</arg_value>`
//!    and `</parameter>` `"command"` inference, and `StreamingToolParser` valid `ToolName` gating).
//! 3. JSON-schema grammar short-string `maxLength` bounds (`512` / `2048` vs uncapped body fields)
//!    and `AgentLoop` mid-`<tool_call>` degenerate repetition `<tool_error>` recovery.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    Policy, Role, SharedWorkspaceContext, StreamEvent, StreamingToolParser, ToolRegistry,
    WorkspaceContext,
    agent_loop::{
        AgentBudgets, AgentLoop, FinishReason, MAX_MALFORMED_TOOL_CALL_RETRIES,
        MIN_REPETITION_SPAN_BYTES, MalformedToolCallDialect,
        render_malformed_tool_call_observation,
    },
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent, ToolChoice,
    },
    grammar_automaton::{
        MAX_GRAMMAR_COMMAND_ARG_CHARS, MAX_GRAMMAR_SHORT_STRING_ARG_CHARS,
        build_tool_call_json_schema, sanitize_schema_for_grammar_compiler,
    },
    message::{ContentPart, Message},
    parser::{
        MalformedToolCall, MalformedToolCallReason,
        dialects::{find_balanced_json_array_end, strip_think_tags},
        parse_tool_calls_outcome,
    },
    tool::{Tool, ToolError, ToolSpec},
    tools::{ApplyPatchTool, FileReadTool, FsSandbox},
    types::{TokenCount, ToolCallId, ToolName},
};
use serde_json::json;

const PATCH_PATH_DEFAULT: &str = "l173_patch.txt";
const FINAL_RECOVERED_ANSWER: &str = "Recovered after degenerate tool call repetition.";
const MOCK_CONTEXT_TOKENS: u32 = 16_384;

fn sample_id(idx: usize) -> ToolCallId {
    ToolCallId::new(format!("l178_call_{idx}"))
}

fn apply_patch_on_temp_file(
    initial_bytes: Option<&[u8]>,
    patch_text: &str,
) -> Result<Vec<u8>, ToolError> {
    let dir = tempfile::tempdir().expect("tempdir must succeed");
    let file_path = dir.path().join(PATCH_PATH_DEFAULT);
    if let Some(bytes) = initial_bytes {
        std::fs::write(&file_path, bytes).expect("initial file write must succeed");
    }
    let sandbox = FsSandbox::new(dir.path()).expect("FsSandbox::new must succeed");
    if initial_bytes.is_some() {
        let reader = FileReadTool::new(sandbox.clone());
        let read_res = reader
            .execute_sync(&json!({ "path": PATCH_PATH_DEFAULT }))
            .expect("pre-patch read_file must succeed");
        assert!(!read_res.is_null());
    }
    let tool = ApplyPatchTool::new(sandbox);
    let output = tool.execute_sync(&json!({
        "path": PATCH_PATH_DEFAULT,
        "patch": patch_text,
    }))?;
    assert!(!output.is_null());
    Ok(std::fs::read(&file_path).expect("patched file must be readable"))
}

#[test]
fn apply_patch_tracks_no_newline_marker_and_ignores_phantom_trailing_blank_lines() {
    // 1. Target file WITH trailing newline modified at EOF with `\ No newline at end of file` +
    //    trailing blank lines after the `\` marker.
    let patch_strip_nl = concat!(
        "@@ -1,2 +1,2 @@\n",
        " name = ferris\n",
        "-color = red\n",
        "+color = teal\n",
        "\\ No newline at end of file\n",
        "\n",
        "\n",
    );
    let out_bytes = apply_patch_on_temp_file(Some(b"name = ferris\ncolor = red\n"), patch_strip_nl)
        .expect("patch with \\ No newline at end of file and trailing blank lines must succeed");
    assert_eq!(out_bytes, b"name = ferris\ncolor = teal");

    // 2. Target file WITHOUT trailing newline patched normally preserves absence of trailing newline.
    let patch_preserve_no_nl = concat!(
        "@@ -1,2 +1,2 @@\n",
        " name = ferris\n",
        "-color = red\n",
        "\\ No newline at end of file\n",
        "+color = teal\n",
        "\n",
    );
    let out_no_nl =
        apply_patch_on_temp_file(Some(b"name = ferris\ncolor = red"), patch_preserve_no_nl)
            .expect("patch on target without trailing newline must succeed");
    assert_eq!(out_no_nl, b"name = ferris\ncolor = teal");

    // 3. Target file WITH trailing newline modified mid-file preserves trailing newline.
    let patch_mid = concat!(
        "@@ -1,2 +1,2 @@\n",
        "-name = ferris\n",
        "+name = crab\n",
        " color = red\n",
    );
    let out_mid = apply_patch_on_temp_file(Some(b"name = ferris\ncolor = red\n"), patch_mid)
        .expect("mid-file patch must preserve trailing newline");
    assert_eq!(out_mid, b"name = crab\ncolor = red\n");
}

#[test]
fn apply_patch_accepts_unprefixed_context_lines_zero_start_and_trailing_empty_context() {
    // Unprefixed context line (`name = ferris` without leading space) + trailing empty context lines
    let patch_unprefixed = concat!(
        "@@ -1,2 +1,2 @@\n",
        "name = ferris\n",
        "-color = red\n",
        "+color = teal\n",
        "\n",
    );
    let out = apply_patch_on_temp_file(Some(b"name = ferris\ncolor = red\n"), patch_unprefixed)
        .expect("unprefixed context line + trailing empty context retry must succeed");
    assert_eq!(out, b"name = ferris\ncolor = teal\n");

    // `@@ -0,0 +1,2 @@` header on empty file (`old_start = Some(1)`)
    let patch_zero_start = concat!("@@ -0,0 +1,2 @@\n", "+alpha = 1\n", "+beta = 2\n");
    let out_zero = apply_patch_on_temp_file(Some(b""), patch_zero_start)
        .expect("@@ -0,0 +1,2 @@ on empty file must succeed");
    assert_eq!(out_zero, b"alpha = 1\nbeta = 2\n");
}

#[test]
fn apply_patch_single_unique_remove_fallback_preserves_surrounding_lines_and_rejects_ambiguity() {
    // Model wrote inaccurate surrounding context around a single unique `Remove` line
    let inaccurate_ctx_patch = concat!(
        "@@ -1 +1 @@\n",
        " name = wrong_hallucinated_context\n",
        "-color = red\n",
        "+color = teal\n",
        " footer = also_wrong\n",
    );
    let patched = apply_patch_on_temp_file(
        Some(b"name = ferris\ncolor = red\nmode = fast\n"),
        inaccurate_ctx_patch,
    )
    .expect("single unique Remove fallback must splice only Add lines");
    assert_eq!(
        patched, b"name = ferris\ncolor = teal\nmode = fast\n",
        "surrounding file lines must be preserved verbatim"
    );

    // Ambiguous (`>= 2` matches of `color = red`) must fail with ExecutionFailed
    let dup_err = apply_patch_on_temp_file(
        Some(b"color = red\nname = ferris\ncolor = red\n"),
        inaccurate_ctx_patch,
    )
    .expect_err("ambiguous Remove line must not guess");
    assert!(
        matches!(dup_err, ToolError::ExecutionFailed { .. }),
        "expected ExecutionFailed on ambiguous fallback, got {dup_err:?}"
    );

    // Missing (`0` matches) must fail with ExecutionFailed
    let zero_err =
        apply_patch_on_temp_file(Some(b"name = ferris\ncolor = blue\n"), inaccurate_ctx_patch)
            .expect_err("non-existent Remove line must fail");
    assert!(matches!(zero_err, ToolError::ExecutionFailed { .. }));
}

#[test]
fn streaming_tool_parser_rejects_shell_snippet_as_tool_name_across_byte_chunks() {
    let bogus =
        "<tool_call>sed -i 's/color = red/color = teal/' l173_patch.txt\n</arg_value></tool_call>";

    // 1-byte streaming
    let mut byte_parser = StreamingToolParser::new();
    for byte in bogus.as_bytes() {
        for ev in byte_parser.push_bytes(std::slice::from_ref(byte)) {
            if let StreamEvent::ToolCall(delta) = ev {
                assert!(
                    delta.name.is_none(),
                    "1-byte stream must never emit shell snippet as tool name, got {:?}",
                    delta.name
                );
            }
        }
    }
    for ev in byte_parser.finish() {
        if let StreamEvent::ToolCall(delta) = ev {
            assert!(
                delta.name.is_none(),
                "finish() must never emit shell snippet as tool name, got {:?}",
                delta.name
            );
        }
    }

    // Whole-chunk streaming + `is_valid_streamed_tool_name`
    let mut full_parser = StreamingToolParser::new();
    assert!(!full_parser.is_valid_streamed_tool_name("sed -i 's/a/b/' file.txt"));
    assert!(!full_parser.is_valid_streamed_tool_name("---"));
    assert!(!full_parser.is_valid_streamed_tool_name("123_invalid"));
    assert!(full_parser.is_valid_streamed_tool_name("apply_patch"));
    for ev in full_parser.push(bogus) {
        if let StreamEvent::ToolCall(delta) = ev {
            assert!(delta.name.is_none());
        }
    }

    // JSON `"name": "---"` and `"name": "123_invalid"` must also be rejected in production streaming path
    for invalid_json_call in [
        r#"<tool_call>{"name": "---", "arguments": {}}</tool_call>"#,
        r#"<tool_call>{"name": "123_invalid", "arguments": {}}</tool_call>"#,
    ] {
        let mut json_byte_parser = StreamingToolParser::new();
        for byte in invalid_json_call.as_bytes() {
            for ev in json_byte_parser.push_bytes(std::slice::from_ref(byte)) {
                if let StreamEvent::ToolCall(delta) = ev {
                    assert!(
                        delta.name.is_none(),
                        "streaming JSON tool_call must reject invalid tool name, got {:?}",
                        delta.name
                    );
                }
            }
        }
        for ev in json_byte_parser.finish() {
            if let StreamEvent::ToolCall(delta) = ev {
                assert!(delta.name.is_none());
            }
        }
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TestWriteFileArgs {
    path: String,
    content: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TestReadFileArgs {
    path: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TestShellArgs {
    command: String,
}

#[test]
fn batch_recovery_handles_nameless_xml_and_orphaned_arg_value_command() {
    let write_spec =
        ToolSpec::from_schema::<TestWriteFileArgs>(ToolName::new("write_file"), "Write file");
    let read_spec =
        ToolSpec::from_schema::<TestReadFileArgs>(ToolName::new("read_file"), "Read file");
    let shell_spec =
        ToolSpec::from_schema::<TestShellArgs>(ToolName::new("shell"), "Execute shell command");

    // (a) Nameless `<arg_key>` / `<parameter=` XML recovery (including numeric string content "42")
    let nameless_arg_key = "<tool_call><arg_key>path</arg_key><arg_value>out.txt</arg_value><arg_key>content</arg_key><arg_value>42</arg_value></tool_call>";
    let mut parsed_a1 = parse_tool_calls_outcome(nameless_arg_key, 0, &sample_id);
    assert_eq!(parsed_a1.malformed.len(), 1);
    assert_eq!(
        parsed_a1.malformed[0].reason,
        MalformedToolCallReason::MissingName
    );
    parsed_a1.try_recover_unmatched_tool_calls(
        &[read_spec.clone(), write_spec.clone(), shell_spec.clone()],
        0,
        &sample_id,
    );
    assert_eq!(parsed_a1.malformed.len(), 0);
    assert_eq!(parsed_a1.calls.len(), 1);
    assert_eq!(parsed_a1.calls[0].name, "write_file");
    let decoded_write: TestWriteFileArgs =
        serde_json::from_value(parsed_a1.calls[0].arguments.clone()).expect("TestWriteFileArgs");
    assert_eq!(decoded_write.path, "out.txt");
    assert_eq!(decoded_write.content, "42");

    let nameless_read_param = "<tool_call><parameter=path>readme.md</parameter></tool_call>";
    let mut parsed_read = parse_tool_calls_outcome(nameless_read_param, 0, &sample_id);
    parsed_read.try_recover_unmatched_tool_calls(
        &[read_spec.clone(), shell_spec.clone()],
        0,
        &sample_id,
    );
    assert_eq!(parsed_read.calls.len(), 1);
    let decoded_read: TestReadFileArgs =
        serde_json::from_value(parsed_read.calls[0].arguments.clone()).expect("TestReadFileArgs");
    assert_eq!(decoded_read.path, "readme.md");

    let nameless_qwen_param = "<tool_call><parameter=path>q.txt</parameter><parameter=content>hello</parameter></tool_call>";
    let mut parsed_a2 = parse_tool_calls_outcome(nameless_qwen_param, 0, &sample_id);
    parsed_a2.try_recover_unmatched_tool_calls(
        &[read_spec.clone(), write_spec.clone()],
        0,
        &sample_id,
    );
    assert_eq!(parsed_a2.malformed.len(), 0);
    assert_eq!(parsed_a2.calls.len(), 1);
    assert_eq!(parsed_a2.calls[0].name, "write_file");
    assert_eq!(parsed_a2.calls[0].arguments["path"], "q.txt");

    // (b) Orphaned `</arg_value>` and `</parameter>` recovery when `shell` is active
    for raw_orphaned in [
        "<tool_call>sed -i 's/color = red/color = teal/' l173_patch.txt\n</arg_value></tool_call>",
        "<tool_call><arg_value>sed -i 's/color = red/color = teal/' l173_patch.txt</arg_value></tool_call>",
        "<tool_call>sed -i 's/color = red/color = teal/' l173_patch.txt\n</parameter></tool_call>",
    ] {
        let mut with_shell = parse_tool_calls_outcome(raw_orphaned, 0, &sample_id);
        assert_eq!(with_shell.malformed.len(), 1);
        assert_eq!(
            with_shell.malformed[0].reason,
            MalformedToolCallReason::MissingName
        );
        with_shell.try_recover_unmatched_tool_calls(
            &[read_spec.clone(), write_spec.clone(), shell_spec.clone()],
            0,
            &sample_id,
        );
        assert_eq!(with_shell.malformed.len(), 0);
        assert_eq!(with_shell.calls.len(), 1);
        assert_eq!(with_shell.calls[0].name, "shell");
        let decoded_shell: TestShellArgs =
            serde_json::from_value(with_shell.calls[0].arguments.clone()).expect("TestShellArgs");
        assert_eq!(
            decoded_shell.command,
            "sed -i 's/color = red/color = teal/' l173_patch.txt"
        );
    }

    // When `shell` is NOT in `active_specs`, keeps `MissingName` and renders actionable observation
    let orphaned =
        "<tool_call>sed -i 's/color = red/color = teal/' l173_patch.txt\n</arg_value></tool_call>";
    let mut without_shell = parse_tool_calls_outcome(orphaned, 0, &sample_id);
    without_shell.try_recover_unmatched_tool_calls(&[read_spec, write_spec], 0, &sample_id);
    assert_eq!(without_shell.calls.len(), 0);
    assert_eq!(without_shell.malformed.len(), 1);
    assert_eq!(
        without_shell.malformed[0].reason,
        MalformedToolCallReason::MissingName
    );
    let obs = render_malformed_tool_call_observation(
        &without_shell.malformed,
        &["apply_patch".to_owned(), "read_file".to_owned()],
        2,
        MalformedToolCallDialect::ChatMlJson,
    )
    .expect("observation must render");
    assert!(obs.contains("reason=missing_name"));
    assert!(obs.contains("Valid tools: apply_patch, read_file"));
}

#[test]
fn grammar_schema_caps_short_and_command_strings_while_leaving_body_fields_uncapped() {
    let raw_schema = json!({
        "type": "object",
        "properties": {
            "query": { "type": "string" },
            "path": { "type": "string" },
            "file_path": { "type": "string" },
            "target_file": { "type": "string" },
            "pattern": { "type": "string" },
            "glob": { "type": "string" },
            "include": { "type": "string" },
            "exclude": { "type": "string" },
            "name": { "type": "string" },
            "role": { "type": "string" },
            "symbol": { "type": "string" },
            "url": { "type": "string" },
            "cwd": { "type": "string" },
            "workdir": { "type": "string" },
            "command": { "type": "string" },
            "cmd": { "type": "string" },
            "content": { "type": "string" },
            "contents": { "type": "string" },
            "text": { "type": "string" },
            "patch": { "type": "string" },
            "old_string": { "type": "string" },
            "new_string": { "type": "string" },
            "code": { "type": "string" },
            "task_description": { "type": "string" },
            "description": { "type": "string" },
            "explicit_short": { "type": "string", "maxLength": 64 },
            "role_enum": { "type": "string", "enum": ["reader", "writer"] },
            "fixed_name": { "type": "string", "const": "main" }
        }
    });

    assert_eq!(MAX_GRAMMAR_SHORT_STRING_ARG_CHARS, 512);
    assert_eq!(MAX_GRAMMAR_COMMAND_ARG_CHARS, 2048);

    let sanitized = sanitize_schema_for_grammar_compiler(&raw_schema);
    let props = sanitized["properties"]
        .as_object()
        .expect("properties must be object");

    for short_prop in [
        "query",
        "path",
        "file_path",
        "target_file",
        "pattern",
        "glob",
        "include",
        "exclude",
        "name",
        "role",
        "symbol",
        "url",
        "cwd",
        "workdir",
    ] {
        assert_eq!(
            props[short_prop]["maxLength"].as_u64(),
            Some(512),
            "short property '{short_prop}' must receive literal maxLength=512"
        );
    }

    for cmd_prop in ["command", "cmd"] {
        assert_eq!(
            props[cmd_prop]["maxLength"].as_u64(),
            Some(2048),
            "command property '{cmd_prop}' must receive literal maxLength=2048"
        );
    }

    for body_prop in [
        "content",
        "contents",
        "text",
        "patch",
        "old_string",
        "new_string",
        "code",
        "task_description",
        "description",
    ] {
        assert!(
            props[body_prop].get("maxLength").is_none(),
            "body property '{body_prop}' must remain uncapped"
        );
    }

    assert_eq!(props["explicit_short"]["maxLength"].as_u64(), Some(64));
    assert!(props["role_enum"].get("maxLength").is_none());
    assert!(props["fixed_name"].get("maxLength").is_none());

    let tool_spec = ToolSpec::new(ToolName::new("shell"), "Run shell", raw_schema);
    let built = build_tool_call_json_schema(&[tool_spec], Some(&ToolChoice::Required))
        .expect("Required tool choice schema must build");
    assert_eq!(
        built["properties"]["command"]["maxLength"].as_u64(),
        Some(2048)
    );
}

#[derive(Debug)]
struct ScriptedStepStream {
    events: VecDeque<TokenEvent>,
    pulled: Arc<AtomicUsize>,
    aborts: Arc<AtomicUsize>,
}

impl GenerationHandle for ScriptedStepStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        match self.events.pop_front() {
            Some(ev) => {
                self.pulled.fetch_add(1, Ordering::SeqCst);
                Box::pin(std::future::ready(Some(ev)))
            }
            None => Box::pin(std::future::ready(None)),
        }
    }

    fn abort(&mut self) {
        self.aborts.fetch_add(1, Ordering::SeqCst);
        self.events.clear();
    }
}

#[derive(Debug)]
struct MultiStepRepetitionBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<Vec<TokenEvent>>>,
    pulled: Arc<AtomicUsize>,
    aborts: Arc<AtomicUsize>,
}

impl MultiStepRepetitionBackend {
    fn new(steps: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Mock,
            },
            steps: Mutex::new(steps.into()),
            pulled: Arc::new(AtomicUsize::new(0)),
            aborts: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl InferenceBackend for MultiStepRepetitionBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let step_events = self
            .steps
            .lock()
            .expect("steps mutex")
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Finish]);
        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedStepStream {
            events: step_events.into(),
            pulled: Arc::clone(&self.pulled),
            aborts: Arc::clone(&self.aborts),
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn build_degenerate_unclosed_tool_call_events() -> (Vec<TokenEvent>, usize) {
    let unit = "alpha_query_repeat ";
    let repeat_chunks = (4usize * MIN_REPETITION_SPAN_BYTES).div_euclid(unit.len()) + 8;
    let mut events = Vec::with_capacity(repeat_chunks + 2);
    events.push(TokenEvent::Content(
        "Checking files.\n<tool_call>{\"name\": \"search_files\", \"arguments\": {\"query\": \""
            .to_owned(),
    ));
    for _ in 0..repeat_chunks {
        events.push(TokenEvent::Content(unit.to_owned()));
    }
    events.push(TokenEvent::Finish);
    let len = events.len();
    (events, len)
}

#[tokio::test]
async fn agent_loop_recovers_from_mid_tool_call_degenerate_repetition_and_answers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());
    let ws_ctx = WorkspaceContext::new(dir.path()).expect("workspace context");
    registry.set_workspace_context(SharedWorkspaceContext::new(ws_ctx));
    let loop_runner = AgentLoop::new(registry)
        .with_budgets(AgentBudgets::default().with_token_budget(usize::MAX));

    let dm = MalformedToolCall::from_degenerate_repetition(
        Some("search_files".to_owned()),
        "{\"name\": \"search_files\"",
    );
    assert_eq!(dm.reason, MalformedToolCallReason::DegenerateRepetition);
    assert_eq!(dm.reason.as_str(), "degenerate_repetition");

    let (step0_events, step0_total) = build_degenerate_unclosed_tool_call_events();
    let step1_events = vec![
        TokenEvent::Content(FINAL_RECOVERED_ANSWER.to_owned()),
        TokenEvent::Finish,
    ];
    let backend = MultiStepRepetitionBackend::new(vec![step0_events, step1_events]);

    let outcome = loop_runner
        .run(&backend, vec![Message::user("find alpha")])
        .await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::Stop,
        "loop must recover via <tool_error> observation and answer on step 1"
    );
    assert!(
        backend.aborts.load(Ordering::SeqCst) >= 1,
        "runaway mid-tool_call stream must be aborted early"
    );
    assert!(
        backend.pulled.load(Ordering::SeqCst) < step0_total,
        "must abort before draining all repetitive chunks"
    );

    let last_asst = outcome
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .expect("final assistant message must exist");
    let final_text: String = last_asst
        .content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(final_text, FINAL_RECOVERED_ANSWER);

    let has_deg_obs = outcome.messages.iter().any(|m| {
        m.role == Role::User
            && m.content.iter().any(|p| {
                matches!(
                    p,
                    ContentPart::Text(t)
                        if t.contains("<tool_error>") && t.contains("reason=degenerate_repetition")
                )
            })
    });
    assert!(
        has_deg_obs,
        "history must include <tool_error> with reason=degenerate_repetition"
    );

    // Exhausting MAX_MALFORMED_TOOL_CALL_RETRIES + 1 consecutive degenerate steps ends with MalformedToolCalls
    let attempts_needed = MAX_MALFORMED_TOOL_CALL_RETRIES + 1;
    let mut exhausted_steps = Vec::with_capacity(attempts_needed);
    for _ in 0..attempts_needed {
        let (evs, _) = build_degenerate_unclosed_tool_call_events();
        exhausted_steps.push(evs);
    }
    let exhausted_backend = MultiStepRepetitionBackend::new(exhausted_steps);
    let exhausted_outcome = loop_runner
        .run(&exhausted_backend, vec![Message::user("loop forever")])
        .await;
    assert_eq!(
        exhausted_outcome.finish_reason,
        FinishReason::MalformedToolCalls {
            attempts: attempts_needed
        }
    );

    // Also verify Gemma4 (`<|tool_call>call:search_files{...`) and DeepSeek3 (`<｜tool▁call▁begin｜>function<｜tool▁sep｜>search_files...`)
    // unclosed degenerate tool-call name extraction in `<tool_error>` observations.
    let unit = "dialect_repeat_span ";
    let repeat_chunks = (4usize * MIN_REPETITION_SPAN_BYTES).div_euclid(unit.len()) + 8;
    for opener_header in [
        "<|tool_call>call:search_files{query:\"",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>search_files\n```json\n{\"query\": \"",
    ] {
        let mut dialect_step0 = Vec::with_capacity(repeat_chunks + 2);
        dialect_step0.push(TokenEvent::Content(opener_header.to_owned()));
        for _ in 0..repeat_chunks {
            dialect_step0.push(TokenEvent::Content(unit.to_owned()));
        }
        dialect_step0.push(TokenEvent::Finish);
        let dialect_step1 = vec![
            TokenEvent::Content(FINAL_RECOVERED_ANSWER.to_owned()),
            TokenEvent::Finish,
        ];
        let dialect_backend = MultiStepRepetitionBackend::new(vec![dialect_step0, dialect_step1]);
        let dialect_outcome = loop_runner
            .run(&dialect_backend, vec![Message::user("dialect search")])
            .await;
        assert_eq!(dialect_outcome.finish_reason, FinishReason::Stop);
        let named_obs = dialect_outcome.messages.iter().any(|m| {
            m.role == Role::User
                && m.content.iter().any(|p| {
                    matches!(
                        p,
                        ContentPart::Text(t)
                            if t.contains("reason=degenerate_repetition")
                                && t.contains("name=search_files")
                    )
                })
        });
        assert!(
            named_obs,
            "dialect opener '{opener_header}' must extract name=search_files into <tool_error>"
        );
    }
}

#[test]
fn batch_parse_tool_calls_outcome_supports_all_dialects_and_strips_dialect_thinking() {
    let balanced_sample = r#"  [{"q": "]\"["}, [1, 2]] trailing"#;
    let end_off = find_balanced_json_array_end(balanced_sample).expect("balanced array end");
    assert_eq!(&balanced_sample[..end_off], r#"  [{"q": "]\"["}, [1, 2]]"#);
    assert_eq!(find_balanced_json_array_end("not_array [1, 2]"), None);
    assert_eq!(find_balanced_json_array_end(r#"[{"name":"grep""#), None);

    assert_eq!(
        strip_think_tags("[THINK]<tool_call>decoy</tool_call>[/THINK]Visible"),
        "Visible"
    );
    assert_eq!(
        strip_think_tags("<|thought><|tool_call>call:decoy{}<tool_call|><thought|>Visible"),
        "Visible"
    );
    assert_eq!(
        strip_think_tags("<|channel>thought\nhidden<channel|>Visible"),
        "Visible"
    );
    assert_eq!(
        strip_think_tags("<｜begin▁of▁thought｜>hidden<｜end▁of▁thought｜>Visible"),
        "Visible"
    );
    assert_eq!(
        strip_think_tags("<|think|>hidden<|/think|>Visible"),
        "Visible"
    );
    assert_eq!(strip_think_tags("Keep [THINK]unclosed thought"), "Keep ");

    // 1. Ministral `[TOOL_CALLS][...]` with `[THINK]...[/THINK]` decoy and trailing text.
    let ministral_src = concat!(
        "[THINK]<tool_call>decoy</tool_call>[/THINK]",
        "Preface ",
        r#"[TOOL_CALLS][{"name":"grep","arguments":{"query":"teal"}},{"name":"read_file","arguments":{"path":"config.ini"}}]"#,
        " Suffix"
    );
    let min_out = parse_tool_calls_outcome(ministral_src, 3, &sample_id);
    assert!(min_out.malformed.is_empty(), "{:?}", min_out.malformed);
    assert_eq!(min_out.clean_text, "Preface  Suffix");
    assert_eq!(min_out.calls.len(), 2);
    assert_eq!(min_out.calls[0].id, sample_id(3));
    assert_eq!(min_out.calls[0].index, 3);
    assert_eq!(min_out.calls[0].name, "grep");
    assert_eq!(min_out.calls[0].arguments["query"], "teal");
    assert_eq!(min_out.calls[1].id, sample_id(4));
    assert_eq!(min_out.calls[1].index, 4);
    assert_eq!(min_out.calls[1].name, "read_file");
    assert_eq!(min_out.calls[1].arguments["path"], "config.ini");

    let min_unclosed = parse_tool_calls_outcome(
        r#"[TOOL_CALLS][{"name":"grep","arguments":{"q":"x"#,
        0,
        &sample_id,
    );
    assert_eq!(min_unclosed.calls.len(), 0);
    assert_eq!(min_unclosed.malformed.len(), 1);
    assert_eq!(min_unclosed.malformed[0].name.as_deref(), Some("grep"));
    assert_eq!(
        min_unclosed.malformed[0].reason,
        MalformedToolCallReason::UnparseableArguments
    );

    let min_bad_args = parse_tool_calls_outcome(
        r#"[TOOL_CALLS][{"name":"grep","arguments":[1,2]}]"#,
        0,
        &sample_id,
    );
    assert_eq!(min_bad_args.calls.len(), 0);
    assert_eq!(min_bad_args.malformed.len(), 1);
    assert_eq!(
        min_bad_args.malformed[0].reason,
        MalformedToolCallReason::ArgumentsNotObject
    );

    // 2. Gemma 4 `<|tool_call>call:...<tool_call|>` with `<|thought>...<thought|>`.
    let gemma_src =
        r#"<|thought>plan<thought|><|tool_call>call:grep{query:"teal", limit: 5}<tool_call|>"#;
    let gemma_out = parse_tool_calls_outcome(gemma_src, 0, &sample_id);
    assert!(gemma_out.malformed.is_empty(), "{:?}", gemma_out.malformed);
    assert_eq!(gemma_out.clean_text, "");
    assert_eq!(gemma_out.calls.len(), 1);
    assert_eq!(gemma_out.calls[0].id, sample_id(0));
    assert_eq!(gemma_out.calls[0].name, "grep");
    assert_eq!(gemma_out.calls[0].arguments["query"], "teal");
    assert_eq!(gemma_out.calls[0].arguments["limit"], 5);

    let gemma_nameless =
        parse_tool_calls_outcome(r#"<|tool_call>{query:"teal"}<tool_call|>"#, 0, &sample_id);
    assert_eq!(gemma_nameless.calls.len(), 0);
    assert_eq!(gemma_nameless.malformed.len(), 1);
    assert_eq!(
        gemma_nameless.malformed[0].reason,
        MalformedToolCallReason::MissingName
    );

    // 3. DeepSeek 3 `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>...<｜tool▁call▁end｜><｜tool▁calls▁end｜>`.
    let deepseek_src = concat!(
        "<｜begin▁of▁thought｜>plan<｜end▁of▁thought｜>",
        "Checking.",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>grep\n```json\n{\"query\":\"teal\"}\n```<｜tool▁call▁end｜>",
        "<｜tool▁calls▁end｜>"
    );
    let ds_out = parse_tool_calls_outcome(deepseek_src, 1, &sample_id);
    assert!(ds_out.malformed.is_empty(), "{:?}", ds_out.malformed);
    assert_eq!(ds_out.clean_text, "Checking.");
    assert_eq!(ds_out.calls.len(), 1);
    assert_eq!(ds_out.calls[0].id, sample_id(1));
    assert_eq!(ds_out.calls[0].name, "grep");
    assert_eq!(ds_out.calls[0].arguments["query"], "teal");

    let ds_unclosed = parse_tool_calls_outcome(
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>grep\n```json\n{\"query\":\"teal\"",
        0,
        &sample_id,
    );
    assert_eq!(ds_unclosed.calls.len(), 0);
    assert_eq!(ds_unclosed.malformed.len(), 1);
    assert_eq!(ds_unclosed.malformed[0].name.as_deref(), Some("grep"));
}
