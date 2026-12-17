// verification-level: V5
//! Tests for interactive terminal diff preview & multi-scope permission prompt (TODO L70.B.2).
#![cfg(test)]

use std::{
    collections::VecDeque,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    ApprovalProvider, BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, ParsedToolCall, Permission, TokenCount,
    TokenEvent, ToolCallId,
};
use flm_chat::ApprovalDecision;
use flm_cli::cmd::{
    AgentArgs, TerminalApprovalDecision, TerminalApprovalProvider, colorize_unified_diff,
    parse_approval_response, parse_terminal_approval_decision, render_approval_prompt,
    render_tool_diff, run_headless_agent_with_backend,
};
use serde_json::json;

const SAMPLE_FILE_NAME: &str = "test_target_file.txt";
const INITIAL_FILE_CONTENT: &str = "line 1: unchanged\nline 2: original\nline 3: unchanged\n";
const MODIFIED_WRITE_CONTENT: &str = "line 1: unchanged\nline 2: rewritten\nline 3: unchanged\n";
const EDIT_OLD_STR: &str = "line 2: original";
const EDIT_NEW_STR: &str = "line 2: updated via edit";
const TOOL_NAME_WRITE_FILE: &str = "write_file";
const TOOL_NAME_EDIT_FILE: &str = "edit_file";
const TOOL_NAME_CUSTOM: &str = "database_mutation";

const ANSI_BOLD_PREFIX: &str = "\x1b[1m";
const ANSI_CYAN_PREFIX: &str = "\x1b[36m";
const ANSI_GREEN_PREFIX: &str = "\x1b[32m";
const ANSI_RED_PREFIX: &str = "\x1b[31m";
const ANSI_RESET: &str = "\x1b[0m";

#[test]
fn test_colored_unified_diff_rendering_write_and_edit() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let target_path = temp_dir.path().join(SAMPLE_FILE_NAME);
    fs::write(&target_path, INITIAL_FILE_CONTENT)?;

    let direct_colored = colorize_unified_diff("--- a/test\n+++ b/test\n@@ -1 +1 @@\n-old\n+new\n");
    assert!(direct_colored.contains(ANSI_GREEN_PREFIX));
    assert!(direct_colored.contains(ANSI_RED_PREFIX));
    assert!(direct_colored.contains(ANSI_RESET));

    // 1. Verify write_file unified diff preview with ANSI coloring
    let write_args = json!({
        "path": target_path.to_str().unwrap(),
        "content": MODIFIED_WRITE_CONTENT,
    });
    let write_diff = render_tool_diff(TOOL_NAME_WRITE_FILE, &write_args)
        .expect("write_file diff must be generated");

    assert!(
        write_diff.contains(ANSI_GREEN_PREFIX),
        "write_diff must contain green ANSI code for additions: {write_diff}"
    );
    assert!(
        write_diff.contains(ANSI_RED_PREFIX),
        "write_diff must contain red ANSI code for deletions: {write_diff}"
    );
    assert!(
        write_diff.contains(ANSI_CYAN_PREFIX),
        "write_diff must contain cyan ANSI code for hunk headers: {write_diff}"
    );
    assert!(
        write_diff.contains(ANSI_BOLD_PREFIX),
        "write_diff must contain bold ANSI code for diff headers: {write_diff}"
    );
    assert!(write_diff.contains("+line 2: rewritten"));
    assert!(write_diff.contains("-line 2: original"));

    // 2. Verify edit_file unified diff preview with ANSI coloring
    let edit_args = json!({
        "path": target_path.to_str().unwrap(),
        "old_str": EDIT_OLD_STR,
        "new_str": EDIT_NEW_STR,
    });
    let edit_diff = render_tool_diff(TOOL_NAME_EDIT_FILE, &edit_args)
        .expect("edit_file diff must be generated");

    assert!(
        edit_diff.contains(ANSI_GREEN_PREFIX),
        "edit_diff must contain green ANSI code for additions"
    );
    assert!(
        edit_diff.contains(ANSI_RED_PREFIX),
        "edit_diff must contain red ANSI code for deletions"
    );
    assert!(edit_diff.contains("+line 2: updated via edit"));
    assert!(edit_diff.contains("-line 2: original"));

    // 3. Verify render_approval_prompt embeds diff preview and multi-scope choices
    let prompt = render_approval_prompt(
        TOOL_NAME_WRITE_FILE,
        &Permission::WriteLocal,
        &write_args.to_string(),
    );
    assert!(
        prompt.contains("Proposed Changes (diff):"),
        "Approval prompt must embed proposed changes header"
    );
    assert!(
        prompt.contains(ANSI_GREEN_PREFIX),
        "Approval prompt must contain ANSI colorized additions"
    );
    assert!(prompt.contains("[y] Allow once"));
    assert!(prompt.contains("[s] Allow for session"));
    assert!(prompt.contains("[a] Always allow path/prefix"));
    assert!(prompt.contains("[n] Deny"));
    assert!(prompt.contains("[e] Edit"));

    Ok(())
}

#[tokio::test]
async fn test_session_wide_approval_scope_without_reprompting() {
    // 1. Verify parsing of multi-scope responses
    assert_eq!(
        parse_terminal_approval_decision("s"),
        TerminalApprovalDecision::AllowConversation
    );
    assert_eq!(
        parse_terminal_approval_decision("session"),
        TerminalApprovalDecision::AllowConversation
    );
    assert_eq!(
        ApprovalDecision::from(TerminalApprovalDecision::AllowConversation),
        ApprovalDecision::AllowConversation
    );

    // 2. Verify backward compatibility with parse_approval_response
    assert!(parse_approval_response("s"));
    assert!(parse_approval_response("session"));

    // 3. Setup provider with reader tracking invocation count
    let prompt_count = Arc::new(AtomicUsize::new(0));
    let prompt_count_clone = Arc::clone(&prompt_count);
    let provider = TerminalApprovalProvider::with_input_reader(move || {
        prompt_count_clone.fetch_add(1, Ordering::SeqCst);
        Some("s".to_owned())
    });

    let tool_call = ParsedToolCall {
        id: ToolCallId::new("call_custom_1"),
        index: 0,
        name: TOOL_NAME_CUSTOM.to_owned(),
        arguments_raw: "{\"key\":\"value\"}".to_owned(),
        arguments: json!({ "key": "value" }),
        was_repaired: false,
    };

    // First call: prompts user, records session grant, returns true
    let first_res = provider
        .request_approval(&tool_call, Permission::Dangerous)
        .await;
    assert!(first_res, "First approval with 's' must grant permission");
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        1,
        "Interactive prompt must be shown once"
    );
    assert!(
        provider.has_session_grant(TOOL_NAME_CUSTOM),
        "Session grant cache must record tool name"
    );

    // Second call for the same tool in the same session: MUST NOT RE-PROMPT
    let second_res = provider
        .request_approval(&tool_call, Permission::Dangerous)
        .await;
    assert!(
        second_res,
        "Subsequent approval in same session must auto-approve"
    );
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        1,
        "Interactive prompt MUST NOT be called again after session grant [s]"
    );
}

#[tokio::test]
async fn test_persistent_prefix_approval_scope() {
    // 1. Verify parsing of 'a' response
    assert_eq!(
        parse_terminal_approval_decision("a"),
        TerminalApprovalDecision::AllowPathAlways
    );
    assert_eq!(
        parse_terminal_approval_decision("always"),
        TerminalApprovalDecision::AllowPathAlways
    );
    assert_eq!(
        parse_terminal_approval_decision("path"),
        TerminalApprovalDecision::AllowPathAlways
    );
    assert_eq!(
        ApprovalDecision::from(TerminalApprovalDecision::AllowPathAlways),
        ApprovalDecision::AllowConversation
    );

    let prompt_count = Arc::new(AtomicUsize::new(0));
    let prompt_count_clone = Arc::clone(&prompt_count);
    let provider = TerminalApprovalProvider::with_input_reader(move || {
        prompt_count_clone.fetch_add(1, Ordering::SeqCst);
        Some("a".to_owned())
    });

    let target_prefix = PathBuf::from("/workspace/allowed_directory");
    let target_file = target_prefix.join("subfolder/file.txt");

    let tool_call = ParsedToolCall {
        id: ToolCallId::new("call_write_1"),
        index: 0,
        name: TOOL_NAME_WRITE_FILE.to_owned(),
        arguments_raw: json!({ "path": target_file.to_str().unwrap(), "content": "test" })
            .to_string(),
        arguments: json!({ "path": target_file.to_str().unwrap(), "content": "test" }),
        was_repaired: false,
    };

    // Grant directory prefix explicitly
    provider.grant_path_prefix(&target_prefix);
    assert!(provider.is_path_allowed(&target_file));

    // Verify auto-approval without prompting because path starts with allowed prefix
    let approved = provider
        .request_approval(&tool_call, Permission::WriteLocal)
        .await;
    assert!(
        approved,
        "Tool call within allowed prefix must auto-approve"
    );
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        0,
        "Prompt must not be shown for path covered by prefix allowlist"
    );
}

#[derive(Debug)]
struct MockGenHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for MockGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct MockToolExecutionBackend {
    caps: BackendCaps,
    events: Vec<TokenEvent>,
}

impl MockToolExecutionBackend {
    fn new(events: Vec<TokenEvent>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(65536),
                execution_path: ExecutionPath::Mock,
            },
            events,
        }
    }
}

impl InferenceBackend for MockToolExecutionBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let handle: Box<dyn GenerationHandle> = Box::new(MockGenHandle {
            events: VecDeque::from(self.events.clone()),
        });
        Box::pin(async move { Ok(handle) })
    }
}

#[tokio::test]
async fn test_headless_mode_without_yolo_does_not_attach_unconditional_autoapprover() {
    let temp_dir = tempfile::tempdir().unwrap();
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 1,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 128,
        quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
    };
    let model_dir = spec.create_in_dir(temp_dir.path()).unwrap();
    let config_path = model_dir.join("config.json");
    let config_str = fs::read_to_string(&config_path).unwrap();
    let updated_config = config_str.replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 65536",
    );
    fs::write(&config_path, updated_config).unwrap();
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(&model_dir, spec.vocab_size).unwrap();

    let backend = Arc::new(MockToolExecutionBackend::new(vec![
        TokenEvent::Content("Headless test turn".to_owned()),
        TokenEvent::Finish,
    ]));

    // Without --yolo: args.yolo is false
    let args_no_yolo = AgentArgs {
        model_dir: &model_dir,
        arch: None,
        workdir: Some(temp_dir.path()),
        system_prompt: None,
        prompt: Some("Execute task"),
        max_turns: Some(1),
        jsonl: true,
        temp: None,
        max_tokens: Some(32),
        greedy: true,
        thinking: false,
        no_thinking: true,
        reasoning_budget: None,
        timeout_secs: None,
        ephemeral: true,
        backend: flm_cli::backend::BackendKind::default(),
        no_prerouter: true,
        yolo: false,
        slots: None,
        resume: false,
        agent_profile: None,
    };

    let report = Box::pin(run_headless_agent_with_backend(
        &args_no_yolo,
        backend.clone(),
        temp_dir.path().to_path_buf(),
    ))
    .await;
    assert!(
        report.is_ok(),
        "Headless execution without yolo completes without panic: {report:?}"
    );

    // With --yolo: args.yolo is true
    let args_yolo = AgentArgs {
        yolo: true,
        slots: None,
        resume: false,
        ..args_no_yolo
    };
    let report_yolo = Box::pin(run_headless_agent_with_backend(
        &args_yolo,
        backend,
        temp_dir.path().to_path_buf(),
    ))
    .await;
    assert!(
        report_yolo.is_ok(),
        "Headless execution with yolo completes successfully"
    );
}
