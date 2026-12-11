// verification-level: V5
//! Acceptance test suite for live slash commands.
//!
//! Verifies live state wiring for `/tools`, `/undo`, `/think`, `/agent`,
//! `/agents`, `/attach`, `/steer`, `/model`, `/clear`, `/cost`, `/doctor`,
//! `/mcp`, and `/exit`.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig,
    slash_commands::SlashCommandOutcome,
    types::{PresetId, ThinkingMode},
};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 2048;
const TEST_PRESET_DEFAULT: &str = "default";
const TEST_MODEL_IDENTIFIER: &str = "custom-llm-v2";
const TEST_RUN_IDENTIFIER: &str = "run-test-99";
const TEST_STEER_DIRECTIVE: &str = "prioritize safety guardrails";

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock generation uncalled".to_owned()) })
    }
}

async fn create_test_app() -> (ChatApp, tempfile::TempDir) {
    let dir = tempdir().expect("tempdir created");
    let backend = Arc::new(MockBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("chat app opened");
    (app, dir)
}

#[tokio::test]
async fn test_slash_tools_live() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let outcome = app
        .execute_slash_command(&conv_id, "/tools")
        .await
        .expect("slash tools executed");

    match outcome {
        SlashCommandOutcome::ToolList { tools } => {
            assert!(
                !tools.is_empty(),
                "/tools should return live registered tools from ToolRegistry"
            );
            assert!(
                tools.len() >= 10,
                "expected at least 10 built-in agent tools, got {}",
                tools.len()
            );
            let joined = tools.join("\n");
            assert!(joined.contains("calculator"));
        }
        other => panic!("expected SlashCommandOutcome::ToolList, got {other:?}"),
    }
}

#[tokio::test]
async fn test_slash_undo_rewinds_cursor() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    // Populate conversation with 2 user+assistant turns
    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    let _user_msg_1 = tree
        .append_user_message("What is the meaning of life?".to_owned(), Vec::new())
        .expect("user message 1 appended");
    let asst_msg_1 = tree
        .append_assistant_message("42 is the answer.".to_owned())
        .expect("assistant message 1 appended");
    let _user_msg_2 = tree
        .append_user_message("And what is the question?".to_owned(), Vec::new())
        .expect("user message 2 appended");
    let asst_msg_2 = tree
        .append_assistant_message("6 by 9.".to_owned())
        .expect("assistant message 2 appended");

    assert_eq!(tree.cursor, Some(asst_msg_2));
    app.save_conversation(&conv_id, tree)
        .await
        .expect("conversation saved");

    // Rewind 1: cursor should move back 1 full turn (user_2 + asst_2) to asst_1
    let outcome = app
        .execute_slash_command(&conv_id, "/undo")
        .await
        .expect("slash undo executed");
    assert_eq!(outcome, SlashCommandOutcome::Undone { message_count: 2 });

    let tree_after_first = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    assert_eq!(
        tree_after_first.cursor,
        Some(asst_msg_1),
        "/undo should rewind cursor by one turn to prior assistant message"
    );

    // Rewind 2: cursor should move back 1 full turn (user_1 + asst_1) to None
    let outcome2 = app
        .execute_slash_command(&conv_id, "/undo")
        .await
        .expect("slash undo 2 executed");
    assert_eq!(outcome2, SlashCommandOutcome::Undone { message_count: 2 });

    let tree_after_second = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    assert_eq!(
        tree_after_second.cursor, None,
        "/undo should rewind cursor to None when root parent is reached"
    );
}

#[tokio::test]
async fn test_slash_think_mutates_active_preset() {
    let (app, _dir) = create_test_app().await;
    let deep_preset_id = PresetId::new("deep_reasoner");
    let mut deep_preset = flm_chat::Preset::default_assistant();
    deep_preset.id = deep_preset_id.clone();
    deep_preset.name = "Deep Reasoner".to_owned();
    deep_preset.thinking_enabled = true;
    deep_preset.thinking_mode = ThinkingMode::On;
    app.presets().write().await.register(deep_preset);

    let conv_id = app
        .create(deep_preset_id.clone())
        .await
        .expect("conversation created");

    // Initial state: thinking_enabled is true
    let thinking_enabled = app
        .presets()
        .read()
        .await
        .get(&deep_preset_id)
        .expect("preset found")
        .thinking_enabled;
    assert!(thinking_enabled);

    // Mutate with /think off
    let outcome = app
        .execute_slash_command(&conv_id, "/think off")
        .await
        .expect("slash think off executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::ThinkingChanged {
            mode: ThinkingMode::Off
        }
    );

    // Verify preset was mutated live
    let thinking_enabled_after_off = app
        .presets()
        .read()
        .await
        .get(&deep_preset_id)
        .expect("preset found")
        .thinking_enabled;
    assert!(
        !thinking_enabled_after_off,
        "/think off should set thinking_enabled = false on active preset"
    );

    // Mutate with /think auto
    let outcome = app
        .execute_slash_command(&conv_id, "/think auto")
        .await
        .expect("slash think auto executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::ThinkingChanged {
            mode: ThinkingMode::Auto
        }
    );
    let thinking_enabled_after_auto = app
        .presets()
        .read()
        .await
        .get(&deep_preset_id)
        .expect("preset found")
        .thinking_enabled;
    assert!(thinking_enabled_after_auto);

    // Mutate with /think compact
    let outcome = app
        .execute_slash_command(&conv_id, "/think compact")
        .await
        .expect("slash think compact executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::ThinkingChanged {
            mode: ThinkingMode::Compact
        }
    );
}

#[tokio::test]
async fn test_slash_agent_toggles_tools() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    // Turn agent on: should populate tools
    let outcome = app
        .execute_slash_command(&conv_id, "/agent on")
        .await
        .expect("slash agent on executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::AgentModeChanged { enabled: true }
    );
    let tools_non_empty = !app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .expect("preset found")
        .enabled_tools
        .is_empty();
    assert!(tools_non_empty);

    // Turn agent off: should clear tools
    let outcome = app
        .execute_slash_command(&conv_id, "/agent off")
        .await
        .expect("slash agent off executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::AgentModeChanged { enabled: false }
    );
    let tools_empty = app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .expect("preset found")
        .enabled_tools
        .is_empty();
    assert!(tools_empty);
}

#[tokio::test]
async fn test_slash_agents_attach_steer() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::new(TEST_PRESET_DEFAULT))
        .await
        .expect("conversation created");

    let outcome = app
        .execute_slash_command(&conv_id, "/agents")
        .await
        .expect("slash agents executed");
    assert_eq!(outcome, SlashCommandOutcome::RunList { runs: Vec::new() });

    let attach_cmd = format!("/attach {TEST_RUN_IDENTIFIER}");
    let outcome = app
        .execute_slash_command(&conv_id, &attach_cmd)
        .await
        .expect("slash attach executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::Attached {
            run_id: TEST_RUN_IDENTIFIER.to_owned()
        }
    );

    let steer_cmd = format!("/steer {TEST_RUN_IDENTIFIER} {TEST_STEER_DIRECTIVE}");
    let outcome = app
        .execute_slash_command(&conv_id, &steer_cmd)
        .await
        .expect("slash steer executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::Steered {
            run_id: TEST_RUN_IDENTIFIER.to_owned()
        }
    );
}

#[tokio::test]
async fn test_slash_model_switches_active_model() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let model_cmd = format!("/model {TEST_MODEL_IDENTIFIER}");
    let outcome = app
        .execute_slash_command(&conv_id, &model_cmd)
        .await
        .expect("slash model executed");
    assert_eq!(
        outcome,
        SlashCommandOutcome::ModelSwitched {
            model_id: TEST_MODEL_IDENTIFIER.to_owned()
        }
    );

    let model = app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .expect("preset found")
        .model
        .clone();
    assert_eq!(model.as_deref(), Some(TEST_MODEL_IDENTIFIER));
}

#[tokio::test]
async fn test_slash_clear_resets_nodes() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    let u1 = tree
        .append_user_message("Query 1".to_owned(), Vec::new())
        .expect("user message appended");
    tree.append_assistant_message("Answer 1".to_owned())
        .expect("assistant message appended");
    tree.append_user_message("Query 2".to_owned(), Vec::new())
        .expect("user message appended");
    assert!(tree.nodes.len() >= 3);
    app.save_conversation(&conv_id, tree)
        .await
        .expect("conversation saved");

    let outcome = app
        .execute_slash_command(&conv_id, "/clear")
        .await
        .expect("slash clear executed");
    assert_eq!(outcome, SlashCommandOutcome::Clear);

    let cleared_tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    assert_eq!(cleared_tree.nodes.len(), 1, "only root node preserved");
    assert_eq!(cleared_tree.root, Some(u1.clone()));
    assert_eq!(cleared_tree.cursor, Some(u1));
}

#[tokio::test]
async fn test_slash_cost_breakdown() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    tree.append_user_message("Detailed analysis question".to_owned(), Vec::new())
        .expect("user message appended");
    tree.append_assistant_message("Comprehensive analysis answer.".to_owned())
        .expect("assistant message appended");
    app.save_conversation(&conv_id, tree)
        .await
        .expect("conversation saved");

    let outcome = app
        .execute_slash_command(&conv_id, "/cost")
        .await
        .expect("slash cost executed");
    match outcome {
        SlashCommandOutcome::Cost { summary } => {
            assert!(summary.contains("Cost Breakdown"));
            assert!(summary.contains("Active Messages"));
            assert!(summary.contains("Prompt Characters"));
        }
        other => panic!("expected SlashCommandOutcome::Cost, got {other:?}"),
    }
}

#[tokio::test]
async fn test_slash_doctor_diagnostics() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let outcome = app
        .execute_slash_command(&conv_id, "/doctor")
        .await
        .expect("slash doctor executed");
    match outcome {
        SlashCommandOutcome::Doctor { report } => {
            assert!(report.contains("Diagnostic Report"));
            assert!(report.contains("Execution Path"));
            assert!(report.contains("Storage Directory"));
        }
        other => panic!("expected SlashCommandOutcome::Doctor, got {other:?}"),
    }
}

#[tokio::test]
async fn test_slash_mcp_listing() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let outcome = app
        .execute_slash_command(&conv_id, "/mcp")
        .await
        .expect("slash mcp executed");
    match outcome {
        SlashCommandOutcome::Mcp { servers } => {
            // Default config has no MCP bridges registered
            let display = SlashCommandOutcome::Mcp { servers }.to_display_markdown();
            assert!(display.contains("MCP"));
        }
        other => panic!("expected SlashCommandOutcome::Mcp, got {other:?}"),
    }
}

#[tokio::test]
async fn test_slash_exit_outcome() {
    let (app, _dir) = create_test_app().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let outcome = app
        .execute_slash_command(&conv_id, "/exit")
        .await
        .expect("slash exit executed");
    assert_eq!(outcome, SlashCommandOutcome::Exit);
    assert!(outcome.to_display_markdown().contains("exit"));

    let outcome_quit = app
        .execute_slash_command(&conv_id, "/quit")
        .await
        .expect("slash quit executed");
    assert_eq!(outcome_quit, SlashCommandOutcome::Exit);
}

#[tokio::test]
async fn test_ensemble_branch_failure_marks_branch_failed_without_fabricating_candidate_response() {
    let dir = tempdir().expect("tempdir");
    let failing = Arc::new(flm_chat::MockBackend::failing("simulated backend outage"));
    let app = ChatApp::open(ChatConfig::new(dir.path()), failing)
        .await
        .expect("open app");
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    let (group, outcome) = app
        .handle_ensemble_or_split_slash_command(&conv_id, "/ensemble 2 Refactor parser")
        .await
        .expect("ensemble command")
        .expect("matched ensemble");
    let md = outcome.to_display_markdown();
    assert!(
        !md.contains("Candidate response for:"),
        "must never fabricate Candidate response on failed backend: {md}"
    );
    assert!(
        group.branches.iter().all(|b| !b.is_complete),
        "failed branches must be marked incomplete: {group:?}"
    );
    let tree = app.get_conversation(&conv_id).await.expect("tree");
    for b in &group.branches {
        let node = tree.nodes.get(&b.leaf_message_id).expect("branch node");
        assert_eq!(
            node.execution_status,
            Some(flm_chat::TurnExecutionStatus::Failed)
        );
    }
}
