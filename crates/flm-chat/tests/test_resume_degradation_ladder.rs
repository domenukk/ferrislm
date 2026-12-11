// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for Track L69.E.3: Resumption degradation ladder.
//!
//! Design: `docs/design/persistence_and_resume.md` §4.2.
//! Evaluates the 7-condition degradation ladder:
//! - Row 1: Same model + matching `PrefixKey`, snapshot present -> `ContinueOutputWithKv`
//! - Row 2: Same model + matching `PrefixKey`, snapshot missing -> `ContinueOutputPrefill`
//! - Row 3a: Interrupted in tool call: idempotent tool -> `ReissueToolCall`
//! - Row 3b: Interrupted in tool call: non-idempotent tool -> `ResumePrompt` { reason: `NonIdempotentTool` }
//! - Row 4a: Model changed -> `ResumePrompt` { reason: `ModelChanged` }
//! - Row 4b: Key mismatch -> `ResumePrompt` { reason: `PrefixKeyMismatch` }
//! - Row 4c: Policy `resume_prompt` -> `ResumePrompt` { reason: `Policy` }
//! - Row 5: Policy `restore_view` -> `MarkInterrupted`
//! - Row 6: Policy off -> `MarkInterrupted`
//! - Row 7: Age > `resume_max_age_secs` -> `MarkInterrupted`
#![cfg(test)]

use std::{collections::BTreeMap, error::Error, path::PathBuf, sync::Arc};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, Tool, ToolName,
    ToolSpec, durable::DurableGenerationCheckpoint, registry::ToolRegistry,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationTree, DEFAULT_MODEL_NAME, DegradationAction,
    InFlightTurnRef, InterruptedToolInfo, NON_IDEMPOTENT_TOOL_NOTICE, PresetId, ResumePromptReason,
    ResumptionEvaluationContext, SessionState, TurnExecutionStatus, TurnId, current_timestamp_secs,
    detect_interrupted_tool, evaluate_degradation_ladder,
};
use flm_common::cache::PrefixCompatibilityKey;
use flm_config::AutoresumePolicy;

const TEST_MODEL_A: &str = "model_alpha";
const TEST_MODEL_B: &str = "model_beta";
const TEST_TOOL_READ_NAME: &str = "file_read";
const TEST_TOOL_WRITE_NAME: &str = "file_write";
const TEST_MAX_AGE_SECS: u64 = 300;
const TEST_BASE_TIME_SECS: u64 = 1_726_800_000;
const TEST_ELAPSED_RECENT_SECS: u64 = 60;
const TEST_ELAPSED_EXPIRED_SECS: u64 = 600;
const TEST_RUN_ID: &str = "run_deg_ladder_01";
const TEST_SNAPSHOT_ID: &str = "kv_snapshot_42";
const TEST_INPUT_TEXT: &str = "Please inspect the configuration.";
const TEST_CALL_ID_1: &str = "call_read_001";
const TEST_CALL_ID_2: &str = "call_write_002";
const TEST_CALL_ARGS: &str = "{\"path\": \"test.txt\"}";
const TEST_TOOL_OUTPUT: &str = "content: ok";
const CONFIG_FILE_NAME: &str = "agent.toml";

fn create_prefix_compat_key(checkpoint_id: &str) -> PrefixCompatibilityKey {
    PrefixCompatibilityKey {
        checkpoint_id: checkpoint_id.to_owned(),
        config_revision: "rev_1".to_owned(),
        active_lora_map: BTreeMap::new(),
        quant_struct: "q4_k_m".to_owned(),
        dtype_sizes: BTreeMap::new(),
        shader_revision_hash: "hash_abc123".to_owned(),
    }
}

/// Table-driven test case representing a row in `docs/design/persistence_and_resume.md §4.2`.
struct DegradationLadderRow {
    row_label: &'static str,
    policy: AutoresumePolicy,
    elapsed_secs: u64,
    checkpoint_model: Option<&'static str>,
    current_model: &'static str,
    checkpoint_key_id: Option<&'static str>,
    current_key_id: Option<&'static str>,
    has_kv_snapshot: bool,
    interrupted_tool: Option<(&'static str, bool)>,
    expected_action: DegradationAction,
}

#[test]
fn test_degradation_ladder_table_driven_all_rows() {
    let rows = vec![
        // Row 1: Same model + matching PrefixKey, snapshot present -> ContinueOutputWithKv
        DegradationLadderRow {
            row_label: "Row 1: same model, matching prefix key, kv snapshot present",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::ContinueOutputWithKv,
        },
        // Row 2: Same model + matching PrefixKey, snapshot missing -> ContinueOutputPrefill
        DegradationLadderRow {
            row_label: "Row 2: same model, matching prefix key, snapshot missing",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: false,
            interrupted_tool: None,
            expected_action: DegradationAction::ContinueOutputPrefill,
        },
        // Row 3a: Interrupted inside a tool call, tool is idempotent -> ReissueToolCall
        DegradationLadderRow {
            row_label: "Row 3a: interrupted in tool call, idempotent tool",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: Some((TEST_TOOL_READ_NAME, true)),
            expected_action: DegradationAction::ReissueToolCall,
        },
        // Row 3b: Interrupted inside a tool call, tool is NOT idempotent -> ResumePrompt { NonIdempotentTool }
        DegradationLadderRow {
            row_label: "Row 3b: interrupted in tool call, non-idempotent tool",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: Some((TEST_TOOL_WRITE_NAME, false)),
            expected_action: DegradationAction::ResumePrompt {
                reason: ResumePromptReason::NonIdempotentTool,
            },
        },
        // Row 4a: Model changed -> ResumePrompt { ModelChanged }
        DegradationLadderRow {
            row_label: "Row 4a: target model changed",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_B,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::ResumePrompt {
                reason: ResumePromptReason::ModelChanged,
            },
        },
        // Row 4b: Prefix compatibility key mismatch -> ResumePrompt { PrefixKeyMismatch }
        DegradationLadderRow {
            row_label: "Row 4b: prefix compatibility key mismatch",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_2"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::ResumePrompt {
                reason: ResumePromptReason::PrefixKeyMismatch,
            },
        },
        // Row 4c: Policy resume_prompt -> ResumePrompt { Policy }
        DegradationLadderRow {
            row_label: "Row 4c: policy resume_prompt",
            policy: AutoresumePolicy::ResumePrompt,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::ResumePrompt {
                reason: ResumePromptReason::Policy,
            },
        },
        // Row 5: Policy restore_view -> MarkInterrupted
        DegradationLadderRow {
            row_label: "Row 5: policy restore_view",
            policy: AutoresumePolicy::RestoreView,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::MarkInterrupted,
        },
        // Row 6: Policy off -> MarkInterrupted
        DegradationLadderRow {
            row_label: "Row 6: policy off",
            policy: AutoresumePolicy::Off,
            elapsed_secs: TEST_ELAPSED_RECENT_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::MarkInterrupted,
        },
        // Row 7: Age > resume_max_age_secs -> MarkInterrupted
        DegradationLadderRow {
            row_label: "Row 7: turn age exceeds resume_max_age_secs",
            policy: AutoresumePolicy::ContinueOutput,
            elapsed_secs: TEST_ELAPSED_EXPIRED_SECS,
            checkpoint_model: Some(TEST_MODEL_A),
            current_model: TEST_MODEL_A,
            checkpoint_key_id: Some("ckpt_key_1"),
            current_key_id: Some("ckpt_key_1"),
            has_kv_snapshot: true,
            interrupted_tool: None,
            expected_action: DegradationAction::MarkInterrupted,
        },
    ];

    for case in rows {
        let cp_key = case.checkpoint_key_id.map(create_prefix_compat_key);
        let cur_key = case.current_key_id.map(create_prefix_compat_key);
        let interrupted_tool =
            case.interrupted_tool
                .map(|(name, idempotent)| InterruptedToolInfo {
                    name: name.to_owned(),
                    idempotent,
                });

        let ctx = ResumptionEvaluationContext {
            started_at_secs: TEST_BASE_TIME_SECS,
            now_secs: TEST_BASE_TIME_SECS.saturating_add(case.elapsed_secs),
            resume_max_age_secs: TEST_MAX_AGE_SECS,
            policy: case.policy,
            checkpoint_model: case.checkpoint_model,
            current_model: case.current_model,
            checkpoint_prefix_key: cp_key.as_ref(),
            current_prefix_key: cur_key.as_ref(),
            has_kv_snapshot: case.has_kv_snapshot,
            interrupted_tool,
        };

        let actual_action = evaluate_degradation_ladder(&ctx);
        assert_eq!(
            actual_action, case.expected_action,
            "failed evaluation for row: {}",
            case.row_label
        );
    }
}

// ---------------------------------------------------------------------------
// Unit tests for detect_interrupted_tool
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MockTool {
    spec: ToolSpec,
}

impl Tool for MockTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }
}

#[test]
fn test_detect_interrupted_tool_uncompleted_call() {
    let mut reg = ToolRegistry::new(flm_agent::Policy::default());
    reg.register(MockTool {
        spec: ToolSpec::new(
            ToolName::new(TEST_TOOL_READ_NAME),
            "Read file content",
            ToolSpec::empty_parameters(),
        )
        .with_idempotent(true),
    })
    .expect("register read tool");
    reg.register(MockTool {
        spec: ToolSpec::new(
            ToolName::new(TEST_TOOL_WRITE_NAME),
            "Write file content",
            ToolSpec::empty_parameters(),
        )
        .with_idempotent(false),
    })
    .expect("register write tool");

    let conv_id = ConversationId::new("conv_tool_detect");
    let mut tree = ConversationTree::new(conv_id, PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())
        .expect("user message");
    let asst_id = tree
        .append_assistant_placeholder(Some(TEST_MODEL_A.to_owned()))
        .expect("asst msg");

    // Case 1: No tool calls -> None
    assert_eq!(
        detect_interrupted_tool(&tree, &asst_id, None, &reg),
        None,
        "empty content must detect no interrupted tool"
    );

    // Case 2: Idempotent tool call without result -> Some with idempotent: true
    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: flm_agent::ToolCallId::new(TEST_CALL_ID_1),
            name: TEST_TOOL_READ_NAME.to_owned(),
            arguments: TEST_CALL_ARGS.to_owned(),
        });
    }
    let detected = detect_interrupted_tool(&tree, &asst_id, None, &reg);
    assert_eq!(
        detected,
        Some(InterruptedToolInfo {
            name: TEST_TOOL_READ_NAME.to_owned(),
            idempotent: true,
        }),
        "uncompleted idempotent tool call must be detected"
    );

    // Case 3: Result added -> None
    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolResult {
            id: flm_agent::ToolCallId::new(TEST_CALL_ID_1),
            output: TEST_TOOL_OUTPUT.to_owned(),
            is_error: false,
        });
    }
    assert_eq!(
        detect_interrupted_tool(&tree, &asst_id, None, &reg),
        None,
        "completed tool call must not be detected as interrupted"
    );

    // Case 4: Non-idempotent tool call without result -> Some with idempotent: false
    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: flm_agent::ToolCallId::new(TEST_CALL_ID_2),
            name: TEST_TOOL_WRITE_NAME.to_owned(),
            arguments: TEST_CALL_ARGS.to_owned(),
        });
    }
    let detected_write = detect_interrupted_tool(&tree, &asst_id, None, &reg);
    assert_eq!(
        detected_write,
        Some(InterruptedToolInfo {
            name: TEST_TOOL_WRITE_NAME.to_owned(),
            idempotent: false,
        }),
        "uncompleted non-idempotent tool call must be detected with idempotent=false"
    );
}

// ---------------------------------------------------------------------------
// End-to-end ChatApp integration tests
// ---------------------------------------------------------------------------

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to clean up test directory: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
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
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle);
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockGenerationHandle;

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(std::future::ready(Some(TokenEvent::Finish)))
    }

    fn abort(&mut self) {}
}

#[tokio::test]
async fn test_resume_non_idempotent_tool_degrades_to_prompt_with_notice()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-deg-tool")?;
    let backend = Arc::new(MockBackend::new());

    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, flm_chat::ModelStatus::Ready, None)
        .await;

    let conv_id = ConversationId::new("conv_deg_tool_01");
    let turn_id = TurnId::new("turn_deg_tool_01");

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(DEFAULT_MODEL_NAME.to_owned()))?;

    // Simulate in-flight interruption inside a non-idempotent tool call (`file_write` is built-in non-idempotent)
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        node.message.content.push(ContentPart::ToolCall {
            id: flm_agent::ToolCallId::new(TEST_CALL_ID_2),
            name: TEST_TOOL_WRITE_NAME.to_owned(),
            arguments: TEST_CALL_ARGS.to_owned(),
        });
    }
    app.save_conversation(&conv_id, tree).await?;

    let checkpoint = DurableGenerationCheckpoint {
        run_id: TEST_RUN_ID.to_owned(),
        trajectory_id: conv_id.as_str().to_owned(),
        turn_index: 0,
        model_id: DEFAULT_MODEL_NAME.to_owned(),
        committed_token_count: 8,
        partial_assistant_text: "<tool_call>...".to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: TEST_SNAPSHOT_ID.to_owned(),
        rng_seed_state: 42,
        partial_token_ids: vec![1, 2, 3, 4],
        checkpointed_at_ms: 1_000_000,
    };
    app.put_checkpoint(turn_id.as_str(), &checkpoint).await?;

    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let resumed_turns = app.resume_in_flight_turns().await?;
    assert_eq!(
        resumed_turns.len(),
        1,
        "prompt resumption must start a new generation turn"
    );

    // Verify original interrupted assistant node was marked Interrupted and contains the notice
    let updated_tree = app.get_conversation(&conv_id).await?;
    let orig_node = updated_tree
        .nodes
        .get(&asst_msg_id)
        .expect("original assistant node exists");

    assert_eq!(
        orig_node.execution_status,
        Some(TurnExecutionStatus::Interrupted),
        "interrupted assistant node must be marked Interrupted"
    );

    let has_notice = orig_node.message.content.iter().any(|part| match part {
        ContentPart::Text(t) => t.contains(NON_IDEMPOTENT_TOOL_NOTICE),
        _ => false,
    });
    assert!(
        has_notice,
        "interrupted draft must have NON_IDEMPOTENT_TOOL_NOTICE appended"
    );

    Ok(())
}

#[tokio::test]
async fn test_resume_expired_turn_marks_interrupted_without_generation()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-expired")?;
    let toml_expired = "[session]\nresume_max_age_secs = 60\n";
    std::fs::write(temp_dir.path().join(CONFIG_FILE_NAME), toml_expired)?;

    let backend = Arc::new(MockBackend::new());
    let config_store = Arc::new(flm_config::FsConfigStore::new(
        flm_config::LayerPaths::user_only(temp_dir.path().join(CONFIG_FILE_NAME)),
    ));
    let loader = flm_config::ConfigLoader::with_store(config_store);
    let config_service = Arc::new(flm_chat::ConfigService::new(loader)?);

    let mut cfg =
        ChatConfig::new(temp_dir.path().to_path_buf()).with_config_service(config_service);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, flm_chat::ModelStatus::Ready, None)
        .await;

    let conv_id = ConversationId::new("conv_expired_01");
    let turn_id = TurnId::new("turn_expired_01");

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(DEFAULT_MODEL_NAME.to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
    }
    app.save_conversation(&conv_id, tree).await?;

    // In-flight turn started 600 seconds ago (older than 60s limit)
    let old_timestamp = current_timestamp_secs().saturating_sub(600);
    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            old_timestamp,
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let resumed_turns = app.resume_in_flight_turns().await?;
    assert!(
        resumed_turns.is_empty(),
        "expired turn must not start any generation"
    );

    // Verify turn marked Interrupted
    let updated_tree = app.get_conversation(&conv_id).await?;
    let node = updated_tree
        .nodes
        .get(&asst_msg_id)
        .expect("assistant node exists");
    assert_eq!(
        node.execution_status,
        Some(TurnExecutionStatus::Interrupted),
        "expired in-flight turn must be marked Interrupted in tree"
    );

    // Verify session in_flight was cleared
    let updated_session = app.get_session_state().await?.expect("session exists");
    assert_eq!(
        updated_session.in_flight, None,
        "in_flight reference must be cleared from session state"
    );

    Ok(())
}

#[tokio::test]
async fn test_resume_restore_view_policy_marks_interrupted() -> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-restore-view")?;
    let toml_restore_view = "[session]\nautoresume = \"restore_view\"\n";
    std::fs::write(temp_dir.path().join(CONFIG_FILE_NAME), toml_restore_view)?;

    let backend = Arc::new(MockBackend::new());
    let config_store = Arc::new(flm_config::FsConfigStore::new(
        flm_config::LayerPaths::user_only(temp_dir.path().join(CONFIG_FILE_NAME)),
    ));
    let loader = flm_config::ConfigLoader::with_store(config_store);
    let config_service = Arc::new(flm_chat::ConfigService::new(loader)?);

    let mut cfg =
        ChatConfig::new(temp_dir.path().to_path_buf()).with_config_service(config_service);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;

    let conv_id = ConversationId::new("conv_rv_01");
    let turn_id = TurnId::new("turn_rv_01");

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(DEFAULT_MODEL_NAME.to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
    }
    app.save_conversation(&conv_id, tree).await?;

    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let resumed_turns = app.resume_in_flight_turns().await?;
    assert!(
        resumed_turns.is_empty(),
        "restore_view policy must not resume generation"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    let node = updated_tree
        .nodes
        .get(&asst_msg_id)
        .expect("assistant node exists");
    assert_eq!(
        node.execution_status,
        Some(TurnExecutionStatus::Interrupted),
        "restore_view policy must mark turn Interrupted"
    );

    let updated_session = app.get_session_state().await?.expect("session exists");
    assert_eq!(
        updated_session.in_flight, None,
        "restore_view policy must clear session in_flight"
    );

    Ok(())
}
