// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration and unit tests for live conversation overview states,
//! relative-time formatting, tool/subagent/waiting state transitions, and
//! trajectory rollback/fork summary invariants.
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, ToolCallId,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationLiveState, ConversationTree,
    DEFAULT_MODEL_NAME, LiveInferencePhase, ModelStatus, PendingDecisionKind, PresetId, UserInput,
    events::ChatEvent,
    overview::{
        JSON_KEY_LAST_MESSAGE_AGO, JSON_KEY_LIVE_STATUS_LABEL, RELATIVE_TIME_JUST_NOW,
        RELATIVE_TIME_YESTERDAY, STATUS_LABEL_FAILED, STATUS_LABEL_QUEUED, STATUS_LABEL_RUNNING,
        STATUS_LABEL_RUNNING_TOOLS, STATUS_LABEL_WAITING, format_relative_time_ago,
        is_subagent_tool_name,
    },
    types::AttachmentRef,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed removing temporary directory: {err}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct ScriptedTurnBackend {
    caps: BackendCaps,
    turns: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
}

impl ScriptedTurnBackend {
    fn new(turns: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            turns: Arc::new(Mutex::new(turns)),
        }
    }
}

#[derive(Debug)]
struct ScriptedHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for ScriptedTurnBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                vec![
                    TokenEvent::Content("Fallback response.".to_owned()),
                    TokenEvent::Finish,
                ]
            } else {
                guard.remove(0)
            }
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

#[test]
fn test_format_relative_time_ago_all_buckets_and_clock_skew() {
    let now_ms: u64 = 1_800_000_000_000;

    // Zero or future timestamps (clock skew) return "just now"
    assert_eq!(format_relative_time_ago(0, now_ms), RELATIVE_TIME_JUST_NOW);
    assert_eq!(
        format_relative_time_ago(now_ms + 60_000, now_ms),
        RELATIVE_TIME_JUST_NOW
    );
    assert_eq!(
        format_relative_time_ago(now_ms, now_ms),
        RELATIVE_TIME_JUST_NOW
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 9_000, now_ms),
        RELATIVE_TIME_JUST_NOW
    );

    // Seconds bucket (10s .. 59s)
    assert_eq!(format_relative_time_ago(now_ms - 10_000, now_ms), "10s ago");
    assert_eq!(format_relative_time_ago(now_ms - 45_000, now_ms), "45s ago");
    assert_eq!(format_relative_time_ago(now_ms - 59_000, now_ms), "59s ago");

    // Minutes bucket (60s .. 3599s)
    assert_eq!(format_relative_time_ago(now_ms - 60_000, now_ms), "1m ago");
    assert_eq!(
        format_relative_time_ago(now_ms - 3_599_000, now_ms),
        "59m ago"
    );

    // Hours bucket (3600s .. 86399s)
    assert_eq!(
        format_relative_time_ago(now_ms - 3_600_000, now_ms),
        "1h ago"
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 86_399_000, now_ms),
        "23h ago"
    );

    // Yesterday bucket (86400s .. 172799s)
    assert_eq!(
        format_relative_time_ago(now_ms - 86_400_000, now_ms),
        RELATIVE_TIME_YESTERDAY
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 172_799_000, now_ms),
        RELATIVE_TIME_YESTERDAY
    );

    // Days bucket (2d .. 6d)
    assert_eq!(
        format_relative_time_ago(now_ms - 172_800_000, now_ms),
        "2d ago"
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 518_400_000, now_ms),
        "6d ago"
    );

    // Weeks bucket (1w .. 4w)
    assert_eq!(
        format_relative_time_ago(now_ms - 604_800_000, now_ms),
        "1w ago"
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 2_419_200_000, now_ms),
        "4w ago"
    );

    // Months bucket (1mo .. 11mo)
    assert_eq!(
        format_relative_time_ago(now_ms - 2_592_000_000, now_ms),
        "1mo ago"
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 7_776_000_000, now_ms),
        "3mo ago"
    );

    // Years bucket (>= 365d)
    assert_eq!(
        format_relative_time_ago(now_ms - 31_536_000_000, now_ms),
        "1y ago"
    );
    assert_eq!(
        format_relative_time_ago(now_ms - 63_072_000_000, now_ms),
        "2y ago"
    );
}

#[test]
fn test_status_label_exhaustive() {
    // 1. Subagent tool name classification
    for subagent_tool in [
        "spawn_subagent",
        "wait_subagents",
        "invoke_subagent",
        "send_subagent_message",
        "delegate_to_peer",
        "run_workflow",
        "swarm",
    ] {
        assert!(
            is_subagent_tool_name(subagent_tool),
            "expected {subagent_tool} to be recognized as a subagent tool"
        );
    }
    assert!(!is_subagent_tool_name("bash"));
    assert!(!is_subagent_tool_name("read_file"));

    // 2. ConversationLiveState::status_label across all variants
    assert_eq!(ConversationLiveState::Idle.status_label(), None);
    assert_eq!(
        ConversationLiveState::Queued { position: 0 }
            .status_label()
            .as_deref(),
        Some(STATUS_LABEL_QUEUED)
    );
    assert_eq!(
        ConversationLiveState::Queued { position: 3 }
            .status_label()
            .as_deref(),
        Some("Queued (#3)")
    );
    assert_eq!(
        ConversationLiveState::Inferring {
            phase: String::new(),
            tokens_generated: 0,
        }
        .status_label()
        .as_deref(),
        Some(STATUS_LABEL_RUNNING)
    );
    assert_eq!(
        ConversationLiveState::Inferring {
            phase: "Generating".to_owned(),
            tokens_generated: 64,
        }
        .status_label()
        .as_deref(),
        Some("Generating (64 tok)")
    );
    assert_eq!(
        ConversationLiveState::RunningTools {
            active_tools: Vec::new(),
            subagents_running: 0,
        }
        .status_label()
        .as_deref(),
        Some(STATUS_LABEL_RUNNING_TOOLS)
    );
    assert_eq!(
        ConversationLiveState::RunningTools {
            active_tools: Vec::new(),
            subagents_running: 1,
        }
        .status_label()
        .as_deref(),
        Some("Running 1 subagent")
    );
    assert_eq!(
        ConversationLiveState::RunningTools {
            active_tools: Vec::new(),
            subagents_running: 3,
        }
        .status_label()
        .as_deref(),
        Some("Running 3 subagents")
    );
    assert_eq!(
        ConversationLiveState::RunningTools {
            active_tools: vec!["bash".to_owned()],
            subagents_running: 0,
        }
        .status_label()
        .as_deref(),
        Some("Running bash")
    );
    assert_eq!(
        ConversationLiveState::RunningTools {
            active_tools: vec!["spawn_subagent".to_owned()],
            subagents_running: 1,
        }
        .status_label()
        .as_deref(),
        Some("spawn_subagent · 1 subagent")
    );
    assert_eq!(
        ConversationLiveState::Waiting {
            reason: String::new(),
            subagents_running: 0,
        }
        .status_label()
        .as_deref(),
        Some(STATUS_LABEL_WAITING)
    );
    assert_eq!(
        ConversationLiveState::Waiting {
            reason: String::new(),
            subagents_running: 1,
        }
        .status_label()
        .as_deref(),
        Some("Waiting for 1 subagent")
    );
    assert_eq!(
        ConversationLiveState::Waiting {
            reason: String::new(),
            subagents_running: 2,
        }
        .status_label()
        .as_deref(),
        Some("Waiting for 2 subagents")
    );
    assert_eq!(
        ConversationLiveState::Waiting {
            reason: "Waiting for rate limit".to_owned(),
            subagents_running: 0,
        }
        .status_label()
        .as_deref(),
        Some("Waiting for rate limit")
    );
    assert_eq!(
        ConversationLiveState::AwaitingDecision {
            decision: PendingDecisionKind::ToolApproval {
                call_id: "c_1".to_owned(),
                tool_name: "bash".to_owned(),
                risk_summary: "rm -rf /tmp/test".to_owned(),
            },
            since_ms: 1_000,
        }
        .status_label()
        .as_deref(),
        Some("Approve tool `bash`: rm -rf /tmp/test")
    );
    assert_eq!(
        ConversationLiveState::Failed {
            error_preview: String::new()
        }
        .status_label()
        .as_deref(),
        Some(STATUS_LABEL_FAILED)
    );
    assert_eq!(
        ConversationLiveState::Failed {
            error_preview: "Out of VRAM".to_owned()
        }
        .status_label()
        .as_deref(),
        Some("Failed: Out of VRAM")
    );
}

#[test]
fn test_from_live_inference_phase_exhaustive() {
    let wait_tool_phase = LiveInferencePhase::ExecutingTool {
        tool_name: "wait_subagents".to_owned(),
        target: String::new(),
    };
    assert_eq!(
        ConversationLiveState::from_live_inference_phase(&wait_tool_phase, 0),
        ConversationLiveState::Waiting {
            reason: "Waiting for subagents".to_owned(),
            subagents_running: 1,
        }
    );

    let spawn_tool_phase = LiveInferencePhase::ExecutingTool {
        tool_name: "spawn_subagent".to_owned(),
        target: "auditor".to_owned(),
    };
    assert_eq!(
        ConversationLiveState::from_live_inference_phase(&spawn_tool_phase, 0),
        ConversationLiveState::RunningTools {
            active_tools: vec!["spawn_subagent".to_owned()],
            subagents_running: 1,
        }
    );

    let regular_tool_phase = LiveInferencePhase::ExecutingTool {
        tool_name: "read_file".to_owned(),
        target: "src/main.rs".to_owned(),
    };
    assert_eq!(
        ConversationLiveState::from_live_inference_phase(&regular_tool_phase, 0),
        ConversationLiveState::RunningTools {
            active_tools: vec!["read_file".to_owned()],
            subagents_running: 0,
        }
    );

    let backoff_phase = LiveInferencePhase::ServerBackoffRetry {
        endpoint: "http://peer:8080".to_owned(),
        model_id: "pro".to_owned(),
        attempt: 2,
        max_attempts: 5,
        next_retry_in_ms: 500,
        elapsed_ms: 1_000,
        max_retry_duration_ms: 10_000,
        reason: "503 Busy".to_owned(),
    };
    assert!(matches!(
        ConversationLiveState::from_live_inference_phase(&backoff_phase, 0),
        ConversationLiveState::Waiting { .. }
    ));

    let unreachable_phase = LiveInferencePhase::ServerUnreachable {
        endpoint: "http://peer:8080".to_owned(),
        reason: "Connection refused".to_owned(),
    };
    assert_eq!(
        ConversationLiveState::from_live_inference_phase(&unreachable_phase, 0),
        ConversationLiveState::Failed {
            error_preview: "Connection refused".to_owned(),
        }
    );

    let decoding_phase = LiveInferencePhase::DecodingTokens {
        generated_tokens: 19,
        tokens_per_sec: 48.0,
    };
    assert_eq!(
        ConversationLiveState::from_live_inference_phase(&decoding_phase, 0),
        ConversationLiveState::Inferring {
            phase: decoding_phase.badge_label(),
            tokens_generated: 19,
        }
    );
}

#[tokio::test]
async fn test_tree_summary_fallback_previews_and_rollback_fork_consistency()
-> Result<(), Box<dyn Error>> {
    // 1. Reasoning-only assistant message fallback preview
    let mut tree = ConversationTree::new(
        ConversationId::new("c_fallbacks"),
        PresetId::new("assistant"),
    );
    let r_id = tree.append_assistant_placeholder(Some("m1".to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&r_id) {
        node.message.content = vec![ContentPart::Reasoning(
            "Analyzing lock order hierarchy".to_owned(),
        )];
    }
    assert_eq!(tree.cursor.as_ref(), Some(&r_id));
    assert_eq!(
        tree.summary().last_message_preview.as_deref(),
        Some("Analyzing lock order hierarchy")
    );

    // 2. ToolCall-only assistant message is a secondary fallback: prefers prior readable message,
    //    and surfaces `Ran <tool>` when the branch has no readable text/reasoning yet.
    let tc_id = tree.append_assistant_placeholder(Some("m1".to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&tc_id) {
        node.message.content = vec![ContentPart::ToolCall {
            id: ToolCallId::new("call_1"),
            name: "spawn_subagent".to_owned(),
            arguments: serde_json::json!({"role": "auditor"}).to_string(),
        }];
    }
    assert_eq!(
        tree.summary().last_message_preview.as_deref(),
        Some("Analyzing lock order hierarchy")
    );
    let mut tool_only_tree = ConversationTree::new(
        ConversationId::new("c_tool_only"),
        PresetId::new("assistant"),
    );
    let only_tc_id = tool_only_tree.append_assistant_placeholder(Some("m1".to_owned()))?;
    if let Some(node) = tool_only_tree.nodes.get_mut(&only_tc_id) {
        node.message.content = vec![ContentPart::ToolCall {
            id: ToolCallId::new("call_1"),
            name: "spawn_subagent".to_owned(),
            arguments: serde_json::json!({"role": "auditor"}).to_string(),
        }];
    }
    assert_eq!(
        tool_only_tree.summary().last_message_preview.as_deref(),
        Some("Ran spawn_subagent")
    );

    // 3. ToolResult fallback preview
    let tool_result_node_id =
        tree.append_tool_result_message("Subagent auditor completed 0 findings".to_owned())?;
    assert_eq!(tree.cursor.as_ref(), Some(&tool_result_node_id));
    assert_eq!(
        tree.summary().last_message_preview.as_deref(),
        Some("Subagent auditor completed 0 findings")
    );

    // 4. Attachment-only user message fallback preview (when message.content is empty)
    let att_id = tree.append_user_message(
        String::new(),
        vec![AttachmentRef {
            hash: "deadbeef".repeat(8),
            name: "crash_dump.log".to_owned(),
            mime_type: "text/plain".to_owned(),
            size_bytes: 128,
        }],
    )?;
    if let Some(node) = tree.nodes.get_mut(&att_id) {
        node.message.content.clear();
    }
    assert_eq!(
        tree.summary().last_message_preview.as_deref(),
        Some("crash_dump.log")
    );

    // 5. Verify `/undo` rollback and `fork_conversation` update `last_message_preview` in ChatApp overview
    let dir = TempDir::new("flm-overview-rollback-fork")?;
    let engine = ScriptedTurnBackend::new(vec![
        vec![
            TokenEvent::Content("First turn assistant reply.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Second turn assistant reply.".to_owned()),
            TokenEvent::Finish,
        ],
    ]);
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(engine)).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv = app.create(PresetId::new("assistant")).await?;
    let mut s1 = app
        .send(conv.clone(), UserInput::text("Turn 1 user question"))
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let first_turn_leaf = app
        .get_conversation(&conv)
        .await?
        .cursor
        .ok_or("missing cursor after turn 1")?;

    let mut s2 = app
        .send(conv.clone(), UserInput::text("Turn 2 user question"))
        .await?;
    while let Some(ev) = s2.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let before_undo = app
        .sync_overview_from_store()
        .await?
        .into_iter()
        .find(|s| s.id == conv)
        .ok_or("missing conv summary before undo")?;
    assert_eq!(
        before_undo.last_message_preview.as_deref(),
        Some("Second turn assistant reply.")
    );

    // Fork at `first_turn_leaf` and verify forked conversation's preview is Turn 1's reply
    let forked_tree = app
        .fork_conversation(&conv, Some(first_turn_leaf), Some("Forked Chat".to_owned()))
        .await?;
    let forked_summary = app
        .sync_overview_from_store()
        .await?
        .into_iter()
        .find(|s| s.id == forked_tree.conversation_id)
        .ok_or("missing forked summary")?;
    assert_eq!(
        forked_summary.last_message_preview.as_deref(),
        Some("First turn assistant reply.")
    );

    // Undo Turn 2 on `conv` and verify `last_message_preview` rolls back to Turn 1's reply
    let undo_outcome = app.execute_slash_command(&conv, "/undo").await?;
    assert_ne!(undo_outcome.to_display_markdown(), "");
    let after_undo = app
        .sync_overview_from_store()
        .await?
        .into_iter()
        .find(|s| s.id == conv)
        .ok_or("missing conv summary after undo")?;
    assert_eq!(
        after_undo.last_message_preview.as_deref(),
        Some("First turn assistant reply.")
    );

    Ok(())
}

#[tokio::test]
async fn test_turn_execution_emits_queued_waiting_and_failed_live_states()
-> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("flm-live-turn-states")?;

    let engine = ScriptedTurnBackend::new(vec![
        // Turn 1 step 1: Queued(2) -> Queued(0) -> tool_call("calculator")
        vec![
            TokenEvent::Queued {
                queue_position: 2,
                estimated_wait_ms: Some(100),
            },
            TokenEvent::Queued {
                queue_position: 0,
                estimated_wait_ms: None,
            },
            TokenEvent::Content(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"6 * 7\"}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        // Turn 1 step 2: Final response after tool completes
        vec![
            TokenEvent::Content("All subagents finished cleanly.".to_owned()),
            TokenEvent::Finish,
        ],
        // Turn 2: Backend stream error
        vec![TokenEvent::Error("Vulkan device lost".to_owned())],
    ]);

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(engine)).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv = app.create(PresetId::new("assistant")).await?;
    let mut app_rx = app.subscribe_events();

    // Run Turn 1
    let mut stream1 = app
        .send(conv.clone(), UserInput::text("Coordinate subagents"))
        .await?;
    while let Some(ev) = stream1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let mut observed_states_turn1 = Vec::new();
    while let Ok(ev) = app_rx.try_recv() {
        if let ChatEvent::ConversationSummaryUpdated { summary } = ev
            && summary.id == conv
        {
            observed_states_turn1.push(summary.live_state.clone());
        }
    }

    assert!(
        observed_states_turn1
            .iter()
            .any(|s| matches!(s, ConversationLiveState::Queued { position: 2 })),
        "expected Queued(2) state in {observed_states_turn1:?}"
    );
    assert!(
        observed_states_turn1
            .iter()
            .any(|s| matches!(s, ConversationLiveState::Inferring { .. })),
        "expected Inferring state in {observed_states_turn1:?}"
    );
    assert!(
        observed_states_turn1.iter().any(|s| matches!(
            s,
            ConversationLiveState::RunningTools {
                active_tools,
                ..
            } if active_tools.iter().any(|t| t == "calculator")
        )),
        "expected RunningTools(calculator) state in {observed_states_turn1:?}"
    );
    assert_eq!(
        observed_states_turn1.last(),
        Some(&ConversationLiveState::Idle),
        "turn 1 must end in Idle state"
    );

    let after_turn1 = app
        .sync_overview_from_store()
        .await?
        .into_iter()
        .find(|s| s.id == conv)
        .ok_or("missing conv summary after turn 1")?;
    assert_eq!(
        after_turn1.last_message_preview.as_deref(),
        Some("All subagents finished cleanly.")
    );
    let json1 = after_turn1.to_overview_json_value_now();
    assert_eq!(
        json1
            .get(JSON_KEY_LAST_MESSAGE_AGO)
            .and_then(serde_json::Value::as_str),
        Some(RELATIVE_TIME_JUST_NOW)
    );
    assert!(json1.get(JSON_KEY_LIVE_STATUS_LABEL).is_none());

    // Run Turn 2 (Backend error)
    let mut stream2 = app
        .send(
            conv.clone(),
            UserInput::text("Trigger backend error on turn 2"),
        )
        .await?;
    while let Some(ev) = stream2.next().await {
        if matches!(ev, ChatEvent::Error(_) | ChatEvent::Done { .. }) {
            break;
        }
    }

    let mut observed_failed = false;
    while let Ok(ev) = app_rx.try_recv() {
        if let ChatEvent::ConversationSummaryUpdated { summary } = ev
            && summary.id == conv
            && let ConversationLiveState::Failed { ref error_preview } = summary.live_state
        {
            assert!(error_preview.contains("Vulkan device lost"));
            // User prompt preview must remain preserved on failure!
            assert_eq!(
                summary.last_message_preview.as_deref(),
                Some("Trigger backend error on turn 2")
            );
            observed_failed = true;
        }
    }
    assert!(
        observed_failed,
        "expected ConversationLiveState::Failed on backend error"
    );

    Ok(())
}
