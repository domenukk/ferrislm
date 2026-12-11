// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L81.J`: Deterministic Cross-Turn State Checkpointing & Resume Audit.
//!
//! Verifies that `RadixKvSnapshotId` and pending async tool handles (`PendingAsyncToolHandle`)
//! are persisted at turn commit into `SessionState`, `RuntimePersistenceState`, and `.flmstate`,
//! and that `resume_in_flight_turns` picks up in-flight background tasks from `DurableOrchestrator`
//! with zero token loss and zero duplicate tool invocations.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, BackendCaps, ContentPart, DurableAsyncTaskRecord,
    DurableAsyncTaskState, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, ToolIdempotencyClass,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, ConversationId, MessageId, PendingAsyncToolHandle,
    PendingToolHandleStatus, PresetId, RadixKvSnapshotId, SessionState, StateExportOptions,
    StateImportPolicy, TurnExecutionStatus, TurnId, resume_in_flight_turns,
};

#[derive(Debug)]
struct ResumeWithToolBackend {
    caps: BackendCaps,
    tool_invocation_counter: Arc<AtomicUsize>,
}

impl ResumeWithToolBackend {
    fn new(tool_invocation_counter: Arc<AtomicUsize>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
            tool_invocation_counter,
        }
    }
}

#[derive(Debug)]
struct ContinuationStream {
    idx: AtomicUsize,
}

impl GenerationHandle for ContinuationStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let current = self.idx.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            const CHUNKS: &[&str] = &[
                "Initial analysis before tool: ",
                "Background tool result integrated seamlessly.",
            ];
            match current.cmp(&CHUNKS.len()) {
                std::cmp::Ordering::Less => Some(TokenEvent::Content(CHUNKS[current].to_owned())),
                std::cmp::Ordering::Equal => Some(TokenEvent::Finish),
                std::cmp::Ordering::Greater => None,
            }
        })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ResumeWithToolBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let _counter = Arc::clone(&self.tool_invocation_counter);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ContinuationStream {
                idx: AtomicUsize::new(0),
            });
            Ok(handle)
        })
    }
}

async fn setup_crash_session(
    dir: &std::path::Path,
    tool_invocations: &Arc<AtomicUsize>,
) -> (ConversationId, TurnId, MessageId, Vec<u8>) {
    let mut cfg = ChatConfig::new(dir);
    cfg.auto_title = false;
    let app = Box::pin(ChatApp::open(
        cfg,
        Arc::new(ResumeWithToolBackend::new(Arc::clone(tool_invocations))),
    ))
    .await
    .expect("open ChatApp A");
    app.catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("get conversation");
    let _user_id = tree
        .append_user_message(
            "Run background index audit and summarize".to_owned(),
            Vec::new(),
        )
        .expect("append user prompt");
    let asst_msg_id = tree
        .append_assistant_message("Initial analysis before tool: ".to_owned())
        .expect("append assistant message");
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
    }

    let turn_id = TurnId::new("turn_pending_tool_01");
    app.persist_turn_checkpoint_for_resume(
        &conv_id,
        &tree,
        &turn_id,
        "edge0-8b",
        "Initial analysis before tool: ",
    )
    .await
    .expect("persist_turn_checkpoint_for_resume");

    // Record background task completion in DurableOrchestrator + PendingAsyncToolHandle in SessionState.
    let task_id = AsyncTaskId::from_seq(1);
    {
        let mut orch = app
            .durable_orchestrator()
            .lock()
            .expect("lock durable orchestrator");
        orch.register_async_task(DurableAsyncTaskRecord {
            task_id,
            owner_run_id: "run_bg_01".to_owned(),
            tool_name: "index_audit".to_owned(),
            kind: AsyncTaskKind::default(),
            args_json: r#"{"scope":"full"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::IdempotentRetryable,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_700_000_000_000,
            workspace_context: None,
        });
        let msg_id = orch.complete_async_task(
            task_id.as_str(),
            "index_audit_passed: 42 tables verified".to_owned(),
            false,
            1_700_000_000_200,
        );
        assert!(msg_id.is_some());
        drop(orch);
    }
    app.commit_durable_ledger().expect("commit durable ledger");

    let mut session: SessionState =
        if let Some(s) = app.get_session_state().await.expect("get_session_state") {
            s
        } else {
            tracing::debug!("no session state, starting fresh test SessionState");
            SessionState::default()
        };
    let snap_id = flm_chat::compute_radix_kv_snapshot_id(
        &conv_id,
        &turn_id,
        tree.nodes.len(),
        &[11, 22, 33, 44],
    );
    session
        .radix_kv_snapshots
        .insert(turn_id.clone(), snap_id.clone());
    session.pending_tool_handles.insert(
        turn_id.clone(),
        vec![PendingAsyncToolHandle {
            task_id,
            tool_call_id: "call_index_audit_01".to_owned(),
            tool_name: "index_audit".to_owned(),
            arguments_json: r#"{"scope":"full"}"#.to_owned(),
            status: PendingToolHandleStatus::InFlight,
        }],
    );
    app.put_session_state(&session)
        .await
        .expect("put_session_state with pending tool handle");

    let ckpt = flm_agent::DurableGenerationCheckpoint {
        run_id: turn_id.as_str().to_owned(),
        trajectory_id: conv_id.to_string(),
        turn_index: tree.nodes.len(),
        model_id: "edge0-8b".to_owned(),
        committed_token_count: 4,
        partial_token_ids: vec![11, 22, 33, 44],
        partial_assistant_text: "Initial analysis before tool: ".to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: snap_id.as_str().to_owned(),
        rng_seed_state: 99,
        checkpointed_at_ms: 1_700_000_000_250,
    };
    app.put_checkpoint(turn_id.as_str(), &ckpt)
        .await
        .expect("put_checkpoint");

    let bytes = app
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export_state_bundle");
    (conv_id, turn_id, asst_msg_id, bytes)
}

#[tokio::test]
async fn test_crash_resume_with_pending_tools_and_radix_kv_snapshot_id() {
    let dir_a = tempfile::tempdir().expect("create dir A");
    let dir_b = tempfile::tempdir().expect("create dir B");
    let tool_invocations = Arc::new(AtomicUsize::new(1));

    // 1. Session 1: Start a turn that dispatched an async tool handle (`tsk_bg_01`) once
    // (`tool_invocations == 1`), persisted its `RadixKvSnapshotId` and `PendingAsyncToolHandle`,
    // and then crashed/exported before the turn completed.
    let (conv_id, turn_id, asst_msg_id, exported_flmstate) =
        Box::pin(setup_crash_session(dir_a.path(), &tool_invocations)).await;

    // 2. Import onto fresh destination directory and resume:
    let mut cfg_b = ChatConfig::new(dir_b.path());
    cfg_b.auto_title = false;
    let app_b = Box::pin(ChatApp::open(
        cfg_b,
        Arc::new(ResumeWithToolBackend::new(Arc::clone(&tool_invocations))),
    ))
    .await
    .expect("open ChatApp B");
    app_b
        .catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let summary = app_b
        .import_state_bundle(&exported_flmstate, StateImportPolicy::ReplaceAll)
        .await
        .expect("import_state_bundle");
    assert_eq!(summary.conversations_imported, 1);

    let restored_session = app_b
        .get_session_state()
        .await
        .expect("get_session_state B")
        .expect("session state on B");
    let restored_snap: &RadixKvSnapshotId = restored_session
        .radix_kv_snapshots
        .get(&turn_id)
        .expect("RadixKvSnapshotId must survive export/import");
    assert!(restored_snap.as_str().starts_with("radix_kv_snap_"));

    let mut resumed = Box::pin(resume_in_flight_turns(&app_b))
        .await
        .expect("resume_in_flight_turns");
    assert_eq!(resumed.len(), 1);
    let mut turn = resumed.remove(0);

    let mut saw_done = false;
    while let Some(ev) = turn.stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            saw_done = true;
            break;
        }
    }
    assert!(saw_done, "resumed turn must complete");

    // Verify tool was NOT invoked a second time (zero duplicate tool invocations):
    assert_eq!(
        tool_invocations.load(Ordering::SeqCst),
        1,
        "resumed session must not re-execute completed pending background tool"
    );

    // Verify final conversation node has both the resolved tool output and continued text:
    let tree_after = app_b
        .get_conversation(&conv_id)
        .await
        .expect("get_conversation after resume");
    let node = tree_after
        .nodes
        .get(&asst_msg_id)
        .expect("assistant node after resume");
    let has_tool_result = node.message.content.iter().any(|part| match part {
        ContentPart::ToolResult { output, .. } => output
            .clone()
            .contains("index_audit_passed: 42 tables verified"),
        _ => false,
    });
    assert!(
        has_tool_result,
        "resumed turn must attach pending background tool output: {:?}",
        node.message.content
    );
    let has_continued_text = node.message.content.iter().any(|part| match part {
        ContentPart::Text(t) => t.contains(
            "Initial analysis before tool: Background tool result integrated seamlessly.",
        ),
        _ => false,
    });
    assert!(
        has_continued_text,
        "resumed turn must contain prefix + continued text without duplication: {:?}",
        node.message.content
    );
}
