// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L168.A.5` in `flm-chat`:
//! 1. `LazyHeadlessServiceBackend` demand-paged Tier 1 mounting via `flm_chat::sdk::load_model_backend`
//!    and `with_backend_factory`, plus fail-loud `BackgroundServiceError::BackendNotConfigured`.
//! 2. Durable cold-start tool re-execution through `ToolRegistry` during `execute_cold_start_recovery`
//!    and `StalledRunRecoveryCoordinator::resume_all_stalled_with_tools`, recording real `ToolResult`
//!    into `ConversationTree` trajectories.
//! 3. LLM-backed `/simplify` (`simplify.rs`) and `/batch` (`slash_commands_ext_tail.rs`,
//!    `studio_features_tail.rs`) driving `flm_agent::sdk::Agent` over the mounted `InferenceBackend`.
#![cfg(test)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, BackendCaps, ContentPart, DurableAsyncTaskRecord,
    DurableAsyncTaskState, DurableOrchestrator, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent,
    ToolIdempotencyClass,
};
use flm_box::{BoxVfs, DEFAULT_ROOT_PATH, InMemoryBoxVfs};
use flm_chat::{
    ChatApp, ChatConfig, ConversationStore, PresetId, RedbTrajectoryStore, RunId,
    RunLifecycleState, StalledRunRecoveryCoordinator, TrajectoryRepository, VfsSnapshotCoordinator,
    background_service_budget::{
        BackgroundServiceError, HeadlessServiceTier, LazyHeadlessServiceBackend,
    },
    cold_start::{execute_cold_start_recovery, execute_cold_start_recovery_with_tools},
    sdk::ModelSpec,
};
use flm_config::FlmConfig;

#[derive(Debug)]
struct SingleChunkHandle {
    chunk: Option<String>,
    finished: bool,
}

impl GenerationHandle for SingleChunkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        if let Some(text) = self.chunk.take() {
            return Box::pin(async move { Some(TokenEvent::Content(text)) });
        }
        if self.finished {
            Box::pin(async { None })
        } else {
            self.finished = true;
            Box::pin(async { Some(TokenEvent::Finish) })
        }
    }

    fn abort(&mut self) {
        self.chunk = None;
        self.finished = true;
    }
}

#[derive(Debug)]
struct RecordingInferenceBackend {
    caps: BackendCaps,
    calls: AtomicUsize,
}

impl RecordingInferenceBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::CpuReference,
            },
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for RecordingInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let call_idx = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let combined_prompt: String = req
            .messages
            .iter()
            .map(flm_agent::Message::content_text)
            .collect::<Vec<_>>()
            .join("\n");
        let reply = if combined_prompt.contains("ReuseAuditor") {
            r#"[{"auditor":"ReuseAuditor","file":"src/lib.rs","start_line":2,"end_line":2,"original":"    let dup = x + 1;","replacement":"    let dup = increment(x);","rationale":"LLM ReuseAuditor extracted shared increment helper."}]"#.to_owned()
        } else {
            format!("llm_subagent_verified_call_{call_idx}")
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleChunkHandle {
                chunk: Some(reply),
                finished: false,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_l168_a5_lazy_headless_tier1_mounts_sdk_backend_and_fails_loud_when_unconfigured() {
    let mut cfg = FlmConfig::default();
    cfg.execution.background_service_ram_limit_mb = 256;

    let unconfigured = LazyHeadlessServiceBackend::new(cfg.clone());
    let unconf_res = unconfigured
        .generate_stream(GenerateRequest {
            messages: vec![flm_agent::Message::user("hello")],
            ..GenerateRequest::default()
        })
        .await;
    match unconf_res {
        Err(err_msg) => {
            assert!(
                err_msg.contains("no configured ModelSpec, delegate, or backend factory"),
                "expected BackendNotConfigured error message, got: {err_msg}"
            );
        }
        Ok(_) => panic!("unconfigured LazyHeadlessServiceBackend must not succeed with dummy text"),
    }

    let rec_backend = Arc::new(RecordingInferenceBackend::new());
    let dyn_backend: Arc<dyn InferenceBackend> = rec_backend.clone();
    let lazy_with_spec = LazyHeadlessServiceBackend::new(cfg.clone())
        .with_model_spec(ModelSpec::backend(dyn_backend));
    assert!(lazy_with_spec.mounted_backend().is_none());

    lazy_with_spec
        .promote_to_tier1()
        .expect("promote to Tier 1 with ModelSpec");
    assert_eq!(
        lazy_with_spec.active_tier(),
        HeadlessServiceTier::Tier1DemandPagedCompute
    );
    assert!(
        lazy_with_spec.mounted_backend().is_some(),
        "promote_to_tier1 must mount the configured ModelSpec backend"
    );

    let mut handle = lazy_with_spec
        .generate_stream(GenerateRequest {
            messages: vec![flm_agent::Message::user("run tier1 check")],
            ..GenerateRequest::default()
        })
        .await
        .expect("generate_stream on mounted Tier 1 backend");
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(delta) = ev {
            out.push_str(&delta);
        }
    }
    assert!(
        out.contains("llm_subagent_verified_call_1"),
        "expected real backend output, got: {out}"
    );
    assert_eq!(rec_backend.call_count(), 1);

    lazy_with_spec.release_post_batch_resources();
    assert_eq!(
        lazy_with_spec.active_tier(),
        HeadlessServiceTier::Tier0ZeroWeight
    );
    assert!(
        lazy_with_spec.mounted_backend().is_none(),
        "release_post_batch_resources must drop demand-mounted Tier 1 backend"
    );

    let failing_factory =
        LazyHeadlessServiceBackend::new(cfg).with_backend_factory(|| Err("missing weights".into()));
    let mount_err = failing_factory
        .promote_to_tier1()
        .expect_err("failing factory must error on promote_to_tier1");
    assert!(matches!(
        mount_err,
        BackgroundServiceError::BackendMountFailed { .. }
    ));
}

#[tokio::test]
async fn test_l168_a5_cold_start_redispatches_tools_and_records_tool_output_in_trajectory() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path();

    let redb_store = RedbTrajectoryStore::open(store_dir)
        .await
        .expect("open redb store");
    let conv_id = flm_chat::ConversationId::new("conv_cold_start_tools");
    let mut tree = flm_chat::ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let u_id = tree
        .append_user_message("Compute 6 * 7 and update lib.rs".to_owned(), Vec::new())
        .expect("append user msg");
    assert_ne!(u_id.as_str(), "");
    redb_store
        .save_snapshot(&conv_id, &tree)
        .await
        .expect("save initial snapshot");

    let vfs = InMemoryBoxVfs::new(DEFAULT_ROOT_PATH);
    vfs.write_file("/workspace/src/lib.rs", b"pub const VAL: u32 = 42;\n")
        .expect("write clean file");
    let vfs_snapshots = VfsSnapshotCoordinator::new(store_dir);
    vfs_snapshots
        .capture_snapshot("snap_lib_clean", &vfs)
        .expect("capture vfs snapshot");
    vfs.write_file("/workspace/src/lib.rs", b"CORRUPTED_BEFORE_CRASH")
        .expect("corrupt vfs");

    let task_calc = AsyncTaskId::parse("task_5001").expect("task_5001");
    let task_edit = AsyncTaskId::parse("task_5002").expect("task_5002");

    {
        let mut orch = DurableOrchestrator::new();
        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_calc,
            owner_run_id: conv_id.as_str().to_owned(),
            tool_name: "calculator".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "calculator".to_owned(),
            },
            args_json: r#"{"expression":"6 * 7"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::IdempotentRetryable,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_000,
            workspace_context: None,
        });
        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_edit,
            owner_run_id: conv_id.as_str().to_owned(),
            tool_name: "edit_file".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "edit_file".to_owned(),
            },
            args_json: r#"{"path":"/workspace/src/lib.rs","old_string":"42","new_string":"99"}"#
                .to_owned(),
            idempotency: ToolIdempotencyClass::MutatingWithVfsSnapshot,
            pre_edit_vfs_snapshot_id: Some("snap_lib_clean".to_owned()),
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_010,
            workspace_context: None,
        });
        orch.commit_to_ledger_store(&redb_store)
            .expect("commit durable ledger");
    }

    let orch_mutex = Mutex::new(DurableOrchestrator::new());
    let summary =
        execute_cold_start_recovery(&orch_mutex, &redb_store, &vfs, &vfs_snapshots, 5_000)
            .expect("execute_cold_start_recovery");

    assert!(summary.re_executed_tasks.contains(&task_calc));
    assert!(summary.re_executed_tasks.contains(&task_edit));
    let calc_out = summary
        .re_executed_tool_outputs
        .iter()
        .find(|(tid, _, _)| *tid == task_calc)
        .map(|(_, _, out)| out.as_str())
        .expect("calculator output recorded");
    assert!(
        calc_out.contains("42"),
        "expected calculator ToolRegistry output to contain '42', got: {calc_out}"
    );

    let updated_vfs = vfs
        .read_to_string("/workspace/src/lib.rs")
        .expect("read vfs after rollback and re-exec");
    assert_eq!(updated_vfs, "pub const VAL: u32 = 99;\n");

    let recovered_tree = redb_store
        .load_conversation(&conv_id)
        .await
        .expect("load conversation after cold start");
    let tool_outputs: Vec<(String, String)> = recovered_tree
        .active_messages()
        .into_iter()
        .filter(|m| m.role == Role::Tool)
        .flat_map(|m| m.content)
        .filter_map(|p| match p {
            ContentPart::ToolResult { id, output, .. } => Some((id.as_str().to_owned(), output)),
            _ => None,
        })
        .collect();
    assert_eq!(tool_outputs.len(), 2);
    assert!(
        tool_outputs
            .iter()
            .any(|(id, o)| id.contains("calculator") && o.contains("42"))
    );
    assert!(
        tool_outputs
            .iter()
            .any(|(id, o)| id.contains("edit_file") && o.contains("99"))
    );

    redb_store
        .update_run_lifecycle_state(
            RunId::new("run_stalled_clock"),
            &RunLifecycleState::ActiveExecutingTool {
                step_index: 1,
                tool_name: "clock".to_owned(),
                is_idempotent: true,
                pre_edit_snapshot_id: None,
            },
        )
        .await
        .expect("save stalled clock run");
    let tools = flm_agent::ToolRegistry::with_builtins(flm_agent::Policy::default());
    let coordinator = StalledRunRecoveryCoordinator::new();
    let stalled_rep = coordinator
        .resume_all_stalled_with_tools(&redb_store, Some(&tools))
        .await
        .expect("resume_all_stalled_with_tools");
    assert_eq!(stalled_rep.recovered_count, 1);
    assert!(
        stalled_rep.entries[0]
            .recovery_action
            .contains("retried_idempotent_tool:clock:output=")
    );

    let summary2 = execute_cold_start_recovery_with_tools(
        &orch_mutex,
        &redb_store,
        &vfs,
        &vfs_snapshots,
        Some(&tools),
        6_000,
    )
    .expect("execute_cold_start_recovery_with_tools");
    assert_eq!(summary2.re_executed_tasks.len(), 0);
}

#[tokio::test]
async fn test_l168_a5_simplify_and_batch_drive_mounted_llm_subagents() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path().join("workspace");
    std::fs::create_dir_all(workdir.join("src")).expect("create src dir");
    std::fs::write(
        workdir.join("src/lib.rs"),
        "pub fn demo(x: u32) -> u32 {\n    let dup = x + 1;\n    dup\n}\n",
    )
    .expect("write src/lib.rs");

    let rec_backend = Arc::new(RecordingInferenceBackend::new());
    let dyn_backend: Arc<dyn InferenceBackend> = rec_backend.clone();
    let cfg = ChatConfig::new(temp.path().join("store")).with_workdir(&workdir);
    let app = ChatApp::open(cfg, dyn_backend).await.expect("open ChatApp");
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    let simplify_outcome = app
        .execute_slash_command(&conv_id, "/simplify src/lib.rs")
        .await
        .expect("execute /simplify")
        .to_display_markdown();
    let calls_after_simplify = rec_backend.call_count();
    assert!(
        calls_after_simplify >= 4,
        "expected >= 4 LLM subagent calls for /simplify, got {calls_after_simplify}"
    );
    assert!(
        simplify_outcome.contains("LLM ReuseAuditor extracted shared increment helper"),
        "expected LLM hunk rationale in /simplify outcome, got: {simplify_outcome}"
    );

    let batch_outcome = app
        .execute_slash_command(
            &conv_id,
            "/batch update src/lib.rs ; verify tests/check_lib.rs",
        )
        .await
        .expect("execute /batch")
        .to_display_markdown();
    let calls_after_batch = rec_backend.call_count();
    assert!(
        calls_after_batch >= calls_after_simplify + 3,
        "expected >= 3 additional LLM subagent calls for /batch, got {calls_after_simplify} -> {calls_after_batch}"
    );
    assert!(batch_outcome.contains("llm_subagent_verified_call_"));
}
