// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L75.J.3`: Memory-only state that must survive restart
//! (`AppStateSnapshot`: Composer Draft, `PromptHistoryState`, `RunRegistry`, `MemoryStore`,
//! and `FlmStateExportBundle`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, MemoryValue,
    RunPriority, SessionExecutionMode, TokenCount,
};
use flm_chat::{
    BranchId, ChatApp, ChatConfig, ConversationId, ModelRef, RunId, RunSnapshot, RunSpec,
    RunStatus, TurnId, run::RunSpend,
};
use tokio::sync::RwLock;

#[derive(Debug)]
struct DummyBackend {
    caps: BackendCaps,
}

impl DummyBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for DummyBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("unused in app state snapshot test".to_owned()) })
    }
}

#[tokio::test]
async fn test_app_state_snapshot_roundtrip_composer_draft_prompt_history_runs_and_memory() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp_dir.path();
    let conv_id = ConversationId::new("conv_draft_01");

    // 1. Open Session 1, populate PromptHistory, MemoryStore, RunRegistry, and a half-typed composer draft.
    let exported_bundle = {
        let app = ChatApp::open(ChatConfig::new(store_dir), Arc::new(DummyBackend::new()))
            .await
            .expect("open ChatApp session 1");

        {
            let mut hist = app.prompt_history().write().await;
            hist.record_submission("cargo test -p flm-chat");
            hist.record_submission("Explain MoE expert routing");
        }

        let prev = app
            .memory_store()
            .put("preferred_quant", MemoryValue::Text("Q4_K_M".to_owned()));
        assert!(prev.is_none());
        let prev_num = app
            .memory_store()
            .put("target_tok_per_sec", MemoryValue::Integer(145));
        assert!(prev_num.is_none());

        let run_snap = RunSnapshot {
            id: RunId::new("run_persisted_01"),
            turn_id: Some(TurnId::new("turn_persisted_01")),
            spec: RunSpec::new(
                conv_id.clone(),
                BranchId::new("main"),
                ModelRef::new("local", "edge0-8b"),
                RunPriority::Interactive,
                SessionExecutionMode::Standard,
                None,
            ),
            status: RunStatus::Completed,
            created_at: 1_700_000_100,
            updated_at: 1_700_000_105,
            prompt_tokens: 128,
            completion_tokens: 256,
            spend: RunSpend::default(),
            ttft_ms: Some(18.5),
            tok_per_sec: Some(142.0),
            error: None,
            budget: None,
            result_contract: None,
            capability_set: None,
        };
        app.run_registry()
            .register(Arc::new(RwLock::new(run_snap)))
            .await;

        // Simulate user typing a half-finished composer draft right before process death
        app.set_conversation_composer_draft(
            &conv_id,
            " Please refactor the WGSL subgroup reduction kernel to avoid bank confli",
        )
        .await
        .expect("persist half-typed composer draft");

        app.export_app_ledger_bundle().await
    };

    // 2. Simulate process restart by opening a fresh ChatApp against the same store_dir.
    let app_restarted = ChatApp::open(ChatConfig::new(store_dir), Arc::new(DummyBackend::new()))
        .await
        .expect("open ChatApp session 2 after simulated process death");

    // Verify 1: Half-typed composer draft survived process restart verbatim!
    assert_eq!(
        app_restarted.composer_draft(),
        " Please refactor the WGSL subgroup reduction kernel to avoid bank confli"
    );
    assert_eq!(
        app_restarted.conversation_composer_draft(&conv_id),
        " Please refactor the WGSL subgroup reduction kernel to avoid bank confli"
    );

    // Verify 2: PromptHistory entries and saved_draft survived restart!
    {
        let hist = app_restarted.prompt_history().read().await;
        assert_eq!(
            hist.entries(),
            &[
                "cargo test -p flm-chat".to_owned(),
                "Explain MoE expert routing".to_owned()
            ]
        );
        assert_eq!(
            hist.saved_draft(),
            " Please refactor the WGSL subgroup reduction kernel to avoid bank confli"
        );
        drop(hist);
    }

    // Verify 3: RunRegistry snapshots survived restart!
    let restored_runs = app_restarted.run_registry().list_snapshots().await;
    assert_eq!(restored_runs.len(), 1);
    assert_eq!(restored_runs[0].id, RunId::new("run_persisted_01"));
    assert_eq!(restored_runs[0].completion_tokens, 256);

    // Verify 4: MemoryStore entries survived restart!
    assert_eq!(
        app_restarted.memory_store().get("preferred_quant"),
        Some(MemoryValue::Text("Q4_K_M".to_owned()))
    );
    assert_eq!(
        app_restarted.memory_store().get("target_tok_per_sec"),
        Some(MemoryValue::Integer(145))
    );

    // Verify 5: FlmStateExportBundle imports cleanly into a separate store directory.
    let other_dir = tempfile::tempdir().expect("create other tempdir");
    let app_imported = ChatApp::open(
        ChatConfig::new(other_dir.path()),
        Arc::new(DummyBackend::new()),
    )
    .await
    .expect("open import target ChatApp");
    app_imported
        .import_app_ledger_bundle(exported_bundle)
        .await
        .expect("import AppLedgerSnapshotBundle");
    assert_eq!(
        app_imported.composer_draft(),
        " Please refactor the WGSL subgroup reduction kernel to avoid bank confli"
    );
    assert_eq!(
        app_imported.memory_store().get("preferred_quant"),
        Some(MemoryValue::Text("Q4_K_M".to_owned()))
    );
}

#[derive(Debug)]
struct ContinuationBackend {
    caps: BackendCaps,
}

impl ContinuationBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct ContinuationStreamHandle {
    idx: std::sync::atomic::AtomicUsize,
}

impl flm_agent::GenerationHandle for ContinuationStreamHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        let current = self.idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move {
            const CHUNKS: &[&str] = &[
                "Checkpoint prefix: ",
                "continued on Machine B ",
                "with zero state loss.",
            ];
            match current.cmp(&CHUNKS.len()) {
                std::cmp::Ordering::Less => {
                    Some(flm_agent::TokenEvent::Content(CHUNKS[current].to_owned()))
                }
                std::cmp::Ordering::Equal => Some(flm_agent::TokenEvent::Finish),
                std::cmp::Ordering::Greater => None,
            }
        })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ContinuationBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(ContinuationStreamHandle {
                idx: std::sync::atomic::AtomicUsize::new(0),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_cross_machine_flmstate_export_import_resumes_in_flight_turn_and_restores_all_domains()
{
    let source_machine_dir = tempfile::tempdir().expect("create machine A tempdir");
    let target_machine_dir = tempfile::tempdir().expect("create machine B tempdir");

    // 1. Machine A: create conversation, mid-stream in-flight turn + checkpoint + RadixKvSnapshotId,
    // composer draft, prompt history, memory store, and scheduled timer/task.
    let flmstate_bytes = {
        let mut cfg_a = ChatConfig::new(source_machine_dir.path());
        cfg_a.auto_title = false;
        let app_a = ChatApp::open(cfg_a, Arc::new(ContinuationBackend::new()))
            .await
            .expect("open ChatApp on Machine A");
        app_a
            .catalogue()
            .write()
            .await
            .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

        let conv_id = app_a
            .create(flm_chat::PresetId::assistant())
            .await
            .expect("create conversation on Machine A");
        let mut tree = app_a
            .get_conversation(&conv_id)
            .await
            .expect("load conversation on Machine A");
        let _user_msg = tree
            .append_user_message("Resume me across machines".to_owned(), Vec::new())
            .expect("append user message");
        let asst_msg_id = tree
            .append_assistant_message("Checkpoint prefix: ".to_owned())
            .expect("append assistant message");
        if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
            node.execution_status = Some(flm_chat::TurnExecutionStatus::Streaming);
        }

        let turn_id = TurnId::new("turn_cross_machine_01");
        app_a
            .persist_turn_checkpoint_for_resume(
                &conv_id,
                &tree,
                &turn_id,
                "edge0-8b",
                "Checkpoint prefix: ",
            )
            .await
            .expect("persist_turn_checkpoint_for_resume on Machine A");

        let ckpt = flm_agent::DurableGenerationCheckpoint {
            run_id: turn_id.as_str().to_owned(),
            trajectory_id: conv_id.to_string(),
            turn_index: tree.nodes.len(),
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 4,
            partial_token_ids: vec![101, 102, 103, 104],
            partial_assistant_text: "Checkpoint prefix: ".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "radix_kv_snap_machine_a_01".to_owned(),
            rng_seed_state: 42,
            checkpointed_at_ms: flm_chat::current_timestamp_secs() * 1000,
        };
        app_a
            .put_checkpoint(turn_id.as_str(), &ckpt)
            .await
            .expect("put_checkpoint on Machine A");

        // Populate prompt history, composer draft, memory store, and scheduled timer/task.
        {
            let mut hist = app_a.prompt_history().write().await;
            hist.record_submission("First prompt on Machine A");
        }
        app_a
            .composer_set_draft_debounced(Some(&conv_id), "Draft written on Machine A")
            .await
            .expect("set draft on Machine A");
        let _prev = app_a.memory_store().put(
            "cross_machine_key",
            MemoryValue::Text("machine_a_val".to_owned()),
        );

        {
            let mut orch = app_a
                .durable_orchestrator()
                .lock()
                .expect("lock orchestrator");
            orch.schedule_timer(flm_agent::DurableTimerRecord {
                timer_id: "timer_cross_01".to_owned(),
                owner_run_id: "run_cross_01".to_owned(),
                fire_at_unix_ms: (flm_chat::current_timestamp_secs() + 3600) * 1000,
                repeat_interval_ms: None,
                prompt: "Run cross-machine check".to_owned(),
                cancel_condition: flm_agent::TimerCancelCondition::Never,
                notify_user_os: false,
                state: flm_agent::DurableTimerState::Armed,
            });
        }
        app_a
            .commit_durable_ledger()
            .expect("commit durable ledger on Machine A");

        app_a
            .export_state_bundle(flm_chat::StateExportOptions::default())
            .await
            .expect("export .flmstate bundle on Machine A")
    };

    // 2. Machine B: open fresh tempdir, import .flmstate bundle, and call resume_in_flight_turns!
    let mut cfg_b = ChatConfig::new(target_machine_dir.path());
    cfg_b.auto_title = false;
    let app_b = ChatApp::open(cfg_b, Arc::new(ContinuationBackend::new()))
        .await
        .expect("open ChatApp on Machine B");
    app_b
        .catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let import_summary = app_b
        .import_state_bundle(&flmstate_bytes, flm_chat::StateImportPolicy::ReplaceAll)
        .await
        .expect("import .flmstate bundle on Machine B");
    assert_eq!(import_summary.conversations_imported, 1);
    assert_eq!(import_summary.timers_rearmed, 1);
    assert!(import_summary.checkpoints_resumed >= 1);

    // Verify composer draft, prompt history, memory store, and scheduled timer on Machine B:
    assert_eq!(app_b.composer_draft(), "Draft written on Machine A");
    assert_eq!(
        app_b.prompt_history().read().await.entries(),
        &["First prompt on Machine A".to_owned()]
    );
    assert_eq!(
        app_b.memory_store().get("cross_machine_key"),
        Some(MemoryValue::Text("machine_a_val".to_owned()))
    );

    // Resume the in-flight turn on Machine B and verify it streams to completion!
    let mut resumed_turns = Box::pin(flm_chat::resume_in_flight_turns(&app_b))
        .await
        .expect("resume_in_flight_turns on Machine B");
    assert_eq!(resumed_turns.len(), 1);
    let mut resumed = resumed_turns.remove(0);
    let mut deltas = String::new();
    let mut saw_done = false;
    while let Some(ev) = resumed.stream.next().await {
        match ev {
            flm_chat::ChatEvent::Delta { text } => deltas.push_str(&text),
            flm_chat::ChatEvent::Done { .. } => {
                saw_done = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_done, "resumed turn on Machine B must emit Done");
    assert_eq!(deltas, "continued on Machine B with zero state loss.");

    let final_tree = app_b
        .get_conversation(&resumed.conversation_id)
        .await
        .expect("load final tree on Machine B");
    let asst_node = final_tree
        .nodes
        .get(&resumed.asst_msg_id)
        .expect("assistant node on Machine B");
    assert_eq!(
        asst_node.message.content,
        vec![flm_agent::ContentPart::Text(
            "Checkpoint prefix: continued on Machine B with zero state loss.".to_owned()
        )]
    );
}
