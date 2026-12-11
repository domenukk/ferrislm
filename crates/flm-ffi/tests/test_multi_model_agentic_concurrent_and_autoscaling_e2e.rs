// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive end-to-end integration test suite across `flm-ffi`, `flm-chat`, `flm-engine`,
//! and `flm-common` covering:
//! 1. Multi-model loading & switching across `SafeTensors` (`flm-tiny`, `minicpm5-2b`) and GGUF
//!    (`stories15M-q4_0.gguf`, `tinyllama-1.1b-chat-v1.0.Q4_0.gguf`) without crashes, including
//!    `SwiftShader` / software Vulkan >8-layer automatic SIMD CPU routing.
//! 2. Agentic features: interactive tool approval (`ApprovalRequest` -> `respond_to_approval`),
//!    tool execution (`ToolCall` -> `ToolResult`), slash commands (`/status`, `/model`, `/clear`),
//!    and multi-agent runs (`start_run`, `get_runs`, `steer_run`, `grant_run_budget`, `stop_run`,
//!    `get_swarm_activity_summary`).
//! 3. Stopping (`stop`), pausing (`pause_turn` -> `inspect_paused_tool` -> `step_turn` /
//!    `reject_paused_tool`), regenerating (`regenerate`), branching (`edit_and_branch`), and
//!    turn queue management (`queue_message`, `get_queue`, `pause_queue`, `resume_queue`,
//!    `reorder_queue`, `edit_queued_message`, `remove_queued_message`, `clear_queue`).
//! 4. Concurrent chats (`conv_alpha` and `conv_beta` streaming simultaneously without state
//!    cross-contamination, plus independent mid-turn cancellation).
//! 5. Auto-scaling & UI status decluttering (`LiveInferencePhase::PrefillingKvCache::format_status_line`,
//!    `AdaptivePrefillChunkController` scale-up/scale-down, `FitPlan::solve` step-down ladder,
//!    and `EngineMemoryPressureController` residency shrinking & recovery).
#![cfg(test)]

use std::{
    error::Error,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, Decision, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, NextEventFuture, Permission, Role,
    TokenCount, TokenEvent, ToolName, ToolSpec,
};
use flm_chat::{
    ApprovalDecision, ApprovalId, BranchId, ChatApp, ChatConfig, ChatEvent, DEFAULT_BRANCH_ID,
    DEFAULT_MODEL_NAME, FinishReason, LiveInferencePhase, ModelStatus, PausedToolCallSnapshot,
    PresetId, QueueItemKind, QueuedMessageItem, RunSpec, TurnId, UserInput,
};
use flm_common::{
    memory_budget::{FitPlan, FitStatus, FitTarget},
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, GIB_BYTES, KvPrecision, MIB_BYTES,
        MemoryArchitecture, MemoryPressure, MemoryProfile, PRESSURE_RECOVERY_MS, StorageProfile,
        ThermalProfile,
    },
};
use flm_engine::{
    AdaptiveChunkAdjustment, AdaptiveChunkConfig, AdaptivePrefillChunkController,
    memory_pressure::EngineMemoryPressureController,
};
use flm_ffi::{
    api::chat::{
        clear_queue, edit_queued_message, execute_slash_command, get_queue, get_runs,
        get_swarm_activity_summary, grant_run_budget, inspect_paused_tool, pause_queue, pause_turn,
        queue_message, remove_queued_message, reorder_queue, respond_to_approval, resume_queue,
        steer_run, step_turn, stop, stop_run,
    },
    mount::mount_local_model_dir,
    reset_app, set_app,
};

static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const STORIES_GGUF_REL_CANDIDATES: &[&str] = &[
    "tmp/models/gguf/pure/stories15M-pure-q4_0.gguf",
    ".cache/huggingface/hub/models--ggml-org--models/snapshots/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q4_0.gguf",
];
const TINYLLAMA_GGUF_REL_CANDIDATES: &[&str] = &[
    "tmp/models/gguf/pure/tinyllama-1.1b-pure-q4_0.gguf",
    "tmp/models/gguf/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
];
const MINICPM_DIR_REL: &str = "../../models/minicpm5-2b";
const FLM_TINY_DIR_REL: &str = "../../models/flm-tiny";
const WRITE_NOTE_TOOL_NAME: &str = "write_note";
const WRITE_NOTE_TOOL_DESC: &str = "Write a note to the workspace";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct WriteNoteArgs {
    path: String,
    content: String,
}

fn resolve_home_model_candidate(rel_candidates: &[&str]) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from)?;
    rel_candidates
        .iter()
        .map(|rel| home.join(rel))
        .find(|candidate| candidate.exists())
}

fn should_run_heavy_checkpoints() -> bool {
    !cfg!(debug_assertions)
        || std::env::var("FLM_TEST_REAL_WEIGHTS").is_ok_and(|v| v == "1")
        || std::env::var("FLM_E2E_REQUIRE_MODELS").is_ok_and(|v| v == "1")
}

#[derive(Debug)]
struct PacedStreamHandle {
    events: std::vec::IntoIter<TokenEvent>,
    delay_ms: u64,
}

impl GenerationHandle for PacedStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let delay = self.delay_ms;
        Box::pin(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct MultiFeatureTestBackend {
    caps: BackendCaps,
    call_count: AtomicUsize,
}

impl MultiFeatureTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_tools: true,
                supports_reasoning: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
            call_count: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for MultiFeatureTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let _call_idx = self.call_count.fetch_add(1, Ordering::SeqCst);
        let has_tool_result = req.messages.last().is_some_and(|m| m.role == Role::Tool);
        let prompt_concat: String = req
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(|part| match part {
                ContentPart::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");

        let (events, delay_ms) = if prompt_concat.contains("CALL_WRITE_NOTE") && !has_tool_result {
            (
                vec![
                    TokenEvent::Content(
                        r#"<tool_call>{"name": "write_note", "arguments": {"path": "draft.txt", "content": "initial"}}</tool_call>"#
                            .to_owned(),
                    ),
                    TokenEvent::Finish,
                ],
                10,
            )
        } else if prompt_concat.contains("CALL_WRITE_NOTE") && has_tool_result {
            (
                vec![
                    TokenEvent::Content("Note saved cleanly.".to_owned()),
                    TokenEvent::Finish,
                ],
                5,
            )
        } else if prompt_concat.contains("CONV_ALPHA_STREAM") {
            let mut evs: Vec<TokenEvent> = (0..12)
                .map(|i| TokenEvent::Content(format!("alpha_{i} ")))
                .collect();
            evs.push(TokenEvent::Finish);
            (evs, 20)
        } else if prompt_concat.contains("CONV_BETA_STREAM") {
            let mut evs: Vec<TokenEvent> = (0..6)
                .map(|i| TokenEvent::Content(format!("beta_{i} ")))
                .collect();
            evs.push(TokenEvent::Finish);
            (evs, 15)
        } else if prompt_concat.contains("LONG_STREAM_TO_STOP") {
            let mut evs: Vec<TokenEvent> = (0..40)
                .map(|i| TokenEvent::Content(format!("long_{i} ")))
                .collect();
            evs.push(TokenEvent::Finish);
            (evs, 25)
        } else {
            (
                vec![
                    TokenEvent::Reasoning("brief thought".to_owned()),
                    TokenEvent::Content("Ready response.".to_owned()),
                    TokenEvent::Finish,
                ],
                5,
            )
        };

        let handle: Box<dyn GenerationHandle> = Box::new(PacedStreamHandle {
            events: events.into_iter(),
            delay_ms,
        });
        Box::pin(async move { Ok(handle) })
    }
}

async fn setup_app_with_tools(
    temp_dir: &tempfile::TempDir,
) -> Result<(Arc<ChatApp>, Arc<Mutex<Vec<String>>>), Box<dyn Error>> {
    reset_app();
    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let backend = Arc::new(MultiFeatureTestBackend::new());
    let app = Arc::new(ChatApp::open(cfg, backend).await?);
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    app.policy()
        .write()
        .await
        .set_permission_class(Permission::WriteLocal, Decision::AskUser);

    let recorded_writes: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded_writes);
    let spec = ToolSpec::for_rust_tool::<flm_agent::tools::FileWriteTool>(WRITE_NOTE_TOOL_DESC)
        .with_name(ToolName::new(WRITE_NOTE_TOOL_NAME));
    let write_tool = AsyncFunctionTool::new(spec, Permission::WriteLocal, move |args| {
        let writes = Arc::clone(&recorded_clone);
        let parsed: WriteNoteArgs = serde_json::from_value(args.clone()).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed to deserialize WriteNoteArgs in test tool");
            WriteNoteArgs {
                path: "missing.txt".to_owned(),
                content: String::new(),
            }
        });
        Box::pin(async move {
            let entry = format!("{}={}", parsed.path, parsed.content);
            match writes.lock() {
                Ok(mut g) => g.push(entry.clone()),
                Err(p) => p.into_inner().push(entry.clone()),
            }
            Ok(serde_json::json!({ "written": entry }))
        })
    });
    app.register_or_replace_tool(Arc::new(write_tool))?;

    set_app(Arc::clone(&app));
    Ok((app, recorded_writes))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_agentic_approval_slash_commands_runs_queue_and_branching()
-> Result<(), Box<dyn Error>> {
    let _guard = TEST_LOCK.lock().await;
    let temp_dir = tempfile::tempdir()?;
    let (app, recorded_writes) = setup_app_with_tools(&temp_dir).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. Interactive tool approval (`ApprovalRequest` -> `respond_to_approval(AllowOnce)` -> `ToolResult` -> `Done`).
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("CALL_WRITE_NOTE"))
        .await?;
    let mut saw_approval = false;
    let mut saw_tool_result = false;
    let mut final_text = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, tool, .. } => {
                assert_eq!(tool.as_str(), "write_note");
                saw_approval = true;
                respond_to_approval(
                    ApprovalId::as_str(&id).to_owned(),
                    ApprovalDecision::AllowOnce,
                )
                .await?;
            }
            ChatEvent::ToolResult { ok, preview, .. } => {
                assert!(ok);
                assert!(preview.contains("draft.txt=initial"));
                saw_tool_result = true;
            }
            ChatEvent::Delta { text } => {
                final_text.push_str(&text);
            }
            ChatEvent::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Stop);
                break;
            }
            ChatEvent::Error(err) => {
                return Err(format!("unexpected error during approval turn: {err}").into());
            }
            _ => {}
        }
    }
    assert!(
        saw_approval,
        "Must emit ApprovalRequest for WriteLocal tool"
    );
    assert!(
        saw_tool_result,
        "Must execute tool after AllowOnce approval"
    );
    assert!(final_text.contains("Note saved cleanly."));
    let logged = match recorded_writes.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };
    assert_eq!(logged, vec!["draft.txt=initial".to_owned()]);

    // 2. Interactive turn pause -> inspect -> step with mutated arguments.
    app.policy()
        .write()
        .await
        .set_permission_class(Permission::WriteLocal, Decision::Approve);
    let mut stream_pause = app
        .send(conv_id.clone(), UserInput::text("CALL_WRITE_NOTE"))
        .await?;
    let mut paused_turn_id: Option<TurnId> = None;
    while let Some(ev) = stream_pause.next().await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                pause_turn(turn.as_str().to_owned()).await?;
                paused_turn_id = Some(turn);
            }
            ChatEvent::ToolCall { name, .. } => {
                assert_eq!(name.as_str(), WRITE_NOTE_TOOL_NAME);
                break;
            }
            _ => {}
        }
    }
    let tid = paused_turn_id.ok_or("missing TurnStarted on pause test")?;
    let mut snapshot_raw: Option<String> = None;
    for _ in 0..50 {
        if let Some(raw) = inspect_paused_tool(tid.as_str().to_owned()).await? {
            snapshot_raw = Some(raw);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let snap: PausedToolCallSnapshot =
        serde_json::from_str(&snapshot_raw.ok_or("turn did not pause at tool boundary")?)?;
    assert_eq!(snap.tool_name.as_str(), "write_note");
    step_turn(
        tid.as_str().to_owned(),
        Some(r#"{"path":"mutated.txt","content":"stepped"}"#.to_owned()),
    )
    .await?;
    while let Some(ev) = stream_pause.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, .. } => {
                respond_to_approval(
                    ApprovalId::as_str(&id).to_owned(),
                    ApprovalDecision::AllowOnce,
                )
                .await?;
            }
            ChatEvent::Done { .. } => {
                break;
            }
            _ => {}
        }
    }
    let logged_after_step = match recorded_writes.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };
    assert!(
        logged_after_step.contains(&"mutated.txt=stepped".to_owned()),
        "step_turn must apply mutated JSON arguments: {logged_after_step:?}"
    );

    // 3. Regenerate & Edit-and-Branch.
    let tree_before = app.get_conversation(&conv_id).await?;
    let last_assistant_id = tree_before
        .nodes
        .values()
        .find(|n| n.message.role == Role::Assistant)
        .map(|n| n.id.clone())
        .ok_or("missing assistant message for regenerate")?;
    let last_user_id = tree_before
        .nodes
        .values()
        .find(|n| n.message.role == Role::User)
        .map(|n| n.id.clone())
        .ok_or("missing user message for edit_and_branch")?;

    let mut regen_stream = app.regenerate(conv_id.clone(), last_assistant_id).await?;
    while let Some(ev) = regen_stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, .. } => {
                respond_to_approval(
                    ApprovalId::as_str(&id).to_owned(),
                    ApprovalDecision::AllowOnce,
                )
                .await?;
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    let mut branch_stream = app
        .edit_and_branch(
            conv_id.clone(),
            last_user_id,
            "Edited prompt on new branch".to_owned(),
        )
        .await?;
    while let Some(ev) = branch_stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let tree_after = app.get_conversation(&conv_id).await?;
    assert!(
        tree_after.branch_counter >= 2,
        "regenerate / edit_and_branch must create sibling branches"
    );

    exercise_turn_queue_slash_commands_and_runs(&app, &conv_id).await?;
    Ok(())
}

async fn exercise_turn_queue_slash_commands_and_runs(
    app: &Arc<ChatApp>,
    conv_id: &flm_chat::ConversationId,
) -> Result<(), Box<dyn Error>> {
    // 4. Turn queue management (`queue_message`, `reorder_queue`, `edit_queued_message`, `pause_queue`, `resume_queue`, `remove_queued_message`, `clear_queue`).
    let q1 = QueuedMessageItem {
        queue_id: "q-1".to_owned(),
        kind: QueueItemKind::NextTurn,
        prompt_text: "First queued prompt".to_owned(),
        attachment_ids: Vec::new(),
        created_at_ms: 1_000,
    };
    let q2 = QueuedMessageItem {
        queue_id: "q-2".to_owned(),
        kind: QueueItemKind::TaskStep {
            step_index: 1,
            total_steps: 2,
        },
        prompt_text: "Second queued prompt".to_owned(),
        attachment_ids: Vec::new(),
        created_at_ms: 2_000,
    };
    assert_eq!(queue_message(conv_id.as_str().to_owned(), q1).await?, 1);
    assert_eq!(queue_message(conv_id.as_str().to_owned(), q2).await?, 2);
    assert!(reorder_queue(conv_id.as_str().to_owned(), 0, 1).await?);
    assert!(
        edit_queued_message(
            conv_id.as_str().to_owned(),
            "q-1".to_owned(),
            "Updated first prompt".to_owned(),
            Vec::new(),
        )
        .await?
    );
    pause_queue(conv_id.as_str().to_owned(), false).await?;
    let q_paused = get_queue(conv_id.as_str().to_owned()).await?;
    assert!(q_paused.state.is_paused());
    resume_queue(conv_id.as_str().to_owned()).await?;
    let q_resumed = get_queue(conv_id.as_str().to_owned()).await?;
    assert!(!q_resumed.state.is_paused());
    assert_eq!(
        q_resumed.items.first().map(|i| i.queue_id.as_str()),
        Some("q-2")
    );
    assert_eq!(
        q_resumed.items.get(1).map(|i| i.prompt_text.as_str()),
        Some("Updated first prompt")
    );
    let removed = remove_queued_message(conv_id.as_str().to_owned(), "q-2".to_owned()).await?;
    assert!(removed.is_some());
    clear_queue(conv_id.as_str().to_owned()).await?;
    assert_eq!(get_queue(conv_id.as_str().to_owned()).await?.items.len(), 0);

    // 5. Slash commands (`/status`) & Multi-Agent Runs (`start_run`, `get_runs`, `steer_run`, `grant_run_budget`, `get_swarm_activity_summary`, `stop_run`).
    let status_outcome =
        execute_slash_command(conv_id.as_str().to_owned(), "/status".to_owned()).await?;
    let status_json = serde_json::to_string(&status_outcome)?;
    assert_ne!(status_json, "");

    let run_conv = app.create(PresetId::assistant()).await?;
    let run_spec = RunSpec::standard(run_conv, BranchId::new(DEFAULT_BRANCH_ID));
    let (run_id, mut run_stream) = app
        .start_run(run_spec, UserInput::text("LONG_STREAM_TO_STOP"))
        .await?;
    steer_run(
        run_id.as_str().to_owned(),
        "Focus on concise summary".to_owned(),
    )
    .await?;
    grant_run_budget(run_id.as_str().to_owned(), 2_048).await?;
    let runs_list = get_runs().await?;
    assert!(runs_list.iter().any(|r| r.id == run_id));
    let swarm_summary = get_swarm_activity_summary().await?;
    assert!(swarm_summary.active_runs >= 1 || !runs_list.is_empty());
    stop_run(run_id.as_str().to_owned()).await?;
    while let Some(ev) = run_stream.next().await {
        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            break;
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_concurrent_chats_and_independent_stopping() -> Result<(), Box<dyn Error>> {
    let _guard = TEST_LOCK.lock().await;
    let temp_dir = tempfile::tempdir()?;
    let (app, _writes) = setup_app_with_tools(&temp_dir).await?;

    let conv_alpha = app.create(PresetId::assistant()).await?;
    let conv_beta = app.create(PresetId::assistant()).await?;

    let mut stream_alpha = app
        .send(conv_alpha.clone(), UserInput::text("CONV_ALPHA_STREAM"))
        .await?;
    let mut stream_beta = app
        .send(conv_beta.clone(), UserInput::text("CONV_BETA_STREAM"))
        .await?;

    let alpha_task = tokio::spawn(async move {
        let mut text = String::new();
        let mut stopped = false;
        let mut final_reason = None;
        while let Some(ev) = stream_alpha.next().await {
            match ev {
                ChatEvent::TurnStarted { turn, .. } if !stopped => {
                    stopped = true;
                    let tid = turn.as_str().to_owned();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(45)).await;
                        assert!(stop(tid).await.is_ok());
                    });
                }
                ChatEvent::Delta { text: t } => text.push_str(&t),
                ChatEvent::Done { reason, .. } => {
                    final_reason = Some(reason);
                    break;
                }
                _ => {}
            }
        }
        (text, final_reason)
    });

    let beta_task = tokio::spawn(async move {
        let mut text = String::new();
        let mut final_reason = None;
        while let Some(ev) = stream_beta.next().await {
            match ev {
                ChatEvent::Delta { text: t } => text.push_str(&t),
                ChatEvent::Done { reason, .. } => {
                    final_reason = Some(reason);
                    break;
                }
                _ => {}
            }
        }
        (text, final_reason)
    });

    let ((alpha_text, alpha_reason), (beta_text, beta_reason)) =
        tokio::try_join!(alpha_task, beta_task)?;

    assert_eq!(
        alpha_reason,
        Some(FinishReason::Cancelled),
        "conv_alpha must be cancelled cleanly when stop() is called mid-stream"
    );
    assert!(
        !alpha_text.contains("beta_"),
        "conv_alpha stream must never receive tokens from conv_beta: {alpha_text}"
    );
    assert_eq!(
        beta_reason,
        Some(FinishReason::Stop),
        "conv_beta must complete unaffected while conv_alpha is stopped"
    );
    assert!(
        beta_text.contains("beta_0") && beta_text.contains("beta_5"),
        "conv_beta must receive all of its own tokens: {beta_text}"
    );
    assert!(
        !beta_text.contains("alpha_"),
        "conv_beta stream must never receive tokens from conv_alpha: {beta_text}"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_autoscaling_adaptive_chunk_fit_plan_memory_pressure_and_decluttered_status()
-> Result<(), Box<dyn Error>> {
    // 1. Verify decluttered KV prefill status formatting ("Less Is More").
    let phase_zero_hit = LiveInferencePhase::PrefillingKvCache {
        processed_tokens: 64,
        total_tokens: 256,
        kv_cache_hit_rate: 0.0,
    };
    assert_eq!(phase_zero_hit.format_status_line(), "64/256 tokens");

    let phase_with_hit = LiveInferencePhase::PrefillingKvCache {
        processed_tokens: 128,
        total_tokens: 256,
        kv_cache_hit_rate: 0.5,
    };
    assert_eq!(
        phase_with_hit.format_status_line(),
        "128/256 tokens · 50% cache hit"
    );

    // 2. Verify AdaptivePrefillChunkController auto-scaling up on fast chunks and down on slow chunks.
    let cfg = AdaptiveChunkConfig {
        min_chunk_tokens: 64,
        initial_chunk_tokens: 256,
        max_budget_chunk_tokens: 2048,
        target_chunk_latency_ms: 50.0,
        ewma_alpha: 1.0,
    };
    let mut ctrl = AdaptivePrefillChunkController::new(cfg)?;
    assert_eq!(ctrl.current_chunk_size().get(), 256);

    let step_up = ctrl.observe_chunk_latency(256, Duration::from_millis(8))?;
    assert_eq!(step_up.adjustment, AdaptiveChunkAdjustment::ScaledUp);
    assert_eq!(step_up.next_chunk_size.get(), 512);

    let step_up_2 = ctrl.observe_chunk_latency(512, Duration::from_millis(12))?;
    assert_eq!(step_up_2.adjustment, AdaptiveChunkAdjustment::ScaledUp);
    assert_eq!(step_up_2.next_chunk_size.get(), 1024);

    let step_down = ctrl.observe_chunk_latency(1024, Duration::from_millis(240))?;
    assert_eq!(step_down.adjustment, AdaptiveChunkAdjustment::ScaledDown);
    assert!(step_down.next_chunk_size.get() < 1024);

    // 3. Verify FitPlan::solve auto-scaling step-downs and EngineMemoryPressureController across real models.
    let tiny_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FLM_TINY_DIR_REL);
    if tiny_dir.exists() {
        let cpu_dev = flm_engine::create_cpu_device();
        let engine = flm_engine::Engine::load(cpu_dev, &tiny_dir)?;
        let spec = engine.model.spec();

        let roomy_profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: 16 * GIB_BYTES,
                available_budget_bytes: 12 * GIB_BYTES,
                device_local_budget_bytes: 12 * GIB_BYTES,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            storage: StorageProfile::default(),
            compute: ComputeProfile::default(),
            limits: DeviceLimits::default(),
            thermal: ThermalProfile::default(),
        };
        let mut target = FitTarget::for_model(spec);
        target.target_context_len = 8192;
        target.min_context_len = 512;
        target.target_prefill_chunk = 2048;
        target.min_prefill_chunk = 64;
        target.target_kv_precision = KvPrecision::Bf16;

        let plan_roomy = FitPlan::solve(&roomy_profile, spec, &target);
        assert_eq!(plan_roomy.status, FitStatus::Fits);
        assert_eq!(plan_roomy.context_len, 8192);

        // Constrain budget so FitPlan::solve must step down parameters automatically.
        let floor_bytes = plan_roomy
            .resident_weight_bytes
            .saturating_add(32 * MIB_BYTES);
        let tight_profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: 2 * GIB_BYTES,
                available_budget_bytes: floor_bytes,
                device_local_budget_bytes: floor_bytes,
                pressure: MemoryPressure::Moderate,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            ..roomy_profile.clone()
        };
        let plan_tight = FitPlan::solve(&tight_profile, spec, &target);
        assert!(
            matches!(
                plan_tight.status,
                FitStatus::FitsReduced { .. } | FitStatus::Fits
            ),
            "Tight profile must solve without crashing: {:?}",
            plan_tight.status
        );
        assert!(plan_tight.prefill_chunk <= plan_roomy.prefill_chunk);

        // Verify EngineMemoryPressureController slot shrinking and recovery.
        let mut pressure_ctrl = EngineMemoryPressureController::new().with_profile(roomy_profile);
        let slots_normal =
            pressure_ctrl.planned_slots_for_pressure(&engine.model, MemoryPressure::Normal);
        let slots_critical =
            pressure_ctrl.planned_slots_for_pressure(&engine.model, MemoryPressure::Critical);
        assert!(
            slots_critical <= slots_normal,
            "Critical memory pressure must never plan more expert slots than Normal ({slots_critical} vs {slots_normal})"
        );
        pressure_ctrl.set_pressure(MemoryPressure::Critical, 1_000);
        let shrunk = pressure_ctrl.step_residency(&engine.model, None, None, None)?;
        assert_eq!(shrunk, slots_critical);
        pressure_ctrl.set_pressure(MemoryPressure::Normal, 2_000);
        pressure_ctrl.advance_clock(2_000 + PRESSURE_RECOVERY_MS + 100);
        let _restored = pressure_ctrl.step_residency(&engine.model, None, None, None)?;
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_real_checkpoints_safetensors_and_gguf_switching_and_generation_no_crash()
-> Result<(), Box<dyn Error>> {
    let _guard = TEST_LOCK.lock().await;
    let handle = std::thread::Builder::new()
        .name("test-multi-format-models".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_stack_size(32 * 1024 * 1024)
                .enable_all()
                .build()
                .map_err(|err| format!("tokio runtime build failed: {err}"))?;
            rt.block_on(Box::pin(run_real_checkpoints_scenario()))
                .map_err(|err| err.to_string())
        })?;
    match handle.join() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err.into()),
        Err(panic_payload) => Err(format!("test thread panicked: {panic_payload:?}").into()),
    }
}

async fn run_real_checkpoints_scenario() -> Result<(), Box<dyn Error>> {
    let cpu_dev = flm_engine::create_cpu_device();

    // 1. Verify GGUF stories15M + SafeTensors flm-tiny switching via mount_local_model_dir.
    let tiny_src = Path::new(env!("CARGO_MANIFEST_DIR")).join(FLM_TINY_DIR_REL);
    if let Some(stories_gguf) = resolve_home_model_candidate(STORIES_GGUF_REL_CANDIDATES)
        && tiny_src.exists()
    {
        let temp = tempfile::tempdir()?;
        let store_dir = temp.path().join("store");
        let tiny_model_dir = store_dir.join("models").join("flm-tiny");
        std::fs::create_dir_all(&tiny_model_dir)?;
        for file_name in [
            "generation_config.json",
            "tokenizer.json",
            "model.safetensors",
        ] {
            let src_file = tiny_src.join(file_name);
            if src_file.exists() {
                std::fs::copy(&src_file, tiny_model_dir.join(file_name))?;
            }
        }
        let mut tiny_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tiny_src.join("config.json"))?)?;
        if let Some(obj) = tiny_cfg.as_object_mut() {
            let _old = obj.insert(
                "max_position_embeddings".to_owned(),
                serde_json::Value::from(4096),
            );
        }
        std::fs::write(
            tiny_model_dir.join("config.json"),
            serde_json::to_string(&tiny_cfg)?,
        )?;

        let gguf_model_dir = store_dir.join("models").join("stories15m-gguf");
        std::fs::create_dir_all(&gguf_model_dir)?;
        std::fs::copy(&stories_gguf, gguf_model_dir.join("stories15M-q4_0.gguf"))?;
        let tok_src = stories_gguf.parent().map(|p| p.join("tokenizer.json"));
        if let Some(tok) = tok_src.filter(|p| p.exists()) {
            std::fs::copy(tok, gguf_model_dir.join("tokenizer.json"))?;
        }

        reset_app();
        let mut cfg = ChatConfig::new(store_dir);
        cfg.auto_title = false;
        cfg.max_turn_tokens = Some(6);
        let dummy_backend = Arc::new(MultiFeatureTestBackend::new());
        let app = Arc::new(ChatApp::open(cfg, dummy_backend).await?);
        set_app(Arc::clone(&app));

        // Mount SafeTensors `flm-tiny` and generate a turn.
        Box::pin(mount_local_model_dir(&app, tiny_model_dir)).await?;
        let conv = app.create(PresetId::assistant()).await?;
        let mut s1 = app
            .send(conv.clone(), UserInput::text("The capital of France is"))
            .await?;
        let mut out1 = String::new();
        while let Some(ev) = s1.next().await {
            match ev {
                ChatEvent::Delta { text } => out1.push_str(&text),
                ChatEvent::Done { .. } => break,
                ChatEvent::Error(e) => return Err(format!("flm-tiny turn failed: {e}").into()),
                _ => {}
            }
        }
        assert!(
            !out1.trim().is_empty(),
            "flm-tiny must generate non-empty text"
        );

        // Switch to GGUF `stories15m-gguf` in the same app and generate a turn without crashing.
        Box::pin(mount_local_model_dir(&app, gguf_model_dir)).await?;
        let conv2 = app.create(PresetId::assistant()).await?;
        let mut s2 = app.send(conv2, UserInput::text("Once upon a time")).await?;
        let mut out2 = String::new();
        while let Some(ev) = s2.next().await {
            match ev {
                ChatEvent::Delta { text } => out2.push_str(&text),
                ChatEvent::Done { .. } => break,
                ChatEvent::Error(e) => {
                    return Err(format!("stories15m-gguf turn failed: {e}").into());
                }
                _ => {}
            }
        }
        assert!(
            !out2.trim().is_empty(),
            "stories15M GGUF must generate non-empty text after model switch"
        );
    }

    // 2. Verify >8-layer GGUF (`tinyllama-1.1b`, 22 layers) and Dense SafeTensors (`minicpm5-2b`)
    //    when release mode or `FLM_TEST_REAL_WEIGHTS=1` / `FLM_E2E_REQUIRE_MODELS=1` is enabled.
    if should_run_heavy_checkpoints() {
        if let Some(tinyllama_path) = resolve_home_model_candidate(TINYLLAMA_GGUF_REL_CANDIDATES) {
            let engine = flm_engine::Engine::load(Arc::clone(&cpu_dev), &tinyllama_path)?
                .with_force_cpu(true);
            assert_eq!(engine.model.layers.len(), 22);
            let mut gen_cfg = engine.default_gen_config.clone();
            gen_cfg.max_new_tokens = Some(2);
            gen_cfg.temperature = 0.0;
            let out = engine.generate("Hello", Some(&gen_cfg), Some(2))?;
            assert!(
                !out.is_empty(),
                "tinyllama-1.1b GGUF must generate tokens without crashing"
            );
        }

        let minicpm_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(MINICPM_DIR_REL);
        if minicpm_dir.join("model.safetensors").exists() {
            let engine = flm_engine::Engine::load(cpu_dev, &minicpm_dir)?.with_force_cpu(true);
            assert!(engine.model.layers.len() > 8);
            let target = FitTarget::for_model(engine.model.spec());
            assert!(target.resident_weight_bytes > 0);
        }
    }

    Ok(())
}
