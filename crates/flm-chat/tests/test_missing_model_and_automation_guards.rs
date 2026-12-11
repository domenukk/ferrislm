// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R behavioral regression tests for missing-model fail-loud guards, offline-only headless
//! Tier 1 mounting, automation error propagation, heartbeat error backoff, sibling due-task
//! preservation, `.flmstate` wakeup disarming, `/model` / `/compact` / `/memory condense`,
//! Monty `import llm` model honoring, and honest subagent model stamping.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, DurableLedgerStore, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, Policy, TokenCount, TokenEvent, Tool,
    ToolRegistry,
    backend::AgentError,
    durable::{DurableTimerRecord, DurableTimerState, ScheduledPayload, TimerCancelCondition},
    model_roster::RoutingReason,
    subagent::{ResolvedModelId, SubagentSupervisor},
    terminal::{MontyHostBridgeError, MontyHostBridgeProvider, MontyLlmBridgeMethod},
    tools::{PythonTool, PythonToolArgs},
};
use flm_chat::{
    ChatApp, ChatConfig, ChatError, ModelStatus, PresetId, SlashCommandOutcome, StateExportOptions,
    StateImportPolicy,
    background_service_budget::{
        BackgroundServiceError, HeadlessServiceTier, LazyHeadlessServiceBackend,
    },
    ledger_store::RedbDurableLedgerStore,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunOutcome, ScriptRunner,
        ScriptScheduler,
    },
    sdk::{HubModelSpec, ModelSpec},
    terminal::ChatAppMontyHostBridge,
    workspace::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService},
};
use flm_config::{FlmConfig, HeartbeatConfig};
use serde::Serialize;

const TEST_CONTEXT_TOKENS: u32 = 8_192;
const TEST_BG_RAM_LIMIT_MB: u32 = 256;
const TEST_BASE_NOW_MS: u64 = 12 * 3_600 * 1_000;
const TEST_HEARTBEAT_INTERVAL_SECS: u64 = 300;
const INSTALLED_ALPHA_ID: &str = "installed-alpha";
const WORKER_BETA_ID: &str = "worker-beta";
const DELETED_MODEL_ID: &str = "nonexistent-deleted-model";
const MISSING_OFFLINE_MODEL_ID: &str = "test-org/nonexistent-offline-model-xyz";
const BARE_CONFIG_MODEL_ID: &str = "test-org/bare-config-only-model";
const SIBLING_MARKER: &str = "SIBLING_TASK_B_EXECUTED";
const TEST_EMBED_DIM: usize = 4;

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Debug)]
enum ScriptedBackendMode {
    FixedReply(String),
    GenerateError(String),
    StreamError(String),
}

struct ScriptedModelBackend {
    model_id: String,
    caps: BackendCaps,
    mode: ScriptedBackendMode,
    calls: AtomicUsize,
    on_generate: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

impl std::fmt::Debug for ScriptedModelBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptedModelBackend")
            .field("model_id", &self.model_id)
            .field("mode", &self.mode)
            .field("calls", &self.calls)
            .finish_non_exhaustive()
    }
}

impl ScriptedModelBackend {
    fn fixed(model_id: &str, reply: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            mode: ScriptedBackendMode::FixedReply(reply.to_owned()),
            calls: AtomicUsize::new(0),
            on_generate: Mutex::new(None),
        }
    }

    fn failing_generate(model_id: &str, err_msg: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            mode: ScriptedBackendMode::GenerateError(err_msg.to_owned()),
            calls: AtomicUsize::new(0),
            on_generate: Mutex::new(None),
        }
    }

    fn failing_stream(model_id: &str, err_msg: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            mode: ScriptedBackendMode::StreamError(err_msg.to_owned()),
            calls: AtomicUsize::new(0),
            on_generate: Mutex::new(None),
        }
    }

    fn set_on_generate_hook(&self, hook: Box<dyn Fn() + Send + Sync>) {
        let mut guard = match self.on_generate.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(hook);
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct ScriptedHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for ScriptedModelBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn embed(&self, _text: &str) -> Result<Vec<f64>, AgentError> {
        let _prev = self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(vec![0.5; TEST_EMBED_DIM])
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let _prev = self.calls.fetch_add(1, Ordering::SeqCst);
        {
            let guard = match self.on_generate.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(ref hook) = *guard {
                hook();
            }
        }
        match &self.mode {
            ScriptedBackendMode::FixedReply(reply) => {
                let mut events = std::collections::VecDeque::new();
                events.push_back(TokenEvent::Content(reply.clone()));
                events.push_back(TokenEvent::Finish);
                Box::pin(async move {
                    let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle { events });
                    Ok(handle)
                })
            }
            ScriptedBackendMode::GenerateError(err_msg) => {
                let owned = err_msg.clone();
                Box::pin(async move { Err(owned) })
            }
            ScriptedBackendMode::StreamError(err_msg) => {
                let mut events = std::collections::VecDeque::new();
                events.push_back(TokenEvent::Error(err_msg.clone()));
                Box::pin(async move {
                    let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle { events });
                    Ok(handle)
                })
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct BridgeChatPayload<'a> {
    prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
}

fn write_sandbox_script(store_dir: &Path, filename: &str, source: &str) -> TestResult {
    let ws = WorkspaceService::for_store_dir(store_dir)?;
    std::fs::write(ws.sandbox_root().join(filename), source)?;
    Ok(())
}

fn as_dyn_backend<T: InferenceBackend + 'static>(backend: &Arc<T>) -> Arc<dyn InferenceBackend> {
    let cloned: Arc<T> = Arc::clone(backend);
    cloned
}

#[test]
fn gate_r_offline_headless_loader_refuses_missing_model_and_bare_config_without_downloading()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("store");
    let isolated_cache = tmp.path().join("isolated_hub_cache");
    std::fs::create_dir_all(&store_dir)?;

    let mut cfg = FlmConfig::default();
    cfg.execution.background_service_ram_limit_mb = TEST_BG_RAM_LIMIT_MB;

    let mut missing_hub = HubModelSpec::new(MISSING_OFFLINE_MODEL_ID);
    missing_hub.cache_dir = Some(isolated_cache.clone());
    let lazy_missing = LazyHeadlessServiceBackend::new(cfg.clone())
        .with_store_dir(&store_dir)
        .with_model_spec(ModelSpec::Hub(missing_hub));

    let missing_err = lazy_missing
        .promote_to_tier1()
        .expect_err("offline headless loader must refuse missing Hub model without downloading");
    match missing_err {
        BackgroundServiceError::BackendMountFailed { details } => {
            assert!(
                details.contains(MISSING_OFFLINE_MODEL_ID)
                    && details.contains("not installed locally")
                    && details.contains("refuses network download"),
                "expected clear offline refusal naming model, got: {details}"
            );
        }
        other => {
            return Err(format!("expected BackendMountFailed, got {other:?}").into());
        }
    }
    assert!(
        !isolated_cache.exists(),
        "offline-only Tier 1 loader must not create or download into Hub cache dir"
    );

    let bare_dir = store_dir
        .join("models")
        .join(BARE_CONFIG_MODEL_ID.replace('/', "__"));
    std::fs::create_dir_all(&bare_dir)?;
    std::fs::write(bare_dir.join("config.json"), r#"{"model_type":"qwen3"}"#)?;

    let mut bare_hub = HubModelSpec::new(BARE_CONFIG_MODEL_ID);
    bare_hub.cache_dir = Some(isolated_cache);
    let lazy_bare = LazyHeadlessServiceBackend::new(cfg)
        .with_store_dir(&store_dir)
        .with_model_spec(ModelSpec::Hub(bare_hub));

    let bare_err = lazy_bare
        .promote_to_tier1()
        .expect_err("offline headless loader must reject bare config.json without weight files");
    match bare_err {
        BackgroundServiceError::BackendMountFailed { details } => {
            assert!(
                details.contains(BARE_CONFIG_MODEL_ID) && details.contains("not installed locally"),
                "expected weight-verification failure naming model, got: {details}"
            );
        }
        other => {
            return Err(format!("expected BackendMountFailed, got {other:?}").into());
        }
    }
    Ok(())
}

#[tokio::test]
async fn gate_r_run_orchestrator_timer_now_propagates_generate_and_stream_errors() -> TestResult {
    let tmp_gen = tempfile::tempdir()?;
    let gen_err_backend = Arc::new(ScriptedModelBackend::failing_generate(
        INSTALLED_ALPHA_ID,
        "missing local weights",
    ));
    let app_gen = ChatApp::open(ChatConfig::new(tmp_gen.path()), gen_err_backend).await?;
    {
        let orch_arc = app_gen.durable_orchestrator();
        let mut orch = match orch_arc.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        orch.schedule_timer(DurableTimerRecord {
            timer_id: "tmr_fail_generate".to_owned(),
            owner_run_id: "run_fail_gen".to_owned(),
            fire_at_unix_ms: TEST_BASE_NOW_MS,
            repeat_interval_ms: None,
            prompt: (ScheduledPayload::AgentWakeupPrompt {
                prompt: "Check alerts".to_owned(),
            })
            .to_wire_prompt(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });
    }
    let summary_gen = app_gen
        .run_orchestrator_timer_now("tmr_fail_generate", TEST_BASE_NOW_MS)
        .await?;
    assert!(
        matches!(summary_gen.outcome, ScriptRunOutcome::Failed { .. }),
        "failing generate() must produce ScriptRunOutcome::Failed, got {:?}",
        summary_gen.outcome
    );
    assert!(
        summary_gen.stderr_tail.contains("missing local weights"),
        "stderr_tail must contain generate failure reason, got: {}",
        summary_gen.stderr_tail
    );

    let tmp_stream = tempfile::tempdir()?;
    let stream_err_backend = Arc::new(ScriptedModelBackend::failing_stream(
        INSTALLED_ALPHA_ID,
        "mid-stream Vulkan fault",
    ));
    let app_stream = ChatApp::open(ChatConfig::new(tmp_stream.path()), stream_err_backend).await?;
    {
        let orch_arc = app_stream.durable_orchestrator();
        let mut orch = match orch_arc.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        orch.schedule_timer(DurableTimerRecord {
            timer_id: "tmr_fail_stream".to_owned(),
            owner_run_id: "run_fail_stream".to_owned(),
            fire_at_unix_ms: TEST_BASE_NOW_MS,
            repeat_interval_ms: None,
            prompt: (ScheduledPayload::AgentWakeupPrompt {
                prompt: "Stream status".to_owned(),
            })
            .to_wire_prompt(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });
    }
    let summary_stream = app_stream
        .run_orchestrator_timer_now("tmr_fail_stream", TEST_BASE_NOW_MS)
        .await?;
    assert!(
        matches!(summary_stream.outcome, ScriptRunOutcome::Failed { .. }),
        "TokenEvent::Error must produce ScriptRunOutcome::Failed, got {:?}",
        summary_stream.outcome
    );
    assert!(
        summary_stream
            .stderr_tail
            .contains("mid-stream Vulkan fault"),
        "stderr_tail must contain stream error, got: {}",
        summary_stream.stderr_tail
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_flmstate_import_disarms_agent_wakeup_prompt_timers() -> TestResult {
    let src_dir = tempfile::tempdir()?;
    let dst_dir = tempfile::tempdir()?;
    let backend = Arc::new(ScriptedModelBackend::fixed(INSTALLED_ALPHA_ID, "ok"));

    let src_app = ChatApp::open(ChatConfig::new(src_dir.path()), as_dyn_backend(&backend)).await?;
    {
        let orch_arc = src_app.durable_orchestrator();
        let mut orch = match orch_arc.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        orch.schedule_timer(DurableTimerRecord {
            timer_id: "tmr_imported_wakeup".to_owned(),
            owner_run_id: "run_src".to_owned(),
            fire_at_unix_ms: TEST_BASE_NOW_MS + 60_000,
            repeat_interval_ms: Some(60_000),
            prompt: (ScheduledPayload::AgentWakeupPrompt {
                prompt: "Autonomous wakeup prompt from archive".to_owned(),
            })
            .to_wire_prompt(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });
    }
    src_app.commit_durable_ledger()?;
    let bytes = src_app
        .export_state_bundle(StateExportOptions::default())
        .await?;

    let dst_app = ChatApp::open(ChatConfig::new(dst_dir.path()), as_dyn_backend(&backend)).await?;
    let import_summary = dst_app
        .import_state_bundle(&bytes, StateImportPolicy::ReplaceAll)
        .await?;
    assert_eq!(import_summary.timers_rearmed, 1);

    let live_timers = dst_app.list_orchestrator_timers();
    let imported = live_timers
        .iter()
        .find(|t| t.timer_id == "tmr_imported_wakeup")
        .ok_or("expected imported AgentWakeupPrompt timer")?;
    assert!(
        matches!(imported.state, DurableTimerState::Disarmed { .. }),
        "imported AgentWakeupPrompt timer must be Disarmed in live orchestrator, got {:?}",
        imported.state
    );

    let ledger = RedbDurableLedgerStore::open_in_dir(dst_dir.path())?;
    let snap = ledger
        .load_ledger_snapshot()
        .map_err(|details| ChatError::Store { details })?
        .ok_or("expected persisted ledger snapshot")?;
    let persisted = snap
        .scheduled_timers
        .get("tmr_imported_wakeup")
        .ok_or("expected persisted AgentWakeupPrompt timer")?;
    assert!(
        matches!(persisted.state, DurableTimerState::Disarmed { .. }),
        "imported AgentWakeupPrompt timer must be persisted Disarmed, got {:?}",
        persisted.state
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_slash_model_compact_and_memory_condense_reject_missing_models_without_forging_ready()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let alpha = Arc::new(ScriptedModelBackend::fixed(INSTALLED_ALPHA_ID, "summary"));
    let alpha_dyn = as_dyn_backend(&alpha);

    let app = ChatApp::open(ChatConfig::new(tmp.path()), Arc::clone(&alpha_dyn)).await?;
    app.register_local_model_backend(INSTALLED_ALPHA_ID, Arc::clone(&alpha_dyn));
    app.set_model_status(INSTALLED_ALPHA_ID, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let initial_preset_model = app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .and_then(|p| p.model.clone());

    let model_err = app
        .execute_slash_command(&conv_id, &format!("/model {DELETED_MODEL_ID}"))
        .await
        .expect_err("/model <deleted> must fail loudly");
    assert!(
        model_err.to_string().contains(DELETED_MODEL_ID),
        "error must name missing model '{DELETED_MODEL_ID}', got: {model_err}"
    );
    let preset_model_after = app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .and_then(|p| p.model.clone());
    assert_eq!(
        preset_model_after, initial_preset_model,
        "failed /model switch must not mutate preset.model"
    );
    let catalogue_entries = app.catalogue().read().await.list_models();
    assert!(
        !catalogue_entries.iter().any(|e| e.id == DELETED_MODEL_ID),
        "failed /model switch must never forge a Ready catalogue entry for '{DELETED_MODEL_ID}'"
    );

    let compact_err = app
        .execute_slash_command(&conv_id, &format!("/compact --model {DELETED_MODEL_ID}"))
        .await
        .expect_err("/compact --model <missing> must fail loudly");
    assert!(
        compact_err.to_string().contains(DELETED_MODEL_ID),
        "/compact error must name missing model, got: {compact_err}"
    );
    assert_eq!(
        alpha.call_count(),
        0,
        "/compact --model <missing> must not silently fall back to active backend"
    );

    let _added = app
        .execute_slash_command(&conv_id, "/memory add topics/a Keep code clean")
        .await?;
    let condense_out = app
        .execute_slash_command(
            &conv_id,
            &format!("/memory condense --model {DELETED_MODEL_ID}"),
        )
        .await?;
    match condense_out {
        SlashCommandOutcome::Message(msg) => {
            assert!(
                msg.contains("Error:") && msg.contains(DELETED_MODEL_ID),
                "/memory condense --model <missing> must report error naming missing model, got: {msg}"
            );
        }
        other => {
            return Err(format!("expected SlashCommandOutcome::Message, got {other:?}").into());
        }
    }
    assert_eq!(
        alpha.call_count(),
        0,
        "/memory condense --model <missing> must not fall back to best_compaction_backend"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_heartbeat_stage0_error_backs_off_and_tick_always_releases_tier1_resources()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("store");
    let ws_dir = tmp.path().join("workspace");
    std::fs::create_dir_all(store_dir.join(".flm"))?;
    std::fs::create_dir_all(ws_dir.join(".flm"))?;
    let broken_hb = r#"raise RuntimeError("intentional_stage0_error")
"#;
    std::fs::write(store_dir.join(".flm").join("heartbeat.py"), broken_hb)?;
    std::fs::write(ws_dir.join(".flm").join("heartbeat.py"), broken_hb)?;

    let mut flm_cfg = FlmConfig::default();
    flm_cfg.execution.background_service_ram_limit_mb = TEST_BG_RAM_LIMIT_MB;
    flm_cfg.heartbeat = HeartbeatConfig {
        enabled: true,
        interval_secs: TEST_HEARTBEAT_INTERVAL_SECS,
        checklist_path: None,
        gatekeeper_script: Some(PathBuf::from(".flm/heartbeat.py")),
        quiet_hours_utc: None,
        target_conversation_id: "conv_hb_backoff".to_owned(),
    };

    let lazy =
        Arc::new(LazyHeadlessServiceBackend::new(flm_cfg.clone()).with_store_dir(&store_dir));
    let dyn_lazy = as_dyn_backend(&lazy);
    let chat_cfg = ChatConfig::new(&store_dir)
        .with_workdir(&ws_dir)
        .with_agent_config(flm_cfg);
    let app = ChatApp::open(chat_cfg, dyn_lazy).await?;
    let scheduler = ScriptScheduler::open(&store_dir)?;

    let first_err = scheduler
        .evaluate_heartbeat_if_due_for_app(&app, &ws_dir, TEST_BASE_NOW_MS)
        .await
        .expect_err("broken heartbeat.py must return Err on due tick");
    assert!(
        first_err.to_string().contains("intentional_stage0_error"),
        "expected Stage 0 error message, got: {first_err}"
    );

    let second_outcome = scheduler
        .evaluate_heartbeat_if_due_for_app(&app, &ws_dir, TEST_BASE_NOW_MS + 1_000)
        .await?;
    assert!(
        second_outcome.stage0.is_none(),
        "1 Hz tick immediately after Stage 0 error must back off instead of re-executing"
    );

    lazy.promote_to_tier1()?;
    assert_eq!(
        lazy.active_tier(),
        HeadlessServiceTier::Tier1DemandPagedCompute
    );
    let next_due_ms = TEST_BASE_NOW_MS + TEST_HEARTBEAT_INTERVAL_SECS * 1_000;
    let tick_err = scheduler
        .tick(&app, next_due_ms)
        .await
        .expect_err("broken heartbeat.py must surface Err after interval elapses");
    assert!(tick_err.to_string().contains("intentional_stage0_error"));
    assert_eq!(
        lazy.active_tier(),
        HeadlessServiceTier::Tier0ZeroWeight,
        "ScriptScheduler::tick must ALWAYS call release_post_batch_resources even when heartbeat errors"
    );
    assert!(
        lazy.post_batch_release_count() >= 1,
        "expected at least one post-batch release after heartbeat error"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_script_scheduler_tick_executes_sibling_due_tasks_after_record_run_error()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path();
    let backend = Arc::new(ScriptedModelBackend::fixed(INSTALLED_ALPHA_ID, "acked"));
    let app = ChatApp::open(ChatConfig::new(store_dir), as_dyn_backend(&backend)).await?;
    let scheduler = ScriptScheduler::open(store_dir)?;

    let t1 = scheduler.schedule(
        ScheduleScriptRequest {
            script: RunScriptRequest {
                root_id: SANDBOX_WORKSPACE_ROOT_ID.to_owned(),
                rel_path: "task_1.py".to_owned(),
                runner: ScriptRunner::EmbeddedPython,
                args: Vec::new(),
            },
            spec: ScheduleSpec::DelaySeconds { seconds: 1 },
            label: "due task 1".to_owned(),
        },
        TEST_BASE_NOW_MS,
    )?;
    let t2 = scheduler.schedule(
        ScheduleScriptRequest {
            script: RunScriptRequest {
                root_id: SANDBOX_WORKSPACE_ROOT_ID.to_owned(),
                rel_path: "task_2.py".to_owned(),
                runner: ScriptRunner::EmbeddedPython,
                args: Vec::new(),
            },
            spec: ScheduleSpec::DelaySeconds { seconds: 1 },
            label: "due task 2".to_owned(),
        },
        TEST_BASE_NOW_MS,
    )?;

    let (first_task, second_task) = if t1.task_id < t2.task_id {
        (t1, t2)
    } else {
        (t2, t1)
    };
    write_sandbox_script(
        store_dir,
        &first_task.script.rel_path,
        r#"print("WAKE: remove_first_task_mid_tick")
"#,
    )?;
    write_sandbox_script(
        store_dir,
        &second_task.script.rel_path,
        &format!("print(\"{SIBLING_MARKER}\")\n"),
    )?;

    let sched_for_hook = scheduler.clone();
    let first_id_for_hook = first_task.task_id.clone();
    backend.set_on_generate_hook(Box::new(move || {
        if let Err(err) = sched_for_hook.remove(&first_id_for_hook, TEST_BASE_NOW_MS + 2_000) {
            tracing::debug!(error = %err, "hook task removal failed");
        }
    }));

    let fired = scheduler.tick(&app, TEST_BASE_NOW_MS + 2_000).await?;
    assert!(
        fired.contains(&first_task.task_id) && fired.contains(&second_task.task_id),
        "both due tasks must be fired even when first task fails record_run: {fired:?}"
    );
    let sibling_state = scheduler
        .get(&second_task.task_id)
        .ok_or("sibling task must remain in scheduler")?;
    let sibling_run = sibling_state
        .last_run
        .ok_or("sibling due task must have executed and recorded last_run")?;
    assert!(
        sibling_run.stdout_tail.contains(SIBLING_MARKER),
        "expected sibling stdout marker '{SIBLING_MARKER}', got: {}",
        sibling_run.stdout_tail
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_python_llm_bridge_and_host_bridge_honor_model_and_reject_missing_or_unconfigured()
-> TestResult {
    let alpha = Arc::new(ScriptedModelBackend::fixed(
        INSTALLED_ALPHA_ID,
        "reply-from-alpha",
    ));
    let beta = Arc::new(ScriptedModelBackend::fixed(
        WORKER_BETA_ID,
        "reply-from-beta",
    ));
    let alpha_dyn = as_dyn_backend(&alpha);
    let beta_dyn = as_dyn_backend(&beta);

    let registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .execution_context()
        .subagent_supervisor
        .register_model_backend(WORKER_BETA_ID, Arc::clone(&beta_dyn));
    let mut py_tool = PythonTool::new();
    py_tool.sync_from_registry(&registry);
    let py_tool = py_tool.with_inference_backend(Arc::clone(&alpha_dyn));

    let missing_args = serde_json::to_value(PythonToolArgs::new(format!(
        r#"llm.chat("hello", model="{DELETED_MODEL_ID}")"#
    )))?;
    let missing_py_err = py_tool
        .execute(&missing_args)
        .await
        .expect_err("PythonTool llm.chat(model=<deleted>) must fail loudly");
    let missing_py_msg = missing_py_err.to_string();
    assert!(
        missing_py_msg.contains(DELETED_MODEL_ID) && missing_py_msg.contains(INSTALLED_ALPHA_ID),
        "Python LLM error must name requested and available model, got: {missing_py_msg}"
    );
    assert_eq!(alpha.call_count(), 0);
    assert_eq!(beta.call_count(), 0);

    let embed_missing_args = serde_json::to_value(PythonToolArgs::new(format!(
        r#"llm.embed("hello", model="{DELETED_MODEL_ID}")"#
    )))?;
    let embed_py_err = py_tool
        .execute(&embed_missing_args)
        .await
        .expect_err("PythonTool llm.embed(model=<deleted>) must fail loudly");
    assert!(embed_py_err.to_string().contains(DELETED_MODEL_ID));

    let beta_args = serde_json::to_value(PythonToolArgs::new(format!(
        r#"llm.chat("hello", model="{WORKER_BETA_ID}")"#
    )))?;
    let beta_res = py_tool.execute(&beta_args).await?;
    assert!(
        beta_res.to_string().contains("reply-from-beta"),
        "PythonTool llm.chat(model=worker-beta) must route to worker-beta: {beta_res}"
    );
    assert_eq!(beta.call_count(), 1);
    assert_eq!(alpha.call_count(), 0);

    let tmp_unconf = tempfile::tempdir()?;
    let unconf_backend = Arc::new(ScriptedModelBackend::fixed(
        flm_chat::names::MODEL_ID_UNCONFIGURED,
        "should-never-run",
    ));
    let unconf_app = ChatApp::open(
        ChatConfig::new(tmp_unconf.path()),
        as_dyn_backend(&unconf_backend),
    )
    .await?;
    let unconf_bridge = ChatAppMontyHostBridge::new(unconf_app);
    let unconf_payload = serde_json::to_value(BridgeChatPayload {
        prompt: "hi",
        model: None,
    })?;
    let unconf_err = unconf_bridge
        .call_llm(MontyLlmBridgeMethod::Chat, &unconf_payload)
        .expect_err("ChatAppMontyHostBridge must reject unconfigured backend");
    assert!(
        matches!(
            unconf_err,
            MontyHostBridgeError::Unavailable { ref reason, .. }
                if reason.contains("No model is installed or active")
        ),
        "expected unavailable no-model error, got: {unconf_err:?}"
    );
    assert_eq!(unconf_backend.call_count(), 0);

    let tmp_live = tempfile::tempdir()?;
    let live_app = ChatApp::open(ChatConfig::new(tmp_live.path()), Arc::clone(&alpha_dyn)).await?;
    live_app.register_local_model_backend(INSTALLED_ALPHA_ID, Arc::clone(&alpha_dyn));
    live_app.register_local_model_backend(WORKER_BETA_ID, Arc::clone(&beta_dyn));
    let live_bridge = ChatAppMontyHostBridge::new(live_app);

    let missing_bridge_payload = serde_json::to_value(BridgeChatPayload {
        prompt: "hi",
        model: Some(DELETED_MODEL_ID),
    })?;
    let missing_bridge_err = live_bridge
        .call_llm(MontyLlmBridgeMethod::Chat, &missing_bridge_payload)
        .expect_err("ChatAppMontyHostBridge must reject explicit missing model=");
    assert!(
        missing_bridge_err.to_string().contains(DELETED_MODEL_ID),
        "expected error naming '{DELETED_MODEL_ID}', got: {missing_bridge_err}"
    );
    assert_eq!(alpha.call_count(), 0);

    let beta_bridge_payload = serde_json::to_value(BridgeChatPayload {
        prompt: "hi",
        model: Some(WORKER_BETA_ID),
    })?;
    let beta_bridge_out = live_bridge.call_llm(MontyLlmBridgeMethod::Chat, &beta_bridge_payload)?;
    assert_eq!(beta_bridge_out["model"], WORKER_BETA_ID);
    assert_eq!(beta_bridge_out["content"], "reply-from-beta");
    assert_eq!(beta.call_count(), 2);
    assert_eq!(alpha.call_count(), 0);
    Ok(())
}

#[test]
fn gate_r_subagent_supervisor_never_stamps_missing_model_onto_fallback_backend() {
    let parent = Arc::new(ScriptedModelBackend::fixed(INSTALLED_ALPHA_ID, "parent"));
    let parent_dyn: Arc<dyn InferenceBackend> = parent;
    let supervisor = SubagentSupervisor::new().with_backend(parent_dyn);

    let (missing_backend, missing_resolved, missing_reason) =
        supervisor.resolve_backend_for_model_and_role(DELETED_MODEL_ID, Some("coder"));
    assert!(
        missing_backend.is_none(),
        "explicit missing literal model must not silently fall back to parent backend"
    );
    assert_ne!(
        missing_resolved,
        ResolvedModelId::new(DELETED_MODEL_ID),
        "missing model ID must never be stamped onto ResolvedModelId"
    );
    assert_eq!(missing_reason, RoutingReason::SwapNotWorthIt);

    let (tier_backend, tier_resolved, tier_reason) =
        supervisor.resolve_backend_for_model_and_role("small_cloud", Some("explore"));
    assert!(
        tier_backend.is_some(),
        "unregistered tier alias may fall back to parent backend"
    );
    assert_eq!(
        tier_resolved,
        ResolvedModelId::new(INSTALLED_ALPHA_ID),
        "tier fallback must honestly stamp actual parent backend model_id"
    );
    assert_eq!(tier_reason, RoutingReason::SwapNotWorthIt);
}
