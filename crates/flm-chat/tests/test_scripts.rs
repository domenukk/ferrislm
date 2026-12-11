// verification-level: V5
//! Integration tests for workspace script execution and the durable script scheduler.
#![cfg(test)]

use std::{error::Error, path::Path, sync::Arc};

use flm_agent::{
    AgentInboxMessage, BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, TokenCount, durable::DurableTimerState,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatError,
    scripts::{
        EXIT_CODE_SUCCESS, RunScriptRequest, SCHEDULED_SCRIPTS_LEDGER_FILE,
        SCHEDULED_SCRIPTS_OWNER_RUN_ID, ScheduleScriptRequest, ScheduleSpec, ScheduledTaskState,
        ScriptRunEvent, ScriptRunOutcome, ScriptRunner, ScriptScheduler, TOOL_NAME_RUN_SCRIPT,
        collect_run_summary, resolve_workspace_root, run_script_into, script_runner_capabilities,
        spawn_script_run,
    },
    workspace::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService},
};
use tempfile::TempDir;
use tokio::sync::mpsc;

const ROOT_ID: &str = SANDBOX_WORKSPACE_ROOT_ID;
const PY_SCRIPT_NAME: &str = "hello.py";
const PY_MARKER: &str = "hello from the sandbox";
const PY_SOURCE: &str = "print(\"hello from the sandbox\")\nprint(\"argv:\", inputs[\"argv\"])\n";
const SH_SCRIPT_NAME: &str = "hello.sh";
const SH_SOURCE: &str = "echo out-line-1\necho err-line-1 1>&2\nexit 3\n";
const EVENT_CAPACITY: usize = 64;
const ONE_HOUR_SECS: u64 = 3_600;
const BASE_NOW_MS: u64 = 1_700_000_000_000;

#[derive(Debug, Clone)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(2048),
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
            let handle: Box<dyn GenerationHandle> = Box::new(MockHandle);
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockHandle;

impl GenerationHandle for MockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { None })
    }

    fn abort(&mut self) {}
}

fn write_workspace_file(store_dir: &Path, name: &str, source: &str) -> Result<(), Box<dyn Error>> {
    let service = WorkspaceService::for_store_dir(store_dir)?;
    std::fs::write(service.sandbox_root().join(name), source)?;
    Ok(())
}

async fn open_app(temp_dir: &TempDir) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(MockBackend::new())).await?;
    Ok(app)
}

async fn collect_events(
    app: &ChatApp,
    req: RunScriptRequest,
) -> Result<Vec<ScriptRunEvent>, ChatError> {
    let (tx, mut rx) = mpsc::channel(EVENT_CAPACITY);
    run_script_into(app, req, &tx).await?;
    drop(tx);
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    Ok(events)
}

fn request(runner: ScriptRunner, rel_path: &str, args: &[&str]) -> RunScriptRequest {
    RunScriptRequest {
        root_id: ROOT_ID.to_owned(),
        rel_path: rel_path.to_owned(),
        runner,
        args: args.iter().map(|a| (*a).to_owned()).collect(),
    }
}

#[tokio::test]
async fn embedded_python_streams_real_stdout_and_exit() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;
    let app = open_app(&temp_dir).await?;

    let caps = script_runner_capabilities(&app);
    assert!(caps.embedded_python, "caps: {caps:?}");

    let events = collect_events(
        &app,
        request(ScriptRunner::EmbeddedPython, PY_SCRIPT_NAME, &["--flag"]),
    )
    .await?;

    assert!(
        matches!(
            events.first(),
            Some(ScriptRunEvent::Started {
                runner: ScriptRunner::EmbeddedPython,
                ..
            })
        ),
        "events: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, ScriptRunEvent::Stdout { line } if line == PY_MARKER)),
        "events: {events:?}"
    );
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            ScriptRunEvent::Stdout { line } if line.contains("--flag") && line.contains(PY_SCRIPT_NAME)
        )),
        "argv was not exposed to the script: {events:?}"
    );
    assert!(
        matches!(
            events.last(),
            Some(ScriptRunEvent::Exited {
                code: EXIT_CODE_SUCCESS,
                ..
            })
        ),
        "events: {events:?}"
    );
    Ok(())
}

#[tokio::test]
async fn embedded_python_uncaught_exception_maps_to_stderr_and_nonzero_exit()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), "boom.py", "raise ValueError(\"boom\")\n")?;
    let app = open_app(&temp_dir).await?;

    let events =
        collect_events(&app, request(ScriptRunner::EmbeddedPython, "boom.py", &[])).await?;
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, ScriptRunEvent::Stderr { line } if line.contains("boom"))),
        "events: {events:?}"
    );
    assert!(
        matches!(events.last(), Some(ScriptRunEvent::Exited { code, .. }) if *code != EXIT_CODE_SUCCESS),
        "events: {events:?}"
    );
    Ok(())
}

#[tokio::test]
async fn sandbox_escape_is_reported_as_denied() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;
    let app = open_app(&temp_dir).await?;

    let events = collect_events(
        &app,
        request(ScriptRunner::EmbeddedPython, "../escape.py", &[]),
    )
    .await?;
    assert!(
        matches!(events.as_slice(), [ScriptRunEvent::Denied { .. }]),
        "events: {events:?}"
    );
    Ok(())
}

#[tokio::test]
async fn unknown_root_and_missing_script_are_typed_errors() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;
    let app = open_app(&temp_dir).await?;

    let unknown_root = resolve_workspace_root(temp_dir.path(), "does-not-exist");
    assert!(matches!(
        unknown_root,
        Err(ChatError::InvalidArgument { .. })
    ));
    let traversal_root = resolve_workspace_root(temp_dir.path(), "../etc");
    assert!(matches!(
        traversal_root,
        Err(ChatError::InvalidArgument { .. })
    ));

    let missing = collect_events(&app, request(ScriptRunner::EmbeddedPython, "nope.py", &[])).await;
    assert!(
        matches!(missing, Err(ChatError::InvalidArgument { .. })),
        "{missing:?}"
    );
    Ok(())
}

#[tokio::test]
async fn system_shell_streams_stdout_stderr_and_exit_code_or_is_unavailable()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), SH_SCRIPT_NAME, SH_SOURCE)?;
    let app = open_app(&temp_dir).await?;
    let caps = script_runner_capabilities(&app);

    let events = collect_events(
        &app,
        request(ScriptRunner::SystemShell, SH_SCRIPT_NAME, &[]),
    )
    .await?;
    if caps.system_shell {
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, ScriptRunEvent::Stdout { line } if line == "out-line-1")),
            "events: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, ScriptRunEvent::Stderr { line } if line == "err-line-1")),
            "events: {events:?}"
        );
        assert!(
            matches!(events.last(), Some(ScriptRunEvent::Exited { code: 3, .. })),
            "events: {events:?}"
        );
    } else {
        assert!(
            matches!(
                events.as_slice(),
                [ScriptRunEvent::Unavailable {
                    runner: ScriptRunner::SystemShell,
                    ..
                }]
            ),
            "events: {events:?}, caps: {caps:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn system_python_capability_matches_runtime_behaviour() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(
        temp_dir.path(),
        PY_SCRIPT_NAME,
        "import sys\nprint(\"sys-python\", sys.argv[1])\n",
    )?;
    let app = open_app(&temp_dir).await?;
    let caps = script_runner_capabilities(&app);

    let events = collect_events(
        &app,
        request(ScriptRunner::SystemPython, PY_SCRIPT_NAME, &["arg1"]),
    )
    .await?;
    if let Some(path) = caps.system_python {
        assert!(Path::new(&path).is_file(), "resolved python path: {path}");
        assert!(
            events.iter().any(
                |ev| matches!(ev, ScriptRunEvent::Stdout { line } if line == "sys-python arg1")
            ),
            "events: {events:?}"
        );
        assert!(
            matches!(
                events.last(),
                Some(ScriptRunEvent::Exited {
                    code: EXIT_CODE_SUCCESS,
                    ..
                })
            ),
            "events: {events:?}"
        );
    } else {
        assert!(caps.system_python_reason.is_some(), "caps: {caps:?}");
        assert!(
            matches!(
                events.as_slice(),
                [ScriptRunEvent::Unavailable {
                    runner: ScriptRunner::SystemPython,
                    ..
                }]
            ),
            "events: {events:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn scheduled_script_survives_simulated_restart() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;

    let task_id = {
        let scheduler = ScriptScheduler::open(temp_dir.path())?;
        let task = scheduler.schedule(
            ScheduleScriptRequest {
                script: request(ScriptRunner::EmbeddedPython, PY_SCRIPT_NAME, &[]),
                spec: ScheduleSpec::DelaySeconds {
                    seconds: ONE_HOUR_SECS,
                },
                label: "nightly sanity".to_owned(),
            },
            BASE_NOW_MS,
        )?;
        assert_eq!(task.state, ScheduledTaskState::Armed);
        assert_eq!(task.fire_at_unix_ms, BASE_NOW_MS + ONE_HOUR_SECS * 1_000);
        task.task_id
    };
    assert!(
        temp_dir
            .path()
            .join(SCHEDULED_SCRIPTS_LEDGER_FILE)
            .is_file()
    );

    // Simulated restart: a brand-new scheduler and DurableOrchestrator from the same store dir.
    let reopened = ScriptScheduler::open(temp_dir.path())?;
    let tasks = reopened.list();
    assert_eq!(tasks.len(), 1);
    assert_eq!(
        tasks.first().map(|t| t.task_id.as_str()),
        Some(task_id.as_str())
    );
    assert_eq!(
        tasks.first().map(|t| &t.state),
        Some(&ScheduledTaskState::Armed)
    );

    let timers = match reopened.orchestrator().lock() {
        Ok(guard) => guard.list_timers(),
        Err(poisoned) => poisoned.into_inner().list_timers(),
    };
    let timer = timers
        .iter()
        .find(|t| t.timer_id == task_id)
        .ok_or("timer missing from re-opened DurableOrchestrator")?;
    assert_eq!(timer.state, DurableTimerState::Armed);
    assert_eq!(timer.owner_run_id, SCHEDULED_SCRIPTS_OWNER_RUN_ID);

    assert!(reopened.cancel(&task_id, BASE_NOW_MS + 1)?);
    assert!(!reopened.cancel(&task_id, BASE_NOW_MS + 2)?);
    let after_cancel = ScriptScheduler::open(temp_dir.path())?;
    assert!(matches!(
        after_cancel.list().first().map(|t| &t.state),
        Some(ScheduledTaskState::Disarmed { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn scheduler_tick_runs_due_script_and_delivers_inbox_messages() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;
    let app = open_app(&temp_dir).await?;
    let scheduler = ScriptScheduler::open(temp_dir.path())?;

    let task = scheduler.schedule(
        ScheduleScriptRequest {
            script: request(ScriptRunner::EmbeddedPython, PY_SCRIPT_NAME, &[]),
            spec: ScheduleSpec::DelaySeconds { seconds: 1 },
            label: "run soon".to_owned(),
        },
        BASE_NOW_MS,
    )?;

    assert_eq!(scheduler.tick(&app, BASE_NOW_MS + 500).await?.len(), 0);
    let fired = scheduler.tick(&app, BASE_NOW_MS + 1_500).await?;
    assert_eq!(fired, vec![task.task_id.clone()]);

    let listed = scheduler.list();
    let updated = listed
        .iter()
        .find(|t| t.task_id == task.task_id)
        .ok_or("task vanished")?;
    assert!(matches!(updated.state, ScheduledTaskState::Fired { .. }));
    assert_eq!(updated.fired_count, 1);
    let last_run = updated.last_run.as_ref().ok_or("last_run missing")?;
    assert_eq!(
        last_run.outcome,
        ScriptRunOutcome::Exited {
            code: EXIT_CODE_SUCCESS
        }
    );
    assert!(last_run.stdout_tail.contains(PY_MARKER));

    let messages = scheduler.inbox().drain_messages(
        SCHEDULED_SCRIPTS_OWNER_RUN_ID,
        "turn_test",
        BASE_NOW_MS + 2_000,
    );
    assert!(
        messages.iter().any(
            |m| matches!(m, AgentInboxMessage::TimerFired { prompt, .. } if prompt == &task.label)
        ),
        "messages: {messages:?}"
    );
    assert!(
        messages.iter().any(|m| matches!(
            m,
            AgentInboxMessage::AsyncToolCompleted { tool_name, is_error: false, output_text, .. }
                if tool_name == TOOL_NAME_RUN_SCRIPT && output_text.contains(PY_MARKER)
        )),
        "messages: {messages:?}"
    );
    Ok(())
}

#[tokio::test]
async fn cron_task_rearms_after_firing() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    write_workspace_file(temp_dir.path(), PY_SCRIPT_NAME, PY_SOURCE)?;
    let scheduler = ScriptScheduler::open(temp_dir.path())?;

    let task = scheduler.schedule(
        ScheduleScriptRequest {
            script: request(ScriptRunner::EmbeddedPython, PY_SCRIPT_NAME, &[]),
            spec: ScheduleSpec::Cron {
                expr: "* * * * *".to_owned(),
            },
            label: "every minute".to_owned(),
        },
        BASE_NOW_MS,
    )?;
    let first_fire = task.fire_at_unix_ms;
    assert!(first_fire > BASE_NOW_MS);

    let due = scheduler.fire_due(first_fire)?;
    assert_eq!(due.len(), 1);
    let rearmed = scheduler.get(&task.task_id).ok_or("task vanished")?;
    assert_eq!(rearmed.state, ScheduledTaskState::Armed);
    assert!(rearmed.fire_at_unix_ms > first_fire);

    let invalid = scheduler.schedule(
        ScheduleScriptRequest {
            script: request(ScriptRunner::EmbeddedPython, PY_SCRIPT_NAME, &[]),
            spec: ScheduleSpec::Cron {
                expr: "not a cron".to_owned(),
            },
            label: "broken".to_owned(),
        },
        BASE_NOW_MS,
    );
    assert!(matches!(invalid, Err(ChatError::InvalidArgument { .. })));
    Ok(())
}

#[tokio::test]
async fn spawn_script_run_terminates_stream_with_typed_event_on_error() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempDir::new()?;
    let app = open_app(&temp_dir).await?;
    let rx = spawn_script_run(
        app.clone(),
        RunScriptRequest {
            root_id: "missing-root".to_owned(),
            rel_path: PY_SCRIPT_NAME.to_owned(),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
    );
    let summary = collect_run_summary(rx).await;
    assert!(
        matches!(summary.outcome, ScriptRunOutcome::Denied { .. }),
        "{summary:?}"
    );
    Ok(())
}
