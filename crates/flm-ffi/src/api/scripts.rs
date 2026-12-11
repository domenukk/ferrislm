#![forbid(unsafe_code)]
//! Workspace script execution and durable script scheduling API entrypoints.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, RwLock, Weak},
};

pub use flm_chat::scripts::{
    RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScheduledScriptTask, ScheduledTaskState,
    ScriptRunEvent, ScriptRunOutcome, ScriptRunSummary, ScriptRunner, ScriptRunnerCaps,
};
use flm_chat::{
    ChatApp, ChatError,
    scripts::{SCHEDULER_TICK_INTERVAL, ScriptScheduler, now_unix_ms, spawn_script_run},
};
use futures::future::{AbortHandle, Abortable, Aborted};

use crate::{
    frb_generated::StreamSink,
    names::TARGET_FLM_FFI,
    state::{get_app, run_boundary_async, spawn_bg_task},
};

/// Mirror of [`ScriptRunner`].
#[flutter_rust_bridge::frb(mirror(ScriptRunner))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _ScriptRunner {
    /// Sandboxed `monty` interpreter exposed as the `python` agent tool.
    EmbeddedPython,
    /// `python3` binary discovered on `PATH` (desktop only).
    SystemPython,
    /// POSIX `sh` (desktop only, governed by the shell policy).
    SystemShell,
}

/// Mirror of [`RunScriptRequest`].
#[flutter_rust_bridge::frb(mirror(RunScriptRequest))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _RunScriptRequest {
    /// Workspace root identifier.
    pub root_id: String,
    /// Script path relative to the workspace root.
    pub rel_path: String,
    /// Runner to execute the script with.
    pub runner: ScriptRunner,
    /// Positional arguments passed to the script.
    pub args: Vec<String>,
}

/// Mirror of [`ScriptRunEvent`].
#[flutter_rust_bridge::frb(mirror(ScriptRunEvent))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ScriptRunEvent {
    /// The runner accepted the request and started execution.
    Started {
        /// Human-readable command line that was executed.
        command_line: String,
        /// Runner that executes the script.
        runner: ScriptRunner,
        /// Wall-clock start timestamp in milliseconds since the Unix epoch.
        started_at_ms: u64,
    },
    /// One line of standard output.
    Stdout {
        /// Line content without the trailing newline.
        line: String,
    },
    /// One line of standard error.
    Stderr {
        /// Line content without the trailing newline.
        line: String,
    },
    /// Final return value of an embedded Python script (only when not `None`).
    ReturnValue {
        /// JSON serialization of the return value.
        value_json: String,
    },
    /// Execution finished.
    Exited {
        /// Process exit code or interpreter status.
        code: i32,
        /// Wall-clock duration in milliseconds.
        duration_ms: u64,
    },
    /// The security policy or sandbox refused the run.
    Denied {
        /// Reason reported by the policy or sandbox.
        reason: String,
    },
    /// The requested runner is not available on this host.
    Unavailable {
        /// Runner that was requested.
        runner: ScriptRunner,
        /// Why the runner is unavailable.
        reason: String,
    },
}

/// Mirror of [`ScriptRunnerCaps`].
#[flutter_rust_bridge::frb(mirror(ScriptRunnerCaps))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ScriptRunnerCaps {
    /// Whether the embedded `python` tool is registered and enabled.
    pub embedded_python: bool,
    /// Why the embedded runner is unavailable, when it is.
    pub embedded_python_reason: Option<String>,
    /// Resolved absolute path of the `python3` binary when the system runner is usable.
    pub system_python: Option<String>,
    /// Why the system Python runner is unavailable, when it is.
    pub system_python_reason: Option<String>,
    /// Whether the system shell runner is usable.
    pub system_shell: bool,
    /// Why the system shell runner is unavailable, when it is.
    pub system_shell_reason: Option<String>,
    /// Whether background automation UI controls should be visible on the active platform.
    pub show_background_automation_ui: bool,
    /// Whether system Python / system shell UI controls should be visible on the active platform.
    pub show_system_runners_ui: bool,
    /// Whether remote script download UI controls should be visible on the active platform.
    pub show_remote_script_download_ui: bool,
}

/// Mirror of [`ScheduleSpec`].
#[flutter_rust_bridge::frb(mirror(ScheduleSpec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ScheduleSpec {
    /// One-shot run after a fixed delay.
    DelaySeconds {
        /// Delay in seconds from scheduling time.
        seconds: u64,
    },
    /// Recurring run driven by a 5-field POSIX cron expression.
    Cron {
        /// Cron expression.
        expr: String,
    },
}

/// Mirror of [`ScheduleScriptRequest`].
#[flutter_rust_bridge::frb(mirror(ScheduleScriptRequest))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ScheduleScriptRequest {
    /// Script to run when the timer fires.
    pub script: RunScriptRequest,
    /// Firing specification.
    pub spec: ScheduleSpec,
    /// Human-readable label shown in the task list.
    pub label: String,
}

/// Mirror of [`ScheduledTaskState`].
#[flutter_rust_bridge::frb(mirror(ScheduledTaskState))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ScheduledTaskState {
    /// Waiting for `fire_at_unix_ms`.
    Armed,
    /// One-shot timer fired and will not fire again.
    Fired {
        /// Timestamp of the firing in milliseconds since the Unix epoch.
        fired_at_ms: u64,
    },
    /// Timer was cancelled before firing.
    Disarmed {
        /// Reason recorded at cancellation time.
        reason: String,
    },
}

/// Mirror of [`ScriptRunOutcome`].
#[flutter_rust_bridge::frb(mirror(ScriptRunOutcome))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ScriptRunOutcome {
    /// The script ran to completion.
    Exited {
        /// Exit code.
        code: i32,
    },
    /// The policy or sandbox refused the run.
    Denied {
        /// Reason.
        reason: String,
    },
    /// The runner is unavailable on this host.
    Unavailable {
        /// Reason.
        reason: String,
    },
    /// The run could not be started or ended without an exit status.
    Failed {
        /// Reason.
        reason: String,
    },
}

/// Mirror of [`ScriptRunSummary`].
#[flutter_rust_bridge::frb(mirror(ScriptRunSummary))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ScriptRunSummary {
    /// Start timestamp in milliseconds since the Unix epoch.
    pub started_at_ms: u64,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Terminal outcome.
    pub outcome: ScriptRunOutcome,
    /// Tail of standard output.
    pub stdout_tail: String,
    /// Tail of standard error.
    pub stderr_tail: String,
}

/// Mirror of [`ScheduledScriptTask`].
#[flutter_rust_bridge::frb(mirror(ScheduledScriptTask))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ScheduledScriptTask {
    /// Stable task identifier.
    pub task_id: String,
    /// Human-readable label.
    pub label: String,
    /// Script executed when the task fires.
    pub script: RunScriptRequest,
    /// Firing specification.
    pub spec: ScheduleSpec,
    /// Next (or last) scheduled firing timestamp in milliseconds since the Unix epoch.
    pub fire_at_unix_ms: u64,
    /// Current lifecycle state.
    pub state: ScheduledTaskState,
    /// Creation timestamp in milliseconds since the Unix epoch.
    pub created_at_ms: u64,
    /// Number of times the task has fired.
    pub fired_count: u32,
    /// Summary of the most recent run, if any.
    pub last_run: Option<ScriptRunSummary>,
}

static SCHEDULER: RwLock<Option<(PathBuf, ScriptScheduler)>> = RwLock::new(None);
static TICKER: Mutex<Option<TickerHandle>> = Mutex::new(None);

/// Background ticker bound to one [`ChatApp`] instance.
struct TickerHandle {
    /// App the ticker serves; the ticker never holds a strong reference between ticks.
    app: Weak<ChatApp>,
    /// Aborts the ticker when a different app instance takes over.
    abort: AbortHandle,
}

/// Returns the scheduler bound to the active app's store directory, opening it on first use.
///
/// Also ensures the background ticker for `app` is running.
#[flutter_rust_bridge::frb(ignore)]
pub fn scheduler_for(app: &Arc<ChatApp>) -> Result<ScriptScheduler, ChatError> {
    let scheduler = cached_scheduler(app)?;
    ensure_ticker_bound(app);
    Ok(scheduler)
}

/// Returns the scheduler bound to `app`'s store directory **without** spawning the 1 Hz background
/// ticker loop (used by headless JNI WorkManager wakeups so short-lived workers never leak a ticker).
#[flutter_rust_bridge::frb(ignore)]
pub fn scheduler_without_ticker(app: &ChatApp) -> Result<ScriptScheduler, ChatError> {
    cached_scheduler(app)
}

/// Aborts the background scheduler ticker and clears the cached [`ScriptScheduler`] handle.
#[flutter_rust_bridge::frb(ignore)]
pub fn stop_scheduler_ticker_and_clear_cache() {
    let mut ticker_guard = match TICKER.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(handle) = ticker_guard.take() {
        handle.abort.abort();
    }
    drop(ticker_guard);
    let mut sched_guard = match SCHEDULER.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *sched_guard = None;
}

/// Returns the cached scheduler for the app's store directory without touching the ticker.
fn cached_scheduler(app: &ChatApp) -> Result<ScriptScheduler, ChatError> {
    let store_dir = app.store_dir().to_path_buf();
    let cached = {
        let guard = match SCHEDULER.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match guard.as_ref() {
            Some((dir, scheduler)) if *dir == store_dir => Some(scheduler.clone()),
            Some(_) | None => None,
        }
    };
    if let Some(scheduler) = cached {
        Ok(scheduler)
    } else {
        let opened = ScriptScheduler::open(&store_dir)?;
        let mut guard = match SCHEDULER.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some((cached_dir, sched)) = guard.as_ref()
            && *cached_dir == store_dir
        {
            return Ok(sched.clone());
        }
        *guard = Some((store_dir, opened.clone()));
        drop(guard);
        Ok(opened)
    }
}

/// Ensures exactly one ticker runs for `app`, aborting any ticker bound to a previous instance.
fn ensure_ticker_bound(app: &Arc<ChatApp>) {
    let mut guard = match TICKER.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let weak = Arc::downgrade(app);
    if let Some(existing) = guard.as_ref()
        && Weak::ptr_eq(&existing.app, &weak)
        && !existing.abort.is_aborted()
    {
        return;
    }
    if let Some(stale) = guard.take() {
        tracing::debug!(target: TARGET_FLM_FFI, "aborting scheduler ticker of previous app");
        stale.abort.abort();
    }
    let (abort, registration) = AbortHandle::new_pair();
    let loop_app = Weak::clone(&weak);
    spawn_bg_task(async move {
        match Abortable::new(ticker_loop(loop_app), registration).await {
            Ok(()) => {
                tracing::debug!(target: TARGET_FLM_FFI, "scheduler ticker stopped: app dropped");
            }
            Err(Aborted) => {
                tracing::debug!(target: TARGET_FLM_FFI, "scheduler ticker aborted: app replaced");
            }
        }
    });
    *guard = Some(TickerHandle { app: weak, abort });
}

/// Fires due scheduled scripts every [`SCHEDULER_TICK_INTERVAL`] until `app` is dropped.
async fn ticker_loop(app: Weak<ChatApp>) {
    let mut interval = tokio::time::interval(SCHEDULER_TICK_INTERVAL);
    loop {
        interval.tick().await;
        // Upgrade only for the duration of one tick so a reset app is released promptly.
        let Some(app) = app.upgrade() else {
            return;
        };
        let scheduler = match cached_scheduler(&app) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(target: TARGET_FLM_FFI, "scheduler unavailable: {err}");
                continue;
            }
        };
        match app
            .tick_unified_scheduled_tasks(&scheduler, now_unix_ms())
            .await
        {
            Ok(fired) if !fired.is_empty() => {
                tracing::info!(target: TARGET_FLM_FFI, ?fired, "unified scheduled tasks fired");
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(target: TARGET_FLM_FFI, "unified scheduler tick failed: {err}");
            }
        }
    }
}

/// Detects which script runners are usable on this host right now.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
pub async fn script_runner_capabilities() -> Result<ScriptRunnerCaps, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        Ok(flm_chat::scripts::script_runner_capabilities(&app))
    })
    .await
}

/// Executes a workspace script and streams typed [`ScriptRunEvent`]s into `sink`.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
pub async fn run_script(
    req: RunScriptRequest,
    sink: StreamSink<ScriptRunEvent>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let mut rx = spawn_script_run((*app).clone(), req);
        while let Some(event) = rx.recv().await {
            if let Err(err) = sink.add(event) {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    "Dart script sink closed before event delivery: {err:?}"
                );
                return Ok(());
            }
        }
        Ok(())
    })
    .await
}

/// Cancels any active workspace script execution (`L80.J.2`).
///
/// Returns `true` if at least one active script run was signalled to cancel.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
pub async fn cancel_script_run() -> Result<bool, ChatError> {
    run_boundary_async(|| async move {
        let _app = get_app()?;
        Ok(flm_chat::scripts::cancel_active_script_runs() > 0)
    })
    .await
}

/// Starts the background scheduler ticker for the active app (idempotent).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or the ledger cannot be opened.
pub async fn start_script_scheduler() -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        scheduler_for(&app).map(|scheduler| {
            tracing::debug!(target: TARGET_FLM_FFI, ?scheduler, "script scheduler started");
        })
    })
    .await
}

const AGENT_SCHEDULED_ROOT_ID: &str = "agent";
const AGENT_INLINE_PYTHON_PATH: &str = "inline_python.py";
const AGENT_PROMPT_PATH_MAX_CHARS: usize = 120;
const PAUSED_BY_USER_STATE_REASON: &str = "Paused by user";

fn parse_script_runner_wire(raw: &str) -> ScriptRunner {
    match raw {
        "system_python" => ScriptRunner::SystemPython,
        "system_shell" => ScriptRunner::SystemShell,
        _ => ScriptRunner::EmbeddedPython,
    }
}

fn orchestrator_timer_to_scheduled_task(
    rec: flm_agent::durable::DurableTimerRecord,
    now_ms: u64,
) -> ScheduledScriptTask {
    let (payload, meta) = flm_agent::ScheduledPayload::decode_wire_prompt(&rec.prompt);
    let raw_label = payload.display_label();
    let label = if raw_label.trim().is_empty() {
        rec.timer_id.clone()
    } else {
        raw_label
    };
    let script = match payload {
        flm_agent::ScheduledPayload::WorkspaceScript { request } => RunScriptRequest {
            root_id: request.root_id,
            rel_path: request.rel_path,
            runner: parse_script_runner_wire(&request.runner),
            args: request.args,
        },
        flm_agent::ScheduledPayload::PythonScript { description, .. } => RunScriptRequest {
            root_id: AGENT_SCHEDULED_ROOT_ID.to_owned(),
            rel_path: description.unwrap_or_else(|| AGENT_INLINE_PYTHON_PATH.to_owned()),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
        flm_agent::ScheduledPayload::AgentWakeupPrompt { prompt } => RunScriptRequest {
            root_id: AGENT_SCHEDULED_ROOT_ID.to_owned(),
            rel_path: prompt.chars().take(AGENT_PROMPT_PATH_MAX_CHARS).collect(),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
    };
    let spec = if let Some(expr) = meta.cron_expr {
        ScheduleSpec::Cron { expr }
    } else if let Some(interval_ms) = rec.repeat_interval_ms {
        ScheduleSpec::DelaySeconds {
            seconds: interval_ms.div_euclid(1_000).max(1),
        }
    } else {
        ScheduleSpec::DelaySeconds {
            seconds: rec
                .fire_at_unix_ms
                .saturating_sub(now_ms)
                .div_euclid(1_000)
                .max(1),
        }
    };
    let state = if meta.enabled {
        match rec.state {
            flm_agent::durable::DurableTimerState::Armed => ScheduledTaskState::Armed,
            flm_agent::durable::DurableTimerState::Fired { fired_at_ms } => {
                ScheduledTaskState::Fired { fired_at_ms }
            }
            flm_agent::durable::DurableTimerState::Disarmed { reason } => {
                ScheduledTaskState::Disarmed { reason }
            }
        }
    } else {
        ScheduledTaskState::Disarmed {
            reason: PAUSED_BY_USER_STATE_REASON.to_owned(),
        }
    };
    ScheduledScriptTask {
        task_id: rec.timer_id,
        label,
        script,
        spec,
        fire_at_unix_ms: rec.fire_at_unix_ms,
        state,
        created_at_ms: now_ms.min(rec.fire_at_unix_ms),
        fired_count: meta.iterations_fired,
        last_run: None,
    }
}

/// Lists every persisted scheduled script task (`sst_*`) alongside agent-scheduled automations (`tmr_*`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or the ledger cannot be opened.
pub async fn list_scheduled_tasks() -> Result<Vec<ScheduledScriptTask>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let mut tasks = scheduler_for(&app)?.list();
        let now_ms = now_unix_ms();
        let mut seen_ids: std::collections::HashSet<String> =
            tasks.iter().map(|t| t.task_id.clone()).collect();
        for rec in app.list_orchestrator_timers() {
            if rec.owner_run_id == flm_chat::scripts::SCHEDULED_SCRIPTS_OWNER_RUN_ID {
                continue;
            }
            if seen_ids.insert(rec.timer_id.clone()) {
                tasks.push(orchestrator_timer_to_scheduled_task(rec, now_ms));
            }
        }
        Ok(tasks)
    })
    .await
}

/// Persistently schedules a workspace script.
///
/// # Errors
/// Returns [`ChatError`] for invalid schedule specifications or ledger write failures.
pub async fn schedule_script_task(
    req: ScheduleScriptRequest,
) -> Result<ScheduledScriptTask, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        scheduler_for(&app)?.schedule(req, now_unix_ms())
    })
    .await
}

/// Disarms an armed scheduled task (`sst_*` or `tmr_*`); returns `false` if it was not armed.
///
/// # Errors
/// Returns [`ChatError`] for an unknown task id or ledger write failures.
pub async fn cancel_scheduled_task(task_id: String) -> Result<bool, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let now_ms = now_unix_ms();
        let scheduler = scheduler_for(&app)?;
        if task_id.starts_with(flm_chat::scripts::SCHEDULED_TASK_ID_PREFIX)
            || scheduler.get(&task_id).is_some()
        {
            return scheduler.cancel(&task_id, now_ms);
        }
        let updated = app.set_orchestrator_timer_enabled_and_persist(&task_id, false, now_ms)?;
        if updated {
            Ok(true)
        } else {
            Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            })
        }
    })
    .await
}

/// Removes a scheduled task (`sst_*` or `tmr_*`) from the ledger.
///
/// # Errors
/// Returns [`ChatError`] for an unknown task id or ledger write failures.
pub async fn remove_scheduled_task(task_id: String) -> Result<ScheduledScriptTask, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let now_ms = now_unix_ms();
        let scheduler = scheduler_for(&app)?;
        if task_id.starts_with(flm_chat::scripts::SCHEDULED_TASK_ID_PREFIX)
            || scheduler.get(&task_id).is_some()
        {
            let removed = scheduler.remove(&task_id, now_ms)?;
            let _orch_removed = app.remove_orchestrator_timer_and_persist(&task_id, now_ms)?;
            return Ok(removed);
        }
        if let Some(rec) = app.remove_orchestrator_timer_and_persist(&task_id, now_ms)? {
            return Ok(orchestrator_timer_to_scheduled_task(rec, now_ms));
        }
        Err(ChatError::InvalidArgument {
            reason: format!("unknown scheduled task '{task_id}'"),
        })
    })
    .await
}

/// Runs the script or automation of a scheduled task (`sst_*` or `tmr_*`) immediately and records the result.
///
/// # Errors
/// Returns [`ChatError`] for an unknown task id or ledger write failures.
pub async fn run_scheduled_task_now(task_id: String) -> Result<ScriptRunSummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let scheduler = scheduler_for(&app)?;
        if task_id.starts_with(flm_chat::scripts::SCHEDULED_TASK_ID_PREFIX)
            || scheduler.get(&task_id).is_some()
        {
            return scheduler.run_now(&app, &task_id).await;
        }
        app.run_orchestrator_timer_now(&task_id, now_unix_ms())
            .await
    })
    .await
}
