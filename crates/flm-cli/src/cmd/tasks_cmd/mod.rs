#![forbid(unsafe_code)]
//! `flm tasks` CLI surface (`list` / `status` / `logs --follow` / `cancel` / `wait` / `answer`)
//! over `AgentActivitySnapshot` and `LogRingBuffer` (`L72.E.2`, `L72.E.6`).

mod render_ops;

use clap::{Args, Subcommand};
use flm_agent::{
    delivery_guard::{AsyncExecutionContext, DEFAULT_EXECUTION_CONTEXT_RUN_ID},
    tools::schedule::UnixTimestampMs,
};
use flm_common::{Error, Result};
use render_ops::{
    KIND_SCHEDULED_SCRIPT, TaskCancelReportJson, TaskDisabledReportJson, TaskEnabledReportJson,
    TaskUnregisterReportJson, TasksTickReportJson, execute_answer, execute_cancel, execute_wait,
    not_found_err, render_list, render_logs, render_status,
};

/// Default byte chunk size per incremental `logs --follow` read from `LogRingBuffer`.
pub const DEFAULT_LOG_FOLLOW_CHUNK_BYTES: usize = 16_384;

/// Default poll interval in milliseconds for `flm tasks logs --follow`.
pub const DEFAULT_LOG_FOLLOW_POLL_MS: u64 = 25;

/// CLI arguments for `flm tasks` (`L72.E.2`, `L73.G.2`).
#[derive(Args, Debug, Clone, Default)]
pub struct TasksCliArgs {
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<std::path::PathBuf>,
    /// Subcommand (`list`, `status`, `logs`, `cancel`, `wait`, `answer`, `schedule`, `schedule-py`, `unregister`, `enable`, `disable`; defaults to `list`).
    #[command(subcommand)]
    pub command: Option<TasksSubcommand>,
}

/// Subcommands supported by `flm tasks` (`L72.E.2`, `L72.E.6`, `L73.G.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum TasksSubcommand {
    /// List active and recent background tasks, subagents, timers, goals, open questions, and parked turns.
    List,
    /// Inspect detailed status for a task (`task_*`), subagent (`sub_*`), timer (`tmr_*`), or question (`qst_*`).
    Status {
        /// Handle identifier (`task_*`, `sub_*`, `tmr_*`, `qst_*`, `int_*`, or `goal_*`).
        id: String,
    },
    /// View or incrementally stream (`--follow`) UTF-8 output from a task or subagent's 64 KiB `LogRingBuffer`.
    Logs {
        /// Task (`task_*`) or subagent (`sub_*`) handle identifier.
        id: String,
        /// Stream incremental log tail updates via `next_byte_offset` until completion.
        #[arg(short, long)]
        follow: bool,
        /// Starting byte offset in the monotonic `LogRingBuffer` stream (`default: 0`).
        #[arg(long, default_value_t = 0)]
        offset: u64,
        /// Optional maximum follow iterations before returning (`0` = until task settles).
        #[arg(long, default_value_t = 0)]
        max_polls: usize,
    },
    /// Cancel a running background task (`task_*`), subagent (`sub_*`), or armed timer (`tmr_*`).
    Cancel {
        /// Handle identifier (`task_*`, `sub_*`, `tmr_*`).
        id: String,
    },
    /// Wait for one or more handles (`task_*`, `sub_*`, `tmr_*`, `qst_*`, `int_*`, `evt_*`) to settle.
    Wait {
        /// Handle identifiers to wait on.
        #[arg(required = true)]
        ids: Vec<String>,
        /// Maximum wait timeout in milliseconds (`default: 5000`).
        #[arg(long, default_value_t = 5_000)]
        timeout_ms: u64,
    },
    /// Submit an answer to an open user question (`qst_<hex>`) and wake the parked turn (`L72.E.6`).
    Answer {
        /// Question identifier (`qst_<hex>`).
        question_id: String,
        /// Selected option or free-text answer string.
        response: String,
        /// Mark the question as skipped instead of answered.
        #[arg(long)]
        skip: bool,
    },
    /// Schedule a deferred or recurring agent wakeup prompt (`L73.G.2`).
    Schedule {
        /// One-shot delay in seconds.
        #[arg(long)]
        delay_seconds: Option<u64>,
        /// Recurring 5-field cron expression (`"*/5 * * * *"`).
        #[arg(long)]
        cron_expr: Option<String>,
        /// Wakeup prompt text.
        prompt: String,
    },
    /// Schedule a deferred or recurring `monty` Python script (`L73.G.2`).
    #[command(name = "schedule-py")]
    SchedulePy {
        /// One-shot delay in seconds.
        #[arg(long)]
        delay_seconds: Option<u64>,
        /// Recurring 5-field cron expression (`"*/5 * * * *"`).
        #[arg(long)]
        cron_expr: Option<String>,
        /// Python script code or script path.
        code: String,
        /// Optional human-readable label.
        #[arg(long)]
        label: Option<String>,
    },
    /// Permanently unregister and delete a scheduled task/timer (`L73.G.2`).
    Unregister {
        /// Timer ID (`tmr_*`).
        id: String,
    },
    /// Enable (resume) a paused scheduled timer (`L73.G.2`).
    Enable {
        /// Timer ID (`tmr_*`).
        id: String,
    },
    /// Disable (pause) an armed scheduled timer without deleting it (`L73.G.2`).
    Disable {
        /// Timer ID (`tmr_*`).
        id: String,
    },
    /// Execute a `monty` Python script immediately from a `.py` file path or inline snippet with full `tools.*` access (`L85.C.7`).
    #[command(name = "run-py")]
    RunPy {
        /// Path to a `.py` script file or inline Python source code.
        code_or_path: String,
        /// Optional positional arguments exposed as `inputs["argv"]`.
        #[arg(long = "arg")]
        args: Vec<String>,
        /// Enforce the mobile/background service RAM budget (`RamBudgetClass::BackgroundService`, `<= 256 MiB`).
        #[arg(long)]
        background_service: bool,
    },
    /// Fire all due scheduled `monty` Python jobs in `ScriptScheduler` (`trajectories.redb`) and record their outcomes (`L85.C.7`).
    Tick,
    /// Execute a single two-stage `HEARTBEAT.md` / `.flm/heartbeat.py` proactive check-in tick (`L138.H.1`).
    Heartbeat {
        /// Optional workspace root directory override (defaults to `store_dir` or current working directory).
        #[arg(long)]
        workdir: Option<std::path::PathBuf>,
    },
}

/// Executes `flm tasks` against a shared [`AsyncExecutionContext`] (`L72.E.2`, `L72.E.6`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] when a requested task, subagent, timer, or question ID does not exist.
pub async fn execute_tasks_command(
    ctx: &AsyncExecutionContext,
    command: &TasksSubcommand,
    json_output: bool,
) -> Result<String> {
    execute_tasks_command_with_store(ctx, None, command, json_output).await
}

fn execute_schedule_py_task(
    ctx: &AsyncExecutionContext,
    store_dir: Option<&std::path::Path>,
    command: &TasksSubcommand,
    now_ms: u64,
    json_output: bool,
) -> Result<String> {
    let TasksSubcommand::SchedulePy {
        delay_seconds,
        cron_expr,
        code,
        label,
    } = command
    else {
        return Err(not_found_err("expected SchedulePy subcommand"));
    };
    let lbl = label
        .clone()
        .unwrap_or_else(|| "scheduled_py_job".to_owned());
    let mut args = flm_agent::ScheduleToolArgs::new_delay(delay_seconds.unwrap_or(60), lbl.clone());
    if let Some(c) = cron_expr {
        args.delay_seconds = None;
        args.cron_expr = Some(c.clone());
    }
    args.python_code = Some(code.clone());
    let rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &args, now_ms)
        .map_err(|e| Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)))?;
    if let Some(dir) = store_dir
        && let Ok(sched) = flm_chat::scripts::ScriptScheduler::open(dir)
    {
        let spec = match cron_expr {
            Some(c) => flm_chat::scripts::ScheduleSpec::Cron { expr: c.clone() },
            None => flm_chat::scripts::ScheduleSpec::DelaySeconds {
                seconds: delay_seconds.unwrap_or(60),
            },
        };
        let persisted_id = sched.schedule(
            flm_chat::scripts::ScheduleScriptRequest {
                script: flm_chat::scripts::RunScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: code.clone(),
                    runner: flm_chat::scripts::ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec,
                label: lbl.clone(),
            },
            now_ms,
        );
        tracing::trace!(?persisted_id, "scheduled embedded python script");
    }
    let snap = ctx.refresh_activity_snapshot(now_ms);
    tracing::trace!(
        active_tasks = snap.tasks.len(),
        "refreshed activity snapshot"
    );
    if json_output {
        serde_json::to_string_pretty(&rec).map_err(Error::Json)
    } else {
        Ok(format!("Scheduled Python job {} ('{}')", rec.timer_id, lbl))
    }
}

fn execute_unregister_task(
    ctx: &AsyncExecutionContext,
    store_dir: Option<&std::path::Path>,
    id: &str,
    now_ms: u64,
    json_output: bool,
) -> Result<String> {
    let removed_from_wheel = ctx.timer_wheel.unregister_scheduled_task(id, now_ms);
    let removed_from_store = if let Some(dir) = store_dir {
        match flm_chat::scripts::ScriptScheduler::open(dir) {
            Ok(sched) => match sched.remove(id, now_ms) {
                Ok(_removed) => true,
                Err(err) => {
                    tracing::debug!(error = %err, id, "ScriptScheduler::remove did not find or remove script");
                    false
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, dir = %dir.display(), "Failed opening ScriptScheduler during unregister");
                false
            }
        }
    } else {
        false
    };
    let removed = removed_from_wheel || removed_from_store;
    ctx.refresh_activity_snapshot(now_ms);
    if json_output {
        serde_json::to_string_pretty(&TaskUnregisterReportJson {
            id,
            unregistered: removed,
        })
        .map_err(Error::Json)
    } else {
        Ok(format!("Unregistered '{id}': {removed}"))
    }
}

fn execute_tasks_list_with_store(
    ctx: &AsyncExecutionContext,
    store_dir: Option<&std::path::Path>,
    json_output: bool,
) -> Result<String> {
    use std::fmt::Write as _;
    let scheduled_scripts = if let Some(dir) = store_dir {
        match flm_chat::scripts::ScriptScheduler::open(dir) {
            Ok(sched) => sched.list(),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    dir = %dir.display(),
                    "Failed opening ScriptScheduler during tasks list"
                );
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    if json_output {
        let snap = ctx.activity_snapshot();
        let mut val = serde_json::to_value(&*snap).map_err(Error::Json)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "scheduled_scripts".to_owned(),
                serde_json::to_value(&scheduled_scripts).map_err(Error::Json)?,
            );
        }
        return serde_json::to_string_pretty(&val).map_err(Error::Json);
    }
    let mut base = render_list(ctx, false)?;
    for task in scheduled_scripts {
        let state_dbg = format!("{:?}", task.state);
        writeln!(
            base,
            "{:<22} {:<10} {:<12} {:<18} fire_at={}ms",
            task.task_id, "py_script", state_dbg, task.label, task.fire_at_unix_ms
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    Ok(base)
}

fn execute_tasks_cancel_with_store(
    ctx: &AsyncExecutionContext,
    store_dir: Option<&std::path::Path>,
    id: &str,
    now_ms: u64,
    json_output: bool,
) -> Result<String> {
    if let Some(dir) = store_dir
        && let Ok(sched) = flm_chat::scripts::ScriptScheduler::open(dir)
    {
        match sched.cancel(id, now_ms) {
            Ok(true) => {
                if json_output {
                    return serde_json::to_string_pretty(&TaskCancelReportJson {
                        id,
                        cancelled: true,
                        kind: KIND_SCHEDULED_SCRIPT,
                    })
                    .map_err(Error::Json);
                }
                return Ok(format!("Cancelled scheduled script '{id}'."));
            }
            Ok(false) => {}
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    id,
                    "ScriptScheduler::cancel did not cancel target"
                );
            }
        }
    }
    execute_cancel(ctx, id, now_ms, json_output)
}

async fn execute_tasks_run_py_with_store(
    ctx: &AsyncExecutionContext,
    code_or_path: &str,
    args: &[String],
    background_service: bool,
    json_output: bool,
) -> Result<String> {
    let val = run_monty_python_cli(ctx, code_or_path, args, background_service).await?;
    if json_output {
        serde_json::to_string_pretty(&val).map_err(Error::Json)
    } else {
        let stdout_str = val
            .get("stdout")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let ret_val = match val.get("return_value") {
            Some(v) => v.clone(),
            None => serde_json::Value::Null,
        };
        if stdout_str.is_empty() {
            Ok(format!("return_value: {ret_val}"))
        } else {
            Ok(format!("{stdout_str}return_value: {ret_val}"))
        }
    }
}

async fn execute_tasks_tick_or_heartbeat(
    store_dir: Option<&std::path::Path>,
    command: &TasksSubcommand,
    json_output: bool,
) -> Result<String> {
    match command {
        TasksSubcommand::Tick => {
            let Some(dir) = store_dir else {
                return Err(not_found_err("tick requires a valid store_dir"));
            };
            let executed = Box::pin(run_daemon_scheduled_script_tick(dir)).await?;
            if json_output {
                serde_json::to_string_pretty(&TasksTickReportJson {
                    fired_count: executed.len(),
                    fired_task_ids: &executed,
                })
                .map_err(Error::Json)
            } else {
                Ok(format!(
                    "Ticked scheduler: {} job(s) executed ({:?})",
                    executed.len(),
                    executed
                ))
            }
        }
        TasksSubcommand::Heartbeat { workdir } => {
            let target_dir = workdir
                .clone()
                .or_else(|| store_dir.map(std::path::Path::to_path_buf))
                .unwrap_or_else(|| super::assistant_cmd::resolve_workdir_or_current(None));
            let hb_args = super::assistant_cmd::HeartbeatCliArgs {
                workdir: Some(target_dir.clone()),
                command: Some(super::assistant_cmd::HeartbeatSubcommand::Tick {
                    hour_utc: super::assistant_cmd::DEFAULT_HEARTBEAT_TICK_HOUR_UTC,
                    minute_utc: super::assistant_cmd::DEFAULT_HEARTBEAT_TICK_MINUTE_UTC,
                }),
            };
            let report = super::assistant_cmd::execute_heartbeat_command(&hb_args, &target_dir)?;
            if json_output {
                serde_json::to_string_pretty(&report).map_err(Error::Json)
            } else {
                Ok(report.formatted_output)
            }
        }
        _ => Err(not_found_err("unexpected subcommand")),
    }
}

/// Executes `flm tasks` against `ctx` and an optional shared on-disk `store_dir` (`L73.G.1`, `L73.G.2`).
///
/// # Errors
/// Returns an error if command execution fails or a handle is `NotFound`.
pub async fn execute_tasks_command_with_store(
    ctx: &AsyncExecutionContext,
    store_dir: Option<&std::path::Path>,
    command: &TasksSubcommand,
    json_output: bool,
) -> Result<String> {
    let now_ms = UnixTimestampMs::now().as_u64();
    let snap = ctx.refresh_activity_snapshot(now_ms);
    tracing::trace!(
        active_tasks = snap.tasks.len(),
        "refreshed activity snapshot"
    );

    match command {
        TasksSubcommand::List => execute_tasks_list_with_store(ctx, store_dir, json_output),
        TasksSubcommand::Status { id } => render_status(ctx, id, json_output),
        TasksSubcommand::Logs {
            id,
            follow,
            offset,
            max_polls,
        } => render_logs(ctx, id, *follow, *offset, *max_polls, json_output).await,
        TasksSubcommand::Cancel { id } => {
            execute_tasks_cancel_with_store(ctx, store_dir, id, now_ms, json_output)
        }
        TasksSubcommand::Wait { ids, timeout_ms } => {
            execute_wait(ctx, ids, *timeout_ms, json_output).await
        }
        TasksSubcommand::Answer {
            question_id,
            response,
            skip,
        } => execute_answer(ctx, question_id, response, *skip, now_ms, json_output),
        TasksSubcommand::Schedule {
            delay_seconds,
            cron_expr,
            prompt,
        } => {
            let mut args =
                flm_agent::ScheduleToolArgs::new_delay(delay_seconds.unwrap_or(60), prompt.clone());
            if let Some(c) = cron_expr {
                args.delay_seconds = None;
                args.cron_expr = Some(c.clone());
            }
            let rec = ctx
                .timer_wheel
                .schedule(&ctx.run_id, &args, now_ms)
                .map_err(|e| Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)))?;
            let snap = ctx.refresh_activity_snapshot(now_ms);
            tracing::trace!(
                active_tasks = snap.tasks.len(),
                "refreshed activity snapshot"
            );
            if json_output {
                serde_json::to_string_pretty(&rec).map_err(Error::Json)
            } else {
                Ok(format!("Scheduled timer {} ('{}')", rec.timer_id, prompt))
            }
        }
        TasksSubcommand::SchedulePy { .. } => {
            execute_schedule_py_task(ctx, store_dir, command, now_ms, json_output)
        }
        TasksSubcommand::Unregister { id } => {
            execute_unregister_task(ctx, store_dir, id, now_ms, json_output)
        }
        TasksSubcommand::Enable { id } => {
            let ok = ctx.timer_wheel.set_scheduled_task_enabled(id, true);
            if json_output {
                serde_json::to_string_pretty(&TaskEnabledReportJson { id, enabled: ok })
                    .map_err(Error::Json)
            } else {
                Ok(format!("Enabled '{id}': {ok}"))
            }
        }
        TasksSubcommand::Disable { id } => {
            let ok = ctx.timer_wheel.set_scheduled_task_enabled(id, false);
            if json_output {
                serde_json::to_string_pretty(&TaskDisabledReportJson { id, disabled: ok })
                    .map_err(Error::Json)
            } else {
                Ok(format!("Disabled '{id}': {ok}"))
            }
        }
        TasksSubcommand::RunPy {
            code_or_path,
            args,
            background_service,
        } => {
            execute_tasks_run_py_with_store(
                ctx,
                code_or_path,
                args,
                *background_service,
                json_output,
            )
            .await
        }
        TasksSubcommand::Tick | TasksSubcommand::Heartbeat { .. } => {
            execute_tasks_tick_or_heartbeat(store_dir, command, json_output).await
        }
    }
}

/// Runs a single background daemon tick over both `ScriptScheduler` (`scheduled_scripts`)
/// and `DurableOrchestrator` (`scheduled_tasks`) in `trajectories.redb` (`L109.D.1`).
///
/// # Errors
/// Returns an error if the store directory or `trajectories.redb` cannot be opened.
pub async fn run_daemon_scheduled_script_tick(store_dir: &std::path::Path) -> Result<Vec<String>> {
    let mut cfg = match flm_config::ConfigLoader::new()
        .with_workdir(store_dir)
        .load()
    {
        Ok(loaded) => loaded.config,
        Err(err) => {
            tracing::debug!(store_dir = %store_dir.display(), error = %err, "ConfigLoader failed; using default FlmConfig");
            flm_config::FlmConfig::default()
        }
    };
    for candidate in [
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        store_dir.join(".flm").join(flm_config::CONFIG_FILE_NAME),
        store_dir
            .join(".ferrislm")
            .join(flm_config::CONFIG_FILE_NAME),
    ] {
        if candidate.is_file() {
            match std::fs::read_to_string(&candidate) {
                Ok(raw_toml) => match flm_config::FlmConfig::from_toml(&raw_toml) {
                    Ok(parsed) => {
                        let had_heartbeat_enabled = cfg.heartbeat.enabled;
                        let prev_heartbeat = cfg.heartbeat.clone();
                        cfg = parsed;
                        if had_heartbeat_enabled && !cfg.heartbeat.enabled {
                            cfg.heartbeat = prev_heartbeat;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(path = %candidate.display(), error = %err, "Failed parsing agent.toml candidate");
                    }
                },
                Err(err) => {
                    tracing::debug!(path = %candidate.display(), error = %err, "Failed reading agent.toml candidate");
                }
            }
        }
    }
    let worker = Box::pin(flm_chat::HeadlessBackgroundWorker::open(store_dir, cfg))
        .await
        .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
    if let Err(err) = worker.app().attach_workspace_memory_vault(store_dir) {
        tracing::debug!(store_dir = %store_dir.display(), error = %err, "Skipping workspace memory vault attachment");
    }
    let scheduler = flm_chat::scripts::ScriptScheduler::open(store_dir)
        .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
    let now_ms = UnixTimestampMs::now().as_u64();
    worker
        .app()
        .tick_unified_scheduled_tasks(&scheduler, now_ms)
        .await
        .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))
}

/// Generates an OS service definition for the desktop background daemon (`L109.D.1`).
#[must_use]
pub fn generate_desktop_daemon_service_unit(
    platform: &str,
    binary_path: &std::path::Path,
    store_dir: &std::path::Path,
) -> String {
    let bin = binary_path.display();
    let store = store_dir.display();
    if platform.eq_ignore_ascii_case("macos") || platform.eq_ignore_ascii_case("darwin") {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.ferrislm.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>{bin}</string>
        <string>tasks</string>
        <string>--store-dir</string>
        <string>{store}</string>
        <string>tick</string>
    </array>
    <key>StartInterval</key>
    <integer>30</integer>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
"#
        )
    } else {
        format!(
            r#"[Unit]
Description=ferrisLM Desktop Background Service (flm serve / scheduled script ticker)
After=network.target

[Service]
Type=simple
Environment="FLM_STORE_DIR={store}"
ExecStart={bin} tasks --store-dir {store} tick
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
"#
        )
    }
}

async fn run_monty_python_cli(
    ctx: &AsyncExecutionContext,
    code_or_path: &str,
    args: &[String],
    background_service: bool,
) -> Result<serde_json::Value> {
    let source = if std::path::Path::new(code_or_path).is_file() {
        std::fs::read_to_string(code_or_path).map_err(Error::Io)?
    } else {
        code_or_path.to_owned()
    };
    let reg = flm_agent::ToolRegistry::with_builtins(flm_agent::Policy::default_desktop())
        .with_execution_context(ctx.clone());
    let py_tool = reg
        .get(&flm_agent::ToolName::new(
            flm_agent::tools::TOOL_NAME_PYTHON,
        ))
        .ok_or_else(|| not_found_err("embedded python tool is not registered"))?;
    let mut inputs = std::collections::BTreeMap::new();
    let mut cli_tokens = Vec::with_capacity(args.len().saturating_add(1));
    cli_tokens.push(flm_agent::tools::MemoryValue::Text(code_or_path.to_owned()));
    for a in args {
        cli_tokens.push(flm_agent::tools::MemoryValue::Text(a.clone()));
    }
    inputs.insert(
        "argv".to_owned(),
        flm_agent::tools::MemoryValue::List(cli_tokens),
    );
    if background_service {
        inputs.insert(
            "ram_budget_class".to_owned(),
            flm_agent::tools::MemoryValue::Text(
                flm_agent::RamBudgetClass::BackgroundService
                    .as_str()
                    .to_owned(),
            ),
        );
    }
    let py_args = flm_agent::tools::PythonToolArgs {
        code: source,
        inputs: Some(inputs),
        session: None,
        reset_session: None,
    };
    let raw_args = serde_json::to_value(&py_args).map_err(Error::Json)?;
    py_tool
        .execute(&raw_args)
        .await
        .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))
}

/// Entrypoint invoked by the `flm` CLI binary for `flm tasks`.
///
/// # Errors
/// Returns an error if command execution fails or a handle is `NotFound`.
pub async fn run_tasks_cmd(args: TasksCliArgs, json_output: bool) -> Result<()> {
    let ctx = AsyncExecutionContext::new(DEFAULT_EXECUTION_CONTEXT_RUN_ID);
    let store_dir = super::state_cmd::resolve_shared_store_dir(args.store_dir.as_deref());
    let effective_cmd = args.command.unwrap_or(TasksSubcommand::List);
    let rendered = Box::pin(execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &effective_cmd,
        json_output,
    ))
    .await?;
    if !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{}", rendered.trim_end_matches('\n')));
    }
    Ok(())
}
