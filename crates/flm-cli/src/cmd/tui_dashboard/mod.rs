#![forbid(unsafe_code)]
//! Interactive Multi-Pane Terminal Dashboard (`flm tui` / `/dashboard`) & Unified REPL Slash Command
//! Parity Dispatcher (`L73.G.1`, `L73.G.2`).

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use clap::Args;
use flm_agent::{
    HostDeviceBridge, SharedWorkspaceContext, delivery_guard::AsyncExecutionContext,
    tools::schedule::UnixTimestampMs,
};
use flm_chat::scripts::ScriptScheduler;
use flm_common::{Error, Result};

use super::{
    DesktopCliDeviceBridge,
    device_cmd::{DeviceSubcommand, execute_device_command},
    permissions_cmd::{PermissionsSubcommand, execute_permissions_command},
    state_cmd::{CliStateImportPolicy, StateSubcommand, execute_state_command},
    tasks_cmd::{TasksSubcommand, execute_tasks_command_with_store},
    workspace_cmd::{WorkspaceSubcommand, execute_workspace_command},
};

/// CLI arguments for `flm tui` (`L73.G.2`).
#[derive(Args, Debug, Clone)]
pub struct TuiCliArgs {
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
    /// Render a single frame of the multi-pane dashboard and exit immediately.
    #[arg(long)]
    pub once: bool,
}

/// Renders the multi-pane terminal dashboard (`L73.G.2`).
fn render_tui_snapshot_body(
    out: &mut String,
    snap: &flm_agent::AgentActivitySnapshot,
    persisted_scripts: &[flm_chat::scripts::ScheduledScriptTask],
) -> Result<()> {
    writeln!(
        out,
        "│ [Live Subagents & Swarm Tree]                                                │"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    for sub in snap.subagents.iter() {
        let sid = &sub.run_id;
        let role = &sub.role;
        let model = &sub.model_id;
        let state = &sub.state;
        let step = sub.step_index;
        let toks = sub.tokens_generated;
        let tool_part = sub
            .last_tool_call
            .as_deref()
            .map_or_else(String::new, |t| format!(" tool={t}"));
        let preview_part = if sub.live_delta_preview.is_empty() {
            String::new()
        } else {
            format!(" preview=\"{}\"", sub.live_delta_preview)
        };
        writeln!(
            out,
            "│  • {sid} ({role}) [{model}] state={state} step={step} tokens={toks}{tool_part}{preview_part} │"
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    writeln!(
        out,
        "│ [Live Tasks & Python Scripts]                                                │"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    for task in snap.tasks.iter() {
        writeln!(
            out,
            "│  • {} [{}] state={} parent={:?} {} │",
            task.task_id, task.kind, task.state, task.parent_task_id, task.headline
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    writeln!(
        out,
        "│ [Scheduled Timers & Python Cron Jobs]                                        │"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    for tmr in snap.timers.iter() {
        writeln!(
            out,
            "│  • {} state={} fire_at={}ms {} │",
            tmr.timer_id, tmr.state, tmr.fire_at_unix_ms, tmr.prompt
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    for task in persisted_scripts {
        writeln!(
            out,
            "│  • {} label={} state={:?} fire_at={}ms │",
            task.task_id, task.label, task.state, task.fire_at_unix_ms
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    if !snap.goals.is_empty() || !snap.open_questions.is_empty() {
        writeln!(
            out,
            "│ [Active Goals & Open Questions]                                              │"
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        for goal in snap.goals.iter() {
            writeln!(
                out,
                "│  • Goal `{}`: {} (iter {}/{}) │",
                goal.goal_id, goal.statement, goal.iteration_count, goal.max_iterations
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
        for q in snap.open_questions.iter() {
            writeln!(out, "│  • Question `{}`: {} │", q.question_id, q.question)
                .map_err(|e| Error::Config(e.to_string()))?;
        }
    }
    Ok(())
}

/// Combines the conversation stream, live `AgentActivitySnapshot` tree (running
/// Python scripts, child subagents, scheduled tasks), and keybinding legend.
///
/// # Errors
/// Returns an error if reading the store or scheduler fails.
pub fn render_tui_dashboard_snapshot(
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
) -> Result<String> {
    let now_ms = UnixTimestampMs::now().as_u64();
    let snap = ctx.refresh_activity_snapshot(now_ms);
    let scheduler = ScriptScheduler::open(store_dir).map_err(|e| {
        Error::Io(std::io::Error::other(format!(
            "ScriptScheduler::open failed: {e}"
        )))
    })?;
    let persisted_scripts = scheduler.list();
    let bridge = DesktopCliDeviceBridge::new();
    let dev_status = match bridge.probe_device_status() {
        Ok(status) => Some(status),
        Err(err) => {
            tracing::debug!(error = %err, "Device status probe failed in TUI dashboard");
            None
        }
    };
    let mut out = String::with_capacity(1024);
    let store_name = store_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("default");
    let task_count = snap.tasks.len();
    let subagent_count = snap.subagents.len();
    let total_timers = snap.timers.len().saturating_add(persisted_scripts.len());

    writeln!(
        out,
        "┌──────────────────────────────────────────────────────────────────────────────┐"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    // Track L73.G.2
    writeln!(
        out,
        "│ ferrisLM TUI Dashboard — Conversation Stream & Live Activity Tree           │"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    writeln!(
        out,
        "├──────────────────────────────────────┬───────────────────────────────────────┤"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    writeln!(
        out,
        "│ Store: {store_name:<29} │ Tasks: {task_count:<4} Subagents: {subagent_count:<4} Timers: {total_timers:<2}│"
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    if let Some(st) = dev_status {
        let bp_label = st
            .battery_percent
            .map_or_else(|| "AC  ".to_owned(), |bp| format!("{bp:>3}%"));
        let ts = &st.thermal_state;
        let ram_mib = st.available_ram_bytes >> 20;
        let net = st.network_connectivity;
        writeln!(
            out,
            "│ Battery: {bp_label} Thermal: {ts:<13} │ Avail RAM: {ram_mib:>10} MiB Net: {net:?}│"
        )
        .map_err(|e| Error::Config(e.to_string()))?;
    }
    writeln!(
        out,
        "├──────────────────────────────────────┴───────────────────────────────────────┤"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    render_tui_snapshot_body(&mut out, &snap, &persisted_scripts)?;
    out.push_str(
        "├──────────────────────────────────────────────────────────────────────────────┤\n",
    );
    out.push_str(
        "│ Keys: [s] Subagents  [c] Cancel Task  [p] Pause/Enable  [u] Unregister  [q] │\n",
    );
    out.push_str(
        "└──────────────────────────────────────────────────────────────────────────────┘\n",
    );
    Ok(out)
}

fn load_persisted_scheduled_scripts(
    store_dir: &Path,
) -> Vec<flm_chat::scripts::ScheduledScriptTask> {
    match ScriptScheduler::open(store_dir) {
        Ok(sched) => sched.list(),
        Err(err) => {
            tracing::debug!(error = %err, "ScriptScheduler::open failed in load_persisted_scheduled_scripts");
            Vec::new()
        }
    }
}

/// Renders a detailed summary of all ongoing subagents, background tasks, timers, and controls.
///
/// # Errors
/// Returns an error if string formatting fails.
pub fn render_ongoing_activity_overview(
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
) -> Result<String> {
    let now_ms = flm_chat::scripts::now_unix_ms();
    let snap = ctx.refresh_activity_snapshot(now_ms);
    let mut out = String::with_capacity(1024);
    writeln!(
        out,
        "=== Ongoing Agentic Activity ({} subagent(s), {} task(s), {} timer(s)) ===",
        snap.subagents.len(),
        snap.tasks.len(),
        snap.timers.len()
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    writeln!(out, "\n[Subagents]").map_err(|e| Error::Config(e.to_string()))?;
    if snap.subagents.is_empty() {
        writeln!(out, "  (none)").map_err(|e| Error::Config(e.to_string()))?;
    } else {
        for sub in snap.subagents.iter() {
            let notes = ctx
                .subagent_supervisor
                .pending_notes(sub.run_id.as_str())
                .len();
            let tool_info = sub.last_tool_call.as_deref().unwrap_or("none");
            let preview = if sub.live_delta_preview.is_empty() {
                "-"
            } else {
                sub.live_delta_preview.as_str()
            };
            writeln!(
                out,
                "  • {} ({}) [{}] state={} step={} tokens={} last_tool={} queued_notes={} preview={}",
                sub.run_id,
                sub.role,
                sub.model_id,
                sub.state,
                sub.step_index,
                sub.tokens_generated,
                tool_info,
                notes,
                preview
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
    }

    writeln!(out, "\n[Background Tasks & Running Tools]")
        .map_err(|e| Error::Config(e.to_string()))?;
    if snap.tasks.is_empty() {
        writeln!(out, "  (none)").map_err(|e| Error::Config(e.to_string()))?;
    } else {
        for task in snap.tasks.iter() {
            writeln!(
                out,
                "  • {} [{}] state={} {}",
                task.task_id, task.kind, task.state, task.headline
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
    }

    writeln!(out, "\n[Scheduled Timers & Cron Jobs]").map_err(|e| Error::Config(e.to_string()))?;
    let persisted_scripts = load_persisted_scheduled_scripts(store_dir);
    if snap.timers.is_empty() && persisted_scripts.is_empty() {
        writeln!(out, "  (none)").map_err(|e| Error::Config(e.to_string()))?;
    } else {
        for tmr in snap.timers.iter() {
            writeln!(
                out,
                "  • {} state={} fire_at={}ms {}",
                tmr.timer_id, tmr.state, tmr.fire_at_unix_ms, tmr.prompt
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
        for script in &persisted_scripts {
            writeln!(
                out,
                "  • {} label={} state={:?} fire_at={}ms",
                script.task_id, script.label, script.state, script.fire_at_unix_ms
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
    }

    writeln!(
        out,
        "\n[Controls]\n  /subagent inspect <id> | /subagent steer <id> <msg> | /subagent pause <id> | /subagent resume <id> | /subagent stop <id>\n  /stop [id] | /mode <standard|plan|auto|readonly> | /model <name> | /permissions <profile> | /noise"
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok(out)
}

/// Renders detailed subagent or background task inspection state (`L73.G.2`, `L131.D.1`).
#[must_use]
pub fn inspect_subagent_or_task(target_id: &str, ctx: &AsyncExecutionContext) -> String {
    let now_ms = flm_chat::scripts::now_unix_ms();
    if let Some(sub) = ctx.subagent_supervisor.status(target_id, now_ms) {
        let notes = ctx.subagent_supervisor.pending_notes(target_id);
        let log_tail = match ctx.subagent_supervisor.logs(
            target_id,
            flm_agent::tools::schedule::summary::LogWindow::byte_range(0, 4096),
        ) {
            Ok((text, _, _)) if !text.trim().is_empty() => text,
            Ok(_) => sub.latest_tail.clone(),
            Err(err) => {
                tracing::debug!(error = %err, target_id, "subagent log slice fell back to latest_tail");
                sub.latest_tail.clone()
            }
        };
        let notes_list: Vec<&str> = notes.iter().map(|n| n.note.as_str()).collect();
        let last_tool = sub.last_tool_call.as_deref().unwrap_or("none");
        let preview = if sub.live_delta_preview.is_empty() {
            "-"
        } else {
            sub.live_delta_preview.as_str()
        };
        let logs = if log_tail.trim().is_empty() {
            "  (no logs recorded yet)"
        } else {
            log_tail.trim_end()
        };
        return format!(
            "Subagent `{}` ({}):\n  Model: {}\n  State: {}\n  Step: {}\n  Tokens: {}\n  Last Tool: {}\n  Live Preview: {}\n  Queued Steer Notes ({}): {:?}\n  Log Tail:\n{}",
            sub.run_id,
            sub.role,
            sub.model_id,
            sub.state,
            sub.step_index,
            sub.tokens_generated,
            last_tool,
            preview,
            notes.len(),
            notes_list,
            logs
        );
    }
    if let Some(task) = ctx
        .runtime
        .list_tasks()
        .iter()
        .find(|t| t.task_id.as_str() == target_id || t.task_id.as_str().starts_with(target_id))
    {
        let summary = flm_agent::tools::schedule::summary::TaskSummary::from_record(task);
        return format!(
            "Task `{}` [{}]:\n  State: {}\n  Headline: {}\n  Args: {}",
            summary.task_id, summary.kind, summary.state, summary.headline, task.args_json
        );
    }
    format!("No subagent or background task found matching `{target_id}`.")
}

fn dispatch_subagent_grant_command(parts: &[&str], ctx: &AsyncExecutionContext) -> String {
    let Some(target) = parts.get(2).copied() else {
        return "Usage: /subagent grant <subagent_id> <extra_tokens>".to_owned();
    };
    let extra_tokens = match parts.get(3) {
        Some(s) => match s.parse::<u64>() {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, input = s, "Invalid /subagent grant token count; defaulting to 4096");
                4096
            }
        },
        None => 4096,
    };
    let resolved = ctx
        .subagent_supervisor
        .resolve_subagent_key(target)
        .unwrap_or_else(|| target.to_owned());
    let granted = ctx.subagent_supervisor.grant_budget(
        &resolved,
        flm_agent::supervision::RunBudget {
            max_tokens: extra_tokens,
            max_tool_calls: 16,
            max_wall_clock_ms: 60_000,
        },
    );
    let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
    tracing::trace!(
        subagents = snap.subagents.len(),
        "refreshed activity snapshot after grant"
    );
    format!(
        "Granted +{extra_tokens} tokens to subagent `{target}` (supervision_handle_updated={granted})."
    )
}

fn dispatch_subagent_pause_or_resume(
    subcmd: &str,
    parts: &[&str],
    ctx: &AsyncExecutionContext,
) -> String {
    let is_pause = subcmd == "pause";
    let Some(target) = parts.get(2).copied() else {
        return format!("Usage: /subagent {subcmd} <subagent_id>");
    };
    let ok = if is_pause {
        ctx.subagent_supervisor.pause_run(target)
    } else {
        ctx.subagent_supervisor.resume_run(target)
    };
    if ok {
        let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
        tracing::trace!(
            subagents = snap.subagents.len(),
            "refreshed activity snapshot after pause/resume"
        );
        if is_pause {
            format!("Paused subagent `{target}`.")
        } else {
            format!("Resumed subagent `{target}`.")
        }
    } else {
        format!("Unable to {subcmd} subagent `{target}` (not found or already completed).")
    }
}

async fn dispatch_subagent_cli_command(
    parts: &[&str],
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
) -> Result<String> {
    let subcmd = parts.get(1).copied().unwrap_or("list");
    match subcmd {
        "list" | "ls" => render_ongoing_activity_overview(store_dir, ctx),
        "inspect" | "status" | "logs" | "view" => {
            let Some(target) = parts.get(2).copied() else {
                return Ok("Usage: /subagent inspect <subagent_id>".to_owned());
            };
            Ok(inspect_subagent_or_task(target, ctx))
        }
        "steer" | "send" | "msg" => {
            let Some(target) = parts.get(2).copied() else {
                return Ok("Usage: /subagent steer <subagent_id> <directive>".to_owned());
            };
            let directive = parts
                .get(3..)
                .filter(|s| !s.is_empty())
                .map_or_else(String::new, |s| s.join(" "));
            if directive.is_empty() {
                return Ok("Usage: /subagent steer <subagent_id> <directive>".to_owned());
            }
            if ctx.subagent_supervisor.steer_run(target, &directive) {
                let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
                tracing::trace!(
                    subagents = snap.subagents.len(),
                    "refreshed activity snapshot after steer"
                );
                Ok(format!(
                    "Steered subagent `{target}` with directive: {directive}"
                ))
            } else {
                Ok(format!("Unknown subagent `{target}`."))
            }
        }
        "pause" | "resume" => Ok(dispatch_subagent_pause_or_resume(subcmd, parts, ctx)),
        "stop" | "kill" | "cancel" => {
            let Some(target) = parts.get(2).copied() else {
                return Ok("Usage: /subagent stop <subagent_id>".to_owned());
            };
            let sub_stopped = ctx.subagent_supervisor.cancel(target);
            let task_res = Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Cancel {
                    id: target.to_owned(),
                },
                false,
            ))
            .await;
            let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
            tracing::trace!(
                subagents = snap.subagents.len(),
                "refreshed activity snapshot after stop"
            );
            if sub_stopped {
                Ok(format!("Stopped subagent `{target}`."))
            } else {
                task_res
            }
        }
        "grant" => Ok(dispatch_subagent_grant_command(parts, ctx)),
        other => Ok(format!(
            "Unknown /subagent subcommand `{other}`. Supported: list, inspect, steer, send, pause, resume, stop, kill, grant."
        )),
    }
}

async fn dispatch_repl_task_slash_command(
    cmd: &str,
    parts: &[&str],
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
) -> Result<Option<String>> {
    match cmd {
        "/tasks" => Box::pin(execute_tasks_command_with_store(
            ctx,
            Some(store_dir),
            &TasksSubcommand::List,
            false,
        ))
        .await
        .map(Some),
        "/unregister" => {
            let id = parts.get(1).copied().unwrap_or("");
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Unregister { id: id.to_owned() },
                false,
            ))
            .await
            .map(Some)
        }
        "/schedule" => {
            let delay_secs = match parts.get(1) {
                Some(s) => match s.parse::<u64>() {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, input = s, "Delegating non-integer /schedule to ChatApp");
                        return Ok(None);
                    }
                },
                None => 60,
            };
            let prompt = parts
                .get(2..)
                .filter(|s| !s.is_empty())
                .map_or_else(|| "scheduled_wakeup".to_owned(), |s| s.join(" "));
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Schedule {
                    delay_seconds: Some(delay_secs),
                    cron_expr: None,
                    prompt,
                },
                false,
            ))
            .await
            .map(Some)
        }
        "/schedule-py" => {
            let delay_secs = parts
                .get(1)
                .and_then(|s| match s.parse::<u64>() {
                    Ok(v) => Some(v),
                    Err(err) => {
                        tracing::debug!(error = %err, input = s, "Invalid /schedule-py delay_secs; defaulting to 60s");
                        None
                    }
                })
                .unwrap_or(60);
            let code = parts
                .get(2..)
                .filter(|s| !s.is_empty())
                .map_or_else(|| "print('ok')".to_owned(), |s| s.join(" "));
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::SchedulePy {
                    delay_seconds: Some(delay_secs),
                    cron_expr: None,
                    code,
                    label: Some("repl_py_job".to_owned()),
                },
                false,
            ))
            .await
            .map(Some)
        }
        _ => Ok(None),
    }
}

async fn dispatch_repl_state_or_perms_slash_command(
    cmd: &str,
    parts: &[&str],
    store_dir: &Path,
) -> Result<Option<String>> {
    match cmd {
        "/export" => {
            let tail = parts.get(1..).unwrap_or(&[]);
            let has_state_flag = tail.iter().any(|t| t.eq_ignore_ascii_case("--state"));
            let has_flmstate_path = tail.iter().any(|t| {
                Path::new(t)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("flmstate"))
            });
            let is_transcript_export = tail.iter().any(|t| {
                t.eq_ignore_ascii_case("markdown")
                    || t.eq_ignore_ascii_case("md")
                    || t.eq_ignore_ascii_case("json")
                    || Path::new(t).extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("json")
                    })
            });
            if is_transcript_export || (!has_state_flag && !has_flmstate_path) {
                return Ok(None);
            }
            let filtered: Vec<&str> = tail
                .iter()
                .copied()
                .filter(|t| !t.eq_ignore_ascii_case("--state"))
                .collect();
            let (days, out_path) = match (filtered.first(), filtered.get(1)) {
                (Some(d_str), Some(p_str)) => match d_str.parse::<u32>() {
                    Ok(d) => (Some(d), PathBuf::from(*p_str)),
                    Err(err) => {
                        tracing::debug!(error = %err, input = d_str, "First /export argument is not days; using as output path");
                        (None, PathBuf::from(*d_str))
                    }
                },
                (Some(p_str), None) => (None, PathBuf::from(*p_str)),
                _ => (None, PathBuf::from("export.flmstate")),
            };
            Box::pin(execute_state_command(
                store_dir,
                &StateSubcommand::Export {
                    days,
                    no_attachments: false,
                    output: out_path,
                },
                false,
            ))
            .await
            .map(Some)
        }
        "/import" => {
            let file = PathBuf::from(parts.get(1).copied().unwrap_or("export.flmstate"));
            Box::pin(execute_state_command(
                store_dir,
                &StateSubcommand::Import {
                    file,
                    policy: CliStateImportPolicy::Merge,
                },
                false,
            ))
            .await
            .map(Some)
        }
        "/permissions" | "/perms" => {
            let subcmd = match parts.get(1..) {
                None | Some([] | ["list", ..]) => PermissionsSubcommand::List,
                Some(["grant", tool_name, path_prefix, permission, ..]) => {
                    PermissionsSubcommand::Grant {
                        tool_name: (*tool_name).to_owned(),
                        path_prefix: (*path_prefix).to_owned(),
                        permission: (*permission).to_owned(),
                    }
                }
                Some(["revoke", id_or_tool, ..]) => PermissionsSubcommand::Revoke {
                    id_or_tool: (*id_or_tool).to_owned(),
                },
                Some(["clear", ..]) => PermissionsSubcommand::Clear,
                Some(_) => return Ok(None),
            };
            execute_permissions_command(store_dir, &subcmd, false).map(Some)
        }
        _ => Ok(None),
    }
}

async fn dispatch_repl_pause_resume_kill(
    cmd: &str,
    parts: &[&str],
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
) -> Result<Option<String>> {
    match cmd {
        "/pause" if parts.len() > 1 => {
            let Some(target) = parts.get(1).copied() else {
                return Ok(None);
            };
            if ctx.subagent_supervisor.pause_run(target) {
                let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
                tracing::trace!(
                    subagents = snap.subagents.len(),
                    "refreshed activity snapshot after /pause"
                );
                return Ok(Some(format!("Paused subagent `{target}`.")));
            }
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Disable {
                    id: target.to_owned(),
                },
                false,
            ))
            .await
            .map(Some)
        }
        "/resume" if parts.len() > 1 => {
            let Some(target) = parts.get(1).copied() else {
                return Ok(None);
            };
            if ctx.subagent_supervisor.resume_run(target) {
                let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
                tracing::trace!(
                    subagents = snap.subagents.len(),
                    "refreshed activity snapshot after /resume"
                );
                return Ok(Some(format!("Resumed subagent `{target}`.")));
            }
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Enable {
                    id: target.to_owned(),
                },
                false,
            ))
            .await
            .map(Some)
        }
        "/kill" => {
            let Some(target) = parts.get(1).copied() else {
                return Ok(Some("Usage: /kill <subagent_or_task_id>".to_owned()));
            };
            if ctx.subagent_supervisor.cancel(target) {
                let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
                tracing::trace!(
                    subagents = snap.subagents.len(),
                    "refreshed activity snapshot after /kill"
                );
                return Ok(Some(format!("Stopped subagent `{target}`.")));
            }
            Box::pin(execute_tasks_command_with_store(
                ctx,
                Some(store_dir),
                &TasksSubcommand::Cancel {
                    id: target.to_owned(),
                },
                false,
            ))
            .await
            .map(Some)
        }
        _ => Ok(None),
    }
}

/// Dispatches REPL/TUI slash commands (`L73.G.2`).
///
/// Dispatches commands (`/export`, `/import`, `/tasks`, `/schedule`, `/schedule-py`,
/// `/cancel`, `/unregister`, `/permissions`, `/pwd`, `/cd`, `/device`, `/dashboard`,
/// `/subagents`, `/subagent`, `/ongoing`, `/inspect`, `/logs`, `/msg`, `/pause`, `/resume`, `/kill`)
/// against the shared `store_dir`, `AsyncExecutionContext`, and `SharedWorkspaceContext`.
///
/// # Errors
/// Returns an error if the slash command arguments are invalid or execution fails.
pub async fn dispatch_repl_parity_slash_command(
    line: &str,
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
    workspace: &SharedWorkspaceContext,
) -> Result<Option<String>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('/') {
        return Ok(None);
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let cmd = parts.first().copied().unwrap_or("");
    match cmd {
        "/dashboard" | "/tui" => render_tui_dashboard_snapshot(store_dir, ctx).map(Some),
        "/ongoing" | "/subagents" | "/swarm" | "/status" => {
            render_ongoing_activity_overview(store_dir, ctx).map(Some)
        }
        "/subagent" | "/agent-ctl" => {
            Box::pin(dispatch_subagent_cli_command(&parts, store_dir, ctx))
                .await
                .map(Some)
        }
        "/inspect" | "/logs" => {
            let Some(target) = parts.get(1).copied() else {
                return Ok(Some("Usage: /inspect <subagent_or_task_id>".to_owned()));
            };
            Ok(Some(inspect_subagent_or_task(target, ctx)))
        }
        "/msg" => {
            let Some(target) = parts.get(1).copied() else {
                return Ok(Some("Usage: /msg <subagent_id> <message>".to_owned()));
            };
            let directive = parts
                .get(2..)
                .filter(|s| !s.is_empty())
                .map_or_else(String::new, |s| s.join(" "));
            if ctx.subagent_supervisor.steer_run(target, &directive) {
                let snap = ctx.refresh_activity_snapshot(flm_chat::scripts::now_unix_ms());
                tracing::trace!(
                    subagents = snap.subagents.len(),
                    "refreshed activity snapshot after /msg"
                );
                Ok(Some(format!(
                    "Sent message to subagent `{target}`: {directive}"
                )))
            } else {
                Ok(Some(format!("Unknown subagent `{target}`.")))
            }
        }
        "/pause" | "/resume" | "/kill" => {
            dispatch_repl_pause_resume_kill(cmd, &parts, store_dir, ctx).await
        }
        "/pwd" => execute_workspace_command(workspace, &WorkspaceSubcommand::Pwd, false).map(Some),
        "/cd" => {
            let target = parts.get(1).copied().unwrap_or(".");
            execute_workspace_command(
                workspace,
                &WorkspaceSubcommand::Cd {
                    path: target.to_owned(),
                },
                false,
            )
            .map(Some)
        }
        "/device" => {
            let bridge = DesktopCliDeviceBridge::new();
            let sub = if parts.get(1) == Some(&"info") {
                DeviceSubcommand::Info
            } else {
                DeviceSubcommand::Status
            };
            execute_device_command(&bridge, &sub, false).map(Some)
        }
        "/tasks" | "/unregister" | "/schedule" | "/schedule-py" => {
            Box::pin(dispatch_repl_task_slash_command(
                cmd, &parts, store_dir, ctx,
            ))
            .await
        }
        "/export" | "/import" | "/permissions" | "/perms" => {
            Box::pin(dispatch_repl_state_or_perms_slash_command(
                cmd, &parts, store_dir,
            ))
            .await
        }
        _ => Ok(None),
    }
}

mod tui_dashboard_loop;
pub use tui_dashboard_loop::*;
