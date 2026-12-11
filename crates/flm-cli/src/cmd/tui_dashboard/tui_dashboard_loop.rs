#![forbid(unsafe_code)]
//! Interactive Multi-Pane TUI Dashboard Event Loop & Session Settings Dispatcher (`L131.D.1`).

use std::{fmt::Write as _, io::IsTerminal as _, path::Path};

use flm_agent::{
    SharedWorkspaceContext, delivery_guard::AsyncExecutionContext, tools::schedule::UnixTimestampMs,
};
use flm_common::{Error, Result};
use flm_config::KeyCodeName;

use super::{
    super::{
        state_cmd::resolve_shared_store_dir,
        workspace_cmd::{WorkspaceSubcommand, execute_workspace_command},
    },
    TuiCliArgs, dispatch_repl_parity_slash_command, inspect_subagent_or_task,
    render_tui_dashboard_snapshot,
};
use crate::repl_editor::{CrosstermTerminalIo, TerminalInputEvent, TerminalIo};

/// Active view pane inside the interactive `flm tui` dashboard (`L131.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiActivePane {
    /// Unified overview pane showing subagents, tasks, timers, and telemetry.
    Overview,
    /// Dedicated live subagent list with cursor selection.
    Subagents,
    /// Real-time working-tree diff review pane.
    DiffReview,
    /// Background tasks and scheduled timers pane.
    TasksTimers,
    /// Full-screen subagent/task inspector for the given index.
    SubagentInspector(usize),
}

/// Interactive state machine for the multi-pane `flm tui` terminal loop (`L131.D.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuiLoopState {
    /// Currently focused pane.
    pub active_pane: TuiActivePane,
    /// Selected item index in the active list pane.
    pub selected_index: usize,
    /// Status banner message from the last key action.
    pub status_banner: String,
    /// Whether the user requested to exit the loop.
    pub should_exit: bool,
}

impl Default for TuiLoopState {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiLoopState {
    /// Creates a new interactive TUI loop state starting in the `Overview` pane.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active_pane: TuiActivePane::Overview,
            selected_index: 0,
            status_banner: "Ready — press [s] Subagents, [d] Diff, [t] Tasks/Timers, [Enter] Inspect, [c] Cancel, [p] Pause/Resume, [q] Quit".to_owned(),
            should_exit: false,
        }
    }

    /// Processes a single key event against the live `AsyncExecutionContext` (`L131.D.1`).
    pub fn handle_key(&mut self, key: char, _store_dir: &Path, ctx: &AsyncExecutionContext) {
        let now_ms = UnixTimestampMs::now().as_u64();
        let snap = ctx.refresh_activity_snapshot(now_ms);
        match key {
            's' | 'S' => {
                self.active_pane = TuiActivePane::Subagents;
                self.status_banner = format!(
                    "Switched to Subagents pane ({} active)",
                    snap.subagents.len()
                );
            }
            'd' | 'D' => {
                self.active_pane = TuiActivePane::DiffReview;
                "Switched to Diff Review pane".clone_into(&mut self.status_banner);
            }
            't' | 'T' => {
                self.active_pane = TuiActivePane::TasksTimers;
                self.status_banner = format!(
                    "Switched to Tasks & Timers pane ({} task(s), {} timer(s))",
                    snap.tasks.len(),
                    snap.timers.len()
                );
            }
            'o' | 'O' => {
                self.active_pane = TuiActivePane::Overview;
                "Switched to Overview pane".clone_into(&mut self.status_banner);
            }
            'j' => {
                self.selected_index = self.selected_index.saturating_add(1);
                self.status_banner = format!("Selected item #{}", self.selected_index);
            }
            'k' => {
                self.selected_index = self.selected_index.saturating_sub(1);
                self.status_banner = format!("Selected item #{}", self.selected_index);
            }
            '\n' | '\r' => {
                self.active_pane = TuiActivePane::SubagentInspector(self.selected_index);
                self.status_banner = format!(
                    "Opened Subagent Inspector for item #{}",
                    self.selected_index
                );
            }
            'c' | 'C' => self.handle_cancel_key(&snap, ctx, now_ms),
            'p' | 'P' => self.handle_pause_resume_key(&snap, ctx),
            'q' | 'Q' => {
                if matches!(self.active_pane, TuiActivePane::SubagentInspector(_)) {
                    self.active_pane = TuiActivePane::Subagents;
                    "Returned from Inspector to Subagents pane".clone_into(&mut self.status_banner);
                } else {
                    self.should_exit = true;
                    "Exited TUI dashboard loop".clone_into(&mut self.status_banner);
                }
            }
            other => {
                self.status_banner = format!("Unbound key `{other}`");
            }
        }
    }

    fn handle_cancel_key(
        &mut self,
        snap: &flm_agent::AgentActivitySnapshot,
        ctx: &AsyncExecutionContext,
        now_ms: u64,
    ) {
        match self.active_pane {
            TuiActivePane::TasksTimers => {
                if let Some(task) = snap.tasks.get(self.selected_index) {
                    let cancelled = ctx.runtime.cancel_task(&task.task_id, now_ms);
                    let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                    tracing::trace!(
                        tasks = refreshed.tasks.len(),
                        "refreshed activity snapshot after task cancel"
                    );
                    self.status_banner =
                        format!("Cancelled task `{}` (stopped={cancelled})", task.task_id);
                } else {
                    "No active task at selected index to cancel"
                        .clone_into(&mut self.status_banner);
                }
            }
            TuiActivePane::Subagents | TuiActivePane::SubagentInspector(_) => {
                let idx = match self.active_pane {
                    TuiActivePane::SubagentInspector(i) => i,
                    _ => self.selected_index,
                };
                if let Some(sub) = snap.subagents.get(idx) {
                    let cancelled = ctx.subagent_supervisor.cancel(sub.run_id.as_str());
                    let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                    tracing::trace!(
                        subagents = refreshed.subagents.len(),
                        "refreshed activity snapshot after cancel"
                    );
                    self.status_banner =
                        format!("Cancelled subagent `{}` (stopped={cancelled})", sub.run_id);
                } else {
                    "No active subagent at selected index to cancel"
                        .clone_into(&mut self.status_banner);
                }
            }
            TuiActivePane::Overview | TuiActivePane::DiffReview => {
                if let Some(sub) = snap.subagents.get(self.selected_index) {
                    let cancelled = ctx.subagent_supervisor.cancel(sub.run_id.as_str());
                    let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                    tracing::trace!(
                        subagents = refreshed.subagents.len(),
                        "refreshed activity snapshot after cancel"
                    );
                    self.status_banner =
                        format!("Cancelled subagent `{}` (stopped={cancelled})", sub.run_id);
                } else if let Some(task) = snap.tasks.get(self.selected_index) {
                    let cancelled = ctx.runtime.cancel_task(&task.task_id, now_ms);
                    let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                    tracing::trace!(
                        tasks = refreshed.tasks.len(),
                        "refreshed activity snapshot after task cancel"
                    );
                    self.status_banner =
                        format!("Cancelled task `{}` (stopped={cancelled})", task.task_id);
                } else {
                    "No active subagent or task to cancel".clone_into(&mut self.status_banner);
                }
            }
        }
    }

    fn handle_pause_resume_key(
        &mut self,
        snap: &flm_agent::AgentActivitySnapshot,
        ctx: &AsyncExecutionContext,
    ) {
        if let Some(sub) = snap.subagents.get(self.selected_index) {
            let run_id = sub.run_id.as_str();
            let is_paused = sub.state.to_ascii_lowercase().contains("paused");
            if is_paused {
                let resumed = ctx.subagent_supervisor.resume_run(run_id);
                let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                tracing::trace!(
                    subagents = refreshed.subagents.len(),
                    "refreshed activity snapshot after resume"
                );
                self.status_banner = format!("Resumed subagent `{run_id}` (updated={resumed})");
            } else {
                let paused = ctx.subagent_supervisor.pause_run(run_id);
                let refreshed = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
                tracing::trace!(
                    subagents = refreshed.subagents.len(),
                    "refreshed activity snapshot after pause"
                );
                self.status_banner = format!("Paused subagent `{run_id}` (updated={paused})");
            }
        } else {
            "No active subagent to pause/resume".clone_into(&mut self.status_banner);
        }
    }
}

/// Renders an interactive frame combining the live TUI dashboard with the active pane view (`L131.D.1`).
///
/// # Errors
/// Returns an error if formatting or reading the store fails.
pub fn render_tui_interactive_frame(
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
    state: &TuiLoopState,
) -> Result<String> {
    let mut out = render_tui_dashboard_snapshot(store_dir, ctx)?;
    let now_ms = UnixTimestampMs::now().as_u64();
    let snap = ctx.refresh_activity_snapshot(now_ms);
    writeln!(
        out,
        "Active Pane: {:?} | Selected: #{} | Status: {}",
        state.active_pane, state.selected_index, state.status_banner
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    render_active_pane_section(&mut out, store_dir, ctx, state, &snap)?;
    Ok(out)
}

fn render_active_pane_section(
    out: &mut String,
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
    state: &TuiLoopState,
    snap: &flm_agent::AgentActivitySnapshot,
) -> Result<()> {
    match state.active_pane {
        TuiActivePane::Overview => {
            writeln!(
                out,
                "[Overview Pane] Navigation: [s] Subagents | [d] Diff Review | [t] Tasks & Timers | [Enter] Inspect | [c] Cancel | [p] Pause/Resume | [q] Quit"
            )
            .map_err(|e| Error::Config(e.to_string()))?;
        }
        TuiActivePane::Subagents => {
            writeln!(out, "[Subagents Pane]").map_err(|e| Error::Config(e.to_string()))?;
            if snap.subagents.is_empty() {
                writeln!(out, "  (no active subagents)")
                    .map_err(|e| Error::Config(e.to_string()))?;
            } else {
                for (idx, sub) in snap.subagents.iter().enumerate() {
                    let marker = if idx == state.selected_index {
                        ">"
                    } else {
                        " "
                    };
                    writeln!(
                        out,
                        " {marker} [{idx}] {} ({}) state={} step={} tokens={}",
                        sub.run_id, sub.role, sub.state, sub.step_index, sub.tokens_generated
                    )
                    .map_err(|e| Error::Config(e.to_string()))?;
                }
            }
        }
        TuiActivePane::DiffReview => render_diff_review_pane_section(out, store_dir)?,
        TuiActivePane::TasksTimers => {
            writeln!(out, "[Tasks & Timers Pane]").map_err(|e| Error::Config(e.to_string()))?;
            for (idx, task) in snap.tasks.iter().enumerate() {
                let marker = if idx == state.selected_index {
                    ">"
                } else {
                    " "
                };
                writeln!(
                    out,
                    " {marker} [task #{idx}] {} [{}] state={} {}",
                    task.task_id, task.kind, task.state, task.headline
                )
                .map_err(|e| Error::Config(e.to_string()))?;
            }
            for (idx, timer) in snap.timers.iter().enumerate() {
                writeln!(
                    out,
                    "   [timer #{idx}] {} state={} fire_at={}ms {}",
                    timer.timer_id, timer.state, timer.fire_at_unix_ms, timer.prompt
                )
                .map_err(|e| Error::Config(e.to_string()))?;
            }
        }
        TuiActivePane::SubagentInspector(idx) => {
            writeln!(out, "[Subagent Inspector Pane (#{idx})]")
                .map_err(|e| Error::Config(e.to_string()))?;
            if let Some(sub) = snap.subagents.get(idx).or_else(|| snap.subagents.first()) {
                let details = inspect_subagent_or_task(sub.run_id.as_str(), ctx);
                writeln!(out, "{details}").map_err(|e| Error::Config(e.to_string()))?;
            } else if let Some(task) = snap.tasks.get(idx).or_else(|| snap.tasks.first()) {
                let details = inspect_subagent_or_task(task.task_id.as_str(), ctx);
                writeln!(out, "{details}").map_err(|e| Error::Config(e.to_string()))?;
            } else {
                writeln!(out, "  No active subagent or task at index #{idx}.")
                    .map_err(|e| Error::Config(e.to_string()))?;
            }
        }
    }
    Ok(())
}

fn render_diff_review_pane_section(out: &mut String, store_dir: &Path) -> Result<()> {
    writeln!(out, "[Diff Review Pane]").map_err(|e| Error::Config(e.to_string()))?;
    let cwd = match std::env::current_dir() {
        Ok(dir) => dir,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to resolve current_dir for DiffReview pane");
            store_dir.to_path_buf()
        }
    };
    match flm_agent::WorkspaceContext::new(&cwd) {
        Ok(inner_ws) => {
            let ws_ctx = SharedWorkspaceContext::new(inner_ws);
            let diff_text = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Diff, false)?;
            writeln!(out, "{diff_text}").map_err(|e| Error::Config(e.to_string()))?;
        }
        Err(err) => {
            writeln!(out, "  (workspace context unavailable: {err})")
                .map_err(|e| Error::Config(e.to_string()))?;
        }
    }
    Ok(())
}

/// Drives the interactive `flm tui` state machine through a sequence of keystrokes and returns
/// each rendered frame (`L131.D.1`).
///
/// # Errors
/// Returns an error if rendering any frame fails.
pub fn drive_tui_event_sequence(
    store_dir: &Path,
    ctx: &AsyncExecutionContext,
    keys: &[char],
) -> Result<Vec<String>> {
    let mut state = TuiLoopState::new();
    let mut frames = Vec::with_capacity(keys.len().saturating_add(1));
    frames.push(render_tui_interactive_frame(store_dir, ctx, &state)?);
    for &key in keys {
        state.handle_key(key, store_dir, ctx);
        frames.push(render_tui_interactive_frame(store_dir, ctx, &state)?);
        if state.should_exit {
            break;
        }
    }
    Ok(frames)
}

/// Renders the initial or single-frame TUI dashboard output (`L131.D.1`).
///
/// # Errors
/// Returns an error if rendering fails.
pub fn execute_tui_dashboard(args: &TuiCliArgs, ctx: &AsyncExecutionContext) -> Result<String> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    if args.once {
        render_tui_dashboard_snapshot(&store_dir, ctx)
    } else {
        let state = TuiLoopState::new();
        render_tui_interactive_frame(&store_dir, ctx, &state)
    }
}

#[derive(Debug, serde::Serialize)]
struct TuiDashboardFrameJson<'a> {
    store_dir: String,
    once: bool,
    active_pane: String,
    selected_index: usize,
    status_banner: &'a str,
    task_count: usize,
    subagent_count: usize,
    timer_count: usize,
    rendered_frame: &'a str,
}

fn emit_tui_frame_or_json(
    store_dir: &Path,
    once: bool,
    state: &TuiLoopState,
    ctx: &AsyncExecutionContext,
    frame: &str,
) {
    if crate::output::is_json() {
        let snap = ctx.refresh_activity_snapshot(UnixTimestampMs::now().as_u64());
        crate::out_json!(&TuiDashboardFrameJson {
            store_dir: store_dir.display().to_string(),
            once,
            active_pane: format!("{:?}", state.active_pane),
            selected_index: state.selected_index,
            status_banner: &state.status_banner,
            task_count: snap.tasks.len(),
            subagent_count: snap.subagents.len(),
            timer_count: snap.timers.len(),
            rendered_frame: frame,
        });
    } else {
        crate::out_println!("{frame}");
    }
}

/// Entrypoint invoked by `flm tui` (`L73.G.2`, `L131.D.1`).
///
/// When `--once` is passed (or stdin is not a terminal), renders a single frame and returns.
/// When running interactively on a TTY without `--once`, enters the live key-driven TUI loop.
///
/// # Errors
/// Returns an error if dashboard rendering or terminal I/O fails.
pub fn run_tui_cmd(args: &TuiCliArgs) -> Result<()> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let ctx = AsyncExecutionContext::new("tui_dashboard");
    let mut state = TuiLoopState::new();
    if args.once || !std::io::stdin().is_terminal() || crate::output::is_json() {
        let frame = execute_tui_dashboard(args, &ctx)?;
        emit_tui_frame_or_json(&store_dir, args.once, &state, &ctx, &frame);
        return Ok(());
    }

    let mut term = CrosstermTerminalIo::new_stdio();
    if let Err(err) = term.enter_raw_mode() {
        tracing::debug!(error = %err, "Failed to enter raw mode for TUI loop; rendering single frame");
        let frame = render_tui_interactive_frame(&store_dir, &ctx, &state)?;
        emit_tui_frame_or_json(&store_dir, args.once, &state, &ctx, &frame);
        return Ok(());
    }

    let loop_res = (|| -> Result<()> {
        loop {
            let frame = render_tui_interactive_frame(&store_dir, &ctx, &state)?;
            crate::out_println!("\x1b[2J\x1b[H{frame}");
            if state.should_exit {
                break;
            }
            let event = term.next_event().map_err(Error::Io)?;
            match event {
                TerminalInputEvent::Key(ks) => match ks.code {
                    KeyCodeName::Char(ch) => {
                        if ks.modifiers.ctrl && (ch == 'c' || ch == 'd') {
                            state.should_exit = true;
                        } else {
                            state.handle_key(ch, &store_dir, &ctx);
                        }
                    }
                    KeyCodeName::Enter => state.handle_key('\n', &store_dir, &ctx),
                    KeyCodeName::Down => state.handle_key('j', &store_dir, &ctx),
                    KeyCodeName::Up => state.handle_key('k', &store_dir, &ctx),
                    KeyCodeName::Escape => state.handle_key('q', &store_dir, &ctx),
                    _ => {}
                },
                TerminalInputEvent::Eof => break,
                TerminalInputEvent::BracketedPaste(_) | TerminalInputEvent::AdvanceClockMs(_) => {}
            }
        }
        Ok(())
    })();

    if let Err(err) = term.leave_raw_mode() {
        tracing::debug!(error = %err, "Failed to leave raw mode after TUI loop");
    }
    loop_res
}

async fn load_active_preset(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
) -> Result<flm_chat::Preset> {
    let tree = app
        .get_conversation(conv_id)
        .await
        .map_err(|e| Error::Config(e.to_string()))?;
    let guard = app.presets().read().await;
    Ok(match guard.get(&tree.preset).cloned() {
        Some(p) => p,
        None => flm_chat::Preset::default_assistant(),
    })
}

async fn render_session_settings(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
) -> Result<String> {
    let preset = load_active_preset(app, conv_id).await?;
    let active_model = match preset.model.as_deref() {
        Some(m) if !m.is_empty() => m,
        _ => flm_chat::DEFAULT_MODEL_NAME,
    };
    let models = app.list_model_cards().await;
    let avail: Vec<String> = models
        .into_iter()
        .map(|m| format!("{} ({:?})", m.id, m.residency))
        .collect();
    let avail_str = if avail.is_empty() {
        flm_chat::DEFAULT_MODEL_NAME.to_owned()
    } else {
        avail.join(", ")
    };
    let noise = crate::cmd::tool_tracker::get_session_noise();
    let max_tokens_str = match preset.max_tokens {
        Some(v) => v.to_string(),
        None => "default".to_owned(),
    };
    let max_steps_str = match preset.max_steps {
        Some(v) => v.to_string(),
        None => "default".to_owned(),
    };
    let sys_preview: String = preset.system_prompt.chars().take(80).collect();
    Ok(format!(
        "=== Session & Engine Settings ===\n  \
         model            = {active_model} (available: [{avail_str}])\n  \
         preset           = {} ({})\n  \
         temperature      = {}\n  \
         top_p            = {}\n  \
         max_tokens       = {max_tokens_str}\n  \
         max_steps        = {max_steps_str}\n  \
         thinking_mode    = {:?} (enabled={})\n  \
         enabled_tools    = {} tool(s)\n  \
         tool_noise       = {noise:?}\n  \
         workdir          = {}\n  \
         system_prompt    = \"{sys_preview}...\"\n\n\
         Use `/set <key> <value>` (e.g. `/set model <id>`, `/set temperature 0.2`, `/set top_p 0.9`, `/set max_tokens 8192`, `/set max_steps 32`, `/set thinking on`, `/set mode auto`, `/set noise verbose`, `/set system_prompt <text>`).\n",
        preset.id,
        preset.name,
        preset.temperature,
        preset.top_p,
        preset.thinking_mode,
        preset.thinking_enabled,
        preset.enabled_tools.len(),
        app.workdir().display(),
    ))
}

async fn handle_get_setting_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    key: &str,
) -> Result<String> {
    let trimmed_key = key.trim();
    if trimmed_key.is_empty() {
        return render_session_settings(app, conv_id).await;
    }
    let preset = load_active_preset(app, conv_id).await?;
    match trimmed_key.to_ascii_lowercase().as_str() {
        "model" => {
            let active = match preset.model.as_deref() {
                Some(m) if !m.is_empty() => m,
                _ => flm_chat::DEFAULT_MODEL_NAME,
            };
            Ok(format!("model = {active}"))
        }
        "preset" => Ok(format!("preset = {}", preset.id)),
        "temperature" | "temp" => Ok(format!("temperature = {}", preset.temperature)),
        "top_p" => Ok(format!("top_p = {}", preset.top_p)),
        "max_tokens" => Ok(format!("max_tokens = {:?}", preset.max_tokens)),
        "max_steps" => Ok(format!("max_steps = {:?}", preset.max_steps)),
        "thinking" | "think" | "thinking_mode" => {
            Ok(format!("thinking_mode = {:?}", preset.thinking_mode))
        }
        "noise" | "tool_noise" => Ok(format!(
            "tool_noise = {:?}",
            crate::cmd::tool_tracker::get_session_noise()
        )),
        "system" | "system_prompt" => Ok(format!("system_prompt = {}", preset.system_prompt)),
        "workdir" | "cwd" => Ok(format!("workdir = {}", app.workdir().display())),
        _ => match app.config_service().snapshot() {
            Ok(snap) => match snap.config.get_key_display(trimmed_key) {
                Some(val) => Ok(format!("{trimmed_key} = {val}")),
                None => Ok(format!("Unknown setting key `{trimmed_key}`.")),
            },
            Err(err) => Err(Error::Config(err.to_string())),
        },
    }
}

async fn apply_preset_numeric_setting(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    norm_key: &str,
    val: &str,
) -> Result<Option<String>> {
    match norm_key {
        "temperature" | "temp" | "sampling.temperature" => {
            let parsed = val.parse::<f32>().map_err(|e| {
                Error::Config(format!("invalid temperature `{val}` (expected f32): {e}"))
            })?;
            let mut preset = load_active_preset(app, conv_id).await?;
            preset.temperature = parsed;
            app.presets().write().await.register(preset);
            Ok(Some(format!("Updated temperature = {parsed}")))
        }
        "top_p" | "sampling.top_p" => {
            let parsed = val
                .parse::<f32>()
                .map_err(|e| Error::Config(format!("invalid top_p `{val}` (expected f32): {e}")))?;
            let mut preset = load_active_preset(app, conv_id).await?;
            preset.top_p = parsed;
            app.presets().write().await.register(preset);
            Ok(Some(format!("Updated top_p = {parsed}")))
        }
        "max_tokens" | "sampling.max_tokens" => {
            let parsed = val.parse::<u32>().map_err(|e| {
                Error::Config(format!("invalid max_tokens `{val}` (expected u32): {e}"))
            })?;
            let mut preset = load_active_preset(app, conv_id).await?;
            preset.max_tokens = Some(parsed);
            app.presets().write().await.register(preset);
            Ok(Some(format!("Updated max_tokens = {parsed}")))
        }
        "max_steps" | "agent.max_steps" => {
            let parsed = val.parse::<u32>().map_err(|e| {
                Error::Config(format!("invalid max_steps `{val}` (expected u32): {e}"))
            })?;
            let mut preset = load_active_preset(app, conv_id).await?;
            preset.max_steps = Some(parsed);
            app.presets().write().await.register(preset);
            Ok(Some(format!("Updated max_steps = {parsed}")))
        }
        _ => Ok(None),
    }
}

async fn apply_tool_or_config_patch_setting(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    key: &str,
    norm_key: &str,
    val: &str,
) -> Result<String> {
    if norm_key.starts_with("tool.") {
        let tool_name = match key.trim().strip_prefix("tool.") {
            Some(n) => n,
            None => norm_key,
        };
        let enabled = matches!(
            val.to_ascii_lowercase().as_str(),
            "true" | "on" | "1" | "yes" | "enable" | "enabled"
        );
        let mut preset = load_active_preset(app, conv_id).await?;
        let tn = flm_agent::ToolName::new(tool_name);
        if enabled {
            if !preset.enabled_tools.contains(&tn) {
                preset.enabled_tools.push(tn);
            }
        } else {
            preset.enabled_tools.retain(|t| t != &tn);
        }
        app.presets().write().await.register(preset);
        return Ok(format!("Updated tool `{tool_name}` enabled = {enabled}"));
    }
    let json_val = match serde_json::from_str(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, key = key.trim(), "Config value is not raw JSON; treating as string literal");
            serde_json::Value::String(val.to_owned())
        }
    };
    let patch = flm_config::ConfigPatch::from_key_value(key.trim(), json_val)
        .map_err(|e| Error::Config(e.to_string()))?;
    match app.config_service().apply(patch).await {
        Ok(_) => Ok(format!("Updated config `{}` = `{val}`", key.trim())),
        Err(err) => Err(Error::Config(err.to_string())),
    }
}

async fn handle_set_setting_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    key: &str,
    value: &str,
    ws_ctx: &SharedWorkspaceContext,
) -> Result<String> {
    let norm_key = key.trim().to_ascii_lowercase();
    let val = value.trim();
    if norm_key.is_empty() || val.is_empty() {
        return Ok("Usage: /set <key> <value>".to_owned());
    }
    if let Some(msg) = apply_preset_numeric_setting(app, conv_id, &norm_key, val).await? {
        return Ok(msg);
    }
    match norm_key.as_str() {
        "model" => {
            let outcome = app
                .execute_slash_command(conv_id, &format!("/model {val}"))
                .await
                .map_err(|e| Error::Config(e.to_string()))?;
            Ok(format!(
                "Updated model to `{val}` ({}).",
                outcome.to_display_markdown()
            ))
        }
        "preset" => {
            let outcome = app
                .execute_slash_command(conv_id, &format!("/preset {val}"))
                .await
                .map_err(|e| Error::Config(e.to_string()))?;
            Ok(format!(
                "Updated preset to `{val}` ({}).",
                outcome.to_display_markdown()
            ))
        }
        "thinking" | "think" | "thinking_mode" => {
            let outcome = app
                .execute_slash_command(conv_id, &format!("/think {val}"))
                .await
                .map_err(|e| Error::Config(e.to_string()))?;
            Ok(format!(
                "Updated thinking_mode to `{val}` ({}).",
                outcome.to_display_markdown()
            ))
        }
        "mode" | "execution_mode" => {
            match Box::pin(dispatch_chat_app_slash_command(
                app,
                conv_id,
                &format!("/mode {val}"),
                ws_ctx,
            ))
            .await?
            {
                Some(msg) => Ok(msg),
                None => Ok(format!("Updated mode to `{val}`.")),
            }
        }
        "policy" | "permissions" | "permission_profile" => {
            let outcome = app
                .execute_slash_command(conv_id, &format!("/permissions {val}"))
                .await
                .map_err(|e| Error::Config(e.to_string()))?;
            Ok(format!(
                "Updated permission policy to `{val}` ({}).",
                outcome.to_display_markdown()
            ))
        }
        "noise" | "tool_noise" => {
            let target_noise = if val.eq_ignore_ascii_case("verbose")
                || val.eq_ignore_ascii_case("on")
                || val == "1"
            {
                crate::cmd::tool_tracker::ToolNoiseMode::Verbose
            } else {
                crate::cmd::tool_tracker::ToolNoiseMode::Compact
            };
            crate::cmd::tool_tracker::set_session_noise(target_noise);
            Ok(format!("Updated tool_noise = {target_noise:?}"))
        }
        "system" | "system_prompt" => {
            let mut preset = load_active_preset(app, conv_id).await?;
            preset.system_prompt = val.to_owned();
            app.presets().write().await.register(preset);
            Ok(format!("Updated system_prompt = \"{val}\""))
        }
        "workdir" | "cwd" => execute_workspace_command(
            ws_ctx,
            &WorkspaceSubcommand::Cd {
                path: val.to_owned(),
            },
            false,
        ),
        _ => apply_tool_or_config_patch_setting(app, conv_id, key, &norm_key, val).await,
    }
}

fn strip_slash_word_ignore_case<'a>(input: &'a str, cmd: &str) -> Option<&'a str> {
    let prefix = input.get(..cmd.len())?;
    if !prefix.eq_ignore_ascii_case(cmd) {
        return None;
    }
    let tail = input.get(cmd.len()..)?;
    if tail.is_empty() {
        Some("")
    } else if tail.starts_with(char::is_whitespace) {
        Some(tail.trim())
    } else {
        None
    }
}

async fn handle_mode_slash_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    rest: &str,
) -> Result<String> {
    let arg = rest.to_ascii_lowercase();
    let mapped_cmd = match arg.as_str() {
        "" | "status" => {
            let out = app
                .execute_slash_command(conv_id, "/permissions")
                .await
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(out.to_display_markdown());
        }
        "plan" => "/plan on",
        "standard" | "default" => {
            if let Err(err) = app.execute_slash_command(conv_id, "/plan off").await {
                tracing::debug!(error = %err, "failed to disable plan mode");
            }
            "/permissions standard"
        }
        "auto" | "yolo" => "/permissions auto",
        "readonly" | "read-only" | "read_only" => "/permissions readonly",
        "agent" => "/agent on",
        "chat" => "/agent off",
        other => {
            return Ok(format!(
                "Unknown mode `{other}`. Supported modes: standard, plan, auto (yolo), readonly, agent, chat."
            ));
        }
    };
    let outcome = app
        .execute_slash_command(conv_id, mapped_cmd)
        .await
        .map_err(|e| Error::Config(e.to_string()))?;
    Ok(format!(
        "Mode updated ({mapped_cmd}): {}",
        outcome.to_display_markdown()
    ))
}

async fn handle_steer_slash_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    rest: &str,
) -> String {
    let (first, tail) = match rest.split_once(char::is_whitespace) {
        Some((f, t)) => (f, t.trim()),
        None => (rest, ""),
    };
    if !tail.is_empty()
        && !matches!(
            first,
            "interrupt" | "--interrupt" | "next" | "--next" | "after-tool" | "--after-tool"
        )
        && app.steer_subagent(first, tail)
    {
        return format!("Steered subagent `{first}` with directive: {tail}");
    }
    let (mode, directive) = if let Some(after) = rest.strip_prefix("interrupt ") {
        (flm_chat::SteerMode::Interrupt, after)
    } else if let Some(after) = rest.strip_prefix("next ") {
        (flm_chat::SteerMode::NextTurn, after)
    } else {
        (flm_chat::SteerMode::AfterCurrentTool, rest)
    };
    match app.steer(conv_id.clone(), directive.to_owned(), mode).await {
        Ok(()) => format!("Steer directive applied: {directive}"),
        Err(e) => format!("Failed to steer turn: {e}"),
    }
}

async fn handle_model_slash_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    model_arg: &str,
) -> Result<String> {
    let slash_str = if model_arg.is_empty() {
        "/model".to_owned()
    } else {
        format!("/model {model_arg}")
    };
    let outcome = app
        .execute_slash_command(conv_id, &slash_str)
        .await
        .map_err(|e| Error::Config(e.to_string()))?;
    Ok(match outcome {
        flm_chat::slash_commands::SlashCommandOutcome::ModelSwitched { model_id } => {
            format!("Switched active model to `{model_id}` (status: Ready).")
        }
        flm_chat::slash_commands::SlashCommandOutcome::Message(msg) => msg,
        other => other.to_display_markdown(),
    })
}

/// Dispatches REPL slash commands directly against a live [`flm_chat::ChatApp`].
///
/// Refreshes its unified [`flm_agent::AgentActivitySnapshot`] and routes subagent, task, timer,
/// steering, model selection, and session/config settings commands (`L73.G.2`, `L79.B.2`).
///
/// # Errors
/// Returns an error if command parsing or execution fails.
pub async fn dispatch_chat_app_slash_command(
    app: &flm_chat::ChatApp,
    conv_id: &flm_chat::ConversationId,
    cmd: &str,
    ws_ctx: &SharedWorkspaceContext,
) -> Result<Option<String>> {
    let trimmed = cmd.trim();
    if !trimmed.starts_with('/') {
        return Ok(None);
    }
    let snap = app.refresh_activity_snapshot();
    tracing::trace!(
        subagents = snap.subagents.len(),
        "refreshed activity snapshot for slash command"
    );
    let tools_reg = app.tools();
    let exec_ctx = tools_reg.execution_context();

    if let Some(model_arg) = strip_slash_word_ignore_case(trimmed, "/models")
        .or_else(|| strip_slash_word_ignore_case(trimmed, "/model"))
    {
        return handle_model_slash_command(app, conv_id, model_arg)
            .await
            .map(Some);
    }

    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "/settings" | "/set" | "/config" | "/config show" | "/config list" | "/get"
    ) {
        return render_session_settings(app, conv_id).await.map(Some);
    }

    if let Some(rest) = trimmed
        .strip_prefix("/set ")
        .or_else(|| trimmed.strip_prefix("/settings "))
        .or_else(|| trimmed.strip_prefix("/config set "))
    {
        let (key, val) = match rest.trim().split_once(char::is_whitespace) {
            Some((k, v)) => (k, v.trim()),
            None => (rest.trim(), ""),
        };
        return handle_set_setting_command(app, conv_id, key, val, ws_ctx)
            .await
            .map(Some);
    }

    if let Some(rest) = trimmed
        .strip_prefix("/get ")
        .or_else(|| trimmed.strip_prefix("/config get "))
    {
        return handle_get_setting_command(app, conv_id, rest)
            .await
            .map(Some);
    }

    if let Some(rest) = trimmed.strip_prefix("/steer ") {
        return Ok(Some(handle_steer_slash_command(app, conv_id, rest).await));
    }

    if let Some(rest) = strip_slash_word_ignore_case(trimmed, "/mode") {
        return handle_mode_slash_command(app, conv_id, rest)
            .await
            .map(Some);
    }

    if let Some(arg) = strip_slash_word_ignore_case(trimmed, "/policy") {
        let mapped = if arg.is_empty() {
            "/permissions".to_owned()
        } else {
            format!("/permissions {arg}")
        };
        let outcome = app
            .execute_slash_command(conv_id, &mapped)
            .await
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(format!(
            "Policy updated ({mapped}): {}",
            outcome.to_display_markdown()
        )));
    }

    Box::pin(dispatch_repl_parity_slash_command(
        trimmed,
        app.store_dir(),
        exec_ctx,
        ws_ctx,
    ))
    .await
}
