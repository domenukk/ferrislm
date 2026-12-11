//! Shared interactive turn loop for `flm chat` and `flm agent`.
//!
//! Renders [`flm_chat::events::ChatEvent`]s as terminal text, routes [`flm_chat::events::ChatEvent::ApprovalRequest`] through the
//! terminal approval prompt (reading the answer off the blocking pool, never on the async
//! runtime), and races the event stream against a user interrupt: the first Ctrl-C stops the
//! active turn, the second requests session exit.

use std::{
    fmt::Write as _,
    future::Future,
    io::{self, Write},
    pin::Pin,
};

use flm_agent::Permission;
use flm_chat::{
    ApprovalDecision, ChatApp, ChatError, ChatEvent, ConversationId, TurnId, TurnStream,
};

use crate::{
    cmd::agent::render_approval_prompt,
    terminal_markdown::{BrailleSpinner, TerminalMarkdownStreamer},
};

/// Notice printed when the first interrupt stops the running turn.
pub const CTRL_C_STOP_NOTICE: &str =
    "\n\x1b[33m[Ctrl-C] Stopping the current turn; press Ctrl-C again to exit.\x1b[0m";
/// Notice printed when a second interrupt requests session exit.
pub const CTRL_C_EXIT_NOTICE: &str = "\n\x1b[33m[Ctrl-C] Exiting.\x1b[0m";
/// Maximum characters of tool arguments / results shown in a collapsed one-liner.
pub const TOOL_LINE_PREVIEW_CHARS: usize = 160;
const TOOL_LINE_ELLIPSIS: &str = "…";
const ANSI_DIM: &str = "\x1b[90m";
const ANSI_RED: &str = "\x1b[31m";
const ANSI_RESET: &str = "\x1b[0m";

pub use crate::cmd::tool_tracker::*;

/// Boxed future yielding one line of user input (`None` on EOF or read failure).
pub type InputLineFuture = Pin<Box<dyn Future<Output = Option<String>> + Send>>;

/// Source of approval answers; the terminal implementation is [`read_stdin_line`].
pub type InputLineReader = fn() -> InputLineFuture;

/// Reads one line from stdin on the blocking pool so the async runtime is never blocked.
pub fn read_stdin_line() -> InputLineFuture {
    Box::pin(async {
        let joined = tokio::task::spawn_blocking(|| {
            let mut line = String::new();
            match io::stdin().read_line(&mut line) {
                // spawn_blocking
                Ok(0) => None,
                Ok(_) => Some(line),
                Err(err) => {
                    tracing::warn!("failed reading approval response from stdin: {err}");
                    None
                }
            }
        })
        .await;
        match joined {
            Ok(line) => line,
            Err(err) => {
                tracing::warn!("stdin reader task failed: {err}");
                None
            }
        }
    })
}

const STDIN_CHANNEL_CAPACITY: usize = 32;
/// Maximum interval in seconds between two Ctrl-C presses to trigger immediate session exit (`CLI-3`).
pub const DOUBLE_CTRL_C_WINDOW_SECS: u64 = 2;
const CMD_STEER_PREFIX: &str = "/steer ";
const CMD_QUEUE_PREFIX: &str = "/queue ";
const CMD_TERM_PREFIX: &str = "/term ";
const CMD_ATTACH_PREFIX: &str = "/attach ";
const CMD_FOLD_PREFIX: &str = "/fold";
const CMD_UNFOLD_PREFIX: &str = "/unfold";
const CMD_ARTIFACTS: &str = "/artifacts";
const CMD_SCRIPTS: &str = "/scripts";
const CMD_FILES: &str = "/files";
const CMD_NOISE: &str = "/noise";
const CMD_PAUSE: &str = "/pause";
const CMD_RESUME: &str = "/resume";
const CMD_STEP: &str = "/step";
const CMD_STOP: &str = "/stop";
const FOLD_TARGET_ALL: &str = "all";
const PHASE_DECODING_TOKENS: &str = "decoding_tokens";
const PHASE_COMPLETED: &str = "completed";
const ANSWER_SKIP: &str = "skip";

/// Spawns a dedicated `tokio::task::spawn_blocking` stdin line reader pushing lines into an `mpsc::Sender<String>` (`L75.F.1`).
#[must_use]
pub fn spawn_stdin_reader() -> tokio::sync::mpsc::Receiver<String> {
    let (tx, rx) = tokio::sync::mpsc::channel(STDIN_CHANNEL_CAPACITY);
    drop(tokio::task::spawn_blocking(move || {
        let stdin = io::stdin();
        loop {
            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) => break,
                Err(err) => {
                    tracing::debug!(error = %err, "stdin read_line failed in turn_driver; stopping reader loop");
                    break;
                }
                Ok(_) => {
                    if tx.blocking_send(line).is_err() {
                        break;
                    }
                }
            }
        }
    }));
    rx
}

/// Scope of Ctrl-C cancellation in `flm chat` / `flm agent` (`L75.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelScope {
    /// Cancels only the currently running tool call (`Cancel(CancelScope::ToolCall { call_id })`).
    ToolCall {
        /// Tool call identifier being cancelled.
        call_id: flm_agent::ToolCallId,
    },
    /// Cancels the active streaming turn (`Cancel(CancelScope::Turn)`).
    Turn,
}

/// Control messages emitted by the interactive CLI turn loop (`L75.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliControlMessage {
    /// Cooperative cancellation (`Cancel(CancelScope::ToolCall { call_id })` vs `Cancel(CancelScope::Turn)`).
    Cancel(CancelScope),
    /// Interactive approval decision (`TurnControl::ResolveApproval { approval_id, decision }`).
    ResolveApproval {
        /// Approval request identifier.
        approval_id: flm_chat::ApprovalId,
        /// Resolved approval decision.
        decision: ApprovalDecision,
    },
    /// Mid-turn `/steer <msg>` guidance.
    Steer {
        /// Steering guidance text.
        message: String,
    },
    /// Mid-turn `/queue <msg>` next-turn enqueue.
    Queue {
        /// Queued user message text.
        message: String,
    },
    /// Mid-turn `/term <id>` terminal inspection.
    Term {
        /// Terminal session identifier.
        id: String,
    },
    /// Mid-turn `/attach <id>` background handle attachment.
    Attach {
        /// Background handle identifier.
        id: String,
    },
    /// Fold a completed terminal step or all steps (`/fold <id|all>`).
    FoldStep {
        /// Target step identifier or `"all"`.
        target: String,
    },
    /// Unfold a terminal step to inspect full args/output (`/unfold <id|all>`).
    UnfoldStep {
        /// Target step identifier or `"all"`.
        target: String,
    },
    /// Print the run artifacts summary (`/artifacts`).
    ShowArtifacts,
    /// Print the executed scripts table (`/scripts`).
    ShowScripts,
    /// Print the explored and edited files list (`/files`).
    ShowFiles,
    /// Toggle ongoing tool noise mode (`/noise`).
    ToggleNoise,
    /// Pause the active turn at the next boundary (`/pause`).
    Pause,
    /// Resume/step a paused turn (`/resume` or `/step`).
    Resume,
}

fn parse_stdin_control_line(
    trimmed: &str,
    pending_approval: &mut Option<flm_chat::ApprovalId>,
    outcome: &mut TurnDriveOutcome,
) -> Option<CliControlMessage> {
    if let Some(approval_id) = pending_approval.take() {
        let choice = crate::cmd::agent::parse_terminal_approval_decision(trimmed);
        return Some(CliControlMessage::ResolveApproval {
            approval_id,
            decision: choice.into(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_STEER_PREFIX) {
        return Some(CliControlMessage::Steer {
            message: rest.trim().to_owned(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_QUEUE_PREFIX) {
        return Some(CliControlMessage::Queue {
            message: rest.trim().to_owned(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_TERM_PREFIX) {
        return Some(CliControlMessage::Term {
            id: rest.trim().to_owned(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_ATTACH_PREFIX) {
        return Some(CliControlMessage::Attach {
            id: rest.trim().to_owned(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_FOLD_PREFIX)
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        let target = rest.trim();
        let target = if target.is_empty() {
            FOLD_TARGET_ALL
        } else {
            target
        };
        return Some(CliControlMessage::FoldStep {
            target: target.to_owned(),
        });
    }
    if let Some(rest) = trimmed.strip_prefix(CMD_UNFOLD_PREFIX)
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        let target = rest.trim();
        let target = if target.is_empty() {
            FOLD_TARGET_ALL
        } else {
            target
        };
        return Some(CliControlMessage::UnfoldStep {
            target: target.to_owned(),
        });
    }
    match trimmed {
        CMD_ARTIFACTS => Some(CliControlMessage::ShowArtifacts),
        CMD_SCRIPTS => Some(CliControlMessage::ShowScripts),
        CMD_FILES => Some(CliControlMessage::ShowFiles),
        CMD_NOISE => Some(CliControlMessage::ToggleNoise),
        CMD_PAUSE => Some(CliControlMessage::Pause),
        CMD_RESUME | CMD_STEP => Some(CliControlMessage::Resume),
        CMD_STOP => {
            *outcome = TurnDriveOutcome::Stopped;
            Some(CliControlMessage::Cancel(CancelScope::Turn))
        }
        _ => None,
    }
}

fn record_control_loop_chat_event(
    ev: ChatEvent,
    active_tool_call: &mut Option<flm_agent::ToolCallId>,
    pending_approval: &mut Option<flm_chat::ApprovalId>,
    rendered_prompts: &mut Vec<String>,
) -> bool {
    match ev {
        ChatEvent::ToolCall { id, .. } => {
            *active_tool_call = Some(id);
            false
        }
        ChatEvent::ToolResult { .. } => {
            *active_tool_call = None;
            false
        }
        ChatEvent::ApprovalRequest {
            id,
            tool,
            args,
            permission,
            ..
        } => {
            let prompt = format!(
                "{}\n[y]es / [n]o / [a]lways: ",
                render_approval_prompt(tool.as_str(), &permission, &args.to_string())
            );
            rendered_prompts.push(prompt);
            *pending_approval = Some(id);
            false
        }
        ChatEvent::ApprovalWithdrawn { id, .. } if pending_approval.as_ref() == Some(&id) => {
            *pending_approval = None;
            false
        }
        ChatEvent::Done { .. } | ChatEvent::Error(_) => true,
        _ => false,
    }
}

/// Drives the non-blocking CLI turn control loop (`L75.F.1`).
///
/// Selects across:
/// - `stdin_rx` (`mpsc::Receiver<String>` from `spawn_blocking`),
/// - `ctrl_c_rx` (interrupt signal stream), and
/// - `event_rx` (`ChatEvent` stream).
///
/// Enforces:
/// - Ctrl-C while a tool call is running sends `CliControlMessage::Cancel(CancelScope::ToolCall { call_id })`.
/// - Ctrl-C while streaming tokens sends `CliControlMessage::Cancel(CancelScope::Turn)`.
/// - A second Ctrl-C within `2 s` returns `TurnDriveOutcome::ExitRequested`.
/// - Inline `ChatEvent::ApprovalRequest` prompts (`[y]es / [n]o / [a]lways:`) resolve via `ResolveApproval`.
/// - Mid-turn `/steer <msg>`, `/queue <msg>`, `/term <id>`, and `/attach <id>` emit their respective control messages.
pub async fn drive_interactive_turn_control(
    mut event_rx: tokio::sync::mpsc::Receiver<ChatEvent>,
    mut stdin_rx: tokio::sync::mpsc::Receiver<String>,
    mut ctrl_c_rx: tokio::sync::mpsc::Receiver<()>,
    control_tx: tokio::sync::mpsc::Sender<CliControlMessage>,
) -> (TurnDriveOutcome, Vec<String>) {
    let mut active_tool_call: Option<flm_agent::ToolCallId> = None;
    let mut pending_approval: Option<flm_chat::ApprovalId> = None;
    let mut last_ctrl_c_at: Option<std::time::Instant> = None;
    let mut outcome = TurnDriveOutcome::Completed;
    let mut rendered_prompts = Vec::new();
    let mut ctrl_c_closed = false;
    let mut stdin_closed = false;

    loop {
        tokio::select! {
            biased;
            sig = ctrl_c_rx.recv(), if !ctrl_c_closed => {
                let Some(()) = sig else {
                    ctrl_c_closed = true;
                    continue;
                };
                let now = std::time::Instant::now();
                let window = std::time::Duration::from_secs(DOUBLE_CTRL_C_WINDOW_SECS);
                if last_ctrl_c_at.is_some_and(|prev| now.duration_since(prev) <= window) {
                    return (TurnDriveOutcome::ExitRequested, rendered_prompts);
                }
                last_ctrl_c_at = Some(now);
                let scope = if let Some(call_id) = active_tool_call.take() {
                    CancelScope::ToolCall { call_id }
                } else {
                    outcome = TurnDriveOutcome::Stopped;
                    CancelScope::Turn
                };
                if control_tx.send(CliControlMessage::Cancel(scope)).await.is_err() {
                    break;
                }
            }
            line_opt = stdin_rx.recv(), if !stdin_closed => {
                let Some(raw_line) = line_opt else {
                    stdin_closed = true;
                    continue;
                };
                if let Some(ctrl_msg) = parse_stdin_control_line(
                    raw_line.trim(),
                    &mut pending_approval,
                    &mut outcome,
                ) && control_tx.send(ctrl_msg).await.is_err()
                {
                    break;
                }
            }
            ev_opt = event_rx.recv() => {
                let Some(ev) = ev_opt else {
                    break;
                };
                if record_control_loop_chat_event(
                    ev,
                    &mut active_tool_call,
                    &mut pending_approval,
                    &mut rendered_prompts,
                ) {
                    break;
                }
            }
        }
    }
    (outcome, rendered_prompts)
}

/// Dispatches a [`CliControlMessage`] to the target [`ChatApp`] and conversation (`L80.B.4`).
///
/// # Errors
/// Returns [`ChatError`] if dispatch fails.
pub async fn apply_cli_control(
    app: &ChatApp,
    conv_id: &ConversationId,
    turn_id: Option<&TurnId>,
    msg: CliControlMessage,
) -> Result<(), ChatError> {
    match msg {
        CliControlMessage::Cancel(CancelScope::Turn) => {
            if let Some(turn) = turn_id {
                app.stop(turn.clone()).await?;
            }
        }
        CliControlMessage::Cancel(CancelScope::ToolCall { call_id }) => {
            app.cancel_tool_call(conv_id.clone(), call_id).await?;
        }
        CliControlMessage::Steer { message } => {
            app.steer(
                conv_id.clone(),
                message,
                flm_chat::SteerMode::AfterCurrentTool,
            )
            .await?;
        }
        CliControlMessage::Queue { message } => {
            let item = flm_chat::QueuedMessageItem::next_turn(message, Vec::new());
            let queued_idx = app.queue_message(conv_id.clone(), item).await?;
            tracing::debug!(queued_idx, "queued follow-up message from CLI control");
        }
        CliControlMessage::ResolveApproval {
            approval_id,
            decision,
        } => {
            app.respond_to_approval(approval_id, decision).await?;
        }
        CliControlMessage::Pause => {
            if let Some(turn) = turn_id {
                app.pause_turn(turn.clone()).await?;
            }
        }
        CliControlMessage::Resume => {
            if let Some(turn) = turn_id {
                app.step_turn(turn.clone(), None).await?;
            }
        }
        CliControlMessage::Term { .. }
        | CliControlMessage::Attach { .. }
        | CliControlMessage::FoldStep { .. }
        | CliControlMessage::UnfoldStep { .. }
        | CliControlMessage::ShowArtifacts
        | CliControlMessage::ShowScripts
        | CliControlMessage::ShowFiles
        | CliControlMessage::ToggleNoise => {}
    }
    Ok(())
}

/// Resolves on the next Ctrl-C. A failed signal registration is logged and the future never
/// resolves, so the turn simply runs to completion.
pub async fn ctrl_c_interrupt() {
    if let Err(err) = tokio::signal::ctrl_c().await {
        tracing::warn!("failed to listen for Ctrl-C: {err}");
        std::future::pending::<()>().await;
    }
}

/// How an interactive turn loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnDriveOutcome {
    /// The stream ended without any interrupt.
    Completed,
    /// One interrupt stopped the turn; the stream was drained to its end.
    Stopped,
    /// A second interrupt arrived: the caller should end the session.
    ExitRequested,
}

/// Terminal rendering flavour of the event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderStyle {
    /// `flm chat`: plain assistant text with collapsed tool one-liners.
    Chat,
    /// `flm agent`: tool execution banners.
    Agent,
}

fn truncate_for_line(text: &str) -> String {
    let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= TOOL_LINE_PREVIEW_CHARS {
        compact
    } else {
        let head: String = compact.chars().take(TOOL_LINE_PREVIEW_CHARS).collect();
        format!("{head}{TOOL_LINE_ELLIPSIS}")
    }
}

/// Formats one event as terminal text; `None` for events that render nothing.
///
/// Text for [`ChatEvent::Delta`] / [`ChatEvent::Reasoning`] is returned without a trailing
/// newline; every other rendered event is a complete line.
#[must_use]
pub fn render_event_text(event: &ChatEvent, style: RenderStyle) -> Option<String> {
    match event {
        ChatEvent::Delta { text } => Some(text.clone()),
        ChatEvent::Reasoning { text } => Some(format!("{ANSI_DIM}{text}{ANSI_RESET}")),
        ChatEvent::ToolCall {
            id,
            name,
            args_delta,
        } => {
            let spinner = BrailleSpinner::new();
            let preview = Some(truncate_for_line(args_delta));
            let step_badge = match style {
                RenderStyle::Chat => String::new(),
                RenderStyle::Agent => format!("[▾ step {}] ", id.as_str()),
            };
            Some(format!(
                "\n{step_badge}{}",
                spinner.render_tool_call(name.as_str(), preview.as_deref())
            ))
        }
        ChatEvent::ToolResult {
            id,
            ok,
            preview,
            duration,
            ..
        } => {
            let formatted_preview = truncate_for_line(preview);
            let dur = Some(*duration);
            let fold_hint = match style {
                RenderStyle::Chat => String::new(),
                RenderStyle::Agent => format!(
                    " {ANSI_DIM}[▸ folded {} · /unfold]{ANSI_RESET}",
                    id.as_str()
                ),
            };
            Some(format!(
                "{}{fold_hint}",
                BrailleSpinner::new().render_tool_result(*ok, "", dur, &formatted_preview)
            ))
        }
        ChatEvent::ApprovalRequest {
            tool,
            args,
            permission,
            ..
        } => Some(render_approval_prompt(
            tool.as_str(),
            permission,
            &args.to_string(),
        )),
        event @ ChatEvent::ContextCompacted { .. } => event.format_cli_compaction_box(),
        ChatEvent::UserNotice(notice) => Some(format!(
            "\n[{}] {}",
            notice.severity.as_str().to_ascii_uppercase(),
            notice.formatted_badge_title()
        )),
        ChatEvent::UserQuestionRequested {
            question,
            options,
            questions,
            ..
        } => {
            let mut rendered = if questions.len() > 1 {
                format!("\n❓ Question (1 of {}): {question}", questions.len())
            } else {
                format!("\n❓ Question: {question}")
            };
            for (idx, opt) in options.iter().enumerate() {
                if let Err(err) = write!(rendered, "\n  [{}] {opt}", idx.saturating_add(1)) {
                    tracing::warn!(error = %err, "failed formatting user question option");
                }
            }
            rendered.push_str("\nAnswer (number, text, or 'skip'): ");
            Some(rendered)
        }
        ChatEvent::ToolStream {
            event: flm_agent::ToolStreamEvent::Progress { message, .. },
            ..
        } => Some(format!("{ANSI_DIM}  ↳ {message}{ANSI_RESET}")),
        ChatEvent::LivePhaseChanged(snap) => {
            if snap.is_degraded_or_retrying {
                Some(format!("\n\x1b[33m{}\x1b[0m", snap.format_cli_line()))
            } else if style == RenderStyle::Agent
                && snap.phase_kind != PHASE_DECODING_TOKENS
                && snap.phase_kind != PHASE_COMPLETED
            {
                Some(format!("{ANSI_DIM}{}{ANSI_RESET}", snap.format_cli_line()))
            } else {
                None
            }
        }
        ChatEvent::Error(err) => Some(match style {
            RenderStyle::Chat => format!("\nError: {err}"),
            RenderStyle::Agent => format!("\n{ANSI_RED}Error: {err}{ANSI_RESET}"),
        }),
        _ => None,
    }
}

fn print_rendered(event: &ChatEvent, text: &str) {
    match event {
        ChatEvent::Delta { .. } | ChatEvent::Reasoning { .. } => {
            crate::out_print!("{text}");
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout: {e}");
            }
        }
        ChatEvent::ApprovalRequest { .. } | ChatEvent::UserQuestionRequested { .. } => {
            crate::out_print!("{text}");
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout: {e}");
            }
        }
        _ => {
            crate::out_println!("{text}");
        }
    }
}

/// Drives one interactive turn for `flm chat` / `flm agent`.
#[derive(Debug, Clone, Copy)]
pub struct TurnDriver<'a> {
    /// Application the turn belongs to (used for `stop` and approval responses).
    pub app: &'a ChatApp,
    /// Terminal rendering flavour.
    pub style: RenderStyle,
    /// Reader for approval answers; [`read_stdin_line`] in production.
    pub read_input_line: InputLineReader,
    /// Presentation noise mode for tool calls.
    pub noise_mode: ToolNoiseMode,
}

impl TurnDriver<'_> {
    /// Answers an approval request after prompting on the terminal.
    async fn answer_approval(
        &self,
        id: flm_chat::ApprovalId,
        tool: &flm_chat::ToolName,
        permission: Permission,
    ) {
        let decision: ApprovalDecision = match (self.read_input_line)().await {
            Some(line) => {
                let choice = crate::cmd::agent::parse_terminal_approval_decision(&line);
                choice.into()
            }
            None => ApprovalDecision::Deny,
        };
        tracing::debug!(tool = %tool, permission = %permission, ?decision, "approval answered");
        if let Err(err) = self.app.respond_to_approval(id, decision).await {
            tracing::warn!("failed to send approval response: {err}");
        }
    }

    /// Answers an interactive `ask_question` request (`UserQuestionRequested`) from the terminal.
    async fn answer_user_question(&self, question_id: String, options: &[String]) {
        let raw_line = (self.read_input_line)().await.unwrap_or_else(String::new);
        let trimmed = raw_line.trim();
        let skipped = trimmed.is_empty() || trimmed.eq_ignore_ascii_case(ANSWER_SKIP);
        let (selected_options, write_in_text) = if skipped {
            (Vec::new(), None)
        } else {
            match trimmed.parse::<usize>() {
                Ok(one_based_idx)
                    if one_based_idx >= 1
                        && let Some(chosen) = options.get(one_based_idx - 1) =>
                {
                    (vec![chosen.clone()], None)
                }
                Ok(out_of_bounds) => {
                    tracing::debug!(
                        out_of_bounds,
                        "option index out of bounds, treating as write-in text"
                    );
                    (vec![trimmed.to_owned()], Some(trimmed.to_owned()))
                }
                Err(err) => {
                    tracing::trace!(error = %err, "treating answer as write-in text");
                    (vec![trimmed.to_owned()], Some(trimmed.to_owned()))
                }
            }
        };
        let answer = flm_agent::UserQuestionAnswer {
            question_id,
            selected_options,
            write_in_text,
            skipped,
            per_question_answers: Vec::new(),
        };
        if let Err(err) = self
            .app
            .tools()
            .execution_context()
            .question_broker
            .submit_answer(answer)
        {
            tracing::warn!("failed to submit user question answer: {err}");
        }
    }

    async fn resolve_active_conversation_id(
        &self,
        turn_id: Option<&TurnId>,
    ) -> Option<ConversationId> {
        match self.app.get_session_state().await {
            Ok(Some(state)) => {
                if let Some(target_turn) = turn_id
                    && let Some(found) = state
                        .all_in_flight_turns()
                        .into_iter()
                        .find(|rec| &rec.turn_id == target_turn)
                {
                    return Some(found.conv_id);
                }
                if let Some(active_conv) = state.active_conversation_id {
                    return Some(active_conv);
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(error = %err, "failed reading session state while resolving active conversation");
            }
        }
        self.app
            .runs()
            .await
            .into_iter()
            .find(|snap| {
                matches!(
                    snap.status,
                    flm_chat::RunStatus::Running | flm_chat::RunStatus::Yielded { .. }
                )
            })
            .map(|snap| snap.spec.conversation)
    }

    async fn stop_active_turn(&self, turn_id: Option<&TurnId>) {
        if let Some(turn) = turn_id {
            if let Err(err) = self.app.stop(turn.clone()).await {
                tracing::warn!(turn = %turn, "failed to stop turn on interrupt: {err}");
            }
        } else {
            tracing::info!(
                "interrupt received before TurnStarted; falling back to stop_active_turn"
            );
            if let Err(err) = self.app.stop_active_turn().await {
                tracing::warn!("failed to stop active turn on interrupt fallback: {err}");
            }
        }
    }

    /// Drives a `ChatEvent` channel using `spawn_stdin_reader` and `drive_interactive_turn_control` (`L75.F.1`).
    pub async fn drive_with_stdin_reader(
        &self,
        event_rx: tokio::sync::mpsc::Receiver<ChatEvent>,
        ctrl_c_rx: tokio::sync::mpsc::Receiver<()>,
        control_tx: tokio::sync::mpsc::Sender<CliControlMessage>,
    ) -> TurnDriveOutcome {
        let stdin_rx = spawn_stdin_reader();
        let (outcome, _prompts) =
            drive_interactive_turn_control(event_rx, stdin_rx, ctrl_c_rx, control_tx).await;
        outcome
    }

    fn render_tool_call_or_result_event(
        &self,
        event: &ChatEvent,
        streamer: &mut TerminalMarkdownStreamer,
        tracker: &mut TurnToolTracker,
    ) {
        match event {
            ChatEvent::ToolCall {
                id,
                name,
                args_delta,
                ..
            } => {
                tracker.record_tool_call(id.clone(), name.clone(), args_delta.clone());
                let flushed = streamer.finish();
                if !flushed.is_empty() {
                    crate::out_print!("{flushed}");
                }
                match tracker.noise_mode {
                    ToolNoiseMode::Compact => {
                        let status = tracker.format_status_line(Some(name.as_str()));
                        crate::out_print!("\r\x1b[2K{status}");
                        if let Err(e) = io::stdout().flush() {
                            tracing::warn!("failed flushing stdout: {e}");
                        }
                    }
                    ToolNoiseMode::Verbose => {
                        let preview = match self.style {
                            RenderStyle::Chat => Some(truncate_for_line(args_delta)),
                            RenderStyle::Agent => None,
                        };
                        let line = streamer
                            .spinner_mut()
                            .render_tool_call(name.as_str(), preview.as_deref());
                        streamer.spinner_mut().tick();
                        crate::out_println!("\n{line}");
                        if let Err(e) = io::stdout().flush() {
                            tracing::warn!("failed flushing stdout: {e}");
                        }
                    }
                }
            }
            ChatEvent::ToolResult {
                id,
                ok,
                preview,
                duration,
                ..
            } => {
                tracker.record_tool_result(id, *ok, preview.clone(), *duration);
                match tracker.noise_mode {
                    ToolNoiseMode::Compact => {
                        let status = tracker.format_status_line(None);
                        crate::out_print!("\r\x1b[2K{status}");
                        if let Err(e) = io::stdout().flush() {
                            tracing::warn!("failed flushing stdout: {e}");
                        }
                    }
                    ToolNoiseMode::Verbose => {
                        let formatted_preview = match self.style {
                            RenderStyle::Chat => truncate_for_line(preview),
                            RenderStyle::Agent => preview.clone(),
                        };
                        let dur = match self.style {
                            RenderStyle::Chat => Some(*duration),
                            RenderStyle::Agent => None,
                        };
                        let line =
                            streamer
                                .spinner()
                                .render_tool_result(*ok, "", dur, &formatted_preview);
                        crate::out_println!("{line}");
                        if let Err(e) = io::stdout().flush() {
                            tracing::warn!("failed flushing stdout: {e}");
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn render_live_phase_snapshot(
        snap: &flm_chat::LivePhaseSnapshot,
        has_ephemeral_phase_line: &mut bool,
    ) {
        if snap.is_degraded_or_retrying {
            crate::out_println!("\r\x1b[2K\x1b[33m{}\x1b[0m", snap.format_cli_line());
            *has_ephemeral_phase_line = false;
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout: {e}");
            }
        } else if snap.phase_kind != PHASE_DECODING_TOKENS && snap.phase_kind != PHASE_COMPLETED {
            crate::out_print!("\r\x1b[2K{ANSI_DIM}{}{ANSI_RESET}", snap.format_cli_line());
            *has_ephemeral_phase_line = true;
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout: {e}");
            }
        }
    }

    /// Processes a single [`ChatEvent`] during [`Self::drive`], returning `true` when the turn is finished.
    async fn handle_stream_event(
        &self,
        event: ChatEvent,
        turn_id: &mut Option<TurnId>,
        conversation_id: &mut Option<ConversationId>,
        streamer: &mut TerminalMarkdownStreamer,
        tracker: &mut TurnToolTracker,
        has_ephemeral_phase_line: &mut bool,
    ) -> bool {
        if let ChatEvent::TurnStarted { turn, .. } = &event {
            *turn_id = Some(turn.clone());
            if conversation_id.is_none() {
                *conversation_id = self.resolve_active_conversation_id(Some(turn)).await;
            }
        }
        match &event {
            ChatEvent::LivePhaseChanged(snap) => {
                Self::render_live_phase_snapshot(snap, has_ephemeral_phase_line);
            }
            ChatEvent::Delta { text } => {
                if *has_ephemeral_phase_line {
                    crate::out_print!("\r\x1b[2K");
                    *has_ephemeral_phase_line = false;
                }
                let chunk = streamer.process_chunk(text);
                if !chunk.is_empty() {
                    crate::out_print!("{chunk}");
                    if let Err(e) = io::stdout().flush() {
                        tracing::warn!("failed flushing stdout: {e}");
                    }
                }
            }
            ChatEvent::Reasoning { text } => {
                if *has_ephemeral_phase_line {
                    crate::out_print!("\r\x1b[2K");
                    *has_ephemeral_phase_line = false;
                }
                let chunk = streamer.process_reasoning_chunk(text);
                if !chunk.is_empty() {
                    crate::out_print!("{chunk}");
                    if let Err(e) = io::stdout().flush() {
                        tracing::warn!("failed flushing stdout: {e}");
                    }
                }
            }
            ChatEvent::ToolCall { .. } | ChatEvent::ToolResult { .. } => {
                self.render_tool_call_or_result_event(&event, streamer, tracker);
            }
            _ => {
                let flushed = streamer.finish();
                if !flushed.is_empty() {
                    crate::out_print!("{flushed}");
                    if let Err(e) = io::stdout().flush() {
                        tracing::warn!("failed flushing stdout: {e}");
                    }
                }
                if let Some(text) = render_event_text(&event, self.style) {
                    print_rendered(&event, &text);
                }
            }
        }
        if let ChatEvent::ApprovalRequest {
            ref id,
            ref tool,
            permission,
            ..
        } = event
        {
            self.answer_approval(id.clone(), tool, permission).await;
        }
        if let ChatEvent::UserQuestionRequested {
            ref question_id,
            ref options,
            ..
        } = event
        {
            self.answer_user_question(question_id.clone(), options)
                .await;
        }
        if matches!(&event, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            if tracker.noise_mode == ToolNoiseMode::Compact && !tracker.steps.is_empty() {
                crate::out_println!("\r\x1b[2K{}", tracker.format_run_artifacts_summary());
            }
            update_session_tracker(tracker.clone());
            return true;
        }
        false
    }

    async fn handle_drive_interrupt(
        &self,
        turn_id: Option<&TurnId>,
        conversation_id: Option<&ConversationId>,
        active_tool_call: &mut Option<flm_agent::ToolCallId>,
        last_ctrl_c_at: &mut Option<std::time::Instant>,
        outcome: &mut TurnDriveOutcome,
    ) -> bool {
        let now = std::time::Instant::now();
        let window = std::time::Duration::from_secs(DOUBLE_CTRL_C_WINDOW_SECS);
        if last_ctrl_c_at.is_some_and(|prev| now.duration_since(prev) <= window) {
            crate::out_println!("{CTRL_C_EXIT_NOTICE}");
            self.stop_active_turn(turn_id).await;
            return true;
        }
        *last_ctrl_c_at = Some(now);
        if let Some(call_id) = active_tool_call.take() {
            let resolved_conv = match conversation_id.cloned() {
                Some(conv) => Some(conv),
                None => self.resolve_active_conversation_id(turn_id).await,
            };
            if let Some(conv) = resolved_conv {
                crate::out_println!("{CTRL_C_STOP_NOTICE}");
                if let Err(err) = self.app.cancel_tool_call(conv, call_id).await {
                    tracing::warn!("failed to cancel active tool call on interrupt: {err}");
                    *outcome = TurnDriveOutcome::Stopped;
                    self.stop_active_turn(turn_id).await;
                }
                return false;
            }
        }
        *outcome = TurnDriveOutcome::Stopped;
        crate::out_println!("{CTRL_C_STOP_NOTICE}");
        self.stop_active_turn(turn_id).await;
        false
    }

    /// Renders `stream` to the terminal until it ends, racing each event against
    /// `next_interrupt` (a fresh interrupt future is requested after each one fires).
    ///
    /// If a tool call is currently executing, the first interrupt cancels that tool call via
    /// [`ChatApp::cancel_tool_call`]; otherwise it stops the active turn and prints [`CTRL_C_STOP_NOTICE`].
    /// A second interrupt within [`DOUBLE_CTRL_C_WINDOW_SECS`] returns [`TurnDriveOutcome::ExitRequested`] immediately.
    pub async fn drive<I, Fut>(
        &self,
        stream: &mut TurnStream,
        mut next_interrupt: I,
    ) -> TurnDriveOutcome
    where
        I: FnMut() -> Fut,
        Fut: Future<Output = ()>,
    {
        let mut interrupt = Box::pin(next_interrupt());
        let mut turn_id: Option<TurnId> = None;
        let mut conversation_id: Option<ConversationId> = None;
        let mut active_tool_call: Option<flm_agent::ToolCallId> = None;
        let mut last_ctrl_c_at: Option<std::time::Instant> = None;
        let mut outcome = TurnDriveOutcome::Completed;
        let mut streamer = TerminalMarkdownStreamer::new();
        let mut tracker = TurnToolTracker::new();
        tracker.noise_mode = self.noise_mode;
        let mut has_ephemeral_phase_line = false;
        loop {
            tokio::select! {
                biased;
                () = &mut interrupt => {
                    if has_ephemeral_phase_line {
                        crate::out_print!("\r\x1b[2K");
                        has_ephemeral_phase_line = false;
                    }
                    let flushed = streamer.finish();
                    if !flushed.is_empty() {
                        crate::out_print!("{flushed}");
                        if let Err(e) = io::stdout().flush() {
                            tracing::warn!("failed flushing stdout: {e}");
                        }
                    }
                    if self
                        .handle_drive_interrupt(
                            turn_id.as_ref(),
                            conversation_id.as_ref(),
                            &mut active_tool_call,
                            &mut last_ctrl_c_at,
                            &mut outcome,
                        )
                        .await
                    {
                        return TurnDriveOutcome::ExitRequested;
                    }
                    interrupt = Box::pin(next_interrupt());
                }
                event = stream.next() => {
                    let Some(event) = event else {
                        if has_ephemeral_phase_line {
                            crate::out_print!("\r\x1b[2K");
                        }
                        let flushed = streamer.finish();
                        if !flushed.is_empty() {
                            crate::out_print!("{flushed}");
                            if let Err(e) = io::stdout().flush() {
                                tracing::warn!("failed flushing stdout: {e}");
                            }
                        }
                        if tracker.noise_mode == ToolNoiseMode::Compact && !tracker.steps.is_empty() {
                            crate::out_println!("\r\x1b[2K{}", tracker.format_run_artifacts_summary());
                        }
                        update_session_tracker(tracker.clone());
                        break;
                    };
                    match &event {
                        ChatEvent::ToolCall { id, .. } => {
                            active_tool_call = Some(id.clone());
                        }
                        ChatEvent::ToolResult { .. } => {
                            active_tool_call = None;
                        }
                        _ => {}
                    }
                    if self
                        .handle_stream_event(
                            event,
                            &mut turn_id,
                            &mut conversation_id,
                            &mut streamer,
                            &mut tracker,
                            &mut has_ephemeral_phase_line,
                        )
                        .await
                    {
                        break;
                    }
                }
            }
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use flm_chat::{LiveInferencePhase, LivePhaseSnapshot};

    use super::*;

    #[test]
    fn test_render_event_text_live_phase_changed() {
        let retry_snap = LivePhaseSnapshot::from_phase(
            "cloud/gpt-4o",
            LiveInferencePhase::ServerBackoffRetry {
                endpoint: "https://api.openai.com/v1/chat/completions".to_owned(),
                model_id: "cloud/gpt-4o".to_owned(),
                attempt: 2,
                max_attempts: 5,
                next_retry_in_ms: 1500,
                elapsed_ms: 1500,
                max_retry_duration_ms: 10_000,
                reason: "HTTP 503 Service Unavailable".to_owned(),
            },
        );
        let retry_ev = ChatEvent::LivePhaseChanged(retry_snap);
        let rendered_chat = render_event_text(&retry_ev, RenderStyle::Chat)
            .expect("degraded phase renders in Chat");
        assert!(rendered_chat.contains("⚠ [Cloud API · Retry 2/5]"));
        assert!(rendered_chat.contains("HTTP 503 Service Unavailable"));

        let prefill_snap = LivePhaseSnapshot::from_phase(
            "local/flm-4b",
            LiveInferencePhase::PrefillingKvCache {
                processed_tokens: 256,
                total_tokens: 512,
                kv_cache_hit_rate: 0.5,
            },
        );
        let prefill_ev = ChatEvent::LivePhaseChanged(prefill_snap);
        let rendered_agent = render_event_text(&prefill_ev, RenderStyle::Agent)
            .expect("local prefill phase renders in Agent style");
        assert!(rendered_agent.contains("[Local Weights · KV Prefill 50%]"));

        let npu_snap = LivePhaseSnapshot::from_phase(
            "os/apple-foundation-models",
            LiveInferencePhase::OsNpuInferring {
                model_id: "os/apple-foundation-models".to_owned(),
                provider_label: "Apple FoundationModels (Apple Intelligence ANE)".to_owned(),
                system_model_id: "com.apple.foundationmodels.system".to_owned(),
            },
        );
        let npu_ev = ChatEvent::LivePhaseChanged(npu_snap);
        let rendered_npu = render_event_text(&npu_ev, RenderStyle::Agent)
            .expect("OS NPU phase renders in Agent style");
        let expected_badge = format!(
            "[{} · OS System NPU]",
            flm_config::ModelRuntimeFamily::OsSystem.display_badge()
        );
        assert!(
            rendered_npu.contains(&expected_badge),
            "unexpected rendered_npu: {rendered_npu}"
        );
    }
}
