//! Turn-level user control: cooperative stop, pending-approval routing, and the spawned
//! turn task handles that back [`crate::app::ChatApp::stop`].

use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use flm_agent::{CancellationToken, ToolCallId};
use serde::{Deserialize, Serialize};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

use crate::{
    app::ChatAppInner,
    error::ChatError,
    events::ChatEvent,
    run::{RunId, RunStatus},
    turn_exec::{RunTurnArgs, run_turn_generator},
    types::{ApprovalDecision, ApprovalId, ConversationId, TurnId},
};

/// Capacity of the per-turn control message channel (`L75.B.4`).
pub const TURN_CONTROL_CAPACITY: usize = 32;

/// Scope of cooperative or forced cancellation (`L75.B.1`, `L75.B.4`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancellationScope {
    /// Entire turn and all child tool calls, subagents, and subprocesses.
    Turn,
    /// Specific active tool call.
    ToolCall(ToolCallId),
    /// Asynchronous background task handle.
    Task(String),
    /// Running child subagent.
    Subagent(String),
    /// Interactive terminal session.
    Terminal(String),
}

impl CancellationScope {
    /// Creates a tool-call-scoped cancellation target (`L80.B.1`).
    #[must_use]
    pub const fn tool_call(call_id: ToolCallId) -> Self {
        Self::ToolCall(call_id)
    }

    /// Creates a task-scoped cancellation target (`L80.B.1`).
    #[must_use]
    pub fn task(task_id: impl Into<String>) -> Self {
        Self::Task(task_id.into())
    }

    /// Creates a subagent-scoped cancellation target (`L80.B.1`).
    #[must_use]
    pub fn subagent(agent_id: impl Into<String>) -> Self {
        Self::Subagent(agent_id.into())
    }
}

/// Actor that triggered the cancellation (`L75.B.1`, `L75.B.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelInitiator {
    /// User action via UI or CLI.
    User,
    /// Supervisor or parent agent.
    Parent,
    /// Watchdog loop.
    Watchdog,
    /// Wall-clock timeout.
    Timeout,
    /// Application shutdown.
    Shutdown,
}

/// Steering mode for mid-turn user and inter-agent guidance (`L75.B.4`, `L158.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerMode {
    /// Cancels the current tool call only, delivers `CancelledByUser` plus a `<user_steer>` content part.
    #[serde(
        alias = "preempt_in_flight_turn",
        alias = "preempt",
        alias = "immediate"
    )]
    Interrupt,
    /// Queues the text as the next observation after the current tool finishes (`"after_current_tool"` / `"steer"`).
    #[default]
    #[serde(
        alias = "steer",
        alias = "queue_for_next_turn",
        alias = "coalesce_next_turn",
        alias = "queue",
        alias = "normal"
    )]
    AfterCurrentTool,
    /// Appends the text to `TABLE_TURN_QUEUE` to execute on the next turn (`"next_turn"`).
    NextTurn,
    /// Passive asynchronous note delivered to agent inbox or recorded in trajectory (`"note"` / `"passive"`).
    #[serde(alias = "note", alias = "passive")]
    Note,
}

impl SteerMode {
    /// Passive note alias unified with [`flm_agent::mailbox::SteerMode::Note`] (`L158.A.1`).
    pub const NOTE: Self = Self::Note;
    /// Canonical alias for [`Self::AfterCurrentTool`].
    pub const STEER: Self = Self::AfterCurrentTool;
    /// Canonical alias for [`Self::Interrupt`].
    pub const INTERRUPT: Self = Self::Interrupt;
    /// Canonical alias for [`Self::NextTurn`].
    pub const NEXT_TURN: Self = Self::NextTurn;
}

impl From<flm_agent::mailbox::SteerMode> for SteerMode {
    fn from(mode: flm_agent::mailbox::SteerMode) -> Self {
        match mode {
            flm_agent::mailbox::SteerMode::Interrupt => Self::Interrupt,
            flm_agent::mailbox::SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            flm_agent::mailbox::SteerMode::NextTurn => Self::NextTurn,
            flm_agent::mailbox::SteerMode::Note => Self::Note,
        }
    }
}

impl From<SteerMode> for flm_agent::mailbox::SteerMode {
    fn from(mode: SteerMode) -> Self {
        match mode {
            SteerMode::Interrupt => Self::Interrupt,
            SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            SteerMode::NextTurn => Self::NextTurn,
            SteerMode::Note => Self::Note,
        }
    }
}

impl From<flm_agent::prompts::SteerMode> for SteerMode {
    fn from(mode: flm_agent::prompts::SteerMode) -> Self {
        match mode {
            flm_agent::prompts::SteerMode::Interrupt => Self::Interrupt,
            flm_agent::prompts::SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            flm_agent::prompts::SteerMode::NextTurn => Self::NextTurn,
        }
    }
}

impl From<SteerMode> for flm_agent::prompts::SteerMode {
    fn from(mode: SteerMode) -> Self {
        match mode {
            SteerMode::Interrupt => Self::Interrupt,
            SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            SteerMode::NextTurn | SteerMode::Note => Self::NextTurn,
        }
    }
}

/// Control messages injectable into an active turn (`L75.B.1`, `L75.B.3`, `L75.B.4`).
#[derive(Debug, Clone)]
pub enum TurnControl {
    /// Cooperative cancellation of the specified scope.
    Cancel {
        /// Scope of cancellation.
        scope: CancellationScope,
        /// Actor initiating cancellation.
        by: CancelInitiator,
    },
    /// Mid-turn steering input.
    Steer {
        /// Steering guidance text.
        text: Arc<str>,
        /// Steering mode.
        mode: SteerMode,
    },
    /// Interactive tool execution decision.
    Approval {
        /// Approval request identifier.
        id: ApprovalId,
        /// User decision.
        decision: ApprovalDecision,
    },
    /// Interactive user question answer.
    Answer {
        /// Question identifier.
        id: String,
        /// User question answer payload.
        answer: flm_agent::UserQuestionAnswer,
    },
    /// Raw stdin input for a running tool subprocess.
    SendInput {
        /// Target subprocess or tool identifier.
        target: String,
        /// Stdin bytes.
        bytes: Arc<[u8]>,
    },
    /// Freezes turn execution between tool call emission and tool execution (`L81.L`).
    Pause,
    /// Resumes a paused turn for one tool step, optionally mutating the pending tool arguments (`L81.L`).
    Step {
        /// Optional replacement JSON arguments object for the pending tool invocation.
        mutated_args: Option<serde_json::Value>,
    },
    /// Rejects the currently paused tool call without executing it and resumes the turn (`L81.L`).
    RejectPausedTool {
        /// Optional human-readable rejection reason surfaced to the model as a tool error observation.
        reason: Option<String>,
    },
}

/// Point-in-time snapshot of a turn parked at a tool execution boundary (`L81.L`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PausedToolCallSnapshot {
    /// Conversation owning the paused turn.
    pub conversation_id: ConversationId,
    /// Paused turn identifier.
    pub turn_id: TurnId,
    /// Emitted tool call identifier.
    pub call_id: ToolCallId,
    /// Target tool name.
    pub tool_name: flm_agent::ToolName,
    /// Pending JSON arguments emitted by the assistant (inspectable and mutable before resumption).
    pub arguments: serde_json::Value,
}

impl TurnControl {
    /// Creates a tool-call cancellation control message (`L80.B.1`).
    #[must_use]
    pub const fn cancel_tool_call(call_id: ToolCallId, by: CancelInitiator) -> Self {
        Self::Cancel {
            scope: CancellationScope::ToolCall(call_id),
            by,
        }
    }

    /// Creates a subprocess stdin input control message (`L80.B.1`).
    #[must_use]
    pub fn send_input(target: impl Into<String>, bytes: impl Into<Arc<[u8]>>) -> Self {
        Self::SendInput {
            target: target.into(),
            bytes: bytes.into(),
        }
    }

    /// Creates a pause control message (`L81.L`).
    #[must_use]
    pub const fn pause() -> Self {
        Self::Pause
    }

    /// Creates a single-step control message with optional argument mutation (`L81.L`).
    #[must_use]
    pub const fn step(mutated_args: Option<serde_json::Value>) -> Self {
        Self::Step { mutated_args }
    }

    /// Creates a control message that rejects the currently paused tool call (`L81.L`).
    #[must_use]
    pub const fn reject_paused_tool(reason: Option<String>) -> Self {
        Self::RejectPausedTool { reason }
    }
}

/// Grace period between the cooperative cancel signal and the last-resort task abort.
///
/// A stopped turn normally finalises within milliseconds (it emits `Done` and persists);
/// the abort only fires if the task is still alive after this delay.
pub const STOP_ABORT_GRACE: Duration = Duration::from_secs(5);

/// Interactive approval channel tagged with the turn that is parked on it.
#[derive(Debug)]
pub struct PendingApproval {
    /// Turn waiting for this decision.
    pub turn_id: TurnId,
    /// Decision channel awaited by the turn.
    pub tx: oneshot::Sender<ApprovalDecision>,
}

/// Owning handle to a spawned turn task.
///
/// Dropping the handle aborts the task unless it was [`detach`](Self::detach)ed first, so a
/// turn task can never outlive the bookkeeping that tracks it.
#[derive(Debug)]
pub struct TurnTaskHandle {
    task: Option<JoinHandle<()>>,
    /// Cancellation token governing this turn task (`L75.B.1`).
    pub token: CancellationToken,
    /// Control sender for injecting stop/steer/approval/answer messages (`L75.B.4`).
    pub control_tx: mpsc::Sender<TurnControl>,
    /// Conversation owning this active turn task.
    pub conversation_id: ConversationId,
}

impl TurnTaskHandle {
    /// Wraps a spawned turn task with its cancellation token, control channel, and conversation ID.
    #[must_use]
    pub const fn new(
        task: JoinHandle<()>,
        token: CancellationToken,
        control_tx: mpsc::Sender<TurnControl>,
        conversation_id: ConversationId,
    ) -> Self {
        Self {
            task: Some(task),
            token,
            control_tx,
            conversation_id,
        }
    }

    /// Aborts the task; a no-op once it finished or was detached.
    pub fn abort(&self) {
        self.token.cancel();
        if let Some(task) = &self.task {
            task.abort();
        }
    }

    /// Releases the task so it runs to completion instead of being aborted on drop.
    pub fn detach(mut self) {
        self.task = None;
    }

    /// Takes ownership of the underlying [`JoinHandle`] without aborting it on drop.
    pub const fn take_task(&mut self) -> Option<JoinHandle<()>> {
        self.task.take()
    }
}

impl Drop for TurnTaskHandle {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// Spawns the turn generator and registers its task handle under `turn_id`.
///
/// The `active_turns` lock is held across the spawn so the task cannot finish (and try to
/// remove its own entry) before the handle has been inserted.
pub(crate) fn spawn_turn_task(
    inner: &Arc<ChatAppInner>,
    turn_id: TurnId,
    args: RunTurnArgs,
    token: CancellationToken,
    control_tx: mpsc::Sender<TurnControl>,
) -> Pin<Box<dyn Future<Output = ()> + Send>> {
    let inner = Arc::clone(inner);
    Box::pin(async move {
        let mut active = inner.active_turns.lock().await;
        let conv_id = args.conv_id.clone();
        let task = crate::ownership::spawn_managed(
            crate::ownership::AsyncTaskKind::Turn,
            run_turn_generator(args),
        );
        if let Some(previous) = active.insert(
            turn_id.clone(),
            TurnTaskHandle::new(task, token, control_tx, conv_id),
        ) {
            tracing::warn!(turn = %turn_id, "replaced an existing turn task handle; detaching the old one");
            previous.detach();
        }
    })
}

/// Drops every pending approval sender that belongs to `turn`, removing each from
/// `TABLE_PENDING_APPROVALS` and broadcasting [`ChatEvent::ApprovalWithdrawn`] (`L75.B.3`).
pub(crate) async fn drain_pending_approvals(inner: &ChatAppInner, turn: &TurnId) -> usize {
    let mut pending = inner.pending_approvals.lock().await;
    let before = pending.len();
    let mut withdrawn_ids = Vec::new();
    pending.retain(|id, approval| {
        if approval.turn_id == *turn {
            withdrawn_ids.push(id.clone());
            false
        } else {
            true
        }
    });
    let drained = before.saturating_sub(pending.len());
    drop(pending);

    for id in withdrawn_ids {
        if let Err(e) = inner
            .runtime_persistence
            .redb_store
            .delete_pending_approval(id.as_str())
            .await
        {
            tracing::warn!("failed deleting pending approval '{id}' on drain: {e}");
        }
        let ev = ChatEvent::ApprovalWithdrawn { id };
        if let Err(err) = inner.event_tx.send(ev) {
            tracing::debug!(error = %err, "no active event subscribers for ApprovalWithdrawn");
        }
    }
    drained
}

/// Removes the task handle for `turn` and awaits its cooperative shutdown up to
/// [`STOP_ABORT_GRACE`], aborting the task if the grace period elapses so the backend
/// `GenerationHandle` is guaranteed to be cancelled and dropped before a subsequent turn starts.
async fn schedule_last_resort_abort(inner: &ChatAppInner, turn: &TurnId) -> bool {
    let Some(mut handle) = inner.active_turns.lock().await.remove(turn) else {
        return false;
    };
    handle.token.cancel();
    if let Some(mut task) = handle.take_task()
        && tokio::time::timeout(STOP_ABORT_GRACE, &mut task)
            .await
            .is_err()
    {
        const ABORT_UNWIND_GRACE: Duration = Duration::from_millis(500);
        tracing::debug!(turn = %turn, "stop grace period elapsed; aborting turn task");
        task.abort();
        if tokio::time::timeout(ABORT_UNWIND_GRACE, task)
            .await
            .is_err()
        {
            tracing::debug!(turn = %turn, "aborted turn task still unwinding after grace period");
        }
    }
    true
}

/// Releases everything a cancelled turn may still be parked on: pending approvals and the
/// task handle (with a delayed last-resort abort). Returns whether a task handle existed.
pub(crate) async fn release_cancelled_turn(inner: &ChatAppInner, turn: &TurnId) -> bool {
    let drained = drain_pending_approvals(inner, turn).await;
    if drained > 0 {
        tracing::debug!(turn = %turn, drained, "dropped pending approvals for stopped turn");
    }
    let was_pre_paused = inner.pre_paused_turns.lock().await.remove(turn);
    let was_paused = inner.paused_turns.lock().await.remove(turn).is_some();
    tracing::trace!(was_pre_paused, was_paused, turn = %turn, "cleared pause state on stop");
    schedule_last_resort_abort(inner, turn).await
}

async fn cancel_matching_run(
    inner: &ChatAppInner,
    turn: &TurnId,
) -> (Option<RunId>, Option<TurnId>) {
    let (matching_run_id, matched_turn_id) = {
        let mut runs = inner.active_runs.lock().await;
        let mut found_id = runs.iter().find_map(|(id, h)| {
            (h.turn_id == *turn || id.as_str() == turn.as_str()).then(|| id.clone())
        });
        if found_id.is_none() {
            for (id, h) in &*runs {
                if h.snapshot.read().await.spec.conversation.as_str() == turn.as_str() {
                    found_id = Some(id.clone());
                    break;
                }
            }
        }
        let mut resolved_turn_id = None;
        if let Some(ref run_id) = found_id
            && let Some(mut handle) = runs.remove(run_id)
        {
            resolved_turn_id = Some(handle.turn_id.clone());
            handle.cancel();
        }
        drop(runs);
        (found_id, resolved_turn_id)
    };
    if let Some(ref run_id) = matching_run_id {
        inner
            .run_registry
            .update_status(run_id, RunStatus::Stopped)
            .await;
    }
    (matching_run_id, matched_turn_id)
}

/// Cancels an in-progress generation turn: signals the run, cancels its token, drops its
/// pending approvals, and arms a last-resort abort of the turn task (`L75.B.1`).
pub(crate) async fn stop_turn(inner: &ChatAppInner, turn: TurnId) -> Result<(), ChatError> {
    let (matching_run_id, matched_turn_id) = cancel_matching_run(inner, &turn).await;
    let (effective_turn, token_handle) = {
        let active = inner.active_turns.lock().await;
        if let Some(h) = active.get(&turn) {
            (turn.clone(), Some((h.token.clone(), h.control_tx.clone())))
        } else if let Some(ref resolved) = matched_turn_id
            && let Some(h) = active.get(resolved)
        {
            (
                resolved.clone(),
                Some((h.token.clone(), h.control_tx.clone())),
            )
        } else {
            (matched_turn_id.unwrap_or_else(|| turn.clone()), None)
        }
    };
    let had_token_handle = token_handle.is_some();
    if let Some((token, control_tx)) = token_handle {
        token.cancel();
        if let Err(err) = control_tx
            .send(TurnControl::Cancel {
                scope: CancellationScope::Turn,
                by: CancelInitiator::User,
            })
            .await
        {
            tracing::debug!(error = %err, "active turn control channel closed before cancel notification");
        }
    }

    let had_task = release_cancelled_turn(inner, &effective_turn).await;
    if had_task || matching_run_id.is_some() || had_token_handle {
        crate::turn_finish::salvage_checkpoint_if_remaining(inner, &effective_turn).await;
        Ok(())
    } else {
        Err(ChatError::Cancelled { turn })
    }
}

/// Cancels the active generation turn scoped to `conv_id` when provided, or the foreground/any
/// active turn when `conv_id` is `None` (`L171.D.1`).
///
/// # Errors
/// Returns [`ChatError`] if stopping the active turn fails.
pub(crate) async fn stop_active_turn_for_conversation(
    inner: &ChatAppInner,
    conv_id: Option<&ConversationId>,
) -> Result<(), ChatError> {
    if let Some(target_conv) = conv_id {
        let target_turn_from_conv = {
            let runs = inner.active_runs.lock().await;
            let mut matched = None;
            for h in runs.values() {
                if &h.snapshot.read().await.spec.conversation == target_conv {
                    matched = Some(h.turn_id.clone());
                    break;
                }
            }
            drop(runs);
            matched
        };
        if let Some(turn) = target_turn_from_conv {
            return stop_turn(inner, turn).await;
        }
        tracing::debug!(
            conversation = %target_conv,
            "stop_active_turn_for_conversation: no active turn found for conversation"
        );
        return Ok(());
    }

    let fg_conv = inner.foreground_conversation.read().await.clone();
    if let Some(ref fg) = fg_conv {
        let fg_turn = {
            let runs = inner.active_runs.lock().await;
            let mut matched = None;
            for h in runs.values() {
                if &h.snapshot.read().await.spec.conversation == fg {
                    matched = Some(h.turn_id.clone());
                    break;
                }
            }
            drop(runs);
            matched
        };
        if let Some(turn) = fg_turn {
            return stop_turn(inner, turn).await;
        }
    }

    let target_turn = {
        let active = inner.active_turns.lock().await;
        active.keys().next().cloned()
    };
    if let Some(turn) = target_turn {
        return stop_turn(inner, turn).await;
    }
    let target_turn_from_run = {
        let runs = inner.active_runs.lock().await;
        runs.values().next().map(|h| h.turn_id.clone())
    };
    if let Some(turn) = target_turn_from_run {
        return stop_turn(inner, turn).await;
    }
    tracing::warn!("stop_active_turn: no active turn or run found to stop");
    Ok(())
}

/// Cancels the currently active generation turn:
/// checks `active_turns` and `active_runs` to resolve the turn and calls [`stop_turn`].
///
/// # Errors
/// Returns [`ChatError`] if stopping the active turn fails.
pub(crate) async fn stop_active_turn(inner: &ChatAppInner) -> Result<(), ChatError> {
    stop_active_turn_for_conversation(inner, None).await
}

/// Routes a user approval decision to the turn parked on `req`, deleting it from
/// `TABLE_PENDING_APPROVALS` (`L75.B.3`).
pub(crate) async fn respond_to_approval(
    inner: &ChatAppInner,
    req: ApprovalId,
    decision: ApprovalDecision,
) -> Result<(), ChatError> {
    if let Err(e) = inner
        .runtime_persistence
        .redb_store
        .delete_pending_approval(req.as_str())
        .await
    {
        tracing::warn!("failed removing pending approval '{req}' from redb store: {e}");
    }
    let mut pending = inner.pending_approvals.lock().await;
    if let Some(approval) = pending.remove(&req) {
        if let Err(e) = approval.tx.send(decision) {
            tracing::warn!("approval response receiver already closed: {e:?}");
        }
        Ok(())
    } else {
        Err(ChatError::MalformedId {
            details: format!("no pending approval request with ID '{req}'"),
        })
    }
}

/// Resolves a target `TurnId` in `active_turns`.
async fn resolve_active_turn_control(
    inner: &ChatAppInner,
    requested_turn: &TurnId,
) -> Option<(TurnId, mpsc::Sender<TurnControl>)> {
    let active = inner.active_turns.lock().await;
    active
        .get(requested_turn)
        .map(|handle| (requested_turn.clone(), handle.control_tx.clone()))
}

/// Marks `turn` to freeze before its next tool execution and sends [`TurnControl::Pause`] (`L81.L`).
pub(crate) async fn pause_turn(inner: &ChatAppInner, turn: TurnId) -> Result<(), ChatError> {
    let resolved = resolve_active_turn_control(inner, &turn).await;
    let target_turn = resolved
        .as_ref()
        .map_or_else(|| turn.clone(), |(id, _)| id.clone());
    let newly_inserted = inner.pre_paused_turns.lock().await.insert(target_turn);
    tracing::trace!(newly_inserted, "marked turn pre-paused");
    if let Some((_, control_tx)) = resolved {
        if let Err(err) = control_tx.send(TurnControl::Pause).await {
            tracing::debug!("control_tx closed when sending TurnControl::Pause: {err}");
        }
        Ok(())
    } else {
        Ok(())
    }
}

/// Returns a snapshot of the tool call currently parked on `turn`, if any (`L81.L`).
pub(crate) async fn inspect_paused_tool(
    inner: &ChatAppInner,
    turn: &TurnId,
) -> Option<PausedToolCallSnapshot> {
    let paused = inner.paused_turns.lock().await;
    paused.get(turn).cloned()
}

/// Resumes a paused `turn` for one step, optionally mutating the pending tool arguments (`L81.L`).
pub(crate) async fn step_turn(
    inner: &ChatAppInner,
    turn: TurnId,
    mutated_args: Option<serde_json::Value>,
) -> Result<(), ChatError> {
    let Some((resolved_id, control_tx)) = resolve_active_turn_control(inner, &turn).await else {
        return Err(ChatError::MalformedId {
            details: format!("no active turn found for ID '{turn}'"),
        });
    };
    {
        let mut pre_paused = inner.pre_paused_turns.lock().await;
        let r1 = pre_paused.remove(&resolved_id);
        let r2 = pre_paused.remove(&turn);
        drop(pre_paused);
        tracing::trace!(r1, r2, "cleared pre_paused_turns entry");
    }
    control_tx
        .send(TurnControl::Step { mutated_args })
        .await
        .map_err(|err| ChatError::Internal {
            details: format!("failed sending TurnControl::Step to turn '{resolved_id}': {err}"),
        })
}

/// Rejects the currently paused tool call on `turn` without executing it and resumes the turn (`L81.L`).
pub(crate) async fn reject_paused_tool(
    inner: &ChatAppInner,
    turn: TurnId,
    reason: Option<String>,
) -> Result<(), ChatError> {
    let Some((resolved_id, control_tx)) = resolve_active_turn_control(inner, &turn).await else {
        return Err(ChatError::MalformedId {
            details: format!("no active turn found for ID '{turn}'"),
        });
    };
    {
        let mut pre_paused = inner.pre_paused_turns.lock().await;
        let r1 = pre_paused.remove(&resolved_id);
        let r2 = pre_paused.remove(&turn);
        drop(pre_paused);
        tracing::trace!(r1, r2, "cleared pre_paused_turns entry");
    }
    control_tx
        .send(TurnControl::RejectPausedTool { reason })
        .await
        .map_err(|err| ChatError::Internal {
            details: format!(
                "failed sending TurnControl::RejectPausedTool to turn '{resolved_id}': {err}"
            ),
        })
}
