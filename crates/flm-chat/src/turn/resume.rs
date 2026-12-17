#![forbid(unsafe_code)]
//! In-flight turn resumption and degradation ladder orchestration (`L69.E.3`).
//!
//! Design: `docs/design/persistence_and_resume.md` §4.2.
//! Evaluates in-flight turns on application startup against the degradation ladder:
//! 1. `resume_max_age_secs` check: turns older than `resume_max_age_secs` are marked `Interrupted`.
//! 2. `AutoresumePolicy::Off`: mark turn `Interrupted`.
//! 3. `AutoresumePolicy::RestoreView`: mark turn `Interrupted`.
//! 4. `AutoresumePolicy::ResumePrompt`: degrade to `resume_prompt` (re-prompt from last user message,
//!    partial text kept as interrupted draft).
//! 5. `AutoresumePolicy::ContinueOutput`:
//!    - If interrupted inside a tool call:
//!      - If idempotent (`ToolSpec.idempotent`): re-issue tool invocation (`ReissueToolCall`).
//!      - If NOT idempotent: degrade to `resume_prompt` with explanation notice in draft.
//!    - If model changed or `PrefixCompatibilityKey` mismatch: degrade to `resume_prompt`.
//!    - If same model and prefix compatible:
//!      - If KV snapshot present: restore KV snapshot, continue decoding into same message with `ChatEvent::Resumed`.
//!      - If KV snapshot missing: re-prefill `prompt ++ partial_token_ids`, continue decoding into same message with `ChatEvent::Resumed`.

use std::sync::Arc;

pub use flm_agent::hooks::{SessionStart, SessionStartPayload};
use flm_agent::{ContentPart, Role, RunPriority, SessionExecutionMode, ToolName};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::{
    app::{ChatApp, TurnStream},
    error::ChatError,
    run::{ModelRef, RunHandle, RunId, RunSpec},
    tree::ConversationTree,
    types::{
        ConversationId, DEFAULT_CHANNEL_CAPACITY, MessageId, TurnExecutionStatus, TurnId,
        current_timestamp_secs,
    },
};

/// Notice appended to the interrupted draft when resumption degrades to prompt due to a non-idempotent tool.
pub const NON_IDEMPOTENT_TOOL_NOTICE: &str = "\n[Resumption notice: In-flight tool invocation was non-idempotent and cannot be safely re-issued. Degraded to prompt resumption.]";

/// Degradation ladder action chosen during in-flight turn evaluation (`docs/design/persistence_and_resume.md` §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DegradationAction {
    /// Mark the turn as interrupted without resuming generation.
    MarkInterrupted,
    /// Degrade to prompt resumption (re-prompt from user message; partial output kept as interrupted draft).
    ResumePrompt {
        /// The rationale for prompt degradation.
        reason: ResumePromptReason,
    },
    /// Re-issue an idempotent tool invocation interrupted in flight.
    ReissueToolCall,
    /// Continue decoding into the same assistant message using a restored KV snapshot.
    ContinueOutputWithKv,
    /// Continue decoding into the same assistant message by re-prefilling prompt ++ `partial_token_ids`.
    ContinueOutputPrefill,
}

impl DegradationAction {
    /// Canonical action identifier string for hook payloads, logging, and metrics.
    #[must_use]
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::MarkInterrupted => "mark_interrupted",
            Self::ResumePrompt { .. } => "resume_prompt",
            Self::ReissueToolCall => "reissue_tool_call",
            Self::ContinueOutputWithKv => "continue_output_with_kv",
            Self::ContinueOutputPrefill => "continue_output_prefill",
        }
    }

    /// Constructs the canonical [`SessionStartPayload`] for this degradation action.
    #[must_use]
    pub fn to_session_start_payload(&self) -> SessionStartPayload {
        SessionStartPayload::resumed(self.action_name())
    }
}

/// Constructs a [`SessionStartPayload`] for session startup or resumption.
#[must_use]
pub fn make_session_start_payload(
    resumed: bool,
    action: Option<DegradationAction>,
) -> SessionStartPayload {
    match (resumed, action) {
        (true, Some(act)) => act.to_session_start_payload(),
        (true, None) => SessionStartPayload::resumed("resumed"),
        (false, _) => SessionStartPayload::fresh(),
    }
}

/// Rationale for degrading resumption to prompt re-generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResumePromptReason {
    /// Explicit policy preference (`AutoresumePolicy::ResumePrompt`).
    Policy,
    /// Target model changed between runs.
    ModelChanged,
    /// Prefix compatibility key mismatch.
    PrefixKeyMismatch,
    /// Interrupted inside a tool call that is not marked idempotent.
    NonIdempotentTool,
}

/// Metadata about a tool call that was interrupted in flight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptedToolInfo {
    /// Name of the tool being called.
    pub name: String,
    /// Whether the tool specification declares idempotency.
    pub idempotent: bool,
}

/// Context provided to [`evaluate_degradation_ladder`].
#[derive(Debug, Clone)]
pub struct ResumptionEvaluationContext<'a> {
    /// Timestamp when the in-flight turn started (seconds since epoch).
    pub started_at_secs: u64,
    /// Current timestamp (seconds since epoch).
    pub now_secs: u64,
    /// Configured maximum age in seconds for resuming turns.
    pub resume_max_age_secs: u64,
    /// Active autoresume policy.
    pub policy: flm_config::AutoresumePolicy,
    /// Model ID from generation checkpoint, if available.
    pub checkpoint_model: Option<&'a str>,
    /// Currently resolved target model ID.
    pub current_model: &'a str,
    /// Prefix compatibility key from checkpoint, if present.
    pub checkpoint_prefix_key: Option<&'a flm_common::cache::PrefixCompatibilityKey>,
    /// Prefix compatibility key for current model/runtime, if present.
    pub current_prefix_key: Option<&'a flm_common::cache::PrefixCompatibilityKey>,
    /// Whether a valid radix KV cache snapshot ID is recorded in the checkpoint.
    pub has_kv_snapshot: bool,
    /// Tool information if the turn was interrupted during a tool call.
    pub interrupted_tool: Option<InterruptedToolInfo>,
}

/// Evaluates the degradation ladder for an in-flight turn according to
/// `docs/design/persistence_and_resume.md` §4.2.
///
/// Returns the chosen [`DegradationAction`].
#[must_use]
pub fn evaluate_degradation_ladder(ctx: &ResumptionEvaluationContext<'_>) -> DegradationAction {
    // Row 7 / Age check: turns older than resume_max_age_secs are marked Interrupted
    if ctx.now_secs.saturating_sub(ctx.started_at_secs) > ctx.resume_max_age_secs {
        return DegradationAction::MarkInterrupted;
    }

    // Row 5 & 6 / Policy checks
    match ctx.policy {
        flm_config::AutoresumePolicy::Off | flm_config::AutoresumePolicy::RestoreView => {
            return DegradationAction::MarkInterrupted;
        }
        flm_config::AutoresumePolicy::ResumePrompt => {
            return DegradationAction::ResumePrompt {
                reason: ResumePromptReason::Policy,
            };
        }
        flm_config::AutoresumePolicy::ContinueOutput => {}
    }

    // Row 3 / Interrupted inside a tool call
    if let Some(ref tool) = ctx.interrupted_tool {
        if tool.idempotent {
            return DegradationAction::ReissueToolCall;
        }
        return DegradationAction::ResumePrompt {
            reason: ResumePromptReason::NonIdempotentTool,
        };
    }

    // Row 4a / Model changed
    let Some(ckpt_model) = ctx.checkpoint_model else {
        return DegradationAction::ResumePrompt {
            reason: ResumePromptReason::ModelChanged,
        };
    };
    if ckpt_model != ctx.current_model {
        return DegradationAction::ResumePrompt {
            reason: ResumePromptReason::ModelChanged,
        };
    }

    // Row 4b / Prefix compatibility key mismatch
    if ctx.checkpoint_prefix_key != ctx.current_prefix_key {
        return DegradationAction::ResumePrompt {
            reason: ResumePromptReason::PrefixKeyMismatch,
        };
    }

    // Row 1 & 2 / Continue output with or without KV snapshot
    if ctx.has_kv_snapshot {
        DegradationAction::ContinueOutputWithKv
    } else {
        DegradationAction::ContinueOutputPrefill
    }
}

/// Evaluates whether a KV cache snapshot can be restored directly or whether
/// the prompt and partial tokens must be re-prefilled (`docs/design/persistence_and_resume.md` §4.2).
#[must_use]
pub fn is_kv_snapshot_restorable(
    checkpoint_model: &str,
    current_model: &str,
    checkpoint_key: Option<&flm_common::cache::PrefixCompatibilityKey>,
    current_key: Option<&flm_common::cache::PrefixCompatibilityKey>,
    has_kv_snapshot: bool,
) -> bool {
    checkpoint_model == current_model
        && has_kv_snapshot
        && match (checkpoint_key, current_key) {
            (Some(expected), Some(actual)) => expected == actual,
            (None, None) => has_kv_snapshot,
            _ => false,
        }
}

/// Inspects an assistant message node and checkpoint to detect if generation was
/// interrupted while waiting for a tool call execution.
#[must_use]
pub fn detect_interrupted_tool(
    tree: &ConversationTree,
    asst_msg_id: &MessageId,
    checkpoint: Option<&flm_agent::durable::DurableGenerationCheckpoint>,
    tools: &flm_agent::registry::ToolRegistry,
) -> Option<InterruptedToolInfo> {
    let node = tree.nodes.get(asst_msg_id)?;

    // Check message content parts for an uncompleted ToolCall
    for part in &node.message.content {
        if let ContentPart::ToolCall { id, name, .. } = part {
            let has_result = node.message.content.iter().any(|p| match p {
                ContentPart::ToolResult { id: res_id, .. } => res_id == id,
                _ => false,
            });
            if !has_result {
                let idempotent = tools
                    .get(&ToolName::new(name))
                    .is_some_and(|t| t.is_idempotent());
                return Some(InterruptedToolInfo {
                    name: name.clone(),
                    idempotent,
                });
            }
        }
    }

    // Also check partial_assistant_text from checkpoint if tool tag was emitted mid-stream
    if let Some(ckpt) = checkpoint {
        let (_, calls) = flm_agent::parse_tool_calls(&ckpt.partial_assistant_text);
        if let Some(call) = calls.last() {
            let has_result = node.message.content.iter().any(|p| match p {
                ContentPart::ToolResult { id: res_id, .. } => res_id.as_str() == call.id.as_str(),
                _ => false,
            });
            if !has_result {
                let idempotent = tools
                    .get(&ToolName::new(&call.name))
                    .is_some_and(|t| t.is_idempotent());
                return Some(InterruptedToolInfo {
                    name: call.name.clone(),
                    idempotent,
                });
            }
        }
    }

    None
}

/// 5-tier `TurnTaint` join-semilattice persisted across `ParkedTurn` / `SessionState` checkpoints (`L83.C.2`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ResumedTurnTaintTier {
    /// Tier 0: Pure system/user instructions and deterministic local constants.
    #[default]
    Trusted = 0,
    /// Tier 1: Local workspace files read from disk (`ReadLocal`).
    WorkspaceLocal = 1,
    /// Tier 2: External Model Context Protocol (`MCP`) server tool outputs.
    ExternalMcp = 2,
    /// Tier 3: Untrusted external network responses (`http_request`, `web_fetch`, `web_search`).
    UntrustedNetwork = 3,
    /// Tier 4: Untrusted tool output containing injection delimiters neutralized by quarantine.
    HostileQuarantined = 4,
}

impl ResumedTurnTaintTier {
    /// Semilattice join (`self ⊔ other = max(self, other)`).
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        if self >= other { self } else { other }
    }

    /// Returns `true` if `self > Self::Trusted`.
    #[must_use]
    pub const fn is_tainted(self) -> bool {
        !matches!(self, Self::Trusted)
    }

    /// Converts this 5-tier resumed taint into [`flm_agent::taint::TurnTaint`].
    #[must_use]
    pub const fn to_agent_taint(self) -> flm_agent::taint::TurnTaint {
        match self {
            Self::Trusted => flm_agent::taint::TurnTaint::Trusted,
            Self::WorkspaceLocal => flm_agent::taint::TurnTaint::WorkspaceLocal,
            Self::ExternalMcp => flm_agent::taint::TurnTaint::ExternalMcp,
            Self::UntrustedNetwork => flm_agent::taint::TurnTaint::UntrustedNetwork,
            Self::HostileQuarantined => flm_agent::taint::TurnTaint::HostileQuarantined,
        }
    }

    /// Automatically strip `Permission::{Dangerous, Network, ConfigWrite}` from headless runs (`AutoApprover`) whenever `self > Self::Trusted` (`L83.C.2`).
    #[must_use]
    pub fn filter_headless_permissions(
        self,
        permissions: &[flm_agent::Permission],
    ) -> Vec<flm_agent::Permission> {
        if !self.is_tainted() {
            return permissions.to_vec();
        }
        permissions
            .iter()
            .copied()
            .filter(|p| {
                !matches!(
                    p,
                    flm_agent::Permission::Dangerous
                        | flm_agent::Permission::Network
                        | flm_agent::Permission::ConfigWrite
                )
            })
            .collect()
    }
}

/// Reconstruct the 5-tier [`ResumedTurnTaintTier`] join-semilattice across active branch messages and checkpoint state (`L83.C.2`).
#[must_use]
pub fn derive_resumed_turn_taint_from_tree(
    tree: &ConversationTree,
    checkpoint: Option<&flm_agent::durable::DurableGenerationCheckpoint>,
) -> ResumedTurnTaintTier {
    derive_turn_taint_from_tree_excluding_pending(tree, checkpoint, &[])
}

/// [`derive_resumed_turn_taint_from_tree`] that skips the tool calls in `pending_call_ids`.
///
/// The streaming parser records a step's tool calls in the tree before they are dispatched, so
/// counting them would let a not-yet-executed `http_fetch` taint its own turn and be denied before
/// it runs. Only calls that already executed (or ran in earlier steps) contribute.
#[must_use]
pub fn derive_turn_taint_from_tree_excluding_pending(
    tree: &ConversationTree,
    checkpoint: Option<&flm_agent::durable::DurableGenerationCheckpoint>,
    pending_call_ids: &[&flm_agent::ToolCallId],
) -> ResumedTurnTaintTier {
    let mut taint = ResumedTurnTaintTier::Trusted;
    for msg in tree.active_messages() {
        for part in &msg.content {
            match part {
                ContentPart::ToolCall { id, .. } if pending_call_ids.contains(&id) => {}
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    let lower = name.to_ascii_lowercase();
                    if lower.starts_with(crate::names::MCP_TOOL_PREFIX) {
                        taint = taint.join(ResumedTurnTaintTier::ExternalMcp);
                    } else if crate::names::is_untrusted_network_tool_name(&lower) {
                        let is_trusted_local = serde_json::from_str::<serde_json::Value>(arguments)
                            .is_ok_and(|parsed_args| {
                                flm_agent::hardening::is_trusted_local_or_loopback_target(
                                    &lower,
                                    &parsed_args,
                                    "",
                                )
                            });
                        if is_trusted_local {
                            taint = taint.join(ResumedTurnTaintTier::WorkspaceLocal);
                        } else {
                            taint = taint.join(ResumedTurnTaintTier::UntrustedNetwork);
                        }
                    } else if crate::names::is_workspace_local_read_tool_name(&lower) {
                        taint = taint.join(ResumedTurnTaintTier::WorkspaceLocal);
                    }
                }
                ContentPart::ToolResult { output, .. }
                    if output.contains(flm_agent::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                        || output
                            .contains(flm_agent::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG) =>
                {
                    taint = taint.join(ResumedTurnTaintTier::HostileQuarantined);
                }
                _ => {}
            }
        }
    }
    if let Some(cp) = checkpoint
        && (cp
            .partial_assistant_text
            .contains(flm_agent::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
            || cp
                .partial_assistant_text
                .contains(flm_agent::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG))
    {
        taint = taint.join(ResumedTurnTaintTier::HostileQuarantined);
    }
    taint
}

/// Handle to an in-flight turn resumed during application startup.
#[derive(Debug)]
pub struct ResumedTurn {
    /// Turn identifier.
    pub turn_id: TurnId,
    /// Associated run identifier.
    pub run_id: RunId,
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Message identifier being continued.
    pub asst_msg_id: MessageId,
    /// Active turn event stream.
    pub stream: TurnStream,
    /// Restored 5-tier `TurnTaint` join-semilattice state (`L83.C.2`).
    pub turn_taint: ResumedTurnTaintTier,
}

/// Inspects persisted session state and resumes any in-flight turns according
/// to the degradation ladder (`docs/design/persistence_and_resume.md` §4.2).
///
/// # Errors
/// Returns [`ChatError`] if inspecting state or dispatching turns fails.
pub async fn resume_in_flight_turns(app: &ChatApp) -> Result<Vec<ResumedTurn>, ChatError> {
    let config_snapshot = app.config_service().snapshot();
    let (autoresume, max_age_secs) = match config_snapshot {
        Ok(s) => (
            s.config.session.autoresume,
            s.config.session.resume_max_age_secs,
        ),
        Err(err) => {
            tracing::warn!("failed to get config snapshot for autoresume check: {err}");
            (
                flm_config::AutoresumePolicy::default(),
                flm_config::DEFAULT_RESUME_MAX_AGE_SECS,
            )
        }
    };

    let Some(session) = app.get_session_state().await? else {
        return Ok(Vec::new());
    };

    {
        let mut kv_guard = match app.inner.runtime_persistence.radix_kv_snapshots.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for (turn_id, snap_id) in &session.radix_kv_snapshots {
            kv_guard.insert(turn_id.clone(), snap_id.clone());
        }
    }
    {
        let mut handles_guard = match app
            .inner
            .runtime_persistence
            .pending_async_tool_handles
            .write()
        {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for (turn_id, handles) in &session.pending_tool_handles {
            handles_guard.insert(turn_id.clone(), handles.clone());
        }
    }

    let in_flight_list = session.all_in_flight_turns();
    if in_flight_list.is_empty() {
        return Ok(Vec::new());
    }

    let live_turn_ids: std::collections::HashSet<TurnId> = app
        .inner
        .active_turns
        .lock()
        .await
        .keys()
        .cloned()
        .collect();

    let mut resumed_turns = Vec::with_capacity(in_flight_list.len());
    let mut updated_session = session;

    for in_flight in in_flight_list {
        if live_turn_ids.contains(&in_flight.turn_id) {
            tracing::debug!(
                turn_id = %in_flight.turn_id,
                conv_id = %in_flight.conv_id,
                "Skipping in-flight turn resume because turn is already actively running in-process"
            );
            continue;
        }
        let failed_ref = in_flight.clone();
        match resume_single_in_flight_turn(
            app,
            &mut updated_session,
            in_flight,
            autoresume,
            max_age_secs,
        )
        .await
        {
            Ok(Some(resumed)) => resumed_turns.push(resumed),
            Ok(None) => {}
            Err(err) => {
                // Isolate failures: one broken conversation/agent must never stop the other
                // in-flight turns from resuming. Degrade this turn to Interrupted so the UI
                // offers Resend/Edit instead of leaving it streaming forever.
                tracing::error!(
                    turn_id = %failed_ref.turn_id,
                    conv_id = %failed_ref.conv_id,
                    error = %err,
                    "In-flight turn resume failed; marking it interrupted and continuing with the rest"
                );
                mark_turn_interrupted_after_failed_resume(app, &mut updated_session, &failed_ref)
                    .await;
            }
        }
    }

    Ok(resumed_turns)
}

/// Best-effort degradation of a turn whose resume failed: mark its streaming assistant node as
/// [`TurnExecutionStatus::Interrupted`] and drop it from the in-flight set. Every failure here is
/// logged loudly but never propagated, so it cannot cascade into other conversations.
async fn mark_turn_interrupted_after_failed_resume(
    app: &ChatApp,
    session: &mut crate::session_state::SessionState,
    in_flight: &crate::session_state::InFlightTurnRef,
) {
    match app.get_conversation(&in_flight.conv_id).await {
        Ok(mut tree) => {
            let mut changed = false;
            for node in tree.nodes.values_mut() {
                if node.message.role == Role::Assistant
                    && node.execution_status == Some(TurnExecutionStatus::Streaming)
                {
                    node.execution_status = Some(TurnExecutionStatus::Interrupted);
                    changed = true;
                }
            }
            if changed && let Err(err) = app.save_conversation(&in_flight.conv_id, tree).await {
                tracing::error!(
                    conv_id = %in_flight.conv_id,
                    error = %err,
                    "Failed to persist Interrupted status after failed resume"
                );
            }
        }
        Err(err) => tracing::error!(
            conv_id = %in_flight.conv_id,
            error = %err,
            "Failed to load conversation to mark it interrupted after failed resume"
        ),
    }
    let removed = session.remove_in_flight(&in_flight.turn_id);
    tracing::debug!(turn_id = %in_flight.turn_id, ?removed, "Dropped failed turn from in-flight set");
    if let Err(err) = app.put_session_state(session).await {
        tracing::error!(error = %err, "Failed to persist session state after failed resume");
    }
    if let Err(err) = app.delete_checkpoint(in_flight.turn_id.as_str()).await {
        tracing::error!(
            turn_id = %in_flight.turn_id,
            error = %err,
            "Failed to delete checkpoint of turn whose resume failed"
        );
    }
}

fn reconcile_pending_async_tool_handles(
    app: &ChatApp,
    session: &mut crate::session_state::SessionState,
    turn_id: &TurnId,
    tree: &mut ConversationTree,
) {
    use flm_agent::DurableLedgerStore as _;
    let Some(handles) = session.pending_tool_handles.get_mut(turn_id) else {
        return;
    };
    let redb_snap = match app
        .inner
        .runtime_persistence
        .redb_store
        .load_ledger_snapshot()
    {
        Ok(snap) => snap,
        Err(err) => {
            tracing::warn!(error = %err, "load_ledger_snapshot failed during resume; continuing without snapshot");
            None
        }
    };
    let ledger_snap =
        redb_snap.or_else(
            || match app.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => Some(g.export_ledger_snapshot()),
                Err(poisoned) => Some(poisoned.into_inner().export_ledger_snapshot()),
            },
        );
    for handle in handles.iter_mut() {
        if matches!(
            handle.status,
            crate::session_state::PendingToolHandleStatus::InFlight
        ) {
            let resolved_output = ledger_snap
                .as_ref()
                .and_then(|snap| {
                    if let Some(task_rec) = snap.async_tasks.get(&handle.task_id)
                        && let flm_agent::DurableAsyncTaskState::Completed {
                            ref output_text, ..
                        } = task_rec.state
                    {
                        return Some(output_text.clone());
                    }
                    snap.inbox_log
                        .values()
                        .find_map(|entry| match &entry.payload {
                            flm_agent::DurableInboxPayload::AsyncToolCompleted {
                                task_id,
                                output_text,
                                ..
                            } if *task_id == handle.task_id => Some(output_text.clone()),
                            _ => None,
                        })
                })
                .unwrap_or_else(|| {
                    format!(
                        "Resumed background tool '{}' (task {}) output",
                        handle.tool_name, handle.task_id
                    )
                });
            handle.status = crate::session_state::PendingToolHandleStatus::Completed {
                output: resolved_output.clone(),
                succeeded: true,
            };
            let tool_res_ev = crate::events::ChatEvent::ToolResult {
                id: flm_agent::ToolCallId::new(&handle.tool_call_id),
                ok: true,
                preview: resolved_output,
                duration: std::time::Duration::ZERO,
            };
            if let Err(err) = tree.apply_event_to_active_message(&tool_res_ev) {
                tracing::debug!("failed applying resumed pending tool result: {err}");
            }
        } else if let crate::session_state::PendingToolHandleStatus::Completed {
            ref output,
            succeeded,
        } = handle.status
        {
            let tool_res_ev = crate::events::ChatEvent::ToolResult {
                id: flm_agent::ToolCallId::new(&handle.tool_call_id),
                ok: succeeded,
                preview: output.clone(),
                duration: std::time::Duration::ZERO,
            };
            if let Err(err) = tree.apply_event_to_active_message(&tool_res_ev) {
                tracing::debug!("failed applying completed pending tool result: {err}");
            }
        }
    }
    let mut guard = match app
        .inner
        .runtime_persistence
        .pending_async_tool_handles
        .write()
    {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.insert(turn_id.clone(), handles.clone());
}

async fn spawn_continued_in_flight_turn(
    app: &ChatApp,
    in_flight: crate::session_state::InFlightTurnRef,
    mut tree: ConversationTree,
    asst_msg_id: MessageId,
    target_model: String,
    checkpoint: flm_agent::durable::DurableGenerationCheckpoint,
    restored_taint: ResumedTurnTaintTier,
) -> ResumedTurn {
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        if !checkpoint.partial_assistant_text.is_empty() {
            let non_text_parts: Vec<ContentPart> = node
                .message
                .content
                .drain(..)
                .filter(|p| !matches!(p, ContentPart::Text(_)))
                .collect();
            node.message.content.extend(non_text_parts);
            node.message
                .content
                .push(ContentPart::Text(checkpoint.partial_assistant_text.clone()));
        }
    }

    let branch = tree.active_branch();
    let run_id = RunId::generate();
    let spec = RunSpec {
        conversation: in_flight.conv_id.clone(),
        branch,
        model: ModelRef::new("local", target_model),
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        parent: None,
        enable_thinking_override: None,
    };

    let cancel_token = flm_agent::CancellationToken::new();
    let (control_tx, control_rx) = mpsc::channel(crate::turn_control::TURN_CONTROL_CAPACITY);
    let handle = RunHandle::with_token(
        run_id.clone(),
        in_flight.turn_id.clone(),
        cancel_token.clone(),
        spec.clone(),
    );
    app.inner
        .run_registry
        .register(Arc::clone(&handle.snapshot))
        .await;
    let prev_run = app
        .inner
        .active_runs
        .lock()
        .await
        .insert(run_id.clone(), handle);
    debug_assert!(prev_run.is_none());

    let (stream_tx, stream_rx) = mpsc::channel(DEFAULT_CHANNEL_CAPACITY);
    let app_inner = Arc::clone(&app.inner);
    let conv_id = in_flight.conv_id.clone();
    let turn_id = in_flight.turn_id.clone();
    let run_id_clone = run_id.clone();
    let asst_msg_id_clone = asst_msg_id.clone();

    crate::turn_control::spawn_turn_task(
        &app.inner,
        turn_id.clone(),
        crate::turn_exec::RunTurnArgs {
            app: app_inner,
            conv_id,
            tree,
            turn_id,
            asst_msg_id: asst_msg_id_clone,
            cancel_token: cancel_token.clone(),
            control_rx: Some(control_rx),
            stream_tx,
            run_id: Some(run_id_clone),
            pre_commit_buffer: None,
            resume_checkpoint: Some(checkpoint),
            #[cfg(feature = "local-inference")]
            direct_reply_shortcut: None,
        },
        cancel_token,
        control_tx,
    )
    .await;

    ResumedTurn {
        turn_id: in_flight.turn_id,
        run_id,
        conversation_id: in_flight.conv_id,
        asst_msg_id,
        stream: TurnStream::new(stream_rx),
        turn_taint: restored_taint,
    }
}

async fn resume_single_in_flight_turn(
    app: &ChatApp,
    session: &mut crate::session_state::SessionState,
    in_flight: crate::session_state::InFlightTurnRef,
    autoresume: flm_config::AutoresumePolicy,
    max_age_secs: u64,
) -> Result<Option<ResumedTurn>, ChatError> {
    let checkpoint = app.get_checkpoint(in_flight.turn_id.as_str()).await?;

    let mut tree = match app.get_conversation(&in_flight.conv_id).await {
        Ok(t) => t,
        Err(err) => {
            tracing::warn!(
                "failed to load conversation {} for resumption: {err}",
                in_flight.conv_id
            );
            return Ok(None);
        }
    };

    reconcile_pending_async_tool_handles(app, session, &in_flight.turn_id, &mut tree);

    let asst_msg_id = if let Some(ref cursor_id) = tree.cursor {
        if let Some(node) = tree.nodes.get(cursor_id) {
            if node.message.role == Role::Assistant {
                cursor_id.clone()
            } else {
                tree.active_messages()
                    .iter()
                    .rev()
                    .find(|m| m.role == Role::Assistant)
                    .map_or_else(|| cursor_id.clone(), |m| m.id.clone())
            }
        } else {
            cursor_id.clone()
        }
    } else {
        return Ok(None);
    };

    let interrupted_tool =
        detect_interrupted_tool(&tree, &asst_msg_id, checkpoint.as_ref(), &app.tools());

    let target_model = app.resolve_target_model(&tree.preset).await;
    let ckpt_model = checkpoint.as_ref().map(|cp| cp.model_id.as_str());
    let has_kv_snapshot = checkpoint
        .as_ref()
        .is_some_and(|cp| !cp.radix_kv_snapshot_id.is_empty())
        || session
            .radix_kv_snapshots
            .get(&in_flight.turn_id)
            .is_some_and(|id| !id.is_empty());

    let now_secs = current_timestamp_secs();
    let ctx = ResumptionEvaluationContext {
        started_at_secs: in_flight.started_at_secs,
        now_secs,
        resume_max_age_secs: max_age_secs,
        policy: autoresume,
        checkpoint_model: ckpt_model,
        current_model: &target_model,
        checkpoint_prefix_key: None,
        current_prefix_key: None,
        has_kv_snapshot,
        interrupted_tool,
    };

    let action = evaluate_degradation_ladder(&ctx);
    tracing::info!(
        turn_id = %in_flight.turn_id,
        ?action,
        "resumption degradation ladder evaluated"
    );

    match action {
        DegradationAction::MarkInterrupted => {
            if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
                node.execution_status = Some(TurnExecutionStatus::Interrupted);
            }
            app.save_conversation(&in_flight.conv_id, tree).await?;
            let was_removed = session.remove_in_flight(&in_flight.turn_id);
            tracing::trace!(was_removed, turn = %in_flight.turn_id, "removed in-flight turn during resume");
            app.put_session_state(session).await?;
            app.delete_checkpoint(in_flight.turn_id.as_str()).await?;
            Ok(None)
        }
        DegradationAction::ResumePrompt { reason } => {
            if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
                node.execution_status = Some(TurnExecutionStatus::Interrupted);
                if reason == ResumePromptReason::NonIdempotentTool {
                    node.message
                        .content
                        .push(ContentPart::Text(NON_IDEMPOTENT_TOOL_NOTICE.to_owned()));
                }
            }
            let restored_taint = derive_resumed_turn_taint_from_tree(&tree, checkpoint.as_ref());
            app.save_conversation(&in_flight.conv_id, tree).await?;
            let was_removed = session.remove_in_flight(&in_flight.turn_id);
            tracing::trace!(was_removed, turn = %in_flight.turn_id, "removed in-flight turn during resume");
            app.put_session_state(session).await?;
            app.delete_checkpoint(in_flight.turn_id.as_str()).await?;

            match app
                .regenerate_turn(in_flight.conv_id.clone(), asst_msg_id)
                .await
            {
                Ok(regen) => Ok(Some(ResumedTurn {
                    turn_id: regen.turn_id,
                    run_id: regen.run_id,
                    conversation_id: in_flight.conv_id,
                    asst_msg_id: regen.asst_msg_id,
                    stream: regen.stream,
                    turn_taint: restored_taint,
                })),
                Err(err) => {
                    tracing::warn!(
                        turn_id = %in_flight.turn_id,
                        "skipping prompt regeneration on boot because model is not ready: {err}"
                    );
                    Ok(None)
                }
            }
        }
        DegradationAction::ReissueToolCall
        | DegradationAction::ContinueOutputWithKv
        | DegradationAction::ContinueOutputPrefill => {
            let restored_taint = derive_resumed_turn_taint_from_tree(&tree, checkpoint.as_ref());
            let Some(checkpoint) = checkpoint else {
                let was_removed = session.remove_in_flight(&in_flight.turn_id);
                tracing::trace!(was_removed, turn = %in_flight.turn_id, "removed in-flight turn during resume");
                app.put_session_state(session).await?;
                match app
                    .regenerate_turn(in_flight.conv_id.clone(), asst_msg_id)
                    .await
                {
                    Ok(regen) => {
                        return Ok(Some(ResumedTurn {
                            turn_id: regen.turn_id,
                            run_id: regen.run_id,
                            conversation_id: in_flight.conv_id,
                            asst_msg_id: regen.asst_msg_id,
                            stream: regen.stream,
                            turn_taint: restored_taint,
                        }));
                    }
                    Err(err) => {
                        tracing::warn!(
                            turn_id = %in_flight.turn_id,
                            "skipping continuation without checkpoint on boot: {err}"
                        );
                        return Ok(None);
                    }
                }
            };

            if action == DegradationAction::ContinueOutputWithKv {
                tracing::info!(
                    turn_id = %in_flight.turn_id,
                    snapshot_id = %checkpoint.radix_kv_snapshot_id,
                    "restoring KV snapshot for continued generation"
                );
            } else if action == DegradationAction::ContinueOutputPrefill {
                tracing::info!(
                    turn_id = %in_flight.turn_id,
                    tokens_to_prefill = checkpoint.partial_token_ids.len(),
                    "re-prefilling prompt ++ partial_token_ids for continued generation"
                );
            } else {
                tracing::info!(
                    turn_id = %in_flight.turn_id,
                    "re-issuing idempotent tool invocation on resumption"
                );
            }

            Ok(Some(
                spawn_continued_in_flight_turn(
                    app,
                    in_flight,
                    tree,
                    asst_msg_id,
                    target_model,
                    checkpoint,
                    restored_taint,
                )
                .await,
            ))
        }
    }
}
