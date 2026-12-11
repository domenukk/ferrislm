#![forbid(unsafe_code)]
//! Rust-owned conversation overview index, live activity states, unread tracking, and canonical
//! bubble-to-top ordering (`Track L95.A`, `Track L95.C`).

use std::{collections::BTreeMap, sync::RwLock};

use serde::{Deserialize, Serialize};

pub use crate::overview_details::{
    JSON_KEY_LAST_MESSAGE_AGO, JSON_KEY_LIVE_STATUS_LABEL, MAX_PREVIEW_CHARS,
    RELATIVE_TIME_JUST_NOW, RELATIVE_TIME_YESTERDAY, format_relative_time_ago, truncate_preview,
};
use crate::types::{ConversationId, ConversationSummary};

/// Returns `true` when `tool_name` is a subagent or multi-agent orchestration tool.
#[must_use]
pub fn is_subagent_tool_name(tool_name: &str) -> bool {
    matches!(
        tool_name.trim(),
        "spawn_subagent"
            | "wait_subagents"
            | "invoke_subagent"
            | "send_subagent_message"
            | "delegate_to_peer"
            | "run_workflow"
            | "swarm"
    )
}

/// Returns the current wall-clock Unix epoch timestamp in milliseconds as `u64`.
pub(crate) fn current_timestamp_millis() -> u64 {
    match u64::try_from(crate::types::current_timestamp_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::debug!(
                ?err,
                "negative wall-clock timestamp in current_timestamp_millis"
            );
            0
        }
    }
}

/// Default status label when an inference turn is running without a specific phase label.
pub const STATUS_LABEL_RUNNING: &str = "Running";
/// Default status label when a turn is queued without a specific position.
pub const STATUS_LABEL_QUEUED: &str = "Queued";
/// Default status label when tools are running without specific names.
pub const STATUS_LABEL_RUNNING_TOOLS: &str = "Running tools";
/// Default status label when waiting on an external condition or subagent.
pub const STATUS_LABEL_WAITING: &str = "Waiting";
/// Default status label when a turn failed without a preview.
pub const STATUS_LABEL_FAILED: &str = "Failed";

/// Specific human-in-the-loop decision blocking a conversation turn (`L95.A.1`, `L95.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PendingDecisionKind {
    /// Tool execution requires explicit user approval (`Decision::AskUser`).
    ToolApproval {
        /// Tool call identifier.
        call_id: String,
        /// Name of the tool requesting execution.
        tool_name: String,
        /// Human-readable risk summary or command preview.
        risk_summary: String,
    },
    /// Structured `ask_question` prompt awaiting user selection or freeform text.
    UserQuestion {
        /// Question identifier matched by `UserQuestionBroker`.
        question_id: String,
        /// Question prompt text presented to the user.
        prompt: String,
        /// Selectable option strings (`empty` when purely freeform).
        #[serde(default)]
        options: Vec<String>,
        /// Whether custom freeform text is accepted in addition to `options`.
        #[serde(default = "default_true")]
        allow_freeform: bool,
    },
    /// Child subagent escalated a permission or policy gate to the root session.
    SubagentEscalation {
        /// Escalation identifier.
        escalation_id: String,
        /// Subagent conversation/task identifier.
        subagent_id: String,
        /// Reason for escalation.
        reason: String,
    },
    /// `/plan` mode blueprint awaiting `/plan approve` promotion.
    PlanApproval {
        /// Plan identifier.
        plan_id: String,
        /// Plan title.
        title: String,
    },
}

const fn default_true() -> bool {
    true
}

impl PendingDecisionKind {
    /// Returns the unique decision identifier (`call_id`, `question_id`, `escalation_id`, or `plan_id`).
    #[must_use]
    pub const fn decision_id(&self) -> &str {
        match self {
            Self::ToolApproval { call_id, .. } => call_id.as_str(),
            Self::UserQuestion { question_id, .. } => question_id.as_str(),
            Self::SubagentEscalation { escalation_id, .. } => escalation_id.as_str(),
            Self::PlanApproval { plan_id, .. } => plan_id.as_str(),
        }
    }

    /// Returns a concise human-readable summary suitable for badges and notifications.
    #[must_use]
    pub fn summary_text(&self) -> String {
        match self {
            Self::ToolApproval {
                tool_name,
                risk_summary,
                ..
            } => format!("Approve tool `{tool_name}`: {risk_summary}"),
            Self::UserQuestion { prompt, .. } => format!("Question: {prompt}"),
            Self::SubagentEscalation {
                subagent_id,
                reason,
                ..
            } => format!("Subagent `{subagent_id}` escalation: {reason}"),
            Self::PlanApproval { title, .. } => format!("Approve plan: {title}"),
        }
    }
}

/// Real-time execution status of a conversation (`L95.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ConversationLiveState {
    /// No turn is actively running or queued.
    #[default]
    Idle,
    /// Turn is waiting in the admission queue at `position` (1-based).
    Queued {
        /// Queue position (1 = next to run).
        position: usize,
    },
    /// Model inference is actively prefilling or generating tokens.
    Inferring {
        /// Current phase (`"prefill"` or `"decode"`).
        phase: String,
        /// Number of tokens generated in the current turn so far.
        tokens_generated: usize,
    },
    /// Agent is executing one or more tool calls or child subagents.
    RunningTools {
        /// Names of currently running tool calls.
        #[serde(default)]
        active_tools: Vec<String>,
        /// Count of active background subagents.
        #[serde(default)]
        subagents_running: usize,
    },
    /// Conversation is actively waiting on an external condition, background subagent, or server backoff (`L95.A.1`).
    Waiting {
        /// Human-readable description of what the conversation is waiting for.
        reason: String,
        /// Count of active background subagents being awaited.
        #[serde(default)]
        subagents_running: usize,
    },
    /// Turn is paused awaiting a human decision (`ask_question`, tool approval, escalation, plan approval).
    AwaitingDecision {
        /// The blocking decision details.
        decision: PendingDecisionKind,
        /// UTC timestamp in milliseconds when the decision began waiting.
        since_ms: u64,
    },
    /// Most recent turn terminated with an unhandled error.
    Failed {
        /// Concise error preview string.
        error_preview: String,
    },
}

impl ConversationLiveState {
    /// Returns `true` when the conversation is blocked waiting for a user decision.
    #[must_use]
    pub const fn is_awaiting_decision(&self) -> bool {
        matches!(self, Self::AwaitingDecision { .. })
    }

    /// Returns `true` when the conversation is actively running (`Queued`, `Inferring`, `RunningTools`, or `Waiting`).
    #[must_use]
    pub const fn is_running(&self) -> bool {
        matches!(
            self,
            Self::Queued { .. }
                | Self::Inferring { .. }
                | Self::RunningTools { .. }
                | Self::Waiting { .. }
        )
    }

    /// Returns `true` when the conversation is actively running or blocked waiting for a user decision.
    #[must_use]
    pub const fn is_active_or_blocked(&self) -> bool {
        self.is_running() || self.is_awaiting_decision()
    }

    /// Computes the canonical Rust-owned live status label for UI/CLI display (`None` when `Idle`).
    #[must_use]
    pub fn status_label(&self) -> Option<String> {
        match self {
            Self::Idle => None,
            Self::Queued { position } => Some(if *position > 0 {
                format!("{STATUS_LABEL_QUEUED} (#{position})")
            } else {
                STATUS_LABEL_QUEUED.to_owned()
            }),
            Self::Inferring {
                phase,
                tokens_generated,
            } => {
                let clean_phase = phase.trim();
                let base = if clean_phase.is_empty() {
                    STATUS_LABEL_RUNNING
                } else {
                    clean_phase
                };
                if *tokens_generated > 0 {
                    Some(format!("{base} ({tokens_generated} tok)"))
                } else {
                    Some(base.to_owned())
                }
            }
            Self::RunningTools {
                active_tools,
                subagents_running,
            } => {
                let joined = active_tools
                    .iter()
                    .map(|t| t.trim())
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join(", ");
                if *subagents_running > 0 && joined.is_empty() {
                    let suffix = if *subagents_running == 1 { "" } else { "s" };
                    Some(format!("Running {subagents_running} subagent{suffix}"))
                } else if *subagents_running > 0 {
                    let suffix = if *subagents_running == 1 { "" } else { "s" };
                    Some(format!("{joined} · {subagents_running} subagent{suffix}"))
                } else if !joined.is_empty() {
                    Some(format!("Running {joined}"))
                } else {
                    Some(STATUS_LABEL_RUNNING_TOOLS.to_owned())
                }
            }
            Self::Waiting {
                reason,
                subagents_running,
            } => {
                let clean_reason = reason.trim();
                if clean_reason.is_empty() && *subagents_running > 0 {
                    let suffix = if *subagents_running == 1 { "" } else { "s" };
                    Some(format!("Waiting for {subagents_running} subagent{suffix}"))
                } else if clean_reason.is_empty() {
                    Some(STATUS_LABEL_WAITING.to_owned())
                } else {
                    Some(clean_reason.to_owned())
                }
            }
            Self::AwaitingDecision { decision, .. } => Some(decision.summary_text()),
            Self::Failed { error_preview } => {
                let clean_err = error_preview.trim();
                if clean_err.is_empty() {
                    Some(STATUS_LABEL_FAILED.to_owned())
                } else {
                    Some(format!("{STATUS_LABEL_FAILED}: {clean_err}"))
                }
            }
        }
    }

    /// Converts a [`crate::nerd_stats::LiveInferencePhase`] and active subagent count into a [`ConversationLiveState`].
    #[must_use]
    pub fn from_live_inference_phase(
        phase: &crate::nerd_stats::LiveInferencePhase,
        active_subagents: usize,
    ) -> Self {
        use crate::nerd_stats::LiveInferencePhase;
        match phase {
            LiveInferencePhase::SpawningSubagent { role, .. } => Self::RunningTools {
                active_tools: vec![role.clone()],
                subagents_running: active_subagents.max(1),
            },
            LiveInferencePhase::AwaitingSubagent { role, .. } => Self::Waiting {
                reason: format!("Waiting for subagent {role}"),
                subagents_running: active_subagents.max(1),
            },
            LiveInferencePhase::ExecutingTool { tool_name, .. } => {
                if tool_name.trim() == "wait_subagents" {
                    Self::Waiting {
                        reason: "Waiting for subagents".to_owned(),
                        subagents_running: active_subagents.max(1),
                    }
                } else if is_subagent_tool_name(tool_name) {
                    Self::RunningTools {
                        active_tools: vec![tool_name.clone()],
                        subagents_running: active_subagents.max(1),
                    }
                } else {
                    Self::RunningTools {
                        active_tools: vec![tool_name.clone()],
                        subagents_running: active_subagents,
                    }
                }
            }
            LiveInferencePhase::ServerBackoffRetry { .. }
            | LiveInferencePhase::ServerRateLimited { .. }
            | LiveInferencePhase::ServerFailoverToLocal { .. } => Self::Waiting {
                reason: phase.format_status_line(),
                subagents_running: active_subagents,
            },
            LiveInferencePhase::ServerUnreachable { reason, .. } => Self::Failed {
                error_preview: reason.clone(),
            },
            LiveInferencePhase::DecodingTokens {
                generated_tokens, ..
            } => Self::Inferring {
                phase: phase.badge_label(),
                tokens_generated: *generated_tokens as usize,
            },
            LiveInferencePhase::MountingWeights { .. }
            | LiveInferencePhase::WarmingUp { .. }
            | LiveInferencePhase::TokenizingPrompt { .. }
            | LiveInferencePhase::RestoringPrefix { .. }
            | LiveInferencePhase::PrefillingKvCache { .. }
            | LiveInferencePhase::RoutingMoeExperts { .. }
            | LiveInferencePhase::CompactingContext { .. }
            | LiveInferencePhase::PreAgentTriage { .. }
            | LiveInferencePhase::ConnectingToServer { .. }
            | LiveInferencePhase::OsNpuInferring { .. } => Self::Inferring {
                phase: phase.badge_label(),
                tokens_generated: 0,
            },
        }
    }
}

/// Unread state badge for a conversation in the sidebar overview (`L95.A.1`, `L95.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnreadBadgeKind {
    /// All completed turns have been viewed by the user.
    #[default]
    None,
    /// One or more turns completed while the conversation was unfocused.
    CompletedUnread,
    /// Conversation is currently blocked on a user decision (`AwaitingDecision`).
    DecisionRequired,
    /// A turn failed while the conversation was unfocused.
    ErrorUnread,
}

/// Thread-safe Rust-owned conversation overview state and focus tracker (`L95.A.1`, `L95.C.1`).
#[derive(Debug, Default)]
pub struct ConversationOverviewIndex {
    summaries: RwLock<BTreeMap<ConversationId, ConversationSummary>>,
    focused_conversation: RwLock<Option<ConversationId>>,
}

impl ConversationOverviewIndex {
    /// Creates an empty [`ConversationOverviewIndex`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn summaries_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<ConversationId, ConversationSummary>> {
        self.summaries
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    fn summaries_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<ConversationId, ConversationSummary>> {
        self.summaries
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    fn focused_read(&self) -> std::sync::RwLockReadGuard<'_, Option<ConversationId>> {
        self.focused_conversation
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    fn focused_write(&self) -> std::sync::RwLockWriteGuard<'_, Option<ConversationId>> {
        self.focused_conversation
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    /// Returns the currently focused conversation ID, if any.
    #[must_use]
    pub fn focused_conversation(&self) -> Option<ConversationId> {
        self.focused_read().clone()
    }

    /// Returns `true` if `conv_id` is currently focused in the active UI/CLI client.
    #[must_use]
    pub fn is_focused(&self, conv_id: &ConversationId) -> bool {
        self.focused_read().as_ref() == Some(conv_id)
    }

    /// Inserts or merges a [`ConversationSummary`] into the index, preserving runtime live/unread
    /// fields if the incoming summary has default values and an entry already exists.
    pub fn upsert_from_store(&self, incoming: ConversationSummary) -> ConversationSummary {
        let mut map = self.summaries_write();
        let entry = map
            .entry(incoming.id.clone())
            .or_insert_with(|| incoming.clone());
        entry.title.clone_from(&incoming.title);
        entry.created_at = incoming.created_at;
        entry.updated_at = incoming.updated_at;
        entry.message_count = incoming.message_count;
        entry.active_branch.clone_from(&incoming.active_branch);
        entry.preset.clone_from(&incoming.preset);
        if incoming.last_activity_at_ms > entry.last_activity_at_ms {
            entry.last_activity_at_ms = incoming.last_activity_at_ms;
        } else if entry.last_activity_at_ms == 0 {
            entry.last_activity_at_ms = incoming.updated_at.saturating_mul(1000);
        }
        if incoming.is_pinned {
            entry.is_pinned = true;
        }
        if incoming.is_archived {
            entry.is_archived = true;
        }
        if incoming.live_state != ConversationLiveState::Idle
            || !entry.live_state.is_active_or_blocked()
        {
            entry.live_state = incoming.live_state;
        }
        if incoming.unread_badge != UnreadBadgeKind::None
            && entry.unread_badge != UnreadBadgeKind::DecisionRequired
        {
            entry.unread_badge = incoming.unread_badge;
        }
        if incoming.unread_turn_count > entry.unread_turn_count {
            entry.unread_turn_count = incoming.unread_turn_count;
        }
        if incoming.last_read_at_ms > entry.last_read_at_ms {
            entry.last_read_at_ms = incoming.last_read_at_ms;
        }
        if incoming.last_read_message_id.is_some() {
            entry.last_read_message_id = incoming.last_read_message_id;
        }
        if incoming.total_prompt_tokens > 0 {
            entry.total_prompt_tokens = incoming.total_prompt_tokens;
        }
        if incoming.total_completion_tokens > 0 {
            entry.total_completion_tokens = incoming.total_completion_tokens;
        }
        if incoming.tokens_per_second > 0 {
            entry.tokens_per_second = incoming.tokens_per_second;
        }
        if incoming.ttft_ms > 0 {
            entry.ttft_ms = incoming.ttft_ms;
        }
        if incoming
            .last_message_preview
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            entry.last_message_preview = incoming.last_message_preview;
        }
        let out = entry.clone();
        drop(map);
        out
    }

    /// Replaces the entry for `summary.id` unconditionally and returns it.
    pub fn replace_summary(&self, summary: ConversationSummary) -> ConversationSummary {
        let mut map = self.summaries_write();
        map.insert(summary.id.clone(), summary.clone());
        summary
    }

    /// Updates the title of `conv_id` in the overview index, returning the updated summary if found.
    pub fn update_title(
        &self,
        conv_id: &ConversationId,
        title: &str,
    ) -> Option<ConversationSummary> {
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        title.clone_into(&mut summary.title);
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Removes a conversation from the index.
    pub fn remove(&self, conv_id: &ConversationId) {
        let mut map = self.summaries_write();
        map.remove(conv_id);
    }

    /// Clears all indexed conversation summaries and resets the focused conversation.
    pub fn clear(&self) {
        self.summaries_write().clear();
        *self.focused_write() = None;
    }

    /// Retains only the conversation summaries matching `predicate`.
    pub fn retain<F>(&self, mut predicate: F)
    where
        F: FnMut(&ConversationId) -> bool,
    {
        self.summaries_write().retain(|id, _| predicate(id));
    }

    /// Gets a snapshot of a single conversation summary if present.
    #[must_use]
    pub fn get(&self, conv_id: &ConversationId) -> Option<ConversationSummary> {
        self.summaries_read().get(conv_id).cloned()
    }

    /// Lists all indexed summaries sorted by [`ConversationSummary::cmp_overview_order`].
    #[must_use]
    pub fn list_sorted(&self) -> Vec<ConversationSummary> {
        let mut list: Vec<ConversationSummary> = self.summaries_read().values().cloned().collect();
        list.sort_by(ConversationSummary::cmp_overview_order);
        list
    }

    /// Lists all non-archived summaries sorted by [`ConversationSummary::cmp_overview_order`].
    #[must_use]
    pub fn list_active_sorted(&self) -> Vec<ConversationSummary> {
        let mut list: Vec<ConversationSummary> = self
            .summaries_read()
            .values()
            .filter(|c| !c.is_archived)
            .cloned()
            .collect();
        list.sort_by(ConversationSummary::cmp_overview_order);
        list
    }

    /// Lists all archived summaries sorted by [`ConversationSummary::cmp_overview_order`].
    #[must_use]
    pub fn list_archived_sorted(&self) -> Vec<ConversationSummary> {
        let mut list: Vec<ConversationSummary> = self
            .summaries_read()
            .values()
            .filter(|c| c.is_archived)
            .cloned()
            .collect();
        list.sort_by(ConversationSummary::cmp_overview_order);
        list
    }

    /// Updates the live execution state of `conv_id` and bumps `last_activity_at_ms`.
    pub fn set_live_state(
        &self,
        conv_id: &ConversationId,
        live_state: ConversationLiveState,
        preview: Option<String>,
    ) -> Option<ConversationSummary> {
        let now_ms = current_timestamp_millis();
        let is_focused = self.is_focused(conv_id);
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.last_activity_at_ms = now_ms.max(summary.last_activity_at_ms + 1);
        summary.updated_at = summary.last_activity_at_ms.div_euclid(1000);
        if let Some(p) = preview
            && !p.trim().is_empty()
        {
            summary.last_message_preview = Some(truncate_preview(&p));
        }
        match &live_state {
            ConversationLiveState::AwaitingDecision { .. } => {
                summary.unread_badge = UnreadBadgeKind::DecisionRequired;
            }
            ConversationLiveState::Failed { .. } => {
                if !is_focused {
                    summary.unread_badge = UnreadBadgeKind::ErrorUnread;
                    summary.unread_turn_count = summary.unread_turn_count.saturating_add(1);
                }
            }
            ConversationLiveState::Idle => {
                if summary.unread_badge == UnreadBadgeKind::DecisionRequired {
                    summary.unread_badge = if summary.unread_turn_count > 0 && !is_focused {
                        UnreadBadgeKind::CompletedUnread
                    } else {
                        UnreadBadgeKind::None
                    };
                }
            }
            ConversationLiveState::Queued { .. }
            | ConversationLiveState::Inferring { .. }
            | ConversationLiveState::RunningTools { .. }
            | ConversationLiveState::Waiting { .. } => {
                if summary.unread_badge == UnreadBadgeKind::DecisionRequired {
                    summary.unread_badge = UnreadBadgeKind::None;
                }
            }
        }
        summary.live_state = live_state;
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Records completion of an assistant turn on `conv_id`.
    /// If `conv_id` is unfocused, increments `unread_turn_count` and sets `CompletedUnread`.
    pub fn record_turn_completed(
        &self,
        conv_id: &ConversationId,
        assistant_preview: Option<&str>,
    ) -> Option<ConversationSummary> {
        let now_ms = current_timestamp_millis();
        let is_focused = self.is_focused(conv_id);
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.last_activity_at_ms = now_ms.max(summary.last_activity_at_ms + 1);
        summary.updated_at = summary.last_activity_at_ms.div_euclid(1000);
        summary.live_state = ConversationLiveState::Idle;
        if let Some(text) = assistant_preview
            && !text.trim().is_empty()
        {
            summary.last_message_preview = Some(truncate_preview(text));
        }
        if is_focused {
            summary.unread_turn_count = 0;
            summary.unread_badge = UnreadBadgeKind::None;
            summary.last_read_at_ms = summary.last_activity_at_ms;
        } else {
            summary.unread_turn_count = summary.unread_turn_count.saturating_add(1);
            summary.unread_badge = UnreadBadgeKind::CompletedUnread;
        }
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Marks `conv_id` as read (`unread_turn_count = 0`, `last_read_at_ms = now_ms`).
    pub fn mark_read(&self, conv_id: &ConversationId) -> Option<ConversationSummary> {
        self.mark_read_at(conv_id, None)
    }

    /// Marks `conv_id` as read at a specific message (`last_read_message_id = message_id`, `unread_turn_count = 0`, `last_read_at_ms = now_ms`).
    pub fn mark_read_at(
        &self,
        conv_id: &ConversationId,
        message_id: Option<crate::types::MessageId>,
    ) -> Option<ConversationSummary> {
        let now_ms = current_timestamp_millis();
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.unread_turn_count = 0;
        summary.last_read_at_ms = now_ms.max(summary.last_activity_at_ms);
        if message_id.is_some() {
            summary.last_read_message_id = message_id;
        }
        if !summary.live_state.is_awaiting_decision() {
            summary.unread_badge = UnreadBadgeKind::None;
        }
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Marks `conv_id` as unread (`unread_turn_count >= 1`, `unread_badge = CompletedUnread` unless awaiting decision).
    pub fn mark_unread(&self, conv_id: &ConversationId) -> Option<ConversationSummary> {
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.unread_turn_count = summary.unread_turn_count.max(1);
        if !summary.live_state.is_awaiting_decision() {
            summary.unread_badge = UnreadBadgeKind::CompletedUnread;
        }
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Sets the currently focused conversation (`Some(id)` or `None`) and automatically clears
    /// unread completion badges on the newly focused conversation (`L95.C.1`).
    pub fn set_focus(&self, focused: Option<ConversationId>) -> Option<ConversationSummary> {
        let target = focused.clone();
        *self.focused_write() = focused;
        target.as_ref().and_then(|conv_id| self.mark_read(conv_id))
    }

    /// Pins or unpins `conv_id` in the conversation overview (`L95.A.1`).
    pub fn set_pinned(
        &self,
        conv_id: &ConversationId,
        pinned: bool,
    ) -> Option<ConversationSummary> {
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.is_pinned = pinned;
        if pinned {
            summary.is_archived = false;
        }
        let out = summary.clone();
        drop(map);
        Some(out)
    }

    /// Archives or unarchives `conv_id` in the conversation overview.
    /// Archiving a conversation automatically unpins it from the active top list.
    pub fn set_archived(
        &self,
        conv_id: &ConversationId,
        archived: bool,
    ) -> Option<ConversationSummary> {
        let mut map = self.summaries_write();
        let summary = map.get_mut(conv_id)?;
        summary.is_archived = archived;
        if archived {
            summary.is_pinned = false;
        }
        let out = summary.clone();
        drop(map);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BranchId, PresetId};

    fn make_conv(id: &str, activity_ms: u64, is_pinned: bool) -> ConversationSummary {
        ConversationSummary {
            id: ConversationId::new(id),
            title: format!("Chat {id}"),
            created_at: 1,
            updated_at: activity_ms.div_euclid(1000),
            message_count: 2,
            active_branch: BranchId::new("main"),
            preset: PresetId::new("default"),
            last_activity_at_ms: activity_ms,
            is_pinned,
            is_archived: false,
            live_state: ConversationLiveState::Idle,
            unread_badge: UnreadBadgeKind::None,
            unread_turn_count: 0,
            last_read_at_ms: 0,
            last_message_preview: None,
            last_read_message_id: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            tokens_per_second: 0,
            ttft_ms: 0,
        }
    }

    #[test]
    fn test_pinned_stay_at_top_and_active_unpinned_agents_trickle_to_top_and_archive() {
        let index = ConversationOverviewIndex::new();
        index.replace_summary(make_conv("old_unpinned", 1_000, false));
        index.replace_summary(make_conv("recent_unpinned", 5_000, false));
        index.replace_summary(make_conv("pinned_chat", 2_000, true));

        // Initially: `pinned_chat` is #1, `recent_unpinned` is #2, `old_unpinned` is #3.
        let initial: Vec<String> = index
            .list_active_sorted()
            .into_iter()
            .map(|c| c.id.as_str().to_owned())
            .collect();
        assert_eq!(
            initial,
            vec!["pinned_chat", "recent_unpinned", "old_unpinned"]
        );

        // Now `old_unpinned` starts an active agent / tool execution -> it MUST trickle to the top of unpinned (#2, right under `pinned_chat`)!
        index.set_live_state(
            &ConversationId::new("old_unpinned"),
            ConversationLiveState::RunningTools {
                active_tools: vec!["file_read".to_owned()],
                subagents_running: 1,
            },
            Some("Running file_read...".to_owned()),
        );
        let after_active: Vec<String> = index
            .list_active_sorted()
            .into_iter()
            .map(|c| c.id.as_str().to_owned())
            .collect();
        assert_eq!(
            after_active,
            vec!["pinned_chat", "old_unpinned", "recent_unpinned"]
        );

        // Archiving `recent_unpinned` removes it from `list_active_sorted` and places it in `list_archived_sorted`.
        index.set_archived(&ConversationId::new("recent_unpinned"), true);
        let active_after_archive: Vec<String> = index
            .list_active_sorted()
            .into_iter()
            .map(|c| c.id.as_str().to_owned())
            .collect();
        assert_eq!(active_after_archive, vec!["pinned_chat", "old_unpinned"]);
        assert_eq!(index.list_archived_sorted().len(), 1);
        assert_eq!(
            index.list_archived_sorted()[0].id.as_str(),
            "recent_unpinned"
        );
    }

    #[test]
    fn test_live_state_from_inference_phase_and_empty_preview_preservation() {
        use crate::nerd_stats::LiveInferencePhase;
        let subagent_state = ConversationLiveState::from_live_inference_phase(
            &LiveInferencePhase::SpawningSubagent {
                role: "Auditor".to_owned(),
                run_id: "run_0".to_owned(),
                model_id: "pro".to_owned(),
            },
            2,
        );
        assert_eq!(
            subagent_state,
            ConversationLiveState::RunningTools {
                active_tools: vec!["Auditor".to_owned()],
                subagents_running: 2,
            }
        );
        assert_eq!(
            subagent_state.status_label().as_deref(),
            Some("Auditor · 2 subagents")
        );

        let waiting_state = ConversationLiveState::from_live_inference_phase(
            &LiveInferencePhase::AwaitingSubagent {
                role: "Verifier".to_owned(),
                run_id: "run_1".to_owned(),
            },
            1,
        );
        assert!(matches!(
            waiting_state,
            ConversationLiveState::Waiting {
                subagents_running: 1,
                ..
            }
        ));

        let index = ConversationOverviewIndex::new();
        let mut initial = make_conv("c_preserve", 10_000, false);
        initial.last_message_preview = Some("User prompt: check kernel".to_owned());
        index.replace_summary(initial);

        // Passing an empty preview string must NOT overwrite the existing non-empty preview.
        let updated = index
            .set_live_state(
                &ConversationId::new("c_preserve"),
                ConversationLiveState::Inferring {
                    phase: "Prefilling".to_owned(),
                    tokens_generated: 0,
                },
                Some("   ".to_owned()),
            )
            .expect("exists");
        assert_eq!(
            updated.last_message_preview.as_deref(),
            Some("User prompt: check kernel")
        );
    }

    #[test]
    fn test_conversation_tree_summary_preserves_user_preview_when_assistant_placeholder_empty() {
        let mut tree = crate::ConversationTree::new(
            ConversationId::new("tree_conv"),
            PresetId::new("default"),
        );
        let u_id = tree
            .append_user_message("Fix the memory leak in parser.rs".to_owned(), Vec::new())
            .expect("append user");
        let a_id = tree
            .append_assistant_message(String::new())
            .expect("append empty assistant placeholder");
        assert_ne!(u_id, a_id);

        let summary = tree.summary();
        assert_eq!(
            summary.last_message_preview.as_deref(),
            Some("Fix the memory leak in parser.rs")
        );
        assert!(summary.last_activity_at_ms > 0);
    }

    #[test]
    fn test_upsert_from_store_preserves_awaiting_decision_and_decision_required_badge() {
        let index = ConversationOverviewIndex::new();
        let conv_id = ConversationId::new("decision_conv");
        index.replace_summary(make_conv("decision_conv", 1_000, false));
        let decision = PendingDecisionKind::ToolApproval {
            call_id: "call_1".to_owned(),
            tool_name: "bash".to_owned(),
            risk_summary: "run rm".to_owned(),
        };
        index.set_live_state(
            &conv_id,
            ConversationLiveState::AwaitingDecision {
                decision: decision.clone(),
                since_ms: 2_000,
            },
            Some("Approve tool `bash`".to_owned()),
        );

        let store_summary = make_conv("decision_conv", 3_000, false);
        let merged = index.upsert_from_store(store_summary);
        assert_eq!(
            merged.live_state,
            ConversationLiveState::AwaitingDecision {
                decision,
                since_ms: 2_000,
            }
        );
        assert_eq!(merged.unread_badge, UnreadBadgeKind::DecisionRequired);
    }
}
