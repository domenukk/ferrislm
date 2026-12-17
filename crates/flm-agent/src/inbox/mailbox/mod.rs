#![forbid(unsafe_code)]
//! Inter-Agent Message Queues (`AgentMailboxHub`), Cross-Trajectory Introspection
//! (`TrajectoryIntrospector`), and Universal `#[llm_tool]` Output Budget Cap (`ToolOutputBudgetGuard`).
//!
//! Ensures:
//! 1. Subagents can send structured messages/reports to their parent (`AgentMessageTarget::SubagentToParent`),
//!    and peer agents can message each other directly by trajectory ID (`AgentMessageTarget::ByTrajectoryId`)
//!    or run ID (`AgentMessageTarget::ByRunId`).
//! 2. Agents can introspect other agents' trajectories (`list_trajectories`, `grep_trajectories`,
//!    `read_trajectory_slice` — including which model each trajectory/turn used).
//! 3. Every `#[llm_tool]` output and inter-agent payload is strictly capped well below the active
//!    context window via [`ToolOutputBudgetGuard`], emitting an explicit
//!    `<{skipped_bytes} bytes have been skipped from output>` warning when truncated.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

/// Default maximum bytes returned by any single `#[llm_tool]` invocation (12 KiB, ~3,000 tokens),
/// kept strictly way below the model's context window size.
pub const DEFAULT_TOOL_OUTPUT_CAP_BYTES: usize = 12 * 1024;

/// Minimum allowed cap in bytes for a tool output guard (256 bytes).
pub const MIN_TOOL_OUTPUT_CAP_BYTES: usize = 256;

/// Maximum number of turns retained in RAM per trajectory in [`AgentMailboxHub`].
pub(crate) const MAX_INTROSPECTED_TURNS_PER_TRAJECTORY: usize = 128;

/// Result of passing a raw `#[llm_tool]` output through [`ToolOutputBudgetGuard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TruncatedToolOutput {
    /// Output string safe to inject into the agent's context window.
    pub content: String,
    /// Original byte length before truncation.
    pub original_bytes: usize,
    /// Number of bytes skipped from the middle of the output (`0` if untruncated).
    pub skipped_bytes: usize,
    /// True if the output exceeded the cap and was truncated.
    pub was_truncated: bool,
    /// Byte offset where the skipped region started (for follow-up `read_trajectory_slice` / `view_file` pagination).
    pub skipped_start_offset: usize,
    /// Byte offset where the skipped region ended.
    pub skipped_end_offset: usize,
}

/// Mandatory output-capping guard applied to all `#[llm_tool]` executions and trajectory reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutputBudgetGuard {
    /// Maximum output bytes allowed for a single tool response.
    pub max_output_bytes: usize,
}

impl Default for ToolOutputBudgetGuard {
    fn default() -> Self {
        Self {
            max_output_bytes: DEFAULT_TOOL_OUTPUT_CAP_BYTES,
        }
    }
}

impl ToolOutputBudgetGuard {
    /// Creates a new budget guard capped at `max_output_bytes`, clamped so it never exceeds
    /// `1/8` of the active context window's approximate byte capacity (`context_window_tokens * 4 / 8`).
    #[must_use]
    pub fn for_context_window(configured_max_bytes: usize, context_window_tokens: usize) -> Self {
        let context_eighth_bytes = context_window_tokens.saturating_mul(4).div_euclid(8);
        let effective = configured_max_bytes
            .min(context_eighth_bytes.max(MIN_TOOL_OUTPUT_CAP_BYTES))
            .max(MIN_TOOL_OUTPUT_CAP_BYTES);
        Self {
            max_output_bytes: effective,
        }
    }

    /// Truncates `raw_output` if it exceeds `self.max_output_bytes`, preserving the head (~70%)
    /// and tail (~20%) on valid UTF-8 character boundaries and inserting an explicit
    /// `<{skipped} bytes have been skipped from output>` warning banner.
    #[must_use]
    pub fn enforce(&self, raw_output: &str) -> TruncatedToolOutput {
        let total_bytes = raw_output.len();
        let cap = self.max_output_bytes.max(MIN_TOOL_OUTPUT_CAP_BYTES);
        if total_bytes <= cap {
            return TruncatedToolOutput {
                content: raw_output.to_owned(),
                original_bytes: total_bytes,
                skipped_bytes: 0,
                was_truncated: false,
                skipped_start_offset: total_bytes,
                skipped_end_offset: total_bytes,
            };
        }

        let head_budget = (cap * 70).div_euclid(100);
        let tail_budget = (cap * 20).div_euclid(100);
        let head_end = floor_utf8_boundary(raw_output, head_budget);
        let tail_start = ceil_utf8_boundary(
            raw_output,
            total_bytes.saturating_sub(tail_budget).max(head_end),
        );
        let skipped_bytes = tail_start.saturating_sub(head_end);

        let warning_banner = format!(
            "\n<{skipped_bytes} bytes have been skipped from output (total: {total_bytes} bytes, tool output cap: {cap} bytes way below context window; use start_byte_offset={head_end} to read the skipped slice)>\n",
        );

        let mut content =
            String::with_capacity(head_end + warning_banner.len() + (total_bytes - tail_start));
        if let Some(head_slice) = raw_output.get(..head_end) {
            content.push_str(head_slice);
        }
        content.push_str(&warning_banner);
        if let Some(tail_slice) = raw_output.get(tail_start..) {
            content.push_str(tail_slice);
        }

        TruncatedToolOutput {
            content,
            original_bytes: total_bytes,
            skipped_bytes,
            was_truncated: true,
            skipped_start_offset: head_end,
            skipped_end_offset: tail_start,
        }
    }
}

const fn floor_utf8_boundary(s: &str, index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    let mut i = index;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

const fn ceil_utf8_boundary(s: &str, index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    let mut i = index;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Addressing mode for inter-agent message queues.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "channel_kind", rename_all = "snake_case")]
pub enum AgentMessageTarget {
    /// Specialized channel from a spawned subagent back to its parent orchestrator run.
    SubagentToParent {
        /// Child subagent run identifier.
        subagent_run_id: String,
        /// Parent orchestrator run identifier.
        parent_run_id: String,
        /// True if this message concludes the subagent's task (`report_to_parent`).
        is_final_report: bool,
    },
    /// Peer-to-peer message sent from one agent trajectory to another by Trajectory / Conversation ID.
    ByTrajectoryId {
        /// Sender trajectory (`ConversationId`).
        from_trajectory_id: String,
        /// Recipient trajectory (`ConversationId`).
        to_trajectory_id: String,
    },
    /// Direct message sent between active agent runs by `RunId`.
    ByRunId {
        /// Sender run identifier.
        from_run_id: String,
        /// Recipient run identifier.
        to_run_id: String,
    },
}

/// Delivery priority for queued inter-agent messages.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum AgentMessagePriority {
    /// Normal priority: delivered at the recipient's next step boundary or turn wakeup.
    #[default]
    Normal,
    /// High priority: wakes an idle trajectory immediately or injects at the very next tool gap.
    High,
}

/// Envelope stored in an agent's message queue (`AgentMailboxHub`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentQueuedMessage {
    /// Unique message identifier.
    pub id: String,
    /// Routing target (Subagent->Parent, Trajectory->Trajectory, or Run->Run).
    pub target: AgentMessageTarget,
    /// Model identifier of the sending agent (e.g. `"edge0-8b"`, `"edge0-35b"`).
    pub sender_model_id: String,
    /// Optional explicit model requested for the recipient turn to save tokens (or `None` for recipient default).
    /// Must be permitted by the user's explicit `allowed_models` setting.
    pub target_model_override: Option<String>,
    /// Delivery priority.
    pub priority: AgentMessagePriority,
    /// Steering mode governing how and when this message takes effect (`L158.A.1`).
    #[serde(default)]
    pub mode: SteerMode,
    /// Budget-capped message body (`ToolOutputBudgetGuard` enforced).
    pub content: String,
    /// True if the message body was truncated by [`ToolOutputBudgetGuard`].
    pub was_truncated: bool,
}

/// Error returned when an inter-agent message violates policy or settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MailboxError {
    /// The sending agent requested a target model that is not in the user's explicit `allowed_models` settings.
    ModelNotAllowedBySettings {
        /// The model identifier requested by the agent.
        requested: String,
        /// The list of models explicitly allowed by the user in settings.
        allowed: Vec<String>,
    },
}

impl std::fmt::Display for MailboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelNotAllowedBySettings { requested, allowed } => {
                write!(
                    f,
                    "Model '{requested}' is not permitted by user settings (allowed_models: {allowed:?})"
                )
            }
        }
    }
}

impl std::error::Error for MailboxError {}

/// Snapshot of a trajectory's metadata and turns for cross-agent introspection (`list_trajectories`,
/// `grep_trajectories`, `read_trajectory_slice`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntrospectedTrajectoryRecord {
    /// Unique trajectory identifier (`ConversationId`).
    pub trajectory_id: String,
    /// Optional parent trajectory identifier if spawned as a subagent.
    pub parent_trajectory_id: Option<String>,
    /// Human-readable title or subagent role.
    pub title: String,
    /// Primary or currently active model identifier (e.g. `"edge0-35b"`, `"edge0-8b"`).
    pub active_model_id: String,
    /// Chronological list of all model IDs used across turns in this trajectory.
    pub models_used: Vec<String>,
    /// Recorded turns `(turn_index, role, model_id, content)`.
    pub turns: Vec<IntrospectedTurnSlice>,
}

/// Single turn entry inside an [`IntrospectedTrajectoryRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntrospectedTurnSlice {
    /// 0-based turn index.
    pub turn_index: usize,
    /// Role (`"user"`, `"assistant"`, `"tool"`, `"subagent_report"`).
    pub role: String,
    /// Model that produced or processed this turn.
    pub model_id: String,
    /// Text content of the turn.
    pub content: String,
    /// Creation timestamp in Unix milliseconds (`0` when not recorded).
    #[serde(default)]
    pub timestamp_ms: u64,
}

/// Default model identifier recorded on inter-agent messages when no active model is registered (`L158.A.1`).
pub const DEFAULT_ACTIVE_MODEL_ID: &str = "flm-default";

/// Thread-safe hub managing specialized Subagent->Parent queues, Trajectory->Trajectory queues,
/// and budget-capped cross-trajectory introspection.
#[derive(Debug, Clone, Default)]
pub struct AgentMailboxHub {
    pub(crate) inner: Arc<Mutex<MailboxHubState>>,
    budget_guard: ToolOutputBudgetGuard,
    pub(crate) inbox: Option<crate::inbox::AgentInbox>,
}

#[derive(Debug)]
pub(crate) struct MailboxHubState {
    pub(crate) parent_queues: BTreeMap<String, VecDeque<AgentQueuedMessage>>,
    pub(crate) trajectory_queues: BTreeMap<String, VecDeque<AgentQueuedMessage>>,
    pub(crate) run_queues: BTreeMap<String, VecDeque<AgentQueuedMessage>>,
    pub(crate) trajectories: BTreeMap<String, IntrospectedTrajectoryRecord>,
    pub(crate) agent_directory: BTreeMap<String, AgentDirectoryEntry>,
    pub(crate) role_handles: BTreeMap<String, String>,
    pub(crate) parent_role_handles: BTreeMap<(String, String), String>,
    pub(crate) role_counts_by_parent: BTreeMap<(String, String), usize>,
    pub(crate) active_model_id: String,
    allowed_models: Vec<String>,
    next_msg_seq: u64,
}

impl Default for MailboxHubState {
    fn default() -> Self {
        Self {
            parent_queues: BTreeMap::new(),
            trajectory_queues: BTreeMap::new(),
            run_queues: BTreeMap::new(),
            trajectories: BTreeMap::new(),
            agent_directory: BTreeMap::new(),
            role_handles: BTreeMap::new(),
            parent_role_handles: BTreeMap::new(),
            role_counts_by_parent: BTreeMap::new(),
            active_model_id: DEFAULT_ACTIVE_MODEL_ID.to_owned(),
            allowed_models: Vec::new(),
            next_msg_seq: 0,
        }
    }
}

impl AgentMailboxHub {
    /// Creates a new `AgentMailboxHub` with the specified per-tool output byte cap.
    #[must_use]
    pub fn new(budget_guard: ToolOutputBudgetGuard) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MailboxHubState::default())),
            budget_guard,
            inbox: None,
        }
    }

    /// Connects this [`AgentMailboxHub`] to [`crate::inbox::AgentInbox`] so `send` delivers
    /// [`crate::inbox::AgentInboxMessage::PeerAgentMessage`] directly into `RunInboxSlot` (`L72.B.7`).
    #[must_use]
    pub fn with_inbox(mut self, inbox: crate::inbox::AgentInbox) -> Self {
        self.inbox = Some(inbox);
        self
    }

    /// Sends a steering or peer message directly to `recipient_run_id` and delivers
    /// [`crate::inbox::AgentInboxMessage::PeerAgentMessage`] into [`crate::inbox::AgentInbox`] (`L72.B.7`, `L158.A.1`).
    pub fn send(
        &self,
        sender_id: impl Into<String>,
        recipient_run_id: impl Into<String>,
        content: impl Into<String>,
        interrupt: bool,
    ) -> AgentQueuedMessage {
        let mode = if interrupt {
            SteerMode::Interrupt
        } else {
            SteerMode::AfterCurrentTool
        };
        self.send_with_mode(sender_id, recipient_run_id, content, mode)
    }

    /// Sends a steering or peer message directly to `recipient_run_id` preserving explicit [`SteerMode`] (`L158.A.1`).
    pub fn send_with_mode(
        &self,
        sender_id: impl Into<String>,
        recipient_run_id: impl Into<String>,
        content: impl Into<String>,
        mode: SteerMode,
    ) -> AgentQueuedMessage {
        let sender = sender_id.into();
        let raw_recipient = recipient_run_id.into();
        let recipient = self
            .resolve_recipient_for_parent(&raw_recipient, Some(&sender))
            .unwrap_or(raw_recipient);
        let sender_model_id = self.resolve_sender_model_id(&sender);
        let priority = if mode.is_interrupt() {
            AgentMessagePriority::High
        } else {
            AgentMessagePriority::Normal
        };
        let capped = self.budget_guard.enforce(&content.into());
        self.enqueue_validated(
            AgentMessageTarget::ByRunId {
                from_run_id: sender,
                to_run_id: recipient,
            },
            sender_model_id,
            None,
            priority,
            mode,
            capped,
        )
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, MailboxHubState> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "AgentMailboxHub mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    /// Updates the explicit list of models allowed by the user in settings for inter-agent messages.
    pub fn set_allowed_models(&self, allowed_models: Vec<String>) {
        self.lock_inner().allowed_models = allowed_models;
    }

    /// Returns the list of models explicitly allowed by the user in settings.
    #[must_use]
    pub fn allowed_models(&self) -> Vec<String> {
        self.lock_inner().allowed_models.clone()
    }

    /// Registers or updates a trajectory record so other agents can introspect its ID, model lineage,
    /// and turn contents.
    pub fn register_trajectory(&self, record: IntrospectedTrajectoryRecord) {
        let mut guard = self.lock_inner();
        if !record.active_model_id.is_empty() && guard.active_model_id == DEFAULT_ACTIVE_MODEL_ID {
            guard.active_model_id.clone_from(&record.active_model_id);
        }
        if let Some(entry) = guard.agent_directory.get_mut(&record.trajectory_id)
            && !record.active_model_id.is_empty()
        {
            entry.model_id.clone_from(&record.active_model_id);
            entry.worker_model.clone_from(&record.active_model_id);
        }
        guard
            .trajectories
            .insert(record.trajectory_id.clone(), record);
    }

    /// Removes a deleted trajectory record and any unread trajectory-queued messages (`L158.A.1`).
    #[must_use]
    pub fn remove_trajectory(&self, trajectory_id: &str) -> bool {
        let trimmed = trajectory_id.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut guard = self.lock_inner();
        let _removed_queue = guard.trajectory_queues.remove(trimmed);
        guard.trajectories.remove(trimmed).is_some()
    }

    /// Returns a cloned snapshot of all registered [`IntrospectedTrajectoryRecord`]s.
    #[must_use]
    pub fn list_trajectory_records(&self) -> Vec<IntrospectedTrajectoryRecord> {
        self.lock_inner().trajectories.values().cloned().collect()
    }

    /// Appends a single turn to `trajectory_id` in the live trajectory introspection store,
    /// bounding in-memory storage to `4096` bytes per turn and a sliding window of `128` turns
    /// so long trajectories never bloat RAM.
    pub fn record_turn(
        &self,
        trajectory_id: impl Into<String>,
        role: impl Into<String>,
        model_id: impl Into<String>,
        content: impl Into<String>,
    ) {
        let now_ms = flm_common::Clock::now_epoch_ms();
        self.record_turn_with_timestamp(trajectory_id, role, model_id, content, now_ms);
    }

    /// Appends a turn with an explicit millisecond timestamp to `trajectory_id` in the live
    /// trajectory introspection store.
    pub fn record_turn_with_timestamp(
        &self,
        trajectory_id: impl Into<String>,
        role: impl Into<String>,
        model_id: impl Into<String>,
        content: impl Into<String>,
        timestamp_ms: u64,
    ) {
        /// Maximum bytes retained in RAM for a single introspected turn in `AgentMailboxHub`.
        const MAX_INTROSPECTED_TURN_BYTES: usize = 4 * 1024;

        let trajectory_id = trajectory_id.into();
        let role = role.into();
        let model_id = model_id.into();
        let mut content = content.into();
        if content.len() > MAX_INTROSPECTED_TURN_BYTES {
            let safe_end = content.floor_char_boundary(MAX_INTROSPECTED_TURN_BYTES);
            content.truncate(safe_end);
        }
        let mut guard = self.lock_inner();
        if !model_id.is_empty() && guard.active_model_id == DEFAULT_ACTIVE_MODEL_ID {
            guard.active_model_id.clone_from(&model_id);
        }
        if let Some(entry) = guard.agent_directory.get_mut(&trajectory_id) {
            if !model_id.is_empty() {
                entry.model_id.clone_from(&model_id);
                entry.worker_model.clone_from(&model_id);
            }
            entry.last_activity_unix_ms = timestamp_ms.max(entry.last_activity_unix_ms);
        }
        let inferred_parent = guard
            .agent_directory
            .get(&trajectory_id)
            .and_then(|e| e.parent_id.clone());
        let record = guard
            .trajectories
            .entry(trajectory_id.clone())
            .or_insert_with(|| IntrospectedTrajectoryRecord {
                trajectory_id: trajectory_id.clone(),
                parent_trajectory_id: inferred_parent,
                title: trajectory_id,
                active_model_id: model_id.clone(),
                models_used: Vec::new(),
                turns: Vec::new(),
            });
        if !model_id.is_empty() {
            record.active_model_id.clone_from(&model_id);
            if !record.models_used.contains(&model_id) {
                record.models_used.push(model_id.clone());
            }
        }
        let next_index = record
            .turns
            .last()
            .map_or(0, |last| last.turn_index.saturating_add(1));
        if record.turns.len() >= MAX_INTROSPECTED_TURNS_PER_TRAJECTORY {
            let _evicted = record.turns.remove(0);
        }
        record.turns.push(IntrospectedTurnSlice {
            turn_index: next_index,
            role,
            model_id,
            content,
            timestamp_ms,
        });
        drop(guard);
    }

    fn enqueue_validated(
        &self,
        target: AgentMessageTarget,
        sender_model_id: String,
        target_model_override: Option<String>,
        priority: AgentMessagePriority,
        mode: SteerMode,
        capped: TruncatedToolOutput,
    ) -> AgentQueuedMessage {
        let mut guard = self.lock_inner();

        guard.next_msg_seq += 1;
        let msg = AgentQueuedMessage {
            id: format!("amsg_{}", guard.next_msg_seq),
            target: target.clone(),
            sender_model_id: sender_model_id.clone(),
            target_model_override,
            priority,
            mode,
            content: capped.content,
            was_truncated: capped.was_truncated,
        };

        let (recipient_id, sender_id) = match target {
            AgentMessageTarget::SubagentToParent {
                subagent_run_id,
                parent_run_id,
                ..
            } => {
                guard
                    .parent_queues
                    .entry(parent_run_id.clone())
                    .or_default()
                    .push_back(msg.clone());
                (parent_run_id, subagent_run_id)
            }
            AgentMessageTarget::ByTrajectoryId {
                from_trajectory_id,
                to_trajectory_id,
            } => {
                guard
                    .trajectory_queues
                    .entry(to_trajectory_id.clone())
                    .or_default()
                    .push_back(msg.clone());
                (to_trajectory_id, from_trajectory_id)
            }
            AgentMessageTarget::ByRunId {
                from_run_id,
                to_run_id,
            } => {
                guard
                    .run_queues
                    .entry(to_run_id.clone())
                    .or_default()
                    .push_back(msg.clone());
                (to_run_id, from_run_id)
            }
        };
        drop(guard);

        if let Some(ref inbox) = self.inbox {
            let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
            let delivered_msg_id = inbox.deliver(
                recipient_id,
                crate::inbox::AgentInboxMessage::PeerAgentMessage {
                    sender_id,
                    sender_model_id,
                    mode,
                    interrupt: mode.is_interrupt(),
                    content: msg.content.clone(),
                },
                now_ms,
            );
            tracing::trace!(%delivered_msg_id, "delivered PeerAgentMessage into recipient inbox");
        }

        msg
    }

    /// Enqueues an inter-agent message with an optional `target_model_override` (`None` to inherit recipient
    /// default or `Some(model_id)` to save tokens), strictly enforcing that any requested model is in
    /// the user's explicit `allowed_models` setting.
    ///
    /// # Errors
    /// Returns [`MailboxError::ModelNotAllowedBySettings`] if `target_model_override` is `Some(m)` and `m`
    /// is not permitted by the user's `allowed_models` configuration.
    pub fn send_message_with_model(
        &self,
        target: AgentMessageTarget,
        sender_model_id: impl Into<String>,
        target_model_override: Option<String>,
        priority: AgentMessagePriority,
        mode: SteerMode,
        raw_content: &str,
    ) -> Result<AgentQueuedMessage, MailboxError> {
        let capped = self.budget_guard.enforce(raw_content);

        if let Some(ref req_model) = target_model_override {
            let trimmed = req_model.trim();
            let allowed_models = self.allowed_models();
            if !allowed_models.is_empty()
                && !allowed_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(trimmed))
            {
                return Err(MailboxError::ModelNotAllowedBySettings {
                    requested: req_model.clone(),
                    allowed: allowed_models,
                });
            }
        }

        Ok(self.enqueue_validated(
            target,
            sender_model_id.into(),
            target_model_override,
            priority,
            mode,
            capped,
        ))
    }

    /// Enqueues an inter-agent message with no target model override (`None`), enforcing [`ToolOutputBudgetGuard`].
    #[must_use]
    pub fn send_message(
        &self,
        target: AgentMessageTarget,
        sender_model_id: impl Into<String>,
        priority: AgentMessagePriority,
        raw_content: &str,
    ) -> AgentQueuedMessage {
        let mode = if priority == AgentMessagePriority::High {
            SteerMode::Interrupt
        } else {
            SteerMode::AfterCurrentTool
        };
        let capped = self.budget_guard.enforce(raw_content);
        self.enqueue_validated(target, sender_model_id.into(), None, priority, mode, capped)
    }

    /// Enqueues an inter-agent message with explicit [`SteerMode`], enforcing [`ToolOutputBudgetGuard`].
    #[must_use]
    pub fn send_message_with_mode(
        &self,
        target: AgentMessageTarget,
        sender_model_id: impl Into<String>,
        priority: AgentMessagePriority,
        mode: SteerMode,
        raw_content: &str,
    ) -> AgentQueuedMessage {
        let capped = self.budget_guard.enforce(raw_content);
        self.enqueue_validated(target, sender_model_id.into(), None, priority, mode, capped)
    }

    /// Drains all pending subagent messages/reports addressed to `parent_run_id`.
    #[must_use]
    pub fn drain_parent_queue(&self, parent_run_id: &str) -> Vec<AgentQueuedMessage> {
        self.lock_inner()
            .parent_queues
            .remove(parent_run_id)
            .map_or_else(Vec::new, Vec::from)
    }

    /// Drains all pending peer messages addressed to `trajectory_id`.
    #[must_use]
    pub fn drain_trajectory_queue(&self, trajectory_id: &str) -> Vec<AgentQueuedMessage> {
        self.lock_inner()
            .trajectory_queues
            .remove(trajectory_id)
            .map_or_else(Vec::new, Vec::from)
    }

    /// Drains all pending peer messages across every trajectory queue in deterministic ID order.
    #[must_use]
    pub fn drain_all_trajectory_queues(&self) -> Vec<(String, AgentQueuedMessage)> {
        let drained = std::mem::take(&mut self.lock_inner().trajectory_queues);
        let mut out = Vec::new();
        for (trajectory_id, queue) in drained {
            for msg in queue {
                out.push((trajectory_id.clone(), msg));
            }
        }
        out
    }

    /// Introspects all registered trajectories (`#[llm_tool] list_trajectories`), returning their
    /// IDs, handles, titles, active model, historical `models_used`, and turn counts, capped by [`ToolOutputBudgetGuard`].
    #[must_use]
    pub fn introspect_list_trajectories(&self, model_filter: Option<&str>) -> TruncatedToolOutput {
        let guard = self.lock_inner();
        let mut lines = Vec::new();
        for rec in guard.trajectories.values() {
            if let Some(mf) = model_filter
                && !rec.active_model_id.contains(mf)
                && !rec.models_used.iter().any(|m| m.contains(mf))
            {
                continue;
            }
            let handle_opt = guard
                .agent_directory
                .get(&rec.trajectory_id)
                .map(|e| e.role_handle.as_str())
                .or_else(|| {
                    let core = normalize_agent_core_id(&rec.trajectory_id);
                    guard.agent_directory.values().find_map(|e| {
                        (normalize_agent_core_id(&e.agent_id) == core
                            || normalize_agent_core_id(&e.trajectory_id) == core)
                            .then_some(e.role_handle.as_str())
                    })
                });
            let parent_opt = rec.parent_trajectory_id.as_deref().or_else(|| {
                guard
                    .agent_directory
                    .get(&rec.trajectory_id)
                    .and_then(|e| e.parent_id.as_deref())
            });
            let children: Vec<&str> = guard
                .trajectories
                .values()
                .filter(|other| {
                    other.trajectory_id != rec.trajectory_id
                        && other.parent_trajectory_id.as_deref() == Some(rec.trajectory_id.as_str())
                })
                .map(|other| other.trajectory_id.as_str())
                .collect();
            let siblings: Vec<&str> = if let Some(pid) = parent_opt {
                guard
                    .trajectories
                    .values()
                    .filter(|other| {
                        other.trajectory_id != rec.trajectory_id
                            && other.parent_trajectory_id.as_deref() == Some(pid)
                    })
                    .map(|other| other.trajectory_id.as_str())
                    .collect()
            } else {
                Vec::new()
            };
            let mut lineage_suffix = String::new();
            if let Some(pid) = parent_opt {
                lineage_suffix.push_str(" | parent_id=");
                lineage_suffix.push_str(pid);
            }
            if !children.is_empty() {
                lineage_suffix.push_str(" | children=[");
                lineage_suffix.push_str(&children.join(", "));
                lineage_suffix.push(']');
            }
            if !siblings.is_empty() {
                lineage_suffix.push_str(" | siblings=[");
                lineage_suffix.push_str(&siblings.join(", "));
                lineage_suffix.push(']');
            }
            if let Some(handle) = handle_opt {
                lines.push(format!(
                    "trajectory_id={} | handle={} | title=\"{}\" | active_model={} | models_used=[{}] | turns={}{lineage_suffix}",
                    rec.trajectory_id,
                    handle,
                    rec.title,
                    rec.active_model_id,
                    rec.models_used.join(", "),
                    rec.turns.len()
                ));
            } else {
                lines.push(format!(
                    "trajectory_id={} | title=\"{}\" | active_model={} | models_used=[{}] | turns={}{lineage_suffix}",
                    rec.trajectory_id,
                    rec.title,
                    rec.active_model_id,
                    rec.models_used.join(", "),
                    rec.turns.len()
                ));
            }
        }
        drop(guard);
        self.budget_guard.enforce(&lines.join("\n"))
    }

    /// Greps across trajectories (`#[llm_tool] grep_trajectories`) by regex/substring pattern,
    /// optional trajectory ID or `@<role>` handle, and optional model ID, capping the returned
    /// matches with [`ToolOutputBudgetGuard`].
    #[must_use]
    pub fn introspect_grep_trajectories(
        &self,
        query: &str,
        trajectory_id_filter: Option<&str>,
        model_filter: Option<&str>,
    ) -> TruncatedToolOutput {
        self.introspect_grep_trajectories_bounded(
            query,
            trajectory_id_filter,
            model_filter,
            DEFAULT_GREP_TRAJECTORIES_LIMIT,
        )
    }

    /// Greps across trajectories with an explicit result limit (`#[llm_tool] grep_trajectories`).
    #[must_use]
    pub fn introspect_grep_trajectories_bounded(
        &self,
        query: &str,
        trajectory_id_filter: Option<&str>,
        model_filter: Option<&str>,
        limit: usize,
    ) -> TruncatedToolOutput {
        let guard = self.lock_inner();
        let resolved_tid = trajectory_id_filter.map(|tid| {
            Self::resolve_recipient_in_state(&guard, tid, None).unwrap_or_else(|| tid.to_owned())
        });
        let compiled_regex = if query.is_empty() {
            None
        } else {
            match regex::RegexBuilder::new(query)
                .case_insensitive(true)
                .build()
            {
                Ok(re) => Some(re),
                Err(err) => {
                    tracing::debug!(
                        %err,
                        query,
                        "search_trajectories query is not a valid regex; using literal substring match"
                    );
                    None
                }
            }
        };
        let lower_q = query.to_ascii_lowercase();
        let max_matches = limit.max(1);
        let mut matches = Vec::new();
        'traj_loop: for rec in guard.trajectories.values() {
            if let Some(ref tid) = resolved_tid {
                let raw_tid = trajectory_id_filter.unwrap_or(tid.as_str());
                let rec_core = normalize_agent_core_id(&rec.trajectory_id);
                let tid_core = normalize_agent_core_id(tid);
                let raw_core = normalize_agent_core_id(raw_tid);
                let matches_id = rec.trajectory_id == *tid
                    || rec.trajectory_id == raw_tid
                    || (!rec_core.is_empty() && (rec_core == tid_core || rec_core == raw_core));
                if !matches_id {
                    continue;
                }
            }
            let header_len = format!(
                "# Trajectory {} ({})\nActive Model: {}\nModels Used: {}\n\n",
                rec.trajectory_id,
                rec.title,
                rec.active_model_id,
                rec.models_used.join(", ")
            )
            .len();
            let mut running_offset = header_len;
            for turn in &rec.turns {
                let turn_prefix = format!(
                    "--- Turn #{} [role={} | model={}] ---\n",
                    turn.turn_index, turn.role, turn.model_id
                );
                let content_offset = running_offset + turn_prefix.len();
                running_offset = content_offset + turn.content.len() + 2;

                if let Some(mf) = model_filter
                    && !turn.model_id.contains(mf)
                {
                    continue;
                }
                let is_match = if let Some(ref re) = compiled_regex {
                    re.is_match(&turn.content)
                } else {
                    turn.content.to_ascii_lowercase().contains(&lower_q)
                };
                if is_match {
                    matches.push(format!(
                        "[{}:turn#{} offset={} model={} role={}] {}",
                        rec.trajectory_id,
                        turn.turn_index,
                        content_offset,
                        turn.model_id,
                        turn.role,
                        turn.content
                    ));
                    if matches.len() >= max_matches {
                        break 'traj_loop;
                    }
                }
            }
        }
        drop(guard);
        self.budget_guard.enforce(&matches.join("\n"))
    }

    /// Reads the contents of a specific trajectory (by ID or `@<role>` handle) starting at
    /// `start_byte_offset` (`#[llm_tool] read_trajectory_slice`), always enforcing
    /// [`ToolOutputBudgetGuard`] so large trajectories emit `<x bytes have been skipped from output>`.
    #[must_use]
    pub fn introspect_read_trajectory_slice(
        &self,
        trajectory_id: &str,
        start_byte_offset: usize,
    ) -> TruncatedToolOutput {
        self.introspect_read_trajectory_slice_bounded(trajectory_id, start_byte_offset, None)
    }

    /// Reads a UTF-8 safe byte slice of a trajectory with an optional `max_bytes` bound.
    #[must_use]
    pub fn introspect_read_trajectory_slice_bounded(
        &self,
        trajectory_id: &str,
        start_byte_offset: usize,
        max_bytes: Option<usize>,
    ) -> TruncatedToolOutput {
        let guard = self.lock_inner();
        let resolved_id = Self::resolve_recipient_in_state(&guard, trajectory_id, None)
            .unwrap_or_else(|| trajectory_id.to_owned());
        let target_core = normalize_agent_core_id(&resolved_id);
        let raw_core = normalize_agent_core_id(trajectory_id);
        let rec_opt = guard
            .trajectories
            .get(&resolved_id)
            .or_else(|| guard.trajectories.get(trajectory_id))
            .or_else(|| {
                guard.trajectories.values().find(|r| {
                    let rc = normalize_agent_core_id(&r.trajectory_id);
                    !rc.is_empty() && (rc == target_core || rc == raw_core)
                })
            })
            .cloned();
        let Some(rec) = rec_opt else {
            drop(guard);
            return self.budget_guard.enforce(&format!(
                "trajectory '{trajectory_id}' not found in registry"
            ));
        };
        drop(guard);
        let mut full = format!(
            "# Trajectory {} ({})\nActive Model: {}\nModels Used: {}\n\n",
            rec.trajectory_id,
            rec.title,
            rec.active_model_id,
            rec.models_used.join(", ")
        );
        for t in &rec.turns {
            let turn_block = format!(
                "--- Turn #{} [role={} | model={}] ---\n{}\n\n",
                t.turn_index, t.role, t.model_id, t.content
            );
            full.push_str(&turn_block);
        }
        let safe_start = floor_utf8_boundary(&full, start_byte_offset.min(full.len()));
        let remaining = full.get(safe_start..).unwrap_or("");
        let (slice_to_guard, was_slice_capped) = if let Some(cap) = max_bytes {
            let bounded_end = floor_utf8_boundary(remaining, cap.min(remaining.len()));
            (
                remaining.get(..bounded_end).unwrap_or(remaining),
                remaining.len() > bounded_end,
            )
        } else {
            (remaining, false)
        };
        let mut bounded = self.budget_guard.enforce(slice_to_guard);
        if was_slice_capped {
            bounded.was_truncated = true;
        }
        bounded
    }
}

mod mailbox_tail;
mod mailbox_tools;
pub use mailbox_tail::{AgentDirectoryEntry, normalize_agent_core_id};
pub use mailbox_tools::{
    DEFAULT_GREP_TRAJECTORIES_LIMIT, GrepTrajectoriesArgs, GrepTrajectoriesTool, ListAgentsArgs,
    ListAgentsTool, ListTrajectoriesArgs, ListTrajectoriesTool, ReadTrajectorySliceArgs,
    ReadTrajectorySliceTool, SendAgentMessageArgs, SendAgentMessageTool, SteerMode,
    TOOL_NAME_GREP_TRAJECTORIES, TOOL_NAME_LIST_TRAJECTORIES, TOOL_NAME_READ_TRAJECTORY_SLICE,
    TrajectoryIntrospector,
};

pub use crate::names::{TOOL_NAME_LIST_AGENTS, TOOL_NAME_SEND_MESSAGE};
