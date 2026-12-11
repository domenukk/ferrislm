#![forbid(unsafe_code)]
//! First-class `send_message` and `list_agents` `#[llm_tool]` endpoints and unified [`SteerMode`] (`L158.A.1`, `L158.A.2`).

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use super::{
    AgentDirectoryEntry, AgentMailboxHub, AgentMessagePriority, AgentMessageTarget, MailboxError,
    TOOL_NAME_LIST_AGENTS, TOOL_NAME_SEND_MESSAGE,
};

/// Unified mid-turn and inter-agent steering mode (`L158.A.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
pub enum SteerMode {
    /// Preempt the recipient's in-flight turn or tool call immediately (`"interrupt"`).
    #[serde(
        rename = "interrupt",
        alias = "preempt_in_flight_turn",
        alias = "preempt",
        alias = "immediate"
    )]
    Interrupt,
    /// Deliver as the next observation immediately after the current tool call finishes (`"after_current_tool"`).
    #[default]
    #[serde(
        rename = "after_current_tool",
        alias = "steer",
        alias = "queue_for_next_turn",
        alias = "coalesce_next_turn",
        alias = "queue",
        alias = "normal"
    )]
    AfterCurrentTool,
    /// Queue for execution on the recipient's next turn (`"next_turn"`).
    #[serde(rename = "next_turn")]
    NextTurn,
    /// Append a passive context note without interrupting or forcing an immediate turn (`"note"`).
    #[serde(rename = "note", alias = "passive")]
    Note,
}

impl SteerMode {
    /// Canonical alias for [`Self::Interrupt`].
    pub const INTERRUPT: Self = Self::Interrupt;
    /// Canonical alias for [`Self::AfterCurrentTool`].
    pub const AFTER_CURRENT_TOOL: Self = Self::AfterCurrentTool;
    /// Canonical alias for [`Self::AfterCurrentTool`] (`"steer"`).
    pub const STEER: Self = Self::AfterCurrentTool;
    /// Canonical alias for [`Self::NextTurn`].
    pub const NEXT_TURN: Self = Self::NextTurn;
    /// Canonical alias for [`Self::Note`].
    pub const NOTE: Self = Self::Note;

    /// Returns `true` when this mode preempts an in-flight turn (`"interrupt"`).
    #[must_use]
    pub const fn is_interrupt(self) -> bool {
        matches!(self, Self::Interrupt)
    }

    /// Returns the canonical wire string (`"interrupt"`, `"after_current_tool"`, `"next_turn"`, or `"note"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interrupt => "interrupt",
            Self::AfterCurrentTool => "after_current_tool",
            Self::NextTurn => "next_turn",
            Self::Note => "note",
        }
    }
}

impl fmt::Display for SteerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SteerMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized: String = s
            .trim()
            .chars()
            .filter(|c| *c != '_' && *c != '-')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "interrupt" | "preemptinflightturn" | "preempt" | "immediate" => Ok(Self::Interrupt),
            "aftercurrenttool" | "steer" | "queuefornextturn" | "coalescenextturn" | "queue"
            | "normal" => Ok(Self::AfterCurrentTool),
            "nextturn" => Ok(Self::NextTurn),
            "note" | "passive" => Ok(Self::Note),
            _ => Err(format!("unknown SteerMode '{s}'")),
        }
    }
}

impl From<crate::prompts::SteerMode> for SteerMode {
    fn from(mode: crate::prompts::SteerMode) -> Self {
        match mode {
            crate::prompts::SteerMode::Interrupt => Self::Interrupt,
            crate::prompts::SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            crate::prompts::SteerMode::NextTurn => Self::NextTurn,
        }
    }
}

impl From<SteerMode> for crate::prompts::SteerMode {
    fn from(mode: SteerMode) -> Self {
        match mode {
            SteerMode::Interrupt => Self::Interrupt,
            SteerMode::AfterCurrentTool => Self::AfterCurrentTool,
            SteerMode::NextTurn | SteerMode::Note => Self::NextTurn,
        }
    }
}

const fn default_include_completed() -> bool {
    false
}

/// Arguments for [`SendAgentMessageTool`] (`#[llm_tool] send_message`, `L158.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SendAgentMessageArgs {
    /// Target recipient handle (`"@auditor"`, `"sub_0001"`, `"parent"`, or run/trajectory ID).
    #[serde(alias = "recipient", alias = "target")]
    pub to: String,
    /// Message text to deliver to the recipient's inbox.
    #[serde(alias = "message")]
    pub content: String,
    /// Delivery mode (`"interrupt"`, `"after_current_tool"`, `"next_turn"`, or `"note"`).
    #[serde(default, alias = "steer_mode")]
    pub mode: SteerMode,
    /// Optional model identifier override (validated against user `allowed_models` settings).
    #[serde(default, alias = "target_model_override")]
    pub model_override: Option<String>,
}

impl SendAgentMessageArgs {
    /// Normalizes `"recipient"`/`"target"`, `"message"`, `"steer_mode"`, and `"target_model_override"`
    /// aliases prior to JSON Schema validation.
    #[must_use]
    pub fn normalize_json_aliases(args: &serde_json::Value) -> serde_json::Value {
        let Some(obj) = args.as_object() else {
            return args.clone();
        };
        let mut cloned = obj.clone();
        if cloned.contains_key("to") {
            let _removed_recipient = cloned.remove("recipient");
            let _removed_target = cloned.remove("target");
        } else if let Some(to_val) = cloned
            .remove("recipient")
            .or_else(|| cloned.remove("target"))
        {
            cloned.insert("to".to_owned(), to_val);
        }
        if cloned.contains_key("content") {
            let _removed_msg = cloned.remove("message");
        } else if let Some(msg_val) = cloned.remove("message") {
            cloned.insert("content".to_owned(), msg_val);
        }
        if cloned.contains_key("mode") {
            let _removed_sm = cloned.remove("steer_mode");
        } else if let Some(sm_val) = cloned.remove("steer_mode") {
            cloned.insert("mode".to_owned(), sm_val);
        }
        if cloned.contains_key("model_override") {
            let _removed_mo = cloned.remove("target_model_override");
        } else if let Some(mo_val) = cloned.remove("target_model_override") {
            cloned.insert("model_override".to_owned(), mo_val);
        }
        if let Some(mode_str) = cloned.get("mode").and_then(serde_json::Value::as_str)
            && let Ok(parsed_mode) = SteerMode::from_str(mode_str)
        {
            cloned.insert(
                "mode".to_owned(),
                serde_json::Value::String(parsed_mode.as_str().to_owned()),
            );
        }
        serde_json::Value::Object(cloned)
    }
}

/// First-class `send_message` tool (`#[llm_tool] send_message`, `L158.A.1`).
#[derive(Debug, Clone)]
pub struct SendAgentMessageTool {
    spec: crate::tool::ToolSpec,
    mailbox_hub: AgentMailboxHub,
    subagent_supervisor: Option<crate::subagent::SubagentSupervisor>,
    runtime: Option<crate::inbox::AsyncToolRuntime>,
    sender_id: String,
}

impl Default for SendAgentMessageTool {
    fn default() -> Self {
        Self::new(AgentMailboxHub::default())
    }
}

impl SendAgentMessageTool {
    /// Creates a new [`SendAgentMessageTool`] backed by `mailbox_hub`.
    #[must_use]
    pub fn new(mailbox_hub: AgentMailboxHub) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_send_message_description(),
        );
        Self {
            spec,
            mailbox_hub,
            subagent_supervisor: None,
            runtime: None,
            sender_id: "parent".to_owned(),
        }
    }

    /// Attaches a [`crate::subagent::SubagentSupervisor`] for resolving subagent role handles (`L158.A.2`).
    #[must_use]
    pub fn with_subagent_supervisor(
        mut self,
        supervisor: crate::subagent::SubagentSupervisor,
    ) -> Self {
        self.subagent_supervisor = Some(supervisor);
        self
    }

    /// Attaches an [`crate::inbox::AsyncToolRuntime`] for resolving subagent tasks (`L158.A.2`).
    #[must_use]
    pub fn with_runtime(mut self, runtime: crate::inbox::AsyncToolRuntime) -> Self {
        self.runtime = Some(runtime);
        self
    }

    /// Sets the default sender run identifier (`L158.A.1`).
    #[must_use]
    pub fn with_sender_id(mut self, sender_id: impl Into<String>) -> Self {
        self.sender_id = sender_id.into();
        self
    }

    fn effective_sender_id(&self) -> String {
        crate::tool_outcome::current_tool_ctx()
            .and_then(|ctx| ctx.run_id)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| self.sender_id.clone())
    }
}

impl crate::tool::Tool for SendAgentMessageTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::Pure
    }

    fn execute_sync(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, crate::tool::ToolError> {
        let normalized = SendAgentMessageArgs::normalize_json_aliases(args);
        self.spec.validate_args(&normalized)?;
        let parsed: SendAgentMessageArgs = serde_json::from_value(normalized).map_err(|err| {
            crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid send_message arguments: {err}"),
            }
        })?;
        let raw_recipient = parsed.to.trim();
        if raw_recipient.is_empty() {
            return Err(crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "to must not be empty".to_owned(),
            });
        }
        if parsed.content.trim().is_empty() {
            return Err(crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "content must not be empty".to_owned(),
            });
        }
        let sender_id = self.effective_sender_id();
        let is_parent_alias = raw_recipient.eq_ignore_ascii_case("parent")
            || raw_recipient.eq_ignore_ascii_case("@parent");
        let resolved_opt = if is_parent_alias {
            self.mailbox_hub
                .resolve_recipient_for_parent(raw_recipient, Some(&sender_id))
                .or_else(|| {
                    self.subagent_supervisor
                        .as_ref()
                        .and_then(|sup| sup.parent_run_id_for_run(&sender_id))
                })
        } else {
            self.mailbox_hub
                .resolve_recipient_for_parent(raw_recipient, Some(&sender_id))
                .or_else(|| {
                    self.subagent_supervisor.as_ref().and_then(|sup| {
                        sup.resolve_subagent_handle(raw_recipient, Some(&sender_id))
                    })
                })
                .or_else(|| {
                    self.runtime.as_ref().and_then(|rt| {
                        rt.resolve_subagent_handle_by_role(raw_recipient, Some(&sender_id))
                    })
                })
        };

        let resolved_target_id = match resolved_opt {
            Some(target) => target,
            None if is_parent_alias => {
                return Err(crate::tool::ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("caller '{sender_id}' has no spawning parent agent"),
                });
            }
            None if raw_recipient.starts_with('@') => {
                return Err(crate::tool::ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("unknown agent role handle '{raw_recipient}'"),
                });
            }
            None => raw_recipient.to_owned(),
        };

        let (resolved_handle, is_trajectory_target) = {
            let guard = self.mailbox_hub.lock_inner();
            let handle = guard
                .agent_directory
                .get(&resolved_target_id)
                .map(|e| e.role_handle.clone())
                .or_else(|| {
                    self.subagent_supervisor
                        .as_ref()
                        .and_then(|sup| sup.role_handle_for_run(&resolved_target_id))
                })
                .or_else(|| {
                    guard
                        .peer_trajectory_handles()
                        .into_iter()
                        .find_map(|(tid, h)| (tid == resolved_target_id).then_some(h))
                })
                .unwrap_or_else(|| resolved_target_id.clone());
            let is_traj = !guard.agent_directory.contains_key(&resolved_target_id)
                && (guard.trajectories.contains_key(&resolved_target_id)
                    || resolved_target_id.starts_with("conv_")
                    || resolved_target_id.starts_with("traj_"));
            drop(guard);
            (handle, is_traj)
        };

        let sender_model_id = self.mailbox_hub.resolve_sender_model_id(&sender_id);
        let priority = if parsed.mode.is_interrupt() {
            AgentMessagePriority::High
        } else {
            AgentMessagePriority::Normal
        };
        let target = if is_trajectory_target {
            AgentMessageTarget::ByTrajectoryId {
                from_trajectory_id: sender_id.clone(),
                to_trajectory_id: resolved_target_id.clone(),
            }
        } else {
            AgentMessageTarget::ByRunId {
                from_run_id: sender_id.clone(),
                to_run_id: resolved_target_id.clone(),
            }
        };

        let queued = self
            .mailbox_hub
            .send_message_with_model(
                target,
                sender_model_id,
                parsed.model_override.clone(),
                priority,
                parsed.mode,
                &parsed.content,
            )
            .map_err(|err| match err {
                MailboxError::ModelNotAllowedBySettings { requested, allowed } => {
                    crate::tool::ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!(
                            "model_override '{requested}' is not permitted by allowed_models {allowed:?}"
                        ),
                    }
                }
            })?;

        let guarded_preview = self.mailbox_hub.budget_guard().enforce(&queued.content);
        let mode_str = parsed.mode.as_str().to_owned();
        serde_json::to_value(SendAgentMessageResponse {
            status: "ok".to_owned(),
            delivered: true,
            message_id: queued.id.clone(),
            id: queued.id,
            to: parsed.to.clone(),
            recipient: parsed.to,
            resolved_target_id: resolved_target_id.clone(),
            resolved_agent_id: resolved_target_id,
            resolved_handle,
            sender_id,
            sender_model_id: queued.sender_model_id,
            model_override: queued.target_model_override.clone(),
            target_model_override: queued.target_model_override,
            mode: mode_str.clone(),
            steer_mode: mode_str,
            interrupt: parsed.mode.is_interrupt(),
            output: guarded_preview.content,
            was_truncated: queued.was_truncated || guarded_preview.was_truncated,
            skipped_bytes: guarded_preview.skipped_bytes,
        })
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing SendAgentMessageResponse: {err}"),
        })
    }
}

crate::impl_rust_tool_for!(
    SendAgentMessageTool,
    SendAgentMessageArgs,
    TOOL_NAME_SEND_MESSAGE,
    "Send a steering or peer message to a spawned subagent or parent agent.",
    crate::prompts::render_tool_send_message_description
);

/// Arguments for [`ListAgentsTool`] (`#[llm_tool] list_agents`, `L158.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListAgentsArgs {
    /// Whether to include completed, failed, and cancelled subagents (`false` by default).
    #[serde(default = "default_include_completed")]
    pub include_completed: bool,
    /// Optional lifecycle status filter (`"running"`, `"completed"`, `"failed"`, `"cancelled_by_user"`).
    #[serde(default)]
    pub status_filter: Option<crate::tools::SubagentLifecycleStatus>,
}

/// First-class `list_agents` tool (`#[llm_tool] list_agents`, `L158.A.1`).
#[derive(Debug, Clone)]
pub struct ListAgentsTool {
    spec: crate::tool::ToolSpec,
    mailbox_hub: AgentMailboxHub,
    subagent_supervisor: Option<crate::subagent::SubagentSupervisor>,
    runtime: Option<crate::inbox::AsyncToolRuntime>,
    parent_id: Option<String>,
}

impl Default for ListAgentsTool {
    fn default() -> Self {
        Self::new(AgentMailboxHub::default())
    }
}

impl ListAgentsTool {
    /// Creates a new [`ListAgentsTool`] backed by `mailbox_hub`.
    #[must_use]
    pub fn new(mailbox_hub: AgentMailboxHub) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_list_agents_description(),
        );
        Self {
            spec,
            mailbox_hub,
            subagent_supervisor: None,
            runtime: None,
            parent_id: None,
        }
    }

    /// Attaches a [`crate::subagent::SubagentSupervisor`] to synchronize live subagent telemetry (`L158.A.1`).
    #[must_use]
    pub fn with_subagent_supervisor(
        mut self,
        supervisor: crate::subagent::SubagentSupervisor,
    ) -> Self {
        self.subagent_supervisor = Some(supervisor);
        self
    }

    /// Attaches an [`crate::inbox::AsyncToolRuntime`] to synchronize task records (`L158.A.1`).
    #[must_use]
    pub fn with_runtime(mut self, runtime: crate::inbox::AsyncToolRuntime) -> Self {
        self.runtime = Some(runtime);
        self
    }

    /// Sets the owning parent run identifier (`L158.A.1`).
    #[must_use]
    pub fn with_parent_id(mut self, parent_id: impl Into<String>) -> Self {
        self.parent_id = Some(parent_id.into());
        self
    }

    fn sync_from_supervisor(&self) {
        let Some(ref sup) = self.subagent_supervisor else {
            return;
        };
        let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
        for summary in sup.list_summaries(now_ms) {
            let sid = summary.run_id.as_str();
            let role_handle = sup.role_handle_for_run(sid).unwrap_or_else(|| {
                format!("@{}", crate::subagent::slugify_role_handle(&summary.role))
            });
            let mut guard = self.mailbox_hub.lock_inner();
            AgentMailboxHub::bind_role_handle_locked(
                &mut guard,
                Some(summary.parent_run_id.as_str()),
                &role_handle,
                sid,
            );
            let entry = guard
                .agent_directory
                .entry(sid.to_owned())
                .or_insert_with(|| {
                    AgentDirectoryEntry::new(
                        sid,
                        &role_handle,
                        &summary.role,
                        Some(summary.parent_run_id.clone()),
                        &summary.model_id,
                        &summary.status,
                        summary.started_at_ms,
                    )
                });
            entry.state.clone_from(&summary.status);
            entry.status.clone_from(&summary.status);
            entry.steps_completed = summary.step_index;
            entry.elapsed_ms = summary.elapsed_ms;
            if !summary.model_id.is_empty() {
                entry.model_id.clone_from(&summary.model_id);
                entry.worker_model.clone_from(&summary.model_id);
            }
            drop(guard);
        }
    }

    fn matches_status_filter(
        entry: &AgentDirectoryEntry,
        filter: crate::tools::SubagentLifecycleStatus,
    ) -> bool {
        let lower = entry.state.trim().to_ascii_lowercase();
        match filter {
            crate::tools::SubagentLifecycleStatus::Running => {
                matches!(
                    lower.as_str(),
                    "running" | "parked" | "active" | "idle" | "spawned"
                )
            }
            crate::tools::SubagentLifecycleStatus::Completed => lower == "completed",
            crate::tools::SubagentLifecycleStatus::Failed => lower == "failed",
            crate::tools::SubagentLifecycleStatus::CancelledByUser => {
                matches!(lower.as_str(), "cancelled_by_user" | "cancelled")
            }
        }
    }
}

impl crate::tool::Tool for ListAgentsTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::Pure
    }

    fn execute_sync(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, crate::tool::ToolError> {
        self.spec.validate_args(args)?;
        let parsed: ListAgentsArgs = serde_json::from_value(args.clone()).map_err(|err| {
            crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid list_agents arguments: {err}"),
            }
        })?;
        self.sync_from_supervisor();
        let include_all = parsed.include_completed || parsed.status_filter.is_some();
        let mut agents = self.mailbox_hub.list_agents(include_all);
        if let Some(filter) = parsed.status_filter {
            agents.retain(|entry| Self::matches_status_filter(entry, filter));
        }
        let lines: Vec<String> = agents
            .iter()
            .map(|a| {
                let parent_suffix = a
                    .parent_id
                    .as_deref()
                    .map_or_else(String::new, |p| format!(" | parent_id={p}"));
                format!(
                    "handle={} | agent_id={} | role={} | model_id={} | state={} | unread_inbox_count={}{parent_suffix}",
                    a.handle, a.agent_id, a.role, a.model_id, a.state, a.unread_inbox_count
                )
            })
            .collect();
        let guarded = self.mailbox_hub.budget_guard().enforce(&lines.join("\n"));
        let count = agents.len();
        serde_json::to_value(ListAgentsResponse {
            agents,
            count,
            output: guarded.content,
            was_truncated: guarded.was_truncated,
            skipped_bytes: guarded.skipped_bytes,
        })
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing ListAgentsResponse: {err}"),
        })
    }
}

crate::impl_rust_tool_for!(
    ListAgentsTool,
    ListAgentsArgs,
    TOOL_NAME_LIST_AGENTS,
    "List active and recently completed subagents with role handles, status, and unread inbox counts.",
    crate::prompts::render_tool_list_agents_description
);

/// Strongly-typed response returned by [`SendAgentMessageTool`] (`send_message`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SendAgentMessageResponse {
    /// Execution status (`"ok"`).
    pub status: String,
    /// Whether the message was delivered to the recipient's mailbox.
    pub delivered: bool,
    /// Allocated message identifier.
    pub message_id: String,
    /// Alias of [`Self::message_id`].
    pub id: String,
    /// Requested recipient handle or agent ID.
    pub to: String,
    /// Alias of [`Self::to`].
    pub recipient: String,
    /// Canonical resolved target agent ID.
    pub resolved_target_id: String,
    /// Alias of [`Self::resolved_target_id`].
    pub resolved_agent_id: String,
    /// Canonical resolved `@<role>` handle.
    pub resolved_handle: String,
    /// Sender agent ID.
    pub sender_id: String,
    /// Sender model ID.
    pub sender_model_id: String,
    /// Optional requested model override for the target turn.
    pub model_override: Option<String>,
    /// Alias of [`Self::model_override`].
    pub target_model_override: Option<String>,
    /// Delivery mode identifier (`"steer"` or `"interrupt"`).
    pub mode: String,
    /// Alias of [`Self::mode`].
    pub steer_mode: String,
    /// Whether delivery interrupts an in-flight turn.
    pub interrupt: bool,
    /// Bounded preview of the delivered message content.
    pub output: String,
    /// Whether the content was truncated by the output budget guard.
    pub was_truncated: bool,
    /// Number of bytes omitted by truncation.
    pub skipped_bytes: usize,
}

/// Strongly-typed response returned by [`ListAgentsTool`] (`list_agents`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ListAgentsResponse {
    /// Active and filtered agent directory entries.
    pub agents: Vec<AgentDirectoryEntry>,
    /// Total count of returned entries.
    pub count: usize,
    /// Formatted human-readable summary lines (bounded).
    pub output: String,
    /// Whether `output` was truncated.
    pub was_truncated: bool,
    /// Bytes omitted by truncation.
    pub skipped_bytes: usize,
}

/// Strongly-typed response returned by [`ListTrajectoriesTool`] and [`GrepTrajectoriesTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct BoundedTrajectoryOutput {
    /// Bounded output string.
    pub output: String,
    /// Whether the output was truncated by `ToolOutputBudgetGuard`.
    pub was_truncated: bool,
    /// Bytes omitted by truncation.
    pub skipped_bytes: usize,
}

/// Strongly-typed response returned by [`ReadTrajectorySliceTool`] (`read_trajectory_slice`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ReadTrajectorySliceResponse {
    /// UTF-8 safe trajectory slice content.
    pub content: String,
    /// Alias of [`Self::content`].
    pub output: String,
    /// Next byte offset for sequential pagination.
    pub next_byte_offset: usize,
    /// Whether the slice was truncated.
    pub truncated: bool,
    /// Alias of [`Self::truncated`].
    pub was_truncated: bool,
    /// Bytes omitted by truncation.
    pub skipped_bytes: usize,
}

/// Default result limit for `grep_trajectories` (`20`).
pub const DEFAULT_GREP_TRAJECTORIES_LIMIT: usize = 20;

/// Type alias for trajectory introspection backed by [`AgentMailboxHub`].
pub type TrajectoryIntrospector = AgentMailboxHub;

/// Tool name constant for `list_trajectories`.
pub const TOOL_NAME_LIST_TRAJECTORIES: &str = "list_trajectories";
/// Tool name constant for `grep_trajectories`.
pub const TOOL_NAME_GREP_TRAJECTORIES: &str = "grep_trajectories";
/// Tool name constant for `read_trajectory_slice`.
pub const TOOL_NAME_READ_TRAJECTORY_SLICE: &str = "read_trajectory_slice";

/// Arguments for [`ListTrajectoriesTool`] (`#[llm_tool] list_trajectories`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListTrajectoriesArgs {
    /// Optional model identifier substring filter.
    #[serde(default)]
    pub model_filter: Option<String>,
}

/// Built-in `list_trajectories` tool (`#[llm_tool] list_trajectories`).
#[derive(Debug, Clone)]
pub struct ListTrajectoriesTool {
    spec: crate::tool::ToolSpec,
    introspector: TrajectoryIntrospector,
}

impl Default for ListTrajectoriesTool {
    fn default() -> Self {
        Self::new(TrajectoryIntrospector::default())
    }
}

impl ListTrajectoriesTool {
    /// Creates a new [`ListTrajectoriesTool`] backed by `introspector`.
    #[must_use]
    pub fn new(introspector: TrajectoryIntrospector) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_list_trajectories_description(),
        );
        Self { spec, introspector }
    }
}

impl crate::tool::Tool for ListTrajectoriesTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::ReadLocal
    }

    fn execute_sync(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, crate::tool::ToolError> {
        self.spec.validate_args(args)?;
        let parsed: ListTrajectoriesArgs = serde_json::from_value(args.clone()).map_err(|err| {
            crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid list_trajectories arguments: {err}"),
            }
        })?;
        let out = self
            .introspector
            .introspect_list_trajectories(parsed.model_filter.as_deref());
        serde_json::to_value(BoundedTrajectoryOutput {
            output: out.content,
            was_truncated: out.was_truncated,
            skipped_bytes: out.skipped_bytes,
        })
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing BoundedTrajectoryOutput: {err}"),
        })
    }
}

crate::impl_rust_tool_for!(
    ListTrajectoriesTool,
    ListTrajectoriesArgs,
    TOOL_NAME_LIST_TRAJECTORIES,
    "List registered agent trajectories with active/used models and turn counts.",
    crate::prompts::render_tool_list_trajectories_description
);

/// Arguments for [`GrepTrajectoriesTool`] (`#[llm_tool] grep_trajectories`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GrepTrajectoriesArgs {
    /// Case-insensitive regex or substring query to search across trajectory turns.
    #[serde(alias = "pattern")]
    pub query: String,
    /// Optional trajectory ID or `@<role>` handle filter.
    #[serde(default)]
    pub trajectory_id: Option<String>,
    /// Optional model ID substring filter.
    #[serde(default)]
    pub model_filter: Option<String>,
    /// Maximum number of matches to return (default `20`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Built-in `grep_trajectories` tool (`#[llm_tool] grep_trajectories`).
#[derive(Debug, Clone)]
pub struct GrepTrajectoriesTool {
    spec: crate::tool::ToolSpec,
    introspector: TrajectoryIntrospector,
}

impl Default for GrepTrajectoriesTool {
    fn default() -> Self {
        Self::new(TrajectoryIntrospector::default())
    }
}

impl GrepTrajectoriesTool {
    /// Creates a new [`GrepTrajectoriesTool`] backed by `introspector`.
    #[must_use]
    pub fn new(introspector: TrajectoryIntrospector) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_grep_trajectories_description(),
        );
        Self { spec, introspector }
    }
}

impl crate::tool::Tool for GrepTrajectoriesTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::ReadLocal
    }

    fn execute_sync(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, crate::tool::ToolError> {
        self.spec.validate_args(args)?;
        let parsed: GrepTrajectoriesArgs = serde_json::from_value(args.clone()).map_err(|err| {
            crate::tool::ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid grep_trajectories arguments: {err}"),
            }
        })?;
        let out = self.introspector.introspect_grep_trajectories_bounded(
            &parsed.query,
            parsed.trajectory_id.as_deref(),
            parsed.model_filter.as_deref(),
            parsed.limit.unwrap_or(DEFAULT_GREP_TRAJECTORIES_LIMIT),
        );
        serde_json::to_value(BoundedTrajectoryOutput {
            output: out.content,
            was_truncated: out.was_truncated,
            skipped_bytes: out.skipped_bytes,
        })
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing BoundedTrajectoryOutput: {err}"),
        })
    }
}

crate::impl_rust_tool_for!(
    GrepTrajectoriesTool,
    GrepTrajectoriesArgs,
    TOOL_NAME_GREP_TRAJECTORIES,
    "Grep across agent trajectories by query, optional trajectory_id, and model_filter.",
    crate::prompts::render_tool_grep_trajectories_description
);

/// Arguments for [`ReadTrajectorySliceTool`] (`#[llm_tool] read_trajectory_slice`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReadTrajectorySliceArgs {
    /// Target trajectory identifier or `@<role>` handle to inspect.
    pub trajectory_id: String,
    /// Byte offset from which to begin reading (`0` for start).
    #[serde(default)]
    pub start_byte_offset: usize,
    /// Optional maximum bytes to read before budget capping.
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Built-in `read_trajectory_slice` tool (`#[llm_tool] read_trajectory_slice`).
#[derive(Debug, Clone)]
pub struct ReadTrajectorySliceTool {
    spec: crate::tool::ToolSpec,
    introspector: TrajectoryIntrospector,
}

impl Default for ReadTrajectorySliceTool {
    fn default() -> Self {
        Self::new(TrajectoryIntrospector::default())
    }
}

impl ReadTrajectorySliceTool {
    /// Creates a new [`ReadTrajectorySliceTool`] backed by `introspector`.
    #[must_use]
    pub fn new(introspector: TrajectoryIntrospector) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_read_trajectory_slice_description(),
        );
        Self { spec, introspector }
    }
}

impl crate::tool::Tool for ReadTrajectorySliceTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::ReadLocal
    }

    fn execute_sync(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, crate::tool::ToolError> {
        self.spec.validate_args(args)?;
        let parsed: ReadTrajectorySliceArgs =
            serde_json::from_value(args.clone()).map_err(|err| {
                crate::tool::ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid read_trajectory_slice arguments: {err}"),
                }
            })?;
        let out = self.introspector.introspect_read_trajectory_slice_bounded(
            &parsed.trajectory_id,
            parsed.start_byte_offset,
            parsed.max_bytes,
        );
        let next_byte_offset = parsed.start_byte_offset.saturating_add(out.content.len());
        serde_json::to_value(ReadTrajectorySliceResponse {
            content: out.content.clone(),
            output: out.content,
            next_byte_offset,
            truncated: out.was_truncated,
            was_truncated: out.was_truncated,
            skipped_bytes: out.skipped_bytes,
        })
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing ReadTrajectorySliceResponse: {err}"),
        })
    }
}

crate::impl_rust_tool_for!(
    ReadTrajectorySliceTool,
    ReadTrajectorySliceArgs,
    TOOL_NAME_READ_TRAJECTORY_SLICE,
    "Read a UTF-8 safe byte slice of a trajectory capped by ToolOutputBudgetGuard.",
    crate::prompts::render_tool_read_trajectory_slice_description
);
