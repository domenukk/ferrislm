#![forbid(unsafe_code)]
//! Agent & Python Runtime Introspection Tools (`runtime_status`, `trajectory_search`).
//!
//! Exposes strongly-typed read-only (`Permission::ReadLocal`) introspection over:
//! 1. Active model identity, [`InferenceBackendKind`], live decode/prefill `tok/s` throughput, TTFT, and KV cache hit rate.
//! 2. Context window budget (`context_used_tokens`, `context_limit_tokens`, `compaction_count`, `archived_pre_compaction_turns`).
//! 3. Concurrent agent swarm topology (`running_subagent_count`, `active_background_task_count`, per-subagent [`SubagentLifecycleStatus`],
//!    [`SubagentModelTier`], step progress, and [`ToolName`]).
//! 4. Multi-trajectory & post-compaction search ([`RuntimeIntrospectionHandle`] + [`TrajectorySearchTool`]), allowing an agent or
//!    Monty Python script (`tools.trajectory_search(...)`, `tools.runtime_status`) to recover exact details from earlier
//!    turns of its own trajectory after context compaction (`compacted = true`) or inspect findings across subagent trajectories
//!    using strongly-typed [`TrajectoryId`], [`TurnSpeakerRole`], [`TrajectorySearchScope`], and [`SearchResultLimit`].

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    inbox::AsyncToolRuntime,
    mailbox::AgentMailboxHub,
    permission::Permission,
    subagent::{SubagentOutcomeStatus, SubagentSupervisor},
    tool::{Tool, ToolError, ToolSpec},
    tools::{
        SubagentModelTier,
        conversation::{
            ConversationHistoryIndex, ConversationTurnRecord, DEFAULT_SELF_TRAJECTORY_STR,
            SearchResultLimit, TrajectoryId, TurnSpeakerRole, redact_master_key_in_turn_content,
        },
    },
    types::ToolName,
};

/// Canonical tool name for runtime, model, throughput, and running-agent swarm introspection.
pub const TOOL_NAME_RUNTIME_STATUS: &str = "runtime_status";

/// Canonical tool name for searching across pre-compaction self turns and subagent trajectories.
pub const TOOL_NAME_TRAJECTORY_SEARCH: &str = "trajectory_search";

/// Default trajectory identifier for the primary foreground agent session (`"self"`).
pub const DEFAULT_SELF_TRAJECTORY_ID: &str = DEFAULT_SELF_TRAJECTORY_STR;

/// Default result limit for `trajectory_search` (`10`).
pub const DEFAULT_TRAJECTORY_SEARCH_LIMIT: usize = 10;

/// Strongly-typed inference backend kind for [`ModelThroughputSnapshot`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
pub enum InferenceBackendKind {
    /// Local Vulkan GPU compute backend (`vk-compute`).
    #[default]
    #[serde(rename = "vk-compute", alias = "vk_compute", alias = "vulkan")]
    VkCompute,
    /// Remote HTTP / gRPC model API backend (`remote-api`).
    #[serde(rename = "remote-api", alias = "remote_api", alias = "remote")]
    RemoteApi,
    /// Local CPU execution backend (`cpu`).
    #[serde(rename = "cpu", alias = "cpu-fallback")]
    Cpu,
    /// Deterministic test/mock backend (`mock`).
    #[serde(rename = "mock")]
    Mock,
}

impl InferenceBackendKind {
    /// Returns the canonical wire string for this backend kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VkCompute => "vk-compute",
            Self::RemoteApi => "remote-api",
            Self::Cpu => "cpu",
            Self::Mock => "mock",
        }
    }
}

impl std::fmt::Display for InferenceBackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed lifecycle status of a supervised subagent run.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SubagentLifecycleStatus {
    /// Subagent is actively executing steps or awaiting an inbox event.
    #[default]
    Running,
    /// Subagent completed its task normally via `report_to_parent`.
    Completed,
    /// Subagent encountered an unrecoverable failure.
    Failed,
    /// Subagent was explicitly stopped/cancelled by the user or parent supervisor.
    CancelledByUser,
}

impl SubagentLifecycleStatus {
    /// Returns `true` if the subagent is still running (`Self::Running`).
    #[must_use]
    pub const fn is_running(self) -> bool {
        matches!(self, Self::Running)
    }

    /// Returns the canonical lowercase wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::CancelledByUser => "cancelled_by_user",
        }
    }
}

impl From<Option<SubagentOutcomeStatus>> for SubagentLifecycleStatus {
    fn from(opt: Option<SubagentOutcomeStatus>) -> Self {
        match opt {
            None => Self::Running,
            Some(SubagentOutcomeStatus::Completed) => Self::Completed,
            Some(SubagentOutcomeStatus::Failed) => Self::Failed,
            Some(SubagentOutcomeStatus::CancelledByUser) => Self::CancelledByUser,
        }
    }
}

impl std::fmt::Display for SubagentLifecycleStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Scope filter for [`TrajectorySearchTool`] and [`RuntimeIntrospectionHandle`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TrajectorySearchScope {
    /// Search only the calling agent's own trajectory (both active and compacted turns).
    #[default]
    #[serde(rename = "self", alias = "self_trajectory", alias = "current")]
    SelfTrajectory,
    /// Search *only* turns from the calling agent's trajectory that were compacted out of the active prompt window.
    #[serde(
        rename = "compacted",
        alias = "compacted_only",
        alias = "pre_compaction"
    )]
    CompactedOnly,
    /// Search across all spawned child/sibling subagent trajectories (`sub_*`).
    #[serde(alias = "subagent", alias = "children", alias = "peers")]
    Subagents,
    /// Search across all registered trajectories (both `self` and all subagents/sessions).
    All,
}

/// Live model throughput, latency, and context-window telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelThroughputSnapshot {
    /// Active model identifier (e.g. `"qwen3-8b-q4_k_m"`).
    pub model_id: String,
    /// Strongly-typed inference backend kind (`vk-compute`, `remote-api`, `cpu`, `mock`).
    pub backend_kind: InferenceBackendKind,
    /// Live decode generation throughput in tokens per second.
    pub decode_tok_per_sec: f64,
    /// Live prompt prefill throughput in tokens per second.
    pub prefill_tok_per_sec: f64,
    /// Most recent Time-To-First-Token (TTFT) in milliseconds.
    pub ttft_ms: u64,
    /// Radix KV prefix-cache hit rate percentage (`0.0..=100.0`).
    pub kv_cache_hit_rate_pct: f64,
    /// Current active context window usage in tokens.
    pub context_used_tokens: usize,
    /// Maximum context window token budget before compaction triggers.
    pub context_limit_tokens: usize,
    /// Number of context compactions performed in the current trajectory so far.
    pub compaction_count: u32,
}

impl Default for ModelThroughputSnapshot {
    fn default() -> Self {
        Self {
            model_id: "default".to_owned(),
            backend_kind: InferenceBackendKind::VkCompute,
            decode_tok_per_sec: 0.0,
            prefill_tok_per_sec: 0.0,
            ttft_ms: 0,
            kv_cache_hit_rate_pct: 0.0,
            context_used_tokens: 0,
            context_limit_tokens: 32_768,
            compaction_count: 0,
        }
    }
}

/// Strongly-typed summary of a single running or recently completed subagent in the swarm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunningAgentSummary {
    /// Strongly-typed subagent trajectory/run identifier (`sub_0001`).
    pub subagent_id: TrajectoryId,
    /// Strongly-typed parent trajectory/run identifier.
    pub parent_run_id: TrajectoryId,
    /// Unique-per-parent `@<role>` handle (e.g. `"@auditor"`, `"@auditor-2"`, `L158.A.2`).
    #[serde(default, alias = "role_handle")]
    pub handle: String,
    /// Assigned role title.
    pub role: String,
    /// Requested [`SubagentModelTier`] before RAM-budget routing (`L113.E.2`).
    pub model_tier: SubagentModelTier,
    /// Strongly-typed [`crate::subagent::ResolvedModelId`] after RAM-budget routing (e.g. `"remote:reasoning"`, `L113.E.2`).
    pub resolved_model_id: crate::subagent::ResolvedModelId,
    /// Strongly-typed execution lifecycle status (`running`, `completed`, `failed`, `cancelled_by_user`).
    pub status: SubagentLifecycleStatus,
    /// Number of agent steps completed so far.
    pub steps_completed: u32,
    /// Maximum step budget allocated to this subagent.
    pub max_steps: u32,
    /// Most recent strongly-typed [`ToolName`] called by this subagent, if any.
    pub last_tool_called: Option<ToolName>,
}

/// Shared, thread-safe registry of live model/throughput metrics and multi-trajectory archives.
#[derive(Debug, Clone, Default)]
pub struct RuntimeIntrospectionHandle {
    metrics: Arc<RwLock<ModelThroughputSnapshot>>,
    trajectories: Arc<RwLock<BTreeMap<TrajectoryId, ConversationHistoryIndex>>>,
    supervisor: Option<SubagentSupervisor>,
    async_runtime: Option<AsyncToolRuntime>,
    mailbox_hub: Option<AgentMailboxHub>,
}

impl RuntimeIntrospectionHandle {
    /// Creates a new [`RuntimeIntrospectionHandle`] seeded with a `self` [`ConversationHistoryIndex`].
    #[must_use]
    pub fn new(self_index: ConversationHistoryIndex) -> Self {
        let mut map = BTreeMap::new();
        let _prev = map.insert(TrajectoryId::self_trajectory(), self_index);
        Self {
            metrics: Arc::new(RwLock::new(ModelThroughputSnapshot::default())),
            trajectories: Arc::new(RwLock::new(map)),
            supervisor: None,
            async_runtime: None,
            mailbox_hub: None,
        }
    }

    /// Attaches a [`SubagentSupervisor`] so `runtime_status` reports live running subagents.
    #[must_use]
    pub fn with_supervisor(mut self, supervisor: SubagentSupervisor) -> Self {
        self.supervisor = Some(supervisor);
        self
    }

    /// Attaches an [`AsyncToolRuntime`] so `runtime_status` reports active background tasks and step telemetry.
    #[must_use]
    pub fn with_async_runtime(mut self, runtime: AsyncToolRuntime) -> Self {
        self.async_runtime = Some(runtime);
        self
    }

    /// Attaches an [`AgentMailboxHub`] so trajectories recorded in the inter-agent mailbox hub are
    /// automatically discoverable by `trajectory_search` and `runtime_status`.
    #[must_use]
    pub fn with_mailbox_hub(mut self, mailbox_hub: AgentMailboxHub) -> Self {
        self.mailbox_hub = Some(mailbox_hub);
        self
    }

    /// Updates the live model, throughput, and context compaction snapshot.
    pub fn update_metrics(&self, snapshot: ModelThroughputSnapshot) {
        let mut guard = match self.metrics.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = snapshot;
    }

    /// Increments the recorded compaction counter and marks all currently active turns in `self`
    /// up to `up_to_turn_index_inclusive` as `compacted = true` so they remain searchable post-compaction.
    pub fn record_compaction_event(
        &self,
        up_to_turn_index_inclusive: usize,
        new_context_used_tokens: usize,
    ) {
        {
            let mut m = match self.metrics.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            m.compaction_count = m.compaction_count.saturating_add(1);
            m.context_used_tokens = new_context_used_tokens;
        }
        if let Some(self_idx) = self.trajectory_index(&TrajectoryId::self_trajectory()) {
            self_idx.mark_turns_compacted_up_to(up_to_turn_index_inclusive);
        }
    }

    /// Registers or replaces a trajectory archive (e.g. `"sub_0001"`, `"conv_prev"`) for cross-trajectory search.
    pub fn register_trajectory(
        &self,
        trajectory_id: impl Into<TrajectoryId>,
        index: ConversationHistoryIndex,
    ) {
        let id = trajectory_id.into();
        index.set_trajectory_id(id.clone());
        let mut guard = match self.trajectories.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let _prev = guard.insert(id, index);
    }

    /// Resolves a [`TrajectoryId`] or `@<role>` handle to its canonical [`TrajectoryId`] (`L158.A.2`).
    #[must_use]
    pub fn resolve_trajectory_handle(&self, trajectory_id: &TrajectoryId) -> TrajectoryId {
        let raw = trajectory_id.as_str().trim();
        if raw.is_empty() || raw == "self" {
            return trajectory_id.clone();
        }
        if let Some(sup) = &self.supervisor
            && let Some(resolved) = sup.resolve_subagent_handle(raw, None)
        {
            return TrajectoryId::new(resolved);
        }
        if let Some(hub) = &self.mailbox_hub
            && let Some(resolved) = hub.resolve_recipient(raw)
        {
            return TrajectoryId::new(resolved);
        }
        trajectory_id.clone()
    }

    /// Returns the [`ConversationHistoryIndex`] for `trajectory_id` (or `@<role>` handle), if registered.
    #[must_use]
    pub fn trajectory_index(
        &self,
        trajectory_id: &TrajectoryId,
    ) -> Option<ConversationHistoryIndex> {
        let resolved = self.resolve_trajectory_handle(trajectory_id);
        let guard = match self.trajectories.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .get(&resolved)
            .or_else(|| guard.get(trajectory_id))
            .cloned()
    }

    /// Returns the [`ConversationHistoryIndex`] for `"self"` (`TrajectoryId::self_trajectory`).
    #[must_use]
    pub fn self_index(&self) -> ConversationHistoryIndex {
        self.trajectory_index(&TrajectoryId::self_trajectory())
            .unwrap_or_else(|| {
                ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory())
            })
    }

    /// Lists all registered [`TrajectoryId`]s across both local indices and [`AgentMailboxHub`].
    #[must_use]
    pub fn trajectory_ids(&self) -> Vec<TrajectoryId> {
        let mut ids: BTreeSet<TrajectoryId> = {
            let guard = match self.trajectories.read() {
                Ok(g) => g,
                Err(p) => {
                    tracing::warn!(
                        "trajectories RwLock poisoned in trajectory_ids; recovering inner guard"
                    );
                    p.into_inner()
                }
            };
            guard.keys().cloned().collect()
        };
        if let Some(hub) = &self.mailbox_hub {
            let hub_guard = hub.inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(
                    "mailbox_hub mutex poisoned in trajectory_ids; recovering inner guard"
                );
                poisoned.into_inner()
            });
            for id_str in hub_guard.trajectories.keys() {
                let _inserted = ids.insert(TrajectoryId::new(id_str.clone()));
            }
        }
        ids.into_iter().collect()
    }

    /// Searches across registered trajectories and [`AgentMailboxHub`] according to strongly-typed filters.
    #[must_use]
    pub fn search_trajectories(
        &self,
        query: &str,
        scope: TrajectorySearchScope,
        explicit_trajectory_id: Option<&TrajectoryId>,
        role_filter: Option<TurnSpeakerRole>,
        limit: SearchResultLimit,
    ) -> Vec<ConversationTurnRecord> {
        let resolved_explicit = explicit_trajectory_id.map(|id| self.resolve_trajectory_handle(id));
        let explicit_ref = resolved_explicit.as_ref();
        let max_items = limit.get();
        let guard = match self.trajectories.read() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "trajectories RwLock poisoned in search_trajectories; recovering inner guard"
                );
                p.into_inner()
            }
        };

        let mut matches = Vec::new();
        let mut visited_ids = BTreeSet::new();

        for (traj_id, idx) in guard.iter() {
            if !Self::scope_allows_trajectory(scope, explicit_ref, traj_id) {
                continue;
            }
            let _seen = visited_ids.insert(traj_id.clone());
            let compacted_only = matches!(scope, TrajectorySearchScope::CompactedOnly);
            let mut traj_matches = idx.search_filtered(query, role_filter, compacted_only, limit);
            for rec in &mut traj_matches {
                rec.trajectory_id = traj_id.clone();
            }
            matches.extend(traj_matches);
            if matches.len() >= max_items {
                matches.truncate(max_items);
                return matches;
            }
        }
        drop(guard);

        // Also search any unvisited trajectories registered in `AgentMailboxHub` (unless `CompactedOnly`).
        if !matches!(scope, TrajectorySearchScope::CompactedOnly)
            && let Some(hub) = &self.mailbox_hub
        {
            let q_lower = query.to_ascii_lowercase();
            let hub_records: Vec<_> = {
                let hub_guard = hub.inner.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(
                        "mailbox_hub mutex poisoned in search_trajectories; recovering inner guard"
                    );
                    poisoned.into_inner()
                });
                hub_guard.trajectories.values().cloned().collect()
            };
            for record in hub_records {
                let tid = TrajectoryId::new(record.trajectory_id);
                if visited_ids.contains(&tid)
                    || !Self::scope_allows_trajectory(scope, explicit_ref, &tid)
                {
                    continue;
                }
                for turn in record.turns {
                    let turn_role = TurnSpeakerRole::from(turn.role.as_str());
                    if let Some(expected_role) = role_filter
                        && turn_role != expected_role
                    {
                        continue;
                    }
                    let redacted = redact_master_key_in_turn_content(&turn.content);
                    if q_lower.is_empty() || redacted.to_ascii_lowercase().contains(&q_lower) {
                        matches.push(ConversationTurnRecord {
                            trajectory_id: tid.clone(),
                            turn_index: turn.turn_index,
                            role: turn_role,
                            content: redacted,
                            compacted: false,
                            tainted: false,
                            timestamp_ms: turn.timestamp_ms,
                        });
                        if matches.len() >= max_items {
                            return matches;
                        }
                    }
                }
            }
        }

        matches
    }

    fn scope_allows_trajectory(
        scope: TrajectorySearchScope,
        explicit_trajectory_id: Option<&TrajectoryId>,
        candidate: &TrajectoryId,
    ) -> bool {
        if let Some(target_id) = explicit_trajectory_id {
            return candidate == target_id
                || crate::mailbox::normalize_agent_core_id(candidate.as_str())
                    == crate::mailbox::normalize_agent_core_id(target_id.as_str());
        }
        match scope {
            TrajectorySearchScope::SelfTrajectory | TrajectorySearchScope::CompactedOnly => {
                candidate.is_self()
            }
            TrajectorySearchScope::Subagents => !candidate.is_self(),
            TrajectorySearchScope::All => true,
        }
    }

    /// Collects a complete [`RuntimeStatusResult`] snapshot.
    #[must_use]
    pub fn snapshot_status(&self, include_agents: bool) -> RuntimeStatusResult {
        let metrics = match self.metrics.read() {
            Ok(g) => g.clone(),
            Err(p) => {
                tracing::warn!(
                    "metrics RwLock poisoned in snapshot_status; recovering inner guard"
                );
                p.into_inner().clone()
            }
        };

        let (archived_pre_compaction_turns, total_self_turns) = self
            .trajectory_index(&TrajectoryId::self_trajectory())
            .map_or((0, 0), |idx| {
                (idx.compacted_turn_count(), idx.total_turn_count())
            });

        let mut running_agents = Vec::new();
        let mut running_subagent_count = 0usize;
        let mut completed_subagent_count = 0usize;
        let mut seen_subagent_ids = BTreeSet::new();

        if let Some(sup) = &self.supervisor {
            let guard = match sup.inner.lock() {
                Ok(g) => g,
                Err(p) => {
                    tracing::warn!(
                        "supervisor mutex poisoned in snapshot_status; recovering inner guard"
                    );
                    p.into_inner()
                }
            };
            for (sid, node) in &guard.runs {
                if node.parent_run_id.is_none() {
                    continue;
                }
                let _inserted = seen_subagent_ids.insert(sid.clone());
                let lifecycle_status = SubagentLifecycleStatus::from(node.status);
                if lifecycle_status.is_running() {
                    running_subagent_count += 1;
                } else {
                    completed_subagent_count += 1;
                }
                if include_agents {
                    let handle = if node.role_handle.is_empty() {
                        format!("@{}", crate::subagent::slugify_role_handle(&node.role))
                    } else {
                        node.role_handle.clone()
                    };
                    running_agents.push(RunningAgentSummary {
                        subagent_id: TrajectoryId::new(sid.clone()),
                        parent_run_id: TrajectoryId::new(match &node.parent_run_id {
                            Some(id) => id.clone(),
                            None => String::new(),
                        }),
                        handle,
                        role: node.role.clone(),
                        model_tier: node.requested_model_tier.clone(),
                        resolved_model_id: node.resolved_model_id.clone(),
                        status: lifecycle_status,
                        steps_completed: node.step_index,
                        max_steps: node.budget.max_tool_calls,
                        last_tool_called: node.last_tool_call.as_deref().map(ToolName::new),
                    });
                }
            }
        }

        if let Some(hub) = &self.mailbox_hub {
            for entry in hub.list_agents(true) {
                if seen_subagent_ids.contains(&entry.agent_id) {
                    continue;
                }
                let lifecycle_status = match entry.state.to_ascii_lowercase().as_str() {
                    "completed" | "complete" | "done" | "succeeded" | "success" => {
                        SubagentLifecycleStatus::Completed
                    }
                    "failed" | "error" | "errored" | "timed_out" | "timeout" => {
                        SubagentLifecycleStatus::Failed
                    }
                    "cancelled" | "cancelled_by_user" | "canceled" | "aborted" => {
                        SubagentLifecycleStatus::CancelledByUser
                    }
                    _ => SubagentLifecycleStatus::Running,
                };
                if lifecycle_status.is_running() {
                    running_subagent_count += 1;
                } else {
                    completed_subagent_count += 1;
                }
                if include_agents {
                    let handle = if entry.role_handle.is_empty() {
                        format!("@{}", crate::subagent::slugify_role_handle(&entry.role))
                    } else {
                        entry.role_handle.clone()
                    };
                    running_agents.push(RunningAgentSummary {
                        subagent_id: TrajectoryId::new(entry.agent_id),
                        parent_run_id: TrajectoryId::new(
                            entry.parent_id.unwrap_or_else(String::new),
                        ),
                        handle,
                        role: entry.role,
                        model_tier: SubagentModelTier::Default,
                        resolved_model_id: crate::subagent::ResolvedModelId::new(entry.model_id),
                        status: lifecycle_status,
                        steps_completed: entry.steps_completed,
                        max_steps: 0,
                        last_tool_called: None,
                    });
                }
            }
        }

        let active_background_task_count = self.async_runtime.as_ref().map_or(0, |rt| {
            rt.list_tasks()
                .iter()
                .filter(|t| matches!(t.state, crate::durable::DurableAsyncTaskState::Running))
                .count()
        });

        RuntimeStatusResult {
            model: metrics,
            total_self_turns,
            archived_pre_compaction_turns,
            registered_trajectory_ids: self.trajectory_ids(),
            running_subagent_count,
            completed_subagent_count,
            active_background_task_count,
            running_agents,
        }
    }
}

/// Strongly-typed arguments for [`RuntimeStatusTool`] (`runtime_status`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RuntimeStatusArgs {
    /// Whether to include per-subagent details (`running_agents` list). Defaults to `true`.
    #[serde(default)]
    pub include_agents: Option<bool>,
}

/// Strongly-typed response from [`RuntimeStatusTool`] (`runtime_status`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RuntimeStatusResult {
    /// Active model identity, tok/s throughput, KV cache hit rate, and context compaction counters.
    pub model: ModelThroughputSnapshot,
    /// Total turns recorded in the current trajectory (both active and compacted).
    pub total_self_turns: usize,
    /// Number of earlier turns in the current trajectory that were compacted out of the prompt
    /// window but remain losslessly searchable via `trajectory_search` / `conversation_search`.
    pub archived_pre_compaction_turns: usize,
    /// Strongly-typed identifiers of all trajectories available for `trajectory_search` (`"self"`, `"sub_0001"`, ...).
    pub registered_trajectory_ids: Vec<TrajectoryId>,
    /// Number of other agents/subagents currently running concurrently.
    pub running_subagent_count: usize,
    /// Number of subagents that have finished execution in this session.
    pub completed_subagent_count: usize,
    /// Number of active background tasks (`shell`, `python`, `http_request`, etc.).
    pub active_background_task_count: usize,
    /// Per-agent status rows for active and recently completed subagents.
    pub running_agents: Vec<RunningAgentSummary>,
}

/// Built-in `#[llm_tool]` (`RustTool`) for inspecting live model identity, decode/prefill `tok/s` throughput,
/// context compaction statistics, and concurrent running subagents (`runtime_status`).
#[derive(Debug, Clone)]
pub struct RuntimeStatusTool {
    spec: ToolSpec,
    handle: RuntimeIntrospectionHandle,
}

impl RuntimeStatusTool {
    /// Model-facing description for `runtime_status`.
    pub const DESCRIPTION: &'static str =
        "Inspect active model, tok/s throughput, context compaction state, and running subagents.";

    /// Creates a new [`RuntimeStatusTool`] backed by `handle`.
    #[must_use]
    pub fn new(handle: RuntimeIntrospectionHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_runtime_status_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the underlying [`RuntimeIntrospectionHandle`].
    #[must_use]
    pub const fn handle(&self) -> &RuntimeIntrospectionHandle {
        &self.handle
    }

    /// Executes the runtime status inspection synchronously.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] if the runtime status snapshot cannot be retrieved.
    pub fn status(&self, args: &RuntimeStatusArgs) -> Result<RuntimeStatusResult, ToolError> {
        let include_agents = !matches!(args.include_agents, Some(false));
        Ok(self.handle.snapshot_status(include_agents))
    }
}

impl llm_tool::RustTool for RuntimeStatusTool {
    type Params = RuntimeStatusArgs;
    const NAME: &'static str = TOOL_NAME_RUNTIME_STATUS;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_runtime_status_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let out = self
            .status(&params)
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))
            .and_then(|res| llm_tool::ToolOutput::json(&res));
        std::future::ready(out)
    }
}

impl Tool for RuntimeStatusTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            RuntimeStatusArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_RUNTIME_STATUS),
                reason: format!("invalid arguments for {TOOL_NAME_RUNTIME_STATUS}: {err}"),
            })?;
        let res = self.status(&parsed)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_RUNTIME_STATUS),
            message: format!("failed serializing runtime_status result: {err}"),
        })
    }
}

/// Strongly-typed arguments for [`TrajectorySearchTool`] (`trajectory_search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrajectorySearchArgs {
    /// Substring or keyword query to search for (case-insensitive). Pass `""` to list matching turns by scope/filter.
    pub query: String,
    /// Strongly-typed search scope (`"self"`, `"compacted"`, `"subagents"`, or `"all"`).
    ///
    /// - `"self"`: own trajectory including compacted turns.
    /// - `"compacted"`: only turns evicted by compaction.
    /// - `"subagents"`: other running/completed subagent trajectories.
    /// - `"all"`: every trajectory.
    #[serde(default)]
    pub scope: TrajectorySearchScope,
    /// Optional strongly-typed [`TrajectoryId`] to filter by (e.g. `"self"` or `"sub_0001"`).
    #[serde(default)]
    pub trajectory_id: Option<TrajectoryId>,
    /// Optional strongly-typed speaker role filter (`user`, `assistant`, `tool`, `system`, `subagent_report`).
    #[serde(default)]
    pub role: Option<TurnSpeakerRole>,
    /// Optional strongly-typed bounded result limit (`1..=100`, default `10`).
    #[serde(default)]
    pub limit: Option<SearchResultLimit>,
}

/// Strongly-typed response from [`TrajectorySearchTool`] (`trajectory_search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrajectorySearchResult {
    /// Query string executed.
    pub query: String,
    /// Scope evaluated.
    pub scope: TrajectorySearchScope,
    /// Number of matching turns returned.
    pub count: usize,
    /// Matching turns with strongly-typed `trajectory_id`, `role`, `turn_index`, `compacted` flag, `tainted` flag, and content.
    pub results: Vec<ConversationTurnRecord>,
}

/// Built-in `#[llm_tool]` (`RustTool`) for `trajectory_search`.
///
/// Searches earlier turns in the agent's own trajectory (including turns compacted out of the active prompt window)
/// as well as sibling/child subagent trajectories.
#[derive(Debug, Clone)]
pub struct TrajectorySearchTool {
    spec: ToolSpec,
    handle: RuntimeIntrospectionHandle,
}

impl TrajectorySearchTool {
    /// Model-facing description for `trajectory_search`.
    pub const DESCRIPTION: &'static str =
        "Search own pre-compaction trajectory history or other subagent trajectories by keyword.";

    /// Creates a new [`TrajectorySearchTool`] backed by `handle`.
    #[must_use]
    pub fn new(handle: RuntimeIntrospectionHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_trajectory_search_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the underlying [`RuntimeIntrospectionHandle`].
    #[must_use]
    pub const fn handle(&self) -> &RuntimeIntrospectionHandle {
        &self.handle
    }

    /// Executes the multi-trajectory / post-compaction search synchronously.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] if the trajectory search fails.
    pub fn search(&self, args: &TrajectorySearchArgs) -> Result<TrajectorySearchResult, ToolError> {
        let limit = args
            .limit
            .unwrap_or_else(|| SearchResultLimit::new(DEFAULT_TRAJECTORY_SEARCH_LIMIT));
        let results = self.handle.search_trajectories(
            &args.query,
            args.scope,
            args.trajectory_id.as_ref(),
            args.role,
            limit,
        );
        Ok(TrajectorySearchResult {
            query: args.query.clone(),
            scope: args.scope,
            count: results.len(),
            results,
        })
    }
}

impl llm_tool::RustTool for TrajectorySearchTool {
    type Params = TrajectorySearchArgs;
    const NAME: &'static str = TOOL_NAME_TRAJECTORY_SEARCH;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_trajectory_search_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let out = self
            .search(&params)
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))
            .and_then(|res| llm_tool::ToolOutput::json(&res));
        std::future::ready(out)
    }
}

impl Tool for TrajectorySearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        crate::tools::conversation::replay_tainted_turn_results_provenance(output)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            TrajectorySearchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_TRAJECTORY_SEARCH),
                reason: format!("invalid arguments for {TOOL_NAME_TRAJECTORY_SEARCH}: {err}"),
            })?;
        let res = self.search(&parsed)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_TRAJECTORY_SEARCH),
            message: format!("failed serializing trajectory_search result: {err}"),
        })
    }
}
