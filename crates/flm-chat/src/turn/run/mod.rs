#![forbid(unsafe_code)]
//! Multi-agent run models, lifecycle statuses, run trees, and supervisor registry (`docs/design/serve.md` §16.4, `docs/design/application_surface.md` §17).

use std::{collections::HashMap, fmt, ops::Deref, sync::Arc};

use flm_agent::is_valid_id_str;
pub use flm_agent::{
    CapabilitySet,
    supervision::{
        AttachMode, ResultContract, RunBudget, RunState, RunView, SuspendReason, UserNote,
    },
};
pub use flm_config::{
    ModelRef, RUN_PRIORITY_BACKGROUND, RUN_PRIORITY_BULK, RUN_PRIORITY_INTERACTIVE, RunPriority,
    SessionExecutionMode,
};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::{
    error::ChatError,
    types::{BranchId, ConversationId, TurnId, current_timestamp_secs},
};

/// Default subagent token budget when not explicitly specified (`L79.B.2`).
pub const DEFAULT_RUN_MAX_TOKENS: u64 = 16_384;
/// Default subagent tool call step budget when not explicitly specified (`L79.B.2`).
pub const DEFAULT_RUN_MAX_TOOL_CALLS: u32 = 32;
/// Default subagent wall-clock timeout in milliseconds (`L79.B.2`).
pub const DEFAULT_RUN_MAX_WALL_CLOCK_MS: u64 = 300_000;

/// Strongly typed unique identifier for an individual agent run.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RunId(pub String);

impl RunId {
    /// Creates a new `RunId` without validation.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Generates a new random `RunId` prefixed with `run_`.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!("run_{}", uuid::Uuid::new_v4()))
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for RunId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for RunId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for RunId {
    type Error = ChatError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(ChatError::MalformedId {
                details: format!("malformed RunId '{s}': must not be empty or contain null bytes"),
            })
        }
    }
}

impl TryFrom<String> for RunId {
    type Error = ChatError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(ChatError::MalformedId {
                details: format!("malformed RunId '{s}': must not be empty or contain null bytes"),
            })
        }
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lifecycle status of an individual agent run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "payload", rename_all = "snake_case")]
pub enum RunStatus {
    /// Run is admitted but waiting in scheduler admission queue.
    Queued {
        /// 0-based position in queue.
        position: u32,
    },
    /// Actively executing prefill or decode generation.
    Running,
    /// Suspended due to budget exhaustion or user pause (`L79.B.2`).
    Suspended {
        /// Reason the run was suspended (`BudgetExhausted` or `UserPaused`).
        reason: SuspendReason,
    },
    /// Suspended during tool execution idle gap (Tool-gap fill, Rung 1).
    Yielded {
        /// Optional estimated idle duration in milliseconds.
        expected_idle_ms: Option<u64>,
    },
    /// Cleanly finished all generation steps.
    Completed,
    /// Cancelled cleanly on request with preserved partial transcript.
    Stopped,
    /// Terminated abnormally with an error explanation.
    Failed {
        /// Error description.
        reason: String,
    },
}

impl RunStatus {
    /// Returns static identifier string for status.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Queued { .. } => "queued",
            Self::Running => "running",
            Self::Suspended { .. } => "suspended",
            Self::Yielded { .. } => "yielded",
            Self::Completed => "completed",
            Self::Stopped => "stopped",
            Self::Failed { .. } => "failed",
        }
    }

    /// Returns `true` if the run has reached a terminal state.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Stopped | Self::Failed { .. })
    }

    /// Returns `true` if the run is active or queued in the runtime.
    #[must_use]
    pub const fn is_in_flight(&self) -> bool {
        matches!(
            self,
            Self::Queued { .. } | Self::Running | Self::Suspended { .. } | Self::Yielded { .. }
        )
    }
}

impl fmt::Display for RunStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Immutable specification defining an agent run submission (`docs/agent_core.md` §6.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunSpec {
    /// Target conversation identifier.
    pub conversation: ConversationId,
    /// Target branch identifier.
    pub branch: BranchId,
    /// Bound backend and model pair.
    pub model: ModelRef,
    /// Initial scheduling priority class.
    pub priority: RunPriority,
    /// Session execution mode.
    pub mode: SessionExecutionMode,
    /// Optional parent run identifier forming the swarm run tree.
    pub parent: Option<RunId>,
    /// Optional override to enable or disable reasoning/thinking for this specific turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking_override: Option<bool>,
}

impl RunSpec {
    /// Creates a new run specification.
    #[must_use]
    pub const fn new(
        conversation: ConversationId,
        branch: BranchId,
        model: ModelRef,
        priority: RunPriority,
        mode: SessionExecutionMode,
        parent: Option<RunId>,
    ) -> Self {
        Self {
            conversation,
            branch,
            model,
            priority,
            mode,
            parent,
            enable_thinking_override: None,
        }
    }

    /// Creates a default interactive standard run specification for a branch.
    #[must_use]
    pub fn standard(conversation: ConversationId, branch: BranchId) -> Self {
        Self {
            conversation,
            branch,
            model: ModelRef::default_local(),
            priority: RunPriority::Interactive,
            mode: SessionExecutionMode::Standard,
            parent: None,
            enable_thinking_override: None,
        }
    }
}

/// Per-run and per-session token and consultation expenditure (`L78.B.1`, `agent_command_capabilities.md` §3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RunSpend {
    /// Prompt tokens consumed by the primary worker model.
    pub worker_prompt_tokens: u32,
    /// Completion tokens generated by the primary worker model.
    pub worker_completion_tokens: u32,
    /// Total tokens (`prompt + completion`) consumed by the higher-tier advisor model (`L78.B.1`).
    pub advisor_tokens: u32,
    /// Number of `consult_advisor` invocations executed.
    pub advisor_consultations: u32,
}

impl RunSpend {
    /// Returns total worker tokens (`worker_prompt_tokens + worker_completion_tokens`).
    #[must_use]
    pub const fn worker_total_tokens(&self) -> u32 {
        self.worker_prompt_tokens
            .saturating_add(self.worker_completion_tokens)
    }

    /// Returns combined worker and advisor tokens.
    #[must_use]
    pub const fn grand_total_tokens(&self) -> u32 {
        self.worker_total_tokens()
            .saturating_add(self.advisor_tokens)
    }
}

/// Point-in-time snapshot of an agent run for UI observation and telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSnapshot {
    /// Unique run identifier.
    pub id: RunId,
    /// Associated turn identifier if attached to a conversational exchange.
    pub turn_id: Option<TurnId>,
    /// Run specification parameters.
    pub spec: RunSpec,
    /// Current lifecycle status.
    pub status: RunStatus,
    /// Creation timestamp (Unix epoch seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix epoch seconds).
    pub updated_at: u64,
    /// Prompt tokens processed.
    pub prompt_tokens: u32,
    /// Generated output tokens.
    pub completion_tokens: u32,
    /// Itemized worker and advisor token spend (`L78.B.1`).
    #[serde(default)]
    pub spend: RunSpend,
    /// Time to first token in milliseconds if recorded.
    pub ttft_ms: Option<f32>,
    /// Decode throughput in tokens per second if recorded.
    pub tok_per_sec: Option<f32>,
    /// Error diagnostic details if failed.
    pub error: Option<String>,
    /// Assigned resource budget (`L79.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<RunBudget>,
    /// Final structured summary contract returned by a completed subagent (`L79.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_contract: Option<ResultContract>,
    /// Effective capability subset granted to this run (`L79.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability_set: Option<CapabilitySet>,
}

/// Cancellation and state synchronization handle for an active agent run (`L75.B.1`, `L79.B.2`).
#[derive(Debug)]
pub struct RunHandle {
    /// Run identifier.
    pub id: RunId,
    /// Associated turn ID.
    pub turn_id: TurnId,
    /// Hierarchical cancellation token (`L75.B.1`).
    pub cancel_token: flm_agent::CancellationToken,
    /// Shared mutable snapshot data.
    pub snapshot: Arc<RwLock<RunSnapshot>>,
    /// Merged `flm_agent::supervision::RunHandle` tracking budget, suspension, steering notes, and result contract (`L79.B.2`).
    pub supervision: Arc<std::sync::Mutex<flm_agent::supervision::RunHandle>>,
    /// Granted [`CapabilitySet`] satisfying `child ⊆ parent` (`L79.B.2`).
    pub capability_set: CapabilitySet,
    /// Current recursion depth (`0` for root, `parent.depth + 1` for child subagent) (`L79.B.2`).
    pub depth: u32,
    /// Maximum recursion depth allowed (`L79.B.2`).
    pub max_depth: u32,
}

/// Depth and capability bounds for supervised subagent [`RunHandle`] creation (`L79.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisionBounds {
    /// Parent recursion depth (`0` for root).
    pub parent_depth: u32,
    /// Maximum allowed recursion depth.
    pub max_depth: u32,
    /// Parent's active capability set.
    pub parent_caps: CapabilitySet,
    /// Requested capability set for the child run.
    pub requested_caps: CapabilitySet,
}

impl RunHandle {
    /// Creates a new `RunHandle`.
    #[must_use]
    pub fn new(id: RunId, turn_id: TurnId, spec: RunSpec) -> Self {
        Self::with_token(id, turn_id, flm_agent::CancellationToken::new(), spec)
    }

    /// Creates a new `RunHandle` with an explicit [`flm_agent::CancellationToken`] (`L75.B.1`).
    #[must_use]
    pub fn with_token(
        id: RunId,
        turn_id: TurnId,
        cancel_token: flm_agent::CancellationToken,
        spec: RunSpec,
    ) -> Self {
        let default_budget = RunBudget {
            max_tokens: DEFAULT_RUN_MAX_TOKENS,
            max_tool_calls: DEFAULT_RUN_MAX_TOOL_CALLS,
            max_wall_clock_ms: DEFAULT_RUN_MAX_WALL_CLOCK_MS,
        };
        let default_caps = CapabilitySet::full();
        let now = current_timestamp_secs();
        let snapshot = Arc::new(RwLock::new(RunSnapshot {
            id: id.clone(),
            turn_id: Some(turn_id.clone()),
            spec,
            status: RunStatus::Queued { position: 0 },
            created_at: now,
            updated_at: now,
            prompt_tokens: 0,
            completion_tokens: 0,
            spend: RunSpend::default(),
            ttft_ms: None,
            tok_per_sec: None,
            error: None,
            budget: Some(default_budget),
            result_contract: None,
            capability_set: Some(default_caps),
        }));

        Self {
            id,
            turn_id,
            cancel_token,
            snapshot,
            supervision: Arc::new(std::sync::Mutex::new(
                flm_agent::supervision::RunHandle::new(default_budget),
            )),
            capability_set: default_caps,
            depth: 0,
            max_depth: flm_agent::supervision::DEFAULT_MAX_SUBAGENT_DEPTH,
        }
    }

    /// Creates a new `RunHandle` enforcing `requested_caps ⊆ parent_caps` (`L79.B.2`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if `requested_caps` is not a subset of `parent_caps`.
    pub fn with_supervision(
        id: RunId,
        turn_id: TurnId,
        cancel_token: flm_agent::CancellationToken,
        spec: RunSpec,
        budget: RunBudget,
        parent_caps: CapabilitySet,
        requested_caps: CapabilitySet,
    ) -> Result<Self, ChatError> {
        Self::with_supervision_and_depth(
            id,
            turn_id,
            cancel_token,
            spec,
            budget,
            SupervisionBounds {
                parent_depth: 0,
                max_depth: flm_agent::supervision::DEFAULT_MAX_SUBAGENT_DEPTH,
                parent_caps,
                requested_caps,
            },
        )
    }

    /// Creates a new `RunHandle` enforcing `requested_caps ⊆ parent_caps` and `depth = parent_depth + 1 <= max_depth` (`L79.B.2`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if `requested_caps` is not a subset of `parent_caps` or `depth > max_depth`.
    pub fn with_supervision_and_depth(
        id: RunId,
        turn_id: TurnId,
        cancel_token: flm_agent::CancellationToken,
        spec: RunSpec,
        budget: RunBudget,
        bounds: SupervisionBounds,
    ) -> Result<Self, ChatError> {
        if !bounds.requested_caps.is_subset_of(&bounds.parent_caps) {
            return Err(ChatError::Internal {
                details: format!(
                    "Subagent capability set {:?} violates subset invariant (not ⊆ {:?})",
                    bounds.requested_caps, bounds.parent_caps
                ),
            });
        }
        let child_depth = bounds.parent_depth.saturating_add(1);
        if child_depth > bounds.max_depth {
            return Err(ChatError::Internal {
                details: format!(
                    "Subagent depth {child_depth} exceeds max_depth {}",
                    bounds.max_depth
                ),
            });
        }
        let handle = Self::with_token(id, turn_id, cancel_token, spec);
        {
            let mut guard = handle
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.budget = budget;
            guard.depth = child_depth;
            guard.max_depth = bounds.max_depth;
        }
        Ok(Self {
            capability_set: bounds.requested_caps,
            depth: child_depth,
            max_depth: bounds.max_depth,
            ..handle
        })
    }

    /// Record token and tool-call consumption against [`RunBudget`]; when exhausted, transitions to
    /// [`RunStatus::Suspended`] (`SuspendReason::BudgetExhausted`) rather than [`RunStatus::Failed`]
    /// while keeping KV and trajectory state intact (`L79.B.2`).
    pub async fn record_usage_and_check_budget(
        &self,
        tokens_delta: u64,
        tool_calls_delta: u32,
        trajectory_entry: Option<String>,
    ) -> RunStatus {
        let new_state = {
            let mut guard = self
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.record_usage(tokens_delta, tool_calls_delta, trajectory_entry)
        };
        let mut snap = self.snapshot.write().await;
        let delta_u32 = match u32::try_from(tokens_delta) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(tokens_delta, error = %err, "tokens_delta exceeded u32::MAX; clamping");
                u32::MAX
            }
        };
        snap.completion_tokens = snap.completion_tokens.saturating_add(delta_u32);
        snap.spend.worker_completion_tokens = snap.completion_tokens;
        snap.status = match new_state {
            RunState::Suspended(reason) => RunStatus::Suspended { reason },
            RunState::Running => RunStatus::Running,
            RunState::Completed(contract) => {
                snap.result_contract = Some(contract);
                RunStatus::Completed
            }
            RunState::Cancelled => RunStatus::Stopped,
            RunState::Failed(reason) => RunStatus::Failed { reason },
        };
        snap.updated_at = current_timestamp_secs();
        snap.status.clone()
    }

    /// Returns `(kv_state_preserved, trajectory_messages)` verifying in-place state preservation across suspension/resumption (`L79.B.2`).
    #[must_use]
    pub fn kv_and_trajectory_state(&self) -> (bool, Vec<String>) {
        let guard = self
            .supervision
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        (guard.kv_state_preserved, guard.trajectory_messages.clone())
    }

    /// Grants additional [`RunBudget`] and resumes the run in-place if suspended with [`SuspendReason::BudgetExhausted`] (`L79.B.2`).
    pub async fn grant_budget(&self, additional: RunBudget) {
        let (new_budget, new_state) = {
            let mut guard = self
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.grant_budget(additional);
            (guard.budget, guard.state.clone())
        };
        let mut snap = self.snapshot.write().await;
        snap.budget = Some(new_budget);
        if new_state == RunState::Running
            && snap.status
                == (RunStatus::Suspended {
                    reason: SuspendReason::BudgetExhausted,
                })
        {
            snap.status = RunStatus::Running;
        }
        snap.updated_at = current_timestamp_secs();
    }

    /// Suspends the run with [`SuspendReason::BudgetExhausted`] (`L79.B.2`).
    pub async fn exhaust_budget(&self) {
        {
            let mut guard = self
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.exhaust_budget();
        }
        let mut snap = self.snapshot.write().await;
        snap.status = RunStatus::Suspended {
            reason: SuspendReason::BudgetExhausted,
        };
        snap.updated_at = current_timestamp_secs();
    }

    /// Completes the run with a structured [`ResultContract`] (`L79.B.2`).
    pub async fn complete_with_contract(&self, contract: ResultContract) {
        {
            let mut guard = self
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.state = RunState::Completed(contract.clone());
        }
        let mut snap = self.snapshot.write().await;
        snap.result_contract = Some(contract);
        snap.status = RunStatus::Completed;
        snap.updated_at = current_timestamp_secs();
    }

    /// Returns an instantaneous [`RunView`] snapshot from the merged supervision handle (`L79.B.2`).
    #[must_use]
    pub fn attach_view(&self, mode: AttachMode) -> RunView {
        let guard = self
            .supervision
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        guard.attach(mode)
    }

    /// Triggers cancellation of this run.
    pub fn cancel(&mut self) -> bool {
        {
            let mut guard = self
                .supervision
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.cancel();
        }
        self.cancel_token.cancel();
        true
    }
}

/// Callback invoked whenever [`RunRegistry`] mutates (`L80.F.3`).
pub type RunRegistryMutationHook = Arc<dyn Fn() + Send + Sync>;

/// Thread-safe registry tracking all active and recent agent runs across conversations.
#[derive(Default)]
pub struct RunRegistry {
    runs: RwLock<HashMap<RunId, Arc<RwLock<RunSnapshot>>>>,
    on_mutate: std::sync::RwLock<Option<RunRegistryMutationHook>>,
}

impl fmt::Debug for RunRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunRegistry")
            .field("runs", &self.runs)
            .finish_non_exhaustive()
    }
}

impl RunRegistry {
    /// Creates a new empty `RunRegistry`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            runs: RwLock::new(HashMap::new()),
            on_mutate: std::sync::RwLock::new(None),
        }
    }

    /// Registers a mutation callback invoked whenever runs are registered or updated (`L80.F.3`).
    pub fn set_on_mutate(&self, hook: RunRegistryMutationHook) {
        let mut guard = match self.on_mutate.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(hook);
    }

    fn notify_mutate(&self) {
        let maybe_hook = {
            let guard = match self.on_mutate.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        if let Some(hook) = maybe_hook {
            hook();
        }
    }

    /// Registers a new run snapshot.
    pub async fn register(&self, snapshot: Arc<RwLock<RunSnapshot>>) {
        let id = {
            let guard = snapshot.read().await;
            guard.id.clone()
        };
        {
            let mut runs = self.runs.write().await;
            runs.insert(id, snapshot);
        }
        self.notify_mutate();
    }

    /// Restores a list of persisted [`RunSnapshot`]s into the registry (`L75.J.3`).
    pub async fn restore_snapshots(&self, snapshots: Vec<RunSnapshot>) {
        let mut runs = self.runs.write().await;
        runs.clear();
        for mut snap in snapshots {
            if snap.status.is_in_flight() {
                snap.status = RunStatus::Stopped;
            }
            runs.insert(snap.id.clone(), Arc::new(RwLock::new(snap)));
        }
    }

    /// Retrieves a point-in-time snapshot for a given run ID.
    pub async fn get_snapshot(&self, id: &RunId) -> Option<RunSnapshot> {
        let maybe_snap = {
            let runs = self.runs.read().await;
            runs.get(id).cloned()
        };
        if let Some(arc_snap) = maybe_snap {
            let guard = arc_snap.read().await;
            Some(guard.clone())
        } else {
            None
        }
    }

    /// Lists snapshots of all managed runs.
    pub async fn list_snapshots(&self) -> Vec<RunSnapshot> {
        let list: Vec<Arc<RwLock<RunSnapshot>>> = {
            let runs = self.runs.read().await;
            runs.values().cloned().collect()
        };
        let mut snapshots = Vec::with_capacity(list.len());
        for arc_snap in list {
            let guard = arc_snap.read().await;
            snapshots.push(guard.clone());
        }
        snapshots.sort_by_key(|s| s.created_at);
        snapshots
    }

    /// Returns count of currently in-flight runs.
    pub async fn active_count(&self) -> usize {
        let list: Vec<Arc<RwLock<RunSnapshot>>> = {
            let runs = self.runs.read().await;
            runs.values().cloned().collect()
        };
        let mut count = 0;
        for arc_snap in list {
            let guard = arc_snap.read().await;
            if guard.status.is_in_flight() {
                count += 1;
            }
        }
        count
    }

    /// Returns children runs for a given parent run ID.
    pub async fn children_of(&self, parent_id: &RunId) -> Vec<RunSnapshot> {
        let list: Vec<Arc<RwLock<RunSnapshot>>> = {
            let runs = self.runs.read().await;
            runs.values().cloned().collect()
        };
        let mut children = Vec::new();
        for arc_snap in list {
            let guard = arc_snap.read().await;
            if guard.spec.parent.as_ref() == Some(parent_id) {
                children.push(guard.clone());
            }
        }
        children.sort_by_key(|s| s.created_at);
        children
    }

    /// Updates the scheduling priority for all runs matching a conversation ID.
    pub async fn set_priority_for_conversation(
        &self,
        conversation_id: &ConversationId,
        priority: RunPriority,
    ) {
        let list: Vec<Arc<RwLock<RunSnapshot>>> = {
            let runs = self.runs.read().await;
            runs.values().cloned().collect()
        };
        for arc_snap in list {
            let mut guard = arc_snap.write().await;
            if guard.spec.conversation == *conversation_id && !guard.status.is_terminal() {
                guard.spec.priority = priority;
                guard.updated_at = current_timestamp_secs();
            }
        }
    }

    /// Returns active non-terminal turn IDs associated with `conversation_id`.
    pub async fn active_turn_ids_for_conversation(
        &self,
        conversation_id: &ConversationId,
    ) -> Vec<TurnId> {
        let list: Vec<Arc<RwLock<RunSnapshot>>> = {
            let runs = self.runs.read().await;
            runs.values().cloned().collect()
        };
        let mut turn_ids = Vec::new();
        for arc_snap in list {
            let guard = arc_snap.read().await;
            if guard.spec.conversation == *conversation_id
                && !guard.status.is_terminal()
                && let Some(ref tid) = guard.turn_id
            {
                turn_ids.push(tid.clone());
            }
        }
        turn_ids
    }

    /// Updates the lifecycle status of a run.
    pub async fn update_status(&self, id: &RunId, status: RunStatus) {
        let maybe_snap = {
            let runs = self.runs.read().await;
            runs.get(id).cloned()
        };
        if let Some(arc_snap) = maybe_snap {
            {
                let guard = arc_snap.read().await;
                if guard.status == status {
                    return;
                }
            }
            {
                let mut guard = arc_snap.write().await;
                if guard.status == status {
                    return;
                }
                guard.status = status;
                guard.updated_at = current_timestamp_secs();
            }
            self.notify_mutate();
        }
    }

    /// Updates the associated turn identifier of a run.
    pub async fn update_turn_id(&self, id: &RunId, turn_id: TurnId) {
        let maybe_snap = {
            let runs = self.runs.read().await;
            runs.get(id).cloned()
        };
        if let Some(arc_snap) = maybe_snap {
            {
                let mut guard = arc_snap.write().await;
                guard.turn_id = Some(turn_id);
                guard.updated_at = current_timestamp_secs();
            }
            self.notify_mutate();
        }
    }

    /// Updates performance metrics of a run.
    pub async fn update_metrics(
        &self,
        id: &RunId,
        prompt_tokens: Option<u32>,
        completion_tokens: Option<u32>,
        ttft_ms: Option<f32>,
        tok_per_sec: Option<f32>,
    ) {
        let maybe_snap = {
            let runs = self.runs.read().await;
            runs.get(id).cloned()
        };
        if let Some(arc_snap) = maybe_snap {
            {
                let mut guard = arc_snap.write().await;
                if let Some(p) = prompt_tokens {
                    guard.prompt_tokens = p;
                }
                if let Some(c) = completion_tokens {
                    guard.completion_tokens = c;
                }
                if let Some(t) = ttft_ms {
                    guard.ttft_ms = Some(t);
                }
                if let Some(s) = tok_per_sec {
                    guard.tok_per_sec = Some(s);
                }
                guard.updated_at = current_timestamp_secs();
            }
            self.notify_mutate();
        }
    }

    /// Grants additional token budget to a run snapshot (`L76.D.4`).
    pub async fn grant_budget(&self, id: &RunId, additional_tokens: u64) -> bool {
        let maybe_snap = {
            let runs = self.runs.read().await;
            runs.get(id).cloned()
        };
        if let Some(arc_snap) = maybe_snap {
            {
                let mut guard = arc_snap.write().await;
                if let Some(ref mut b) = guard.budget {
                    b.max_tokens = b.max_tokens.saturating_add(additional_tokens);
                } else {
                    guard.budget = Some(RunBudget {
                        max_tokens: additional_tokens,
                        max_tool_calls: 0,
                        max_wall_clock_ms: 0,
                    });
                }
                guard.updated_at = current_timestamp_secs();
            }
            self.notify_mutate();
            true
        } else {
            false
        }
    }

    /// Computes the canonical swarm activity summary across all tracked runs in Rust.
    pub async fn activity_summary(&self) -> SwarmActivitySummary {
        let snapshots = self.list_snapshots().await;
        RunSnapshot::summarize_swarm(&snapshots)
    }
}

/// Shared Rust summary of active agent swarm runs and aggregate throughput.
///
/// Consumed identically by the CLI/TUI (`flm-cli`), headless agents (`flm-agent`),
/// the inference server (`flm-serve`), Web (`flm-web`), and native mobile/desktop (`flm-ffi`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmActivitySummary {
    /// Number of runs currently in flight (`Running`, `Queued`, or `Yielded`).
    pub active_runs: u32,
    /// Number of runs waiting in the admission queue (`Queued`).
    pub queued_runs: u32,
    /// Aggregate decode throughput (`tok/s`) summed across all `Running` agents.
    pub aggregate_tok_per_sec: f32,
    /// Mean time-to-first-token (`ms`) across active runs that have recorded TTFT.
    pub mean_ttft_ms: Option<f32>,
    /// Pre-formatted human-readable pill label (e.g. `"2 agents · 39.8 tok/s"`, `"1 agent · active"`, `"1 agent"`).
    pub display_label: String,
}

mod run_tail;
