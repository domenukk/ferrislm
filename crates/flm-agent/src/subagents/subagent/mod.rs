#![forbid(unsafe_code)]
//! Subagent Identity (`<subagent_identity>`), `report_to_parent`, and `SubagentSupervisor` (`TODO L46.1 & L46.2`).
//!
//! Provides hierarchical `CancellationToken` trees, `<subagent_identity>` rendering, and parent completion handoff.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

pub use crate::SubagentModelTier;
use crate::prompts::render_subagent_identity_prompt;

/// Canonical tool name for subagent completion handoff.
pub const TOOL_NAME_REPORT_TO_PARENT: &str = "report_to_parent";

/// Outcome status of a subagent run delivered to its parent orchestrator (`L46.1`, `L46.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubagentOutcomeStatus {
    /// Subagent completed its assigned task normally via `report_to_parent`.
    Completed,
    /// Subagent encountered an unrecoverable error or blocker.
    Failed,
    /// Subagent was explicitly stopped via `SubagentSupervisor::stop_run(run_id)`.
    CancelledByUser,
}

impl fmt::Display for SubagentOutcomeStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed => f.write_str("completed"),
            Self::Failed => f.write_str("failed"),
            Self::CancelledByUser => f.write_str("cancelled_by_user"),
        }
    }
}

/// Structured handoff event delivered to the caller agent when a subagent concludes (`L46.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubagentCompletedEvent {
    /// Subagent run identifier.
    pub subagent_id: String,
    /// Parent orchestrator run identifier.
    pub parent_run_id: String,
    /// Role title assigned to the subagent.
    pub role: String,
    /// Final outcome status (`Completed`, `Failed`, `CancelledByUser`).
    pub status: SubagentOutcomeStatus,
    /// Concise summary of work performed and conclusions.
    pub summary: String,
    /// Key findings or insights discovered during execution.
    #[serde(default)]
    pub key_findings: Vec<String>,
    /// Workspace files created or modified by the subagent.
    #[serde(default)]
    pub modified_files: Vec<String>,
    /// Generated artifacts or output paths.
    #[serde(default)]
    pub artifacts: Vec<String>,
    /// Final 5-tier execution taint reached by the child subagent (`L83.C.2`).
    #[serde(default)]
    pub final_taint: crate::taint::TurnTaint,
}

/// Arguments accepted by the built-in `report_to_parent` tool (`L46.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReportToParentArgs {
    /// Final status of the subagent (`completed`, `failed`, or `cancelled_by_user`).
    pub status: SubagentOutcomeStatus,
    /// Concise summary of the completed task or blocker.
    pub summary: String,
    /// Bullet list of key findings.
    #[serde(default)]
    pub key_findings: Vec<String>,
    /// Workspace file paths modified during this subagent run.
    #[serde(default)]
    pub modified_files: Vec<String>,
    /// Paths or identifiers of generated artifacts.
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// Hierarchical cancellation token supporting downward cascade without upward/sibling leakage (`L46.2`).
#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<CancellationNode>,
}

struct CancellationNode {
    cancelled: AtomicBool,
    notify: Notify,
    children: Mutex<Vec<std::sync::Weak<Self>>>,
}

impl fmt::Debug for CancellationToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancellationToken")
            .field("is_cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    /// Creates a new root [`CancellationToken`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancellationNode {
                cancelled: AtomicBool::new(false),
                notify: Notify::new(),
                children: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Creates a child [`CancellationToken`] that is automatically cancelled if this parent token
    /// is cancelled, while cancelling the child token does NOT cancel this parent token.
    #[must_use]
    pub fn child_token(&self) -> Self {
        let child = Self::new();
        if self.is_cancelled() {
            child.cancel();
            return child;
        }
        let mut guard = match self.inner.children.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|weak| {
            weak.upgrade()
                .is_some_and(|node| !node.cancelled.load(Ordering::SeqCst))
        });
        guard.push(Arc::downgrade(&child.inner));
        drop(guard);
        if self.is_cancelled() {
            child.cancel();
        }
        child
    }

    /// Returns the number of currently retained child entries on this token.
    #[must_use]
    pub fn child_count(&self) -> usize {
        let guard = match self.inner.children.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Returns `true` if this token has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    /// Cancels this token and cascades cancellation to all descendant tokens.
    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.notify.notify_waiters();
        }
        let children: Vec<Arc<CancellationNode>> = {
            let mut guard = match self.inner.children.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *guard)
                .into_iter()
                .filter_map(|w| w.upgrade())
                .collect()
        };
        for child_node in children {
            let child_tok = Self { inner: child_node };
            child_tok.cancel();
        }
    }

    /// Waits asynchronously until this token is cancelled.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.inner.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// Strongly-typed resolved model identifier or routing descriptor after RAM-budget routing (`L113.E.2`).
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct ResolvedModelId(pub String);

impl ResolvedModelId {
    /// Creates a new [`ResolvedModelId`].
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the resolved model identifier or routing descriptor as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Recovers the requested [`SubagentModelTier`] from a routing descriptor (`L113.E.2`).
    #[must_use]
    pub fn requested_tier(&self) -> SubagentModelTier {
        let stripped = self.0.strip_prefix("remote:").unwrap_or(&self.0);
        SubagentModelTier::from_routing_token(stripped)
    }
}

impl fmt::Display for ResolvedModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::ops::Deref for ResolvedModelId {
    type Target = str;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ResolvedModelId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ResolvedModelId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for ResolvedModelId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&String> for ResolvedModelId {
    fn from(s: &String) -> Self {
        Self(s.clone())
    }
}

impl From<ResolvedModelId> for String {
    fn from(id: ResolvedModelId) -> Self {
        id.0
    }
}

/// Maximum character length of a normalized subagent role slug (`L158.A.2`).
pub const MAX_ROLE_HANDLE_SLUG_CHARS: usize = 32;

/// Fallback role slug when a raw role contains no ASCII alphanumeric characters (`L158.A.2`).
pub const DEFAULT_ROLE_HANDLE_SLUG: &str = "subagent";

/// Converts a raw role or job title into a normalized lowercase ASCII `[a-z0-9-]+` slug (`L158.A.2`).
#[must_use]
pub fn slugify_role_handle(raw_role: &str) -> String {
    let trimmed = raw_role.trim().trim_start_matches('@');
    let mut slug = String::with_capacity(trimmed.len().min(MAX_ROLE_HANDLE_SLUG_CHARS));
    let mut prev_hyphen = true;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_hyphen = false;
            if slug.len() >= MAX_ROLE_HANDLE_SLUG_CHARS {
                break;
            }
        } else if !prev_hyphen && slug.len() + 1 < MAX_ROLE_HANDLE_SLUG_CHARS {
            slug.push('-');
            prev_hyphen = true;
        }
    }
    while slug.ends_with('-') {
        let _popped = slug.pop();
    }
    if slug.is_empty() {
        DEFAULT_ROLE_HANDLE_SLUG.to_owned()
    } else {
        slug
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SupervisedRunNode {
    pub(crate) parent_run_id: Option<String>,
    pub(crate) parent_task_id: Option<crate::durable::AsyncTaskId>,
    pub(crate) role: String,
    pub(crate) role_handle: String,
    pub(crate) requested_model_tier: SubagentModelTier,
    pub(crate) resolved_model_id: ResolvedModelId,
    pub(crate) started_at_ms: u64,
    pub(crate) identity_prompt: String,
    pub(crate) cancel_token: CancellationToken,
    pub(crate) status: Option<SubagentOutcomeStatus>,
    pub(crate) completed_event: Option<(u64, SubagentCompletedEvent)>,
    pub(crate) children: Vec<String>,
    pub(crate) committed: Arc<AtomicBool>,
    pub(crate) log_ring: Arc<crate::log_ring::LogRingBuffer>,
    pub(crate) step_index: u32,
    pub(crate) tokens_generated: u64,
    pub(crate) last_tool_call: Option<String>,
    pub(crate) live_delta_preview: String,
    pub(crate) budget: crate::supervision::RunBudget,
    pub(crate) capability_set: crate::host_capabilities::CapabilitySet,
    pub(crate) result_contract: Option<crate::supervision::ResultContract>,
    pub(crate) suspend_reason: Option<crate::supervision::SuspendReason>,
    pub(crate) execution_control: crate::execution_control::ExecutionControlHandle,
    pub(crate) final_taint: crate::taint::TurnTaint,
}

impl SupervisedRunNode {
    fn new(
        parent_run_id: Option<String>,
        role: String,
        resolved_model_id: ResolvedModelId,
        started_at_ms: u64,
        identity_prompt: String,
        cancel_token: CancellationToken,
        log_ring: Arc<crate::log_ring::LogRingBuffer>,
    ) -> Self {
        let requested_model_tier = resolved_model_id.requested_tier();
        let role_handle = format!("@{}", slugify_role_handle(&role));
        Self {
            parent_run_id,
            parent_task_id: None,
            role,
            role_handle,
            requested_model_tier,
            resolved_model_id,
            started_at_ms,
            identity_prompt,
            cancel_token,
            status: None,
            completed_event: None,
            children: Vec::new(),
            committed: Arc::new(AtomicBool::new(false)),
            log_ring,
            step_index: 0,
            tokens_generated: 0,
            last_tool_call: None,
            live_delta_preview: String::new(),
            budget: crate::supervision::RunBudget::default(),
            capability_set: crate::host_capabilities::CapabilitySet::default(),
            result_contract: None,
            suspend_reason: None,
            execution_control: crate::execution_control::ExecutionControlHandle::default(),
            final_taint: crate::taint::TurnTaint::Trusted,
        }
    }

    fn orchestrator(cancel_token: CancellationToken) -> Self {
        Self::new(
            None,
            "orchestrator".to_owned(),
            ResolvedModelId::new("orchestrator"),
            0,
            String::new(),
            cancel_token,
            Arc::new(crate::log_ring::LogRingBuffer::new()),
        )
    }
}

pub use crate::{
    subagent_fork::{
        ChildForkedKvRecurrentState, ContextForkMode, HybridKvRecurrentSnapshot,
        KdaLayerRecurrentState, ReportToParentTool, SubagentSpec,
    },
    tools::spawn_subagent_params::{
        DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD, DEFAULT_SUBAGENT_PREFILL_WINDOW_TOKENS,
        DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD, DEFAULT_SUBAGENT_ZONE0_TOKENS,
        OrchestratorRuntimeState, OrchestratorSubagentMode, OrchestratorSubagentPlanner,
        OrchestratorSubagentWaveDecision, OrchestratorSubagentWaveInput, OrchestratorTargetChoice,
        SubagentThroughputEstimate, is_lightweight_subagent_wave,
    },
};

/// Callback querying live orchestrator runtime state (`parent_model_id`, `in_flight_agent_count`,
/// `remaining_prefill_tokens`, `coalesce_in_flight_prefill`, `parent_cached_prefix_tokens`) (`L193.B`).
pub type LiveOrchestratorStateFn = Arc<dyn Fn() -> OrchestratorRuntimeState + Send + Sync>;

/// Co-residency and throughput metadata for a registered compact/cloud subagent backend (`L193.B`).
#[derive(Debug, Clone)]
pub struct CoResidentBackendInfo {
    /// Canonical model identifier served by this backend.
    pub model_id: String,
    /// Associated tier slot (`Tiny`, `Small`, `SmallCloud`), if known.
    pub tier: Option<flm_common::tiers::ModelTierSlot>,
    /// Optional empirical or tier-derived throughput estimate.
    pub throughput: Option<SubagentThroughputEstimate>,
    /// Whether dispatching to this backend leaves the parent model's weights resident without eviction.
    pub can_co_reside_without_eviction: bool,
    /// Registered [`crate::backend::InferenceBackend`] handle.
    pub backend: Arc<dyn crate::backend::InferenceBackend>,
}

/// Wave-scoped Zone 0 and session-fork execution overrides for [`SubagentSupervisor::spawn_subagent_with_wave_options`] (`L193.B`).
#[derive(Debug, Clone, Default)]
pub struct SubagentWaveExecutionOptions {
    /// Pre-resolved execution backend for all children in the uniform wave.
    pub explicit_backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    /// Wave-uniform radix-page-aligned Zone 0 `(system_prompt, sorted_tools)` shared across all siblings.
    pub precomputed_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
    /// Pre-warmed session ID (`wave_zone0_sid` or `parent_sid`) from which each child forks its KV prefix.
    pub fork_source_session_id: Option<crate::types::SessionId>,
    /// Content-addressed `warmed_wave_zone0` cache key backing `fork_source_session_id` (invalidated on fork miss).
    pub wave_zone0_cache_key: Option<String>,
    /// Whether this child wave is reusing the active parent's warm KV prefix.
    pub reuse_parent_prefill: Option<bool>,
    /// Wave-level override for whether any task in the wave requires workspace/shell tools.
    pub wave_needs_workspace_tools: Option<bool>,
    /// Whether the child should demote the parent session while running (`None` defaults to `true`).
    pub demote_parent_while_running: Option<bool>,
}

/// Complete wave execution plan produced by [`SubagentSupervisor::plan_subagent_wave`] (`L193.B`).
#[derive(Debug, Clone)]
pub struct PlannedSubagentWaveExecution {
    /// Resolved execution backend for the wave, if attached.
    pub backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    /// Effective model identifier recorded on child outcomes.
    pub resolved_model_id: ResolvedModelId,
    /// Recorded routing reason (`CostModelFavourable`, `SwapNotWorthIt`, `AgentRequested`).
    pub routing_reason: crate::model_roster::RoutingReason,
    /// Underlying analytical Roofline planner decision.
    pub decision: OrchestratorSubagentWaveDecision,
    /// Whether children reuse the parent model's warm KV prefix.
    pub reuse_parent_prefill: bool,
    /// Whether the wave should pre-warm a shared Zone 0 anchor once (`wave_size >= 2`) before launching children.
    pub elect_wave_prefix_leader: bool,
    /// Whether any task in the wave requests workspace or shell tools.
    pub wave_needs_workspace_tools: bool,
    /// Measured or estimated cached Zone 0 tokens already warm on the candidate compact model (`L194.B`).
    pub small_cached_prefix_tokens: usize,
}

#[derive(Default)]
pub(crate) struct SupervisorInner {
    pub(crate) runs: BTreeMap<String, SupervisedRunNode>,
    pub(crate) role_counts_by_parent: BTreeMap<(String, String), usize>,
    pub(crate) handle_to_run_id: BTreeMap<String, String>,
    pub(crate) parent_handle_to_run_id: BTreeMap<(String, String), String>,
    pub(crate) mailbox_hub: Option<crate::mailbox::AgentMailboxHub>,
    completion_seq: u64,
    kv_snapshots: BTreeMap<String, HybridKvRecurrentSnapshot>,
    child_forks: BTreeMap<String, ChildForkedKvRecurrentState>,
    pub(crate) backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    pub(crate) model_backends: BTreeMap<String, Arc<dyn crate::backend::InferenceBackend>>,
    pub(crate) synced_model_backend_keys: std::collections::BTreeSet<String>,
    pub(crate) synced_fallback_alias_keys: std::collections::BTreeSet<String>,
    pub(crate) co_resident_backends: BTreeMap<String, CoResidentBackendInfo>,
    pub(crate) synced_co_resident_keys: std::collections::BTreeSet<String>,
    pub(crate) throughput_estimates: BTreeMap<String, SubagentThroughputEstimate>,
    pub(crate) live_orchestrator_state_fn: Option<LiveOrchestratorStateFn>,
    pub(crate) role_backends: BTreeMap<String, (String, Arc<dyn crate::backend::InferenceBackend>)>,
    pub(crate) parent_zone0: BTreeMap<String, (String, Vec<crate::tool::ToolSpec>)>,
    pub(crate) default_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
    pub(crate) yield_handler: Option<Arc<dyn crate::agent_loop::YieldHandler>>,
    pub(crate) parent_session_ids: BTreeMap<String, crate::types::SessionId>,
    pub(crate) parent_registry: Option<crate::registry::ToolRegistry>,
    pub(crate) supervision_handles: BTreeMap<
        String,
        (
            crate::supervision::RunHandle,
            crate::host_capabilities::CapabilitySet,
        ),
    >,
}

impl fmt::Debug for SupervisorInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupervisorInner")
            .field("runs", &self.runs.len())
            .field("has_backend", &self.backend.is_some())
            .finish_non_exhaustive()
    }
}

/// Maximum number of content-addressed cross-wave Zone 0 entries retained by [`SubagentSupervisor`] (`L194.B`).
pub const MAX_WARMED_ZONE0_ENTRIES: usize = 32;

/// Canonical shared conversation ID for content-addressed cross-wave Zone 0 `RadixKvCache` anchors (`L194.B`).
pub const SUBAGENT_ZONE0_CONVERSATION_ID: &str = "flm_subagent_zone0";

/// Branch ID prefix for content-addressed cross-wave Zone 0 `RadixKvCache` anchors (`L194.B`).
pub const WAVE_ZONE0_BRANCH_PREFIX: &str = "wave_zone0_";

/// Computes a SHA-256 content-addressed cache key and persistent cross-wave [`crate::types::SessionId`] (`L194.B`).
///
/// Keyed by `(model_id, execution_mode, zone0_prompt, sanitized_tools)`.
#[must_use]
pub fn compute_wave_zone0_cache_key(
    model_id: &str,
    execution_mode: flm_config::SessionExecutionMode,
    zone0_prompt: &str,
    sanitized_tools: &[crate::tool::ToolSpec],
) -> (String, crate::types::SessionId) {
    SubagentSupervisor::compute_wave_zone0_cache_key(
        model_id,
        execution_mode,
        zone0_prompt,
        sanitized_tools,
    )
}

/// Hierarchical subagent supervisor (`L46.1`, `L46.2`, `L72.B.3`, `L72.B.5`, `L72.E.5`, `L72.F.6`, `L75.D.2`, `L80.I.2`).
#[derive(Debug, Clone, Default)]
pub struct SubagentSupervisor {
    pub(crate) inner: Arc<Mutex<SupervisorInner>>,
    pub(crate) warmed_wave_zone0: Arc<Mutex<std::collections::HashMap<String, usize>>>,
    inbox: crate::inbox::AgentInbox,
}

/// Parameters for [`SubagentSupervisor::spawn_subagent`] (`L75.D.2`, `L80.I.2`, `L113.E.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentSpawnRequest {
    /// Identifier of the parent orchestrator run.
    pub parent_run_id: String,
    /// Task prompt instructions for the child subagent.
    pub prompt: String,
    /// Human-readable role description or job title.
    pub role: String,
    /// Strongly-typed resolved model identifier or routing descriptor (`L113.E.2`).
    pub model_tier: ResolvedModelId,
    /// Maximum execution steps before mandatory termination.
    pub max_steps: u32,
    /// Optional parent task ID in the async runtime.
    pub parent_task_id: Option<crate::durable::AsyncTaskId>,
    /// Epoch timestamp milliseconds when execution started.
    pub started_at_ms: u64,
}

fn canonical_subagent_handle_id(raw: &str) -> crate::durable::SubagentRunId {
    crate::durable::SubagentRunId::parse(raw).unwrap_or_else(|err| {
        tracing::debug!(error = %err, raw, "Subagent handle ID is not canonical; deriving deterministic hash ID");
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in raw.as_bytes() {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        crate::durable::SubagentRunId::from_seq(hash & 0xffff_ffff)
    })
}

mod subagent_child_loop;
pub(crate) use subagent_child_loop::{
    policy_requests_inter_agent_messaging, wave_requests_inter_agent_messaging,
};
mod subagent_report_tool;
mod subagent_tail;
