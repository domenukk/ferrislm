#![forbid(unsafe_code)]
//! Multi-model roster rendering, `RoutingReason` taxonomy, and the `list_models` introspection tool (`L100.A.2`, `L100.B.2`).
//!
//! Renders the `<model_roster>` system block (via `prompts/system/model_roster.tmpl.md`)
//! only when `spawn_subagent` is enabled and at least two usable models exist in the roster,
//! capped at [`MAX_MODEL_ROSTER_ROWS`] rows (`<= 8` rows, `<= 180` tokens).

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    prompts::render_model_roster_template,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Wire name for the `list_models` pure introspection tool (`L100.B.2`).
pub const TOOL_NAME_LIST_MODELS: &str = "list_models";

/// Maximum number of `<model_roster>` rows injected into the prompt (`L100.B.2`).
pub const MAX_MODEL_ROSTER_ROWS: usize = 8;

/// Description for `list_models` tool (`<= 15` words, caveman style).
pub const LIST_MODELS_TOOL_DESCRIPTION: &str =
    "List installed/remote models with size class, residency, role fitness, and measured speed.";

/// Derived size class for a model (`L100.B.1`, `docs/design/multi_model_orchestration.md` §7.2).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RosterModelSizeClass {
    /// `< 1 GiB` active footprint or `<= 1.5B` active parameters.
    Nano,
    /// `1..3 GiB` active footprint (`2B..4B` dense or `E2B..E4B`).
    Compact,
    /// `3..7 GiB` active footprint (`7B..9B` dense or `3B`-active MoE).
    Standard,
    /// `7..16 GiB` active footprint (`14B..32B`).
    Large,
    /// `> 16 GiB` or cloud frontier model.
    Flagship,
}

impl RosterModelSizeClass {
    /// Canonical lowercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Compact => "compact",
            Self::Standard => "standard",
            Self::Large => "large",
            Self::Flagship => "flagship",
        }
    }

    /// Derives [`RosterModelSizeClass`] from `active_params` and `disk_bytes` (`L100.B.1`).
    #[must_use]
    pub const fn derive(active_params: u64, disk_bytes: u64, is_remote: bool) -> Self {
        const ONE_GIB: u64 = 1024 * 1024 * 1024;
        if is_remote && disk_bytes == 0 && active_params == 0 {
            return Self::Flagship;
        }
        if disk_bytes > 16 * ONE_GIB || active_params > 32_000_000_000 {
            Self::Flagship
        } else if disk_bytes >= 7 * ONE_GIB || active_params >= 14_000_000_000 {
            Self::Large
        } else if disk_bytes >= 3 * ONE_GIB || active_params > 4_500_000_000 {
            Self::Standard
        } else if disk_bytes >= ONE_GIB || active_params > 1_500_000_000 {
            Self::Compact
        } else {
            Self::Nano
        }
    }
}

impl fmt::Display for RosterModelSizeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live residency state of a model (`L100.B.1`, `L100.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RosterModelResidency {
    /// Active on GPU/compute device (`0 ms` switch cost).
    Active,
    /// Parked in `mmap` page cache with Warm/Cold session state.
    Parked,
    /// Unloaded on disk (`cold`).
    Unloaded,
    /// Remote HTTP/cloud endpoint (`0 B` local RAM).
    Remote,
}

impl RosterModelResidency {
    /// Canonical lowercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Parked => "parked",
            Self::Unloaded => "unloaded",
            Self::Remote => "remote",
        }
    }
}

impl fmt::Display for RosterModelResidency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Worker fitness verdict for a model (`L100.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case", tag = "state", content = "reason")]
pub enum RosterWorkerFitness {
    /// Model lacks required capability (e.g., `"no tool calling"`).
    Unsuitable(String),
    /// Model is capable and fits within the memory budget.
    Usable,
    /// Model is optimal for bounded worker waves (`Nano`/`Compact` with native/prompted tool calling).
    Preferred,
}

impl RosterWorkerFitness {
    /// Returns `true` if the model can execute worker tasks (`Usable` or `Preferred`).
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        matches!(self, Self::Usable | Self::Preferred)
    }

    /// Canonical compact label for `<model_roster>` rows.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Preferred => "preferred".to_owned(),
            Self::Usable => "usable".to_owned(),
            Self::Unsuitable(reason) => format!("unsuitable({reason})"),
        }
    }
}

impl fmt::Display for RosterWorkerFitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Empirical speed and swap measurement for `<model_roster>` (`L100.B.1`).
///
/// Never populated from hardcoded defaults; unbenchmarked models remain [`Self::Unmeasured`]
/// and render `"unmeasured"` in `<model_roster>`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum RosterSpeedMeasurement {
    /// Model has not been benchmarked on this device yet.
    Unmeasured,
    /// Measured decode throughput and swap latency on this device.
    Measured {
        /// Empirical decode throughput in tokens/sec.
        decode_tok_s: f32,
        /// Empirical cold/parked swap-in latency in milliseconds.
        swap_ms: u32,
    },
}

impl RosterSpeedMeasurement {
    /// Formats the speed cell for `<model_roster>` markdown tables.
    #[must_use]
    pub fn format_cell(self, residency: RosterModelResidency) -> String {
        match self {
            Self::Unmeasured => "unmeasured".to_owned(),
            Self::Measured {
                decode_tok_s,
                swap_ms,
            } => {
                let effective_swap = if residency == RosterModelResidency::Active {
                    0
                } else {
                    swap_ms
                };
                format!("{decode_tok_s:.0} tok/s (swap ~{effective_swap}ms)")
            }
        }
    }
}

/// Reason recorded when a turn or subagent wave is routed to a specific model (`L100.C.1`, `L100.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RoutingReason {
    /// Explicit user selection or `@<model-id>` composer pin.
    UserPinned,
    /// Explicit `worker_model` requested by the parent orchestrator.
    AgentRequested,
    /// Automatically routed because the turn requires a capability (e.g. vision/audio).
    CapabilityRequired,
    /// `ModelAffinityScheduler` switch inequality favoured swapping to a faster compact worker.
    CostModelFavourable,
    /// Requested swap failed the switch inequality (`N * (w_a - w_w) / B <= 2 * C_swap + eps`); kept active model.
    SwapNotWorthIt,
    /// Requested model refused by `MemoryBudget`; fell back to active or compact model.
    BudgetRefused,
    /// Requested model was unavailable or unsuitable; fell back to active model.
    ModelUnavailable,
}

impl RoutingReason {
    /// Canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserPinned => "user_pinned",
            Self::AgentRequested => "agent_requested",
            Self::CapabilityRequired => "capability_required",
            Self::CostModelFavourable => "cost_model_favourable",
            Self::SwapNotWorthIt => "swap_not_worth_it",
            Self::BudgetRefused => "budget_refused",
            Self::ModelUnavailable => "model_unavailable",
        }
    }
}

impl fmt::Display for RoutingReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_context_window() -> String {
    "32k".to_owned()
}

/// Single entry in the `<model_roster>` table and `list_models` tool output (`L100.B.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRosterRow {
    /// Canonical model identifier (e.g. `"minicpm5-2b"`).
    pub id: String,
    /// Derived size class (`Nano`, `Compact`, `Standard`, `Large`, `Flagship`).
    pub size_class: RosterModelSizeClass,
    /// Current residency state (`Active`, `Parked`, `Unloaded`, `Remote`).
    pub residency: RosterModelResidency,
    /// Fitness for bounded subagent worker execution.
    pub worker_fitness: RosterWorkerFitness,
    /// Empirical speed/swap measurement (or `Unmeasured`).
    pub speed: RosterSpeedMeasurement,
    /// Context window representation (e.g. `"128k"`, `"262k"`, `"32k"`).
    #[serde(default = "default_context_window")]
    pub context_window: String,
}

impl ModelRosterRow {
    /// Formats a single pipe-delimited table row for `prompts/system/model_roster.tmpl.md`.
    #[must_use]
    pub fn to_markdown_row(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} | {} |",
            self.id,
            self.size_class.as_str(),
            self.residency.as_str(),
            self.speed.format_cell(self.residency),
            self.context_window,
            self.worker_fitness.label(),
        )
    }
}

/// Renders the `<model_roster>` system zone (`L100.B.2`).
///
/// Injection gating rules (`docs/design/multi_model_orchestration.md` §8.1):
/// 1. If `!has_spawn_subagent` (e.g. inside a child worker subagent), returns `""` (`0` tokens).
/// 2. If fewer than `2` models in `rows` are usable (`worker_fitness.is_usable` or `residency == Active`),
///    returns `""` (`0` tokens).
/// 3. Capped at [`MAX_MODEL_ROSTER_ROWS`] (`8`) best worker-fitness rows.
#[must_use]
pub fn render_model_roster_zone(rows: &[ModelRosterRow], has_spawn_subagent: bool) -> String {
    if !has_spawn_subagent {
        return String::new();
    }
    let mut usable_rows: Vec<&ModelRosterRow> = rows
        .iter()
        .filter(|r| r.worker_fitness.is_usable() || r.residency == RosterModelResidency::Active)
        .collect();
    if usable_rows.len() < 2 {
        return String::new();
    }

    usable_rows.sort_by(|a, b| {
        let fitness_rank = |f: &RosterWorkerFitness| match f {
            RosterWorkerFitness::Preferred => 0,
            RosterWorkerFitness::Usable => 1,
            RosterWorkerFitness::Unsuitable(_) => 2,
        };
        let res_rank = |r: &RosterModelResidency| match r {
            RosterModelResidency::Active => 0,
            RosterModelResidency::Parked => 1,
            RosterModelResidency::Unloaded => 2,
            RosterModelResidency::Remote => 3,
        };
        fitness_rank(&a.worker_fitness)
            .cmp(&fitness_rank(&b.worker_fitness))
            .then_with(|| res_rank(&a.residency).cmp(&res_rank(&b.residency)))
            .then_with(|| a.id.cmp(&b.id))
    });

    let formatted_rows = usable_rows
        .into_iter()
        .take(MAX_MODEL_ROSTER_ROWS)
        .map(ModelRosterRow::to_markdown_row)
        .collect::<Vec<_>>()
        .join("\n");

    render_model_roster_template(&formatted_rows).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "Failed to render model_roster.tmpl.md");
        String::new()
    })
}

/// Arguments for the `list_models` tool (`L100.B.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListModelsArgs {
    /// Optional size class filter (`"nano"`, `"compact"`, `"standard"`, `"large"`, `"flagship"`).
    #[serde(default)]
    pub size_class: Option<String>,
    /// When `true`, includes models marked `unsuitable` for worker tasks.
    #[serde(default)]
    pub include_unsuitable: Option<bool>,
}

/// Pure introspection tool returning full [`ModelRosterRow`] descriptors (`L100.B.2`).
pub struct ListModelsTool {
    spec: ToolSpec,
    roster_provider: Arc<dyn Fn() -> Vec<ModelRosterRow> + Send + Sync>,
}

impl fmt::Debug for ListModelsTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ListModelsTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl ListModelsTool {
    /// Creates a new `ListModelsTool` backed by a static slice of [`ModelRosterRow`]s.
    #[must_use]
    pub fn from_rows(rows: Vec<ModelRosterRow>) -> Self {
        Self::new(Arc::new(move || rows.clone()))
    }

    /// Creates a new `ListModelsTool` backed by a dynamic provider closure.
    #[must_use]
    pub fn new(roster_provider: Arc<dyn Fn() -> Vec<ModelRosterRow> + Send + Sync>) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_list_models_description());
        Self {
            spec,
            roster_provider,
        }
    }
}

/// Strongly-typed response returned by [`ListModelsTool`] (`list_models`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListModelsResponse {
    /// Filtered model roster entries.
    pub models: Vec<ModelRosterRow>,
    /// Number of returned models.
    pub count: usize,
}

impl Tool for ListModelsTool {
    fn name(&self) -> &ToolName {
        &self.spec.name
    }

    fn description(&self) -> &str {
        &self.spec.description
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed =
                ListModelsArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid arguments for list_models: {err}"),
                })?;
            let include_unsuitable = matches!(parsed.include_unsuitable, Some(true));
            let filter_size = parsed
                .size_class
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let all_rows = (self.roster_provider)();
            let filtered: Vec<ModelRosterRow> = all_rows
                .into_iter()
                .filter(|row| {
                    if !include_unsuitable && !row.worker_fitness.is_usable() {
                        return false;
                    }
                    if let Some(size_str) = filter_size {
                        return row.size_class.as_str().eq_ignore_ascii_case(size_str);
                    }
                    true
                })
                .collect();

            let count = filtered.len();
            serde_json::to_value(ListModelsResponse {
                models: filtered,
                count,
            })
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing ListModelsResponse: {err}"),
            })
        })
    }
}

crate::impl_rust_tool_for!(
    ListModelsTool,
    ListModelsArgs,
    TOOL_NAME_LIST_MODELS,
    LIST_MODELS_TOOL_DESCRIPTION,
    crate::prompts::render_tool_list_models_description
);
