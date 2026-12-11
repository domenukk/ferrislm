#![forbid(unsafe_code)]
//! Parameter types and wave resolution for [`super::SpawnSubagentTool`] (`docs/agent_core.md` §6.2, `L80.I.2`).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::permission::Permission;

/// Default maximum steps for a subagent run if not specified.
pub const DEFAULT_SUBAGENT_MAX_STEPS: u32 = 32;

/// Default timeout in milliseconds when awaiting subagent wave completion.
pub const DEFAULT_WAVE_TIMEOUT_MS: u64 = 5_000;

/// Default shared Zone 0 (`System + Tools`) prefix size in tokens when unmeasured (`L193.B`).
pub const DEFAULT_SUBAGENT_ZONE0_TOKENS: usize = 512;

/// Default per-child `<subagent_identity> + task_prompt` diverging suffix size in tokens (`L193.B`).
pub const DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD: usize = 96;

/// Default expected decode tokens generated per child subagent across its turn (`L193.B`).
pub const DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD: usize = 192;

/// Default prefill batch window token capacity for coalescing concurrent turns (`L193.B`).
pub const DEFAULT_SUBAGENT_PREFILL_WINDOW_TOKENS: usize = 2_048;

/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::Tiny` (`0.5B–2B`).
pub const TINY_DEFAULT_PP_TOK_S: f32 = 800.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::Tiny` (`0.5B–2B`).
pub const TINY_DEFAULT_TG_TOK_S: f32 = 120.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::Small` (`3B–5B`).
pub const SMALL_DEFAULT_PP_TOK_S: f32 = 400.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::Small` (`3B–5B`).
pub const SMALL_DEFAULT_TG_TOK_S: f32 = 55.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::Medium` (`7B–9B` / `3B`-active MoE).
pub const MEDIUM_DEFAULT_PP_TOK_S: f32 = 250.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::Medium` (`7B–9B` / `3B`-active MoE).
pub const MEDIUM_DEFAULT_TG_TOK_S: f32 = 35.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::Large` (`14B–35B`).
pub const LARGE_DEFAULT_PP_TOK_S: f32 = 40.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::Large` (`14B–35B`).
pub const LARGE_DEFAULT_TG_TOK_S: f32 = 14.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::XLarge` (`70B–145B+`).
pub const XLARGE_DEFAULT_PP_TOK_S: f32 = 30.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::XLarge` (`70B–145B+`).
pub const XLARGE_DEFAULT_TG_TOK_S: f32 = 9.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::SmallCloud`.
pub const SMALL_CLOUD_DEFAULT_PP_TOK_S: f32 = 1_000.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::SmallCloud`.
pub const SMALL_CLOUD_DEFAULT_TG_TOK_S: f32 = 120.0;
/// Structural prefill throughput (`tok/s`) default for `ModelTierSlot::LargeCloud`.
pub const LARGE_CLOUD_DEFAULT_PP_TOK_S: f32 = 500.0;
/// Structural decode throughput (`tok/s`) default for `ModelTierSlot::LargeCloud`.
pub const LARGE_CLOUD_DEFAULT_TG_TOK_S: f32 = 45.0;

/// Minimum clamped throughput (`tok/s`) preventing division by zero in Roofline latency estimates.
const MIN_POSITIVE_THROUGHPUT_TOK_S: f64 = 0.1;

/// Milliseconds per second for Roofline latency conversion.
const MILLIS_PER_SECOND_F64: f64 = 1_000.0;

/// Maximum finite millisecond estimate before clamping.
const MAX_FINITE_ESTIMATE_MS: f64 = 3_600_000_000.0;

pub use flm_config::tiers::OrchestratorSubagentMode;

/// Prefill and decode throughput estimate (`tokens / sec`) for analytical Roofline subagent wave planning (`L193.B`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubagentThroughputEstimate {
    /// Prompt prefill throughput in tokens per second.
    pub pp_tok_per_sec: f32,
    /// Token generation / decode throughput in tokens per second.
    pub tg_tok_per_sec: f32,
}

impl Default for SubagentThroughputEstimate {
    fn default() -> Self {
        Self::for_tier_slot(flm_common::tiers::ModelTierSlot::Medium)
    }
}

impl SubagentThroughputEstimate {
    /// Creates a new [`SubagentThroughputEstimate`].
    #[must_use]
    pub const fn new(pp_tok_per_sec: f32, tg_tok_per_sec: f32) -> Self {
        Self {
            pp_tok_per_sec,
            tg_tok_per_sec,
        }
    }

    /// Returns structural default prefill and decode throughput for `slot` when empirical measurements are absent.
    #[must_use]
    pub const fn for_tier_slot(slot: flm_common::tiers::ModelTierSlot) -> Self {
        match slot {
            flm_common::tiers::ModelTierSlot::Tiny => {
                Self::new(TINY_DEFAULT_PP_TOK_S, TINY_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::Small => {
                Self::new(SMALL_DEFAULT_PP_TOK_S, SMALL_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::Medium => {
                Self::new(MEDIUM_DEFAULT_PP_TOK_S, MEDIUM_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::Large => {
                Self::new(LARGE_DEFAULT_PP_TOK_S, LARGE_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::XLarge => {
                Self::new(XLARGE_DEFAULT_PP_TOK_S, XLARGE_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::SmallCloud => {
                Self::new(SMALL_CLOUD_DEFAULT_PP_TOK_S, SMALL_CLOUD_DEFAULT_TG_TOK_S)
            }
            flm_common::tiers::ModelTierSlot::LargeCloud => {
                Self::new(LARGE_CLOUD_DEFAULT_PP_TOK_S, LARGE_CLOUD_DEFAULT_TG_TOK_S)
            }
        }
    }

    /// Computes analytical Roofline wall-clock duration in milliseconds for `(prefill_tokens, decode_tokens)`.
    #[must_use]
    pub fn estimate_latency_ms(self, prefill_tokens: usize, decode_tokens: usize) -> u64 {
        let pp_rate = if self.pp_tok_per_sec.is_finite()
            && f64::from(self.pp_tok_per_sec) >= MIN_POSITIVE_THROUGHPUT_TOK_S
        {
            f64::from(self.pp_tok_per_sec)
        } else {
            MIN_POSITIVE_THROUGHPUT_TOK_S
        };
        let tg_rate = if self.tg_tok_per_sec.is_finite()
            && f64::from(self.tg_tok_per_sec) >= MIN_POSITIVE_THROUGHPUT_TOK_S
        {
            f64::from(self.tg_tok_per_sec)
        } else {
            MIN_POSITIVE_THROUGHPUT_TOK_S
        };
        let pp_tokens_f64 = f64::from(u32::try_from(prefill_tokens).unwrap_or(1_000_000_000));
        let tg_tokens_f64 = f64::from(u32::try_from(decode_tokens).unwrap_or(1_000_000_000));
        let total_ms =
            ((pp_tokens_f64 / pp_rate) + (tg_tokens_f64 / tg_rate)) * MILLIS_PER_SECOND_F64;
        if !total_ms.is_finite() || total_ms <= 0.0 {
            0
        } else if total_ms >= MAX_FINITE_ESTIMATE_MS {
            3_600_000_000
        } else {
            let rounded = total_ms.round();
            let secs = std::time::Duration::from_secs_f64(rounded / MILLIS_PER_SECOND_F64);
            u64::try_from(secs.as_millis()).unwrap_or(3_600_000_000)
        }
    }
}

/// Selected execution target produced by [`OrchestratorSubagentPlanner`] (`L193.B`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum OrchestratorTargetChoice {
    /// Keep subagents on the active parent/orchestrator model to reuse its mounted weights and KV prefix.
    ReuseParentActive,
    /// Route the uniform subagent wave to a co-resident smaller model without evicting the parent.
    CoResidentSmall {
        /// Selected compact model identifier.
        model_id: String,
        /// Associated model tier slot (`Tiny`, `Small`, `SmallCloud`), if known.
        tier: Option<flm_common::tiers::ModelTierSlot>,
    },
}

impl OrchestratorTargetChoice {
    /// Returns `true` if a co-resident smaller model was chosen.
    #[must_use]
    pub const fn is_co_resident_small(&self) -> bool {
        matches!(self, Self::CoResidentSmall { .. })
    }

    /// Returns the chosen smaller model ID when [`Self::CoResidentSmall`] was selected.
    #[must_use]
    pub const fn small_model_id(&self) -> Option<&str> {
        match self {
            Self::ReuseParentActive => None,
            Self::CoResidentSmall { model_id, .. } => Some(model_id.as_str()),
        }
    }
}

/// Live runtime state snapshot reported to [`crate::subagent::SubagentSupervisor`] for orchestrator cost routing (`L193.B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrchestratorRuntimeState {
    /// Active parent/orchestrator model identifier, if known.
    pub parent_model_id: Option<String>,
    /// Active parent/orchestrator [`flm_common::tiers::ModelTierSlot`], if known.
    pub parent_tier: Option<flm_common::tiers::ModelTierSlot>,
    /// Empirical or tier-derived throughput for the active parent model.
    pub parent_throughput: Option<SubagentThroughputEstimate>,
    /// Number of concurrent agents/turns already running alongside the caller.
    pub in_flight_agent_count: usize,
    /// Remaining free token capacity in the coalesced prefill batch window.
    pub remaining_prefill_tokens: usize,
    /// Whether concurrent agents coalesce onto the active model's prefill window.
    pub coalesce_in_flight_prefill: bool,
    /// Warm prefix tokens already cached in `RadixKvCache` / `SessionRegistry` for the parent.
    pub parent_cached_prefix_tokens: usize,
    /// Default orchestrator subagent mode when a `spawn_subagent` call omits `orchestrator_mode`.
    pub default_mode: OrchestratorSubagentMode,
}

impl Default for OrchestratorRuntimeState {
    fn default() -> Self {
        Self {
            parent_model_id: None,
            parent_tier: None,
            parent_throughput: None,
            in_flight_agent_count: 0,
            remaining_prefill_tokens: DEFAULT_SUBAGENT_PREFILL_WINDOW_TOKENS,
            coalesce_in_flight_prefill: true,
            parent_cached_prefix_tokens: 0,
            default_mode: OrchestratorSubagentMode::Auto,
        }
    }
}

/// Input parameters to [`OrchestratorSubagentPlanner::plan_wave`] (`L193.B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrchestratorSubagentWaveInput {
    /// Active [`OrchestratorSubagentMode`].
    pub mode: OrchestratorSubagentMode,
    /// Requested [`SubagentModelTier`] for the wave.
    pub requested_tier: SubagentModelTier,
    /// Number of child subagents in the wave (`K >= 1`).
    pub wave_size: usize,
    /// Whether the wave tasks/roles represent lightweight explore/search/read/summarize work.
    pub wave_appears_lightweight: bool,
    /// Shared Zone 0 prefix tokens (`0` auto-derives from `parent_cached_prefix_tokens` or [`DEFAULT_SUBAGENT_ZONE0_TOKENS`]).
    pub zone0_prefix_tokens: usize,
    /// Optional Zone 0 prefix token count on the small model (`0` uses effective shared prefix tokens).
    pub small_zone0_prefix_tokens: usize,
    /// Warm prefix tokens already cached on the parent model (`RadixKvCache`).
    pub parent_cached_prefix_tokens: usize,
    /// Warm prefix tokens already cached on the small model (`0` when cold).
    pub small_cached_prefix_tokens: usize,
    /// Diverging `<subagent_identity> + task_prompt` suffix tokens per child.
    pub suffix_tokens_per_child: usize,
    /// Expected generated decode tokens per child.
    pub expected_decode_tokens_per_child: usize,
    /// Active parent model throughput (`pp_tok_per_sec`, `tg_tok_per_sec`).
    pub parent_throughput: SubagentThroughputEstimate,
    /// Candidate co-resident smaller model identifier, if available.
    pub small_model_id: Option<String>,
    /// Candidate smaller model tier slot (`Tiny`, `Small`, `SmallCloud`), if known.
    pub small_tier: Option<flm_common::tiers::ModelTierSlot>,
    /// Candidate smaller model throughput (`None` derives from `small_tier` or `Small` default).
    pub small_throughput: Option<SubagentThroughputEstimate>,
    /// Whether routing to `small_model_id` leaves the parent model's weights resident without eviction.
    pub small_can_co_reside_without_eviction: bool,
    /// Number of concurrent agents/turns already running alongside the caller.
    pub in_flight_agent_count: usize,
    /// Remaining token capacity in the coalesced prefill window.
    pub remaining_prefill_tokens: usize,
    /// Whether concurrent turns/subagents coalesce onto the active model's prefill.
    pub coalesce_in_flight_prefill: bool,
}

impl Default for OrchestratorSubagentWaveInput {
    fn default() -> Self {
        Self {
            mode: OrchestratorSubagentMode::Auto,
            requested_tier: SubagentModelTier::Default,
            wave_size: 1,
            wave_appears_lightweight: true,
            zone0_prefix_tokens: 0,
            small_zone0_prefix_tokens: 0,
            parent_cached_prefix_tokens: 0,
            small_cached_prefix_tokens: 0,
            suffix_tokens_per_child: DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD,
            expected_decode_tokens_per_child: DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD,
            parent_throughput: SubagentThroughputEstimate::for_tier_slot(
                flm_common::tiers::ModelTierSlot::Large,
            ),
            small_model_id: None,
            small_tier: None,
            small_throughput: None,
            small_can_co_reside_without_eviction: false,
            in_flight_agent_count: 0,
            remaining_prefill_tokens: DEFAULT_SUBAGENT_PREFILL_WINDOW_TOKENS,
            coalesce_in_flight_prefill: true,
        }
    }
}

/// Decision produced by [`OrchestratorSubagentPlanner::plan_wave`] (`L193.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrchestratorSubagentWaveDecision {
    /// Selected execution target (`ReuseParentActive` vs `CoResidentSmall`).
    pub chosen_target: OrchestratorTargetChoice,
    /// Recorded model routing reason.
    pub reason: crate::model_roster::RoutingReason,
    /// Whether child subagents should reuse the active parent's warm KV prefix.
    pub reuse_parent_prefill: bool,
    /// Whether the wave should pre-warm a shared Zone 0 anchor once (`wave_size >= 2`) and fork across siblings.
    pub elect_wave_prefix_leader: bool,
    /// Analytical Roofline latency estimate (ms) on the candidate small model.
    pub estimated_small_ms: u64,
    /// Analytical Roofline latency estimate (ms) when reusing the active parent model.
    pub estimated_parent_ms: u64,
}

/// Stateless analytical Roofline cost & residency planner for uniform subagent waves (`L193.B`).
#[derive(Debug, Default, Clone, Copy)]
pub struct OrchestratorSubagentPlanner;

impl OrchestratorSubagentPlanner {
    /// Evaluates prefix warmth, co-residency without weight eviction, in-flight prefill coalescing,
    /// and analytical `T_small_wave(K)` vs `T_parent_reuse(K)` latency across all `K` children in a wave.
    #[must_use]
    pub fn plan_wave(input: &OrchestratorSubagentWaveInput) -> OrchestratorSubagentWaveDecision {
        let k = input.wave_size.max(1);
        let shared_prefix_tokens = if input.zone0_prefix_tokens > 0 {
            input.zone0_prefix_tokens
        } else if input.parent_cached_prefix_tokens > 0 {
            input.parent_cached_prefix_tokens
        } else {
            DEFAULT_SUBAGENT_ZONE0_TOKENS
        };
        let small_prefix_tokens = if input.small_zone0_prefix_tokens > 0 {
            input.small_zone0_prefix_tokens
        } else {
            shared_prefix_tokens
        };
        let suffix_tokens_total = k.saturating_mul(input.suffix_tokens_per_child);
        let decode_tokens_total = k.saturating_mul(input.expected_decode_tokens_per_child);

        let uncached_parent_prefix =
            shared_prefix_tokens.saturating_sub(input.parent_cached_prefix_tokens);
        let parent_prefill_tokens = uncached_parent_prefix.saturating_add(suffix_tokens_total);
        let estimated_parent_ms = input
            .parent_throughput
            .estimate_latency_ms(parent_prefill_tokens, decode_tokens_total);

        let effective_small_tp = match input.small_throughput {
            Some(tp) => tp,
            None => match input.small_tier {
                Some(slot) => SubagentThroughputEstimate::for_tier_slot(slot),
                None => SubagentThroughputEstimate::for_tier_slot(
                    flm_common::tiers::ModelTierSlot::Small,
                ),
            },
        };
        let uncached_small_prefix =
            small_prefix_tokens.saturating_sub(input.small_cached_prefix_tokens);
        let small_prefill_tokens = uncached_small_prefix.saturating_add(suffix_tokens_total);
        let estimated_small_ms = if input.small_model_id.is_some() {
            effective_small_tp.estimate_latency_ms(small_prefill_tokens, decode_tokens_total)
        } else {
            3_600_000_000
        };

        if input.mode == OrchestratorSubagentMode::Disabled {
            if matches!(input.requested_tier, SubagentModelTier::Compact)
                && input.small_can_co_reside_without_eviction
                && let Some(ref small_id) = input.small_model_id
            {
                return OrchestratorSubagentWaveDecision {
                    chosen_target: OrchestratorTargetChoice::CoResidentSmall {
                        model_id: small_id.clone(),
                        tier: input.small_tier,
                    },
                    reason: crate::model_roster::RoutingReason::AgentRequested,
                    reuse_parent_prefill: false,
                    elect_wave_prefix_leader: k >= 2,
                    estimated_small_ms,
                    estimated_parent_ms,
                };
            }
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::AgentRequested,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        }

        if input.mode == OrchestratorSubagentMode::ForceSharedPrefill {
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::SwapNotWorthIt,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        }

        let coalesce_onto_active = input.in_flight_agent_count > 0
            && input.coalesce_in_flight_prefill
            && (input.remaining_prefill_tokens >= suffix_tokens_total
                || input
                    .small_tier
                    .is_none_or(flm_common::tiers::ModelTierSlot::is_local));
        if coalesce_onto_active {
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::SwapNotWorthIt,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        }

        let Some(ref small_id) = input.small_model_id else {
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::SwapNotWorthIt,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        };

        if !input.small_can_co_reside_without_eviction {
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::SwapNotWorthIt,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        }

        let eligible_for_compact = matches!(input.requested_tier, SubagentModelTier::Compact)
            || input.mode == OrchestratorSubagentMode::PreferSmallSubagents
            || (input.mode == OrchestratorSubagentMode::Auto
                && matches!(input.requested_tier, SubagentModelTier::Default)
                && input.wave_appears_lightweight);

        if !eligible_for_compact {
            return OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::AgentRequested,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            };
        }

        let small_wins_cost = input.mode == OrchestratorSubagentMode::PreferSmallSubagents
            || estimated_small_ms < estimated_parent_ms;
        if small_wins_cost {
            OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::CoResidentSmall {
                    model_id: small_id.clone(),
                    tier: input.small_tier,
                },
                reason: crate::model_roster::RoutingReason::CostModelFavourable,
                reuse_parent_prefill: false,
                elect_wave_prefix_leader: k >= 2,
                estimated_small_ms,
                estimated_parent_ms,
            }
        } else {
            OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason: crate::model_roster::RoutingReason::SwapNotWorthIt,
                reuse_parent_prefill: true,
                elect_wave_prefix_leader: false,
                estimated_small_ms,
                estimated_parent_ms,
            }
        }
    }
}

/// Execution RAM budget class governing local vs. remote model routing (`L73.C.3`, `L73.D.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RamBudgetClass {
    /// Standard interactive foreground execution.
    #[default]
    Foreground,
    /// Headless background service execution (`background_service_ram_limit_mb`, e.g. 256 MiB).
    #[serde(alias = "background")]
    BackgroundService,
}

impl RamBudgetClass {
    /// Returns the canonical wire string for this RAM budget class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::BackgroundService => "background_service",
        }
    }
}

impl fmt::Display for RamBudgetClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for RamBudgetClass {
    fn from(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("background_service")
            || s.trim().eq_ignore_ascii_case("background")
        {
            Self::BackgroundService
        } else {
            Self::Foreground
        }
    }
}

impl From<String> for RamBudgetClass {
    fn from(s: String) -> Self {
        Self::from(s.as_str())
    }
}

/// Strongly-typed model tier selector for spawned child subagents (`L80.I.2`).
#[derive(
    Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SubagentModelTier {
    /// Default balanced subagent tier (`"flm-subagent"` / `"default"`).
    #[default]
    #[serde(
        rename = "flm-subagent",
        alias = "default",
        alias = "balanced",
        alias = "inherit",
        alias = "edge"
    )]
    Default,
    /// Low-footprint compact local model (`"compact"` / `"local_compact"` / `"fast"`).
    #[serde(alias = "local_compact", alias = "fast", alias = "small")]
    Compact,
    /// Deep reasoning model tier (`"reasoning"` / `"pro"` / `"orchestrator"`).
    #[serde(alias = "pro", alias = "orchestrator")]
    Reasoning,
    /// Remote cloud/server model tier (`"remote"`).
    Remote,
    /// Heavy 4 GB+ local model (`"local_4gb"` / `"local_8gb"` / `"local_heavy"`).
    #[serde(
        alias = "local_4gb",
        alias = "local_8gb",
        alias = "local_heavy",
        alias = "local_large",
        alias = "heavy"
    )]
    LocalHeavy,
    /// Explicit model identifier or routed descriptor (`"remote:..."`, custom ID).
    #[serde(untagged)]
    Custom(String),
}

impl SubagentModelTier {
    /// Returns the canonical model tier identifier string.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Default => "flm-subagent",
            Self::Compact => "compact",
            Self::Reasoning => "reasoning",
            Self::Remote => "remote",
            Self::LocalHeavy => "local_heavy",
            Self::Custom(s) => s.as_str(),
        }
    }

    /// Returns `true` if this tier requests a heavy local model that exceeds background service RAM caps.
    #[must_use]
    pub fn is_heavy_local(&self) -> bool {
        match self {
            Self::LocalHeavy => true,
            Self::Custom(s) => {
                let lower = s.to_ascii_lowercase();
                lower.contains("4gb")
                    || lower.contains("8gb")
                    || lower.contains("heavy")
                    || lower.contains("local_large")
            }
            Self::Default | Self::Compact | Self::Reasoning | Self::Remote => false,
        }
    }

    /// Parses a bare tier/routing token (after stripping any `"remote:"` budget prefix) into [`SubagentModelTier`] (`L113.E.2`).
    #[must_use]
    pub fn from_routing_token(token: &str) -> Self {
        match token.trim().to_ascii_lowercase().as_str() {
            "" | "flm-subagent" | "default" | "inherit" | "balanced" => Self::Default,
            "compact" | "fast" | "small" | "flash" => Self::Compact,
            "reasoning" | "pro" | "orchestrator" | "deep" => Self::Reasoning,
            "remote" | "remote_flagship" | "cloud" => Self::Remote,
            "local_heavy" | "local_4gb" | "heavy" => Self::LocalHeavy,
            _ => Self::Custom(token.to_owned()),
        }
    }

    /// Routes this model tier according to the active [`RamBudgetClass`], returning a [`crate::subagent::ResolvedModelId`] (`L113.E.2`).
    ///
    /// # Errors
    /// Returns an error message if a heavy local model is requested under [`RamBudgetClass::BackgroundService`].
    pub fn route_for_ram_budget(
        &self,
        ram_class: Option<RamBudgetClass>,
    ) -> Result<crate::subagent::ResolvedModelId, &'static str> {
        if ram_class == Some(RamBudgetClass::BackgroundService) {
            if self.is_heavy_local() {
                return Err(
                    "BackgroundRamAllowanceExceeded: requested local model exceeds 256 MiB background_service_ram_limit_mb",
                );
            }
            return match self {
                Self::Compact => Ok(crate::subagent::ResolvedModelId::new("compact")),
                Self::Remote => Ok(crate::subagent::ResolvedModelId::new("remote")),
                Self::Custom(s)
                    if s.to_ascii_lowercase().contains("remote")
                        || s.to_ascii_lowercase().contains("compact") =>
                {
                    Ok(crate::subagent::ResolvedModelId::new(s.clone()))
                }
                other => Ok(crate::subagent::ResolvedModelId::new(format!(
                    "remote:{}",
                    other.as_str()
                ))),
            };
        }
        Ok(crate::subagent::ResolvedModelId::new(self.as_str()))
    }
}

/// Child task specification within a batched `spawn_subagent` wave.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubagentWaveTaskSpec {
    /// Child task prompt.
    #[serde(
        default,
        alias = "task_description",
        alias = "instruction",
        alias = "task"
    )]
    pub prompt: String,
    /// Optional role label.
    #[serde(default)]
    pub role: Option<String>,
    /// Optional worker model ID.
    #[serde(default)]
    pub worker_model: Option<String>,
    /// Optional model tier.
    #[serde(default)]
    pub model_tier: Option<SubagentModelTier>,
    /// Max step budget.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Allowed tool names.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Denied tool names.
    #[serde(default)]
    pub denied_tools: Vec<String>,
}

/// Validated child specification inside a single uniform-model wave (`L100.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedWaveChildSpec {
    /// Non-empty child task prompt.
    pub prompt: String,
    /// Resolved role label.
    pub role: String,
    /// Maximum step budget for this child.
    pub max_steps: u32,
    /// Per-child allowed tools.
    pub allowed_tools: Vec<String>,
    /// Per-child denied tools.
    pub denied_tools: Vec<String>,
}

/// Arguments schema for `spawn_subagent`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SpawnSubagentArgs {
    /// Batched child tasks in one wave.
    #[serde(default)]
    pub tasks: Vec<SubagentWaveTaskSpec>,
    /// Single-task prompt (`task_description` or `prompt`).
    #[serde(default, alias = "instruction", alias = "task")]
    pub task_description: String,
    /// Optional prompt alias.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Optional role label.
    #[serde(default)]
    pub role: Option<String>,
    /// Optional worker model ID.
    #[serde(default)]
    pub worker_model: Option<String>,
    /// Optional model tier selector.
    #[serde(default)]
    pub model_tier: Option<SubagentModelTier>,
    /// Max step budget.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Wave timeout in ms.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Await completion inline (`true`).
    #[serde(default, alias = "await_completion")]
    pub wait: Option<bool>,
    /// Optional parent task ID.
    #[serde(default)]
    pub parent_task_id: Option<String>,
    /// Optional RAM budget class.
    #[serde(default)]
    pub ram_budget_class: Option<RamBudgetClass>,
    /// Requested permission capabilities.
    #[serde(default)]
    pub requested_capabilities: Vec<Permission>,
    /// Allowed tool names (`⊆ parent`).
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Denied tool names.
    #[serde(default)]
    pub denied_tools: Vec<String>,
    /// Optional ephemeral VCS branch.
    #[serde(default)]
    pub ephemeral_branch: Option<String>,
    /// Optional prefix- & residency-aware orchestrator scheduling mode (`L193.B`).
    #[serde(default)]
    pub orchestrator_mode: Option<OrchestratorSubagentMode>,
}

const LIGHTWEIGHT_WAVE_ROLE_AND_TASK_CUES: &[&str] = &[
    "explore",
    "explorer",
    "search",
    "grep",
    "find",
    "read",
    "list",
    "ls",
    "summarize",
    "summary",
    "inspect",
    "locate",
    "scan",
    "count",
    "extract",
    "check",
    "lookup",
    "digest",
    "triage",
];

const HEAVY_WAVE_ROLE_AND_TASK_CUES: &[&str] = &[
    "architect",
    "architecture",
    "redesign",
    "refactor",
    "implement",
    "migrate",
    "prove",
    "theorem",
];

const MUTATING_SUBAGENT_TOOL_NAMES: &[&str] = &[
    "write_file",
    "file_write",
    "fs_write",
    "edit_file",
    "apply_patch",
    "delete_file",
    "fs_delete",
    "fs_move",
    "fs_copy",
    "fs_mkdir",
    "fs_rmdir",
    "shell",
    "python",
];

fn infer_tier_from_role_str(role_raw: &str) -> Option<SubagentModelTier> {
    let role_norm = role_raw.trim().to_ascii_lowercase();
    if role_norm.contains("explore") || role_norm.contains("search") {
        Some(SubagentModelTier::Compact)
    } else if role_norm.contains("plan") || role_norm.contains("architect") {
        Some(SubagentModelTier::LocalHeavy)
    } else if role_norm.contains("verif") || role_norm.contains("test") {
        Some(SubagentModelTier::Remote)
    } else if role_norm.contains("review") || role_norm.contains("audit") {
        Some(SubagentModelTier::Reasoning)
    } else {
        None
    }
}

/// Returns `true` when all tasks in `children` represent lightweight read/search/grep/summarize/explore
/// work eligible for co-resident compact routing under [`OrchestratorSubagentMode::Auto`] (`L193.B`).
#[must_use]
pub fn is_lightweight_subagent_wave(children: &[ResolvedWaveChildSpec]) -> bool {
    if children.is_empty() {
        return false;
    }
    let mut any_lightweight_cue = false;
    for child in children {
        let role_lower = child.role.trim().to_ascii_lowercase();
        if role_lower.contains("plan")
            || role_lower.contains("architect")
            || role_lower.contains("coder")
            || role_lower.contains("implement")
        {
            return false;
        }
        if child.allowed_tools.iter().any(|tool_name| {
            let trimmed = tool_name.trim();
            MUTATING_SUBAGENT_TOOL_NAMES
                .iter()
                .any(|mut_tool| trimmed.eq_ignore_ascii_case(mut_tool))
        }) {
            return false;
        }
        let prompt_lower = child.prompt.trim().to_ascii_lowercase();
        let has_heavy_word = prompt_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|w| HEAVY_WAVE_ROLE_AND_TASK_CUES.contains(&w));
        if has_heavy_word {
            return false;
        }
        let role_has_lightweight = role_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|w| LIGHTWEIGHT_WAVE_ROLE_AND_TASK_CUES.contains(&w));
        let prompt_has_lightweight = prompt_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|w| LIGHTWEIGHT_WAVE_ROLE_AND_TASK_CUES.contains(&w));
        if role_has_lightweight || prompt_has_lightweight {
            any_lightweight_cue = true;
        }
    }
    any_lightweight_cue
}

impl SpawnSubagentArgs {
    /// Returns `true` if `worker_model` or `model_tier` was explicitly specified on the request or any task.
    #[must_use]
    pub fn has_explicit_model_selection(&self) -> bool {
        if self
            .worker_model
            .as_deref()
            .is_some_and(|wm| !wm.trim().is_empty())
            || self.model_tier.is_some()
        {
            return true;
        }
        self.tasks.iter().any(|t| {
            t.worker_model
                .as_deref()
                .is_some_and(|wm| !wm.trim().is_empty())
                || t.model_tier.is_some()
        })
    }

    /// Resolves the effective prompt string from `task_description`, `prompt`, or `tasks[0]`.
    #[must_use]
    pub fn resolved_prompt(&self) -> &str {
        if !self.task_description.trim().is_empty() {
            self.task_description.trim()
        } else if let Some(ref p) = self.prompt {
            p.trim()
        } else if let Some(first) = self.tasks.first() {
            first.prompt.trim()
        } else {
            ""
        }
    }

    /// Resolves the effective requested [`SubagentModelTier`] from `worker_model` or `model_tier`.
    #[must_use]
    pub fn effective_model_tier(&self) -> SubagentModelTier {
        if let Some(ref wm) = self.worker_model {
            let trimmed = wm.trim();
            if !trimmed.is_empty() {
                return match trimmed {
                    "compact" | "local_compact" | "fast" | "small" => SubagentModelTier::Compact,
                    "flm-subagent" | "default" | "balanced" | "inherit" | "edge" => {
                        SubagentModelTier::Default
                    }
                    "reasoning" | "pro" | "orchestrator" => SubagentModelTier::Reasoning,
                    "remote" => SubagentModelTier::Remote,
                    "local_heavy" | "local_4gb" | "local_8gb" | "heavy" => {
                        SubagentModelTier::LocalHeavy
                    }
                    other => SubagentModelTier::Custom(other.to_owned()),
                };
            }
        }
        if let Some(ref tier) = self.model_tier {
            return tier.clone();
        }
        if let Some(ref role_raw) = self.role
            && let Some(inferred) = infer_tier_from_role_str(role_raw)
        {
            return inferred;
        }
        SubagentModelTier::default()
    }

    /// Validates and resolves the wave tasks, enforcing **Invariant I3** (all tasks in a single wave
    /// must target the exact same `worker_model` / `model_tier`).
    ///
    /// # Errors
    /// Returns a descriptive error string if the wave is empty or if tasks within the wave specify
    /// conflicting models (`MixedModelsInWave`).
    pub fn resolve_wave(&self) -> Result<(SubagentModelTier, Vec<ResolvedWaveChildSpec>), String> {
        let top_tier = self.effective_model_tier();
        let default_max_steps = self.max_steps.unwrap_or(DEFAULT_SUBAGENT_MAX_STEPS);

        if self.tasks.is_empty() {
            let prompt_str = self.resolved_prompt();
            if prompt_str.is_empty() {
                return Err("task_description, prompt, or tasks cannot be empty".to_owned());
            }
            let role = self
                .role
                .clone()
                .filter(|r| !r.trim().is_empty())
                .unwrap_or_else(|| prompt_str.to_owned());
            return Ok((
                top_tier,
                vec![ResolvedWaveChildSpec {
                    prompt: prompt_str.to_owned(),
                    role,
                    max_steps: default_max_steps,
                    allowed_tools: self.allowed_tools.clone(),
                    denied_tools: self.denied_tools.clone(),
                }],
            ));
        }

        let mut wave_tier: Option<SubagentModelTier> = if self
            .worker_model
            .as_deref()
            .is_some_and(|wm| !wm.trim().is_empty())
            || self.model_tier.is_some()
        {
            Some(top_tier)
        } else {
            None
        };

        let mut children = Vec::with_capacity(self.tasks.len());
        for (idx, task) in self.tasks.iter().enumerate() {
            let prompt = task.prompt.trim();
            if prompt.is_empty() {
                return Err(format!("tasks[{idx}].prompt cannot be empty"));
            }
            let task_tier_opt = if let Some(ref wm) = task.worker_model {
                let t = wm.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(match t {
                        "compact" | "local_compact" | "fast" | "small" => {
                            SubagentModelTier::Compact
                        }
                        "flm-subagent" | "default" | "balanced" | "inherit" | "edge" => {
                            SubagentModelTier::Default
                        }
                        "reasoning" | "pro" | "orchestrator" => SubagentModelTier::Reasoning,
                        "remote" => SubagentModelTier::Remote,
                        "local_heavy" | "local_4gb" | "local_8gb" | "heavy" => {
                            SubagentModelTier::LocalHeavy
                        }
                        other => SubagentModelTier::Custom(other.to_owned()),
                    })
                }
            } else {
                task.model_tier.clone()
            };

            if let Some(t_tier) = task_tier_opt {
                if let Some(ref existing) = wave_tier {
                    if existing.as_str() != t_tier.as_str() {
                        return Err(format!(
                            "MixedModelsInWave: tasks[{idx}] requested model '{}' which conflicts with wave model '{}' (Invariant I3 requires one model per wave)",
                            t_tier.as_str(),
                            existing.as_str()
                        ));
                    }
                } else {
                    wave_tier = Some(t_tier);
                }
            }

            let role = task
                .role
                .clone()
                .filter(|r| !r.trim().is_empty())
                .or_else(|| self.role.clone().filter(|r| !r.trim().is_empty()))
                .unwrap_or_else(|| prompt.to_owned());
            let allowed = if task.allowed_tools.is_empty() {
                self.allowed_tools.clone()
            } else {
                task.allowed_tools.clone()
            };
            let denied = if task.denied_tools.is_empty() {
                self.denied_tools.clone()
            } else {
                task.denied_tools.clone()
            };
            children.push(ResolvedWaveChildSpec {
                prompt: prompt.to_owned(),
                role,
                max_steps: task.max_steps.unwrap_or(default_max_steps),
                allowed_tools: allowed,
                denied_tools: denied,
            });
        }

        let resolved_wave_tier = match wave_tier {
            Some(explicit) => explicit,
            None => {
                if let Some(ref top_role) = self.role
                    && let Some(inferred) = infer_tier_from_role_str(top_role)
                {
                    inferred
                } else {
                    let mut uniform_role_tier: Option<SubagentModelTier> = None;
                    let mut mixed_roles = false;
                    for child in &children {
                        if let Some(child_tier) = infer_tier_from_role_str(&child.role) {
                            match &uniform_role_tier {
                                None => uniform_role_tier = Some(child_tier),
                                Some(prev) if prev.as_str() == child_tier.as_str() => {}
                                Some(_) => {
                                    mixed_roles = true;
                                    break;
                                }
                            }
                        } else {
                            mixed_roles = true;
                            break;
                        }
                    }
                    if mixed_roles {
                        SubagentModelTier::Default
                    } else {
                        uniform_role_tier.unwrap_or(SubagentModelTier::Default)
                    }
                }
            }
        };
        Ok((resolved_wave_tier, children))
    }
}

/// Metadata describing a dispatched spawn wave.
#[derive(Debug, Clone)]
pub struct SpawnWaveMetadata {
    /// Resolved model tier for this wave.
    pub model_tier: crate::subagent::ResolvedModelId,
    /// Routing reason explaining why the model was selected.
    pub routing_reason: crate::RoutingReason,
    /// Optional parent task ID in the async runtime.
    pub parent_tid: Option<crate::durable::AsyncTaskId>,
    /// Capabilities granted to child subagents.
    pub granted: Vec<Permission>,
    /// Capabilities explicitly refused from the request.
    pub refused: Vec<Permission>,
}

/// Structured handle tuple for a spawned child subagent inside a wave.
pub type SpawnedChildHandle = (
    crate::durable::AsyncTaskId,
    crate::tools::schedule::ids::SubagentRunId,
    String,
    String,
    u32,
    String,
);
