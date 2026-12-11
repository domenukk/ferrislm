#![forbid(unsafe_code)]
//! Prefix- & residency-aware orchestrator subagent wave planner and live runtime state bridge (`L193.B`).

use std::collections::BTreeSet;

use flm_agent::SubagentModelTier;
pub use flm_agent::subagent::{
    DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD, DEFAULT_SUBAGENT_PREFILL_WINDOW_TOKENS,
    DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD, DEFAULT_SUBAGENT_ZONE0_TOKENS,
    OrchestratorRuntimeState, OrchestratorSubagentMode, OrchestratorSubagentPlanner,
    OrchestratorSubagentWaveDecision, OrchestratorSubagentWaveInput, OrchestratorTargetChoice,
    SubagentThroughputEstimate, is_lightweight_subagent_wave,
};
use flm_common::tiers::{ActiveTierRoster, ModelTierSlot};

use super::{
    DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS, SchedulerRuntimeSnapshot, SmartTierScheduler,
};

/// Parameters for constructing a live [`OrchestratorRuntimeState`] from active scheduler & registry telemetry (`L193.B`).
#[derive(Debug, Clone, Copy)]
pub struct LiveOrchestratorSnapshotParams<'a> {
    /// Active tier-to-model assignment roster.
    pub roster: &'a ActiveTierRoster,
    /// Currently mounted/active orchestrator model ID, if any.
    pub active_model_id: Option<&'a str>,
    /// Whether concurrent turns/subagents coalesce onto the active model's prefill window.
    pub coalesce_in_flight_prefill: bool,
    /// Number of concurrent agents/turns already running alongside the caller.
    pub in_flight_agent_count: usize,
    /// Prompt tokens currently occupying the active prefill batch window.
    pub in_flight_prefill_tokens: usize,
    /// Total token capacity of a single coalesced prefill batch window.
    pub prefill_chunk_capacity: usize,
    /// Warm prefix tokens already cached in `SessionRegistry` / `RadixKvCache` for the parent.
    pub parent_cached_prefix_tokens: usize,
    /// Optional empirical prefill rate (`tokens / sec`) measured on the active parent model (`L194.B`).
    pub measured_pp_tok_s: Option<f32>,
    /// Optional empirical decode rate (`tokens / sec`) measured on the active parent model.
    pub measured_tg_tok_s: Option<f32>,
    /// Default orchestrator subagent mode when a `spawn_subagent` call omits `orchestrator_mode`.
    pub default_mode: OrchestratorSubagentMode,
}

/// Parameters for planning a subagent wave directly against a [`SchedulerRuntimeSnapshot`] (`L193.B`).
#[derive(Debug, Clone)]
pub struct SnapshotSubagentWaveParams {
    /// Orchestrator subagent scheduling mode.
    pub mode: OrchestratorSubagentMode,
    /// Requested subagent model tier (`Default`, `Compact`, `LocalHeavy`, etc.).
    pub requested_tier: SubagentModelTier,
    /// Number of child subagents in the uniform wave (`K >= 1`).
    pub wave_size: usize,
    /// Whether the wave tasks/roles represent lightweight explore/search/read/summarize work.
    pub wave_appears_lightweight: bool,
    /// Warm prefix tokens already cached on the parent model (`RadixKvCache`).
    pub parent_cached_prefix_tokens: usize,
    /// Diverging `<subagent_identity> + task_prompt` suffix tokens per child.
    pub suffix_tokens_per_child: usize,
    /// Expected generated decode tokens per child.
    pub expected_decode_tokens_per_child: usize,
    /// Optional empirical throughput override for the active parent model.
    pub parent_throughput_override: Option<SubagentThroughputEstimate>,
    /// Optional empirical throughput override for the candidate small model.
    pub small_throughput_override: Option<SubagentThroughputEstimate>,
}

impl Default for SnapshotSubagentWaveParams {
    fn default() -> Self {
        Self {
            mode: OrchestratorSubagentMode::Auto,
            requested_tier: SubagentModelTier::Default,
            wave_size: 1,
            wave_appears_lightweight: true,
            parent_cached_prefix_tokens: 0,
            suffix_tokens_per_child: DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD,
            expected_decode_tokens_per_child: DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD,
            parent_throughput_override: None,
            small_throughput_override: None,
        }
    }
}

/// Inspects `registry` in `O(S)` without disk I/O and returns the maximum cached prefix token length
/// across non-evicted (`Hot` / `Warm` / yielding / block-indexed) sessions (`L193.B`).
#[must_use]
pub fn max_cached_prefix_tokens_in_registry(
    registry: &mut crate::session::SessionRegistry,
) -> usize {
    let mut best_tokens = 0usize;
    for entry in registry.values_mut() {
        let is_live = entry.is_hot()
            || entry.is_warm()
            || entry.is_yielding
            || entry.active_child_yields > 0
            || entry.sharded_indexed_blocks > 0;
        if !is_live {
            continue;
        }
        let sharded_tokens = entry
            .sharded_indexed_blocks
            .saturating_mul(crate::prefix_cache::RADIX_BLOCK_TOKENS);
        let entry_tokens = entry.token_history().len().max(sharded_tokens);
        if entry_tokens > best_tokens {
            best_tokens = entry_tokens;
        }
    }
    best_tokens
}

/// Builds a live [`OrchestratorRuntimeState`] from active tier roster, concurrency, and `SessionRegistry` prefix state (`L193.B`).
#[must_use]
pub fn build_live_orchestrator_runtime_state(
    params: LiveOrchestratorSnapshotParams<'_>,
) -> OrchestratorRuntimeState {
    let clean_active_id = params
        .active_model_id
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let parent_tier = clean_active_id.and_then(|active_id| {
        ModelTierSlot::ALL.into_iter().find(|&slot| {
            params
                .roster
                .get(slot)
                .is_some_and(|mid| mid.eq_ignore_ascii_case(active_id))
        })
    });
    let clean_rate = |rate: Option<f32>| rate.filter(|v| v.is_finite() && *v > 0.0);
    let measured_pp = clean_rate(params.measured_pp_tok_s);
    let measured_tg = clean_rate(params.measured_tg_tok_s);
    let base_tp = parent_tier.map(SubagentThroughputEstimate::for_tier_slot);
    let parent_throughput = match (base_tp, measured_pp, measured_tg) {
        (Some(mut tp), pp_opt, tg_opt) => {
            if let Some(pp) = pp_opt {
                tp.pp_tok_per_sec = pp;
            }
            if let Some(tg) = tg_opt {
                tp.tg_tok_per_sec = tg;
            }
            Some(tp)
        }
        (None, Some(pp), Some(tg)) => Some(SubagentThroughputEstimate::new(pp, tg)),
        (None, Some(pp), None) => {
            let fallback_tg =
                SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::Medium).tg_tok_per_sec;
            Some(SubagentThroughputEstimate::new(pp, fallback_tg))
        }
        (None, None, Some(tg)) => {
            let fallback_pp =
                SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::Medium).pp_tok_per_sec;
            Some(SubagentThroughputEstimate::new(fallback_pp, tg))
        }
        (None, None, None) => None,
    };
    let effective_capacity = if params.prefill_chunk_capacity > 0 {
        params.prefill_chunk_capacity
    } else {
        DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS
    };
    let remaining_prefill_tokens =
        effective_capacity.saturating_sub(params.in_flight_prefill_tokens);

    OrchestratorRuntimeState {
        parent_model_id: clean_active_id.map(str::to_owned),
        parent_tier,
        parent_throughput,
        in_flight_agent_count: params.in_flight_agent_count,
        remaining_prefill_tokens,
        coalesce_in_flight_prefill: params.coalesce_in_flight_prefill,
        parent_cached_prefix_tokens: params.parent_cached_prefix_tokens,
        default_mode: params.default_mode,
    }
}

impl SchedulerRuntimeSnapshot {
    /// Converts this [`SchedulerRuntimeSnapshot`] into an [`OrchestratorRuntimeState`] (`L193.B`).
    #[must_use]
    pub fn to_orchestrator_runtime_state(
        &self,
        parent_cached_prefix_tokens: usize,
        default_mode: OrchestratorSubagentMode,
    ) -> OrchestratorRuntimeState {
        build_live_orchestrator_runtime_state(LiveOrchestratorSnapshotParams {
            roster: &self.roster,
            active_model_id: self.active_local_model_id.as_deref(),
            coalesce_in_flight_prefill: self.coalesce_in_flight_prefill,
            in_flight_agent_count: self.in_flight_agent_count,
            in_flight_prefill_tokens: self.in_flight_prefill_tokens,
            prefill_chunk_capacity: self.prefill_chunk_capacity,
            parent_cached_prefix_tokens,
            measured_pp_tok_s: None,
            measured_tg_tok_s: None,
            default_mode,
        })
    }

    /// Resolves the preferred compact subagent candidate `(slot, model_id, can_co_reside_without_eviction)`
    /// from `self.roster` and the set of currently co-mounted local model IDs (`L193.B`).
    #[must_use]
    pub fn resolve_compact_subagent_candidate(
        &self,
        co_resident_local_ids: &BTreeSet<String>,
    ) -> Option<(ModelTierSlot, String, bool)> {
        let mut fallback_evicting: Option<(ModelTierSlot, String)> = None;
        for slot in [
            ModelTierSlot::Tiny,
            ModelTierSlot::Small,
            ModelTierSlot::SmallCloud,
        ] {
            if slot.is_cloud() && self.is_offline {
                continue;
            }
            let Some(mid) = self.roster.get(slot) else {
                continue;
            };
            if self.is_model_quota_exhausted(mid) {
                continue;
            }
            if self
                .active_local_model_id
                .as_deref()
                .is_some_and(|active| active.eq_ignore_ascii_case(mid))
            {
                continue;
            }
            let can_co_reside = slot == ModelTierSlot::SmallCloud
                || flm_config::is_os_system_model_id(mid)
                || self.active_local_model_id.is_none()
                || co_resident_local_ids
                    .iter()
                    .any(|id| id.eq_ignore_ascii_case(mid));
            if can_co_reside {
                return Some((slot, mid.to_owned(), true));
            }
            if fallback_evicting.is_none() {
                fallback_evicting = Some((slot, mid.to_owned()));
            }
        }
        fallback_evicting.map(|(slot, mid)| (slot, mid, false))
    }
}

impl SmartTierScheduler {
    /// Plans a subagent wave against `snapshot` and `co_resident_local_ids` using [`OrchestratorSubagentPlanner`] (`L193.B`).
    #[must_use]
    pub fn plan_subagent_wave_for_snapshot(
        snapshot: &SchedulerRuntimeSnapshot,
        co_resident_local_ids: &BTreeSet<String>,
        params: SnapshotSubagentWaveParams,
    ) -> OrchestratorSubagentWaveDecision {
        let parent_tier = snapshot.active_local_tier().unwrap_or(ModelTierSlot::Large);
        let parent_throughput = params
            .parent_throughput_override
            .unwrap_or_else(|| SubagentThroughputEstimate::for_tier_slot(parent_tier));
        let candidate = snapshot.resolve_compact_subagent_candidate(co_resident_local_ids);
        let (small_tier, small_model_id, small_can_co_reside_without_eviction) = match candidate {
            Some((slot, mid, can_co_reside)) => (Some(slot), Some(mid), can_co_reside),
            None => (None, None, false),
        };
        let small_throughput = params
            .small_throughput_override
            .or_else(|| small_tier.map(SubagentThroughputEstimate::for_tier_slot));

        OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
            mode: params.mode,
            requested_tier: params.requested_tier,
            wave_size: params.wave_size,
            wave_appears_lightweight: params.wave_appears_lightweight,
            zone0_prefix_tokens: 0,
            small_zone0_prefix_tokens: 0,
            parent_cached_prefix_tokens: params.parent_cached_prefix_tokens,
            small_cached_prefix_tokens: 0,
            suffix_tokens_per_child: params.suffix_tokens_per_child,
            expected_decode_tokens_per_child: params.expected_decode_tokens_per_child,
            parent_throughput,
            small_model_id,
            small_tier,
            small_throughput,
            small_can_co_reside_without_eviction,
            in_flight_agent_count: snapshot.in_flight_agent_count,
            remaining_prefill_tokens: snapshot.remaining_prefill_tokens(),
            coalesce_in_flight_prefill: snapshot.coalesce_in_flight_prefill,
        })
    }
}
