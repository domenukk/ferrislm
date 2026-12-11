#![forbid(unsafe_code)]
//! Live [`SchedulerRuntimeSnapshot`] capture, load-budget fitness filtering, and modality map collection.

use flm_agent::InferenceBackend;
use flm_config::{
    ModelTiersConfig,
    tiers::{ActiveTierRoster, ModelTierSlot},
};
use flm_runtime::SchedulerRuntimeSnapshot;

use super::snapshot_config_or_default;
use crate::app::ChatApp;

type SchedulerModalityMaps = (
    std::collections::BTreeMap<String, bool>,
    std::collections::BTreeMap<String, bool>,
    std::collections::BTreeMap<String, bool>,
    std::collections::BTreeMap<String, bool>,
    std::collections::BTreeMap<String, bool>,
);

impl ChatApp {
    /// Captures the live [`SchedulerRuntimeSnapshot`] from the current `FlmConfig`, active turns, and backend state.
    pub async fn capture_scheduler_runtime_snapshot(&self) -> SchedulerRuntimeSnapshot {
        let cfg = snapshot_config_or_default(&self.inner);
        let tiers_cfg = &cfg.model_tiers;
        let active_turns = self.inner.active_turns.lock().await.len();
        let run_snapshots = self.inner.run_registry.list_snapshots().await;
        let active_runs = run_snapshots
            .iter()
            .filter(|s| s.status.is_in_flight())
            .count();
        let in_flight = active_turns.max(active_runs);
        let is_offline = matches!(
            self.inner.backend_router.connection_state(),
            crate::remote_transport::RemoteConnectionState::Offline { .. }
        );

        let installed_entries = match self.scan_catalogue_if_stale_unlocked().await {
            Ok(entries) => entries,
            Err(err) => {
                tracing::debug!(error = %err, "catalogue scan_if_stale failed during scheduler snapshot");
                self.inner.catalogue.read().await.list_models()
            }
        };
        let mounted_local_id = match self.inner.backend_router.mounted_local_model_id() {
            Some(id)
                if !flm_config::is_os_system_model_id(&id)
                    && tiers_cfg.find_remote_model(&id).is_none()
                    && self.model_status(&id).await.is_ready() =>
            {
                Some(id)
            }
            _ => None,
        };
        let raw_mounted_weight_bytes = mounted_local_id.as_deref().map_or(0, |mid| {
            installed_entries
                .iter()
                .find(|e| e.id.eq_ignore_ascii_case(mid))
                .map_or(0, Self::effective_entry_resident_weight_bytes)
        });
        let host_avail = flm_common::sys_mem::probe_host_memory().map_or(
            flm_common::model_fitness::DEFAULT_FITNESS_RAM_BUDGET_BYTES,
            |m| m.available_bytes,
        );
        let proc_snap = flm_common::process_probe::probe_process_memory_snapshot();
        let mounted_weight_bytes = match proc_snap.phys_footprint_bytes.or(proc_snap.rss_bytes) {
            Some(proc_bytes) if proc_bytes > 0 => {
                if raw_mounted_weight_bytes > host_avail.saturating_add(proc_bytes) {
                    0
                } else if mounted_local_id.is_some() {
                    raw_mounted_weight_bytes.max(proc_bytes.saturating_sub(256 * flm_common::MIB))
                } else {
                    raw_mounted_weight_bytes.min(proc_bytes)
                }
            }
            _ => raw_mounted_weight_bytes,
        };
        let load_budget = flm_common::model_fitness::load_budget_bytes(mounted_weight_bytes);

        let mut roster = tiers_cfg.active.clone();
        for local_slot in ModelTierSlot::LOCAL_TIERS {
            let slot_ready = match roster.get(local_slot) {
                Some(id) => {
                    self.model_status(id).await.is_ready()
                        && Self::local_entry_fits_load_budget(id, &installed_entries, load_budget)
                }
                None => false,
            };
            if !slot_ready && let Err(err) = roster.set_active(local_slot, None, false) {
                tracing::debug!(error = %err, %local_slot, "failed clearing unready or OOM local tier slot");
            }
        }
        if roster.tiny.is_none() {
            let os_registry = crate::os_system_backend::global_os_system_runtime_registry();
            if let Some(ready_os) = tiers_cfg
                .effective_os_system_models()
                .into_iter()
                .find(|entry| os_registry.status_for(entry.preset).is_ready())
            {
                roster.tiny = Some(ready_os.resolved_id());
            }
        }
        Self::auto_populate_unconfigured_local_slots(
            tiers_cfg,
            &mut roster,
            &installed_entries,
            load_budget,
        );

        let mut running_local_id: Option<(u8, String)> = None;
        for snap in &run_snapshots {
            if snap.status.is_in_flight() {
                let mid = snap.spec.model.model.as_str();
                if !flm_config::is_os_system_model_id(mid)
                    && tiers_cfg.find_remote_model(mid).is_none()
                    && self.model_status(mid).await.is_ready()
                {
                    let rank = roster
                        .active_slots_for_model(mid)
                        .into_iter()
                        .find(|slot| slot.is_local())
                        .map_or(1, ModelTierSlot::rank);
                    if running_local_id.as_ref().is_none_or(|(r, _)| rank > *r) {
                        running_local_id = Some((rank, mid.to_owned()));
                    }
                }
            }
        }

        let active_local_model_id = running_local_id.map(|(_, id)| id).or(mounted_local_id);
        let has_mounted_resident_local = active_local_model_id.is_some();
        let mounted_streams_weights = active_local_model_id.as_deref().is_some_and(|mid| {
            self.inner
                .backend_router
                .mounted_local_model_id()
                .is_some_and(|mounted| mounted.eq_ignore_ascii_case(mid))
                && self.inner.backend_router.streams_weights_from_storage() == Some(true)
        });
        let active_local_model_is_partially_loaded = mounted_streams_weights
            || active_local_model_id
                .as_deref()
                .and_then(|mid| {
                    installed_entries
                        .iter()
                        .find(|e| e.id.eq_ignore_ascii_case(mid))
                })
                .is_some_and(|entry| Self::entry_is_partially_loaded(entry, load_budget));
        maybe_assign_peer_to_large_cloud(&mut roster, &cfg, &self.inner.config.agent_config);

        let (
            model_supports_vision,
            model_supports_audio,
            model_supports_video,
            model_supports_speech_output,
            model_supports_image_output,
        ) = collect_scheduler_modality_maps(tiers_cfg, &installed_entries).await;

        SchedulerRuntimeSnapshot {
            roster,
            smart_scheduler_enabled: tiers_cfg.smart_scheduler_enabled,
            coalesce_in_flight_prefill: tiers_cfg.coalesce_in_flight_prefill,
            reuse_resident_model: tiers_cfg.reuse_resident_model && has_mounted_resident_local,
            active_local_model_is_partially_loaded,
            dynamic_free_prefill_upgrade: tiers_cfg.dynamic_free_prefill_upgrade,
            active_local_model_id,
            conversation_last_local_model_id: None,
            in_flight_agent_count: in_flight,
            in_flight_prefill_tokens: in_flight.saturating_mul(256),
            prefill_chunk_capacity: flm_runtime::DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
            is_offline,
            quota_exhausted_models: self.inner.backend_router.quota_exhausted_models(),
            model_supports_vision,
            model_supports_audio,
            model_supports_video,
            model_supports_speech_output,
            model_supports_image_output,
            requires_vision: false,
            requires_audio: false,
            requires_video: false,
            requires_speech_output: false,
            requires_image_output: false,
        }
    }

    fn effective_entry_resident_weight_bytes(entry: &crate::catalogue::ModelEntry) -> u64 {
        if entry.spec.is_some() {
            return flm_common::model_fitness::effective_resident_weight_bytes_for_spec(
                entry.disk_usage_bytes,
                entry.spec.as_ref(),
            );
        }
        match crate::catalogue::ModelCard::structural_resident_min_bytes(entry) {
            Some(floor) if floor > 0 => floor.min(entry.disk_usage_bytes.max(floor)),
            _ => entry.disk_usage_bytes,
        }
    }

    fn entry_is_partially_loaded(entry: &crate::catalogue::ModelEntry, load_budget: u64) -> bool {
        let floor = crate::catalogue::ModelCard::structural_resident_min_bytes(entry);
        let effective_bytes = Self::effective_entry_resident_weight_bytes(entry);
        if effective_bytes < flm_common::MIB && entry.disk_usage_bytes < flm_common::MIB {
            return false;
        }
        if effective_bytes > load_budget {
            return true;
        }
        let full_fit = flm_common::model_fitness::evaluate_model_fitness_with_resident_floor(
            &entry.id,
            entry.disk_usage_bytes,
            entry.spec.as_ref(),
            floor,
            load_budget,
        );
        full_fit.verdict != flm_common::model_fitness::FitnessVerdict::Fit || full_fit.is_frontier
    }

    fn local_entry_fits_load_budget(
        model_id: &str,
        installed_entries: &[crate::catalogue::ModelEntry],
        load_budget: u64,
    ) -> bool {
        local_entry_fits_budget_impl(model_id, installed_entries, load_budget)
    }

    fn auto_populate_unconfigured_local_slots(
        tiers_cfg: &ModelTiersConfig,
        roster: &mut ActiveTierRoster,
        installed_entries: &[crate::catalogue::ModelEntry],
        load_budget: u64,
    ) {
        auto_populate_local_tier_slots(tiers_cfg, roster, installed_entries, load_budget);
    }
}

const MIN_POPULATED_SLOTS_FOR_CONFIGURED_SKIP: usize = 2;
const MOBILE_TIGHT_XLARGE_BUDGET_BYTES: u64 = 4 * flm_common::GIB;
const MAX_MOBILE_STREAMED_XLARGE_RESIDENT_BYTES: u64 = 1_536 * flm_common::MIB;
const LARGE_WORKHORSE_MAX_PARAMS: u64 = 65_000_000_000;
const LARGE_WORKHORSE_MAX_DISK_BYTES: u64 = 36 * flm_common::GIB;
const LARGE_WORKHORSE_MAX_CAPABILITY_SCORE: u32 = 585;

struct LocalTierCandidate<'a> {
    entry: &'a crate::catalogue::ModelEntry,
    preferred: ModelTierSlot,
    fitness: flm_common::model_fitness::ModelFitness,
    is_large_workhorse_scale: bool,
}

fn local_entry_fits_budget_impl(
    model_id: &str,
    installed_entries: &[crate::catalogue::ModelEntry],
    load_budget: u64,
) -> bool {
    if flm_config::is_os_system_model_id(model_id) {
        return true;
    }
    let Some(entry) = installed_entries
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(model_id))
    else {
        return true;
    };
    let floor = crate::catalogue::ModelCard::structural_resident_min_bytes(entry);
    if entry.disk_usage_bytes < flm_common::MIB {
        return true;
    }
    flm_common::model_fitness::evaluate_model_fitness_with_resident_floor(
        &entry.id,
        entry.disk_usage_bytes,
        entry.spec.as_ref(),
        floor,
        load_budget,
    )
    .can_load()
}

fn is_large_workhorse_entry(
    entry: &crate::catalogue::ModelEntry,
    fitness: &flm_common::model_fitness::ModelFitness,
) -> bool {
    if let Some(params) = crate::catalogue::ModelCard::structural_total_params(entry) {
        return params <= LARGE_WORKHORSE_MAX_PARAMS;
    }
    if entry.disk_usage_bytes >= flm_common::MIB {
        return entry.disk_usage_bytes <= LARGE_WORKHORSE_MAX_DISK_BYTES
            && fitness.capability_score <= LARGE_WORKHORSE_MAX_CAPABILITY_SCORE;
    }
    fitness.capability_score <= LARGE_WORKHORSE_MAX_CAPABILITY_SCORE
}

const fn allows_auto_xlarge(
    cand: &LocalTierCandidate<'_>,
    populated_local_slots: usize,
    load_budget: u64,
) -> bool {
    !(populated_local_slots >= MIN_POPULATED_SLOTS_FOR_CONFIGURED_SKIP
        && load_budget < MOBILE_TIGHT_XLARGE_BUDGET_BYTES
        && cand.fitness.resident_weight_bytes > MAX_MOBILE_STREAMED_XLARGE_RESIDENT_BYTES)
}

fn compare_for_preferred_slot(
    slot: ModelTierSlot,
    a: &LocalTierCandidate<'_>,
    b: &LocalTierCandidate<'_>,
) -> std::cmp::Ordering {
    match slot {
        ModelTierSlot::Tiny => a
            .fitness
            .verdict
            .cmp(&b.fitness.verdict)
            .then_with(|| a.fitness.capability_score.cmp(&b.fitness.capability_score))
            .then_with(|| a.entry.disk_usage_bytes.cmp(&b.entry.disk_usage_bytes))
            .then_with(|| a.entry.id.cmp(&b.entry.id)),
        ModelTierSlot::XLarge => b
            .fitness
            .capability_score
            .cmp(&a.fitness.capability_score)
            .then_with(|| a.fitness.verdict.cmp(&b.fitness.verdict))
            .then_with(|| b.entry.disk_usage_bytes.cmp(&a.entry.disk_usage_bytes))
            .then_with(|| a.entry.id.cmp(&b.entry.id)),
        ModelTierSlot::Small
        | ModelTierSlot::Medium
        | ModelTierSlot::Large
        | ModelTierSlot::SmallCloud
        | ModelTierSlot::LargeCloud => a
            .fitness
            .verdict
            .cmp(&b.fitness.verdict)
            .then_with(|| b.fitness.capability_score.cmp(&a.fitness.capability_score))
            .then_with(|| b.entry.disk_usage_bytes.cmp(&a.entry.disk_usage_bytes))
            .then_with(|| a.entry.id.cmp(&b.entry.id)),
    }
}

fn preserves_local_ladder_monotonicity(
    target_slot: ModelTierSlot,
    cand_score: u32,
    slot_scores: &[(ModelTierSlot, u32)],
) -> bool {
    for &(other_slot, other_score) in slot_scores {
        if other_slot.rank() < target_slot.rank() && other_score > cand_score {
            return false;
        }
        if other_slot.rank() > target_slot.rank() && cand_score > other_score {
            return false;
        }
    }
    true
}

fn collect_populated_local_slot_scores(
    roster: &ActiveTierRoster,
    installed_entries: &[crate::catalogue::ModelEntry],
    load_budget: u64,
) -> Vec<(ModelTierSlot, u32)> {
    let mut out = Vec::with_capacity(ModelTierSlot::LOCAL_TIERS.len());
    for slot in ModelTierSlot::LOCAL_TIERS {
        let Some(model_id) = roster.get(slot) else {
            continue;
        };
        let score = if let Some(entry) = installed_entries
            .iter()
            .find(|e| e.id.eq_ignore_ascii_case(model_id))
        {
            let floor = crate::catalogue::ModelCard::structural_resident_min_bytes(entry);
            flm_common::model_fitness::evaluate_model_fitness_with_resident_floor(
                &entry.id,
                entry.disk_usage_bytes,
                entry.spec.as_ref(),
                floor,
                load_budget,
            )
            .capability_score
        } else {
            flm_common::model_fitness::evaluate_model_fitness(model_id, 0, None, load_budget)
                .capability_score
        };
        out.push((slot, score));
    }
    out
}

fn assign_candidate_to_slot(
    roster: &mut ActiveTierRoster,
    slot_scores: &mut Vec<(ModelTierSlot, u32)>,
    populated_local_slots: &mut usize,
    slot: ModelTierSlot,
    cand: &LocalTierCandidate<'_>,
) {
    match roster.set_active(slot, Some(cand.entry.id.clone()), false) {
        Ok(previous) => {
            if previous.is_none() {
                *populated_local_slots = populated_local_slots.saturating_add(1);
            }
            slot_scores.push((slot, cand.fitness.capability_score));
        }
        Err(err) => {
            tracing::debug!(error = %err, %slot, "failed auto-populating local tier slot");
        }
    }
}

fn collect_local_tier_candidates(
    installed_entries: &[crate::catalogue::ModelEntry],
    load_budget: u64,
) -> Vec<LocalTierCandidate<'_>> {
    let mut candidates = Vec::with_capacity(installed_entries.len());
    for entry in installed_entries {
        if !entry.status.is_ready()
            || (entry.id == crate::catalogue::DEFAULT_MODEL_NAME
                && entry.disk_usage_bytes == 0
                && entry.spec.is_none())
        {
            continue;
        }
        let floor = crate::catalogue::ModelCard::structural_resident_min_bytes(entry);
        let fitness = flm_common::model_fitness::evaluate_model_fitness_with_resident_floor(
            &entry.id,
            entry.disk_usage_bytes,
            entry.spec.as_ref(),
            floor,
            load_budget,
        );
        if entry.disk_usage_bytes >= flm_common::MIB && !fitness.can_load() {
            continue;
        }
        let preferred = crate::catalogue::ModelCard::resolve_local_candidate_tier(
            &entry.id,
            entry.disk_usage_bytes,
            Some(entry),
        );
        let is_large_workhorse_scale = is_large_workhorse_entry(entry, &fitness);
        candidates.push(LocalTierCandidate {
            entry,
            preferred,
            fitness,
            is_large_workhorse_scale,
        });
    }
    candidates
}

fn spill_unassigned_local_candidates(
    roster: &mut ActiveTierRoster,
    candidates: &[LocalTierCandidate<'_>],
    slot_scores: &mut Vec<(ModelTierSlot, u32)>,
    populated_local_slots: &mut usize,
    load_budget: u64,
) {
    // Phase 2a: Spill next strongest `20B+`/`35B` workhorse (`preferred == XLarge`) into empty `Large`.
    if roster.large.is_none() && roster.xlarge.is_some() {
        let large_idx = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.preferred == ModelTierSlot::XLarge
                    && roster.active_slots_for_model(&c.entry.id).is_empty()
                    && preserves_local_ladder_monotonicity(
                        ModelTierSlot::Large,
                        c.fitness.capability_score,
                        slot_scores,
                    )
            })
            .min_by(|(_, a), (_, b)| {
                a.fitness
                    .verdict
                    .cmp(&b.fitness.verdict)
                    .then_with(|| b.is_large_workhorse_scale.cmp(&a.is_large_workhorse_scale))
                    .then_with(|| b.fitness.capability_score.cmp(&a.fitness.capability_score))
                    .then_with(|| b.entry.disk_usage_bytes.cmp(&a.entry.disk_usage_bytes))
                    .then_with(|| a.entry.id.cmp(&b.entry.id))
            })
            .map(|(idx, _)| idx);
        if let Some(idx) = large_idx
            && let Some(cand) = candidates.get(idx)
        {
            assign_candidate_to_slot(
                roster,
                slot_scores,
                populated_local_slots,
                ModelTierSlot::Large,
                cand,
            );
        } else if let Some(xlarge_id) = roster.xlarge.clone()
            && let Some(cand) = candidates
                .iter()
                .find(|c| c.entry.id.eq_ignore_ascii_case(&xlarge_id))
            && preserves_local_ladder_monotonicity(
                ModelTierSlot::Large,
                cand.fitness.capability_score,
                slot_scores,
            )
        {
            assign_candidate_to_slot(
                roster,
                slot_scores,
                populated_local_slots,
                ModelTierSlot::Large,
                cand,
            );
        }
    }

    // Phase 2b: Spill runner-up `1B–3B` (`preferred == Tiny`) into empty `Small`.
    if roster.small.is_none() && roster.tiny.is_some() {
        let small_idx = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.preferred == ModelTierSlot::Tiny
                    && roster.active_slots_for_model(&c.entry.id).is_empty()
                    && preserves_local_ladder_monotonicity(
                        ModelTierSlot::Small,
                        c.fitness.capability_score,
                        slot_scores,
                    )
            })
            .min_by(|(_, a), (_, b)| compare_for_preferred_slot(ModelTierSlot::Small, a, b))
            .map(|(idx, _)| idx);
        if let Some(idx) = small_idx
            && let Some(cand) = candidates.get(idx)
        {
            assign_candidate_to_slot(
                roster,
                slot_scores,
                populated_local_slots,
                ModelTierSlot::Small,
                cand,
            );
        }
    }

    // Phase 2c: Spill remaining unassigned candidates into immediately adjacent (`abs_diff == 1`) empty slots.
    for empty_slot in ModelTierSlot::LOCAL_TIERS {
        if roster.get(empty_slot).is_some() {
            continue;
        }
        let adj_idx = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.preferred.rank().abs_diff(empty_slot.rank()) == 1
                    && roster.active_slots_for_model(&c.entry.id).is_empty()
                    && (empty_slot != ModelTierSlot::XLarge
                        || allows_auto_xlarge(c, *populated_local_slots, load_budget))
                    && preserves_local_ladder_monotonicity(
                        empty_slot,
                        c.fitness.capability_score,
                        slot_scores,
                    )
            })
            .min_by(|(_, a), (_, b)| compare_for_preferred_slot(empty_slot, a, b))
            .map(|(idx, _)| idx);
        if let Some(idx) = adj_idx
            && let Some(cand) = candidates.get(idx)
        {
            assign_candidate_to_slot(roster, slot_scores, populated_local_slots, empty_slot, cand);
        }
    }
}

/// Auto-populates unconfigured local [`ModelTierSlot`]s (`Tiny` through `XLarge`) (`L193.A`).
///
/// Ranks ready installed local checkpoints that fit `load_budget`, preserving strict capability
/// monotonicity and spilling runner-up models into adjacent empty slots.
pub fn auto_populate_local_tier_slots(
    tiers_cfg: &ModelTiersConfig,
    roster: &mut ActiveTierRoster,
    installed_entries: &[crate::catalogue::ModelEntry],
    load_budget: u64,
) {
    let no_configured_local_slots = ModelTierSlot::LOCAL_TIERS
        .into_iter()
        .all(|s| tiers_cfg.active.get(s).is_none());
    let mut populated_local_slots = ModelTierSlot::LOCAL_TIERS
        .into_iter()
        .filter(|&s| roster.get(s).is_some())
        .count();
    if !no_configured_local_slots
        && populated_local_slots >= MIN_POPULATED_SLOTS_FOR_CONFIGURED_SKIP
    {
        return;
    }

    let candidates = collect_local_tier_candidates(installed_entries, load_budget);
    let mut slot_scores =
        collect_populated_local_slot_scores(roster, installed_entries, load_budget);

    // Phase 1: Fill each unoccupied local slot from its direct `preferred == slot` candidates.
    for slot in ModelTierSlot::LOCAL_TIERS {
        if roster.get(slot).is_some() {
            continue;
        }
        let best_idx = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.preferred == slot
                    && roster.active_slots_for_model(&c.entry.id).is_empty()
                    && (slot != ModelTierSlot::XLarge
                        || allows_auto_xlarge(c, populated_local_slots, load_budget))
                    && preserves_local_ladder_monotonicity(
                        slot,
                        c.fitness.capability_score,
                        &slot_scores,
                    )
            })
            .min_by(|(_, a), (_, b)| compare_for_preferred_slot(slot, a, b))
            .map(|(idx, _)| idx);
        if let Some(idx) = best_idx
            && let Some(cand) = candidates.get(idx)
        {
            assign_candidate_to_slot(
                roster,
                &mut slot_scores,
                &mut populated_local_slots,
                slot,
                cand,
            );
        }
    }

    spill_unassigned_local_candidates(
        roster,
        &candidates,
        &mut slot_scores,
        &mut populated_local_slots,
        load_budget,
    );

    // Phase 3: Ensure at least 2 local slots are populated when >= 2 loadable models exist.
    if populated_local_slots < MIN_POPULATED_SLOTS_FOR_CONFIGURED_SKIP {
        for cand in &candidates {
            if populated_local_slots >= MIN_POPULATED_SLOTS_FOR_CONFIGURED_SKIP {
                break;
            }
            if !roster.active_slots_for_model(&cand.entry.id).is_empty() {
                continue;
            }
            let fallback_slot = ModelTierSlot::LOCAL_TIERS
                .into_iter()
                .filter(|&s| {
                    roster.get(s).is_none()
                        && (s != ModelTierSlot::XLarge
                            || allows_auto_xlarge(cand, populated_local_slots, load_budget))
                        && preserves_local_ladder_monotonicity(
                            s,
                            cand.fitness.capability_score,
                            &slot_scores,
                        )
                })
                .min_by_key(|&s| s.rank().abs_diff(cand.preferred.rank()));
            if let Some(slot) = fallback_slot {
                assign_candidate_to_slot(
                    roster,
                    &mut slot_scores,
                    &mut populated_local_slots,
                    slot,
                    cand,
                );
            }
        }
    }
}

fn maybe_assign_peer_to_large_cloud(
    roster: &mut ActiveTierRoster,
    cfg: &flm_config::FlmConfig,
    agent_cfg: &flm_config::FlmConfig,
) {
    if roster.large_cloud.is_none()
        && let Some(peer) = cfg
            .placement
            .peers
            .iter()
            .chain(agent_cfg.placement.peers.iter())
            .find(|peer| peer.roles.request_routing && !peer.url.trim().is_empty())
    {
        let candidate = peer.name.as_str();
        if roster
            .tiny
            .as_deref()
            .is_none_or(|t| !t.eq_ignore_ascii_case(candidate))
            && roster
                .small
                .as_deref()
                .is_none_or(|s| !s.eq_ignore_ascii_case(candidate))
            && roster
                .medium
                .as_deref()
                .is_none_or(|m| !m.eq_ignore_ascii_case(candidate))
            && roster
                .large
                .as_deref()
                .is_none_or(|l| !l.eq_ignore_ascii_case(candidate))
            && roster
                .xlarge
                .as_deref()
                .is_none_or(|xl| !xl.eq_ignore_ascii_case(candidate))
            && roster
                .small_cloud
                .as_deref()
                .is_none_or(|sc| !sc.eq_ignore_ascii_case(candidate))
        {
            roster.large_cloud = Some(peer.name.clone());
        }
    }
}

async fn collect_scheduler_modality_maps(
    tiers_cfg: &ModelTiersConfig,
    installed_entries: &[crate::catalogue::ModelEntry],
) -> SchedulerModalityMaps {
    let mut model_supports_vision = std::collections::BTreeMap::new();
    let mut model_supports_audio = std::collections::BTreeMap::new();
    let mut model_supports_video = std::collections::BTreeMap::new();
    let mut model_supports_speech_output = std::collections::BTreeMap::new();
    let mut model_supports_image_output = std::collections::BTreeMap::new();
    for entry in installed_entries {
        let modality = crate::models::resolve_modality(&entry.id, &entry.path).await;
        model_supports_vision.insert(entry.id.clone(), modality.supports_vision);
        model_supports_audio.insert(entry.id.clone(), modality.supports_audio);
        model_supports_video.insert(entry.id.clone(), modality.supports_video);
    }
    for (model_id, tags) in &tiers_cfg.local_tags {
        if tags
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::VisionUnderstanding)
        {
            model_supports_vision.insert(model_id.clone(), true);
            model_supports_video.insert(model_id.clone(), true);
        }
        if tags
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::VoiceRecognition)
        {
            model_supports_audio.insert(model_id.clone(), true);
        }
        if tags
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::SpeechSynthesis)
        {
            model_supports_audio.insert(model_id.clone(), true);
            model_supports_speech_output.insert(model_id.clone(), true);
        }
        if tags
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::ImageGeneration)
        {
            model_supports_image_output.insert(model_id.clone(), true);
        }
    }
    for remote in &tiers_cfg.remote_models {
        let rid = remote.resolved_id();
        model_supports_vision.insert(rid.clone(), remote.resolved_supports_vision());
        model_supports_audio.insert(rid.clone(), remote.resolved_supports_audio());
        model_supports_video.insert(rid.clone(), remote.resolved_supports_video());
        if remote
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::SpeechSynthesis)
            || remote.resolved_supports_audio()
        {
            model_supports_speech_output.insert(rid.clone(), true);
        }
        if remote
            .use_case_tags
            .contains(&flm_config::ModelUseCaseTag::ImageGeneration)
        {
            model_supports_image_output.insert(rid, true);
        }
    }
    (
        model_supports_vision,
        model_supports_audio,
        model_supports_video,
        model_supports_speech_output,
        model_supports_image_output,
    )
}
