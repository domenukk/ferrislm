//! Partitioned residency initialization and `--prefill-ondemand` slot-task planning (`L188.F(1)`).
//!
//! When `StreamOptions::prefill_whole_layer` is `false` (`--prefill-ondemand`, upstream PR `#111/#112`),
//! cold/short prompts initialize the per-layer partitioned [`ResidencyManager`] topology without
//! bulk-preloading experts into the GPU [`SlotPool`], so experts load strictly on demand.

#![forbid(unsafe_code)]

use flm_common::{LayerIdx, SlotId};
use flm_model::model::{MlpModule, Model};
use flm_stream::{ResidencyManager, SlotPool};

/// Initialize a [`ResidencyManager`] with per-layer slot partitions matching `pool.max_window_slots()`.
///
/// Falls back to a shared unpartitioned arena when per-layer partitions would be narrower than
/// any active MoE layer's `top_k`.
pub(crate) fn init_residency_with_partitions(
    model: &Model,
    pool: &dyn SlotPool,
    layer_expert_counts: &[usize],
) -> ResidencyManager {
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), layer_expert_counts);

    if let Err(err) = residency.set_layer_partitions(pool.max_window_slots()) {
        tracing::warn!(
            error = %err,
            slots = pool.num_slots(),
            window_slots = pool.max_window_slots(),
            "Per-layer slot partitioning unavailable; the arena stays shared across layers"
        );
    } else {
        let partitions_viable =
            model
                .layers
                .iter()
                .enumerate()
                .all(|(idx, layer)| match &layer.mlp {
                    MlpModule::Moe(moe) if layer.is_active() && !moe.experts.is_empty() => {
                        residency
                            .layer_partition(LayerIdx::new(idx))
                            .is_some_and(|p| p.len() >= moe.top_k)
                    }
                    MlpModule::Moe(_) | MlpModule::Dense(_) => true,
                });
        if !partitions_viable {
            tracing::warn!(
                slots = pool.num_slots(),
                "Per-layer slot partitions are smaller than model top_k; the arena stays shared across layers"
            );
            residency.clear_layer_partitions();
        }
    }

    residency
}

/// Build the sorted list of `(layer_idx, exp_idx, expert_id, slot)` tasks for eager slot preloading.
pub(crate) fn build_preload_slot_tasks(
    model: &Model,
    pool: &dyn SlotPool,
    residency: &ResidencyManager,
    layer_expert_counts: &[usize],
    target_preload: usize,
) -> Vec<(usize, usize, usize, SlotId)> {
    let moe_layer_count = layer_expert_counts
        .iter()
        .filter(|&&count| count > 0)
        .count();
    let even_share = pool.num_slots().div_euclid(moe_layer_count.max(1));
    let remainder_slots = pool.num_slots() % moe_layer_count.max(1);

    let mut tasks: Vec<(usize, usize, usize, SlotId)> = Vec::with_capacity(target_preload);
    let mut moe_ordinal = 0usize;

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !layer.is_active() {
            continue;
        }
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        if moe.experts.is_empty() {
            continue;
        }
        let layer_id = LayerIdx::new(layer_idx);
        let (base, capacity) = if let Some(partition) = residency.layer_partition(layer_id) {
            (partition.base().get(), partition.len())
        } else {
            let extra = usize::from(moe_ordinal < remainder_slots);
            let base_slot = moe_ordinal
                .saturating_mul(even_share)
                .saturating_add(moe_ordinal.min(remainder_slots));
            (base_slot, even_share.saturating_add(extra))
        };
        moe_ordinal += 1;

        for (exp_idx, expert) in moe.experts.iter().take(capacity).enumerate() {
            let slot_idx = base.saturating_add(exp_idx);
            if slot_idx >= pool.num_slots() {
                tracing::error!(
                    layer = layer_idx,
                    slot = slot_idx,
                    slots = pool.num_slots(),
                    "Preload slot assignment ran past the end of the pool"
                );
                break;
            }
            let slot = SlotId::new(slot_idx);
            tasks.push((layer_idx, exp_idx, expert.expert_id, slot));
        }
    }
    tasks.sort_unstable_by_key(|&(layer_idx, exp_idx, _, _)| (layer_idx, exp_idx));
    tasks
}
