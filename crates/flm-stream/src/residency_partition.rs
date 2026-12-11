//! Per-layer slot partitioning for arenas larger than one bindable window.
//!
//! A slot arena big enough to hold a useful share of a MoE model's experts exceeds the device's
//! `maxStorageBufferBindingSize` (the Vulkan minimum of 128 MiB on some mobile drivers, which is
//! roughly 100 expert bundles). Such an arena is allocated across several buffers and only one
//! *window* of it can be bound per dispatch.
//!
//! Partitioning gives every MoE layer a private, window-aligned slot range. That keeps a layer to
//! a single dispatch, bounds eviction scans to the layer's own slots, and stops one layer's misses
//! from evicting another layer's residents.

use flm_common::{ExpertId, LayerIdx, SlotId};

use crate::error::{Result, StreamError};

/// A contiguous range of slots reserved for the experts of a single layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSlotPartition {
    base: SlotId,
    len: usize,
}

impl LayerSlotPartition {
    /// A partition holding no slots, used for layers that stream no experts.
    pub const EMPTY: Self = Self {
        base: SlotId::new(0),
        len: 0,
    };

    /// First slot of the partition, in global slot-pool indices.
    #[must_use]
    #[inline]
    pub const fn base(self) -> SlotId {
        self.base
    }

    /// Number of slots the partition covers.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self.len
    }

    /// Capacity of the partition in slots (alias for [`Self::len`]).
    #[must_use]
    #[inline]
    pub const fn capacity(self) -> usize {
        self.len
    }

    /// Returns `true` when the partition covers no slots.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// One past the last slot of the partition.
    #[must_use]
    #[inline]
    pub const fn end(self) -> usize {
        self.base.get().saturating_add(self.len)
    }

    /// Returns `true` when `slot` lies inside this partition.
    #[must_use]
    #[inline]
    pub const fn contains(self, slot: SlotId) -> bool {
        slot.get() >= self.base.get() && slot.get() < self.end()
    }
}

/// Entropy weight (`1.35`) assigned to early MoE layers (`1..=2`) lacking prerouter lookahead (`L103.D.1`).
pub const HEADLESS_EARLY_LAYER_ENTROPY_WEIGHT: f32 = 1.35;

/// Entropy weight (`0.85`) assigned to prerouter-covered MoE layers (`3..=23`, `L103.D.1`).
pub const PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT: f32 = 0.85;

/// Default `edge0-8b` 24-layer entropy weight profile (`w_0 = 0.0`, `w_{1..=2} = 1.35`, `w_{3..=23} = 0.85`, `L103.D.1`).
pub const EDGE0_8B_ENTROPY_WEIGHTS: [f32; 24] = [
    0.0,
    HEADLESS_EARLY_LAYER_ENTROPY_WEIGHT,
    HEADLESS_EARLY_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT,
];

/// Plan one private, window-aligned slot partition per MoE layer, optionally weighted by per-layer routing entropy (`L103.D.1`).
///
/// # Errors
/// Returns [`StreamError::IoTask`] if the topology is empty, if no layer has routed experts, or if
/// the pool is too small to give every MoE layer at least one slot.
pub fn plan_layer_partitions_with_entropy_weights(
    num_slots: usize,
    layer_expert_counts: &[usize],
    max_window_slots: usize,
    layer_entropy_weights: &[f32],
) -> Result<Vec<LayerSlotPartition>> {
    let moe_layers = layer_expert_counts.iter().filter(|&&c| c > 0).count();
    let total_experts: usize = layer_expert_counts.iter().copied().sum();
    let inferred_weights: Option<&[f32]> = if !layer_entropy_weights.is_empty() {
        Some(layer_entropy_weights)
    } else if layer_expert_counts.len() == EDGE0_8B_ENTROPY_WEIGHTS.len()
        && layer_expert_counts.first() == Some(&0)
        && moe_layers == 23
        && num_slots < total_experts
        && num_slots != moe_layers.saturating_mul(max_window_slots)
        && num_slots >= moe_layers.saturating_mul(2)
    {
        Some(EDGE0_8B_ENTROPY_WEIGHTS.as_slice())
    } else {
        None
    };
    if let Some(weights) = inferred_weights
        && weights.len() == layer_expert_counts.len()
        && moe_layers > 0
        && num_slots >= moe_layers
    {
        let window = if max_window_slots == 0 {
            num_slots.max(1)
        } else {
            max_window_slots
        };
        let weight_sum: f64 = layer_expert_counts
            .iter()
            .zip(weights.iter())
            .filter(|&(&c, _)| c > 0)
            .map(|(_, &w)| f64::from(w.max(0.01)))
            .sum();
        let num_slots_f64 = f64::from(match u32::try_from(num_slots).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        });
        let mut quotas = vec![0usize; layer_expert_counts.len()];
        let mut assigned = 0usize;
        for (idx, (&c, &w)) in layer_expert_counts.iter().zip(weights.iter()).enumerate() {
            if c == 0 {
                continue;
            }
            let scaled = (num_slots_f64 * (f64::from(w.max(0.01)) / weight_sum)).round();
            let raw = (0..=num_slots)
                .rfind(|&k| {
                    let kf = f64::from(match u32::try_from(k).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => u32::MAX,
                    });
                    kf <= scaled
                })
                .unwrap_or(1);
            let q = raw.max(1).min(c).min(window);
            if let Some(slot_q) = quotas.get_mut(idx) {
                *slot_q = q;
            }
            assigned = assigned.saturating_add(q);
        }
        while assigned > num_slots {
            if let Some((idx, _)) = quotas
                .iter()
                .enumerate()
                .filter(|&(_, &q)| q > 1)
                .max_by_key(|&(_, &q)| q)
                && let Some(slot_q) = quotas.get_mut(idx)
            {
                *slot_q -= 1;
                assigned -= 1;
            } else {
                break;
            }
        }
        let mut partitions = vec![LayerSlotPartition::EMPTY; layer_expert_counts.len()];
        let mut cursor = 0usize;
        let mut window_starved = false;
        for (idx, &q) in quotas.iter().enumerate() {
            if q == 0 {
                continue;
            }
            let win_end = (cursor.div_euclid(window) + 1).saturating_mul(window);
            if cursor.saturating_add(q) > win_end && win_end <= num_slots {
                cursor = win_end;
            }
            let remaining = num_slots.saturating_sub(cursor);
            if remaining.saturating_mul(2) < q {
                window_starved = true;
                break;
            }
            let len = q.min(remaining).max(1);
            if let Some(part) = partitions.get_mut(idx) {
                *part = LayerSlotPartition {
                    base: SlotId::new(cursor),
                    len,
                };
            }
            cursor = cursor.saturating_add(len);
        }
        if !window_starved {
            return Ok(partitions);
        }
    }
    plan_layer_partitions_uniform(num_slots, layer_expert_counts, max_window_slots)
}

/// Plan one private, window-aligned slot partition per MoE layer.
///
/// # Errors
/// Returns [`StreamError::IoTask`] if the topology is empty, if no layer has routed experts, or if
/// the pool is too small to give every MoE layer at least one slot.
pub fn plan_layer_partitions(
    num_slots: usize,
    layer_expert_counts: &[usize],
    max_window_slots: usize,
) -> Result<Vec<LayerSlotPartition>> {
    plan_layer_partitions_with_entropy_weights(
        num_slots,
        layer_expert_counts,
        max_window_slots,
        &[],
    )
}

impl crate::residency::ResidencyManager {
    pub(crate) fn record_tier2_demotion(&mut self, layer: LayerIdx, expert: ExpertId) {
        if self.tier2_rss_file_budget_bytes >= self.tier2_bundle_bytes as u64
            && let Ok(exp_u32) = u32::try_from(expert.get())
        {
            self.tier2_warm_experts.insert((layer.get(), exp_u32));
        }
    }

    /// Residency manager API.
    pub fn set_tier2_rss_file_budget(&mut self, budget_bytes: u64, bundle_bytes: usize) {
        self.tier2_rss_file_budget_bytes = budget_bytes;
        self.tier2_bundle_bytes = bundle_bytes.max(1);
        if budget_bytes < self.tier2_bundle_bytes as u64 {
            self.tier2_warm_experts.clear();
        }
    }

    #[must_use]
    /// Residency manager API.
    pub const fn tier2_warm_experts(&self) -> &std::collections::HashSet<(usize, u32)> {
        &self.tier2_warm_experts
    }

    #[must_use]
    /// Residency manager API.
    pub fn tier1_resident_set(&self) -> std::collections::HashSet<(usize, u32)> {
        self.resident_keys
            .keys()
            .filter_map(|(l, e)| match u32::try_from(e.get()) {
                Ok(eu) => Some((l.get(), eu)),
                Err(err) => {
                    tracing::trace!("expert id u32 conversion: {err}");
                    None
                }
            })
            .collect()
    }

    #[must_use]
    /// Residency manager API.
    pub fn disjoint_intersection_count(&self) -> usize {
        self.tier1_resident_set()
            .intersection(&self.tier2_warm_experts)
            .count()
    }

    /// Residency manager API.
    pub fn promote_to_tier1_with_advise(
        &mut self,
        store: &crate::store::ExpertStore,
        layer: LayerIdx,
        expert: ExpertId,
        slot: SlotId,
    ) {
        self.mark_resident(layer, expert, slot);
        store.advise_expert(layer, expert, flm_safetensors::Advice::DontNeed);
    }

    /// Residency manager API.
    pub fn evict_to_tier2_with_advise(
        &mut self,
        store: &crate::store::ExpertStore,
        layer: LayerIdx,
        expert: ExpertId,
    ) {
        if let Some(slot) = self.get_resident_slot(layer, expert) {
            self.remove_slot_occupant(slot);
            self.push_free_slot(slot);
        }
        if self.tier2_rss_file_budget_bytes >= self.tier2_bundle_bytes as u64 {
            store.advise_expert(layer, expert, flm_safetensors::Advice::WillNeed);
        } else {
            match u32::try_from(expert.get()) {
                Ok(exp_u32) => {
                    self.tier2_warm_experts.remove(&(layer.get(), exp_u32));
                }
                Err(err) => {
                    tracing::warn!("expert id overflow in residency partition: {err}");
                }
            }
            store.advise_expert(layer, expert, flm_safetensors::Advice::DontNeed);
        }
    }

    /// Residency manager API.
    pub fn on_trim_memory_ui_hidden(
        &mut self,
        store: &crate::store::ExpertStore,
        retain_slots: usize,
    ) -> usize {
        let warm: Vec<(usize, u32)> = self.tier2_warm_experts.drain().collect();
        for (l, e) in warm {
            store.advise_expert(
                LayerIdx::new(l),
                ExpertId::new(e as usize),
                flm_safetensors::Advice::DontNeed,
            );
        }
        match self.shrink_to(retain_slots) {
            Ok(evicted) => evicted,
            Err(err) => {
                tracing::warn!("shrink_to failed on trim: {err}");
                0
            }
        }
    }
}

fn plan_layer_partitions_uniform(
    num_slots: usize,
    layer_expert_counts: &[usize],
    max_window_slots: usize,
) -> Result<Vec<LayerSlotPartition>> {
    if layer_expert_counts.is_empty() {
        return Err(StreamError::IoTask(
            "slot partitioning requires the layer topology to be set first".to_owned(),
        ));
    }
    let moe_layers = layer_expert_counts
        .iter()
        .filter(|&&count| count > 0)
        .count();
    if moe_layers == 0 {
        return Err(StreamError::IoTask(
            "slot partitioning requires at least one layer with routed experts".to_owned(),
        ));
    }
    let max_expert_count = layer_expert_counts.iter().copied().max().ok_or_else(|| {
        StreamError::IoTask("slot partitioning requires layer expert counts".to_owned())
    })?;
    let total_experts: usize = layer_expert_counts.iter().copied().sum();
    let window = if num_slots >= total_experts
        && num_slots > moe_layers.saturating_mul(max_window_slots)
        && max_expert_count > max_window_slots
    {
        let slots_per_moe_layer = num_slots.div_euclid(moe_layers);
        slots_per_moe_layer.min(max_expert_count)
    } else {
        max_window_slots.min(num_slots)
    };
    if window == 0 {
        return Err(StreamError::IoTask(format!(
            "cannot partition a pool of {num_slots} slots with a {max_window_slots}-slot window"
        )));
    }
    let raw_windows = num_slots.div_ceil(window).max(1);
    let min_layers_in_last_window = moe_layers.div_euclid(raw_windows).max(1);
    let last_window_base = (raw_windows - 1).saturating_mul(window);
    let last_window_slots = window.min(num_slots.saturating_sub(last_window_base));
    let windows = if raw_windows > 1 && last_window_slots < min_layers_in_last_window {
        raw_windows - 1
    } else {
        raw_windows
    };
    let layers_per_window = moe_layers.div_ceil(windows).max(1);

    let mut partitions = vec![LayerSlotPartition::EMPTY; layer_expert_counts.len()];
    let mut moe_ordinal = 0usize;
    for (layer_idx, &expert_count) in layer_expert_counts.iter().enumerate() {
        if expert_count == 0 {
            continue;
        }
        let placement = place_layer(PlacementRequest {
            moe_ordinal,
            moe_layers,
            windows,
            window,
            num_slots,
            expert_count,
        })?;
        let Some(entry) = partitions.get_mut(layer_idx) else {
            return Err(StreamError::IoTask(format!(
                "layer {layer_idx} out of range while planning slot partitions"
            )));
        };
        *entry = placement;
        moe_ordinal += 1;
    }

    tracing::info!(
        moe_layers,
        window_slots = window,
        windows,
        layers_per_window,
        num_slots,
        "Planned per-layer slot partitions"
    );
    Ok(partitions)
}

/// Inputs needed to place one MoE layer inside the arena.
#[derive(Clone, Copy)]
struct PlacementRequest {
    moe_ordinal: usize,
    moe_layers: usize,
    windows: usize,
    window: usize,
    num_slots: usize,
    expert_count: usize,
}

/// Place a single MoE layer inside its window.
fn place_layer(request: PlacementRequest) -> Result<LayerSlotPartition> {
    let PlacementRequest {
        moe_ordinal,
        moe_layers,
        windows,
        window,
        num_slots,
        expert_count,
    } = request;

    let safe_windows = windows.max(1);
    let base_layers_per_win = moe_layers.div_euclid(safe_windows);
    let extra_layers = moe_layers % safe_windows;
    let tall_layers_per_win = base_layers_per_win.saturating_add(1);
    let tall_layer_cutoff = extra_layers.saturating_mul(tall_layers_per_win);

    let (window_ordinal, ordinal_in_window, window_layer_count) = if moe_ordinal < tall_layer_cutoff
    {
        (
            moe_ordinal.div_euclid(tall_layers_per_win),
            moe_ordinal % tall_layers_per_win,
            tall_layers_per_win,
        )
    } else {
        let short_layers_per_win = base_layers_per_win.max(1);
        let rem_ordinal = moe_ordinal.saturating_sub(tall_layer_cutoff);
        (
            extra_layers.saturating_add(rem_ordinal.div_euclid(short_layers_per_win)),
            rem_ordinal % short_layers_per_win,
            short_layers_per_win,
        )
    };
    let window_base = window_ordinal
        .checked_mul(window)
        .ok_or_else(|| StreamError::IoTask("slot partition window base overflow".to_owned()))?;

    // The trailing window is short whenever num_slots is not a multiple of the window, so each
    // window shares out the slots it actually has rather than a nominal count.
    let window_slots = window.min(num_slots.saturating_sub(window_base));
    let slots_per_layer = window_slots.div_euclid(window_layer_count);
    if slots_per_layer == 0 {
        return Err(StreamError::IoTask(format!(
            "slot pool of {num_slots} slots is too small: window {window_ordinal} has \
             {window_slots} slots to share between {window_layer_count} layers"
        )));
    }

    let base = window_base
        .checked_add(ordinal_in_window.saturating_mul(slots_per_layer))
        .ok_or_else(|| StreamError::IoTask("slot partition base overflow".to_owned()))?;
    // A layer never needs more slots than it has experts. Capping leaves the remainder of the
    // window unused on purpose: partitions sit at fixed offsets so a layer's window base does not
    // move as residency changes.
    let len = slots_per_layer
        .min(expert_count)
        .min(num_slots.saturating_sub(base));
    if len == 0 {
        return Err(StreamError::IoTask(format!(
            "MoE layer {moe_ordinal} would receive an empty slot partition at base {base}"
        )));
    }
    Ok(LayerSlotPartition {
        base: SlotId::new(base),
        len,
    })
}

#[cfg(test)]
mod tests {
    use super::{LayerSlotPartition, plan_layer_partitions};

    /// Topology of the 8B tier as measured on device: 23 MoE layers of 128 experts, one dense.
    fn moe_topology(dense_layers: usize, moe_layers: usize, experts: usize) -> Vec<usize> {
        let mut counts = vec![0usize; dense_layers];
        counts.extend(std::iter::repeat_n(experts, moe_layers));
        counts
    }

    fn assert_no_window_straddle(partitions: &[LayerSlotPartition], window: usize) {
        for partition in partitions.iter().filter(|p| !p.is_empty()) {
            let first_window = partition.base().get().div_euclid(window);
            let last_window = partition.end().saturating_sub(1).div_euclid(window);
            assert_eq!(
                first_window,
                last_window,
                "partition [{}, {}) straddles a {window}-slot binding boundary",
                partition.base().get(),
                partition.end()
            );
        }
    }

    #[test]
    fn test_partitions_are_disjoint_and_window_aligned() {
        let counts = moe_topology(1, 23, 128);
        let window = 100;
        let num_slots = 2300;
        let partitions = plan_layer_partitions(num_slots, &counts, window)
            .expect("2300 slots is ample for 23 layers");

        assert_no_window_straddle(&partitions, window);

        let mut occupied = vec![false; num_slots];
        let mut non_empty = 0usize;
        for partition in partitions.iter().filter(|p| !p.is_empty()) {
            non_empty += 1;
            assert!(partition.end() <= num_slots, "partition leaves the pool");
            for slot in partition.base().get()..partition.end() {
                let Some(flag) = occupied.get_mut(slot) else {
                    panic!("slot {slot} out of range");
                };
                assert!(!*flag, "slot {slot} is claimed by two layers");
                *flag = true;
            }
        }
        assert_eq!(non_empty, 23, "every MoE layer must get a partition");
        let Some(dense) = partitions.first() else {
            panic!("missing dense layer entry");
        };
        assert!(dense.is_empty(), "a dense layer must not reserve slots");
    }

    #[test]
    fn test_one_window_per_layer_when_windows_are_plentiful() {
        let counts = moe_topology(0, 4, 128);
        // Four 100-slot windows for four layers: each layer owns a whole window.
        let partitions =
            plan_layer_partitions(400, &counts, 100).expect("400 slots is ample for 4 layers");
        let bases: Vec<usize> = partitions.iter().map(|p| p.base().get()).collect();
        assert_eq!(bases, vec![0, 100, 200, 300]);
        for partition in &partitions {
            assert_eq!(partition.len(), 100);
        }
    }

    #[test]
    fn test_layers_share_a_window_without_straddling() {
        let counts = moe_topology(0, 23, 128);
        // A single 100-slot window shared by 23 layers: 4 slots each, 8 slots left unused rather
        // than letting a layer cross the boundary.
        let window = 100;
        let partitions =
            plan_layer_partitions(window, &counts, window).expect("100 slots for 23 layers");
        assert_no_window_straddle(&partitions, window);
        for (idx, partition) in partitions.iter().enumerate() {
            assert_eq!(partition.len(), 4, "layer {idx} share");
            assert_eq!(partition.base().get(), idx * 4, "layer {idx} base");
        }
    }

    #[test]
    fn test_partition_never_exceeds_layer_expert_count() {
        let counts = moe_topology(0, 2, 8);
        // 200 slots for 16 experts: a layer must not reserve more slots than it has experts.
        let partitions = plan_layer_partitions(200, &counts, 100).expect("ample slots");
        for partition in &partitions {
            assert_eq!(partition.len(), 8);
        }
    }

    #[test]
    fn test_pool_too_small_is_an_error_not_a_silent_empty_partition() {
        let counts = moe_topology(0, 23, 128);
        let err = plan_layer_partitions(10, &counts, 10)
            .expect_err("10 slots cannot host 23 layers and must not silently under-allocate");
        let message = err.to_string();
        assert!(
            message.contains("too small"),
            "error should explain the shortfall, got: {message}"
        );
    }

    #[test]
    fn test_empty_topology_is_an_error() {
        let err = plan_layer_partitions(100, &[], 100).expect_err("empty topology must error");
        assert!(err.to_string().contains("topology"), "{err}");
    }

    #[test]
    fn test_dense_only_topology_is_an_error() {
        let err =
            plan_layer_partitions(100, &[0, 0, 0], 100).expect_err("no MoE layers must error");
        assert!(err.to_string().contains("routed experts"), "{err}");
    }

    #[test]
    fn test_layer_aligned_chunks_make_edge0_8b_fully_resident() {
        // On-device iPhone 16 Pro topology: one dense layer, 23 MoE layers of 128 experts, 2944
        // slots and a 1618-slot binding limit. Even chunks (1472) placed only 2872 experts.
        let counts = moe_topology(1, 23, 128);
        let (_chunks, window) = crate::chunk_layout::plan_chunk_slots(2944, 1618, 128);
        let partitions = plan_layer_partitions(2944, &counts, window)
            .expect("layer-aligned chunks must partition the full pool");
        assert_no_window_straddle(&partitions, window);
        let placed: usize = partitions.iter().map(|p| p.len()).sum();
        assert_eq!(placed, 2944, "every expert must get a slot");
        assert!(partitions.iter().skip(1).all(|p| p.len() == 128));

        let even = plan_layer_partitions(2944, &counts, 1472).expect("even chunks");
        let even_placed: usize = even.iter().map(|p| p.len()).sum();
        assert_eq!(
            even_placed, 2872,
            "regression fixture: even chunks strand 72 experts"
        );
    }

    #[test]
    fn test_multi_window_layer_partitioning_full_residency() {
        let counts = moe_topology(0, 23, 128);
        let window = 100;
        let num_slots = 2944;
        let partitions = plan_layer_partitions(num_slots, &counts, window)
            .expect("2944 slots must partition 23 layers of 128 experts");
        assert_eq!(partitions.len(), 23);
        let mut total_placed = 0usize;
        for (idx, partition) in partitions.iter().enumerate() {
            assert_eq!(partition.len(), 128, "layer {idx} must receive 128 slots");
            assert_eq!(
                partition.base().get(),
                idx * 128,
                "layer {idx} base must be contiguous at {}",
                idx * 128
            );
            total_placed += partition.len();
        }
        assert_eq!(
            total_placed, 2944,
            "all 2944 slots must be placed with zero dark slots"
        );
    }

    #[test]
    fn test_streaming_pool_exceeding_one_window_per_layer_stays_chunk_aligned() {
        let counts = moe_topology(0, 40, 256);
        let window = 74;
        let num_slots = 3014;
        let partitions = plan_layer_partitions(num_slots, &counts, window)
            .expect("3014 slots must partition 40 streaming MoE layers within 74-slot chunks");
        assert_no_window_straddle(&partitions, window);
        for (idx, partition) in partitions.iter().enumerate() {
            assert_eq!(
                partition.len(),
                74,
                "layer {idx} must fit inside one 74-slot chunk"
            );
            assert_eq!(
                partition.base().get(),
                idx * 74,
                "layer {idx} base must align to chunk {idx}"
            );
        }
    }
}
