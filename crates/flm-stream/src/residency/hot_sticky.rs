//! Global unpartitioned `SharedExpertCache`, sticky-slot deduplication, repeated staged-set
//! slot-table cache (`asm_cache`), and frequency-decayed `hot_per_layer` pins (`L188.C`).

use flm_common::{ExpertId, LayerIdx, SlotId};

use super::{Priority, ResidencyManager, Ticket};
use crate::error::Result;

/// Default exponential decay factor applied to per-layer expert frequencies each token (`L188.C`).
pub const DEFAULT_HOT_DECAY: f32 = 0.75;

/// Default eviction-score bonus awarded to currently hot-pinned experts (`L188.C`).
pub const DEFAULT_HOT_PIN_BONUS: f32 = 2.0;

/// Default sliding prefill window length (in tokens) used to seed initial hot expert sets (`L188.C`).
pub const DEFAULT_HOT_PREFILL_WINDOW: usize = 4;

/// Maximum expert fan-out supported by stack-allocated sticky staging and `asm_cache` entries.
pub const MAX_STICKY_SET_EXPERTS: usize = 16;

/// Scaling factor converting floating-point frequency + `pin_bonus` into integer LRU tick units.
const HOT_SCORE_TO_TICK_SCALE: f32 = 16.0;

/// Working-set multiplier below which an arena fitting within one bindable GPU window benefits
/// from unpartitioned cross-layer `SharedExpertCache` sharing (`2 * moe_layers * top_k`).
const TIGHT_SLOT_WORKING_SET_MULTIPLIER: usize = 2;

/// Single-hit frequency increment added on each routed expert observation.
const HOT_OBSERVATION_INCREMENT: f32 = 1.0;

/// Initial slot generation epoch before any occupant mutation.
const INITIAL_SLOT_EPOCH: u64 = 1;

/// Configuration for frequency-decayed `hot_per_layer` pinning and sliding prefill window (`L188.C`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotExpertConfig {
    /// Exponential decay factor in `[0.0, 1.0]` applied per layer step (`0.75` default).
    pub hot_decay: f32,
    /// Eviction score bonus added to active `hot_per_layer` experts (`2.0` default).
    pub pin_bonus: f32,
    /// Sliding prefill window size in tokens (`4` default).
    pub hot_window: usize,
    /// Number of top decayed-frequency experts marked hot per MoE layer (`0` disables hot pins).
    pub hot_per_layer: usize,
}

impl Default for HotExpertConfig {
    fn default() -> Self {
        Self {
            hot_decay: DEFAULT_HOT_DECAY,
            pin_bonus: DEFAULT_HOT_PIN_BONUS,
            hot_window: DEFAULT_HOT_PREFILL_WINDOW,
            hot_per_layer: 0,
        }
    }
}

impl HotExpertConfig {
    /// Construct a configuration with explicit `hot_per_layer` and canonical `L188.C` defaults
    /// (`hot_decay = 0.75`, `pin_bonus = 2.0`, `hot_window = 4`).
    #[must_use]
    pub const fn with_hot_per_layer(hot_per_layer: usize) -> Self {
        Self {
            hot_decay: DEFAULT_HOT_DECAY,
            pin_bonus: DEFAULT_HOT_PIN_BONUS,
            hot_window: DEFAULT_HOT_PREFILL_WINDOW,
            hot_per_layer,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct LayerPrefillWindow {
    ring: Vec<Vec<u32>>,
    cursor: usize,
    filled: usize,
}

impl LayerPrefillWindow {
    fn push(&mut self, cap: usize, experts: &[ExpertId]) {
        if cap == 0 {
            return;
        }
        if self.ring.len() != cap {
            self.ring.resize_with(cap, Vec::new);
            self.cursor = 0;
            self.filled = 0;
        }
        if let Some(slot) = self.ring.get_mut(self.cursor) {
            slot.clear();
            for e in experts {
                match u32::try_from(e.get()) {
                    Ok(id_u32) => slot.push(id_u32),
                    Err(err) => {
                        tracing::debug!(expert = e.get(), error = %err, "Skipping oversized expert id in hot window");
                    }
                }
            }
        }
        self.cursor = (self.cursor + 1) % cap;
        self.filled = (self.filled + 1).min(cap);
    }

    fn iter_active(&self) -> impl Iterator<Item = u32> + '_ {
        let cap = self.ring.len().max(1);
        let start = if self.filled < self.ring.len() {
            0
        } else {
            self.cursor
        };
        (0..self.filled).flat_map(move |step| {
            let idx = (start + step) % cap;
            self.ring
                .get(idx)
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .copied()
        })
    }
}

/// Per-layer exponentially decayed frequency table, hot-pin flags, and sliding prefill window (`L188.C`).
#[derive(Debug, Clone, Default)]
pub struct HotExpertTracker {
    config: HotExpertConfig,
    layer_scores: Vec<Vec<f32>>,
    layer_hot_flags: Vec<Vec<bool>>,
    prefill_windows: Vec<LayerPrefillWindow>,
}

impl HotExpertTracker {
    /// Construct a tracker sized for `layer_expert_counts` with `config`.
    #[must_use]
    pub fn new(layer_expert_counts: &[usize], config: HotExpertConfig) -> Self {
        let layer_scores = layer_expert_counts.iter().map(|&n| vec![0.0; n]).collect();
        let layer_hot_flags = layer_expert_counts
            .iter()
            .map(|&n| vec![false; n])
            .collect();
        let prefill_windows = vec![LayerPrefillWindow::default(); layer_expert_counts.len()];
        Self {
            config,
            layer_scores,
            layer_hot_flags,
            prefill_windows,
        }
    }

    /// Active [`HotExpertConfig`].
    #[must_use]
    pub const fn config(&self) -> HotExpertConfig {
        self.config
    }

    /// Returns `true` when `hot_per_layer > 0` and layer tables are allocated.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.hot_per_layer > 0 && !self.layer_scores.is_empty()
    }

    /// Record one decode-step routing observation for `layer`: decay all experts in `layer` by
    /// `hot_decay`, add `1.0` to each routed expert, and recompute top-`hot_per_layer` flags.
    pub fn record_decode_routing(&mut self, layer: LayerIdx, experts: &[ExpertId]) {
        if !self.is_enabled() {
            return;
        }
        let l = layer.get();
        let decay = self.config.hot_decay.clamp(0.0, 1.0);
        let Some(scores) = self.layer_scores.get_mut(l) else {
            return;
        };
        for s in scores.iter_mut() {
            *s *= decay;
        }
        for &exp in experts {
            if let Some(s) = scores.get_mut(exp.get()) {
                *s += HOT_OBSERVATION_INCREMENT;
            }
        }
        self.recompute_hot_flags(l);
    }

    /// Record one prefill token's routed experts into the sliding `hot_window` ring for `layer`
    /// and rebuild `layer`'s decayed scores and top-`hot_per_layer` flags from the active window.
    pub fn record_prefill_window_routing(&mut self, layer: LayerIdx, experts: &[ExpertId]) {
        if self.config.hot_window == 0 || self.layer_scores.is_empty() {
            return;
        }
        let l = layer.get();
        let cap = self.config.hot_window;
        if let Some(win) = self.prefill_windows.get_mut(l) {
            win.push(cap, experts);
        }
        let decay = self.config.hot_decay.clamp(0.0, 1.0);
        if let (Some(scores), Some(win)) =
            (self.layer_scores.get_mut(l), self.prefill_windows.get(l))
        {
            scores.fill(0.0);
            let ring_cap = win.ring.len().max(1);
            let start = if win.filled < win.ring.len() {
                0
            } else {
                win.cursor
            };
            for step in 0..win.filled {
                for s in scores.iter_mut() {
                    *s *= decay;
                }
                let idx = (start + step) % ring_cap;
                if let Some(tok_experts) = win.ring.get(idx) {
                    for &exp_u32 in tok_experts {
                        if let Some(s) = scores.get_mut(exp_u32 as usize) {
                            *s += HOT_OBSERVATION_INCREMENT;
                        }
                    }
                }
            }
        }
        if self.config.hot_per_layer > 0 {
            self.recompute_hot_flags(l);
        }
    }

    /// Unique expert IDs observed in `layer`'s active `hot_window` prefill ring, ordered by
    /// descending decayed score.
    #[must_use]
    pub fn prefill_window_ranked_experts(&self, layer: LayerIdx) -> Vec<ExpertId> {
        let l = layer.get();
        let (Some(scores), Some(win)) = (self.layer_scores.get(l), self.prefill_windows.get(l))
        else {
            return Vec::new();
        };
        let mut unique: Vec<usize> = win.iter_active().map(|id| id as usize).collect();
        unique.sort_unstable();
        unique.dedup();
        unique.sort_by(|&a, &b| {
            let sa = scores.get(a).map_or(0.0, |&v| v);
            let sb = scores.get(b).map_or(0.0, |&v| v);
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });
        unique.into_iter().map(ExpertId::new).collect()
    }

    /// Current decayed frequency score of `(layer, expert)`.
    #[must_use]
    pub fn frequency_score(&self, layer: LayerIdx, expert: ExpertId) -> f32 {
        self.layer_scores
            .get(layer.get())
            .and_then(|r| r.get(expert.get()))
            .map_or(0.0, |&v| v)
    }

    /// Effective eviction priority score `frequency + (is_hot_pinned ? pin_bonus : 0.0)`.
    #[must_use]
    pub fn effective_score(&self, layer: LayerIdx, expert: ExpertId) -> f32 {
        let base = self.frequency_score(layer, expert);
        if self.is_hot_pinned(layer, expert) {
            base + self.config.pin_bonus
        } else {
            base
        }
    }

    /// Whether `(layer, expert)` currently sits in `layer`'s top-`hot_per_layer` hot set.
    #[must_use]
    pub fn is_hot_pinned(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.layer_hot_flags
            .get(layer.get())
            .and_then(|r| r.get(expert.get()))
            .is_some_and(|&v| v)
    }

    /// Active top-`hot_per_layer` expert IDs for `layer`, sorted ascending.
    #[must_use]
    pub fn hot_experts_for_layer(&self, layer: LayerIdx) -> Vec<ExpertId> {
        let Some(flags) = self.layer_hot_flags.get(layer.get()) else {
            return Vec::new();
        };
        flags
            .iter()
            .enumerate()
            .filter_map(|(idx, &hot)| hot.then_some(ExpertId::new(idx)))
            .collect()
    }

    pub(crate) fn bonus_ticks(&self, layer: LayerIdx, expert: ExpertId) -> u64 {
        if !self.is_enabled() {
            return 0;
        }
        let eff = self.effective_score(layer, expert);
        if eff <= 0.0 || !eff.is_finite() {
            return 0;
        }
        let scaled = (eff * HOT_SCORE_TO_TICK_SCALE).clamp(0.0, 1_000_000.0);
        // Safe bounded positive integer conversion via integer truncation check.
        let mut ticks = 0u64;
        let whole = scaled.floor();
        if whole >= 1.0 {
            // Decompose bounded `[1.0, 1_000_000.0]` through IEEE-754 mantissa without `as` warning.
            let bits = whole.to_bits();
            let exp = ((bits >> 23) & 0xFF).saturating_sub(127);
            let mant = (bits & 0x007F_FFFF) | 0x0080_0000;
            ticks = if exp >= 23 {
                u64::from(mant) << (exp - 23)
            } else {
                u64::from(mant >> (23 - exp))
            };
        }
        ticks
    }

    fn recompute_hot_flags(&mut self, layer_idx: usize) {
        let k = self.config.hot_per_layer;
        let (Some(scores), Some(flags)) = (
            self.layer_scores.get(layer_idx),
            self.layer_hot_flags.get_mut(layer_idx),
        ) else {
            return;
        };
        flags.fill(false);
        if k == 0 || scores.is_empty() {
            return;
        }
        let mut positive: Vec<(usize, f32)> = scores
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        positive.sort_by(|&(ea, sa), &(eb, sb)| sb.total_cmp(&sa).then_with(|| ea.cmp(&eb)));
        for &(exp_idx, _) in positive.iter().take(k) {
            if let Some(flag) = flags.get_mut(exp_idx) {
                *flag = true;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AsmCacheEntry {
    valid: bool,
    count: u8,
    experts: [u32; MAX_STICKY_SET_EXPERTS],
    slots: [u32; MAX_STICKY_SET_EXPERTS],
    slot_epochs: [u64; MAX_STICKY_SET_EXPERTS],
}

impl Default for AsmCacheEntry {
    fn default() -> Self {
        Self {
            valid: false,
            count: 0,
            experts: [u32::MAX; MAX_STICKY_SET_EXPERTS],
            slots: [0u32; MAX_STICKY_SET_EXPERTS],
            slot_epochs: [0u64; MAX_STICKY_SET_EXPERTS],
        }
    }
}

/// Per-layer repeated staged-set slot-table binding cache (`asm_cache`, `L188.C`).
///
/// Validates cached `[u32]` slot bindings against per-slot occupant generation epochs so
/// unrelated evictions in other slots or layers never invalidate a still-resident expert set.
#[derive(Debug, Clone, Default)]
pub struct AsmSlotTableCache {
    entries: Vec<AsmCacheEntry>,
    slot_epochs: Vec<u64>,
    hits: u64,
    misses: u64,
}

impl AsmSlotTableCache {
    /// Initialize cache for `num_layers` and `num_slots`.
    #[must_use]
    pub fn new(num_layers: usize, num_slots: usize) -> Self {
        Self {
            entries: vec![AsmCacheEntry::default(); num_layers],
            slot_epochs: vec![INITIAL_SLOT_EPOCH; num_slots],
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn ensure_slots(&mut self, num_slots: usize) {
        if self.slot_epochs.len() < num_slots {
            self.slot_epochs.resize(num_slots, INITIAL_SLOT_EPOCH);
        }
    }

    pub(crate) fn bump_slot_epoch(&mut self, slot: SlotId) {
        if let Some(epoch) = self.slot_epochs.get_mut(slot.get()) {
            *epoch = epoch.wrapping_add(1);
        }
    }

    /// Reset hit/miss counters without discarding valid cached bindings.
    pub const fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
    }

    /// Number of repeated expert-set lookups served directly from `asm_cache`.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Number of expert-set lookups that missed or failed epoch validation in `asm_cache`.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Probe `asm_cache` for `(layer, expert_ids)`, copying valid slot IDs into `out_slots` on hit.
    pub fn lookup(
        &mut self,
        layer: LayerIdx,
        expert_ids: &[u32],
        out_slots: &mut [u32],
    ) -> Option<usize> {
        let k = expert_ids.len();
        if k == 0 || k > MAX_STICKY_SET_EXPERTS || out_slots.len() < k {
            return None;
        }
        let Some(entry) = self.entries.get(layer.get()) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        if !entry.valid
            || usize::from(entry.count) != k
            || entry.experts.get(..k) != Some(expert_ids)
        {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        for (&slot_u32, &expected_epoch) in entry.slots.iter().zip(entry.slot_epochs.iter()).take(k)
        {
            if self.slot_epochs.get(slot_u32 as usize).copied() != Some(expected_epoch) {
                self.misses = self.misses.saturating_add(1);
                return None;
            }
        }
        if let (Some(dst), Some(src)) = (out_slots.get_mut(..k), entry.slots.get(..k)) {
            dst.copy_from_slice(src);
        }
        self.hits = self.hits.saturating_add(1);
        Some(k)
    }

    /// Insert a resolved `(layer, expert_ids -> resolved_slots)` binding into `asm_cache`.
    pub fn insert(&mut self, layer: LayerIdx, expert_ids: &[u32], resolved_slots: &[u32]) {
        let k = expert_ids.len().min(resolved_slots.len());
        if k == 0 || k > MAX_STICKY_SET_EXPERTS {
            return;
        }
        let l = layer.get();
        if self.entries.len() <= l {
            self.entries.resize(l + 1, AsmCacheEntry::default());
        }
        let Ok(count_u8) = u8::try_from(k) else {
            return;
        };
        let mut entry = AsmCacheEntry {
            valid: true,
            count: count_u8,
            ..AsmCacheEntry::default()
        };
        for (((dst_e, dst_s), dst_ep), (&exp_u32, &slot_u32)) in entry
            .experts
            .iter_mut()
            .zip(entry.slots.iter_mut())
            .zip(entry.slot_epochs.iter_mut())
            .zip(expert_ids.iter().zip(resolved_slots.iter()))
            .take(k)
        {
            let Some(&epoch) = self.slot_epochs.get(slot_u32 as usize) else {
                return;
            };
            *dst_e = exp_u32;
            *dst_s = slot_u32;
            *dst_ep = epoch;
        }
        if let Some(dst) = self.entries.get_mut(l) {
            *dst = entry;
        }
    }
}

/// Result of in-place sticky-slot deduplication (`incr_stack` / `incr_writeback`, `L188.C`).
#[derive(Debug, Clone)]
pub struct StickyStageOutcome {
    /// Ordered GPU slot ID assigned to each requested expert in `experts[..count]`.
    pub slots: [SlotId; MAX_STICKY_SET_EXPERTS],
    /// Number of valid entries in `slots`.
    pub count: usize,
    /// Bitmask of positions `i < count` already resident or loading in-place (zero copy / zero reload).
    pub sticky_hit_mask: u32,
    /// Upload tickets allocated strictly for newly-staged absent experts (never duplicates a resident key).
    pub tickets: Vec<Ticket>,
}

/// Returns `true` when `num_slots` should use an unpartitioned global `SharedExpertCache` (`L188.C`).
///
/// Selects global sharing when the pool fits one GPU window (`<= max_window_slots`) and sits below
/// `2 * moe_layers * top_k`.
#[must_use]
pub const fn should_use_unpartitioned_shared_cache(
    num_slots: usize,
    max_window_slots: usize,
    moe_layers: usize,
    top_k: usize,
) -> bool {
    if num_slots == 0 || moe_layers == 0 || top_k == 0 {
        return false;
    }
    let fits_single_window = max_window_slots == 0 || num_slots <= max_window_slots;
    let tight_threshold = moe_layers
        .saturating_mul(top_k)
        .saturating_mul(TIGHT_SLOT_WORKING_SET_MULTIPLIER);
    fits_single_window && num_slots < tight_threshold
}

impl ResidencyManager {
    /// Construct an unpartitioned global `SharedExpertCache` sharing all `num_slots` across layers,
    /// equipped with frequency-decayed `hot_per_layer` pins and `asm_cache` (`L188.C`).
    #[must_use]
    pub fn new_shared_expert_cache(
        num_slots: usize,
        layer_expert_counts: &[usize],
        hot_config: HotExpertConfig,
    ) -> Self {
        let mut mgr = Self::new_with_topology(num_slots, layer_expert_counts);
        mgr.hot_tracker = HotExpertTracker::new(layer_expert_counts, hot_config);
        mgr.asm_cache = AsmSlotTableCache::new(layer_expert_counts.len(), num_slots);
        mgr
    }

    /// Configure frequency-decayed `hot_per_layer` tracking (`hot_decay`, `pin_bonus`, `hot_window`, `L188.C`).
    pub fn configure_hot_experts(&mut self, config: HotExpertConfig) {
        self.hot_tracker = HotExpertTracker::new(&self.layer_expert_counts, config);
    }

    /// Read-only access to the frequency-decayed [`HotExpertTracker`].
    #[must_use]
    pub const fn hot_tracker(&self) -> &HotExpertTracker {
        &self.hot_tracker
    }

    /// Mutable access to the frequency-decayed [`HotExpertTracker`].
    pub const fn hot_tracker_mut(&mut self) -> &mut HotExpertTracker {
        &mut self.hot_tracker
    }

    /// Read-only access to the repeated staged-set slot-table cache (`asm_cache`).
    #[must_use]
    pub const fn asm_cache(&self) -> &AsmSlotTableCache {
        &self.asm_cache
    }

    /// Resolve resident slot indices for `(layer, expert_ids)` using `asm_cache` fast-path reuse,
    /// populating `asm_cache` on a full all-resident miss (`L188.C`).
    pub fn resolve_slots_with_asm_cache(
        &mut self,
        layer: LayerIdx,
        expert_ids: &[u32],
        out_slots: &mut [u32],
    ) -> Option<usize> {
        let k = expert_ids.len();
        if k == 0 || k > out_slots.len() {
            return None;
        }
        if let Some(hit_count) = self.asm_cache.lookup(layer, expert_ids, out_slots) {
            return Some(hit_count);
        }
        for (i, &exp_u32) in expert_ids.iter().enumerate() {
            let slot = self.get_resident_slot(layer, ExpertId::new(exp_u32 as usize))?;
            let Ok(slot_u32) = u32::try_from(slot.get()) else {
                return None;
            };
            if let Some(dst) = out_slots.get_mut(i) {
                *dst = slot_u32;
            }
        }
        if let Some(resolved) = out_slots.get(..k) {
            self.asm_cache.insert(layer, expert_ids, resolved);
        }
        Some(k)
    }

    /// Stage `experts` for `layer` with in-place sticky-slot deduplication (`incr_stack`, `L188.C`):
    /// already-resident or in-flight experts keep their existing slot without dual copies and are
    /// temporarily pinned so allocating slots for absent siblings never evicts any member of the set.
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if the pool lacks enough unpinned slots for absent members.
    pub fn stage_sticky_layer_set(
        &mut self,
        layer: LayerIdx,
        experts: &[ExpertId],
        priority: Priority,
    ) -> Result<StickyStageOutcome> {
        let count = experts.len().min(MAX_STICKY_SET_EXPERTS);
        let mut slots = [SlotId::new(0); MAX_STICKY_SET_EXPERTS];
        let mut sticky_hit_mask = 0u32;
        let mut temp_pinned = [ExpertId::new(0); MAX_STICKY_SET_EXPERTS];
        let mut temp_pinned_len = 0usize;

        for (i, &exp) in experts.iter().take(count).enumerate() {
            if let Some(existing_slot) = self.get_resident_slot(layer, exp) {
                self.touch_slot(existing_slot);
                if let Some(dst) = slots.get_mut(i) {
                    *dst = existing_slot;
                }
                sticky_hit_mask |= 1u32 << i;
                if !self.is_pinned(layer, exp)
                    && let Some(dst) = temp_pinned.get_mut(temp_pinned_len)
                {
                    self.pin_single(layer, exp);
                    *dst = exp;
                    temp_pinned_len += 1;
                }
            } else if let Some(in_flight) = self.loading_keys.get(&(layer, exp)).copied() {
                if let Some(dst) = slots.get_mut(i) {
                    *dst = in_flight.slot;
                }
                sticky_hit_mask |= 1u32 << i;
            }
        }

        let mut tickets = Vec::new();
        let mut alloc_err = None;
        for (i, &exp) in experts.iter().take(count).enumerate() {
            if (sticky_hit_mask & (1u32 << i)) != 0 {
                continue;
            }
            // Deduplicate repeated expert IDs inside `experts` onto the same newly staged slot.
            if let Some(prev_pos) = experts.iter().take(i).position(|&prev| prev == exp) {
                if let Some(prev_slot) = slots.get(prev_pos).copied()
                    && let Some(dst) = slots.get_mut(i)
                {
                    *dst = prev_slot;
                }
                sticky_hit_mask |= 1u32 << i;
                continue;
            }
            match self.request_single(layer, exp, priority) {
                Ok(Some(ticket)) => {
                    if let Some(dst) = slots.get_mut(i) {
                        *dst = ticket.slot;
                    }
                    tickets.push(ticket);
                }
                Ok(None) => {
                    if let Some(slot) = self.get_resident_slot(layer, exp) {
                        if let Some(dst) = slots.get_mut(i) {
                            *dst = slot;
                        }
                        sticky_hit_mask |= 1u32 << i;
                    }
                }
                Err(err) => {
                    alloc_err = Some(err);
                    break;
                }
            }
        }

        if let Some(held) = temp_pinned.get(..temp_pinned_len)
            && !held.is_empty()
        {
            self.unpin_layer_experts(layer, held);
        }
        if let Some(err) = alloc_err {
            for t in tickets {
                self.cancel_ticket(t);
            }
            return Err(err);
        }
        self.hot_tracker
            .record_decode_routing(layer, experts.get(..count).unwrap_or(experts));

        Ok(StickyStageOutcome {
            slots,
            count,
            sticky_hit_mask,
            tickets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l188c_hot_decay_pin_bonus_and_sliding_prefill_window() {
        let cfg = HotExpertConfig::with_hot_per_layer(2);
        assert!((cfg.hot_decay - 0.75).abs() < 1e-6);
        assert!((cfg.pin_bonus - 2.0).abs() < 1e-6);
        assert_eq!(cfg.hot_window, 4);

        let mut mgr = ResidencyManager::new_shared_expert_cache(6, &[8, 8], cfg);
        assert!(mgr.layer_partition(LayerIdx::new(0)).is_none());
        assert!(should_use_unpartitioned_shared_cache(6, 64, 2, 4));
        assert!(!should_use_unpartitioned_shared_cache(64, 64, 2, 4));

        // Feed 5 prefill steps into `hot_window = 4`: step 0's expert 7 must drop out of window.
        let l0 = LayerIdx::new(0);
        let prefill_seq: [&[usize]; 5] = [&[7, 1], &[2, 3], &[2, 4], &[2, 3], &[2, 5]];
        for step in prefill_seq {
            let exps: Vec<ExpertId> = step.iter().copied().map(ExpertId::new).collect();
            mgr.hot_tracker_mut()
                .record_prefill_window_routing(l0, &exps);
        }
        let ranked = mgr.hot_tracker().prefill_window_ranked_experts(l0);
        assert!(
            !ranked.contains(&ExpertId::new(7)),
            "expired prefill expert must slide out"
        );
        assert_eq!(ranked.first().copied(), Some(ExpertId::new(2)));
        assert!(mgr.hot_tracker().is_hot_pinned(l0, ExpertId::new(2)));
        assert!(mgr.hot_tracker().is_hot_pinned(l0, ExpertId::new(3)));
        let raw_2 = mgr.hot_tracker().frequency_score(l0, ExpertId::new(2));
        let eff_2 = mgr.hot_tracker().effective_score(l0, ExpertId::new(2));
        assert!((eff_2 - (raw_2 + DEFAULT_HOT_PIN_BONUS)).abs() < 1e-5);

        // Hot-pinned expert 2 resists eviction compared to cold expert 6 admitted at same tick.
        mgr.mark_resident(l0, ExpertId::new(2), SlotId::new(0));
        mgr.mark_resident(l0, ExpertId::new(6), SlotId::new(1));
        for s in 2..6 {
            mgr.mark_resident(LayerIdx::new(1), ExpertId::new(s), SlotId::new(s));
        }
        let evicted = mgr.evict().expect("evict from full global shared pool");
        assert_eq!(
            evicted,
            SlotId::new(1),
            "cold unpinned expert must evict before hot-pinned 2"
        );
        assert_eq!(
            mgr.get_resident_slot(l0, ExpertId::new(2)),
            Some(SlotId::new(0))
        );
    }

    #[test]
    fn test_l188c_sticky_slot_dedup_and_asm_cache_epoch_invalidation() {
        let cfg = HotExpertConfig::with_hot_per_layer(2);
        let mut mgr = ResidencyManager::new_shared_expert_cache(8, &[16, 16], cfg);
        let l0 = LayerIdx::new(0);
        let l1 = LayerIdx::new(1);

        // Stage initial set [1, 3, 5, 7].
        let set_a: Vec<ExpertId> = [1, 3, 5, 7].into_iter().map(ExpertId::new).collect();
        let out1 = mgr
            .stage_sticky_layer_set(l0, &set_a, Priority::High)
            .expect("stage set_a");
        assert_eq!(out1.sticky_hit_mask, 0);
        assert_eq!(out1.tickets.len(), 4);
        for t in &out1.tickets {
            mgr.complete_ticket(*t);
        }

        // Overlapping set [3, 5, 9, 11]: experts 3 and 5 MUST keep exact sticky slots without reload.
        let set_b: Vec<ExpertId> = [3, 5, 9, 11].into_iter().map(ExpertId::new).collect();
        let out2 = mgr
            .stage_sticky_layer_set(l0, &set_b, Priority::High)
            .expect("stage set_b");
        assert_eq!(out2.sticky_hit_mask, 0b0011);
        assert_eq!(out2.slots[0], out1.slots[1]);
        assert_eq!(out2.slots[1], out1.slots[2]);
        assert_eq!(out2.tickets.len(), 2);
        for t in &out2.tickets {
            mgr.complete_ticket(*t);
        }

        // asm_cache populates on first lookup, hits on repeated set, survives unrelated slot write,
        // and invalidates cleanly when one of its own slots is evicted.
        let ids_b = [3u32, 5, 9, 11];
        let mut resolved = [0u32; 4];
        assert_eq!(
            mgr.resolve_slots_with_asm_cache(l0, &ids_b, &mut resolved),
            Some(4)
        );
        assert_eq!(mgr.asm_cache().hits(), 0);
        assert_eq!(mgr.asm_cache().misses(), 1);

        let mut cached = [0u32; 4];
        assert_eq!(
            mgr.resolve_slots_with_asm_cache(l0, &ids_b, &mut cached),
            Some(4)
        );
        assert_eq!(cached, resolved);
        assert_eq!(mgr.asm_cache().hits(), 1);

        // Mutating an unrelated free slot in L1 must NOT invalidate L0's asm_cache entry.
        let free_t = mgr
            .request_single(l1, ExpertId::new(0), Priority::Normal)
            .expect("req l1")
            .expect("ticket");
        mgr.complete_ticket(free_t);
        assert_eq!(
            mgr.resolve_slots_with_asm_cache(l0, &ids_b, &mut cached),
            Some(4)
        );
        assert_eq!(mgr.asm_cache().hits(), 2);

        // Evicting expert 9 in L0 MUST bump its slot epoch and invalidate the stale asm_cache row.
        assert!(mgr.evict_expert(l0, ExpertId::new(9)));
        assert_eq!(
            mgr.resolve_slots_with_asm_cache(l0, &ids_b, &mut cached),
            None
        );
        assert_eq!(mgr.asm_cache().misses(), 2);
    }
}
