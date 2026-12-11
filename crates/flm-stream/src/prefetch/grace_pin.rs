//! Cross-token grace pin tracker for MoE expert residency (`L100.A.4`).
//!
//! Preserves routed experts for each layer across the token boundary until that layer's
//! routing for the next token is consumed. Prevents lookahead prefetching under slot pressure
//! from evicting hot experts needed in the next decode step.

use flm_common::{ExpertId, LayerIdx};

use crate::residency::ResidencyManager;

/// Default capacity for layers pre-allocated in [`GracePinTracker`].
pub const DEFAULT_MAX_GRACE_PIN_LAYERS: usize = 32;

/// Tracks previous-token routed expert sets per layer and maintains their residency pins (`L100.A.4`).
#[derive(Debug, Clone)]
pub struct GracePinTracker {
    /// Routed expert sets per layer from the most recently consumed routing step.
    layer_routed: Vec<Vec<ExpertId>>,
}

impl GracePinTracker {
    /// Create a new, empty [`GracePinTracker`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            layer_routed: Vec::with_capacity(DEFAULT_MAX_GRACE_PIN_LAYERS),
        }
    }

    /// Return the routed experts currently held under grace pin for `layer`.
    #[must_use]
    pub fn routed_experts_for_layer(&self, layer: LayerIdx) -> &[ExpertId] {
        self.layer_routed
            .get(layer.get())
            .map_or(&[], Vec::as_slice)
    }

    /// Returns `true` if `(layer, expert)` is currently held by a grace pin.
    #[must_use]
    pub fn is_grace_pinned(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.routed_experts_for_layer(layer).contains(&expert)
    }

    /// Consume routing for `layer` on token $t+1$:
    /// 1. Unpins any expert from token $t$'s routed set that is not in `actual_experts`.
    /// 2. Pins `actual_experts` in `residency`.
    /// 3. Replaces layer $l$'s recorded routed set with `actual_experts`.
    pub fn consume_layer_routing(
        &mut self,
        residency: &mut ResidencyManager,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
    ) {
        let l_idx = layer.get();
        if l_idx >= self.layer_routed.len() {
            self.layer_routed.resize(l_idx + 1, Vec::new());
        }

        if let Some(prev) = self.layer_routed.get_mut(l_idx) {
            let mut unpin_buf = [ExpertId::new(0); 32];
            let mut unpin_count = 0usize;
            for &prev_expert in prev.iter() {
                if !actual_experts.contains(&prev_expert) {
                    if let Some(slot) = unpin_buf.get_mut(unpin_count) {
                        *slot = prev_expert;
                        unpin_count += 1;
                    } else {
                        residency.unpin_layer_experts(layer, std::slice::from_ref(&prev_expert));
                    }
                }
            }
            if unpin_count > 0
                && let Some(slice) = unpin_buf.get(..unpin_count)
            {
                residency.unpin_layer_experts(layer, slice);
            }
            prev.clear();
            prev.extend_from_slice(actual_experts);
        }

        residency.pin_layer_experts(layer, actual_experts);
    }

    /// Combine head predictions for `layer` with its previous-token routed set (`L100.A.4`).
    ///
    /// The resulting vector contains the deduplicated union:
    /// `previous_routed(layer) ∪ head_predictions`.
    #[must_use]
    pub fn union_with_previous_routing(
        &self,
        layer: LayerIdx,
        head_predictions: &[ExpertId],
    ) -> Vec<ExpertId> {
        let prev = self.routed_experts_for_layer(layer);
        let mut union = Vec::with_capacity(prev.len() + head_predictions.len());
        union.extend_from_slice(prev);
        for &pred in head_predictions {
            if !union.contains(&pred) {
                union.push(pred);
            }
        }
        union
    }

    /// Clear all recorded grace pins and unpin all held experts from `residency`.
    pub fn clear(&mut self, residency: &mut ResidencyManager) {
        for (idx, experts) in self.layer_routed.iter_mut().enumerate() {
            if !experts.is_empty() {
                residency.unpin_layer_experts(LayerIdx::new(idx), experts);
                experts.clear();
            }
        }
    }

    /// Clear the recorded grace-pin list for `layer` without adjusting `residency` pin counts.
    ///
    /// Used when rolling back a failed `begin_layer_repairs` call that already unpinned
    /// `actual_experts` directly on `residency`.
    pub fn clear_layer_record(&mut self, layer: LayerIdx) {
        if let Some(experts) = self.layer_routed.get_mut(layer.get()) {
            experts.clear();
        }
    }
}

impl Default for GracePinTracker {
    fn default() -> Self {
        Self::new()
    }
}
