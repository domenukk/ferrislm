//! Lookahead gate projection and speculative prefetch scheduling (`L48.1`).

use flm_common::{ExpertId, LayerIdx};

use super::{PrefetchCoordinator, StreamMode};
use crate::{error::Result, prefetch_plan::predict_lookahead_gate_top_k};

impl PrefetchCoordinator {
    fn is_lookahead_active(&self, next_layer: LayerIdx) -> bool {
        self.strategy.is_enabled()
            && self.mode != StreamMode::Resident
            && self.prefetch_depth > 0
            && !self.residency.is_layer_fully_resident(next_layer.get())
    }

    /// Zero-allocation lookahead gate projection and speculative prefetch scheduler (`L48.1`).
    /// # Errors
    /// Returns [`flm_common::Error`] if gate shape validation or prefetch ticket scheduling fails.
    pub fn schedule_lookahead_gate_prefetch_into(
        &mut self,
        next_layer: LayerIdx,
        hidden_state: &[f32],
        next_layer_gate_weights: &[f32],
        num_experts: usize,
        top_k_prefetch: usize,
        out_predicted: &mut [ExpertId],
    ) -> Result<usize> {
        if !self.is_lookahead_active(next_layer) {
            return Ok(0);
        }
        let k = top_k_prefetch.min(num_experts).min(out_predicted.len());
        if k == 0 {
            return Ok(0);
        }
        let predicted =
            predict_lookahead_gate_top_k(hidden_state, next_layer_gate_weights, num_experts, k)?;
        let count = predicted.len().min(out_predicted.len());
        if let (Some(dst), Some(src)) = (out_predicted.get_mut(..count), predicted.get(..count)) {
            dst.copy_from_slice(src);
            let scheduled = self.issue_layer_prefetch(next_layer, dst)?;
            tracing::trace!(
                layer = next_layer.get(),
                scheduled,
                "scheduled lookahead gate prefetch"
            );
        }
        Ok(count)
    }

    /// Project pre-MLP hidden state `h_L` against layer `L+1`'s gate matrix `W_gate^(L+1)` and
    /// schedule non-blocking speculative prefetch for the predicted top-K experts (`L48.1`).
    /// # Errors
    /// Returns [`crate::StreamError`] if the gate projection shape is invalid or slot request fails.
    pub fn schedule_lookahead_gate_prefetch(
        &mut self,
        next_layer: LayerIdx,
        hidden_state: &[f32],
        next_layer_gate_weights: &[f32],
        num_experts: usize,
        top_k_prefetch: usize,
    ) -> Result<Vec<ExpertId>> {
        let mut out = vec![ExpertId::new(0); top_k_prefetch.min(num_experts)];
        let count = self.schedule_lookahead_gate_prefetch_into(
            next_layer,
            hidden_state,
            next_layer_gate_weights,
            num_experts,
            top_k_prefetch,
            &mut out,
        )?;
        out.truncate(count);
        Ok(out)
    }
}
