//! Stack-allocated resolution plan and lookahead gate top-k projection for MoE prefetching.
//!
//! Implements `docs/design/gpu_and_streaming.md` §7.5 and `docs/design/web_engine.md` §9.1 (`L48.1`).

#![forbid(unsafe_code)]

use flm_common::{ExpertId, LayerIdx, SlotId};

use crate::{
    error::{Result, StreamError},
    residency::{Priority, Ticket},
};

/// Maximum number of active/predicted experts per layer handled on the stack without heap allocation.
pub const MAX_STACK_LAYER_EXPERTS: usize = 256;

/// Dummy sentinel ticket used for initializing fixed-size stack arrays.
pub const DUMMY_TICKET: Ticket = Ticket {
    id: crate::residency::TicketId::new(0),
    layer: LayerIdx::new(0),
    expert: ExpertId::new(0),
    slot: SlotId::new(0),
    priority: Priority::High,
    timeline_signal: 0,
};

/// Stack-allocated handle for an in-flight two-phase layer residency resolution.
#[derive(Debug, Clone, Copy)]
pub struct PendingLayerRepair {
    /// Target layer index.
    pub layer: LayerIdx,
    /// Number of resolved slots in `resolved_slots`.
    pub slot_count: usize,
    /// Resolved slot assignments for each requested expert in order.
    pub resolved_slots: [SlotId; MAX_STACK_LAYER_EXPERTS],
    /// Number of active repair tickets in `repair_tickets`.
    pub repair_count: usize,
    /// Submitted [`Priority::High`] repair tickets awaiting completion.
    pub repair_tickets: [Ticket; MAX_STACK_LAYER_EXPERTS],
    /// Number of deferred prefetch hits in `deferred_prefetch_hits`.
    pub deferred_hit_count: usize,
    /// Deferred prefetch hits to mark resident upon flush.
    pub deferred_prefetch_hits: [ExpertId; MAX_STACK_LAYER_EXPERTS],
    /// Target timeline semaphore value signaled upon upload completion (0 if untracked, `L100.C.4`).
    pub timeline_target_value: u64,
}

impl Default for PendingLayerRepair {
    fn default() -> Self {
        Self {
            layer: LayerIdx::new(0),
            slot_count: 0,
            resolved_slots: [SlotId::new(0); MAX_STACK_LAYER_EXPERTS],
            repair_count: 0,
            repair_tickets: [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS],
            deferred_hit_count: 0,
            deferred_prefetch_hits: [ExpertId::new(0); MAX_STACK_LAYER_EXPERTS],
            timeline_target_value: 0,
        }
    }
}

fn config_err(msg: impl Into<String>) -> StreamError {
    StreamError::Core(flm_common::Error::Config(msg.into()))
}

#[inline]
fn dot_product_f32_unrolled4(a: &[f32], b: &[f32]) -> f32 {
    const UNROLL_LANES: usize = 4;
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (a_chunks, a_rem) = a.as_chunks::<UNROLL_LANES>();
    let (b_chunks, b_rem) = b.as_chunks::<UNROLL_LANES>();
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks) {
        acc0 = a0.mul_add(b0, acc0);
        acc1 = a1.mul_add(b1, acc1);
        acc2 = a2.mul_add(b2, acc2);
        acc3 = a3.mul_add(b3, acc3);
    }
    let rem_sum: f32 = a_rem
        .iter()
        .zip(b_rem.iter())
        .fold(0.0_f32, |acc, (&av, &bv)| av.mul_add(bv, acc));
    (acc0 + acc1) + (acc2 + acc3) + rem_sum
}

/// Project pre-MLP hidden state `h_L` against layer `L+1`'s gate matrix `W_gate^(L+1)`.
///
/// # Errors
/// Returns [`crate::StreamError`] if shapes are invalid.
pub fn predict_lookahead_gate_top_k(
    hidden_state: &[f32],
    next_layer_gate_weights: &[f32],
    num_experts: usize,
    top_k_prefetch: usize,
) -> Result<Vec<ExpertId>> {
    let hidden_dim = hidden_state.len();
    if hidden_dim == 0 || num_experts == 0 {
        return Err(config_err(
            "predict_lookahead_gate_top_k requires non-zero hidden_dim and num_experts".to_owned(),
        ));
    }
    let expected_weights = num_experts.saturating_mul(hidden_dim);
    if next_layer_gate_weights.len() != expected_weights {
        return Err(config_err(format!(
            "gate weight length mismatch: got {}, expected {expected_weights} ({num_experts}x{hidden_dim})",
            next_layer_gate_weights.len()
        )));
    }

    let k = top_k_prefetch.min(num_experts);
    if k == 0 {
        return Ok(Vec::new());
    }

    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(num_experts);
    for (expert_idx, row) in next_layer_gate_weights.chunks_exact(hidden_dim).enumerate() {
        let logit = dot_product_f32_unrolled4(hidden_state, row);
        scored.push((expert_idx, logit));
    }

    scored.sort_by(|&(idx_a, score_a), &(idx_b, score_b)| {
        score_b.total_cmp(&score_a).then_with(|| idx_a.cmp(&idx_b))
    });

    let mut top_experts = Vec::with_capacity(k);
    for &(expert_idx, _) in scored.iter().take(k) {
        top_experts.push(ExpertId::new(expert_idx));
    }
    Ok(top_experts)
}
