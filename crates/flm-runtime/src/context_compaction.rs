//! Chunk-level in-place RoPE shifting and KV cache compaction (`Track L152.D.2`).
//!
//! Provides [`compact_session_by_chunks`] and [`SessionCompactionPlan`], which shift
//! retained KV cache pages leftward by $k$ chunks using in-place RoPE delta rotation,
//! eliminating full re-prefill overhead when sliding conversation context windows.

use flm_common::Result;
use flm_engine::{
    SessionState,
    context_shift::{ContextShiftReport, shift_session_context_window},
};
use gpu_compute::ComputeDevice;

/// Default chunk size in tokens for sliding context compaction (`16`).
pub const DEFAULT_COMPACTION_CHUNK_TOKENS: usize = 16;

/// Plan specifying chunk-level context compaction bounds (`L152.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionCompactionPlan {
    /// Number of initial system / prompt tokens to preserve at the start of the context (`n_keep`).
    pub n_keep: usize,
    /// Number of chunks to discard from the middle.
    pub discard_chunks: usize,
    /// Number of tokens per chunk.
    pub chunk_tokens: usize,
}

impl Default for SessionCompactionPlan {
    fn default() -> Self {
        Self {
            n_keep: 4,
            discard_chunks: 2,
            chunk_tokens: DEFAULT_COMPACTION_CHUNK_TOKENS,
        }
    }
}

impl SessionCompactionPlan {
    /// Construct a new [`SessionCompactionPlan`].
    #[must_use]
    pub const fn new(n_keep: usize, discard_chunks: usize, chunk_tokens: usize) -> Self {
        Self {
            n_keep,
            discard_chunks,
            chunk_tokens,
        }
    }

    /// Total tokens targeted for discard: `discard_chunks * chunk_tokens`.
    #[must_use]
    pub const fn target_discard_tokens(&self) -> usize {
        self.discard_chunks.saturating_mul(self.chunk_tokens)
    }
}

/// Compact a live session's context window by $k$ chunks using in-place RoPE delta rotation (`L152.D.2`).
///
/// Discards middle chunks while rotating retained keys leftward by `-actual_discard` positions,
/// preserving hot KV cache pages with zero re-prefill overhead.
///
/// # Errors
/// Returns [`flm_common::Error`] if context shifting fails or lengths disagree.
pub fn compact_session_by_chunks(
    session: &mut SessionState,
    model: &flm_model::Model,
    device: Option<&dyn ComputeDevice>,
    plan: &SessionCompactionPlan,
) -> Result<ContextShiftReport> {
    let target_discard = plan.target_discard_tokens();
    if target_discard == 0 {
        return Ok(ContextShiftReport {
            n_keep: plan.n_keep,
            actual_discard: 0,
            new_seq_len: session.step,
            transformer_layer_dispatches: 0,
        });
    }

    shift_session_context_window(session, model, device, plan.n_keep, target_discard, &[])
        .map_err(|err| flm_common::Error::Compute(err.to_string()))
}

const DEFAULT_FALLBACK_KEEP_TOKENS: usize = 0;

/// Compact an overflowing session in-place by chunks when `session.step + remaining_tokens_len > max_position_embeddings` (`L152.D.2`).
pub fn maybe_compact_overflowing_session(
    model: &flm_model::Model,
    session: &mut SessionState,
    session_id: &crate::types::SessionId,
    remaining_tokens_len: usize,
    boundary_indices: &[usize],
) {
    let max_ctx = model.config.max_position_embeddings;
    if max_ctx > 0
        && session.step > 0
        && session.step.saturating_add(remaining_tokens_len) > max_ctx
    {
        let overflow = session
            .step
            .saturating_add(remaining_tokens_len)
            .saturating_sub(max_ctx);
        let chunk_tokens = DEFAULT_COMPACTION_CHUNK_TOKENS;
        let discard_chunks = overflow.div_ceil(chunk_tokens).max(1);
        let first_boundary = match boundary_indices.first() {
            Some(&idx) => idx,
            None => DEFAULT_FALLBACK_KEEP_TOKENS,
        };
        let n_keep = first_boundary.min(session.step >> 1);
        let plan = SessionCompactionPlan::new(n_keep, discard_chunks, chunk_tokens);
        if let Err(err) =
            compact_session_by_chunks(session, model, Some(model.context.as_ref()), &plan)
        {
            tracing::debug!(
                error = %err,
                session_id = %session_id,
                "Context overflow chunk compaction fallback did not apply"
            );
        }
    }
}
