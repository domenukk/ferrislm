//! The per-layer activation slots every layer-recording entry point carves first.

use gpu_compute::TypedBuffer;

use super::{arena::ScratchArena, types::ScratchRegion};

/// The four `hidden`-sized activation slots at the head of every layer's scratch layout.
///
/// Every entry point that records a layer or part of one — `record_layer`,
/// `record_layer_router`, `record_layer_moe_finish` — allocates this struct first, directly
/// after [`ScratchArena::reset`], so the slots land at the same offsets whichever entry point is
/// recording. That shared layout is what makes the split `MoE` path work: `record_layer_router`
/// writes the post-attention norm into `m_in` and returns; the host reads the router output
/// back; `record_layer_moe_finish` then runs on a fresh recorder whose `m_in` is the very same
/// arena bytes, so the shared expert and the routed experts read the normalised activation
/// without re-dispatching the norm. The invariant lives here, not in the callers' allocation
/// order.
///
/// Slot order (each `hidden` words, arena-aligned):
/// 1. `normed`: pre-attention `RMSNorm` output ([`ScratchRegion::Normalized`]);
/// 2. `attn_out`: attention block output before the residual add
///    ([`ScratchRegion::AttentionOut`]);
/// 3. `m_in`: post-attention `RMSNorm` output the MLP block reads
///    ([`ScratchRegion::Normalized`]);
/// 4. `mlp_out`: MLP block output before the residual add ([`ScratchRegion::MlpOut`]).
///
/// Sites that need only some slots still allocate all four.
pub(super) struct LayerScratch {
    /// Pre-attention `RMSNorm` output; the attention block's input.
    pub(super) normed: TypedBuffer<u32>,
    /// Attention block output before the residual add.
    pub(super) attn_out: TypedBuffer<u32>,
    /// Post-attention `RMSNorm` output; the MLP block's (and the router's) input.
    pub(super) m_in: TypedBuffer<u32>,
    /// MLP block output before the residual add.
    pub(super) mlp_out: TypedBuffer<u32>,
}

impl LayerScratch {
    /// Carve the four slots, in layout order, out of `arena`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `hidden` is zero or the arena cannot hold the four slots.
    pub(super) fn alloc(arena: &mut ScratchArena<'_>, hidden: usize) -> flm_common::Result<Self> {
        Ok(Self {
            normed: arena.alloc(ScratchRegion::Normalized, hidden)?,
            attn_out: arena.alloc(ScratchRegion::AttentionOut, hidden)?,
            m_in: arena.alloc(ScratchRegion::Normalized, hidden)?,
            mlp_out: arena.alloc(ScratchRegion::MlpOut, hidden)?,
        })
    }
}
