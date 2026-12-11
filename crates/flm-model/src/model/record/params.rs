//! Parameters and bindings for GPU decode recording.

use flm_common::ExpertBundleLayout;
use flm_ops::registry::KernelRegistry;
use gpu_compute::{Binding, TypedBuffer};

use crate::model::{
    DecodeProfiler, ModelState, graph_weights::GraphWeights, record::ScratchRegionPool,
};

/// Everything [`crate::model::Model::record_forward`] needs besides the model itself.
///
/// A parameter struct rather than a long argument list: the graph binds a dozen related
/// resources and their pairing is what has to stay correct (AGENTS §7, golden rule 12).
pub struct ForwardParams<'a> {
    /// Compiled kernels.
    pub kernels: &'a KernelRegistry,
    /// Device-resident weights, uploaded once by [`GraphWeights::upload`].
    pub weights: &'a GraphWeights,
    /// Per-layer attention state: MLA latent cache or KDA conv/recurrent buffers.
    pub state: &'a ModelState,
    /// Residual stream `h`, holding the current token's hidden state on entry.
    pub h_buf: &'a dyn Binding,
    /// Activation arena, sub-allocated for every intermediate.
    pub arena: &'a TypedBuffer<u32>,
    /// Stand-in for [`Self::arena`] on backends that forbid aliased storage bindings.
    ///
    /// Mandatory whenever `requires_disjoint_rw_storage_buffers` on [`gpu_compute::DeviceCaps`]
    /// is true, and ignored otherwise. It must outlive the individual recording passes so
    /// that activations survive from one pass to the next, exactly as sub-regions of
    /// [`Self::arena`] do.
    pub region_pool: Option<&'a ScratchRegionPool>,
    /// Destination for the vocabulary logits of this token.
    pub out_logits: &'a dyn Binding,
    /// Post-layer hidden clip bound (alpha), if enabled.
    pub hidden_clip: Option<f32>,
    /// Optional GPU device atomic counter for Trap T1 NaN/clip events.
    pub clip_counter_buf: Option<&'a dyn Binding>,
    /// Optional single-token greedy argmax result buffer (Trap T11 / L13.45).
    pub out_token_id: Option<&'a dyn Binding>,
    /// Optional streaming slot pool arena and indirection table.
    pub slot_pool: Option<SlotPoolBinding<'a>>,
    /// Optional decode profiler for recording GPU timestamp query spans.
    pub profiler: Option<&'a DecodeProfiler>,
    /// Optional GPU tensor tap registry for intermediate tensor capture (I2 / L13.55).
    pub taps: Option<&'a crate::model::tap::TensorTapRegistry>,
}

/// Device buffer receiving each `MoE` layer's routed top-k expert ids at row
/// `layer_idx * row_stride` while the decode graph is recorded (`L164.D.3`).
///
/// Lets a single-submission forward keep every layer's routing on the device, instead of only
/// the last layer's surviving in the shared router scratch.
#[derive(Clone, Copy)]
pub struct RoutingHistorySink<'a> {
    /// `u32` buffer of at least `num_layers * row_stride` elements.
    pub buffer: &'a dyn Binding,
    /// Elements per row; every `MoE` layer's `top_k` must fit in it.
    pub row_stride: usize,
}

impl std::fmt::Debug for RoutingHistorySink<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoutingHistorySink")
            .field("buffer_bytes", &self.buffer.size_bytes())
            .field("row_stride", &self.row_stride)
            .finish()
    }
}

/// Streaming slot pool parameters and arena binding.
/// Single chunk descriptor within a multi-chunk slot pool binding.
#[derive(Clone, Copy, Debug)]
pub struct SlotChunkBinding<'a> {
    /// Index of the chunk buffer (`0..num_chunks`).
    pub chunk_idx: usize,
    /// Backing buffer slice for this chunk.
    pub arena: &'a dyn Binding,
    /// Global slot index where this chunk begins.
    pub window_base_slot: u32,
    /// Number of contiguous slots covered by this chunk.
    pub window_slot_count: u32,
}

/// Streaming slot pool parameters and arena binding.
#[derive(Clone, Copy)]
pub struct SlotPoolBinding<'a> {
    /// Backing buffer slice for the arena *window* bound for this dispatch.
    pub arena: &'a dyn Binding,
    /// Per-layer slot indirection table: for layer `l`, maps expert ID `0..128` to `SlotId` `0..num_slots` (or overflow slot).
    pub indirection: &'a dyn Binding,
    /// Stride in 32-bit words between adjacent slots in the arena.
    pub slot_stride_words: u32,
    /// Total number of slots (assignable + overflow) in the full arena.
    pub total_slots: u32,
    /// Byte layout of the packed expert bundle occupying one slot.
    pub bundle: ExpertBundleLayout,
    /// Global slot index where the bound window begins.
    pub window_base_slot: u32,
    /// Number of contiguous slots covered by this window.
    pub window_slot_count: u32,
    /// Optional chunk bindings when multi-chunk slot pool is active.
    pub chunks: &'a [SlotChunkBinding<'a>],
}

impl<'a> SlotPoolBinding<'a> {
    /// Derive a single-chunk binding for the specified chunk.
    #[must_use]
    pub fn for_chunk(&self, chunk: &SlotChunkBinding<'a>) -> Self {
        Self {
            arena: chunk.arena,
            indirection: self.indirection,
            slot_stride_words: self.slot_stride_words,
            total_slots: self.total_slots,
            bundle: self.bundle,
            window_base_slot: chunk.window_base_slot,
            window_slot_count: chunk.window_slot_count,
            chunks: &[],
        }
    }
}

impl std::fmt::Debug for SlotPoolBinding<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotPoolBinding")
            .field("arena_bytes", &self.arena.size_bytes())
            .field("indirection_bytes", &self.indirection.size_bytes())
            .field("slot_stride_words", &self.slot_stride_words)
            .field("total_slots", &self.total_slots)
            .field("bundle", &self.bundle)
            .field("window_base_slot", &self.window_base_slot)
            .field("window_slot_count", &self.window_slot_count)
            .field("num_chunks", &self.chunks.len())
            .finish()
    }
}

impl std::fmt::Debug for ForwardParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardParams")
            .field("layers", &self.weights.layer_count())
            .field("arena_bytes", &self.arena.size_bytes())
            .field("h_bytes", &self.h_buf.size_bytes())
            .field("logits_bytes", &self.out_logits.size_bytes())
            .field("hidden_clip", &self.hidden_clip)
            .finish_non_exhaustive()
    }
}

/// Input and output of one block (attention or MLP) within a layer.
pub(super) struct BlockIo<'a> {
    /// Normalised activation the block reads.
    pub(super) in_x: &'a dyn Binding,
    /// Buffer the block writes, added onto the residual stream afterwards.
    pub(super) out_y: &'a dyn Binding,
}

impl std::fmt::Debug for BlockIo<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockIo")
            .field("in_x_bytes", &self.in_x.size_bytes())
            .field("out_y_bytes", &self.out_y.size_bytes())
            .finish()
    }
}
