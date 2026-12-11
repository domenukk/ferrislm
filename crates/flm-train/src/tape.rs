//! Autograd [`Tape`], [`Node`], and [`RecomputeSegment`] (`docs/design/training_and_quant.md` §4.2).

use flm_common::LayerIdx;

use crate::{
    ops::{Op, SavedTensorId},
    saved::SavedTensors,
};

/// Single forward operation node recorded on the [`Tape`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Monotonic node index within the tape.
    pub node_idx: usize,
    /// Optional index of the [`RecomputeSegment`] owning this node (`None` for embedding / final head).
    pub segment_idx: Option<usize>,
    /// Optional decoder layer index (`None` for non-layer ops).
    pub layer_idx: Option<LayerIdx>,
    /// Closed operation descriptor.
    pub op: Op,
    /// Auxiliary saved tensor handles consumed by this node's backward pass.
    pub saved_inputs: Vec<SavedTensorId>,
}

/// Layer-boundary recomputation segment (`docs/design/training_and_quant.md` §4.2).
///
/// Marks a decoder layer checkpoint: during backward traversal, the segment's input
/// (`SavedTensors::layer_boundary(layer_idx)`) is replayed through the layer's forward
/// operations into the 2-layer recomputation scratch before running the layer's backward ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecomputeSegment {
    /// Zero-based segment index in the tape.
    pub segment_idx: usize,
    /// Decoder layer index associated with this segment.
    pub layer_idx: LayerIdx,
    /// Inclusive start node index in [`Tape::nodes`].
    pub start_node_idx: usize,
    /// Exclusive end node index in [`Tape::nodes`].
    pub end_node_idx: usize,
}

impl RecomputeSegment {
    /// Number of recorded forward nodes inside this recompute segment.
    #[must_use]
    pub const fn num_nodes(&self) -> usize {
        self.end_node_idx.saturating_sub(self.start_node_idx)
    }
}

/// Summary of a backward traversal over the [`Tape`], including earliest-adapter truncation (`docs/design/training_and_quant.md` §4.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackwardExecutionReport {
    /// Total layer recompute segments recorded during the forward pass.
    pub total_segments: usize,
    /// Number of layer segments whose backward pass was executed (`layer >= lowest_trainable_layer`).
    pub executed_segments: usize,
    /// Number of frozen lower segments skipped due to `lowest_trainable_layer` truncation.
    pub truncated_segments_skipped: usize,
    /// Ordered list of decoder layers replayed and differentiated during backward (top-to-bottom).
    pub recomputed_layers: Vec<LayerIdx>,
    /// Total backward node operations executed.
    pub executed_node_count: usize,
}

/// Autograd execution tape pairing recorded [`Node`]s, [`RecomputeSegment`]s, and [`SavedTensors`] (`docs/design/training_and_quant.md` §4.2).
#[derive(Debug, Clone)]
pub struct Tape {
    nodes: Vec<Node>,
    segments: Vec<RecomputeSegment>,
    saved: SavedTensors,
    lowest_trainable_layer: LayerIdx,
    open_segment: Option<usize>,
}

impl Tape {
    /// Construct a new [`Tape`] backed by `saved` that truncates backward propagation below `lowest_trainable_layer`.
    #[must_use]
    pub const fn new(saved: SavedTensors, lowest_trainable_layer: LayerIdx) -> Self {
        Self {
            nodes: Vec::new(),
            segments: Vec::new(),
            saved,
            lowest_trainable_layer,
            open_segment: None,
        }
    }

    /// Reset recorded nodes, segments, and auxiliary tensors for a new step while reusing the backing [`SavedTensors`] arena.
    pub fn reset_step(&mut self) {
        self.nodes.clear();
        self.segments.clear();
        self.saved.clear_auxiliary();
        self.open_segment = None;
    }

    /// Return the lowest trainable decoder layer index (`docs/design/training_and_quant.md` §4.2).
    #[must_use]
    pub const fn lowest_trainable_layer(&self) -> LayerIdx {
        self.lowest_trainable_layer
    }

    /// Update the lowest trainable decoder layer index.
    pub const fn set_lowest_trainable_layer(&mut self, lowest_trainable_layer: LayerIdx) {
        self.lowest_trainable_layer = lowest_trainable_layer;
    }

    /// Borrow the recorded [`Node`] list.
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Borrow the recorded [`RecomputeSegment`] list.
    #[must_use]
    pub fn segments(&self) -> &[RecomputeSegment] {
        &self.segments
    }

    /// Borrow the underlying [`SavedTensors`] store.
    #[must_use]
    pub const fn saved(&self) -> &SavedTensors {
        &self.saved
    }

    /// Mutably borrow the underlying [`SavedTensors`] store.
    pub const fn saved_mut(&mut self) -> &mut SavedTensors {
        &mut self.saved
    }

    /// Open a new layer-boundary [`RecomputeSegment`] for `layer_idx` and checkpoint `boundary_input` into [`SavedTensors`].
    ///
    /// # Errors
    /// Returns an error if `layer_idx` or `boundary_input.len` is out of bounds for the backing arena.
    pub fn begin_layer_segment(
        &mut self,
        layer_idx: LayerIdx,
        boundary_input: &[f32],
    ) -> Result<usize, &'static str> {
        self.end_layer_segment();
        self.saved.save_layer_boundary(layer_idx, boundary_input)?;
        let segment_idx = self.segments.len();
        let start_node_idx = self.nodes.len();
        self.segments.push(RecomputeSegment {
            segment_idx,
            layer_idx,
            start_node_idx,
            end_node_idx: start_node_idx,
        });
        self.open_segment = Some(segment_idx);
        Ok(segment_idx)
    }

    /// Close the currently open [`RecomputeSegment`], if any.
    pub fn end_layer_segment(&mut self) {
        if let Some(seg_idx) = self.open_segment.take()
            && let Some(seg) = self.segments.get_mut(seg_idx)
        {
            seg.end_node_idx = self.nodes.len();
        }
    }

    /// Record a forward [`Op`] on the tape and return its monotonic `node_idx`.
    pub fn record_op(&mut self, op: Op, saved_inputs: Vec<SavedTensorId>) -> usize {
        let node_idx = self.nodes.len();
        let segment_idx = self.open_segment;
        let layer_idx = op.layer_idx().or_else(|| {
            segment_idx
                .and_then(|idx| self.segments.get(idx))
                .map(|seg| seg.layer_idx)
        });
        self.nodes.push(Node {
            node_idx,
            segment_idx,
            layer_idx,
            op,
            saved_inputs,
        });
        if let Some(seg_idx) = segment_idx
            && let Some(seg) = self.segments.get_mut(seg_idx)
        {
            seg.end_node_idx = self.nodes.len();
        }
        node_idx
    }

    /// Compute the backward execution plan in reverse topological order, truncating at [`Self::lowest_trainable_layer`].
    #[must_use]
    pub fn plan_backward_traversal(&self) -> BackwardExecutionReport {
        let total_segments = self.segments.len();
        let mut executed_segments = 0usize;
        let mut truncated_segments_skipped = 0usize;
        let mut recomputed_layers = Vec::with_capacity(total_segments);
        let mut executed_node_count = 0usize;
        let min_layer = self.lowest_trainable_layer.get();
        let post_head_start = self.segments.last().map_or(0, |s| s.end_node_idx);
        let pre_segment_end = self.segments.first().map_or(0, |s| s.start_node_idx);

        for node in self.nodes.iter().rev() {
            if node.segment_idx.is_some() {
                continue;
            }
            let should_execute = if node.node_idx >= post_head_start {
                true
            } else if node.node_idx < pre_segment_end {
                min_layer == 0
            } else {
                self.segments
                    .iter()
                    .find(|s| s.start_node_idx > node.node_idx)
                    .or_else(|| {
                        self.segments
                            .iter()
                            .rev()
                            .find(|s| s.end_node_idx <= node.node_idx)
                    })
                    .is_some_and(|s| s.layer_idx.get() >= min_layer)
            };
            if should_execute {
                executed_node_count += 1;
            }
        }

        for seg in self.segments.iter().rev() {
            if seg.layer_idx.get() >= min_layer {
                executed_segments += 1;
                recomputed_layers.push(seg.layer_idx);
                executed_node_count += seg.num_nodes();
            } else {
                truncated_segments_skipped += 1;
            }
        }

        BackwardExecutionReport {
            total_segments,
            executed_segments,
            truncated_segments_skipped,
            recomputed_layers,
            executed_node_count,
        }
    }
}
