//! Single-submission forward recording that keeps every `MoE` layer's routing on the device
//! (`L164.D.3`).

use flm_common::LayerIdx;
use gpu_compute::CommandStream;

use super::{ForwardParams, RoutingHistorySink};
use crate::model::Model;

impl Model {
    /// [`Self::record_forward`], additionally copying every `MoE` layer's routed top-k ids into
    /// its row of `sink` inside the same command list (`L164.D.3`).
    ///
    /// # Errors
    /// Same as [`Self::record_forward`], plus [`flm_common::Error::InvalidShape`] if a layer's
    /// `top_k` exceeds `sink.row_stride` or its row exceeds the sink buffer.
    pub fn record_forward_with_routing_history(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        sink: RoutingHistorySink<'_>,
    ) -> flm_common::Result<()> {
        self.record_forward_into(cmd, params, Some(sink))
    }

    /// [`Self::record_layer`], additionally copying an `MoE` layer's routed top-k ids into its row
    /// of `sink` (`L164.D.3`).
    ///
    /// # Errors
    /// Same as [`Self::record_forward_with_routing_history`].
    pub fn record_layer_with_routing_history(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        sink: RoutingHistorySink<'_>,
    ) -> flm_common::Result<()> {
        self.record_layer_into(cmd, params, layer_idx, Some(sink))
    }
}
