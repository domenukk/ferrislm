//! Gemma-4 per-layer-embedding (PLE) and shared-KV GPU recording entry points for [`GraphRecorder`] (`L172.B.1`).

use flm_common::LayerIdx;

use super::recorder::GraphRecorder;
use crate::model::{Gemma4ModelExt, Model};

/// Error when a Gemma-4 PLE layer is recorded before the session's decode input token is known.
const ERR_GEMMA4_TOKEN_UNSET: &str = "Gemma-4 per-layer-embedding recording requires \
     ModelState::decode_input_token to be set by the decode step";

impl GraphRecorder<'_, '_> {
    /// Token id of the session's current decode forward, used for the Gemma-4 PLE row lookup.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if the decode step did not set
    /// [`crate::model::ModelState::decode_input_token`].
    pub(in crate::model::record) fn gemma4_token_id(&self) -> flm_common::Result<u32> {
        self.params
            .state
            .decode_input_token
            .ok_or_else(|| flm_common::Error::InvalidArgument(ERR_GEMMA4_TOKEN_UNSET.to_owned()))
    }

    /// Record a standalone Gemma-4 decoder layer onto `self.cmd` purely on GPU (`L172.B.1`).
    pub(super) fn record_gemma4_layer_ext(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        self.record_gemma4_layer_gpu(model, ext, layer_idx, false)
    }

    /// Record one Gemma-4 decoder layer within a multi-layer pass onto `self.cmd` purely on GPU (`L172.B.1`).
    pub(super) fn record_gemma4_layer_ext_with_ple(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        layer_idx: LayerIdx,
        ple_prepared_in_pass: bool,
    ) -> flm_common::Result<()> {
        self.record_gemma4_layer_gpu(model, ext, layer_idx, ple_prepared_in_pass)
    }
}
