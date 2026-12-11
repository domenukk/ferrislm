//! Strongly-typed identifiers for streaming memory scheduling.

pub use flm_common::types::{ExpertId, LayerIdx, SlotId};

/// Conversion trait into [`ExpertId`] (`L83.A.8`).
pub trait IntoExpertId {
    /// Convert this value into an [`ExpertId`].
    #[must_use]
    fn into_expert_id(self) -> ExpertId;
}

impl IntoExpertId for ExpertId {
    #[inline]
    fn into_expert_id(self) -> ExpertId {
        self
    }
}

impl IntoExpertId for usize {
    #[inline]
    fn into_expert_id(self) -> ExpertId {
        ExpertId::new(self)
    }
}

impl IntoExpertId for &ExpertId {
    #[inline]
    fn into_expert_id(self) -> ExpertId {
        *self
    }
}

impl IntoExpertId for &usize {
    #[inline]
    fn into_expert_id(self) -> ExpertId {
        ExpertId::new(*self)
    }
}

/// Conversion trait into [`LayerIdx`] (`L83.A.8`).
pub trait IntoLayerIdx {
    /// Convert this value into a [`LayerIdx`].
    #[must_use]
    fn into_layer_idx(self) -> LayerIdx;
}

impl IntoLayerIdx for LayerIdx {
    #[inline]
    fn into_layer_idx(self) -> LayerIdx {
        self
    }
}

impl IntoLayerIdx for usize {
    #[inline]
    fn into_layer_idx(self) -> LayerIdx {
        LayerIdx::new(self)
    }
}

impl IntoLayerIdx for &LayerIdx {
    #[inline]
    fn into_layer_idx(self) -> LayerIdx {
        *self
    }
}

impl IntoLayerIdx for &usize {
    #[inline]
    fn into_layer_idx(self) -> LayerIdx {
        LayerIdx::new(*self)
    }
}
