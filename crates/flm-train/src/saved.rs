//! `SavedTensors` backed by [`flm_model::TrainingRetainedArena`] (`L74.C.1`, `L74.G.1`, `docs/design/training_and_quant.md` §4.2, §4.4, §5.4).

use flm_common::LayerIdx;
use flm_model::{ArenaPolicy, ERR_OUT_OF_BOUNDS, TrainingRetainedArena};

use crate::ops::SavedTensorId;

/// Error returned when a saved tensor index is out of bounds.
pub const ERR_SAVED_TENSOR_NOT_FOUND: &str = "saved tensor handle out of bounds";

/// Backing storage policy for [`SavedTensors`].
#[derive(Debug, Clone)]
pub enum SavedBackingStorage {
    /// Non-aliased per-layer retained activation storage backed by [`TrainingRetainedArena`] (`ArenaPolicy::TrainingRetained`).
    ///
    /// Every layer $l \in [0, L)$ owns a disjoint `[total_tokens * hidden_size]` slice so no
    /// subsequent layer ever overwrites an earlier layer's checkpointed input.
    Retained(TrainingRetainedArena),
}

/// Retained activation store for [`crate::Tape`] (`docs/design/training_and_quant.md` §4.2).
///
/// Stores one layer-boundary input tensor per recompute segment in [`TrainingRetainedArena`]
/// plus auxiliary per-node vectors (e.g. final-norm input or loss probabilities).
#[derive(Debug, Clone)]
pub struct SavedTensors {
    backing: SavedBackingStorage,
    auxiliary: Vec<Vec<f32>>,
}

impl SavedTensors {
    /// Create a [`SavedTensors`] store backed by a pre-allocated [`TrainingRetainedArena`].
    #[must_use]
    pub const fn from_retained_arena(arena: TrainingRetainedArena) -> Self {
        Self {
            backing: SavedBackingStorage::Retained(arena),
            auxiliary: Vec::new(),
        }
    }

    /// Allocate a [`SavedTensors`] store from an [`ArenaPolicy::TrainingRetained`] policy.
    ///
    /// # Errors
    /// Returns an error if `policy` is [`ArenaPolicy::DecodeAliased`] or violates its byte cap.
    pub fn from_policy(policy: ArenaPolicy) -> Result<Self, &'static str> {
        let arena = TrainingRetainedArena::allocate(policy)?;
        Ok(Self::from_retained_arena(arena))
    }

    /// Returns `true` if backed by a non-aliased [`TrainingRetainedArena`].
    #[must_use]
    pub const fn is_retained(&self) -> bool {
        matches!(self.backing, SavedBackingStorage::Retained(_))
    }

    /// Total activation bytes allocated in the underlying boundary + scratch storage.
    #[must_use]
    pub const fn total_backing_bytes(&self) -> u64 {
        match &self.backing {
            SavedBackingStorage::Retained(arena) => arena.total_bytes(),
        }
    }

    /// Total live auxiliary activation bytes held in `self.auxiliary`.
    #[must_use]
    pub fn auxiliary_bytes(&self) -> u64 {
        self.auxiliary
            .iter()
            .map(|v| (v.capacity() * size_of::<f32>()) as u64)
            .sum()
    }

    /// Save the checkpointed input hidden state `[total_tokens * hidden_size]` at the start of `layer_idx`.
    ///
    /// # Errors
    /// Returns [`ERR_OUT_OF_BOUNDS`] if `layer_idx` is out of range or `activations.len` does not match.
    pub fn save_layer_boundary(
        &mut self,
        layer_idx: LayerIdx,
        activations: &[f32],
    ) -> Result<(), &'static str> {
        match &mut self.backing {
            SavedBackingStorage::Retained(arena) => {
                let dst = arena
                    .layer_saved_hidden_mut(layer_idx.get())
                    .ok_or(ERR_OUT_OF_BOUNDS)?;
                if dst.len() != activations.len() {
                    return Err(ERR_OUT_OF_BOUNDS);
                }
                dst.copy_from_slice(activations);
                Ok(())
            }
        }
    }

    /// Retrieve the saved layer-boundary input `[total_tokens * hidden_size]` for `layer_idx`.
    ///
    /// # Errors
    /// Returns [`ERR_OUT_OF_BOUNDS`] if `layer_idx` exceeds `num_layers`.
    pub fn layer_boundary(&self, layer_idx: LayerIdx) -> Result<&[f32], &'static str> {
        match &self.backing {
            SavedBackingStorage::Retained(arena) => arena
                .layer_saved_hidden(layer_idx.get())
                .ok_or(ERR_OUT_OF_BOUNDS),
        }
    }

    /// Borrow the intra-segment recomputation scratch buffer (`[total_tokens * hidden_size]`).
    #[must_use]
    pub fn recompute_scratch_mut(&mut self) -> &mut [f32] {
        match &mut self.backing {
            SavedBackingStorage::Retained(arena) => arena.recompute_scratch_mut(),
        }
    }

    /// Store an auxiliary tensor (such as final-norm input or softmax probabilities) and return its [`SavedTensorId`].
    pub fn save_auxiliary(&mut self, values: Vec<f32>) -> SavedTensorId {
        let id = SavedTensorId::new(self.auxiliary.len());
        self.auxiliary.push(values);
        id
    }

    /// Retrieve an auxiliary tensor by [`SavedTensorId`].
    ///
    /// # Errors
    /// Returns [`ERR_SAVED_TENSOR_NOT_FOUND`] if `id` is out of bounds.
    pub fn auxiliary(&self, id: SavedTensorId) -> Result<&[f32], &'static str> {
        self.auxiliary
            .get(id.get())
            .map(Vec::as_slice)
            .ok_or(ERR_SAVED_TENSOR_NOT_FOUND)
    }

    /// Clear auxiliary saved vectors while preserving the pre-allocated backing arena capacity.
    pub fn clear_auxiliary(&mut self) {
        self.auxiliary.clear();
    }
}
