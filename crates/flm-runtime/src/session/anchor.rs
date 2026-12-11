//! Message-boundary anchor checkpoint snapshots and prefix index candidate entries (`docs/design/serve.md` §16.4.7).

use flm_engine::SessionState;

use crate::{prefix_cache::PrefixHash, tiered_state::TieredSessionState, types::SessionId};

/// Checkpoint snapshot of recurrent and KV state at a message boundary (`docs/design/serve.md` §16.4.7).
#[derive(Debug, Clone)]
pub struct AnchorSnapshot {
    /// Rolling prefix hash of the checkpointed token prefix.
    pub prefix_hash: PrefixHash,
    /// Token history up to this message boundary.
    pub token_history: Vec<u32>,
    /// Tiered session state container for this checkpoint.
    pub tiered_state: TieredSessionState,
    /// GPU device anchor ring slot index if captured on GPU (`L153.B.1`).
    pub device_slot: Option<usize>,
    /// Logit vector recorded at this anchor boundary (`L153.B.1`).
    pub logits: Vec<f32>,
}

impl AnchorSnapshot {
    /// Create a new hot anchor checkpoint snapshot.
    #[must_use]
    pub fn new_hot(mut state: SessionState, last_logits: Vec<f32>) -> Self {
        if state.is_device_state_dirty()
            && state.model_state.has_device_allocation()
            && let Err(err) = state.model_state.sync_from_device(state.step)
        {
            tracing::warn!(error = %err, "Failed to sync device buffers to host for AnchorSnapshot");
        }
        state.detach_device_state();
        let prefix_hash = PrefixHash::from_tokens(&state.token_history);
        let token_history = state.token_history.clone();
        let logits = last_logits.clone();
        let tiered_state = TieredSessionState::new_hot(state, last_logits);
        Self {
            prefix_hash,
            token_history,
            tiered_state,
            device_slot: None,
            logits,
        }
    }

    /// Create a new device-resident anchor checkpoint snapshot in `DeviceAnchorRing` (`L153.B.1`).
    #[must_use]
    pub fn new_device(
        token_history: Vec<u32>,
        slot_idx: usize,
        last_logits: Vec<f32>,
        _state: &SessionState,
    ) -> Self {
        let prefix_hash = PrefixHash::from_tokens(&token_history);
        let tiered_state = TieredSessionState::Evicted {
            prefix_hash,
            history_len: token_history.len(),
        };
        Self {
            prefix_hash,
            token_history,
            tiered_state,
            device_slot: Some(slot_idx),
            logits: last_logits,
        }
    }

    /// Returns `true` if this anchor snapshot is resident in the GPU device anchor ring (`L153.B.1`).
    #[must_use]
    pub const fn is_device(&self) -> bool {
        self.device_slot.is_some()
    }

    /// Token length of the prefix covered by this anchor snapshot.
    #[must_use]
    pub const fn token_len(&self) -> usize {
        self.token_history.len()
    }
}

/// Entry representing a prefix index candidate pointing to session head or anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixIndexEntry {
    /// Target session identifier.
    pub session_id: SessionId,
    /// Content-addressed prefix hash of the anchor if this candidate is an anchor checkpoint.
    pub anchor_hash: Option<PrefixHash>,
}
