#![forbid(unsafe_code)]
//! Tiered session state lifecycle management (`docs/design/serve.md` §16.4.4, `L176.C.1`).
//!
//! Implements the Hot -> Warm (bf16, 9 MiB) -> Cold (disk spill, content-addressed) -> Evicted
//! state tiering ladder.
//!
//! ### Tier Characteristics
//! - **Hot**: In-memory f32 state (18 MiB KDA + 1.265 MiB conv state + MLA cache). Zero cost to resume.
//! - **Warm**: In-memory bf16 state (9 MiB KDA recurrent state converted with SIMD `f32_slice_to_bf16`).
//!   One host memory copy to resume.
//! - **Cold**: Spilled to temporary content-addressed storage on disk. One disk read to resume.
//! - **Evicted**: In-memory state and disk file dropped, prefix hash preserved for re-prefill.

mod cold_spill;
mod cold_spill_codec;
mod warm_payload;

use std::{path::PathBuf, sync::Arc};

pub use cold_spill::*;
pub use cold_spill_codec::{
    COLD_SPILL_ALIGNMENT_BYTES, COLD_SPILL_BINARY_MAGIC, ColdSpillBinaryHeader,
    ColdSpillDirectoryHeader, ColdSpillSliceRecord, MmapColdSpillView, ZeroCopyFp8AnchorView,
    ZeroCopyKdaLayerView,
};
use flm_engine::{Engine, SessionState};
use flm_model::model::LayerState;
pub use warm_payload::{
    WarmGqaLayer, WarmKdaLayer, WarmMlaLayer, WarmStatePayload, reconstruct_mla_layer_cow,
};

use crate::{
    config::{ESTIMATED_SESSION_STATE_BYTES, ESTIMATED_WARM_STATE_BYTES},
    error::RuntimeError,
    prefix_cache::PrefixHash,
    types::{SessionId, SessionTier},
};

/// Metrics recorded when forking or taking a session state (`L83.B.2`, `L158.B.1`, `L180.F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ForkCowMetrics {
    /// Number of MLA KV latent page buffers deep-copied (`0` when `Arc::ptr_eq` shared or taken).
    pub mla_page_deep_copies: usize,
    /// Number of GQA KV page buffers deep-copied (`0` when `Arc::ptr_eq` shared or taken).
    pub gqa_page_deep_copies: usize,
    /// Number of KDA recurrent/conv state clones (`0` on single-owner `take_hot_state`, `1` per layer on multi-branch fork).
    pub kda_state_clones: usize,
}

impl ForkCowMetrics {
    /// Measures actual MLA/GQA page deep copies (`!Arc::ptr_eq`) and KDA state clones (`!std::ptr::eq`)
    /// between a source and forked [`WarmStatePayload`] (`L158.B.1`, `L180.F`).
    #[must_use]
    pub fn from_warm_fork(source: &WarmStatePayload, forked: &WarmStatePayload) -> Self {
        let mla_page_deep_copies = source
            .mla_layers
            .iter()
            .zip(forked.mla_layers.iter())
            .map(|(src_layer, dst_layer)| {
                src_layer
                    .pages
                    .iter()
                    .zip(dst_layer.pages.iter())
                    .filter(|(sp, dp)| !Arc::ptr_eq(sp, dp))
                    .count()
            })
            .sum();
        let gqa_page_deep_copies = source
            .gqa_layers
            .iter()
            .zip(forked.gqa_layers.iter())
            .map(|(src_gqa, dst_gqa)| {
                let k_copied = usize::from(
                    (!src_gqa.k.is_empty() || !dst_gqa.k.is_empty())
                        && !std::ptr::eq(src_gqa.k.as_ptr(), dst_gqa.k.as_ptr()),
                );
                let v_copied = usize::from(
                    (!src_gqa.v.is_empty() || !dst_gqa.v.is_empty())
                        && !std::ptr::eq(src_gqa.v.as_ptr(), dst_gqa.v.as_ptr()),
                );
                k_copied + v_copied
            })
            .sum();
        let kda_state_clones = source
            .kda_layers
            .iter()
            .zip(forked.kda_layers.iter())
            .filter(|(src_kda, dst_kda)| {
                if !src_kda.ssm.is_empty() || !dst_kda.ssm.is_empty() {
                    !std::ptr::eq(src_kda.ssm.as_ptr(), dst_kda.ssm.as_ptr())
                } else if let (Some(src_anchor), Some(dst_anchor)) =
                    (&src_kda.fp8_anchor, &dst_kda.fp8_anchor)
                    && (!src_anchor.fp8_data.is_empty() || !dst_anchor.fp8_data.is_empty())
                {
                    !std::ptr::eq(src_anchor.fp8_data.as_ptr(), dst_anchor.fp8_data.as_ptr())
                } else {
                    (!src_kda.conv_q.is_empty() || !dst_kda.conv_q.is_empty())
                        && !std::ptr::eq(src_kda.conv_q.as_ptr(), dst_kda.conv_q.as_ptr())
                }
            })
            .count();
        Self {
            mla_page_deep_copies,
            gqa_page_deep_copies,
            kda_state_clones,
        }
    }

    /// Measures actual MLA/GQA page deep copies (`!Arc::ptr_eq` + flat sealed allocations) and KDA state clones
    /// between a source and forked [`SessionState`] (`L158.B.1`, `L180.F`).
    #[must_use]
    pub fn from_session_state_fork(source: &SessionState, forked: &SessionState) -> Self {
        let mut mla_page_deep_copies = 0_usize;
        let mut gqa_page_deep_copies = 0_usize;
        let mut kda_state_clones = 0_usize;
        for (src_layer, dst_layer) in source
            .model_state
            .layers
            .iter()
            .zip(forked.model_state.layers.iter())
        {
            match (src_layer, dst_layer) {
                (LayerState::Mla(src_mla), LayerState::Mla(dst_mla))
                    if !std::ptr::eq(src_mla, dst_mla) =>
                {
                    let unshared_pages = src_mla
                        .prefix_pages()
                        .iter()
                        .zip(dst_mla.prefix_pages().iter())
                        .filter(|(sp, dp)| !Arc::ptr_eq(sp, dp))
                        .count();
                    mla_page_deep_copies = mla_page_deep_copies
                        .saturating_add(unshared_pages)
                        .saturating_add(dst_mla.host_sealed_entry_float_allocations());
                }
                (LayerState::Gqa(src_gqa), LayerState::Gqa(dst_gqa))
                    if !std::ptr::eq(src_gqa, dst_gqa) =>
                {
                    let (key_pages, val_pages, _, _) = src_gqa.effective_cow_pages();
                    let unshared_k = key_pages
                        .iter()
                        .zip(dst_gqa.prefix_k_pages().iter())
                        .filter(|(sp, dp)| !Arc::ptr_eq(sp, dp))
                        .count();
                    let unshared_v = val_pages
                        .iter()
                        .zip(dst_gqa.prefix_v_pages().iter())
                        .filter(|(sp, dp)| !Arc::ptr_eq(sp, dp))
                        .count();
                    let missing_sealed =
                        if !key_pages.is_empty() && dst_gqa.prefix_k_pages().is_empty() {
                            key_pages.len() + val_pages.len()
                        } else {
                            0
                        };
                    gqa_page_deep_copies = gqa_page_deep_copies
                        .saturating_add(unshared_k)
                        .saturating_add(unshared_v)
                        .saturating_add(missing_sealed)
                        .saturating_add(dst_gqa.host_sealed_flat_page_copies());
                }
                (
                    LayerState::Kda {
                        conv_q: src_q,
                        ssm: src_ssm,
                        ..
                    },
                    LayerState::Kda {
                        conv_q: dst_q,
                        ssm: dst_ssm,
                        ..
                    },
                ) => {
                    let ssm_cloned = (!src_ssm.state.is_empty() || !dst_ssm.state.is_empty())
                        && !std::ptr::eq(src_ssm.state.as_ptr(), dst_ssm.state.as_ptr());
                    let conv_cloned = src_ssm.state.is_empty()
                        && dst_ssm.state.is_empty()
                        && (!src_q.buffer.is_empty() || !dst_q.buffer.is_empty())
                        && !std::ptr::eq(src_q.buffer.as_ptr(), dst_q.buffer.as_ptr());
                    if ssm_cloned || conv_cloned {
                        kda_state_clones = kda_state_clones.saturating_add(1);
                    }
                }
                _ => {}
            }
        }
        Self {
            mla_page_deep_copies,
            gqa_page_deep_copies,
            kda_state_clones,
        }
    }
}

/// Serde helper for `Arc<[f32]>`.
pub mod arc_f32_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    /// Serialize an `Arc<[f32]>`.
    /// # Errors
    /// Returns `S::Error` on failure.
    pub fn serialize<S: Serializer>(arc: &Arc<[f32]>, s: S) -> Result<S::Ok, S::Error> {
        arc.to_vec().serialize(s)
    }
    /// Deserialize an `Arc<[f32]>`.
    /// # Errors
    /// Returns `D::Error` on failure.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<[f32]>, D::Error> {
        Ok(Arc::from(Vec::<f32>::deserialize(d)?.into_boxed_slice()))
    }
}

/// Serde helper for `Vec<Arc<[f32]>>`.
pub mod arc_f32_vec_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    /// Serialize a slice of `Arc<[f32]>`.
    /// # Errors
    /// Returns `S::Error` on failure.
    pub fn serialize<S: Serializer>(arcs: &[Arc<[f32]>], s: S) -> Result<S::Ok, S::Error> {
        let vecs: Vec<Vec<f32>> = arcs.iter().map(|a| a.to_vec()).collect();
        vecs.serialize(s)
    }
    /// Deserialize a `Vec<Arc<[f32]>>`.
    /// # Errors
    /// Returns `D::Error` on failure.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Arc<[f32]>>, D::Error> {
        Ok(Vec::<Vec<f32>>::deserialize(d)?
            .into_iter()
            .map(|v| Arc::from(v.into_boxed_slice()))
            .collect())
    }
}

/// Tiered state container managing transitions across Hot, Warm, Cold, and Evicted tiers.
#[derive(Debug, Clone)]
pub enum TieredSessionState {
    /// Hot tier: full f32 precision in device/host memory.
    Hot {
        /// Active session state.
        state: Box<SessionState>,
        /// Most recent logit predictions.
        last_logits: Vec<f32>,
        /// Optional binding to `(SessionId, Arc<Mutex<RadixKvCache>>)` so demotion automatically
        /// evicts the corresponding hot `Arc<SessionState>` handle in `RadixKvCache` (`L113.C.1`).
        radix_binding: Option<(
            SessionId,
            Arc<std::sync::Mutex<crate::prefix_cache::RadixKvCache>>,
        )>,
    },
    /// Warm tier: bf16 precision in host RAM.
    Warm {
        /// In-memory warm payload.
        payload: Box<WarmStatePayload>,
    },
    /// Cold tier: spilled to disk.
    Cold {
        /// Path to the spilled content-addressed file on disk.
        spill_path: PathBuf,
        /// Copy of generated token history for prefix matching.
        token_history: Vec<u32>,
        /// Content-addressed prefix hash.
        prefix_hash: PrefixHash,
        /// Bytes written to disk.
        bytes_on_disk: usize,
    },
    /// Evicted tier: state dropped, prefix hash preserved for re-prefill.
    Evicted {
        /// Retained rolling prefix hash for re-prefill.
        prefix_hash: PrefixHash,
        /// Number of tokens in history before eviction.
        history_len: usize,
    },
}

impl TieredSessionState {
    /// Reference to hot session state and logits if in the Hot tier.
    #[must_use]
    pub fn hot_state(&self) -> Option<(&SessionState, &[f32])> {
        match self {
            Self::Hot {
                state, last_logits, ..
            } => Some((state.as_ref(), last_logits.as_slice())),
            _ => None,
        }
    }

    /// Create a new Hot tiered session state.
    #[must_use]
    pub fn new_hot(state: SessionState, last_logits: Vec<f32>) -> Self {
        Self::Hot {
            state: Box::new(state),
            last_logits,
            radix_binding: None,
        }
    }

    /// Attach a [`crate::prefix_cache::RadixKvCache`] handle so demoting this `TieredSessionState`
    /// (`Hot -> Warm -> Cold -> Evicted`) automatically releases any pinned hot `Arc<SessionState>`
    /// snapshot in `RadixKvCache` (`L113.C.1`).
    #[must_use]
    pub fn with_radix_cache(
        mut self,
        session_id: SessionId,
        radix_cache: Arc<std::sync::Mutex<crate::prefix_cache::RadixKvCache>>,
    ) -> Self {
        if let Self::Hot {
            ref mut radix_binding,
            ..
        } = self
        {
            *radix_binding = Some((session_id, radix_cache));
        }
        self
    }

    /// Query the current lifecycle tier.
    #[must_use]
    pub const fn tier(&self) -> SessionTier {
        match self {
            Self::Hot { .. } => SessionTier::Hot,
            Self::Warm { .. } => SessionTier::Warm,
            Self::Cold { .. } => SessionTier::Cold,
            Self::Evicted { .. } => SessionTier::Evicted,
        }
    }

    /// Estimate memory footprint occupied in host RAM (in bytes).
    #[must_use]
    pub const fn estimated_memory_bytes(&self) -> usize {
        match self {
            Self::Hot { .. } => ESTIMATED_SESSION_STATE_BYTES,
            Self::Warm { .. } => ESTIMATED_WARM_STATE_BYTES,
            Self::Cold { .. } | Self::Evicted { .. } => size_of::<Self>(),
        }
    }

    /// Access token history slice if available without disk I/O.
    #[must_use]
    pub fn token_history(&self) -> &[u32] {
        match self {
            Self::Hot { state, .. } => &state.token_history,
            Self::Warm { payload } => &payload.token_history,
            Self::Cold { token_history, .. } => token_history,
            Self::Evicted { .. } => &[],
        }
    }

    /// History length in tokens across all tiers.
    #[must_use]
    pub fn history_len(&self) -> usize {
        match self {
            Self::Hot { state, .. } => state.token_history.len(),
            Self::Warm { payload } => payload.token_history.len(),
            Self::Cold { token_history, .. } => token_history.len(),
            Self::Evicted { history_len, .. } => *history_len,
        }
    }

    /// Demote session state to `Warm` tier (`bf16`) and release any bound hot `SessionState` in `RadixKvCache` (`L113.C.1`).
    pub fn demote_to_warm(&mut self) {
        if let Self::Hot {
            state,
            last_logits,
            radix_binding,
        } = self
        {
            if let Some((session_id, radix_arc)) = radix_binding.take()
                && let Ok(mut guard) = radix_arc.lock()
            {
                let freed = guard.release_hot_snapshots_for_session(&session_id);
                tracing::trace!(session_id = %session_id, freed_radix_bytes = freed, "Released bound hot radix snapshots on warm demotion");
            }
            if let Err(err) = state.sync_device_to_host_if_dirty() {
                tracing::warn!(error = %err, "Failed to sync device buffers to host before warm demotion");
                state.device_state_dirty = flm_engine::state::DeviceSyncState::Clean;
            }
            let payload = WarmStatePayload::from_hot(state, last_logits);
            *self = Self::Warm {
                payload: Box::new(payload),
            };
        }
    }

    /// Demote session state to `Warm` tier and compress KDA recurrent state into `4.50 MiB` `Fp8E4m3Anchor`s (`L103.G.1`).
    pub fn demote_to_warm_fp8_anchor(&mut self) {
        self.demote_to_warm();
        if let Self::Warm { payload } = self {
            for layer in &mut payload.kda_layers {
                layer.compress_to_fp8_anchor();
            }
        }
    }

    /// Demote session state to `Cold` tier (disk spill) and release any bound hot `SessionState` in `RadixKvCache` (`L113.C.1`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if writing to disk fails.
    pub fn demote_to_cold(
        &mut self,
        spill_store: &ColdSpillStore,
        session_id: &SessionId,
        prefix_hash: PrefixHash,
    ) -> Result<(), RuntimeError> {
        match self {
            Self::Hot {
                state,
                last_logits,
                radix_binding,
            } => {
                if let Some((bound_id, radix_arc)) = radix_binding.take()
                    && let Ok(mut guard) = radix_arc.lock()
                {
                    let freed = guard.release_hot_snapshots_for_session(&bound_id);
                    tracing::trace!(session_id = %bound_id, freed_radix_bytes = freed, "Released bound hot radix snapshots on cold demotion");
                }
                if let Err(err) = state.sync_device_to_host_if_dirty() {
                    tracing::warn!(error = %err, "Failed to sync device buffers to host before cold demotion");
                    state.device_state_dirty = flm_engine::state::DeviceSyncState::Clean;
                }
                let payload = WarmStatePayload::from_hot(state, last_logits);
                let (path, bytes) = spill_store.spill(session_id, prefix_hash.get(), &payload)?;
                let history = payload.token_history;
                *self = Self::Cold {
                    spill_path: path,
                    token_history: history,
                    prefix_hash,
                    bytes_on_disk: bytes,
                };
                Ok(())
            }
            Self::Warm { payload } => {
                let (path, bytes) = spill_store.spill(session_id, prefix_hash.get(), payload)?;
                let history = std::mem::take(&mut payload.token_history);
                *self = Self::Cold {
                    spill_path: path,
                    token_history: history,
                    prefix_hash,
                    bytes_on_disk: bytes,
                };
                Ok(())
            }
            Self::Cold { .. } | Self::Evicted { .. } => Ok(()),
        }
    }

    /// Spill session state directly to `Cold` tier on disk (`L83.G.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if writing to disk fails.
    pub fn spill_to_cold(
        &mut self,
        spill_store: &ColdSpillStore,
        session_id: &SessionId,
        prefix_hash: PrefixHash,
    ) -> Result<(), RuntimeError> {
        self.demote_to_cold(spill_store, session_id, prefix_hash)
    }

    /// Demote session state to `Evicted` tier (state dropped, prefix hash preserved).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if deleting existing spill file fails.
    pub fn demote_to_evicted(
        &mut self,
        spill_store: &ColdSpillStore,
        prefix_hash: PrefixHash,
    ) -> Result<(), RuntimeError> {
        let history_len = self.history_len();
        if let Self::Hot { radix_binding, .. } = self
            && let Some((bound_id, radix_arc)) = radix_binding.take()
            && let Ok(mut guard) = radix_arc.lock()
        {
            let freed = guard.release_hot_snapshots_for_session(&bound_id);
            tracing::trace!(session_id = %bound_id, freed_radix_bytes = freed, "Released bound hot radix snapshots on eviction");
        }
        if let Self::Cold { spill_path, .. } = self {
            spill_store.remove(spill_path)?;
        }
        *self = Self::Evicted {
            prefix_hash,
            history_len,
        };
        Ok(())
    }

    /// Promote session state to `Hot` tier, allocating engine resources.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if disk loading fails.
    pub fn promote_to_hot(
        &mut self,
        engine: &Engine,
        spill_store: &ColdSpillStore,
    ) -> Result<(&mut SessionState, &mut Vec<f32>), RuntimeError> {
        match self {
            Self::Hot {
                state, last_logits, ..
            } => Ok((state.as_mut(), last_logits)),
            Self::Warm { .. } => {
                let history_len = self.history_len();
                let prefix_hash = PrefixHash::from_tokens(self.token_history());
                let taken = std::mem::replace(
                    self,
                    Self::Evicted {
                        prefix_hash,
                        history_len,
                    },
                );
                let Self::Warm { payload } = taken else {
                    return Err(RuntimeError::Internal(
                        "State promotion invariant violated".to_owned(),
                    ));
                };
                let (state, last_logits) = (*payload).into_hot(engine)?;
                *self = Self::Hot {
                    state: Box::new(state),
                    last_logits,
                    radix_binding: None,
                };
                match self {
                    Self::Hot {
                        state, last_logits, ..
                    } => Ok((state.as_mut(), last_logits)),
                    Self::Warm { .. } | Self::Cold { .. } | Self::Evicted { .. } => Err(
                        RuntimeError::Internal("State promotion invariant violated".to_owned()),
                    ),
                }
            }
            Self::Cold {
                spill_path,
                prefix_hash: _,
                token_history: _,
                bytes_on_disk: _,
            } => {
                let payload = spill_store.load(spill_path)?;
                spill_store.remove(spill_path)?;
                let (state, last_logits) = payload.into_hot(engine)?;
                *self = Self::Hot {
                    state: Box::new(state),
                    last_logits,
                    radix_binding: None,
                };
                match self {
                    Self::Hot {
                        state, last_logits, ..
                    } => Ok((state.as_mut(), last_logits)),
                    Self::Warm { .. } | Self::Cold { .. } | Self::Evicted { .. } => Err(
                        RuntimeError::Internal("State promotion invariant violated".to_owned()),
                    ),
                }
            }
            Self::Evicted { .. } => Err(RuntimeError::Internal(
                "Cannot promote Evicted session directly without re-prefill".to_owned(),
            )),
        }
    }

    /// Retained `Hot` `SessionState` memory bytes (`L83.B.1`).
    ///
    /// Returns `ESTIMATED_SESSION_STATE_BYTES` (`>= 19.265 MiB`) when `Hot`, and `0` when demoted.
    #[must_use]
    pub const fn hot_memory_bytes(&self) -> usize {
        match self {
            Self::Hot { .. } => ESTIMATED_SESSION_STATE_BYTES,
            Self::Warm { .. } | Self::Cold { .. } | Self::Evicted { .. } => 0,
        }
    }
}

#[cfg(test)]
use flm_model::modules::mla::{MlaKvCache, MlaKvLayout};

#[cfg(test)]
mod tests;
