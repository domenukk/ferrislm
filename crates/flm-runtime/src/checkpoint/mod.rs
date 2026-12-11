//! Periodic context checkpoints for sliding-window attention (SWA) ring and recurrent (KDA) state (`docs/design/llama_cpp_parity.md` §4.2, `L145.A.2`, `L176.C.1`).
//!
//! Full-attention linear KV caches (`LayerState::Gqa` with `KvLayout::Linear` and `LayerState::Mla`)
//! can be rolled back to any prefix position $c \le p$ in $O(1)$ via `truncate_tokens(c)`.
//! By contrast, recurrent state (`LayerState::Kda`) and wrapped sliding-window ring buffers
//! (`LayerState::Gqa` with `KvLayout::Ring`) overwrite prior history in-place as prefill/decode advances.
//!
//! [`ContextCheckpoint`] snapshots only the non-truncatable recurrent and SWA ring state (plus
//! step-boundary hidden/logit/routing vectors) at periodic token intervals during prefill. On prompt
//! divergence at token index $p$, restoring the newest checkpoint at position $c \le p$ rolls back
//! the recurrent + SWA ring state and truncates the full-attention KV caches to $c$, so only the
//! remaining suffix `[c..prompt.len())` must be prefilled.

#![forbid(unsafe_code)]

mod binary;
mod kv_snapshot_bytes;
mod prefill;
mod store;

use flm_engine::{Engine, PrefillChunkSize, SessionState};
use flm_model::{
    model::LayerState,
    modules::gqa::{KvLayout, PrefixWindowMeta},
};
pub(crate) use prefill::{
    flush_pending_pregen_anchor_persist, handle_anchor_eviction, persist_pregen_anchor_to_disk,
    prefill_with_anchor_boundaries,
};
pub(crate) use store::{
    MAX_IN_MEMORY_CTX_CHECKPOINTS, fp_scoped_spill_session_id, pregen_anchor_store_for_spill,
};
pub use store::{
    clear_all_session_ctx_checkpoints, clear_registry_ctx_checkpoints,
    get_scoped_session_ctx_checkpoints, get_session_ctx_checkpoints, has_non_uniform_finite_logits,
    load_checkpoint_from_disk, persist_checkpoint_to_disk, store_scoped_session_ctx_checkpoints,
    store_session_ctx_checkpoints, take_scoped_session_ctx_checkpoints,
    take_session_ctx_checkpoints,
};

pub(crate) use crate::checkpoint_restore::try_restore_divergent_pinned_session;
use crate::{
    prefix_cache::{PrefixHash, common_prefix_length},
    worker::prepare::fresh_session_state,
};

const CPU_CONTEXT_NAME: &str = "cpu";

/// Configuration for periodic SWA ring and recurrent state checkpointing (`L145.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCheckpointConfig {
    /// Token interval between consecutive context checkpoints during prefill.
    pub interval_tokens: usize,
    /// Maximum number of context checkpoints retained per session (`0` disables checkpointing).
    pub max_checkpoints: usize,
}

impl Default for ContextCheckpointConfig {
    fn default() -> Self {
        Self {
            interval_tokens: crate::config::DEFAULT_CTX_CHECKPOINT_INTERVAL_TOKENS,
            max_checkpoints: crate::config::DEFAULT_CTX_CHECKPOINTS,
        }
    }
}

impl ContextCheckpointConfig {
    /// Construct a [`ContextCheckpointConfig`] with explicit interval and maximum retained checkpoints.
    #[must_use]
    pub const fn new(interval_tokens: usize, max_checkpoints: usize) -> Self {
        Self {
            interval_tokens,
            max_checkpoints,
        }
    }

    /// Returns `true` when periodic context checkpointing is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.max_checkpoints > 0 && self.interval_tokens > 0
    }
}

/// Per-layer state snapshot stored inside a [`ContextCheckpoint`] (`L145.A.2`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum LayerCheckpointState {
    /// Full-attention KV cache (`LayerState::Gqa` linear or `LayerState::Mla`), rolled back via `truncate_tokens(position)`.
    FullAttention,
    /// Recurrent and short-convolution state snapshot for a `LayerState::Kda` layer.
    Kda {
        /// Short convolution history buffer for $Q$.
        conv_q: Vec<f32>,
        /// Short convolution history buffer for $K$.
        conv_k: Vec<f32>,
        /// Short convolution history buffer for $V$.
        conv_v: Vec<f32>,
        /// Recurrent state matrix $`S_h`$.
        ssm: Vec<f32>,
    },
    /// Sliding-window ring state snapshot for a `LayerState::Gqa` layer with [`KvLayout::Ring`].
    SwaRing {
        /// Chronological active-window metadata (`window_start`, `logical_len`, `window`, `k_entries`, `v_entries`).
        meta: PrefixWindowMeta,
        /// Exact physical ring key buffer words at the checkpoint step.
        k: Vec<f32>,
        /// Exact physical ring value buffer words at the checkpoint step.
        k_v_len: usize,
        /// Exact physical ring value buffer words at the checkpoint step.
        v: Vec<f32>,
    },
    /// Recurrent state snapshot bytes for a `LayerState::Mamba2` or `LayerState::Rwkv7` layer.
    RecurrentBytes {
        /// Serialized recurrent state bytes (`RecurrentLayerState::snapshot_bytes`).
        bytes: Vec<u8>,
    },
}

impl LayerCheckpointState {
    /// Host memory footprint in bytes of this layer's checkpoint snapshot.
    #[must_use]
    pub const fn state_bytes(&self) -> usize {
        match self {
            Self::FullAttention => 0,
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => (conv_q.len() + conv_k.len() + conv_v.len() + ssm.len()) * size_of::<f32>(),
            Self::SwaRing { meta, k, v, .. } => {
                (meta.k_entries.len() + meta.v_entries.len() + k.len() + v.len()) * size_of::<f32>()
            }
            Self::RecurrentBytes { bytes } => bytes.len(),
        }
    }
}

/// Host snapshot of a full-attention layer's KV cache for cross-restart restoration (`L153.H.3`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FullAttentionKvSnapshot {
    /// No full-attention KV snapshot needed for recurrent or SWA-ring layers.
    None,
    /// Full-attention GQA linear KV cache snapshot (`k`, `v`, `len`, `kv_heads`, `head_dim`, `max_seq_len`, `precision`).
    Gqa {
        /// Cached key buffer words.
        k: Vec<f32>,
        /// Cached value buffer words.
        v: Vec<f32>,
        /// Cached token count.
        len: usize,
        /// Number of KV heads.
        kv_heads: usize,
        /// Head dimension.
        head_dim: usize,
        /// Maximum sequence length / ring window capacity configured for this layer (`0` when unbounded).
        #[serde(default)]
        max_seq_len: usize,
        /// Storage precision of the cached KV words (`L165.E.6`).
        #[serde(default)]
        precision: flm_common::KvPrecision,
    },
    /// Full-attention MLA latent KV cache snapshot (`pages`, `remainder`, `dims`, `precision`).
    Mla {
        /// Sealed token pages.
        pages: Vec<Vec<f32>>,
        /// Unsealed remainder words.
        remainder: Vec<f32>,
        /// MLA KV layout dimensions.
        dims: flm_model::modules::mla::MlaKvLayout,
        /// Storage precision of the words.
        precision: flm_common::KvPrecision,
    },
}

/// Snapshot of recurrent (`Kda`) and sliding-window (`KvLayout::Ring`) state at a token boundary (`L145.A.2`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContextCheckpoint {
    /// Token position (`session.step`) at which this checkpoint was captured.
    pub position: usize,
    /// Rolling 64-bit prefix hash of `token_prefix`.
    pub prefix_hash: PrefixHash,
    /// Prompt token prefix `[0..position)` at this checkpoint.
    pub token_prefix: Vec<u32>,
    /// Output logits at `position`.
    pub logits: Vec<f32>,
    /// Final hidden state vector at `position`.
    pub last_hidden: Vec<f32>,
    /// Primary hidden state vector at `position`.
    pub h: Vec<f32>,
    /// Per-layer top-$k$ expert routing indices from step `position - 1`.
    pub prev_topk: Vec<Option<Vec<usize>>>,
    /// Per-layer top-$k$ expert routing indices from step `position - 2`.
    pub prev_prev_topk: Vec<Option<Vec<usize>>>,
    /// Per-layer post-attention `RMSNorm` outputs at `position`.
    pub layer_m_in: Vec<Vec<f32>>,
    /// Per-layer recurrent and SWA ring snapshots.
    pub layers: Vec<LayerCheckpointState>,
    /// Optional per-layer full-attention KV snapshots enabling restoration into a fresh `SessionState` after restart (`L153.H.3`).
    #[serde(default)]
    pub attention_kv: Vec<FullAttentionKvSnapshot>,
}

impl ContextCheckpoint {
    /// Capture a [`ContextCheckpoint`] from `session` and `logits` at `session.step` (`L145.A.2`).
    #[must_use]
    pub fn capture(session: &SessionState, logits: &[f32]) -> Self {
        let synced_fork;
        let session = if session.is_device_state_dirty()
            && session.model_state.has_device_allocation()
        {
            match session.try_fork_cow() {
                Ok(forked) => {
                    synced_fork = forked;
                    &synced_fork
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "ContextCheckpoint::capture failed to sync dirty GPU session state; capturing host state"
                    );
                    session
                }
            }
        } else {
            session
        };
        let position = if session.step > 0 {
            session.step
        } else {
            session.token_history.len()
        };
        let token_prefix = session
            .token_history
            .get(..position.min(session.token_history.len()))
            .unwrap_or(&session.token_history)
            .to_vec();
        let prefix_hash = PrefixHash::from_tokens(&token_prefix);
        let hidden_dim = session.model_state.last_hidden.len();
        let h_prefix = session
            .model_state
            .h
            .get(..hidden_dim.min(session.model_state.h.len()))
            .unwrap_or(&session.model_state.h)
            .to_vec();

        let mut layers = Vec::with_capacity(session.model_state.layers.len());
        let mut attention_kv = Vec::with_capacity(session.model_state.layers.len());
        for layer in &session.model_state.layers {
            match layer {
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    layers.push(LayerCheckpointState::Kda {
                        conv_q: conv_q.buffer.clone(),
                        conv_k: conv_k.buffer.clone(),
                        conv_v: conv_v.buffer.clone(),
                        ssm: ssm.state.clone(),
                    });
                    attention_kv.push(FullAttentionKvSnapshot::None);
                }
                LayerState::Gqa(cache) => {
                    if let KvLayout::Ring { window, .. } = cache.effective_layout(cache.max_seq_len)
                        && window > 0
                    {
                        layers.push(LayerCheckpointState::SwaRing {
                            meta: cache.capture_prefix_window_meta(),
                            k: cache.k.clone(),
                            k_v_len: cache.len,
                            v: cache.v.clone(),
                        });
                        attention_kv.push(FullAttentionKvSnapshot::None);
                    } else {
                        let (k_words, v_words) = cache.export_packed_kv_words();
                        layers.push(LayerCheckpointState::FullAttention);
                        attention_kv.push(FullAttentionKvSnapshot::Gqa {
                            k: k_words,
                            v: v_words,
                            len: cache.len,
                            kv_heads: cache.kv_heads,
                            head_dim: cache.head_dim,
                            max_seq_len: cache.max_seq_len,
                            precision: cache.precision,
                        });
                    }
                }
                LayerState::Mla(cache) => {
                    layers.push(LayerCheckpointState::FullAttention);
                    let (pages, remainder) = cache.to_warm_pages();
                    attention_kv.push(FullAttentionKvSnapshot::Mla {
                        pages: pages.iter().map(|p| p.to_vec()).collect(),
                        remainder,
                        dims: cache.token_dims(),
                        precision: cache.precision,
                    });
                }
                LayerState::Mamba2(m2) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    layers.push(LayerCheckpointState::RecurrentBytes {
                        bytes: m2.snapshot_bytes(),
                    });
                    attention_kv.push(FullAttentionKvSnapshot::None);
                }
                LayerState::Rwkv7(r7) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    layers.push(LayerCheckpointState::RecurrentBytes {
                        bytes: r7.snapshot_bytes(),
                    });
                    attention_kv.push(FullAttentionKvSnapshot::None);
                }
            }
        }

        Self {
            position,
            prefix_hash,
            token_prefix,
            logits: logits.to_vec(),
            last_hidden: session.model_state.last_hidden.clone(),
            h: h_prefix,
            prev_topk: session.model_state.prev_topk.clone(),
            prev_prev_topk: session.model_state.prev_prev_topk.clone(),
            layer_m_in: session.model_state.layer_m_in.clone(),
            layers,
            attention_kv,
        }
    }

    /// Total host memory footprint in bytes of this checkpoint.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(LayerCheckpointState::state_bytes)
            .sum();
        let attn_bytes: usize = self
            .attention_kv
            .iter()
            .map(FullAttentionKvSnapshot::state_bytes)
            .sum();
        let meta_bytes = self.token_prefix.len() * size_of::<u32>()
            + (self.logits.len() + self.last_hidden.len() + self.h.len()) * size_of::<f32>();
        layer_bytes
            .saturating_add(attn_bytes)
            .saturating_add(meta_bytes)
    }

    /// Drop full-attention KV snapshots from an in-memory checkpoint so only recurrent/SWA
    /// [`LayerCheckpointState`] and metadata are retained in host RAM (`L145.A.2`).
    pub fn clear_attention_kv(&mut self) {
        self.attention_kv.fill(FullAttentionKvSnapshot::None);
    }

    /// Returns `true` when every layer in this checkpoint is full-attention (`LayerCheckpointState::FullAttention`),
    /// allowing KV caches to be truncated to any prefix `target_pos <= self.position` (`L171.C.1`).
    #[must_use]
    pub fn can_truncate_to_prefix(&self) -> bool {
        self.layers
            .iter()
            .all(|l| matches!(l, LayerCheckpointState::FullAttention))
    }

    /// Restore this checkpoint into `session`, rolling back recurrent (`Kda`) and SWA ring (`KvLayout::Ring`)
    /// state while truncating full-attention KV caches (`LayerState::Gqa` linear and `LayerState::Mla`)
    /// to `self.position` (`L145.A.2`).
    ///
    /// Returns the restored output logits at `self.position`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `session` layer count or types disagree with the checkpoint,
    /// or if a full-attention layer in `session` holds fewer than `self.position` cached tokens.
    pub fn restore_into(&self, session: &mut SessionState) -> flm_common::Result<Vec<f32>> {
        self.restore_into_inner(session, self.position, true)
    }

    /// Restore this checkpoint into a freshly initialized `session` after an application restart,
    /// populating recurrent (`Kda`), SWA ring (`KvLayout::Ring`), and full-attention (`Gqa`/`Mla`)
    /// KV caches from the persisted checkpoint (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `session` layer count or types disagree with the checkpoint.
    pub fn restore_restarted_session(
        &self,
        session: &mut SessionState,
    ) -> flm_common::Result<Vec<f32>> {
        self.restore_into_inner(session, self.position, false)
    }

    /// Restore a pure full-attention checkpoint into a freshly initialized `session` truncated to
    /// `target_pos <= self.position` (`L171.C.1`, e.g. when `<think>...</think>` stripping causes Turn 2+
    /// to diverge from the persisted pre-generation anchor after the shared prefix).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `target_pos > self.position` or the checkpoint contains non-truncatable layers.
    pub fn restore_restarted_session_to_prefix(
        &self,
        session: &mut SessionState,
        target_pos: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if target_pos > self.position {
            return Err(flm_common::Error::InvalidShape(format!(
                "target_pos ({target_pos}) > checkpoint position ({})",
                self.position
            )));
        }
        if target_pos < self.position && !self.can_truncate_to_prefix() {
            return Err(flm_common::Error::InvalidShape(
                "Cannot truncate checkpoint with recurrent or SWA ring layers".to_owned(),
            ));
        }
        self.restore_into_inner(session, target_pos, false)
    }

    fn restore_gqa_full_attention_layer(
        &self,
        layer_idx: usize,
        cache: &mut flm_model::modules::gqa::GqaKvCache,
        target_pos: usize,
        require_populated_attention: bool,
    ) -> flm_common::Result<()> {
        if cache.len() < target_pos
            && let Some(FullAttentionKvSnapshot::Gqa {
                k,
                v,
                len,
                kv_heads,
                head_dim,
                max_seq_len,
                precision,
            }) = self.attention_kv.get(layer_idx)
            && (*len == 0 || (!k.is_empty() && !v.is_empty()))
            && (*len >= target_pos || !require_populated_attention)
        {
            let f32_words = len.saturating_mul(*kv_heads).saturating_mul(*head_dim);
            let resolved_precision = if *precision == flm_common::KvPrecision::F32
                && *len > 0
                && k.len().saturating_mul(2) == f32_words
            {
                flm_common::KvPrecision::Bf16
            } else if *precision != flm_common::KvPrecision::F32 {
                *precision
            } else {
                cache.precision
            };
            cache.k.clone_from(k);
            cache.v.clone_from(v);
            cache.len = *len;
            cache.kv_heads = *kv_heads;
            cache.head_dim = *head_dim;
            if *max_seq_len > 0 && !cache.has_device_allocation() {
                cache.max_seq_len = *max_seq_len;
            }
            cache.precision = resolved_precision;
            cache.rebuild_cow_pages_from_flat();
        }
        let stored = cache.stored_tokens();
        let req_words = cache.words_for_tokens(target_pos);
        let underpopulated = if cache.is_paged_only() {
            stored < target_pos
        } else {
            cache.len() < target_pos || cache.k.len() < req_words || cache.v.len() < req_words
        };
        if underpopulated {
            if require_populated_attention || (!cache.is_empty() && !cache.has_host_kv_data()) {
                return Err(flm_common::Error::InvalidShape(format!(
                    "layer {layer_idx}: GQA full-attention cache (len={}, stored={stored}) < checkpoint position ({target_pos})",
                    cache.len()
                )));
            }
        } else {
            cache.truncate_tokens(target_pos);
        }
        Ok(())
    }

    fn restore_mla_full_attention_layer(
        &self,
        layer_idx: usize,
        cache: &mut flm_model::modules::mla::MlaKvCache,
        target_pos: usize,
        require_populated_attention: bool,
    ) -> flm_common::Result<()> {
        if cache.len() < target_pos
            && let Some(FullAttentionKvSnapshot::Mla {
                pages,
                remainder,
                dims,
                precision,
            }) = self.attention_kv.get(layer_idx)
        {
            let arc_pages: Vec<std::sync::Arc<[f32]>> = pages
                .iter()
                .map(|p| std::sync::Arc::from(p.clone().into_boxed_slice()))
                .collect();
            let mut restored = flm_model::modules::mla::MlaKvCache::from_warm_pages(
                arc_pages, remainder, *precision, *dims,
            );
            if restored.len() >= target_pos || !require_populated_attention {
                restored.max_seq_len = cache.max_seq_len;
                restored.device_buffer = cache.device_buffer.take();
                restored.device_tensor = cache.device_tensor.take();
                *cache = restored;
            }
        }
        if cache.len() < target_pos {
            if require_populated_attention {
                return Err(flm_common::Error::InvalidShape(format!(
                    "layer {layer_idx}: MLA full-attention cache len ({}) < checkpoint position ({target_pos})",
                    cache.len()
                )));
            }
        } else {
            cache.truncate_tokens(target_pos);
        }
        Ok(())
    }

    fn restore_into_inner(
        &self,
        session: &mut SessionState,
        target_pos: usize,
        require_populated_attention: bool,
    ) -> flm_common::Result<Vec<f32>> {
        if session.model_state.layers.len() != self.layers.len() {
            return Err(flm_common::Error::InvalidShape(format!(
                "ContextCheckpoint layer count ({}) does not match session layer count ({})",
                self.layers.len(),
                session.model_state.layers.len()
            )));
        }
        let needs_device_readback = session.model_state.has_device_allocation()
            && (session.is_device_state_dirty() || session.model_state.needs_device_readback());
        if needs_device_readback {
            session.model_state.sync_from_device(session.step)?;
        }

        for (layer_idx, (layer_state, ckpt_layer)) in session
            .model_state
            .layers
            .iter_mut()
            .zip(&self.layers)
            .enumerate()
        {
            match (layer_state, ckpt_layer) {
                (
                    LayerState::Kda {
                        conv_q,
                        conv_k,
                        conv_v,
                        ssm,
                    },
                    LayerCheckpointState::Kda {
                        conv_q: cq,
                        conv_k: ck,
                        conv_v: cv,
                        ssm: s,
                    },
                ) => {
                    conv_q.buffer.clone_from(cq);
                    conv_k.buffer.clone_from(ck);
                    conv_v.buffer.clone_from(cv);
                    ssm.state.clone_from(s);
                }
                (
                    LayerState::Gqa(cache),
                    LayerCheckpointState::SwaRing {
                        meta,
                        k,
                        k_v_len,
                        v,
                    },
                ) => {
                    cache.restore_from_prefix_window_meta(meta);
                    cache.k.clone_from(k);
                    cache.v.clone_from(v);
                    cache.len = *k_v_len;
                }
                (LayerState::Gqa(cache), LayerCheckpointState::FullAttention) => {
                    self.restore_gqa_full_attention_layer(
                        layer_idx,
                        cache,
                        target_pos,
                        require_populated_attention,
                    )?;
                }
                (LayerState::Mla(cache), LayerCheckpointState::FullAttention) => {
                    self.restore_mla_full_attention_layer(
                        layer_idx,
                        cache,
                        target_pos,
                        require_populated_attention,
                    )?;
                }
                (LayerState::Mamba2(m2), LayerCheckpointState::RecurrentBytes { bytes }) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    m2.restore_bytes(bytes)?;
                }
                (LayerState::Rwkv7(r7), LayerCheckpointState::RecurrentBytes { bytes }) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    r7.restore_bytes(bytes)?;
                }
                _ => {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "layer {layer_idx}: LayerState variant does not match LayerCheckpointState"
                    )));
                }
            }
        }

        session.step = target_pos;
        session.token_history.clear();
        session.token_history.extend_from_slice(
            self.token_prefix
                .get(..target_pos.min(self.token_prefix.len()))
                .unwrap_or(&self.token_prefix),
        );
        session
            .model_state
            .last_hidden
            .clone_from(&self.last_hidden);
        if session.model_state.h.len() < self.h.len() {
            session.model_state.h.resize(self.h.len(), 0.0);
        }
        if let Some(h_dst) = session.model_state.h.get_mut(..self.h.len()) {
            h_dst.copy_from_slice(&self.h);
        }
        session.model_state.prev_topk.clone_from(&self.prev_topk);
        session
            .model_state
            .prev_prev_topk
            .clone_from(&self.prev_prev_topk);
        session.model_state.layer_m_in.clone_from(&self.layer_m_in);

        if session.model_state.has_device_allocation() {
            session.model_state.sync_to_device()?;
            if let Some(ref gpu) = session.gpu_state
                && !self.last_hidden.is_empty()
            {
                gpu.h_buf.write(&self.last_hidden).map_err(|err| {
                    flm_common::Error::Compute(format!(
                        "Failed to sync restored ContextCheckpoint hidden state to GPU h_buf: {err}"
                    ))
                })?;
            }
            session.clear_device_state_dirty();
        }
        Ok(self.logits.clone())
    }
}

/// Select the newest [`ContextCheckpoint`] whose token position is at or before `divergence_pos` (`0 < ckpt.position <= divergence_pos`) (`L145.A.2`, `L153.B.4`).
#[must_use]
pub fn select_checkpoint_at_or_before(
    checkpoints: &[ContextCheckpoint],
    divergence_pos: usize,
) -> Option<&ContextCheckpoint> {
    if checkpoints.windows(2).all(|w| {
        w.first()
            .zip(w.get(1))
            .is_some_and(|(a, b)| a.position <= b.position)
    }) && let Some(idx) = crate::prefix_cache::select_deepest_anchor_binary_search(
        checkpoints,
        divergence_pos,
        1,
        |ckpt| ckpt.position,
    ) {
        return checkpoints.get(idx);
    }
    checkpoints
        .iter()
        .filter(|ckpt| ckpt.position > 0 && ckpt.position <= divergence_pos)
        .max_by_key(|ckpt| ckpt.position)
}

/// Insert a newly captured [`ContextCheckpoint`] into `checkpoints`, enforcing `max_checkpoints` capacity via FIFO eviction (`L145.A.2`, `L176.C.1`).
pub fn push_context_checkpoint(
    checkpoints: &mut Vec<ContextCheckpoint>,
    max_checkpoints: usize,
    session: &SessionState,
    logits: &[f32],
) {
    if max_checkpoints == 0 || session.step == 0 {
        return;
    }
    let mut ckpt = ContextCheckpoint::capture(session, logits);
    ckpt.clear_attention_kv();
    checkpoints.retain(|existing| existing.position != ckpt.position);
    if checkpoints.len() >= max_checkpoints {
        let excess = checkpoints.len() - max_checkpoints + 1;
        checkpoints.drain(..excess);
    }
    checkpoints.push(ckpt);
}

fn effective_ctx_prefill_chunk_size(
    engine: &Engine,
    session: &SessionState,
    interval_tokens: usize,
) -> Option<PrefillChunkSize> {
    let is_cpu = session.force_cpu || engine.model.context.name() == CPU_CONTEXT_NAME;
    let needs_single_token_cpu = is_cpu
        && session.model_state.layers.iter().any(|layer| {
            matches!(
                layer,
                LayerState::Gqa(cache)
                    if cache.gqa_precision() != flm_model::modules::gqa::cache::GqaKvPrecision::F32
                        || matches!(
                            cache.effective_layout(cache.max_seq_len),
                            KvLayout::Ring { window, .. } if window > 0
                        )
            )
        });
    if needs_single_token_cpu {
        return match PrefillChunkSize::new(1) {
            Ok(sz) => Some(sz),
            Err(err) => {
                tracing::debug!(error = %err, "Failed creating chunk size 1");
                None
            }
        };
    }
    match PrefillChunkSize::new(interval_tokens.max(1)) {
        Ok(size) => Some(size),
        Err(err) => {
            tracing::debug!(
                error = %err,
                interval_tokens,
                "invalid prefill chunk size; using engine default"
            );
            None
        }
    }
}

/// Prefill `prompt_tokens[session.step..]` while capturing a [`ContextCheckpoint`] at every `config.interval_tokens` boundary (`L145.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if engine prefill fails.
pub fn prefill_with_ctx_checkpoints(
    engine: &Engine,
    prompt_tokens: &[u32],
    config: ContextCheckpointConfig,
    session: &mut SessionState,
    logits: &mut [f32],
    checkpoints: &mut Vec<ContextCheckpoint>,
) -> flm_common::Result<usize> {
    let total_len = prompt_tokens.len();
    if session.step >= total_len {
        return Ok(0);
    }
    if !config.is_enabled() {
        let slice = prompt_tokens.get(session.step..total_len).unwrap_or(&[]);
        let prefilled = slice.len();
        let chunk_size = effective_ctx_prefill_chunk_size(engine, session, prefilled);
        flm_engine::prefill(&engine.model, slice, session, chunk_size, logits)?;
        return Ok(prefilled);
    }

    let interval = config.interval_tokens.max(1);
    let chunk_size = effective_ctx_prefill_chunk_size(engine, session, interval);
    let start_step = session.step;
    let mut cur = start_step;
    while cur < total_len {
        let next_boundary = (cur.div_euclid(interval) + 1)
            .saturating_mul(interval)
            .min(total_len);
        let slice = prompt_tokens.get(cur..next_boundary).unwrap_or(&[]);
        if slice.is_empty() {
            break;
        }
        flm_engine::prefill(&engine.model, slice, session, chunk_size, logits)?;
        cur = next_boundary;
        if cur.is_multiple_of(interval) || cur == total_len {
            push_context_checkpoint(checkpoints, config.max_checkpoints, session, logits);
        }
    }
    Ok(total_len.saturating_sub(start_step))
}

/// Restore the newest [`ContextCheckpoint`] at or before divergence and prefill the suffix (`L145.A.2`, `L176.C.1`).
///
/// Given a `session` whose token history diverges from `prompt_tokens` at position $p$, borrows
/// and restores the newest checkpoint with `c <= p` (without cloning `ContextCheckpoint`) and
/// prefills `prompt_tokens[c..]`.
/// Returns `(restored_position, suffix_tokens_prefilled)`.
///
/// # Errors
/// Returns [`flm_common::Error`] if checkpoint restoration or suffix prefill fails.
pub fn restore_and_prefill_from_divergence(
    engine: &Engine,
    prompt_tokens: &[u32],
    config: ContextCheckpointConfig,
    session: &mut SessionState,
    logits: &mut [f32],
    checkpoints: &mut Vec<ContextCheckpoint>,
) -> flm_common::Result<(usize, usize)> {
    let divergence_pos = common_prefix_length(&session.token_history, prompt_tokens);
    if divergence_pos < session.step {
        let restored_from_ckpt = if let Some(ckpt) =
            select_checkpoint_at_or_before(checkpoints, divergence_pos)
            && prompt_tokens.starts_with(&ckpt.token_prefix)
        {
            let restored_logits = ckpt.restore_into(session)?;
            if logits.len() == restored_logits.len() {
                logits.copy_from_slice(&restored_logits);
            }
            Some(ckpt.position)
        } else {
            None
        };
        if let Some(restored_pos) = restored_from_ckpt {
            checkpoints.retain(|c| c.position <= restored_pos);
            let prefilled = prefill_with_ctx_checkpoints(
                engine,
                prompt_tokens,
                config,
                session,
                logits,
                checkpoints,
            )?;
            return Ok((restored_pos, prefilled));
        }
        let (fresh, init_logits) = fresh_session_state(engine)?;
        *session = fresh;
        if logits.len() == init_logits.len() {
            logits.copy_from_slice(&init_logits);
        }
        checkpoints.clear();
    }
    let reused_pos = session.step;
    let prefilled =
        prefill_with_ctx_checkpoints(engine, prompt_tokens, config, session, logits, checkpoints)?;
    Ok((reused_pos, prefilled))
}
