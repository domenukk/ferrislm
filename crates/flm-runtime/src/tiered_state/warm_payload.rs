//! Warm-tier (`bf16`) session payload types, SIMD `f32 <-> bf16` conversion, and compact binary framing (`L176.C.1`).

use std::{collections::HashMap, sync::Arc};

use flm_engine::{Engine, SessionState};
use flm_model::{
    model::{LayerState, ModelState},
    modules::{
        gqa::GqaKvCache,
        kda::{Fp8E4m3Anchor, KdaConvState, KdaRecurrentState},
        mla::{MlaKvCache, MlaKvLayout},
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    error::RuntimeError,
    tiered_state::{ForkCowMetrics, arc_f32_vec_serde},
};

/// Warm KDA layer state containing f32 convolution history and `bf16` or `Fp8E4m3Anchor` (`4.50 MiB` across 18 layers, `L103.G.1`) recurrent state matrices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmKdaLayer {
    /// Layer index in model architecture.
    pub layer_idx: usize,
    /// Q projection conv history buffer.
    pub conv_q: Vec<f32>,
    /// K projection conv history buffer.
    pub conv_k: Vec<f32>,
    /// V projection conv history buffer.
    pub conv_v: Vec<f32>,
    /// Recurrent $S$ matrices compressed to `half::bf16` (`2` bytes per element, `9.00 MiB` total).
    pub ssm: Vec<half::bf16>,
    /// Optional `Fp8E4m3Anchor` (`4.50 MiB` across 18 layers = `262,208 B` per layer) populated on `Hot -> Warm` demotion (`L103.G.1`).
    #[serde(default)]
    pub fp8_anchor: Option<Fp8E4m3Anchor>,
}

impl WarmKdaLayer {
    /// Byte footprint of the compressed `bf16` recurrent state buffer (`ssm.len * 2`).
    #[must_use]
    pub const fn ssm_byte_len(&self) -> usize {
        self.ssm.len().saturating_mul(size_of::<half::bf16>())
    }

    /// Byte footprint of the active Warm KDA state (`fp8_anchor` when demoted to `Fp8E4m3Anchor`, else `ssm`).
    #[must_use]
    pub const fn warm_anchor_byte_len(&self) -> usize {
        if let Some(anchor) = &self.fp8_anchor {
            anchor.byte_footprint()
        } else {
            self.ssm_byte_len()
        }
    }

    /// Compress this `WarmKdaLayer`'s `bf16` state into a `4.50 MiB` (18-layer equivalent) `Fp8E4m3Anchor`
    /// (`262,208 B` per layer) and release the `9.00 MiB` `bf16` `ssm` buffer (`L103.G.1`).
    pub fn compress_to_fp8_anchor(&mut self) {
        if self.fp8_anchor.is_none() && !self.ssm.is_empty() {
            let before_bytes = self.warm_anchor_byte_len();
            let (num_heads, head_dim) = self.inferred_kda_geometry();
            let anchor = Fp8E4m3Anchor::from_bf16_layer(&self.ssm, num_heads, head_dim);
            self.fp8_anchor = Some(anchor);
            self.ssm.clear();
            self.ssm.shrink_to_fit();
            let after_bytes = self.warm_anchor_byte_len();
            tracing::trace!(
                layer_idx = self.layer_idx,
                before_bytes,
                after_bytes,
                "Compressed WarmKdaLayer to Fp8E4m3Anchor"
            );
        }
    }

    const fn inferred_kda_geometry(&self) -> (usize, usize) {
        let frames = flm_model::constants::KDA_CONV_STATE_FRAMES;
        if frames > 0 && self.conv_q.len() >= frames && self.conv_q.len().is_multiple_of(frames) {
            let proj_dim = self.conv_q.len().div_euclid(frames);
            if proj_dim > 0 && self.ssm.len().is_multiple_of(proj_dim) {
                let head_dim = self.ssm.len().div_euclid(proj_dim);
                if head_dim > 0 && proj_dim.is_multiple_of(head_dim) {
                    return (proj_dim.div_euclid(head_dim), head_dim);
                }
            }
        }
        (
            flm_model::modules::kda::KDA_NUM_HEADS_EDGE0_8B,
            flm_model::constants::KDA_HEAD_DIM,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Warm MLA layer state.
pub struct WarmMlaLayer {
    /// Layer index in model architecture.
    pub layer_idx: usize,
    /// Sealed token pages, strided by `dims` at `precision`.
    #[serde(with = "arc_f32_vec_serde")]
    pub pages: Vec<Arc<[f32]>>,
    /// Remainder tokens unaligned to a full page block.
    pub remainder: Vec<f32>,
    /// Token widths of the layer's cache (`L149.A.1`).
    pub dims: MlaKvLayout,
    /// Storage precision of the `pages` and `remainder` words.
    pub precision: flm_common::KvPrecision,
}

/// Warm GQA layer state containing cached key and value vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmGqaLayer {
    /// Layer index in model architecture.
    pub layer_idx: usize,
    /// Number of key/value heads.
    pub kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Current sequence length in tokens.
    pub len: usize,
    /// Stored keys on host: flattened `[len * words_per_token]`.
    pub k: Vec<f32>,
    /// Stored values on host: flattened `[len * words_per_token]`.
    pub v: Vec<f32>,
    /// Maximum sequence length / ring window capacity configured for this layer (`0` when unbounded).
    #[serde(default)]
    pub max_seq_len: usize,
    /// Storage precision of the cached KV words (`L165.E.6`).
    #[serde(default)]
    pub precision: flm_common::KvPrecision,
}

/// In-memory payload for sessions resident in the Warm tier (`bf16`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmStatePayload {
    /// Processed step count.
    pub step: usize,
    /// Generated token history.
    pub token_history: Vec<u32>,
    /// Total number of layers in model.
    pub total_layers: usize,
    /// KDA layer states.
    pub kda_layers: Vec<WarmKdaLayer>,
    /// MLA layer states.
    pub mla_layers: Vec<WarmMlaLayer>,
    /// GQA layer states.
    #[serde(default)]
    pub gqa_layers: Vec<WarmGqaLayer>,
    /// Previous step top-k indices per layer.
    pub prev_topk: Vec<Option<Vec<usize>>>,
    /// Final token vocabulary logits quantized to `half::bf16`.
    pub last_logits_bf16: Vec<half::bf16>,
    /// Staged expert prediction indices.
    pub predicted_experts: HashMap<usize, Vec<usize>>,
    /// Staged raw prediction logits.
    pub predicted_logits: HashMap<usize, Vec<f32>>,
    /// Cached final hidden state vector prior to LM head projection.
    #[serde(default)]
    pub last_hidden: Vec<f32>,
    /// Whether this session is pinned to the CPU reference path.
    #[serde(default)]
    pub force_cpu: bool,
}

#[must_use]
fn f32_to_bf16_vec_simd(src: &[f32]) -> Vec<half::bf16> {
    let mut out = vec![half::bf16::ZERO; src.len()];
    flm_quant::convert::f32_slice_to_bf16(
        src,
        bytemuck::cast_slice_mut::<half::bf16, u16>(&mut out),
    );
    out
}

#[must_use]
fn bf16_to_f32_vec_simd(src: &[half::bf16]) -> Vec<f32> {
    let mut out = vec![0.0_f32; src.len()];
    flm_quant::convert::bf16_slice_to_f32(bytemuck::cast_slice::<half::bf16, u16>(src), &mut out);
    out
}

impl WarmStatePayload {
    /// Pack this [`WarmStatePayload`] into the canonical 64-byte-aligned binary container (`COLD_SPILL_BINARY_MAGIC`, `L181.A`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if any dimension overflows 32/64-bit record bounds.
    pub fn pack_binary(&self) -> Result<Vec<u8>, RuntimeError> {
        super::cold_spill_codec::encode_aligned_warm_payload(self)
    }

    /// Unpack a [`WarmStatePayload`] from the canonical 64-byte-aligned binary container (`COLD_SPILL_BINARY_MAGIC`, `L181.A`).
    ///
    /// Fails loudly with [`RuntimeError::CorruptedPrefix`] on invalid magic, version, XXH3-64 checksum,
    /// alignment, truncation, or legacy JSON payloads.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if `bytes` is not a valid `v2` aligned binary payload.
    pub fn unpack_binary(bytes: &[u8]) -> Result<Self, RuntimeError> {
        super::cold_spill_codec::decode_aligned_warm_payload(bytes)
    }

    pub(super) fn flatten_prev_topk(&self) -> Result<Vec<u64>, RuntimeError> {
        const TOPK_NONE_SENTINEL: u64 = u64::MAX;
        let mut flat = Vec::new();
        for item in &self.prev_topk {
            match item {
                None => flat.push(TOPK_NONE_SENTINEL),
                Some(indices) => {
                    flat.push(
                        u64::try_from(indices.len())
                            .map_err(|e| RuntimeError::Internal(format!("u64 overflow: {e}")))?,
                    );
                    for &idx in indices {
                        flat.push(
                            u64::try_from(idx).map_err(|e| {
                                RuntimeError::Internal(format!("u64 overflow: {e}"))
                            })?,
                        );
                    }
                }
            }
        }
        Ok(flat)
    }

    pub(super) fn flatten_predicted_experts(&self) -> Result<(usize, Vec<u64>), RuntimeError> {
        let mut keys: Vec<usize> = self.predicted_experts.keys().copied().collect();
        keys.sort_unstable();
        let mut flat = Vec::new();
        for key in &keys {
            if let Some(vals) = self.predicted_experts.get(key) {
                flat.push(
                    u64::try_from(*key)
                        .map_err(|e| RuntimeError::Internal(format!("u64 overflow: {e}")))?,
                );
                flat.push(
                    u64::try_from(vals.len())
                        .map_err(|e| RuntimeError::Internal(format!("u64 overflow: {e}")))?,
                );
                for &v in vals {
                    flat.push(
                        u64::try_from(v)
                            .map_err(|e| RuntimeError::Internal(format!("u64 overflow: {e}")))?,
                    );
                }
            }
        }
        Ok((keys.len(), flat))
    }

    pub(super) fn unflatten_prev_topk(
        flat: &[u64],
        slots: usize,
        path: &std::path::Path,
    ) -> Result<Vec<Option<Vec<usize>>>, RuntimeError> {
        const TOPK_NONE_SENTINEL: u64 = u64::MAX;
        let mut out = Vec::with_capacity(slots);
        let mut pos = 0usize;
        for _ in 0..slots {
            let tag = *flat.get(pos).ok_or_else(|| {
                RuntimeError::CorruptedPrefix(format!("Truncated prev_topk in {}", path.display()))
            })?;
            pos += 1;
            if tag == TOPK_NONE_SENTINEL {
                out.push(None);
            } else {
                let count = usize::try_from(tag).map_err(|e| {
                    RuntimeError::CorruptedPrefix(format!(
                        "prev_topk count {tag} overflows usize in {}: {e}",
                        path.display()
                    ))
                })?;
                let end = pos.checked_add(count).ok_or_else(|| {
                    RuntimeError::CorruptedPrefix("prev_topk count overflow".to_owned())
                })?;
                let slice = flat.get(pos..end).ok_or_else(|| {
                    RuntimeError::CorruptedPrefix("Truncated prev_topk indices".to_owned())
                })?;
                let mut vec = Vec::with_capacity(count);
                for &v in slice {
                    vec.push(usize::try_from(v).map_err(|e| {
                        RuntimeError::CorruptedPrefix(format!(
                            "prev_topk index {v} overflows usize in {}: {e}",
                            path.display()
                        ))
                    })?);
                }
                pos = end;
                out.push(Some(vec));
            }
        }
        if pos != flat.len() {
            return Err(RuntimeError::CorruptedPrefix(
                "Trailing words in prev_topk".to_owned(),
            ));
        }
        Ok(out)
    }

    pub(super) fn unflatten_predicted_experts(
        flat: &[u64],
        entries: usize,
        path: &std::path::Path,
    ) -> Result<HashMap<usize, Vec<usize>>, RuntimeError> {
        let mut map = HashMap::with_capacity(entries);
        let mut pos = 0usize;
        for _ in 0..entries {
            let key_u64 = *flat.get(pos).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated predicted_experts key".to_owned())
            })?;
            let count_u64 = *flat.get(pos + 1).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated predicted_experts len".to_owned())
            })?;
            pos += 2;
            let key = usize::try_from(key_u64).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "predicted_experts key {key_u64} overflows usize in {}: {e}",
                    path.display()
                ))
            })?;
            let count = usize::try_from(count_u64).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "predicted_experts count {count_u64} overflows usize in {}: {e}",
                    path.display()
                ))
            })?;
            let end = pos.checked_add(count).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("predicted_experts len overflow".to_owned())
            })?;
            let slice = flat.get(pos..end).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated predicted_experts values".to_owned())
            })?;
            let mut vals = Vec::with_capacity(count);
            for &v in slice {
                vals.push(usize::try_from(v).map_err(|e| {
                    RuntimeError::CorruptedPrefix(format!(
                        "predicted_experts value {v} overflows usize in {}: {e}",
                        path.display()
                    ))
                })?);
            }
            pos = end;
            map.insert(key, vals);
        }
        if pos != flat.len() {
            return Err(RuntimeError::CorruptedPrefix(
                "Trailing words in predicted_experts".to_owned(),
            ));
        }
        Ok(map)
    }

    /// Fork a new branch (`WarmStatePayload`) preserving `Arc::ptr_eq` sharing on all `WarmMlaLayer.pages`
    /// while cloning only the KDA recurrent/conv state (`L83.B.2`).
    #[must_use]
    pub fn fork_branch_cow(&self) -> (Self, ForkCowMetrics) {
        let mla_layers = self
            .mla_layers
            .iter()
            .map(|l| WarmMlaLayer {
                layer_idx: l.layer_idx,
                pages: l.pages.iter().map(Arc::clone).collect(),
                remainder: l.remainder.clone(),
                dims: l.dims,
                precision: l.precision,
            })
            .collect();
        let forked = Self {
            step: self.step,
            token_history: self.token_history.clone(),
            total_layers: self.total_layers,
            kda_layers: self.kda_layers.clone(),
            mla_layers,
            gqa_layers: self.gqa_layers.clone(),
            prev_topk: self.prev_topk.clone(),
            last_logits_bf16: self.last_logits_bf16.clone(),
            predicted_experts: self.predicted_experts.clone(),
            predicted_logits: self.predicted_logits.clone(),
            last_hidden: self.last_hidden.clone(),
            force_cpu: self.force_cpu,
        };
        let metrics = ForkCowMetrics::from_warm_fork(self, &forked);
        (forked, metrics)
    }

    /// Convert an active `Hot` session state and logits into a `WarmStatePayload` using SIMD `f32 -> bf16` conversion (`L176.C.1`).
    #[must_use]
    pub fn from_hot(session: &SessionState, last_logits: &[f32]) -> Self {
        let mut kda_layers = Vec::new();
        let mut mla_layers = Vec::new();
        let mut gqa_layers = Vec::new();
        let total_layers = session.model_state.layers.len();

        for (idx, layer) in session.model_state.layers.iter().enumerate() {
            match layer {
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    kda_layers.push(WarmKdaLayer {
                        layer_idx: idx,
                        conv_q: conv_q.buffer.clone(),
                        conv_k: conv_k.buffer.clone(),
                        conv_v: conv_v.buffer.clone(),
                        ssm: f32_to_bf16_vec_simd(&ssm.state),
                        fp8_anchor: None,
                    });
                }
                LayerState::Mla(cache) => {
                    let (pages, remainder) = cache.to_warm_pages();
                    mla_layers.push(WarmMlaLayer {
                        layer_idx: idx,
                        pages,
                        remainder,
                        dims: cache.token_dims(),
                        precision: cache.precision,
                    });
                }
                LayerState::Gqa(cache) => {
                    let (k_words, v_words) = cache.export_packed_kv_words();
                    gqa_layers.push(WarmGqaLayer {
                        layer_idx: idx,
                        kv_heads: cache.kv_heads,
                        head_dim: cache.head_dim,
                        len: cache.len,
                        k: k_words,
                        v: v_words,
                        max_seq_len: cache.max_seq_len,
                        precision: cache.precision,
                    });
                }
                LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }

        let last_logits_bf16 = f32_to_bf16_vec_simd(last_logits);

        Self {
            step: session.step,
            token_history: session.token_history.clone(),
            total_layers,
            kda_layers,
            mla_layers,
            gqa_layers,
            prev_topk: session.model_state.prev_topk.clone(),
            last_logits_bf16,
            predicted_experts: session.predicted_experts.clone(),
            predicted_logits: session.predicted_logits.clone(),
            last_hidden: session.model_state.last_hidden.clone(),
            force_cpu: session.force_cpu,
        }
    }

    /// Reconstruct a `SessionState` and `last_logits` without requiring an `Engine` reference (`L176.C.1`).
    #[must_use]
    pub fn into_session_state(self) -> (SessionState, Vec<f32>) {
        let mut layers = Vec::with_capacity(self.total_layers);
        for _ in 0..self.total_layers {
            layers.push(LayerState::Gqa(GqaKvCache::default()));
        }

        for warm_kda in self.kda_layers {
            let idx = warm_kda.layer_idx;
            if let Some(slot) = layers.get_mut(idx) {
                *slot = reconstruct_kda_layer(warm_kda);
            }
        }

        for warm_mla in self.mla_layers {
            let idx = warm_mla.layer_idx;
            if let Some(slot) = layers.get_mut(idx) {
                *slot = reconstruct_mla_layer(warm_mla);
            }
        }

        for warm_gqa in self.gqa_layers {
            let idx = warm_gqa.layer_idx;
            if let Some(slot) = layers.get_mut(idx) {
                let f32_words = warm_gqa
                    .len
                    .saturating_mul(warm_gqa.kv_heads)
                    .saturating_mul(warm_gqa.head_dim);
                let resolved_precision = if warm_gqa.precision == flm_common::KvPrecision::F32
                    && warm_gqa.len > 0
                    && warm_gqa.k.len().saturating_mul(2) == f32_words
                {
                    flm_common::KvPrecision::Bf16
                } else {
                    warm_gqa.precision
                };
                *slot = LayerState::Gqa(GqaKvCache::from_packed_words(
                    warm_gqa.k,
                    warm_gqa.v,
                    warm_gqa.len,
                    (warm_gqa.kv_heads, warm_gqa.head_dim, warm_gqa.max_seq_len),
                    resolved_precision,
                ));
            }
        }

        let resolved_kv_precision = layers
            .iter()
            .find_map(|layer| match layer {
                LayerState::Gqa(cache) => Some(cache.precision),
                LayerState::Mla(cache) => Some(cache.precision),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => None,
            })
            .unwrap_or(flm_common::KvPrecision::F32);
        let num_layers = self.prev_topk.len();
        let model_state = ModelState {
            layers,
            kv_precision: resolved_kv_precision,
            prev_topk: self.prev_topk,
            prev_prev_topk: vec![None; num_layers],
            topk_recycle_pool: Vec::new(),
            layer_m_in: vec![Vec::new(); num_layers],
            h: Vec::new(),
            h_norm: Vec::new(),
            h_attn: Vec::new(),
            m_in: Vec::new(),
            h_mlp: Vec::new(),
            last_hidden: self.last_hidden,
            final_normed: Vec::new(),
            ple_tok: Vec::new(),
            ple_proj: Vec::new(),
            ple_gate: Vec::new(),
            decode_input_token: None,
            qwen4_ple_conv_histories: std::collections::BTreeMap::new(),
        };

        let logits_len = self.last_logits_bf16.len();
        let last_logits = bf16_to_f32_vec_simd(&self.last_logits_bf16);

        let mut session = SessionState::from_model_state(model_state);
        session.step = self.step;
        session.token_history = self.token_history;
        session.predicted_experts = self.predicted_experts;
        session.next_predicted_experts = HashMap::new();
        session.predicted_logits = self.predicted_logits;
        session.session_pin_id = 0;
        session.force_cpu = self.force_cpu;
        session.sampling_workspace_owned = flm_engine::sampling::SamplingWorkspace::new(logits_len);

        (session, last_logits)
    }

    /// Reconstruct an active `Hot` `SessionState` and `last_logits` from this warm payload with engine.
    ///
    /// Preloads KV caches and KDA recurrent state into GPU device buffers when the engine
    /// is running on a GPU device (`!engine.force_cpu`), keeping device state resident while active.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Engine`] if GPU state initialization fails.
    pub fn into_hot(self, engine: &Engine) -> Result<(SessionState, Vec<f32>), RuntimeError> {
        let (mut session, last_logits) = self.into_session_state();
        session.force_cpu = engine.force_cpu;
        if let Some(slot_pool) = &engine.slot_pool {
            session = session.with_slot_pool(Arc::clone(slot_pool));
        }
        if let Some(residency) = &engine.residency_template {
            session.residency = Some(residency.clone());
        }
        if let Some(oracle) = &engine.oracle {
            session = session.with_oracle(oracle.clone());
        }
        if !session.force_cpu {
            session.ensure_gpu_state(&engine.model)?;
        }
        Ok((session, last_logits))
    }
}

fn reconstruct_kda_layer(warm_kda: WarmKdaLayer) -> LayerState {
    let state = if !warm_kda.ssm.is_empty() {
        bf16_to_f32_vec_simd(&warm_kda.ssm)
    } else if let Some(anchor) = warm_kda.fp8_anchor {
        anchor.to_f32_vec()
    } else {
        Vec::new()
    };
    let ssm = KdaRecurrentState {
        state,
        device_state: None,
        device_tensor: None,
    };
    let conv_q = KdaConvState {
        buffer: warm_kda.conv_q,
        device_buffer: None,
        device_tensor: None,
    };
    let conv_k = KdaConvState {
        buffer: warm_kda.conv_k,
        device_buffer: None,
        device_tensor: None,
    };
    let conv_v = KdaConvState {
        buffer: warm_kda.conv_v,
        device_buffer: None,
        device_tensor: None,
    };
    LayerState::Kda {
        conv_q,
        conv_k,
        conv_v,
        ssm,
    }
}

/// Reconstruct a [`LayerState::Mla`] while preserving `Arc<[f32]>` (`Arc<MlaKvPage>`) handles
/// via `CoW` (`docs/design/prefix_cache.md` §10.4 Rule CoW-1, `L83.B.6`, `L83.B.7`).
#[must_use]
pub fn reconstruct_mla_layer_cow(warm_mla: WarmMlaLayer) -> (Vec<Arc<[f32]>>, LayerState) {
    let retained_pages: Vec<Arc<[f32]>> = warm_mla.pages.iter().map(Arc::clone).collect();
    let layer = reconstruct_mla_layer(warm_mla);
    (retained_pages, layer)
}

fn reconstruct_mla_layer(warm_mla: WarmMlaLayer) -> LayerState {
    LayerState::Mla(MlaKvCache::from_warm_pages(
        warm_mla.pages,
        &warm_mla.remainder,
        warm_mla.precision,
        warm_mla.dims,
    ))
}

#[cfg(test)]
mod tests {
    use flm_model::{ModelConfig, model::LayerState};
    use flm_testkit::TinyModelSpec;

    use super::WarmStatePayload;

    #[test]
    fn test_warm_payload_simd_bf16_roundtrip_preserves_kda_ssm_and_logits() {
        let spec = TinyModelSpec {
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 19,
        };
        let config = ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny config");
        let mut hot = flm_engine::SessionState::from_config(&config);
        for layer in &mut hot.model_state.layers {
            if let LayerState::Kda { ssm, .. } = layer {
                for (i, slot) in ssm.state.iter_mut().enumerate() {
                    let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                    let step = u8::try_from(i % 13).expect("remainder < 13 fits in u8");
                    *slot = sign * (1.25_f32 + f32::from(step));
                }
            }
        }
        let logits: Vec<f32> = (0..19_u8)
            .map(|i| -3.5_f32 + 0.5_f32 * f32::from(i))
            .collect();

        let warm = WarmStatePayload::from_hot(&hot, &logits);
        let packed = warm.pack_binary().expect("pack warm payload");
        assert!(
            packed.starts_with(&crate::tiered_state::COLD_SPILL_BINARY_MAGIC),
            "pack_binary must emit canonical COLD_SPILL_BINARY_MAGIC"
        );
        assert_eq!(
            packed.len() % crate::tiered_state::COLD_SPILL_ALIGNMENT_BYTES,
            0
        );
        let unpacked = WarmStatePayload::unpack_binary(&packed).expect("unpack");

        // Unaligned subslice must also unpack cleanly, while corrupted / JSON bytes must fail with CorruptedPrefix
        let mut shifted = Vec::with_capacity(packed.len() + 1);
        shifted.push(0xAA_u8);
        shifted.extend_from_slice(&packed);
        let unpacked_unaligned =
            WarmStatePayload::unpack_binary(&shifted[1..]).expect("unpack unaligned slice");
        assert_eq!(unpacked_unaligned.token_history, unpacked.token_history);

        let legacy_json = serde_json::to_vec(&warm).expect("legacy json");
        assert!(matches!(
            WarmStatePayload::unpack_binary(&legacy_json),
            Err(crate::RuntimeError::CorruptedPrefix(_))
        ));
        let mut corrupted = packed;
        let last_idx = corrupted.len() - 1;
        corrupted[last_idx] ^= 0xFF;
        assert!(matches!(
            WarmStatePayload::unpack_binary(&corrupted),
            Err(crate::RuntimeError::CorruptedPrefix(_))
        ));
        let (restored_session, restored_logits) = unpacked.into_session_state();

        let expected_logits: Vec<f32> = logits
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        assert_eq!(restored_logits, expected_logits);

        for (orig, rest) in hot
            .model_state
            .layers
            .iter()
            .zip(&restored_session.model_state.layers)
        {
            if let (LayerState::Kda { ssm: s0, .. }, LayerState::Kda { ssm: s1, .. }) = (orig, rest)
            {
                let expected_ssm: Vec<f32> = s0
                    .state
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_f32())
                    .collect();
                assert_eq!(s1.state, expected_ssm);
            }
        }
    }
}
