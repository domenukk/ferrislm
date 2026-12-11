//! Split-precision multi-layer KV cache structures for MLA (`L103.G.1`).

use super::cache::{MLA_NUM_LAYERS_EDGE0_8B, SplitKvPrecision};

/// Single-token split-precision MLA KV cache entry (`644 B/layer/tok`, `L103.G.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct MlaSplitKvEntry {
    /// Compressed latent vector $c_{KV} \in \mathbb{R}^{512}$ quantized to `fp8_e4m3` (`512 B`).
    pub c_kv_fp8: Vec<u8>,
    /// Symmetric `fp8_e4m3` dequantization scale for $c_{KV}$ (`4 B`).
    pub c_kv_scale: f32,
    /// Rotary key vector $k_{\text{rope}} \in \mathbb{R}^{64}$ stored in `bf16` (`128 B`).
    pub k_rope_bf16: Vec<u16>,
}

impl MlaSplitKvEntry {
    /// Quantize `latent_f32` (`[latent_dim]`) to `fp8_e4m3` + `f32` scale and `k_rope_f32` (`[rope_dim]`) to `bf16`.
    #[must_use]
    pub fn quantize(latent_f32: &[f32], k_rope_f32: &[f32]) -> Self {
        let mut max_abs = 0.0_f32;
        for &v in latent_f32 {
            let clean = if v.is_nan() {
                0.0
            } else {
                flm_quant::bf16_bits_to_f32(flm_quant::f32_to_bf16_bits(v)).abs()
            };
            if clean > max_abs {
                max_abs = clean;
            }
        }
        let c_kv_scale = (max_abs / flm_quant::FP8_E4M3_MAX_FINITE).max(1e-12_f32);
        let inv_scale = 1.0_f32 / c_kv_scale;

        let c_kv_fp8 = latent_f32
            .iter()
            .map(|&v| {
                let clean = if v.is_nan() {
                    0.0
                } else {
                    flm_quant::bf16_bits_to_f32(flm_quant::f32_to_bf16_bits(v))
                };
                flm_quant::f32_to_fp8_e4m3(clean * inv_scale)
            })
            .collect();

        let k_rope_bf16 = k_rope_f32
            .iter()
            .map(|&v| {
                let clean = if v.is_nan() { 0.0 } else { v };
                flm_quant::f32_to_bf16_bits(clean)
            })
            .collect();

        Self {
            c_kv_fp8,
            c_kv_scale,
            k_rope_bf16,
        }
    }

    /// Exact byte size of this split-precision token entry (`latent_dim + 4 + rope_dim * 2`).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        self.c_kv_fp8.len() + 4 + self.k_rope_bf16.len() * 2
    }

    /// Dequantize `(c_kv_fp8 * c_kv_scale, bf16_to_f32(k_rope_bf16))` back to `f32`.
    #[must_use]
    pub fn dequantize_to_f32(&self) -> (Vec<f32>, Vec<f32>) {
        let latent = self
            .c_kv_fp8
            .iter()
            .map(|&b| {
                let raw = flm_quant::fp8_e4m3_to_f32(b) * self.c_kv_scale;
                flm_quant::bf16_bits_to_f32(flm_quant::f32_to_bf16_bits(raw))
            })
            .collect();
        let k_rope = self
            .k_rope_bf16
            .iter()
            .map(|&bits| flm_quant::bf16_bits_to_f32(bits))
            .collect();
        (latent, k_rope)
    }
}

/// Multi-layer split-precision MLA KV cache (`L103.G.1`, `L149.A.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct MlaSplitKvMultiLayerCache {
    /// Active precision (`SplitKvPrecision::MlaLatentFp8RopeBf16`).
    pub precision: SplitKvPrecision,
    /// Per-layer token lists (`[num_mla_layers][seq_len]`).
    pub layers: Vec<Vec<MlaSplitKvEntry>>,
    /// Compressed KV latent dimension (`kv_lora_rank`).
    pub latent_dim: usize,
    /// Decoupled RoPE key dimension (`qk_rope_head_dim`).
    pub rope_dim: usize,
}

impl Default for MlaSplitKvMultiLayerCache {
    fn default() -> Self {
        Self::new_6_layers()
    }
}

impl MlaSplitKvMultiLayerCache {
    /// Create an empty `KvPrecision::MlaLatentFp8RopeBf16` cache with explicit model dimensions (`L149.A.2`).
    #[must_use]
    pub fn with_dimensions(num_layers: usize, latent_dim: usize, rope_dim: usize) -> Self {
        Self {
            precision: SplitKvPrecision::MlaLatentFp8RopeBf16,
            layers: vec![Vec::new(); num_layers],
            latent_dim,
            rope_dim,
        }
    }

    /// Derive an empty `MlaSplitKvMultiLayerCache` from a [`flm_common::ModelSpec`] (`L149.A.2`).
    #[must_use]
    pub fn from_model_spec(spec: &flm_common::ModelSpec) -> Self {
        let mut num_layers = 0usize;
        let mut latent_dim = 0usize;
        let mut rope_dim = 0usize;
        for layer in &spec.layers {
            if let Some(flm_common::AttentionSpec::Mla(mla)) =
                spec.attn_cfgs.get(layer.attn_cfg.get())
            {
                num_layers = num_layers.saturating_add(1);
                latent_dim = mla.kv_lora_rank;
                rope_dim = mla.qk_rope_head_dim;
            }
        }
        Self::with_dimensions(num_layers, latent_dim, rope_dim)
    }

    /// Create an empty 6-layer `KvPrecision::MlaLatentFp8RopeBf16` cache for `edge0-8b` (`3,864 B/tok`).
    #[must_use]
    pub fn new_6_layers() -> Self {
        Self::with_dimensions(
            MLA_NUM_LAYERS_EDGE0_8B,
            crate::constants::MLA_KV_LORA_RANK,
            crate::constants::MLA_QK_ROPE_HEAD_DIM,
        )
    }

    /// Number of MLA layers in this cache.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Serialized byte footprint per token for a single MLA layer (`latent_dim + 4 + rope_dim * 2`).
    #[must_use]
    pub const fn bytes_per_layer_token(&self) -> usize {
        if self.latent_dim == 0 && self.rope_dim == 0 {
            0
        } else {
            self.latent_dim
                .saturating_add(size_of::<f32>())
                .saturating_add(self.rope_dim.saturating_mul(size_of::<u16>()))
        }
    }

    /// Append a token's `(latent, k_rope)` to `layer_idx`.
    pub fn push_layer_token(&mut self, layer_idx: usize, latent: &[f32], k_rope: &[f32]) {
        if self.latent_dim == 0 && !latent.is_empty() {
            self.latent_dim = latent.len();
        }
        if self.rope_dim == 0 && !k_rope.is_empty() {
            self.rope_dim = k_rope.len();
        }
        if let Some(layer_entries) = self.layers.get_mut(layer_idx) {
            layer_entries.push(MlaSplitKvEntry::quantize(latent, k_rope));
        }
    }

    /// Bytes per token across all MLA layers in this cache.
    #[must_use]
    pub const fn bytes_per_token_all_layers(&self) -> usize {
        self.layers
            .len()
            .saturating_mul(self.bytes_per_layer_token())
    }

    /// Total memory currently occupied across all cached tokens and layers in bytes.
    #[must_use]
    pub fn total_cached_bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|v| v.iter())
            .map(MlaSplitKvEntry::byte_footprint)
            .sum()
    }

    /// Execute Split-K decode attention over `layer_idx` matching `mla_decode_splitk.tmpl.wgsl`.
    #[must_use]
    pub fn decode_splitk_attention(
        &self,
        layer_idx: usize,
        q_latent: &[f32],
        q_rope: &[f32],
        attn_scale: f32,
    ) -> Vec<f32> {
        let Some(entries) = self.layers.get(layer_idx) else {
            return vec![0.0_f32; q_latent.len()];
        };
        if entries.is_empty() {
            return vec![0.0_f32; q_latent.len()];
        }

        let mut scores = Vec::with_capacity(entries.len());
        let mut dequant_latents = Vec::with_capacity(entries.len());
        let mut max_score = f32::NEG_INFINITY;

        for entry in entries {
            let (lat_f32, rope_f32) = entry.dequantize_to_f32();
            let dot_lat: f32 = lat_f32
                .iter()
                .zip(q_latent.iter())
                .map(|(&k, &q)| k * q)
                .sum();
            let dot_rope: f32 = rope_f32
                .iter()
                .zip(q_rope.iter())
                .map(|(&k, &q)| k * q)
                .sum();
            let score = (dot_lat + dot_rope) * attn_scale;
            if score > max_score {
                max_score = score;
            }
            scores.push(score);
            dequant_latents.push(lat_f32);
        }

        let mut out = vec![0.0_f32; q_latent.len()];
        let mut exp_sum = 0.0_f32;
        for (score, lat_f32) in scores.into_iter().zip(dequant_latents.iter()) {
            let w = (score - max_score).exp();
            exp_sum += w;
            for (dst, &src) in out.iter_mut().zip(lat_f32.iter()) {
                *dst += w * src;
            }
        }
        let inv_sum = 1.0_f32 / exp_sum.max(1e-20_f32);
        for dst in &mut out {
            *dst *= inv_sum;
        }
        out
    }
}

/// Derive KDA `(num_layers, num_heads, head_dim)` and MLA `(num_layers, latent_dim, rope_dim)`
/// dimensions directly from a [`crate::model::ModelState`] (`L149.A.2`).
#[must_use]
pub fn model_state_checkpoint_dims(
    model_state: &crate::model::ModelState,
) -> (usize, usize, usize, usize, usize, usize) {
    let mut kda_num_layers = 0usize;
    let mut kda_num_heads = 0usize;
    let mut kda_head_dim = 0usize;
    let mut mla_num_layers = 0usize;
    let mut mla_latent_dim = 0usize;
    let mut mla_rope_dim = 0usize;

    for layer in &model_state.layers {
        match layer {
            crate::model::LayerState::Kda { conv_q, ssm, .. } => {
                kda_num_layers = kda_num_layers.saturating_add(1);
                let proj_dim = match conv_q
                    .buffer
                    .len()
                    .checked_div(crate::constants::KDA_CONV_STATE_FRAMES)
                    .as_ref()
                {
                    Some(&val) => val,
                    None => 0,
                };
                let head_dim = match ssm.state.len().checked_div(proj_dim).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                let num_heads = match proj_dim.checked_div(head_dim).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                if num_heads > 0 && head_dim > 0 {
                    kda_num_heads = num_heads;
                    kda_head_dim = head_dim;
                }
            }
            crate::model::LayerState::Mla(mla) => {
                mla_num_layers = mla_num_layers.saturating_add(1);
                let dims = mla.token_dims();
                if dims.latent > 0 || dims.rope > 0 {
                    mla_latent_dim = dims.latent;
                    mla_rope_dim = dims.rope;
                } else if let Some(first) = mla.entries.first() {
                    mla_latent_dim = first.latent.len();
                    mla_rope_dim = first.k_pe.len();
                }
            }
            crate::model::LayerState::Gqa(_)
            | crate::model::LayerState::Mamba2(_)
            | crate::model::LayerState::Rwkv7(_) => {}
        }
    }

    (
        kda_num_layers,
        kda_num_heads,
        kda_head_dim,
        mla_num_layers,
        mla_latent_dim,
        mla_rope_dim,
    )
}

/// Extract model-shaped [`MlaSplitKvMultiLayerCache`] and [`crate::modules::kda::KdaFp8AnchorCheckpoint`]
/// up to `chunk_end` tokens from `model_state` (`L149.A.2`).
#[must_use]
pub fn extract_split_mla_and_kda_from_model_state(
    model_state: &crate::model::ModelState,
    chunk_end: usize,
) -> (
    MlaSplitKvMultiLayerCache,
    crate::modules::kda::KdaFp8AnchorCheckpoint,
) {
    let (kda_num_layers, kda_num_heads, kda_head_dim, mla_num_layers, mla_latent_dim, mla_rope_dim) =
        model_state_checkpoint_dims(model_state);

    let mut mla_cache =
        MlaSplitKvMultiLayerCache::with_dimensions(mla_num_layers, mla_latent_dim, mla_rope_dim);
    let mut hot_state = crate::modules::kda::KdaBf16HotState::with_dimensions(
        kda_num_layers,
        kda_num_heads,
        kda_head_dim,
    );
    let (mut kda_idx, mut mla_idx) = (0usize, 0usize);

    for layer in &model_state.layers {
        match layer {
            crate::model::LayerState::Kda { ssm, .. } => {
                if let Some(dst_slice) = hot_state.layer_slice_mut(kda_idx) {
                    for (dst, &src) in dst_slice.iter_mut().zip(&ssm.state) {
                        *dst = half::bf16::from_f32(src).to_bits();
                    }
                }
                kda_idx = kda_idx.saturating_add(1);
            }
            crate::model::LayerState::Mla(mla) => {
                let dims = mla.token_dims();
                let mut scratch = Vec::new();
                if (dims.latent > 0 || dims.rope > 0)
                    && let Ok(views) = mla.token_views(dims, &mut scratch)
                {
                    for view in views.into_iter().take(chunk_end) {
                        mla_cache.push_layer_token(mla_idx, view.latent, view.k_pe);
                    }
                } else {
                    for entry in mla.entries.iter().take(chunk_end) {
                        mla_cache.push_layer_token(mla_idx, &entry.latent, &entry.k_pe);
                    }
                }
                mla_idx = mla_idx.saturating_add(1);
            }
            crate::model::LayerState::Gqa(_)
            | crate::model::LayerState::Mamba2(_)
            | crate::model::LayerState::Rwkv7(_) => {}
        }
    }

    let kda_anchor = if kda_num_layers == 0 || kda_num_heads == 0 || kda_head_dim == 0 {
        crate::modules::kda::KdaFp8AnchorCheckpoint {
            num_layers: 0,
            num_heads: 0,
            head_dim: 0,
            fp8_data: Vec::new(),
            head_scales: Vec::new(),
        }
    } else {
        hot_state.snapshot_to_fp8_anchor()
    };

    (mla_cache, kda_anchor)
}

/// Anchor `model_state`'s recurrent KDA and MLA KV entries up to `seq_len` in-place onto the
/// `Fp8E4m3Anchor` / `MlaLatentFp8RopeBf16` split-precision grid (`L149.A.2`).
pub fn snap_model_state_to_compressed_anchor(
    model_state: &mut crate::model::ModelState,
    seq_len: usize,
) {
    for layer in &mut model_state.layers {
        match layer {
            crate::model::LayerState::Kda { conv_q, ssm, .. } => {
                let proj_dim = match conv_q
                    .buffer
                    .len()
                    .checked_div(crate::constants::KDA_CONV_STATE_FRAMES)
                    .as_ref()
                {
                    Some(&val) => val,
                    None => 0,
                };
                let head_dim = match ssm.state.len().checked_div(proj_dim).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                let head_elems = head_dim.saturating_mul(head_dim);
                if head_elems == 0 {
                    continue;
                }
                for head_slice in ssm.state.chunks_exact_mut(head_elems) {
                    let mut max_abs = 0.0_f32;
                    for slot in head_slice.iter_mut() {
                        let bf16_v = half::bf16::from_f32(*slot).to_f32();
                        *slot = bf16_v;
                        let abs_v = bf16_v.abs();
                        if abs_v > max_abs {
                            max_abs = abs_v;
                        }
                    }
                    let scale = (max_abs / flm_quant::FP8_E4M3_MAX_FINITE).max(1e-12_f32);
                    let inv_scale = 1.0_f32 / scale;
                    for slot in head_slice.iter_mut() {
                        let fp8 = flm_quant::f32_to_fp8_e4m3(*slot * inv_scale);
                        let deq = flm_quant::fp8_e4m3_to_f32(fp8) * scale;
                        *slot = half::bf16::from_f32(deq).to_f32();
                    }
                }
            }
            crate::model::LayerState::Mla(mla) => {
                let dims = mla.token_dims();
                let mut scratch = Vec::new();
                let quantized_entries: Vec<MlaSplitKvEntry> = if (dims.latent > 0 || dims.rope > 0)
                    && let Ok(views) = mla.token_views(dims, &mut scratch)
                {
                    views
                        .into_iter()
                        .take(seq_len)
                        .map(|v| MlaSplitKvEntry::quantize(v.latent, v.k_pe))
                        .collect()
                } else {
                    mla.entries
                        .iter()
                        .take(seq_len)
                        .map(|e| MlaSplitKvEntry::quantize(&e.latent, &e.k_pe))
                        .collect()
                };
                mla.reset();
                for split_entry in quantized_entries {
                    let (latent, k_rope) = split_entry.dequantize_to_f32();
                    mla.push(&latent, &k_rope);
                }
            }
            crate::model::LayerState::Gqa(_)
            | crate::model::LayerState::Mamba2(_)
            | crate::model::LayerState::Rwkv7(_) => {}
        }
    }
}
