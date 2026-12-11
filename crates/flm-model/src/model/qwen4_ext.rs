//! `Qwen4-35B-A3B` per-layer n-gram `PLE` residual injection and sparse Lightning Indexer runtime (`Track L207.B`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};

use crate::modules::{linear::QuantLinear, norm::RmsNorm};

const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const ZERO_F64: f64 = 0.0;
const NGRAM_HASH_MIX_BASE: u64 = 0x9E37_79B9_7F4A_7C15;
const NGRAM_HASH_STEP_MULT: u64 = 0xBF58_476D_1CE4_E5B9;
const NGRAM_HASH_HEAD_MULT: u64 = 0x94D0_49BB_1331_11EB;

/// Runtime weights for a single `Qwen4` n-gram `PLE` residual injection layer (`ple_layer_ids`).
#[derive(Debug, Clone)]
pub struct Qwen4PleLayer {
    /// Hash table bucket count (`embed.weight` row count).
    pub table_size: usize,
    /// `PLE` embedding width (`ple_embed_dim`).
    pub ple_embed_dim: usize,
    /// Model hidden width (`hidden_size`).
    pub hidden_size: usize,
    /// Token n-gram span (`ngram_size`, e.g. `3`).
    pub ngram_size: usize,
    /// Number of independent hash heads per n-gram (`heads_per_ngram`, e.g. `8`).
    pub heads_per_ngram: usize,
    /// Causal depthwise convolution kernel width (`ple_conv_kernel_size`, e.g. `4`).
    pub conv_kernel_size: usize,
    /// Flattened `[table_size * ple_embed_dim]` embedding table.
    pub embed: Vec<f32>,
    /// Optional projection `[hidden_size, ple_embed_dim]` (required when `ple_embed_dim != hidden_size`).
    pub proj: Option<QuantLinear>,
    /// Optional causal depthwise convolution kernel `[ple_embed_dim * conv_kernel_size]`.
    pub conv_weight: Option<Vec<f32>>,
    /// Optional output `RMSNorm` (`[hidden_size]`).
    pub norm: Option<RmsNorm>,
}

impl Qwen4PleLayer {
    /// Validate `PLE` dimensions and weight buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on any inconsistent dimension.
    pub fn validate(&self) -> Result<()> {
        if self.table_size == 0
            || self.ple_embed_dim == 0
            || self.hidden_size == 0
            || self.ngram_size == 0
            || self.heads_per_ngram == 0
        {
            return Err(Error::InvalidShape(format!(
                "Qwen4PleLayer requires positive dims, got table={} ple={} hidden={} ngram={} heads={}",
                self.table_size,
                self.ple_embed_dim,
                self.hidden_size,
                self.ngram_size,
                self.heads_per_ngram
            )));
        }
        let expected_embed = self.table_size.saturating_mul(self.ple_embed_dim);
        if self.embed.len() != expected_embed {
            return Err(Error::InvalidShape(format!(
                "Qwen4PleLayer embed len {} != expected {expected_embed}",
                self.embed.len()
            )));
        }
        if self.proj.is_none() && self.ple_embed_dim != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "Qwen4PleLayer requires proj when ple_embed_dim ({}) != hidden_size ({})",
                self.ple_embed_dim, self.hidden_size
            )));
        }
        if let Some(ref conv) = self.conv_weight {
            let expected_conv = self.ple_embed_dim.saturating_mul(self.conv_kernel_size);
            if self.conv_kernel_size == 0 || conv.len() != expected_conv {
                return Err(Error::InvalidShape(format!(
                    "Qwen4PleLayer conv_weight len {} != expected {expected_conv}",
                    conv.len()
                )));
            }
        }
        Ok(())
    }

    /// Compute the per-token `[hidden_size]` `PLE` residual vector from the rolling token window
    /// and update the optional causal depthwise conv buffer in-place.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if output slice length mismatches `hidden_size`.
    pub fn step_token(
        &self,
        recent_tokens: &[u32],
        conv_history: &mut Vec<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        self.validate()?;
        if out.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "Qwen4PleLayer output len {} != hidden_size {}",
                out.len(),
                self.hidden_size
            )));
        }

        let ple_dim = self.ple_embed_dim;
        let table_u64 = u64::try_from(self.table_size).map_err(|err| {
            Error::InvalidShape(format!("Qwen4PleLayer table_size overflow: {err}"))
        })?;
        let heads_u32 = u32::try_from(self.heads_per_ngram)
            .map_err(|err| Error::InvalidShape(format!("Qwen4PleLayer heads overflow: {err}")))?;
        let inv_heads = 1.0_f64 / f64::from(heads_u32);

        let mut ngram_accum = vec![ZERO_F64; ple_dim];
        let win_len = recent_tokens.len();
        let start = win_len.saturating_sub(self.ngram_size);
        let window = recent_tokens.get(start..).unwrap_or(recent_tokens);

        for head_idx in 0..self.heads_per_ngram {
            let head_seed = u64::try_from(head_idx)
                .map_err(|err| Error::InvalidShape(format!("head_idx overflow: {err}")))?
                .wrapping_add(1)
                .wrapping_mul(NGRAM_HASH_HEAD_MULT);
            let mut hash_acc = NGRAM_HASH_MIX_BASE ^ head_seed;
            for &tok in window {
                hash_acc = hash_acc
                    .wrapping_mul(NGRAM_HASH_STEP_MULT)
                    .wrapping_add(u64::from(tok).wrapping_add(1));
                hash_acc ^= hash_acc >> 29;
            }
            let bucket_u64 = hash_acc % table_u64;
            let bucket = usize::try_from(bucket_u64)
                .map_err(|err| Error::InvalidShape(format!("bucket overflow: {err}")))?;
            let row_off = bucket.saturating_mul(ple_dim);
            let row = self
                .embed
                .get(row_off..row_off + ple_dim)
                .ok_or_else(|| Error::InvalidShape("Qwen4PleLayer embed bucket OOB".to_owned()))?;
            for (acc, &val) in ngram_accum.iter_mut().zip(row.iter()) {
                *acc += f64::from(val) * inv_heads;
            }
        }

        let mut ple_vec: Vec<f32> = ngram_accum
            .into_iter()
            .map(|v| f64_to_f32_lossy(v, ZERO_F32))
            .collect();

        if let Some(ref conv_w) = self.conv_weight {
            let kernel = self.conv_kernel_size;
            let frames = kernel.saturating_sub(1);
            let needed = frames.saturating_mul(ple_dim);
            if conv_history.len() != needed {
                conv_history.clear();
                conv_history.resize(needed, ZERO_F32);
            }
            let mut conv_out = vec![ZERO_F32; ple_dim];
            for (ch, dst) in conv_out.iter_mut().enumerate() {
                let w_base = ch.saturating_mul(kernel);
                let mut sum = ZERO_F32;
                for frame_idx in 0..frames {
                    let hist = *conv_history.get(frame_idx * ple_dim + ch).ok_or_else(|| {
                        Error::InvalidShape("Qwen4 PLE conv history OOB".to_owned())
                    })?;
                    let tap = *conv_w
                        .get(w_base + frame_idx)
                        .ok_or_else(|| Error::InvalidShape("Qwen4 PLE conv tap OOB".to_owned()))?;
                    sum = hist.mul_add(tap, sum);
                }
                let cur_val = *ple_vec
                    .get(ch)
                    .ok_or_else(|| Error::InvalidShape("Qwen4 PLE cur val OOB".to_owned()))?;
                let cur_tap = *conv_w
                    .get(w_base + frames)
                    .ok_or_else(|| Error::InvalidShape("Qwen4 PLE cur tap OOB".to_owned()))?;
                *dst = cur_val.mul_add(cur_tap, sum);

                for frame_idx in 0..frames.saturating_sub(1) {
                    let next_v = *conv_history
                        .get((frame_idx + 1) * ple_dim + ch)
                        .ok_or_else(|| Error::InvalidShape("Qwen4 PLE shift src OOB".to_owned()))?;
                    let slot = conv_history
                        .get_mut(frame_idx * ple_dim + ch)
                        .ok_or_else(|| Error::InvalidShape("Qwen4 PLE shift dst OOB".to_owned()))?;
                    *slot = next_v;
                }
                if frames > 0 {
                    let tail = conv_history
                        .get_mut((frames - 1) * ple_dim + ch)
                        .ok_or_else(|| {
                            Error::InvalidShape("Qwen4 PLE shift tail OOB".to_owned())
                        })?;
                    *tail = cur_val;
                }
            }
            ple_vec = conv_out;
        }

        if let Some(ref proj) = self.proj {
            proj.forward(&ple_vec, out);
        } else {
            out.copy_from_slice(&ple_vec);
        }
        if let Some(ref norm) = self.norm {
            norm.forward_inplace(out);
        }
        Ok(())
    }
}

/// Runtime weights for a `Qwen4` sparse Lightning Indexer attached to a `full_attention` layer.
#[derive(Debug, Clone)]
pub struct Qwen4IndexerLayer {
    /// Maximum number of retained KV positions (`indexer_budget`, e.g. `2048`).
    pub budget: usize,
    /// Tokens compressed per indexer cell (`indexer_compress_ratio`, e.g. `4`).
    pub compress_ratio: usize,
    /// Per-head indexer dimension (`indexer_head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Number of indexer KV heads (`indexer_kv_heads`, e.g. `1`).
    pub kv_heads: usize,
    /// Number of indexer query heads (`indexer_n_heads`, e.g. `4`).
    pub n_heads: usize,
    /// Ordinal index among all indexed `full_attention` layers in the model.
    pub indexer_ordinal: usize,
    /// Total number of indexed `full_attention` layers in the model.
    pub total_indexed_layers: usize,
    /// Query projection `[n_heads * head_dim, hidden_size]`.
    pub q_proj: QuantLinear,
    /// Key projection `[kv_heads * head_dim, hidden_size]`.
    pub k_proj: QuantLinear,
    /// Optional per-head importance weight projection `[n_heads, hidden_size]`.
    pub weights_proj: Option<QuantLinear>,
}

impl Qwen4IndexerLayer {
    /// Record the current token's indexer key into `key_store` and, when `attended_tokens > budget`,
    /// return the sorted sparse KV positions selected by compressed-cell `ReLU` scoring.
    ///
    /// Returns `Ok(None)` when `attended_tokens <= budget` (full dense attention fits within budget).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid indexer geometry.
    pub fn record_and_select_positions(
        &self,
        h_norm: &[f32],
        attended_tokens: usize,
        key_store: &mut Vec<f32>,
    ) -> Result<Option<Vec<usize>>> {
        if self.budget == 0
            || self.compress_ratio == 0
            || self.head_dim == 0
            || self.kv_heads == 0
            || self.n_heads == 0
            || self.total_indexed_layers == 0
        {
            return Err(Error::InvalidShape(
                "Qwen4IndexerLayer requires positive geometry parameters".to_owned(),
            ));
        }
        if attended_tokens == 0 {
            return Ok(None);
        }

        let key_dim = self.kv_heads.saturating_mul(self.head_dim);
        let q_dim = self.n_heads.saturating_mul(self.head_dim);
        let token_stride = self.total_indexed_layers.saturating_mul(key_dim);
        let cur_pos = attended_tokens.saturating_sub(1);

        if cur_pos == 0 && self.indexer_ordinal == 0 {
            key_store.clear();
        }
        let needed_len = attended_tokens.saturating_mul(token_stride);
        if key_store.len() < needed_len {
            key_store.resize(needed_len, ZERO_F32);
        }

        let mut ik_cur = vec![ZERO_F32; key_dim];
        self.k_proj.forward(h_norm, &mut ik_cur);
        let write_off = cur_pos
            .saturating_mul(token_stride)
            .saturating_add(self.indexer_ordinal.saturating_mul(key_dim));
        let dst = key_store
            .get_mut(write_off..write_off + key_dim)
            .ok_or_else(|| {
                Error::InvalidShape("Qwen4IndexerLayer key_store write OOB".to_owned())
            })?;
        dst.copy_from_slice(&ik_cur);

        if attended_tokens <= self.budget {
            return Ok(None);
        }

        let mut iq = vec![ZERO_F32; q_dim];
        self.q_proj.forward(h_norm, &mut iq);
        let head_weights = if let Some(ref wp) = self.weights_proj {
            let mut weights = vec![ZERO_F32; self.n_heads];
            wp.forward(h_norm, &mut weights);
            weights
        } else {
            vec![ONE_F32; self.n_heads]
        };

        let ratio = self.compress_ratio;
        let num_cells = attended_tokens.div_ceil(ratio);
        let last_cell = num_cells.saturating_sub(1);
        let mut cell_mean = vec![ZERO_F32; key_dim];
        let mut scored_cells: Vec<(usize, f32)> = Vec::with_capacity(last_cell);

        for cell_idx in 0..last_cell {
            let tok_start = cell_idx.saturating_mul(ratio);
            let tok_end = tok_start.saturating_add(ratio).min(attended_tokens);
            let count_u32 = u32::try_from(tok_end.saturating_sub(tok_start))
                .map_err(|err| Error::InvalidShape(format!("cell count overflow: {err}")))?;
            let inv_count = f64_to_f32_lossy(1.0_f64 / f64::from(count_u32), ONE_F32);
            cell_mean.fill(ZERO_F32);
            for tok_idx in tok_start..tok_end {
                let off = tok_idx
                    .saturating_mul(token_stride)
                    .saturating_add(self.indexer_ordinal.saturating_mul(key_dim));
                if let Some(k_row) = key_store.get(off..off + key_dim) {
                    for (acc, &kv) in cell_mean.iter_mut().zip(k_row.iter()) {
                        *acc = kv.mul_add(inv_count, *acc);
                    }
                }
            }

            let mut score = ZERO_F32;
            for (q_head_idx, q_slice) in iq.chunks_exact(self.head_dim).enumerate() {
                let kv_head_idx = q_head_idx % self.kv_heads;
                let k_off = kv_head_idx.saturating_mul(self.head_dim);
                let k_slice = cell_mean.get(k_off..k_off + self.head_dim).ok_or_else(|| {
                    Error::InvalidShape("Qwen4IndexerLayer cell_mean OOB".to_owned())
                })?;
                let dot: f32 = q_slice
                    .iter()
                    .zip(k_slice.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                let w_h = *head_weights.get(q_head_idx).ok_or_else(|| {
                    Error::InvalidShape("Qwen4IndexerLayer head_weights OOB".to_owned())
                })?;
                score = w_h.mul_add(dot.max(ZERO_F32), score);
            }
            scored_cells.push((cell_idx, score));
        }

        scored_cells.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_cells = self.budget.div_ceil(ratio).max(1);
        let mut chosen_cells: Vec<usize> = Vec::with_capacity(max_cells);
        chosen_cells.push(last_cell);
        for &(cell_idx, _) in scored_cells.iter().take(max_cells.saturating_sub(1)) {
            chosen_cells.push(cell_idx);
        }
        chosen_cells.sort_unstable();

        let mut positions: Vec<usize> = Vec::with_capacity(self.budget);
        for cell_idx in chosen_cells {
            let tok_start = cell_idx.saturating_mul(ratio);
            let tok_end = tok_start.saturating_add(ratio).min(attended_tokens);
            for pos in tok_start..tok_end {
                positions.push(pos);
            }
        }
        if positions.len() > self.budget {
            let excess = positions.len().saturating_sub(self.budget);
            positions.drain(0..excess);
        }
        if positions.last().copied() != Some(cur_pos) {
            if let Some(last_slot) = positions.last_mut() {
                *last_slot = cur_pos;
            } else {
                positions.push(cur_pos);
            }
        }
        Ok(Some(positions))
    }
}

fn linear_is_bonsai_ternary(lin: &QuantLinear) -> bool {
    matches!(
        lin.repacked_tile_4x8(),
        Some(crate::modules::linear::RepackedTiles::BonsaiTernary(_))
    )
}

fn dsv4_out_proj_is_bonsai(out_proj: &super::DeepSeekV4OutputProj) -> bool {
    if linear_is_bonsai_ternary(&out_proj.o_b_proj) {
        return true;
    }
    match &out_proj.o_a_proj {
        super::DeepSeekV4OProjDown::Dense(p) => linear_is_bonsai_ternary(p),
        super::DeepSeekV4OProjDown::Grouped(blocks) => blocks.iter().any(linear_is_bonsai_ternary),
    }
}

fn arch_ext_has_bonsai_ternary(ext: &super::ArchRuntimeExt) -> bool {
    let sc_hit =
        ext.short_conv_layers.iter().flatten().any(|sc| {
            linear_is_bonsai_ternary(&sc.in_proj) || linear_is_bonsai_ternary(&sc.out_proj)
        });
    let dsv4_hit = ext.dsv4_attn_layers.iter().flatten().any(|d| match d {
        super::DeepSeekV4AttnLayer::MlaLowRankOut { o_proj } => dsv4_out_proj_is_bonsai(o_proj),
        super::DeepSeekV4AttnLayer::MqaWkv(w) => {
            linear_is_bonsai_ternary(&w.q_a_proj)
                || linear_is_bonsai_ternary(&w.q_b_proj)
                || linear_is_bonsai_ternary(&w.wkv)
                || dsv4_out_proj_is_bonsai(&w.o_proj)
        }
    });
    let ple_hit = ext
        .qwen4_ple_layers
        .iter()
        .flatten()
        .any(|p| p.proj.as_ref().is_some_and(linear_is_bonsai_ternary));
    let idx_hit = ext.qwen4_indexer_layers.iter().flatten().any(|idx| {
        linear_is_bonsai_ternary(&idx.q_proj)
            || linear_is_bonsai_ternary(&idx.k_proj)
            || idx
                .weights_proj
                .as_ref()
                .is_some_and(linear_is_bonsai_ternary)
    });
    sc_hit || dsv4_hit || ple_hit || idx_hit
}

/// Complete check across every linear weight on [`super::Model`] — including routed `MoE` experts,
/// all `GQA`/`KDA`/`MLA` auxiliary projections (`head_attn_gate_proj`, `f_proj`, `b_proj`, `g_proj`,
/// `q_b_proj`, `kv_b_proj`), `ArchRuntimeExt` (`LFM3` short-conv, `DeepSeek-V4` `o_a_proj`/`o_b_proj`,
/// `Qwen4` `PLE`/indexer), and `Qwen3-TTS` `code_predictor` heads (`Track L208.C`).
#[must_use]
pub(crate) fn model_has_bonsai_ternary_weights(model: &super::Model) -> bool {
    if linear_is_bonsai_ternary(&model.word_embeddings) || linear_is_bonsai_ternary(&model.lm_head)
    {
        return true;
    }
    let layer_hit = model.layers.iter().filter(|l| l.is_active()).any(|layer| {
        let attn_hit = match &layer.attention {
            super::AttentionModule::Gqa(g) => {
                linear_is_bonsai_ternary(&g.q_proj)
                    || linear_is_bonsai_ternary(&g.k_proj)
                    || linear_is_bonsai_ternary(&g.v_proj)
                    || linear_is_bonsai_ternary(&g.o_proj)
                    || g.head_attn_gate_proj
                        .as_ref()
                        .is_some_and(linear_is_bonsai_ternary)
            }
            super::AttentionModule::Kda(k) => {
                linear_is_bonsai_ternary(&k.q_proj)
                    || linear_is_bonsai_ternary(&k.k_proj)
                    || linear_is_bonsai_ternary(&k.v_proj)
                    || linear_is_bonsai_ternary(&k.f_proj)
                    || linear_is_bonsai_ternary(&k.b_proj)
                    || linear_is_bonsai_ternary(&k.g_proj)
                    || linear_is_bonsai_ternary(&k.o_proj)
            }
            super::AttentionModule::Mla(m) => {
                linear_is_bonsai_ternary(&m.q_a_proj)
                    || linear_is_bonsai_ternary(&m.q_b_proj)
                    || linear_is_bonsai_ternary(&m.kv_a_proj_with_mqa)
                    || linear_is_bonsai_ternary(&m.kv_b_proj)
                    || m.g_proj.as_ref().is_some_and(linear_is_bonsai_ternary)
                    || linear_is_bonsai_ternary(&m.dense)
            }
            super::AttentionModule::Mamba2(_) | super::AttentionModule::Rwkv7(_) => false,
        };
        let mlp_hit = match &layer.mlp {
            super::MlpModule::Dense(d) => {
                linear_is_bonsai_ternary(&d.gate_proj)
                    || linear_is_bonsai_ternary(&d.up_proj)
                    || linear_is_bonsai_ternary(&d.down_proj)
            }
            super::MlpModule::Moe(m) => {
                linear_is_bonsai_ternary(&m.shared_gate_proj)
                    || linear_is_bonsai_ternary(&m.shared_up_proj)
                    || linear_is_bonsai_ternary(&m.shared_down_proj)
                    || m.experts.iter().any(|e| {
                        linear_is_bonsai_ternary(&e.gate_proj)
                            || linear_is_bonsai_ternary(&e.up_proj)
                            || linear_is_bonsai_ternary(&e.down_proj)
                    })
            }
        };
        attn_hit || mlp_hit
    });
    if layer_hit {
        return true;
    }
    if model
        .arch_ext
        .as_deref()
        .is_some_and(arch_ext_has_bonsai_ternary)
    {
        return true;
    }
    model.qwen3_tts_code_predictor.as_deref().is_some_and(|cp| {
        cp.lm_heads.iter().any(linear_is_bonsai_ternary)
            || cp.layers.iter().any(|cl| {
                linear_is_bonsai_ternary(&cl.attn.q_proj)
                    || linear_is_bonsai_ternary(&cl.attn.k_proj)
                    || linear_is_bonsai_ternary(&cl.attn.v_proj)
                    || linear_is_bonsai_ternary(&cl.attn.o_proj)
                    || linear_is_bonsai_ternary(&cl.mlp.gate_proj)
                    || linear_is_bonsai_ternary(&cl.mlp.up_proj)
                    || linear_is_bonsai_ternary(&cl.mlp.down_proj)
            })
    })
}
