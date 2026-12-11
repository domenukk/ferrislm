//! Training-mode forward pass (`forward_hidden_states`), prompt-plan packed sequence causal masking, and `chunked_cross_entropy` folding the `lm_head` projection (`L74.C.5`, `docs/design/training_and_quant.md` §4.4).

use flm_ops::kernels::{
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{ROPE_THETA_F32, ROTARY_DIM},
};

use crate::{
    dataset::{PackedSftBatch, SFT_IGNORE_INDEX},
    ops::Op,
    tape::Tape,
    trainer::{
        FrozenLinear4Bit, TinyCpuTrainer, TinyLayerWeights, apply_rope_interleaved_token,
        usize_to_f32_bounded,
    },
};

/// Intra-segment causal attention mixing scale for `TinyCpuTrainer` packed sequences.
const CAUSAL_CONTEXT_MIX_SCALE: f32 = 0.125;

/// Error returned when `SequenceMaskPlan` receives inconsistent lengths.
pub const ERR_INVALID_MASK_PLAN: &str =
    "SequenceMaskPlan received empty sequence or mismatched position/segment lengths";

/// Error returned when `chunked_cross_entropy` receives invalid dimensions, `chunk_size == 0`, or out-of-bounds target labels.
pub const ERR_INVALID_CHUNKED_CE_ARGS: &str = "chunked_cross_entropy requires non-empty hidden_states, chunk_size >= 1, and matching labels length";

/// Causal mask and per-position RoPE / segment plan for single or packed training sequences (`docs/design/training_and_quant.md` §4.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceMaskPlan {
    /// Per-token position IDs (`0..segment_len` reset at every packed segment boundary).
    pub position_ids: Vec<u32>,
    /// Packed segment index (`0..num_segments`) for each token position.
    pub segment_ids: Vec<u32>,
    /// Number of valid non-padding tokens in the sequence (`<= position_ids.len`).
    pub valid_tokens: usize,
}

impl SequenceMaskPlan {
    /// Build a contiguous single-sequence causal plan for `seq_len` positions (`0..seq_len`).
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_MASK_PLAN`] if `seq_len == 0`.
    pub fn single_sequence(seq_len: usize) -> Result<Self, &'static str> {
        if seq_len == 0 {
            return Err(ERR_INVALID_MASK_PLAN);
        }
        let position_ids = (0..seq_len)
            .map(|i| u32::try_from(i).map_err(|_err| ERR_INVALID_MASK_PLAN))
            .collect::<Result<Vec<u32>, &'static str>>()?;
        Ok(Self {
            position_ids,
            segment_ids: vec![0; seq_len],
            valid_tokens: seq_len,
        })
    }

    /// Build a packed causal mask plan from a [`PackedSftBatch`], preserving `sequence_ids` and `position_ids` resets.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_MASK_PLAN`] if `batch.input_ids` is empty or `position_ids` / `sequence_ids` length mismatches.
    pub fn from_packed_batch(batch: &PackedSftBatch) -> Result<Self, &'static str> {
        let total_len = batch.input_ids.len();
        if total_len == 0
            || batch.position_ids.len() != total_len
            || batch.sequence_ids.len() != total_len
            || batch.valid_tokens > total_len
        {
            return Err(ERR_INVALID_MASK_PLAN);
        }
        Ok(Self {
            position_ids: batch.position_ids.clone(),
            segment_ids: batch.sequence_ids.clone(),
            valid_tokens: batch.valid_tokens,
        })
    }

    /// Sequence length covered by this mask plan.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.position_ids.len()
    }

    /// Returns `true` iff `seq_len > 0` and `position_ids`, `segment_ids`, and `valid_tokens` match `seq_len`.
    #[must_use]
    pub const fn is_valid_for_seq_len(&self, seq_len: usize) -> bool {
        seq_len > 0
            && self.position_ids.len() == seq_len
            && self.segment_ids.len() == seq_len
            && self.valid_tokens <= seq_len
    }

    /// Returns `true` iff `query_pos` is allowed to attend to `key_pos` (causal, non-padding, and within the same packed segment).
    #[must_use]
    pub fn can_attend(&self, query_pos: usize, key_pos: usize) -> bool {
        query_pos < self.valid_tokens
            && key_pos <= query_pos
            && self.segment_ids.get(query_pos) == self.segment_ids.get(key_pos)
    }

    /// Returns `true` iff `valid_tokens <= segment_ids.len()` and `segment_ids[..valid_tokens]` is sorted, enabling $O(1)$ causal peer range lookup.
    #[must_use]
    pub fn has_contiguous_segments(&self) -> bool {
        self.segment_ids
            .get(..self.valid_tokens)
            .is_some_and(<[u32]>::is_sorted)
    }

    pub(crate) fn mix_causal_peers(
        &self,
        t: usize,
        hidden_size: usize,
        contiguous_seg_start: &mut Option<usize>,
        per_pos_attn: &[f32],
        mixed_attn: &mut [f32],
    ) {
        if let Some(cur_attn) = per_pos_attn.get(t * hidden_size..(t + 1) * hidden_size) {
            mixed_attn.copy_from_slice(cur_attn);
        } else {
            mixed_attn.fill(0.0);
        }
        let max_peers = per_pos_attn.len().div_euclid(hidden_size);
        let peer_end = if t < self.valid_tokens {
            t.min(max_peers)
        } else {
            0
        };
        if let Some(seg_start) = contiguous_seg_start {
            if t > 0 && self.segment_ids.get(t) != self.segment_ids.get(t - 1) {
                *seg_start = t;
            }
            let causal_peers = peer_end.saturating_sub(*seg_start);
            if causal_peers > 0
                && let Some(peers) =
                    per_pos_attn.get(*seg_start * hidden_size..peer_end * hidden_size)
            {
                let peer_weight = CAUSAL_CONTEXT_MIX_SCALE / usize_to_f32_bounded(causal_peers);
                for peer_vec in peers.chunks_exact(hidden_size) {
                    for (m_d, &p_d) in mixed_attn.iter_mut().zip(peer_vec) {
                        *m_d += peer_weight * p_d;
                    }
                }
            }
        } else {
            let causal_peers = (0..peer_end).filter(|&k| self.can_attend(t, k)).count();
            if causal_peers > 0 {
                let peer_weight = CAUSAL_CONTEXT_MIX_SCALE / usize_to_f32_bounded(causal_peers);
                for k in (0..peer_end).filter(|&k| self.can_attend(t, k)) {
                    if let Some(peer_vec) = per_pos_attn.get(k * hidden_size..(k + 1) * hidden_size)
                    {
                        for (m_d, &p_d) in mixed_attn.iter_mut().zip(peer_vec) {
                            *m_d += peer_weight * p_d;
                        }
                    }
                }
            }
        }
    }

    /// Exact backward Jacobian transpose ($J^T$) of [`Self::mix_causal_peers`].
    pub(crate) fn accumulate_causal_peers_backward(
        &self,
        hidden_size: usize,
        d_mixed: &[f32],
        d_per_pos: &mut [f32],
    ) {
        d_per_pos.copy_from_slice(d_mixed);
        if hidden_size == 0 {
            return;
        }
        let seq_len = d_mixed.len().div_euclid(hidden_size);
        let valid_end = self.valid_tokens.min(seq_len);
        if self.has_contiguous_segments() {
            let mut seg_start = 0_usize;
            for t in 0..valid_end {
                if t > 0 && self.segment_ids.get(t) != self.segment_ids.get(t - 1) {
                    seg_start = t;
                }
                let causal_peers = t.saturating_sub(seg_start);
                if causal_peers > 0
                    && let (Some(dm_t), Some(peer_region)) = (
                        d_mixed.get(t * hidden_size..(t + 1) * hidden_size),
                        d_per_pos.get_mut(seg_start * hidden_size..t * hidden_size),
                    )
                {
                    let peer_weight = CAUSAL_CONTEXT_MIX_SCALE / usize_to_f32_bounded(causal_peers);
                    for peer_dst in peer_region.chunks_exact_mut(hidden_size) {
                        for (dp_d, &dm_d) in peer_dst.iter_mut().zip(dm_t) {
                            *dp_d += peer_weight * dm_d;
                        }
                    }
                }
            }
        } else {
            for t in 0..valid_end {
                let causal_peers = (0..t).filter(|&k| self.can_attend(t, k)).count();
                if causal_peers > 0
                    && let Some(dm_t) = d_mixed.get(t * hidden_size..(t + 1) * hidden_size)
                {
                    let peer_weight = CAUSAL_CONTEXT_MIX_SCALE / usize_to_f32_bounded(causal_peers);
                    for k in (0..t).filter(|&k| self.can_attend(t, k)) {
                        if let Some(peer_dst) =
                            d_per_pos.get_mut(k * hidden_size..(k + 1) * hidden_size)
                        {
                            for (dp_d, &dm_d) in peer_dst.iter_mut().zip(dm_t) {
                                *dp_d += peer_weight * dm_d;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Configuration for [`chunked_cross_entropy_forward_backward`] (`docs/design/training_and_quant.md` §4.4, §4.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkedCrossEntropyConfig {
    /// Maximum number of token positions evaluated per logit chunk (`max_live_logit_elements <= chunk_size * vocab_size`).
    pub chunk_size: usize,
    /// Target token label masked from the loss (`SFT_IGNORE_INDEX = -100`).
    pub ignore_index: i32,
    /// Optional label smoothing factor in `[0.0, 1.0)`.
    pub label_smoothing: f32,
}

impl Default for ChunkedCrossEntropyConfig {
    fn default() -> Self {
        Self {
            chunk_size: 4,
            ignore_index: SFT_IGNORE_INDEX,
            label_smoothing: 0.0,
        }
    }
}

/// Result of [`chunked_cross_entropy_forward_backward`] or [`unchunked_cross_entropy_reference`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkedCrossEntropyReport {
    /// Mean negative log-likelihood over all unmasked positions (`labels[t] != ignore_index`).
    pub loss: f32,
    /// Count of unmasked positions (`labels[t] != ignore_index`).
    pub active_tokens: usize,
    /// Gradient w.r.t. `hidden_states` (`[seq_len, hidden_size]`).
    pub d_hidden: Vec<f32>,
    /// Optional gradient w.r.t. dense `lm_head` weights (`[vocab_size, hidden_size]`) when `compute_d_lm_head` is requested.
    pub d_lm_head: Option<Vec<f32>>,
    /// Largest live logit buffer (in `f32` elements) allocated at any instant during the call.
    pub peak_live_logit_elements: usize,
}

/// Linear projection provider for `lm_head` (`FrozenLinear4Bit` in `QLoRA` or dense `f32` `[vocab_size, hidden_size]` in full/head training).
#[derive(Debug, Clone)]
pub enum LmHeadProjection<'a> {
    /// Frozen 4-bit quantized `lm_head` (`[vocab_size, hidden_size]`).
    Frozen4Bit(&'a FrozenLinear4Bit),
    /// Dense `f32` `lm_head` (`[vocab_size, hidden_size]`), optionally accumulating `d_lm_head`.
    DenseF32 {
        /// Row-major weight matrix `[vocab_size, hidden_size]`.
        weights: &'a [f32],
        /// Vocabulary size (`out_features`).
        vocab_size: usize,
        /// Hidden size (`in_features`).
        hidden_size: usize,
        /// Whether to compute `d_lm_head` (`[vocab_size, hidden_size]`).
        accumulate_weight_grad: bool,
    },
}

impl LmHeadProjection<'_> {
    /// Output vocabulary size (`out_features`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        match self {
            Self::Frozen4Bit(linear) => linear.out_features,
            Self::DenseF32 { vocab_size, .. } => *vocab_size,
        }
    }

    /// Input hidden dimension (`in_features`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        match self {
            Self::Frozen4Bit(linear) => linear.in_features,
            Self::DenseF32 { hidden_size, .. } => *hidden_size,
        }
    }

    fn forward_position(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Frozen4Bit(linear) => linear.forward_token(x, out),
            Self::DenseF32 {
                weights,
                vocab_size,
                hidden_size,
                ..
            } => {
                if *hidden_size == 0 {
                    return;
                }
                for (out_v, row) in out
                    .iter_mut()
                    .take(*vocab_size)
                    .zip(weights.chunks_exact(*hidden_size))
                {
                    *out_v = row.iter().zip(x.iter()).map(|(&w, &xi)| w * xi).sum();
                }
            }
        }
    }

    fn backward_position(&self, x: &[f32], dy: &[f32], dx: &mut [f32], d_w: Option<&mut [f32]>) {
        match self {
            Self::Frozen4Bit(linear) => {
                dx.fill(0.0);
                linear.backward_input_accumulate(dy, dx);
            }
            Self::DenseF32 {
                weights,
                vocab_size,
                hidden_size,
                ..
            } => {
                dx.fill(0.0);
                if *hidden_size == 0 {
                    return;
                }
                for (&g, row) in dy
                    .iter()
                    .take(*vocab_size)
                    .zip(weights.chunks_exact(*hidden_size))
                {
                    if g == 0.0 {
                        continue;
                    }
                    for (dx_i, &w_i) in dx.iter_mut().zip(row.iter()) {
                        *dx_i += g * w_i;
                    }
                }
                if let Some(dw_buf) = d_w {
                    for (&g, dw_row) in dy
                        .iter()
                        .take(*vocab_size)
                        .zip(dw_buf.chunks_exact_mut(*hidden_size))
                    {
                        if g == 0.0 {
                            continue;
                        }
                        for (dw_i, &x_i) in dw_row.iter_mut().zip(x.iter()) {
                            *dw_i += g * x_i;
                        }
                    }
                }
            }
        }
    }
}

fn evaluate_position_cross_entropy_in_place(
    logits_slice: &mut [f32],
    target: usize,
    inv_active: f32,
    eps_smooth: f32,
    smooth_uniform: f32,
    v_f32: f32,
) -> f32 {
    let max_logit = logits_slice
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    for val in logits_slice.iter_mut() {
        let e = (*val - max_logit).exp();
        *val = e;
        sum_exp += e;
    }
    let target_exp = logits_slice.get(target).copied().unwrap_or(0.0);
    let target_prob = target_exp / sum_exp;
    let target_log_prob = target_prob.max(1e-30).ln();
    let loss_contrib = if eps_smooth > 0.0 {
        let mut mean_log_prob = 0.0_f32;
        for &exp_val in logits_slice.iter() {
            let lp = (exp_val / sum_exp).max(1e-30).ln();
            mean_log_prob += lp;
        }
        mean_log_prob /= v_f32;
        let nll = -((1.0 - eps_smooth) * target_log_prob + eps_smooth * mean_log_prob);
        nll * inv_active
    } else {
        -target_log_prob * inv_active
    };

    for (cls, exp_val) in logits_slice.iter_mut().enumerate() {
        let prob = *exp_val / sum_exp;
        let target_mass = if cls == target {
            (1.0 - eps_smooth) + smooth_uniform
        } else {
            smooth_uniform
        };
        *exp_val = (prob - target_mass) * inv_active;
    }
    loss_contrib
}

fn checked_active_label(
    lbl: i32,
    ignore_index: i32,
    vocab_size: usize,
) -> Result<Option<usize>, &'static str> {
    if lbl == ignore_index {
        return Ok(None);
    }
    let Ok(target) = usize::try_from(lbl) else {
        return Err(ERR_INVALID_CHUNKED_CE_ARGS);
    };
    if target >= vocab_size {
        return Err(ERR_INVALID_CHUNKED_CE_ARGS);
    }
    Ok(Some(target))
}

fn validate_and_count_active_labels(
    labels: &[i32],
    ignore_index: i32,
    vocab_size: usize,
) -> Result<usize, &'static str> {
    let mut active_tokens = 0_usize;
    for &lbl in labels {
        if checked_active_label(lbl, ignore_index, vocab_size)?.is_some() {
            active_tokens += 1;
        }
    }
    Ok(active_tokens)
}

fn init_dense_lm_head_grad(lm_head: &LmHeadProjection<'_>, v: usize, h: usize) -> Option<Vec<f32>> {
    match lm_head {
        LmHeadProjection::DenseF32 {
            accumulate_weight_grad: true,
            ..
        } => Some(vec![0.0_f32; v * h]),
        LmHeadProjection::Frozen4Bit(_) | LmHeadProjection::DenseF32 { .. } => None,
    }
}

/// Fused chunked cross-entropy forward + backward pass (`docs/design/training_and_quant.md` §4.4, §4.5).
///
/// Evaluates `lm_head` projections and log-softmax loss over at most `config.chunk_size` positions at a time so that
/// no `[seq_len, vocab_size]` logits buffer is ever allocated (`peak_live_logit_elements == chunk_size.min(seq_len) * vocab_size`).
///
/// # Errors
/// Returns [`ERR_INVALID_CHUNKED_CE_ARGS`] if `config.chunk_size == 0`, `hidden_states` length is not `labels.len * hidden_size`, `label_smoothing` is outside `[0.0, 1.0)`, or any unmasked label is outside `0..vocab_size`.
pub fn chunked_cross_entropy_forward_backward(
    hidden_states: &[f32],
    lm_head: &LmHeadProjection<'_>,
    labels: &[i32],
    config: ChunkedCrossEntropyConfig,
) -> Result<ChunkedCrossEntropyReport, &'static str> {
    let seq_len = labels.len();
    let h = lm_head.hidden_size();
    let v = lm_head.vocab_size();
    if seq_len == 0
        || h == 0
        || v == 0
        || config.chunk_size == 0
        || hidden_states.len() != seq_len * h
        || !(0.0..1.0).contains(&config.label_smoothing)
    {
        return Err(ERR_INVALID_CHUNKED_CE_ARGS);
    }

    let active_tokens = validate_and_count_active_labels(labels, config.ignore_index, v)?;
    let max_chunk_positions = config.chunk_size.min(seq_len);
    let peak_live_logit_elements = max_chunk_positions * v;
    let mut chunk_logits = vec![0.0_f32; peak_live_logit_elements];
    let mut d_hidden = vec![0.0_f32; seq_len * h];
    let mut d_lm_head = init_dense_lm_head_grad(lm_head, v, h);

    if active_tokens == 0 {
        return Ok(ChunkedCrossEntropyReport {
            loss: 0.0,
            active_tokens: 0,
            d_hidden,
            d_lm_head,
            peak_live_logit_elements,
        });
    }

    let inv_active = 1.0 / usize_to_f32_bounded(active_tokens);
    let v_f32 = usize_to_f32_bounded(v);
    let eps_smooth = config.label_smoothing;
    let smooth_uniform = eps_smooth / v_f32;
    let mut total_loss = 0.0_f32;

    let mut chunk_start = 0_usize;
    while chunk_start < seq_len {
        let chunk_len = (seq_len - chunk_start).min(config.chunk_size);
        for local_idx in 0..chunk_len {
            let pos = chunk_start + local_idx;
            let Some(&lbl) = labels.get(pos) else {
                continue;
            };
            if checked_active_label(lbl, config.ignore_index, v)?.is_none() {
                continue;
            }
            if let (Some(h_pos), Some(logits_slice)) = (
                hidden_states.get(pos * h..(pos + 1) * h),
                chunk_logits.get_mut(local_idx * v..(local_idx + 1) * v),
            ) {
                lm_head.forward_position(h_pos, logits_slice);
            }
        }

        for local_idx in 0..chunk_len {
            let pos = chunk_start + local_idx;
            let Some(&lbl) = labels.get(pos) else {
                continue;
            };
            let Some(target) = checked_active_label(lbl, config.ignore_index, v)? else {
                continue;
            };
            let (Some(logits_slice), Some(h_pos), Some(dh_pos)) = (
                chunk_logits.get_mut(local_idx * v..(local_idx + 1) * v),
                hidden_states.get(pos * h..(pos + 1) * h),
                d_hidden.get_mut(pos * h..(pos + 1) * h),
            ) else {
                continue;
            };
            total_loss += evaluate_position_cross_entropy_in_place(
                logits_slice,
                target,
                inv_active,
                eps_smooth,
                smooth_uniform,
                v_f32,
            );
            lm_head.backward_position(h_pos, logits_slice, dh_pos, d_lm_head.as_deref_mut());
        }

        chunk_start += chunk_len;
    }

    Ok(ChunkedCrossEntropyReport {
        loss: total_loss,
        active_tokens,
        d_hidden,
        d_lm_head,
        peak_live_logit_elements,
    })
}

/// Unchunked CPU reference cross-entropy that materializes the entire `[seq_len, vocab_size]` logit matrix (`docs/design/training_and_quant.md` §4.4).
///
/// Used in tests to prove that [`chunked_cross_entropy_forward_backward`] produces identical scalar loss and gradients (`d_hidden`, `d_lm_head`) while keeping `peak_live_logit_elements <= chunk_size * vocab_size`.
///
/// # Errors
/// Returns [`ERR_INVALID_CHUNKED_CE_ARGS`] if dimensions, smoothing parameters, or unmasked labels are invalid.
pub fn unchunked_cross_entropy_reference(
    hidden_states: &[f32],
    lm_head: &LmHeadProjection<'_>,
    labels: &[i32],
    ignore_index: i32,
    label_smoothing: f32,
) -> Result<ChunkedCrossEntropyReport, &'static str> {
    let seq_len = labels.len();
    let h = lm_head.hidden_size();
    let v = lm_head.vocab_size();
    if seq_len == 0
        || h == 0
        || v == 0
        || hidden_states.len() != seq_len * h
        || !(0.0..1.0).contains(&label_smoothing)
    {
        return Err(ERR_INVALID_CHUNKED_CE_ARGS);
    }

    let active_tokens = validate_and_count_active_labels(labels, ignore_index, v)?;
    let peak_live_logit_elements = seq_len * v;
    let mut full_logits = vec![0.0_f32; peak_live_logit_elements];
    for (h_pos, logit_row) in hidden_states
        .chunks_exact(h)
        .zip(full_logits.chunks_exact_mut(v))
    {
        lm_head.forward_position(h_pos, logit_row);
    }

    let mut d_hidden = vec![0.0_f32; seq_len * h];
    let mut d_lm_head = init_dense_lm_head_grad(lm_head, v, h);

    if active_tokens == 0 {
        return Ok(ChunkedCrossEntropyReport {
            loss: 0.0,
            active_tokens: 0,
            d_hidden,
            d_lm_head,
            peak_live_logit_elements,
        });
    }

    let inv_active = 1.0 / usize_to_f32_bounded(active_tokens);
    let v_f32 = usize_to_f32_bounded(v);
    let smooth_uniform = label_smoothing / v_f32;
    let mut total_loss = 0.0_f32;
    let mut d_logits_full = full_logits;

    for (&lbl, d_row) in labels.iter().zip(d_logits_full.chunks_exact_mut(v)) {
        let Some(target) = checked_active_label(lbl, ignore_index, v)? else {
            d_row.fill(0.0);
            continue;
        };
        total_loss += evaluate_position_cross_entropy_in_place(
            d_row,
            target,
            inv_active,
            label_smoothing,
            smooth_uniform,
            v_f32,
        );
    }

    for (((&lbl, h_pos), d_row), dh_pos) in labels
        .iter()
        .zip(hidden_states.chunks_exact(h))
        .zip(d_logits_full.chunks_exact(v))
        .zip(d_hidden.chunks_exact_mut(h))
    {
        if checked_active_label(lbl, ignore_index, v)?.is_none() {
            continue;
        }
        lm_head.backward_position(h_pos, d_row, dh_pos, d_lm_head.as_deref_mut());
    }

    Ok(ChunkedCrossEntropyReport {
        loss: total_loss,
        active_tokens,
        d_hidden,
        d_lm_head,
        peak_live_logit_elements,
    })
}

pub(crate) struct LayerForwardScratch {
    pub(crate) x_norm1: Vec<f32>,
    pub(crate) per_pos_attn: Vec<f32>,
    pub(crate) mixed_attn: Vec<f32>,
    pub(crate) h_mid: Vec<f32>,
    pub(crate) x_norm2: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) swiglu: Vec<f32>,
    pub(crate) mlp_out: Vec<f32>,
}

impl LayerForwardScratch {
    pub(crate) fn new(seq_len: usize, hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            x_norm1: vec![0.0_f32; hidden_size],
            per_pos_attn: vec![0.0_f32; seq_len * hidden_size],
            mixed_attn: vec![0.0_f32; hidden_size],
            h_mid: vec![0.0_f32; hidden_size],
            x_norm2: vec![0.0_f32; hidden_size],
            gate: vec![0.0_f32; intermediate_size],
            up: vec![0.0_f32; intermediate_size],
            swiglu: vec![0.0_f32; intermediate_size],
            mlp_out: vec![0.0_f32; hidden_size],
        }
    }
}

impl TinyCpuTrainer {
    pub(crate) fn run_layer_forward_masked_with_scratch(
        &self,
        layer: &TinyLayerWeights,
        mask_plan: &SequenceMaskPlan,
        x_in: &[f32],
        x_out: &mut [f32],
        scratch: &mut LayerForwardScratch,
    ) {
        let hidden_size = self.config.hidden_size.max(1);
        let rms_norm_eps = self.config.rms_norm_eps;
        let (Some(attn_adapter), Some(down_adapter)) = (
            self.adapters.get(layer.attn_lora_idx),
            self.adapters.get(layer.down_lora_idx),
        ) else {
            return;
        };

        for ((x_tok, attn_slice), &pos_id_u32) in x_in
            .chunks_exact(hidden_size)
            .zip(scratch.per_pos_attn.chunks_exact_mut(hidden_size))
            .zip(mask_plan.position_ids.iter())
        {
            rmsnorm_cpu(
                x_tok,
                &layer.input_layernorm,
                rms_norm_eps,
                &mut scratch.x_norm1,
            );
            layer.attn_proj.forward_token(&scratch.x_norm1, attn_slice);
            attn_adapter.forward_add_token(&scratch.x_norm1, attn_slice);
            let pos_id = pos_id_u32 as usize;
            apply_rope_interleaved_token(attn_slice, pos_id);
        }

        let mut contiguous_seg_start = mask_plan.has_contiguous_segments().then_some(0_usize);
        for (t, (x_tok, out_tok)) in x_in
            .chunks_exact(hidden_size)
            .zip(x_out.chunks_exact_mut(hidden_size))
            .enumerate()
        {
            mask_plan.mix_causal_peers(
                t,
                hidden_size,
                &mut contiguous_seg_start,
                &scratch.per_pos_attn,
                &mut scratch.mixed_attn,
            );

            add_cpu(x_tok, &scratch.mixed_attn, &mut scratch.h_mid);
            rmsnorm_cpu(
                &scratch.h_mid,
                &layer.post_attention_layernorm,
                rms_norm_eps,
                &mut scratch.x_norm2,
            );
            layer
                .gate_proj
                .forward_token(&scratch.x_norm2, &mut scratch.gate);
            layer
                .up_proj
                .forward_token(&scratch.x_norm2, &mut scratch.up);
            swiglu_cpu(&scratch.gate, &scratch.up, &mut scratch.swiglu);

            layer
                .down_proj
                .forward_token(&scratch.swiglu, &mut scratch.mlp_out);
            down_adapter.forward_add_token(&scratch.swiglu, &mut scratch.mlp_out);
            add_cpu(&scratch.h_mid, &scratch.mlp_out, out_tok);
        }
    }

    fn record_layer_tape_ops(
        &self,
        tape: &mut Tape,
        layer: &TinyLayerWeights,
        eps: f32,
        rot_dim: usize,
        inter: usize,
        h: usize,
    ) {
        let layer_idx = layer.layer_idx;
        tape.record_op(Op::RmsNorm { layer_idx, eps }, Vec::new());
        tape.record_op(
            Op::Linear4Bit {
                lora: self.adapters.get(layer.attn_lora_idx).map(|a| a.lora_ref),
            },
            Vec::new(),
        );
        tape.record_op(
            Op::Rope {
                rotary_dim: rot_dim,
                theta: ROPE_THETA_F32,
            },
            Vec::new(),
        );
        tape.record_op(
            Op::AttentionGqa {
                layer_idx,
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: h,
            },
            Vec::new(),
        );
        tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
        tape.record_op(Op::RmsNorm { layer_idx, eps }, Vec::new());
        tape.record_op(Op::Linear4Bit { lora: None }, Vec::new());
        tape.record_op(Op::Linear4Bit { lora: None }, Vec::new());
        tape.record_op(
            Op::SwiGlu {
                intermediate_size: inter,
            },
            Vec::new(),
        );
        tape.record_op(
            Op::Linear4Bit {
                lora: self.adapters.get(layer.down_lora_idx).map(|a| a.lora_ref),
            },
            Vec::new(),
        );
        tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
    }

    /// Compute per-position final hidden states (`[seq_len, hidden_size]`) across all decoder layers and final `RMSNorm` without projecting through `lm_head` (`L74.C.5`, `docs/design/training_and_quant.md` §4.4).
    ///
    /// Respects packed sequence boundaries and per-segment `position_ids` via [`SequenceMaskPlan`], and records layer-boundary [`RecomputeSegment`](crate::tape::RecomputeSegment) checkpoints into `tape`.
    ///
    /// # Errors
    /// Returns an error if `tokens.is_empty`, `tokens.len != mask_plan.seq_len`, or `tape.saved` capacity does not match `tokens.len * hidden_size`.
    pub fn forward_hidden_states(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        mask_plan: &SequenceMaskPlan,
    ) -> Result<Vec<f32>, &'static str> {
        if !mask_plan.is_valid_for_seq_len(tokens.len()) {
            return Err(ERR_INVALID_MASK_PLAN);
        }
        tape.reset_step();

        let seq_len = tokens.len();
        let h = self.config.hidden_size.max(1);
        let inter = self.config.intermediate_size;
        let v = self.config.vocab_size.max(1);
        let eps = self.config.rms_norm_eps;
        let rot_dim = ROTARY_DIM.min(h) & !1;

        let mut current_h = vec![0.0_f32; seq_len * h];
        for (dst_tok, &tok_id) in current_h.chunks_exact_mut(h).zip(tokens.iter()) {
            let id = tok_id as usize;
            if id >= v {
                return Err("input token_id out of vocabulary bounds");
            }
            if let Some(emb) = self.embeddings.get(id * h..(id + 1) * h) {
                dst_tok.copy_from_slice(emb);
            }
        }
        tape.record_op(
            Op::Embedding {
                vocab_size: v,
                hidden_size: h,
            },
            Vec::new(),
        );

        let mut scratch = LayerForwardScratch::new(seq_len, h, inter);
        let mut next_h = vec![0.0_f32; seq_len * h];
        for layer in &self.layers {
            tape.begin_layer_segment(layer.layer_idx, &current_h)?;
            self.record_layer_tape_ops(tape, layer, eps, rot_dim, inter, h);
            self.run_layer_forward_masked_with_scratch(
                layer,
                mask_plan,
                &current_h,
                &mut next_h,
                &mut scratch,
            );
            tape.end_layer_segment();
            std::mem::swap(&mut current_h, &mut next_h);
        }

        let mut final_hidden = vec![0.0_f32; seq_len * h];
        for (in_tok, out_tok) in current_h
            .chunks_exact(h)
            .zip(final_hidden.chunks_exact_mut(h))
        {
            rmsnorm_cpu(in_tok, &self.final_norm, eps, out_tok);
        }
        Ok(final_hidden)
    }

    /// Run `forward_hidden_states` followed by `chunked_cross_entropy_forward_backward`, recording `Op::ChunkedCrossEntropy` on `tape`.
    ///
    /// # Errors
    /// Propagates any error from [`Self::forward_hidden_states`] or [`chunked_cross_entropy_forward_backward`].
    pub fn forward_and_chunked_loss_with_tape(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        labels: &[i32],
        mask_plan: &SequenceMaskPlan,
        ce_config: ChunkedCrossEntropyConfig,
    ) -> Result<(Vec<f32>, ChunkedCrossEntropyReport), &'static str> {
        let hidden_states = self.forward_hidden_states(tape, tokens, mask_plan)?;
        let lm_head = LmHeadProjection::Frozen4Bit(&self.lm_head);
        let report =
            chunked_cross_entropy_forward_backward(&hidden_states, &lm_head, labels, ce_config)?;
        let ignore_u32 =
            (ce_config.ignore_index >= 0).then_some(ce_config.ignore_index.cast_unsigned());
        tape.record_op(
            Op::ChunkedCrossEntropy {
                vocab_size: self.config.vocab_size,
                ignore_index: ignore_u32,
            },
            Vec::new(),
        );
        Ok((hidden_states, report))
    }
}
