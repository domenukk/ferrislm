//! Exact CPU reference implementations for `WHT-KV4` packing, GQA/MLA decode, and page scoring (`Track L197`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_quant::{
    BF16_SIGN_SHIFT, bf16_bits_to_f32,
    wht_kv::{
        axpy_centroid_v, axpy_wht_kv4_rotated, centroid_bf16_words, dot_f32_bf16_words,
        dot_wht_2bit_prerotated, dot_wht_kv4_prerotated, fold_dc_mean_into_sink_logit,
        fold_dc_mean_query_bias, pack_f32_to_bf16_words, pack_wht_2bit_sketch_from_rotated,
        pack_wht_kv4_from_rotated, score_far_page_max, select_topk_pages_ascending,
        select_wht_block_size, wht_kv4_words_for_elements, wht_rotate_row_inplace,
        wht_sketch_2bit_words_for_elements, wht_unrotate_row_inplace,
    },
};

use super::{
    GQA_WHT_MAX_HEAD_DIM, GqaWhtKv4Params, MlaWhtKv4Params, WHT_ATTN_FLAG_HAS_HEAD_SINKS,
    WHT_ATTN_FLAG_HAS_SINK, WHT_ATTN_FLAG_USE_DC_MEAN, WHT_INVALID_PAGE_INDEX,
    WHT_PAGE_FLAG_Q_PREROTATED, WHT_PAGE_SCORE_MAX_DIM, WHT_PAGE_SCORE_NEG_INF,
    WHT_SLIDING_WINDOW_MASK, WHT_SOFTCAP_CLAMP, WhtKvPackParams, WhtPageScoreParams,
    WhtPageTopkParams, centroid_record_words,
};

const Q4_WORDS_PER_GROUP: usize = 8;
const Q4_LANES_PER_WORD: usize = 8;
const Q4_NIBBLE_BITS: u32 = 4;
const Q4_NIBBLE_MASK: u32 = 0x0F;
const LOW_U16_MASK: u32 = 0xFFFF;
const NEG_INF_INIT: f32 = -1.0e30;

struct OnlineSoftmaxAcc<'a> {
    max_score: f32,
    sum_exp: f32,
    acc: &'a mut [f32],
}

impl<'a> OnlineSoftmaxAcc<'a> {
    const fn new(acc: &'a mut [f32]) -> Self {
        Self {
            max_score: NEG_INF_INIT,
            sum_exp: 0.0,
            acc,
        }
    }

    #[inline]
    fn step(&mut self, score: f32) -> f32 {
        let (alpha, beta) = update_online_softmax(&mut self.max_score, &mut self.sum_exp, score);
        if alpha.to_bits() != 1.0f32.to_bits() {
            for v in self.acc.iter_mut() {
                *v *= alpha;
            }
        }
        beta
    }

    #[inline]
    fn fold_sink(&mut self, score: f32) {
        let (alpha, _) = update_online_softmax(&mut self.max_score, &mut self.sum_exp, score);
        if alpha.to_bits() != 1.0f32.to_bits() {
            for v in self.acc.iter_mut() {
                *v *= alpha;
            }
        }
    }
}

#[inline]
fn apply_softcap(raw_score: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        let capped = (raw_score / softcap).clamp(-WHT_SOFTCAP_CLAMP, WHT_SOFTCAP_CLAMP);
        let exp2x = (2.0 * capped).exp();
        softcap * (exp2x - 1.0) / (exp2x + 1.0)
    } else {
        raw_score
    }
}

#[inline]
const fn resolve_window_start(sliding_window: u32, active_seq_len: usize) -> usize {
    let win = (sliding_window & WHT_SLIDING_WINDOW_MASK) as usize;
    if win > 0 && active_seq_len > win {
        active_seq_len - win
    } else {
        0
    }
}

#[inline]
const fn resolve_slot(pos: usize, cap_tokens: u32) -> usize {
    let cap = cap_tokens as usize;
    if cap > 0 { pos % cap } else { pos }
}

#[inline]
const fn compute_far_pages(
    seq_len: usize,
    anchor: usize,
    recent: usize,
    page_tokens: usize,
) -> usize {
    if page_tokens == 0 {
        return seq_len;
    }
    let far_tokens = seq_len.saturating_sub(recent).saturating_sub(anchor);
    if far_tokens == 0 {
        0
    } else {
        far_tokens.div_ceil(page_tokens)
    }
}

#[inline]
fn update_online_softmax(max_score: &mut f32, sum_exp: &mut f32, score: f32) -> (f32, f32) {
    if *sum_exp == 0.0 {
        *max_score = score;
        *sum_exp = 1.0;
        (0.0, 1.0)
    } else if score > *max_score {
        let alpha = (*max_score - score).exp();
        *max_score = score;
        *sum_exp = *sum_exp * alpha + 1.0;
        (alpha, 1.0)
    } else {
        let beta = (score - *max_score).exp();
        *sum_exp += beta;
        (1.0, beta)
    }
}

/// CPU reference for [`super::ID_WHT_KV_PACK`].
///
/// Matches the exact block-wise forward FWHT, 1-step LSQ `bf16` scale refinement, optional `dc_mean`
/// subtraction, optional `WHT-2bit` sketch emission, and optional indirect slot resolution of GPU.
///
/// # Errors
///
/// Returns [`Error`] on invalid dimensions or undersized input/output slices.
pub fn wht_kv_pack_cpu(
    in_f32: &[f32],
    dc_mean: Option<&[f32]>,
    params: &WhtKvPackParams,
    wht_block: usize,
    step_words: Option<&[u32]>,
    out_kv4_words: &mut [u32],
    mut out_sketch_words: Option<&mut [u32]>,
) -> Result<()> {
    let num_tokens = params.num_tokens as usize;
    let row_dim = params.row_dim as usize;
    if row_dim == 0 || !row_dim.is_multiple_of(wht_block) {
        return Err(Error::InvalidShape(format!(
            "wht_kv_pack_cpu: row_dim {row_dim} must be non-zero and divisible by wht_block {wht_block}"
        )));
    }
    let needed_in = num_tokens.saturating_mul(row_dim);
    if in_f32.len() < needed_in {
        return Err(Error::InvalidShape(format!(
            "wht_kv_pack_cpu: in_f32 len {} < required {needed_in}",
            in_f32.len()
        )));
    }
    if let Some(mu) = dc_mean {
        let mu_dim = params.dc_mean_dim as usize;
        if mu_dim == 0 || mu.len() < mu_dim {
            return Err(Error::InvalidShape(format!(
                "wht_kv_pack_cpu: dc_mean len {} < dc_mean_dim {mu_dim}",
                mu.len()
            )));
        }
    }
    let base_pos = if let Some(sw) = step_words {
        *sw.first().ok_or_else(|| {
            Error::InvalidShape("wht_kv_pack_cpu: empty step_words buffer".to_owned())
        })? as usize
    } else {
        0
    };

    let kv4_words_per_block = wht_kv4_words_for_elements(wht_block);
    let sketch_words_per_block = wht_sketch_2bit_words_for_elements(wht_block);
    let blocks_per_row = row_dim.checked_div(wht_block).ok_or_else(|| {
        Error::InvalidShape("wht_kv_pack_cpu: wht_block must be non-zero".to_owned())
    })?;
    let mut rot_buf = vec![0.0f32; wht_block];

    for tok in 0..num_tokens {
        let slot = resolve_slot(base_pos + tok, params.cap_tokens);
        let in_row = tok * row_dim;
        let kv4_tok_base =
            (params.kv4_base_word_offset as usize) + slot * (params.kv4_words_per_token as usize);
        let sk_tok_base = (params.sketch_base_word_offset as usize)
            + slot * (params.sketch_words_per_token as usize);

        for blk in 0..blocks_per_row {
            let col_base = blk * wht_block;
            let src_blk = in_f32
                .get(in_row + col_base..in_row + col_base + wht_block)
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "wht_kv_pack_cpu: in_f32 out of bounds at tok {tok} blk {blk}"
                    ))
                })?;
            for (i, (dst_slot, &raw_v)) in rot_buf.iter_mut().zip(src_blk.iter()).enumerate() {
                let mut v = raw_v;
                if let Some(mu) = dc_mean {
                    let mu_dim = params.dc_mean_dim as usize;
                    let mu_idx = (col_base + i).checked_rem(mu_dim).ok_or_else(|| {
                        Error::InvalidShape("wht_kv_pack_cpu: zero dc_mean_dim".to_owned())
                    })?;
                    let mu_val = *mu.get(mu_idx).ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "wht_kv_pack_cpu: dc_mean index {mu_idx} out of bounds"
                        ))
                    })?;
                    v -= mu_val;
                }
                *dst_slot = v;
            }
            wht_rotate_row_inplace(&mut rot_buf, wht_block)?;

            let kv4_start = kv4_tok_base + blk * kv4_words_per_block;
            let kv4_dst = out_kv4_words
                .get_mut(kv4_start..kv4_start + kv4_words_per_block)
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "wht_kv_pack_cpu: out_kv4_words out of bounds at {kv4_start}..{}",
                        kv4_start + kv4_words_per_block
                    ))
                })?;
            pack_wht_kv4_from_rotated(&rot_buf, kv4_dst)?;

            if let Some(sk_all) = out_sketch_words.as_deref_mut() {
                let sk_start = sk_tok_base + blk * sketch_words_per_block;
                let sk_dst = sk_all
                    .get_mut(sk_start..sk_start + sketch_words_per_block)
                    .ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "wht_kv_pack_cpu: out_sketch_words out of bounds at {sk_start}..{}",
                            sk_start + sketch_words_per_block
                        ))
                    })?;
                pack_wht_2bit_sketch_from_rotated(&rot_buf, sk_dst)?;
            }
        }
    }
    Ok(())
}

/// Borrowed input buffers for [`gqa_decode_wht_kv4_cpu`].
#[derive(Debug, Clone, Copy)]
pub struct GqaWhtKv4CpuInputs<'a> {
    /// Query activations `[num_heads, head_dim]`.
    pub in_q: &'a [f32],
    /// Packed `WHT-KV4` key cache words `[tokens, num_kv_heads, words_per_head]`.
    pub in_k_words: &'a [u32],
    /// Packed `WHT-KV4` value cache words `[tokens, num_kv_heads, words_per_head]`.
    pub in_v_words: &'a [u32],
    /// Per-KV-head channel DC mean `[num_kv_heads, head_dim]` (referenced when `FLAG_USE_DC_MEAN` is set).
    pub dc_mean: &'a [f32],
    /// Optional sorted ascending selected far pages `[num_kv_heads, selected_pages_stride]`.
    pub selected_pages: Option<&'a [u32]>,
    /// Optional packed page centroids `[num_far_pages, num_kv_heads, centroid_record_words(head_dim)]`.
    pub page_centroids: Option<&'a [u32]>,
    /// Optional device replay step buffer (`step_words[1] == active_seq_len`).
    pub step_words: Option<&'a [u32]>,
    /// Explicit WHT block size (`64` or `128`).
    pub wht_block: usize,
}

struct GqaHeadContext<'a> {
    inputs: &'a GqaWhtKv4CpuInputs<'a>,
    params: &'a GqaWhtKv4Params,
    q_rot: &'a [f32],
    kv_head: usize,
    words_per_head: usize,
    words_per_token: usize,
    key_bias: f32,
    active_seq_len: usize,
    win_start: usize,
}

impl GqaHeadContext<'_> {
    fn attend_token(&self, t: usize, state: &mut OnlineSoftmaxAcc<'_>) -> Result<()> {
        let slot = resolve_slot(t, self.params.cap_tokens);
        let base = slot * self.words_per_token + self.kv_head * self.words_per_head;
        let k_w = self
            .inputs
            .in_k_words
            .get(base..base + self.words_per_head)
            .ok_or_else(|| {
                Error::InvalidShape(format!("gqa_decode_wht_kv4_cpu: K OOB at token {t}"))
            })?;
        let v_w = self
            .inputs
            .in_v_words
            .get(base..base + self.words_per_head)
            .ok_or_else(|| {
                Error::InvalidShape(format!("gqa_decode_wht_kv4_cpu: V OOB at token {t}"))
            })?;
        let dot_rot = dot_wht_kv4_prerotated(self.q_rot, k_w);
        let score = apply_softcap(
            (dot_rot + self.key_bias) * self.params.scale,
            self.params.softcap,
        );
        let beta = state.step(score);
        axpy_wht_kv4_rotated(beta, v_w, state.acc);
        Ok(())
    }

    fn attend_centroid_page(
        &self,
        centroids: &[u32],
        page: usize,
        state: &mut OnlineSoftmaxAcc<'_>,
    ) -> Result<()> {
        let head_dim = self.params.head_dim as usize;
        let num_kv_heads = self.params.num_kv_heads as usize;
        let bf16_w = centroid_bf16_words(head_dim);
        let rec_w = centroid_record_words(head_dim);
        let c_base = (page * num_kv_heads + self.kv_head) * rec_w;
        let rec = centroids.get(c_base..c_base + rec_w).ok_or_else(|| {
            Error::InvalidShape(format!(
                "gqa_decode_wht_kv4_cpu: centroid OOB at page {page}"
            ))
        })?;
        let Some((&c_len, c_rest)) = rec.split_first() else {
            return Err(Error::InvalidShape(format!(
                "gqa_decode_wht_kv4_cpu: empty centroid record at page {page}"
            )));
        };
        if c_len > 0 {
            let (k_c, v_c) = c_rest.split_at(bf16_w);
            let c_dot = dot_f32_bf16_words(self.q_rot, k_c);
            let base_score = apply_softcap(
                (c_dot + self.key_bias) * self.params.scale,
                self.params.softcap,
            );
            let c_score = base_score + f64_to_f32_lossy(f64::from(c_len).ln(), 0.0);
            let beta = state.step(c_score);
            axpy_centroid_v(beta, v_c, state.acc);
        }
        Ok(())
    }

    fn attend_sparse(&self, sel_pages: &[u32], state: &mut OnlineSoftmaxAcc<'_>) -> Result<()> {
        let anchor_end = (self.params.anchor_tokens as usize).min(self.active_seq_len);
        let recent_start = self
            .active_seq_len
            .saturating_sub(self.params.recent_window as usize)
            .max(anchor_end);
        for t in self.win_start..anchor_end {
            self.attend_token(t, state)?;
        }

        let page_sz = (self.params.page_tokens as usize).max(1);
        let far_tokens = recent_start - anchor_end;
        let total_far_pages = far_tokens.div_ceil(page_sz);
        let sel_base = self.kv_head * (self.params.selected_pages_stride as usize);
        let sel_count = self.params.num_selected_pages as usize;
        let head_sel = sel_pages
            .get(sel_base..sel_base + sel_count)
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "gqa_decode_wht_kv4_cpu: selected_pages OOB at {sel_base}..{}",
                    sel_base + sel_count
                ))
            })?;

        if let Some(centroids) = self.inputs.page_centroids {
            let mut cursor = 0usize;
            for p in 0..total_far_pages {
                while let Some(&cand) = head_sel.get(cursor) {
                    if (cand as usize) >= p {
                        break;
                    }
                    cursor += 1;
                }
                let is_selected = head_sel.get(cursor).is_some_and(|&cand| cand as usize == p);
                let raw_start = anchor_end + p * page_sz;
                let p_end = (raw_start + page_sz).min(recent_start);
                if is_selected {
                    for t in raw_start.max(self.win_start)..p_end {
                        self.attend_token(t, state)?;
                    }
                } else if p_end > self.win_start && p < (self.params.num_far_pages as usize) {
                    self.attend_centroid_page(centroids, p, state)?;
                }
            }
        } else {
            let mut prev_page = WHT_INVALID_PAGE_INDEX;
            for &p in head_sel {
                if (p as usize) < total_far_pages && p != prev_page {
                    prev_page = p;
                    let raw_start = anchor_end + (p as usize) * page_sz;
                    let p_end = (raw_start + page_sz).min(recent_start);
                    for t in raw_start.max(self.win_start)..p_end {
                        self.attend_token(t, state)?;
                    }
                }
            }
        }

        for t in recent_start.max(self.win_start)..self.active_seq_len {
            self.attend_token(t, state)?;
        }
        Ok(())
    }
}

/// CPU reference for [`super::ID_GQA_DECODE_WHT_KV4`].
///
/// # Errors
///
/// Returns [`Error`] if dimensions or buffer lengths are invalid.
pub fn gqa_decode_wht_kv4_cpu(
    inputs: &GqaWhtKv4CpuInputs<'_>,
    params: &GqaWhtKv4Params,
    out_attn: &mut [f32],
) -> Result<()> {
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let head_dim = params.head_dim as usize;
    if num_heads == 0
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
        || head_dim == 0
        || head_dim > GQA_WHT_MAX_HEAD_DIM
        || !head_dim.is_multiple_of(inputs.wht_block)
    {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_wht_kv4_cpu: invalid geometry heads={num_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}, wht_block={}",
            inputs.wht_block
        )));
    }
    let total_q = num_heads * head_dim;
    if inputs.in_q.len() < total_q || out_attn.len() < total_q {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_wht_kv4_cpu: q/out too small (q={}, out={}, need {total_q})",
            inputs.in_q.len(),
            out_attn.len()
        )));
    }
    let use_dc = (params.flags & WHT_ATTN_FLAG_USE_DC_MEAN) != 0;
    let has_sink = (params.flags & WHT_ATTN_FLAG_HAS_SINK) != 0;
    let has_head_sinks = (params.flags & WHT_ATTN_FLAG_HAS_HEAD_SINKS) != 0;
    let has_any_sink = has_sink || has_head_sinks;
    let dc_len = if use_dc { num_kv_heads * head_dim } else { 0 };
    let need_dc_buf = dc_len + if has_head_sinks { num_heads } else { 0 };
    if (use_dc || has_head_sinks) && inputs.dc_mean.len() < need_dc_buf {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_wht_kv4_cpu: dc_mean len {} < {need_dc_buf}",
            inputs.dc_mean.len()
        )));
    }

    let raw_seq = if let Some(sw) = inputs.step_words {
        *sw.get(1).ok_or_else(|| {
            Error::InvalidShape("gqa_decode_wht_kv4_cpu: step_words len < 2".to_owned())
        })? as usize
    } else {
        params.seq_len as usize
    };
    let active_seq_len = if params.cap_tokens > 0 {
        raw_seq.min(params.cap_tokens as usize)
    } else {
        raw_seq
    };
    let win_start = resolve_window_start(params.sliding_window, active_seq_len);
    let words_per_head = wht_kv4_words_for_elements(head_dim);
    let words_per_token = num_kv_heads * words_per_head;
    let group_size = num_heads.checked_div(num_kv_heads).ok_or_else(|| {
        Error::InvalidShape("gqa_decode_wht_kv4_cpu: num_kv_heads must be non-zero".to_owned())
    })?;
    let fold_dc_into_sink = has_any_sink && params.softcap <= 0.0;

    let mut q_rot = vec![0.0f32; head_dim];
    let mut v_acc = vec![0.0f32; head_dim];

    for (head, (q_slice, out_head)) in inputs
        .in_q
        .chunks_exact(head_dim)
        .zip(out_attn.chunks_exact_mut(head_dim))
        .take(num_heads)
        .enumerate()
    {
        let kv_head = head.checked_div(group_size).ok_or_else(|| {
            Error::InvalidShape("gqa_decode_wht_kv4_cpu: zero group_size".to_owned())
        })?;
        let q_dot_mu = if use_dc {
            let mu_slice = inputs
                .dc_mean
                .get(kv_head * head_dim..(kv_head + 1) * head_dim)
                .ok_or_else(|| {
                    Error::InvalidShape("gqa_decode_wht_kv4_cpu: dc_mean OOB".to_owned())
                })?;
            fold_dc_mean_query_bias(q_slice, mu_slice)
        } else {
            0.0
        };
        let key_bias = if fold_dc_into_sink { 0.0 } else { q_dot_mu };

        q_rot.copy_from_slice(q_slice);
        wht_rotate_row_inplace(&mut q_rot, inputs.wht_block)?;
        v_acc.fill(0.0);

        let ctx = GqaHeadContext {
            inputs,
            params,
            q_rot: &q_rot,
            kv_head,
            words_per_head,
            words_per_token,
            key_bias,
            active_seq_len,
            win_start,
        };
        let mut state = OnlineSoftmaxAcc::new(&mut v_acc);
        if let Some(sel_pages) = inputs.selected_pages {
            ctx.attend_sparse(sel_pages, &mut state)?;
        } else {
            for t in win_start..active_seq_len {
                ctx.attend_token(t, &mut state)?;
            }
        }

        if has_any_sink {
            let raw_sink = if has_head_sinks {
                *inputs.dc_mean.get(dc_len + head).ok_or_else(|| {
                    Error::InvalidShape("gqa_decode_wht_kv4_cpu: head sink OOB".to_owned())
                })?
            } else {
                params.sink_logit
            };
            let sink_eff = if fold_dc_into_sink {
                fold_dc_mean_into_sink_logit(raw_sink, q_dot_mu, params.scale)
            } else {
                raw_sink
            };
            state.fold_sink(sink_eff);
        }

        let inv_sum = if state.sum_exp > 0.0 {
            1.0 / state.sum_exp
        } else {
            0.0
        };
        for v in &mut v_acc {
            *v *= inv_sum;
        }
        wht_unrotate_row_inplace(&mut v_acc, inputs.wht_block)?;
        out_head.copy_from_slice(&v_acc);
    }
    Ok(())
}

/// Returns the total packed `u32` words per token for split-precision MLA (`WHT-KV4` latent + `Bf16` RoPE).
#[inline]
#[must_use]
pub const fn mla_wht_kv4_token_words(kv_lora_rank: usize, qk_rope_dim: usize) -> usize {
    wht_kv4_words_for_elements(kv_lora_rank) + centroid_bf16_words(qk_rope_dim)
}

/// Packs one MLA token `(c_kv[kv_lora_rank], k_rope[qk_rope_dim])` into split `WHT-KV4` + `Bf16` words.
///
/// # Errors
///
/// Returns [`Error`] if `kv_lora_rank` has no valid WHT block size, `dc_mean` mismatches, or `out_words` is undersized.
pub fn pack_mla_wht_kv4_token_cpu(
    latent: &[f32],
    k_rope: &[f32],
    dc_mean: Option<&[f32]>,
    out_words: &mut [u32],
) -> Result<()> {
    let kv_lora_rank = latent.len();
    let qk_rope_dim = k_rope.len();
    let block_size = select_wht_block_size(kv_lora_rank).ok_or_else(|| {
        Error::InvalidShape(format!("unsupported MLA kv_lora_rank {kv_lora_rank}"))
    })?;
    let latent_words = wht_kv4_words_for_elements(kv_lora_rank);
    let rope_words = centroid_bf16_words(qk_rope_dim);
    let total_words = latent_words + rope_words;
    let actual_len = out_words.len();
    let dst = out_words.get_mut(..total_words).ok_or_else(|| {
        Error::InvalidShape(format!(
            "pack_mla_wht_kv4_token_cpu: out_words len {actual_len} < {total_words}"
        ))
    })?;
    let (lat_dst, rope_dst) = dst.split_at_mut(latent_words);
    flm_quant::wht_kv::pack_wht_kv4_row(latent, dc_mean, block_size, lat_dst)?;
    if rope_words > 0 {
        pack_f32_to_bf16_words(k_rope, rope_dst)?;
    }
    Ok(())
}

/// Borrowed `kv_b_proj` weights for [`mla_decode_wht_kv4_cpu`].
#[derive(Debug, Clone, Copy)]
pub enum MlaKvBWeightsRef<'a> {
    /// Unquantized `[num_heads * (qk_nope_dim + v_head_dim), kv_lora_rank]` `f32` matrix.
    F32(&'a [f32]),
    /// Group-64 affine `Q4` packed weights and `bf16` `(scale, bias)` pairs.
    Q4 {
        /// Packed 4-bit nibbles `[rows, kv_lora_rank / 8]`.
        wq: &'a [u32],
        /// Packed `(scale_bf16, bias_bf16)` words `[rows, kv_lora_rank / 64]`.
        packed_sb: &'a [u32],
    },
}

/// Borrowed inputs for [`mla_decode_wht_kv4_cpu`].
#[derive(Debug, Clone, Copy)]
pub struct MlaWhtKv4CpuInputs<'a> {
    /// Query activations `[num_heads, qk_nope_dim + qk_rope_dim]`.
    pub in_q: &'a [f32],
    /// Split-precision cached tokens `[tokens, mla_wht_kv4_token_words(kv_lora_rank, qk_rope_dim)]`.
    pub kv_latent_words: &'a [u32],
    /// Latent DC mean `[kv_lora_rank]`.
    pub dc_mean: &'a [f32],
    /// Up-projection weights (`W_UK` and `W_UV`) in either `F32` or packed `Q4`.
    pub kv_b: MlaKvBWeightsRef<'a>,
    /// Optional sorted ascending selected far pages `[num_selected_pages]`.
    pub selected_pages: Option<&'a [u32]>,
    /// Optional device replay step buffer (`step_words[1] == active_seq_len`).
    pub step_words: Option<&'a [u32]>,
    /// Shared latent dimension (`512`, `256`, or `64`).
    pub kv_lora_rank: usize,
    /// Decoupled RoPE key dimension (`64` or `16`).
    pub qk_rope_dim: usize,
    /// WHT rotation block width (`64` or `128`).
    pub wht_block: usize,
}

fn absorb_q_nope_cpu(
    q_nope: &[f32],
    kv_b: MlaKvBWeightsRef<'_>,
    head_proj_base: usize,
    kv_lora_rank: usize,
    qc: &mut [f32],
) -> Result<()> {
    qc.fill(0.0);
    match kv_b {
        MlaKvBWeightsRef::F32(w) => {
            for (i, &qv) in q_nope.iter().enumerate() {
                let row_off = (head_proj_base + i) * kv_lora_rank;
                let row = w.get(row_off..row_off + kv_lora_rank).ok_or_else(|| {
                    Error::InvalidShape("mla_decode_wht_kv4_cpu: kv_b_proj OOB".to_owned())
                })?;
                for (dst, &wv) in qc.iter_mut().zip(row.iter()) {
                    *dst += qv * wv;
                }
            }
        }
        MlaKvBWeightsRef::Q4 { wq, packed_sb } => {
            let words_per_row = kv_lora_rank >> 3;
            let groups_per_row = words_per_row >> 3;
            for (i, &qv) in q_nope.iter().enumerate() {
                let row = head_proj_base + i;
                let w_row = wq
                    .get(row * words_per_row..(row + 1) * words_per_row)
                    .ok_or_else(|| {
                        Error::InvalidShape("mla_decode_wht_kv4_cpu: kv_b_wq OOB".to_owned())
                    })?;
                let sb_row = packed_sb
                    .get(row * groups_per_row..(row + 1) * groups_per_row)
                    .ok_or_else(|| {
                        Error::InvalidShape("mla_decode_wht_kv4_cpu: kv_b_packed_sb OOB".to_owned())
                    })?;
                let (qc_words, _) = qc.as_chunks_mut::<Q4_LANES_PER_WORD>();
                let (w_groups, _) = w_row.as_chunks::<Q4_WORDS_PER_GROUP>();
                let (qc_groups, _) = qc_words.as_chunks_mut::<Q4_WORDS_PER_GROUP>();
                for ((w_grp, &sb), qc_grp) in
                    w_groups.iter().zip(sb_row.iter()).zip(qc_groups.iter_mut())
                {
                    let s = qv * bf16_bits_to_f32((sb & LOW_U16_MASK) as u16);
                    let b = qv * bf16_bits_to_f32((sb >> BF16_SIGN_SHIFT) as u16);
                    for (&packed, qc8) in w_grp.iter().zip(qc_grp.iter_mut()) {
                        let mut shift = 0u32;
                        for dst in qc8.iter_mut() {
                            let q_nib = f32::from(((packed >> shift) & Q4_NIBBLE_MASK) as u8);
                            *dst += s * q_nib + b;
                            shift += Q4_NIBBLE_BITS;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn lower_uv_cpu(
    c_latent: &[f32],
    kv_b: MlaKvBWeightsRef<'_>,
    v_proj_base: usize,
    v_dim: usize,
    out_head: &mut [f32],
) -> Result<()> {
    let kv_lora_rank = c_latent.len();
    match kv_b {
        MlaKvBWeightsRef::F32(w) => {
            for (d, dst) in out_head.iter_mut().enumerate().take(v_dim) {
                let row_off = (v_proj_base + d) * kv_lora_rank;
                let row = w.get(row_off..row_off + kv_lora_rank).ok_or_else(|| {
                    Error::InvalidShape("mla_decode_wht_kv4_cpu: W_UV OOB".to_owned())
                })?;
                let mut sum = 0.0f32;
                for (&cv, &wv) in c_latent.iter().zip(row.iter()) {
                    sum += cv * wv;
                }
                *dst = sum;
            }
        }
        MlaKvBWeightsRef::Q4 { wq, packed_sb } => {
            let words_per_row = kv_lora_rank >> 3;
            let groups_per_row = words_per_row >> 3;
            let (c_words, _) = c_latent.as_chunks::<Q4_LANES_PER_WORD>();
            for (d, dst) in out_head.iter_mut().enumerate().take(v_dim) {
                let row = v_proj_base + d;
                let w_row = wq
                    .get(row * words_per_row..(row + 1) * words_per_row)
                    .ok_or_else(|| {
                        Error::InvalidShape("mla_decode_wht_kv4_cpu: W_UV wq OOB".to_owned())
                    })?;
                let sb_row = packed_sb
                    .get(row * groups_per_row..(row + 1) * groups_per_row)
                    .ok_or_else(|| {
                        Error::InvalidShape("mla_decode_wht_kv4_cpu: W_UV sb OOB".to_owned())
                    })?;
                let mut sum = 0.0f32;
                let (w_groups, _) = w_row.as_chunks::<Q4_WORDS_PER_GROUP>();
                let (c_groups, _) = c_words.as_chunks::<Q4_WORDS_PER_GROUP>();
                for ((w_grp, &sb), c_grp) in w_groups.iter().zip(sb_row.iter()).zip(c_groups.iter())
                {
                    let sc = bf16_bits_to_f32((sb & LOW_U16_MASK) as u16);
                    let bi = bf16_bits_to_f32((sb >> BF16_SIGN_SHIFT) as u16);
                    for (&packed, c8) in w_grp.iter().zip(c_grp.iter()) {
                        let mut q_dot = 0.0f32;
                        let mut x_sum = 0.0f32;
                        let mut shift = 0u32;
                        for &xv in c8 {
                            let q_nib = f32::from(((packed >> shift) & Q4_NIBBLE_MASK) as u8);
                            q_dot += xv * q_nib;
                            x_sum += xv;
                            shift += Q4_NIBBLE_BITS;
                        }
                        sum += sc * q_dot + bi * x_sum;
                    }
                }
                *dst = sum;
            }
        }
    }
    Ok(())
}

struct MlaHeadContext<'a> {
    inputs: &'a MlaWhtKv4CpuInputs<'a>,
    params: &'a MlaWhtKv4Params,
    qc: &'a [f32],
    q_rope: &'a [f32],
    latent_words: usize,
    token_stride: usize,
    key_bias: f32,
    active_seq_len: usize,
    win_start: usize,
}

impl MlaHeadContext<'_> {
    fn attend_token(&self, t: usize, state: &mut OnlineSoftmaxAcc<'_>) -> Result<()> {
        let slot = resolve_slot(t, self.params.cap_tokens);
        let tok_base = slot * self.token_stride;
        let tok_w = self
            .inputs
            .kv_latent_words
            .get(tok_base..tok_base + self.token_stride)
            .ok_or_else(|| {
                Error::InvalidShape(format!("mla_decode_wht_kv4_cpu: cache OOB at token {t}"))
            })?;
        let (lat_w, rope_w) = tok_w.split_at(self.latent_words);
        let dot_val =
            dot_wht_kv4_prerotated(self.qc, lat_w) + dot_f32_bf16_words(self.q_rope, rope_w);
        let score = apply_softcap(
            (dot_val + self.key_bias) * self.params.scale,
            self.params.softcap,
        );
        let beta = state.step(score);
        axpy_wht_kv4_rotated(beta, lat_w, state.acc);
        Ok(())
    }

    fn attend_all(&self, state: &mut OnlineSoftmaxAcc<'_>) -> Result<()> {
        if let Some(sel_pages) = self.inputs.selected_pages {
            let anchor_end = (self.params.anchor_tokens as usize).min(self.active_seq_len);
            let recent_start = self
                .active_seq_len
                .saturating_sub(self.params.recent_window as usize)
                .max(anchor_end);
            for t in self.win_start..anchor_end {
                self.attend_token(t, state)?;
            }
            let page_sz = (self.params.page_tokens as usize).max(1);
            let total_far_pages = (recent_start - anchor_end).div_ceil(page_sz);
            let sel_count = self.params.num_selected_pages as usize;
            let sel_slice = sel_pages.get(..sel_count).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "mla_decode_wht_kv4_cpu: selected_pages len {} < {sel_count}",
                    sel_pages.len()
                ))
            })?;
            let mut prev_page = WHT_INVALID_PAGE_INDEX;
            for &p in sel_slice {
                if (p as usize) < total_far_pages && p != prev_page {
                    prev_page = p;
                    let raw_start = anchor_end + (p as usize) * page_sz;
                    let p_end = (raw_start + page_sz).min(recent_start);
                    for t in raw_start.max(self.win_start)..p_end {
                        self.attend_token(t, state)?;
                    }
                }
            }
            for t in recent_start.max(self.win_start)..self.active_seq_len {
                self.attend_token(t, state)?;
            }
        } else {
            for t in self.win_start..self.active_seq_len {
                self.attend_token(t, state)?;
            }
        }
        Ok(())
    }
}

/// CPU reference for [`super::ID_MLA_DECODE_WHT_KV4`].
///
/// # Errors
///
/// Returns [`Error`] if dimensions or buffer bounds are invalid.
pub fn mla_decode_wht_kv4_cpu(
    inputs: &MlaWhtKv4CpuInputs<'_>,
    params: &MlaWhtKv4Params,
    out_attn: &mut [f32],
) -> Result<()> {
    let num_heads = params.num_heads as usize;
    let nope_dim = params.qk_nope_dim as usize;
    let v_dim = params.v_head_dim as usize;
    let kv_lora_rank = inputs.kv_lora_rank;
    let rope_dim = inputs.qk_rope_dim;
    let q_head_dim = nope_dim + rope_dim;

    if num_heads == 0
        || kv_lora_rank == 0
        || !kv_lora_rank.is_multiple_of(inputs.wht_block)
        || inputs.in_q.len() < num_heads * q_head_dim
        || out_attn.len() < num_heads * v_dim
    {
        return Err(Error::InvalidShape(format!(
            "mla_decode_wht_kv4_cpu: invalid shape heads={num_heads}, rank={kv_lora_rank}, nope={nope_dim}, rope={rope_dim}, v={v_dim}"
        )));
    }
    let use_dc = (params.flags & WHT_ATTN_FLAG_USE_DC_MEAN) != 0;
    let has_sink = (params.flags & WHT_ATTN_FLAG_HAS_SINK) != 0;
    let dc_slice = if use_dc {
        Some(inputs.dc_mean.get(..kv_lora_rank).ok_or_else(|| {
            Error::InvalidShape(format!(
                "mla_decode_wht_kv4_cpu: dc_mean len {} < {kv_lora_rank}",
                inputs.dc_mean.len()
            ))
        })?)
    } else {
        None
    };

    let raw_seq = if let Some(sw) = inputs.step_words {
        *sw.get(1).ok_or_else(|| {
            Error::InvalidShape("mla_decode_wht_kv4_cpu: step_words len < 2".to_owned())
        })? as usize
    } else {
        params.seq_len as usize
    };
    let active_seq_len = if params.cap_tokens > 0 {
        raw_seq.min(params.cap_tokens as usize)
    } else {
        raw_seq
    };
    let win_start = resolve_window_start(params.sliding_window, active_seq_len);
    let latent_words = wht_kv4_words_for_elements(kv_lora_rank);
    let token_stride = latent_words + centroid_bf16_words(rope_dim);
    let fold_dc_into_sink = has_sink && params.softcap <= 0.0;

    let mut qc = vec![0.0f32; kv_lora_rank];
    let mut c_acc = vec![0.0f32; kv_lora_rank];

    for (head, (q_head, out_head)) in inputs
        .in_q
        .chunks_exact(q_head_dim)
        .zip(out_attn.chunks_exact_mut(v_dim))
        .take(num_heads)
        .enumerate()
    {
        let (q_non_rotary, q_rotary) = q_head.split_at(nope_dim);
        let head_proj_base = head * (nope_dim + v_dim);

        absorb_q_nope_cpu(
            q_non_rotary,
            inputs.kv_b,
            head_proj_base,
            kv_lora_rank,
            &mut qc,
        )?;
        let qc_dot_mu = dc_slice.map_or(0.0, |mu| fold_dc_mean_query_bias(&qc, mu));
        let key_bias = if fold_dc_into_sink { 0.0 } else { qc_dot_mu };

        wht_rotate_row_inplace(&mut qc, inputs.wht_block)?;
        c_acc.fill(0.0);

        let ctx = MlaHeadContext {
            inputs,
            params,
            qc: &qc,
            q_rope: q_rotary,
            latent_words,
            token_stride,
            key_bias,
            active_seq_len,
            win_start,
        };
        let mut state = OnlineSoftmaxAcc::new(&mut c_acc);
        ctx.attend_all(&mut state)?;

        let sink_exp = if has_sink {
            let sink_eff = if fold_dc_into_sink {
                fold_dc_mean_into_sink_logit(params.sink_logit, qc_dot_mu, params.scale)
            } else {
                params.sink_logit
            };
            state.step(sink_eff)
        } else {
            0.0
        };

        let sum_exp = state.sum_exp;
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let attn_mass = if sum_exp > 0.0 {
            ((sum_exp - sink_exp) * inv_sum).max(0.0)
        } else {
            0.0
        };
        for cv in &mut c_acc {
            *cv *= inv_sum;
        }
        wht_unrotate_row_inplace(&mut c_acc, inputs.wht_block)?;
        if let Some(mu_vec) = dc_slice {
            for (cv, &mu) in c_acc.iter_mut().zip(mu_vec.iter()) {
                *cv += attn_mass * mu;
            }
        }

        lower_uv_cpu(
            &c_acc,
            inputs.kv_b,
            head_proj_base + nope_dim,
            v_dim,
            out_head,
        )?;
    }
    Ok(())
}

struct PageScoreGroupCfg<'a> {
    sketch_words: &'a [u32],
    params: &'a WhtPageScoreParams,
    active_far_pages: usize,
    anchor_end: usize,
    recent_start: usize,
    grp: usize,
}

fn score_page_group_cpu(
    cfg: &PageScoreGroupCfg<'_>,
    q_refs: &[&[f32]],
    out_group: &mut [f32],
) -> Result<()> {
    let page_tokens = cfg.params.page_tokens as usize;
    let num_groups = cfg.params.num_kv_groups as usize;
    let sk_tok_stride = cfg.params.sketch_words_per_token as usize;
    let sk_grp_stride = cfg.params.sketch_words_per_group as usize;
    let grp_off = cfg.grp * sk_grp_stride;

    for (page_idx, score_slot) in out_group.iter_mut().enumerate() {
        if page_idx >= cfg.active_far_pages {
            *score_slot = WHT_PAGE_SCORE_NEG_INF;
            continue;
        }
        let p_start = cfg.anchor_end + page_idx * page_tokens;
        let p_end = (p_start + page_tokens).min(cfg.recent_start);
        let p_len = p_end.saturating_sub(p_start);
        if p_len == 0 {
            *score_slot = WHT_PAGE_SCORE_NEG_INF;
            continue;
        }
        if cfg.params.cap_tokens == 0 && num_groups == 1 && sk_tok_stride == sk_grp_stride {
            let start_w = p_start * sk_tok_stride;
            let end_w = start_w + p_len * sk_tok_stride;
            let page_sk = cfg.sketch_words.get(start_w..end_w).ok_or_else(|| {
                Error::InvalidShape("wht_page_score_cpu: sketch_words OOB".to_owned())
            })?;
            *score_slot = score_far_page_max(q_refs, page_sk, sk_tok_stride, p_len);
        } else {
            let mut sum = 0.0f32;
            for &qr in q_refs {
                let mut h_max = WHT_PAGE_SCORE_NEG_INF;
                for off in 0..p_len {
                    let slot = resolve_slot(p_start + off, cfg.params.cap_tokens);
                    let base = slot * sk_tok_stride + grp_off;
                    let sk = cfg
                        .sketch_words
                        .get(base..base + sk_grp_stride)
                        .ok_or_else(|| {
                            Error::InvalidShape("wht_page_score_cpu: sketch_words OOB".to_owned())
                        })?;
                    let s = dot_wht_2bit_prerotated(qr, sk);
                    if s > h_max {
                        h_max = s;
                    }
                }
                sum += h_max;
            }
            *score_slot = sum;
        }
    }
    Ok(())
}

/// CPU reference for [`super::ID_WHT_PAGE_SCORE`].
///
/// # Errors
///
/// Returns [`Error`] on invalid geometry or undersized slices.
pub fn wht_page_score_cpu(
    in_q: &[f32],
    sketch_words: &[u32],
    step_words: Option<&[u32]>,
    params: &WhtPageScoreParams,
    wht_block: usize,
    out_page_scores: &mut [f32],
) -> Result<()> {
    let num_heads = params.num_heads as usize;
    let num_groups = params.num_kv_groups as usize;
    let dim = params.head_dim as usize;
    let page_tokens = params.page_tokens as usize;
    let score_stride = params.score_stride as usize;

    if num_heads == 0
        || num_groups == 0
        || !num_heads.is_multiple_of(num_groups)
        || page_tokens == 0
        || dim == 0
        || dim > WHT_PAGE_SCORE_MAX_DIM
        || !dim.is_multiple_of(wht_block)
    {
        return Err(Error::InvalidShape(format!(
            "wht_page_score_cpu: invalid geometry heads={num_heads}, groups={num_groups}, dim={dim}, page={page_tokens}"
        )));
    }
    let Some(q_src) = in_q.get(..num_heads * dim) else {
        return Err(Error::InvalidShape(
            "wht_page_score_cpu: q buffer too small".to_owned(),
        ));
    };
    if out_page_scores.len() < num_groups * score_stride {
        return Err(Error::InvalidShape(
            "wht_page_score_cpu: out_page_scores buffer too small".to_owned(),
        ));
    }

    let raw_seq = if let Some(sw) = step_words {
        *sw.get(1).ok_or_else(|| {
            Error::InvalidShape("wht_page_score_cpu: step_words len < 2".to_owned())
        })? as usize
    } else {
        params.seq_len as usize
    };
    let active_seq = if params.cap_tokens > 0 {
        raw_seq.min(params.cap_tokens as usize)
    } else {
        raw_seq
    };
    let anchor = params.anchor_tokens as usize;
    let recent = params.recent_window as usize;
    let active_far_pages = compute_far_pages(active_seq, anchor, recent, page_tokens);
    let anchor_end = anchor.min(active_seq);
    let recent_start = active_seq.saturating_sub(recent).max(anchor_end);
    let gqa_ratio = num_heads.checked_div(num_groups).ok_or_else(|| {
        Error::InvalidShape("wht_page_score_cpu: num_groups must be non-zero".to_owned())
    })?;
    let prerotated = (params.flags & WHT_PAGE_FLAG_Q_PREROTATED) != 0;

    let mut q_rot_all = q_src.to_vec();
    if !prerotated {
        for q_head in q_rot_all.chunks_exact_mut(dim) {
            wht_rotate_row_inplace(q_head, wht_block)?;
        }
    }

    if score_stride == 0 {
        return Ok(());
    }
    for (grp, (q_grp_slice, out_group)) in q_rot_all
        .chunks_exact(gqa_ratio * dim)
        .zip(out_page_scores.chunks_exact_mut(score_stride))
        .take(num_groups)
        .enumerate()
    {
        let q_refs: Vec<&[f32]> = q_grp_slice.chunks_exact(dim).collect();
        let cfg = PageScoreGroupCfg {
            sketch_words,
            params,
            active_far_pages,
            anchor_end,
            recent_start,
            grp,
        };
        score_page_group_cpu(&cfg, &q_refs, out_group)?;
    }
    Ok(())
}

/// CPU reference for [`super::ID_WHT_PAGE_TOPK`].
///
/// # Errors
///
/// Returns [`Error`] on undersized score or output buffers.
pub fn wht_page_topk_cpu(
    in_page_scores: &[f32],
    step_words: Option<&[u32]>,
    params: &WhtPageTopkParams,
    out_selected_pages: &mut [u32],
) -> Result<()> {
    let num_groups = params.num_kv_groups as usize;
    let score_stride = params.score_stride as usize;
    let out_stride = params.out_stride as usize;
    let k_cap = (params.top_k as usize).min(out_stride);

    if in_page_scores.len() < num_groups * score_stride
        || out_selected_pages.len() < num_groups * out_stride
    {
        return Err(Error::InvalidShape(
            "wht_page_topk_cpu: score or output buffer too small".to_owned(),
        ));
    }
    let active_seq = if let Some(sw) = step_words {
        *sw.get(1).ok_or_else(|| {
            Error::InvalidShape("wht_page_topk_cpu: step_words len < 2".to_owned())
        })? as usize
    } else {
        params.seq_len as usize
    };
    let total_pages = compute_far_pages(
        active_seq,
        params.anchor_tokens as usize,
        params.recent_window as usize,
        params.page_tokens as usize,
    )
    .min(score_stride);

    if k_cap == 0 || score_stride == 0 {
        for out_row in out_selected_pages
            .chunks_exact_mut(out_stride.max(1))
            .take(num_groups)
        {
            if let Some(fill_dst) = out_row.get_mut(..k_cap) {
                fill_dst.fill(WHT_INVALID_PAGE_INDEX);
            }
        }
        return Ok(());
    }
    for (score_row, out_row) in in_page_scores
        .chunks_exact(score_stride)
        .zip(out_selected_pages.chunks_exact_mut(out_stride))
        .take(num_groups)
    {
        let scores = score_row.get(..total_pages).ok_or_else(|| {
            Error::InvalidShape("wht_page_topk_cpu: total_pages exceeds score_stride".to_owned())
        })?;
        let picked = select_topk_pages_ascending(scores, k_cap)?;
        let out_k = out_row.get_mut(..k_cap).ok_or_else(|| {
            Error::InvalidShape("wht_page_topk_cpu: k_cap exceeds out_stride".to_owned())
        })?;
        let (filled, trailing) = out_k.split_at_mut(picked.len());
        filled.copy_from_slice(&picked);
        trailing.fill(WHT_INVALID_PAGE_INDEX);
    }
    Ok(())
}
