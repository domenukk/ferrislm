//! Batched causal GQA attention for host prefill.
//!
//! [`super::attention_gqa::gqa_decode_cpu`] attends one query token with one horizontal dot
//! product per key row. This kernel attends a run of consecutive query tokens against keys
//! transposed once per layer ([`TransposedKeys`], `[kv_head, dim, position]`): a query scores
//! its whole causal span with vertical multiply-adds over contiguous positions, and each output
//! head is one weighted sum of value rows. Both inner loops run on the active CPU tier's SIMD
//! kernels ([`flm_cpu_kernels::CpuKernelTable::score_span`] / `weighted_row_sum`). The math
//! (scale, softcap, max-subtracted softmax with [`GQA_SOFTMAX_EPSILON`], sliding window) is the
//! same as the reference; only the floating-point summation order differs.

use flm_common::{Error, Result};
use flm_cpu_kernels::CpuKernelTable;

use super::attention_gqa::{
    GQA_INITIAL_MAX_SCORE, GQA_SOFTMAX_EPSILON, GqaParams, MAX_GQA_HEAD_DIM,
};

/// Shape of one batched causal attention call.
#[derive(Debug, Clone, Copy)]
pub struct GqaCausalBatch {
    /// Head counts, `head_dim`, scale, softcap and sliding window (`seq_len` is ignored).
    pub params: GqaParams,
    /// Absolute position of the first query token; token `i` attends positions `..=first_pos + i`.
    pub first_pos: usize,
    /// Floats between consecutive query tokens in `q` (at least `num_heads * head_dim`; larger
    /// when a gate follows the query heads).
    pub q_stride: usize,
}

struct Dims {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    group: usize,
    sliding_window: usize,
}

fn to_usize(v: u32, what: &str) -> Result<usize> {
    usize::try_from(v)
        .map_err(|e| Error::InvalidShape(format!("gqa_causal_batch_cpu: {what}: {e}")))
}

impl Dims {
    fn new(p: &GqaParams) -> Result<Self> {
        let (num_heads, num_kv_heads) = (
            to_usize(p.num_heads, "num_heads")?,
            to_usize(p.num_kv_heads, "num_kv_heads")?,
        );
        let head_dim = to_usize(p.head_dim, "head_dim")?;
        if num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || head_dim > MAX_GQA_HEAD_DIM
        {
            return Err(Error::InvalidShape(format!(
                "gqa_causal_batch_cpu: {num_heads} heads, {num_kv_heads} kv heads, head_dim {head_dim} (max {MAX_GQA_HEAD_DIM})"
            )));
        }
        Ok(Self {
            num_heads,
            num_kv_heads,
            head_dim,
            group: num_heads.div_euclid(num_kv_heads),
            sliding_window: to_usize(p.sliding_window, "sliding_window")?,
        })
    }

    /// First attended position for a query whose history holds `seq_len` positions.
    const fn window_start(&self, seq_len: usize) -> usize {
        if self.sliding_window > 0 && seq_len > self.sliding_window {
            seq_len - self.sliding_window
        } else {
            0
        }
    }
}

/// Keys of every KV head transposed to `[num_kv_heads, head_dim, positions]`.
#[derive(Debug, Clone)]
pub struct TransposedKeys {
    data: Vec<f32>,
    positions: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl TransposedKeys {
    /// Transposes the `[positions, num_kv_heads, head_dim]` rows of `k`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `k` does not hold exactly whole positions.
    pub fn from_rows(k: &[f32], num_kv_heads: usize, head_dim: usize) -> Result<Self> {
        let kv_dim = num_kv_heads * head_dim;
        if kv_dim == 0 || !k.len().is_multiple_of(kv_dim) {
            return Err(Error::InvalidShape(format!(
                "TransposedKeys: {} key floats are not whole positions of {num_kv_heads} x {head_dim}",
                k.len()
            )));
        }
        let positions = k.len().div_euclid(kv_dim);
        let mut data = vec![0.0f32; k.len()];
        for (kv_head, head_t) in data.chunks_exact_mut(head_dim * positions).enumerate() {
            for (pos, row) in k.chunks_exact(kv_dim).enumerate() {
                let Some(src) = row.get(kv_head * head_dim..(kv_head + 1) * head_dim) else {
                    continue;
                };
                for (dim_row, &val) in head_t.chunks_exact_mut(positions).zip(src) {
                    if let Some(slot) = dim_row.get_mut(pos) {
                        *slot = val;
                    }
                }
            }
        }
        Ok(Self {
            data,
            positions,
            num_kv_heads,
            head_dim,
        })
    }

    /// Positions covered.
    #[must_use]
    pub const fn positions(&self) -> usize {
        self.positions
    }

    /// `scores[i] = q · k[span.start + i]` for one query head of `kv_head`.
    fn score_span(
        &self,
        table: &CpuKernelTable,
        kv_head: usize,
        q_head: &[f32],
        span: std::ops::Range<usize>,
        scores: &mut [f32],
    ) {
        let planes = self.head_dim * self.positions;
        let head_t = self
            .data
            .get(kv_head * planes..(kv_head + 1) * planes)
            .unwrap_or(&[]);
        (table.score_span)(scores, q_head, head_t, self.positions, span.start);
    }
}

/// Causal GQA attention for consecutive query tokens over an `f32` KV history.
///
/// `q` holds `out.len() / (num_heads * head_dim)` tokens with stride `batch.q_stride`; `k` and `v`
/// hold `[positions, num_kv_heads, head_dim]` covering every attended position.
///
/// # Errors
/// Returns [`Error::InvalidShape`] for inconsistent head counts, `head_dim > MAX_GQA_HEAD_DIM`, or
/// `q`/`k`/`v` shorter than the tokens and positions they must cover.
pub fn gqa_causal_batch_cpu(
    q: &[f32],
    keys: &TransposedKeys,
    v: &[f32],
    batch: &GqaCausalBatch,
    out: &mut [f32],
) -> Result<()> {
    let dims = Dims::new(&batch.params)?;
    let q_dim = dims.num_heads * dims.head_dim;
    let kv_dim = dims.num_kv_heads * dims.head_dim;
    if batch.q_stride < q_dim || !out.len().is_multiple_of(q_dim) {
        return Err(Error::InvalidShape(format!(
            "gqa_causal_batch_cpu: q_stride {} / out {} incompatible with q_dim {q_dim}",
            batch.q_stride,
            out.len()
        )));
    }
    let num_tokens = out.len().div_euclid(q_dim);
    let positions = batch.first_pos + num_tokens;
    let q_needed = num_tokens
        .checked_sub(1)
        .map_or(0, |last| last * batch.q_stride + q_dim);
    if q.len() < q_needed
        || keys.positions < positions
        || keys.num_kv_heads != dims.num_kv_heads
        || keys.head_dim != dims.head_dim
        || v.len() < positions * kv_dim
    {
        return Err(Error::InvalidShape(format!(
            "gqa_causal_batch_cpu: {num_tokens} tokens at {} need {positions} kv positions; q {} keys {}x{}x{} v {}",
            batch.first_pos,
            q.len(),
            keys.num_kv_heads,
            keys.head_dim,
            keys.positions,
            v.len()
        )));
    }
    let table = flm_cpu_kernels::active_table();
    let mut scores = vec![0.0f32; dims.group * positions];
    for (token, out_tok) in out.chunks_exact_mut(q_dim).enumerate() {
        let seq_len = batch.first_pos + token + 1;
        let start = dims.window_start(seq_len);
        let q_tok = q
            .get(token * batch.q_stride..token * batch.q_stride + q_dim)
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "gqa_causal_batch_cpu: query token {token} out of range"
                ))
            })?;
        for (kv_head, (q_group, out_group)) in q_tok
            .chunks_exact(dims.group * dims.head_dim)
            .zip(out_tok.chunks_exact_mut(dims.group * dims.head_dim))
            .enumerate()
        {
            let span = seq_len - start;
            for (g, q_head) in q_group.chunks_exact(dims.head_dim).enumerate() {
                let Some(row) = scores.get_mut(g * positions..g * positions + span) else {
                    continue;
                };
                keys.score_span(table, kv_head, q_head, start..seq_len, row);
                for s in row.iter_mut() {
                    *s *= batch.params.scale;
                    if batch.params.softcap > 0.0 {
                        *s = batch.params.softcap * (*s / batch.params.softcap).tanh();
                    }
                }
                let max_score = row.iter().copied().fold(GQA_INITIAL_MAX_SCORE, f32::max);
                let sum_exp = super::elementwise::exp_shifted_inplace(row, max_score);
                let inv_sum_exp = 1.0 / (sum_exp + GQA_SOFTMAX_EPSILON);
                for s in row.iter_mut() {
                    *s *= inv_sum_exp;
                }
            }
            let v_rows = v
                .get((start * dims.num_kv_heads + kv_head) * dims.head_dim..)
                .unwrap_or(&[]);
            for (g, out_head) in out_group.chunks_exact_mut(dims.head_dim).enumerate() {
                let weights = scores
                    .get(g * positions..g * positions + span)
                    .unwrap_or(&[]);
                (table.weighted_row_sum)(out_head, weights, v_rows, kv_dim);
            }
        }
    }
    Ok(())
}
