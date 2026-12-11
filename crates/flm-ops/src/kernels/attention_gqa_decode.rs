//! CPU Grouped-Query Attention decode that reads the KV cache in its storage precision.
//!
//! The `bf16` path scores directly on packed words instead of unpacking the whole cache to `f32`
//! every step, and query heads are spread over the global CPU pool once the per-step work is
//! large enough to amortize a dispatch.

use flm_common::{Error, Result, parallel_scoped::scoped_chunks_mut};
use wide::f32x8;

use super::{
    attention_gqa::{GQA_INITIAL_MAX_SCORE, GQA_SOFTMAX_EPSILON, GqaParams, MAX_GQA_HEAD_DIM},
    attention_gqa_workspace::STACK_SCORES_CAP,
};

/// `f32` lanes per SIMD step of the row kernels.
const LANES: usize = 8;
/// `bf16` values packed into one 32-bit storage word (low half first).
const BF16_PER_WORD: usize = 2;
/// Bit offset of the low `bf16` half when widened to an `f32` bit pattern.
const BF16_LOW_SHIFT: u32 = 16;
/// Mask selecting the high `bf16` half of a storage word as an `f32` bit pattern.
const BF16_HIGH_MASK: u32 = 0xFFFF_0000;
/// Minimum `seq_len * num_heads * head_dim` multiply-adds of one score pass before query heads are
/// spread over the CPU pool; below it a dispatch costs more than it saves.
const PARALLEL_MIN_SCORE_MACS: usize = 64 * 1024;

/// Borrowed K or V cache tensor laid out `[seq_len, num_kv_heads, head_dim]` in storage precision.
#[derive(Debug, Clone, Copy)]
pub enum KvRows<'a> {
    /// Plain `f32` elements.
    F32(&'a [f32]),
    /// Two `bf16` values per 32-bit word (low half first) stored as `f32` bit patterns, as written by
    /// [`super::kv_precision::pack_kv_bf16_words`]. Requires an even `head_dim`.
    Bf16Pairs(&'a [f32]),
}

impl KvRows<'_> {
    /// Number of logical elements held by the tensor.
    const fn elements(self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::Bf16Pairs(words) => words.len() * BF16_PER_WORD,
        }
    }
}

/// Row access for one storage format; query and accumulator vectors use the format's lane layout.
trait RowFormat: Copy + Sync {
    /// Copies a natural-order head vector into this format's lane layout.
    fn load(head: &[f32], lanes: &mut [f32]);
    /// Writes a lane-layout vector back in natural order.
    fn store(lanes: &[f32], head: &mut [f32]);
    /// Dot product of the row starting at element `start` with the lane-layout `query`.
    fn dot(self, start: usize, query: &[f32]) -> f32;
    /// Adds `weight * row` (row starting at element `start`) to the lane-layout `acc`.
    fn accumulate(self, start: usize, weight: f32, acc: &mut [f32]);
}

/// `f32` rows; the lane layout is the natural order.
#[derive(Clone, Copy)]
struct F32Rows<'a>(&'a [f32]);

impl RowFormat for F32Rows<'_> {
    fn load(head: &[f32], lanes: &mut [f32]) {
        lanes.copy_from_slice(head);
    }

    fn store(lanes: &[f32], head: &mut [f32]) {
        head.copy_from_slice(lanes);
    }

    fn dot(self, start: usize, query: &[f32]) -> f32 {
        self.0
            .get(start..start + query.len())
            .map_or(0.0, |row| flm_simd::dot_f32(query, row))
    }

    fn accumulate(self, start: usize, weight: f32, acc: &mut [f32]) {
        let Some(row) = self.0.get(start..start + acc.len()) else {
            return;
        };
        let w = f32x8::splat(weight);
        let (acc_chunks, acc_tail) = acc.as_chunks_mut::<LANES>();
        let (row_chunks, row_tail) = row.as_chunks::<LANES>();
        for (a, r) in acc_chunks.iter_mut().zip(row_chunks) {
            *a = f32x8::new(*r).mul_add(w, f32x8::new(*a)).to_array();
        }
        for (a, &r) in acc_tail.iter_mut().zip(row_tail) {
            *a += weight * r;
        }
    }
}

/// Packed `bf16` pair rows; the lane layout holds even elements in the first half and odd elements
/// in the second, so each storage word feeds one even and one odd lane without shuffles.
#[derive(Clone, Copy)]
struct Bf16PairRows<'a>(&'a [f32]);

/// Widens the low and high `bf16` halves of eight storage words to two `f32x8` vectors.
fn widen_bf16_pairs(words: &[f32; LANES]) -> (f32x8, f32x8) {
    let low = words.map(|w| f32::from_bits(w.to_bits() << BF16_LOW_SHIFT));
    let high = words.map(|w| f32::from_bits(w.to_bits() & BF16_HIGH_MASK));
    (f32x8::new(low), f32x8::new(high))
}

/// Widens the low and high `bf16` halves of one storage word.
const fn widen_bf16_pair(word: f32) -> (f32, f32) {
    let bits = word.to_bits();
    (
        f32::from_bits(bits << BF16_LOW_SHIFT),
        f32::from_bits(bits & BF16_HIGH_MASK),
    )
}

impl<'a> Bf16PairRows<'a> {
    /// Storage words of the row starting at element `start` spanning `len` elements.
    fn row(self, start: usize, len: usize) -> Option<&'a [f32]> {
        let first = start.div_euclid(BF16_PER_WORD);
        self.0.get(first..first + len.div_euclid(BF16_PER_WORD))
    }
}

impl RowFormat for Bf16PairRows<'_> {
    fn load(head: &[f32], lanes: &mut [f32]) {
        let (even, odd) = lanes.split_at_mut(head.len().div_euclid(BF16_PER_WORD));
        for ((pair, e), o) in head
            .as_chunks::<BF16_PER_WORD>()
            .0
            .iter()
            .zip(even)
            .zip(odd)
        {
            let [lo, hi] = *pair;
            *e = lo;
            *o = hi;
        }
    }

    fn store(lanes: &[f32], head: &mut [f32]) {
        let (even, odd) = lanes.split_at(head.len().div_euclid(BF16_PER_WORD));
        for ((pair, &e), &o) in head
            .as_chunks_mut::<BF16_PER_WORD>()
            .0
            .iter_mut()
            .zip(even)
            .zip(odd)
        {
            *pair = [e, o];
        }
    }

    fn dot(self, start: usize, query: &[f32]) -> f32 {
        let Some(row) = self.row(start, query.len()) else {
            return 0.0;
        };
        let (even, odd) = query.split_at(row.len());
        let (row_chunks, row_tail) = row.as_chunks::<LANES>();
        let (even_chunks, even_tail) = even.as_chunks::<LANES>();
        let (odd_chunks, odd_tail) = odd.as_chunks::<LANES>();
        let mut acc = f32x8::ZERO;
        for ((words, e), o) in row_chunks.iter().zip(even_chunks).zip(odd_chunks) {
            let (low, high) = widen_bf16_pairs(words);
            acc = low.mul_add(f32x8::new(*e), acc);
            acc = high.mul_add(f32x8::new(*o), acc);
        }
        let mut sum = acc.reduce_add();
        for ((&word, &e), &o) in row_tail.iter().zip(even_tail).zip(odd_tail) {
            let (low, high) = widen_bf16_pair(word);
            sum += low * e + high * o;
        }
        sum
    }

    fn accumulate(self, start: usize, weight: f32, acc: &mut [f32]) {
        let Some(row) = self.row(start, acc.len()) else {
            return;
        };
        let w = f32x8::splat(weight);
        let (even, odd) = acc.split_at_mut(row.len());
        let (row_chunks, row_tail) = row.as_chunks::<LANES>();
        let (even_chunks, even_tail) = even.as_chunks_mut::<LANES>();
        let (odd_chunks, odd_tail) = odd.as_chunks_mut::<LANES>();
        for ((words, e), o) in row_chunks.iter().zip(even_chunks).zip(odd_chunks) {
            let (low, high) = widen_bf16_pairs(words);
            *e = low.mul_add(w, f32x8::new(*e)).to_array();
            *o = high.mul_add(w, f32x8::new(*o)).to_array();
        }
        for ((&word, e), o) in row_tail.iter().zip(even_tail).zip(odd_tail) {
            let (low, high) = widen_bf16_pair(word);
            *e += weight * low;
            *o += weight * high;
        }
    }
}

/// Validated decode geometry shared by every head.
#[derive(Clone, Copy)]
struct DecodeShape {
    num_kv_heads: usize,
    head_dim: usize,
    group_size: usize,
    first_token: usize,
    seq_len: usize,
    scale: f32,
    softcap: f32,
}

/// Attends query head `head` over the active window, writing `out_head`.
fn decode_head<R: RowFormat>(
    (k, v): (R, R),
    shape: DecodeShape,
    head: usize,
    q_head: &[f32],
    sink_logit: Option<f32>,
    out_head: &mut [f32],
    scores: &mut [f32],
) {
    let head_dim = shape.head_dim;
    let kv_head = head.div_euclid(shape.group_size);
    let mut query = [0.0f32; MAX_GQA_HEAD_DIM];
    let mut acc = [0.0f32; MAX_GQA_HEAD_DIM];
    let (Some(query), Some(acc)) = (query.get_mut(..head_dim), acc.get_mut(..head_dim)) else {
        return;
    };
    R::load(q_head, query);
    let row_start = |t: usize| (t * shape.num_kv_heads + kv_head) * head_dim;

    let mut max_score = GQA_INITIAL_MAX_SCORE;
    for (t, slot) in (shape.first_token..shape.seq_len).zip(scores.iter_mut()) {
        let mut score = k.dot(row_start(t), query) * shape.scale;
        if shape.softcap > 0.0 {
            score = shape.softcap * (score / shape.softcap).tanh();
        }
        max_score = max_score.max(score);
        *slot = score;
    }
    if let Some(sink) = sink_logit {
        max_score = max_score.max(sink);
    }
    let mut sum_exp = super::elementwise::exp_shifted_inplace(scores, max_score);
    if let Some(sink) = sink_logit {
        sum_exp += (sink - max_score).exp();
    }
    let inv_sum_exp = 1.0 / (sum_exp + GQA_SOFTMAX_EPSILON);
    for (t, &weight) in (shape.first_token..shape.seq_len).zip(scores.iter()) {
        v.accumulate(row_start(t), weight * inv_sum_exp, acc);
    }
    R::store(acc, out_head);
}

/// Runs every query head, in parallel across the CPU pool when the step is large enough.
fn decode_heads<R: RowFormat>(
    kv: (R, R),
    shape: DecodeShape,
    q: &[f32],
    attn_sinks: Option<&[f32]>,
    out: &mut [f32],
) {
    let head_dim = shape.head_dim;
    let active_tokens = shape.seq_len - shape.first_token;
    let num_heads = out.len().div_euclid(head_dim);
    if active_tokens * num_heads * head_dim < PARALLEL_MIN_SCORE_MACS {
        let mut scores_stack = [0.0f32; STACK_SCORES_CAP];
        let mut scores_heap = Vec::new();
        let scores: &mut [f32] = if let Some(sub) = scores_stack.get_mut(..active_tokens) {
            sub
        } else {
            scores_heap.resize(active_tokens, 0.0);
            &mut scores_heap
        };
        for (head, (q_head, out_head)) in q
            .chunks_exact(head_dim)
            .zip(out.chunks_exact_mut(head_dim))
            .enumerate()
        {
            let sink = attn_sinks.and_then(|s| s.get(head).copied());
            decode_head(kv, shape, head, q_head, sink, out_head, scores);
        }
        return;
    }
    scoped_chunks_mut(out, head_dim, |head, out_head| {
        let q_start = head * head_dim;
        if let Some(q_head) = q.get(q_start..q_start + head_dim) {
            let mut scores_stack = [0.0f32; STACK_SCORES_CAP];
            let mut scores_heap = Vec::new();
            let scores: &mut [f32] = if let Some(sub) = scores_stack.get_mut(..active_tokens) {
                sub
            } else {
                scores_heap.resize(active_tokens, 0.0);
                &mut scores_heap
            };
            let sink = attn_sinks.and_then(|s| s.get(head).copied());
            decode_head(kv, shape, head, q_head, sink, out_head, scores);
        }
    });
}

/// Grouped-Query Attention (GQA/MHA/MQA) decode for one query token with optional head sinks.
///
/// Reads the KV cache in its native storage precision (`k` and `v` must share one [`KvRows`]
/// variant) and folds optional per-head learned attention sink logits (`attn_sinks`, length
/// `num_heads`) into the online softmax denominator.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `params.head_dim` exceeds [`MAX_GQA_HEAD_DIM`], if
/// `num_heads` is not a multiple of `num_kv_heads`, if any buffer length disagrees with `params`,
/// if `k` and `v` use different variants, if `attn_sinks` length differs from `num_heads`, or if
/// a [`KvRows::Bf16Pairs`] tensor has an odd `head_dim`.
pub fn gqa_decode_rows_cpu_with_sinks(
    q: &[f32],
    k: KvRows<'_>,
    v: KvRows<'_>,
    params: &GqaParams,
    attn_sinks: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    let (num_heads, num_kv_heads, head_dim, seq_len, sliding_window) = (
        usize::try_from(params.num_heads).map_err(shape_error)?,
        usize::try_from(params.num_kv_heads).map_err(shape_error)?,
        usize::try_from(params.head_dim).map_err(shape_error)?,
        usize::try_from(params.seq_len).map_err(shape_error)?,
        usize::try_from(params.sliding_window & super::attention_gqa::GQA_WINDOW_MASK)
            .map_err(shape_error)?,
    );
    if head_dim == 0 || head_dim > MAX_GQA_HEAD_DIM {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_rows_cpu: head_dim {head_dim} outside 1..={MAX_GQA_HEAD_DIM}"
        )));
    }
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_rows_cpu: num_heads {num_heads} is not a multiple of num_kv_heads {num_kv_heads}"
        )));
    }
    if let Some(sinks) = attn_sinks
        && sinks.len() != num_heads
    {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_rows_cpu: attn_sinks len {} != num_heads {num_heads}",
            sinks.len()
        )));
    }
    let kv_elements = seq_len * num_kv_heads * head_dim;
    if q.len() != num_heads * head_dim
        || out.len() != num_heads * head_dim
        || k.elements() != kv_elements
        || v.elements() != kv_elements
    {
        return Err(Error::InvalidShape(format!(
            "gqa_decode_rows_cpu: q {} / out {} / k {} / v {} elements disagree with {num_heads} heads x {head_dim} dims and {kv_elements} KV elements",
            q.len(),
            out.len(),
            k.elements(),
            v.elements(),
        )));
    }
    let first_token = if sliding_window > 0 && seq_len > sliding_window {
        seq_len - sliding_window
    } else {
        0
    };
    let shape = DecodeShape {
        num_kv_heads,
        head_dim,
        group_size: num_heads.div_euclid(num_kv_heads),
        first_token,
        seq_len,
        scale: params.scale,
        softcap: params.softcap,
    };
    match (k, v) {
        (KvRows::F32(k), KvRows::F32(v)) => {
            decode_heads((F32Rows(k), F32Rows(v)), shape, q, attn_sinks, out);
        }
        (KvRows::Bf16Pairs(k), KvRows::Bf16Pairs(v)) if head_dim.is_multiple_of(BF16_PER_WORD) => {
            decode_heads(
                (Bf16PairRows(k), Bf16PairRows(v)),
                shape,
                q,
                attn_sinks,
                out,
            );
        }
        _ => {
            return Err(Error::InvalidShape(format!(
                "gqa_decode_rows_cpu: unsupported K/V row formats {k:?} / {v:?} for head_dim {head_dim}"
            )));
        }
    }
    Ok(())
}

/// Grouped-Query Attention (GQA/MHA/MQA) decode for one query token over a KV cache read in its
/// storage precision (`k` and `v` must share one [`KvRows`] variant).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions or buffer lengths disagree with `params`.
pub fn gqa_decode_rows_cpu(
    q: &[f32],
    k: KvRows<'_>,
    v: KvRows<'_>,
    params: &GqaParams,
    out: &mut [f32],
) -> Result<()> {
    gqa_decode_rows_cpu_with_sinks(q, k, v, params, None, out)
}

/// Maps a `u32 -> usize` conversion failure to [`Error::InvalidShape`].
fn shape_error(err: std::num::TryFromIntError) -> Error {
    Error::InvalidShape(format!(
        "gqa_decode_rows_cpu: dimension overflows usize: {err}"
    ))
}

pub use super::attention_gqa_workspace::*;
