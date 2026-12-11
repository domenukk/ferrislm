//! Parallel prefill GQA workspace, cached RoPE rotation, 8x8 key transposition, and batched `RMSNorm`.
#![forbid(unsafe_code)]

use flm_common::{
    Error, Result,
    parallel_scoped::{scoped_chunks_mut, scoped_chunks2_mut},
};
use wide::f32x8;

use super::attention_gqa::{GQA_INITIAL_MAX_SCORE, GQA_SOFTMAX_EPSILON, MAX_GQA_HEAD_DIM};

/// `f32` lanes per SIMD step of the row kernels.
const LANES: usize = 8;
/// `bf16` values packed into one 32-bit storage word (low half first).
const BF16_PER_WORD: usize = 2;
/// Bit offset of the low `bf16` half when widened to an `f32` bit pattern.
const BF16_LOW_SHIFT: u32 = 16;
/// Mask selecting the high `bf16` half of a storage word as an `f32` bit pattern.
const BF16_HIGH_MASK: u32 = 0xFFFF_0000;
/// Tokens per dynamically claimed chunk of prefill norm and QKV preparation loops.
const PREFILL_PREP_TOKENS: usize = 8;
/// Tokens per dynamically claimed chunk of causal GQA prefill attention.
const PREFILL_ATTN_TOKENS: usize = 4;
/// Rows of `keys_t` (`kv_head * head_dim + dim`) transposed per parallel work item.
const TRANSPOSE_COL_BLOCK: usize = 32;
/// Tile width/height for cache-friendly 2D matrix transpose.
const TRANSPOSE_TILE: usize = 8;
/// Stack score buffer capacity per causal attention worker thread.
pub(crate) const STACK_SCORES_CAP: usize = 1024;
/// Minimum tokens before parallelizing batched `RMSNorm` across the CPU pool.
const PARALLEL_MIN_NORM_TOKENS: usize = 4;

fn shape_error(err: std::num::TryFromIntError) -> Error {
    Error::InvalidShape(format!(
        "gqa_decode_rows_cpu: dimension overflows usize: {err}"
    ))
}

/// Parallel batched `RMSNorm` across `x_batch` (`[num_tokens, weight.len()]`).
pub fn parallel_rmsnorm_batch_cpu(
    x_batch: &[f32],
    weight: &[f32],
    eps: f32,
    out_batch: &mut [f32],
) {
    let dim = weight.len();
    if dim == 0 {
        return;
    }
    let num_tokens = out_batch.len().div_euclid(dim);
    if num_tokens < PARALLEL_MIN_NORM_TOKENS {
        for (x_tok, out_tok) in x_batch
            .chunks_exact(dim)
            .zip(out_batch.chunks_exact_mut(dim))
        {
            super::norm::rmsnorm_cpu(x_tok, weight, eps, out_tok);
        }
        return;
    }
    scoped_chunks_mut(
        out_batch,
        PREFILL_PREP_TOKENS * dim,
        |chunk_idx, out_sub| {
            let first = chunk_idx * PREFILL_PREP_TOKENS * dim;
            if let Some(x_sub) = x_batch.get(first..first + out_sub.len()) {
                for (x_tok, out_tok) in x_sub.chunks_exact(dim).zip(out_sub.chunks_exact_mut(dim)) {
                    super::norm::rmsnorm_cpu(x_tok, weight, eps, out_tok);
                }
            }
        },
    );
}

/// Parallel in-place batched `RMSNorm` across `x_batch` (`[num_tokens, weight.len()]`).
pub fn parallel_rmsnorm_inplace_batch_cpu(x_batch: &mut [f32], weight: &[f32], eps: f32) {
    let dim = weight.len();
    if dim == 0 {
        return;
    }
    let num_tokens = x_batch.len().div_euclid(dim);
    if num_tokens < PARALLEL_MIN_NORM_TOKENS {
        for x_tok in x_batch.chunks_exact_mut(dim) {
            super::norm::rmsnorm_inplace_cpu(x_tok, weight, eps);
        }
        return;
    }
    scoped_chunks_mut(x_batch, PREFILL_PREP_TOKENS * dim, |_chunk_idx, x_sub| {
        for x_tok in x_sub.chunks_exact_mut(dim) {
            super::norm::rmsnorm_inplace_cpu(x_tok, weight, eps);
        }
    });
}

/// Parallel fused residual `Add + RMSNorm` across a prefill token batch in a single pool barrier.
pub fn parallel_add_rmsnorm_cpu(
    residual_inout: &mut [f32],
    delta: &[f32],
    control_vector: Option<&[f32]>,
    weight: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    let dim = weight.len();
    if dim == 0 || residual_inout.len() < PARALLEL_MIN_NORM_TOKENS * dim {
        super::norm::add_rmsnorm(residual_inout, delta, control_vector, weight, eps, norm_out);
        return;
    }
    let chunk_elems = PREFILL_PREP_TOKENS * dim;
    scoped_chunks2_mut(
        norm_out,
        chunk_elems,
        residual_inout,
        chunk_elems,
        |chunk_idx, out_sub, r_sub| {
            let first = chunk_idx * chunk_elems;
            let len = out_sub.len().min(r_sub.len());
            let Some(d_sub) = delta.get(first..first + len) else {
                return;
            };
            for ((r_tok, d_tok), out_tok) in r_sub
                .chunks_exact_mut(dim)
                .zip(d_sub.chunks_exact(dim))
                .zip(out_sub.chunks_exact_mut(dim))
            {
                if let Some(cv) = control_vector {
                    for ((r, &d), &c) in r_tok.iter_mut().zip(d_tok).zip(cv) {
                        if c == 0.0 {
                            *r += d;
                        } else {
                            *r += d + c;
                        }
                    }
                } else {
                    for (r, &d) in r_tok.iter_mut().zip(d_tok) {
                        *r += d;
                    }
                }
                super::norm::rmsnorm_cpu(r_tok, weight, eps, out_tok);
            }
        },
    );
}

#[inline]
const fn round_f32_to_bf16_rne(value: f32) -> f32 {
    let bits = value.to_bits();
    let high = bits >> 16;
    let bf16_bits = if bits & 0x7FFF_FFFF > 0x7F80_0000 {
        high | 0x0040
    } else if bits & 0x0000_8000 != 0 && bits & 0x0001_FFFF != 0 {
        high + 1
    } else {
        high
    };
    f32::from_bits(bf16_bits << 16)
}

#[inline]
fn apply_rope_from_cos_sin_pairs(
    head_slice: &mut [f32],
    cos_sin: &[f32],
    layout: super::rope::RopeLayout,
) {
    let head_dim = head_slice.len();
    let rotary_dim = cos_sin.len();
    if rotary_dim == 0 || rotary_dim > head_dim {
        return;
    }
    match layout {
        super::rope::RopeLayout::Interleaved => {
            let Some(rope_slice) = head_slice.get_mut(head_dim - rotary_dim..head_dim) else {
                return;
            };
            let (chunks8, rem8) = rope_slice.as_chunks_mut::<8>();
            let (cs8, cs_rem) = cos_sin.as_chunks::<8>();
            for (pair4, &[c0, s0, c1, s1, c2, s2, c3, s3]) in chunks8.iter_mut().zip(cs8) {
                let [v0, v1, v2, v3, v4, v5, v6, v7] = *pair4;
                pair4[0] = v0 * c0 - v1 * s0;
                pair4[1] = v0 * s0 + v1 * c0;
                pair4[2] = v2 * c1 - v3 * s1;
                pair4[3] = v2 * s1 + v3 * c1;
                pair4[4] = v4 * c2 - v5 * s2;
                pair4[5] = v4 * s2 + v5 * c2;
                pair4[6] = v6 * c3 - v7 * s3;
                pair4[7] = v6 * s3 + v7 * c3;
            }
            let (rem_pairs, _) = rem8.as_chunks_mut::<2>();
            let (cs_pairs, _) = cs_rem.as_chunks::<2>();
            for (pair, &[c, s]) in rem_pairs.iter_mut().zip(cs_pairs) {
                let [ve, vo] = *pair;
                pair[0] = ve * c - vo * s;
                pair[1] = ve * s + vo * c;
            }
        }
        super::rope::RopeLayout::NeoX => {
            let half_d = rotary_dim.div_euclid(2);
            let Some(rope_slice) = head_slice.get_mut(..rotary_dim) else {
                return;
            };
            let (x1_slice, x2_slice) = rope_slice.split_at_mut(half_d);
            let (cs_pairs, _) = cos_sin.as_chunks::<2>();
            for ((v1, v2), &[c, s]) in x1_slice.iter_mut().zip(x2_slice).zip(cs_pairs) {
                let (a, b) = (*v1, *v2);
                *v1 = a * c - b * s;
                *v2 = a * s + b * c;
            }
        }
    }
}

/// Transposes rows `col_start..col_start + dst_cols.len() / positions` of `k` (`[positions, kv_dim]`)
/// into `dst_cols` (`[cols_in_block, positions]`) using `8x8` cache-friendly register tiles.
fn transpose_cols_tiled(
    k: &[f32],
    positions: usize,
    kv_dim: usize,
    col_start: usize,
    dst_cols: &mut [f32],
) {
    let cols = dst_cols.len().div_euclid(positions);
    let mut c_off = 0;
    while c_off + TRANSPOSE_TILE <= cols {
        let col = col_start + c_off;
        let mut p_off = 0;
        while p_off + TRANSPOSE_TILE <= positions {
            let mut tile = [[0.0f32; TRANSPOSE_TILE]; TRANSPOSE_TILE];
            for p in 0..TRANSPOSE_TILE {
                let src_idx = (p_off + p) * kv_dim + col;
                if let Some(src) = k.get(src_idx..src_idx + TRANSPOSE_TILE) {
                    for (tile_col, &val) in tile.iter_mut().zip(src) {
                        if let Some(slot) = tile_col.get_mut(p) {
                            *slot = val;
                        }
                    }
                }
            }
            for (c, tile_col) in tile.iter().enumerate() {
                let dst_idx = (c_off + c) * positions + p_off;
                if let Some(dst) = dst_cols.get_mut(dst_idx..dst_idx + TRANSPOSE_TILE) {
                    dst.copy_from_slice(tile_col);
                }
            }
            p_off += TRANSPOSE_TILE;
        }
        for pos in p_off..positions {
            let src_idx = pos * kv_dim + col;
            if let Some(src) = k.get(src_idx..src_idx + TRANSPOSE_TILE) {
                for (c, &val) in src.iter().enumerate() {
                    if let Some(slot) = dst_cols.get_mut((c_off + c) * positions + pos) {
                        *slot = val;
                    }
                }
            }
        }
        c_off += TRANSPOSE_TILE;
    }
    for c in c_off..cols {
        let col = col_start + c;
        if let Some(dst_row) = dst_cols.get_mut(c * positions..(c + 1) * positions) {
            for (pos, slot) in dst_row.iter_mut().enumerate() {
                if let Some(&val) = k.get(pos * kv_dim + col) {
                    *slot = val;
                }
            }
        }
    }
}

/// Packs one `f32` row into `bf16` storage words (low half first).
#[inline]
fn pack_bf16_row(row: &[f32], dst_words: &mut [f32]) {
    let (pairs, _) = row.as_chunks::<BF16_PER_WORD>();
    for (slot, &[lo, hi]) in dst_words.iter_mut().zip(pairs) {
        *slot = f32::from_bits((lo.to_bits() >> BF16_LOW_SHIFT) | (hi.to_bits() & BF16_HIGH_MASK));
    }
}

/// QKV preparation parameters for [`PrefillGqaWorkspace::prepare_qkv_rows`].
#[derive(Debug, Clone, Copy)]
pub struct PrefillQkvPrep<'a> {
    /// Number of tokens in the prefill chunk.
    pub num_tokens: usize,
    /// Stride of each query row in `q_raw_batch`.
    pub q_proj_dim: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value attention heads.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Starting sequence position of the chunk.
    pub base_pos: usize,
    /// Rotary embedding pairing layout.
    pub layout: super::rope::RopeLayout,
    /// Rotary inverse frequencies (`rotary_dim / 2` entries).
    pub inv_freqs: &'a [f32],
    /// Factor multiplied into `cos` and `sin` (`1.0` unless `YaRN`).
    pub attention_scaling: f32,
    /// Optional query projection bias (`[q_proj_dim]`).
    pub q_bias: Option<&'a [f32]>,
    /// Optional key projection bias (`[kv_dim]`).
    pub k_bias: Option<&'a [f32]>,
    /// Optional value projection bias (`[kv_dim]`).
    pub v_bias: Option<&'a [f32]>,
    /// Optional per-head query `RMSNorm` `(weight, eps)`.
    pub q_norm: Option<(&'a [f32], f32)>,
    /// Optional per-head key `RMSNorm` `(weight, eps)`.
    pub k_norm: Option<(&'a [f32], f32)>,
    /// Optional per-head scale-free value `RMSNorm` epsilon (`Gemma 4`).
    pub v_norm_eps: Option<f32>,
    /// Round `k_batch` and `v_batch` in-place to `bf16` RNE so they match a `Bf16` KV cache without unpacking.
    pub round_kv_bf16: bool,
}

/// Reusable host scratch workspace for batched CPU GQA prefill (`L146.B.2`).
#[derive(Debug, Default)]
pub struct PrefillGqaWorkspace {
    /// Raw query projection buffer (`[num_tokens, q_proj_dim]`).
    pub q_raw_batch: Vec<f32>,
    /// Key projection buffer (`[num_tokens, kv_dim]`).
    pub k_batch: Vec<f32>,
    /// Value projection buffer (`[num_tokens, kv_dim]`).
    pub v_batch: Vec<f32>,
    /// Attention output buffer before `o_proj` (`[num_tokens, q_dim]`).
    pub attn_out_batch: Vec<f32>,
    /// Transposed keys buffer (`[num_kv_heads, head_dim, positions]`).
    pub keys_t: Vec<f32>,
    /// Interleaved `(cos, sin)` pairs (`[num_tokens, rotary_dim]`) cached across layers.
    cos_sin_batch: Vec<f32>,
    cached_base_pos: usize,
    cached_num_tokens: usize,
    cached_attention_scaling_bits: u32,
    cached_inv_freqs: Vec<f32>,
}

impl PrefillGqaWorkspace {
    /// Creates an empty zero-capacity workspace usable in `const` initializers.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            q_raw_batch: Vec::new(),
            k_batch: Vec::new(),
            v_batch: Vec::new(),
            attn_out_batch: Vec::new(),
            keys_t: Vec::new(),
            cos_sin_batch: Vec::new(),
            cached_base_pos: 0,
            cached_num_tokens: 0,
            cached_attention_scaling_bits: 0,
            cached_inv_freqs: Vec::new(),
        }
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static PREFILL_GQA_WORKSPACE: std::cell::RefCell<PrefillGqaWorkspace> =
        const { std::cell::RefCell::new(PrefillGqaWorkspace::new()) };
}

/// Borrows the thread-local [`PrefillGqaWorkspace`] for the duration of `f`.
pub fn with_prefill_gqa_workspace<R>(f: impl FnOnce(&mut PrefillGqaWorkspace) -> R) -> R {
    PREFILL_GQA_WORKSPACE.with(|cell| {
        let Ok(mut ws) = cell.try_borrow_mut() else {
            let mut fallback = PrefillGqaWorkspace::default();
            return f(&mut fallback);
        };
        f(&mut ws)
    })
}

impl PrefillGqaWorkspace {
    /// Sizes `q_raw_batch`, `k_batch`, `v_batch`, and `attn_out_batch` without zero-filling existing capacity.
    pub fn resize_qkv(
        &mut self,
        num_tokens: usize,
        q_proj_dim: usize,
        kv_dim: usize,
        q_dim: usize,
    ) {
        self.q_raw_batch.resize(num_tokens * q_proj_dim, 0.0);
        self.k_batch.resize(num_tokens * kv_dim, 0.0);
        self.v_batch.resize(num_tokens * kv_dim, 0.0);
        self.attn_out_batch.resize(num_tokens * q_dim, 0.0);
    }

    fn ensure_rope_cos_sin(
        &mut self,
        base_pos: usize,
        num_tokens: usize,
        inv_freqs: &[f32],
        attention_scaling: f32,
    ) {
        let scaling_bits = attention_scaling.to_bits();
        if self.cached_base_pos == base_pos
            && self.cached_num_tokens == num_tokens
            && self.cached_attention_scaling_bits == scaling_bits
            && self.cached_inv_freqs.as_slice() == inv_freqs
        {
            return;
        }
        let rotary_dim = inv_freqs.len() * 2;
        let total = num_tokens * rotary_dim;
        self.cos_sin_batch.resize(total, 0.0);
        let (pairs, _) = self.cos_sin_batch.as_chunks_mut::<2>();
        for pair in pairs {
            *pair = [attention_scaling, 0.0];
        }
        if rotary_dim > 0 && num_tokens > 0 {
            scoped_chunks_mut(
                &mut self.cos_sin_batch,
                PREFILL_PREP_TOKENS * rotary_dim,
                |chunk_idx, chunk| {
                    let chunk_tokens = chunk.len().div_euclid(rotary_dim);
                    super::rope::rope_cpu_with_freqs(
                        chunk,
                        chunk_tokens,
                        1,
                        rotary_dim,
                        base_pos + chunk_idx * PREFILL_PREP_TOKENS,
                        super::rope::RopeLayout::Interleaved,
                        Some(inv_freqs),
                    );
                },
            );
        }
        self.cached_base_pos = base_pos;
        self.cached_num_tokens = num_tokens;
        self.cached_attention_scaling_bits = scaling_bits;
        self.cached_inv_freqs.clear();
        self.cached_inv_freqs.extend_from_slice(inv_freqs);
    }

    /// Applies bias, optional per-head `RMSNorm`, cached `RoPE`, and (when `fast_bf16_cache` is
    /// `Some((cache_k, cache_v))`) fuses in-place `bf16` rounding, `Bf16` KV cache packing, and
    /// `8x8`-tiled key transposition into `self.keys_t` within a single parallel pool dispatch.
    pub fn prepare_qkv_rows(
        &mut self,
        prep: &PrefillQkvPrep<'_>,
        fast_bf16_cache: Option<(&mut Vec<f32>, &mut Vec<f32>)>,
    ) {
        self.ensure_rope_cos_sin(
            prep.base_pos,
            prep.num_tokens,
            prep.inv_freqs,
            prep.attention_scaling,
        );
        let kv_dim = prep.num_kv_heads * prep.head_dim;
        let q_rot = prep.num_heads * prep.head_dim;
        let rotary_dim = prep.inv_freqs.len() * 2;
        let total_elems = prep.num_tokens * kv_dim;

        let cos_sin_all = &self.cos_sin_batch;
        let v_active_rows = if prep.v_bias.is_some()
            || prep.v_norm_eps.is_some()
            || prep.round_kv_bf16
            || fast_bf16_cache.is_some()
        {
            prep.num_tokens
        } else {
            0
        };
        let splits = [
            flm_common::parallel_scoped::ColumnSplit {
                data: self
                    .q_raw_batch
                    .get_mut(..prep.num_tokens * prep.q_proj_dim)
                    .unwrap_or(&mut []),
                row_len: prep.q_proj_dim,
                block_cols: prep.q_proj_dim,
                block_rows: PREFILL_PREP_TOKENS,
            },
            flm_common::parallel_scoped::ColumnSplit {
                data: self.k_batch.get_mut(..total_elems).unwrap_or(&mut []),
                row_len: kv_dim,
                block_cols: kv_dim,
                block_rows: PREFILL_PREP_TOKENS,
            },
            flm_common::parallel_scoped::ColumnSplit {
                data: self
                    .v_batch
                    .get_mut(..v_active_rows * kv_dim)
                    .unwrap_or(&mut []),
                row_len: kv_dim,
                block_cols: kv_dim,
                block_rows: PREFILL_PREP_TOKENS,
            },
        ];
        flm_common::parallel_scoped::scoped_column_block_groups_mut(
            splits,
            |split_idx, _col_block, mut view| {
                let row_start = view.row_start();
                for offset in 0..view.rows() {
                    let tok = row_start + offset;
                    let Some(row) = view.row_mut(offset) else {
                        continue;
                    };
                    let cos_sin = cos_sin_all
                        .get(tok * rotary_dim..(tok + 1) * rotary_dim)
                        .unwrap_or(&[]);
                    match split_idx {
                        0 => {
                            if let Some(b) = prep.q_bias {
                                for (val, &bias) in row.iter_mut().zip(b) {
                                    *val += bias;
                                }
                            }
                            if let Some(heads) = row.get_mut(..q_rot) {
                                if let Some((w, eps)) = prep.q_norm {
                                    for h in heads.chunks_exact_mut(prep.head_dim) {
                                        super::norm::rmsnorm_inplace_cpu(h, w, eps);
                                    }
                                }
                                for h in heads.chunks_exact_mut(prep.head_dim) {
                                    apply_rope_from_cos_sin_pairs(h, cos_sin, prep.layout);
                                }
                            }
                        }
                        1 => {
                            if let Some(b) = prep.k_bias {
                                for (val, &bias) in row.iter_mut().zip(b) {
                                    *val += bias;
                                }
                            }
                            if let Some((w, eps)) = prep.k_norm {
                                for h in row.chunks_exact_mut(prep.head_dim) {
                                    super::norm::rmsnorm_inplace_cpu(h, w, eps);
                                }
                            }
                            for h in row.chunks_exact_mut(prep.head_dim) {
                                apply_rope_from_cos_sin_pairs(h, cos_sin, prep.layout);
                            }
                            if prep.round_kv_bf16 {
                                for val in row.iter_mut() {
                                    *val = round_f32_to_bf16_rne(*val);
                                }
                            }
                        }
                        _ => {
                            if let Some(b) = prep.v_bias {
                                for (val, &bias) in row.iter_mut().zip(b) {
                                    *val += bias;
                                }
                            }
                            if let Some(eps) = prep.v_norm_eps {
                                for h in row.chunks_exact_mut(prep.head_dim) {
                                    super::norm::rmsnorm_no_scale_inplace_cpu(h, eps);
                                }
                            }
                            if prep.round_kv_bf16 {
                                for val in row.iter_mut() {
                                    *val = round_f32_to_bf16_rne(*val);
                                }
                            }
                        }
                    }
                }
            },
        );
        if let Some((cache_k, cache_v)) = fast_bf16_cache {
            self.pack_bf16_cache_and_transpose(prep.num_tokens, kv_dim, cache_k, cache_v);
        }
    }

    /// Packs the prepared `k_batch` / `v_batch` rows into the `Bf16` KV cache words and
    /// transposes `k_batch` into `self.keys_t` (`[kv_dim, num_tokens]`) with `8x8` tiles.
    fn pack_bf16_cache_and_transpose(
        &mut self,
        num_tokens: usize,
        kv_dim: usize,
        cache_k: &mut Vec<f32>,
        cache_v: &mut Vec<f32>,
    ) {
        let words_per_tok = kv_dim.div_euclid(BF16_PER_WORD);
        let total_elems = num_tokens * kv_dim;
        cache_k.resize(num_tokens * words_per_tok, 0.0);
        cache_v.resize(num_tokens * words_per_tok, 0.0);
        let k_rows = self.k_batch.get(..total_elems).unwrap_or(&[]);
        let v_rows = self.v_batch.get(..total_elems).unwrap_or(&[]);
        if kv_dim == 0 || words_per_tok == 0 {
            return;
        }
        let chunk_words = PREFILL_PREP_TOKENS * words_per_tok;
        scoped_chunks2_mut(
            cache_k,
            chunk_words,
            cache_v,
            chunk_words,
            |chunk_idx, ck, cv| {
                let first = chunk_idx * PREFILL_PREP_TOKENS * kv_dim;
                let k_src = k_rows.get(first..).unwrap_or(&[]);
                let v_src = v_rows.get(first..).unwrap_or(&[]);
                for (dst, row) in ck
                    .chunks_exact_mut(words_per_tok)
                    .zip(k_src.chunks_exact(kv_dim))
                {
                    pack_bf16_row(row, dst);
                }
                for (dst, row) in cv
                    .chunks_exact_mut(words_per_tok)
                    .zip(v_src.chunks_exact(kv_dim))
                {
                    pack_bf16_row(row, dst);
                }
            },
        );
        self.keys_t.resize(total_elems, 0.0);
        if num_tokens == 0 {
            return;
        }
        scoped_chunks_mut(
            &mut self.keys_t,
            TRANSPOSE_COL_BLOCK * num_tokens,
            |chunk_idx, dst_cols| {
                let col_start = chunk_idx * TRANSPOSE_COL_BLOCK;
                transpose_cols_tiled(k_rows, num_tokens, kv_dim, col_start, dst_cols);
            },
        );
    }

    /// Applies query bias, optional per-head query `RMSNorm`, and cached `RoPE` across
    /// `self.q_raw_batch` for KV-shared layers (`Gemma 4` layers `24..41`).
    pub fn prepare_q_rows_only(&mut self, prep: &PrefillQkvPrep<'_>) {
        self.ensure_rope_cos_sin(
            prep.base_pos,
            prep.num_tokens,
            prep.inv_freqs,
            prep.attention_scaling,
        );
        let q_rot = prep.num_heads * prep.head_dim;
        let rotary_dim = prep.inv_freqs.len() * 2;
        let cos_sin_all = &self.cos_sin_batch;
        let Some(q_slice) = self
            .q_raw_batch
            .get_mut(..prep.num_tokens * prep.q_proj_dim)
        else {
            return;
        };
        scoped_chunks_mut(
            q_slice,
            PREFILL_PREP_TOKENS * prep.q_proj_dim,
            |chunk_idx, q_sub| {
                let first_tok = chunk_idx * PREFILL_PREP_TOKENS;
                for (tok_off, row) in q_sub.chunks_exact_mut(prep.q_proj_dim).enumerate() {
                    let tok = first_tok + tok_off;
                    let cos_sin = cos_sin_all
                        .get(tok * rotary_dim..(tok + 1) * rotary_dim)
                        .unwrap_or(&[]);
                    if let Some(b) = prep.q_bias {
                        for (val, &bias) in row.iter_mut().zip(b) {
                            *val += bias;
                        }
                    }
                    if let Some(heads) = row.get_mut(..q_rot) {
                        if let Some((w, eps)) = prep.q_norm {
                            for h in heads.chunks_exact_mut(prep.head_dim) {
                                super::norm::rmsnorm_inplace_cpu(h, w, eps);
                            }
                        }
                        for h in heads.chunks_exact_mut(prep.head_dim) {
                            apply_rope_from_cos_sin_pairs(h, cos_sin, prep.layout);
                        }
                    }
                }
            },
        );
    }

    /// Transposes `k_f32_all` (`[positions, num_kv_heads, head_dim]`) into `self.keys_t`
    /// (`[num_kv_heads, head_dim, positions]`) in parallel using `8x8` tiles.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `k_f32_all` is not a whole number of positions.
    pub fn transpose_keys_parallel(
        &mut self,
        k_f32_all: &[f32],
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<usize> {
        let kv_dim = num_kv_heads * head_dim;
        if kv_dim == 0 || !k_f32_all.len().is_multiple_of(kv_dim) {
            return Err(Error::InvalidShape(format!(
                "TransposedKeys: {} key floats are not whole positions of {num_kv_heads} x {head_dim}",
                k_f32_all.len()
            )));
        }
        let positions = k_f32_all.len().div_euclid(kv_dim);
        self.keys_t.resize(k_f32_all.len(), 0.0);
        if positions == 0 {
            return Ok(0);
        }
        scoped_chunks_mut(
            &mut self.keys_t,
            TRANSPOSE_COL_BLOCK * positions,
            |chunk_idx, dst_cols| {
                let col_start = chunk_idx * TRANSPOSE_COL_BLOCK;
                transpose_cols_tiled(k_f32_all, positions, kv_dim, col_start, dst_cols);
            },
        );
        Ok(positions)
    }

    /// Evaluates causal GQA attention over `self.q_raw_batch`, `self.keys_t`, and `v_f32_all`
    /// into `self.attn_out_batch` in parallel without per-chunk heap allocations.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions or buffer lengths disagree.
    pub fn eval_causal_gqa_batch(
        &mut self,
        positions: usize,
        v_f32_all: &[f32],
        batch: &super::attention_gqa_batched::GqaCausalBatch,
        attn_output_gate: bool,
    ) -> Result<()> {
        self.eval_causal_gqa_batch_with_sinks(positions, v_f32_all, batch, attn_output_gate, None)
    }

    /// Evaluates causal GQA attention with optional per-head learned attention sink logits
    /// (`attn_sinks`, length `num_heads`) in parallel without per-chunk heap allocations.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions, `attn_sinks`, or buffer lengths disagree.
    pub fn eval_causal_gqa_batch_with_sinks(
        &mut self,
        positions: usize,
        v_f32_all: &[f32],
        batch: &super::attention_gqa_batched::GqaCausalBatch,
        attn_output_gate: bool,
        attn_sinks: Option<&[f32]>,
    ) -> Result<()> {
        let (num_heads, num_kv_heads, head_dim, sliding_window) = (
            usize::try_from(batch.params.num_heads).map_err(shape_error)?,
            usize::try_from(batch.params.num_kv_heads).map_err(shape_error)?,
            usize::try_from(batch.params.head_dim).map_err(shape_error)?,
            usize::try_from(batch.params.sliding_window).map_err(shape_error)?,
        );
        if num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || head_dim > MAX_GQA_HEAD_DIM
        {
            return Err(Error::InvalidShape(format!(
                "gqa_causal_batch_cpu: {num_heads} heads, {num_kv_heads} kv heads, head_dim {head_dim}"
            )));
        }
        if let Some(sinks) = attn_sinks
            && sinks.len() != num_heads
        {
            return Err(Error::InvalidShape(format!(
                "gqa_causal_batch_cpu: attn_sinks len {} != num_heads {num_heads}",
                sinks.len()
            )));
        }
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let group = num_heads.div_euclid(num_kv_heads);
        let num_tokens = self.attn_out_batch.len().div_euclid(q_dim);
        let needed_pos = batch.first_pos + num_tokens;
        if positions < needed_pos
            || self.keys_t.len() < positions * kv_dim
            || v_f32_all.len() < needed_pos * kv_dim
        {
            return Err(Error::InvalidShape(format!(
                "gqa_causal_batch_cpu: {num_tokens} tokens at {} need {needed_pos} positions",
                batch.first_pos
            )));
        }
        let q_batch_all = &self.q_raw_batch;
        let keys_t = &self.keys_t;
        let q_stride = batch.q_stride;
        let (scale, softcap) = (batch.params.scale, batch.params.softcap);
        let table = flm_cpu_kernels::active_table();
        let planes = head_dim * positions;

        flm_common::parallel_scoped::scoped_chunks_mut_ordered(
            &mut self.attn_out_batch,
            PREFILL_ATTN_TOKENS * q_dim,
            flm_common::parallel_scoped::ClaimOrder::Descending,
            |chunk_idx, out_slice| {
                let start_tok = chunk_idx * PREFILL_ATTN_TOKENS;
                let mut scores_stack = [0.0f32; STACK_SCORES_CAP];
                let mut scores_heap = Vec::new();
                let scores_buf: &mut [f32] = if let Some(sub) = scores_stack.get_mut(..needed_pos) {
                    sub
                } else {
                    scores_heap.resize(needed_pos, 0.0);
                    &mut scores_heap
                };
                for (tok_off, out_tok) in out_slice.chunks_exact_mut(q_dim).enumerate() {
                    let token = start_tok + tok_off;
                    let seq_len = batch.first_pos + token + 1;
                    let start = if sliding_window > 0 && seq_len > sliding_window {
                        seq_len - sliding_window
                    } else {
                        0
                    };
                    let span = seq_len - start;
                    let Some(q_row) = q_batch_all.get(token * q_stride..(token + 1) * q_stride)
                    else {
                        continue;
                    };
                    let Some(q_tok) = q_row.get(..q_dim) else {
                        continue;
                    };
                    for (kv_head, (q_group, out_group)) in q_tok
                        .chunks_exact(group * head_dim)
                        .zip(out_tok.chunks_exact_mut(group * head_dim))
                        .enumerate()
                    {
                        let head_t = keys_t
                            .get(kv_head * planes..(kv_head + 1) * planes)
                            .unwrap_or(&[]);
                        let v_rows = v_f32_all
                            .get((start * num_kv_heads + kv_head) * head_dim..)
                            .unwrap_or(&[]);
                        for (local_h, (q_head, out_head)) in q_group
                            .chunks_exact(head_dim)
                            .zip(out_group.chunks_exact_mut(head_dim))
                            .enumerate()
                        {
                            let Some(row) = scores_buf.get_mut(..span) else {
                                continue;
                            };
                            (table.score_span)(row, q_head, head_t, positions, start);
                            let mut max_score = GQA_INITIAL_MAX_SCORE;
                            if softcap > 0.0 {
                                for s in row.iter_mut() {
                                    let v = softcap * ((*s * scale) / softcap).tanh();
                                    *s = v;
                                    max_score = max_score.max(v);
                                }
                            } else {
                                let scale_v = f32x8::splat(scale);
                                let mut max_v = f32x8::splat(GQA_INITIAL_MAX_SCORE);
                                let (chunks, rem) = row.as_chunks_mut::<LANES>();
                                for chunk in chunks {
                                    let v = f32x8::new(*chunk) * scale_v;
                                    *chunk = v.to_array();
                                    max_v = max_v.max(v);
                                }
                                max_score = max_v
                                    .to_array()
                                    .into_iter()
                                    .fold(GQA_INITIAL_MAX_SCORE, f32::max);
                                for s in rem {
                                    let v = *s * scale;
                                    *s = v;
                                    max_score = max_score.max(v);
                                }
                            }
                            let sink_logit =
                                attn_sinks.and_then(|s| s.get(kv_head * group + local_h).copied());
                            if let Some(sink) = sink_logit {
                                max_score = max_score.max(sink);
                            }
                            let mut sum_exp =
                                super::elementwise::exp_shifted_inplace(row, max_score);
                            if let Some(sink) = sink_logit {
                                sum_exp += (sink - max_score).exp();
                            }
                            let inv_sum_exp = 1.0 / (sum_exp + GQA_SOFTMAX_EPSILON);
                            let inv_v = f32x8::splat(inv_sum_exp);
                            let (chunks, rem) = row.as_chunks_mut::<LANES>();
                            for chunk in chunks {
                                *chunk = (f32x8::new(*chunk) * inv_v).to_array();
                            }
                            for s in rem {
                                *s *= inv_sum_exp;
                            }
                            (table.weighted_row_sum)(out_head, row, v_rows, kv_dim);
                        }
                    }
                    if attn_output_gate && let Some(gate_tok) = q_row.get(q_dim..q_dim * 2) {
                        for (out_val, &gate_val) in out_tok.iter_mut().zip(gate_tok) {
                            *out_val *= 1.0 / (1.0 + (-gate_val).exp());
                        }
                    }
                }
            },
        );
        Ok(())
    }
}
