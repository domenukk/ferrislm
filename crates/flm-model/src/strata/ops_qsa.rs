//! QSA indexed GQA, DSA Lightning Indexer (`r = 4`, `top_k = 2048`), and `NeoX` M-RoPE (`L189.A`, `L191.C`).
//!
//! Matches upstream `qsa.cu` and `layer.cpp::qsa_layer` bit-for-bit, including `f64` block-mean
//! key pooling, `+1e9` tail retention, `kv_h = head / group_ratio`, and sigmoid query gating.

use flm_common::{Error, Result, parallel_scoped::scoped_chunks_mut};
use flm_quant::{
    convert::{f16_bits_to_f32, f32_to_f16_bits},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        StrataMatvecJob, StrataSharedInput, matvec_multi_parallel, quantize_row_bf16,
        strata_worker_count,
    },
};
use wide::f32x8;

use super::{
    config::StrataGeometry,
    layout::{LayerBytes, QsaTensorGroup},
    num::{f64_to_f32, sub, sub_mut, usize_to_f32, usize_to_f64},
    ops_hc_ple::{rms_norm_weighted_inplace_le, sigmoid_f32},
    storage::dispatch_linear_gemv,
};

/// Bias added to incomplete-tail cell scores before top-k selection (`qsa.cu` L287: `+1e9f`).
const INDEXER_TAIL_BIAS: f32 = 1.0e9;
/// Bytes per `f32` scalar (`4`).
const F32_BYTES: usize = 4;
/// Lanes in `f32x8` (`8`).
const SIMD_LANES: usize = 8;
/// Initial KV cell reservation for lazy cache growth (`512`).
const INITIAL_KV_CELL_RESERVE: usize = 512;
/// Sign-bit mask in IEEE-754 `f32` (`0x8000_0000`).
const F32_SIGN_MASK: u32 = 0x8000_0000;
/// Neutral additive zero used to normalize `-0.0` into `+0.0`.
const ZERO_NORM_SIGN: f32 = 0.0;

/// Float64-derived partial `NeoX` `RoPE` inverse-frequency table (`rope.cu` L48-59).
#[derive(Debug, Clone)]
pub struct StrataRopeFreqs {
    half: usize,
    inv_freq: Vec<f64>,
}

impl StrataRopeFreqs {
    /// Precompute the `n_rot / 2` float64 inverse frequencies `theta^(-2i / n_rot)`.
    #[must_use]
    pub fn new(n_rot: usize, freq_base: f64) -> Self {
        let half = n_rot.div_euclid(2);
        let denom = usize_to_f64(n_rot);
        let inv_freq = (0..half)
            .map(|idx| freq_base.powf(-2.0 * usize_to_f64(idx) / denom))
            .collect();
        Self { half, inv_freq }
    }

    /// Fill `(cos_out[0..half], sin_out[0..half])` for scalar text position `pos` (exact `f64` trig).
    #[inline]
    pub fn cos_sin_at(&self, pos: usize, cos_out: &mut [f32], sin_out: &mut [f32]) {
        let p = usize_to_f64(pos);
        for ((cd, sd), &inv) in cos_out
            .iter_mut()
            .zip(sin_out.iter_mut())
            .zip(self.inv_freq.iter())
        {
            let ang = p * inv;
            *cd = f64_to_f32(ang.cos());
            *sd = f64_to_f32(ang.sin());
        }
    }

    /// Fill `(cos_out, sin_out)` for interleaved 3-D M-RoPE `[t, h, w]` (`pair % 3`).
    #[inline]
    pub fn cos_sin_mrope(&self, pos_thw: [usize; 3], cos_out: &mut [f32], sin_out: &mut [f32]) {
        for (idx, ((cd, sd), &inv)) in cos_out
            .iter_mut()
            .zip(sin_out.iter_mut())
            .zip(self.inv_freq.iter())
            .enumerate()
        {
            let coord = super::num::copy_at(&pos_thw, idx % 3, 0);
            let ang = usize_to_f64(coord) * inv;
            *cd = f64_to_f32(ang.cos());
            *sd = f64_to_f32(ang.sin());
        }
    }

    /// Apply partial `NeoX` rotation in place to one head vector (`row[0..n_rot]`).
    #[inline]
    pub fn apply_row_inplace(&self, row: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = self.half;
        let rot = sub_mut(row, 0, 2 * half);
        let (first, second) = rot.split_at_mut(half);
        for (((av, bv), &cv), &sv) in first
            .iter_mut()
            .zip(second.iter_mut())
            .zip(cos.iter())
            .zip(sin.iter())
        {
            let a = *av;
            let b = *bv;
            *av = a.mul_add(cv, -(b * sv));
            *bv = a.mul_add(sv, b * cv);
        }
    }

    /// Apply weighted `RMSNorm` followed by partial `NeoX` `RoPE` across `shape.rows` heads of `shape.head_dim`.
    pub fn norm_and_rotate_heads(
        &self,
        data: &mut [f32],
        norm: WeightedRmsNorm<'_>,
        shape: HeadMatrixShape,
        angles: RopeCosSin<'_>,
    ) {
        for row in data.chunks_exact_mut(shape.head_dim).take(shape.rows) {
            rms_norm_weighted_inplace_le(row, norm.weights_le, norm.eps);
            self.apply_row_inplace(row, angles.cos, angles.sin);
        }
    }
}

/// Immutable `RoPE` cosine/sine table slice pair (`[n_rot / 2]` each).
#[derive(Debug, Clone, Copy)]
pub struct RopeCosSin<'a> {
    /// Cosine table entries.
    pub cos: &'a [f32],
    /// Sine table entries.
    pub sin: &'a [f32],
}

/// Mutable `RoPE` cosine/sine scratch pair (`[n_rot / 2]` each).
#[derive(Debug)]
pub struct RopeCosSinScratch<'a> {
    /// Cosine scratch slice.
    pub cos: &'a mut [f32],
    /// Sine scratch slice.
    pub sin: &'a mut [f32],
}

/// Multi-head activation matrix dimensions (`rows` heads of `head_dim` elements).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadMatrixShape {
    /// Number of heads (rows).
    pub rows: usize,
    /// Elements per head.
    pub head_dim: usize,
}

/// Weighted `RMSNorm` parameters (`f32` little-endian weights + epsilon).
#[derive(Debug, Clone, Copy)]
pub struct WeightedRmsNorm<'a> {
    /// Little-endian `f32` scale weights.
    pub weights_le: &'a [u8],
    /// Variance stabilizer epsilon.
    pub eps: f32,
}

/// Persistent per-sequence KV cache (`f16`) and DSA Lightning Indexer cache (`f32`) for one layer.
#[derive(Debug, Clone)]
pub struct QsaLayerState {
    /// Maximum allowed sequence length in tokens.
    pub max_cells: usize,
    kv_stride: usize,
    idx_dim: usize,
    idx_block: usize,
    /// Flat `f16` bits for `K` (`(t * n_head_kv + kh) * head_dim`).
    pub k_cache: Vec<u16>,
    /// Flat `f16` bits for `V` (`(t * n_head_kv + kh) * head_dim`).
    pub v_cache: Vec<u16>,
    /// Incomplete-block raw indexer keys `[(idx_block - 1) * idx_dim]`.
    pub idx_tail: Vec<f32>,
    /// Constant spare-slot key `rms_norm(raw[0], k_norm)` (`[idx_dim]`).
    pub idx_dead: Vec<f32>,
    /// Completed pooled-and-rotated block keys + trailing `dead` slot (`[(n_bid + 1) * idx_dim]`).
    pub idx_pooled: Vec<f32>,
}

impl QsaLayerState {
    /// Create an empty `QsaLayerState` bounded strictly by `max_cells`.
    #[must_use]
    pub fn new(geom: &StrataGeometry, max_cells: usize) -> Self {
        let kv_stride = geom.n_head_kv * geom.head_dim;
        let idx_dim = geom.idx_key_dim;
        let idx_block = geom.idx_block;
        let init_cap = max_cells.min(INITIAL_KV_CELL_RESERVE);
        Self {
            max_cells,
            kv_stride,
            idx_dim,
            idx_block,
            k_cache: Vec::with_capacity(init_cap * kv_stride),
            v_cache: Vec::with_capacity(init_cap * kv_stride),
            idx_tail: vec![0.0f32; idx_block.saturating_sub(1) * idx_dim],
            idx_dead: vec![0.0f32; idx_dim],
            idx_pooled: vec![0.0f32; idx_dim],
        }
    }

    /// Create a zero-allocation placeholder state for an inactive layer outside a sliced shard.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            max_cells: 0,
            kv_stride: 0,
            idx_dim: 0,
            idx_block: 0,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_tail: Vec::new(),
            idx_dead: Vec::new(),
            idx_pooled: Vec::new(),
        }
    }

    /// Clear cached KV cells and indexer keys.
    pub fn reset(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        self.idx_tail.fill(0.0);
        self.idx_dead.fill(0.0);
        self.idx_pooled.resize(self.idx_dim, 0.0);
        self.idx_pooled.fill(0.0);
    }

    pub(crate) fn write_kv_cell(&mut self, pos: usize, kcur: &[f32], vcur: &[f32]) -> Result<()> {
        if pos >= self.max_cells {
            return Err(Error::InvalidShape(format!(
                "QSA sequence position {pos} exceeds fitted context_len {}",
                self.max_cells
            )));
        }
        let stride = self.kv_stride;
        let need_end = (pos + 1) * stride;
        if self.k_cache.len() < need_end {
            self.k_cache.resize(need_end, 0);
            self.v_cache.resize(need_end, 0);
        }
        let start = pos * stride;
        let k_dst = sub_mut(&mut self.k_cache, start, stride);
        let v_dst = sub_mut(&mut self.v_cache, start, stride);
        for (((kd, vd), &kv), &vv) in k_dst
            .iter_mut()
            .zip(v_dst.iter_mut())
            .zip(kcur.iter())
            .zip(vcur.iter())
        {
            *kd = f32_to_f16_bits(kv);
            *vd = f32_to_f16_bits(vv);
        }
        Ok(())
    }

    /// Append one raw indexer key (`qsa.cu::indexer_key_append_kernel`, exact float64 pooling).
    pub fn append_indexer_key(
        &mut self,
        pos: usize,
        raw: &[f32],
        k_norm: WeightedRmsNorm<'_>,
        rope: &StrataRopeFreqs,
        angles: RopeCosSinScratch<'_>,
    ) {
        let WeightedRmsNorm {
            weights_le: k_norm_bytes,
            eps,
        } = k_norm;
        let RopeCosSinScratch {
            cos: cos_scratch,
            sin: sin_scratch,
        } = angles;
        let dim = self.idx_dim;
        let block_r = self.idx_block;
        let slot = pos % block_r;
        let raw_d = sub(raw, 0, dim);
        if slot < block_r - 1 {
            sub_mut(&mut self.idx_tail, slot * dim, dim).copy_from_slice(raw_d);
        }

        let (kn_quads, _) = sub(k_norm_bytes, 0, dim * F32_BYTES).as_chunks::<F32_BYTES>();
        if pos == 0 {
            let mut ss = 0.0f64;
            for &val in raw_d {
                let vd = f64::from(val);
                ss += vd * vd;
            }
            let inv = 1.0 / (ss / usize_to_f64(dim) + f64::from(eps)).sqrt();
            for ((dst, &rv), wq) in self
                .idx_dead
                .iter_mut()
                .zip(raw_d.iter())
                .zip(kn_quads.iter())
            {
                let weight = f64::from(f32::from_le_bytes(*wq));
                *dst = f64_to_f32(f64::from(rv) * inv * weight);
            }
            if self.idx_pooled.len() < dim {
                self.idx_pooled.resize(dim, 0.0);
            }
            sub_mut(&mut self.idx_pooled, 0, dim).copy_from_slice(&self.idx_dead);
        }

        if slot != block_r - 1 {
            return;
        }

        let blk_idx = pos.div_euclid(block_r);
        let need_len = (blk_idx + 2) * dim;
        if self.idx_pooled.len() < need_len {
            self.idx_pooled.resize(need_len, 0.0);
        }
        let inv_r = 1.0 / usize_to_f64(block_r);
        let tail_ref = &self.idx_tail;
        let mean_at = |col: usize| -> f64 {
            let mut acc = 0.0f64;
            for tail_row in tail_ref.chunks_exact(dim).take(block_r - 1) {
                acc += f64::from(tail_row.get(col).copied().unwrap_or(0.0));
            }
            acc += f64::from(raw_d.get(col).copied().unwrap_or(0.0));
            acc * inv_r
        };

        let mut ss = 0.0f64;
        for col in 0..dim {
            let mean_v = mean_at(col);
            ss += mean_v * mean_v;
        }
        let inv = 1.0 / (ss / usize_to_f64(dim) + f64::from(eps)).sqrt();
        let out_row = sub_mut(&mut self.idx_pooled, blk_idx * dim, dim);
        for (col, (dst, wq)) in out_row.iter_mut().zip(kn_quads.iter()).enumerate() {
            let weight = f64::from(f32::from_le_bytes(*wq));
            *dst = f64_to_f32(mean_at(col) * inv * weight);
        }
        rope.cos_sin_at(blk_idx * block_r, cos_scratch, sin_scratch);
        rope.apply_row_inplace(out_row, cos_scratch, sin_scratch);
        sub_mut(&mut self.idx_pooled, (blk_idx + 1) * dim, dim).copy_from_slice(&self.idx_dead);
    }
}

/// Exact selection budget `min(n_kv, idx_top_k + idx_block - 1)` (`qsa.hpp` L133).
#[inline]
#[must_use]
pub fn qsa_selection_width(n_kv: usize, geom: &StrataGeometry) -> usize {
    n_kv.min(geom.idx_top_k + geom.idx_block - 1)
}

/// Score all `n_kv` cached cells against `q_idx` and write ascending top-`width` cell IDs.
pub fn indexer_select_cells(
    pooled: &[f32],
    q_idx: &[f32],
    n_kv: usize,
    geom: &StrataGeometry,
    scored_cells: &mut Vec<(f32, u32)>,
    selected_ids: &mut Vec<u32>,
) {
    let width = qsa_selection_width(n_kv, geom);
    selected_ids.clear();
    if n_kv <= width {
        let end = super::num::low_u32(n_kv as u64);
        selected_ids.extend(0..end);
        return;
    }

    let block_r = geom.idx_block;
    let dim = geom.idx_key_dim;
    let n_ih = geom.idx_q_heads;
    let n_bid = n_kv.div_euclid(block_r);
    let has_tail = !n_kv.is_multiple_of(block_r);

    scored_cells.clear();
    scored_cells.reserve(n_kv);
    let total_blocks = n_bid + usize::from(has_tail);
    for (blk_idx, p_row) in pooled.chunks_exact(dim).take(total_blocks).enumerate() {
        let mut score_sum = 0.0f64;
        for q_row in q_idx.chunks_exact(dim).take(n_ih) {
            let mut dot = 0.0f64;
            for (&pv, &qv) in p_row.iter().zip(q_row.iter()) {
                dot += f64::from(pv) * f64::from(qv);
            }
            if dot > 0.0 {
                score_sum += dot;
            }
        }
        let mut sc = f64_to_f32(score_sum) + ZERO_NORM_SIGN;
        if blk_idx == n_bid && has_tail {
            sc += INDEXER_TAIL_BIAS;
        }
        let lo = blk_idx * block_r;
        let hi = if blk_idx == n_bid {
            n_kv
        } else {
            (lo + block_r).min(n_kv)
        };
        for cell in lo..hi {
            scored_cells.push((sc, super::num::low_u32(cell as u64)));
        }
    }

    let cmp = |a: &(f32, u32), b: &(f32, u32)| {
        score_order_key(b.0)
            .cmp(&score_order_key(a.0))
            .then_with(|| a.1.cmp(&b.1))
    };
    scored_cells.select_nth_unstable_by(width - 1, cmp);
    selected_ids.extend(scored_cells.iter().take(width).map(|&(_, id)| id));
    selected_ids.sort_unstable();
}

#[inline]
const fn score_order_key(score: f32) -> u32 {
    let val = score + 0.0;
    if val.is_nan() {
        return 0;
    }
    let bits = val.to_bits();
    if (bits & F32_SIGN_MASK) != 0 {
        !bits
    } else {
        bits | F32_SIGN_MASK
    }
}

#[inline]
fn widen_f16x8(bits: &[u16; SIMD_LANES]) -> f32x8 {
    let &[b0, b1, b2, b3, b4, b5, b6, b7] = bits;
    f32x8::new([
        f16_bits_to_f32(b0),
        f16_bits_to_f32(b1),
        f16_bits_to_f32(b2),
        f16_bits_to_f32(b3),
        f16_bits_to_f32(b4),
        f16_bits_to_f32(b5),
        f16_bits_to_f32(b6),
        f16_bits_to_f32(b7),
    ])
}

/// Shared immutable KV and indexing view for [`attend_single_head_gated`].
#[derive(Clone, Copy)]
pub(crate) struct AttendKvView<'a> {
    pub k_cache: &'a [u16],
    pub v_cache: &'a [u16],
    pub kv_h: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_kv: usize,
    pub selected_ids: Option<&'a [u32]>,
    pub inv_sqrt_d: f32,
}

/// Single-query-head online-softmax GQA over `view` + `sigmoid(gate_h)` into `out_h`.
pub(crate) fn attend_single_head_gated(
    q_h: &[f32],
    gate_h: &[f32],
    view: AttendKvView<'_>,
    out_h: &mut [f32],
) {
    let hd = view.head_dim;
    let out_sub = sub_mut(out_h, 0, hd);
    let count = view.selected_ids.map_or(view.n_kv, <[u32]>::len);
    out_sub.fill(0.0);
    if count == 0 {
        return;
    }

    let kv_stride = view.n_head_kv * hd;
    let head_off = view.kv_h * hd;
    let q_sub = sub(q_h, 0, hd);
    let (q_chunks, q_rem) = q_sub.as_chunks::<SIMD_LANES>();
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0f32;

    for idx in 0..count {
        let cell = view
            .selected_ids
            .map_or(idx, |ids| ids.get(idx).map_or(0, |&c| c as usize));
        let base = cell * kv_stride + head_off;
        let k_row = sub(view.k_cache, base, hd);
        let v_row = sub(view.v_cache, base, hd);

        let (k_chunks, k_rem) = k_row.as_chunks::<SIMD_LANES>();
        let mut dot_v = f32x8::ZERO;
        for (qc, kc) in q_chunks.iter().zip(k_chunks.iter()) {
            dot_v = widen_f16x8(kc).mul_add(f32x8::new(*qc), dot_v);
        }
        let mut dot = dot_v.reduce_add();
        for (&qv, &kb) in q_rem.iter().zip(k_rem.iter()) {
            dot = f16_bits_to_f32(kb).mul_add(qv, dot);
        }
        let score = dot * view.inv_sqrt_d;

        let (alpha, weight) = if score > running_max {
            let rescale = if running_max.is_finite() {
                (running_max - score).exp()
            } else {
                0.0
            };
            running_max = score;
            running_sum = running_sum.mul_add(rescale, 1.0);
            (rescale, 1.0f32)
        } else {
            let w = (score - running_max).exp();
            running_sum += w;
            (1.0f32, w)
        };

        let alpha_v = f32x8::splat(alpha);
        let weight_v = f32x8::splat(weight);
        let (o_chunks, o_rem) = out_sub.as_chunks_mut::<SIMD_LANES>();
        let (v_chunks, v_rem) = v_row.as_chunks::<SIMD_LANES>();
        for (oc, vc) in o_chunks.iter_mut().zip(v_chunks.iter()) {
            let prev = f32x8::new(*oc) * alpha_v;
            *oc = widen_f16x8(vc).mul_add(weight_v, prev).to_array();
        }
        for (ov, &vb) in o_rem.iter_mut().zip(v_rem.iter()) {
            *ov = f16_bits_to_f32(vb).mul_add(weight, *ov * alpha);
        }
    }

    let inv_sum = if running_sum > 0.0 {
        1.0 / running_sum
    } else {
        0.0
    };
    for (ov, &gv) in out_sub.iter_mut().zip(gate_h.iter()) {
        *ov = (*ov * inv_sum) * sigmoid_f32(gv);
    }
}

/// Pre-allocated scratch buffers for [`qsa_layer_step`].
#[derive(Debug)]
pub struct QsaScratch<'a> {
    /// `[n_embd / 32]` quantized input `mixed`.
    pub x_q8_1: &'a mut [BlockQ8_1],
    /// `[n_head * 2 * head_dim]` raw `attn_q` projection (`[q | gate]` per head).
    pub q_full: &'a mut [f32],
    /// `[n_head * head_dim]` normed + rotated `q`.
    pub qcur: &'a mut [f32],
    /// `[n_head_kv * head_dim]` normed + rotated `k`.
    pub kcur: &'a mut [f32],
    /// `[n_head_kv * head_dim]` raw `v`.
    pub vcur: &'a mut [f32],
    /// `[idx_key_dim]` raw indexer key.
    pub idx_raw: &'a mut [f32],
    /// `[idx_q_heads * idx_key_dim]` normed + rotated indexer query.
    pub q_idx: &'a mut [f32],
    /// `[n_rot / 2]` `RoPE` cos buffer.
    pub cos: &'a mut [f32],
    /// `[n_rot / 2]` `RoPE` sin buffer.
    pub sin: &'a mut [f32],
    /// Reusable top-k scoring scratch.
    pub scored_cells: &'a mut Vec<(f32, u32)>,
    /// Reusable selected ascending cell IDs.
    pub selected_ids: &'a mut Vec<u32>,
    /// `[n_head * head_dim]` gated attention output.
    pub attn_out: &'a mut [f32],
    /// `[n_head * head_dim / 32]` quantized `attn_out` for `attn_output`.
    pub attn_q8_1: &'a mut [BlockQ8_1],
}

/// Immutable layer context for [`qsa_layer_step`].
#[derive(Debug, Clone, Copy)]
pub struct QsaLayerCtx<'a> {
    /// QSA and indexer weight spans.
    pub qsa: &'a QsaTensorGroup,
    /// Layer weight view (`ResidentFast` mmap or `LowRamStream` packed).
    pub layer_buf: LayerBytes<'a>,
    /// Model trunk geometry.
    pub geom: &'a StrataGeometry,
    /// Precomputed `RoPE` frequencies.
    pub rope: &'a StrataRopeFreqs,
}

/// Stack `BF16` activation capacity for QSA single-token projections (`4,096` `u16`s = `8 KiB`).
const QSA_BF16_STACK_CAP: usize = 4_096;

struct QsaSparseScratch<'a> {
    q_idx: &'a mut [f32],
    scored_cells: &'a mut Vec<(f32, u32)>,
    selected_ids: &'a mut Vec<u32>,
}

fn qsa_select_sparse_cells(
    n_cells: usize,
    ctx: &QsaLayerCtx<'_>,
    state: &QsaLayerState,
    angles: RopeCosSin<'_>,
    sc: &mut QsaSparseScratch<'_>,
) {
    let QsaLayerCtx {
        qsa,
        layer_buf,
        geom,
        rope,
    } = *ctx;
    let idx_d = geom.idx_key_dim;
    let idx_qh = geom.idx_q_heads;
    let idx_query_buf = sub_mut(sc.q_idx, 0, idx_qh * idx_d);
    rope.norm_and_rotate_heads(
        idx_query_buf,
        WeightedRmsNorm {
            weights_le: qsa.idx_q_norm.slice(layer_buf),
            eps: geom.rms_eps,
        },
        HeadMatrixShape {
            rows: idx_qh,
            head_dim: idx_d,
        },
        angles,
    );
    indexer_select_cells(
        &state.idx_pooled,
        idx_query_buf,
        n_cells,
        geom,
        sc.scored_cells,
        sc.selected_ids,
    );
}

/// Dispatch all QSA + Lightning Indexer input projections sharing `mixed` in one barrier (`L196.C`).
fn project_qsa_inputs_fused(
    mixed: &[f32],
    ctx: &QsaLayerCtx<'_>,
    sc: &mut QsaScratch<'_>,
    use_sparse: bool,
) -> Result<()> {
    let QsaLayerCtx {
        qsa,
        layer_buf,
        geom,
        ..
    } = *ctx;
    let width = geom.n_embd;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    let idx_d = geom.idx_key_dim;
    let idx_q_dim = geom.idx_q_heads * idx_d;

    quantize_row_q8_1(mixed, sc.x_q8_1);
    let mut stack_bf16 = [0u16; QSA_BF16_STACK_CAP];
    let has_stack_bf16 = width <= QSA_BF16_STACK_CAP;
    if has_stack_bf16 {
        quantize_row_bf16(mixed, sub_mut(&mut stack_bf16, 0, width));
    }
    let shared_in = StrataSharedInput {
        in_cols: width,
        x_f32: mixed,
        x_bf16: has_stack_bf16.then(|| sub(&stack_bf16, 0, width)),
        x_q8_1: Some(&*sc.x_q8_1),
    };
    if use_sparse {
        let mut jobs = [
            StrataMatvecJob {
                ggml_type: qsa.attn_q.ggml_type,
                weights: qsa.attn_q.slice(layer_buf),
                out_rows: 2 * q_dim,
                out: sub_mut(sc.q_full, 0, 2 * q_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.attn_k.ggml_type,
                weights: qsa.attn_k.slice(layer_buf),
                out_rows: kv_dim,
                out: sub_mut(sc.kcur, 0, kv_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.attn_v.ggml_type,
                weights: qsa.attn_v.slice(layer_buf),
                out_rows: kv_dim,
                out: sub_mut(sc.vcur, 0, kv_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.idx_k_proj.ggml_type,
                weights: qsa.idx_k_proj.slice(layer_buf),
                out_rows: idx_d,
                out: sub_mut(sc.idx_raw, 0, idx_d),
            },
            StrataMatvecJob {
                ggml_type: qsa.idx_q_proj.ggml_type,
                weights: qsa.idx_q_proj.slice(layer_buf),
                out_rows: idx_q_dim,
                out: sub_mut(sc.q_idx, 0, idx_q_dim),
            },
        ];
        matvec_multi_parallel(shared_in, &mut jobs)
    } else {
        let mut jobs = [
            StrataMatvecJob {
                ggml_type: qsa.attn_q.ggml_type,
                weights: qsa.attn_q.slice(layer_buf),
                out_rows: 2 * q_dim,
                out: sub_mut(sc.q_full, 0, 2 * q_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.attn_k.ggml_type,
                weights: qsa.attn_k.slice(layer_buf),
                out_rows: kv_dim,
                out: sub_mut(sc.kcur, 0, kv_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.attn_v.ggml_type,
                weights: qsa.attn_v.slice(layer_buf),
                out_rows: kv_dim,
                out: sub_mut(sc.vcur, 0, kv_dim),
            },
            StrataMatvecJob {
                ggml_type: qsa.idx_k_proj.ggml_type,
                weights: qsa.idx_k_proj.slice(layer_buf),
                out_rows: idx_d,
                out: sub_mut(sc.idx_raw, 0, idx_d),
            },
        ];
        matvec_multi_parallel(shared_in, &mut jobs)
    }
}

/// Execute one single-token QSA + Lightning Indexer step at sequence position `pos` (`L189.A`, `L196.C`).
///
/// # Errors
/// Returns an error if `pos >= state.max_cells` or a weight tensor has an unsupported dtype.
pub fn qsa_layer_step(
    mixed: &[f32],
    pos: usize,
    ctx: QsaLayerCtx<'_>,
    state: &mut QsaLayerState,
    sc: &mut QsaScratch<'_>,
    block_out: &mut [f32],
) -> Result<()> {
    let QsaLayerCtx {
        qsa,
        layer_buf,
        geom,
        rope,
    } = ctx;
    let width = geom.n_embd;
    let nh = geom.n_head;
    let nkv = geom.n_head_kv;
    let hd = geom.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let idx_d = geom.idx_key_dim;
    let eps = geom.rms_eps;
    let half_rot = geom.n_rot.div_euclid(2);
    let n_cells = pos + 1;
    let use_sparse = n_cells > qsa_selection_width(n_cells, geom);

    project_qsa_inputs_fused(mixed, &ctx, sc, use_sparse)?;

    let k_buf = sub_mut(sc.kcur, 0, kv_dim);
    let v_buf = sub_mut(sc.vcur, 0, kv_dim);
    let qf_buf = sub_mut(sc.q_full, 0, 2 * q_dim);
    let idx_buf = sub_mut(sc.idx_raw, 0, idx_d);
    let cos_buf = sub_mut(sc.cos, 0, half_rot);
    let sin_buf = sub_mut(sc.sin, 0, half_rot);

    state.append_indexer_key(
        pos,
        idx_buf,
        WeightedRmsNorm {
            weights_le: qsa.idx_k_norm.slice(layer_buf),
            eps,
        },
        rope,
        RopeCosSinScratch {
            cos: cos_buf,
            sin: sin_buf,
        },
    );

    rope.cos_sin_at(pos, cos_buf, sin_buf);
    let angles = RopeCosSin {
        cos: cos_buf,
        sin: sin_buf,
    };
    rope.norm_and_rotate_heads(
        k_buf,
        WeightedRmsNorm {
            weights_le: qsa.attn_k_norm.slice(layer_buf),
            eps,
        },
        HeadMatrixShape {
            rows: nkv,
            head_dim: hd,
        },
        angles,
    );
    state.write_kv_cell(pos, k_buf, v_buf)?;

    let q_rot_buf = sub_mut(sc.qcur, 0, q_dim);
    for (q_dst, qf_pair) in q_rot_buf
        .chunks_exact_mut(hd)
        .zip(qf_buf.chunks_exact(2 * hd))
        .take(nh)
    {
        q_dst.copy_from_slice(sub(qf_pair, 0, hd));
    }
    rope.norm_and_rotate_heads(
        q_rot_buf,
        WeightedRmsNorm {
            weights_le: qsa.attn_q_norm.slice(layer_buf),
            eps,
        },
        HeadMatrixShape {
            rows: nh,
            head_dim: hd,
        },
        angles,
    );

    if use_sparse {
        qsa_select_sparse_cells(
            n_cells,
            &QsaLayerCtx {
                qsa,
                layer_buf,
                geom,
                rope,
            },
            state,
            angles,
            &mut QsaSparseScratch {
                q_idx: sc.q_idx,
                scored_cells: sc.scored_cells,
                selected_ids: sc.selected_ids,
            },
        );
    }

    let group_ratio = nh.div_euclid(nkv);
    let inv_sqrt_d = 1.0 / usize_to_f32(hd).sqrt();
    let sel_opt = use_sparse.then_some(sc.selected_ids.as_slice());
    let qcur_ref: &[f32] = q_rot_buf;
    let query_full_ref: &[f32] = qf_buf;
    let key_cache_ref = state.k_cache.as_slice();
    let val_cache_ref = state.v_cache.as_slice();
    let attn_buf = sub_mut(sc.attn_out, 0, q_dim);

    let workers = strata_worker_count();
    if n_cells >= 16 && workers > 1 {
        let heads_per_task = nh.div_ceil(workers.min(nh)).max(1);
        scoped_chunks_mut(attn_buf, heads_per_task * hd, |ci, out_chunk| {
            let h0 = ci * heads_per_task;
            for (hi, out_h) in out_chunk.chunks_exact_mut(hd).enumerate() {
                let head = h0 + hi;
                attend_single_head_gated(
                    sub(qcur_ref, head * hd, hd),
                    sub(query_full_ref, head * 2 * hd + hd, hd),
                    AttendKvView {
                        k_cache: key_cache_ref,
                        v_cache: val_cache_ref,
                        kv_h: head.div_euclid(group_ratio),
                        n_head_kv: nkv,
                        head_dim: hd,
                        n_kv: n_cells,
                        selected_ids: sel_opt,
                        inv_sqrt_d,
                    },
                    out_h,
                );
            }
        });
    } else {
        for (head, out_h) in attn_buf.chunks_exact_mut(hd).enumerate().take(nh) {
            attend_single_head_gated(
                sub(qcur_ref, head * hd, hd),
                sub(query_full_ref, head * 2 * hd + hd, hd),
                AttendKvView {
                    k_cache: key_cache_ref,
                    v_cache: val_cache_ref,
                    kv_h: head.div_euclid(group_ratio),
                    n_head_kv: nkv,
                    head_dim: hd,
                    n_kv: n_cells,
                    selected_ids: sel_opt,
                    inv_sqrt_d,
                },
                out_h,
            );
        }
    }

    quantize_row_q8_1(attn_buf, sc.attn_q8_1);
    dispatch_linear_gemv(
        qsa.attn_output.ggml_type,
        qsa.attn_output.slice(layer_buf),
        q_dim,
        width,
        attn_buf,
        sc.attn_q8_1,
        sub_mut(block_out, 0, width),
    )
}
