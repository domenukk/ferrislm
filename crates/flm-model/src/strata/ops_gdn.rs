//! Fused Gated `DeltaNet` (`GDN`) linear-attention operator and state for `qwen4exp`
//! (`L189.A`, `L191.C`, `L196.C`).
//!
//! Single-token decode fuses `[attn_qkv + inline L1D conv1d/SiLU, attn_gate, ssm_alpha + softplus,
//! ssm_beta + sigmoid]` into one dynamically scheduled `CpuThreadPool` barrier sharing a single
//! `Q8_1` + `BF16` input conversion, followed by SIMD head L2-normalization and 48-head parallel
//! L1D-tiled `gdn_update_head_s128` (`out = dec * (S^T q) + (q · k) * delta`).

use flm_common::{Result, parallel_scoped::scoped_chunks2_mut};
use flm_quant::{
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        GDN_FAST_STATE_DIM, GdnHeadStepParams, MIN_BYTES_PER_GEMV_WORKER, STRATA_TYPE_BF16,
        STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, StrataMatvecJob, StrataSharedInput,
        gdn_l2_norm_heads_simd, gdn_update_head_s128, matvec_multi_parallel_with_epilogue,
        matvec_rows_serial, quantize_row_bf16, strata_type_row_bytes, strata_worker_count,
        strata_worker_count_for_bytes,
    },
};

use super::{
    config::StrataGeometry,
    layout::{GdnTensorGroup, LayerBytes},
    num::{copy_at, f64_to_f32, sub, sub_mut, usize_to_f32, usize_to_f64},
    ops_hc_ple::sigmoid_f32,
    storage::dispatch_linear_gemv,
};

/// Overflow-safe threshold in `ggml_compute_softplus_f32` (`20.0`).
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
/// Bytes per `f32` scalar (`4`).
const F32_BYTES: usize = 4;
/// Fast-path causal convolution width (`d_conv = 4`, `hist = 3`).
const FAST_D_CONV_4: usize = 4;
/// Row alignment for 8-row SIMD `Q8_0`/`Q4_0`/`BF16` tiles (`8`).
const PROJ_TILE_ALIGN: usize = 8;
/// Target dynamic work-stealing tiles per active worker (`2`).
const PROJ_TILES_PER_WORKER: usize = 2;
/// Small stack `BF16` fallback capacity (`4,096` `u16`s = `8 KiB`) when `V < H / 2`.
const FALLBACK_BF16_STACK_LEN: usize = 4_096;

/// Persistent state of a single GDN recurrent layer (`state [h_v, S, S]` + `conv_state`).
#[derive(Debug, Clone)]
pub struct GdnLayerState {
    /// Head-major recurrent matrix `[h_v][i: S][j: S]` (`j` contiguous for SIMD).
    pub state: Vec<f32>,
    /// Channel-major causal conv state `[C][d_conv - 1]` (oldest sample at index `0`).
    pub conv_state: Vec<f32>,
}

impl GdnLayerState {
    /// Allocate zero-initialized GDN state for one layer of `geom` (`3.12 MiB` + `120 KiB` for 145B).
    #[must_use]
    pub fn new(geom: &StrataGeometry) -> Self {
        let s = geom.ssm_state_size;
        let hv = geom.ssm_v_heads;
        let hist = geom.ssm_d_conv.saturating_sub(1);
        Self {
            state: vec![0.0f32; hv * s * s],
            conv_state: vec![0.0f32; geom.ssm_conv_channels * hist],
        }
    }

    /// Create a zero-allocation empty placeholder state for an inactive layer outside a sliced shard.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            state: Vec::new(),
            conv_state: Vec::new(),
        }
    }

    /// Zero both recurrent and conv state at a new sequence boundary.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.conv_state.fill(0.0);
    }
}

/// Pre-allocated scratch slices for [`gdn_layer_step`] (zero per-token heap allocation).
#[derive(Debug)]
pub struct GdnScratch<'a> {
    /// `[n_embd / 32]` quantized input `mixed`.
    pub x_q8_1: &'a mut [BlockQ8_1],
    /// `[C]` QKV projection + post-conv `SiLU` + L2-normed `q|k|v`.
    pub qkv: &'a mut [f32],
    /// `[V]` gate projection `z = attn_gate @ x`.
    pub z: &'a mut [f32],
    /// `[h_v]` `alpha` projection -> `dec = exp(gate)`.
    pub alpha: &'a mut [f32],
    /// `[h_v]` `beta = sigmoid(ssm_beta @ x)`.
    pub beta: &'a mut [f32],
    /// `[V]` post-recurrence normed + sigmoid-gated activation `y`.
    pub y: &'a mut [f32],
    /// `[V / 32]` quantized `y` for `ssm_out`.
    pub y_q8_1: &'a mut [BlockQ8_1],
}

/// Per-head inputs for a single GDN recurrent step [`gdn_update_single_head`].
#[derive(Clone, Copy)]
pub(crate) struct GdnHeadStep<'a> {
    pub q_h: &'a [f32],
    pub k_h: &'a [f32],
    pub v_h: &'a [f32],
    pub z_h: &'a [f32],
    pub dec: f32,
    pub beta: f32,
    pub ssm_norm_bytes: &'a [u8],
    pub eps: f32,
    pub state_size: usize,
}

#[inline]
pub(crate) fn read_f32_at(bytes: &[u8], idx: usize) -> f32 {
    let quad: [u8; F32_BYTES] = match sub(bytes, idx * F32_BYTES, F32_BYTES) {
        &[b0, b1, b2, b3] => [b0, b1, b2, b3],
        _ => [0, 0, 0, 0],
    };
    f32::from_le_bytes(quad)
}

#[inline]
pub(crate) fn softplus_f32(x: f32) -> f32 {
    if x > SOFTPLUS_LINEAR_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Apply causal depthwise `conv1d` + exact `f64` `SiLU` in place over `qkv_sub[0..n]` (`ch0..ch0+n`)
/// while advancing `conv_sub` (`[n * (dc - 1)]`) in L1D cache (`L196.C`).
#[inline]
pub(crate) fn apply_gdn_conv1d_silu_chunk(
    ch0: usize,
    dc: usize,
    kw_bytes: &[u8],
    qkv_sub: &mut [f32],
    conv_sub: &mut [f32],
) {
    let hist = dc.saturating_sub(1);
    if dc == FAST_D_CONV_4 {
        let (st_triples, _) = conv_sub.as_chunks_mut::<3>();
        let (kw_quads, _) = kw_bytes.as_chunks::<{ FAST_D_CONV_4 * F32_BYTES }>();
        for ((xv, st), raw16) in qkv_sub
            .iter_mut()
            .zip(st_triples.iter_mut())
            .zip(kw_quads.iter().skip(ch0))
        {
            let x_c = *xv;
            let [s0, s1, s2] = *st;
            let words: [u32; FAST_D_CONV_4] = bytemuck::cast(*raw16);
            let [w0, w1, w2, w3] = words.map(|u| f32::from_bits(u32::from_le(u)));
            let mut acc = s0.mul_add(w0, 0.0f32);
            acc = s1.mul_add(w1, acc);
            acc = s2.mul_add(w2, acc);
            acc = x_c.mul_add(w3, acc);
            *st = [s1, s2, x_c];
            let vd = f64::from(acc);
            *xv = f64_to_f32(vd / (1.0 + (-vd).exp()));
        }
        return;
    }
    for (lch, (xv, st)) in qkv_sub
        .iter_mut()
        .zip(conv_sub.chunks_exact_mut(hist))
        .enumerate()
    {
        let ch = ch0 + lch;
        let x_c = *xv;
        let kw_base = ch * dc;
        let mut acc = 0.0f32;
        for (tap, &st_val) in st.iter().enumerate() {
            acc = st_val.mul_add(read_f32_at(kw_bytes, kw_base + tap), acc);
        }
        acc = x_c.mul_add(read_f32_at(kw_bytes, kw_base + hist), acc);
        st.rotate_left(1);
        if let Some(last) = st.last_mut() {
            *last = x_c;
        }
        let vd = f64::from(acc);
        *xv = f64_to_f32(vd / (1.0 + (-vd).exp()));
    }
}

#[inline]
fn transform_alpha_slice(h0: usize, alpha_sub: &mut [f32], dt_bytes: &[u8], a_bytes: &[u8]) {
    for (lh, av) in alpha_sub.iter_mut().enumerate() {
        let head = h0 + lh;
        let gate = softplus_f32(*av + read_f32_at(dt_bytes, head)) * read_f32_at(a_bytes, head);
        *av = gate.exp();
    }
}

#[inline]
fn transform_beta_slice(beta_sub: &mut [f32]) {
    for bv in beta_sub.iter_mut() {
        *bv = sigmoid_f32(*bv);
    }
}

/// Hardware-dispatched SIMD L2-normalization of `rows` heads of width `cols` (`f64` sum-of-squares, `L196.C`).
#[inline]
pub(crate) fn gdn_l2_norm_heads(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
    post_scale: f32,
) {
    gdn_l2_norm_heads_simd(data, rows, cols, eps, post_scale);
}

/// Update one GDN value head in-place (`state_h` len `S * S`) and write normed gated `y_h`.
pub(crate) fn gdn_update_single_head(state_h: &mut [f32], step: GdnHeadStep<'_>, y_h: &mut [f32]) {
    let s = step.state_size;
    if s == GDN_FAST_STATE_DIM {
        gdn_update_head_s128(
            state_h,
            GdnHeadStepParams {
                q_h: step.q_h,
                k_h: step.k_h,
                v_h: step.v_h,
                z_h: step.z_h,
                dec: step.dec,
                beta: step.beta,
                ssm_norm_bytes: step.ssm_norm_bytes,
                eps: step.eps,
            },
            y_h,
        );
        return;
    }

    let y_sub = sub_mut(y_h, 0, s);
    y_sub.fill(0.0);
    for (&ki, row) in step.k_h.iter().zip(state_h.chunks_exact_mut(s)).take(s) {
        for (yv, st_val) in y_sub.iter_mut().zip(row.iter_mut()) {
            let decayed = *st_val * step.dec;
            *st_val = decayed;
            *yv = decayed.mul_add(ki, *yv);
        }
    }
    for (j, (yv, &vj)) in y_sub.iter_mut().zip(step.v_h.iter()).enumerate() {
        let d_j = (vj - *yv) * step.beta;
        let mut dot = 0.0f32;
        for ((&ki, &qi), row) in step
            .k_h
            .iter()
            .zip(step.q_h.iter())
            .zip(state_h.chunks_exact_mut(s))
            .take(s)
        {
            if let Some(cell) = row.get_mut(j) {
                let updated = ki.mul_add(d_j, *cell);
                *cell = updated;
                dot = updated.mul_add(qi, dot);
            }
        }
        *yv = dot;
    }
    let mut sum_sq = 0.0f64;
    for &val in y_sub.iter() {
        let vd = f64::from(val);
        sum_sq += vd * vd;
    }
    let inv_rms = f64_to_f32(1.0 / (sum_sq / usize_to_f64(s) + f64::from(step.eps)).sqrt());
    for (j, (yv, &zv)) in y_sub.iter_mut().zip(step.z_h.iter()).enumerate() {
        *yv = *yv * inv_rms * read_f32_at(step.ssm_norm_bytes, j) * sigmoid_f32(zv);
    }
}

struct FusedGdnProjMeta {
    qkv_rb: usize,
    gate_rb: usize,
    alpha_rb: usize,
    beta_rb: usize,
    total_bytes: usize,
}

fn validate_gdn_proj_meta(gdn: &GdnTensorGroup, geom: &StrataGeometry) -> Result<FusedGdnProjMeta> {
    let w = geom.n_embd;
    let qkv_rb = strata_type_row_bytes(gdn.attn_qkv.ggml_type, w)?;
    let gate_rb = strata_type_row_bytes(gdn.attn_gate.ggml_type, w)?;
    let alpha_rb = strata_type_row_bytes(gdn.ssm_alpha.ggml_type, w)?;
    let beta_rb = strata_type_row_bytes(gdn.ssm_beta.ggml_type, w)?;
    let total_bytes = geom
        .ssm_conv_channels
        .saturating_mul(qkv_rb)
        .saturating_add(geom.ssm_value_dim.saturating_mul(gate_rb))
        .saturating_add(geom.ssm_v_heads.saturating_mul(alpha_rb + beta_rb));
    Ok(FusedGdnProjMeta {
        qkv_rb,
        gate_rb,
        alpha_rb,
        beta_rb,
        total_bytes,
    })
}

#[inline]
const fn is_block_quant(t: u32) -> bool {
    t == STRATA_TYPE_Q8_0 || t == STRATA_TYPE_Q4_0
}

#[inline]
const fn has_any_bf16(gdn: &GdnTensorGroup) -> bool {
    gdn.attn_qkv.ggml_type == STRATA_TYPE_BF16
        || gdn.attn_gate.ggml_type == STRATA_TYPE_BF16
        || gdn.ssm_alpha.ggml_type == STRATA_TYPE_BF16
        || gdn.ssm_beta.ggml_type == STRATA_TYPE_BF16
}

/// Single-barrier fused `[attn_qkv + inline L1D conv1d/SiLU, attn_gate, ssm_alpha, ssm_beta]`
/// over a contiguous pre-allocated `packed_buf` (`len >= C + V + 2 * h_v`, `-144` barriers/tok, `L196.C`).
fn run_single_barrier_gdn_proj_and_conv(
    input: StrataSharedInput<'_>,
    ctx: GdnStepCtx<'_>,
    meta: &FusedGdnProjMeta,
    conv_state: &mut [f32],
    packed_buf: &mut [f32],
) {
    let GdnStepCtx {
        gdn,
        layer_buf,
        geom,
    } = ctx;
    let c_dim = geom.ssm_conv_channels;
    let v_dim = geom.ssm_value_dim;
    let hv = geom.ssm_v_heads;
    let dc = geom.ssm_d_conv;
    let hist = dc.saturating_sub(1);
    let gate_end = c_dim + v_dim;
    let alpha_end = gate_end + hv;
    let total_rows = alpha_end + hv;

    let qkv_w = gdn.attn_qkv.slice(layer_buf);
    let gate_w = gdn.attn_gate.slice(layer_buf);
    let alpha_w = gdn.ssm_alpha.slice(layer_buf);
    let beta_w = gdn.ssm_beta.slice(layer_buf);
    let kw_bytes = gdn.ssm_conv1d.slice(layer_buf);
    let dt_bytes = gdn.ssm_dt_bias.slice(layer_buf);
    let a_bytes = gdn.ssm_a.slice(layer_buf);

    let workers = strata_worker_count_for_bytes(meta.total_bytes);
    let avg_rb = meta.qkv_rb.max(1);
    let min_rows = MIN_BYTES_PER_GEMV_WORKER
        .div_ceil(avg_rb)
        .div_ceil(PROJ_TILE_ALIGN)
        .saturating_mul(PROJ_TILE_ALIGN)
        .max(PROJ_TILE_ALIGN);
    let raw_tile = total_rows
        .div_ceil((workers * PROJ_TILES_PER_WORKER).max(1))
        .div_ceil(PROJ_TILE_ALIGN)
        .saturating_mul(PROJ_TILE_ALIGN)
        .max(min_rows);
    // Pick a `tile_rows` dividing `c_dim` cleanly when `c_dim` is aligned so every `qkv` tile maps
    // 1-to-1 to a disjoint `[tile_rows * hist]` slice of `conv_state` with zero boundary overlap!
    let tile_rows = if c_dim >= PROJ_TILE_ALIGN && workers > 1 {
        let mut cand = raw_tile.min(c_dim);
        while cand > PROJ_TILE_ALIGN && !c_dim.is_multiple_of(cand) {
            cand -= PROJ_TILE_ALIGN;
        }
        if c_dim.is_multiple_of(cand) {
            cand
        } else {
            c_dim
        }
    } else {
        total_rows.max(1)
    };

    let conv_slice = sub_mut(conv_state, 0, c_dim * hist);
    let out_slice = sub_mut(packed_buf, 0, total_rows);

    scoped_chunks2_mut(
        out_slice,
        tile_rows,
        conv_slice,
        tile_rows * hist,
        |ci, out_chunk, st_chunk| {
            let mut global_r = ci * tile_rows;
            let mut cur = 0usize;
            while cur < out_chunk.len() {
                let rem = out_chunk.len() - cur;
                if global_r < c_dim {
                    let take = (c_dim - global_r).min(rem);
                    let ch0 = global_r;
                    if let (Some(dst), Some(w_s), Some(cs)) = (
                        out_chunk.get_mut(cur..cur + take),
                        qkv_w.get(ch0 * meta.qkv_rb..(ch0 + take) * meta.qkv_rb),
                        st_chunk.get_mut(cur * hist..(cur + take) * hist),
                    ) {
                        matvec_rows_serial(gdn.attn_qkv.ggml_type, w_s, input, dst);
                        apply_gdn_conv1d_silu_chunk(ch0, dc, kw_bytes, dst, cs);
                    }
                    global_r += take;
                    cur += take;
                } else if global_r < gate_end {
                    let g0 = global_r - c_dim;
                    let take = (v_dim - g0).min(rem);
                    if let (Some(dst), Some(w_s)) = (
                        out_chunk.get_mut(cur..cur + take),
                        gate_w.get(g0 * meta.gate_rb..(g0 + take) * meta.gate_rb),
                    ) {
                        matvec_rows_serial(gdn.attn_gate.ggml_type, w_s, input, dst);
                    }
                    global_r += take;
                    cur += take;
                } else if global_r < alpha_end {
                    let h0 = global_r - gate_end;
                    let take = (hv - h0).min(rem);
                    if let (Some(dst), Some(w_s)) = (
                        out_chunk.get_mut(cur..cur + take),
                        alpha_w.get(h0 * meta.alpha_rb..(h0 + take) * meta.alpha_rb),
                    ) {
                        matvec_rows_serial(gdn.ssm_alpha.ggml_type, w_s, input, dst);
                        transform_alpha_slice(h0, dst, dt_bytes, a_bytes);
                    }
                    global_r += take;
                    cur += take;
                } else {
                    let h0 = global_r - alpha_end;
                    let take = hv.saturating_sub(h0).min(rem);
                    if take == 0 {
                        break;
                    }
                    if let (Some(dst), Some(w_s)) = (
                        out_chunk.get_mut(cur..cur + take),
                        beta_w.get(h0 * meta.beta_rb..(h0 + take) * meta.beta_rb),
                    ) {
                        matvec_rows_serial(gdn.ssm_beta.ggml_type, w_s, input, dst);
                        transform_beta_slice(dst);
                    }
                    global_r += take;
                    cur += take;
                }
            }
        },
    );
}

/// Immutable layer weights and trunk geometry for [`gdn_layer_step_with_arena`] (`L196.C`).
#[derive(Clone, Copy, Debug)]
pub struct GdnStepCtx<'a> {
    /// GDN tensor spans within `layer_buf`.
    pub gdn: &'a GdnTensorGroup,
    /// Resident or streamed layer weight view.
    pub layer_buf: LayerBytes<'a>,
    /// Model trunk geometry.
    pub geom: &'a StrataGeometry,
}

#[derive(Clone, Copy)]
struct GdnRecurrenceInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    z: &'a [f32],
    dec: &'a [f32],
    beta: &'a [f32],
}

fn run_gdn_recurrence_and_out(
    inp: GdnRecurrenceInputs<'_>,
    ctx: GdnStepCtx<'_>,
    st_all: &mut [f32],
    y_pair: (&mut [f32], &mut [BlockQ8_1]),
    block_out: &mut [f32],
) -> Result<()> {
    let GdnStepCtx {
        gdn,
        layer_buf,
        geom,
    } = ctx;
    let (y_out, y_q8_1) = y_pair;
    let state_sz = geom.ssm_state_size;
    let group_heads = geom.ssm_k_heads;
    let step_heads = geom.ssm_v_heads;
    let state_stride = state_sz * state_sz;
    let ssm_norm_bytes = gdn.ssm_norm.slice(layer_buf);
    let eps = geom.rms_eps;

    let workers = strata_worker_count();
    if step_heads >= 2 && workers > 1 {
        scoped_chunks2_mut(st_all, state_stride, y_out, state_sz, |head, st_h, y_h| {
            if head >= step_heads {
                return;
            }
            let src = head % group_heads;
            gdn_update_single_head(
                st_h,
                GdnHeadStep {
                    q_h: sub(inp.q, src * state_sz, state_sz),
                    k_h: sub(inp.k, src * state_sz, state_sz),
                    v_h: sub(inp.v, head * state_sz, state_sz),
                    z_h: sub(inp.z, head * state_sz, state_sz),
                    dec: copy_at(inp.dec, head, 1.0),
                    beta: copy_at(inp.beta, head, 0.0),
                    ssm_norm_bytes,
                    eps,
                    state_size: state_sz,
                },
                y_h,
            );
        });
    } else {
        for (head, (st_h, y_h)) in st_all
            .chunks_exact_mut(state_stride)
            .zip(y_out.chunks_exact_mut(state_sz))
            .enumerate()
            .take(step_heads)
        {
            let src = head % group_heads;
            gdn_update_single_head(
                st_h,
                GdnHeadStep {
                    q_h: sub(inp.q, src * state_sz, state_sz),
                    k_h: sub(inp.k, src * state_sz, state_sz),
                    v_h: sub(inp.v, head * state_sz, state_sz),
                    z_h: sub(inp.z, head * state_sz, state_sz),
                    dec: copy_at(inp.dec, head, 1.0),
                    beta: copy_at(inp.beta, head, 0.0),
                    ssm_norm_bytes,
                    eps,
                    state_size: state_sz,
                },
                y_h,
            );
        }
    }

    quantize_row_q8_1(y_out, y_q8_1);
    dispatch_linear_gemv(
        gdn.ssm_out.ggml_type,
        gdn.ssm_out.slice(layer_buf),
        geom.ssm_value_dim,
        geom.n_embd,
        y_out,
        y_q8_1,
        sub_mut(block_out, 0, geom.n_embd),
    )
}

/// Execute one single-token Gated `DeltaNet` step with optional `packed_proj` arena (`L196.C`).
///
/// When `packed_proj` has length `>= C + V + 2 * h_v`, fuses all four input projections and inline
/// L1D `conv1d + SiLU` into a single `CpuThreadPool` barrier (`-144` barriers/tok).
///
/// # Errors
/// Returns an error if any linear projection has an unsupported tensor dtype.
pub fn gdn_layer_step_with_arena(
    mixed: &[f32],
    ctx: GdnStepCtx<'_>,
    state: &mut GdnLayerState,
    sc_and_arena: (&mut GdnScratch<'_>, Option<&mut [f32]>),
    block_out: &mut [f32],
) -> Result<()> {
    let (sc, packed_proj) = sc_and_arena;
    let GdnStepCtx {
        gdn,
        layer_buf,
        geom,
    } = ctx;
    let width = geom.n_embd;
    let c_dim = geom.ssm_conv_channels;
    let v_dim = geom.ssm_value_dim;
    let state_sz = geom.ssm_state_size;
    let group_heads = geom.ssm_k_heads;
    let step_heads = geom.ssm_v_heads;
    let dc = geom.ssm_d_conv;
    let hist = dc.saturating_sub(1);
    let qk_dim = state_sz * group_heads;
    let inv_sqrt_s = 1.0 / usize_to_f32(state_sz).sqrt();
    let total_proj = c_dim + v_dim + 2 * step_heads;

    let meta = validate_gdn_proj_meta(gdn, geom)?;
    let need_q8 = is_block_quant(gdn.attn_qkv.ggml_type)
        || is_block_quant(gdn.attn_gate.ggml_type)
        || is_block_quant(gdn.ssm_alpha.ggml_type)
        || is_block_quant(gdn.ssm_beta.ggml_type);
    if need_q8 {
        quantize_row_q8_1(mixed, sc.x_q8_1);
    }

    let need_bf16 = has_any_bf16(gdn);
    let mut stack_bf16 = [0u16; FALLBACK_BF16_STACK_LEN];
    if need_bf16 && width <= FALLBACK_BF16_STACK_LEN {
        quantize_row_bf16(mixed, sub_mut(&mut stack_bf16, 0, width));
    }
    let shared_in = StrataSharedInput {
        in_cols: width,
        x_f32: mixed,
        x_bf16: (need_bf16 && width <= FALLBACK_BF16_STACK_LEN).then(|| sub(&stack_bf16, 0, width)),
        x_q8_1: need_q8.then_some(&*sc.x_q8_1),
    };

    let state_stride = state_sz * state_sz;
    if let Some(arena) = packed_proj.filter(|b| b.len() >= total_proj) {
        run_single_barrier_gdn_proj_and_conv(shared_in, ctx, &meta, &mut state.conv_state, arena);
        let (qkv_s, tail1) = sub_mut(arena, 0, total_proj).split_at_mut(c_dim);
        let (z_s, tail2) = tail1.split_at_mut(v_dim);
        let (alpha_s, beta_s) = tail2.split_at_mut(step_heads);
        let (q_part, rest_qv) = qkv_s.split_at_mut(qk_dim);
        let (k_part, v_part) = rest_qv.split_at_mut(qk_dim);
        gdn_l2_norm_heads(q_part, group_heads, state_sz, geom.rms_eps, inv_sqrt_s);
        gdn_l2_norm_heads(k_part, group_heads, state_sz, geom.rms_eps, 1.0);
        let st_all = sub_mut(&mut state.state, 0, step_heads * state_stride);
        let y_out = sub_mut(sc.y, 0, v_dim);
        return run_gdn_recurrence_and_out(
            GdnRecurrenceInputs {
                q: q_part,
                k: k_part,
                v: v_part,
                z: z_s,
                dec: alpha_s,
                beta: beta_s,
            },
            ctx,
            st_all,
            (y_out, sc.y_q8_1),
            block_out,
        );
    }

    let qkv_buf = sub_mut(sc.qkv, 0, c_dim);
    let z_buf = sub_mut(sc.z, 0, v_dim);
    let alpha_buf = sub_mut(sc.alpha, 0, step_heads);
    let beta_buf = sub_mut(sc.beta, 0, step_heads);
    let dt_bytes = gdn.ssm_dt_bias.slice(layer_buf);
    let a_bytes = gdn.ssm_a.slice(layer_buf);
    {
        let mut jobs = [
            StrataMatvecJob {
                ggml_type: gdn.attn_qkv.ggml_type,
                weights: gdn.attn_qkv.slice(layer_buf),
                out_rows: c_dim,
                out: qkv_buf,
            },
            StrataMatvecJob {
                ggml_type: gdn.attn_gate.ggml_type,
                weights: gdn.attn_gate.slice(layer_buf),
                out_rows: v_dim,
                out: z_buf,
            },
            StrataMatvecJob {
                ggml_type: gdn.ssm_alpha.ggml_type,
                weights: gdn.ssm_alpha.slice(layer_buf),
                out_rows: step_heads,
                out: alpha_buf,
            },
            StrataMatvecJob {
                ggml_type: gdn.ssm_beta.ggml_type,
                weights: gdn.ssm_beta.slice(layer_buf),
                out_rows: step_heads,
                out: beta_buf,
            },
        ];
        matvec_multi_parallel_with_epilogue(shared_in, &mut jobs, |ji, r0, tile| match ji {
            2 => transform_alpha_slice(r0, tile, dt_bytes, a_bytes),
            3 => transform_beta_slice(tile),
            _ => {}
        })?;
    }

    let kw_bytes = gdn.ssm_conv1d.slice(layer_buf);
    let conv_all = sub_mut(&mut state.conv_state, 0, c_dim * hist);
    apply_gdn_conv1d_silu_chunk(0, dc, kw_bytes, qkv_buf, conv_all);

    let (q_part, rest_mut) = qkv_buf.split_at_mut(qk_dim);
    let (k_part, v_part) = rest_mut.split_at_mut(qk_dim);
    gdn_l2_norm_heads(q_part, group_heads, state_sz, geom.rms_eps, inv_sqrt_s);
    gdn_l2_norm_heads(k_part, group_heads, state_sz, geom.rms_eps, 1.0);

    let st_all = sub_mut(&mut state.state, 0, step_heads * state_stride);
    let y_out = sub_mut(sc.y, 0, v_dim);
    run_gdn_recurrence_and_out(
        GdnRecurrenceInputs {
            q: q_part,
            k: k_part,
            v: v_part,
            z: z_buf,
            dec: alpha_buf,
            beta: beta_buf,
        },
        ctx,
        st_all,
        (y_out, sc.y_q8_1),
        block_out,
    )
}

/// Execute one single-token Gated `DeltaNet` step, updating `state` and writing `block_out`.
///
/// # Errors
/// Returns an error if any quantized linear projection has an unsupported tensor dtype.
pub fn gdn_layer_step(
    mixed: &[f32],
    gdn: &GdnTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    state: &mut GdnLayerState,
    sc: &mut GdnScratch<'_>,
    block_out: &mut [f32],
) -> Result<()> {
    gdn_layer_step_with_arena(
        mixed,
        GdnStepCtx {
            gdn,
            layer_buf,
            geom,
        },
        state,
        (sc, None),
        block_out,
    )
}
