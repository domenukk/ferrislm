//! Layer-major multi-token batched prefill operators for Strata packs (`L189.A`, `L191.C`).
//!
//! Batches all trunk `Q8_0`/`Q4_0`/`BF16` GEMMs, active-group latent `D`/`U` GEMMs, expert-bucketed
//! routed `Q3_K`/`IQ4_NL`/`NVFP4` sweeps, and shared SwiGLU GEMMs across all tokens in a prefill
//! chunk while preserving exact single-token recurrence, causal indexed GQA, and parity.

use flm_common::{
    Instant, Result,
    parallel_scoped::{
        ClaimOrder, scoped_chunks_mut, scoped_chunks_mut_ordered, scoped_chunks2_mut,
    },
};
use flm_quant::{
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        gemm_bf16_act, hc_mix_streams, quantize_row_bf16, strata_gemm_worker_count,
        strata_worker_count,
    },
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    config::StrataGeometry,
    forward::{StrataSessionState, StrataStageProfile},
    layout::{GdnTensorGroup, HcTensorGroup, LayerBytes, LayerLayout, LayerMixerLayout},
    ops_gdn::{
        GdnHeadStep, GdnLayerState, gdn_l2_norm_heads, gdn_update_single_head, read_f32_at,
        softplus_f32,
    },
    ops_hc_ple::{
        PleScratch, grouped_rms_norm_le, hc_write_batch, ple_block_step, sigmoid_f32, silu_f32,
    },
    ops_moe::MoeLayerInputs,
    ops_qsa::{
        AttendKvView, HeadMatrixShape, QsaLayerState, RopeCosSin, RopeCosSinScratch,
        StrataRopeFreqs, WeightedRmsNorm, attend_single_head_gated, indexer_select_cells,
        qsa_selection_width,
    },
    storage::{LinearGemmShape, dispatch_linear_gemm},
};

/// Bounded prefill batch capacity for `ResidentFast` (`128` tokens: amortizes every weight matrix 128x).
pub(crate) const RESIDENT_BATCH_PREFILL_CAP: usize = 128;

/// Bounded prefill batch capacity for `LowRamStream` (`16` tokens: `< 8 MiB` transient scratch).
pub(crate) const LOWRAM_BATCH_PREFILL_CAP: usize = 16;

fn usize_to_f32(val: usize) -> f32 {
    super::num::usize_to_f32(val)
}

fn elapsed_u64_ns(start: Instant) -> u64 {
    super::num::elapsed_ns(start)
}

pub(super) fn quantize_rows_q8_1_into(
    x: &[f32],
    cols: usize,
    nt: usize,
    out_buf: &mut Vec<BlockQ8_1>,
) {
    let bpr = cols.div_euclid(Q8_BLOCK_ELEMS);
    let out = BatchProjectionScratch::ensure_q8_1(out_buf, nt * bpr);
    let workers = strata_worker_count();
    if nt >= 8 && workers > 1 {
        let tok_chunk = nt.div_ceil(workers).max(1);
        scoped_chunks_mut(out, tok_chunk * bpr, |ci, out_sub| {
            let t0 = ci * tok_chunk;
            for (lt, dst) in out_sub.chunks_exact_mut(bpr).enumerate() {
                if let Some(src) = x.get((t0 + lt) * cols..(t0 + lt + 1) * cols) {
                    quantize_row_q8_1(src, dst);
                }
            }
        });
    } else {
        for (src, dst) in x.chunks_exact(cols).zip(out.chunks_exact_mut(bpr)).take(nt) {
            quantize_row_q8_1(src, dst);
        }
    }
}

pub(crate) fn quantize_rows_q8_1(x: &[f32], cols: usize, nt: usize) -> Vec<BlockQ8_1> {
    let mut out = Vec::new();
    quantize_rows_q8_1_into(x, cols, nt, &mut out);
    out
}

pub(super) fn quantize_rows_bf16_into(x: &[f32], cols: usize, nt: usize, out_buf: &mut Vec<u16>) {
    let out = BatchProjectionScratch::ensure_u16(out_buf, nt * cols);
    let workers = strata_gemm_worker_count(nt);
    if nt >= 8 && workers > 1 {
        let tok_chunk = nt.div_ceil(workers).max(1);
        scoped_chunks_mut(out, tok_chunk * cols, |ci, out_sub| {
            let t0 = ci * tok_chunk;
            for (lt, dst) in out_sub.chunks_exact_mut(cols).enumerate() {
                if let Some(src) = x.get((t0 + lt) * cols..(t0 + lt + 1) * cols) {
                    quantize_row_bf16(src, dst);
                }
            }
        });
    } else {
        quantize_row_bf16(super::num::sub(x, 0, nt * cols), out);
    }
}

/// Reusable scratch buffers and output slices for [`hc_read_batch`].
pub(crate) struct HcReadBatchBuffers<'a> {
    pub(crate) xn: &'a mut [f32],
    pub(crate) lo: &'a mut [f32],
    pub(crate) up: &'a mut [f32],
    pub(crate) mixed: &'a mut [f32],
    pub(crate) inject: &'a mut [f32],
}

/// Batched Hyper-Connection read (`gr_read`) across `nt` tokens, streaming `w_down`/`w_up` once.
pub(crate) fn hc_read_batch(
    residuals: &[f32],
    hc: &HcTensorGroup,
    region_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    nt: usize,
    bufs: HcReadBatchBuffers<'_>,
) {
    let mut scratch = BatchProjectionScratch::default();
    hc_read_batch_with_scratch(residuals, hc, region_buf, geom, nt, bufs, &mut scratch);
}

/// Zero-allocation batched Hyper-Connection read reusing caller-owned `BF16` scratch vectors.
pub(super) fn hc_read_batch_with_scratch(
    residuals: &[f32],
    hc: &HcTensorGroup,
    region_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    nt: usize,
    bufs: HcReadBatchBuffers<'_>,
    scratch: &mut BatchProjectionScratch,
) {
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    let inv_hc = 1.0 / usize_to_f32(streams);
    let workers = strata_gemm_worker_count(nt);

    let HcReadBatchBuffers {
        xn,
        lo,
        up,
        mixed,
        inject,
    } = bufs;
    let xn_all = super::num::sub_mut(xn, 0, nt * hcd);
    let lo_all = super::num::sub_mut(lo, 0, nt * lr);
    let up_all = super::num::sub_mut(up, 0, nt * hcd);
    let mixed_out = super::num::sub_mut(mixed, 0, nt * width);
    let inject_out = super::num::sub_mut(inject, 0, nt * streams);

    let norm_bytes = hc.norm.slice(region_buf);
    if nt >= 8 && workers > 1 {
        let tok_chunk = nt.div_ceil(workers).max(1);
        scoped_chunks_mut(xn_all, tok_chunk * hcd, |ci, xn_sub| {
            let t0 = ci * tok_chunk;
            for (lt, xn_tok) in xn_sub.chunks_exact_mut(hcd).enumerate() {
                if let Some(r_tok) = residuals.get((t0 + lt) * hcd..(t0 + lt + 1) * hcd) {
                    grouped_rms_norm_le(r_tok, norm_bytes, streams, width, geom.rms_eps, xn_tok);
                }
            }
        });
    } else {
        for (r_tok, xn_tok) in residuals
            .chunks_exact(hcd)
            .zip(xn_all.chunks_exact_mut(hcd))
            .take(nt)
        {
            grouped_rms_norm_le(r_tok, norm_bytes, streams, width, geom.rms_eps, xn_tok);
        }
    }

    quantize_rows_bf16_into(xn_all, hcd, nt, &mut scratch.bf16_a);
    let xn_bf16 = super::num::sub(&scratch.bf16_a, 0, nt * hcd);
    gemm_bf16_act(hc.down.slice(region_buf), hcd, lr, nt, xn_bf16, lo_all);
    for val in lo_all.iter_mut() {
        *val = silu_f32(*val * inv_hc);
    }
    if let Some(inj_span) = hc.inject {
        gemm_bf16_act(
            inj_span.slice(region_buf),
            hcd,
            streams,
            nt,
            xn_bf16,
            inject_out,
        );
    }

    quantize_rows_bf16_into(lo_all, lr, nt, &mut scratch.bf16_b);
    let lo_bf16 = super::num::sub(&scratch.bf16_b, 0, nt * lr);
    gemm_bf16_act(hc.up.slice(region_buf), lr, hcd, nt, lo_bf16, up_all);

    if nt >= 8 && workers > 1 {
        let tok_chunk = nt.div_ceil(workers).max(1);
        scoped_chunks_mut(mixed_out, tok_chunk * width, |ci, mix_sub| {
            let t0 = ci * tok_chunk;
            for (lt, m_tok) in mix_sub.chunks_exact_mut(width).enumerate() {
                let ti = t0 + lt;
                if let (Some(xn_tok), Some(up_tok)) = (
                    xn_all.get(ti * hcd..(ti + 1) * hcd),
                    up_all.get(ti * hcd..(ti + 1) * hcd),
                ) {
                    hc_mix_streams(xn_tok, up_tok, streams, width, inv_hc, m_tok);
                }
            }
        });
    } else {
        for ((m_tok, xn_tok), up_tok) in mixed_out
            .chunks_exact_mut(width)
            .zip(xn_all.chunks_exact(hcd))
            .zip(up_all.chunks_exact(hcd))
            .take(nt)
        {
            hc_mix_streams(xn_tok, up_tok, streams, width, inv_hc, m_tok);
        }
    }
}

/// Projects batched Gated `DeltaNet` `qkv`, `gate_z`, `decay`, and `beta` into `scratch`.
pub(super) fn project_gdn_batch_into(
    mixed_all: &[f32],
    gdn: &GdnTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    nt: usize,
    scratch: &mut BatchProjectionScratch,
) -> Result<()> {
    let width = geom.n_embd;
    let c_dim = geom.ssm_conv_channels;
    let v_dim = geom.ssm_value_dim;
    let step_heads = geom.ssm_v_heads;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);

    quantize_rows_q8_1_into(mixed_all, width, nt, &mut scratch.q8_a);
    let x_q8 = super::num::sub(&scratch.q8_a, 0, nt * x_bpr);
    let qkv = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_qkv, nt * c_dim);
    let gate_z = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_gate_z, nt * v_dim);
    dispatch_linear_gemm(
        gdn.attn_qkv.ggml_type,
        gdn.attn_qkv.slice(layer_buf),
        LinearGemmShape {
            in_cols: width,
            out_rows: c_dim,
            batch: nt,
        },
        mixed_all,
        x_q8,
        qkv,
    )?;
    dispatch_linear_gemm(
        gdn.attn_gate.ggml_type,
        gdn.attn_gate.slice(layer_buf),
        LinearGemmShape {
            in_cols: width,
            out_rows: v_dim,
            batch: nt,
        },
        mixed_all,
        x_q8,
        gate_z,
    )?;

    quantize_rows_bf16_into(mixed_all, width, nt, &mut scratch.bf16_a);
    let x_bf16 = super::num::sub(&scratch.bf16_a, 0, nt * width);
    let decay = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_decay, nt * step_heads);
    let beta = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_beta, nt * step_heads);
    gemm_bf16_act(
        gdn.ssm_alpha.slice(layer_buf),
        width,
        step_heads,
        nt,
        x_bf16,
        decay,
    );
    gemm_bf16_act(
        gdn.ssm_beta.slice(layer_buf),
        width,
        step_heads,
        nt,
        x_bf16,
        beta,
    );
    Ok(())
}

fn apply_gdn_conv_norm_gates(
    gdn: &GdnTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    nt: usize,
    state: &mut GdnLayerState,
    scratch: &mut BatchProjectionScratch,
) {
    let c_dim = geom.ssm_conv_channels;
    let state_sz = geom.ssm_state_size;
    let group_heads = geom.ssm_k_heads;
    let step_heads = geom.ssm_v_heads;
    let dc = geom.ssm_d_conv;
    let hist = dc - 1;
    let qk_dim = state_sz * group_heads;

    // Exact causal depthwise conv + SiLU (parallel across independent channels) + token-parallel L2 norm!
    let kw_bytes = gdn.ssm_conv1d.slice(layer_buf);
    let dt_bytes = gdn.ssm_dt_bias.slice(layer_buf);
    let a_bytes = gdn.ssm_a.slice(layer_buf);
    let inv_sqrt_s = 1.0 / usize_to_f32(state_sz).sqrt();
    let workers_all = strata_worker_count();

    if nt >= 4 && workers_all > 1 {
        let qkv_ch_major =
            BatchProjectionScratch::ensure_f32(&mut scratch.gdn_qkv_ch_major, c_dim * nt);
        let ch_chunk = c_dim.div_ceil(workers_all).max(64);
        let qkv_ref = super::num::sub(&scratch.gdn_qkv, 0, nt * c_dim);
        scoped_chunks2_mut(
            &mut state.conv_state,
            ch_chunk * hist,
            qkv_ch_major,
            ch_chunk * nt,
            |ci, st_chunk, out_chunk| {
                let ch0 = ci * ch_chunk;
                for (lch, (st, dst_t)) in st_chunk
                    .chunks_exact_mut(hist)
                    .zip(out_chunk.chunks_exact_mut(nt))
                    .enumerate()
                {
                    let ch = ch0 + lch;
                    let kw_base = ch * dc;
                    for (ti, slot) in dst_t.iter_mut().enumerate() {
                        let Some(&x_c) = qkv_ref.get(ti * c_dim + ch) else {
                            tracing::warn!(
                                token = ti,
                                channel = ch,
                                c_dim,
                                len = qkv_ref.len(),
                                "GDN conv1d qkv index out of bounds; skipping tap update"
                            );
                            continue;
                        };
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
                        *slot = f32_from_f64(vd / (1.0 + (-vd).exp()));
                    }
                }
            },
        );
        let tok_chunk = nt.div_ceil(workers_all).max(1);
        let qkv_ch_ref = super::num::sub(&scratch.gdn_qkv_ch_major, 0, c_dim * nt);
        scoped_chunks_mut(
            super::num::sub_mut(&mut scratch.gdn_qkv, 0, nt * c_dim),
            tok_chunk * c_dim,
            |ci, qkv_sub| {
                let t0 = ci * tok_chunk;
                for (lt, qkv_tok) in qkv_sub.chunks_exact_mut(c_dim).enumerate() {
                    let ti = t0 + lt;
                    for (ch, dst) in qkv_tok.iter_mut().enumerate() {
                        if let Some(&v) = qkv_ch_ref.get(ch * nt + ti) {
                            *dst = v;
                        }
                    }
                    let (q_part, rest) = qkv_tok.split_at_mut(qk_dim);
                    let (k_part, _) = rest.split_at_mut(qk_dim);
                    gdn_l2_norm_heads(q_part, group_heads, state_sz, geom.rms_eps, inv_sqrt_s);
                    gdn_l2_norm_heads(k_part, group_heads, state_sz, geom.rms_eps, 1.0);
                }
            },
        );
        for (dec_tok, beta_tok) in super::num::sub_mut(&mut scratch.gdn_decay, 0, nt * step_heads)
            .chunks_exact_mut(step_heads)
            .zip(
                super::num::sub_mut(&mut scratch.gdn_beta, 0, nt * step_heads)
                    .chunks_exact_mut(step_heads),
            )
            .take(nt)
        {
            for (head, (dv, bv)) in dec_tok.iter_mut().zip(beta_tok.iter_mut()).enumerate() {
                *bv = sigmoid_f32(*bv);
                let gate =
                    softplus_f32(*dv + read_f32_at(dt_bytes, head)) * read_f32_at(a_bytes, head);
                *dv = gate.exp();
            }
        }
    } else {
        for ((qkv_tok, dec_tok), beta_tok) in
            super::num::sub_mut(&mut scratch.gdn_qkv, 0, nt * c_dim)
                .chunks_exact_mut(c_dim)
                .zip(
                    super::num::sub_mut(&mut scratch.gdn_decay, 0, nt * step_heads)
                        .chunks_exact_mut(step_heads),
                )
                .zip(
                    super::num::sub_mut(&mut scratch.gdn_beta, 0, nt * step_heads)
                        .chunks_exact_mut(step_heads),
                )
                .take(nt)
        {
            for (ch, (xv, st)) in qkv_tok
                .iter_mut()
                .zip(state.conv_state.chunks_exact_mut(hist))
                .enumerate()
            {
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
                *xv = f32_from_f64(vd / (1.0 + (-vd).exp()));
            }
            let (q_part, rest) = qkv_tok.split_at_mut(qk_dim);
            let (k_part, _) = rest.split_at_mut(qk_dim);
            gdn_l2_norm_heads(q_part, group_heads, state_sz, geom.rms_eps, inv_sqrt_s);
            gdn_l2_norm_heads(k_part, group_heads, state_sz, geom.rms_eps, 1.0);

            for (head, (dv, bv)) in dec_tok.iter_mut().zip(beta_tok.iter_mut()).enumerate() {
                *bv = sigmoid_f32(*bv);
                let gate =
                    softplus_f32(*dv + read_f32_at(dt_bytes, head)) * read_f32_at(a_bytes, head);
                *dv = gate.exp();
            }
        }
    }
}

/// Batched Gated `DeltaNet` across `nt` tokens: batched projections + L2-resident head-parallel recurrence.
fn gdn_layer_batch(
    mixed_all: &[f32],
    ctx: super::ops_gdn::GdnStepCtx<'_>,
    state: &mut GdnLayerState,
    scratch: &mut BatchProjectionScratch,
    nt: usize,
    out_all: &mut [f32],
) -> Result<()> {
    let super::ops_gdn::GdnStepCtx {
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
    let qk_dim = state_sz * group_heads;
    let v_bpr = v_dim.div_euclid(Q8_BLOCK_ELEMS);

    project_gdn_batch_into(mixed_all, gdn, layer_buf, geom, nt, scratch)?;
    apply_gdn_conv_norm_gates(gdn, layer_buf, geom, nt, state, scratch);

    // Head-parallel recurrence (`chunk = 1` across all 48 V-heads, `L195.C`): each V-head keeps its `[S, S]` state hot in L2!
    let state_stride = state_sz * state_sz;
    let ssm_norm_bytes = gdn.ssm_norm.slice(layer_buf);
    let eps = geom.rms_eps;
    let y_head_major =
        BatchProjectionScratch::ensure_f32(&mut scratch.gdn_head_out, step_heads * nt * state_sz);
    let qkv_ref = super::num::sub(&scratch.gdn_qkv, 0, nt * c_dim);
    let gate_z_ref = super::num::sub(&scratch.gdn_gate_z, 0, nt * v_dim);
    let decay_ref = super::num::sub(&scratch.gdn_decay, 0, nt * step_heads);
    let beta_ref = super::num::sub(&scratch.gdn_beta, 0, nt * step_heads);
    let st_all = super::num::sub_mut(&mut state.state, 0, step_heads * state_stride);
    scoped_chunks2_mut(
        st_all,
        state_stride,
        y_head_major,
        nt * state_sz,
        |head, st_h, yh_h| {
            if head >= step_heads {
                return;
            }
            let src_k = head % group_heads;
            for ((((qkv_t, z_t), dec_t), beta_t), y_dst) in qkv_ref
                .chunks_exact(c_dim)
                .zip(gate_z_ref.chunks_exact(v_dim))
                .zip(decay_ref.chunks_exact(step_heads))
                .zip(beta_ref.chunks_exact(step_heads))
                .zip(yh_h.chunks_exact_mut(state_sz))
                .take(nt)
            {
                let q_lo = src_k * state_sz;
                let k_lo = qk_dim + src_k * state_sz;
                let v_lo = 2 * qk_dim + head * state_sz;
                let z_lo = head * state_sz;
                if let (Some(q_s), Some(k_s), Some(v_s), Some(z_s), Some(&dv), Some(&bv)) = (
                    qkv_t.get(q_lo..q_lo + state_sz),
                    qkv_t.get(k_lo..k_lo + state_sz),
                    qkv_t.get(v_lo..v_lo + state_sz),
                    z_t.get(z_lo..z_lo + state_sz),
                    dec_t.get(head),
                    beta_t.get(head),
                ) {
                    gdn_update_single_head(
                        st_h,
                        GdnHeadStep {
                            q_h: q_s,
                            k_h: k_s,
                            v_h: v_s,
                            z_h: z_s,
                            dec: dv,
                            beta: bv,
                            ssm_norm_bytes,
                            eps,
                            state_size: state_sz,
                        },
                        y_dst,
                    );
                }
            }
        },
    );

    // Scatter `y_head_major[head, ti, s]` -> `y_all[ti, head, s]` and run batched `ssm_out`.
    let y_all = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_y_all, nt * v_dim);
    let head_major_y = super::num::sub(&scratch.gdn_head_out, 0, step_heads * nt * state_sz);
    for (head, yh_h) in head_major_y.chunks_exact(nt * state_sz).enumerate() {
        let h_lo = head * state_sz;
        for (y_tok, src) in y_all
            .chunks_exact_mut(v_dim)
            .zip(yh_h.chunks_exact(state_sz))
        {
            if let Some(dst) = y_tok.get_mut(h_lo..h_lo + state_sz) {
                dst.copy_from_slice(src);
            }
        }
    }
    let y_slice = super::num::sub(&scratch.gdn_y_all, 0, nt * v_dim);
    quantize_rows_q8_1_into(y_slice, v_dim, nt, &mut scratch.q8_a);
    let y_q8 = super::num::sub(&scratch.q8_a, 0, nt * v_bpr);
    dispatch_linear_gemm(
        gdn.ssm_out.ggml_type,
        gdn.ssm_out.slice(layer_buf),
        LinearGemmShape {
            in_cols: v_dim,
            out_rows: width,
            batch: nt,
        },
        y_slice,
        y_q8,
        out_all,
    )
}

#[inline]
fn f32_from_f64(val: f64) -> f32 {
    let arr = [val];
    arr.first().map_or(0.0, |&v| {
        let sign = if v.is_sign_negative() {
            -1.0f32
        } else {
            1.0f32
        };
        let abs = v.abs();
        if abs == 0.0 {
            0.0 * sign
        } else {
            super::num::f64_to_f32(v)
        }
    })
}

fn project_qsa_batch_into(
    mixed_all: &[f32],
    span: TokenBatchSpan,
    ctx: &super::ops_qsa::QsaLayerCtx<'_>,
    scratch: &mut BatchProjectionScratch,
) -> Result<()> {
    let TokenBatchSpan {
        base_pos,
        count: nt,
    } = span;
    let qsa = ctx.qsa;
    let layer_buf = ctx.layer_buf;
    let geom = ctx.geom;
    let width = geom.n_embd;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    let idx_d = geom.idx_key_dim;
    let idx_qh = geom.idx_q_heads;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);

    quantize_rows_q8_1_into(mixed_all, width, nt, &mut scratch.q8_a);
    let x_q8 = super::num::sub(&scratch.q8_a, 0, nt * x_bpr);
    let keys = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_keys, nt * kv_dim);
    let values = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_values, nt * kv_dim);
    let query_gates =
        BatchProjectionScratch::ensure_f32(&mut scratch.qsa_query_gates, nt * 2 * q_dim);
    let idx_keys_raw =
        BatchProjectionScratch::ensure_f32(&mut scratch.qsa_idx_keys_raw, nt * idx_d);

    dispatch_linear_gemm(
        qsa.attn_k.ggml_type,
        qsa.attn_k.slice(layer_buf),
        LinearGemmShape {
            in_cols: width,
            out_rows: kv_dim,
            batch: nt,
        },
        mixed_all,
        x_q8,
        keys,
    )?;
    dispatch_linear_gemm(
        qsa.attn_v.ggml_type,
        qsa.attn_v.slice(layer_buf),
        LinearGemmShape {
            in_cols: width,
            out_rows: kv_dim,
            batch: nt,
        },
        mixed_all,
        x_q8,
        values,
    )?;
    dispatch_linear_gemm(
        qsa.attn_q.ggml_type,
        qsa.attn_q.slice(layer_buf),
        LinearGemmShape {
            in_cols: width,
            out_rows: 2 * q_dim,
            batch: nt,
        },
        mixed_all,
        x_q8,
        query_gates,
    )?;
    quantize_rows_bf16_into(mixed_all, width, nt, &mut scratch.bf16_a);
    let x_bf16 = super::num::sub(&scratch.bf16_a, 0, nt * width);
    gemm_bf16_act(
        qsa.idx_k_proj.slice(layer_buf),
        width,
        idx_d,
        nt,
        x_bf16,
        idx_keys_raw,
    );

    let max_cells = base_pos + nt;
    if max_cells > qsa_selection_width(max_cells, geom) {
        let idx_q =
            BatchProjectionScratch::ensure_f32(&mut scratch.qsa_idx_queries, nt * idx_qh * idx_d);
        gemm_bf16_act(
            qsa.idx_q_proj.slice(layer_buf),
            width,
            idx_qh * idx_d,
            nt,
            x_bf16,
            idx_q,
        );
    }
    Ok(())
}

fn populate_qsa_kv_and_queries(
    span: TokenBatchSpan,
    ctx: &super::ops_qsa::QsaLayerCtx<'_>,
    state: &mut QsaLayerState,
    scratch: &mut BatchProjectionScratch,
    capture_bookmarks: bool,
) -> Result<()> {
    let TokenBatchSpan {
        base_pos,
        count: nt,
    } = span;
    let qsa = ctx.qsa;
    let layer_buf = ctx.layer_buf;
    let geom = ctx.geom;
    let rope = ctx.rope;
    let nh = geom.n_head;
    let nkv = geom.n_head_kv;
    let hd = geom.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let idx_d = geom.idx_key_dim;
    let idx_qh = geom.idx_q_heads;
    let half_rot = geom.n_rot.div_euclid(2);
    let eps = geom.rms_eps;

    scratch.reset_qsa_sparse_slots(nt);
    scratch.qsa_scored.clear();
    if capture_bookmarks {
        scratch.qsa_bookmarks.clear();
        scratch.qsa_bookmarks.reserve(nt);
    }
    let q_rotated = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_q_rotated, nt * q_dim);
    let cos = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_cos, half_rot);
    let sin = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_sin, half_rot);
    let keys = super::num::sub_mut(&mut scratch.qsa_keys, 0, nt * kv_dim);
    let values = super::num::sub(&scratch.qsa_values, 0, nt * kv_dim);
    let query_gates = super::num::sub(&scratch.qsa_query_gates, 0, nt * 2 * q_dim);
    let idx_keys_raw = super::num::sub(&scratch.qsa_idx_keys_raw, 0, nt * idx_d);

    for ti in 0..nt {
        let pos = base_pos + ti;
        let Some(idx_raw_t) = idx_keys_raw.get(ti * idx_d..(ti + 1) * idx_d) else {
            continue;
        };
        state.append_indexer_key(
            pos,
            idx_raw_t,
            WeightedRmsNorm {
                weights_le: qsa.idx_k_norm.slice(layer_buf),
                eps,
            },
            rope,
            RopeCosSinScratch { cos, sin },
        );
        rope.cos_sin_at(pos, cos, sin);
        let angles = RopeCosSin { cos, sin };
        if let (Some(k_t), Some(v_t)) = (
            keys.get_mut(ti * kv_dim..(ti + 1) * kv_dim),
            values.get(ti * kv_dim..(ti + 1) * kv_dim),
        ) {
            rope.norm_and_rotate_heads(
                k_t,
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
            state.write_kv_cell(pos, k_t, v_t)?;
        }
        if capture_bookmarks {
            scratch
                .qsa_bookmarks
                .push(super::mtp::QsaLayerBookmark::capture(state, pos + 1));
        }

        let Some(qf_t) = query_gates.get(ti * 2 * q_dim..(ti + 1) * 2 * q_dim) else {
            continue;
        };
        if let Some(q_rot_t) = q_rotated.get_mut(ti * q_dim..(ti + 1) * q_dim) {
            for (q_dst, qf_pair) in q_rot_t
                .chunks_exact_mut(hd)
                .zip(qf_t.chunks_exact(2 * hd))
                .take(nh)
            {
                if let Some(first_half) = qf_pair.get(..hd) {
                    q_dst.copy_from_slice(first_half);
                }
            }
            rope.norm_and_rotate_heads(
                q_rot_t,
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
        }

        let n_cells = pos + 1;
        let sel_width = qsa_selection_width(n_cells, geom);
        if n_cells > sel_width
            && let Some(qi_t) = scratch
                .qsa_idx_queries
                .get_mut(ti * idx_qh * idx_d..(ti + 1) * idx_qh * idx_d)
            && let Some((active, sel_ids)) = scratch.qsa_sparse_selected.get_mut(ti)
        {
            rope.norm_and_rotate_heads(
                qi_t,
                WeightedRmsNorm {
                    weights_le: qsa.idx_q_norm.slice(layer_buf),
                    eps,
                },
                HeadMatrixShape {
                    rows: idx_qh,
                    head_dim: idx_d,
                },
                angles,
            );
            indexer_select_cells(
                &state.idx_pooled,
                qi_t,
                n_cells,
                geom,
                &mut scratch.qsa_scored,
                sel_ids,
            );
            *active = true;
        }
    }
    Ok(())
}

/// Contiguous sequence span for a multi-token prefill batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenBatchSpan {
    pub(crate) base_pos: usize,
    pub(crate) count: usize,
}

/// Target layer layout paired with its backing weight bytes.
#[derive(Clone, Copy)]
pub(crate) struct LayerSlice<'a> {
    pub(crate) layout: &'a LayerLayout,
    pub(crate) bytes: LayerBytes<'a>,
}

/// Batched QSA + DSA Lightning Indexer across `span.count` tokens with optional per-token
/// `O(1)` rollback bookmark capture into `scratch.qsa_bookmarks`.
pub(super) fn qsa_layer_batch_inner(
    mixed_all: &[f32],
    span: TokenBatchSpan,
    ctx: super::ops_qsa::QsaLayerCtx<'_>,
    state: &mut QsaLayerState,
    scratch: &mut BatchProjectionScratch,
    out_all: &mut [f32],
    capture_bookmarks: bool,
) -> Result<()> {
    let TokenBatchSpan {
        base_pos,
        count: nt,
    } = span;
    let qsa = ctx.qsa;
    let layer_buf = ctx.layer_buf;
    let geom = ctx.geom;
    let width = geom.n_embd;
    let nh = geom.n_head;
    let nkv = geom.n_head_kv;
    let hd = geom.head_dim;
    let q_dim = nh * hd;
    let q_bpr = q_dim.div_euclid(Q8_BLOCK_ELEMS);

    project_qsa_batch_into(mixed_all, span, &ctx, scratch)?;
    populate_qsa_kv_and_queries(span, &ctx, state, scratch, capture_bookmarks)?;

    // Single-barrier `(token, head)` parallel causal GQA (longest causal rows claimed first!).
    let attn_all = BatchProjectionScratch::ensure_f32(&mut scratch.qsa_attn_all, nt * q_dim);
    let q_rotated = super::num::sub(&scratch.qsa_q_rotated, 0, nt * q_dim);
    let query_gates = super::num::sub(&scratch.qsa_query_gates, 0, nt * 2 * q_dim);
    let sparse_selected = &scratch.qsa_sparse_selected;
    let group_ratio = nh.div_euclid(nkv);
    let inv_sqrt_d = 1.0 / usize_to_f32(hd).sqrt();
    let k_ref = state.k_cache.as_slice();
    let v_ref = state.v_cache.as_slice();
    let total_heads = nt * nh;
    let workers = strata_worker_count();
    let heads_per_chunk = total_heads.div_ceil((workers * 4).max(1)).max(1);
    scoped_chunks_mut_ordered(
        attn_all,
        heads_per_chunk * hd,
        ClaimOrder::Descending,
        |ci, out_sub| {
            let base_item = ci * heads_per_chunk;
            for (li, out_h) in out_sub.chunks_exact_mut(hd).enumerate() {
                let item = base_item + li;
                let ti = item.div_euclid(nh);
                let head = item % nh;
                let kv_h = head.div_euclid(group_ratio);
                let n_cells = base_pos + ti + 1;
                let sel_opt = sparse_selected
                    .get(ti)
                    .and_then(|(active, ids)| active.then_some(ids.as_slice()));
                if let (Some(q_h), Some(g_h)) = (
                    q_rotated.get(ti * q_dim + head * hd..ti * q_dim + (head + 1) * hd),
                    query_gates.get(
                        ti * 2 * q_dim + head * 2 * hd + hd..ti * 2 * q_dim + (head + 1) * 2 * hd,
                    ),
                ) {
                    attend_single_head_gated(
                        q_h,
                        g_h,
                        AttendKvView {
                            k_cache: k_ref,
                            v_cache: v_ref,
                            kv_h,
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
        },
    );

    let attn_slice = super::num::sub(&scratch.qsa_attn_all, 0, nt * q_dim);
    quantize_rows_q8_1_into(attn_slice, q_dim, nt, &mut scratch.q8_a);
    let attn_q8 = super::num::sub(&scratch.q8_a, 0, nt * q_bpr);
    dispatch_linear_gemm(
        qsa.attn_output.ggml_type,
        qsa.attn_output.slice(layer_buf),
        LinearGemmShape {
            in_cols: q_dim,
            out_rows: width,
            batch: nt,
        },
        attn_slice,
        attn_q8,
        out_all,
    )
}

mod moe_batch;
mod spec_batch;

pub(crate) use moe_batch::MoeBatchScratch;
pub(crate) use spec_batch::{BatchProjectionScratch, run_layer_batch_with_snapshots};

/// Execute one complete `qwen4exp` layer across `span.count >= 2` tokens simultaneously (`L189.A`).
pub(crate) fn run_layer_batch(
    layer_slice: LayerSlice<'_>,
    span: TokenBatchSpan,
    rope: &StrataRopeFreqs,
    moe_inp: &MoeLayerInputs<'_>,
    state: &mut StrataSessionState,
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let LayerSlice {
        layout: layer,
        bytes: layer_buf,
    } = layer_slice;
    let TokenBatchSpan {
        base_pos: _,
        count: nt,
    } = span;
    let geom = moe_inp.geom;
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);

    // 0. Optional layer-1 PLE residual update (sequential over dilated conv history).
    if let Some(ref ple_w) = layer.ple {
        let t_pb = profile.is_some().then(Instant::now);
        for ti in 0..nt {
            if let (Some(res_t), Some(emb_t), Some(eq8)) = (
                state.batch_residuals.get_mut(ti * hcd..(ti + 1) * hcd),
                state.batch_ple_embs.get(ti * width..(ti + 1) * width),
                state.x_q8_1.get_mut(..x_bpr),
            ) {
                ple_block_step(
                    res_t,
                    &mut state.ple,
                    ple_w,
                    layer_buf,
                    geom,
                    &mut PleScratch {
                        emb: emb_t,
                        emb_q8_1: eq8,
                        key: &mut state.hc_xn,
                        query: &mut state.hc_up,
                        value: &mut state.mixed,
                        gated: &mut state.ple_gated,
                        normalized: &mut state.ple_norm,
                    },
                )?;
            }
        }
        if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_pb) {
            p.ple_block_ns += elapsed_u64_ns(st);
        }
    }

    // 1. Batched `hc_attn` read -> batched GDN / QSA mixer -> `hc_attn` write (zero per-layer heap allocs, `L195.C`).
    state.ensure_batch_capacity(nt, geom);
    let t_hc1 = profile.is_some().then(Instant::now);
    hc_read_batch_with_scratch(
        &state.batch_residuals,
        &layer.hc_attn,
        layer_buf,
        geom,
        nt,
        HcReadBatchBuffers {
            xn: &mut state.batch_hc_xn,
            lo: &mut state.batch_hc_lo,
            up: &mut state.batch_hc_up,
            mixed: &mut state.batch_mixed,
            inject: &mut state.batch_inject,
        },
        &mut state.batch_scratch,
    );
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_hc1) {
        p.hc_ns += elapsed_u64_ns(st);
    }

    match (&layer.mixer, layer.gdn_ordinal, layer.qsa_ordinal) {
        (LayerMixerLayout::Gdn(gdn_w), Some(g_ord), _) => {
            let t_g = profile.is_some().then(Instant::now);
            if let Some(gdn_st) = state.gdn_layers.get_mut(g_ord) {
                gdn_layer_batch(
                    super::num::sub(&state.batch_mixed, 0, nt * width),
                    super::ops_gdn::GdnStepCtx {
                        gdn: gdn_w,
                        layer_buf,
                        geom,
                    },
                    gdn_st,
                    &mut state.batch_scratch,
                    nt,
                    super::num::sub_mut(&mut state.batch_block_out, 0, nt * width),
                )?;
            }
            if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_g) {
                p.gdn_ns += elapsed_u64_ns(st);
            }
        }
        (LayerMixerLayout::Qsa(qsa_w), _, Some(q_ord)) => {
            let t_q = profile.is_some().then(Instant::now);
            if let Some(qsa_st) = state.qsa_layers.get_mut(q_ord) {
                qsa_layer_batch_inner(
                    super::num::sub(&state.batch_mixed, 0, nt * width),
                    span,
                    super::ops_qsa::QsaLayerCtx {
                        qsa: qsa_w,
                        layer_buf,
                        geom,
                        rope,
                    },
                    qsa_st,
                    &mut state.batch_scratch,
                    super::num::sub_mut(&mut state.batch_block_out, 0, nt * width),
                    false,
                )?;
            }
            if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_q) {
                p.qsa_ns += elapsed_u64_ns(st);
            }
        }
        _ => {}
    }

    let t_hc2 = profile.is_some().then(Instant::now);
    hc_write_batch(
        &mut state.batch_residuals,
        super::num::sub(&state.batch_block_out, 0, nt * width),
        super::num::sub(&state.batch_inject, 0, nt * streams),
        geom,
        nt,
    );

    // 2. Batched `hc_ffn` read -> batched MoE + shared expert -> `hc_ffn` write.
    hc_read_batch_with_scratch(
        &state.batch_residuals,
        &layer.hc_ffn,
        layer_buf,
        geom,
        nt,
        HcReadBatchBuffers {
            xn: &mut state.batch_hc_xn,
            lo: &mut state.batch_hc_lo,
            up: &mut state.batch_hc_up,
            mixed: &mut state.batch_mixed,
            inject: &mut state.batch_inject,
        },
        &mut state.batch_scratch,
    );
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_hc2) {
        p.hc_ns += elapsed_u64_ns(st);
    }

    moe_batch::moe_layer_batch(
        super::num::sub(&state.batch_mixed, 0, nt * width),
        moe_inp,
        &mut state.staging,
        &mut state.moe_batch_scratch,
        nt,
        super::num::sub_mut(&mut state.batch_block_out, 0, nt * width),
        profile.as_deref_mut(),
    )?;

    let t_hc3 = profile.is_some().then(Instant::now);
    hc_write_batch(
        &mut state.batch_residuals,
        super::num::sub(&state.batch_block_out, 0, nt * width),
        super::num::sub(&state.batch_inject, 0, nt * streams),
        geom,
        nt,
    );
    if let (Some(p), Some(st)) = (profile, t_hc3) {
        p.hc_ns += elapsed_u64_ns(st);
    }
    Ok(())
}
