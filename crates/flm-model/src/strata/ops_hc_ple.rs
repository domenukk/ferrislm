//! Hyper-Connection (`hc_read`/`hc_write`) and Per-Layer Embedding (`ple_block`) ops (`L189.A`, `L191.C`).

use flm_common::{Result, parallel_scoped::scoped_chunks_mut};
use flm_quant::{
    convert::f16_bits_to_f32,
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        HcUpMixSpec, STRATA_TYPE_BF16, STRATA_TYPE_F16, StrataMatvecJob, StrataSharedInput,
        gemv_bf16_act, gemv_bf16_hc_up_mix, hc_mix_streams, matvec_multi_parallel,
        matvec_multi_parallel_with_epilogue, quantize_row_bf16, strata_gemm_worker_count,
        strata_worker_count,
    },
};
use wide::f32x8;

use super::{
    config::StrataGeometry,
    layout::{HcTensorGroup, LayerBytes, PleTensorGroup},
    num::{f64_to_f32, sub, sub_mut, usize_to_f32, usize_to_f64},
    ple::PLE_TOKEN_NULL,
};

/// Bytes per `f32` scalar (`4`).
const F32_BYTES: usize = 4;
/// Bytes per `f16` scalar (`2`).
const F16_BYTES: usize = 2;
/// Signed-square-root clamp floor in `ple_block` (`1e-6`, upstream `ple.cu` L125).
const PLE_GATE_ABS_FLOOR: f32 = 1.0e-6;
/// Neutral threshold separating positive/negative signs (`0.0`).
const ZERO_F32: f32 = 0.0;
/// Centered residual write-gate factor (`2.0 * sigmoid(inject / hc) = 1.0` at zero).
const HC_WRITE_GATE_SCALE: f32 = 2.0;
/// Lanes per `f32x8` SIMD vector (`8`).
const SIMD_LANES: usize = 8;
/// Bytes per `f32x8` weight chunk (`32`).
const SIMD_F32_BYTES: usize = 32;
/// Minimum total residual floats (`65_536` = `256 KiB`) before parallelizing `hc_write_batch`.
const MIN_PARALLEL_HC_FLOATS: usize = 65_536;
/// Stack `BF16` staging ceiling for wide-core sequential `hc.up` (`1024` floats = `2 KiB`).
const MAX_STACK_HC_LOW_RANK: usize = 1024;
/// Worker threshold above which sequential linear `hc.up` (`[streams * width, lr]`) + L2-hot
/// `hc_mix_streams` outperforms cross-stream `gemv_bf16_hc_up_mix` on multi-CCD DDR5 hosts.
const WIDE_CORE_LINEAR_HC_UP_MIN_WORKERS: usize = 16;

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Weighted `RMSNorm` matching `ggml_compute_forward_rms_norm_f32` (`f32` square, `f64` sum).
#[inline]
pub fn rms_norm_weighted_le(x: &[f32], w_bytes: &[u8], eps: f32, out: &mut [f32]) {
    let len = x.len();
    let mut sum_sq = 0.0f64;
    for &val in x {
        let sq = val * val;
        sum_sq += f64::from(sq);
    }
    let mean = f64_to_f32(sum_sq / usize_to_f64(len));
    let inv_rms = 1.0 / (mean + eps).sqrt();
    let inv_v = f32x8::splat(inv_rms);
    let (x_vecs, x_rem) = x.as_chunks::<SIMD_LANES>();
    let (w_vecs, w_rem) = w_bytes.as_chunks::<SIMD_F32_BYTES>();
    let (o_vecs, o_rem) = out.as_chunks_mut::<SIMD_LANES>();
    for ((ov, &xv), w_raw) in o_vecs.iter_mut().zip(x_vecs.iter()).zip(w_vecs.iter()) {
        let raw_words: [u32; SIMD_LANES] = bytemuck::cast(*w_raw);
        let weights: [f32; SIMD_LANES] = raw_words.map(|u| f32::from_bits(u32::from_le(u)));
        *ov = (f32x8::new(xv) * inv_v * f32x8::new(weights)).to_array();
    }
    let (w_quads, _) = w_rem.as_chunks::<F32_BYTES>();
    for ((dst, &xv), wq) in o_rem.iter_mut().zip(x_rem.iter()).zip(w_quads.iter()) {
        *dst = xv * inv_rms * f32::from_le_bytes(*wq);
    }
}

/// In-place weighted `RMSNorm` over a contiguous `f32` vector with little-endian `f32` weights.
#[inline]
pub fn rms_norm_weighted_inplace_le(x: &mut [f32], w_bytes: &[u8], eps: f32) {
    let len = x.len();
    let mut sum_sq = 0.0f64;
    for &val in x.iter() {
        let sq = val * val;
        sum_sq += f64::from(sq);
    }
    let mean = f64_to_f32(sum_sq / usize_to_f64(len));
    let inv_rms = 1.0 / (mean + eps).sqrt();
    let inv_v = f32x8::splat(inv_rms);
    let (x_vecs, x_rem) = x.as_chunks_mut::<SIMD_LANES>();
    let (w_vecs, w_rem) = w_bytes.as_chunks::<SIMD_F32_BYTES>();
    for (xv, w_raw) in x_vecs.iter_mut().zip(w_vecs.iter()) {
        let raw_words: [u32; SIMD_LANES] = bytemuck::cast(*w_raw);
        let weights: [f32; SIMD_LANES] = raw_words.map(|u| f32::from_bits(u32::from_le(u)));
        *xv = (f32x8::new(*xv) * inv_v * f32x8::new(weights)).to_array();
    }
    let (w_quads, _) = w_rem.as_chunks::<F32_BYTES>();
    for (xv, wq) in x_rem.iter_mut().zip(w_quads.iter()) {
        *xv = *xv * inv_rms * f32::from_le_bytes(*wq);
    }
}

/// Per-stream grouped `RMSNorm` over `[hc, n_embd]` (`ple.cu::gnorm_kernel`).
#[inline]
pub fn grouped_rms_norm_le(
    x: &[f32],
    w_bytes: &[u8],
    hc: usize,
    n_embd: usize,
    eps: f32,
    out: &mut [f32],
) {
    let wb_stride = n_embd * F32_BYTES;
    for ((x_c, w_c), dst_c) in x
        .chunks_exact(n_embd)
        .zip(w_bytes.chunks_exact(wb_stride))
        .zip(out.chunks_exact_mut(n_embd))
        .take(hc)
    {
        rms_norm_weighted_le(x_c, w_c, eps, dst_c);
    }
}

/// Pre-allocated scratch slices for [`hc_read`].
#[derive(Debug)]
pub struct HcScratch<'a> {
    /// `[hc * n_embd]` per-stream normalized residual.
    pub xn: &'a mut [f32],
    /// `[hc_low_rank]` `SiLU` bottleneck activations.
    pub lo: &'a mut [f32],
    /// `[hc * n_embd]` pre-sigmoid gate logits.
    pub up: &'a mut [f32],
}

/// Hyper-connection read (`gr_read` / `build_hc_mix`, upstream `gr.hpp` L81-114, fused `L196.C`).
///
/// Executes in two parallel barriers instead of four (`-193` barriers/tok on 48-layer `Strata`):
/// 1. Converts `xn` (`[hc * H]`) once to `BF16` (`20 KiB`, L1D-resident) and dispatches `hc.down`
///    (`+ hc.inject` when present) in one work-stealing call with inline `SiLU(lo / hc)`.
/// 2. Converts `lo` (`[hc_lr]`, `640 B`) once to `BF16` and fuses `hc.up` row dots directly into
///    per-stream sigmoid mixing with zero `up_buf` writes or reads.
pub fn hc_read(
    residual: &[f32],
    hc: &HcTensorGroup,
    region_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    scratch: &mut HcScratch<'_>,
    mixed: &mut [f32],
    inject_out: Option<&mut [f32]>,
) {
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    let inv_hc = 1.0 / usize_to_f32(streams);

    let xn_buf = sub_mut(scratch.xn, 0, hcd);
    let lo_buf = sub_mut(scratch.lo, 0, lr);
    // Reuse pre-allocated `scratch.up` (`hcd` `f32`s = `2 * hcd` `u16`s) as zero-alloc `BF16`
    // activation staging (`hc.up` output itself stays purely in SIMD registers).
    let bf16_arena: &mut [u16] = bytemuck::cast_slice_mut(sub_mut(scratch.up, 0, hcd));
    let mix_dst = sub_mut(mixed, 0, width);

    grouped_rms_norm_le(
        residual,
        hc.norm.slice(region_buf),
        streams,
        width,
        geom.rms_eps,
        xn_buf,
    );

    let xn_bf16 = sub_mut(bf16_arena, 0, hcd);
    quantize_row_bf16(xn_buf, xn_bf16);
    let shared_xn = StrataSharedInput {
        in_cols: hcd,
        x_f32: xn_buf,
        x_bf16: Some(xn_bf16),
        x_q8_1: None,
    };
    let down_epilogue = |job_idx: usize, _r0: usize, tile: &mut [f32]| {
        if job_idx == 0 {
            for val in tile.iter_mut() {
                *val = silu_f32(*val * inv_hc);
            }
        }
    };

    let proj_res = if let (Some(inj_span), Some(inj_dst)) = (hc.inject, inject_out) {
        let mut jobs = [
            StrataMatvecJob {
                ggml_type: hc.down.ggml_type,
                weights: hc.down.slice(region_buf),
                out_rows: lr,
                out: lo_buf,
            },
            StrataMatvecJob {
                ggml_type: inj_span.ggml_type,
                weights: inj_span.slice(region_buf),
                out_rows: streams,
                out: sub_mut(inj_dst, 0, streams),
            },
        ];
        matvec_multi_parallel_with_epilogue(shared_xn, &mut jobs, down_epilogue)
    } else {
        let mut jobs = [StrataMatvecJob {
            ggml_type: hc.down.ggml_type,
            weights: hc.down.slice(region_buf),
            out_rows: lr,
            out: lo_buf,
        }];
        matvec_multi_parallel_with_epilogue(shared_xn, &mut jobs, down_epilogue)
    };
    if let Err(err) = proj_res {
        tracing::warn!(error = %err, "unexpected hc_read down/inject dispatch failure");
        mix_dst.fill(0.0);
        return;
    }

    if strata_worker_count() > WIDE_CORE_LINEAR_HC_UP_MIN_WORKERS && lr <= MAX_STACK_HC_LOW_RANK {
        let mut lo_stack = [0u16; MAX_STACK_HC_LOW_RANK];
        let lo_bf16 = sub_mut(&mut lo_stack, 0, lr);
        quantize_row_bf16(lo_buf, lo_bf16);
        let up_buf = sub_mut(scratch.up, 0, hcd);
        gemv_bf16_act(hc.up.slice(region_buf), lr, hcd, lo_bf16, up_buf);
        hc_mix_streams(xn_buf, up_buf, streams, width, inv_hc, mix_dst);
    } else {
        let lo_bf16 = sub_mut(bf16_arena, 0, lr);
        quantize_row_bf16(lo_buf, lo_bf16);
        gemv_bf16_hc_up_mix(
            HcUpMixSpec {
                up_weights: hc.up.slice(region_buf),
                xn: xn_buf,
                lo_bf16,
                streams,
                width,
                low_rank: lr,
                inv_hc,
            },
            mix_dst,
        );
    }
}

/// Hyper-connection residual combine (`R[c, d] += block_out[d] * 2 * sigmoid(inject[c] / hc)`).
#[inline]
pub fn hc_write(residual: &mut [f32], block_out: &[f32], inject: &[f32], geom: &StrataGeometry) {
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let inv_hc = 1.0 / usize_to_f32(streams);
    let bo_slice = sub(block_out, 0, width);
    let (bo_vecs, bo_rem) = bo_slice.as_chunks::<SIMD_LANES>();
    for (dst_c, &inj_c) in residual
        .chunks_exact_mut(width)
        .zip(inject.iter())
        .take(streams)
    {
        let wc = HC_WRITE_GATE_SCALE * sigmoid_f32(inj_c * inv_hc);
        let wc_v = f32x8::splat(wc);
        let (r_vecs, r_rem) = dst_c.as_chunks_mut::<SIMD_LANES>();
        for (rv, &bv) in r_vecs.iter_mut().zip(bo_vecs.iter()) {
            *rv = f32x8::new(bv).mul_add(wc_v, f32x8::new(*rv)).to_array();
        }
        for (r_val, &bo) in r_rem.iter_mut().zip(bo_rem.iter()) {
            *r_val = bo.mul_add(wc, *r_val);
        }
    }
}

/// Batched Hyper-Connection residual combine across `nt` tokens (`L195.C`).
pub(crate) fn hc_write_batch(
    residuals: &mut [f32],
    block_all: &[f32],
    inject_all: &[f32],
    geom: &StrataGeometry,
    nt: usize,
) {
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let workers = strata_gemm_worker_count(nt);
    if nt >= 8 && workers > 1 && nt * hcd >= MIN_PARALLEL_HC_FLOATS {
        let tok_chunk = nt.div_ceil(workers).max(1);
        let res_sub = sub_mut(residuals, 0, nt * hcd);
        scoped_chunks_mut(res_sub, tok_chunk * hcd, |ci, r_chunk| {
            let t0 = ci * tok_chunk;
            for (lt, res_t) in r_chunk.chunks_exact_mut(hcd).enumerate() {
                let ti = t0 + lt;
                if let (Some(blk_t), Some(inj_t)) = (
                    block_all.get(ti * width..(ti + 1) * width),
                    inject_all.get(ti * streams..(ti + 1) * streams),
                ) {
                    hc_write(res_t, blk_t, inj_t, geom);
                }
            }
        });
    } else {
        for ((res_t, blk_t), inj_t) in residuals
            .chunks_exact_mut(hcd)
            .zip(block_all.chunks_exact(width))
            .zip(inject_all.chunks_exact(streams))
            .take(nt)
        {
            hc_write(res_t, blk_t, inj_t, geom);
        }
    }
}

/// Per-session state of the Per-Layer Embedding (`PLE`) n-gram window and dilated conv history.
#[derive(Debug, Clone)]
pub struct PleSessionState {
    /// Oldest-first predecessor token IDs (`len == ngram_size - 1 = 2`, initialized to `-1`).
    pub prev_tokens: Vec<i32>,
    /// Row-fastest normalized conv history (`hist[row + hist_rows * ch]`, len `hist_rows * hc_dim`).
    pub hist: Vec<f32>,
    /// Number of history rows per channel (`(conv_kernel - 1) * ngram_size = 9`).
    pub hist_rows: usize,
}

impl PleSessionState {
    /// Allocate zero-initialized PLE sequence state for `geom`.
    #[must_use]
    pub fn new(geom: &StrataGeometry) -> Self {
        let n_prev = geom.ple.ngram_size.saturating_sub(1);
        let hist_rows = geom.ple.hist_rows;
        Self {
            prev_tokens: vec![PLE_TOKEN_NULL; n_prev],
            hist: vec![0.0f32; hist_rows * geom.hc_dim()],
            hist_rows,
        }
    }

    /// Reset to a fresh sequence boundary.
    pub fn reset(&mut self) {
        self.prev_tokens.fill(PLE_TOKEN_NULL);
        self.hist.fill(0.0);
    }

    /// Shift `prev_tokens` left and record `token` as the most recent predecessor.
    #[inline]
    pub fn push_token(&mut self, token: i32) {
        if self.prev_tokens.is_empty() {
            return;
        }
        self.prev_tokens.rotate_left(1);
        if let Some(last) = self.prev_tokens.last_mut() {
            *last = token;
        }
    }
}

/// Pre-allocated scratch buffers for [`ple_block_step`].
#[derive(Debug)]
pub struct PleScratch<'a> {
    /// `[n_embd]` gathered 16-head PLE embedding.
    pub emb: &'a [f32],
    /// `[n_embd / 32]` quantized `emb` (when `ple_key` or `ple_value` is `Q8_0`/`Q4_0`).
    pub emb_q8_1: &'a mut [BlockQ8_1],
    /// `[hc_dim]` key buffer.
    pub key: &'a mut [f32],
    /// `[hc_dim]` query buffer.
    pub query: &'a mut [f32],
    /// `[n_embd]` value buffer.
    pub value: &'a mut [f32],
    /// `[hc_dim]` gated buffer.
    pub gated: &'a mut [f32],
    /// `[hc_dim]` normalized buffer (fed into dilated conv and appended to `state.hist`).
    pub normalized: &'a mut [f32],
}

#[inline]
fn read_conv_weight(kw_bytes: &[u8], kw_idx: usize, is_f16: bool) -> f32 {
    if is_f16 {
        let off = kw_idx * F16_BYTES;
        let pair: [u8; F16_BYTES] = match sub(kw_bytes, off, F16_BYTES) {
            &[b0, b1] => [b0, b1],
            _ => [0, 0],
        };
        f16_bits_to_f32(u16::from_le_bytes(pair))
    } else {
        let off = kw_idx * F32_BYTES;
        let quad: [u8; F32_BYTES] = match sub(kw_bytes, off, F32_BYTES) {
            &[b0, b1, b2, b3] => [b0, b1, b2, b3],
            _ => [0, 0, 0, 0],
        };
        f32::from_le_bytes(quad)
    }
}

/// Apply the single-token PLE residual update (`build_ple`, upstream `ple.cu`) in place (`L189.A`).
///
/// # Errors
/// Returns an error only if a quantized `ple_key`/`ple_value` tensor has an unsupported dtype.
pub fn ple_block_step(
    residual: &mut [f32],
    state: &mut PleSessionState,
    ple_w: &PleTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    sc: &mut PleScratch<'_>,
) -> Result<()> {
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let eps = geom.rms_eps;

    let need_q8 =
        ple_w.key.ggml_type != STRATA_TYPE_BF16 || ple_w.value.ggml_type != STRATA_TYPE_BF16;
    if need_q8 {
        quantize_row_q8_1(sc.emb, sc.emb_q8_1);
    }

    let key_buf = sub_mut(sc.key, 0, hcd);
    let qry_buf = sub_mut(sc.query, 0, hcd);
    let val_buf = sub_mut(sc.value, 0, width);
    let gate_buf = sub_mut(sc.gated, 0, hcd);
    let norm_buf = sub_mut(sc.normalized, 0, hcd);
    let res_buf = sub_mut(residual, 0, hcd);

    let ple_in = StrataSharedInput {
        in_cols: width,
        x_f32: sc.emb,
        x_bf16: None,
        x_q8_1: need_q8.then_some(&*sc.emb_q8_1),
    };
    let mut ple_jobs = [
        StrataMatvecJob {
            ggml_type: ple_w.key.ggml_type,
            weights: ple_w.key.slice(layer_buf),
            out_rows: hcd,
            out: key_buf,
        },
        StrataMatvecJob {
            ggml_type: ple_w.value.ggml_type,
            weights: ple_w.value.slice(layer_buf),
            out_rows: width,
            out: val_buf,
        },
    ];
    matvec_multi_parallel(ple_in, &mut ple_jobs)?;
    for (k_c, nw_c) in key_buf
        .chunks_exact_mut(width)
        .zip(
            ple_w
                .norm_key
                .slice(layer_buf)
                .chunks_exact(width * F32_BYTES),
        )
        .take(streams)
    {
        rms_norm_weighted_inplace_le(k_c, nw_c, eps);
    }

    grouped_rms_norm_le(
        res_buf,
        ple_w.norm_query.slice(layer_buf),
        streams,
        width,
        eps,
        qry_buf,
    );

    let inv_sqrt_h = 1.0 / usize_to_f32(width).sqrt();
    for ((k_c, q_c), g_c) in key_buf
        .chunks_exact(width)
        .zip(qry_buf.chunks_exact(width))
        .zip(gate_buf.chunks_exact_mut(width))
        .take(streams)
    {
        let mut dot = 0.0f64;
        for (&kv, &qv) in k_c.iter().zip(q_c.iter()) {
            dot += f64::from(kv * qv);
        }
        let s = f64_to_f32(dot) * inv_sqrt_h;
        let mag = s.abs().max(PLE_GATE_ABS_FLOOR).sqrt();
        let sgn = if s > ZERO_F32 {
            1.0f32
        } else if s < ZERO_F32 {
            -1.0f32
        } else {
            ZERO_F32
        };
        let gate_c = sigmoid_f32(sgn * mag);
        for (dst, &vv) in g_c.iter_mut().zip(val_buf.iter()) {
            *dst = vv * gate_c;
        }
    }

    grouped_rms_norm_le(
        gate_buf,
        ple_w.norm_conv.slice(layer_buf),
        streams,
        width,
        eps,
        norm_buf,
    );

    let kern = geom.ple.conv_kernel;
    let dil = geom.ple.ngram_size;
    let nhist = state.hist_rows;
    let kw_bytes = ple_w.conv1d.slice(layer_buf);
    let is_f16 = ple_w.conv1d.ggml_type == STRATA_TYPE_F16;

    for (ch, (((col_hist, &norm_ch), &gate_ch), res_ch)) in state
        .hist
        .chunks_exact_mut(nhist)
        .zip(norm_buf.iter())
        .zip(gate_buf.iter())
        .zip(res_buf.iter_mut())
        .enumerate()
        .take(hcd)
    {
        let mut acc = 0.0f32;
        for tap in 0..kern {
            let row = nhist - (kern - 1 - tap) * dil;
            let sample = col_hist.get(row).copied().unwrap_or(norm_ch);
            let w_val = read_conv_weight(kw_bytes, tap + kern * ch, is_f16);
            acc = w_val.mul_add(sample, acc);
        }
        *res_ch += gate_ch + silu_f32(acc);
        col_hist.rotate_left(1);
        if let Some(last) = col_hist.last_mut() {
            *last = norm_ch;
        }
    }

    Ok(())
}
