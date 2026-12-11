//! Per-layer prefix (`AttnRes`, cross-pass controllers, attention, short-convs, router) and
//! inter-pass bank boundary command recording for [`super::InklingGpuRunner`] (`Track L200`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_ops::kernels::{
    inkling::{
        InklingCtrlApplyBindings, InklingKernelSet, InklingNopeAttnF32Bindings,
        InklingNopeAttnParams, InklingNopeAttnWhtBindings, InklingNopeAttnWhtParams,
        InklingSconvBindings, record_inkling_ctrl_apply, record_inkling_kv_append_f32,
        record_inkling_mix_states, record_inkling_nope_attn_f32, record_inkling_nope_attn_wht_kv4,
        record_inkling_qk_clip_scale, record_inkling_rmsnorm_rows,
        record_inkling_router_sigmoid_topk, record_inkling_sconv_step,
        record_inkling_sigmoid_gate_mul, record_inkling_wht_kv_pack,
    },
    wht_kv::{WHT_GPU_BLOCK_64, WhtKvPackBindings, WhtKvPackParams},
};
use gpu_compute::{Binding, CommandStream};

use super::{
    InklingGpuRunner,
    kv_state::{GpuConvSlot, GpuKvBank, GpuStepScratch, to_u32},
    record_moe::{
        TS_ATTN_OUT_END, TS_ATTN_OUT_START, TS_ATTN_PROJ_END, TS_ATTN_PROJ_START, TS_NOPE_ATTN_END,
        TS_NOPE_ATTN_START, conv_inv_scale, copy_vec, inv_sqrt, maybe_ts, record_linear,
    },
    weights::{
        GpuAttnInputNorms, GpuLoopController, GpuLoopControllerLayer, GpuPhysicalLayer,
        QuantKernelCache,
    },
};
use crate::{
    arch::inkling::InklingLoopConfig,
    modules::looped_core::kv_f32::{
        ONE_F32, ONE_USIZE, ZERO_F32, ZERO_USIZE, checked_mul, shape_err,
    },
};

pub(super) const MIX_CTRL_RMS_EPS: f32 = 1.0e-6;
const LOOP_CTRL_Q: usize = 0;
const LOOP_CTRL_K: usize = 1;
const LOOP_CTRL_V: usize = 2;
const LOOP_CTRL_FFN: usize = 3;
const LOOP_CTRL_COUNT: usize = 4;
const GLOBAL_ATTN_QUERIES: usize = 3;
pub(super) const SINGLE_QUERY: usize = 1;

#[derive(Debug, Clone, Copy)]
pub(super) struct VisitInfo {
    pub(super) slot: usize,
    pub(super) phys: usize,
    pub(super) pos: usize,
    pub(super) tau: f32,
}

pub(super) fn record_mix_with_cur(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    scratch: &GpuStepScratch,
    blocks_len: usize,
    (cur, queries, out): (&dyn Binding, &dyn Binding, &dyn Binding),
    (n_queries, h): (usize, usize),
    inv_sqrt_h: f32,
) -> Result<()> {
    for rev_i in ZERO_USIZE..blocks_len {
        let src_blk = blocks_len - ONE_USIZE - rev_i;
        copy_vec(
            stream,
            &scratch.blocks_norm,
            src_blk * h,
            &scratch.mix_in,
            rev_i * h,
            h,
        )?;
    }
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (cur, &scratch.dummy_f32, &scratch.mix_in),
        (ONE_USIZE, h),
        false,
        (ZERO_USIZE, blocks_len * h),
        MIX_CTRL_RMS_EPS,
    )?;
    record_inkling_mix_states(
        stream,
        ks.mix_states.as_ref(),
        (&scratch.mix_in, queries, out),
        (n_queries, blocks_len + ONE_USIZE, h),
        inv_sqrt_h,
    )
}

fn record_apply_ctrl(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    qk: &QuantKernelCache,
    scratch: &GpuStepScratch,
    ctrl: &GpuLoopController,
    (x, out): (&dyn Binding, &dyn Binding),
    (x_off, msg_idx, h): (usize, usize, usize),
) -> Result<()> {
    let msg_off = msg_idx * h;
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (x, &scratch.dummy_f32, &scratch.ctrl_gate_in),
        (ONE_USIZE, h),
        false,
        (x_off, ZERO_USIZE),
        MIX_CTRL_RMS_EPS,
    )?;
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (&scratch.messages, &scratch.dummy_f32, &scratch.ctrl_gate_in),
        (ONE_USIZE, h),
        false,
        (msg_off, h),
        MIX_CTRL_RMS_EPS,
    )?;
    record_linear(
        stream,
        ks,
        qk,
        &ctrl.down,
        &scratch.ctrl_gate_in,
        &scratch.ctrl_g,
    )?;
    record_linear(
        stream,
        ks,
        qk,
        &ctrl.gain,
        &scratch.ctrl_g,
        &scratch.ctrl_gain,
    )?;
    record_linear(
        stream,
        ks,
        qk,
        &ctrl.forget,
        &scratch.ctrl_g,
        &scratch.ctrl_forget,
    )?;
    record_inkling_ctrl_apply(
        stream,
        ks.ctrl_apply.as_ref(),
        &InklingCtrlApplyBindings {
            x,
            msg: &scratch.messages,
            gain: &scratch.ctrl_gain,
            forget: &scratch.ctrl_forget,
            out,
        },
        h,
        (x_off, msg_off, ZERO_USIZE),
    )
}

fn record_kv_append_and_attend(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    scratch: &GpuStepScratch,
    layer: &GpuPhysicalLayer,
    kv: &GpuKvBank,
    visit: VisitInfo,
    (d_rel, rel_extent, start_pos, inv_sqrt_d): (usize, usize, usize, f32),
) -> Result<()> {
    match kv {
        GpuKvBank::F32 { slots } => {
            let slot = slots
                .get(visit.slot)
                .ok_or_else(|| shape_err("gpu f32 kv slot OOB".to_owned()))?;
            let p = InklingNopeAttnParams {
                q_heads: to_u32(layer.q_heads, "q_heads")?,
                kv_heads: to_u32(layer.kv_heads, "kv_heads")?,
                head_dim: to_u32(layer.head_dim, "head_dim")?,
                d_rel: to_u32(d_rel, "d_rel")?,
                rel_extent: to_u32(rel_extent, "rel_extent")?,
                query_pos: to_u32(visit.pos, "query_pos")?,
                start_pos: to_u32(start_pos, "start_pos")?,
                kv_capacity: to_u32(slot.capacity, "kv_capacity")?,
                kv_base_elems: 0,
                inv_sqrt_d,
                pad0: 0,
                pad1: 0,
            };
            record_inkling_kv_append_f32(
                stream,
                ks.kv_append_f32.as_ref(),
                (&scratch.k_buf, &scratch.v_norm, &slot.k, &slot.v),
                &p,
            )?;
            record_inkling_nope_attn_f32(
                stream,
                ks.nope_attn_f32.as_ref(),
                &InklingNopeAttnF32Bindings {
                    q: &scratch.q_buf,
                    r: &scratch.rel_buf,
                    rel_bias: &layer.attn_rel_bias,
                    sinks: &scratch.sinks,
                    k_cache: &slot.k,
                    v_cache: &slot.v,
                    out_ctx: &scratch.ctx,
                },
                &p,
            )
        }
        GpuKvBank::WhtKv4 {
            slots,
            kernels_64,
            kernels_128,
            ..
        } => {
            let slot = slots
                .get(visit.slot)
                .ok_or_else(|| shape_err("gpu wht kv slot OOB".to_owned()))?;
            let wk = if slot.wht_block == WHT_GPU_BLOCK_64 {
                kernels_64.as_ref()
            } else {
                kernels_128.as_ref()
            }
            .ok_or_else(|| Error::Compute("missing compiled WHT-KV4 kernel set".to_owned()))?;
            let kv_dim = checked_mul(slot.kv_heads, slot.head_dim, "wht kv_dim")?;
            let ring_slot = visit.pos % slot.capacity;
            let base_word = checked_mul(ring_slot, slot.words_per_token, "wht base_word")?;
            let use_dc = slot.dc_mean.is_some();
            let k_pack_params = WhtKvPackParams {
                num_tokens: 1,
                row_dim: to_u32(kv_dim, "kv_dim")?,
                kv4_base_word_offset: to_u32(base_word, "base_word")?,
                kv4_words_per_token: to_u32(slot.words_per_token, "words_per_token")?,
                sketch_base_word_offset: 0,
                sketch_words_per_token: 0,
                cap_tokens: 0,
                dc_mean_dim: if use_dc { to_u32(kv_dim, "dc_dim")? } else { 0 },
            };
            let v_pack_params = WhtKvPackParams {
                dc_mean_dim: 0,
                ..k_pack_params
            };
            let dc_opt: Option<&dyn Binding> = slot.dc_mean.as_ref().map(|(_, t)| {
                let b: &dyn Binding = t;
                b
            });
            record_inkling_wht_kv_pack(
                stream,
                if use_dc {
                    wk.pack_dc.as_ref()
                } else {
                    wk.pack_plain.as_ref()
                },
                slot.wht_block,
                &WhtKvPackBindings {
                    in_f32: &scratch.k_buf,
                    out_kv4_words: &slot.k_words,
                    dc_mean: dc_opt,
                    out_sketch_words: None,
                    step_words: None,
                },
                &k_pack_params,
            )?;
            record_inkling_wht_kv_pack(
                stream,
                wk.pack_plain.as_ref(),
                slot.wht_block,
                &WhtKvPackBindings {
                    in_f32: &scratch.v_norm,
                    out_kv4_words: &slot.v_words,
                    dc_mean: None,
                    out_sketch_words: None,
                    step_words: None,
                },
                &v_pack_params,
            )?;
            let dc_binding: &dyn Binding = match dc_opt {
                Some(b) => b,
                None => &scratch.dummy_f32,
            };
            let ap = InklingNopeAttnWhtParams {
                q_heads: to_u32(layer.q_heads, "q_heads")?,
                kv_heads: to_u32(layer.kv_heads, "kv_heads")?,
                head_dim: to_u32(layer.head_dim, "head_dim")?,
                d_rel: to_u32(d_rel, "d_rel")?,
                rel_extent: to_u32(rel_extent, "rel_extent")?,
                query_pos: to_u32(visit.pos, "query_pos")?,
                start_pos: to_u32(start_pos, "start_pos")?,
                kv_capacity: to_u32(slot.capacity, "kv_capacity")?,
                kv_base_words: 0,
                words_per_head: to_u32(slot.words_per_head, "words_per_head")?,
                use_dc_mean: u32::from(use_dc),
                inv_sqrt_d,
            };
            record_inkling_nope_attn_wht_kv4(
                stream,
                wk.attend.as_ref(),
                &InklingNopeAttnWhtBindings {
                    q: &scratch.q_buf,
                    r: &scratch.rel_buf,
                    rel_bias: &layer.attn_rel_bias,
                    sinks: &scratch.sinks,
                    dc_mean: dc_binding,
                    k_kv4_words: &slot.k_words,
                    v_kv4_words: &slot.v_words,
                    out_ctx: &scratch.ctx,
                },
                &ap,
            )
        }
    }
}

fn record_attn_inputs(
    stream: &mut CommandStream,
    (ks, qk): (&InklingKernelSet, &QuantKernelCache),
    scratch: &GpuStepScratch,
    layer: &GpuPhysicalLayer,
    blocks_len: usize,
    loop_layer: Option<&GpuLoopControllerLayer>,
    (bank_len, h, eps, inv_sqrt_h): (usize, usize, f32, f32),
) -> Result<bool> {
    copy_vec(
        stream,
        &scratch.cur,
        ZERO_USIZE,
        &scratch.inp_sa,
        ZERO_USIZE,
        h,
    )?;
    if let Some(lw) = loop_layer {
        record_inkling_mix_states(
            stream,
            ks.mix_states.as_ref(),
            (&scratch.bank_norm, &lw.msg_query, &scratch.messages),
            (LOOP_CTRL_COUNT, bank_len, h),
            inv_sqrt_h,
        )?;
    }
    let shared_swa = layer.is_swa && loop_layer.is_none();
    match (&layer.attn_res_query, loop_layer) {
        (None, None) => {}
        (None, Some(lw)) => {
            let [cq, ck, cv, _] = &lw.ctrls;
            record_apply_ctrl(
                stream,
                ks,
                qk,
                scratch,
                cq,
                (&scratch.inp_sa, &scratch.attn_raw_q),
                (0, LOOP_CTRL_Q, h),
            )?;
            record_apply_ctrl(
                stream,
                ks,
                qk,
                scratch,
                ck,
                (&scratch.inp_sa, &scratch.attn_raw_k),
                (0, LOOP_CTRL_K, h),
            )?;
            record_apply_ctrl(
                stream,
                ks,
                qk,
                scratch,
                cv,
                (&scratch.inp_sa, &scratch.attn_raw_v),
                (0, LOOP_CTRL_V, h),
            )?;
        }
        (Some(query), opt_lw) => {
            let nq = if layer.is_swa {
                SINGLE_QUERY
            } else {
                GLOBAL_ATTN_QUERIES
            };
            record_mix_with_cur(
                stream,
                ks,
                scratch,
                blocks_len,
                (&scratch.inp_sa, query, &scratch.mix_out),
                (nq, h),
                inv_sqrt_h,
            )?;
            if let Some(lw) = opt_lw {
                let (ok, ov) = if layer.is_swa { (0, 0) } else { (h, 2 * h) };
                let [cq, ck, cv, _] = &lw.ctrls;
                record_apply_ctrl(
                    stream,
                    ks,
                    qk,
                    scratch,
                    cq,
                    (&scratch.mix_out, &scratch.attn_raw_q),
                    (0, LOOP_CTRL_Q, h),
                )?;
                record_apply_ctrl(
                    stream,
                    ks,
                    qk,
                    scratch,
                    ck,
                    (&scratch.mix_out, &scratch.attn_raw_k),
                    (ok, LOOP_CTRL_K, h),
                )?;
                record_apply_ctrl(
                    stream,
                    ks,
                    qk,
                    scratch,
                    cv,
                    (&scratch.mix_out, &scratch.attn_raw_v),
                    (ov, LOOP_CTRL_V, h),
                )?;
            }
        }
    }
    match &layer.attn_input_norms {
        GpuAttnInputNorms::Swa { attn_norm } if shared_swa => {
            let src: &dyn Binding = if layer.attn_res_query.is_some() {
                &scratch.mix_out
            } else {
                &scratch.inp_sa
            };
            record_inkling_rmsnorm_rows(
                stream,
                ks.rmsnorm_rows.as_ref(),
                (src, attn_norm, &scratch.attn_in_q),
                (ONE_USIZE, h),
                true,
                (0, 0),
                eps,
            )?;
        }
        GpuAttnInputNorms::Swa { attn_norm } => {
            for (src, dst) in [
                (&scratch.attn_raw_q, &scratch.attn_in_q),
                (&scratch.attn_raw_k, &scratch.attn_in_k),
                (&scratch.attn_raw_v, &scratch.attn_in_v),
            ] {
                record_inkling_rmsnorm_rows(
                    stream,
                    ks.rmsnorm_rows.as_ref(),
                    (src, attn_norm, dst),
                    (ONE_USIZE, h),
                    true,
                    (0, 0),
                    eps,
                )?;
            }
        }
        GpuAttnInputNorms::Global(gn) => {
            let (sq, sk, sv, oq, ok, ov): (
                &dyn Binding,
                &dyn Binding,
                &dyn Binding,
                usize,
                usize,
                usize,
            ) = if loop_layer.is_some() {
                (
                    &scratch.attn_raw_q,
                    &scratch.attn_raw_k,
                    &scratch.attn_raw_v,
                    0,
                    0,
                    0,
                )
            } else if layer.attn_res_query.is_some() {
                (
                    &scratch.mix_out,
                    &scratch.mix_out,
                    &scratch.mix_out,
                    0,
                    h,
                    2 * h,
                )
            } else {
                (&scratch.inp_sa, &scratch.inp_sa, &scratch.inp_sa, 0, 0, 0)
            };
            record_inkling_rmsnorm_rows(
                stream,
                ks.rmsnorm_rows.as_ref(),
                (sq, &gn.q_inp_norm, &scratch.attn_in_q),
                (ONE_USIZE, h),
                true,
                (oq, 0),
                eps,
            )?;
            record_inkling_rmsnorm_rows(
                stream,
                ks.rmsnorm_rows.as_ref(),
                (sk, &gn.k_inp_norm, &scratch.attn_in_k),
                (ONE_USIZE, h),
                true,
                (ok, 0),
                eps,
            )?;
            record_inkling_rmsnorm_rows(
                stream,
                ks.rmsnorm_rows.as_ref(),
                (sv, &gn.v_inp_norm, &scratch.attn_in_v),
                (ONE_USIZE, h),
                true,
                (ov, 0),
                eps,
            )?;
        }
    }
    Ok(shared_swa)
}

fn resolve_attn_start_pos(
    cfg: &InklingLoopConfig,
    layer: &GpuPhysicalLayer,
    visit: VisitInfo,
) -> Result<usize> {
    if layer.is_swa {
        let win = cfg
            .sliding_window_size
            .filter(|&w| w > ZERO_USIZE)
            .ok_or_else(|| {
                Error::Config(format!(
                    "local SWA physical layer {} requires sliding_window_size > 0",
                    visit.phys
                ))
            })?;
        Ok((visit.pos + ONE_USIZE).saturating_sub(win))
    } else {
        Ok(ZERO_USIZE)
    }
}

fn record_qkv_clip_and_vnorm(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    scratch: &GpuStepScratch,
    layer: &GpuPhysicalLayer,
    cfg: &InklingLoopConfig,
    (visit_tau, eps): (f32, f32),
) -> Result<()> {
    let qk_thr = match cfg.qk_l2_clip_threshold {
        Some(v) => v,
        None => ZERO_F32,
    };
    let rel_thr = match cfg.rel_l2_clip_threshold {
        Some(v) => v,
        None => ZERO_F32,
    };
    let qr_tau = if layer.is_swa { ONE_F32 } else { visit_tau };
    record_inkling_qk_clip_scale(
        stream,
        ks.qk_clip_scale.as_ref(),
        (&layer.attn_q_clip, &scratch.q_buf),
        (layer.q_heads, layer.head_dim),
        true,
        qk_thr,
        qr_tau,
    )?;
    record_inkling_qk_clip_scale(
        stream,
        ks.qk_clip_scale.as_ref(),
        (&scratch.dummy_f32, &scratch.k_buf),
        (layer.kv_heads, layer.head_dim),
        false,
        qk_thr,
        ONE_F32,
    )?;
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (&scratch.v_buf, &scratch.dummy_f32, &scratch.v_norm),
        (layer.kv_heads, layer.head_dim),
        false,
        (0, 0),
        eps,
    )?;
    record_inkling_qk_clip_scale(
        stream,
        ks.qk_clip_scale.as_ref(),
        (&layer.attn_rel_clip, &scratch.rel_buf),
        (layer.q_heads, cfg.d_rel),
        true,
        rel_thr,
        qr_tau,
    )
}

pub(super) fn record_layer_up_to_router(
    runner: &InklingGpuRunner,
    (stream, scratch, kv): (&mut CommandStream, &GpuStepScratch, &GpuKvBank),
    conv_slot: &mut GpuConvSlot,
    visit: VisitInfo,
    blocks_len: &mut usize,
    loop_layer: Option<&GpuLoopControllerLayer>,
    (bank_len, prof): (usize, bool),
) -> Result<()> {
    let cfg = runner.config();
    let ks = &runner.kernels;
    let qk = &runner.quant_kernels;
    let h = cfg.hidden_size;
    let eps = f64_to_f32_lossy(cfg.rms_norm_eps, MIX_CTRL_RMS_EPS);
    let inv_sqrt_h = inv_sqrt(h)?;
    let layer = runner
        .layers
        .get(visit.phys)
        .ok_or_else(|| shape_err("gpu physical layer OOB".to_owned()))?;

    // Keep total timestamps <= 512 (`48 * 8 + 2 = 386 <= MAX_AUTO_TIMESTAMPS`).
    maybe_ts(stream, prof, TS_ATTN_PROJ_START);
    let shared_swa = record_attn_inputs(
        stream,
        (ks, qk),
        scratch,
        layer,
        *blocks_len,
        loop_layer,
        (bank_len, h, eps, inv_sqrt_h),
    )?;

    let inp_q: &dyn Binding = &scratch.attn_in_q;
    let inp_k: &dyn Binding = if shared_swa {
        &scratch.attn_in_q
    } else {
        &scratch.attn_in_k
    };
    let inp_v: &dyn Binding = if shared_swa {
        &scratch.attn_in_q
    } else {
        &scratch.attn_in_v
    };

    record_linear(stream, ks, qk, &layer.wq, inp_q, &scratch.q_buf)?;
    record_linear(stream, ks, qk, &layer.wk, inp_k, &scratch.k_raw)?;
    record_linear(stream, ks, qk, &layer.wv, inp_v, &scratch.v_raw)?;
    record_linear(stream, ks, qk, &layer.attn_rel, inp_q, &scratch.rel_buf)?;
    record_linear(
        stream,
        ks,
        qk,
        &layer.wqkv_gate,
        inp_q,
        &scratch.gate_logits,
    )?;
    record_linear(stream, ks, qk, &layer.attn_sink_proj, inp_q, &scratch.sinks)?;
    let has_dyn = match &layer.attn_input_norms {
        GpuAttnInputNorms::Swa { .. } => false,
        GpuAttnInputNorms::Global(gn) => {
            record_linear(stream, ks, qk, &gn.k_conv_proj, inp_k, &scratch.k_dyn)?;
            record_linear(stream, ks, qk, &gn.v_conv_proj, inp_v, &scratch.v_dyn)?;
            true
        }
    };

    let kv_dim = checked_mul(layer.kv_heads, layer.head_dim, "kv_dim")?;
    let n_conv = cfg.sconv_kernel_size;
    let kv_scale = conv_inv_scale(n_conv, has_dyn)?;
    let dyn_hd = if has_dyn { layer.head_dim } else { ZERO_USIZE };
    record_inkling_sconv_step(
        stream,
        ks.sconv_step.as_ref(),
        &InklingSconvBindings {
            cur: &scratch.k_raw,
            static_weight: &layer.attn_k_conv,
            dyn_taps: if has_dyn {
                &scratch.k_dyn
            } else {
                &scratch.dummy_f32
            },
            residual: &scratch.dummy_f32,
            out: &scratch.k_buf,
            ring: &conv_slot.key.buffer,
        },
        (kv_dim, n_conv, conv_slot.key.write_slot),
        dyn_hd,
        false,
        kv_scale,
    )?;
    record_inkling_sconv_step(
        stream,
        ks.sconv_step.as_ref(),
        &InklingSconvBindings {
            cur: &scratch.v_raw,
            static_weight: &layer.attn_v_conv,
            dyn_taps: if has_dyn {
                &scratch.v_dyn
            } else {
                &scratch.dummy_f32
            },
            residual: &scratch.dummy_f32,
            out: &scratch.v_buf,
            ring: &conv_slot.value.buffer,
        },
        (kv_dim, n_conv, conv_slot.value.write_slot),
        dyn_hd,
        false,
        kv_scale,
    )?;
    conv_slot.key.advance();
    conv_slot.value.advance();

    record_qkv_clip_and_vnorm(stream, ks, scratch, layer, cfg, (visit.tau, eps))?;
    maybe_ts(stream, prof, TS_ATTN_PROJ_END);

    maybe_ts(stream, prof, TS_NOPE_ATTN_START);
    let start_pos = resolve_attn_start_pos(cfg, layer, visit)?;
    record_kv_append_and_attend(
        stream,
        ks,
        scratch,
        layer,
        kv,
        visit,
        (
            cfg.d_rel,
            cfg.rel_extent,
            start_pos,
            inv_sqrt(layer.head_dim)?,
        ),
    )?;
    maybe_ts(stream, prof, TS_NOPE_ATTN_END);

    maybe_ts(stream, prof, TS_ATTN_OUT_START);
    record_attn_out_and_router(
        runner,
        (stream, scratch, layer),
        conv_slot,
        visit,
        blocks_len,
        loop_layer,
        (h, n_conv, eps, inv_sqrt_h),
    )?;
    maybe_ts(stream, prof, TS_ATTN_OUT_END);
    Ok(())
}

fn record_attn_out_and_router(
    runner: &InklingGpuRunner,
    (stream, scratch, layer): (&mut CommandStream, &GpuStepScratch, &GpuPhysicalLayer),
    conv_slot: &mut GpuConvSlot,
    visit: VisitInfo,
    blocks_len: &mut usize,
    loop_layer: Option<&GpuLoopControllerLayer>,
    (h, n_conv, eps, inv_sqrt_h): (usize, usize, f32, f32),
) -> Result<()> {
    let cfg = runner.config();
    let ks = &runner.kernels;
    let qk = &runner.quant_kernels;
    let q_dim = checked_mul(layer.q_heads, layer.head_dim, "q_dim")?;
    record_inkling_sigmoid_gate_mul(
        stream,
        ks.sigmoid_gate_mul.as_ref(),
        (&scratch.gate_logits, &scratch.ctx),
        q_dim,
    )?;
    record_linear(stream, ks, qk, &layer.wo, &scratch.ctx, &scratch.wo_out)?;
    let push_block = visit.phys.is_multiple_of(cfg.attn_res.layers_per_block);
    let post_scale = conv_inv_scale(n_conv, false)?;
    record_inkling_sconv_step(
        stream,
        ks.sconv_step.as_ref(),
        &InklingSconvBindings {
            cur: &scratch.wo_out,
            static_weight: &layer.attn_post_conv,
            dyn_taps: &scratch.dummy_f32,
            residual: if push_block {
                &scratch.dummy_f32
            } else {
                &scratch.inp_sa
            },
            out: &scratch.after_attn,
            ring: &conv_slot.attn_post.buffer,
        },
        (h, n_conv, conv_slot.attn_post.write_slot),
        ZERO_USIZE,
        !push_block,
        post_scale,
    )?;
    conv_slot.attn_post.advance();
    if push_block {
        record_inkling_rmsnorm_rows(
            stream,
            ks.rmsnorm_rows.as_ref(),
            (&scratch.inp_sa, &scratch.dummy_f32, &scratch.blocks_norm),
            (ONE_USIZE, h),
            false,
            (ZERO_USIZE, (*blocks_len) * h),
            MIX_CTRL_RMS_EPS,
        )?;
        *blocks_len += ONE_USIZE;
    }

    record_mix_with_cur(
        stream,
        ks,
        scratch,
        *blocks_len,
        (
            &scratch.after_attn,
            &layer.ffn_res_query,
            &scratch.ffn_mixed,
        ),
        (SINGLE_QUERY, h),
        inv_sqrt_h,
    )?;
    let ffn_norm_in: &dyn Binding = if let Some(lw) = loop_layer {
        let ctrl_ffn = lw
            .ctrls
            .get(LOOP_CTRL_FFN)
            .ok_or_else(|| shape_err("ffn ctrl OOB".to_owned()))?;
        record_apply_ctrl(
            stream,
            ks,
            qk,
            scratch,
            ctrl_ffn,
            (&scratch.ffn_mixed, &scratch.ffn_ctrl_out),
            (0, LOOP_CTRL_FFN, h),
        )?;
        &scratch.ffn_ctrl_out
    } else {
        &scratch.ffn_mixed
    };
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (ffn_norm_in, &layer.ffn_norm, &scratch.ffn_normed),
        (ONE_USIZE, h),
        true,
        (0, 0),
        eps,
    )?;

    record_linear(
        stream,
        ks,
        qk,
        &layer.ffn_gate_inp,
        &scratch.ffn_normed,
        &scratch.router_logits,
    )?;
    record_inkling_router_sigmoid_topk(
        stream,
        ks.router_sigmoid_topk.as_ref(),
        (
            &scratch.router_logits,
            &layer.exp_probs_b,
            &scratch.router_weights,
            &scratch.router_indices,
        ),
        (cfg.n_routed_experts, cfg.num_experts_per_tok),
        cfg.route_scale,
    )?;
    Ok(())
}

pub(super) fn record_pass_boundary(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    scratch: &GpuStepScratch,
    prelude_blocks_len: usize,
    blocks_len: &mut usize,
    h: usize,
) -> Result<usize> {
    let bank_start = prelude_blocks_len + ONE_USIZE;
    if bank_start > *blocks_len {
        return Err(shape_err(format!(
            "loop bank_start {bank_start} > blocks_len {}",
            *blocks_len
        )));
    }
    let bank_blocks = *blocks_len - bank_start;
    for rev_i in ZERO_USIZE..bank_blocks {
        let src_blk = *blocks_len - ONE_USIZE - rev_i;
        copy_vec(
            stream,
            &scratch.blocks_norm,
            src_blk * h,
            &scratch.bank_norm,
            rev_i * h,
            h,
        )?;
    }
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (&scratch.cur, &scratch.dummy_f32, &scratch.bank_norm),
        (ONE_USIZE, h),
        false,
        (ZERO_USIZE, bank_blocks * h),
        MIX_CTRL_RMS_EPS,
    )?;
    copy_vec(stream, &scratch.prelude, 0, &scratch.cur, 0, h)?;
    if prelude_blocks_len > ZERO_USIZE {
        copy_vec(
            stream,
            &scratch.prelude_blocks_norm,
            0,
            &scratch.blocks_norm,
            0,
            prelude_blocks_len * h,
        )?;
    }
    *blocks_len = prelude_blocks_len;
    Ok(bank_blocks + ONE_USIZE)
}
