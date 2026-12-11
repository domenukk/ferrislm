//! Multi-target `LoRA` forward/backward tape dispatchers across `GQA`, `MLA`, `KDA`, and `MoE`
//! layers (`L172.D.2`, `Wave 3D`, `L179.D`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use flm_common::LayerIdx;
use flm_ops::kernels::{
    backward::{
        ChunkedCrossEntropySpec, GqaBackwardGrads, LoraBackwardSpec, RopeBackwardSpec,
        TransposedQmm4BitSpec, attention_gqa_backward_cpu, attention_gqa_backward_gpu,
        attention_gqa_forward_causal_cpu, chunked_cross_entropy_backward_cpu,
        chunked_cross_entropy_backward_gpu, lora_backward_cpu, lora_backward_gpu, lora_forward_cpu,
        qmm_transposed_4bit_cpu, qmm_transposed_4bit_gpu, qmv_transposed_4bit_cpu,
        qmv_transposed_4bit_gpu, rmsnorm_backward_cpu, rmsnorm_backward_gpu, rope_backward_gpu,
        swiglu_backward_gpu,
    },
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{ROTARY_DIM, RopeLayout},
};
use flm_quant::GROUP_SIZE;

use super::{
    ALL_LORA_PROJECTION_TARGETS, BackwardBackend, DEFAULT_LOSS_CHUNK_TOKENS, LoraProjectionTarget,
    MultiTargetLayerWeights, MultiTargetLoraConfig, NUM_LORA_PROJECTION_TARGETS,
    arch::{KdaLayerParams, LoraAttentionVariant, LoraFfnVariant, MoeLayerParams},
    variants::{
        AttentionFwdCache, FfnFwdCache, backward_attention_variant, backward_ffn_variant,
        forward_attention_variant, forward_ffn_variant, record_layer_variant_tape_ops,
    },
};
use crate::{
    dataset::SFT_IGNORE_INDEX,
    forward::SequenceMaskPlan,
    ops::{LoraRef, Op, SavedTensorId},
    tape::{BackwardExecutionReport, Tape},
    trainer::{
        FrozenLinear4Bit, GpuLoraTrainer, LoraAdapterGradients, TinyCpuTrainer, TinyLayerWeights,
        TrainableLoraAdapter, apply_rope_interleaved_token, deterministic_val,
        gpu_resident::{GpuFrozenLinear4Bit, GpuLoraDeviceState},
        usize_to_f32_bounded,
    },
};

const TINY_TRAINER_ROPE_THETA: f32 = 6_000_000.0;
const CROSS_ENTROPY_MIN_PROB: f32 = 1.0e-12;
const MAX_DENSE_CE_ELEMENTS: usize = 4_194_304;
const SEED_LAYER_STRIDE: u64 = 10_000;
const SEED_ROUTER_LORA_OFFSET: u64 = 90;
const SEED_NORM_SCALE: f32 = 0.05;
const SEED_PROJ_SCALE: f32 = 0.12;
const SEED_LORA_SCALE: f32 = 0.08;
const GPU_EMBED_INIT_SCALE: f32 = 0.20;
const GPU_LM_HEAD_INIT_SCALE: f32 = 0.18;
const ERR_SEQ_MISMATCH: &str = "tokens, labels, and mask_plan position_ids/segment_ids/valid_tokens must be non-empty and consistent";
const ERR_TOKEN_OOB: &str = "input token_id out of vocabulary bounds";
const ERR_LABEL_OOB: &str = "target label out of vocabulary bounds";
const ERR_LORA_SLOT_OOB: &str = "LoRA adapter or gradient slot out of bounds";
const ERR_NONFINITE_LOSS: &str = "non-finite CPU forward loss on tape";

pub(super) type LoraState<'a> = (&'a [TrainableLoraAdapter], &'a mut [LoraAdapterGradients]);

pub(super) fn add_assign(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32, h: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    for (xt, nt) in x.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
        rmsnorm_cpu(xt, w, eps, nt);
    }
    out
}

const fn lora_spec(a: &TrainableLoraAdapter, batch: usize) -> LoraBackwardSpec {
    LoraBackwardSpec {
        batch,
        in_features: a.in_features,
        out_features: a.out_features,
        rank: a.lora_ref.rank,
        scale: a.lora_ref.scale,
    }
}

pub(super) fn fwd_linear_cpu(
    x: &[f32],
    n: usize,
    proj: &FrozenLinear4Bit,
    ad: Option<&TrainableLoraAdapter>,
) -> Result<Vec<f32>, String> {
    let (inf, outf) = (proj.in_features, proj.out_features);
    let mut out = vec![0.0_f32; n * outf];
    for (xt, ot) in x.chunks_exact(inf).zip(out.chunks_exact_mut(outf)) {
        proj.forward_token(xt, ot);
    }
    if let Some(a) = ad {
        let d = lora_forward_cpu(x, &a.lora_a, &a.lora_b, lora_spec(a, n))
            .map_err(|e| e.to_string())?;
        add_assign(&mut out, &d);
    }
    Ok(out)
}

pub(super) fn fwd_linear_with_backend(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    x: &[f32],
    n: usize,
    (proj, gpu_proj): (&FrozenLinear4Bit, Option<&GpuFrozenLinear4Bit>),
    (ad, slot): (Option<&TrainableLoraAdapter>, Option<usize>),
) -> Result<Vec<f32>, String> {
    if let (BackwardBackend::Gpu(dev), Some(res), Some(gp)) = (bk, resident, gpu_proj) {
        return res.forward_linear_resident(dev, x, n, gp, slot);
    }
    fwd_linear_cpu(x, n, proj, ad)
}

pub(super) fn bwd_linear(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    (inp, dy, batch_len): (&[f32], &[f32], usize),
    (proj, gpu_proj): (&FrozenLinear4Bit, Option<&GpuFrozenLinear4Bit>),
    slot: Option<usize>,
    (ads, grs): LoraState<'_>,
) -> Result<Vec<f32>, String> {
    if batch_len > 1
        && let (BackwardBackend::Gpu(dev), Some(res), Some(gp)) = (bk, resident, gpu_proj)
    {
        return res.backward_linear_resident(dev, (inp, dy, batch_len), gp, slot, grs);
    }
    let quant = &proj.quantized;
    let mut dx = if batch_len == 1 && quant.group_size == GROUP_SIZE {
        match bk {
            BackwardBackend::Cpu => qmv_transposed_4bit_cpu(
                dy,
                &quant.w_q,
                &quant.scales,
                &quant.biases,
                proj.out_features,
                proj.in_features,
            ),
            BackwardBackend::Gpu(dev) => qmv_transposed_4bit_gpu(
                dev,
                dy,
                &quant.w_q,
                &quant.scales,
                &quant.biases,
                proj.out_features,
                proj.in_features,
            ),
        }
    } else {
        let qs = TransposedQmm4BitSpec {
            batch: batch_len,
            out_features: proj.out_features,
            in_features: proj.in_features,
            group_size: quant.group_size,
        };
        match bk {
            BackwardBackend::Cpu => {
                qmm_transposed_4bit_cpu(dy, &quant.w_q, &quant.scales, &quant.biases, qs)
            }
            BackwardBackend::Gpu(dev) => {
                qmm_transposed_4bit_gpu(dev, dy, &quant.w_q, &quant.scales, &quant.biases, qs)
            }
        }
    }
    .map_err(|e| e.to_string())?;
    if let Some(slot_idx) = slot {
        let adapter = ads.get(slot_idx).ok_or(ERR_LORA_SLOT_OOB)?;
        let gr = grs.get_mut(slot_idx).ok_or(ERR_LORA_SLOT_OOB)?;
        let ls = lora_spec(adapter, batch_len);
        let lg = match bk {
            BackwardBackend::Cpu => {
                lora_backward_cpu(inp, &adapter.lora_a, &adapter.lora_b, dy, ls)
            }
            BackwardBackend::Gpu(dev) => {
                lora_backward_gpu(dev, inp, &adapter.lora_a, &adapter.lora_b, dy, ls)
            }
        }
        .map_err(|e| e.to_string())?;
        add_assign(&mut gr.d_lora_a, &lg.d_lora_a);
        add_assign(&mut gr.d_lora_b, &lg.d_lora_b);
        add_assign(&mut dx, &lg.dx);
    }
    Ok(dx)
}

fn rms_dx(
    bk: BackwardBackend<'_>,
    (inp, weight, dy): (&[f32], &[f32], &[f32]),
    (seq_len, hid, eps): (usize, usize, f32),
) -> Result<Vec<f32>, String> {
    let res = match bk {
        BackwardBackend::Cpu => rmsnorm_backward_cpu(inp, weight, dy, seq_len, hid, eps),
        BackwardBackend::Gpu(dev) => rmsnorm_backward_gpu(dev, inp, weight, dy, seq_len, hid, eps),
    };
    res.map(|(dx, _)| dx).map_err(|e| e.to_string())
}

fn checked_label(lbl: i32, vocab_size: usize) -> Result<Option<usize>, String> {
    if lbl == SFT_IGNORE_INDEX {
        return Ok(None);
    }
    let Ok(tgt) = usize::try_from(lbl) else {
        return Err(ERR_LABEL_OOB.to_owned());
    };
    if tgt >= vocab_size {
        return Err(ERR_LABEL_OOB.to_owned());
    }
    Ok(Some(tgt))
}

fn fallback_resident_chunked_head(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    normed: &[f32],
    lm_head: &FrozenLinear4Bit,
    labels: &[i32],
    (valid_end, active_tokens, h): (usize, usize, usize),
) -> Result<(f32, Vec<f32>), String> {
    let seq_len = labels.len();
    let v = lm_head.out_features.max(1);
    let inv_active = 1.0_f32 / usize_to_f32_bounded(active_tokens);
    let cap = DEFAULT_LOSS_CHUNK_TOKENS.max(1);
    let (mut d_norm, mut loss) = (vec![0.0_f32; seq_len * h], 0.0_f32);
    let gpu_lm = resident.map(|r| &r.lm_head);
    let mut empty_ads = [];
    let c_iter = normed.chunks(cap * h).zip(labels.chunks(cap));
    for (chunk_idx, ((nc, lc), dnc)) in c_iter.zip(d_norm.chunks_mut(cap * h)).enumerate() {
        let chunk_base = chunk_idx * cap;
        let mut dlog =
            fwd_linear_with_backend(bk, resident, nc, lc.len(), (lm_head, gpu_lm), (None, None))?;
        for (offset, (lrow, &lbl)) in dlog.chunks_exact_mut(v).zip(lc).enumerate() {
            if chunk_base + offset >= valid_end {
                lrow.fill(0.0);
                continue;
            }
            let Some(tgt) = checked_label(lbl, v)? else {
                lrow.fill(0.0);
                continue;
            };
            let max_l = lrow.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0_f32;
            for lg in lrow.iter_mut() {
                *lg = (*lg - max_l).exp();
                sum_e += *lg;
            }
            let e_t = lrow.get(tgt).copied().unwrap_or(0.0);
            loss += -(e_t / sum_e).max(CROSS_ENTROPY_MIN_PROB).ln() * inv_active;
            for (i, dl) in lrow.iter_mut().enumerate() {
                *dl = (*dl / sum_e - if i == tgt { 1.0_f32 } else { 0.0_f32 }) * inv_active;
            }
        }
        let dx_chunk = bwd_linear(
            bk,
            resident,
            (nc, &dlog, lc.len()),
            (lm_head, gpu_lm),
            None,
            (&[], &mut empty_ads),
        )?;
        dnc.copy_from_slice(&dx_chunk);
    }
    Ok((loss, d_norm))
}

pub(crate) fn chunked_head_loss_and_grad_masked(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    (cur_h, fnorm): (&[f32], &[f32]),
    lm_head: &FrozenLinear4Bit,
    labels: &[i32],
    valid_tokens: usize,
    eps: f32,
) -> Result<(f32, Vec<f32>), String> {
    let (seq_len, h) = (labels.len(), fnorm.len().max(1));
    let valid_end = valid_tokens.min(seq_len);
    let v = lm_head.out_features.max(1);
    let mut active_positions = Vec::with_capacity(seq_len);
    let mut active_targets = Vec::with_capacity(seq_len);
    for (pos, &lbl) in labels.iter().enumerate() {
        if let Some(tgt) = checked_label(lbl, v)?
            && pos < valid_end
        {
            let tgt_u32 = u32::try_from(tgt).map_err(|_err| ERR_LABEL_OOB.to_owned())?;
            active_positions.push(pos);
            active_targets.push(tgt_u32);
        }
    }
    if active_positions.is_empty() {
        return Ok((0.0, vec![0.0_f32; seq_len * h]));
    }
    let normed = rmsnorm_rows(cur_h, fnorm, eps, h);
    let (loss, d_norm) = if v.saturating_mul(h) <= MAX_DENSE_CE_ELEMENTS {
        let active_normed = gather_rows(&normed, h, &active_positions);
        let lm_head_f32 = lm_head.dequantize_f32();
        let ce_spec = ChunkedCrossEntropySpec {
            seq_len: active_positions.len(),
            hidden_dim: h,
            vocab_size: v,
            chunk_tokens: DEFAULT_LOSS_CHUNK_TOKENS.max(1),
        };
        let (ce_loss, d_active_normed, _d_lm_head) = match bk {
            BackwardBackend::Cpu => chunked_cross_entropy_backward_cpu(
                &active_normed,
                &lm_head_f32,
                &active_targets,
                ce_spec,
            ),
            BackwardBackend::Gpu(dev) => chunked_cross_entropy_backward_gpu(
                dev,
                &active_normed,
                &lm_head_f32,
                &active_targets,
                ce_spec,
            ),
        }
        .map_err(|e| e.to_string())?;
        let mut d_norm_full = vec![0.0_f32; seq_len * h];
        scatter_rows(&mut d_norm_full, &d_active_normed, h, &active_positions);
        (ce_loss, d_norm_full)
    } else {
        fallback_resident_chunked_head(
            bk,
            resident,
            &normed,
            lm_head,
            labels,
            (valid_end, active_positions.len(), h),
        )?
    };
    let dx = rms_dx(bk, (cur_h, fnorm, &d_norm), (seq_len, h, eps))?;
    Ok((loss, dx))
}

struct SinglePassLayerActs {
    xn1: Vec<f32>,
    attn_cache: AttentionFwdCache,
    hm: Vec<f32>,
    xn2: Vec<f32>,
    ffn_cache: FfnFwdCache,
    x_out: Vec<f32>,
}

pub(super) fn is_single_contiguous_segment(mask_plan: &SequenceMaskPlan, seq_len: usize) -> bool {
    if seq_len == 0 || mask_plan.valid_tokens != seq_len {
        return false;
    }
    let Some(&first_seg) = mask_plan.segment_ids.first() else {
        return false;
    };
    mask_plan.segment_ids.iter().all(|&s| s == first_seg)
}

pub(super) enum PackedSegmentPlan {
    ContiguousRuns(Vec<(usize, usize)>),
    Interleaved(BTreeMap<u32, Vec<usize>>),
}

pub(super) fn classify_valid_segments(
    mask_plan: &SequenceMaskPlan,
    seq_len: usize,
) -> PackedSegmentPlan {
    let valid = mask_plan
        .valid_tokens
        .min(seq_len)
        .min(mask_plan.segment_ids.len());
    let Some(valid_seg_ids) = mask_plan.segment_ids.get(..valid) else {
        return PackedSegmentPlan::ContiguousRuns(Vec::new());
    };
    if valid_seg_ids.is_empty() {
        return PackedSegmentPlan::ContiguousRuns(Vec::new());
    }
    let mut runs = Vec::new();
    let mut seen_run_ids = BTreeSet::new();
    let mut has_interleaved = false;
    let mut seg_start = 0_usize;
    for idx in 1..valid {
        if valid_seg_ids.get(idx) != valid_seg_ids.get(seg_start) {
            if let Some(&seg_id) = valid_seg_ids.get(seg_start)
                && !seen_run_ids.insert(seg_id)
            {
                has_interleaved = true;
            }
            runs.push((seg_start, idx));
            seg_start = idx;
        }
    }
    if let Some(&seg_id) = valid_seg_ids.get(seg_start)
        && !seen_run_ids.insert(seg_id)
    {
        has_interleaved = true;
    }
    runs.push((seg_start, valid));
    if !has_interleaved {
        return PackedSegmentPlan::ContiguousRuns(runs);
    }
    let mut by_segment: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, &seg_id) in valid_seg_ids.iter().enumerate() {
        by_segment.entry(seg_id).or_default().push(idx);
    }
    PackedSegmentPlan::Interleaved(by_segment)
}

pub(super) fn gather_rows(src: &[f32], row_dim: usize, indices: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(indices.len() * row_dim);
    for &idx in indices {
        if let Some(row) = src.get(idx * row_dim..(idx + 1) * row_dim) {
            out.extend_from_slice(row);
        }
    }
    out
}

pub(super) fn scatter_rows(dst: &mut [f32], src: &[f32], row_dim: usize, indices: &[usize]) {
    for (&idx, src_row) in indices.iter().zip(src.chunks_exact(row_dim)) {
        if let Some(dst_row) = dst.get_mut(idx * row_dim..(idx + 1) * row_dim) {
            dst_row.copy_from_slice(src_row);
        }
    }
}

pub(super) fn gqa_forward_masked(
    cfg: &MultiTargetLoraConfig,
    qr: &[f32],
    kr: &[f32],
    val: &[f32],
    mask_plan: &SequenceMaskPlan,
) -> Vec<f32> {
    let n = mask_plan.seq_len();
    if is_single_contiguous_segment(mask_plan, n) {
        return attention_gqa_forward_causal_cpu(qr, kr, val, cfg.gqa_spec(n));
    }
    let q_dim = cfg.num_q_heads * cfg.head_dim();
    let kv_dim = cfg.num_kv_heads * cfg.head_dim();
    let mut ao = vec![0.0_f32; n * q_dim];
    match classify_valid_segments(mask_plan, n) {
        PackedSegmentPlan::ContiguousRuns(runs) => {
            for (seg_start, seg_end) in runs {
                let span_tokens = seg_end - seg_start;
                let (Some(qr_s), Some(kr_s), Some(val_s), Some(ao_s)) = (
                    qr.get(seg_start * q_dim..seg_end * q_dim),
                    kr.get(seg_start * kv_dim..seg_end * kv_dim),
                    val.get(seg_start * kv_dim..seg_end * kv_dim),
                    ao.get_mut(seg_start * q_dim..seg_end * q_dim),
                ) else {
                    continue;
                };
                let seg_ao =
                    attention_gqa_forward_causal_cpu(qr_s, kr_s, val_s, cfg.gqa_spec(span_tokens));
                ao_s.copy_from_slice(&seg_ao);
            }
        }
        PackedSegmentPlan::Interleaved(by_segment) => {
            for indices in by_segment.values() {
                if indices.is_empty() {
                    continue;
                }
                let qr_g = gather_rows(qr, q_dim, indices);
                let kr_g = gather_rows(kr, kv_dim, indices);
                let val_g = gather_rows(val, kv_dim, indices);
                let seg_ao = attention_gqa_forward_causal_cpu(
                    &qr_g,
                    &kr_g,
                    &val_g,
                    cfg.gqa_spec(indices.len()),
                );
                scatter_rows(&mut ao, &seg_ao, q_dim, indices);
            }
        }
    }
    ao
}

pub(super) fn gqa_backward_masked(
    bk: BackwardBackend<'_>,
    cfg: &MultiTargetLoraConfig,
    (qr, kr, val, d_ao): (&[f32], &[f32], &[f32], &[f32]),
    mask_plan: &SequenceMaskPlan,
) -> Result<GqaBackwardGrads, String> {
    let seq_len = mask_plan.seq_len();
    if is_single_contiguous_segment(mask_plan, seq_len) {
        let gspec = cfg.gqa_spec(seq_len);
        return match bk {
            BackwardBackend::Cpu => attention_gqa_backward_cpu(qr, kr, val, d_ao, gspec),
            BackwardBackend::Gpu(dev) => attention_gqa_backward_gpu(dev, qr, kr, val, d_ao, gspec),
        }
        .map_err(|e| e.to_string());
    }
    let q_dim = cfg.num_q_heads * cfg.head_dim();
    let kv_dim = cfg.num_kv_heads * cfg.head_dim();
    let mut dq = vec![0.0_f32; seq_len * q_dim];
    let mut dk = vec![0.0_f32; seq_len * kv_dim];
    let mut dv = vec![0.0_f32; seq_len * kv_dim];
    match classify_valid_segments(mask_plan, seq_len) {
        PackedSegmentPlan::ContiguousRuns(runs) => {
            for (seg_start, seg_end) in runs {
                let span_tokens = seg_end - seg_start;
                let (Some(qr_s), Some(kr_s), Some(val_s), Some(dao_s)) = (
                    qr.get(seg_start * q_dim..seg_end * q_dim),
                    kr.get(seg_start * kv_dim..seg_end * kv_dim),
                    val.get(seg_start * kv_dim..seg_end * kv_dim),
                    d_ao.get(seg_start * q_dim..seg_end * q_dim),
                ) else {
                    continue;
                };
                let gspec = cfg.gqa_spec(span_tokens);
                let seg_grads = match bk {
                    BackwardBackend::Cpu => {
                        attention_gqa_backward_cpu(qr_s, kr_s, val_s, dao_s, gspec)
                    }
                    BackwardBackend::Gpu(dev) => {
                        attention_gqa_backward_gpu(dev, qr_s, kr_s, val_s, dao_s, gspec)
                    }
                }
                .map_err(|e| e.to_string())?;
                if let Some(dq_s) = dq.get_mut(seg_start * q_dim..seg_end * q_dim) {
                    dq_s.copy_from_slice(&seg_grads.dq);
                }
                if let Some(dk_s) = dk.get_mut(seg_start * kv_dim..seg_end * kv_dim) {
                    dk_s.copy_from_slice(&seg_grads.dk);
                }
                if let Some(dv_s) = dv.get_mut(seg_start * kv_dim..seg_end * kv_dim) {
                    dv_s.copy_from_slice(&seg_grads.dv);
                }
            }
        }
        PackedSegmentPlan::Interleaved(by_segment) => {
            for indices in by_segment.values() {
                if indices.is_empty() {
                    continue;
                }
                let qr_g = gather_rows(qr, q_dim, indices);
                let kr_g = gather_rows(kr, kv_dim, indices);
                let val_g = gather_rows(val, kv_dim, indices);
                let dao_g = gather_rows(d_ao, q_dim, indices);
                let gspec = cfg.gqa_spec(indices.len());
                let seg_grads = match bk {
                    BackwardBackend::Cpu => {
                        attention_gqa_backward_cpu(&qr_g, &kr_g, &val_g, &dao_g, gspec)
                    }
                    BackwardBackend::Gpu(dev) => {
                        attention_gqa_backward_gpu(dev, &qr_g, &kr_g, &val_g, &dao_g, gspec)
                    }
                }
                .map_err(|e| e.to_string())?;
                scatter_rows(&mut dq, &seg_grads.dq, q_dim, indices);
                scatter_rows(&mut dk, &seg_grads.dk, kv_dim, indices);
                scatter_rows(&mut dv, &seg_grads.dv, kv_dim, indices);
            }
        }
    }
    Ok(GqaBackwardGrads { dq, dk, dv })
}

fn forward_layer_single_pass(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    adapters: &[TrainableLoraAdapter],
    x_in: &[f32],
    mask_plan: &SequenceMaskPlan,
) -> Result<SinglePassLayerActs, String> {
    let n = mask_plan.seq_len();
    let (h, eps) = (cfg.hidden_size, cfg.rms_norm_eps);
    let xn1 = rmsnorm_rows(x_in, &layer.input_layernorm, eps, h);
    let (o_out, attn_cache) = forward_attention_variant(
        bk,
        resident,
        cfg,
        (layer_idx, layer),
        adapters,
        &xn1,
        mask_plan,
    )?;
    let mut hm = vec![0.0_f32; n * h];
    add_cpu(x_in, &o_out, &mut hm);

    let xn2 = rmsnorm_rows(&hm, &layer.post_attention_layernorm, eps, h);
    let (mlp_out, ffn_cache) =
        forward_ffn_variant(bk, resident, cfg, (layer_idx, layer), adapters, &xn2, n)?;
    let mut x_out = vec![0.0_f32; n * h];
    add_cpu(&hm, &mlp_out, &mut x_out);

    Ok(SinglePassLayerActs {
        xn1,
        attn_cache,
        hm,
        xn2,
        ffn_cache,
        x_out,
    })
}

fn multi_target_layer_backward(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    ads: &[TrainableLoraAdapter],
    (x_in, dy, mask_plan): (&[f32], &[f32], &SequenceMaskPlan),
    grads: &mut [LoraAdapterGradients],
) -> Result<Vec<f32>, String> {
    let seq_len = mask_plan.seq_len();
    let acts =
        forward_layer_single_pass(bk, resident, cfg, (layer_idx, layer), ads, x_in, mask_plan)?;
    let (hid, eps) = (cfg.hidden_size, cfg.rms_norm_eps);

    let dx2 = backward_ffn_variant(
        bk,
        resident,
        cfg,
        (layer_idx, layer),
        (&acts.xn2, dy, seq_len),
        &acts.ffn_cache,
        (ads, grads),
    )?;
    let mut d_hm = dy.to_vec();
    add_assign(
        &mut d_hm,
        &rms_dx(
            bk,
            (&acts.hm, &layer.post_attention_layernorm, &dx2),
            (seq_len, hid, eps),
        )?,
    );

    let dx1 = backward_attention_variant(
        bk,
        resident,
        cfg,
        (layer_idx, layer),
        (&acts.xn1, &d_hm, mask_plan),
        &acts.attn_cache,
        (ads, grads),
    )?;
    let mut dx_in = rms_dx(
        bk,
        (x_in, &layer.input_layernorm, &dx1),
        (seq_len, hid, eps),
    )?;
    add_assign(&mut dx_in, &d_hm);
    Ok(dx_in)
}

fn tiny_layer_backward_gpu(
    dev: &Arc<dyn gpu_compute::ComputeDevice>,
    l: &TinyLayerWeights,
    adapters: &[TrainableLoraAdapter],
    (x_in, dy): (&[f32], &[f32]),
    (n, h, inter, eps): (usize, usize, usize, f32),
    grads: &mut [LoraAdapterGradients],
) -> Result<Vec<f32>, String> {
    let bk = BackwardBackend::Gpu(dev);
    let xn1 = rmsnorm_rows(x_in, &l.input_layernorm, eps, h);
    let mut av = fwd_linear_cpu(&xn1, n, &l.attn_proj, adapters.get(l.attn_lora_idx))?;
    for (t, tok) in av.chunks_exact_mut(h).enumerate() {
        apply_rope_interleaved_token(tok, t);
    }
    let mut hm = vec![0.0_f32; n * h];
    add_cpu(x_in, &av, &mut hm);

    let xn2 = rmsnorm_rows(&hm, &l.post_attention_layernorm, eps, h);
    let gate = fwd_linear_cpu(&xn2, n, &l.gate_proj, None)?;
    let up = fwd_linear_cpu(&xn2, n, &l.up_proj, None)?;
    let mut sw = vec![0.0_f32; n * inter];
    swiglu_cpu(&gate, &up, &mut sw);

    let d_sw = bwd_linear(
        bk,
        None,
        (&sw, dy, n),
        (&l.down_proj, None),
        Some(l.down_lora_idx),
        (adapters, grads),
    )?;
    let (dg, du) = swiglu_backward_gpu(dev, &gate, &up, &d_sw).map_err(|e| e.to_string())?;
    let mut dx2 = bwd_linear(
        bk,
        None,
        (&xn2, &dg, n),
        (&l.gate_proj, None),
        None,
        (adapters, grads),
    )?;
    let dx2_u = bwd_linear(
        bk,
        None,
        (&xn2, &du, n),
        (&l.up_proj, None),
        None,
        (adapters, grads),
    )?;
    add_assign(&mut dx2, &dx2_u);
    let mut dhm = dy.to_vec();
    add_assign(
        &mut dhm,
        &rms_dx(bk, (&hm, &l.post_attention_layernorm, &dx2), (n, h, eps))?,
    );

    let mut dav = dhm.clone();
    let rdim = ROTARY_DIM.min(h) & !1;
    if rdim > 0 {
        let rpk: Vec<f32> = dav
            .chunks_exact(h)
            .flat_map(|t| t.iter().take(rdim))
            .copied()
            .collect();
        let sp = RopeBackwardSpec {
            total_tokens: n,
            num_heads: 1,
            head_dim: rdim,
            rotary_dim: rdim,
            theta: TINY_TRAINER_ROPE_THETA,
            layout: RopeLayout::Interleaved,
        };
        let rbk = rope_backward_gpu(dev, &rpk, 0, sp).map_err(|e| e.to_string())?;
        for (tm, rr) in dav.chunks_exact_mut(h).zip(rbk.chunks_exact(rdim)) {
            if let Some(pm) = tm.get_mut(..rdim) {
                pm.copy_from_slice(rr);
            }
        }
    }
    let dx1 = bwd_linear(
        bk,
        None,
        (&xn1, &dav, n),
        (&l.attn_proj, None),
        Some(l.attn_lora_idx),
        (adapters, grads),
    )?;
    let mut dx_in = rms_dx(bk, (x_in, &l.input_layernorm, &dx1), (n, h, eps))?;
    add_assign(&mut dx_in, &dhm);
    Ok(dx_in)
}

fn recompute_segments_backward<F>(
    tape: &mut Tape,
    report: &BackwardExecutionReport,
    adapters: &[TrainableLoraAdapter],
    mut dh: Vec<f32>,
    mut step_layer: F,
) -> Result<(Vec<f32>, Vec<LoraAdapterGradients>), String>
where
    F: FnMut(usize, &[f32], &[f32], &mut [LoraAdapterGradients]) -> Result<Vec<f32>, String>,
{
    let z = LoraAdapterGradients::zeros_like;
    let mut grads: Vec<_> = adapters.iter().map(z).collect();
    for &lidx in &report.recomputed_layers {
        let bnd = tape.saved().layer_boundary(lidx);
        let xb = bnd.map_err(str::to_owned)?.to_vec();
        let sc = tape.saved_mut().recompute_scratch_mut();
        sc.copy_from_slice(&xb);
        dh = step_layer(lidx.get(), &xb, &dh, &mut grads)?;
    }
    Ok((dh, grads))
}

pub(crate) fn tiny_trainer_forward_and_backward_gpu(
    tr: &TinyCpuTrainer,
    dev: &Arc<dyn gpu_compute::ComputeDevice>,
    tape: &mut Tape,
    tokens: &[u32],
    targets: &[u32],
) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
    let cl = tr.forward_with_tape(tape, tokens, targets);
    if !cl.map_err(str::to_owned)?.is_finite() {
        return Err(ERR_NONFINITE_LOSS.to_owned());
    }
    let report = tape.plan_backward_traversal();
    let c = &tr.config;
    let (n, h) = (tokens.len(), c.hidden_size.max(1));
    let dims = (n, h, c.intermediate_size, c.rms_norm_eps);
    let fin = tape.saved().auxiliary(SavedTensorId::new(0));
    let fin = fin.map_err(str::to_owned)?.to_vec();
    let bk = BackwardBackend::Gpu(dev);
    let labels_i32 = u32_targets_to_i32_labels(targets)?;
    let (loss, dh0) = chunked_head_loss_and_grad_masked(
        bk,
        None,
        (&fin, &tr.final_norm),
        &tr.lm_head,
        &labels_i32,
        labels_i32.len(),
        dims.3,
    )?;
    let (_, grads) =
        recompute_segments_backward(tape, &report, &tr.adapters, dh0, |l, xb, dh, gr| {
            let Some(layer) = tr.layers.get(l) else {
                return Ok(dh.to_vec());
            };
            tiny_layer_backward_gpu(dev, layer, &tr.adapters, (xb, dh), dims, gr)
        })?;
    Ok((loss, grads, report))
}

fn seeded_vec(s: u64, n: usize, sc: f32) -> Vec<f32> {
    (0..n).map(|i| deterministic_val(s, i, sc)).collect()
}

fn seeded_norm(s: u64, h: usize) -> Vec<f32> {
    let f = |i| 1.0_f32 + deterministic_val(s, i, SEED_NORM_SCALE);
    (0..h).map(f).collect()
}

pub(crate) fn gpu_lora_init_seeded(
    config: MultiTargetLoraConfig,
    seed: u64,
) -> Result<GpuLoraTrainer, String> {
    config.validate()?;
    let (h, kv, qh, hd) = (
        config.hidden_size,
        config.kv_dim(),
        config.num_q_heads,
        config.head_dim(),
    );
    let inter = config.intermediate_size;
    let (v, r) = (config.vocab_size, config.lora_rank);
    let cap = config.num_layers * (config.target_modules.len() + 1);
    let embeddings = seeded_vec(seed + 1, v * h, GPU_EMBED_INIT_SCALE);
    let mut layers = Vec::with_capacity(config.num_layers);
    let (mut adapters, mut adapter_targets) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    for l in 0..config.num_layers {
        let lidx = LayerIdx::new(l);
        let layer_arch = config.arch_for_layer(l);
        let ls = seed.wrapping_add(((l + 1) as u64) * SEED_LAYER_STRIDE);
        let projections = ALL_LORA_PROJECTION_TARGETS.map(|t| {
            let (inf, outf) = layer_arch.projection_io_dims(t, h, kv, inter, qh);
            let ps = ls + 3 + (t.slot_index() as u64);
            let w = seeded_vec(ps, outf * inf, SEED_PROJ_SCALE);
            FrozenLinear4Bit::from_f32_weights(&w, outf, inf)
        });
        let mut adapter_slots = [None; NUM_LORA_PROJECTION_TARGETS];
        for &t in &config.target_modules {
            let (sidx, (inf, outf), aidx) = (
                t.slot_index(),
                layer_arch.projection_io_dims(t, h, kv, inter, qh),
                adapters.len(),
            );
            let aseed = ls + 20 + (sidx as u64) * 2;
            adapters.push(TrainableLoraAdapter {
                lora_ref: LoraRef::new(lidx, aidx, r, config.lora_scale),
                in_features: inf,
                out_features: outf,
                lora_a: seeded_vec(aseed, r * inf, SEED_LORA_SCALE),
                lora_b: seeded_vec(aseed + 1, outf * r, SEED_LORA_SCALE),
            });
            adapter_targets.push(t);
            if let Some(sm) = adapter_slots.get_mut(sidx) {
                *sm = Some(aidx);
            }
        }
        let kda_params = match layer_arch.attention {
            LoraAttentionVariant::Kda { gate_rank, .. } => {
                Some(KdaLayerParams::new_seeded(ls, h, qh, hd, gate_rank))
            }
            _ => None,
        };
        let moe_params = match layer_arch.ffn {
            LoraFfnVariant::SparseMoe { num_experts, .. } => {
                let router_aidx = adapters.len();
                let rseed = ls + SEED_ROUTER_LORA_OFFSET;
                adapters.push(TrainableLoraAdapter {
                    lora_ref: LoraRef::new(lidx, router_aidx, r, config.lora_scale),
                    in_features: h,
                    out_features: num_experts,
                    lora_a: seeded_vec(rseed, r * h, SEED_LORA_SCALE),
                    lora_b: seeded_vec(rseed + 1, num_experts * r, SEED_LORA_SCALE),
                });
                adapter_targets.push(LoraProjectionTarget::GateProj);
                Some(MoeLayerParams::new_seeded(
                    ls,
                    h,
                    inter,
                    num_experts,
                    Some(router_aidx),
                ))
            }
            _ => None,
        };
        layers.push(MultiTargetLayerWeights {
            layer_idx: lidx,
            layer_arch,
            input_layernorm: seeded_norm(ls + 1, h),
            post_attention_layernorm: seeded_norm(ls + 2, h),
            projections,
            adapter_slots,
            kda_params,
            moe_params,
        });
    }
    let final_norm = seeded_norm(seed + 99, h);
    let hw = seeded_vec(seed + 101, v * h, GPU_LM_HEAD_INIT_SCALE);
    let lm_head = FrozenLinear4Bit::from_f32_weights(&hw, v, h);
    Ok(GpuLoraTrainer::from_parts(
        config,
        embeddings,
        layers,
        final_norm,
        lm_head,
        adapters,
        adapter_targets,
    ))
}

pub(crate) fn gpu_lora_forward_hidden_with_tape_masked(
    tr: &GpuLoraTrainer,
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    tape: &mut Tape,
    tokens: &[u32],
    labels: &[i32],
    mask_plan: &SequenceMaskPlan,
) -> Result<(f32, Vec<f32>), String> {
    if tokens.len() != labels.len() || !mask_plan.is_valid_for_seq_len(tokens.len()) {
        return Err(ERR_SEQ_MISMATCH.to_owned());
    }
    tape.reset_step();
    let c = &tr.config;
    let (seq_len, h, v, eps) = (tokens.len(), c.hidden_size, c.vocab_size, c.rms_norm_eps);
    let mut cur_h = vec![0.0_f32; seq_len * h];
    for (dst, &tid) in cur_h.chunks_exact_mut(h).zip(tokens.iter()) {
        let id = tid as usize;
        if id >= v {
            return Err(ERR_TOKEN_OOB.to_owned());
        }
        if let Some(src) = tr.embeddings.get(id * h..(id + 1) * h) {
            dst.copy_from_slice(src);
        }
    }
    let emb = Op::Embedding {
        vocab_size: v,
        hidden_size: h,
    };
    tape.record_op(emb, Vec::new());
    for (l_idx, layer) in tr.layers.iter().enumerate() {
        let seg = tape.begin_layer_segment(layer.layer_idx, &cur_h);
        seg.map_err(str::to_owned)?;
        record_layer_variant_tape_ops(tape, c, layer, &tr.adapters);
        cur_h = forward_layer_single_pass(
            bk,
            resident,
            c,
            (l_idx, layer),
            &tr.adapters,
            &cur_h,
            mask_plan,
        )?
        .x_out;
        tape.end_layer_segment();
    }
    let fin_id = tape.saved_mut().save_auxiliary(cur_h.clone());
    let (loss, dh0) = chunked_head_loss_and_grad_masked(
        bk,
        resident,
        (&cur_h, &tr.final_norm),
        &tr.lm_head,
        labels,
        mask_plan.valid_tokens,
        eps,
    )?;
    let layer_idx = LayerIdx::new(c.num_layers);
    tape.record_op(Op::RmsNorm { layer_idx, eps }, vec![fin_id]);
    let has_ignore = labels.contains(&SFT_IGNORE_INDEX);
    let ce = Op::ChunkedCrossEntropy {
        vocab_size: v,
        ignore_index: has_ignore.then_some(SFT_IGNORE_INDEX.cast_unsigned()),
    };
    tape.record_op(ce, Vec::new());
    Ok((loss, dh0))
}

pub(crate) fn gpu_lora_forward_and_backward_masked_with(
    tr: &GpuLoraTrainer,
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    tape: &mut Tape,
    tokens: &[u32],
    labels: &[i32],
    mask_plan: &SequenceMaskPlan,
) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
    let (loss, dh0) = gpu_lora_forward_hidden_with_tape_masked(
        tr, bk, resident, tape, tokens, labels, mask_plan,
    )?;
    let report = tape.plan_backward_traversal();
    let (_, grads) =
        recompute_segments_backward(tape, &report, &tr.adapters, dh0, |l, xb, dh, gr| {
            let Some(layer) = tr.layers.get(l) else {
                return Ok(dh.to_vec());
            };
            multi_target_layer_backward(
                bk,
                resident,
                &tr.config,
                (l, layer),
                &tr.adapters,
                (xb, dh, mask_plan),
                gr,
            )
        })?;
    Ok((loss, grads, report))
}

pub(crate) fn u32_targets_to_i32_labels(targets: &[u32]) -> Result<Vec<i32>, String> {
    targets
        .iter()
        .map(|&t| i32::try_from(t).map_err(|_err| ERR_LABEL_OOB.to_owned()))
        .collect()
}
