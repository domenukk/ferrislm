//! Forward, [`crate::Tape`] recording, and dual CPU/GPU backward dispatchers for `GqaQGate`,
//! `MRoPE`, `MLA`, `KDA`, `GeLU`, `SiLU`, and `SparseMoE` layers (`L179.D`).

mod ffn_and_tape;
mod kda;

pub(super) use ffn_and_tape::{
    FfnFwdCache, backward_ffn_variant, forward_ffn_variant, record_layer_variant_tape_ops,
};
use flm_ops::kernels::{
    backward::{
        GqaQGateBackwardInputs, MlaBackwardGrads, MlaBackwardSpec, RopeBackwardSpec,
        attention_mla_backward_cpu, attention_mla_backward_gpu, attention_mla_latent_forward_cpu,
        gqa_q_gate_backward_cpu, gqa_q_gate_backward_gpu, gqa_q_gate_forward_cpu,
        mrope_backward_cpu, mrope_backward_gpu, rope_backward_cpu, rope_backward_gpu,
    },
    rope::{RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs},
};
use kda::{KdaArchOpts, KdaFwdState, backward_kda_block, forward_kda_block};

use super::{
    BackwardBackend, LoraProjectionTarget, MultiTargetLayerWeights, MultiTargetLoraConfig,
    arch::{GqaQueryMode, LoraAttentionVariant, LoraRotaryMode},
    dispatch::{
        LoraState, PackedSegmentPlan, add_assign, bwd_linear, classify_valid_segments,
        fwd_linear_with_backend, gather_rows, gqa_backward_masked, gqa_forward_masked,
        is_single_contiguous_segment, scatter_rows,
    },
};
use crate::{
    forward::SequenceMaskPlan,
    trainer::{TrainableLoraAdapter, gpu_resident::GpuLoraDeviceState, usize_to_f32_bounded},
};

const MROPE_PLANE_COUNT: usize = 3;
const ERR_MLA_EXPANDED_KEY_ALLOC: &str =
    "attention_mla_backward violated latent-space invariant (expanded_key_buffer_bytes != 0)";

pub(super) enum AttentionFwdCache {
    GqaStandard {
        qr: Vec<f32>,
        kr: Vec<f32>,
        val: Vec<f32>,
        ao: Vec<f32>,
    },
    GqaSigmoidGate {
        qg: Vec<f32>,
        qr: Vec<f32>,
        kr: Vec<f32>,
        val: Vec<f32>,
        attn_out: Vec<f32>,
        gated_ao: Vec<f32>,
    },
    Mla {
        q_latent: Vec<f32>,
        q_pe: Vec<f32>,
        c_kv: Vec<f32>,
        k_pe: Vec<f32>,
        out_latent: Vec<f32>,
    },
    Kda(Box<KdaFwdState>),
}

pub(super) fn sigmoid_scalar(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn build_mrope_positions_3d(mask_plan: &SequenceMaskPlan, grid_width: u32) -> Vec<u32> {
    let n = mask_plan.seq_len();
    let gw = grid_width.max(1);
    let mut planes = Vec::with_capacity(MROPE_PLANE_COUNT * n);
    for &p in &mask_plan.position_ids {
        planes.push(p);
    }
    for &p in &mask_plan.position_ids {
        planes.push(p.div_euclid(gw));
    }
    for &p in &mask_plan.position_ids {
        planes.push(p.rem_euclid(gw));
    }
    planes
}

pub(super) fn apply_rotary_forward(
    buf: &mut [f32],
    (heads, hd, rdim, theta): (usize, usize, usize, f32),
    rotary: LoraRotaryMode,
    mask_plan: &SequenceMaskPlan,
) {
    if rdim == 0 || heads == 0 || hd == 0 {
        return;
    }
    let freqs = compute_inv_freq_standard(rdim, f64::from(theta));
    let row_len = heads * hd;
    match rotary {
        LoraRotaryMode::Standard1D => {
            for (tok_slice, &pos_u32) in buf.chunks_exact_mut(row_len).zip(&mask_plan.position_ids)
            {
                rope_cpu_with_freqs(
                    tok_slice,
                    1,
                    heads,
                    hd,
                    pos_u32 as usize,
                    RopeLayout::Interleaved,
                    Some(&freqs),
                );
            }
        }
        LoraRotaryMode::Multimodal3D {
            section,
            spatial_grid_width,
        } => {
            let n = mask_plan.seq_len();
            let planes = build_mrope_positions_3d(mask_plan, spatial_grid_width);
            let sec0 = section[0] as usize;
            let sec1 = section[1] as usize;
            let start = hd.saturating_sub(rdim);
            for (tok_idx, tok_slice) in buf.chunks_exact_mut(row_len).enumerate().take(n) {
                for head_slice in tok_slice.chunks_exact_mut(hd) {
                    let Some(rot_slice) = head_slice.get_mut(start..) else {
                        continue;
                    };
                    for (pair, ([x0, x1], &freq)) in rot_slice
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&freqs)
                        .enumerate()
                    {
                        let plane = usize::from(pair >= sec0) + usize::from(pair >= sec0 + sec1);
                        let pos = match planes.get(plane * n + tok_idx) {
                            Some(&val) => val,
                            None => 0,
                        };
                        let angle = usize_to_f32_bounded(pos as usize) * freq;
                        let (sin_a, cos_a) = angle.sin_cos();
                        let (v0, v1) = (*x0, *x1);
                        *x0 = v0 * cos_a - v1 * sin_a;
                        *x1 = v0 * sin_a + v1 * cos_a;
                    }
                }
            }
        }
    }
}

pub(super) fn apply_rotary_backward(
    bk: BackwardBackend<'_>,
    dy: &[f32],
    (n, heads, hd, rdim, theta): (usize, usize, usize, usize, f32),
    rotary: LoraRotaryMode,
    mask_plan: &SequenceMaskPlan,
) -> Result<Vec<f32>, String> {
    if rdim == 0 {
        return Ok(dy.to_vec());
    }
    let full_spec = RopeBackwardSpec {
        total_tokens: n,
        num_heads: heads,
        head_dim: hd,
        rotary_dim: rdim,
        theta,
        layout: RopeLayout::Interleaved,
    };
    match rotary {
        LoraRotaryMode::Multimodal3D {
            section,
            spatial_grid_width,
        } => {
            let planes = build_mrope_positions_3d(mask_plan, spatial_grid_width);
            match bk {
                BackwardBackend::Cpu => {
                    mrope_backward_cpu(dy, &planes, section, full_spec).map_err(|e| e.to_string())
                }
                BackwardBackend::Gpu(dev) => {
                    mrope_backward_gpu(dev, dy, &planes, section, full_spec)
                        .map_err(|e| e.to_string())
                }
            }
        }
        LoraRotaryMode::Standard1D => {
            let is_linear_zero = mask_plan
                .position_ids
                .iter()
                .enumerate()
                .all(|(i, &p)| p as usize == i);
            if is_linear_zero {
                return match bk {
                    BackwardBackend::Cpu => {
                        rope_backward_cpu(dy, 0, full_spec).map_err(|e| e.to_string())
                    }
                    BackwardBackend::Gpu(dev) => {
                        rope_backward_gpu(dev, dy, 0, full_spec).map_err(|e| e.to_string())
                    }
                };
            }
            let row_len = heads * hd;
            let mut out = Vec::with_capacity(dy.len());
            for (row, &pos_u32) in dy.chunks_exact(row_len).zip(&mask_plan.position_ids) {
                let tok_spec = RopeBackwardSpec {
                    total_tokens: 1,
                    ..full_spec
                };
                let dx_tok = match bk {
                    BackwardBackend::Cpu => rope_backward_cpu(row, pos_u32 as usize, tok_spec),
                    BackwardBackend::Gpu(dev) => {
                        rope_backward_gpu(dev, row, pos_u32 as usize, tok_spec)
                    }
                }
                .map_err(|e| e.to_string())?;
                out.extend_from_slice(&dx_tok);
            }
            Ok(out)
        }
    }
}

fn mla_spec_for_len(
    seq_len: usize,
    num_heads: usize,
    kv_lora_rank: usize,
    rope_dim: usize,
    uncompressed_head_dim: usize,
) -> MlaBackwardSpec {
    MlaBackwardSpec {
        seq_len,
        num_heads,
        kv_lora_rank,
        rope_dim,
        uncompressed_head_dim,
        scale: 1.0_f32 / usize_to_f32_bounded(uncompressed_head_dim).max(1.0).sqrt(),
    }
}

fn mla_forward_masked(
    (q_latent, q_pe, c_kv, k_pe): (&[f32], &[f32], &[f32], &[f32]),
    (num_heads, kv_lora_rank, rope_dim, uncompressed_head_dim): (usize, usize, usize, usize),
    mask_plan: &SequenceMaskPlan,
) -> Vec<f32> {
    let n = mask_plan.seq_len();
    let latent_width = num_heads * kv_lora_rank;
    let rotary_width = num_heads * rope_dim;
    if is_single_contiguous_segment(mask_plan, n) {
        let sp = mla_spec_for_len(n, num_heads, kv_lora_rank, rope_dim, uncompressed_head_dim);
        return attention_mla_latent_forward_cpu(q_latent, q_pe, c_kv, k_pe, sp);
    }
    let mut out = vec![0.0_f32; n * latent_width];
    match classify_valid_segments(mask_plan, n) {
        PackedSegmentPlan::ContiguousRuns(runs) => {
            for (s, e) in runs {
                let (Some(latent_seg), Some(rotary_seg), Some(ck_seg), Some(kp_seg), Some(out_seg)) = (
                    q_latent.get(s * latent_width..e * latent_width),
                    q_pe.get(s * rotary_width..e * rotary_width),
                    c_kv.get(s * kv_lora_rank..e * kv_lora_rank),
                    k_pe.get(s * rope_dim..e * rope_dim),
                    out.get_mut(s * latent_width..e * latent_width),
                ) else {
                    continue;
                };
                let sp = mla_spec_for_len(
                    e - s,
                    num_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                );
                out_seg.copy_from_slice(&attention_mla_latent_forward_cpu(
                    latent_seg, rotary_seg, ck_seg, kp_seg, sp,
                ));
            }
        }
        PackedSegmentPlan::Interleaved(by_seg) => {
            for indices in by_seg.values().filter(|ix| !ix.is_empty()) {
                let latent_gat = gather_rows(q_latent, latent_width, indices);
                let rotary_gat = gather_rows(q_pe, rotary_width, indices);
                let ck_gat = gather_rows(c_kv, kv_lora_rank, indices);
                let kp_gat = gather_rows(k_pe, rope_dim, indices);
                let sp = mla_spec_for_len(
                    indices.len(),
                    num_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                );
                let seg_out = attention_mla_latent_forward_cpu(
                    &latent_gat,
                    &rotary_gat,
                    &ck_gat,
                    &kp_gat,
                    sp,
                );
                scatter_rows(&mut out, &seg_out, latent_width, indices);
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct MlaBwdOperands<'a> {
    ql: &'a [f32],
    qp: &'a [f32],
    ck: &'a [f32],
    kp: &'a [f32],
    do_lat: &'a [f32],
}

type MlaGradQuad = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn run_mla_bwd_single(
    bk: BackwardBackend<'_>,
    ops: MlaBwdOperands<'_>,
    spec: MlaBackwardSpec,
) -> Result<MlaBackwardGrads, String> {
    let MlaBwdOperands {
        ql,
        qp,
        ck,
        kp,
        do_lat,
    } = ops;
    let grads = match bk {
        BackwardBackend::Cpu => attention_mla_backward_cpu(ql, qp, ck, kp, do_lat, spec),
        BackwardBackend::Gpu(dev) => attention_mla_backward_gpu(dev, ql, qp, ck, kp, do_lat, spec),
    }
    .map_err(|e| e.to_string())?;
    if grads.memory_report.expanded_key_buffer_bytes != 0 {
        return Err(ERR_MLA_EXPANDED_KEY_ALLOC.to_owned());
    }
    Ok(grads)
}

fn mla_backward_masked(
    bk: BackwardBackend<'_>,
    ops: MlaBwdOperands<'_>,
    (num_heads, kv_lora_rank, rope_dim, uncompressed_head_dim): (usize, usize, usize, usize),
    mask_plan: &SequenceMaskPlan,
) -> Result<MlaGradQuad, String> {
    let MlaBwdOperands {
        ql: q_latent,
        qp: q_pe,
        ck: c_kv,
        kp: k_pe,
        do_lat: upstream_latent,
    } = ops;
    let n = mask_plan.seq_len();
    let latent_width = num_heads * kv_lora_rank;
    let rotary_width = num_heads * rope_dim;
    if is_single_contiguous_segment(mask_plan, n) {
        let sp = mla_spec_for_len(n, num_heads, kv_lora_rank, rope_dim, uncompressed_head_dim);
        let g = run_mla_bwd_single(bk, ops, sp)?;
        return Ok((g.dq_latent, g.dq_pe, g.dc_kv, g.dk_pe));
    }
    let mut grad_q_latent = vec![0.0_f32; n * latent_width];
    let mut grad_query_pe = vec![0.0_f32; n * rotary_width];
    let mut grad_c_kv = vec![0.0_f32; n * kv_lora_rank];
    let mut grad_key_pe = vec![0.0_f32; n * rope_dim];
    match classify_valid_segments(mask_plan, n) {
        PackedSegmentPlan::ContiguousRuns(runs) => {
            for (s, e) in runs {
                let (Some(latent_seg), Some(rotary_seg), Some(ck_seg), Some(kp_seg), Some(up_seg)) = (
                    q_latent.get(s * latent_width..e * latent_width),
                    q_pe.get(s * rotary_width..e * rotary_width),
                    c_kv.get(s * kv_lora_rank..e * kv_lora_rank),
                    k_pe.get(s * rope_dim..e * rope_dim),
                    upstream_latent.get(s * latent_width..e * latent_width),
                ) else {
                    continue;
                };
                let sp = mla_spec_for_len(
                    e - s,
                    num_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                );
                let g = run_mla_bwd_single(
                    bk,
                    MlaBwdOperands {
                        ql: latent_seg,
                        qp: rotary_seg,
                        ck: ck_seg,
                        kp: kp_seg,
                        do_lat: up_seg,
                    },
                    sp,
                )?;
                if let Some(dst) = grad_q_latent.get_mut(s * latent_width..e * latent_width) {
                    dst.copy_from_slice(&g.dq_latent);
                }
                if let Some(dst) = grad_query_pe.get_mut(s * rotary_width..e * rotary_width) {
                    dst.copy_from_slice(&g.dq_pe);
                }
                if let Some(dst) = grad_c_kv.get_mut(s * kv_lora_rank..e * kv_lora_rank) {
                    dst.copy_from_slice(&g.dc_kv);
                }
                if let Some(dst) = grad_key_pe.get_mut(s * rope_dim..e * rope_dim) {
                    dst.copy_from_slice(&g.dk_pe);
                }
            }
        }
        PackedSegmentPlan::Interleaved(by_seg) => {
            for indices in by_seg.values().filter(|ix| !ix.is_empty()) {
                let latent_gat = gather_rows(q_latent, latent_width, indices);
                let rotary_gat = gather_rows(q_pe, rotary_width, indices);
                let ck_gat = gather_rows(c_kv, kv_lora_rank, indices);
                let kp_gat = gather_rows(k_pe, rope_dim, indices);
                let up_gat = gather_rows(upstream_latent, latent_width, indices);
                let sp = mla_spec_for_len(
                    indices.len(),
                    num_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                );
                let g = run_mla_bwd_single(
                    bk,
                    MlaBwdOperands {
                        ql: &latent_gat,
                        qp: &rotary_gat,
                        ck: &ck_gat,
                        kp: &kp_gat,
                        do_lat: &up_gat,
                    },
                    sp,
                )?;
                scatter_rows(&mut grad_q_latent, &g.dq_latent, latent_width, indices);
                scatter_rows(&mut grad_query_pe, &g.dq_pe, rotary_width, indices);
                scatter_rows(&mut grad_c_kv, &g.dc_kv, kv_lora_rank, indices);
                scatter_rows(&mut grad_key_pe, &g.dk_pe, rope_dim, indices);
            }
        }
    }
    Ok((grad_q_latent, grad_query_pe, grad_c_kv, grad_key_pe))
}

pub(super) fn forward_attention_variant(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    adapters: &[TrainableLoraAdapter],
    xn1: &[f32],
    mask_plan: &SequenceMaskPlan,
) -> Result<(Vec<f32>, AttentionFwdCache), String> {
    use LoraProjectionTarget::{KProj, OProj, QProj, VProj};
    let n = mask_plan.seq_len();
    let (h, hd, rdim) = (cfg.hidden_size, cfg.head_dim(), cfg.rotary_dim());
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let fwd = |t: LoraProjectionTarget, inp: &[f32]| {
        let slot = layer.adapter_idx(t);
        let ad = slot.and_then(|i| adapters.get(i));
        let gp = gpu_layer.and_then(|gl| gl.projections.get(t.slot_index()));
        fwd_linear_with_backend(bk, resident, inp, n, (layer.projection(t), gp), (ad, slot))
    };
    let arch = layer.layer_arch;
    match arch.attention {
        LoraAttentionVariant::Gqa {
            query_mode: GqaQueryMode::Standard,
        } => {
            let mut qr = fwd(QProj, xn1)?;
            let mut kr = fwd(KProj, xn1)?;
            let val = fwd(VProj, xn1)?;
            apply_rotary_forward(
                &mut qr,
                (cfg.num_q_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            apply_rotary_forward(
                &mut kr,
                (cfg.num_kv_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            let ao = gqa_forward_masked(cfg, &qr, &kr, &val, mask_plan);
            let o_out = fwd(OProj, &ao)?;
            Ok((o_out, AttentionFwdCache::GqaStandard { qr, kr, val, ao }))
        }
        LoraAttentionVariant::Gqa {
            query_mode: GqaQueryMode::SigmoidQGate,
        } => {
            let qg = fwd(QProj, xn1)?;
            let mut kr = fwd(KProj, xn1)?;
            let val = fwd(VProj, xn1)?;
            let zeros_ao = vec![0.0_f32; n * h];
            let (mut qr, _) = gqa_q_gate_forward_cpu(&qg, &zeros_ao, n, h);
            apply_rotary_forward(
                &mut qr,
                (cfg.num_q_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            apply_rotary_forward(
                &mut kr,
                (cfg.num_kv_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            let attn_out = gqa_forward_masked(cfg, &qr, &kr, &val, mask_plan);
            let (_, gated_ao) = gqa_q_gate_forward_cpu(&qg, &attn_out, n, h);
            let o_out = fwd(OProj, &gated_ao)?;
            Ok((
                o_out,
                AttentionFwdCache::GqaSigmoidGate {
                    qg,
                    qr,
                    kr,
                    val,
                    attn_out,
                    gated_ao,
                },
            ))
        }
        LoraAttentionVariant::Mla {
            kv_lora_rank,
            rope_dim,
            uncompressed_head_dim,
        } => {
            let q_all = fwd(QProj, xn1)?;
            let c_kv = fwd(KProj, xn1)?;
            let mut k_pe = fwd(VProj, xn1)?;
            let head_stride = kv_lora_rank + rope_dim;
            let mut q_latent = Vec::with_capacity(n * cfg.num_q_heads * kv_lora_rank);
            let mut q_pe = Vec::with_capacity(n * cfg.num_q_heads * rope_dim);
            for head_chunk in q_all.chunks_exact(head_stride) {
                let (latent_slice, rotary_slice) = head_chunk.split_at(kv_lora_rank);
                q_latent.extend_from_slice(latent_slice);
                q_pe.extend_from_slice(rotary_slice);
            }
            apply_rotary_forward(
                &mut q_pe,
                (cfg.num_q_heads, rope_dim, rope_dim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            apply_rotary_forward(
                &mut k_pe,
                (1, rope_dim, rope_dim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            );
            let out_latent = mla_forward_masked(
                (&q_latent, &q_pe, &c_kv, &k_pe),
                (
                    cfg.num_q_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                ),
                mask_plan,
            );
            let o_out = fwd(OProj, &out_latent)?;
            Ok((
                o_out,
                AttentionFwdCache::Mla {
                    q_latent,
                    q_pe,
                    c_kv,
                    k_pe,
                    out_latent,
                },
            ))
        }
        LoraAttentionVariant::Kda {
            gate_rank,
            decay_mode,
            norm_gate,
        } => {
            let (o_out, kda_state) = forward_kda_block(
                bk,
                resident,
                cfg,
                (layer_idx, layer),
                adapters,
                (xn1, n),
                KdaArchOpts {
                    gate_rank,
                    decay_mode,
                    norm_gate,
                },
            )?;
            Ok((o_out, AttentionFwdCache::Kda(Box::new(kda_state))))
        }
    }
}

pub(super) fn backward_attention_variant(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    (xn1, d_hm, mask_plan): (&[f32], &[f32], &SequenceMaskPlan),
    cache: &AttentionFwdCache,
    (ads, grads): LoraState<'_>,
) -> Result<Vec<f32>, String> {
    use LoraProjectionTarget::{KProj, OProj, QProj, VProj};
    let n = mask_plan.seq_len();
    let (h, hd, rdim) = (cfg.hidden_size, cfg.head_dim(), cfg.rotary_dim());
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let bwd_proj = |tgt: LoraProjectionTarget, inp: &[f32], dy_s: &[f32], grs: &mut [_]| {
        let proj = layer.projection(tgt);
        let gp = gpu_layer.and_then(|gl| gl.projections.get(tgt.slot_index()));
        let slot = layer.adapter_idx(tgt);
        bwd_linear(bk, resident, (inp, dy_s, n), (proj, gp), slot, (ads, grs))
    };
    let arch = layer.layer_arch;
    match (&arch.attention, cache) {
        (
            LoraAttentionVariant::Gqa {
                query_mode: GqaQueryMode::Standard,
            },
            AttentionFwdCache::GqaStandard { qr, kr, val, ao },
        ) => {
            let d_ao = bwd_proj(OProj, ao, d_hm, grads)?;
            let gqa = gqa_backward_masked(bk, cfg, (qr, kr, val, &d_ao), mask_plan)?;
            let dq = apply_rotary_backward(
                bk,
                &gqa.dq,
                (n, cfg.num_q_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let dk = apply_rotary_backward(
                bk,
                &gqa.dk,
                (n, cfg.num_kv_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let mut dx1 = bwd_proj(QProj, xn1, &dq, grads)?;
            add_assign(&mut dx1, &bwd_proj(KProj, xn1, &dk, grads)?);
            add_assign(&mut dx1, &bwd_proj(VProj, xn1, &gqa.dv, grads)?);
            Ok(dx1)
        }
        (
            LoraAttentionVariant::Gqa {
                query_mode: GqaQueryMode::SigmoidQGate,
            },
            AttentionFwdCache::GqaSigmoidGate {
                qg,
                qr,
                kr,
                val,
                attn_out,
                gated_ao,
            },
        ) => {
            let d_gated_ao = bwd_proj(OProj, gated_ao, d_hm, grads)?;
            let zeros_q = vec![0.0_f32; n * h];
            let pass1_in = GqaQGateBackwardInputs {
                qg,
                attn_out,
                dy: &d_gated_ao,
                dq_post: &zeros_q,
                num_tokens: n,
                q_dim: h,
            };
            let pass1 = match bk {
                BackwardBackend::Cpu => gqa_q_gate_backward_cpu(pass1_in),
                BackwardBackend::Gpu(dev) => gqa_q_gate_backward_gpu(dev, pass1_in),
            }
            .map_err(|e| e.to_string())?;
            let gqa = gqa_backward_masked(bk, cfg, (qr, kr, val, &pass1.d_attn_out), mask_plan)?;
            let dq_raw = apply_rotary_backward(
                bk,
                &gqa.dq,
                (n, cfg.num_q_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let dk = apply_rotary_backward(
                bk,
                &gqa.dk,
                (n, cfg.num_kv_heads, hd, rdim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let pass2_in = GqaQGateBackwardInputs {
                dq_post: &dq_raw,
                ..pass1_in
            };
            let qgate_grads = match bk {
                BackwardBackend::Cpu => gqa_q_gate_backward_cpu(pass2_in),
                BackwardBackend::Gpu(dev) => gqa_q_gate_backward_gpu(dev, pass2_in),
            }
            .map_err(|e| e.to_string())?;
            let mut dx1 = bwd_proj(QProj, xn1, &qgate_grads.d_qg, grads)?;
            add_assign(&mut dx1, &bwd_proj(KProj, xn1, &dk, grads)?);
            add_assign(&mut dx1, &bwd_proj(VProj, xn1, &gqa.dv, grads)?);
            Ok(dx1)
        }
        (
            &LoraAttentionVariant::Mla {
                kv_lora_rank,
                rope_dim,
                uncompressed_head_dim,
            },
            AttentionFwdCache::Mla {
                q_latent,
                q_pe,
                c_kv,
                k_pe,
                out_latent,
            },
        ) => {
            let d_out_latent = bwd_proj(OProj, out_latent, d_hm, grads)?;
            let (grad_q_latent, grad_query_pe, grad_c_kv, grad_key_pe) = mla_backward_masked(
                bk,
                MlaBwdOperands {
                    ql: q_latent,
                    qp: q_pe,
                    ck: c_kv,
                    kp: k_pe,
                    do_lat: &d_out_latent,
                },
                (
                    cfg.num_q_heads,
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                ),
                mask_plan,
            )?;
            let unrot_query_pe = apply_rotary_backward(
                bk,
                &grad_query_pe,
                (n, cfg.num_q_heads, rope_dim, rope_dim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let unrot_key_pe = apply_rotary_backward(
                bk,
                &grad_key_pe,
                (n, 1, rope_dim, rope_dim, cfg.rope_theta),
                arch.rotary,
                mask_plan,
            )?;
            let mut dq_all = Vec::with_capacity(n * cfg.num_q_heads * (kv_lora_rank + rope_dim));
            for (ql_h, qp_h) in grad_q_latent
                .chunks_exact(kv_lora_rank)
                .zip(unrot_query_pe.chunks_exact(rope_dim))
            {
                dq_all.extend_from_slice(ql_h);
                dq_all.extend_from_slice(qp_h);
            }
            let mut dx1 = bwd_proj(QProj, xn1, &dq_all, grads)?;
            add_assign(&mut dx1, &bwd_proj(KProj, xn1, &grad_c_kv, grads)?);
            add_assign(&mut dx1, &bwd_proj(VProj, xn1, &unrot_key_pe, grads)?);
            Ok(dx1)
        }
        (
            &LoraAttentionVariant::Kda {
                gate_rank,
                decay_mode,
                norm_gate,
            },
            AttentionFwdCache::Kda(kda_state),
        ) => backward_kda_block(
            bk,
            resident,
            cfg,
            (layer_idx, layer),
            (xn1, d_hm, n),
            (
                kda_state,
                KdaArchOpts {
                    gate_rank,
                    decay_mode,
                    norm_gate,
                },
            ),
            (ads, grads),
        ),
        _ => Err("mismatched AttentionFwdCache variant".to_owned()),
    }
}
