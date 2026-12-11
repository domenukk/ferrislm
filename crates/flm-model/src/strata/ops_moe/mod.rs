//! Latent Sparse MoE (`router_top10`, group `D`/`U`, routed `A`, and shared `SwiGLU`, `L189.A`, `L191.C`).
//!
//! Prunes `D` to active routing groups and exploits linearity of `U` (`sum_g U[g] @ sum w_i yl_i`)
//! while striping routed experts across all active SIMD worker threads.

mod parallel;

use flm_common::{Instant, Result};
use flm_quant::{
    k_quants::{BlockQ8_K, QK_K},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, StrataSharedInput, SwigluPairSpec, dot_bf16_row_f32,
        gemv_active_groups_d, gemv_active_groups_u, gemv_bf16_f32, gemv_swiglu_pair,
        iq4_nl_down_rows_q8_1, nvfp4_down_rows_q8_1, nvfp4_gate_up_swiglu_rows_q8_1,
        parse_nvfp4_expert_tail, q3_k_gate_up_swiglu_rows_q8_k, quantize_row_q8_k_fast,
    },
};
use flm_simd::Q8_BLOCK_ELEMS;
use parallel::{ExpertEvalScratch, GroupQuantActs, eval_experts_parallel};

use super::{
    config::{StrataExpertFormat, StrataGeometry, StrataLayerExpertSpec},
    gpu_accel::{
        BatchedGemvShape, StrataGpuAccel, StrataGpuPolicy,
        moe_gpu::{
            eval_experts_force_gpu, run_linear_gemv_force_gpu, run_linear_gemv_force_gpu_f32,
        },
    },
    layout::{LayerBytes, MoeSharedTensorGroup},
    num::{f64_to_f32, sub, sub_mut, u64_to_usize},
    ops_hc_ple::{sigmoid_f32, silu_f32},
    storage::{
        LatentDenseSpec, StrataWeightBackend, StreamStagingBuffers, dispatch_linear_gemv_f32,
    },
};

/// `ggml_clamp(..., 2^-14, INF)` floor for top-k router renormalization (`router_top10.cu` L183).
const ROUTER_RENORM_FLOOR: f64 = 6.103_515_625e-5;
/// Bits in `u64` active-group mask (`64`).
const MASK_BITS: usize = 64;

#[inline]
fn elapsed_ns(start: Instant) -> u64 {
    super::num::elapsed_ns(start)
}

/// Mutable scratch and output slices for [`router_topk_exact`].
#[derive(Debug)]
pub struct RouterTopKBuffers<'a> {
    /// Scratch softmax probabilities (`[n_expert]`).
    pub probs: &'a mut [f32],
    /// Scratch selection flags (`[n_expert]`).
    pub taken: &'a mut [u8],
    /// Selected expert IDs (`[top_k]`).
    pub out_ids: &'a mut [usize],
    /// Renormalized routing weights (`[top_k]`).
    pub out_weights: &'a mut [f32],
}

/// Exact `f64` softmax + lowest-index tie-breaking top-`k` + `max(sum, 2^-14)` renormalization.
pub fn router_topk_exact(logits: &[f32], top_k: usize, bufs: RouterTopKBuffers<'_>) {
    let RouterTopKBuffers {
        probs,
        taken,
        out_ids,
        out_weights,
    } = bufs;
    let n_expert = logits.len();
    let mx = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mx_d = f64::from(mx);
    let mut sum = 0.0f64;
    for &lg in logits {
        sum += (f64::from(lg) - mx_d).exp();
    }
    let inv_d = f64::from(f64_to_f32(1.0 / sum));
    let p_sub = sub_mut(probs, 0, n_expert);
    let t_sub = sub_mut(taken, 0, n_expert);
    for ((pd, td), &lg) in p_sub.iter_mut().zip(t_sub.iter_mut()).zip(logits.iter()) {
        *pd = f64_to_f32((f64::from(lg) - mx_d).exp() * inv_d);
        *td = 0;
    }

    let ids_sub = sub_mut(out_ids, 0, top_k);
    let ws_sub = sub_mut(out_weights, 0, top_k);
    for (id_dst, w_dst) in ids_sub.iter_mut().zip(ws_sub.iter_mut()) {
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for (eid, (&pv, &tk)) in p_sub.iter().zip(t_sub.iter()).enumerate() {
            if tk == 0 && pv > best_val {
                best_val = pv;
                best_idx = eid;
            }
        }
        if let Some(flag) = t_sub.get_mut(best_idx) {
            *flag = 1;
        }
        *id_dst = best_idx;
        *w_dst = best_val;
    }

    let mut sel_sum = 0.0f64;
    for &wv in ws_sub.iter() {
        sel_sum += f64::from(wv);
    }
    let denom = sel_sum.max(ROUTER_RENORM_FLOOR);
    for wv in ws_sub.iter_mut() {
        *wv = f64_to_f32(f64::from(*wv) / denom);
    }
}

/// Shared activation wrapper for [`run_single_latent_expert`].
#[derive(Debug, Clone, Copy)]
pub struct ExpertLatentAct<'a> {
    /// `Q8_K` quantized latent input (used by `Q3_K` packs).
    pub super_blocks: &'a [BlockQ8_K],
    /// `Q8_1` quantized latent input (used by `NVFP4` packs).
    pub q8_blocks: &'a [BlockQ8_1],
}

/// Evaluate one routed latent expert (`Q3_K`/`IQ4_NL` or `NVFP4`) into `out_yl` (`[latent_dim]`).
///
/// # Errors
/// Returns an error only if an `NVFP4` blob's tail is malformed.
pub fn run_single_latent_expert(
    spec: &StrataLayerExpertSpec,
    blob: &[u8],
    act: ExpertLatentAct<'_>,
    mid_buf: &mut [f32],
    mid_q8_1: &mut [BlockQ8_1],
    out_yl: &mut [f32],
) -> Result<()> {
    let ff = spec.expert_ff;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
    let ell = spec.latent_dim;
    let gate_bytes = sub(blob, 0, spec.up_offset);
    let up_bytes = sub(blob, spec.up_offset, spec.down_offset - spec.up_offset);
    let dn_bytes_len = ell * spec.down_row_bytes;
    let down_bytes = sub(blob, spec.down_offset, dn_bytes_len);
    let mid_s = sub_mut(mid_buf, 0, ff);
    let mq_s = sub_mut(mid_q8_1, 0, ff_bpr);
    let yl_s = sub_mut(out_yl, 0, ell);

    match spec.format {
        StrataExpertFormat::Q3kIq4Nl => {
            q3_k_gate_up_swiglu_rows_q8_k(
                gate_bytes,
                up_bytes,
                spec.gu_row_bytes,
                act.super_blocks,
                mid_s,
            );
            quantize_row_q8_1(mid_s, mq_s);
            iq4_nl_down_rows_q8_1(down_bytes, spec.down_row_bytes, mq_s, yl_s);
        }
        StrataExpertFormat::Nvfp4 => {
            let tail_off = spec.tail_offset.unwrap_or(spec.down_offset + dn_bytes_len);
            let tail = parse_nvfp4_expert_tail(blob.get(tail_off..).unwrap_or(&[]))?;
            nvfp4_gate_up_swiglu_rows_q8_1(
                gate_bytes,
                up_bytes,
                spec.gu_row_bytes,
                act.q8_blocks,
                tail.s_gate,
                tail.s_up,
                mid_s,
            );
            quantize_row_q8_1(mid_s, mq_s);
            nvfp4_down_rows_q8_1(down_bytes, spec.down_row_bytes, mq_s, tail.s_down, yl_s);
        }
    }
    Ok(())
}

/// Pre-allocated scratch buffers for [`moe_layer_step`] (zero per-token heap allocation).
#[derive(Debug)]
pub struct MoeScratch<'a> {
    /// `[n_embd / 32]` quantized input `x`.
    pub x_q8_1: &'a mut [BlockQ8_1],
    /// `[n_expert]` router logits.
    pub router_logits: &'a mut [f32],
    /// `[n_expert]` router softmax probabilities.
    pub router_probs: &'a mut [f32],
    /// `[n_expert]` router selection flags.
    pub router_taken: &'a mut [u8],
    /// `[top_k]` selected expert IDs.
    pub top_ids: &'a mut [usize],
    /// `[top_k]` renormalized router weights.
    pub top_weights: &'a mut [f32],
    /// `[num_groups * latent_dim]` active-group down-projected latent inputs `xl[g]`.
    pub xl_groups: &'a mut [f32],
    /// `[num_groups * (latent_dim / 256)]` `Q8_K` views of `xl[g]` (`Q3_K` packs).
    pub xl_q8_k: &'a mut [BlockQ8_K],
    /// `[num_groups * (latent_dim / 32)]` `Q8_1` views of `xl[g]` (`NVFP4` packs & `U`).
    pub xl_q8_1: &'a mut [BlockQ8_1],
    /// `[top_k * expert_ff]` per-expert `SwiGLU` hidden states.
    pub exp_mid: &'a mut [f32],
    /// `[top_k * (expert_ff / 32)]` quantized per-expert `SwiGLU` hidden states.
    pub exp_mid_q8_1: &'a mut [BlockQ8_1],
    /// `[top_k * latent_dim]` per-expert `down` outputs `yl_i`.
    pub exp_yl: &'a mut [f32],
    /// `[n_embd]` temporary output of one group's `U[g]` or shared expert.
    pub u_tmp: &'a mut [f32],
    /// `[n_ff_shared]` shared expert gate buffer.
    pub sh_gate: &'a mut [f32],
    /// `[n_ff_shared]` shared expert up buffer.
    pub sh_up: &'a mut [f32],
    /// `[n_ff_shared / 32]` quantized shared expert intermediate.
    pub sh_mid_q8_1: &'a mut [BlockQ8_1],
}

/// Optional per-layer MoE sub-stage timing accumulator (nanoseconds).
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeSubTimings {
    /// Router BF16 GEMV + softmax + top-10 selection.
    pub router_ns: u64,
    /// Active-group latent `D` + colscale + latent activation quantization.
    pub latent_d_ns: u64,
    /// Parallel top-10 routed experts `A` (`Q3_K`/`IQ4_NL` or `NVFP4`).
    pub latent_a_ns: u64,
    /// Group-pooled latent `U`.
    pub latent_u_ns: u64,
    /// Shared `SwiGLU` expert + sigmoid gate + combine.
    pub shared_ns: u64,
}

/// Shared immutable context for one layer's latent MoE execution.
#[derive(Debug)]
pub struct MoeLayerInputs<'a> {
    /// Router and shared expert tensor spans within `layer_buf`.
    pub moe_w: &'a MoeSharedTensorGroup,
    /// Layer weight view (`ResidentFast` mmap or `LowRamStream` packed).
    pub layer_buf: LayerBytes<'a>,
    /// Routed expert blob layout for this layer.
    pub exp_spec: &'a StrataLayerExpertSpec,
    /// Latent `D`/`U` file geometry.
    pub du_spec: &'a LatentDenseSpec,
    /// Expert-to-group labels for this layer (`len == n_expert`, entries in `0..num_groups`).
    pub layer_labels: &'a [u8],
    /// Optional `Q3_K` inverse column scale vector `1 / s[c]` (`len == latent_dim`).
    pub layer_inv_scale: Option<&'a [f32]>,
    /// Model trunk geometry.
    pub geom: &'a StrataGeometry,
    /// Resident, streaming, or `ByteSource` weight backend.
    pub backend: &'a StrataWeightBackend,
    /// Optional Vulkan / WebGPU accelerator for hot-matrix & streamed GEMVs (`L191.C`).
    pub gpu: Option<&'a StrataGpuAccel>,
}

/// Execute the single-token Latent Sparse MoE + Shared Expert block into `block_out` (`L189.A`, `L191.C`).
///
/// # Errors
/// Returns an error on storage read failure, GPU execution error, or malformed expert data.
pub fn moe_layer_step(
    x: &[f32],
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
    block_out: &mut [f32],
    mut sub_timings: Option<&mut MoeSubTimings>,
) -> Result<()> {
    let width = inp.geom.n_embd;
    let n_exp = inp.geom.n_expert;
    let top_k = inp.geom.n_expert_used;
    let ell = inp.exp_spec.latent_dim;
    let layer = inp.exp_spec.layer;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
    let super_stride = ell.div_euclid(QK_K);
    let block_stride = ell.div_euclid(Q8_BLOCK_ELEMS);

    // Launch single-submission GPU `shared_expert` asynchronously BEFORE `router + D + 10 experts + U` (`L195.C`).
    let pending_gpu_sh = match inp.gpu {
        Some(gpu) => gpu.begin_shared_expert_gpu(layer, x)?,
        None => None,
    };

    let t0 = sub_timings.is_some().then(Instant::now);
    let router_gpu_done = match inp.gpu {
        Some(gpu) => gpu.try_router_gpu(layer, x, sub_mut(sc.router_logits, 0, n_exp))?,
        None => false,
    };
    if !router_gpu_done {
        if let Some(gpu) = inp.gpu.filter(|g| g.policy() == StrataGpuPolicy::ForceAll) {
            let r_vec = gpu.run_bf16_gemv(
                inp.moe_w.router.slice(inp.layer_buf),
                x,
                BatchedGemvShape {
                    batch: 1,
                    out_features: n_exp,
                    in_features: width,
                },
                1.0,
            )?;
            sub_mut(sc.router_logits, 0, n_exp).copy_from_slice(sub(&r_vec, 0, n_exp));
        } else {
            gemv_bf16_f32(
                inp.moe_w.router.slice(inp.layer_buf),
                width,
                n_exp,
                x,
                sub_mut(sc.router_logits, 0, n_exp),
            );
        }
    }
    router_topk_exact(
        sub(sc.router_logits, 0, n_exp),
        top_k,
        RouterTopKBuffers {
            probs: sc.router_probs,
            taken: sc.router_taken,
            out_ids: sc.top_ids,
            out_weights: sc.top_weights,
        },
    );
    if let (Some(st), Some(start)) = (sub_timings.as_deref_mut(), t0) {
        st.router_ns += elapsed_ns(start);
    }

    let mut stack_groups = [0usize; MASK_BITS];
    let overflow_groups: Vec<usize>;
    let active_groups: &[usize] = if inp.du_spec.num_groups <= MASK_BITS {
        let count = collect_active_groups_stack(
            sub(sc.top_ids, 0, top_k),
            inp.layer_labels,
            inp.du_spec.num_groups,
            &mut stack_groups,
        );
        sub(&stack_groups, 0, count)
    } else {
        overflow_groups = collect_active_groups(
            sub(sc.top_ids, 0, top_k),
            inp.layer_labels,
            inp.du_spec.num_groups,
        );
        overflow_groups.as_slice()
    };

    // Overlap `read_experts_sorted` flash `pread`s on `LowRamIoPool` concurrently with `project_active_d` (`L195.C`).
    #[cfg(not(target_arch = "wasm32"))]
    let force_all_gpu = inp
        .gpu
        .is_some_and(|g| g.policy() == StrataGpuPolicy::ForceAll);
    #[cfg(not(target_arch = "wasm32"))]
    let async_exp_order = if !force_all_gpu && inp.backend.resident_experts_bytes()?.is_none() {
        Some(sort_expert_ranks(sub(sc.top_ids, 0, top_k)))
    } else {
        None
    };

    let t1 = sub_timings.is_some().then(Instant::now);
    quantize_row_q8_1(x, sub_mut(sc.x_q8_1, 0, x_bpr));
    let strides = LatentQuantStrides {
        super_stride,
        block_stride,
    };
    #[cfg(not(target_arch = "wasm32"))]
    let pending_experts = match async_exp_order.as_ref() {
        Some((sorted_eids, _rank_to_slot)) => Some(inp.backend.begin_read_experts_sorted(
            inp.exp_spec.layer_offset,
            inp.exp_spec.blob_bytes,
            sorted_eids,
            &mut staging.experts_buf,
        )?),
        None => None,
    };

    let d_gpu_done = match inp.gpu {
        Some(gpu) => gpu.try_latent_d_gpu(layer, x, sc.xl_groups)?,
        None => false,
    };
    if d_gpu_done {
        scale_and_quantize_group_slots(inp, sc, active_groups, strides);
    } else {
        project_active_d_buf(x, inp, &mut staging.d_group_buf, sc, active_groups, strides)?;
    }
    if let (Some(st), Some(start)) = (sub_timings.as_deref_mut(), t1) {
        st.latent_d_ns += elapsed_ns(start);
    }

    let t2 = sub_timings.is_some().then(Instant::now);
    #[cfg(not(target_arch = "wasm32"))]
    if let (Some(pending), Some((_sorted_eids, rank_to_slot))) =
        (pending_experts, async_exp_order.as_ref())
    {
        let staged_ref = pending.wait()?;
        let blob_bytes = inp.exp_spec.blob_bytes;
        let ff = inp.exp_spec.expert_ff;
        let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
        eval_experts_parallel(
            inp.exp_spec,
            sub(sc.top_ids, 0, top_k),
            inp.layer_labels,
            |rank, _eid| {
                let slot = super::num::copy_at(rank_to_slot, rank, rank);
                sub(staged_ref, slot * blob_bytes, blob_bytes)
            },
            GroupQuantActs {
                super_all: sc.xl_q8_k,
                block_all: sc.xl_q8_1,
                strides,
            },
            ExpertEvalScratch {
                mid: sub_mut(sc.exp_mid, 0, top_k * ff),
                mid_q8: sub_mut(sc.exp_mid_q8_1, 0, top_k * ff_bpr),
                yl: sub_mut(sc.exp_yl, 0, top_k * ell),
            },
        )?;
    } else {
        eval_routed_experts_step(inp, staging, sc, strides)?;
    }
    #[cfg(target_arch = "wasm32")]
    eval_routed_experts_step(inp, staging, sc, strides)?;
    if let (Some(st), Some(start)) = (sub_timings.as_deref_mut(), t2) {
        st.latent_a_ns += elapsed_ns(start);
    }

    let t3 = sub_timings.is_some().then(Instant::now);
    let u_gpu_done = if let Some(gpu) = inp.gpu {
        let n_act = active_groups.len();
        pack_pooled_active_groups(inp, sc, active_groups);
        gpu.try_latent_u_gpu(
            layer,
            active_groups,
            sub(sc.xl_groups, 0, n_act * ell),
            sub_mut(block_out, 0, width),
        )?
    } else {
        false
    };
    if !u_gpu_done {
        project_pooled_u(inp, staging, sc, active_groups, block_stride, block_out)?;
    }
    if let (Some(st), Some(start)) = (sub_timings.as_deref_mut(), t3) {
        st.latent_u_ns += elapsed_ns(start);
    }

    let t4 = sub_timings.is_some().then(Instant::now);
    if let Some(in_flight) = pending_gpu_sh {
        in_flight.finish(sub_mut(sc.u_tmp, 0, width))?;
        combine_shared_expert_down(x, inp, sub(sc.u_tmp, 0, width), block_out);
    } else {
        add_shared_expert(x, inp, sc, block_out)?;
    }
    if let (Some(st), Some(start)) = (sub_timings, t4) {
        st.shared_ns += elapsed_ns(start);
    }
    Ok(())
}

fn sort_expert_ranks(ids_ref: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let top_k = ids_ref.len();
    let mut order: Vec<(usize, usize)> = ids_ref
        .iter()
        .enumerate()
        .map(|(rank, &eid)| (rank, eid))
        .collect();
    order.sort_unstable_by_key(|&(_, eid)| eid);
    let mut rank_to_slot = vec![0usize; top_k];
    let mut sorted_eids = Vec::with_capacity(top_k);
    for (slot, &(rank, eid)) in order.iter().enumerate() {
        if let Some(dst) = rank_to_slot.get_mut(rank) {
            *dst = slot;
        }
        sorted_eids.push(eid);
    }
    (sorted_eids, rank_to_slot)
}

pub(crate) fn eval_routed_experts_step(
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
    strides: LatentQuantStrides,
) -> Result<()> {
    let top_k = inp.geom.n_expert_used;
    let ell = inp.exp_spec.latent_dim;
    let ff = inp.exp_spec.expert_ff;
    let blob_bytes = inp.exp_spec.blob_bytes;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
    let ids_ref = sub(sc.top_ids, 0, top_k);

    if let Some(gpu) = inp.gpu.filter(|g| g.policy() == StrataGpuPolicy::ForceAll) {
        return eval_experts_force_gpu(gpu, inp, staging, sc);
    }

    if let Some(exp_all) = inp.backend.resident_experts_bytes()? {
        let layer_base = u64_to_usize(inp.exp_spec.layer_offset);
        eval_experts_parallel(
            inp.exp_spec,
            ids_ref,
            inp.layer_labels,
            |_rank, eid| sub(exp_all, layer_base + eid * blob_bytes, blob_bytes),
            GroupQuantActs {
                super_all: sc.xl_q8_k,
                block_all: sc.xl_q8_1,
                strides,
            },
            ExpertEvalScratch {
                mid: sub_mut(sc.exp_mid, 0, top_k * ff),
                mid_q8: sub_mut(sc.exp_mid_q8_1, 0, top_k * ff_bpr),
                yl: sub_mut(sc.exp_yl, 0, top_k * ell),
            },
        )
    } else {
        let (sorted_eids, rank_to_slot) = sort_expert_ranks(ids_ref);
        inp.backend.read_experts_sorted(
            inp.exp_spec.layer_offset,
            blob_bytes,
            &sorted_eids,
            &mut staging.experts_buf,
        )?;
        let staged_ref = sub(&staging.experts_buf, 0, top_k * blob_bytes);
        eval_experts_parallel(
            inp.exp_spec,
            ids_ref,
            inp.layer_labels,
            |rank, _eid| {
                let slot = super::num::copy_at(&rank_to_slot, rank, rank);
                sub(staged_ref, slot * blob_bytes, blob_bytes)
            },
            GroupQuantActs {
                super_all: sc.xl_q8_k,
                block_all: sc.xl_q8_1,
                strides,
            },
            ExpertEvalScratch {
                mid: sub_mut(sc.exp_mid, 0, top_k * ff),
                mid_q8: sub_mut(sc.exp_mid_q8_1, 0, top_k * ff_bpr),
                yl: sub_mut(sc.exp_yl, 0, top_k * ell),
            },
        )
    }
}

pub(crate) fn scale_and_quantize_group_slots(
    inp: &MoeLayerInputs<'_>,
    sc: &mut MoeScratch<'_>,
    active_groups: &[usize],
    strides: LatentQuantStrides,
) {
    let LatentQuantStrides {
        super_stride,
        block_stride,
    } = strides;
    let ell = inp.exp_spec.latent_dim;
    let inv_opt = inp.layer_inv_scale.map(|s| sub(s, 0, ell));
    for &grp in active_groups {
        let xl_g = sub_mut(sc.xl_groups, grp * ell, ell);
        if let Some(inv_s) = inv_opt {
            for (val, &inv) in xl_g.iter_mut().zip(inv_s.iter()) {
                *val *= inv;
            }
        }
        match inp.exp_spec.format {
            StrataExpertFormat::Q3kIq4Nl => {
                quantize_row_q8_k_fast(xl_g, sub_mut(sc.xl_q8_k, grp * super_stride, super_stride));
            }
            StrataExpertFormat::Nvfp4 => {
                quantize_row_q8_1(xl_g, sub_mut(sc.xl_q8_1, grp * block_stride, block_stride));
            }
        }
    }
}

pub(crate) fn pack_pooled_active_groups(
    inp: &MoeLayerInputs<'_>,
    sc: &mut MoeScratch<'_>,
    active_groups: &[usize],
) {
    let top_k = inp.geom.n_expert_used;
    let ell = inp.exp_spec.latent_dim;
    let ids_ref = sub(sc.top_ids, 0, top_k);
    let ws_ref = sub(sc.top_weights, 0, top_k);
    for (&grp, dst) in active_groups.iter().zip(sc.xl_groups.chunks_exact_mut(ell)) {
        pool_group_yl(grp, ids_ref, ws_ref, inp.layer_labels, sc.exp_yl, ell, dst);
    }
}

fn combine_shared_expert_down(
    x: &[f32],
    inp: &MoeLayerInputs<'_>,
    down_out: &[f32],
    block_out: &mut [f32],
) {
    let width = inp.geom.n_embd;
    let gate_scalar = sigmoid_f32(dot_bf16_row_f32(
        inp.moe_w.shared_gate_inp.slice(inp.layer_buf),
        x,
    ));
    for (dst, &sv) in sub_mut(block_out, 0, width).iter_mut().zip(down_out.iter()) {
        *dst = gate_scalar.mul_add(sv, *dst);
    }
}

fn collect_active_groups_stack(
    top_ids: &[usize],
    labels: &[u8],
    num_groups: usize,
    out: &mut [usize; MASK_BITS],
) -> usize {
    let mut mask = 0u64;
    for &eid in top_ids {
        let grp = usize::from(super::num::copy_at(labels, eid, 0));
        if grp < MASK_BITS {
            mask |= 1u64 << grp;
        }
    }
    let mut count = 0usize;
    for grp in 0..num_groups.min(MASK_BITS) {
        if ((mask >> grp) & 1) != 0 {
            if let Some(slot) = out.get_mut(count) {
                *slot = grp;
            }
            count += 1;
        }
    }
    count
}

pub(crate) fn collect_active_groups(
    top_ids: &[usize],
    labels: &[u8],
    num_groups: usize,
) -> Vec<usize> {
    let mut mask = 0u64;
    for &eid in top_ids {
        let grp = usize::from(super::num::copy_at(labels, eid, 0));
        if grp < MASK_BITS {
            mask |= 1u64 << grp;
        }
    }
    (0..num_groups)
        .filter(|&grp| {
            if grp < MASK_BITS {
                ((mask >> grp) & 1) != 0
            } else {
                top_ids
                    .iter()
                    .any(|&eid| usize::from(super::num::copy_at(labels, eid, 0)) == grp)
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct LatentQuantStrides {
    pub(crate) super_stride: usize,
    pub(crate) block_stride: usize,
}

pub(crate) fn project_active_d(
    x: &[f32],
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
    active_groups: &[usize],
    strides: LatentQuantStrides,
) -> Result<()> {
    project_active_d_buf(x, inp, &mut staging.d_group_buf, sc, active_groups, strides)
}

fn project_active_d_buf(
    x: &[f32],
    inp: &MoeLayerInputs<'_>,
    d_group_buf: &mut [u8],
    sc: &mut MoeScratch<'_>,
    active_groups: &[usize],
    strides: LatentQuantStrides,
) -> Result<()> {
    let LatentQuantStrides {
        super_stride,
        block_stride,
    } = strides;
    let width = inp.geom.n_embd;
    let ell = inp.exp_spec.latent_dim;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
    let x_act = sub(sc.x_q8_1, 0, x_bpr);
    let d_layer_off = inp.du_spec.checked_layer_d_offset(inp.exp_spec.layer)?;
    let d_bytes = inp.du_spec.d_group_bytes;
    let inv_opt = inp.layer_inv_scale.map(|s| sub(s, 0, ell));
    let du_ggml_type = if inp.du_spec.is_q4 {
        STRATA_TYPE_Q4_0
    } else {
        STRATA_TYPE_Q8_0
    };

    if let Some(gpu) = inp.gpu.filter(|g| g.policy() == StrataGpuPolicy::ForceAll) {
        let res_du = inp.backend.resident_du_bytes()?;
        for &grp in active_groups {
            let d_off = d_layer_off + (grp as u64) * (d_bytes as u64);
            let d_slice: &[u8] = if let Some(du_all) = res_du {
                sub(du_all, u64_to_usize(d_off), d_bytes)
            } else {
                let d_buf = sub_mut(d_group_buf, 0, d_bytes);
                inp.backend.read_du_range(d_off, d_buf)?;
                d_buf
            };
            run_linear_gemv_force_gpu(
                gpu,
                du_ggml_type,
                d_slice,
                width,
                ell,
                x,
                sub_mut(sc.xl_groups, grp * ell, ell),
            )?;
        }
        scale_and_quantize_group_slots(inp, sc, active_groups, strides);
        return Ok(());
    }

    let n_act = active_groups.len();
    if n_act == 0 {
        return Ok(());
    }
    let res_du = inp.backend.resident_du_bytes()?;
    if res_du.is_none() {
        inp.backend
            .read_du_groups_parallel(d_layer_off, d_bytes, active_groups, d_group_buf)?;
    }
    let mut stack_d: [&[u8]; MASK_BITS] = [&[]; MASK_BITS];
    let mut heap_d: Vec<&[u8]> = Vec::new();
    let d_slices: &[&[u8]] = if n_act <= MASK_BITS {
        if let Some(du_all) = res_du {
            for (slot, &grp) in stack_d.iter_mut().zip(active_groups.iter()) {
                let off = u64_to_usize(d_layer_off + (grp as u64) * (d_bytes as u64));
                *slot = sub(du_all, off, d_bytes);
            }
        } else {
            for (slot, chunk) in stack_d
                .iter_mut()
                .zip(sub(d_group_buf, 0, n_act * d_bytes).chunks_exact(d_bytes))
            {
                *slot = chunk;
            }
        }
        sub(&stack_d, 0, n_act)
    } else if let Some(du_all) = res_du {
        heap_d.extend(active_groups.iter().map(|&grp| {
            let off = u64_to_usize(d_layer_off + (grp as u64) * (d_bytes as u64));
            sub(du_all, off, d_bytes)
        }));
        heap_d.as_slice()
    } else {
        heap_d.extend(sub(d_group_buf, 0, n_act * d_bytes).chunks_exact(d_bytes));
        heap_d.as_slice()
    };
    let xl_packed = sub_mut(sc.xl_groups, 0, n_act * ell);
    gemv_active_groups_d(
        d_slices,
        width,
        ell,
        inp.du_spec.is_q4,
        x_act,
        inv_opt,
        xl_packed,
    );
    for (&grp, xl_a) in active_groups.iter().zip(xl_packed.chunks_exact(ell)) {
        match inp.exp_spec.format {
            StrataExpertFormat::Q3kIq4Nl => {
                quantize_row_q8_k_fast(xl_a, sub_mut(sc.xl_q8_k, grp * super_stride, super_stride));
            }
            StrataExpertFormat::Nvfp4 => {
                quantize_row_q8_1(xl_a, sub_mut(sc.xl_q8_1, grp * block_stride, block_stride));
            }
        }
    }
    Ok(())
}

fn pool_group_yl(
    grp: usize,
    top_ids: &[usize],
    top_weights: &[f32],
    labels: &[u8],
    exp_yl: &[f32],
    ell: usize,
    pooled: &mut [f32],
) {
    pooled.fill(0.0);
    for ((&eid, &wi), src) in top_ids
        .iter()
        .zip(top_weights.iter())
        .zip(exp_yl.chunks_exact(ell))
    {
        if usize::from(super::num::copy_at(labels, eid, 0)) == grp {
            for (dst, &sv) in pooled.iter_mut().zip(src.iter()) {
                *dst = wi.mul_add(sv, *dst);
            }
        }
    }
}

pub(crate) fn project_pooled_u(
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
    active_groups: &[usize],
    block_stride: usize,
    block_out: &mut [f32],
) -> Result<()> {
    let width = inp.geom.n_embd;
    let top_k = inp.geom.n_expert_used;
    let ell = inp.exp_spec.latent_dim;
    let u_layer_off = inp.du_spec.checked_layer_u_offset(inp.exp_spec.layer)?;
    let u_bytes = inp.du_spec.u_group_bytes;
    let ids_ref = sub(sc.top_ids, 0, top_k);
    let ws_ref = sub(sc.top_weights, 0, top_k);
    let out_s = sub_mut(block_out, 0, width);
    let du_ggml_type = if inp.du_spec.is_q4 {
        STRATA_TYPE_Q4_0
    } else {
        STRATA_TYPE_Q8_0
    };

    if let Some(gpu) = inp.gpu.filter(|g| g.policy() == StrataGpuPolicy::ForceAll) {
        out_s.fill(0.0);
        let pooled = sub_mut(sc.xl_groups, 0, ell);
        let tmp_s = sub_mut(sc.u_tmp, 0, width);
        let res_du = inp.backend.resident_du_bytes()?;
        for &grp in active_groups {
            pool_group_yl(
                grp,
                ids_ref,
                ws_ref,
                inp.layer_labels,
                sc.exp_yl,
                ell,
                pooled,
            );
            let u_off = u_layer_off + (grp as u64) * (u_bytes as u64);
            let u_slice: &[u8] = if let Some(du_all) = res_du {
                sub(du_all, u64_to_usize(u_off), u_bytes)
            } else {
                let u_buf = sub_mut(&mut staging.u_group_buf, 0, u_bytes);
                inp.backend.read_du_range(u_off, u_buf)?;
                u_buf
            };
            run_linear_gemv_force_gpu(gpu, du_ggml_type, u_slice, ell, width, pooled, tmp_s)?;
            for (dst, &uv) in out_s.iter_mut().zip(tmp_s.iter()) {
                *dst += uv;
            }
        }
        return Ok(());
    }

    let n_act = active_groups.len();
    if n_act == 0 {
        out_s.fill(0.0);
        return Ok(());
    }
    let pooled = sub_mut(sc.xl_groups, 0, ell);
    let yl_packed = sub_mut(sc.xl_q8_1, 0, n_act * block_stride);
    for (&grp, q_dst) in active_groups
        .iter()
        .zip(yl_packed.chunks_exact_mut(block_stride))
    {
        pool_group_yl(
            grp,
            ids_ref,
            ws_ref,
            inp.layer_labels,
            sc.exp_yl,
            ell,
            pooled,
        );
        quantize_row_q8_1(pooled, q_dst);
    }
    let res_du = inp.backend.resident_du_bytes()?;
    if res_du.is_none() {
        inp.backend.read_du_groups_parallel(
            u_layer_off,
            u_bytes,
            active_groups,
            &mut staging.u_group_buf,
        )?;
    }
    let mut stack_u: [&[u8]; MASK_BITS] = [&[]; MASK_BITS];
    let mut heap_u: Vec<&[u8]> = Vec::new();
    let u_slices: &[&[u8]] = if n_act <= MASK_BITS {
        if let Some(du_all) = res_du {
            for (slot, &grp) in stack_u.iter_mut().zip(active_groups.iter()) {
                let off = u64_to_usize(u_layer_off + (grp as u64) * (u_bytes as u64));
                *slot = sub(du_all, off, u_bytes);
            }
        } else {
            for (slot, chunk) in stack_u
                .iter_mut()
                .zip(sub(&staging.u_group_buf, 0, n_act * u_bytes).chunks_exact(u_bytes))
            {
                *slot = chunk;
            }
        }
        sub(&stack_u, 0, n_act)
    } else if let Some(du_all) = res_du {
        heap_u.extend(active_groups.iter().map(|&grp| {
            let off = u64_to_usize(u_layer_off + (grp as u64) * (u_bytes as u64));
            sub(du_all, off, u_bytes)
        }));
        heap_u.as_slice()
    } else {
        heap_u.extend(sub(&staging.u_group_buf, 0, n_act * u_bytes).chunks_exact(u_bytes));
        heap_u.as_slice()
    };
    gemv_active_groups_u(u_slices, ell, width, inp.du_spec.is_q4, yl_packed, out_s);
    Ok(())
}

fn add_shared_expert(
    x: &[f32],
    inp: &MoeLayerInputs<'_>,
    sc: &mut MoeScratch<'_>,
    block_out: &mut [f32],
) -> Result<()> {
    let width = inp.geom.n_embd;
    let sh_ff = inp.geom.n_ff_shared;
    let x_act = sub(sc.x_q8_1, 0, width.div_euclid(Q8_BLOCK_ELEMS));
    let gate_s = sub_mut(sc.sh_gate, 0, sh_ff);
    if let Some(gpu) = inp.gpu.filter(|g| g.policy() == StrataGpuPolicy::ForceAll) {
        let up_s = sub_mut(sc.sh_up, 0, sh_ff);
        run_linear_gemv_force_gpu(
            gpu,
            inp.moe_w.shared_gate.ggml_type,
            inp.moe_w.shared_gate.slice(inp.layer_buf),
            width,
            sh_ff,
            x,
            gate_s,
        )?;
        run_linear_gemv_force_gpu(
            gpu,
            inp.moe_w.shared_up.ggml_type,
            inp.moe_w.shared_up.slice(inp.layer_buf),
            width,
            sh_ff,
            x,
            up_s,
        )?;
        for (gv, &uv) in gate_s.iter_mut().zip(up_s.iter()) {
            *gv = silu_f32(*gv) * uv;
        }
        let tmp_s = sub_mut(sc.u_tmp, 0, width);
        run_linear_gemv_force_gpu_f32(
            gpu,
            inp.moe_w.shared_down.ggml_type,
            inp.moe_w.shared_down.slice(inp.layer_buf),
            sh_ff,
            width,
            gate_s,
            tmp_s,
        )?;
        combine_shared_expert_down(x, inp, tmp_s, block_out);
        return Ok(());
    }
    gemv_swiglu_pair(
        StrataSharedInput {
            in_cols: width,
            x_f32: x,
            x_bf16: None,
            x_q8_1: Some(x_act),
        },
        SwigluPairSpec {
            gate_type: inp.moe_w.shared_gate.ggml_type,
            gate_weights: inp.moe_w.shared_gate.slice(inp.layer_buf),
            up_type: inp.moe_w.shared_up.ggml_type,
            up_weights: inp.moe_w.shared_up.slice(inp.layer_buf),
            out_rows: sh_ff,
        },
        gate_s,
    )?;
    let tmp_s = sub_mut(sc.u_tmp, 0, width);
    dispatch_linear_gemv_f32(
        inp.moe_w.shared_down.ggml_type,
        inp.moe_w.shared_down.slice(inp.layer_buf),
        sh_ff,
        width,
        gate_s,
        tmp_s,
    )?;
    combine_shared_expert_down(x, inp, tmp_s, block_out);
    Ok(())
}
