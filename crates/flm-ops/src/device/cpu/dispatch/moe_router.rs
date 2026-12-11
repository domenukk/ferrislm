//! CPU dispatch for Mixture of Experts router and dispatch gather/scatter kernels.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, slice_prefix, write_f32_slice,
    write_u32_slice,
};
use crate::kernels::{
    moe::{
        MoeCombineParams, NUM_EXPERTS, RouterParams, SortParams, TOPK, moe_combine_cpu,
        router_sigmoid_group_cpu, sort_by_expert_cpu, unsort_cpu,
    },
    prerouter::{PrerouterCpuInputs, PrerouterParams, prerouter_cpu},
    router::{
        FusedRouterParams, MoeTopkRadixParams, ROUTER_FLAG_LOGIT_BIAS, ROUTER_FLAG_SOFTMAX,
        RouterSingleDispatchCpuInputs, SoftmaxTopkParams, moe_topk_radix_select_cpu,
        router_gemv_logits_cpu, router_single_dispatch_cpu, router_softmax_topk_cpu,
    },
};

pub(super) fn dispatch_moe_router(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: RouterParams = extract_params(params)?;
    let logits_ref = get_binding(bindings, 0)?;
    let bias_ref = get_binding(bindings, 1)?;
    let idx_ref = get_binding(bindings, 2)?;
    let out_weights_ref = get_binding(bindings, 3)?;
    let logits = read_f32_vec(logits_ref)?;
    let expert_bias = read_f32_vec(bias_ref)?;
    let mut out_indices = [0u32; TOPK];
    let mut out_weights = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        &logits,
        &expert_bias,
        p.routed_scaling,
        p.topk_group as usize,
        &mut out_indices,
        &mut out_weights,
    );
    write_u32_slice(idx_ref, &out_indices)?;
    write_f32_slice(out_weights_ref, &out_weights)
}

const DEVICE_LUT_MISS_BIT: u32 = 0x8000_0000;
const DEVICE_LUT_SLOT_MASK: u32 = 0x7FFF_FFFF;

pub(super) fn dispatch_router_resolve_slots(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::sampling::RouterResolveParams = extract_params(params)?;
    let indices_ref = get_binding(bindings, 0)?;
    let lut_ref = get_binding(bindings, 1)?;
    let slots_ref = get_binding(bindings, 2)?;
    let masks_ref = get_binding(bindings, 3)?;
    let router_indices = read_u32_vec(indices_ref)?;
    let residency_lut = read_u32_vec(lut_ref)?;
    let mut router_slots = read_u32_vec(slots_ref)?;
    let mut out_masks = read_u32_vec(masks_ref)?;
    for mask in out_masks.iter_mut().take(3) {
        *mask = 0;
    }
    let renormalize_weights =
        (p.top_k & crate::kernels::sampling::ROUTER_RESOLVE_SOFT_MISS_BIT) != 0;
    let top_k = (p.top_k & DEVICE_LUT_SLOT_MASK) as usize;
    let layer_idx = p.layer_idx as usize;
    let lut_stride = p.lut_stride as usize;
    for tid in 0..top_k {
        let expert_id = router_indices.get(tid).map_or(0, |&v| v as usize);
        let lut_idx = layer_idx
            .saturating_mul(lut_stride)
            .saturating_add(expert_id);
        let entry = residency_lut
            .get(lut_idx)
            .copied()
            .unwrap_or(DEVICE_LUT_MISS_BIT);
        if (entry & DEVICE_LUT_MISS_BIT) != 0 {
            if let Some(slot_out) = router_slots.get_mut(tid) {
                *slot_out = DEVICE_LUT_MISS_BIT;
            }
            if tid < 32
                && let Some(m0) = out_masks.get_mut(0)
            {
                *m0 |= 1u32 << tid;
            }
        } else {
            let slot_id = entry & DEVICE_LUT_SLOT_MASK;
            if let Some(slot_out) = router_slots.get_mut(tid) {
                *slot_out = slot_id;
            }
            if p.slots_per_chunk > 0 {
                let chunk_idx = slot_id.div_euclid(p.slots_per_chunk);
                if chunk_idx < 32 {
                    if let Some(m1) = out_masks.get_mut(1) {
                        *m1 |= 1u32 << chunk_idx;
                    }
                } else if chunk_idx < 64
                    && let Some(m2) = out_masks.get_mut(2)
                {
                    *m2 |= 1u32 << (chunk_idx - 32);
                }
            }
        }
    }
    write_u32_slice(slots_ref, &router_slots)?;
    write_u32_slice(masks_ref, &out_masks)?;
    if renormalize_weights
        && let Some(&miss_mask) = out_masks.first()
        && miss_mask != 0
        && let Ok(weights_ref) = get_binding(bindings, 4)
    {
        let mut weights = read_f32_vec(weights_ref)?;
        let active_k = top_k.min(weights.len());
        let mut total_w = 0.0f32;
        let mut hit_w = 0.0f32;
        for (tid, &w) in weights.iter().enumerate().take(active_k) {
            total_w += w;
            if (miss_mask & (1u32 << tid)) == 0 {
                hit_w += w;
            }
        }
        for (tid, w_slot) in weights.iter_mut().enumerate().take(active_k) {
            if (miss_mask & (1u32 << tid)) != 0 {
                *w_slot = 0.0;
            } else if hit_w > 1e-6 {
                *w_slot *= total_w / hit_w;
            }
        }
        write_f32_slice(weights_ref, &weights)?;
    }
    Ok(())
}

pub(super) fn dispatch_fused_moe_router(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: FusedRouterParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let gate_weight_ref = get_binding(bindings, 1)?;
    let bias_ref = get_binding(bindings, 2)?;
    let idx_ref = get_binding(bindings, 3)?;
    let out_weights_ref = get_binding(bindings, 4)?;
    let x = read_f32_vec(x_ref)?;
    let gate_weight = read_f32_vec(gate_weight_ref)?;
    let expert_bias = read_f32_vec(bias_ref)?;
    let is_softmax = (p.is_softmax & ROUTER_FLAG_SOFTMAX) != 0;
    let has_logit_bias = (p.is_softmax & ROUTER_FLAG_LOGIT_BIAS) != 0;
    if is_softmax {
        let num_experts = if p.num_experts > 0 {
            p.num_experts as usize
        } else {
            NUM_EXPERTS
        };
        let top_k = if p.top_k > 0 { p.top_k as usize } else { TOPK };
        let h_dim = p.hidden_dim as usize;
        let mut logits = vec![0.0f32; num_experts];
        router_gemv_logits_cpu(
            slice_prefix(&x, h_dim)?,
            slice_prefix(&gate_weight, num_experts * h_dim)?,
            h_dim,
            &mut logits,
        );
        if has_logit_bias {
            for (l, &b) in logits.iter_mut().zip(expert_bias.iter()) {
                *l += b;
            }
        }
        let mut out_indices = vec![0u32; top_k];
        let mut out_weights = vec![0.0f32; top_k];
        router_softmax_topk_cpu(&logits, top_k, true, &mut out_indices, &mut out_weights);
        for idx in &mut out_indices {
            *idx += p.slot_base;
        }
        for w in &mut out_weights {
            *w *= p.routed_scaling;
        }
        write_u32_slice(idx_ref, &out_indices)?;
        return write_f32_slice(out_weights_ref, &out_weights);
    }
    let mut out_indices = [0u32; TOPK];
    let mut out_weights = [0.0f32; TOPK];
    let mut inputs = RouterSingleDispatchCpuInputs {
        x: &x,
        gate_weight: &gate_weight,
        expert_bias: &expert_bias,
        hidden_dim: p.hidden_dim as usize,
        routed_scaling: p.routed_scaling,
        topk_group: p.topk_group as usize,
        out_indices: &mut out_indices,
        out_weights: &mut out_weights,
    };
    router_single_dispatch_cpu(&mut inputs);
    write_u32_slice(idx_ref, &out_indices)?;
    write_f32_slice(out_weights_ref, &out_weights)
}

pub(super) fn dispatch_router_gemv_logits(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: FusedRouterParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let gate_weight_ref = get_binding(bindings, 1)?;
    let out_logits_ref = get_binding(bindings, 2)?;
    let x = read_f32_vec(x_ref)?;
    let gate_weight = read_f32_vec(gate_weight_ref)?;
    let num_experts = if p.num_experts > 0 {
        p.num_experts as usize
    } else {
        NUM_EXPERTS
    };
    let h_dim = p.hidden_dim as usize;
    let mut out_logits = vec![0.0f32; num_experts];
    router_gemv_logits_cpu(
        slice_prefix(&x, h_dim)?,
        slice_prefix(&gate_weight, num_experts * h_dim)?,
        h_dim,
        &mut out_logits,
    );
    write_f32_slice(out_logits_ref, &out_logits)
}

pub(super) fn dispatch_router_topk_group_select(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: FusedRouterParams = extract_params(params)?;
    let logits_ref = get_binding(bindings, 0)?;
    let bias_ref = get_binding(bindings, 1)?;
    let idx_ref = get_binding(bindings, 2)?;
    let out_weights_ref = get_binding(bindings, 3)?;
    let logits = read_f32_vec(logits_ref)?;
    let expert_bias = read_f32_vec(bias_ref)?;
    let num_experts = if p.num_experts > 0 {
        p.num_experts as usize
    } else {
        NUM_EXPERTS
    };
    let top_k = if p.top_k > 0 { p.top_k as usize } else { TOPK };
    let logits_slice = logits.get(..num_experts).unwrap_or(&logits);
    let bias_slice = expert_bias.get(..num_experts).unwrap_or(&expert_bias);
    let is_softmax = (p.is_softmax & ROUTER_FLAG_SOFTMAX) != 0;
    let has_logit_bias = (p.is_softmax & ROUTER_FLAG_LOGIT_BIAS) != 0;
    if is_softmax {
        let shifted: Vec<f32>;
        let eff_logits: &[f32] = if has_logit_bias {
            shifted = logits_slice
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let b = match bias_slice.get(i) {
                        Some(&val) => val,
                        None => 0.0,
                    };
                    v + b
                })
                .collect();
            &shifted
        } else {
            logits_slice
        };
        let mut out_indices = vec![0u32; top_k];
        let mut out_weights = vec![0.0f32; top_k];
        router_softmax_topk_cpu(eff_logits, top_k, true, &mut out_indices, &mut out_weights);
        for idx in &mut out_indices {
            *idx += p.slot_base;
        }
        for w in &mut out_weights {
            *w *= p.routed_scaling;
        }
        write_u32_slice(idx_ref, &out_indices)?;
        return write_f32_slice(out_weights_ref, &out_weights);
    }
    let mut out_indices = [0u32; TOPK];
    let mut out_weights = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        logits_slice,
        bias_slice,
        p.routed_scaling,
        p.topk_group as usize,
        &mut out_indices,
        &mut out_weights,
    );
    for idx in &mut out_indices {
        *idx += p.slot_base;
    }
    write_u32_slice(idx_ref, out_indices.get(..top_k).unwrap_or(&out_indices))?;
    write_f32_slice(
        out_weights_ref,
        out_weights.get(..top_k).unwrap_or(&out_weights),
    )
}

pub(super) fn dispatch_softmax_topk(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: SoftmaxTopkParams = extract_params(params)?;
    let logits_ref = get_binding(bindings, 0)?;
    let idx_ref = get_binding(bindings, 1)?;
    let weights_ref = get_binding(bindings, 2)?;
    let logits = read_f32_vec(logits_ref)?;
    let logits_slice = slice_prefix(&logits, p.num_experts as usize)?;
    let top_k = p.top_k as usize;
    let mut out_indices = vec![0u32; top_k];
    let mut out_weights = vec![0.0f32; top_k];
    router_softmax_topk_cpu(
        logits_slice,
        top_k,
        p.norm_topk != 0,
        &mut out_indices,
        &mut out_weights,
    );
    write_u32_slice(idx_ref, &out_indices)?;
    write_f32_slice(weights_ref, &out_weights)
}

pub(super) fn dispatch_moe_topk_radix_select(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MoeTopkRadixParams = extract_params(params)?;
    let logits_ref = get_binding(bindings, 0)?;
    let idx_ref = get_binding(bindings, 1)?;
    let weights_ref = get_binding(bindings, 2)?;
    let logits = read_f32_vec(logits_ref)?;
    let logits_slice = slice_prefix(&logits, p.num_experts as usize)?;
    let top_k = p.top_k as usize;
    let mut out_indices = vec![0u32; top_k];
    let mut out_weights = vec![0.0f32; top_k];
    if p.norm_topk != 0 {
        router_softmax_topk_cpu(
            logits_slice,
            top_k,
            true,
            &mut out_indices,
            &mut out_weights,
        );
    } else {
        moe_topk_radix_select_cpu(logits_slice, top_k, &mut out_indices, &mut out_weights);
    }
    write_u32_slice(idx_ref, &out_indices)?;
    write_f32_slice(weights_ref, &out_weights)
}

pub(super) fn dispatch_sort_by_expert(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: SortParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let order_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_ref)?;
    let order = read_u32_vec(order_ref)?;
    let mut out_x = vec![0.0f32; p.total_tokens as usize * p.hidden_dim as usize];
    sort_by_expert_cpu(&in_x, &order, p.hidden_dim as usize, &mut out_x);
    write_f32_slice(out_ref, &out_x)
}

pub(super) fn dispatch_unsort(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: SortParams = extract_params(params)?;
    let in_tokens_ref = get_binding(bindings, 0)?;
    let inv_order_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_tokens_ref)?;
    let inv_order = read_u32_vec(inv_order_ref)?;
    let mut out_x = vec![0.0f32; p.total_tokens as usize * p.hidden_dim as usize];
    unsort_cpu(&in_x, &inv_order, p.hidden_dim as usize, &mut out_x);
    write_f32_slice(out_ref, &out_x)
}

pub(super) fn dispatch_moe_combine(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MoeCombineParams = extract_params(params)?;
    let exp_ref = get_binding(bindings, 0)?;
    let weights_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let expert_outputs = read_f32_vec(exp_ref)?;
    let weights = read_f32_vec(weights_ref)?;
    let total_elems = p.total_tokens as usize * p.hidden_dim as usize;
    let mut combined = vec![0.0f32; total_elems];
    moe_combine_cpu(
        &expert_outputs,
        &weights,
        p.total_tokens as usize,
        p.top_k as usize,
        p.hidden_dim as usize,
        &mut combined,
    );
    let out = if p.add_to_output != 0 {
        let existing = read_f32_vec(out_ref)?;
        let scale = if p.use_shared_gate != 0 && bindings.len() >= 5 {
            let in_x = read_f32_vec(get_binding(bindings, 3)?)?;
            let gate_w = read_f32_vec(get_binding(bindings, 4)?)?;
            let dot: f32 = in_x.iter().zip(&gate_w).map(|(&a, &b)| a * b).sum();
            1.0 / (1.0 + (-dot).exp())
        } else {
            1.0f32
        };
        existing
            .iter()
            .zip(&combined)
            .map(|(&e, &c)| e * scale + c)
            .collect()
    } else {
        combined
    };
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_prerouter(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: PrerouterParams = extract_params(params)?;
    let in_feats_ref = get_binding(bindings, 0)?;
    let w_init_ref = get_binding(bindings, 1)?;
    let w_fc1_ref = get_binding(bindings, 2)?;
    let w_fc2_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;

    let in_feats = read_f32_vec(in_feats_ref)?;
    let w_init = read_f32_vec(w_init_ref)?;
    let w_fc1 = read_f32_vec(w_fc1_ref)?;
    let w_fc2 = read_f32_vec(w_fc2_ref)?;

    let feat_dim = p.feat_dim as usize;
    let hidden_dim = p.hidden_dim as usize;
    let num_experts = p.num_experts as usize;

    let mut out_logits = vec![0.0f32; num_experts];
    let mut inputs = PrerouterCpuInputs {
        in_feats: slice_prefix(&in_feats, feat_dim)?,
        w_init: slice_prefix(&w_init, num_experts * feat_dim)?,
        w_fc1: slice_prefix(&w_fc1, hidden_dim * feat_dim)?,
        w_fc2: slice_prefix(&w_fc2, num_experts * hidden_dim)?,
        feat_dim,
        hidden_dim,
        num_experts,
        out_logits: &mut out_logits,
    };
    prerouter_cpu(&mut inputs);
    write_f32_slice(out_ref, &out_logits)
}
