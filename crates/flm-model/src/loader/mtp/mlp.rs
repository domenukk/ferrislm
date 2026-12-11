//! Feed-forward (`DenseMlp` and routed/shared `MoeBlock`) loaders for `MTP` / `nextn` layers.

use std::sync::Arc;

use flm_common::{Error, ExpertId, LayerIdx, MlpKind, MlpSpec, Result, RoutingSpec};
use flm_safetensors::SafeTensors;

use super::{MTP_FUSION_FACTOR, MtpSafetensorsLoadRequest, require_linear};
use crate::{
    ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS,
    loader::{
        constants::{
            PROJ_DOWN, PROJ_GATE, PROJ_UP, ROUTER_8BIT_GROUP_SIZE, SUFFIX_BIASES, SUFFIX_SCALES,
            SUFFIX_WEIGHT, U32_BYTES,
        },
        layers::sibling_upload_ctx,
        tensors::{bytes_to_u32_vec, load_bf16_vec, load_tensor_as_f32},
    },
    model::MlpModule,
    modules::{
        dense_mlp::DenseMlp,
        linear::{QuantBuffer, QuantLinear},
        moe::{ExpertBundle, MoeBlock},
    },
};

pub(super) fn load_prefixed_mtp_mlp(
    req: &MtpSafetensorsLoadRequest<'_>,
    layer_prefix: &str,
    layer_idx: usize,
) -> Result<(MlpKind, MlpModule)> {
    let mlp_prefix = format!("{layer_prefix}.mlp.");
    let gate_router = format!("{mlp_prefix}gate.weight");
    let sparse_router = format!("{layer_prefix}.block_sparse_moe.gate.weight");
    if req.st.desc(&gate_router).is_some() || req.st.desc(&sparse_router).is_some() {
        let router_name = if req.st.desc(&gate_router).is_some() {
            gate_router
        } else {
            sparse_router
        };
        let moe = load_prefixed_moe(req, &mlp_prefix, &router_name, layer_idx)?;
        return Ok((MlpKind::Moe, MlpModule::Moe(moe)));
    }

    let dense_gate_w = format!("{mlp_prefix}{PROJ_GATE}{SUFFIX_WEIGHT}");
    let Some(gate_desc) = req.st.desc(&dense_gate_w) else {
        return Err(Error::MissingTensor(dense_gate_w));
    };
    let spec_dense = req.spec.mlp_cfgs.iter().find_map(|cfg| match cfg {
        MlpSpec::Dense(d) => Some(d),
        MlpSpec::Moe(_) => None,
    });
    let dense_inter = gate_desc
        .shape
        .as_slice()
        .first()
        .copied()
        .filter(|&rows| rows > 0)
        .or_else(|| spec_dense.map(|d| d.intermediate))
        .unwrap_or_else(|| req.hidden.saturating_mul(4));
    let use_geglu = spec_dense.is_some_and(|d| {
        matches!(
            d.act,
            flm_common::ActKind::Gelu | flm_common::ActKind::GeluTanh
        )
    });

    let sib_ctx = sibling_upload_ctx(req.context);
    let gate_proj = require_linear(
        req.st,
        &format!("{mlp_prefix}{PROJ_GATE}"),
        req.hidden,
        dense_inter,
        req.quant_gs,
        sib_ctx,
    )?;
    let up_proj = require_linear(
        req.st,
        &format!("{mlp_prefix}{PROJ_UP}"),
        req.hidden,
        dense_inter,
        req.quant_gs,
        sib_ctx,
    )?;
    let down_proj = require_linear(
        req.st,
        &format!("{mlp_prefix}{PROJ_DOWN}"),
        dense_inter,
        req.hidden,
        req.quant_gs,
        req.context,
    )?;
    let dense = DenseMlp::new(gate_proj, up_proj, down_proj).with_geglu(use_geglu);
    Ok((MlpKind::Dense, MlpModule::Dense(Box::new(dense))))
}

fn dequant_router_u32(
    st: &SafeTensors,
    weight_name: &str,
    rows: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    let base = weight_name
        .strip_suffix(SUFFIX_WEIGHT)
        .unwrap_or(weight_name);
    let words = bytes_to_u32_vec(&st.tensor_bytes(weight_name)?);
    let scales = load_bf16_vec(st, &format!("{base}{SUFFIX_SCALES}"))?;
    let biases = load_bf16_vec(st, &format!("{base}{SUFFIX_BIASES}"))?;
    let expected_words = rows.saturating_mul(hidden.div_euclid(U32_BYTES));
    if words.len() != expected_words {
        return Err(Error::Tensor(format!(
            "MTP router '{weight_name}' word count {} != expected {expected_words}",
            words.len()
        )));
    }
    let raw_bytes = bytemuck::cast_slice::<u32, u8>(&words);
    let mut out = Vec::with_capacity(rows.saturating_mul(hidden));
    for ((chunk, &scale), &bias) in raw_bytes
        .as_chunks::<ROUTER_8BIT_GROUP_SIZE>()
        .0
        .iter()
        .zip(scales.iter())
        .zip(biases.iter())
    {
        for &byte in chunk {
            out.push(scale * f32::from(byte) + bias);
        }
    }
    Ok(out)
}

fn quantize_f32_slice_to_linear(
    slice: &[f32],
    in_features: usize,
    out_features: usize,
    quant_gs: usize,
) -> Result<QuantLinear> {
    let q4 = flm_quant::quantize_affine4(
        slice,
        out_features,
        in_features,
        quant_gs,
        flm_quant::Estimator::RoundToNearest,
    )?;
    let scales: Vec<half::bf16> = q4.scales.into_iter().map(half::bf16::from_f32).collect();
    let biases: Vec<half::bf16> = q4.biases.into_iter().map(half::bf16::from_f32).collect();
    Ok(QuantLinear::from_buffers(
        in_features,
        out_features,
        quant_gs,
        QuantBuffer::Owned(q4.w_q.into()),
        QuantBuffer::Owned(scales.into()),
        QuantBuffer::Owned(biases.into()),
        None,
    ))
}

fn load_stacked_expert_proj_all(
    st: &Arc<SafeTensors>,
    base_name: &str,
    num_experts: usize,
    in_features: usize,
    out_features: usize,
    quant_gs: usize,
) -> Result<Vec<QuantLinear>> {
    let weight_name = format!("{base_name}{SUFFIX_WEIGHT}");
    let scales_name = format!("{base_name}{SUFFIX_SCALES}");
    let biases_name = format!("{base_name}{SUFFIX_BIASES}");
    if st.desc(&scales_name).is_some() {
        let mut out = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let eid = ExpertId::new(e);
            let range = st.row_range_u64(&weight_name, eid)?;
            let w_q = QuantBuffer::from_safetensors_range(st, range)?;
            let scales = QuantBuffer::from_safetensors_float_row(st, &scales_name, eid)?;
            let biases = if st.desc(&biases_name).is_some() {
                QuantBuffer::from_safetensors_float_row(st, &biases_name, eid)?
            } else {
                QuantBuffer::empty()
            };
            out.push(QuantLinear::from_buffers(
                in_features,
                out_features,
                quant_gs,
                w_q,
                scales,
                biases,
                None,
            ));
        }
        return Ok(out);
    }

    let all_f32 = load_tensor_as_f32(st, &weight_name)?;
    let per_expert = out_features.saturating_mul(in_features);
    let expected = num_experts.saturating_mul(per_expert);
    if all_f32.len() != expected {
        return Err(Error::InvalidShape(format!(
            "MTP stacked expert tensor '{weight_name}' has {} elems, expected {expected} ([{num_experts}, {out_features}, {in_features}])",
            all_f32.len()
        )));
    }
    let mut out = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let start = e.saturating_mul(per_expert);
        let slice = all_f32.get(start..start + per_expert).ok_or_else(|| {
            Error::InvalidShape(format!(
                "MTP expert {e} slice out of bounds in '{weight_name}'"
            ))
        })?;
        out.push(quantize_f32_slice_to_linear(
            slice,
            in_features,
            out_features,
            quant_gs,
        )?);
    }
    Ok(out)
}

fn load_prefixed_moe_experts(
    st: &Arc<SafeTensors>,
    mlp_prefix: &str,
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    quant_gs: usize,
) -> Result<Vec<ExpertBundle>> {
    let per_exp_gate0 = format!("{mlp_prefix}experts.0.{PROJ_GATE}{SUFFIX_WEIGHT}");
    if st.desc(&per_exp_gate0).is_some() {
        let mut bundles = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let up = require_linear(
                st,
                &format!("{mlp_prefix}experts.{e}.{PROJ_UP}"),
                hidden,
                moe_inter,
                quant_gs,
                None,
            )?;
            let gate = require_linear(
                st,
                &format!("{mlp_prefix}experts.{e}.{PROJ_GATE}"),
                hidden,
                moe_inter,
                quant_gs,
                None,
            )?;
            let down = require_linear(
                st,
                &format!("{mlp_prefix}experts.{e}.{PROJ_DOWN}"),
                moe_inter,
                hidden,
                quant_gs,
                None,
            )?;
            bundles.push(ExpertBundle::new(e, up, gate, down));
        }
        return Ok(bundles);
    }

    let fused_gate_up = format!("{mlp_prefix}experts.gate_up_proj{SUFFIX_WEIGHT}");
    if st.desc(&fused_gate_up).is_some() {
        let all_gu = load_tensor_as_f32(st, &fused_gate_up)?;
        let half = moe_inter.saturating_mul(hidden);
        let stride = half.saturating_mul(MTP_FUSION_FACTOR);
        if all_gu.len() != num_experts.saturating_mul(stride) {
            return Err(Error::InvalidShape(format!(
                "MTP fused '{fused_gate_up}' has {} elems, expected {}",
                all_gu.len(),
                num_experts.saturating_mul(stride)
            )));
        }
        let downs = load_stacked_expert_proj_all(
            st,
            &format!("{mlp_prefix}experts.{PROJ_DOWN}"),
            num_experts,
            moe_inter,
            hidden,
            quant_gs,
        )?;
        let mut bundles = Vec::with_capacity(num_experts);
        for (e, down) in downs.into_iter().enumerate() {
            let base = e.saturating_mul(stride);
            let gate_sl = all_gu
                .get(base..base + half)
                .ok_or_else(|| Error::InvalidShape("gate_up_proj gate slice OOB".to_owned()))?;
            let up_sl = all_gu
                .get(base + half..base + stride)
                .ok_or_else(|| Error::InvalidShape("gate_up_proj up slice OOB".to_owned()))?;
            let gate = quantize_f32_slice_to_linear(gate_sl, hidden, moe_inter, quant_gs)?;
            let up = quantize_f32_slice_to_linear(up_sl, hidden, moe_inter, quant_gs)?;
            bundles.push(ExpertBundle::new(e, up, gate, down));
        }
        return Ok(bundles);
    }

    let stacked_gate = format!("{mlp_prefix}experts.{PROJ_GATE}{SUFFIX_WEIGHT}");
    if st.desc(&stacked_gate).is_none() {
        return Err(Error::MissingTensor(stacked_gate));
    }
    let ups = load_stacked_expert_proj_all(
        st,
        &format!("{mlp_prefix}experts.{PROJ_UP}"),
        num_experts,
        hidden,
        moe_inter,
        quant_gs,
    )?;
    let gates = load_stacked_expert_proj_all(
        st,
        &format!("{mlp_prefix}experts.{PROJ_GATE}"),
        num_experts,
        hidden,
        moe_inter,
        quant_gs,
    )?;
    let downs = load_stacked_expert_proj_all(
        st,
        &format!("{mlp_prefix}experts.{PROJ_DOWN}"),
        num_experts,
        moe_inter,
        hidden,
        quant_gs,
    )?;
    Ok(ups
        .into_iter()
        .zip(gates)
        .zip(downs)
        .enumerate()
        .map(|(e, ((up, gate), down))| ExpertBundle::new(e, up, gate, down))
        .collect())
}

fn infer_mtp_moe_inter(st: &SafeTensors, mlp_prefix: &str, spec_default: usize) -> usize {
    if let Some(d) = st.desc(&format!("{mlp_prefix}experts.0.{PROJ_GATE}{SUFFIX_WEIGHT}"))
        && let Some(&rows) = d.shape.as_slice().first()
        && rows > 0
    {
        return rows;
    }
    if let Some(d) = st.desc(&format!("{mlp_prefix}experts.{PROJ_GATE}{SUFFIX_WEIGHT}"))
        && let Some(&rows) = d.shape.as_slice().get(1)
        && rows > 0
    {
        return rows;
    }
    if let Some(d) = st.desc(&format!("{mlp_prefix}experts.gate_up_proj{SUFFIX_WEIGHT}"))
        && let Some(&rows2) = d.shape.as_slice().get(1)
        && rows2 >= MTP_FUSION_FACTOR
    {
        return rows2.div_euclid(MTP_FUSION_FACTOR);
    }
    spec_default
}

fn load_prefixed_moe(
    req: &MtpSafetensorsLoadRequest<'_>,
    mlp_prefix: &str,
    router_name: &str,
    layer_idx: usize,
) -> Result<MoeBlock> {
    let spec_moe = req.spec.mlp_cfgs.iter().find_map(|cfg| match cfg {
        MlpSpec::Moe(m) => Some(m),
        MlpSpec::Dense(_) => None,
    });
    let router_desc = req
        .st
        .desc(router_name)
        .ok_or_else(|| Error::MissingTensor(router_name.to_owned()))?;
    let num_experts = router_desc
        .shape
        .as_slice()
        .first()
        .copied()
        .filter(|&n| n > 0)
        .or_else(|| spec_moe.map(|m| m.n_routed.get()))
        .ok_or_else(|| Error::InvalidShape(format!("MTP router '{router_name}' has zero rows")))?;
    let moe_inter = infer_mtp_moe_inter(
        req.st,
        mlp_prefix,
        spec_moe.map_or(req.hidden, |m| m.intermediate),
    );

    let gate_weight = if router_desc.dtype == flm_common::DType::U32 {
        dequant_router_u32(req.st, router_name, num_experts, req.hidden)?
    } else {
        load_bf16_vec(req.st, router_name)?
    };
    let expert_bias = [
        format!("{mlp_prefix}gate.expert_bias"),
        format!("{mlp_prefix}gate.e_score_correction_bias"),
    ]
    .into_iter()
    .find(|name| req.st.desc(name).is_some())
    .map_or_else(|| Ok(Vec::new()), |name| load_bf16_vec(req.st, &name))?;

    let shared_pfx_opt = [
        format!("{mlp_prefix}shared_expert."),
        format!("{mlp_prefix}shared_experts."),
    ]
    .into_iter()
    .find(|cand| {
        req.st
            .desc(&format!("{cand}{PROJ_UP}{SUFFIX_WEIGHT}"))
            .is_some()
    });
    let (shared_up, shared_gate, shared_down) = if let Some(spfx) = shared_pfx_opt {
        let shared_inter = req
            .st
            .desc(&format!("{spfx}{PROJ_UP}{SUFFIX_WEIGHT}"))
            .and_then(|d| d.shape.as_slice().first().copied())
            .filter(|&r| r > 0)
            .or_else(|| spec_moe.and_then(|m| m.shared.as_ref().map(|s| s.intermediate)))
            .unwrap_or(moe_inter);
        let sib_ctx = sibling_upload_ctx(req.context);
        (
            require_linear(
                req.st,
                &format!("{spfx}{PROJ_UP}"),
                req.hidden,
                shared_inter,
                req.quant_gs,
                sib_ctx,
            )?,
            require_linear(
                req.st,
                &format!("{spfx}{PROJ_GATE}"),
                req.hidden,
                shared_inter,
                req.quant_gs,
                sib_ctx,
            )?,
            require_linear(
                req.st,
                &format!("{spfx}{PROJ_DOWN}"),
                shared_inter,
                req.hidden,
                req.quant_gs,
                req.context,
            )?,
        )
    } else {
        (
            QuantLinear::zeros_with_group_size(req.hidden, 0, req.quant_gs),
            QuantLinear::zeros_with_group_size(req.hidden, 0, req.quant_gs),
            QuantLinear::zeros_with_group_size(0, req.hidden, req.quant_gs),
        )
    };

    let seg_name = format!("{mlp_prefix}shared_expert_gate{SUFFIX_WEIGHT}");
    let shared_expert_gate = if let Some(seg_desc) = req.st.desc(&seg_name) {
        if seg_desc.dtype == flm_common::DType::U32 {
            Some(dequant_router_u32(req.st, &seg_name, 1, req.hidden)?)
        } else {
            Some(load_bf16_vec(req.st, &seg_name)?)
        }
    } else {
        None
    };

    let experts = load_prefixed_moe_experts(
        req.st,
        mlp_prefix,
        num_experts,
        req.hidden,
        moe_inter,
        req.quant_gs,
    )?;

    let mut moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )?;
    moe.layer_id = LayerIdx::new(layer_idx);
    if let Some(m) = spec_moe {
        moe.top_k = m.top_k.get().min(num_experts);
        match &m.routing {
            RoutingSpec::SigmoidGroupTopK(s) => {
                moe.n_group = s.n_group;
                moe.topk_group = s.topk_group;
                moe.routed_scaling = s.scaling;
                moe.is_softmax_routing = false;
                moe.norm_topk = s.norm_topk;
            }
            RoutingSpec::SoftmaxTopK(s) => {
                moe.n_group = ROUTING_NUM_GROUPS;
                moe.topk_group = ROUTING_TOPK_GROUPS;
                moe.routed_scaling = 1.0;
                moe.is_softmax_routing = true;
                moe.norm_topk = s.norm_topk;
            }
            RoutingSpec::SigmoidTopK(s) => {
                moe.n_group = ROUTING_NUM_GROUPS;
                moe.topk_group = ROUTING_TOPK_GROUPS;
                moe.is_softmax_routing = false;
                moe.norm_topk = s.norm_topk;
            }
        }
    }
    if let Some(seg) = shared_expert_gate {
        moe.shared_expert_gate = Some(seg);
        moe.is_softmax_routing = true;
        moe.routed_scaling = 1.0;
    }
    Ok(moe)
}
