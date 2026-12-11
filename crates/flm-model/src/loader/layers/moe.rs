//! Mixture-of-Experts (`MoE`) router, shared-expert, and routed-expert bundle loaders.

use std::sync::Arc;

use flm_common::{DType, ExpertId, ExpertLayout, LayerIdx, Result};
use flm_safetensors::SafeTensors;
use flm_stream::{ExpertStore, Projection, WeightPart};
use gpu_compute::ComputeDevice;

use super::{
    super::{
        constants::{
            PREFIX_BARE_LAYERS, PREFIX_LANGUAGE_MODEL_LAYERS, PREFIX_LAYERS, PREFIX_MLP,
            PREFIX_MODEL_LANGUAGE_MODEL_LAYERS, PREFIX_SHARED_EXPERT, PREFIX_SHARED_EXPERTS,
            PROJ_DOWN, PROJ_GATE, PROJ_UP, ROUTER_8BIT_GROUP_SIZE, SUFFIX_BIASES,
            SUFFIX_BLOCK_SPARSE_MOE_GATE, SUFFIX_BLOCK_SPARSE_MOE_GATE_WEIGHT, SUFFIX_EXPERT_BIAS,
            SUFFIX_GATE_WEIGHT, SUFFIX_SCALES, SUFFIX_WEIGHT, TENSOR_SHARED_EXPERT_GATE, U32_BYTES,
        },
        tensors::{bytes_to_u32_vec, load_bf16_vec, load_quant_linear_with_context},
    },
    maybe_repack_resident_quant_linear, sibling_upload_ctx,
};
use crate::modules::{
    linear::{QuantBuffer, QuantLinear},
    moe::{ExpertBundle, MoeBlock},
};

const PREFIX_LANGUAGE_SHORT_LAYERS: &str = "language.model.layers.";
const SHARED_EXPERT_GATE_ROWS: usize = 1;
const SHARED_GATE_ROUTED_SCALING: f32 = 1.0;
const ERR_ROUTER_SCALES_END: &str = "Unexpected end of router scales";
const ERR_ROUTER_BIASES_END: &str = "Unexpected end of router biases";

pub(crate) struct MoeLoadParams<'a> {
    pub(crate) st: &'a Arc<SafeTensors>,
    pub(crate) expert_store: &'a ExpertStore,
    pub(crate) layer_idx: usize,
    pub(crate) hidden: usize,
    pub(crate) num_experts: usize,
    pub(crate) moe_inter: usize,
    pub(crate) shared_inter: usize,
    pub(crate) quant_gs: usize,
    pub(crate) context: Option<&'a Arc<dyn ComputeDevice>>,
    pub(crate) n_group: usize,
    pub(crate) topk_group: usize,
}

#[derive(Clone, Copy)]
struct ExpertProjShape {
    in_features: usize,
    out_features: usize,
    group_size: usize,
}

fn quantize_float_expert_range(
    st: &SafeTensors,
    weight_name: &str,
    range: std::ops::Range<u64>,
    shape: ExpertProjShape,
) -> Result<(
    QuantBuffer<u32>,
    QuantBuffer<half::bf16>,
    QuantBuffer<half::bf16>,
)> {
    let desc = st.desc(weight_name).ok_or_else(|| {
        flm_common::Error::Tensor(format!("Tensor '{weight_name}' not found in safetensors"))
    })?;
    let raw_len = usize::try_from(range.end.saturating_sub(range.start)).map_err(|err| {
        flm_common::Error::Tensor(format!(
            "Expert tensor '{weight_name}' byte length overflow: {err}"
        ))
    })?;
    let mut raw = vec![0u8; raw_len];
    st.source().read_exact_at_u64(range.start, &mut raw)?;
    let numel = shape.out_features.saturating_mul(shape.in_features);
    let mut dense = vec![0.0_f32; numel];
    match desc.dtype {
        DType::F32 => {
            for (dst, &chunk) in dense.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(chunk);
            }
        }
        DType::BF16 => {
            for (dst, &chunk) in dense.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = half::bf16::from_le_bytes(chunk).to_f32();
            }
        }
        DType::F16 => {
            for (dst, &chunk) in dense.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = half::f16::from_le_bytes(chunk).to_f32();
            }
        }
        other => {
            return Err(flm_common::Error::Tensor(format!(
                "Unsupported unquantized MoE expert dtype {other:?} for '{weight_name}'"
            )));
        }
    }
    let q4 = flm_quant::quantize_affine4(
        &dense,
        shape.out_features,
        shape.in_features,
        shape.group_size,
        flm_quant::Estimator::RoundToNearest,
    )?;
    let scales: Vec<half::bf16> = q4.scales.into_iter().map(half::bf16::from_f32).collect();
    let biases: Vec<half::bf16> = q4.biases.into_iter().map(half::bf16::from_f32).collect();
    Ok((
        QuantBuffer::Owned(q4.w_q.into()),
        QuantBuffer::Owned(scales.into()),
        QuantBuffer::Owned(biases.into()),
    ))
}

fn load_expert_proj(
    st: &Arc<SafeTensors>,
    expert_store: &ExpertStore,
    layer_idx: LayerIdx,
    proj: Projection,
    expert_id: ExpertId,
    shape: ExpertProjShape,
) -> Result<QuantLinear> {
    let (w_q, scales, biases) = match expert_store.layout() {
        ExpertLayout::PerExpert => {
            let mut weight_name =
                expert_store.tensor_name_for_expert(layer_idx, expert_id, proj, WeightPart::Weight);
            let mut scales_name =
                expert_store.tensor_name_for_expert(layer_idx, expert_id, proj, WeightPart::Scales);
            let mut biases_name =
                expert_store.tensor_name_for_expert(layer_idx, expert_id, proj, WeightPart::Biases);
            if st.desc(&weight_name).is_none() {
                let proj_seg = match proj {
                    Projection::Gate => PROJ_GATE,
                    Projection::Up => PROJ_UP,
                    Projection::Down => PROJ_DOWN,
                };
                for pfx in [
                    PREFIX_LANGUAGE_SHORT_LAYERS,
                    PREFIX_LANGUAGE_MODEL_LAYERS,
                    PREFIX_MODEL_LANGUAGE_MODEL_LAYERS,
                ] {
                    let base = format!(
                        "{pfx}{}{PREFIX_MLP}experts.{}.{proj_seg}",
                        layer_idx.get(),
                        expert_id.get()
                    );
                    let cand_w = format!("{base}{SUFFIX_WEIGHT}");
                    if st.desc(&cand_w).is_some() {
                        weight_name = cand_w;
                        scales_name = format!("{base}{SUFFIX_SCALES}");
                        biases_name = format!("{base}{SUFFIX_BIASES}");
                        break;
                    }
                }
            }

            if let Some(native) = super::super::affine_bits::try_load_affine_bits_quant_linear(
                st,
                (&weight_name, &scales_name, &biases_name),
                (shape.in_features, shape.out_features, shape.group_size),
            )? {
                return Ok(native);
            }

            let range = st.tensor_file_range_u64(&weight_name)?;
            if st.desc(&scales_name).is_some() {
                let w_q = QuantBuffer::from_safetensors_range(st, range)?;
                let scales = QuantBuffer::from_safetensors_float(st, &scales_name)?;
                let biases = if st.desc(&biases_name).is_some() {
                    QuantBuffer::from_safetensors_float(st, &biases_name)?
                } else {
                    QuantBuffer::empty()
                };
                (w_q, scales, biases)
            } else {
                quantize_float_expert_range(st, &weight_name, range, shape)?
            }
        }
        ExpertLayout::Stacked | ExpertLayout::ContiguousBundle => {
            let mut weight_name = expert_store.tensor_name(layer_idx, proj, WeightPart::Weight);
            let mut scales_name = expert_store.tensor_name(layer_idx, proj, WeightPart::Scales);
            let mut biases_name = expert_store.tensor_name(layer_idx, proj, WeightPart::Biases);
            if st.desc(&weight_name).is_none() {
                let proj_seg = match proj {
                    Projection::Gate => PROJ_GATE,
                    Projection::Up => PROJ_UP,
                    Projection::Down => PROJ_DOWN,
                };
                let q4_base = format!(
                    "{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{}{PREFIX_MLP}experts.{proj_seg}",
                    layer_idx.get()
                );
                let q4_w = format!("{q4_base}{SUFFIX_WEIGHT}");
                if st.desc(&q4_w).is_some() {
                    weight_name = q4_w;
                    scales_name = format!("{q4_base}{SUFFIX_SCALES}");
                    biases_name = format!("{q4_base}{SUFFIX_BIASES}");
                }
            }

            if let Some(native) = super::super::affine_bits::try_load_affine_bits_stacked_expert(
                st,
                (&weight_name, &scales_name, &biases_name),
                expert_id,
                (shape.in_features, shape.out_features, shape.group_size),
            )? {
                return Ok(native);
            }

            let range = st.row_range_u64(&weight_name, expert_id)?;
            if st.desc(&scales_name).is_some() {
                let w_q = QuantBuffer::from_safetensors_range(st, range)?;
                let scales = QuantBuffer::from_safetensors_float_row(st, &scales_name, expert_id)?;
                let biases = if st.desc(&biases_name).is_some() {
                    QuantBuffer::from_safetensors_float_row(st, &biases_name, expert_id)?
                } else {
                    QuantBuffer::empty()
                };
                (w_q, scales, biases)
            } else {
                quantize_float_expert_range(st, &weight_name, range, shape)?
            }
        }
    };

    Ok(QuantLinear::from_buffers(
        shape.in_features,
        shape.out_features,
        shape.group_size,
        w_q,
        scales,
        biases,
        None,
    ))
}

fn load_expert_bundles(
    params: &MoeLoadParams<'_>,
    layer_id: LayerIdx,
) -> Result<Vec<ExpertBundle>> {
    let up_gate_shape = ExpertProjShape {
        in_features: params.hidden,
        out_features: params.moe_inter,
        group_size: params.quant_gs,
    };
    let down_shape = ExpertProjShape {
        in_features: params.moe_inter,
        out_features: params.hidden,
        group_size: params.quant_gs,
    };

    let mut experts = Vec::with_capacity(params.num_experts);
    for e in 0..params.num_experts {
        let expert_id = ExpertId::new(e);
        let load_p = |proj, sh| {
            load_expert_proj(
                params.st,
                params.expert_store,
                layer_id,
                proj,
                expert_id,
                sh,
            )
        };
        let up_proj = load_p(Projection::Up, up_gate_shape)?;
        let gate_proj = load_p(Projection::Gate, up_gate_shape)?;
        let down_proj = load_p(Projection::Down, down_shape)?;
        experts.push(ExpertBundle::new(e, up_proj, gate_proj, down_proj));
    }
    Ok(experts)
}

fn dequant_affine_8bit_router(
    w_words: &[u32],
    scales: &[f32],
    biases: &[f32],
    (num_experts, hidden, group_size): (usize, usize, usize),
) -> Result<Vec<f32>> {
    let expected_words = num_experts * hidden.div_euclid(U32_BYTES);
    if w_words.len() != expected_words {
        return Err(flm_common::Error::Tensor(format!(
            "Router gate weight word count mismatch: expected {expected_words}, got {}",
            w_words.len()
        )));
    }
    let groups_per_expert = hidden.div_euclid(group_size);
    let expected_groups = num_experts * groups_per_expert;
    if scales.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Router gate scales count mismatch: expected {expected_groups}, got {}",
            scales.len()
        )));
    }
    if biases.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Router gate biases count mismatch: expected {expected_groups}, got {}",
            biases.len()
        )));
    }

    let w_bytes = bytemuck::cast_slice::<u32, u8>(w_words);
    let mut gate_f32 = Vec::with_capacity(num_experts * hidden);
    let mut scales_iter = scales.iter();
    let mut biases_iter = biases.iter();

    for chunk in w_bytes.chunks_exact(group_size) {
        let scale = *scales_iter
            .next()
            .ok_or_else(|| flm_common::Error::Tensor(ERR_ROUTER_SCALES_END.to_owned()))?;
        let bias = *biases_iter
            .next()
            .ok_or_else(|| flm_common::Error::Tensor(ERR_ROUTER_BIASES_END.to_owned()))?;
        for &byte_val in chunk {
            gate_f32.push(scale * f32::from(byte_val) + bias);
        }
    }

    Ok(gate_f32)
}

fn resolve_moe_mlp_prefix(st: &SafeTensors, layer_idx: usize) -> String {
    for layer_pfx in [
        PREFIX_LANGUAGE_MODEL_LAYERS,
        PREFIX_LANGUAGE_SHORT_LAYERS,
        PREFIX_MODEL_LANGUAGE_MODEL_LAYERS,
    ] {
        let cand = format!("{layer_pfx}{layer_idx}{PREFIX_MLP}");
        if st.desc(&format!("{cand}{SUFFIX_GATE_WEIGHT}")).is_some() {
            return cand;
        }
    }
    format!("{PREFIX_LAYERS}{layer_idx}{PREFIX_MLP}")
}

fn resolve_moe_gate_weight(
    st: &SafeTensors,
    prefix: &str,
    layer_idx: usize,
    num_experts: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    let gate_candidates = [
        format!("{prefix}{SUFFIX_GATE_WEIGHT}"),
        format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{layer_idx}{PREFIX_MLP}{SUFFIX_GATE_WEIGHT}"),
        format!("{PREFIX_LAYERS}{layer_idx}{SUFFIX_BLOCK_SPARSE_MOE_GATE_WEIGHT}"),
        format!("{PREFIX_BARE_LAYERS}{layer_idx}{SUFFIX_BLOCK_SPARSE_MOE_GATE_WEIGHT}"),
        format!("{PREFIX_LAYERS}{layer_idx}{SUFFIX_BLOCK_SPARSE_MOE_GATE}"),
        format!("{PREFIX_BARE_LAYERS}{layer_idx}{PREFIX_MLP}{SUFFIX_GATE_WEIGHT}"),
    ];
    let gate_name = gate_candidates
        .into_iter()
        .find(|name| st.desc(name).is_some())
        .unwrap_or_else(|| format!("{prefix}{SUFFIX_GATE_WEIGHT}"));
    let gate_desc = st
        .desc(&gate_name)
        .ok_or_else(|| flm_common::Error::Tensor(format!("Gate tensor '{gate_name}' not found")))?;

    if gate_desc.dtype == DType::U32 {
        let base_name = gate_name.strip_suffix(SUFFIX_WEIGHT).unwrap_or(&gate_name);
        if let Some(dequant) = super::super::affine_bits::try_dequant_affine_bits_router(
            st,
            base_name,
            (num_experts, hidden, ROUTER_8BIT_GROUP_SIZE),
        )? {
            return Ok(dequant);
        }
        let w_words = bytes_to_u32_vec(&st.tensor_bytes(&gate_name)?);
        let scales = load_bf16_vec(st, &format!("{base_name}{SUFFIX_SCALES}"))?;
        let biases = load_bf16_vec(st, &format!("{base_name}{SUFFIX_BIASES}"))?;
        dequant_affine_8bit_router(
            &w_words,
            &scales,
            &biases,
            (num_experts, hidden, ROUTER_8BIT_GROUP_SIZE),
        )
    } else {
        load_bf16_vec(st, &gate_name)
    }
}

fn load_moe_shared_experts(
    params: &MoeLoadParams<'_>,
) -> Result<(QuantLinear, QuantLinear, QuantLinear)> {
    let (st, l, hidden, shared_inter, quant_gs, context) = (
        params.st,
        params.layer_idx,
        params.hidden,
        params.shared_inter,
        params.quant_gs,
        params.context,
    );
    if shared_inter == 0 {
        return Ok((
            QuantLinear::zeros_with_group_size(hidden, 0, quant_gs),
            QuantLinear::zeros_with_group_size(hidden, 0, quant_gs),
            QuantLinear::zeros_with_group_size(0, hidden, quant_gs),
        ));
    }
    let std_shared_single = format!("{PREFIX_LAYERS}{l}{PREFIX_SHARED_EXPERT}");
    let shared_prefix = [
        format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SHARED_EXPERT}"),
        format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SHARED_EXPERTS}"),
        format!("{PREFIX_LANGUAGE_SHORT_LAYERS}{l}{PREFIX_SHARED_EXPERT}"),
        format!("{PREFIX_LANGUAGE_SHORT_LAYERS}{l}{PREFIX_SHARED_EXPERTS}"),
        format!("{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SHARED_EXPERT}"),
        format!("{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SHARED_EXPERTS}"),
        std_shared_single.clone(),
        format!("{PREFIX_LAYERS}{l}{PREFIX_SHARED_EXPERTS}"),
    ]
    .into_iter()
    .find(|cand| {
        st.desc(&format!("{cand}{PROJ_UP}{SUFFIX_WEIGHT}"))
            .is_some()
    })
    .unwrap_or(std_shared_single);

    let sib_ctx = sibling_upload_ctx(context);
    let load_proj = |proj, in_f, out_f, up_ctx| {
        let ql = load_quant_linear_with_context(
            st,
            &format!("{shared_prefix}{proj}"),
            in_f,
            out_f,
            quant_gs,
            up_ctx,
        )?;
        maybe_repack_resident_quant_linear(ql, context)
    };
    let shared_up = load_proj(PROJ_UP, hidden, shared_inter, sib_ctx)?;
    let shared_gate = load_proj(PROJ_GATE, hidden, shared_inter, sib_ctx)?;
    let shared_down = load_proj(PROJ_DOWN, shared_inter, hidden, context)?;
    Ok((shared_up, shared_gate, shared_down))
}

fn load_moe_shared_expert_gate(
    st: &SafeTensors,
    prefix: &str,
    hidden: usize,
) -> Result<Option<Vec<f32>>> {
    let weight_name = format!("{prefix}{TENSOR_SHARED_EXPERT_GATE}{SUFFIX_WEIGHT}");
    let Some(desc) = st.desc(&weight_name) else {
        return Ok(None);
    };
    if desc.dtype == DType::U32 {
        let base_name = format!("{prefix}{TENSOR_SHARED_EXPERT_GATE}");
        if let Some(dequant) = super::super::affine_bits::try_dequant_affine_bits_router(
            st,
            &base_name,
            (SHARED_EXPERT_GATE_ROWS, hidden, ROUTER_8BIT_GROUP_SIZE),
        )? {
            return Ok(Some(dequant));
        }
        let w_words = bytes_to_u32_vec(&st.tensor_bytes(&weight_name)?);
        let scales = load_bf16_vec(st, &format!("{base_name}{SUFFIX_SCALES}"))?;
        let biases = load_bf16_vec(st, &format!("{base_name}{SUFFIX_BIASES}"))?;
        Ok(Some(dequant_affine_8bit_router(
            &w_words,
            &scales,
            &biases,
            (SHARED_EXPERT_GATE_ROWS, hidden, ROUTER_8BIT_GROUP_SIZE),
        )?))
    } else {
        Ok(Some(load_bf16_vec(st, &weight_name)?))
    }
}

pub(crate) fn load_moe(params: &MoeLoadParams<'_>) -> Result<MoeBlock> {
    let prefix = resolve_moe_mlp_prefix(params.st, params.layer_idx);
    let gate_weight = resolve_moe_gate_weight(
        params.st,
        &prefix,
        params.layer_idx,
        params.num_experts,
        params.hidden,
    )?;

    let e_score_bias_name = format!("{prefix}gate.e_score_correction_bias");
    let bias_name = format!("{prefix}{SUFFIX_EXPERT_BIAS}");
    let expert_bias = if params.st.desc(&e_score_bias_name).is_some() {
        load_bf16_vec(params.st, &e_score_bias_name)?
    } else if params.st.desc(&bias_name).is_some() {
        load_bf16_vec(params.st, &bias_name)?
    } else {
        Vec::new()
    };

    let (shared_up, shared_gate, shared_down) = load_moe_shared_experts(params)?;
    let shared_expert_gate = load_moe_shared_expert_gate(params.st, &prefix, params.hidden)?;
    let experts = load_expert_bundles(params, LayerIdx::new(params.layer_idx))?;

    let mut moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )?;
    moe.n_group = params.n_group;
    moe.topk_group = params.topk_group;
    if let Some(seg) = shared_expert_gate {
        moe.shared_expert_gate = Some(seg);
        moe.is_softmax_routing = true;
        moe.routed_scaling = SHARED_GATE_ROUTED_SCALING;
    }
    Ok(moe)
}
