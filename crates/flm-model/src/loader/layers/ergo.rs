//! `Amazon-FMR/Ergo` (`model_type: "ergo"`) checkpoint weight loaders (`Track L207.B`).
//!
//! Handles:
//! - Pre/post sandwich norms (`attention_norm`, `post_attention_norm`, `ffn_norm`, `post_ffn_norm`)
//!   and learnable residual multipliers (`post_attention_residual.scale`, `post_ffn_residual.scale`).
//! - Fused `layers.{l}.attention.wqkv.weight` splitting into `(q_proj, k_proj, v_proj)` + `wo` + `q_norm`/`k_norm`.
//! - Dense fused `layers.{l}.feed_forward.up.weight` splitting into `(gate_proj, up_proj)` + `down`.
//! - MoE `gate_kernel`, `router_bias`, stacked fused `up_proj` (+ `up_proj_scale` `MXFP4`),
//!   `down_proj` (+ `down_proj_scale` `MXFP4`), `shared_up_proj`, `shared_down_proj`, and
//!   `expert_output_norm.scale` / `shared_expert_output_norm.scale`.

use std::sync::Arc;

use flm_common::{AttentionSpec, DType, Error, ModelSpec, MoeSpec, Result, WindowSize};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{
        bytes_to_u32_vec, load_quant_linear_with_context, load_rmsnorm, load_tensor_as_f32,
    },
    maybe_repack_resident_quant_linear,
};
use crate::{
    arch::{ergo::ERGO_NAMER, namer::WeightPart},
    model::{LayerResidualScales, MoeExpertOutputNorms, ResidualScale},
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::{Mxfp4Tile, QuantBuffer, QuantLinear, RepackedTiles},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};

const FUSED_GATE_UP_MULT: usize = 2;
const MXFP4_NIBBLES_PER_BYTE: usize = 2;
const MXFP4_NIBBLES_PER_U32: usize = 8;

fn find_optional_mxfp4_scale(st: &SafeTensors, weight_name: &str) -> Option<String> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let candidates = [
        format!("{stem}_scale"),
        format!("{weight_name}_scale"),
        format!("{stem}.weight_scale"),
        format!("{stem}.scales"),
    ];
    for cand in candidates {
        if let Some(desc) = st.desc(&cand)
            && desc.dtype == DType::U8
        {
            return Some(cand);
        }
    }
    None
}

fn load_ergo_linear_or_mxfp4(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    let w_name = format!("{prefix}.weight");
    if let Some(scale_name) = find_optional_mxfp4_scale(st.as_ref(), &w_name) {
        let mut parts = load_split_float_or_mxfp4_2d(
            st.as_ref(),
            &w_name,
            Some(&scale_name),
            &[out_features],
            in_features,
            quant_gs,
        )?;
        let mat = parts.pop().ok_or_else(|| {
            Error::InvalidShape(format!("Ergo MXFP4 '{w_name}' returned no matrix"))
        })?;
        return maybe_repack_resident_quant_linear(mat, context);
    }
    maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(st, prefix, in_features, out_features, quant_gs, context)?,
        context,
    )
}

fn quantize_f32_rows_to_quant_linear(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> Result<QuantLinear> {
    let expected = out_features.saturating_mul(in_features);
    if weights.len() != expected {
        return Err(Error::InvalidShape(format!(
            "Ergo float slice len {} != expected {expected} ({out_features}x{in_features})",
            weights.len()
        )));
    }
    let gs = group_size.min(in_features).max(flm_quant::NIBBLES_PER_U32);
    let q4 = flm_quant::quantize_affine4(
        weights,
        out_features,
        in_features,
        gs,
        flm_quant::Estimator::RoundToNearest,
    )?;
    let scales: Vec<half::bf16> = q4.scales.into_iter().map(half::bf16::from_f32).collect();
    let biases: Vec<half::bf16> = q4.biases.into_iter().map(half::bf16::from_f32).collect();
    Ok(QuantLinear::from_buffers(
        in_features,
        out_features,
        gs,
        QuantBuffer::Owned(q4.w_q.into()),
        QuantBuffer::Owned(scales.into()),
        QuantBuffer::Owned(biases.into()),
        None,
    ))
}

fn load_split_float_or_mxfp4_2d(
    st: &SafeTensors,
    weight_name: &str,
    scale_name: Option<&str>,
    row_splits: &[usize],
    in_features: usize,
    quant_gs: usize,
) -> Result<Vec<QuantLinear>> {
    let total_rows: usize = row_splits.iter().copied().sum();
    let desc = st
        .desc(weight_name)
        .ok_or_else(|| Error::MissingTensor(weight_name.to_owned()))?;

    if let Some(s_name) = scale_name
        && let Some(s_desc) = st.desc(s_name)
        && s_desc.dtype == DType::U8
        && matches!(desc.dtype, DType::U8 | DType::U32)
    {
        return load_split_mxfp4_2d(st, weight_name, s_name, row_splits, in_features);
    }

    let full = load_tensor_as_f32(st, weight_name)?;
    let expected = total_rows.saturating_mul(in_features);
    if full.len() != expected {
        return Err(Error::InvalidShape(format!(
            "Ergo tensor '{weight_name}' len {} != expected {expected} ({total_rows}x{in_features})",
            full.len()
        )));
    }

    let mut out = Vec::with_capacity(row_splits.len());
    let mut row_cursor = 0usize;
    for &rows in row_splits {
        let start = row_cursor.saturating_mul(in_features);
        let end = row_cursor.saturating_add(rows).saturating_mul(in_features);
        let slice = full.get(start..end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "Ergo tensor '{weight_name}' row split [{start}..{end}] OOB"
            ))
        })?;
        out.push(quantize_f32_rows_to_quant_linear(
            slice,
            rows,
            in_features,
            quant_gs,
        )?);
        row_cursor = row_cursor.saturating_add(rows);
    }
    Ok(out)
}

fn load_split_mxfp4_2d(
    st: &SafeTensors,
    weight_name: &str,
    scale_name: &str,
    row_splits: &[usize],
    in_features: usize,
) -> Result<Vec<QuantLinear>> {
    let total_rows: usize = row_splits.iter().copied().sum();
    let raw_w = st.tensor_bytes(weight_name)?;
    let raw_s = st.tensor_bytes(scale_name)?;
    let bytes_per_row = in_features.div_ceil(MXFP4_NIBBLES_PER_BYTE);
    let words_per_row = in_features.div_ceil(MXFP4_NIBBLES_PER_U32);
    let scales_per_row = in_features.div_ceil(flm_quant::MXFP4_GROUP_SIZE);
    let expected_weight_bytes = total_rows.saturating_mul(bytes_per_row);
    let expected_scale_bytes = total_rows.saturating_mul(scales_per_row);
    if raw_w.len() != expected_weight_bytes {
        return Err(Error::InvalidShape(format!(
            "Ergo MXFP4 '{weight_name}' byte len {} != expected {expected_weight_bytes}",
            raw_w.len()
        )));
    }
    if raw_s.len() != expected_scale_bytes {
        return Err(Error::InvalidShape(format!(
            "Ergo MXFP4 '{scale_name}' byte len {} != expected {expected_scale_bytes}",
            raw_s.len()
        )));
    }

    let mut out = Vec::with_capacity(row_splits.len());
    let mut row_cursor = 0usize;
    for &rows in row_splits {
        let w_start = row_cursor.saturating_mul(bytes_per_row);
        let w_end = row_cursor
            .saturating_add(rows)
            .saturating_mul(bytes_per_row);
        let s_start = row_cursor.saturating_mul(scales_per_row);
        let s_end = row_cursor
            .saturating_add(rows)
            .saturating_mul(scales_per_row);
        let w_slice = raw_w
            .get(w_start..w_end)
            .ok_or_else(|| Error::InvalidShape(format!("Ergo MXFP4 '{weight_name}' split OOB")))?;
        let s_slice = raw_s
            .get(s_start..s_end)
            .ok_or_else(|| Error::InvalidShape(format!("Ergo MXFP4 '{scale_name}' split OOB")))?;
        let w_u32 = bytes_to_u32_vec(w_slice);
        if w_u32.len() != rows.saturating_mul(words_per_row) {
            return Err(Error::InvalidShape(format!(
                "Ergo MXFP4 '{weight_name}' u32 word count {} != expected {}",
                w_u32.len(),
                rows.saturating_mul(words_per_row)
            )));
        }
        out.push(QuantLinear::from_repacked_tiles(RepackedTiles::Mxfp4(
            Mxfp4Tile::Owned(flm_quant::Mxfp4QuantizedMat {
                w_q: w_u32,
                scales_e8m0: s_slice.to_vec(),
                out_features: rows,
                in_features,
            }),
        )));
        row_cursor = row_cursor.saturating_add(rows);
    }
    Ok(out)
}

/// Loaded normalization weights and learnable residual scales for a single `Ergo` layer.
pub(crate) struct ErgoLayerNorms {
    /// Pre-attention `RMSNorm`.
    pub attn_norm: RmsNorm,
    /// Optional post-attention sandwich `RMSNorm`.
    pub post_self_attn: Option<RmsNorm>,
    /// Pre-FFN `RMSNorm`.
    pub ffn_norm: RmsNorm,
    /// Optional post-FFN sandwich `RMSNorm`.
    pub post_ffn: Option<RmsNorm>,
    /// Learnable post-attention / post-FFN residual multipliers.
    pub residual_scales: LayerResidualScales,
}

/// Load `Ergo` layer norms (`attention_norm`, `post_attention_norm`, `ffn_norm`, `post_ffn_norm`)
/// and learnable residual scales (`post_attention_residual.scale`, `post_ffn_residual.scale`).
///
/// # Errors
/// Returns [`Error`] if any required norm or residual scale tensor is missing or invalid.
pub(crate) fn load_ergo_layer_norms(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    eps: f32,
) -> Result<ErgoLayerNorms> {
    let attn_norm = load_rmsnorm(st, ERGO_NAMER.attention_norm_name(l).as_str(), hidden, eps)?;
    let post_attn_name = ERGO_NAMER.post_attention_norm_name(l);
    let post_self_attn = if st.desc(post_attn_name.as_str()).is_some() {
        Some(load_rmsnorm(st, post_attn_name.as_str(), hidden, eps)?)
    } else {
        None
    };
    let ffn_norm = load_rmsnorm(st, ERGO_NAMER.ffn_norm_name(l).as_str(), hidden, eps)?;
    let post_ffn_name = ERGO_NAMER.post_ffn_norm_name(l);
    let post_ffn = if st.desc(post_ffn_name.as_str()).is_some() {
        Some(load_rmsnorm(st, post_ffn_name.as_str(), hidden, eps)?)
    } else {
        None
    };

    let post_attn_scale_name = ERGO_NAMER.post_attention_residual_scale_name(l);
    let post_attn_scale = if st.desc(post_attn_scale_name.as_str()).is_some() {
        let vals = load_tensor_as_f32(st, post_attn_scale_name.as_str())?;
        Some(ResidualScale::from_vec(
            vals,
            hidden,
            post_attn_scale_name.as_str(),
        )?)
    } else {
        None
    };
    let post_ffn_scale_name = ERGO_NAMER.post_ffn_residual_scale_name(l);
    let post_ffn_scale = if st.desc(post_ffn_scale_name.as_str()).is_some() {
        let vals = load_tensor_as_f32(st, post_ffn_scale_name.as_str())?;
        Some(ResidualScale::from_vec(
            vals,
            hidden,
            post_ffn_scale_name.as_str(),
        )?)
    } else {
        None
    };

    Ok(ErgoLayerNorms {
        attn_norm,
        post_self_attn,
        ffn_norm,
        post_ffn,
        residual_scales: LayerResidualScales {
            post_attn: post_attn_scale,
            post_ffn: post_ffn_scale,
        },
    })
}

/// Load an `Ergo` GQA layer from fused `layers.{l}.attention.wqkv.weight`, `wo.weight`,
/// `q_norm.weight`, and `k_norm.weight`.
///
/// # Errors
/// Returns [`Error`] if any tensor is missing or has mismatched dimensions.
pub(crate) fn load_ergo_attention(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    spec: &ModelSpec,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<GqaAttention> {
    let plan = spec
        .layers
        .get(l)
        .ok_or_else(|| Error::Config(format!("Ergo layer {l} missing from LayerPlan")))?;
    let Some(AttentionSpec::Gqa(g)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
        return Err(Error::Config(format!(
            "Ergo layer {l} requires AttentionSpec::Gqa"
        )));
    };
    let q_dim = g.q_heads.get().saturating_mul(g.head_dim);
    let kv_dim = g.kv_heads.get().saturating_mul(g.head_dim);
    let wqkv_name = ERGO_NAMER.wqkv_name(l, WeightPart::Weight);
    let wqkv_scale = find_optional_mxfp4_scale(st.as_ref(), wqkv_name.as_str());
    let mut parts = load_split_float_or_mxfp4_2d(
        st.as_ref(),
        wqkv_name.as_str(),
        wqkv_scale.as_deref(),
        &[q_dim, kv_dim, kv_dim],
        hidden,
        quant_gs,
    )?;
    if parts.len() != 3 {
        return Err(Error::InvalidShape(format!(
            "Ergo wqkv split expected 3 matrices, got {}",
            parts.len()
        )));
    }
    let v_proj = maybe_repack_resident_quant_linear(parts.remove(2), context)?;
    let k_proj = maybe_repack_resident_quant_linear(parts.remove(1), context)?;
    let q_proj = maybe_repack_resident_quant_linear(parts.remove(0), context)?;

    let wo_prefix = format!("{}.{l}.attention.wo", crate::arch::ergo::PREFIX_ERGO_LAYERS);
    let o_proj = load_ergo_linear_or_mxfp4(st, &wo_prefix, q_dim, hidden, quant_gs, context)?;

    let q_norm_name = ERGO_NAMER.q_norm_name(l);
    let q_norm = if st.desc(q_norm_name.as_str()).is_some() {
        Some(load_rmsnorm(st, q_norm_name.as_str(), g.head_dim, eps)?)
    } else {
        None
    };
    let k_norm_name = ERGO_NAMER.k_norm_name(l);
    let k_norm = if st.desc(k_norm_name.as_str()).is_some() {
        Some(load_rmsnorm(st, k_norm_name.as_str(), g.head_dim, eps)?)
    } else {
        None
    };

    let cfg = GqaConfig {
        num_heads: g.q_heads.get(),
        num_kv_heads: g.kv_heads.get(),
        head_dim: g.head_dim,
        softcap: g.logit_softcap.unwrap_or(0.0),
        sliding_window: g.sliding_window.map_or(0, WindowSize::get),
        rope_theta: spec.rope.theta,
        rope_style: spec.rope.style,
        attn_output_gate: g.attn_output_gate,
        partial_rotary_factor: spec.rope.partial_rotary_factor,
    };
    cfg.validate()?;
    let gqa = GqaAttention::new(
        cfg,
        GqaProjections {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        },
    )
    .with_rope_spec(&spec.rope);
    Ok(gqa)
}

/// Load an `Ergo` dense feed-forward layer from fused `layers.{l}.feed_forward.up.weight` and `down.weight`.
///
/// # Errors
/// Returns [`Error`] if tensors are missing or mis-shaped.
pub(crate) fn load_ergo_dense_mlp(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    dense_inter: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<DenseMlp> {
    let up_name = ERGO_NAMER.dense_fused_up_name(l);
    let up_scale = find_optional_mxfp4_scale(st.as_ref(), up_name.as_str());
    let mut parts = load_split_float_or_mxfp4_2d(
        st.as_ref(),
        up_name.as_str(),
        up_scale.as_deref(),
        &[dense_inter, dense_inter],
        hidden,
        quant_gs,
    )?;
    if parts.len() != FUSED_GATE_UP_MULT {
        return Err(Error::InvalidShape(format!(
            "Ergo dense up split expected 2 matrices, got {}",
            parts.len()
        )));
    }
    let up_proj = maybe_repack_resident_quant_linear(parts.remove(1), context)?;
    let gate_proj = maybe_repack_resident_quant_linear(parts.remove(0), context)?;
    let down_prefix = format!(
        "{}.{l}.feed_forward.down",
        crate::arch::ergo::PREFIX_ERGO_LAYERS
    );
    let down_proj =
        load_ergo_linear_or_mxfp4(st, &down_prefix, dense_inter, hidden, quant_gs, context)?;
    Ok(DenseMlp::new(gate_proj, up_proj, down_proj))
}

fn load_ergo_stacked_experts(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    num_experts: usize,
    moe_inter: usize,
    quant_gs: usize,
) -> Result<Vec<ExpertBundle>> {
    let up_name = ERGO_NAMER.moe_up_proj_name(l);
    let up_scale_name = ERGO_NAMER.moe_up_proj_scale_name(l);
    let down_name = ERGO_NAMER.moe_down_proj_name(l);
    let down_scale_name = ERGO_NAMER.moe_down_proj_scale_name(l);

    let up_splits = vec![moe_inter; num_experts.saturating_mul(FUSED_GATE_UP_MULT)];
    let up_gate_mats = load_split_float_or_mxfp4_2d(
        st,
        up_name.as_str(),
        Some(up_scale_name.as_str()),
        &up_splits,
        hidden,
        quant_gs,
    )?;
    let down_splits = vec![hidden; num_experts];
    let down_mats = load_split_float_or_mxfp4_2d(
        st,
        down_name.as_str(),
        Some(down_scale_name.as_str()),
        &down_splits,
        moe_inter,
        quant_gs,
    )?;

    let mut experts = Vec::with_capacity(num_experts);
    let mut ug_iter = up_gate_mats.into_iter();
    let mut dn_iter = down_mats.into_iter();
    for e in 0..num_experts {
        let gate_proj = ug_iter
            .next()
            .ok_or_else(|| Error::InvalidShape(format!("Ergo expert {e} missing gate slice")))?;
        let up_proj = ug_iter
            .next()
            .ok_or_else(|| Error::InvalidShape(format!("Ergo expert {e} missing up slice")))?;
        let down_proj = dn_iter
            .next()
            .ok_or_else(|| Error::InvalidShape(format!("Ergo expert {e} missing down slice")))?;
        experts.push(ExpertBundle::new(e, up_proj, gate_proj, down_proj));
    }
    Ok(experts)
}

/// Load an `Ergo` MoE layer (`gate_kernel`, `router_bias`, stacked `MXFP4`/float fused `up_proj`,
/// `down_proj`, `shared_up_proj`, `shared_down_proj`, and `expert_output_norm` / `shared_expert_output_norm`).
///
/// # Errors
/// Returns [`Error`] if required tensors are absent or mis-shaped.
pub(crate) fn load_ergo_moe(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    moe_spec: &MoeSpec,
    quant_gs: usize,
    eps: f32,
    ergo_routed_scaling: f32,
) -> Result<(MoeBlock, MoeExpertOutputNorms)> {
    let num_experts = moe_spec.n_routed.get();
    let moe_inter = moe_spec.intermediate;
    let gate_name = ERGO_NAMER.moe_gate_kernel_name(l);
    let gate_desc = st
        .desc(gate_name.as_str())
        .ok_or_else(|| Error::MissingTensor(gate_name.0.clone()))?;
    let gate_raw = load_tensor_as_f32(st, gate_name.as_str())?;
    let gate_weight = match gate_desc.shape.as_slice() {
        [r, c] if *r == num_experts && *c == hidden => gate_raw,
        [r, c] if *r == hidden && *c == num_experts => {
            let mut transposed = vec![0.0_f32; num_experts.saturating_mul(hidden)];
            for col in 0..num_experts {
                for row in 0..hidden {
                    let src = *gate_raw.get(row * num_experts + col).ok_or_else(|| {
                        Error::InvalidShape("Ergo gate_kernel transpose OOB".to_owned())
                    })?;
                    let dst = transposed.get_mut(col * hidden + row).ok_or_else(|| {
                        Error::InvalidShape("Ergo gate_kernel dst OOB".to_owned())
                    })?;
                    *dst = src;
                }
            }
            transposed
        }
        other => {
            return Err(Error::InvalidShape(format!(
                "Ergo '{gate_name}' shape {other:?} incompatible with ({num_experts}, {hidden})"
            )));
        }
    };

    let bias_name = ERGO_NAMER.moe_router_bias_name(l);
    let expert_bias = if st.desc(bias_name.as_str()).is_some() {
        load_tensor_as_f32(st, bias_name.as_str())?
    } else {
        Vec::new()
    };

    let (shared_up, shared_gate, shared_down) = if let Some(ref sh) = moe_spec.shared {
        let sh_inter = sh.intermediate;
        let sh_up_name = ERGO_NAMER.shared_up_proj_name(l);
        let sh_up_scale = find_optional_mxfp4_scale(st, sh_up_name.as_str());
        let mut sh_parts = load_split_float_or_mxfp4_2d(
            st,
            sh_up_name.as_str(),
            sh_up_scale.as_deref(),
            &[sh_inter, sh_inter],
            hidden,
            quant_gs,
        )?;
        let sh_up = sh_parts.remove(1);
        let sh_gate = sh_parts.remove(0);
        let sh_down_name = ERGO_NAMER.shared_down_proj_name(l);
        let sh_down_scale = find_optional_mxfp4_scale(st, sh_down_name.as_str());
        let mut sh_down_parts = load_split_float_or_mxfp4_2d(
            st,
            sh_down_name.as_str(),
            sh_down_scale.as_deref(),
            &[hidden],
            sh_inter,
            quant_gs,
        )?;
        let sh_down = sh_down_parts.remove(0);
        (sh_up, sh_gate, sh_down)
    } else {
        (
            QuantLinear::zeros_with_group_size(hidden, 0, quant_gs),
            QuantLinear::zeros_with_group_size(hidden, 0, quant_gs),
            QuantLinear::zeros_with_group_size(0, hidden, quant_gs),
        )
    };

    let experts = load_ergo_stacked_experts(st, l, hidden, num_experts, moe_inter, quant_gs)?;
    let mut moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )?;
    moe.layer_id = flm_common::LayerIdx::new(l);
    moe.top_k = moe_spec.top_k.get();
    match &moe_spec.routing {
        flm_common::RoutingSpec::SigmoidGroupTopK(s) => {
            moe.is_softmax_routing = false;
            moe.n_group = s.n_group;
            moe.topk_group = s.topk_group;
            moe.routed_scaling = s.scaling;
            moe.norm_topk = s.norm_topk;
        }
        flm_common::RoutingSpec::SoftmaxTopK(s) => {
            moe.is_softmax_routing = true;
            moe.norm_topk = s.norm_topk;
            moe.routed_scaling = ergo_routed_scaling;
        }
        flm_common::RoutingSpec::SigmoidTopK(s) => {
            moe.is_softmax_routing = false;
            moe.n_group = 1;
            moe.topk_group = 1;
            moe.routed_scaling = ergo_routed_scaling;
            moe.norm_topk = s.norm_topk;
        }
    }

    let exp_norm_name = ERGO_NAMER.expert_output_norm_scale_name(l);
    let expert_output_norm = if st.desc(exp_norm_name.as_str()).is_some() {
        Some(load_rmsnorm(st, exp_norm_name.as_str(), hidden, eps)?)
    } else {
        None
    };
    let sh_norm_name = ERGO_NAMER.shared_expert_output_norm_scale_name(l);
    let shared_expert_output_norm = if st.desc(sh_norm_name.as_str()).is_some() {
        Some(load_rmsnorm(st, sh_norm_name.as_str(), hidden, eps)?)
    } else {
        None
    };

    Ok((
        moe,
        MoeExpertOutputNorms {
            expert_output_norm,
            shared_expert_output_norm,
        },
    ))
}
