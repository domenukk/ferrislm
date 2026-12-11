//! `LiquidAI/LFM3` (`lfm3` / `lfm3_omni` / `lfm3_audio`) checkpoint weight loaders (`Track L207.B`):
//! - Sandwich norms (`use_sandwich_norm: true`)
//! - Causal depthwise short convolution (`conv_L_cache = 7` / `4` / `3`)
//! - Zero-tail partial `RoPE` and per-layer-type `rope_parameters` (`full_attention` vs `sliding_attention`)

use std::sync::Arc;

use flm_common::{
    AttentionSpec, Error, ModelSpec, NormKind, Result, RopeScaling,
    spec::compute_zero_tail_partial_rope_inv_freq,
};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{load_quant_linear_with_context, load_rmsnorm_with_kind, load_tensor_as_f32},
    maybe_repack_resident_quant_linear,
};
use crate::{
    arch::lfm3::LFM3_NAMER,
    model::{CustomLayerRope, Lfm3ShortConvWeights},
    modules::norm::RmsNorm,
};

const LAYER_PREFIX_CANDIDATES: [&str; 3] = [
    "model.layers.",
    "language_model.model.layers.",
    "model.language_model.layers.",
];

fn resolve_lfm3_layer_prefix(st: &SafeTensors, l: usize) -> String {
    for pfx in LAYER_PREFIX_CANDIDATES {
        for norm_sfx in [".input_layernorm.weight", ".operator_norm.weight"] {
            if st.desc(&format!("{pfx}{l}{norm_sfx}")).is_some() {
                return format!("{pfx}{l}");
            }
        }
    }
    format!("model.layers.{l}")
}

/// Load `LFM3` layer norms, including optional post-operator and post-FFN sandwich `RMSNorm`s.
///
/// # Errors
/// Returns [`Error`] if required normalization weights are missing or invalid.
pub(crate) fn load_lfm3_layer_norms(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    eps: f32,
    norm_kind: NormKind,
    use_sandwich_norm: bool,
) -> Result<(RmsNorm, Option<RmsNorm>, RmsNorm, Option<RmsNorm>)> {
    let pfx = resolve_lfm3_layer_prefix(st, l);
    let input_name = [
        format!("{pfx}.input_layernorm.weight"),
        format!("{pfx}.operator_norm.weight"),
    ]
    .into_iter()
    .find(|n| st.desc(n).is_some())
    .unwrap_or_else(|| format!("{pfx}.input_layernorm.weight"));
    let input_norm = load_rmsnorm_with_kind(st, &input_name, hidden, eps, norm_kind)?;

    let pre_ffn_name = [
        format!("{pfx}.post_attention_layernorm.weight"),
        format!("{pfx}.ffn_norm.weight"),
    ]
    .into_iter()
    .find(|n| st.desc(n).is_some())
    .unwrap_or_else(|| format!("{pfx}.post_attention_layernorm.weight"));
    let pre_ffn_norm = load_rmsnorm_with_kind(st, &pre_ffn_name, hidden, eps, norm_kind)?;

    let (post_self_attn, post_ffn) = if use_sandwich_norm {
        let post_op_name = [
            LFM3_NAMER.post_operator_norm_name(l).0,
            format!("{pfx}.post_self_attn_layernorm.weight"),
            format!("{pfx}.operator_post_norm.weight"),
        ]
        .into_iter()
        .find(|n| st.desc(n).is_some());
        let post_op = match post_op_name {
            Some(n) => Some(load_rmsnorm_with_kind(st, &n, hidden, eps, norm_kind)?),
            None => {
                return Err(Error::MissingTensor(
                    LFM3_NAMER.post_operator_norm_name(l).0,
                ));
            }
        };

        let post_mlp_name = [
            LFM3_NAMER.post_ffn_norm_name(l).0,
            format!("{pfx}.post_feedforward_layernorm.weight"),
            format!("{pfx}.ffn_post_norm.weight"),
        ]
        .into_iter()
        .find(|n| st.desc(n).is_some());
        let post_mlp = match post_mlp_name {
            Some(n) => Some(load_rmsnorm_with_kind(st, &n, hidden, eps, norm_kind)?),
            None => {
                return Err(Error::MissingTensor(LFM3_NAMER.post_ffn_norm_name(l).0));
            }
        };
        (post_op, post_mlp)
    } else {
        (None, None)
    };

    Ok((input_norm, post_self_attn, pre_ffn_norm, post_ffn))
}

/// Load an `LFM3` causal depthwise short-convolution layer (`conv_L_cache = 7` / `4` / `3`).
///
/// # Errors
/// Returns [`Error`] if `in_proj`, `conv.weight`, or `out_proj` is missing or mis-shaped.
pub(crate) fn load_lfm3_short_conv(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    conv_kernel: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Lfm3ShortConvWeights> {
    let pfx = resolve_lfm3_layer_prefix(st.as_ref(), l);
    let in_proj_prefix = format!("{pfx}.conv.in_proj");
    let in_proj_w = format!("{in_proj_prefix}.weight");
    let in_desc = st
        .desc(&in_proj_w)
        .ok_or_else(|| Error::MissingTensor(in_proj_w.clone()))?;
    let in_out_rows = *in_desc
        .shape
        .as_slice()
        .first()
        .ok_or_else(|| Error::InvalidShape(format!("'{in_proj_w}' has rank 0")))?;
    let in_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &in_proj_prefix,
            hidden,
            in_out_rows,
            quant_gs,
            context,
        )?,
        context,
    )?;

    let conv_w_name = format!("{pfx}.conv.conv.weight");
    let conv_weight = load_tensor_as_f32(st.as_ref(), &conv_w_name)?;
    let expected_w = hidden.saturating_mul(conv_kernel);
    if conv_weight.len() != expected_w {
        return Err(Error::InvalidShape(format!(
            "LFM3 '{conv_w_name}' len {} != expected {expected_w} (hidden={hidden} * conv_L_cache={conv_kernel})",
            conv_weight.len()
        )));
    }

    let conv_bias_name = format!("{pfx}.conv.conv.bias");
    let conv_bias = if st.desc(&conv_bias_name).is_some() {
        let bias = load_tensor_as_f32(st.as_ref(), &conv_bias_name)?;
        if bias.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "LFM3 '{conv_bias_name}' len {} != hidden {hidden}",
                bias.len()
            )));
        }
        Some(bias)
    } else {
        None
    };

    let out_proj_prefix = format!("{pfx}.conv.out_proj");
    let out_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(st, &out_proj_prefix, hidden, hidden, quant_gs, context)?,
        context,
    )?;

    Ok(Lfm3ShortConvWeights {
        in_proj,
        conv_weight,
        conv_bias,
        out_proj,
        conv_kernel,
        hidden_size: hidden,
    })
}

/// Build the per-layer [`CustomLayerRope`] when `spec.quirks.zero_tail_rope()` specifies
/// zero-tail partial `RoPE` (with or without `YaRN`/`Linear`/`Llama3` scaling) for layer `l`.
///
/// # Errors
/// Returns [`Error::Config`] if the `RoPE` parameters are invalid for `head_dim`.
pub(crate) fn build_custom_zero_tail_rope(
    spec: &ModelSpec,
    l: usize,
) -> Result<Option<CustomLayerRope>> {
    let Some(zt) = spec.quirks.zero_tail_rope() else {
        return Ok(None);
    };
    let Some(entry) = zt.per_layer.get(l).and_then(Option::as_ref) else {
        return Ok(None);
    };
    let Some(plan) = spec.layers.get(l) else {
        return Ok(None);
    };
    let Some(AttentionSpec::Gqa(gqa)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
        return Ok(None);
    };
    let head_dim = gqa.head_dim;
    let inv_freqs = if entry.zero_tail {
        if matches!(entry.scaling, RopeScaling::None) {
            compute_zero_tail_partial_rope_inv_freq(
                head_dim,
                entry.theta,
                entry.partial_rotary_factor,
            )?
        } else {
            let mut full = flm_ops::kernels::rope::compute_rope_inv_freq(
                head_dim,
                entry.theta,
                &entry.scaling,
            );
            let zero_ref = compute_zero_tail_partial_rope_inv_freq(
                head_dim,
                entry.theta,
                entry.partial_rotary_factor,
            )?;
            for (dst, &ref_f) in full.iter_mut().zip(zero_ref.iter()) {
                if ref_f == 0.0_f32 {
                    *dst = 0.0_f32;
                }
            }
            full
        }
    } else {
        let hd_u32 = u32::try_from(head_dim)
            .map_err(|err| Error::Config(format!("head_dim {head_dim} overflow: {err}")))?;
        let rot_limit = f64::from(hd_u32) * entry.partial_rotary_factor;
        let rotary_dim = (0..=hd_u32)
            .rfind(|&k| f64::from(k) <= rot_limit)
            .map_or(head_dim, |k| k as usize);
        flm_ops::kernels::rope::compute_rope_inv_freq(rotary_dim, entry.theta, &entry.scaling)
    };
    let attention_scaling = flm_ops::kernels::rope::rope_attention_scaling(&entry.scaling);
    Ok(Some(CustomLayerRope {
        inv_freqs,
        attention_scaling,
    }))
}
