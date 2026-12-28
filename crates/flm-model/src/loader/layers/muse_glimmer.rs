//! `SafeTensors` loading of `Muse-Glimmer` decoder layers.

use std::sync::Arc;

use flm_common::{
    AttentionSpec, Error, GqaSpec, LayerPlan, ModelSpec, NormKind, Result, WindowSize,
    sampling::f64_to_f32_lossy, spec::MuseGlimmerSpec,
};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{load_quant_linear_with_context, load_rmsnorm_with_kind},
    ext_dispatch::resolve_standard_layer_prefix,
};
use crate::{
    constants::RMS_NORM_EPS_DEFAULT,
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        norm::RmsNorm,
    },
};

const SFX_INPUT_NORM: &str = ".input_layernorm.weight";
const SFX_POST_ATTENTION_NORM: &str = ".post_attention_layernorm.weight";
const SFX_PRE_FFN_NORM: &str = ".pre_feedforward_layernorm.weight";
const SFX_POST_FFN_NORM: &str = ".post_feedforward_layernorm.weight";
const UNIT_GAIN: f32 = 1.0;

/// Norms of one layer in execution order.
pub(crate) struct MuseGlimmerNorms {
    pub(crate) input: RmsNorm,
    pub(crate) post_self_attn: RmsNorm,
    pub(crate) pre_ffn: RmsNorm,
    pub(crate) post_ffn: RmsNorm,
}

/// Load the four zero-centred (`1 + weight`) norms of layer `l`.
///
/// # Errors
/// Returns [`Error`] if a norm tensor is missing or unreadable.
pub(crate) fn load_muse_glimmer_norms(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    eps: f32,
    glimmer: &MuseGlimmerSpec,
) -> Result<MuseGlimmerNorms> {
    let prefix = resolve_standard_layer_prefix(st, l);
    let post_eps = f64_to_f32_lossy(glimmer.post_norm_eps, RMS_NORM_EPS_DEFAULT);
    let load = |suffix: &str, eps: f32| {
        load_rmsnorm_with_kind(
            st,
            &format!("{prefix}{suffix}"),
            hidden,
            eps,
            NormKind::GemmaRmsNorm,
        )
    };
    Ok(MuseGlimmerNorms {
        input: load(SFX_INPUT_NORM, eps)?,
        post_self_attn: load(SFX_POST_ATTENTION_NORM, post_eps)?,
        pre_ffn: load(SFX_PRE_FFN_NORM, eps)?,
        post_ffn: load(SFX_POST_FFN_NORM, post_eps)?,
    })
}

/// Stack the output rows of two matching `Affine4` or `Affine8` projections over the same input.
fn stack_projection_rows(top: &QuantLinear, bottom: &QuantLinear) -> Result<QuantLinear> {
    if top.in_features != bottom.in_features || top.group_size != bottom.group_size {
        return Err(Error::Tensor(
            "query and gate projections must share input width and group size".to_owned(),
        ));
    }
    if let (
        Some(crate::modules::linear::RepackedTiles::Affine8(t)),
        Some(crate::modules::linear::RepackedTiles::Affine8(b)),
    ) = (top.repacked_tile_4x8(), bottom.repacked_tile_4x8())
    {
        return Ok(QuantLinear::from_repacked_tiles(
            crate::modules::linear::RepackedTiles::Affine8(flm_quant::Affine8QuantizedMat {
                w_q: [t.w_q.as_slice(), b.w_q.as_slice()].concat(),
                scales: [t.scales.as_slice(), b.scales.as_slice()].concat(),
                biases: [t.biases.as_slice(), b.biases.as_slice()].concat(),
                scales_f16: [t.scales_f16.as_slice(), b.scales_f16.as_slice()].concat(),
                biases_f16: [t.biases_f16.as_slice(), b.biases_f16.as_slice()].concat(),
                out_features: t.out_features.saturating_add(b.out_features),
                in_features: t.in_features,
                group_size: t.group_size,
            }),
        ));
    }
    if top.repacked_tile_4x8().is_some() || bottom.repacked_tile_4x8().is_some() {
        return Err(Error::Tensor(
            "query and gate projections must share one affine4, affine8, or float format"
                .to_owned(),
        ));
    }
    Ok(QuantLinear::new(
        top.in_features,
        top.out_features.saturating_add(bottom.out_features),
        top.group_size,
        [top.w_q.as_slice(), bottom.w_q.as_slice()].concat(),
        [top.scales.as_slice(), bottom.scales.as_slice()].concat(),
        [top.biases.as_slice(), bottom.biases.as_slice()].concat(),
    ))
}

/// Assemble the gated attention module from its projections; the QK norms have no weights in the
/// checkpoint and only scale the query by a constant gain.
///
/// # Errors
/// Returns [`Error`] if the head geometry is invalid.
pub(crate) fn assemble_attention(
    spec: &ModelSpec,
    g: &GqaSpec,
    projections: GqaProjections,
) -> Result<GqaAttention> {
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
    Ok(GqaAttention::new(cfg, projections)
        .with_rope_spec(&spec.rope)
        .with_rope_mode(g.rope_mode))
}

/// Load the attention projections of `plan`, stacking `q_proj` and the output gate `gate_proj` into
/// the fused `[query; gate]` projection executed by [`GqaAttention`].
///
/// # Errors
/// Returns [`Error`] if a projection is missing, mis-shaped, or cannot be stacked.
pub(crate) fn load_muse_glimmer_attention(
    st: &Arc<SafeTensors>,
    plan: &LayerPlan,
    spec: &ModelSpec,
    glimmer: &MuseGlimmerSpec,
    (hidden, quant_gs, eps): (usize, usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<GqaAttention> {
    let l = plan.layer_idx.get();
    let Some(AttentionSpec::Gqa(g)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
        return Err(Error::Config(format!(
            "layer {l}: missing GQA configuration"
        )));
    };
    let prefix = format!("{}.self_attn", resolve_standard_layer_prefix(st, l));
    let q_dim = g.q_heads.get().saturating_mul(g.head_dim);
    let kv_dim = g.kv_heads.get().saturating_mul(g.head_dim);
    let load = |name: &str, in_dim: usize, out_dim: usize, ctx| {
        load_quant_linear_with_context(
            st,
            &format!("{prefix}.{name}"),
            in_dim,
            out_dim,
            quant_gs,
            ctx,
        )
    };
    let q_proj = stack_projection_rows(
        &load("q_proj", hidden, q_dim, None)?,
        &load("gate_proj", hidden, q_dim, None)?,
    )?;
    let head_norm = |gain: f32| RmsNorm::new(g.head_dim, eps, vec![gain; g.head_dim]);
    assemble_attention(
        spec,
        g,
        GqaProjections {
            q_proj,
            k_proj: load("k_proj", hidden, kv_dim, context)?,
            v_proj: load("v_proj", hidden, kv_dim, context)?,
            o_proj: load("o_proj", q_dim, hidden, context)?,
            q_norm: Some(head_norm(glimmer.query_gain)),
            k_norm: Some(head_norm(UNIT_GAIN)),
        },
    )
}
