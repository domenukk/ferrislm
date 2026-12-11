//! GQA (Grouped-Query Attention) module loader.

use std::sync::Arc;

use flm_common::{
    AttentionSpec, ModelSpec, Result, RopeStyle, WindowSize, spec::FULL_ROTARY_FACTOR,
};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    constants::{
        PREFIX_ATTN, PREFIX_LANGUAGE_MODEL_LAYERS, PREFIX_LAYERS,
        PREFIX_MODEL_LANGUAGE_MODEL_LAYERS, PROJ_K, PROJ_O, PROJ_Q, PROJ_V, SUFFIX_WEIGHT,
    },
    tensors::load_quant_linear_with_context,
};
use crate::modules::gqa::{GqaAttention, GqaConfig, GqaProjections};

/// Multimodal nested decoder layer prefix used by `granite-docling-v2` checkpoints (`L198.C`).
pub(crate) const MODEL_TEXT_MODEL_LAYERS_PREFIX: &str = "model.text_model.layers.";
/// `Qwen3-TTS` talker decoder layer prefix (`talker.model.layers.{l}.`).
pub(crate) const TALKER_MODEL_LAYERS_PREFIX: &str = "talker.model.layers.";
/// HF `deepseek_vl_v2` language backbone layer prefix (`language.model.layers.{l}.`).
const LANGUAGE_MODEL_SHORT_LAYERS_PREFIX: &str = "language.model.layers.";
const SUFFIX_LFM3_HEAD_GATE_PROJ: &str = "gate_proj";
const PREFIX_SELF_ATTN: &str = ".self_attn.";
const SUFFIX_BIAS: &str = ".bias";
const SUFFIX_Q_NORM_WEIGHT: &str = "q_norm.weight";
const SUFFIX_K_NORM_WEIGHT: &str = "k_norm.weight";
const DEFAULT_HEAD_DIM_LARGE: usize = 128;
const DEFAULT_HEAD_DIM_SMALL: usize = 64;
const HIDDEN_THRESHOLD: usize = 2048;
const DEFAULT_ROPE_THETA: f64 = 10000.0;
const DEFAULT_GEMMA4_GLOBAL_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_GEMMA4_PLE_DIM: usize = 256;
const DEFAULT_GEMMA4_FINAL_LOGIT_SOFTCAP: f32 = 30.0;
const DEFAULT_GEMMA_SLIDING_PATTERN: usize = 6;
const GATE_HEAD_MULTIPLIER: usize = 2;
const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_PLE_DIM: &str = "ple_dim";
const KEY_HIDDEN_SIZE_PER_LAYER_INPUT: &str = "hidden_size_per_layer_input";
const KEY_FINAL_LOGIT_SOFTCAP: &str = "final_logit_softcapping";
const KEY_NUM_KV_SHARED_LAYERS: &str = "num_kv_shared_layers";
const TENSOR_GEMMA4_PLE_EMBED_WEIGHT: &str = "language_model.model.embed_tokens_per_layer.weight";
const TENSOR_GEMMA4_PLE_EMBED: &str = "language_model.model.embed_tokens_per_layer";
const TENSOR_GEMMA4_PLE_MODEL_PROJ: &str = "language_model.model.per_layer_model_projection";
const TENSOR_GEMMA4_PLE_NORM_WEIGHT: &str = "language_model.model.per_layer_projection_norm.weight";

/// Permutes an interleaved gated Q bias `[q_0, gate_0, q_1, gate_1, ...]` into
/// `[q_0, q_1, ..., gate_0, gate_1, ...]` matching [`QuantLinear::deinterleave_heads_2`].
pub(super) fn deinterleave_gated_q_bias(
    raw: &[f32],
    num_heads: usize,
    head_dim: usize,
    tensor_name: &str,
) -> Result<Vec<f32>> {
    let q_dim = num_heads.saturating_mul(head_dim);
    let expected = q_dim.saturating_mul(GATE_HEAD_MULTIPLIER);
    if raw.len() != expected {
        return Err(flm_common::Error::InvalidShape(format!(
            "Gated Q bias '{tensor_name}' len {} != expected 2 * num_heads * head_dim ({expected})",
            raw.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for h in 0..num_heads {
        let src_q = h
            .saturating_mul(GATE_HEAD_MULTIPLIER)
            .saturating_mul(head_dim);
        let src_g = src_q.saturating_add(head_dim);
        let dst_q = h.saturating_mul(head_dim);
        let dst_g = q_dim.saturating_add(dst_q);
        let q_src_slice = raw
            .get(src_q..src_q + head_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("gated q_bias src OOB".to_owned()))?;
        let g_src_slice = raw
            .get(src_g..src_g + head_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("gated gate_bias src OOB".to_owned()))?;
        let q_dst_slice = out
            .get_mut(dst_q..dst_q + head_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("gated q_bias dst OOB".to_owned()))?;
        q_dst_slice.copy_from_slice(q_src_slice);
        let g_dst_slice = out
            .get_mut(dst_g..dst_g + head_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("gated gate_bias dst OOB".to_owned()))?;
        g_dst_slice.copy_from_slice(g_src_slice);
    }
    Ok(out)
}

/// Resolve and validate the GQA geometry of layer `l`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the head geometry admits no `RoPE` span
/// ([`GqaConfig::validate`]).
fn resolve_gqa_config(hidden: usize, l: usize, spec: Option<&ModelSpec>) -> Result<GqaConfig> {
    let (
        num_heads,
        num_kv_heads,
        head_dim,
        softcap,
        sliding_window,
        rope_theta,
        rope_style,
        attn_output_gate,
        partial_rotary_factor,
    ) = if let Some(s) = spec
        && let Some(plan) = s.layers.get(l)
        && let Some(AttentionSpec::Gqa(g)) = s.attn_cfgs.get(plan.attn_cfg.get())
    {
        (
            g.q_heads.get(),
            g.kv_heads.get(),
            g.head_dim,
            g.logit_softcap.unwrap_or(0.0),
            g.sliding_window.map_or(0, WindowSize::get),
            s.rope.theta,
            s.rope.style,
            g.attn_output_gate,
            s.rope.partial_rotary_factor,
        )
    } else {
        let h_dim = if hidden >= HIDDEN_THRESHOLD {
            DEFAULT_HEAD_DIM_LARGE
        } else {
            DEFAULT_HEAD_DIM_SMALL
        };
        let heads = hidden.div_euclid(h_dim);
        (
            heads,
            heads,
            h_dim,
            0.0,
            0,
            DEFAULT_ROPE_THETA,
            RopeStyle::Neox,
            false,
            FULL_ROTARY_FACTOR,
        )
    };

    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap,
        sliding_window,
        rope_theta,
        rope_style,
        attn_output_gate,
        partial_rotary_factor,
    };
    cfg.validate()?;
    Ok(cfg)
}

#[derive(Clone, Copy)]
struct GqaProjParams<'a> {
    st: &'a Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    norm_kind: flm_common::NormKind,
    cfg: &'a GqaConfig,
    allow_k_eq_v: bool,
    context: Option<&'a Arc<dyn ComputeDevice>>,
}

fn resolve_gqa_layer_prefix(st: &SafeTensors, l: usize) -> String {
    let candidates = [
        format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SELF_ATTN}"),
        format!("{LANGUAGE_MODEL_SHORT_LAYERS_PREFIX}{l}{PREFIX_SELF_ATTN}"),
        format!("{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_SELF_ATTN}"),
        format!("{MODEL_TEXT_MODEL_LAYERS_PREFIX}{l}{PREFIX_SELF_ATTN}"),
        format!("{TALKER_MODEL_LAYERS_PREFIX}{l}{PREFIX_SELF_ATTN}"),
        format!("{PREFIX_LAYERS}{l}{PREFIX_SELF_ATTN}"),
    ];
    for candidate in candidates {
        if st
            .desc(&format!("{candidate}{PROJ_Q}{SUFFIX_WEIGHT}"))
            .is_some()
        {
            return candidate;
        }
    }
    format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}")
}

fn load_gqa_projections(params: GqaProjParams<'_>) -> Result<GqaProjections> {
    let GqaProjParams {
        st,
        l,
        hidden,
        quant_gs,
        eps,
        norm_kind,
        cfg,
        allow_k_eq_v,
        context,
    } = params;
    let is_gemma4_lm = super::is_gemma4_checkpoint(st);
    let prefix = resolve_gqa_layer_prefix(st, l);

    let q_dim = if cfg.attn_output_gate {
        cfg.num_heads * cfg.head_dim * GATE_HEAD_MULTIPLIER
    } else {
        cfg.num_heads * cfg.head_dim
    };
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let o_in_dim = cfg.num_heads * cfg.head_dim;

    let sib_ctx = super::layers::sibling_upload_ctx(context);
    let q_proj = if cfg.attn_output_gate {
        super::layers::load_quant_linear_deinterleaved_gate(
            st,
            &format!("{prefix}{PROJ_Q}"),
            hidden,
            cfg.num_heads,
            cfg.head_dim,
            quant_gs,
            sib_ctx,
        )?
    } else {
        load_quant_linear_with_context(
            st,
            &format!("{prefix}{PROJ_Q}"),
            hidden,
            q_dim,
            quant_gs,
            sib_ctx,
        )?
    };
    let (k_proj, v_proj) = if st
        .desc(&format!("{prefix}{PROJ_K}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        let k_proj = load_quant_linear_with_context(
            st,
            &format!("{prefix}{PROJ_K}"),
            hidden,
            kv_dim,
            quant_gs,
            sib_ctx,
        )?;
        let v_proj = if st
            .desc(&format!("{prefix}{PROJ_V}{SUFFIX_WEIGHT}"))
            .is_some()
        {
            load_quant_linear_with_context(
                st,
                &format!("{prefix}{PROJ_V}"),
                hidden,
                kv_dim,
                quant_gs,
                sib_ctx,
            )?
        } else if is_gemma4_lm || allow_k_eq_v {
            // `attention_k_eq_v: true` (Gemma-4-12B-it `gemma4_unified`): value shares key weights.
            k_proj.clone()
        } else {
            return Err(flm_common::Error::Tensor(format!(
                "Missing v_proj weight at '{prefix}{PROJ_V}{SUFFIX_WEIGHT}'"
            )));
        };
        (k_proj, v_proj)
    } else if is_gemma4_lm {
        (
            crate::modules::linear::QuantLinear::zeros_with_group_size(hidden, kv_dim, quant_gs),
            crate::modules::linear::QuantLinear::zeros_with_group_size(hidden, kv_dim, quant_gs),
        )
    } else {
        return Err(flm_common::Error::Tensor(format!(
            "Missing k_proj weight at '{prefix}{PROJ_K}{SUFFIX_WEIGHT}'"
        )));
    };
    let o_proj = load_quant_linear_with_context(
        st,
        &format!("{prefix}{PROJ_O}"),
        o_in_dim,
        hidden,
        quant_gs,
        context,
    )?;

    let q_norm_key = format!("{prefix}{SUFFIX_Q_NORM_WEIGHT}");
    let q_norm = if st.desc(&q_norm_key).is_some() {
        Some(super::tensors::load_rmsnorm_with_kind(
            st,
            &q_norm_key,
            cfg.head_dim,
            eps,
            norm_kind,
        )?)
    } else {
        None
    };

    let k_norm_key = format!("{prefix}{SUFFIX_K_NORM_WEIGHT}");
    let k_norm = if st.desc(&k_norm_key).is_some() {
        Some(super::tensors::load_rmsnorm_with_kind(
            st,
            &k_norm_key,
            cfg.head_dim,
            eps,
            norm_kind,
        )?)
    } else {
        None
    };

    Ok(GqaProjections {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
    })
}

pub(crate) fn load_gqa(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    (spec, raw_config_json): (Option<&ModelSpec>, Option<&serde_json::Value>),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<GqaAttention> {
    let mut cfg = resolve_gqa_config(hidden, l, spec)?;
    if let Some(lr) = spec.and_then(|s| s.quirks.layer_rope(l)) {
        cfg.rope_theta = lr.theta;
        cfg.rope_style = lr.style;
        cfg.partial_rotary_factor = lr.partial_rotary_factor;
    } else if let Some(zt) = spec.and_then(|s| s.quirks.zero_tail_rope())
        && let Some(entry) = zt.per_layer.get(l).and_then(Option::as_ref)
    {
        cfg.rope_theta = entry.theta;
        cfg.partial_rotary_factor = entry.partial_rotary_factor;
    }
    let is_gemma4_lm = super::is_gemma4_checkpoint(st)
        || spec.is_some_and(|s| s.quirks.gemma4_unified().is_some());
    let prefix_probe = resolve_gqa_layer_prefix(st, l);
    if cfg.attn_output_gate {
        let expected_q_rows = cfg
            .num_heads
            .saturating_mul(cfg.head_dim)
            .saturating_mul(GATE_HEAD_MULTIPLIER);
        let q_weight_key = format!("{prefix_probe}{PROJ_Q}{SUFFIX_WEIGHT}");
        if let Some(q_desc) = st.desc(&q_weight_key)
            && q_desc.shape.as_slice().first().copied() != Some(expected_q_rows)
        {
            return Err(flm_common::Error::InvalidShape(format!(
                "Gated attention tensor '{q_weight_key}' shape {:?} disagrees with expected 2 * num_heads * head_dim ({expected_q_rows})",
                q_desc.shape.as_slice()
            )));
        }
    }
    let is_gemma_dual_rope =
        spec.is_some_and(|s| s.arch == flm_common::ArchId::GEMMA2 && s.attn_cfgs.len() > 1);
    if let Some(cj) = raw_config_json
        && (is_gemma_dual_rope || is_gemma4_lm)
    {
        cfg.rope_theta = crate::arch::gemma::adapter::gemma_layer_rope_theta(cj, l);
    } else if is_gemma_dual_rope && cfg.sliding_window > 0 && cfg.rope_theta > DEFAULT_ROPE_THETA {
        cfg.rope_theta = DEFAULT_ROPE_THETA;
    } else if is_gemma4_lm && cfg.sliding_window == 0 {
        cfg.rope_theta = DEFAULT_GEMMA4_GLOBAL_ROPE_THETA;
    }
    let norm_kind = spec.map_or(flm_common::NormKind::RmsNorm, |s| s.norm.kind);
    let allow_k_eq_v = spec
        .and_then(|s| s.quirks.gemma4_unified())
        .is_some_and(|g| g.attention_k_eq_v);
    let p = load_gqa_projections(GqaProjParams {
        st,
        l,
        hidden,
        quant_gs,
        eps,
        norm_kind,
        cfg: &cfg,
        allow_k_eq_v,
        context,
    })?;
    let mut gqa = GqaAttention::new(cfg, p);
    if let Some(s) = spec {
        if let Some(plan) = s.layers.get(l)
            && let Some(AttentionSpec::Gqa(g)) = s.attn_cfgs.get(plan.attn_cfg.get())
        {
            gqa = gqa.with_rope_mode(g.rope_mode);
        }
        let mut layer_rope = s
            .quirks
            .layer_rope(l)
            .cloned()
            .unwrap_or_else(|| s.rope.clone());
        layer_rope.theta = cfg.rope_theta;
        layer_rope.style = cfg.rope_style;
        layer_rope.partial_rotary_factor = cfg.partial_rotary_factor;
        gqa = gqa.with_rope_spec(&layer_rope);
        if let Some(attn_mult) = s.quirks.attention_multiplier() {
            gqa = gqa.with_attention_scale(attn_mult);
        }
    }
    let head_gate_prefix = format!("{prefix_probe}{SUFFIX_LFM3_HEAD_GATE_PROJ}");
    let head_gate_weight = format!("{head_gate_prefix}{SUFFIX_WEIGHT}");
    if let Some(desc) = st.desc(&head_gate_weight)
        && desc.shape.as_slice() == [cfg.num_heads, hidden]
    {
        let gate_proj = load_quant_linear_with_context(
            st,
            &head_gate_prefix,
            hidden,
            cfg.num_heads,
            quant_gs,
            context,
        )?;
        gqa = gqa.with_head_attn_gate_proj(Some(gate_proj));
    }
    let qkv_bias_enabled = spec
        .and_then(|s| {
            s.layers
                .get(l)
                .and_then(|plan| s.attn_cfgs.get(plan.attn_cfg.get()))
        })
        .is_some_and(|attn| matches!(attn, AttentionSpec::Gqa(g) if g.qkv_bias));
    let prefix = resolve_gqa_layer_prefix(st, l);
    if qkv_bias_enabled || st.desc(&format!("{prefix}{PROJ_Q}{SUFFIX_BIAS}")).is_some() {
        let q_bias_key = format!("{prefix}{PROJ_Q}{SUFFIX_BIAS}");
        let q_bias = if st.desc(&q_bias_key).is_some() {
            let raw_q_bias = super::tensors::load_tensor_as_f32(st, &q_bias_key)?;
            if cfg.attn_output_gate {
                Some(deinterleave_gated_q_bias(
                    &raw_q_bias,
                    cfg.num_heads,
                    cfg.head_dim,
                    &q_bias_key,
                )?)
            } else {
                Some(raw_q_bias)
            }
        } else {
            None
        };
        let k_bias_key = format!("{prefix}{PROJ_K}{SUFFIX_BIAS}");
        let k_bias = if st.desc(&k_bias_key).is_some() {
            Some(super::tensors::load_tensor_as_f32(st, &k_bias_key)?)
        } else {
            None
        };
        let v_bias_key = format!("{prefix}{PROJ_V}{SUFFIX_BIAS}");
        let v_bias = if st.desc(&v_bias_key).is_some() {
            Some(super::tensors::load_tensor_as_f32(st, &v_bias_key)?)
        } else {
            None
        };
        gqa = gqa.with_qkv_biases(q_bias, k_bias, v_bias);
    }
    let o_bias_key = format!("{prefix}o_proj{SUFFIX_BIAS}");
    if st.desc(&o_bias_key).is_some() {
        gqa = gqa.with_o_bias(Some(super::tensors::load_tensor_as_f32(st, &o_bias_key)?));
    }
    let sinks_key = format!("{prefix}sinks");
    if st.desc(&sinks_key).is_some() {
        let sinks = super::tensors::load_tensor_as_f32(st, &sinks_key)?;
        if sinks.len() != cfg.num_heads {
            return Err(flm_common::Error::Tensor(format!(
                "Tensor '{sinks_key}' len {} != num_heads {}",
                sinks.len(),
                cfg.num_heads
            )));
        }
        gqa = gqa.with_attn_sinks(Some(sinks));
    }
    if is_gemma4_lm {
        let prop_factor = match raw_config_json {
            Some(cj) => crate::arch::gemma::adapter::gemma_layer_proportional_rope_factor(cj, l),
            None => (cfg.sliding_window == 0).then_some(0.25),
        };
        Ok(gqa.with_gemma4_options(eps, prop_factor))
    } else if let Some(zt) = spec.and_then(|s| s.quirks.zero_tail_rope())
        && let Some(entry) = zt.per_layer.get(l).and_then(Option::as_ref)
        && entry.zero_tail
        && matches!(entry.scaling, flm_common::RopeScaling::None)
    {
        let saved_scale = gqa.scale;
        let mut updated = gqa.with_gemma4_options(eps, Some(entry.partial_rotary_factor));
        updated.scale = saved_scale;
        updated.v_norm_eps = None;
        Ok(updated)
    } else {
        Ok(gqa)
    }
}

fn resolve_gemma4_ple_dim(
    safetensors: &SafeTensors,
    num_layers: usize,
    raw_config_json: Option<&serde_json::Value>,
) -> Result<usize> {
    if let Some(cj) = raw_config_json {
        let cfg_ple = cj
            .get(KEY_TEXT_CONFIG)
            .and_then(|t| {
                t.get(KEY_PLE_DIM)
                    .or_else(|| t.get(KEY_HIDDEN_SIZE_PER_LAYER_INPUT))
            })
            .or_else(|| cj.get(KEY_PLE_DIM))
            .or_else(|| cj.get(KEY_HIDDEN_SIZE_PER_LAYER_INPUT))
            .and_then(serde_json::Value::as_u64);
        if let Some(val) = cfg_ple {
            return usize::try_from(val).map_err(|e| {
                flm_common::Error::Config(format!("Gemma-4 ple_dim {val} overflow: {e}"))
            });
        }
    }
    if let Some(norm_desc) = safetensors.desc(TENSOR_GEMMA4_PLE_NORM_WEIGHT)
        && let Some(&dim) = norm_desc.shape.as_slice().first()
        && dim > 0
    {
        return Ok(dim);
    }
    for l in 0..num_layers {
        let gate_w = format!("language_model.model.layers.{l}.per_layer_input_gate.weight");
        if let Some(desc) = safetensors.desc(&gate_w)
            && let Some(&dim) = desc.shape.as_slice().first()
            && dim > 0
        {
            return Ok(dim);
        }
    }
    Ok(DEFAULT_GEMMA4_PLE_DIM)
}

fn resolve_gemma4_kv_shared_layers(raw_config_json: Option<&serde_json::Value>) -> usize {
    let Some(cj) = raw_config_json else {
        return 0;
    };
    let raw = cj
        .get(KEY_TEXT_CONFIG)
        .and_then(|t| t.get(KEY_NUM_KV_SHARED_LAYERS))
        .or_else(|| cj.get(KEY_NUM_KV_SHARED_LAYERS))
        .and_then(serde_json::Value::as_u64);
    match raw {
        Some(val) => match usize::try_from(val) {
            Ok(count) => count,
            Err(err) => {
                tracing::warn!(val, error = %err, "Gemma-4 num_kv_shared_layers exceeds usize");
                0
            }
        },
        None => 0,
    }
}

fn is_gemma4_layer_full_attention(l: usize, spec: Option<&ModelSpec>) -> bool {
    if let Some(s) = spec
        && let Some(plan) = s.layers.get(l)
        && let Some(AttentionSpec::Gqa(g)) = s.attn_cfgs.get(plan.attn_cfg.get())
    {
        return g.sliding_window.is_none();
    }
    (l + 1).is_multiple_of(DEFAULT_GEMMA_SLIDING_PATTERN)
}

pub(crate) fn load_gemma4_model_ext(
    safetensors: &Arc<SafeTensors>,
    context: Option<&Arc<dyn ComputeDevice>>,
    (num_layers, hidden, vocab, quant_gs, eps): (usize, usize, usize, usize, f32),
    mask: super::ActiveLayerMask,
    (spec, raw_config_json): (Option<&ModelSpec>, Option<&serde_json::Value>),
) -> Result<crate::model::Gemma4ModelExt> {
    use super::{
        layers::maybe_repack_resident_quant_linear,
        tensors::{load_rmsnorm, load_tensor_as_f32},
    };
    let ple_dim = resolve_gemma4_ple_dim(safetensors, num_layers, raw_config_json)?;
    let total_ple_dim = num_layers * ple_dim;
    let per_layer_embed =
        if ple_dim > 0 && safetensors.desc(TENSOR_GEMMA4_PLE_EMBED_WEIGHT).is_some() {
            let embed_tokens_per_layer = load_quant_linear_with_context(
                safetensors,
                TENSOR_GEMMA4_PLE_EMBED,
                total_ple_dim,
                vocab,
                quant_gs,
                None,
            )?;
            let per_layer_model_projection = maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(
                    safetensors,
                    TENSOR_GEMMA4_PLE_MODEL_PROJ,
                    hidden,
                    total_ple_dim,
                    quant_gs,
                    context,
                )?,
                context,
            )?;
            let per_layer_projection_norm =
                load_rmsnorm(safetensors, TENSOR_GEMMA4_PLE_NORM_WEIGHT, ple_dim, eps)?;
            Some(crate::model::Gemma4PerLayerInput {
                ple_dim,
                num_layers,
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
            })
        } else {
            None
        };

    let num_kv_shared_layers = resolve_gemma4_kv_shared_layers(raw_config_json);
    let kv_shared_start = num_layers.saturating_sub(num_kv_shared_layers);
    let mut ext_layers = Vec::with_capacity(num_layers);
    let mut last_own_kv_full: Option<usize> = None;
    let mut last_own_kv_sliding: Option<usize> = None;
    let mut last_own_kv_any: Option<usize> = None;
    for l in 0..num_layers {
        let lm_lp = format!("language_model.model.layers.{l}");
        let lp = if safetensors
            .desc(&format!("{lm_lp}.pre_feedforward_layernorm.weight"))
            .is_some()
        {
            lm_lp
        } else {
            format!("model.layers.{l}")
        };
        let has_own_kv = l < kv_shared_start
            && safetensors
                .desc(&format!("{lp}.self_attn.k_proj.weight"))
                .is_some();
        let is_full = is_gemma4_layer_full_attention(l, spec);
        let kv_shared_from = if has_own_kv {
            if is_full {
                last_own_kv_full = Some(l);
            } else {
                last_own_kv_sliding = Some(l);
            }
            last_own_kv_any = Some(l);
            None
        } else {
            let donor = if is_full {
                last_own_kv_full.or(last_own_kv_any)
            } else {
                last_own_kv_sliding.or(last_own_kv_any)
            };
            let donor_idx = donor.ok_or_else(|| {
                flm_common::Error::Tensor(format!(
                    "Gemma-4 layer {l} omits k_proj.weight but no preceding layer owns a KV cache"
                ))
            })?;
            Some(donor_idx)
        };
        if !mask.is_layer_active(l) {
            let zero_norm = || crate::modules::norm::RmsNorm::empty_placeholder(eps);
            ext_layers.push(crate::model::Gemma4LayerExt {
                pre_feedforward_layernorm: zero_norm(),
                post_feedforward_layernorm: zero_norm(),
                kv_shared_from,
                per_layer_input_gate: None,
                per_layer_projection: None,
                post_per_layer_input_norm: None,
                layer_scalar: None,
            });
            continue;
        }
        let pre_feedforward_layernorm = load_rmsnorm(
            safetensors,
            &format!("{lp}.pre_feedforward_layernorm.weight"),
            hidden,
            eps,
        )?;
        let post_feedforward_layernorm = load_rmsnorm(
            safetensors,
            &format!("{lp}.post_feedforward_layernorm.weight"),
            hidden,
            eps,
        )?;
        let per_layer_input_gate = if safetensors
            .desc(&format!("{lp}.per_layer_input_gate.weight"))
            .is_some()
        {
            Some(maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(
                    safetensors,
                    &format!("{lp}.per_layer_input_gate"),
                    hidden,
                    ple_dim,
                    quant_gs,
                    context,
                )?,
                context,
            )?)
        } else {
            None
        };
        let per_layer_projection = if safetensors
            .desc(&format!("{lp}.per_layer_projection.weight"))
            .is_some()
        {
            Some(maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(
                    safetensors,
                    &format!("{lp}.per_layer_projection"),
                    ple_dim,
                    hidden,
                    quant_gs,
                    context,
                )?,
                context,
            )?)
        } else {
            None
        };
        let post_per_layer_input_norm = if safetensors
            .desc(&format!("{lp}.post_per_layer_input_norm.weight"))
            .is_some()
        {
            Some(load_rmsnorm(
                safetensors,
                &format!("{lp}.post_per_layer_input_norm.weight"),
                hidden,
                eps,
            )?)
        } else {
            None
        };
        let layer_scalar = match load_tensor_as_f32(safetensors, &format!("{lp}.layer_scalar")) {
            Ok(v) => v.first().copied(),
            Err(err) => {
                tracing::trace!(layer = %lp, error = %err, "optional layer_scalar tensor not present");
                None
            }
        };
        ext_layers.push(crate::model::Gemma4LayerExt {
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            kv_shared_from,
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
            layer_scalar,
        });
    }
    let hidden_u16 = u16::try_from(hidden).map_err(|e| {
        flm_common::Error::Config(format!(
            "Gemma-4 hidden_size {hidden} exceeds u16::MAX: {e}"
        ))
    })?;
    let embed_scale = f32::from(hidden_u16).sqrt();
    let final_logit_softcap = raw_config_json
        .and_then(|cj| {
            cj.get(KEY_TEXT_CONFIG)
                .and_then(|t| t.get(KEY_FINAL_LOGIT_SOFTCAP))
                .or_else(|| cj.get(KEY_FINAL_LOGIT_SOFTCAP))
        })
        .map_or(Some(DEFAULT_GEMMA4_FINAL_LOGIT_SOFTCAP), |v| {
            v.as_f64().map(|f| {
                flm_common::sampling::f64_to_f32_lossy(f, DEFAULT_GEMMA4_FINAL_LOGIT_SOFTCAP)
            })
        });
    Ok(crate::model::Gemma4ModelExt {
        embed_scale,
        final_logit_softcap,
        per_layer_embed,
        layers: ext_layers,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use flm_common::{DType, Shape};
    use flm_safetensors::{DeclaredTensor, SafeTensorsWriter};

    use super::*;

    const TEST_HIDDEN: usize = 64;
    const TEST_QUANT_GS: usize = 64;
    const TEST_EPS: f32 = 1e-5;

    #[test]
    fn test_load_gqa_resolves_model_text_model_layers_prefix() {
        let proj_names = [PROJ_Q, PROJ_K, PROJ_V, PROJ_O];
        let elems = TEST_HIDDEN * TEST_HIDDEN;
        let zero_bf16 = half::bf16::from_f32(0.0).to_le_bytes();
        let payload: Vec<u8> = std::iter::repeat_n(zero_bf16, elems).flatten().collect();
        let tensor_names: Vec<String> = proj_names
            .iter()
            .map(|proj| {
                format!("{MODEL_TEXT_MODEL_LAYERS_PREFIX}0{PREFIX_SELF_ATTN}{proj}{SUFFIX_WEIGHT}")
            })
            .collect();
        let decls: Vec<DeclaredTensor> = tensor_names
            .iter()
            .map(|name| {
                DeclaredTensor::new(
                    name.clone(),
                    DType::BF16,
                    Shape::new(&[TEST_HIDDEN, TEST_HIDDEN]).expect("valid shape"),
                )
                .expect("valid tensor decl")
            })
            .collect();
        let mut buf = Vec::new();
        let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())
            .expect("begin safetensors writer");
        for name in &tensor_names {
            writer
                .write_tensor(name, &payload)
                .expect("write bf16 weight");
        }
        let receipt = writer.finish().expect("finish safetensors");
        assert!(receipt.total_bytes > 0);

        let st = Arc::new(SafeTensors::from_bytes(&buf).expect("parse safetensors"));
        let gqa = load_gqa(
            &st,
            0,
            TEST_HIDDEN,
            TEST_QUANT_GS,
            TEST_EPS,
            (None, None),
            None,
        )
        .expect("load_gqa should resolve model.text_model.layers. prefix");
        assert_eq!(gqa.num_heads, 1);
        assert_eq!(gqa.head_dim, TEST_HIDDEN);
    }
}
