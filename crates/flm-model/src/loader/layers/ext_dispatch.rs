//! Unified dispatch and checkpoint validation for late-2026 architecture loaders (`Track L207.B`):
//! `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Amazon-FMR/Ergo`, `Gemma-4-12B-it` (`gemma4_unified`),
//! `GLM-5.3-Flash` (`mHC`), `LiquidAI/LFM3` (`conv_L_cache = 7` + zero-tail `RoPE` + sandwich norms),
//! and `DeepSeek-V4` (`o_lora_rank` + `MQA-512` `wkv`).

use std::sync::Arc;

use flm_common::{
    ArchId, AttentionKind, AttentionSpec, Error, LayerPlan, MlpKind, MlpSpec, ModelSpec, Result,
};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::{
        ActiveLayerMask,
        constants::{
            PREFIX_LANGUAGE_MODEL_LAYERS, PREFIX_LAYERS, PREFIX_MODEL_LANGUAGE_MODEL_LAYERS,
            SUFFIX_INPUT_LAYERNORM, SUFFIX_POST_ATTENTION_LAYERNORM, TENSOR_BARE_EMBED_TOKENS,
            TENSOR_BARE_EMBED_TOKENS_WEIGHT, TENSOR_BARE_NORM_WEIGHT, TENSOR_EMBED_TOKENS,
            TENSOR_EMBED_TOKENS_WEIGHT, TENSOR_LANGUAGE_MODEL_EMBED_TOKENS,
            TENSOR_LANGUAGE_MODEL_NORM_WEIGHT, TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS,
            TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS_WEIGHT,
            TENSOR_MODEL_LANGUAGE_MODEL_NORM_WEIGHT, TENSOR_MULTIMODAL_EMBED_TOKENS,
            TENSOR_NORM_WEIGHT, TENSOR_WORD_EMBEDDINGS,
        },
        tensors::{load_quant_linear_with_context, load_rmsnorm_with_kind},
    },
    build_custom_zero_tail_rope, load_deepseek_v4_attn, load_ergo_attention, load_ergo_dense_mlp,
    load_ergo_layer_norms, load_ergo_moe, load_lfm3_layer_norms, load_lfm3_short_conv,
    load_mhc_model_ext, load_muse_glimmer_attention, load_muse_glimmer_norms,
    load_qwen4_indexer_layers, load_qwen4_ple_layers, maybe_repack_resident_quant_linear,
    nemotron_h,
    qwen3_tts::load_qwen3_tts_code_predictor_if_present,
    ultravox::load_ultravox_projector_if_present,
};
use crate::{
    model::{ArchRuntimeExt, AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        flung::FlungRuntime,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        looped_core::generic_loop::ModelLoopedRuntime,
        norm::RmsNorm,
        prerouter::{FeatureTopKMode, PrerouterHead},
        recurrent::Mamba2LayerWeights,
    },
};

const TENSOR_TALKER_CODEC_EMBED: &str = "talker.model.codec_embedding";
const TENSOR_TALKER_CODEC_EMBED_WEIGHT: &str = "talker.model.codec_embedding.weight";
const TENSOR_TALKER_EMBED_TOKENS: &str = "talker.model.embed_tokens";
const TENSOR_TALKER_EMBED_TOKENS_WEIGHT: &str = "talker.model.embed_tokens.weight";
const TENSOR_TALKER_NORM_WEIGHT: &str = "talker.model.norm.weight";
const TENSOR_TALKER_CODEC_HEAD: &str = "talker.codec_head";
const TENSOR_TALKER_CODEC_HEAD_WEIGHT: &str = "talker.codec_head.weight";
const PREFIX_TALKER_LAYERS: &str = "talker.model.layers.";
const TENSOR_LANGUAGE_EMBED_TOKENS: &str = "language.model.embed_tokens";
const TENSOR_LANGUAGE_EMBED_TOKENS_WEIGHT: &str = "language.model.embed_tokens.weight";
const TENSOR_LANGUAGE_NORM_WEIGHT: &str = "language.model.norm.weight";
const PREFIX_LANGUAGE_LAYERS: &str = "language.model.layers.";
const TENSOR_BACKBONE_EMBEDDINGS: &str = "backbone.embeddings";
const TENSOR_BACKBONE_EMBEDDINGS_WEIGHT: &str = "backbone.embeddings.weight";
const TENSOR_BACKBONE_NORM_WEIGHT: &str = "backbone.norm_f.weight";
const TENSOR_MODEL_NORM_F_WEIGHT: &str = "model.norm_f.weight";
const TENSOR_FLUNG_EMBED_WEIGHT: &str = "embed_table.weight";
const TENSOR_FLUNG_OUTPUT_PROJ: &str = "output_head.proj";
const TENSOR_FLUNG_OUTPUT_PROJ_WEIGHT: &str = "output_head.proj.weight";
const TENSOR_FLUNG_TIME_IN_WEIGHT: &str = "time_embed.mlp.in_layer.weight";
const TENSOR_FLUNG_TIME_OUT_WEIGHT: &str = "time_embed.mlp.out_layer.weight";
const TENSOR_FLUNG_BLOCK0_QKV: &str = "blocks.0.attn.qkv.weight";
const UNIT_NORM_WEIGHT_F32: f32 = 1.0;

/// Resolve checkpoint embedding and final norm tensor prefixes across standard HF (`model.*`),
/// multimodal (`language_model.model.*`), `deepseek_vl_v2` (`language.model.*`), `Qwen4`
/// (`model.language_model.*`), `Qwen3-TTS` (`talker.model.*`), `Flung` (`output_head.proj`),
/// and `Ergo` (`embed_tokens` / `norm.weight`).
#[must_use]
pub(crate) fn resolve_trunk_embed_and_norm_names(st: &SafeTensors) -> (&'static str, &'static str) {
    if st.desc(TENSOR_FLUNG_EMBED_WEIGHT).is_some()
        && st.desc(TENSOR_FLUNG_OUTPUT_PROJ_WEIGHT).is_some()
    {
        return (TENSOR_FLUNG_OUTPUT_PROJ, TENSOR_NORM_WEIGHT);
    }
    if st.desc(TENSOR_TALKER_CODEC_EMBED_WEIGHT).is_some() {
        return (TENSOR_TALKER_CODEC_EMBED, TENSOR_TALKER_NORM_WEIGHT);
    }
    if st.desc(TENSOR_TALKER_EMBED_TOKENS_WEIGHT).is_some() {
        return (TENSOR_TALKER_EMBED_TOKENS, TENSOR_TALKER_NORM_WEIGHT);
    }
    if st.desc(TENSOR_LANGUAGE_EMBED_TOKENS_WEIGHT).is_some() {
        return (TENSOR_LANGUAGE_EMBED_TOKENS, TENSOR_LANGUAGE_NORM_WEIGHT);
    }
    if st.desc(TENSOR_BACKBONE_EMBEDDINGS_WEIGHT).is_some() {
        return (TENSOR_BACKBONE_EMBEDDINGS, TENSOR_BACKBONE_NORM_WEIGHT);
    }
    let embed_name = if st.desc(TENSOR_MULTIMODAL_EMBED_TOKENS).is_some() {
        TENSOR_LANGUAGE_MODEL_EMBED_TOKENS
    } else if st
        .desc(TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS_WEIGHT)
        .is_some()
    {
        TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS
    } else if st.desc(TENSOR_EMBED_TOKENS_WEIGHT).is_some() {
        TENSOR_EMBED_TOKENS
    } else if st.desc(TENSOR_BARE_EMBED_TOKENS_WEIGHT).is_some() {
        TENSOR_BARE_EMBED_TOKENS
    } else {
        TENSOR_WORD_EMBEDDINGS
    };

    let norm_name = if st.desc(TENSOR_LANGUAGE_MODEL_NORM_WEIGHT).is_some()
        && st.desc(TENSOR_MULTIMODAL_EMBED_TOKENS).is_some()
    {
        TENSOR_LANGUAGE_MODEL_NORM_WEIGHT
    } else if st.desc(TENSOR_MODEL_LANGUAGE_MODEL_NORM_WEIGHT).is_some() {
        TENSOR_MODEL_LANGUAGE_MODEL_NORM_WEIGHT
    } else if st.desc(TENSOR_NORM_WEIGHT).is_some() {
        TENSOR_NORM_WEIGHT
    } else if st.desc(TENSOR_BARE_NORM_WEIGHT).is_some() {
        TENSOR_BARE_NORM_WEIGHT
    } else if st.desc(TENSOR_LANGUAGE_MODEL_NORM_WEIGHT).is_some() {
        TENSOR_LANGUAGE_MODEL_NORM_WEIGHT
    } else if st.desc(TENSOR_MODEL_NORM_F_WEIGHT).is_some() {
        TENSOR_MODEL_NORM_F_WEIGHT
    } else {
        TENSOR_NORM_WEIGHT
    };

    (embed_name, norm_name)
}

/// Resolve standard decoder layer prefix (`language_model.model.layers.{l}`,
/// `model.language_model.layers.{l}`, `talker.model.layers.{l}`, or `model.layers.{l}`).
#[must_use]
pub(crate) fn resolve_standard_layer_prefix(st: &SafeTensors, l: usize) -> String {
    let lm_prefix = format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{l}");
    if st
        .desc(&format!("{lm_prefix}{SUFFIX_INPUT_LAYERNORM}"))
        .is_some()
    {
        return lm_prefix;
    }
    let lang_prefix = format!("{PREFIX_LANGUAGE_LAYERS}{l}");
    if st
        .desc(&format!("{lang_prefix}{SUFFIX_INPUT_LAYERNORM}"))
        .is_some()
    {
        return lang_prefix;
    }
    let q4_prefix = format!("{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}");
    if st
        .desc(&format!("{q4_prefix}{SUFFIX_INPUT_LAYERNORM}"))
        .is_some()
    {
        return q4_prefix;
    }
    let talker_prefix = format!("{PREFIX_TALKER_LAYERS}{l}");
    if st
        .desc(&format!("{talker_prefix}{SUFFIX_INPUT_LAYERNORM}"))
        .is_some()
    {
        return talker_prefix;
    }
    format!("{PREFIX_LAYERS}{l}")
}

/// Returns `true` when `spec` uses a late-2026 fused or extended tensor layout whose validation
/// is handled by [`validate_extended_checkpoint`] instead of generic `WeightMap::validate_spec`.
#[must_use]
pub(crate) fn uses_custom_extended_validation(spec: &ModelSpec) -> bool {
    matches!(
        spec.arch,
        ArchId::ERGO
            | ArchId::LFM3
            | ArchId::QWEN4_MOE
            | ArchId::FLUNG
            | ArchId::NEO_CHAT
            | ArchId::QWEN3_TTS
            | ArchId::ULTRAVOX
            | ArchId::AION
            | ArchId::INFIX
            | ArchId::KOLIBRI
            | ArchId::OLMICRO
            | ArchId::VARLOOP
            | ArchId::NEMOTRON_H
    ) || (spec.arch == ArchId::DEEPSEEK_V3
        && spec
            .layers
            .iter()
            .any(|p| p.attention == AttentionKind::Gqa))
        || spec.attn_cfgs.len() > 1
        || spec
            .layers
            .iter()
            .any(|p| spec.quirks.layer_rope(p.layer_idx.get()).is_some())
        || spec.quirks.deepseek_v4_attn().is_some()
        || spec.quirks.hyper_connection().is_some()
        || spec.quirks.indexed_attention().is_some()
        || spec.quirks.linear_allow_neg_eigval()
        || spec.quirks.looped_model().is_some()
        || spec
            .quirks
            .gemma4_unified()
            .is_some_and(|g| g.attention_k_eq_v)
}

/// Strictly validate checkpoint endpoints and architecture-specific extension tensors before loading.
///
/// # Errors
/// Returns [`Error::MissingTensor`] if any mandatory embedding, norm, or architecture tensor is absent.
pub(crate) fn validate_extended_checkpoint(st: &SafeTensors, spec: &ModelSpec) -> Result<()> {
    if spec.arch == ArchId::FLUNG {
        for req in [
            TENSOR_FLUNG_EMBED_WEIGHT,
            TENSOR_FLUNG_OUTPUT_PROJ_WEIGHT,
            TENSOR_FLUNG_TIME_IN_WEIGHT,
            TENSOR_FLUNG_TIME_OUT_WEIGHT,
            TENSOR_FLUNG_BLOCK0_QKV,
        ] {
            if st.desc(req).is_none() {
                return Err(Error::MissingTensor(req.to_owned()));
            }
        }
        return Ok(());
    }
    let (embed_name, norm_name) = resolve_trunk_embed_and_norm_names(st);
    let embed_w = format!("{embed_name}.weight");
    if st.desc(&embed_w).is_none() {
        return Err(Error::MissingTensor(embed_w));
    }
    if st.desc(norm_name).is_none() {
        return Err(Error::MissingTensor(norm_name.to_owned()));
    }
    if spec.arch == ArchId::ERGO {
        for plan in &spec.layers {
            let l = plan.layer_idx.get();
            let wqkv = crate::arch::ergo::ERGO_NAMER.wqkv_name(l, flm_common::WeightPart::Weight);
            if st.desc(wqkv.as_str()).is_none() {
                return Err(Error::MissingTensor(wqkv.0));
            }
        }
    }
    if let Some(dsv4) = spec.quirks.deepseek_v4_attn() {
        for plan in &spec.layers {
            if plan.attention != AttentionKind::Mla {
                continue;
            }
            let l = plan.layer_idx.get();
            let oa = format!("model.layers.{l}.self_attn.o_a_proj.weight");
            let ob = format!("model.layers.{l}.self_attn.o_b_proj.weight");
            let on = format!("model.layers.{l}.self_attn.o_a_layernorm.weight");
            for key in [oa, ob, on] {
                if st.desc(&key).is_none() {
                    return Err(Error::MissingTensor(key));
                }
            }
            if dsv4.mqa_wkv_head_dim.is_some() {
                let wkv = format!("model.layers.{l}.self_attn.wkv.weight");
                if st.desc(&wkv).is_none() {
                    return Err(Error::MissingTensor(wkv));
                }
            }
        }
    }
    Ok(())
}

/// Load a complete [`DecoderLayer`] for `Ergo` (`model_type: "ergo"`), populating per-layer
/// residual scales and `moe_expert_output_rms_norm` inside `arch_ext`.
///
/// # Errors
/// Returns [`Error`] if any required `Ergo` layer tensor is absent or invalid.
pub(crate) fn load_ergo_decoder_layer(
    st: &Arc<SafeTensors>,
    plan: &LayerPlan,
    spec: &ModelSpec,
    (hidden, quant_gs, eps): (usize, usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
    arch_ext: &mut ArchRuntimeExt,
) -> Result<DecoderLayer> {
    let l = plan.layer_idx.get();
    let norms = load_ergo_layer_norms(st.as_ref(), l, hidden, eps)?;
    if let Some(slot) = arch_ext.residual_scales.get_mut(l) {
        *slot = norms.residual_scales;
    }
    let attention = AttentionModule::Gqa(load_ergo_attention(
        st, l, hidden, quant_gs, eps, spec, context,
    )?);
    let mlp_cfg = spec
        .mlp_cfgs
        .get(plan.mlp_cfg.get())
        .ok_or_else(|| Error::Config(format!("Ergo layer {l} missing mlp_cfg")))?;
    let mlp = match (plan.mlp, mlp_cfg) {
        (MlpKind::Dense, MlpSpec::Dense(d)) => MlpModule::Dense(Box::new(load_ergo_dense_mlp(
            st,
            l,
            hidden,
            d.intermediate,
            quant_gs,
            context,
        )?)),
        (MlpKind::Moe, MlpSpec::Moe(m)) => {
            let ergo_scaling = spec
                .quirks
                .ergo()
                .map_or(1.0, |e| e.moe_routed_scaling_factor);
            let (moe, out_norms) =
                load_ergo_moe(st.as_ref(), l, hidden, m, quant_gs, eps, ergo_scaling)?;
            if let Some(slot) = arch_ext.moe_output_norms.get_mut(l) {
                *slot = out_norms;
            }
            MlpModule::Moe(moe)
        }
        _ => {
            return Err(Error::Config(format!(
                "Ergo layer {l} plan mlp kind disagrees with mlp_cfg"
            )));
        }
    };
    Ok(DecoderLayer {
        layer_idx: plan.layer_idx,
        plan: *plan,
        input_layernorm: norms.attn_norm,
        attention,
        post_self_attn_layernorm: norms.post_self_attn,
        post_attention_layernorm: norms.ffn_norm,
        mlp,
        post_feedforward_layernorm: norms.post_ffn,
        prerouter: PrerouterHead::load_layer_from_safetensors(
            st.as_ref(),
            l,
            FeatureTopKMode::Executed,
        )?,
    })
}

/// Load norms for an `LFM3` or standard decoder layer.
///
/// # Errors
/// Returns [`Error`] if norm weights are missing or mis-shaped.
pub(crate) fn load_standard_or_lfm3_norms(
    st: &SafeTensors,
    l: usize,
    hidden: usize,
    eps: f32,
    spec: Option<&ModelSpec>,
) -> Result<(RmsNorm, Option<RmsNorm>, RmsNorm, Option<RmsNorm>)> {
    if spec.is_some_and(|s| s.arch == ArchId::FLUNG) {
        return Ok((
            RmsNorm::new(hidden, eps, vec![UNIT_NORM_WEIGHT_F32; hidden]),
            None,
            RmsNorm::new(hidden, eps, vec![UNIT_NORM_WEIGHT_F32; hidden]),
            None,
        ));
    }
    let norm_kind = spec.map_or(flm_common::NormKind::RmsNorm, |s| s.norm.kind);
    if let Some(glimmer) = spec.and_then(|s| s.quirks.muse_glimmer()) {
        let norms = load_muse_glimmer_norms(st, l, hidden, eps, glimmer)?;
        return Ok((
            norms.input,
            Some(norms.post_self_attn),
            norms.pre_ffn,
            Some(norms.post_ffn),
        ));
    }
    if let Some(lfm3) = spec.and_then(|s| s.quirks.lfm3()) {
        return load_lfm3_layer_norms(st, l, hidden, eps, norm_kind, lfm3.use_sandwich_norm);
    }
    let layer_prefix = resolve_standard_layer_prefix(st, l);
    Ok((
        load_rmsnorm_with_kind(
            st,
            &format!("{layer_prefix}{SUFFIX_INPUT_LAYERNORM}"),
            hidden,
            eps,
            norm_kind,
        )?,
        None,
        load_rmsnorm_with_kind(
            st,
            &format!("{layer_prefix}{SUFFIX_POST_ATTENTION_LAYERNORM}"),
            hidden,
            eps,
            norm_kind,
        )?,
        None,
    ))
}

/// Try loading an extended attention module (`Flung` placeholder, `LFM3` short-conv, or `DeepSeek-V4`
/// `o_lora_rank`/`wkv`) and record any per-layer custom `RoPE` / short-conv / `DeepSeek-V4` runtime
/// extension into `arch_ext`.
///
/// # Errors
/// Returns [`Error`] if an extended architecture layer fails weight loading.
pub(crate) fn try_load_extended_attention(
    st: &Arc<SafeTensors>,
    plan: &LayerPlan,
    spec: &ModelSpec,
    (hidden, quant_gs, eps): (usize, usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
    arch_ext: &mut ArchRuntimeExt,
) -> Result<Option<AttentionModule>> {
    let l = plan.layer_idx.get();
    if spec.arch == ArchId::FLUNG {
        let Some(AttentionSpec::Gqa(gqa_spec)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
            return Err(Error::Config(format!(
                "Flung layer {l} missing AttentionSpec::Gqa"
            )));
        };
        let cfg = GqaConfig {
            num_heads: gqa_spec.q_heads.get(),
            num_kv_heads: gqa_spec.kv_heads.get(),
            head_dim: gqa_spec.head_dim,
            softcap: gqa_spec.logit_softcap.unwrap_or(0.0),
            sliding_window: gqa_spec
                .sliding_window
                .map_or(0, flm_common::WindowSize::get),
            rope_theta: spec.rope.theta,
            rope_style: spec.rope.style,
            attn_output_gate: false,
            partial_rotary_factor: spec.rope.partial_rotary_factor,
        };
        cfg.validate()?;
        let zero = QuantLinear::zeros_with_group_size(0, 0, quant_gs);
        let placeholder = GqaAttention::new(
            cfg,
            GqaProjections {
                q_proj: zero.clone(),
                k_proj: zero.clone(),
                v_proj: zero.clone(),
                o_proj: zero,
                q_norm: None,
                k_norm: None,
            },
        );
        return Ok(Some(AttentionModule::Gqa(placeholder)));
    }
    if let Some(glimmer) = spec.quirks.muse_glimmer() {
        let dims = (hidden, quant_gs, eps);
        let gqa = load_muse_glimmer_attention(st, plan, spec, glimmer, dims, context)?;
        return Ok(Some(AttentionModule::Gqa(gqa)));
    }
    if let Some(lfm3) = spec.quirks.lfm3()
        && plan.attention == AttentionKind::Mamba2
    {
        let short_conv = load_lfm3_short_conv(st, l, hidden, lfm3.conv_l_cache, quant_gs, context)?;
        let Some(AttentionSpec::Mamba2(m)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
            return Err(Error::Config(format!(
                "LFM3 conv layer {l} missing AttentionSpec::Mamba2"
            )));
        };
        let placeholder = Mamba2LayerWeights {
            num_heads: m.num_heads.get(),
            head_dim: m.head_dim,
            d_state: m.d_state,
            conv_kernel: m.conv_kernel_size,
            in_proj: Vec::new(),
            conv1d: Vec::new(),
            dt_proj: Vec::new(),
            dt_bias: Vec::new(),
            a_log: Vec::new(),
            d_skip: Vec::new(),
            out_proj: Vec::new(),
        };
        if let Some(slot) = arch_ext.short_conv_layers.get_mut(l) {
            *slot = Some(short_conv);
        }
        return Ok(Some(AttentionModule::Mamba2(Box::new(placeholder))));
    }

    if let Some(dsv4) = spec.quirks.deepseek_v4_attn()
        && plan.attention == AttentionKind::Mla
    {
        let Some(AttentionSpec::Mla(mla_spec)) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
            return Err(Error::Config(format!(
                "DeepSeek-V4 layer {l} missing AttentionSpec::Mla"
            )));
        };
        let (attn_mod, v4_ext) = load_deepseek_v4_attn(
            st,
            l,
            hidden,
            (quant_gs, eps),
            (mla_spec, *dsv4, &spec.rope),
            context,
        )?;
        if let Some(slot) = arch_ext.dsv4_attn_layers.get_mut(l) {
            *slot = Some(v4_ext);
        }
        return Ok(Some(attn_mod));
    }

    if plan.attention == AttentionKind::Gqa
        && let Some(custom_rope) = build_custom_zero_tail_rope(spec, l)?
        && let Some(slot) = arch_ext.custom_gqa_ropes.get_mut(l)
    {
        *slot = Some(custom_rope);
    }

    Ok(None)
}

/// Attach `MhcModelExt`, `ArchRuntimeExt` (including `Qwen4` `PLE` and sparse Lightning Indexer),
/// and `gemma4_unified` final logit softcapping onto `model`.
///
/// # Errors
/// Returns [`Error`] if Hyper-Connection, `Qwen4` `PLE`, or `Qwen4` Indexer weights are missing or invalid.
pub(crate) fn attach_late_2026_model_extensions(
    mut model: Model,
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    (quant_gs, eps): (usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
    mut arch_ext: ArchRuntimeExt,
) -> Result<Model> {
    if spec.quirks.linear_allow_neg_eigval() {
        for layer in &mut model.layers {
            if let AttentionModule::Kda(kda) = &mut layer.attention {
                kda.allow_neg_eigval = true;
            }
        }
    }
    if spec.arch == ArchId::FLUNG {
        let flung_rt = FlungRuntime::load_from_safetensors(st.as_ref(), spec)?;
        model = model.with_flung_runtime(flung_rt);
    }
    if spec.arch == ArchId::QWEN3_TTS {
        if mask.includes_head() && st.desc(TENSOR_TALKER_CODEC_HEAD_WEIGHT).is_some() {
            let head = load_quant_linear_with_context(
                st,
                TENSOR_TALKER_CODEC_HEAD,
                spec.dims.hidden_size,
                spec.dims.vocab_size,
                quant_gs,
                context,
            )?;
            model.lm_head = maybe_repack_resident_quant_linear(head, context)?;
        }
        if let Some(cp) = load_qwen3_tts_code_predictor_if_present(st, spec, quant_gs, context)? {
            model = model.with_qwen3_tts_code_predictor(cp);
        }
    }
    if spec.arch == ArchId::ULTRAVOX
        && let Some(proj) = load_ultravox_projector_if_present(st.as_ref(), spec)?
    {
        model = model.with_ultravox_projector(proj);
    }
    if let Some(looped_rt) = ModelLoopedRuntime::load_from_safetensors(st.as_ref(), spec)? {
        if model.layers.len() != looped_rt.spec.num_physical_layers {
            return Err(Error::Config(format!(
                "LoopedModelSpec num_physical_layers ({}) != loaded model.layers.len() ({})",
                looped_rt.spec.num_physical_layers,
                model.layers.len()
            )));
        }
        model = model.with_looped_runtime(looped_rt);
    }
    if let Some(mixer_stack) = nemotron_h::load_mixer_stack(st, spec, (quant_gs, eps))? {
        model = model
            .with_unrolled_stack_loop(mask)?
            .with_mixer_stack(Some(Arc::new(mixer_stack)), mask)?;
    }
    if let Some(mhc_ext) = load_mhc_model_ext(st.as_ref(), spec, mask, eps)? {
        model = model.with_mhc_ext(mhc_ext);
    }
    arch_ext.qwen4_ple_layers = load_qwen4_ple_layers(st, spec, mask, quant_gs, eps, context)?;
    arch_ext.qwen4_indexer_layers = load_qwen4_indexer_layers(st, spec, mask, quant_gs, context)?;
    if arch_ext.has_any_active() {
        model = model.with_arch_ext(arch_ext);
    }
    if let Some(cap) = spec
        .quirks
        .gemma4_unified()
        .and_then(|g| g.final_logit_softcapping)
        && model.final_logit_softcapping.is_none()
    {
        model = model.with_final_logit_softcapping(Some(cap));
    }
    Ok(model)
}
