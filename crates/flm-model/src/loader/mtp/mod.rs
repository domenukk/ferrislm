//! `SafeTensors` loader for in-model Multi-Token Prediction (`MTP` / `nextn`) predictor modules.
//!
//! Supports:
//! - `DeepSeek-V3` / `DeepSeek-R1` (`model.layers.{L + k}.{enorm,hnorm,eh_proj,shared_head.*}`,
//!   plus `language_model.model.layers.{L + k}.*` and `model.layers.{L + k}.nextn.*`),
//! - `Qwen3-Next` / `Qwen3.5` (`{mtp,model.mtp,language_model.mtp,model.language_model.mtp}.*`:
//!   `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `fc`, `norm`, and `layers.{k}.*`).

mod mlp;

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, Error, LayerIdx, LayerPlan, MlaSpec, ModelSpec, NormKind,
    Result, WindowSize, spec::FULL_ROTARY_FACTOR,
};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use self::mlp::load_prefixed_mtp_mlp;
use super::{
    ActiveLayerMask,
    constants::{
        PROJ_DENSE, PROJ_G, PROJ_K, PROJ_KV_A, PROJ_KV_B, PROJ_O, PROJ_Q, PROJ_Q_A, PROJ_Q_B,
        PROJ_V, SUFFIX_KVA_NORM, SUFFIX_QA_NORM, SUFFIX_SCALES, SUFFIX_WEIGHT,
    },
    layers::{
        load_quant_linear_deinterleaved_gate, maybe_repack_resident_quant_linear,
        sibling_upload_ctx,
    },
    tensors::{load_quant_linear_with_context, load_rmsnorm_with_kind, load_tensor_as_f32},
};
use crate::{
    model::{AttentionModule, DecoderLayer},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        mla::{MlaAttention, MlaProjections},
        mtp::{MtpFlavor, NativeMtpModule},
    },
};

const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_NUM_NEXTN: &str = "num_nextn_predict_layers";
const KEY_MTP_NUM_HIDDEN: &str = "mtp_num_hidden_layers";
const MAX_AUTO_DETECT_MTP_LAYERS: usize = 16;
pub(super) const MTP_FUSION_FACTOR: usize = 2;
const DEFAULT_GQA_HEAD_DIM_LARGE: usize = 128;
const DEFAULT_GQA_HEAD_DIM_SMALL: usize = 64;
const HIDDEN_LARGE_THRESHOLD: usize = 2048;

const QWEN_MTP_ROOT_CANDIDATES: &[&str] = &[
    "mtp",
    "model.mtp",
    "language_model.mtp",
    "model.language_model.mtp",
    "model.text_model.mtp",
];

const NEXTN_ROOT_TEMPLATES: &[&str] = &[
    "model.layers",
    "language_model.model.layers",
    "model.language_model.layers",
];

/// Input parameters for loading in-model [`NativeMtpModule`]s from a [`SafeTensors`] checkpoint.
pub(crate) struct MtpSafetensorsLoadRequest<'a> {
    pub(crate) st: &'a Arc<SafeTensors>,
    pub(crate) spec: &'a ModelSpec,
    pub(crate) raw_config_json: Option<&'a serde_json::Value>,
    pub(crate) mask: ActiveLayerMask,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) quant_gs: usize,
    pub(crate) eps: f32,
    pub(crate) context: Option<&'a Arc<dyn ComputeDevice>>,
}

/// Loads all present and configured in-model [`NativeMtpModule`]s when `req.mask.includes_mtp()`.
///
/// Returns an empty vector immediately when `!req.mask.includes_mtp()` (so worker shards retain
/// zero `MTP` weights). Fails loudly if a partial/malformed `MTP` module is encountered (such as
/// `enorm`/`hnorm`/`eh_proj` without `shared_head.norm`, or `mtp.fc` without `mtp.norm`/`layers`).
pub(crate) fn load_native_mtp_modules(
    req: &MtpSafetensorsLoadRequest<'_>,
) -> Result<Vec<NativeMtpModule>> {
    if !req.mask.includes_mtp() {
        return Ok(Vec::new());
    }
    if req.spec.arch == crate::arch::gigachat4::ARCH_ID_GIGACHAT4 {
        let nextn_probe = format!(
            "model.layers.{}.input_layernorm.weight",
            req.spec.dims.num_hidden_layers
        );
        if req.st.desc(&nextn_probe).is_some() {
            tracing::warn!(
                layer = req.spec.dims.num_hidden_layers,
                "Skipping GigaChat-4 native MTP layer: GatedNorm MTP head differs from DeepSeek nextn"
            );
        }
        return Ok(Vec::new());
    }
    if let Some(qwen_root) = detect_qwen_mtp_root(req.st) {
        return load_qwen_mtp_modules(req, qwen_root);
    }
    load_deepseek_nextn_modules(req)
}

fn read_config_usize(cfg: Option<&serde_json::Value>, key: &str) -> Option<usize> {
    let root = cfg?;
    let raw = root
        .get(KEY_TEXT_CONFIG)
        .and_then(|tc| tc.get(key))
        .or_else(|| root.get(key))
        .and_then(serde_json::Value::as_u64)?;
    match usize::try_from(raw) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::warn!(key, raw, error = %err, "MTP config integer overflowed usize");
            None
        }
    }
}

fn detect_qwen_mtp_root(st: &SafeTensors) -> Option<&'static str> {
    QWEN_MTP_ROOT_CANDIDATES.iter().copied().find(|&root| {
        [
            "fc.weight",
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
            "norm.weight",
            "layers.0.input_layernorm.weight",
        ]
        .iter()
        .any(|sfx| st.desc(&format!("{root}.{sfx}")).is_some())
    })
}

fn require_norm(
    st: &SafeTensors,
    name: &str,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<crate::modules::norm::RmsNorm> {
    if st.desc(name).is_none() {
        return Err(Error::MissingTensor(name.to_owned()));
    }
    load_rmsnorm_with_kind(st, name, dim, eps, kind)
}

pub(super) fn require_linear(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    let w_name = format!("{prefix}{SUFFIX_WEIGHT}");
    if st.desc(&w_name).is_none() {
        return Err(Error::MissingTensor(w_name));
    }
    let ql =
        load_quant_linear_with_context(st, prefix, in_features, out_features, quant_gs, context)?;
    maybe_repack_resident_quant_linear(ql, context)
}

fn load_qwen_mtp_modules(
    req: &MtpSafetensorsLoadRequest<'_>,
    root: &str,
) -> Result<Vec<NativeMtpModule>> {
    let cfg_count = read_config_usize(req.raw_config_json, KEY_MTP_NUM_HIDDEN)
        .or_else(|| read_config_usize(req.raw_config_json, KEY_NUM_NEXTN));
    if cfg_count == Some(0) {
        return Ok(Vec::new());
    }
    let norm_kind = req.spec.norm.kind;
    let enorm = require_norm(
        req.st,
        &format!("{root}.pre_fc_norm_embedding.weight"),
        req.hidden,
        req.eps,
        norm_kind,
    )?;
    let hnorm = require_norm(
        req.st,
        &format!("{root}.pre_fc_norm_hidden.weight"),
        req.hidden,
        req.eps,
        norm_kind,
    )?;
    let eh_proj = require_linear(
        req.st,
        &format!("{root}.fc"),
        req.hidden.saturating_mul(MTP_FUSION_FACTOR),
        req.hidden,
        req.quant_gs,
        req.context,
    )?;
    let head_norm = require_norm(
        req.st,
        &format!("{root}.norm.weight"),
        req.hidden,
        req.eps,
        norm_kind,
    )?;
    let shared_head = load_optional_mtp_head(
        req,
        &[
            format!("{root}.shared_head.head"),
            format!("{root}.lm_head"),
        ],
    )?;

    let layer_count = if let Some(n) = cfg_count {
        n
    } else {
        let mut detected = 0usize;
        for k in 0..MAX_AUTO_DETECT_MTP_LAYERS {
            if req
                .st
                .desc(&format!("{root}.layers.{k}.input_layernorm.weight"))
                .is_some()
            {
                detected = k + 1;
            } else {
                break;
            }
        }
        detected.max(1)
    };

    let mut sub_layers = Vec::with_capacity(layer_count);
    for k in 0..layer_count {
        let layer_prefix = format!("{root}.layers.{k}");
        sub_layers.push(load_prefixed_mtp_decoder_layer(
            req,
            &layer_prefix,
            req.spec.layers.len().saturating_add(k),
        )?);
    }
    let mut iter = sub_layers.into_iter();
    let Some(decoder_layer) = iter.next() else {
        return Err(Error::MissingTensor(format!(
            "{root}.layers.0.input_layernorm.weight"
        )));
    };
    let extra_decoder_layers: Vec<DecoderLayer> = iter.collect();
    tracing::info!(
        root,
        sub_layers = 1usize.saturating_add(extra_decoder_layers.len()),
        dedicated_head = shared_head.is_some(),
        "Loaded native Qwen MTP predictor module"
    );
    Ok(vec![NativeMtpModule {
        flavor: MtpFlavor::QwenMtp,
        predictor_index: 0,
        enorm,
        hnorm,
        eh_proj,
        decoder_layer,
        extra_decoder_layers,
        head_norm,
        shared_head,
    }])
}

fn find_nextn_layer_prefix(st: &SafeTensors, layer_idx: usize) -> Option<String> {
    for &base in NEXTN_ROOT_TEMPLATES {
        for candidate in [
            format!("{base}.{layer_idx}"),
            format!("{base}.{layer_idx}.nextn"),
        ] {
            let found = [
                "enorm.weight",
                "hnorm.weight",
                "eh_proj.weight",
                "shared_head.norm.weight",
            ]
            .iter()
            .any(|sfx| st.desc(&format!("{candidate}.{sfx}")).is_some());
            if found {
                return Some(candidate);
            }
        }
    }
    None
}

fn load_deepseek_nextn_modules(
    req: &MtpSafetensorsLoadRequest<'_>,
) -> Result<Vec<NativeMtpModule>> {
    let base_layers = req.spec.layers.len();
    let cfg_nextn = read_config_usize(req.raw_config_json, KEY_NUM_NEXTN)
        .or_else(|| read_config_usize(req.raw_config_json, KEY_MTP_NUM_HIDDEN));
    if cfg_nextn == Some(0) {
        return Ok(Vec::new());
    }
    let max_probe = cfg_nextn.unwrap_or(MAX_AUTO_DETECT_MTP_LAYERS);
    let norm_kind = req.spec.norm.kind;
    let mut modules = Vec::new();

    for k in 0..max_probe {
        let layer_idx = base_layers.saturating_add(k);
        let Some(prefix) = find_nextn_layer_prefix(req.st, layer_idx) else {
            if let Some(expected) = cfg_nextn {
                tracing::info!(
                    expected_nextn = expected,
                    missing_layer_idx = layer_idx,
                    "Config declares num_nextn_predict_layers but checkpoint omits MTP layer tensors; skipping absent predictor"
                );
            }
            break;
        };

        let enorm = require_norm(
            req.st,
            &format!("{prefix}.enorm.weight"),
            req.hidden,
            req.eps,
            norm_kind,
        )?;
        let hnorm = require_norm(
            req.st,
            &format!("{prefix}.hnorm.weight"),
            req.hidden,
            req.eps,
            norm_kind,
        )?;
        let eh_proj = require_linear(
            req.st,
            &format!("{prefix}.eh_proj"),
            req.hidden.saturating_mul(MTP_FUSION_FACTOR),
            req.hidden,
            req.quant_gs,
            req.context,
        )?;
        let sh_norm_primary = format!("{prefix}.shared_head.norm.weight");
        let sh_norm_alt = format!("{prefix}.shared_head_norm.weight");
        let head_norm_name = if req.st.desc(&sh_norm_primary).is_some() {
            sh_norm_primary
        } else if req.st.desc(&sh_norm_alt).is_some() {
            sh_norm_alt
        } else {
            return Err(Error::MissingTensor(sh_norm_primary));
        };
        let head_norm =
            load_rmsnorm_with_kind(req.st, &head_norm_name, req.hidden, req.eps, norm_kind)?;
        let shared_head = load_optional_mtp_head(
            req,
            &[
                format!("{prefix}.shared_head.head"),
                format!("{prefix}.shared_head_head"),
            ],
        )?;
        let decoder_layer = load_prefixed_mtp_decoder_layer(req, &prefix, layer_idx)?;
        modules.push(NativeMtpModule {
            flavor: MtpFlavor::DeepSeekNextN,
            predictor_index: k,
            enorm,
            hnorm,
            eh_proj,
            decoder_layer,
            extra_decoder_layers: Vec::new(),
            head_norm,
            shared_head,
        });
    }

    if !modules.is_empty() {
        tracing::info!(
            mtp_layers = modules.len(),
            base_layers,
            "Loaded native DeepSeek nextn MTP predictor module(s)"
        );
    }
    Ok(modules)
}

fn load_optional_mtp_head(
    req: &MtpSafetensorsLoadRequest<'_>,
    candidates: &[String],
) -> Result<Option<QuantLinear>> {
    for cand in candidates {
        if req.st.desc(&format!("{cand}{SUFFIX_WEIGHT}")).is_some() {
            let head = require_linear(
                req.st,
                cand,
                req.hidden,
                req.vocab,
                req.quant_gs,
                req.context,
            )?;
            return Ok(Some(head));
        }
    }
    Ok(None)
}

fn load_prefixed_mtp_decoder_layer(
    req: &MtpSafetensorsLoadRequest<'_>,
    layer_prefix: &str,
    layer_idx: usize,
) -> Result<DecoderLayer> {
    let norm_kind = req.spec.norm.kind;
    let input_layernorm = require_norm(
        req.st,
        &format!("{layer_prefix}.input_layernorm.weight"),
        req.hidden,
        req.eps,
        norm_kind,
    )?;
    let (attn_kind, attention) = load_prefixed_mtp_attention(req, layer_prefix)?;
    let post_attention_layernorm = require_norm(
        req.st,
        &format!("{layer_prefix}.post_attention_layernorm.weight"),
        req.hidden,
        req.eps,
        norm_kind,
    )?;
    let (mlp_kind, mlp) = load_prefixed_mtp_mlp(req, layer_prefix, layer_idx)?;

    let plan = LayerPlan {
        layer_idx: LayerIdx::new(layer_idx),
        attention: attn_kind,
        attn_cfg: CfgIdx::new(0),
        mlp: mlp_kind,
        mlp_cfg: CfgIdx::new(0),
    };
    Ok(DecoderLayer {
        layer_idx: plan.layer_idx,
        plan,
        input_layernorm,
        post_self_attn_layernorm: None,
        attention,
        post_attention_layernorm,
        post_feedforward_layernorm: None,
        mlp,
        prerouter: None,
    })
}

fn load_prefixed_mtp_attention(
    req: &MtpSafetensorsLoadRequest<'_>,
    layer_prefix: &str,
) -> Result<(AttentionKind, AttentionModule)> {
    let self_attn = format!("{layer_prefix}.self_attn.");
    let alt_attn = format!("{layer_prefix}.attention.");
    let attn_prefix = if req
        .st
        .desc(&format!("{self_attn}{PROJ_Q_A}{SUFFIX_WEIGHT}"))
        .is_some()
        || req
            .st
            .desc(&format!("{self_attn}{PROJ_Q}{SUFFIX_WEIGHT}"))
            .is_some()
    {
        self_attn
    } else if req
        .st
        .desc(&format!("{alt_attn}{PROJ_Q_A}{SUFFIX_WEIGHT}"))
        .is_some()
        || req
            .st
            .desc(&format!("{alt_attn}{PROJ_Q}{SUFFIX_WEIGHT}"))
            .is_some()
    {
        alt_attn
    } else {
        return Err(Error::MissingTensor(format!(
            "{layer_prefix}.self_attn.q_proj.weight"
        )));
    };

    if req
        .st
        .desc(&format!("{attn_prefix}{PROJ_Q_A}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        let mla_spec = req.spec.attn_cfgs.iter().find_map(|cfg| match cfg {
            AttentionSpec::Mla(m) => Some(m),
            _ => None,
        });
        let mla = load_prefixed_mla(req, &attn_prefix, mla_spec)?;
        return Ok((AttentionKind::Mla, AttentionModule::Mla(mla)));
    }

    let gqa = load_prefixed_gqa(req, &attn_prefix)?;
    Ok((AttentionKind::Gqa, AttentionModule::Gqa(gqa)))
}

fn load_prefixed_mla(
    req: &MtpSafetensorsLoadRequest<'_>,
    attn_prefix: &str,
    mla_spec: Option<&MlaSpec>,
) -> Result<MlaAttention> {
    let mla = mla_spec.ok_or_else(|| {
        Error::Config(format!(
            "MTP MLA layer '{attn_prefix}' requires an AttentionSpec::Mla in ModelSpec"
        ))
    })?;
    let num_heads = mla.num_heads.get();
    let q_up_out = num_heads * (mla.qk_nope_head_dim + mla.qk_rope_head_dim);
    let kv_down_out = mla.kv_lora_rank + mla.qk_rope_head_dim;
    let kv_up_out = num_heads * (mla.qk_nope_head_dim + mla.v_head_dim);
    let dense_in = num_heads * mla.v_head_dim;

    let q_down_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_Q_A}"),
        req.hidden,
        mla.q_lora_rank,
        req.quant_gs,
        req.context,
    )?;
    let q_a_layernorm = require_norm(
        req.st,
        &format!("{attn_prefix}{SUFFIX_QA_NORM}"),
        mla.q_lora_rank,
        req.eps,
        req.spec.norm.kind,
    )?;
    let q_up_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_Q_B}"),
        mla.q_lora_rank,
        q_up_out,
        req.quant_gs,
        req.context,
    )?;
    let kv_a_proj_with_mqa = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_KV_A}"),
        req.hidden,
        kv_down_out,
        req.quant_gs,
        req.context,
    )?;
    let kv_a_layernorm = require_norm(
        req.st,
        &format!("{attn_prefix}{SUFFIX_KVA_NORM}"),
        mla.kv_lora_rank,
        req.eps,
        req.spec.norm.kind,
    )?;
    let kv_b_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_KV_B}"),
        mla.kv_lora_rank,
        kv_up_out,
        req.quant_gs,
        req.context,
    )?;
    let g_proj = if req
        .st
        .desc(&format!("{attn_prefix}{PROJ_G}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        Some(require_linear(
            req.st,
            &format!("{attn_prefix}{PROJ_G}"),
            req.hidden,
            num_heads,
            req.quant_gs,
            req.context,
        )?)
    } else {
        None
    };
    let dense_name = if req
        .st
        .desc(&format!("{attn_prefix}{PROJ_O}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        PROJ_O
    } else {
        PROJ_DENSE
    };
    let dense = require_linear(
        req.st,
        &format!("{attn_prefix}{dense_name}"),
        dense_in,
        req.hidden,
        req.quant_gs,
        req.context,
    )?;

    MlaAttention::new(
        MlaProjections {
            q_a_proj: q_down_proj,
            q_a_layernorm,
            q_b_proj: q_up_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            g_proj,
            dense,
        },
        req.spec.rope.theta,
    )
}

fn resolve_mtp_gqa_config(
    req: &MtpSafetensorsLoadRequest<'_>,
    attn_prefix: &str,
    spec_gqa: Option<&flm_common::GqaSpec>,
) -> Result<GqaConfig> {
    let (mut num_heads, mut num_kv_heads, mut head_dim, softcap, sliding_window, mut gated) =
        if let Some(g) = spec_gqa {
            (
                g.q_heads.get(),
                g.kv_heads.get(),
                g.head_dim,
                g.logit_softcap.unwrap_or(0.0),
                g.sliding_window.map_or(0, WindowSize::get),
                g.attn_output_gate,
            )
        } else {
            let hd = if req.hidden >= HIDDEN_LARGE_THRESHOLD {
                DEFAULT_GQA_HEAD_DIM_LARGE
            } else {
                DEFAULT_GQA_HEAD_DIM_SMALL
            }
            .min(req.hidden.max(2));
            let nh = req.hidden.div_euclid(hd).max(1);
            (nh, nh, hd, 0.0, 0, false)
        };

    if let Some(qn_desc) = req.st.desc(&format!("{attn_prefix}q_norm.weight"))
        && let Some(&qn_dim) = qn_desc.shape.as_slice().first()
        && qn_dim > 0
    {
        head_dim = qn_dim;
    }
    if let Some(k_desc) = req
        .st
        .desc(&format!("{attn_prefix}{PROJ_K}{SUFFIX_WEIGHT}"))
        && let Some(&k_rows) = k_desc.shape.as_slice().first()
        && head_dim > 0
        && k_rows >= head_dim
        && k_rows.is_multiple_of(head_dim)
    {
        num_kv_heads = k_rows.div_euclid(head_dim);
    }
    if let Some(o_desc) = req
        .st
        .desc(&format!("{attn_prefix}{PROJ_O}{SUFFIX_WEIGHT}"))
        && o_desc.dtype != flm_common::DType::U32
        && let Some(&o_cols) = o_desc.shape.as_slice().get(1)
        && head_dim > 0
        && o_cols >= head_dim
        && o_cols.is_multiple_of(head_dim)
    {
        num_heads = o_cols.div_euclid(head_dim);
    }
    let base_q_dim = num_heads.saturating_mul(head_dim);
    if let Some(q_desc) = req
        .st
        .desc(&format!("{attn_prefix}{PROJ_Q}{SUFFIX_WEIGHT}"))
        && let Some(&q_rows) = q_desc.shape.as_slice().first()
    {
        if q_rows == base_q_dim.saturating_mul(MTP_FUSION_FACTOR) {
            gated = true;
        } else if q_rows == base_q_dim {
            gated = false;
        }
    }

    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap,
        sliding_window,
        rope_theta: req.spec.rope.theta,
        rope_style: req.spec.rope.style,
        attn_output_gate: gated,
        partial_rotary_factor: if req.spec.rope.partial_rotary_factor > 0.0 {
            req.spec.rope.partial_rotary_factor
        } else {
            FULL_ROTARY_FACTOR
        },
    };
    cfg.validate()?;
    Ok(cfg)
}

fn load_prefixed_gqa(
    req: &MtpSafetensorsLoadRequest<'_>,
    attn_prefix: &str,
) -> Result<GqaAttention> {
    let spec_gqa = req.spec.attn_cfgs.iter().find_map(|cfg| match cfg {
        AttentionSpec::Gqa(g) => Some(g),
        _ => None,
    });
    let cfg = resolve_mtp_gqa_config(req, attn_prefix, spec_gqa)?;
    let base_q_dim = cfg.num_heads.saturating_mul(cfg.head_dim);

    let sib_ctx = sibling_upload_ctx(req.context);
    let q_proj_prefix = format!("{attn_prefix}{PROJ_Q}");
    let q_proj_raw = if cfg.attn_output_gate {
        if req
            .st
            .desc(&format!("{q_proj_prefix}{SUFFIX_SCALES}"))
            .is_some()
        {
            load_quant_linear_deinterleaved_gate(
                req.st,
                &q_proj_prefix,
                req.hidden,
                cfg.num_heads,
                cfg.head_dim,
                req.quant_gs,
                sib_ctx,
            )?
        } else {
            load_quant_linear_with_context(
                req.st,
                &q_proj_prefix,
                req.hidden,
                base_q_dim.saturating_mul(MTP_FUSION_FACTOR),
                req.quant_gs,
                sib_ctx,
            )?
            .deinterleave_heads_2(cfg.num_heads, cfg.head_dim)?
        }
    } else {
        load_quant_linear_with_context(
            req.st,
            &q_proj_prefix,
            req.hidden,
            base_q_dim,
            req.quant_gs,
            sib_ctx,
        )?
    };
    let q_proj = maybe_repack_resident_quant_linear(q_proj_raw, req.context)?;
    let kv_dim = cfg.num_kv_heads.saturating_mul(cfg.head_dim);
    let k_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_K}"),
        req.hidden,
        kv_dim,
        req.quant_gs,
        sib_ctx,
    )?;
    let v_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_V}"),
        req.hidden,
        kv_dim,
        req.quant_gs,
        sib_ctx,
    )?;
    let o_proj = require_linear(
        req.st,
        &format!("{attn_prefix}{PROJ_O}"),
        base_q_dim,
        req.hidden,
        req.quant_gs,
        req.context,
    )?;

    let qk_norm_kind = spec_gqa
        .and_then(|g| g.qk_norm)
        .unwrap_or(req.spec.norm.kind);
    let q_norm_name = format!("{attn_prefix}q_norm.weight");
    let q_norm = if req.st.desc(&q_norm_name).is_some() {
        Some(load_rmsnorm_with_kind(
            req.st,
            &q_norm_name,
            cfg.head_dim,
            req.eps,
            qk_norm_kind,
        )?)
    } else {
        None
    };
    let k_norm_name = format!("{attn_prefix}k_norm.weight");
    let k_norm = if req.st.desc(&k_norm_name).is_some() {
        Some(load_rmsnorm_with_kind(
            req.st,
            &k_norm_name,
            cfg.head_dim,
            req.eps,
            qk_norm_kind,
        )?)
    } else {
        None
    };

    let mut gqa = GqaAttention::new(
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
    .with_rope_spec(&req.spec.rope);
    if let Some(g) = spec_gqa {
        gqa = gqa.with_rope_mode(g.rope_mode);
    }
    if let Some(scale) = req.spec.quirks.attention_multiplier() {
        gqa = gqa.with_attention_scale(scale);
    }
    let load_opt_bias = |proj: &str| -> Result<Option<Vec<f32>>> {
        let key = format!("{attn_prefix}{proj}.bias");
        if req.st.desc(&key).is_some() {
            Ok(Some(load_tensor_as_f32(req.st, &key)?))
        } else {
            Ok(None)
        }
    };
    let qb = load_opt_bias(PROJ_Q)?;
    let kb = load_opt_bias(PROJ_K)?;
    let vb = load_opt_bias(PROJ_V)?;
    if qb.is_some() || kb.is_some() || vb.is_some() {
        gqa = gqa.with_qkv_biases(qb, kb, vb);
    }
    Ok(gqa)
}
