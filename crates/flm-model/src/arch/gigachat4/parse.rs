//! Strongly-typed `serde` config deserialization and invariant checks for `GigaChat-4` (`L201`).

use std::num::NonZeroUsize;

use flm_common::{
    FIELD_HIDDEN_ACT, FIELD_HIDDEN_SIZE, FIELD_INTERMEDIATE_SIZE, FIELD_NUM_ATTENTION_HEADS,
    FIELD_NUM_HIDDEN_LAYERS, FIELD_RMS_NORM_EPS, FIELD_TIE_WORD_EMBEDDINGS, FIELD_VOCAB_SIZE,
    sampling::f64_to_f32_lossy,
    spec::{FIELD_ROPE_PARAMETERS, FIELD_ROPE_SCALING, FIELD_ROPE_THETA},
};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::{
    ARCH_ID_GIGACHAT4, ARCH_TAG_GIGACHAT4, DEF_RMS_EPS_F64, DEF_ROPE_THETA,
    DEFAULT_LAYERNORM_GATING_WEIGHT, DEFAULT_LINEAR_SIGMOID_GATE_SCALE, EXPECTED_NORM_TYPE,
    F_LIN_K_DIM, F_LIN_V_DIM, F_SHARED, GigaChat4Config, MODEL_TYPE_GIGACHAT4, UNIT_F32, ZERO_F32,
    ZERO_F64, ZERO_USIZE,
};
use crate::arch::{
    deepseek::{
        FIELD_INDEX_HEAD_DIM, FIELD_INDEX_N_HEADS, FIELD_INDEX_TOPK, FIELD_KV_LORA_RANK,
        FIELD_QK_NOPE_HEAD_DIM, FIELD_QK_ROPE_HEAD_DIM, FIELD_SWIGLU_LIMIT, FIELD_V_HEAD_DIM,
    },
    helpers::extract_max_position_embeddings,
    registry::{
        ArchError, ERR_EXPECTED_JSON_OBJECT, detect_active_loop_feature, detect_active_mhc_feature,
        detect_unsupported_activation,
    },
};

const EXPECTED_LAYERNORM_TYPE: &str = "pre_post";
const EXPECTED_LINEAR_ATTN_TYPE: &str = "GigaChat4GatedDeltaNet";
const EXPECTED_LINEAR_GATING_TYPE: &str = "gated_rmsnorm_sigmoid";
const EXPECTED_HIDDEN_ACT: &str = "silu";
const EXPECTED_GROUP_COUNT: usize = 1;
const DEF_FIRST_K_DENSE: usize = 1;
const DEF_SHARED_EXPERTS: usize = 1;
const DEF_ROUTED_SCALE: f32 = 2.5;
const DEF_NORM_TOPK: bool = true;
const DEF_ROPE_INTERLEAVE: bool = true;
const DEF_MLA_SCALE_FLAG: bool = true;
const DEF_GATED_ATTN: bool = true;
const DEF_CONV_KERNEL: usize = 4;
const DEF_RMS_EPS_F32: f32 = 1e-6;
const DEF_SWIGLU_LIMIT: f32 = 0.0;

const F_MOE_INTER: &str = "moe_intermediate_size";
const F_ROUTED: &str = "n_routed_experts";
const F_TOPK: &str = "num_experts_per_tok";
const F_ROUTED_SCALE: &str = "routed_scaling_factor";
const F_N_GROUP: &str = "n_group";
const F_TOPK_GROUP: &str = "topk_group";
const F_FULL_LAYERS: &str = "full_attention_layers";
const F_DENSE_LAYERS: &str = "dense_attention_layers";
const F_LIN_K_HEADS: &str = "linear_num_key_heads";
const F_LIN_V_HEADS: &str = "linear_num_value_heads";
const F_LIN_SHORT_CONV: &str = "linear_use_short_conv";
const F_LIN_GATE_SCALE: &str = "linear_sigmoid_gate_scale";
const F_LIN_O_EPS: &str = "linear_attn_o_norm_eps";
const F_LN_GATE_W: &str = "layernorm_gating_weight";
const F_LOGIT_CAP: &str = "final_logit_softcapping";
const F_NORM_TYPE: &str = "norm_type";
const F_LN_TYPE: &str = "layernorm_type";
const F_LIN_TYPE: &str = "linear_attention_type";
const F_LIN_GATE_TYPE: &str = "linear_gating_type";
const F_SHARED_SIG: &str = "use_shared_expert_sigmoid";
const F_ROPE_INTERLEAVE: &str = "rope_interleave";
const F_ATTN_BIAS: &str = "attention_bias";
const F_NUM_KROPE_HEADS: &str = "num_krope_heads";
const F_IDX_ROT_ACT: &str = "indexer_rotate_activation_enabled";
const F_Q_LORA_RANK: &str = "q_lora_rank";
const F_FACTOR: &str = "factor";
const F_MSCALE_ALL: &str = "mscale_all_dim";
const EXPECTED_KROPE_HEADS: usize = 1;

const STR_TRUE: &str = "true";
const STR_FALSE: &str = "false";
const STR_NULL: &str = "null";

#[derive(Default)]
enum ExplicitString {
    #[default]
    Absent,
    Null,
    Text(String),
}

fn de_explicit_string<'de, D>(deserializer: D) -> Result<ExplicitString, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<String>::deserialize(deserializer)? {
        Some(text) => Ok(ExplicitString::Text(text)),
        None => Ok(ExplicitString::Null),
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LenientField<T> {
    Expected(T),
    Other(serde::de::IgnoredAny),
}

fn de_lenient_str<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<LenientField<String>>::deserialize(deserializer)? {
        Some(LenientField::Expected(s)) => Ok(Some(s)),
        Some(LenientField::Other(_)) | None => Ok(None),
    }
}

fn de_lenient_str_list<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = match Option::<LenientField<Vec<LenientField<String>>>>::deserialize(deserializer)? {
        Some(LenientField::Expected(items)) => items,
        Some(LenientField::Other(_)) | None => return Ok(Vec::new()),
    };
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        if let LenientField::Expected(s) = item {
            out.push(s);
        }
    }
    Ok(out)
}

#[derive(Default, Deserialize)]
pub(super) struct GigaChat4DetectProbe {
    #[serde(default, deserialize_with = "de_lenient_str")]
    model_type: Option<String>,
    #[serde(default, deserialize_with = "de_lenient_str_list")]
    architectures: Vec<String>,
}

impl GigaChat4DetectProbe {
    pub(super) fn matches_gigachat4(&self) -> bool {
        self.model_type.as_deref() == Some(MODEL_TYPE_GIGACHAT4)
            || self.architectures.iter().any(|t| t == ARCH_TAG_GIGACHAT4)
    }
}

#[derive(Default, Deserialize)]
pub(super) struct RmsNormEpsProbe {
    #[serde(default)]
    pub(super) rms_norm_eps: Option<f64>,
}

impl RmsNormEpsProbe {
    pub(super) fn effective_eps(config_json: &Value) -> f64 {
        match Self::deserialize(config_json) {
            Ok(probe) => probe
                .rms_norm_eps
                .filter(|v| v.is_finite() && *v > ZERO_F64)
                .unwrap_or(DEF_RMS_EPS_F64),
            Err(err) => {
                tracing::debug!(error = %err, "rms_norm_eps deserialize fell back to default");
                DEF_RMS_EPS_F64
            }
        }
    }
}

#[derive(Deserialize)]
struct RawRopeScaling {
    rope_theta: Option<f64>,
    factor: Option<f64>,
    mscale_all_dim: Option<f64>,
    original_max_position_embeddings: Option<NonZeroUsize>,
}

#[derive(Deserialize)]
struct RawStringVariants {
    #[serde(default, deserialize_with = "de_explicit_string")]
    norm_type: ExplicitString,
    #[serde(default, deserialize_with = "de_explicit_string")]
    layernorm_type: ExplicitString,
    #[serde(default, deserialize_with = "de_explicit_string")]
    linear_attention_type: ExplicitString,
    #[serde(default, deserialize_with = "de_explicit_string")]
    linear_gating_type: ExplicitString,
    #[serde(default, deserialize_with = "de_explicit_string")]
    hidden_act: ExplicitString,
}

#[derive(Deserialize)]
struct RawGigaChat4Config {
    hidden_size: Option<NonZeroUsize>,
    vocab_size: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    moe_intermediate_size: Option<NonZeroUsize>,
    first_k_dense_replace: Option<usize>,
    n_routed_experts: Option<NonZeroUsize>,
    n_shared_experts: Option<usize>,
    num_experts_per_tok: Option<NonZeroUsize>,
    routed_scaling_factor: Option<f64>,
    norm_topk_prob: Option<bool>,
    n_group: Option<NonZeroUsize>,
    topk_group: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    q_lora_rank: Option<NonZeroUsize>,
    kv_lora_rank: Option<NonZeroUsize>,
    qk_nope_head_dim: Option<NonZeroUsize>,
    qk_rope_head_dim: Option<NonZeroUsize>,
    v_head_dim: Option<NonZeroUsize>,
    rope_theta: Option<f64>,
    rope_interleave: Option<bool>,
    rope_scaling: Option<RawRopeScaling>,
    rope_parameters: Option<RawRopeScaling>,
    use_mla_scaling_factor: Option<bool>,
    gated_attention: Option<bool>,
    full_attention_layers: Option<Vec<usize>>,
    dense_attention_layers: Option<Vec<usize>>,
    linear_num_key_heads: Option<NonZeroUsize>,
    linear_num_value_heads: Option<NonZeroUsize>,
    linear_key_head_dim: Option<NonZeroUsize>,
    linear_value_head_dim: Option<NonZeroUsize>,
    linear_conv_kernel_dim: Option<NonZeroUsize>,
    linear_use_short_conv: Option<bool>,
    linear_sigmoid_gate_scale: Option<f64>,
    linear_attn_o_norm_eps: Option<f64>,
    rms_norm_eps: Option<f64>,
    layernorm_gating_weight: Option<f64>,
    swiglu_limit: Option<f64>,
    final_logit_softcapping: Option<f64>,
    index_n_heads: Option<NonZeroUsize>,
    index_head_dim: Option<NonZeroUsize>,
    index_topk: Option<NonZeroUsize>,
    use_shared_expert_sigmoid: Option<bool>,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    num_krope_heads: Option<usize>,
    indexer_rotate_activation_enabled: Option<bool>,
}

/// Parses and strictly validates a `GigaChat-4` `config.json` into [`GigaChat4Config`].
///
/// # Errors
/// Returns [`ArchError::UnsupportedFeature`] on unsupported variants (`norm_type`,
/// `layernorm_type`, `linear_attention_type`, `linear_gating_type`, `linear_use_short_conv`,
/// `use_shared_expert_sigmoid`, `tie_word_embeddings`, `hidden_act`, `n_group != 1`,
/// `topk_group != 1`, loop configs, or unsupported activations), and [`ArchError::ParseError`] on
/// missing, malformed, non-finite, or out-of-range fields.
pub fn parse_gigachat4_config(config_json: &Value) -> Result<GigaChat4Config, ArchError> {
    let map = config_json
        .as_object()
        .ok_or_else(|| perr(ERR_EXPECTED_JSON_OBJECT.to_owned()))?;
    if let Some((f, v)) = detect_active_loop_feature(config_json)
        .or_else(|| detect_active_mhc_feature(config_json))
        .or_else(|| detect_unsupported_activation(config_json))
    {
        return Err(unsup(f, v));
    }
    let variants =
        RawStringVariants::deserialize(config_json).map_err(|err| perr(err.to_string()))?;
    for (field, slot, exp) in [
        (F_NORM_TYPE, &variants.norm_type, EXPECTED_NORM_TYPE),
        (F_LN_TYPE, &variants.layernorm_type, EXPECTED_LAYERNORM_TYPE),
        (
            F_LIN_TYPE,
            &variants.linear_attention_type,
            EXPECTED_LINEAR_ATTN_TYPE,
        ),
        (
            F_LIN_GATE_TYPE,
            &variants.linear_gating_type,
            EXPECTED_LINEAR_GATING_TYPE,
        ),
        (FIELD_HIDDEN_ACT, &variants.hidden_act, EXPECTED_HIDDEN_ACT),
    ] {
        check_explicit_str(slot, field, exp)?;
    }
    let raw = RawGigaChat4Config::deserialize(config_json).map_err(|e| perr(e.to_string()))?;
    check_boolean_gates(&raw)?;
    let num_layers = req_nz(raw.num_hidden_layers, FIELD_NUM_HIDDEN_LAYERS)?;
    let max_pos = extract_max_position_embeddings(map, None, ARCH_ID_GIGACHAT4)?;
    let q_rank = raw
        .q_lora_rank
        .map(NonZeroUsize::get)
        .ok_or_else(|| unsup(F_Q_LORA_RANK, STR_NULL.to_owned()))?;
    let (n_group, topk_group) = check_groups(raw.n_group, raw.topk_group)?;
    let (rope_theta, yarn_factor, yarn_mscale_all_dim) = check_rope(
        raw.rope_theta,
        raw.rope_parameters.as_ref(),
        raw.rope_scaling.as_ref(),
        max_pos,
    )?;
    let (index_n_heads, index_head_dim, index_topk) =
        check_dsa(raw.index_n_heads, raw.index_head_dim, raw.index_topk)?;
    let (full_attention_layers, dense_attention_layers) = check_schedules(
        raw.full_attention_layers,
        raw.dense_attention_layers,
        num_layers,
        index_topk.is_some(),
    )?;
    let rms = opt_f32(raw.rms_norm_eps, true, FIELD_RMS_NORM_EPS)?.unwrap_or(DEF_RMS_EPS_F32);
    let r_scale = opt_f32(raw.routed_scaling_factor, true, F_ROUTED_SCALE)?;
    let l_scale = opt_f32(raw.linear_sigmoid_gate_scale, true, F_LIN_GATE_SCALE)?;
    let l_eps = opt_f32(raw.linear_attn_o_norm_eps, true, F_LIN_O_EPS)?;
    let ln_w = opt_f32(raw.layernorm_gating_weight, true, F_LN_GATE_W)?;
    let swiglu = opt_f32(raw.swiglu_limit, false, FIELD_SWIGLU_LIMIT)?;
    let cfg = GigaChat4Config {
        hidden_size: req_nz(raw.hidden_size, FIELD_HIDDEN_SIZE)?,
        vocab_size: req_nz(raw.vocab_size, FIELD_VOCAB_SIZE)?,
        num_hidden_layers: num_layers,
        max_position_embeddings: max_pos,
        intermediate_size: req_nz(raw.intermediate_size, FIELD_INTERMEDIATE_SIZE)?,
        moe_intermediate_size: req_nz(raw.moe_intermediate_size, F_MOE_INTER)?,
        first_k_dense_replace: raw.first_k_dense_replace.unwrap_or(DEF_FIRST_K_DENSE),
        n_routed_experts: req_nz(raw.n_routed_experts, F_ROUTED)?,
        n_shared_experts: raw.n_shared_experts.unwrap_or(DEF_SHARED_EXPERTS),
        num_experts_per_tok: req_nz(raw.num_experts_per_tok, F_TOPK)?,
        routed_scaling_factor: r_scale.unwrap_or(DEF_ROUTED_SCALE),
        norm_topk_prob: raw.norm_topk_prob.unwrap_or(DEF_NORM_TOPK),
        n_group,
        topk_group,
        num_attention_heads: req_nz(raw.num_attention_heads, FIELD_NUM_ATTENTION_HEADS)?,
        q_lora_rank: Some(q_rank),
        kv_lora_rank: req_nz(raw.kv_lora_rank, FIELD_KV_LORA_RANK)?,
        qk_nope_head_dim: req_nz(raw.qk_nope_head_dim, FIELD_QK_NOPE_HEAD_DIM)?,
        qk_rope_head_dim: req_nz(raw.qk_rope_head_dim, FIELD_QK_ROPE_HEAD_DIM)?,
        v_head_dim: req_nz(raw.v_head_dim, FIELD_V_HEAD_DIM)?,
        rope_theta,
        rope_interleave: raw.rope_interleave.unwrap_or(DEF_ROPE_INTERLEAVE),
        use_mla_scaling_factor: raw.use_mla_scaling_factor.unwrap_or(DEF_MLA_SCALE_FLAG),
        gated_attention: raw.gated_attention.unwrap_or(DEF_GATED_ATTN),
        full_attention_layers,
        dense_attention_layers,
        linear_num_key_heads: req_nz(raw.linear_num_key_heads, F_LIN_K_HEADS)?,
        linear_num_value_heads: req_nz(raw.linear_num_value_heads, F_LIN_V_HEADS)?,
        linear_key_head_dim: req_nz(raw.linear_key_head_dim, F_LIN_K_DIM)?,
        linear_value_head_dim: req_nz(raw.linear_value_head_dim, F_LIN_V_DIM)?,
        linear_conv_kernel_dim: raw
            .linear_conv_kernel_dim
            .map_or(DEF_CONV_KERNEL, NonZeroUsize::get),
        linear_sigmoid_gate_scale: l_scale.unwrap_or(DEFAULT_LINEAR_SIGMOID_GATE_SCALE),
        linear_attn_o_norm_eps: l_eps.unwrap_or(rms),
        rms_norm_eps: rms,
        layernorm_gating_weight: ln_w.unwrap_or(DEFAULT_LAYERNORM_GATING_WEIGHT),
        swiglu_limit: swiglu.unwrap_or(DEF_SWIGLU_LIMIT),
        final_logit_softcapping: opt_f32(raw.final_logit_softcapping, true, F_LOGIT_CAP)?,
        index_n_heads,
        index_head_dim,
        index_topk,
        yarn_factor,
        yarn_mscale_all_dim,
    };
    check_invariants(&cfg)?;
    Ok(cfg)
}

fn check_boolean_gates(raw: &RawGigaChat4Config) -> Result<(), ArchError> {
    if raw.use_shared_expert_sigmoid == Some(true) {
        return Err(unsup(F_SHARED_SIG, STR_TRUE.to_owned()));
    }
    if raw.tie_word_embeddings == Some(true) {
        return Err(unsup(FIELD_TIE_WORD_EMBEDDINGS, STR_TRUE.to_owned()));
    }
    if raw.linear_use_short_conv == Some(false) {
        return Err(unsup(F_LIN_SHORT_CONV, STR_FALSE.to_owned()));
    }
    if raw.rope_interleave == Some(false) {
        return Err(unsup(F_ROPE_INTERLEAVE, STR_FALSE.to_owned()));
    }
    if raw.attention_bias == Some(true) {
        return Err(unsup(F_ATTN_BIAS, STR_TRUE.to_owned()));
    }
    if let Some(krope_heads) = raw.num_krope_heads
        && krope_heads != EXPECTED_KROPE_HEADS
    {
        return Err(unsup(F_NUM_KROPE_HEADS, krope_heads.to_string()));
    }
    if raw.indexer_rotate_activation_enabled == Some(true) {
        return Err(unsup(F_IDX_ROT_ACT, STR_TRUE.to_owned()));
    }
    if raw
        .n_shared_experts
        .is_some_and(|n| n > usize::from(u16::MAX))
    {
        return Err(perr(format!("'{F_SHARED}' exceeds u16::MAX")));
    }
    Ok(())
}

fn check_explicit_str(slot: &ExplicitString, field: &str, expected: &str) -> Result<(), ArchError> {
    match slot {
        ExplicitString::Absent => Ok(()),
        ExplicitString::Null => Err(unsup(field, STR_NULL.to_owned())),
        ExplicitString::Text(s) if s == expected => Ok(()),
        ExplicitString::Text(s) => Err(unsup(field, s.clone())),
    }
}

fn check_invariants(c: &GigaChat4Config) -> Result<(), ArchError> {
    if c.linear_key_head_dim != c.linear_value_head_dim {
        return Err(unsup(
            F_LIN_K_DIM,
            format!(
                "{} != {F_LIN_V_DIM} {}",
                c.linear_key_head_dim, c.linear_value_head_dim
            ),
        ));
    }
    let q_ok = c.qk_nope_head_dim.checked_add(c.qk_rope_head_dim).is_some();
    let v_ok = c
        .linear_num_value_heads
        .is_multiple_of(c.linear_num_key_heads);
    for (bad, msg) in [
        (
            c.first_k_dense_replace > c.num_hidden_layers,
            "first_k_dense_replace > layers",
        ),
        (
            c.num_experts_per_tok > c.n_routed_experts,
            "num_experts_per_tok > n_routed_experts",
        ),
        (!q_ok, "qk_head_dim overflow"),
        (
            !v_ok,
            "linear_num_value_heads not divisible by linear_num_key_heads",
        ),
    ] {
        if bad {
            return Err(perr(msg.to_owned()));
        }
    }
    Ok(())
}

pub(super) const fn perr(err: String) -> ArchError {
    ArchError::ParseError {
        arch: ARCH_ID_GIGACHAT4,
        err,
    }
}

fn unsup(feature: &str, value: String) -> ArchError {
    ArchError::UnsupportedFeature {
        arch: ARCH_ID_GIGACHAT4,
        feature: feature.to_owned(),
        value,
    }
}

fn check_groups(
    n: Option<NonZeroUsize>,
    tk: Option<NonZeroUsize>,
) -> Result<(usize, usize), ArchError> {
    let ng = n.map_or(EXPECTED_GROUP_COUNT, NonZeroUsize::get);
    let tg = tk.map_or(EXPECTED_GROUP_COUNT, NonZeroUsize::get);
    for (f, v) in [(F_N_GROUP, ng), (F_TOPK_GROUP, tg)] {
        if v != EXPECTED_GROUP_COUNT {
            return Err(unsup(f, v.to_string()));
        }
    }
    Ok((ng, tg))
}

type DsaOptDims = (Option<usize>, Option<usize>, Option<usize>);

fn check_dsa(
    h: Option<NonZeroUsize>,
    d: Option<NonZeroUsize>,
    k: Option<NonZeroUsize>,
) -> Result<DsaOptDims, ArchError> {
    let (nh, hd, tk) = (
        h.map(NonZeroUsize::get),
        d.map(NonZeroUsize::get),
        k.map(NonZeroUsize::get),
    );
    if let Some(topk) = tk {
        let (Some(heads), Some(dim)) = (nh, hd) else {
            return Err(perr(format!("missing DSA dims for '{FIELD_INDEX_TOPK}'")));
        };
        for (f, v) in [
            (FIELD_INDEX_N_HEADS, heads),
            (FIELD_INDEX_HEAD_DIM, dim),
            (FIELD_INDEX_TOPK, topk),
        ] {
            u32::try_from(v).map_err(|e| perr(format!("'{f}' ({v}) exceeds u32: {e}")))?;
        }
    }
    Ok((nh, hd, tk))
}

fn check_schedules(
    raw_full: Option<Vec<usize>>,
    raw_dense: Option<Vec<usize>>,
    n_layers: usize,
    dsa: bool,
) -> Result<(Vec<usize>, Vec<usize>), ArchError> {
    let full = raw_full
        .filter(|v| !v.is_empty())
        .ok_or_else(|| perr(format!("missing/empty '{F_FULL_LAYERS}'")))?;
    check_unique_layers(&full, F_FULL_LAYERS, n_layers)?;
    let dense = if let Some(layers) = raw_dense {
        check_unique_layers(&layers, F_DENSE_LAYERS, n_layers)?;
        if !layers.is_empty() && !dsa {
            return Err(perr(format!(
                "'{F_DENSE_LAYERS}' requires '{FIELD_INDEX_TOPK}'"
            )));
        }
        if let Some(&bad) = layers.iter().find(|i| !full.contains(i)) {
            return Err(perr(format!(
                "'{F_DENSE_LAYERS}' {bad} not in '{F_FULL_LAYERS}'"
            )));
        }
        layers
    } else {
        Vec::new()
    };
    Ok((full, dense))
}

fn check_unique_layers(indices: &[usize], field: &str, n_layers: usize) -> Result<(), ArchError> {
    let mut seen = Vec::with_capacity(indices.len());
    for &idx in indices {
        if idx >= n_layers || seen.contains(&idx) {
            return Err(perr(format!("'{field}' invalid/duplicate index {idx}")));
        }
        seen.push(idx);
    }
    Ok(())
}

fn check_rope(
    top: Option<f64>,
    params: Option<&RawRopeScaling>,
    scaling: Option<&RawRopeScaling>,
    max_pos: usize,
) -> Result<(f64, Option<f64>, Option<f64>), ArchError> {
    if params.is_some() && scaling.is_some() {
        return Err(perr(format!(
            "both '{FIELD_ROPE_PARAMETERS}' and '{FIELD_ROPE_SCALING}'"
        )));
    }
    let raw_theta = params
        .and_then(|p| p.rope_theta)
        .or(top)
        .unwrap_or(DEF_ROPE_THETA);
    let theta = pos_f64(raw_theta, FIELD_ROPE_THETA)?;
    let obj = params.or(scaling);
    let explicit_factor = obj
        .and_then(|s| s.factor)
        .map(|v| pos_f64(v, F_FACTOR))
        .transpose()?;
    let derived_factor = obj
        .and_then(|s| s.original_max_position_embeddings)
        .and_then(|orig| {
            let num = to_u32_logged(max_pos, "max_position_embeddings", true)?;
            let den = to_u32_logged(orig.get(), "original_max_position_embeddings", true)?;
            Some(f64::from(num) / f64::from(den))
        });
    let factor = explicit_factor.or(derived_factor);
    let mscale = match obj.and_then(|s| s.mscale_all_dim) {
        Some(v) if !v.is_finite() => return Err(perr(format!("'{F_MSCALE_ALL}' non-finite"))),
        other => other,
    };
    Ok((theta, factor, mscale))
}

fn req_nz(val: Option<NonZeroUsize>, f: &str) -> Result<usize, ArchError> {
    val.map(NonZeroUsize::get)
        .ok_or_else(|| perr(format!("Missing '{f}'")))
}

fn pos_f64(v: f64, f: &str) -> Result<f64, ArchError> {
    if v.is_finite() && v > ZERO_F64 {
        Ok(v)
    } else {
        Err(perr(format!("'{f}' <= 0: {v}")))
    }
}

fn opt_f32(val: Option<f64>, pos: bool, f: &str) -> Result<Option<f32>, ArchError> {
    let Some(r) = val else { return Ok(None) };
    if !r.is_finite() || (pos && r <= ZERO_F64) || (!pos && r < ZERO_F64) {
        return Err(perr(format!("'{f}' out of range: {r}")));
    }
    let out = f64_to_f32_lossy(r, f32::NAN);
    if out.is_finite() && (!pos || out > ZERO_F32) {
        Ok(Some(out))
    } else {
        Err(perr(format!("'{f}' f32 overflow")))
    }
}

pub(super) fn cmul(lhs: usize, rhs: usize, f: &str) -> Result<usize, ArchError> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| perr(format!("overflow for '{f}'")))
}

pub(super) fn to_u32_logged(val: usize, label: &str, require_pos: bool) -> Option<u32> {
    if require_pos && val == ZERO_USIZE {
        return None;
    }
    match u32::try_from(val) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(label, val, error = %err, "GigaChat-4 value exceeds u32::MAX");
            None
        }
    }
}

pub(super) fn sqrt_ratio(num: usize, den: usize) -> f32 {
    let n = to_u32_logged(num, FIELD_HIDDEN_SIZE, false).map(f64::from);
    let d = to_u32_logged(den, FIELD_KV_LORA_RANK, true).map(f64::from);
    match (n, d) {
        (Some(nf), Some(df)) => f64_to_f32_lossy((nf / df).sqrt(), UNIT_F32),
        _ => UNIT_F32,
    }
}
