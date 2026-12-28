//! Strongly-typed GGUF metadata -> [`ModelSpec`] synthesis without untyped JSON maps (`L172.C.1`).

use std::collections::BTreeMap;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, Error,
    ExpertCount, ExpertLayout, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan, MlaSpec, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec, SoftmaxTopKSpec,
    WindowSize, spec::FULL_ROTARY_FACTOR,
};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT};

use crate::{arch::Architecture, constants::KDA_CONV_KERNEL_SIZE};

pub(super) type GgufMetaMap = BTreeMap<String, MV>;

const GGUF_PERMUTED_QK_ARCHS: &[ArchId] = &[ArchId::LLAMA, ArchId::NANBEIGE];
const DEFAULT_NORM_EPS_F64: f64 = 1e-5;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_BAILING_ROPE_THETA: f64 = 6_000_000.0;
const DEFAULT_ROUTED_SCALE_F32: f32 = 1.0;
const DEFAULT_HEAD_DIV: usize = 32;
const DEFAULT_FFN_MULT: usize = 4;
const DEFAULT_BAILING_GRP: usize = 4;
const DEFAULT_GEMMA3_SWA_PATTERN: usize = 6;
const DEFAULT_GEMMA4_SWA_PATTERN: usize = 5;
const DEFAULT_GPT_OSS_SWA_PATTERN: usize = 2;
const DEFAULT_QUANT_GS: usize = 64;
const YARN_MSCALE_LOG_COEFF: f64 = 0.1;

const META_CFG_JSON: &str = "general.config_json";
const META_ROPE_DIMS: &str = "rope.dimension_count";
const SFX_ROPE_SCALING_TYPE: &str = "rope.scaling.type";
const SFX_ROPE_SCALING_FACTOR: &str = "rope.scaling.factor";
const SFX_ROPE_SCALING_ORIG_CTX: &str = "rope.scaling.original_context_length";
const SFX_ROPE_SCALING_BETA_FAST: &str = "rope.scaling.yarn_beta_fast";
const SFX_ROPE_SCALING_BETA_SLOW: &str = "rope.scaling.yarn_beta_slow";
const SFX_ROPE_SCALING_TRUNCATE: &str = "rope.scaling.truncate";
const SFX_SWIGLU_LIMIT: &str = "swiglu_limit";
const SFX_SWIGLU_ALPHA: &str = "swiglu_alpha";
const ROPE_SCALING_YARN: &str = "yarn";
const ROPE_SCALING_LINEAR: &str = "linear";
const SFX_HEAD_COUNT: &str = "attention.head_count";
const SFX_HEAD_COUNT_KV: &str = "attention.head_count_kv";
const SFX_HEAD_COUNT_KV_SWA: &str = "attention.head_count_kv_swa";
const SFX_KEY_LEN: &str = "attention.key_length";
const SFX_KEY_LEN_SWA: &str = "attention.key_length_swa";
const SFX_SLIDING_WINDOW: &str = "attention.sliding_window";
const SFX_SLIDING_WINDOW_PATTERN: &str = "attention.sliding_window_pattern";
const SFX_ATTN_SOFTCAP: &str = "attn_logit_softcapping";
const SFX_ATTN_SOFTCAP_ALT: &str = "attention.logit_softcap";
const SFX_FFN_LEN: &str = "feed_forward_length";
const SFX_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const SFX_ROPE_FREQ: &str = "rope.freq_base";
const SFX_V_HEAD_DIM: &str = "attention.v_head_dim";
const SFX_VALUE_LEN: &str = "attention.value_length";
const SFX_Q_LORA_RANK: &str = "attention.q_lora_rank";
const SFX_KV_LORA_RANK: &str = "attention.kv_lora_rank";
const SFX_QK_NOPE_DIM: &str = "attention.qk_nope_head_dim";
const SFX_QK_ROPE_DIM: &str = "attention.qk_rope_head_dim";
const SFX_CONV_KERNEL: &str = "ssm.conv_kernel";
const SFX_FULL_ATTN_INT: &str = "full_attention_interval";
const SFX_SSM_INNER: &str = "ssm.inner_size";
const SFX_SSM_STATE_SIZE: &str = "ssm.state_size";
const SFX_SSM_RANK: &str = "ssm.time_step_rank";
const SFX_EXP_COUNT: &str = "expert_count";
const SFX_EXP_USED: &str = "expert_used_count";
const SFX_EXP_FFN_LEN: &str = "expert_feed_forward_length";
const SFX_EXP_SHARED_FFN: &str = "expert_shared_feed_forward_length";
const SFX_EXP_WEIGHTS_SCALE: &str = "expert_weights_scale";
const SFX_EXP_WEIGHTS_NORM: &str = "expert_weights_norm";
const SFX_NORM_TOPK_PROB: &str = "norm_topk_prob";
const SFX_LEADING_DENSE: &str = "leading_dense_block_count";
const SFX_EXP_GROUP_COUNT: &str = "expert_group_count";
const SFX_EXP_GROUP_USED: &str = "expert_group_used_count";

const ARCH_BAILING: &str = "bailing";
const ARCH_QWEN2: &str = "qwen2";
const ARCH_QWEN3: &str = "qwen3";
const ARCH_QWEN35: &str = "qwen35";
const ARCH_QWEN3_5: &str = "qwen3_5";
const ARCH_QWEN3_DOT_5: &str = "qwen3.5";
const ARCH_QWEN3_MOE: &str = "qwen3_moe";
const ARCH_QWEN3MOE_ALIAS: &str = "qwen3moe";
const ARCH_QWEN35_MOE: &str = "qwen35_moe";
const ARCH_QWEN35MOE_ALIAS: &str = "qwen35moe";
const ARCH_QWEN3_5_MOE: &str = "qwen3_5_moe";
const ARCH_GEMMA: &str = "gemma";
const ARCH_GEMMA2: &str = "gemma2";
const ARCH_GEMMA3: &str = "gemma3";
const ARCH_GEMMA3N: &str = "gemma3n";
const ARCH_GEMMA4: &str = "gemma4";
const ARCH_GPT_OSS: &str = "gpt-oss";
const ARCH_GPT_OSS_UNDERSCORE: &str = "gpt_oss";
const ARCH_GPT_OSS_COMPACT: &str = "gptoss";
const ARCH_MINICPM5_MOE: &str = "minicpm5_moe";
const ARCH_MINICPM5_MOE_HYPHEN: &str = "minicpm5-moe";
const ARCH_MINICPM_MOE: &str = "minicpm_moe";
const ARCH_LFM3_TEXT: &str = "lfm3_text";
const ARCH_LFM3_OMNI: &str = "lfm3_omni";
const ARCH_LFM3_AUDIO: &str = "lfm3_audio";
const ARCH_LFM3_HYPHEN: &str = "lfm-3";
const SFX_USE_GATED_ATTENTION: &str = "attention.use_gated_attention";
const SFX_ATTN_OUTPUT_GATE: &str = "attention.output_gate";
const DS_ALIASES: &[&str] = &["deepseek2", "deepseek", "deepseek3", "deepseek_v3"];

const ERR_META_TYPE: &str = "unexpected GGUF metadata value type";
const ERR_META_OVERFLOW: &str = "GGUF metadata integer overflow";
const ERR_ZERO_HEADS: &str = "GGUF attention head count must be non-zero";
const ERR_ZERO_EXPERTS: &str = "GGUF MoE expert count or top_k must be non-zero";

#[derive(Debug, Default, serde::Deserialize)]
struct EmbeddedHfConfig {
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    intermediate_size: Option<usize>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    moe_shared_expert_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    first_k_dense_replace: Option<usize>,
    n_group: Option<usize>,
    topk_group: Option<usize>,
    routed_scaling_factor: Option<f32>,
    norm_topk_prob: Option<bool>,
    q_lora_rank: Option<usize>,
    kv_lora_rank: Option<usize>,
    qk_nope_head_dim: Option<usize>,
    qk_rope_head_dim: Option<usize>,
    v_head_dim: Option<usize>,
    layer_group_size: Option<usize>,
    full_attention_interval: Option<usize>,
    short_conv_kernel_size: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,
    linear_num_value_heads: Option<usize>,
    linear_value_head_dim: Option<usize>,
    use_gated_attention: Option<bool>,
    attn_output_gate: Option<bool>,
}

struct ResolvedAttentionSchedule {
    cfgs: Vec<AttentionSpec>,
    non_full_idx: Option<(AttentionKind, u16)>,
    full_attn_idx: u16,
    interval: usize,
    is_bailing: bool,
    is_ds: bool,
    head_dim: usize,
}

pub(super) fn canonical_gguf_arch(arch: &str) -> &str {
    match arch {
        ARCH_QWEN3MOE_ALIAS => ARCH_QWEN3_MOE,
        ARCH_QWEN35MOE_ALIAS | ARCH_QWEN3_5_MOE => ARCH_QWEN35_MOE,
        ARCH_QWEN35 | ARCH_QWEN3_5 | ARCH_QWEN3_DOT_5 => ARCH_QWEN35,
        ARCH_GEMMA3 | ARCH_GEMMA3N => ARCH_GEMMA3,
        ARCH_GEMMA4 => ARCH_GEMMA4,
        ARCH_GPT_OSS | ARCH_GPT_OSS_UNDERSCORE | ARCH_GPT_OSS_COMPACT => ARCH_GPT_OSS,
        ARCH_MINICPM5_MOE | ARCH_MINICPM5_MOE_HYPHEN | ARCH_MINICPM_MOE => ARCH_MINICPM5_MOE,
        super::lfm3::ARCH_LFM3
        | ARCH_LFM3_TEXT
        | ARCH_LFM3_OMNI
        | ARCH_LFM3_AUDIO
        | ARCH_LFM3_HYPHEN => super::lfm3::ARCH_LFM3,
        other => other,
    }
}

fn meta_usize_key(meta: &GgufMetaMap, key: &str) -> flm_common::Result<Option<usize>> {
    let raw = match meta.get(key) {
        None => return Ok(None),
        Some(MV::U32(v)) => u64::from(*v),
        Some(MV::U64(v)) => *v,
        Some(MV::I32(v)) if *v >= 0 => {
            u64::try_from(*v).map_err(|e| Error::Tensor(e.to_string()))?
        }
        Some(other) => return Err(Error::Tensor(format!("{ERR_META_TYPE}: {other:?}"))),
    };
    usize::try_from(raw)
        .map(Some)
        .map_err(|e| Error::Config(format!("{ERR_META_OVERFLOW} '{key}': {e}")))
}

pub(super) fn meta_usize_opt(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
) -> flm_common::Result<Option<usize>> {
    meta_usize_key(meta, &format!("{arch}.{sfx}"))
}

pub(super) fn meta_f64_opt(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
) -> flm_common::Result<Option<f64>> {
    match meta.get(&format!("{arch}.{sfx}")) {
        None => Ok(None),
        Some(MV::F32(v)) => Ok(Some(f64::from(*v))),
        Some(MV::U32(v)) => Ok(Some(f64::from(*v))),
        Some(MV::I32(v)) => Ok(Some(f64::from(*v))),
        Some(other) => Err(Error::Tensor(format!("{ERR_META_TYPE}: {other:?}"))),
    }
}

pub(super) fn meta_f32_opt(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
) -> flm_common::Result<Option<f32>> {
    let key = format!("{arch}.{sfx}");
    match meta.get(&key) {
        None => Ok(None),
        Some(MV::F32(v)) => Ok(Some(*v)),
        Some(MV::U32(v)) => u16::try_from(*v)
            .map(|x| Some(f32::from(x)))
            .map_err(|e| Error::Config(format!("{ERR_META_OVERFLOW} '{key}': {e}"))),
        Some(MV::I32(v)) => i16::try_from(*v)
            .map(|x| Some(f32::from(x)))
            .map_err(|e| Error::Config(format!("{ERR_META_OVERFLOW} '{key}': {e}"))),
        Some(other) => Err(Error::Tensor(format!("{ERR_META_TYPE}: {other:?}"))),
    }
}

pub(super) fn meta_bool_opt(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
) -> flm_common::Result<Option<bool>> {
    let key = format!("{arch}.{sfx}");
    match meta.get(&key) {
        None => Ok(None),
        Some(MV::Bool(v)) => Ok(Some(*v)),
        Some(MV::U32(v)) => Ok(Some(*v != 0)),
        Some(MV::I32(v)) => Ok(Some(*v != 0)),
        Some(other) => Err(Error::Tensor(format!("{ERR_META_TYPE}: {other:?}"))),
    }
}

fn non_zero_heads(n: usize) -> flm_common::Result<HeadCount> {
    if n == 0 {
        return Err(Error::Config(ERR_ZERO_HEADS.to_owned()));
    }
    Ok(HeadCount::new(n))
}

fn non_zero_experts(n: usize) -> flm_common::Result<ExpertCount> {
    if n == 0 {
        return Err(Error::Config(ERR_ZERO_EXPERTS.to_owned()));
    }
    Ok(ExpertCount::new(n))
}

fn opt_or<T: Copy>(primary: Option<T>, secondary: Option<T>, default_val: T) -> T {
    match primary.or(secondary) {
        Some(v) => v,
        None => default_val,
    }
}

struct AttentionInterval {
    non_full_idx: Option<(AttentionKind, u16)>,
    full_attn_idx: u16,
    interval: usize,
}

fn build_gemma_swa_attention_schedule(
    arch: &str,
    c_arch: &str,
    meta: &GgufMetaMap,
    q_heads_hc: HeadCount,
    kv_heads_hc: HeadCount,
    head_dim: usize,
    cfgs: &mut Vec<AttentionSpec>,
) -> flm_common::Result<AttentionInterval> {
    let logit_softcap = match meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP)? {
        Some(v) => Some(v),
        None => meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP_ALT)?,
    };
    let qk_norm = Some(NormKind::GemmaRmsNorm);
    let sw_opt = meta_usize_opt(meta, arch, SFX_SLIDING_WINDOW)?.filter(|&w| w > 0);
    let Some(sw) = sw_opt else {
        cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: kv_heads_hc,
            head_dim,
            qkv_bias: false,
            qk_norm,
            sliding_window: None,
            logit_softcap,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }));
        return Ok(AttentionInterval {
            non_full_idx: None,
            full_attn_idx: 0u16,
            interval: 1usize,
        });
    };
    let swa_hd = opt_or(meta_usize_opt(meta, arch, SFX_KEY_LEN_SWA)?, None, head_dim);
    let swa_kv = opt_or(
        meta_usize_opt(meta, arch, SFX_HEAD_COUNT_KV_SWA)?,
        None,
        kv_heads_hc.get(),
    );
    let def_pat = if c_arch == ARCH_GEMMA4 {
        DEFAULT_GEMMA4_SWA_PATTERN
    } else {
        DEFAULT_GEMMA3_SWA_PATTERN
    };
    let pat = opt_or(
        meta_usize_opt(meta, arch, SFX_SLIDING_WINDOW_PATTERN)?,
        meta_usize_opt(meta, arch, SFX_FULL_ATTN_INT)?,
        def_pat,
    )
    .max(1);
    cfgs.push(AttentionSpec::Gqa(GqaSpec {
        q_heads: q_heads_hc,
        kv_heads: non_zero_heads(swa_kv)?,
        head_dim: swa_hd,
        qkv_bias: false,
        qk_norm,
        sliding_window: Some(WindowSize::new(sw)),
        logit_softcap,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    }));
    cfgs.push(AttentionSpec::Gqa(GqaSpec {
        q_heads: q_heads_hc,
        kv_heads: kv_heads_hc,
        head_dim,
        qkv_bias: false,
        qk_norm,
        sliding_window: None,
        logit_softcap,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    }));
    Ok(AttentionInterval {
        non_full_idx: Some((AttentionKind::Gqa, 0u16)),
        full_attn_idx: 1u16,
        interval: pat,
    })
}

fn build_gpt_oss_attention_schedule(
    arch: &str,
    meta: &GgufMetaMap,
    q_heads_hc: HeadCount,
    kv_heads_hc: HeadCount,
    head_dim: usize,
    cfgs: &mut Vec<AttentionSpec>,
) -> flm_common::Result<AttentionInterval> {
    let sw_opt = meta_usize_opt(meta, arch, SFX_SLIDING_WINDOW)?.filter(|&w| w > 0);
    if let Some(sw) = sw_opt {
        cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: kv_heads_hc,
            head_dim,
            qkv_bias: true,
            qk_norm: None,
            sliding_window: Some(WindowSize::new(sw)),
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }));
        cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: kv_heads_hc,
            head_dim,
            qkv_bias: true,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }));
        return Ok(AttentionInterval {
            non_full_idx: Some((AttentionKind::Gqa, 0u16)),
            full_attn_idx: 1u16,
            interval: DEFAULT_GPT_OSS_SWA_PATTERN,
        });
    }
    cfgs.push(AttentionSpec::Gqa(GqaSpec {
        q_heads: q_heads_hc,
        kv_heads: kv_heads_hc,
        head_dim,
        qkv_bias: true,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    }));
    Ok(AttentionInterval {
        non_full_idx: None,
        full_attn_idx: 0u16,
        interval: 1usize,
    })
}

fn build_heterogeneous_gqa_schedule(
    arch: &str,
    c_arch: &str,
    d: &Dims,
    meta: &GgufMetaMap,
    emb: &EmbeddedHfConfig,
) -> flm_common::Result<(ResolvedAttentionSchedule, Option<Vec<u16>>)> {
    let n_layers = d.num_hidden_layers;
    let def_heads = d.hidden_size.div_euclid(DEFAULT_HEAD_DIV).max(1);
    let q_heads = opt_or(
        meta_usize_opt(meta, arch, SFX_HEAD_COUNT)?,
        emb.num_attention_heads,
        def_heads,
    );
    let q_heads_hc = non_zero_heads(q_heads)?;
    let def_kv = emb.num_key_value_heads.unwrap_or(q_heads);
    let kv_vec = super::lfm3::meta_usize_vec(meta, arch, SFX_HEAD_COUNT_KV, n_layers)?
        .unwrap_or_else(|| vec![def_kv; n_layers]);
    let def_hd = d
        .hidden_size
        .checked_div(q_heads)
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_HEAD_DIV);
    let hd_vec = super::lfm3::meta_usize_vec(meta, arch, SFX_KEY_LEN, n_layers)?
        .unwrap_or_else(|| vec![emb.head_dim.unwrap_or(def_hd); n_layers]);
    let sw_vec = super::lfm3::meta_usize_vec(meta, arch, SFX_SLIDING_WINDOW, n_layers)?
        .unwrap_or_else(|| vec![0; n_layers]);
    let qk_norm = (c_arch == ARCH_QWEN3 || c_arch == ARCH_QWEN3_MOE).then_some(NormKind::RmsNorm);
    let logit_softcap = match meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP)? {
        Some(v) => Some(v),
        None => meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP_ALT)?,
    };
    let mut cfgs: Vec<AttentionSpec> = Vec::new();
    let mut layer_cfg_idxs = Vec::with_capacity(n_layers);
    let mut max_hd = def_hd;
    for l in 0..n_layers {
        let kv = *kv_vec
            .get(l)
            .ok_or_else(|| Error::Config(format!("hetero kv_heads OOB at layer {l}")))?;
        let hd = *hd_vec
            .get(l)
            .ok_or_else(|| Error::Config(format!("hetero head_dim OOB at layer {l}")))?;
        let sw = *sw_vec
            .get(l)
            .ok_or_else(|| Error::Config(format!("hetero sliding_window OOB at layer {l}")))?;
        if hd == 0 {
            return Err(Error::Config(format!(
                "GGUF layer {l} head_dim must be > 0"
            )));
        }
        max_hd = max_hd.max(hd);
        let gqa = AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: non_zero_heads(kv)?,
            head_dim: hd,
            qkv_bias: c_arch == ARCH_QWEN2,
            qk_norm,
            sliding_window: (sw > 0).then(|| WindowSize::new(sw)),
            logit_softcap,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        });
        let idx = if let Some(pos) = cfgs.iter().position(|c| c == &gqa) {
            pos
        } else {
            cfgs.push(gqa);
            cfgs.len() - 1
        };
        let idx_u16 = u16::try_from(idx)
            .map_err(|e| Error::Config(format!("hetero attn_cfg index overflow: {e}")))?;
        layer_cfg_idxs.push(idx_u16);
    }
    Ok((
        ResolvedAttentionSchedule {
            cfgs,
            non_full_idx: None,
            full_attn_idx: 0u16,
            interval: 1usize,
            is_bailing: false,
            is_ds: false,
            head_dim: max_hd,
        },
        Some(layer_cfg_idxs),
    ))
}

fn build_attention_schedule(
    arch: &str,
    c_arch: &str,
    d: &Dims,
    meta: &GgufMetaMap,
    emb: &EmbeddedHfConfig,
) -> flm_common::Result<ResolvedAttentionSchedule> {
    let is_bailing = c_arch == ARCH_BAILING;
    let is_ds = DS_ALIASES.contains(&c_arch);
    let is_qwen35 = matches!(c_arch, ARCH_QWEN35 | ARCH_QWEN35_MOE | ARCH_QWEN3_5_MOE);
    let is_qwen3_moe = c_arch == ARCH_QWEN3_MOE;
    let is_gemma3_or_4 = matches!(c_arch, ARCH_GEMMA3 | ARCH_GEMMA3N | ARCH_GEMMA4);

    let def_heads = d.hidden_size.div_euclid(DEFAULT_HEAD_DIV).max(1);
    let heads = opt_or(
        meta_usize_opt(meta, arch, SFX_HEAD_COUNT)?,
        emb.num_attention_heads,
        def_heads,
    );
    let kv_heads = opt_or(
        meta_usize_opt(meta, arch, SFX_HEAD_COUNT_KV)?,
        emb.num_key_value_heads,
        heads,
    );
    let def_hd = match d.hidden_size.checked_div(heads) {
        Some(v) if v > 0 => v,
        _ => DEFAULT_HEAD_DIV,
    };
    let head_dim = opt_or(
        meta_usize_opt(meta, arch, SFX_KEY_LEN)?,
        emb.head_dim,
        def_hd,
    );
    let q_heads_hc = non_zero_heads(heads)?;
    let kv_heads_hc = non_zero_heads(kv_heads)?;

    let q_lora = opt_or(
        meta_usize_opt(meta, arch, SFX_Q_LORA_RANK)?,
        emb.q_lora_rank,
        d.hidden_size,
    );
    let kv_lora = opt_or(
        meta_usize_opt(meta, arch, SFX_KV_LORA_RANK)?,
        emb.kv_lora_rank,
        d.hidden_size,
    );
    let nope_head_dim = opt_or(
        meta_usize_opt(meta, arch, SFX_QK_NOPE_DIM)?,
        emb.qk_nope_head_dim,
        head_dim.div_euclid(2),
    );
    let rope_head_dim = opt_or(
        meta_usize_opt(meta, arch, SFX_QK_ROPE_DIM)?,
        emb.qk_rope_head_dim,
        head_dim.div_euclid(2),
    );
    let value_head_dim = opt_or(
        meta_usize_opt(meta, arch, SFX_V_HEAD_DIM)?.or(meta_usize_opt(meta, arch, SFX_VALUE_LEN)?),
        emb.v_head_dim,
        head_dim,
    );

    let mut cfgs = Vec::new();
    let (non_full_idx, full_attn_idx, interval) = if is_bailing {
        let ck = opt_or(
            meta_usize_opt(meta, arch, SFX_CONV_KERNEL)?,
            emb.short_conv_kernel_size,
            KDA_CONV_KERNEL_SIZE,
        );
        let grp = opt_or(
            meta_usize_opt(meta, arch, SFX_FULL_ATTN_INT)?,
            emb.layer_group_size,
            DEFAULT_BAILING_GRP,
        )
        .max(1);
        cfgs.push(AttentionSpec::Kda(KdaSpec {
            num_heads: q_heads_hc,
            head_dim,
            conv_kernel_size: ck,
            conv_dim: heads.saturating_mul(head_dim),
        }));
        cfgs.push(AttentionSpec::Mla(MlaSpec {
            q_lora_rank: q_lora,
            kv_lora_rank: kv_lora,
            qk_nope_head_dim: nope_head_dim,
            qk_rope_head_dim: rope_head_dim,
            v_head_dim: value_head_dim,
            num_heads: q_heads_hc,
        }));
        (Some((AttentionKind::Kda, 0u16)), 1u16, grp)
    } else if is_ds {
        cfgs.push(AttentionSpec::Mla(MlaSpec {
            q_lora_rank: q_lora,
            kv_lora_rank: kv_lora,
            qk_nope_head_dim: nope_head_dim,
            qk_rope_head_dim: rope_head_dim,
            v_head_dim: value_head_dim,
            num_heads: q_heads_hc,
        }));
        (None, 0u16, 1usize)
    } else if is_qwen35 {
        let ck = opt_or(
            meta_usize_opt(meta, arch, SFX_CONV_KERNEL)?,
            emb.linear_conv_kernel_dim,
            KDA_CONV_KERNEL_SIZE,
        );
        let rk = opt_or(
            meta_usize_opt(meta, arch, SFX_SSM_RANK)?,
            emb.linear_num_value_heads,
            heads,
        )
        .max(1);
        let ssm_inner = meta_usize_opt(meta, arch, SFX_SSM_INNER)?;
        let ssm_state = meta_usize_opt(meta, arch, SFX_SSM_STATE_SIZE)?;
        let lin_hd = match (ssm_inner, ssm_state, emb.linear_value_head_dim) {
            (Some(inn), _, _) if inn > 0 && inn >= rk => inn.div_euclid(rk),
            (_, Some(st), _) if st > 0 => st,
            (_, _, Some(linear_val_dim)) if linear_val_dim > 0 => linear_val_dim,
            _ => head_dim,
        };
        let grp = opt_or(
            meta_usize_opt(meta, arch, SFX_FULL_ATTN_INT)?,
            emb.full_attention_interval,
            DEFAULT_BAILING_GRP,
        )
        .max(1);
        cfgs.push(AttentionSpec::Kda(KdaSpec {
            num_heads: non_zero_heads(rk)?,
            head_dim: lin_hd,
            conv_kernel_size: ck,
            conv_dim: rk.saturating_mul(lin_hd),
        }));
        cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: kv_heads_hc,
            head_dim,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: true,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }));
        (Some((AttentionKind::Kda, 0u16)), 1u16, grp)
    } else if is_gemma3_or_4 {
        let sched = build_gemma_swa_attention_schedule(
            arch,
            c_arch,
            meta,
            q_heads_hc,
            kv_heads_hc,
            head_dim,
            &mut cfgs,
        )?;
        (sched.non_full_idx, sched.full_attn_idx, sched.interval)
    } else if c_arch == ARCH_GPT_OSS {
        let sched = build_gpt_oss_attention_schedule(
            arch,
            meta,
            q_heads_hc,
            kv_heads_hc,
            head_dim,
            &mut cfgs,
        )?;
        (sched.non_full_idx, sched.full_attn_idx, sched.interval)
    } else {
        let qk_norm = (c_arch == ARCH_QWEN3 || is_qwen3_moe).then_some(NormKind::RmsNorm);
        let logit_softcap = match meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP)? {
            Some(v) => Some(v),
            None => meta_f32_opt(meta, arch, SFX_ATTN_SOFTCAP_ALT)?,
        };
        let attn_output_gate = opt_or(
            meta_bool_opt(meta, arch, SFX_USE_GATED_ATTENTION)?.or(meta_bool_opt(
                meta,
                arch,
                SFX_ATTN_OUTPUT_GATE,
            )?),
            emb.use_gated_attention.or(emb.attn_output_gate),
            false,
        );
        cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: q_heads_hc,
            kv_heads: kv_heads_hc,
            head_dim,
            qkv_bias: c_arch == ARCH_QWEN2,
            qk_norm,
            sliding_window: None,
            logit_softcap,
            attn_output_gate,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }));
        (None, 0u16, 1usize)
    };

    Ok(ResolvedAttentionSchedule {
        cfgs,
        non_full_idx,
        full_attn_idx,
        interval,
        is_bailing,
        is_ds,
        head_dim,
    })
}

fn build_mlp_schedule(
    arch: &str,
    c_arch: &str,
    d: &Dims,
    meta: &GgufMetaMap,
    emb: &EmbeddedHfConfig,
) -> flm_common::Result<(Vec<MlpSpec>, u16, Option<u16>, usize)> {
    let is_bailing = c_arch == ARCH_BAILING;
    let is_ds = DS_ALIASES.contains(&c_arch);
    let is_qwen35 = matches!(c_arch, ARCH_QWEN35 | ARCH_QWEN35_MOE | ARCH_QWEN3_5_MOE);
    let is_qwen3_moe = c_arch == ARCH_QWEN3_MOE;

    let inter = opt_or(
        meta_usize_opt(meta, arch, SFX_FFN_LEN)?,
        emb.intermediate_size,
        d.hidden_size.saturating_mul(DEFAULT_FFN_MULT),
    );
    let num_experts = opt_or(
        meta_usize_opt(meta, arch, SFX_EXP_COUNT)?,
        emb.num_experts,
        0,
    );
    let top_k = opt_or(
        meta_usize_opt(meta, arch, SFX_EXP_USED)?,
        emb.num_experts_per_tok,
        1,
    );
    let moe_inter = opt_or(
        meta_usize_opt(meta, arch, SFX_EXP_FFN_LEN)?,
        emb.moe_intermediate_size,
        inter,
    );
    let sh_inter_opt = meta_usize_opt(meta, arch, SFX_EXP_SHARED_FFN)?
        .or(emb.moe_shared_expert_intermediate_size)
        .or(emb.shared_expert_intermediate_size);
    let first_k_dense = opt_or(
        meta_usize_opt(meta, arch, SFX_LEADING_DENSE)?,
        emb.first_k_dense_replace,
        0,
    );
    let n_group = opt_or(
        meta_usize_opt(meta, arch, SFX_EXP_GROUP_COUNT)?,
        emb.n_group,
        1,
    );
    let topk_group = opt_or(
        meta_usize_opt(meta, arch, SFX_EXP_GROUP_USED)?,
        emb.topk_group,
        1,
    );
    let routed_scale = opt_or(
        meta_f32_opt(meta, arch, SFX_EXP_WEIGHTS_SCALE)?,
        emb.routed_scaling_factor,
        DEFAULT_ROUTED_SCALE_F32,
    );

    let act = match c_arch {
        ARCH_GEMMA => ActKind::Gelu,
        ARCH_GEMMA2 | ARCH_GEMMA3 | ARCH_GEMMA3N | ARCH_GEMMA4 => ActKind::GeluTanh,
        _ => ActKind::Swiglu,
    };
    let mut mlp_cfgs = vec![MlpSpec::Dense(DenseMlpSpec {
        intermediate: inter,
        act,
    })];
    let moe_cfg_idx = if num_experts > 0 {
        let norm_topk_meta = match meta_bool_opt(meta, arch, SFX_EXP_WEIGHTS_NORM)? {
            Some(v) => Some(v),
            None => meta_bool_opt(meta, arch, SFX_NORM_TOPK_PROB)?,
        };
        let norm_topk = opt_or(norm_topk_meta, emb.norm_topk_prob, !is_bailing);
        let routing = if is_bailing || is_ds || c_arch == ARCH_MINICPM5_MOE {
            RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                n_group,
                topk_group,
                expert_bias: true,
                scaling: routed_scale,
                norm_topk,
            }))
        } else {
            RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk }))
        };
        let shared = match sh_inter_opt {
            Some(sh) if sh > 0 => Some(SharedExpertSpec {
                intermediate: sh,
                gated: is_qwen35 || is_qwen3_moe,
            }),
            _ if is_bailing && moe_inter > 0 => Some(SharedExpertSpec {
                intermediate: moe_inter,
                gated: false,
            }),
            _ => None,
        };
        mlp_cfgs.push(MlpSpec::Moe(MoeSpec {
            n_routed: non_zero_experts(num_experts)?,
            top_k: non_zero_experts(top_k.min(num_experts).max(1))?,
            shared,
            intermediate: moe_inter,
            act: ActKind::Swiglu,
            routing,
            layout: ExpertLayout::Stacked,
        }));
        Some(1u16)
    } else {
        None
    };

    Ok((mlp_cfgs, 0u16, moe_cfg_idx, first_k_dense))
}

fn parse_gguf_rope_scaling(
    arch: &str,
    c_arch: &str,
    meta: &GgufMetaMap,
) -> flm_common::Result<RopeScaling> {
    let key = format!("{arch}.{SFX_ROPE_SCALING_TYPE}");
    let Some(MV::String(kind)) = meta.get(&key) else {
        return Ok(RopeScaling::None);
    };
    if kind.eq_ignore_ascii_case(ROPE_SCALING_YARN) {
        let factor_opt = meta_f64_opt(meta, arch, SFX_ROPE_SCALING_FACTOR)?;
        let orig_opt = meta_usize_opt(meta, arch, SFX_ROPE_SCALING_ORIG_CTX)?;
        if let (Some(factor), Some(orig_ctx)) = (factor_opt, orig_opt)
            && factor.is_finite()
            && factor > 0.0
            && orig_ctx > 0
        {
            let attention_factor = if factor <= 1.0 {
                1.0
            } else {
                YARN_MSCALE_LOG_COEFF * factor.ln() + 1.0
            };
            let beta_fast = meta_f64_opt(meta, arch, SFX_ROPE_SCALING_BETA_FAST)?
                .unwrap_or(flm_common::spec::YARN_DEFAULT_BETA_FAST);
            let beta_slow = meta_f64_opt(meta, arch, SFX_ROPE_SCALING_BETA_SLOW)?
                .unwrap_or(flm_common::spec::YARN_DEFAULT_BETA_SLOW);
            let default_truncate = if matches!(c_arch, ARCH_GPT_OSS | ARCH_GPT_OSS_UNDERSCORE) {
                flm_common::spec::YARN_GPT_OSS_DEFAULT_TRUNCATE
            } else {
                flm_common::spec::YARN_DEFAULT_TRUNCATE
            };
            let truncate =
                meta_bool_opt(meta, arch, SFX_ROPE_SCALING_TRUNCATE)?.unwrap_or(default_truncate);
            return Ok(RopeScaling::Yarn {
                factor,
                original_max_position_embeddings: orig_ctx,
                beta_fast,
                beta_slow,
                truncate,
                attention_factor,
            });
        }
    } else if kind.eq_ignore_ascii_case(ROPE_SCALING_LINEAR)
        && let Some(factor) = meta_f64_opt(meta, arch, SFX_ROPE_SCALING_FACTOR)?
        && factor.is_finite()
        && factor > 0.0
    {
        return Ok(RopeScaling::Linear { factor });
    }
    Ok(RopeScaling::None)
}

/// Resolves the strongly-typed [`flm_common::spec::SwigluVariant`] for GGUF `MoE` layers.
pub(super) fn resolve_gguf_moe_swiglu_variant(
    arch_id: ArchId,
    meta: &GgufMetaMap,
) -> flm_common::Result<flm_common::spec::SwigluVariant> {
    if arch_id != crate::arch::gpt_oss::ARCH_ID_GPT_OSS {
        return Ok(flm_common::spec::SwigluVariant::Standard);
    }
    let lim = match meta_f32_opt(meta, ARCH_GPT_OSS, SFX_SWIGLU_LIMIT)? {
        Some(v) => v,
        None => meta_f32_opt(meta, ARCH_GPT_OSS_UNDERSCORE, SFX_SWIGLU_LIMIT)?
            .unwrap_or(flm_common::spec::GPT_OSS_SWIGLU_LIMIT),
    };
    let alpha = match meta_f32_opt(meta, ARCH_GPT_OSS, SFX_SWIGLU_ALPHA)? {
        Some(v) => v,
        None => meta_f32_opt(meta, ARCH_GPT_OSS_UNDERSCORE, SFX_SWIGLU_ALPHA)?
            .unwrap_or(flm_common::spec::GPT_OSS_SWIGLU_ALPHA),
    };
    Ok(flm_common::spec::SwigluVariant::OaiSwiglu { alpha, limit: lim })
}

/// Builds a canonical [`ModelSpec`] directly from GGUF metadata without untyped JSON maps (`L172.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if metadata values have invalid types or dimensions overflow.
pub fn build_gguf_model_spec(
    adapter: &dyn Architecture,
    arch: &str,
    d: &Dims,
    meta: &GgufMetaMap,
) -> flm_common::Result<ModelSpec> {
    let emb: EmbeddedHfConfig = match meta.get(META_CFG_JSON) {
        Some(MV::String(raw_json)) => {
            serde_json::from_str(raw_json).map_err(|e| Error::Config(e.to_string()))?
        }
        _ => EmbeddedHfConfig::default(),
    };

    let c_arch = canonical_gguf_arch(arch);
    if c_arch == super::lfm3::ARCH_LFM3 || adapter.id() == ArchId::LFM3 {
        return super::lfm3::build_lfm3_gguf_spec(arch, d, meta);
    }
    if adapter.id() == ArchId::NEMOTRON_H {
        return super::nemotron_h::build_nemotron_h_gguf_spec(arch, d, meta);
    }
    if adapter.id() == ArchId::DORY2 {
        return super::dory2::build_dory2_gguf_spec(arch, d, meta);
    }
    if adapter.id() == ArchId::MUSE_GLIMMER {
        return super::muse_glimmer::build_muse_glimmer_gguf_spec(arch, d, meta);
    }
    let has_per_layer_hetero = matches!(
        meta.get(&format!("{arch}.{SFX_HEAD_COUNT_KV}")),
        Some(MV::U32Array(_) | MV::I32Array(_) | MV::U64Array(_) | MV::Array(_))
    ) || matches!(
        meta.get(&format!("{arch}.{SFX_KEY_LEN}")),
        Some(MV::U32Array(_) | MV::I32Array(_) | MV::U64Array(_) | MV::Array(_))
    ) || matches!(
        meta.get(&format!("{arch}.{SFX_SLIDING_WINDOW}")),
        Some(MV::U32Array(_) | MV::I32Array(_) | MV::U64Array(_) | MV::Array(_))
    );
    let (attn_sched, hetero_layers) = if has_per_layer_hetero {
        build_heterogeneous_gqa_schedule(arch, c_arch, d, meta, &emb)?
    } else {
        (build_attention_schedule(arch, c_arch, d, meta, &emb)?, None)
    };
    let (mlp_cfgs, dense_cfg_idx, moe_cfg_idx, first_k_dense) =
        build_mlp_schedule(arch, c_arch, d, meta, &emb)?;

    let eps = opt_or(
        meta_f64_opt(meta, arch, SFX_RMS_EPS)?,
        emb.rms_norm_eps,
        DEFAULT_NORM_EPS_F64,
    );
    let def_theta = if attn_sched.is_bailing {
        DEFAULT_BAILING_ROPE_THETA
    } else {
        DEFAULT_ROPE_THETA
    };
    let theta_f64 = opt_or(
        meta_f64_opt(meta, arch, SFX_ROPE_FREQ)?,
        emb.rope_theta,
        def_theta,
    );

    let rope_dim_meta = meta_usize_opt(meta, arch, META_ROPE_DIMS)?;
    let partial_rotary_factor = match rope_dim_meta {
        Some(rd)
            if !attn_sched.is_bailing
                && !attn_sched.is_ds
                && rd > 0
                && rd < attn_sched.head_dim =>
        {
            let rd_u32 = u32::try_from(rd).map_err(|e| {
                Error::Config(format!("{ERR_META_OVERFLOW} '{META_ROPE_DIMS}': {e}"))
            })?;
            let hd_u32 = u32::try_from(attn_sched.head_dim)
                .map_err(|e| Error::Config(format!("{ERR_META_OVERFLOW} 'head_dim': {e}")))?;
            f64::from(rd_u32) / f64::from(hd_u32)
        }
        _ => FULL_ROTARY_FACTOR,
    };
    let rope_style = if GGUF_PERMUTED_QK_ARCHS.contains(&adapter.id())
        && meta.contains_key(&format!("{arch}.{META_ROPE_DIMS}"))
    {
        RopeStyle::Interleaved
    } else {
        RopeStyle::Neox
    };

    let mut layers = Vec::with_capacity(d.num_hidden_layers);
    for idx in 0..d.num_hidden_layers {
        let (attn_kind, attn_cfg_i) = if let Some(ref per_layer) = hetero_layers {
            let cfg_i = *per_layer
                .get(idx)
                .ok_or_else(|| Error::Config(format!("hetero layer {idx} OOB")))?;
            (AttentionKind::Gqa, cfg_i)
        } else {
            match attn_sched.non_full_idx {
                Some((kind, ki)) if !(idx + 1).is_multiple_of(attn_sched.interval) => (kind, ki),
                _ => {
                    let kind = match attn_sched.cfgs.get(usize::from(attn_sched.full_attn_idx)) {
                        Some(AttentionSpec::Mla(_)) => AttentionKind::Mla,
                        Some(AttentionSpec::Kda(_)) => AttentionKind::Kda,
                        Some(AttentionSpec::Mamba2(_)) => AttentionKind::Mamba2,
                        Some(AttentionSpec::Rwkv7(_)) => AttentionKind::Rwkv7,
                        Some(AttentionSpec::Gqa(_)) | None => AttentionKind::Gqa,
                    };
                    (kind, attn_sched.full_attn_idx)
                }
            }
        };
        let (mlp_kind, mlp_cfg_i) = match moe_cfg_idx {
            Some(mi) if idx >= first_k_dense => (MlpKind::Moe, mi),
            _ => (MlpKind::Dense, dense_cfg_idx),
        };
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: attn_kind,
            attn_cfg: CfgIdx::new(attn_cfg_i),
            mlp: mlp_kind,
            mlp_cfg: CfgIdx::new(mlp_cfg_i),
        });
    }

    let norm_kind = if matches!(
        c_arch,
        ARCH_GEMMA | ARCH_GEMMA2 | ARCH_GEMMA3 | ARCH_GEMMA3N | ARCH_GEMMA4
    ) {
        NormKind::GemmaRmsNorm
    } else {
        NormKind::RmsNorm
    };

    let rope_scaling = parse_gguf_rope_scaling(arch, c_arch, meta)?;
    let mut spec = ModelSpec {
        arch: adapter.id(),
        dims: *d,
        layers,
        attn_cfgs: attn_sched.cfgs,
        mlp_cfgs,
        rope: RopeSpec {
            theta: theta_f64,
            style: rope_style,
            partial_rotary_factor,
            scaling: rope_scaling,
        },
        norm: NormSpec {
            eps,
            kind: norm_kind,
        },
        quant: QuantScheme::Affine8Bit {
            group_size: DEFAULT_QUANT_GS,
        },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    };
    super::stack_loop::attach_gguf_stack_loop(arch, meta, &mut spec)?;
    spec.validate_streaming()?;
    Ok(spec)
}

/// Infers a realistic [`QuantScheme`] for dense GGUF checkpoints from actual `blk.*.weight` tensor
/// storage types so 4-bit/sub-4-bit GGUFs (`Q4_K_M`, `Q4_0`, `Q3_K`, `Q2_K`, etc.) are not doubled
/// to `8.5 bpw` (`Affine8Bit`) during `FitPlan` admission (`L203`).
///
/// `IQ1`, `IQ2` and `IQ3` tensors are expanded to 8 bits at load, so they do not count as small here.
pub(super) fn refine_dense_gguf_quant_scheme(store: &GgufMappedStore, spec: &mut ModelSpec) {
    if !spec.is_dense() {
        return;
    }
    let mut sub5_bytes: u64 = 0;
    let mut total_bytes: u64 = 0;
    for (name, desc) in store.tensors() {
        if !name.starts_with("blk.") || !name.ends_with(".weight") {
            continue;
        }
        let b = desc.byte_len as u64;
        total_bytes = total_bytes.saturating_add(b);
        if matches!(
            desc.ggml_type,
            GT::Q4_0
                | GT::Q4_1
                | GT::Q4K
                | GT::Iq4Nl
                | GT::Iq4Xs
                | GT::Q3K
                | GT::Q2K
                | GT::Tq1_0
                | GT::Tq2_0
                | GT::Mxfp4
                | GT::Nvfp4
                | GT::Q1_0
                | GT::Q2_0
                | GT::Pq2_0
                | GT::Ptq1_0
        ) {
            sub5_bytes = sub5_bytes.saturating_add(b);
        }
    }
    if total_bytes > 0 && sub5_bytes.saturating_mul(2) >= total_bytes {
        spec.quant = QuantScheme::Affine4Bit {
            group_size: DEFAULT_QUANT_GS,
        };
    }
}
