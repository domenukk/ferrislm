//! Dense, MoE, and Recurrent/Hybrid model family architecture adapters (`L137.G.1`, `docs/design/llama_cpp_parity.md` §7.1–§7.2).
//!
//! Implements adapters for:
//! - Dense & MoE families: `phi3` ([`Phi3Arch`]), `phimoe` ([`PhiMoeArch`]), `granite` ([`GraniteArch`]),
//!   `granite-moe` ([`GraniteMoeArch`]), `olmo2` ([`Olmo2Arch`]), `olmoe` ([`OlmoeArch`]),
//!   `smollm3` ([`SmolLm3Arch`]), `exaone4` ([`Exaone4Arch`]), `exaone-moe` ([`ExaoneMoeArch`]),
//!   `glm4` ([`Glm4Arch`]), `cohere2` ([`Cohere2Arch`]), `cohere2moe` ([`Cohere2MoeArch`]),
//!   `ernie4-5` ([`Ernie45Arch`]), `ernie4-5-moe` ([`Ernie45MoeArch`]), `minimax-m2` ([`MiniMaxM2Arch`]),
//!   `kimi-k3` ([`KimiK3Arch`]), `hunyuan-moe` ([`HunyuanMoeArch`]), `mistral3` ([`Mistral3Arch`]),
//!   `mistral4` ([`Mistral4Arch`]), `dots1` ([`Dots1Arch`]), `seed-oss` ([`SeedOssArch`]), `plamo2` ([`Plamo2Arch`]).
//! - Recurrent & hybrid families: `mamba2` ([`Mamba2Arch`]), `jamba` ([`JambaArch`]),
//!   `falcon-h1` ([`FalconH1Arch`]), `granite-hybrid` ([`GraniteHybridArch`]), `rwkv6` ([`Rwkv6Arch`]),
//!   `rwkv7` ([`Rwkv7Arch`]), `qwen3next` ([`Qwen3NextArch`]), `kimi-linear` ([`KimiLinearArch`]),
//!   `lfm2` ([`Lfm2Arch`]).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan,
    Mamba2Spec, MlaSpec, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy,
    RopeStyle, Rwkv7Spec, SharedExpertSpec, SoftmaxTopKSpec, StreamOptions, WindowSize,
    spec::parse_hf_rope,
};
use serde_json::Value;

use crate::arch::{
    deepseek::namer::DEEPSEEK_NAMER,
    helpers::{
        explicit_hybrid_layer_is_full_attention, extract_max_position_embeddings,
        extract_quant_scheme, get_bool_opt, get_f32_opt, get_f64_opt, get_usize_opt,
        parse_positive_usize_any, parse_usize_opt, require_positive_usize_any,
    },
    llama::namer::LLAMA_NAMER,
    namer::{TensorName, TensorNamer, TensorRole, WeightPart},
    registry::{
        ArchError, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        detect_active_loop_feature, detect_unsupported_activation,
    },
};

/// Architecture ID for `Phi-3` / `Phi-4` (`"phi3"`).
pub const ARCH_ID_PHI3: ArchId = ArchId("phi3");
/// Architecture ID for `Phi-MoE` (`"phimoe"`).
pub const ARCH_ID_PHIMOE: ArchId = ArchId("phimoe");
/// Architecture ID for IBM `Granite` (`"granite"`).
pub const ARCH_ID_GRANITE: ArchId = ArchId("granite");
/// Architecture ID for IBM `Granite-MoE` (`"granite-moe"`).
pub const ARCH_ID_GRANITE_MOE: ArchId = ArchId("granite-moe");
/// Architecture ID for IBM `Granite-Hybrid` (`"granite-hybrid"`).
pub const ARCH_ID_GRANITE_HYBRID: ArchId = ArchId("granite-hybrid");
/// Architecture ID for `OLMo-2` (`"olmo2"`).
pub const ARCH_ID_OLMO2: ArchId = ArchId("olmo2");
/// Architecture ID for `OLMoE` (`"olmoe"`).
pub const ARCH_ID_OLMOE: ArchId = ArchId("olmoe");
/// Architecture ID for `SmolLM3` (`"smollm3"`).
pub const ARCH_ID_SMOLLM3: ArchId = ArchId("smollm3");
/// Architecture ID for `EXAONE-4` (`"exaone4"`).
pub const ARCH_ID_EXAONE4: ArchId = ArchId("exaone4");
/// Architecture ID for `EXAONE-MoE` (`"exaone-moe"`).
pub const ARCH_ID_EXAONE_MOE: ArchId = ArchId("exaone-moe");
/// Architecture ID for `GLM-4` (`"glm4"`).
pub const ARCH_ID_GLM4: ArchId = ArchId("glm4");
/// Architecture ID for `Cohere-2` / `Command-R` (`"cohere2"`).
pub const ARCH_ID_COHERE2: ArchId = ArchId("cohere2");
/// Architecture ID for `Cohere-2-MoE` (`"cohere2moe"`).
pub const ARCH_ID_COHERE2_MOE: ArchId = ArchId("cohere2moe");
/// Architecture ID for `ERNIE-4.5` (`"ernie4-5"`).
pub const ARCH_ID_ERNIE4_5: ArchId = ArchId("ernie4-5");
/// Architecture ID for `ERNIE-4.5-MoE` (`"ernie4-5-moe"`).
pub const ARCH_ID_ERNIE4_5_MOE: ArchId = ArchId("ernie4-5-moe");
/// Architecture ID for `MiniMax-M2` (`"minimax-m2"`).
pub const ARCH_ID_MINIMAX_M2: ArchId = ArchId("minimax-m2");
/// Architecture ID for `Kimi-K3` / `Kimi-K2` (`"kimi-k3"`).
pub const ARCH_ID_KIMI_K3: ArchId = ArchId("kimi-k3");
/// Architecture ID for `Hunyuan-MoE` (`"hunyuan-moe"`).
pub const ARCH_ID_HUNYUAN_MOE: ArchId = ArchId("hunyuan-moe");
/// Architecture ID for `Mistral-3` (`"mistral3"`).
pub const ARCH_ID_MISTRAL3: ArchId = ArchId("mistral3");
/// Architecture ID for `Mistral-4` (`"mistral4"`).
pub const ARCH_ID_MISTRAL4: ArchId = ArchId("mistral4");
/// Architecture ID for `Mamba-2` (`"mamba2"`).
pub const ARCH_ID_MAMBA2: ArchId = ArchId("mamba2");
/// Architecture ID for `Jamba` (`"jamba"`).
pub const ARCH_ID_JAMBA: ArchId = ArchId("jamba");
/// Architecture ID for `Falcon-H1` (`"falcon-h1"`).
pub const ARCH_ID_FALCON_H1: ArchId = ArchId("falcon-h1");
/// Architecture ID for `RWKV-6` (`"rwkv6"`).
pub const ARCH_ID_RWKV6: ArchId = ArchId("rwkv6");
/// Architecture ID for `RWKV-7` (`"rwkv7"`).
pub const ARCH_ID_RWKV7: ArchId = ArchId("rwkv7");
/// Architecture ID for `Qwen3-Next` (`"qwen3next"`).
pub const ARCH_ID_QWEN3_NEXT: ArchId = ArchId("qwen3next");
/// Architecture ID for `Kimi-Linear` (`"kimi-linear"`).
pub const ARCH_ID_KIMI_LINEAR: ArchId = ArchId("kimi-linear");
/// Architecture ID for `LFM2` (`"lfm2"`).
pub const ARCH_ID_LFM2: ArchId = ArchId("lfm2");
/// Architecture ID for `dots1` (`"dots1"`).
pub const ARCH_ID_DOTS1: ArchId = ArchId("dots1");
/// Architecture ID for `Seed-OSS` (`"seed-oss"`).
pub const ARCH_ID_SEED_OSS: ArchId = ArchId("seed-oss");
/// Architecture ID for `PLaMo-2` / `PLaMo-3` (`"plamo2"`).
pub const ARCH_ID_PLAMO2: ArchId = ArchId("plamo2");

/// Global static instance of [`Phi3Namer`].
pub static PHI3_NAMER: Phi3Namer = Phi3Namer;

/// Global static instance of [`Mistral3Namer`] supporting both dense GQA (`Mistral-3` / `Pixtral`)
/// and MLA + MoE (`Mistral-Small-4`) checkpoints (`L190.C`).
pub static MISTRAL3_NAMER: Mistral3Namer = Mistral3Namer;

/// Tensor namer for `Mistral-3` and `Mistral-Small-4` checkpoints (`GQA`, `MLA`, `Dense`, and `MoE`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Mistral3Namer;

impl TensorNamer for Mistral3Namer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        DEEPSEEK_NAMER
            .name(role, part)
            .or_else(|| LLAMA_NAMER.name(role, part))
    }
}

/// Tensor namer for `Phi-3` / `Phi-4` checkpoints (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Phi3Namer;

impl TensorNamer for Phi3Namer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::GqaQProj(l) | TensorRole::GqaKProj(l) | TensorRole::GqaVProj(l) => Some(
                TensorName::new(format!("model.layers.{l}.self_attn.qkv_proj.{part_str}")),
            ),
            TensorRole::DenseGateProj(l) | TensorRole::DenseUpProj(l) => Some(TensorName::new(
                format!("model.layers.{l}.mlp.gate_up_proj.{part_str}"),
            )),
            other => LLAMA_NAMER.name(other, part),
        }
    }
}

/// IBM `Granite` scaling multipliers (`embedding_multiplier`, `residual_multiplier`,
/// `attention_multiplier`, `logits_scaling`, `L137.G.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraniteScalingFactors {
    /// Multiplier applied to token embeddings after lookup.
    pub embedding_multiplier: f32,
    /// Multiplier applied to residual branch outputs before addition.
    pub residual_multiplier: f32,
    /// Attention $QK^\top$ scaling factor (`1 / head_dim` or explicit `attention_multiplier`).
    pub attention_multiplier: f32,
    /// Divisor applied to final `lm_head` logits (`logits / logits_scaling`).
    pub logits_scaling: f32,
}

const UNIT_MULTIPLIER: f32 = 1.0;
const GRANITE_DEFAULT_HEAD_DIM: usize = 128;
const DEFAULT_FAMILY_MAX_POSITION_EMBEDDINGS: usize = 32_768;
const DEFAULT_FAMILY_MOE_TOP_K: usize = 2;
const DEFAULT_HYBRID_ATTN_PERIOD: usize = 4;
const DEFAULT_FAMILY_NORM_EPS: f64 = 1e-5;
const DEFAULT_MAMBA2_EXPAND: usize = 2;
const DEFAULT_RWKV_HIDDEN_RATIO: usize = 4;
const DEFAULT_SSM_HEAD_DIM: usize = 64;

/// Extract [`GraniteScalingFactors`] from a `Granite` / `Granite-MoE` / `Granite-Hybrid` `config.json` (`L137.G.1`).
#[must_use]
pub fn extract_granite_scaling(config_json: &Value) -> GraniteScalingFactors {
    let Some(top_map) = config_json.as_object() else {
        return GraniteScalingFactors {
            embedding_multiplier: UNIT_MULTIPLIER,
            residual_multiplier: UNIT_MULTIPLIER,
            attention_multiplier: UNIT_MULTIPLIER,
            logits_scaling: UNIT_MULTIPLIER,
        };
    };
    let map = top_map
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(top_map);
    let head_dim = parse_usize_opt(map, "head_dim")
        .or_else(|| {
            let h = parse_usize_opt(map, "hidden_size")?;
            let nh = parse_usize_opt(map, "num_attention_heads")?;
            (nh > 0).then(|| h.div_euclid(nh))
        })
        .unwrap_or(GRANITE_DEFAULT_HEAD_DIM)
        .max(1);
    let default_attn_mult = UNIT_MULTIPLIER / crate::modules::dim_to_f32_checked(head_dim).sqrt();

    GraniteScalingFactors {
        embedding_multiplier: get_f32_opt(map, "embedding_multiplier", UNIT_MULTIPLIER),
        residual_multiplier: get_f32_opt(map, "residual_multiplier", UNIT_MULTIPLIER),
        attention_multiplier: get_f32_opt(map, "attention_multiplier", default_attn_mult),
        logits_scaling: get_f32_opt(map, "logits_scaling", UNIT_MULTIPLIER),
    }
}

/// Whether layer `layer_idx` in `SmolLM3` uses `NoPE` (non-rotary full-context attention, `L137.G.1`).
#[must_use]
pub fn smollm3_is_nope_layer(config_json: &Value, layer_idx: usize) -> bool {
    let Some(top_map) = config_json.as_object() else {
        return false;
    };
    let map = top_map
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(top_map);
    if let Some(arr) = map.get("no_rope_layers").and_then(Value::as_array)
        && let Some(flag) = arr.get(layer_idx)
    {
        return flag.as_u64() == Some(0) || flag.as_bool() == Some(true);
    }
    let interval = get_usize_opt(map, "no_rope_layer_interval", 0);
    interval > 0 && (layer_idx + 1).is_multiple_of(interval)
}

/// Extract the `Cohere2` / `Command-R` output logit scale (`logit_scale`, `L137.G.1`).
#[must_use]
pub fn cohere2_logit_scale(config_json: &Value) -> f32 {
    let Some(top_map) = config_json.as_object() else {
        return UNIT_MULTIPLIER;
    };
    let map = top_map
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(top_map);
    get_f32_opt(map, "logit_scale", UNIT_MULTIPLIER)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FamilyLayoutKind {
    Dense,
    MoeStacked,
    MoePerExpert,
    RecurrentHybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecurrentSubfamily {
    Kda,
    Mamba2,
    Rwkv7,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FamilyProfile {
    pub(super) layout: FamilyLayoutKind,
    pub(super) qk_norm: bool,
    pub(super) default_theta: f64,
    pub(super) act_kind: ActKind,
}

fn is_pure_recurrent_arch(arch_id: ArchId) -> bool {
    matches!(arch_id, ARCH_ID_MAMBA2 | ARCH_ID_RWKV6 | ARCH_ID_RWKV7)
}

fn recurrent_subfamily(arch_id: ArchId) -> RecurrentSubfamily {
    match arch_id {
        ARCH_ID_MAMBA2 | ARCH_ID_JAMBA | ARCH_ID_FALCON_H1 | ARCH_ID_GRANITE_HYBRID => {
            RecurrentSubfamily::Mamba2
        }
        ARCH_ID_RWKV6 | ARCH_ID_RWKV7 | ARCH_ID_LFM2 => RecurrentSubfamily::Rwkv7,
        _ => RecurrentSubfamily::Kda,
    }
}

fn build_family_mlp_spec(
    map: &serde_json::Map<String, Value>,
    arch_id: ArchId,
    hidden_size: usize,
    num_hidden_layers: usize,
    profile: FamilyProfile,
) -> Result<(bool, Vec<MlpSpec>, MlpKind, usize), ArchError> {
    let explicit_experts = parse_positive_usize_any(
        map,
        &[
            "num_local_experts",
            "num_experts",
            "n_routed_experts",
            "moe_num_experts",
        ],
        arch_id,
    )?;
    let has_moe_experts = explicit_experts.is_some_and(|n| n > 1);
    let is_moe = matches!(
        profile.layout,
        FamilyLayoutKind::MoeStacked | FamilyLayoutKind::MoePerExpert
    ) || ((profile.layout == FamilyLayoutKind::RecurrentHybrid
        || matches!(arch_id, ARCH_ID_MISTRAL3 | ARCH_ID_MISTRAL4))
        && has_moe_experts);

    let explicit_inter = parse_positive_usize_any(
        map,
        &[
            "intermediate_size",
            "ffn_hidden_size",
            "d_inner",
            "block_ff_dim",
        ],
        arch_id,
    )?;
    let first_k_dense = parse_usize_opt(map, "first_k_dense_replace")
        .or_else(|| parse_usize_opt(map, "num_dense_layers"))
        .unwrap_or(0);

    let mlp_cfgs = if is_moe {
        let n_routed = match explicit_experts {
            Some(n) => n,
            None => require_positive_usize_any(
                map,
                &[
                    "num_local_experts",
                    "num_experts",
                    "n_routed_experts",
                    "moe_num_experts",
                ],
                arch_id,
            )?,
        };
        let top_k = match parse_positive_usize_any(
            map,
            &["num_experts_per_tok", "moe_k", "top_k"],
            arch_id,
        )? {
            Some(k) => k,
            None => DEFAULT_FAMILY_MOE_TOP_K.min(n_routed),
        };
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!("MoE top_k ({top_k}) cannot exceed routed experts ({n_routed})"),
            });
        }
        let Some(moe_inter) =
            parse_positive_usize_any(map, &["moe_intermediate_size"], arch_id)?.or(explicit_inter)
        else {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "Missing required 'moe_intermediate_size' or 'intermediate_size'".to_owned(),
            });
        };
        let shared_explicit = parse_positive_usize_any(
            map,
            &[
                "shared_expert_intermediate_size",
                "shared_intermediate_size",
            ],
            arch_id,
        )?;
        let shared = match shared_explicit {
            Some(inter) => Some(SharedExpertSpec {
                intermediate: inter,
                gated: !matches!(arch_id, ARCH_ID_MISTRAL3 | ARCH_ID_MISTRAL4),
            }),
            None => parse_usize_opt(map, "n_shared_experts")
                .filter(|&n| n > 0)
                .map(|n| SharedExpertSpec {
                    intermediate: n * moe_inter,
                    gated: !matches!(arch_id, ARCH_ID_MISTRAL3 | ARCH_ID_MISTRAL4),
                }),
        };
        let layout = if profile.layout == FamilyLayoutKind::MoePerExpert {
            ExpertLayout::PerExpert
        } else {
            ExpertLayout::Stacked
        };
        let norm_topk = get_bool_opt(map, "norm_topk_prob", true);
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(n_routed),
            top_k: ExpertCount::new(top_k),
            shared,
            intermediate: moe_inter,
            act: profile.act_kind,
            routing: flm_common::RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk })),
            layout,
        });
        if first_k_dense > 0
            && first_k_dense < num_hidden_layers
            && let Some(dense_inter) = explicit_inter
        {
            vec![
                MlpSpec::Dense(DenseMlpSpec {
                    intermediate: dense_inter,
                    act: profile.act_kind,
                }),
                moe_spec,
            ]
        } else {
            vec![moe_spec]
        }
    } else {
        let intermediate = match explicit_inter {
            Some(v) => v,
            None if arch_id == ARCH_ID_MAMBA2 => {
                let expand = parse_positive_usize_any(map, &["expand"], arch_id)?
                    .unwrap_or(DEFAULT_MAMBA2_EXPAND);
                hidden_size.saturating_mul(expand)
            }
            None if matches!(arch_id, ARCH_ID_RWKV6 | ARCH_ID_RWKV7) => {
                hidden_size.saturating_mul(DEFAULT_RWKV_HIDDEN_RATIO)
            }
            None => {
                return Err(ArchError::ParseError {
                    arch: arch_id,
                    err: "Missing required 'intermediate_size' or 'ffn_hidden_size'".to_owned(),
                });
            }
        };
        vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: profile.act_kind,
        })]
    };

    let mlp_kind = if is_moe { MlpKind::Moe } else { MlpKind::Dense };
    Ok((is_moe, mlp_cfgs, mlp_kind, first_k_dense))
}

fn try_extract_family_mla_spec(
    map: &serde_json::Map<String, Value>,
    arch_id: ArchId,
    num_attention_heads: usize,
) -> Result<Option<AttentionSpec>, ArchError> {
    let Some(kv_lora_rank) = parse_positive_usize_any(map, &["kv_lora_rank"], arch_id)? else {
        return Ok(None);
    };
    let qk_nope_dim = parse_positive_usize_any(map, &["qk_nope_head_dim"], arch_id)?;
    let qk_rotary_dim = parse_positive_usize_any(map, &["qk_rope_head_dim"], arch_id)?;
    let (Some(nope_head_dim), Some(rotary_head_dim)) = (qk_nope_dim, qk_rotary_dim) else {
        return Ok(None);
    };
    let q_lora_rank =
        parse_positive_usize_any(map, &["q_lora_rank"], arch_id)?.unwrap_or(kv_lora_rank);
    let v_head_dim =
        parse_positive_usize_any(map, &["v_head_dim"], arch_id)?.unwrap_or(nope_head_dim);
    Ok(Some(AttentionSpec::Mla(MlaSpec {
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim: nope_head_dim,
        qk_rope_head_dim: rotary_head_dim,
        v_head_dim,
        num_heads: HeadCount::new(num_attention_heads),
    })))
}

fn extract_family_quirks(
    arch_id: ArchId,
    config_json: &Value,
    map: &serde_json::Map<String, Value>,
    head_dim: usize,
) -> Result<ArchQuirks, ArchError> {
    let mut quirks = ArchQuirks::for_arch(arch_id);
    if matches!(
        arch_id,
        ARCH_ID_GRANITE | ARCH_ID_GRANITE_MOE | ARCH_ID_GRANITE_HYBRID
    ) {
        let default_attn_mult =
            UNIT_MULTIPLIER / crate::modules::dim_to_f32_checked(head_dim).sqrt();
        let granite_scale = GraniteScalingFactors {
            embedding_multiplier: get_f32_opt(map, "embedding_multiplier", UNIT_MULTIPLIER),
            residual_multiplier: get_f32_opt(map, "residual_multiplier", UNIT_MULTIPLIER),
            attention_multiplier: get_f32_opt(map, "attention_multiplier", default_attn_mult),
            logits_scaling: get_f32_opt(map, "logits_scaling", UNIT_MULTIPLIER),
        };
        if !granite_scale.embedding_multiplier.is_finite()
            || granite_scale.embedding_multiplier <= 0.0
            || !granite_scale.residual_multiplier.is_finite()
            || granite_scale.residual_multiplier <= 0.0
            || !granite_scale.attention_multiplier.is_finite()
            || granite_scale.attention_multiplier <= 0.0
            || !granite_scale.logits_scaling.is_finite()
            || granite_scale.logits_scaling <= 0.0
        {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "Granite scaling factors must be finite and strictly positive".to_owned(),
            });
        }
        if (granite_scale.embedding_multiplier - UNIT_MULTIPLIER).abs() > f32::EPSILON {
            quirks.scaling_mut().embedding_multiplier = Some(granite_scale.embedding_multiplier);
        }
        if (granite_scale.residual_multiplier - UNIT_MULTIPLIER).abs() > f32::EPSILON {
            quirks.scaling_mut().residual_multiplier = Some(granite_scale.residual_multiplier);
        }
        if (granite_scale.attention_multiplier - default_attn_mult).abs() > f32::EPSILON {
            quirks.scaling_mut().attention_multiplier = Some(granite_scale.attention_multiplier);
        }
        if (granite_scale.logits_scaling - UNIT_MULTIPLIER).abs() > f32::EPSILON {
            quirks.scaling_mut().logit_scale = Some(UNIT_MULTIPLIER / granite_scale.logits_scaling);
        }
    }
    if matches!(arch_id, ARCH_ID_COHERE2 | ARCH_ID_COHERE2_MOE) {
        let cohere_scale = cohere2_logit_scale(config_json);
        if !cohere_scale.is_finite() || cohere_scale <= 0.0 {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "Cohere2 logit_scale must be finite and strictly positive".to_owned(),
            });
        }
        if (cohere_scale - UNIT_MULTIPLIER).abs() > f32::EPSILON {
            quirks.scaling_mut().logit_scale = Some(cohere_scale);
        }
    }
    Ok(quirks)
}

fn parse_family_head_geometry(
    map: &serde_json::Map<String, Value>,
    arch_id: ArchId,
    hidden_size: usize,
) -> Result<(usize, usize, usize), ArchError> {
    let explicit_head_dim = parse_positive_usize_any(map, &["head_dim", "head_size"], arch_id)?;
    let num_attention_heads = match parse_positive_usize_any(
        map,
        &["num_attention_heads", "n_heads", "num_heads", "n_head"],
        arch_id,
    )? {
        Some(nh) => nh,
        None if is_pure_recurrent_arch(arch_id) => {
            let hd = explicit_head_dim.unwrap_or_else(|| DEFAULT_SSM_HEAD_DIM.min(hidden_size));
            if hd == 0 || !hidden_size.is_multiple_of(hd) {
                return Err(ArchError::ParseError {
                    arch: arch_id,
                    err: format!(
                        "hidden_size ({hidden_size}) is not divisible by recurrent head_dim ({hd})"
                    ),
                });
            }
            hidden_size.div_euclid(hd)
        }
        None => {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "Missing required 'num_attention_heads' or 'n_heads'".to_owned(),
            });
        }
    };
    let num_key_value_heads = match parse_positive_usize_any(
        map,
        &["num_key_value_heads", "multi_query_group_num"],
        arch_id,
    )? {
        Some(kv) => {
            if !num_attention_heads.is_multiple_of(kv) {
                return Err(ArchError::ParseError {
                    arch: arch_id,
                    err: format!(
                        "num_attention_heads ({num_attention_heads}) must be divisible by num_key_value_heads ({kv})"
                    ),
                });
            }
            kv
        }
        None => num_attention_heads,
    };
    let head_dim = if let Some(hd) = explicit_head_dim {
        hd
    } else {
        if hidden_size < num_attention_heads || !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!(
                    "hidden_size ({hidden_size}) must be a positive multiple of num_attention_heads ({num_attention_heads}) when 'head_dim' is omitted"
                ),
            });
        }
        hidden_size.div_euclid(num_attention_heads)
    };
    Ok((num_attention_heads, num_key_value_heads, head_dim))
}

fn build_family_attn_cfgs(
    arch_id: ArchId,
    config_json: &Value,
    map: &serde_json::Map<String, Value>,
    profile: FamilyProfile,
    num_hidden_layers: usize,
    (num_attention_heads, num_key_value_heads, head_dim): (usize, usize, usize),
    (qkv_bias, qk_norm, sliding_window): (bool, Option<NormKind>, Option<WindowSize>),
) -> Result<(Vec<AttentionSpec>, bool, bool, bool, AttentionKind), ArchError> {
    let gqa_spec = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias,
        qk_norm,
        sliding_window,
        logit_softcap: None,
        attn_output_gate: get_bool_opt(map, "attn_output_gate", false),
        rope_mode: GqaRopeMode::Rotary,
    });
    let mla_spec = if matches!(arch_id, ARCH_ID_MISTRAL3 | ARCH_ID_MISTRAL4) {
        try_extract_family_mla_spec(map, arch_id, num_attention_heads)?
    } else {
        None
    };
    let has_smollm3_nope = arch_id == ARCH_ID_SMOLLM3
        && (0..num_hidden_layers).any(|idx| smollm3_is_nope_layer(config_json, idx));
    let pure_recurrent = is_pure_recurrent_arch(arch_id);
    let rec_subfamily = recurrent_subfamily(arch_id);
    let rec_kind = match rec_subfamily {
        RecurrentSubfamily::Kda => AttentionKind::Kda,
        RecurrentSubfamily::Mamba2 => AttentionKind::Mamba2,
        RecurrentSubfamily::Rwkv7 => AttentionKind::Rwkv7,
    };
    let is_mla = mla_spec.is_some();
    let attn_cfgs = if let Some(mla) = mla_spec {
        vec![mla]
    } else if profile.layout == FamilyLayoutKind::RecurrentHybrid {
        let conv_kernel_size = parse_positive_usize_any(
            map,
            &[
                "conv_L_cache",
                "conv_kernel",
                "d_conv",
                "linear_conv_kernel_dim",
            ],
            arch_id,
        )?
        .unwrap_or(crate::modules::DEFAULT_MAMBA2_CONV_KERNEL);
        let d_state = parse_positive_usize_any(
            map,
            &["state_size", "d_state", "ssm_state_size", "mamba_d_state"],
            arch_id,
        )?
        .unwrap_or(crate::modules::DEFAULT_MAMBA2_D_STATE);
        let rec_spec = match rec_subfamily {
            RecurrentSubfamily::Kda => AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(num_attention_heads),
                head_dim,
                conv_kernel_size,
                conv_dim: num_attention_heads * head_dim,
            }),
            RecurrentSubfamily::Mamba2 => AttentionSpec::Mamba2(Mamba2Spec {
                num_heads: HeadCount::new(num_attention_heads),
                head_dim,
                d_state,
                conv_kernel_size,
            }),
            RecurrentSubfamily::Rwkv7 => AttentionSpec::Rwkv7(Rwkv7Spec {
                num_heads: HeadCount::new(num_attention_heads),
                head_dim,
            }),
        };
        if pure_recurrent {
            vec![rec_spec]
        } else {
            vec![gqa_spec, rec_spec]
        }
    } else if has_smollm3_nope {
        let nope_gqa_spec = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(num_attention_heads),
            kv_heads: HeadCount::new(num_key_value_heads),
            head_dim,
            qkv_bias,
            qk_norm,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: get_bool_opt(map, "attn_output_gate", false),
            rope_mode: GqaRopeMode::NoPositionalEncoding,
        });
        vec![gqa_spec, nope_gqa_spec]
    } else {
        vec![gqa_spec]
    };
    Ok((
        attn_cfgs,
        is_mla,
        pure_recurrent,
        has_smollm3_nope,
        rec_kind,
    ))
}

pub(super) fn parse_family_spec(
    arch_id: ArchId,
    config_json: &Value,
    profile: FamilyProfile,
) -> Result<ModelSpec, ArchError> {
    let top_map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;
    if let Some((feature, value)) = detect_active_loop_feature(config_json)
        .or_else(|| detect_unsupported_activation(config_json))
    {
        return Err(ArchError::UnsupportedFeature {
            arch: arch_id,
            feature: feature.to_owned(),
            value,
        });
    }
    let map = top_map
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(top_map);

    let hidden_size = require_positive_usize_any(
        map,
        &["hidden_size", "d_model", "n_embd", "block_dim"],
        arch_id,
    )?;
    let num_hidden_layers = require_positive_usize_any(
        map,
        &["num_hidden_layers", "num_layers", "n_layer"],
        arch_id,
    )?;
    let vocab_size = match parse_positive_usize_any(map, &["vocab_size"], arch_id)? {
        Some(v) => v,
        None => require_positive_usize_any(top_map, &["vocab_size"], arch_id)?,
    };
    let max_position_embeddings = extract_max_position_embeddings(map, Some(top_map), arch_id)
        .unwrap_or(DEFAULT_FAMILY_MAX_POSITION_EMBEDDINGS);
    let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", false);

    let dims = Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    };

    let (num_attention_heads, num_key_value_heads, head_dim) =
        parse_family_head_geometry(map, arch_id, hidden_size)?;
    let sliding_window =
        parse_positive_usize_any(map, &["sliding_window"], arch_id)?.map(WindowSize::new);
    let qkv_bias = get_bool_opt(
        map,
        "attention_bias",
        get_bool_opt(map, "use_qkv_bias", false),
    );
    let qk_norm = if profile.qk_norm || get_bool_opt(map, "use_qk_norm", false) {
        Some(NormKind::RmsNorm)
    } else {
        None
    };
    let quirks = extract_family_quirks(arch_id, config_json, map, head_dim)?;
    let (attn_cfgs, is_mla, pure_recurrent, has_smollm3_nope, rec_kind) = build_family_attn_cfgs(
        arch_id,
        config_json,
        map,
        profile,
        num_hidden_layers,
        (num_attention_heads, num_key_value_heads, head_dim),
        (qkv_bias, qk_norm, sliding_window),
    )?;

    let (is_moe, mlp_cfgs, mlp_kind, first_k_dense) =
        build_family_mlp_spec(map, arch_id, hidden_size, num_hidden_layers, profile)?;
    let has_mixed_dense_moe = is_moe && mlp_cfgs.len() > 1;
    let attn_period = parse_positive_usize_any(
        map,
        &["full_attention_interval", "attn_layer_period"],
        arch_id,
    )?
    .unwrap_or(DEFAULT_HYBRID_ATTN_PERIOD);

    let layers = (0..num_hidden_layers)
        .map(|idx| {
            let (attention, attn_cfg) = if is_mla {
                (AttentionKind::Mla, CfgIdx::new(0))
            } else if profile.layout == FamilyLayoutKind::RecurrentHybrid {
                if pure_recurrent {
                    (rec_kind, CfgIdx::new(0))
                } else {
                    let is_full = explicit_hybrid_layer_is_full_attention(map, idx)
                        .unwrap_or_else(|| (idx + 1).is_multiple_of(attn_period));
                    if is_full {
                        (AttentionKind::Gqa, CfgIdx::new(0))
                    } else {
                        (rec_kind, CfgIdx::new(1))
                    }
                }
            } else if has_smollm3_nope && smollm3_is_nope_layer(config_json, idx) {
                (AttentionKind::Gqa, CfgIdx::new(1))
            } else {
                (AttentionKind::Gqa, CfgIdx::new(0))
            };
            let (mlp, mlp_cfg) = if has_mixed_dense_moe {
                if idx < first_k_dense {
                    (MlpKind::Dense, CfgIdx::new(0))
                } else {
                    (MlpKind::Moe, CfgIdx::new(1))
                }
            } else {
                (mlp_kind, CfgIdx::new(0))
            };
            LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention,
                attn_cfg,
                mlp,
                mlp_cfg,
            }
        })
        .collect();

    let norm_eps = get_f64_opt(
        map,
        "rms_norm_eps",
        get_f64_opt(
            map,
            "norm_eps",
            get_f64_opt(
                map,
                "layer_norm_eps",
                get_f64_opt(map, "layernorm_epsilon", DEFAULT_FAMILY_NORM_EPS),
            ),
        ),
    );
    let rope = parse_hf_rope(
        map,
        RopeStyle::Neox,
        dims.max_position_embeddings,
        Some(profile.default_theta),
    )
    .map_err(|err| ArchError::ParseError {
        arch: arch_id,
        err: err.to_string(),
    })?;

    let residency = if is_moe {
        ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
    } else {
        ResidencyPolicy::Resident
    };

    Ok(ModelSpec {
        arch: arch_id,
        dims,
        layers,
        attn_cfgs,
        mlp_cfgs,
        rope,
        norm: NormSpec {
            eps: norm_eps,
            kind: NormKind::RmsNorm,
        },
        quant: extract_quant_scheme(config_json),
        residency,
        quirks,
    })
}

fn family_detection_confidence(arch_id: ArchId, layout: FamilyLayoutKind) -> Confidence {
    if layout == FamilyLayoutKind::RecurrentHybrid
        || matches!(
            arch_id,
            ARCH_ID_GRANITE
                | ARCH_ID_GRANITE_MOE
                | ARCH_ID_GRANITE_HYBRID
                | ARCH_ID_COHERE2
                | ARCH_ID_COHERE2_MOE
                | ARCH_ID_SMOLLM3
        )
    {
        Confidence::Heuristic
    } else {
        Confidence::Exact
    }
}

pub(super) fn detect_family_by_tags(
    arch_id: ArchId,
    layout: FamilyLayoutKind,
    config_json: &Value,
    arch_tags: &[&str],
    model_types: &[&str],
) -> Detection {
    let confidence = family_detection_confidence(arch_id, layout);
    let Some(map) = config_json.as_object() else {
        return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
    };
    if let Some((field, value)) = detect_active_loop_feature(config_json)
        .or_else(|| detect_unsupported_activation(config_json))
    {
        return Detection::Reject(RejectReason::UnsupportedField {
            field: field.to_owned(),
            value,
        });
    }
    if let Some(archs) = config_json
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let matched = archs
            .iter()
            .filter_map(Value::as_str)
            .any(|s| arch_tags.iter().any(|tag| s.eq_ignore_ascii_case(tag)));
        if matched {
            return Detection::Claim(confidence);
        }
        return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
            "Missing {arch_tags:?} in architectures array"
        )));
    }
    if let Some(mt) = map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        && model_types.iter().any(|t| mt.eq_ignore_ascii_case(t))
    {
        return Detection::Claim(confidence);
    }
    Detection::Reject(RejectReason::MismatchedArchitecture(format!(
        "Missing model_type in {model_types:?}"
    )))
}

pub use super::families_catalog::*;
