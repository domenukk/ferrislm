//! `GigaChat-4` (`gigachat4`) hybrid `GatedDeltaNet` + `MLA`/`DSA` architecture adapter (`Track L201`).
//!
//! Covers `ai-sage/GigaChat4-37B-A4B`: hybrid `GatedDeltaNet` (`KDA`) and `MLA` layers with
//! optional `DSA` Lightning Indexer, rank-16 `GatedNorm` (`pre_post`), leading dense layers +
//! sigmoid-routed `MoE` (`e_score_correction_bias`, clamped `SwiGLU`), interleaved `YaRN` `RoPE`,
//! and optional final logit soft-capping.

mod namer;
mod parse;
#[cfg(test)]
mod tests;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, HeadCount, KdaSpec, LayerIdx, LayerPlan, MlaSpec, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, RoutingSpec,
    SharedExpertSpec, SigmoidGroupTopKSpec, StreamOptions, sampling::f64_to_f32_lossy,
    spec::parse_hf_rope,
};
pub use namer::{GIGACHAT4_NAMER, GigaChat4Namer, GigaChat4NormSite};
pub use parse::parse_gigachat4_config;
use parse::{GigaChat4DetectProbe, RmsNormEpsProbe, cmul, perr, sqrt_ratio, to_u32_logged};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    arch::{
        deepseek::{
            FIELD_INDEX_HEAD_DIM, FIELD_INDEX_N_HEADS, FIELD_INDEX_TOPK, FIELD_QK_NOPE_HEAD_DIM,
        },
        helpers::extract_quant_scheme,
        namer::TensorNamer,
        registry::{
            ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
            detect_active_loop_feature, detect_active_mhc_feature, detect_unsupported_activation,
        },
    },
    modules::mla::DsaSpec,
};

/// Canonical architecture identifier for `GigaChat-4`.
pub const ARCH_ID_GIGACHAT4: ArchId = ArchId("gigachat4");
/// Canonical `HuggingFace` `model_type` string for `GigaChat-4`.
pub const MODEL_TYPE_GIGACHAT4: &str = "gigachat4";
/// Canonical `HuggingFace` `architectures` class tag for `GigaChat-4`.
pub const ARCH_TAG_GIGACHAT4: &str = "GigaChat4ForCausalLM";
/// Default low-rank bottleneck dimension for `GigaChat-4` `GatedNorm`.
pub const DEFAULT_GATED_NORM_RANK: usize = 16;
/// Default gating scale multiplier for `GigaChat-4` `GatedNorm`.
pub const DEFAULT_LAYERNORM_GATING_WEIGHT: f32 = 2.0;
/// Default output-norm sigmoid gate scale for `GigaChat4GatedDeltaNet`.
pub const DEFAULT_LINEAR_SIGMOID_GATE_SCALE: f32 = 2.0;
/// Supported `norm_type` value for `GigaChat-4` checkpoints.
pub const EXPECTED_NORM_TYPE: &str = "GatedNorm";

pub(super) const DEF_ROPE_THETA: f64 = 100_000.0;
pub(super) const DEF_RMS_EPS_F64: f64 = 1e-6;
pub(super) const ZERO_USIZE: usize = 0;
pub(super) const ZERO_F64: f64 = 0.0;
pub(super) const ZERO_F32: f32 = 0.0;
pub(super) const UNIT_F32: f32 = 1.0;
pub(super) const F_SHARED: &str = "n_shared_experts";
pub(super) const F_LIN_K_DIM: &str = "linear_key_head_dim";
pub(super) const F_LIN_V_DIM: &str = "linear_value_head_dim";

const NO_Q_LORA_RANK: usize = 0;
const KEY_PROJ_MULT: usize = 2;
const ATTN_IDX_MLA: u16 = 0;
const ATTN_IDX_KDA: u16 = 1;
const MLP_IDX_MOE: u16 = 0;
const MLP_IDX_DENSE: u16 = 1;
const YARN_LOG_COEFF: f64 = 0.1;
const UNIT_F64: f64 = 1.0;
const REASON_MISSING: &str =
    "Missing 'GigaChat4ForCausalLM' architecture tag or 'gigachat4' model_type";

/// Strongly-typed parsed metadata for a `GigaChat-4` (`gigachat4`) checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct GigaChat4Config {
    /// Model hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Total decoder layers (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Maximum context length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// Dense `SwiGLU` intermediate width (`intermediate_size`).
    pub intermediate_size: usize,
    /// Per-expert `MoE` `SwiGLU` intermediate width (`moe_intermediate_size`).
    pub moe_intermediate_size: usize,
    /// Leading dense layers before `MoE` (`first_k_dense_replace`).
    pub first_k_dense_replace: usize,
    /// Routed `MoE` experts per layer (`n_routed_experts`).
    pub n_routed_experts: usize,
    /// Shared experts per `MoE` layer (`n_shared_experts`).
    pub n_shared_experts: usize,
    /// Routed experts selected per token (`num_experts_per_tok`).
    pub num_experts_per_tok: usize,
    /// Post-normalization routing scale (`routed_scaling_factor`).
    pub routed_scaling_factor: f32,
    /// Normalize top-k sigmoid router weights to `1.0` (`norm_topk_prob`).
    pub norm_topk_prob: bool,
    /// Router expert group count (`n_group`, validated to `1`).
    pub n_group: usize,
    /// Selected router group count (`topk_group`, validated to `1`).
    pub topk_group: usize,
    /// `MLA` attention query head count (`num_attention_heads`).
    pub num_attention_heads: usize,
    /// Optional `MLA` query `LoRA` rank (`q_lora_rank`).
    pub q_lora_rank: Option<usize>,
    /// `MLA` KV `LoRA` rank (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// `MLA` non-rotary query/key head dim (`qk_nope_head_dim`).
    pub qk_nope_head_dim: usize,
    /// `MLA` rotary query/key head dim (`qk_rope_head_dim`).
    pub qk_rope_head_dim: usize,
    /// `MLA` value head dim (`v_head_dim`).
    pub v_head_dim: usize,
    /// `RoPE` base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// Interleaved (`true`) vs `NeoX` (`false`) `RoPE` pairing (`rope_interleave`).
    pub rope_interleave: bool,
    /// Scale `MLA` latents by `sqrt(hidden_size / rank)` (`use_mla_scaling_factor`).
    pub use_mla_scaling_factor: bool,
    /// Apply sigmoid output gate `gate_proj` in `MLA` (`gated_attention`).
    pub gated_attention: bool,
    /// Layer indices using full `MLA` attention (`full_attention_layers`).
    pub full_attention_layers: Vec<usize>,
    /// Subset of `full_attention_layers` bypassing `DSA` (`dense_attention_layers`).
    pub dense_attention_layers: Vec<usize>,
    /// `GatedDeltaNet` key/query head count (`linear_num_key_heads`).
    pub linear_num_key_heads: usize,
    /// `GatedDeltaNet` value head count (`linear_num_value_heads`).
    pub linear_num_value_heads: usize,
    /// `GatedDeltaNet` key/query head dim (`linear_key_head_dim`).
    pub linear_key_head_dim: usize,
    /// `GatedDeltaNet` value head dim (`linear_value_head_dim`).
    pub linear_value_head_dim: usize,
    /// `GatedDeltaNet` depthwise conv kernel width (`linear_conv_kernel_dim`).
    pub linear_conv_kernel_dim: usize,
    /// `GatedDeltaNet` output-norm gate scale (`linear_sigmoid_gate_scale`).
    pub linear_sigmoid_gate_scale: f32,
    /// `GatedDeltaNet` output-norm `RMSNorm` epsilon (`linear_attn_o_norm_eps`).
    pub linear_attn_o_norm_eps: f32,
    /// Global `GatedNorm` `RMSNorm` epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// Global `GatedNorm` gate scale (`layernorm_gating_weight`).
    pub layernorm_gating_weight: f32,
    /// Clamped `SwiGLU` threshold (`swiglu_limit`; `0.0` disables clamping).
    pub swiglu_limit: f32,
    /// Optional `tanh` final logit soft-capping limit (`final_logit_softcapping`).
    pub final_logit_softcapping: Option<f32>,
    /// Optional `DSA` Lightning Indexer head count (`index_n_heads`).
    pub index_n_heads: Option<usize>,
    /// Optional `DSA` Lightning Indexer head dim (`index_head_dim`).
    pub index_head_dim: Option<usize>,
    /// Optional `DSA` Lightning Indexer top-k budget (`index_topk`).
    pub index_topk: Option<usize>,
    /// Optional `YaRN` scaling factor (`rope_scaling.factor`).
    pub yarn_factor: Option<f64>,
    /// Optional `YaRN` `mscale_all_dim` (`rope_scaling.mscale_all_dim`).
    pub yarn_mscale_all_dim: Option<f64>,
}

impl GigaChat4Config {
    /// Returns `sqrt(hidden_size / q_lora_rank)` when `use_mla_scaling_factor` and `q_lora_rank` are set, else `1.0`.
    #[must_use]
    pub fn alpha_q(&self) -> f32 {
        if !self.use_mla_scaling_factor {
            return UNIT_F32;
        }
        self.q_lora_rank
            .filter(|&r| r > ZERO_USIZE)
            .map_or(UNIT_F32, |rank| sqrt_ratio(self.hidden_size, rank))
    }

    /// Returns `sqrt(hidden_size / kv_lora_rank)` when `use_mla_scaling_factor` is set, else `1.0`.
    #[must_use]
    pub fn alpha_kv(&self) -> f32 {
        if !self.use_mla_scaling_factor || self.kv_lora_rank == ZERO_USIZE {
            return UNIT_F32;
        }
        sqrt_ratio(self.hidden_size, self.kv_lora_rank)
    }

    /// Returns `q_head_dim^-0.5 * m^2` (`m = 0.1 * mscale_all_dim * ln(factor) + 1.0` when `factor > 1`).
    #[must_use]
    pub fn mla_softmax_scale(&self) -> f32 {
        let Some(qd) = self
            .qk_nope_head_dim
            .checked_add(self.qk_rope_head_dim)
            .and_then(|d| to_u32_logged(d, FIELD_QK_NOPE_HEAD_DIM, true))
            .map(f64::from)
        else {
            return UNIT_F32;
        };
        let mut scale = UNIT_F64 / qd.sqrt();
        if let (Some(ms), Some(fac)) = (self.yarn_mscale_all_dim, self.yarn_factor)
            && ms.is_finite()
            && ms.abs() > ZERO_F64
            && fac.is_finite()
            && fac > UNIT_F64
        {
            let m = YARN_LOG_COEFF * ms * fac.ln() + UNIT_F64;
            scale *= m * m;
        }
        f64_to_f32_lossy(scale, UNIT_F32)
    }

    /// Returns `true` if layer `l` executes full `MLA` attention instead of `GatedDeltaNet`.
    #[must_use]
    pub fn is_full_attention_layer(&self, l: usize) -> bool {
        self.full_attention_layers.contains(&l)
    }

    /// Returns `true` if layer `l` is a full `MLA` layer with active `DSA` Lightning Indexing.
    #[must_use]
    pub fn is_dsa_layer(&self, l: usize) -> bool {
        self.index_topk.is_some_and(|tk| tk > ZERO_USIZE)
            && self.is_full_attention_layer(l)
            && !self.dense_attention_layers.contains(&l)
    }

    /// Returns the optional [`DsaSpec`] when `index_topk`, `index_n_heads`, and `index_head_dim` are set.
    #[must_use]
    pub fn dsa_spec(&self) -> Option<DsaSpec> {
        Some(DsaSpec::new(
            to_u32_logged(self.index_n_heads?, FIELD_INDEX_N_HEADS, true)?,
            to_u32_logged(self.index_head_dim?, FIELD_INDEX_HEAD_DIM, true)?,
            to_u32_logged(self.index_topk?, FIELD_INDEX_TOPK, true)?,
        ))
    }

    /// Converts this validated configuration into a canonical [`ModelSpec`].
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] on non-object JSON, invalid `RoPE`, or dimension overflow.
    pub fn to_model_spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let map = config_json
            .as_object()
            .ok_or_else(|| perr(ERR_EXPECTED_JSON_OBJECT.to_owned()))?;
        let key_dim = cmul(
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            F_LIN_K_DIM,
        )?;
        let val_dim = cmul(
            self.linear_num_value_heads,
            self.linear_value_head_dim,
            F_LIN_V_DIM,
        )?;
        let conv_dim = cmul(key_dim, KEY_PROJ_MULT, F_LIN_K_DIM)?
            .checked_add(val_dim)
            .ok_or_else(|| perr("conv_dim overflow".to_owned()))?;
        let shared = if self.n_shared_experts > ZERO_USIZE {
            let im = cmul(self.moe_intermediate_size, self.n_shared_experts, F_SHARED)?;
            Some(SharedExpertSpec {
                intermediate: im,
                gated: false,
            })
        } else {
            None
        };
        let attn_cfgs = vec![
            AttentionSpec::Mla(MlaSpec {
                q_lora_rank: self.q_lora_rank.unwrap_or(NO_Q_LORA_RANK),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                num_heads: HeadCount::new(self.num_attention_heads),
            }),
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(self.linear_num_value_heads),
                head_dim: self.linear_value_head_dim,
                conv_kernel_size: self.linear_conv_kernel_dim,
                conv_dim,
            }),
        ];
        let routing = RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group: self.n_group,
            topk_group: self.topk_group,
            expert_bias: true,
            scaling: self.routed_scaling_factor,
            norm_topk: self.norm_topk_prob,
        }));
        let mlp_cfgs = vec![
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(self.n_routed_experts),
                top_k: ExpertCount::new(self.num_experts_per_tok),
                shared,
                intermediate: self.moe_intermediate_size,
                act: ActKind::Silu,
                routing,
                layout: ExpertLayout::Stacked,
            }),
            MlpSpec::Dense(DenseMlpSpec {
                intermediate: self.intermediate_size,
                act: ActKind::Silu,
            }),
        ];
        let layers = (ZERO_USIZE..self.num_hidden_layers)
            .map(|idx| self.layer_plan(idx))
            .collect();
        let style = if self.rope_interleave {
            RopeStyle::Interleaved
        } else {
            RopeStyle::Neox
        };
        let max_pos = self.max_position_embeddings;
        let rope = parse_hf_rope(map, style, max_pos, Some(DEF_ROPE_THETA))
            .map_err(|err| perr(err.to_string()))?;
        let eps = RmsNormEpsProbe::effective_eps(config_json);
        if let Some(dsa) = self.dsa_spec() {
            tracing::debug!(?dsa, "Configured GigaChat-4 DSA Lightning Indexer spec");
        }
        Ok(ModelSpec {
            arch: ARCH_ID_GIGACHAT4,
            dims: Dims {
                hidden_size: self.hidden_size,
                vocab_size: self.vocab_size,
                num_hidden_layers: self.num_hidden_layers,
                max_position_embeddings: max_pos,
                tie_word_embeddings: false,
            },
            layers,
            attn_cfgs,
            mlp_cfgs,
            rope,
            norm: NormSpec {
                eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
            quirks: ArchQuirks::for_arch(ARCH_ID_GIGACHAT4),
        })
    }

    fn layer_plan(&self, idx: usize) -> LayerPlan {
        let (attention, attn_cfg) = if self.is_full_attention_layer(idx) {
            (AttentionKind::Mla, CfgIdx::new(ATTN_IDX_MLA))
        } else {
            (AttentionKind::Kda, CfgIdx::new(ATTN_IDX_KDA))
        };
        let (mlp, mlp_cfg) = if idx < self.first_k_dense_replace {
            (MlpKind::Dense, CfgIdx::new(MLP_IDX_DENSE))
        } else {
            (MlpKind::Moe, CfgIdx::new(MLP_IDX_MOE))
        };
        LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention,
            attn_cfg,
            mlp,
            mlp_cfg,
        }
    }
}

/// Architecture adapter for `GigaChat-4` (`gigachat4` / `GigaChat4ForCausalLM`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GigaChat4Arch;

impl GigaChat4Arch {
    /// Extracts an optional [`DsaSpec`] from a validated `GigaChat-4` `config.json`.
    ///
    /// # Errors
    /// Returns [`ArchError`] if `config_json` fails `GigaChat-4` validation.
    pub fn dsa_spec(&self, config_json: &Value) -> Result<Option<DsaSpec>, ArchError> {
        Ok(parse_gigachat4_config(config_json)?.dsa_spec())
    }
}

impl Architecture for GigaChat4Arch {
    fn id(&self) -> ArchId {
        ARCH_ID_GIGACHAT4
    }

    fn namer(&self) -> &dyn TensorNamer {
        &GIGACHAT4_NAMER
    }

    fn gguf_arch(&self) -> &'static str {
        MODEL_TYPE_GIGACHAT4
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let probe = match GigaChat4DetectProbe::deserialize(config_json) {
            Ok(p) => p,
            Err(err) => {
                tracing::trace!(error = %err, "GigaChat4 detect probe rejected non-matching JSON");
                return Detection::Reject(RejectReason::Custom(
                    ERR_EXPECTED_JSON_OBJECT.to_owned(),
                ));
            }
        };
        if let Some((f, v)) = detect_active_loop_feature(config_json)
            .or_else(|| detect_active_mhc_feature(config_json))
            .or_else(|| detect_unsupported_activation(config_json))
        {
            return Detection::Reject(RejectReason::UnsupportedField {
                field: f.to_owned(),
                value: v,
            });
        }
        if probe.matches_gigachat4() {
            Detection::Claim(Confidence::Exact)
        } else {
            Detection::Reject(RejectReason::MismatchedArchitecture(
                REASON_MISSING.to_owned(),
            ))
        }
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_gigachat4_config(config_json)?.to_model_spec(config_json)
    }
}
