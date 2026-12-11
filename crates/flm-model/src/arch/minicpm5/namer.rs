//! `MiniCPM5-MoE` (`openbmb/MiniCPM5-15B-A2.5B`) tensor naming implementation (`Track L207.B`).

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Canonical embedding tensor prefix (`"model.embed_tokens"`).
pub const PATTERN_MINICPM5_EMBED_TOKENS: &str = "model.embed_tokens";
/// Canonical final normalization weight (`"model.norm.weight"`).
pub const PATTERN_MINICPM5_FINAL_NORM: &str = "model.norm.weight";
/// Canonical language model output head prefix (`"lm_head"`).
pub const PATTERN_MINICPM5_LM_HEAD: &str = "lm_head";
/// Canonical per-layer router score correction bias suffix (`"mlp.gate.e_score_correction_bias"`).
pub const SUFFIX_MINICPM5_EXPERT_BIAS: &str = "mlp.gate.e_score_correction_bias";

const PREFIX_LAYERS: &str = "model.layers";
const SUFFIX_INPUT_NORM: &str = "input_layernorm.weight";
const SUFFIX_POST_ATTN_NORM: &str = "post_attention_layernorm.weight";

/// Global static instance of [`MiniCpm5MoeNamer`].
pub static MINICPM5_MOE_NAMER: MiniCpm5MoeNamer = MiniCpm5MoeNamer;

/// Tensor namer for `openbmb/MiniCPM5-15B-A2.5B` (`minicpm5_moe`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MiniCpm5MoeNamer;

impl TensorNamer for MiniCpm5MoeNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let p = part.as_str();
        let is_weight = part == WeightPart::Weight;
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "{PATTERN_MINICPM5_EMBED_TOKENS}.{p}"
            ))),
            TensorRole::FinalNorm => {
                is_weight.then(|| TensorName::new(PATTERN_MINICPM5_FINAL_NORM.to_owned()))
            }
            TensorRole::LmHead => Some(TensorName::new(format!("{PATTERN_MINICPM5_LM_HEAD}.{p}"))),
            TensorRole::LayerInputNorm(l) => is_weight
                .then(|| TensorName::new(format!("{PREFIX_LAYERS}.{l}.{SUFFIX_INPUT_NORM}"))),
            TensorRole::LayerPostAttentionNorm(l) => is_weight
                .then(|| TensorName::new(format!("{PREFIX_LAYERS}.{l}.{SUFFIX_POST_ATTN_NORM}"))),
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.self_attn.q_proj.{p}"
            ))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.self_attn.k_proj.{p}"
            ))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.self_attn.v_proj.{p}"
            ))),
            TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.self_attn.o_proj.{p}"
            ))),
            TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.gate_proj.{p}"
            ))),
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.up_proj.{p}"
            ))),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.down_proj.{p}"
            ))),
            TensorRole::MoeRouterGate(l) => {
                is_weight.then(|| TensorName::new(format!("{PREFIX_LAYERS}.{l}.mlp.gate.weight")))
            }
            TensorRole::MoeExpertBias(l) => is_weight.then(|| {
                TensorName::new(format!("{PREFIX_LAYERS}.{l}.{SUFFIX_MINICPM5_EXPERT_BIAS}"))
            }),
            TensorRole::MoeSharedGateProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.shared_experts.gate_proj.{p}"
            ))),
            TensorRole::MoeSharedUpProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.shared_experts.up_proj.{p}"
            ))),
            TensorRole::MoeSharedDownProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.shared_experts.down_proj.{p}"
            ))),
            TensorRole::MoeExpertGateProj { layer, expert } => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{layer}.mlp.experts.{expert}.gate_proj.{p}"
            ))),
            TensorRole::MoeExpertUpProj { layer, expert } => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{layer}.mlp.experts.{expert}.up_proj.{p}"
            ))),
            TensorRole::MoeExpertDownProj { layer, expert } => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{layer}.mlp.experts.{expert}.down_proj.{p}"
            ))),
            TensorRole::MoeExpertsGateProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.experts.gate_proj.{p}"
            ))),
            TensorRole::MoeExpertsUpProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.experts.up_proj.{p}"
            ))),
            TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.mlp.experts.down_proj.{p}"
            ))),
            _ => None,
        }
    }
}
