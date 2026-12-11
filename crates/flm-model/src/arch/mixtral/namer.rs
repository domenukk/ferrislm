//! Mixtral architecture tensor naming implementation.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Constant string for word embedding tensor prefix: `"model.embed_tokens"`.
pub const PATTERN_MIXTRAL_EMBED_TOKENS: &str = "model.embed_tokens";
/// Constant string for final normalization weight: `"model.norm.weight"`.
pub const PATTERN_MIXTRAL_FINAL_NORM: &str = "model.norm.weight";
/// Constant string for language model output head: `"lm_head"`.
pub const PATTERN_MIXTRAL_LM_HEAD: &str = "lm_head";

/// Global static instance of `MixtralNamer`.
pub static MIXTRAL_NAMER: MixtralNamer = MixtralNamer;

/// Mixtral architecture tensor namer.
#[derive(Debug, Clone, Copy, Default)]
pub struct MixtralNamer;

impl TensorNamer for MixtralNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "{PATTERN_MIXTRAL_EMBED_TOKENS}.{part_str}"
            ))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_MIXTRAL_FINAL_NORM.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead => Some(TensorName::new(format!(
                "{PATTERN_MIXTRAL_LM_HEAD}.{part_str}"
            ))),
            TensorRole::LayerInputNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.input_layernorm.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::LayerPostAttentionNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.post_attention_layernorm.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.self_attn.q_proj.{part_str}"
            ))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.self_attn.k_proj.{part_str}"
            ))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.self_attn.v_proj.{part_str}"
            ))),
            TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.self_attn.o_proj.{part_str}"
            ))),
            TensorRole::MoeRouterGate(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.block_sparse_moe.gate.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::MoeExpertGateProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.{part_str}"
            ))),
            TensorRole::MoeExpertUpProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.block_sparse_moe.experts.{expert}.w3.{part_str}"
            ))),
            TensorRole::MoeExpertDownProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.block_sparse_moe.experts.{expert}.w2.{part_str}"
            ))),
            _ => None,
        }
    }
}
