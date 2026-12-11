//! Gemma and `Gemma2` architecture tensor naming implementation.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Constant string for word embedding tensor prefix: `"model.embed_tokens"`.
pub const PATTERN_GEMMA_EMBED_TOKENS: &str = "model.embed_tokens";
/// Constant string for final normalization weight: `"model.norm.weight"`.
pub const PATTERN_GEMMA_FINAL_NORM: &str = "model.norm.weight";

/// Global static instance of `GemmaNamer`.
pub static GEMMA_NAMER: GemmaNamer = GemmaNamer;

/// Gemma and `Gemma2` architecture tensor namer.
#[derive(Debug, Clone, Copy, Default)]
pub struct GemmaNamer;

impl TensorNamer for GemmaNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "{PATTERN_GEMMA_EMBED_TOKENS}.{part_str}"
            ))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_GEMMA_FINAL_NORM.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead => {
                // Gemma models tie word embeddings and do not carry an independent lm_head tensor
                None
            }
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
            TensorRole::DenseGateProj(l) | TensorRole::MoeSharedGateProj(l) => Some(
                TensorName::new(format!("model.layers.{l}.mlp.gate_proj.{part_str}")),
            ),
            TensorRole::DenseUpProj(l) | TensorRole::MoeSharedUpProj(l) => Some(TensorName::new(
                format!("model.layers.{l}.mlp.up_proj.{part_str}"),
            )),
            TensorRole::DenseDownProj(l) | TensorRole::MoeSharedDownProj(l) => Some(
                TensorName::new(format!("model.layers.{l}.mlp.down_proj.{part_str}")),
            ),
            TensorRole::MoeRouterGate(l) => Some(TensorName::new(format!(
                "model.layers.{l}.router.proj.{part_str}"
            ))),
            TensorRole::MoeExpertsGateProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.experts.gate_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsUpProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.experts.up_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.experts.down_proj.{part_str}"
            ))),
            TensorRole::MoeExpertGateProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.experts.{expert}.gate_proj.{part_str}"
            ))),
            TensorRole::MoeExpertUpProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.experts.{expert}.up_proj.{part_str}"
            ))),
            TensorRole::MoeExpertDownProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.experts.{expert}.down_proj.{part_str}"
            ))),
            TensorRole::VisionPatchEmbed => Some(TensorName::new(format!(
                "vision_tower.vision_model.embeddings.patch_embedding.{part_str}"
            ))),
            TensorRole::VisionPosEmbed => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(
                        "vision_tower.vision_model.embeddings.position_embedding.weight".to_owned(),
                    ))
                } else {
                    None
                }
            }
            TensorRole::VisionLayerInputNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "vision_tower.vision_model.encoder.layers.{l}.layer_norm1.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::VisionLayerQProj(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.self_attn.q_proj.{part_str}"
            ))),
            TensorRole::VisionLayerKProj(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.self_attn.k_proj.{part_str}"
            ))),
            TensorRole::VisionLayerVProj(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.self_attn.v_proj.{part_str}"
            ))),
            TensorRole::VisionLayerOProj(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.self_attn.out_proj.{part_str}"
            ))),
            TensorRole::VisionLayerPostAttentionNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "vision_tower.vision_model.encoder.layers.{l}.layer_norm2.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::VisionLayerMlpFc1(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.mlp.fc1.{part_str}"
            ))),
            TensorRole::VisionLayerMlpFc2(l) => Some(TensorName::new(format!(
                "vision_tower.vision_model.encoder.layers.{l}.mlp.fc2.{part_str}"
            ))),
            TensorRole::VisionFinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(
                        "vision_tower.vision_model.post_layernorm.weight".to_owned(),
                    ))
                } else {
                    None
                }
            }
            TensorRole::VisionMergerProj => Some(TensorName::new(format!(
                "vision_tower.merger.proj.{part_str}"
            ))),
            _ => None,
        }
    }
}
