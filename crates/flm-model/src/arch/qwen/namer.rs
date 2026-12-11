//! Qwen architecture family tensor naming implementation.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Constant string for word embedding tensor prefix: `"model.embed_tokens"`.
pub const PATTERN_QWEN_EMBED_TOKENS: &str = "model.embed_tokens";
/// Constant string for final normalization weight: `"model.norm.weight"`.
pub const PATTERN_QWEN_FINAL_NORM: &str = "model.norm.weight";
/// Constant string for language model output head: `"lm_head"`.
pub const PATTERN_QWEN_LM_HEAD: &str = "lm_head";

/// Constant string for input layernorm suffix: `"input_layernorm.weight"`.
pub const SUFFIX_QWEN_INPUT_LAYERNORM: &str = "input_layernorm.weight";
/// Constant string for post-attention layernorm suffix: `"post_attention_layernorm.weight"`.
pub const SUFFIX_QWEN_POST_ATTENTION_LAYERNORM: &str = "post_attention_layernorm.weight";

/// Global static instance of `QwenNamer`.
pub static QWEN_NAMER: QwenNamer = QwenNamer;

/// Qwen architecture tensor namer.
#[derive(Debug, Clone, Copy, Default)]
pub struct QwenNamer;

impl TensorNamer for QwenNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "{PATTERN_QWEN_EMBED_TOKENS}.{part_str}"
            ))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_QWEN_FINAL_NORM.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead => Some(TensorName::new(format!(
                "{PATTERN_QWEN_LM_HEAD}.{part_str}"
            ))),
            TensorRole::LayerInputNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.{SUFFIX_QWEN_INPUT_LAYERNORM}"
                    )))
                } else {
                    None
                }
            }
            TensorRole::LayerPostAttentionNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.{SUFFIX_QWEN_POST_ATTENTION_LAYERNORM}"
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
            TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.gate_proj.{part_str}"
            ))),
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.up_proj.{part_str}"
            ))),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.down_proj.{part_str}"
            ))),
            TensorRole::KdaQkvProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.linear_attn.in_proj_qkv.{part_str}"
            ))),
            TensorRole::KdaGProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.linear_attn.in_proj_z.{part_str}"
            ))),
            TensorRole::KdaFProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.linear_attn.in_proj_a.{part_str}"
            ))),
            TensorRole::KdaBProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.linear_attn.in_proj_b.{part_str}"
            ))),
            TensorRole::KdaConv1d(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.linear_attn.conv1d.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::KdaALog(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.linear_attn.A_log"
                    )))
                } else {
                    None
                }
            }
            TensorRole::KdaDtBias(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.linear_attn.dt_bias"
                    )))
                } else {
                    None
                }
            }
            TensorRole::KdaONorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.linear_attn.norm.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::KdaOProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.linear_attn.out_proj.{part_str}"
            ))),
            TensorRole::MoeRouterGate(l) => match part {
                WeightPart::Weight | WeightPart::Scales | WeightPart::Biases => Some(
                    TensorName::new(format!("model.layers.{l}.mlp.gate.{part_str}")),
                ),
                WeightPart::GIdx => None,
            },
            TensorRole::MoeSharedGateProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.shared_expert.gate_proj.{part_str}"
            ))),
            TensorRole::MoeSharedUpProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.shared_expert.up_proj.{part_str}"
            ))),
            TensorRole::MoeSharedDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.shared_expert.down_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsGateProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.experts.gate_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsUpProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.experts.up_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.experts.down_proj.{part_str}"
            ))),
            other => Self::vision_name(other, part, part_str),
        }
    }
}

impl QwenNamer {
    fn vision_name(role: TensorRole, part: WeightPart, part_str: &str) -> Option<TensorName> {
        const PATTERN_VISION_POS_EMBED: &str = "visual.positional_embedding.weight";
        const PATTERN_VISION_MERGER_NORM: &str = "visual.merger.ln_q.weight";
        match role {
            TensorRole::VisionPatchEmbed => Some(TensorName::new(format!(
                "visual.patch_embed.proj.{part_str}"
            ))),
            TensorRole::VisionLayerInputNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!("visual.blocks.{l}.norm1.weight")))
                } else {
                    None
                }
            }
            TensorRole::VisionPosEmbed => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_VISION_POS_EMBED.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::VisionLayerQkvProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.attn.qkv.{part_str}"
            ))),
            TensorRole::VisionLayerQProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.attn.q_proj.{part_str}"
            ))),
            TensorRole::VisionLayerKProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.attn.k_proj.{part_str}"
            ))),
            TensorRole::VisionLayerVProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.attn.v_proj.{part_str}"
            ))),
            TensorRole::VisionLayerOProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.attn.proj.{part_str}"
            ))),
            TensorRole::VisionLayerPostAttentionNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!("visual.blocks.{l}.norm2.weight")))
                } else {
                    None
                }
            }
            TensorRole::VisionLayerMlpGateProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.mlp.gate_proj.{part_str}"
            ))),
            TensorRole::VisionLayerMlpUpProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.mlp.up_proj.{part_str}"
            ))),
            TensorRole::VisionLayerMlpDownProj(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.mlp.down_proj.{part_str}"
            ))),
            TensorRole::VisionLayerMlpFc1(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.mlp.fc1.{part_str}"
            ))),
            TensorRole::VisionLayerMlpFc2(l) => Some(TensorName::new(format!(
                "visual.blocks.{l}.mlp.fc2.{part_str}"
            ))),
            TensorRole::VisionMergerNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_VISION_MERGER_NORM.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::VisionMergerMlp0 => {
                Some(TensorName::new(format!("visual.merger.mlp.0.{part_str}")))
            }
            TensorRole::VisionMergerMlp2 => {
                Some(TensorName::new(format!("visual.merger.mlp.2.{part_str}")))
            }
            TensorRole::VisionMergerProj => {
                Some(TensorName::new(format!("visual.merger.proj.{part_str}")))
            }
            _ => None,
        }
    }
}
