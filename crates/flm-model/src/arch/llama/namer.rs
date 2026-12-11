//! Llama and Mistral architecture tensor naming implementation.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Constant string for word embedding tensor prefix: `"model.embed_tokens"`.
pub const PATTERN_LLAMA_EMBED_TOKENS: &str = "model.embed_tokens";
/// Constant string for final normalization weight: `"model.norm.weight"`.
pub const PATTERN_LLAMA_FINAL_NORM: &str = "model.norm.weight";
/// Constant string for language model output head: `"lm_head"`.
pub const PATTERN_LLAMA_LM_HEAD: &str = "lm_head";

/// Global static instance of `LlamaNamer`.
pub static LLAMA_NAMER: LlamaNamer = LlamaNamer;

/// Llama and Mistral architecture tensor namer.
#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaNamer;

impl TensorNamer for LlamaNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "{PATTERN_LLAMA_EMBED_TOKENS}.{part_str}"
            ))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(PATTERN_LLAMA_FINAL_NORM.to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead => Some(TensorName::new(format!(
                "{PATTERN_LLAMA_LM_HEAD}.{part_str}"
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
            TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.gate_proj.{part_str}"
            ))),
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.up_proj.{part_str}"
            ))),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.down_proj.{part_str}"
            ))),
            _ => None,
        }
    }

    fn gguf_name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let suffix = match part {
            WeightPart::Weight => "weight",
            WeightPart::Biases => "bias",
            WeightPart::Scales | WeightPart::GIdx => return None,
        };
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!("token_embd.{suffix}"))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new("output_norm.weight".to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead => Some(TensorName::new(format!("output.{suffix}"))),
            TensorRole::LayerInputNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!("blk.{l}.attn_norm.weight")))
                } else {
                    None
                }
            }
            TensorRole::LayerPostAttentionNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!("blk.{l}.ffn_norm.weight")))
                } else {
                    None
                }
            }
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!("blk.{l}.attn_q.{suffix}"))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!("blk.{l}.attn_k.{suffix}"))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!("blk.{l}.attn_v.{suffix}"))),
            TensorRole::GqaOProj(l) => {
                Some(TensorName::new(format!("blk.{l}.attn_output.{suffix}")))
            }
            TensorRole::DenseGateProj(l) => {
                Some(TensorName::new(format!("blk.{l}.ffn_gate.{suffix}")))
            }
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!("blk.{l}.ffn_up.{suffix}"))),
            TensorRole::DenseDownProj(l) => {
                Some(TensorName::new(format!("blk.{l}.ffn_down.{suffix}")))
            }
            _ => None,
        }
    }
}
