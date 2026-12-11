//! `OpenAI` `gpt-oss` tensor naming implementation (`L190.C`).

use crate::arch::{
    llama::namer::LLAMA_NAMER,
    namer::{TensorName, TensorNamer, TensorRole, WeightPart, default_gguf_tensor_name},
};

/// Global static instance of [`GptOssNamer`].
pub static GPT_OSS_NAMER: GptOssNamer = GptOssNamer;

/// Tensor namer for `OpenAI` `gpt-oss` checkpoints (`mlp.router`, `mlp.experts`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GptOssNamer;

impl TensorNamer for GptOssNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::MoeRouterGate(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.router.{part_str}"
            ))),
            TensorRole::MoeExpertBias(l) => {
                if part == WeightPart::Weight || part == WeightPart::Biases {
                    Some(TensorName::new(format!("model.layers.{l}.mlp.router.bias")))
                } else {
                    None
                }
            }
            TensorRole::MoeExpertsGateProj(l) | TensorRole::MoeExpertsUpProj(l) => {
                Some(TensorName::new(format!(
                    "model.layers.{l}.mlp.experts.gate_up_proj.{part_str}"
                )))
            }
            TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
                "model.layers.{l}.mlp.experts.down_proj.{part_str}"
            ))),
            TensorRole::MoeExpertGateProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.mlp.experts.{expert}.gate_proj.{part_str}"
            ))),
            TensorRole::MoeExpertUpProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.mlp.experts.{expert}.up_proj.{part_str}"
            ))),
            TensorRole::MoeExpertDownProj { layer, expert } => Some(TensorName::new(format!(
                "model.layers.{layer}.mlp.experts.{expert}.down_proj.{part_str}"
            ))),
            other => LLAMA_NAMER.name(other, part),
        }
    }

    fn gguf_name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        default_gguf_tensor_name(role, part)
    }
}
