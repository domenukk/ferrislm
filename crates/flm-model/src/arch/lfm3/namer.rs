//! `LiquidAI/LFM3` (`lfm3` / `lfm3_omni` / `lfm3_audio`) tensor naming implementation (`Track L207.B`).

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Canonical embedding tensor prefix (`"model.embed_tokens"`).
pub const PATTERN_LFM3_EMBED_TOKENS: &str = "model.embed_tokens";
/// Canonical final normalization weight (`"model.embedding_norm.weight"` / `"model.norm.weight"`).
pub const PATTERN_LFM3_FINAL_NORM: &str = "model.norm.weight";
/// Canonical language model output head prefix (`"lm_head"`).
pub const PATTERN_LFM3_LM_HEAD: &str = "lm_head";

const PREFIX_LAYERS: &str = "model.layers";

/// Global static instance of [`Lfm3Namer`].
pub static LFM3_NAMER: Lfm3Namer = Lfm3Namer;

/// Tensor namer for `LiquidAI/LFM3` hybrid short-conv (`conv_L_cache = 7`) + sliding/full GQA + sandwich norms.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lfm3Namer;

impl Lfm3Namer {
    /// Short-conv input projection: `model.layers.{layer}.conv.in_proj.{part}`.
    #[must_use]
    pub fn short_conv_in_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_LAYERS}.{layer}.conv.in_proj.{}",
            part.as_str()
        ))
    }

    /// Short-conv depthwise 1D kernel weight: `model.layers.{layer}.conv.conv.weight`.
    #[must_use]
    pub fn short_conv_weight_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!("{PREFIX_LAYERS}.{layer}.conv.conv.weight"))
    }

    /// Short-conv optional bias: `model.layers.{layer}.conv.conv.bias`.
    #[must_use]
    pub fn short_conv_bias_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!("{PREFIX_LAYERS}.{layer}.conv.conv.bias"))
    }

    /// Short-conv output projection: `model.layers.{layer}.conv.out_proj.{part}`.
    #[must_use]
    pub fn short_conv_out_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_LAYERS}.{layer}.conv.out_proj.{}",
            part.as_str()
        ))
    }

    /// Sandwich post-operator (attention / short-conv) `RMSNorm`: `model.layers.{layer}.post_self_attn_layernorm.weight`.
    #[must_use]
    pub fn post_operator_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_LAYERS}.{layer}.post_self_attn_layernorm.weight"
        ))
    }

    /// Sandwich post-feedforward `RMSNorm`: `model.layers.{layer}.post_feedforward_layernorm.weight`.
    #[must_use]
    pub fn post_ffn_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_LAYERS}.{layer}.post_feedforward_layernorm.weight"
        ))
    }
}

impl TensorNamer for Lfm3Namer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let p = part.as_str();
        let is_weight = part == WeightPart::Weight;
        match role {
            TensorRole::TokenEmbedding => {
                Some(TensorName::new(format!("{PATTERN_LFM3_EMBED_TOKENS}.{p}")))
            }
            TensorRole::FinalNorm => {
                is_weight.then(|| TensorName::new(PATTERN_LFM3_FINAL_NORM.to_owned()))
            }
            TensorRole::LmHead => Some(TensorName::new(format!("{PATTERN_LFM3_LM_HEAD}.{p}"))),
            TensorRole::LayerInputNorm(l) => is_weight
                .then(|| TensorName::new(format!("{PREFIX_LAYERS}.{l}.input_layernorm.weight"))),
            TensorRole::LayerPostAttentionNorm(l) => is_weight.then(|| {
                TensorName::new(format!(
                    "{PREFIX_LAYERS}.{l}.post_attention_layernorm.weight"
                ))
            }),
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
