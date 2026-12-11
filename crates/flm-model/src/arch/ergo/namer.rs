//! `Amazon-FMR/Ergo` (`model_type: "ergo"`) tensor naming implementation (`Track L207.B`).

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Canonical `Ergo` token embedding prefix (`"embed_tokens"`).
pub const PATTERN_ERGO_EMBED_TOKENS: &str = "embed_tokens";
/// Canonical `Ergo` final normalization weight (`"norm.weight"`).
pub const PATTERN_ERGO_FINAL_NORM: &str = "norm.weight";
/// Canonical `Ergo` language model output head prefix (`"lm_head"`).
pub const PATTERN_ERGO_LM_HEAD: &str = "lm_head";
/// Per-layer prefix (`"layers"`).
pub const PREFIX_ERGO_LAYERS: &str = "layers";

/// Global static instance of [`ErgoNamer`].
pub static ERGO_NAMER: ErgoNamer = ErgoNamer;

/// Tensor namer for `Amazon-FMR/Ergo` (`layers.{i}.*` layout with fused `wqkv`, fused `up`/`up_proj`,
/// learnable post-residual scales, and `moe_expert_output_rms_norm` scales).
#[derive(Debug, Clone, Copy, Default)]
pub struct ErgoNamer;

impl ErgoNamer {
    /// Pre-attention normalization weight: `layers.{layer}.attention_norm.weight`.
    #[must_use]
    pub fn attention_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.attention_norm.weight"
        ))
    }

    /// Post-attention sandwich norm weight: `layers.{layer}.post_attention_norm.weight`.
    #[must_use]
    pub fn post_attention_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.post_attention_norm.weight"
        ))
    }

    /// Post-attention learnable residual multiplier: `layers.{layer}.post_attention_residual.scale`.
    #[must_use]
    pub fn post_attention_residual_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.post_attention_residual.scale"
        ))
    }

    /// Pre-FFN normalization weight: `layers.{layer}.ffn_norm.weight`.
    #[must_use]
    pub fn ffn_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!("{PREFIX_ERGO_LAYERS}.{layer}.ffn_norm.weight"))
    }

    /// Post-FFN sandwich norm weight: `layers.{layer}.post_ffn_norm.weight`.
    #[must_use]
    pub fn post_ffn_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!("{PREFIX_ERGO_LAYERS}.{layer}.post_ffn_norm.weight"))
    }

    /// Post-FFN learnable residual multiplier: `layers.{layer}.post_ffn_residual.scale`.
    #[must_use]
    pub fn post_ffn_residual_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.post_ffn_residual.scale"
        ))
    }

    /// Fused QKV projection: `layers.{layer}.attention.wqkv.{part}`.
    #[must_use]
    pub fn wqkv_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.attention.wqkv.{}",
            part.as_str()
        ))
    }

    /// Output projection: `layers.{layer}.attention.wo.{part}`.
    #[must_use]
    pub fn wo_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.attention.wo.{}",
            part.as_str()
        ))
    }

    /// Per-head query norm: `layers.{layer}.attention.q_norm.weight`.
    #[must_use]
    pub fn q_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.attention.q_norm.weight"
        ))
    }

    /// Per-head key norm: `layers.{layer}.attention.k_norm.weight`.
    #[must_use]
    pub fn k_norm_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.attention.k_norm.weight"
        ))
    }

    /// Dense layer fused gate+up projection: `layers.{layer}.feed_forward.up.weight`.
    #[must_use]
    pub fn dense_fused_up_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.up.weight"
        ))
    }

    /// Dense layer down projection: `layers.{layer}.feed_forward.down.weight`.
    #[must_use]
    pub fn dense_down_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.down.weight"
        ))
    }

    /// MoE router kernel: `layers.{layer}.feed_forward.gate_kernel`.
    #[must_use]
    pub fn moe_gate_kernel_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.gate_kernel"
        ))
    }

    /// MoE router bias: `layers.{layer}.feed_forward.router_bias`.
    #[must_use]
    pub fn moe_router_bias_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.router_bias"
        ))
    }

    /// MoE stacked fused gate+up projection: `layers.{layer}.feed_forward.up_proj`.
    #[must_use]
    pub fn moe_up_proj_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!("{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.up_proj"))
    }

    /// MoE stacked fused gate+up `MXFP4` scale: `layers.{layer}.feed_forward.up_proj_scale`.
    #[must_use]
    pub fn moe_up_proj_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.up_proj_scale"
        ))
    }

    /// MoE stacked down projection: `layers.{layer}.feed_forward.down_proj`.
    #[must_use]
    pub fn moe_down_proj_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.down_proj"
        ))
    }

    /// MoE stacked down `MXFP4` scale: `layers.{layer}.feed_forward.down_proj_scale`.
    #[must_use]
    pub fn moe_down_proj_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.down_proj_scale"
        ))
    }

    /// Routed expert output `RMSNorm` scale: `layers.{layer}.feed_forward.expert_output_norm.scale`.
    #[must_use]
    pub fn expert_output_norm_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.expert_output_norm.scale"
        ))
    }

    /// Shared expert fused gate+up projection: `layers.{layer}.feed_forward.shared_up_proj`.
    #[must_use]
    pub fn shared_up_proj_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.shared_up_proj"
        ))
    }

    /// Shared expert down projection: `layers.{layer}.feed_forward.shared_down_proj`.
    #[must_use]
    pub fn shared_down_proj_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.shared_down_proj"
        ))
    }

    /// Shared expert output `RMSNorm` scale: `layers.{layer}.feed_forward.shared_expert_output_norm.scale`.
    #[must_use]
    pub fn shared_expert_output_norm_scale_name(&self, layer: usize) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_ERGO_LAYERS}.{layer}.feed_forward.shared_expert_output_norm.scale"
        ))
    }
}

impl TensorNamer for ErgoNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let p = part.as_str();
        let is_weight = part == WeightPart::Weight;
        match role {
            TensorRole::TokenEmbedding => {
                Some(TensorName::new(format!("{PATTERN_ERGO_EMBED_TOKENS}.{p}")))
            }
            TensorRole::FinalNorm => {
                is_weight.then(|| TensorName::new(PATTERN_ERGO_FINAL_NORM.to_owned()))
            }
            TensorRole::LmHead => Some(TensorName::new(format!("{PATTERN_ERGO_LM_HEAD}.{p}"))),
            TensorRole::LayerInputNorm(l) => is_weight.then(|| self.attention_norm_name(l)),
            TensorRole::LayerPostAttentionNorm(l) => is_weight.then(|| self.ffn_norm_name(l)),
            TensorRole::GqaQProj(l) | TensorRole::GqaKProj(l) | TensorRole::GqaVProj(l) => {
                Some(self.wqkv_name(l, part))
            }
            TensorRole::GqaOProj(l) => Some(self.wo_name(l, part)),
            TensorRole::DenseGateProj(l) | TensorRole::DenseUpProj(l) => Some(TensorName::new(
                format!("{PREFIX_ERGO_LAYERS}.{l}.feed_forward.up.{p}"),
            )),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "{PREFIX_ERGO_LAYERS}.{l}.feed_forward.down.{p}"
            ))),
            TensorRole::MoeRouterGate(l) => is_weight.then(|| self.moe_gate_kernel_name(l)),
            TensorRole::MoeExpertBias(l) => is_weight.then(|| self.moe_router_bias_name(l)),
            TensorRole::MoeSharedGateProj(l) | TensorRole::MoeSharedUpProj(l) => {
                is_weight.then(|| self.shared_up_proj_name(l))
            }
            TensorRole::MoeSharedDownProj(l) => is_weight.then(|| self.shared_down_proj_name(l)),
            TensorRole::MoeExpertsGateProj(l) | TensorRole::MoeExpertsUpProj(l) => match part {
                WeightPart::Weight => Some(self.moe_up_proj_name(l)),
                WeightPart::Scales => Some(self.moe_up_proj_scale_name(l)),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            TensorRole::MoeExpertsDownProj(l) => match part {
                WeightPart::Weight => Some(self.moe_down_proj_name(l)),
                WeightPart::Scales => Some(self.moe_down_proj_scale_name(l)),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            _ => None,
        }
    }
}
