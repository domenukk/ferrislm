//! Abstract tensor naming role and namer trait definitions.

use std::fmt;

/// Canonical semantic role of a model tensor across architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRole {
    /// Token word embeddings.
    TokenEmbedding,
    /// Language model output projection head.
    LmHead,
    /// Final root-mean-square normalization scale.
    FinalNorm,

    /// Pre-attention layer normalization for layer `idx`.
    LayerInputNorm(usize),
    /// Post-attention layer normalization for layer `idx`.
    LayerPostAttentionNorm(usize),

    /// KDA fused QKV projection for layer `idx`.
    KdaQkvProj(usize),
    /// KDA query projection for layer `idx`.
    KdaQProj(usize),
    /// KDA key projection for layer `idx`.
    KdaKProj(usize),
    /// KDA value projection for layer `idx`.
    KdaVProj(usize),
    /// KDA forget-gate projection for layer `idx`.
    KdaFProj(usize),
    /// KDA write-strength projection for layer `idx`.
    KdaBProj(usize),
    /// KDA output-gate projection for layer `idx`.
    KdaGProj(usize),
    /// KDA output projection for layer `idx`.
    KdaOProj(usize),
    /// KDA depthwise short convolution weights for layer `idx`.
    KdaConv1d(usize),
    /// KDA depthwise short convolution weights for Q in layer `idx`.
    KdaQConv(usize),
    /// KDA depthwise short convolution weights for K in layer `idx`.
    KdaKConv(usize),
    /// KDA depthwise short convolution weights for V in layer `idx`.
    KdaVConv(usize),
    /// KDA per-head log decay rates for layer `idx`.
    KdaALog(usize),
    /// KDA per-channel delta-t bias for layer `idx`.
    KdaDtBias(usize),
    /// KDA per-head output norm scale for layer `idx`.
    KdaONorm(usize),

    /// MLA query down-projection for layer `idx`.
    MlaQaProj(usize),
    /// MLA query latent norm scale for layer `idx`.
    MlaQaLayernorm(usize),
    /// MLA query up-projection for layer `idx`.
    MlaQbProj(usize),
    /// MLA key/value down-projection with MQA `RoPE` for layer `idx`.
    MlaKvAProj(usize),
    /// MLA key/value latent norm scale for layer `idx`.
    MlaKvALayernorm(usize),
    /// MLA key/value up-projection for layer `idx`.
    MlaKvBProj(usize),
    /// MLA head gate projection for layer `idx`.
    MlaGProj(usize),
    /// MLA output dense projection for layer `idx`.
    MlaDense(usize),

    /// GQA query projection for layer `idx`.
    GqaQProj(usize),
    /// GQA key projection for layer `idx`.
    GqaKProj(usize),
    /// GQA value projection for layer `idx`.
    GqaVProj(usize),
    /// GQA output projection for layer `idx`.
    GqaOProj(usize),

    /// Dense MLP gate projection for layer `idx`.
    DenseGateProj(usize),
    /// Dense MLP up projection for layer `idx`.
    DenseUpProj(usize),
    /// Dense MLP down projection for layer `idx`.
    DenseDownProj(usize),

    /// `MoE` router gating matrix for layer `idx`.
    MoeRouterGate(usize),
    /// `MoE` router expert selection bias for layer `idx`.
    MoeExpertBias(usize),

    /// `MoE` shared expert gate projection for layer `idx`.
    MoeSharedGateProj(usize),
    /// `MoE` shared expert up projection for layer `idx`.
    MoeSharedUpProj(usize),
    /// `MoE` shared expert down projection for layer `idx`.
    MoeSharedDownProj(usize),

    /// Stacked routed experts gate projections for layer `idx`.
    MoeExpertsGateProj(usize),
    /// Stacked routed experts up projections for layer `idx`.
    MoeExpertsUpProj(usize),
    /// Stacked routed experts down projections for layer `idx`.
    MoeExpertsDownProj(usize),

    /// Individual routed expert gate projection for layer `layer` and expert `expert`.
    MoeExpertGateProj {
        /// Layer index.
        layer: usize,
        /// Expert index.
        expert: usize,
    },
    /// Individual routed expert up projection for layer `layer` and expert `expert`.
    MoeExpertUpProj {
        /// Layer index.
        layer: usize,
        /// Expert index.
        expert: usize,
    },
    /// Individual routed expert down projection for layer `layer` and expert `expert`.
    MoeExpertDownProj {
        /// Layer index.
        layer: usize,
        /// Expert index.
        expert: usize,
    },

    /// Vision patch embedding projection weight.
    VisionPatchEmbed,
    /// Vision positional embedding.
    VisionPosEmbed,
    /// Vision pre-attention layer normalization for block `idx`.
    VisionLayerInputNorm(usize),
    /// Vision Q projection for block `idx`.
    VisionLayerQProj(usize),
    /// Vision K projection for block `idx`.
    VisionLayerKProj(usize),
    /// Vision V projection for block `idx`.
    VisionLayerVProj(usize),
    /// Vision fused QKV projection for block `idx`.
    VisionLayerQkvProj(usize),
    /// Vision attention output projection for block `idx`.
    VisionLayerOProj(usize),
    /// Vision post-attention layer normalization for block `idx`.
    VisionLayerPostAttentionNorm(usize),
    /// Vision MLP gate projection for block `idx`.
    VisionLayerMlpGateProj(usize),
    /// Vision MLP up projection for block `idx`.
    VisionLayerMlpUpProj(usize),
    /// Vision MLP down projection for block `idx`.
    VisionLayerMlpDownProj(usize),
    /// Vision MLP first dense layer (`fc1`) for block `idx`.
    VisionLayerMlpFc1(usize),
    /// Vision MLP second dense layer (`fc2`) for block `idx`.
    VisionLayerMlpFc2(usize),
    /// Vision final/post normalization.
    VisionFinalNorm,
    /// Vision spatial merger layer norm (`ln_q`).
    VisionMergerNorm,
    /// Vision spatial merger MLP dense layer 0 (`merger.mlp.0`).
    VisionMergerMlp0,
    /// Vision spatial merger MLP dense layer 2 (`merger.mlp.2`).
    VisionMergerMlp2,
    /// Vision spatial merger linear projection.
    VisionMergerProj,

    /// Cross-encoder sequence classification head (`classifier.weight`, `classifier.bias`, `L137.G.1`).
    ClassifierHead,
    /// Encoder pre-classifier dense pooler (`pooler.dense.weight`, `pooler.dense.bias`, `L137.G.1`).
    PoolerDense,
    /// `BitNet` attention activation sub-normalization (`attn_sub_norm.weight`, `L137.G.1`).
    BitNetAttnSubNorm(usize),
    /// `BitNet` feed-forward activation sub-normalization (`ffn_sub_norm.weight`, `L137.G.1`).
    BitNetFfnSubNorm(usize),
}

pub use flm_common::WeightPart;

/// Strongly-typed tensor name in checkpoint format.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorName(pub String);

impl TensorName {
    /// Create a new `TensorName`.
    #[must_use]
    pub const fn new(name: String) -> Self {
        Self(name)
    }

    /// View as string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TensorName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TensorName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<String> for TensorName {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for TensorName {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// Trait for architecture-specific tensor name derivation.
pub trait TensorNamer: Send + Sync + fmt::Debug {
    /// Resolves the checkpoint tensor name for a given role and weight part.
    ///
    /// Returns `None` if the role or part is not applicable for this architecture.
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName>;

    /// Resolves the canonical GGUF tensor name for a given role and weight part (`L144.A.1`, `L144.C.2`).
    ///
    /// Returns `None` if the role or part is not applicable for this architecture.
    fn gguf_name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        default_gguf_tensor_name(role, part)
    }
}

/// Resolves standard GGUF tensor names for common architectures (`L144.A.1`, `L144.C.2`).
#[must_use]
pub fn default_gguf_tensor_name(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    let suffix = match part {
        WeightPart::Weight => "weight",
        WeightPart::Biases => "bias",
        WeightPart::Scales | WeightPart::GIdx => return None,
    };
    match role {
        TensorRole::TokenEmbedding => Some(TensorName::new(format!("token_embd.{suffix}"))),
        TensorRole::FinalNorm => Some(TensorName::new(format!("output_norm.{suffix}"))),
        TensorRole::LmHead => Some(TensorName::new(format!("output.{suffix}"))),
        TensorRole::LayerInputNorm(l) => {
            Some(TensorName::new(format!("blk.{l}.attn_norm.{suffix}")))
        }
        TensorRole::LayerPostAttentionNorm(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_norm.{suffix}")))
        }
        TensorRole::GqaQProj(l) => Some(TensorName::new(format!("blk.{l}.attn_q.{suffix}"))),
        TensorRole::GqaKProj(l) => Some(TensorName::new(format!("blk.{l}.attn_k.{suffix}"))),
        TensorRole::GqaVProj(l) => Some(TensorName::new(format!("blk.{l}.attn_v.{suffix}"))),
        TensorRole::GqaOProj(l) | TensorRole::MlaDense(l) => {
            Some(TensorName::new(format!("blk.{l}.attn_output.{suffix}")))
        }
        TensorRole::DenseGateProj(l) => Some(TensorName::new(format!("blk.{l}.ffn_gate.{suffix}"))),
        TensorRole::DenseUpProj(l) => Some(TensorName::new(format!("blk.{l}.ffn_up.{suffix}"))),
        TensorRole::DenseDownProj(l) => Some(TensorName::new(format!("blk.{l}.ffn_down.{suffix}"))),
        TensorRole::MoeRouterGate(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_gate_inp.{suffix}")))
        }
        TensorRole::MoeExpertsGateProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_gate_exps.{suffix}")))
        }
        TensorRole::MoeExpertsUpProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_up_exps.{suffix}")))
        }
        TensorRole::MoeExpertsDownProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_down_exps.{suffix}")))
        }
        TensorRole::MoeSharedGateProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_gate_shexp.{suffix}")))
        }
        TensorRole::MoeSharedUpProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_up_shexp.{suffix}")))
        }
        TensorRole::MoeSharedDownProj(l) => {
            Some(TensorName::new(format!("blk.{l}.ffn_down_shexp.{suffix}")))
        }
        TensorRole::MlaQaProj(l) => Some(TensorName::new(format!("blk.{l}.attn_q_a.{suffix}"))),
        TensorRole::MlaQaLayernorm(l) => {
            Some(TensorName::new(format!("blk.{l}.attn_q_a_norm.weight")))
        }
        TensorRole::MlaQbProj(l) => Some(TensorName::new(format!("blk.{l}.attn_q_b.{suffix}"))),
        TensorRole::MlaKvAProj(l) => {
            Some(TensorName::new(format!("blk.{l}.attn_kv_a_mqa.{suffix}")))
        }
        TensorRole::MlaKvALayernorm(l) => {
            Some(TensorName::new(format!("blk.{l}.attn_kv_a_norm.weight")))
        }
        TensorRole::MlaKvBProj(l) => Some(TensorName::new(format!("blk.{l}.attn_kv_b.{suffix}"))),
        TensorRole::KdaQkvProj(l) => Some(TensorName::new(format!("blk.{l}.ssm_qkv.{suffix}"))),
        TensorRole::KdaOProj(l) => Some(TensorName::new(format!("blk.{l}.ssm_out.{suffix}"))),
        TensorRole::VisionPatchEmbed => Some(TensorName::new(format!("v.patch_embd.{suffix}"))),
        TensorRole::VisionPosEmbed => Some(TensorName::new(format!("v.position_embd.{suffix}"))),
        TensorRole::VisionFinalNorm => Some(TensorName::new(format!("v.output_norm.{suffix}"))),
        _ => None,
    }
}
