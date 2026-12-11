//! Closed `Op` enum and strongly-typed identifiers for the `flm-train` autograd tape (`docs/design/training_and_quant.md` §4.2).

use std::fmt;

use flm_common::{DType, LayerIdx};
use serde::{Deserialize, Serialize};

/// Strongly-typed identifier referencing an auxiliary tensor or statistics vector in [`crate::SavedTensors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SavedTensorId(pub usize);

impl SavedTensorId {
    /// Construct a new saved tensor identifier.
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Return the zero-based index into the saved tensor table.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Strongly-typed reference to a trainable `LoRA` adapter attached to a frozen 4-bit linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoraRef {
    /// Decoder layer index owning the projection.
    pub layer_idx: LayerIdx,
    /// Global adapter index within the trainer's adapter parameter table.
    pub adapter_idx: usize,
    /// Bottleneck rank ($r$).
    pub rank: usize,
    /// Adapter scaling factor ($\alpha / r$).
    pub scale: f32,
}

impl LoraRef {
    /// Create a new [`LoraRef`].
    #[must_use]
    pub const fn new(layer_idx: LayerIdx, adapter_idx: usize, rank: usize, scale: f32) -> Self {
        Self {
            layer_idx,
            adapter_idx,
            rank,
            scale,
        }
    }
}

/// Closed enumeration of every forward/backward operation recorded on the [`crate::Tape`] (`docs/design/training_and_quant.md` §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Op {
    /// Frozen 4-bit affine projection with an optional attached trainable [`LoraRef`].
    Linear4Bit {
        /// Optional trainable `LoRA` delta attached to this projection.
        lora: Option<LoraRef>,
    },
    /// Standalone `LoRA` delta $y \mathrel{+}= s \cdot B(A(x))$.
    LoraDelta {
        /// Reference to the trainable `LoRA` adapter.
        lora: LoraRef,
    },
    /// Standard root-mean-square layer normalization (`RMSNorm`).
    RmsNorm {
        /// Layer index (`LayerIdx(usize::MAX)` for final norm).
        layer_idx: LayerIdx,
        /// Numerical stability epsilon.
        eps: f32,
    },
    /// Gated `RMSNorm` (`SiLU` or sigmoid gate).
    RmsNormGated {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Numerical stability epsilon.
        eps: f32,
    },
    /// Parameter-free `L2` normalization (`KDA` Q/K normalization).
    L2Norm {
        /// Numerical stability epsilon.
        eps: f32,
    },
    /// Standard 1D Rotary Position Embedding (`RoPE`).
    Rope {
        /// Number of rotated dimensions per head.
        rotary_dim: usize,
        /// Rotary base period `theta`.
        theta: f32,
    },
    /// Multimodal 3D Rotary Position Embedding (`M-RoPE`).
    MRope {
        /// Number of rotated dimensions per head.
        rotary_dim: usize,
        /// Rotary base period `theta`.
        theta: f32,
    },
    /// Fused `SwiGLU` activation (`silu(gate) * up`).
    SwiGlu {
        /// Intermediate dimension.
        intermediate_size: usize,
    },
    /// Elementwise `SiLU` activation (`x * sigmoid(x)`).
    Silu,
    /// Elementwise `GELU` activation.
    Gelu,
    /// GQA Q-projection + sigmoid gate split (`q_proj_and_gate` `[hidden, 2 * q_dim]`).
    GqaQGate {
        /// Query projection dimension (`q_dim`).
        q_dim: usize,
    },
    /// Fused `KDA` decay/step gate computation (`alpha_t`, `beta_t`).
    FusedKdaGate {
        /// Number of recurrent heads.
        num_heads: usize,
    },
    /// Grouped-Query Attention (`GQA`) causal scaled dot-product attention.
    AttentionGqa {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of key/value heads.
        num_kv_heads: usize,
        /// Head dimension.
        head_dim: usize,
    },
    /// Multi-Head Latent Attention (`MLA`) operating in compressed latent space.
    AttentionMla {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Number of attention heads.
        num_heads: usize,
        /// Compressed KV latent rank.
        kv_lora_rank: usize,
        /// Value head dimension.
        v_head_dim: usize,
    },
    /// `KDA` recurrent chunk scan over state `S_t`.
    KdaRecurrentChunk {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Number of heads.
        num_heads: usize,
        /// Head dimension.
        head_dim: usize,
    },
    /// Depthwise causal short 1D convolution (`ShortConv1d`).
    ShortConv1d {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Convolution kernel width.
        kernel_size: usize,
    },
    /// `MoE` top-$k$ router softmax/sigmoid selection (straight-through backward, experts frozen).
    RouterTopK {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Total routed experts.
        num_experts: usize,
        /// Active experts per token.
        top_k: usize,
    },
    /// `MoE` gather-execute-combine across frozen routed experts.
    MoeGatherCombine {
        /// Layer index.
        layer_idx: LayerIdx,
        /// Active experts per token.
        top_k: usize,
    },
    /// Token embedding lookup.
    Embedding {
        /// Vocabulary size.
        vocab_size: usize,
        /// Hidden state dimension.
        hidden_size: usize,
    },
    /// Residual stream addition ($h \mathrel{+}= \Delta h$).
    ResidualAdd {
        /// Layer index.
        layer_idx: LayerIdx,
    },
    /// Precision cast operation (`f32` / `bf16` / `f16`).
    Cast {
        /// Target element dtype.
        target_dtype: DType,
    },
    /// Chunked cross-entropy loss fused with `lm_head` and softmax backward.
    ChunkedCrossEntropy {
        /// Vocabulary size.
        vocab_size: usize,
        /// Optional masked target token ID (`ignore_index`).
        ignore_index: Option<u32>,
    },
    /// Sparse top-$k$ Kullback-Leibler divergence against teacher logits (`Distill`).
    KlToTeacher {
        /// Number of top teacher logits retained per position.
        top_k: usize,
        /// Distillation temperature.
        temperature: f32,
    },
}

impl Op {
    /// Static canonical name of this tape operation (`AGENTS.md` §8 zero-allocation formatting).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Linear4Bit { .. } => "Linear4Bit",
            Self::LoraDelta { .. } => "LoraDelta",
            Self::RmsNorm { .. } => "RmsNorm",
            Self::RmsNormGated { .. } => "RmsNormGated",
            Self::L2Norm { .. } => "L2Norm",
            Self::Rope { .. } => "Rope",
            Self::MRope { .. } => "MRope",
            Self::SwiGlu { .. } => "SwiGlu",
            Self::Silu => "Silu",
            Self::Gelu => "Gelu",
            Self::GqaQGate { .. } => "GqaQGate",
            Self::FusedKdaGate { .. } => "FusedKdaGate",
            Self::AttentionGqa { .. } => "AttentionGqa",
            Self::AttentionMla { .. } => "AttentionMla",
            Self::KdaRecurrentChunk { .. } => "KdaRecurrentChunk",
            Self::ShortConv1d { .. } => "ShortConv1d",
            Self::RouterTopK { .. } => "RouterTopK",
            Self::MoeGatherCombine { .. } => "MoeGatherCombine",
            Self::Embedding { .. } => "Embedding",
            Self::ResidualAdd { .. } => "ResidualAdd",
            Self::Cast { .. } => "Cast",
            Self::ChunkedCrossEntropy { .. } => "ChunkedCrossEntropy",
            Self::KlToTeacher { .. } => "KlToTeacher",
        }
    }

    /// Return the layer index associated with this operation, if any.
    #[must_use]
    pub const fn layer_idx(&self) -> Option<LayerIdx> {
        match *self {
            Self::Linear4Bit {
                lora: Some(lora_ref),
            }
            | Self::LoraDelta { lora: lora_ref } => Some(lora_ref.layer_idx),
            Self::RmsNorm { layer_idx, .. }
            | Self::RmsNormGated { layer_idx, .. }
            | Self::AttentionGqa { layer_idx, .. }
            | Self::AttentionMla { layer_idx, .. }
            | Self::KdaRecurrentChunk { layer_idx, .. }
            | Self::ShortConv1d { layer_idx, .. }
            | Self::RouterTopK { layer_idx, .. }
            | Self::MoeGatherCombine { layer_idx, .. }
            | Self::ResidualAdd { layer_idx } => Some(layer_idx),
            Self::Linear4Bit { lora: None }
            | Self::L2Norm { .. }
            | Self::Rope { .. }
            | Self::MRope { .. }
            | Self::SwiGlu { .. }
            | Self::Silu
            | Self::Gelu
            | Self::GqaQGate { .. }
            | Self::FusedKdaGate { .. }
            | Self::Embedding { .. }
            | Self::Cast { .. }
            | Self::ChunkedCrossEntropy { .. }
            | Self::KlToTeacher { .. } => None,
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
