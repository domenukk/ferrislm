//! Configuration parameters for vision tower architecture and spatial merging.

use flm_ops::kernels::pixel_unshuffle::PixelUnshuffleReduce;

/// Activation function variant used in vision MLP blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionActFn {
    /// GELU with erf approximation.
    #[default]
    GeluErf,
    /// GELU with tanh approximation.
    GeluTanh,
    /// SwiGLU gating activation (`silu(gate) * up`).
    Swiglu,
    /// `SiLU` activation.
    Silu,
}

/// Architectural configuration for multimodal vision tower models (`ViT`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConfig {
    /// Spatial patch dimension $P$ (e.g. 14 for 14x14 patches).
    pub patch_size: usize,
    /// Spatial merge factor $M$ (e.g. 2 for 2x2 unshuffle merge).
    pub spatial_merge_size: usize,
    /// Temporal frame patch size $T$ (e.g. 1 for static images).
    pub temporal_patch_size: usize,
    /// Number of input color channels (3 for RGB).
    pub in_channels: usize,
    /// Hidden dimension $D$ of the vision encoder (e.g. 1152).
    pub hidden_size: usize,
    /// Intermediate dimension of the vision feedforward network (e.g. 4304).
    pub intermediate_size: usize,
    /// Number of transformer blocks in the vision encoder.
    pub num_hidden_layers: usize,
    /// Number of attention heads in the vision encoder.
    pub num_attention_heads: usize,
    /// Dimension per attention head.
    pub head_dim: usize,
    /// Optional window attention block size for local attention (e.g. Some(14)).
    pub window_size: Option<usize>,
    /// Activation function used in the MLP.
    pub act_fn: VisionActFn,
    /// Spatial merger reduction mode (None for pixel unshuffle concat, Mean for avg-pool).
    pub merger_reduce: PixelUnshuffleReduce,
    /// Output projection dimension matching the text model's hidden dimension.
    pub out_hidden_size: usize,
}

impl VisionConfig {
    /// Patch input dimension: $C \times T \times P \times P$.
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        self.in_channels
            .saturating_mul(self.temporal_patch_size)
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// Merged feature dimension before the merger projection.
    #[must_use]
    pub const fn merged_in_features(&self) -> usize {
        self.merger_reduce
            .output_dim(self.hidden_size, self.spatial_merge_size)
    }

    /// Creates a standard compact vision configuration for testing and fixtures.
    #[must_use]
    pub const fn test_fixture() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 16,
            window_size: None,
            act_fn: VisionActFn::GeluErf,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 32,
        }
    }

    /// Standard configuration for Qwen2.5-VL `ViT` encoder.
    #[must_use]
    pub const fn qwen2_5_vl() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: Some(14),
            act_fn: VisionActFn::Swiglu,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 1536,
        }
    }

    /// Standard configuration for Gemma-3 `SigLIP` vision tower.
    #[must_use]
    pub const fn gemma3_siglip() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: None,
            act_fn: VisionActFn::GeluErf,
            merger_reduce: PixelUnshuffleReduce::Mean,
            out_hidden_size: 2048,
        }
    }

    /// Standard configuration for `Inkling-2-Mini` (`inkling2_vision`) tower.
    #[must_use]
    pub const fn inkling2_vision() -> Self {
        Self {
            patch_size: 20,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            head_dim: 64,
            window_size: None,
            act_fn: VisionActFn::GeluErf,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 2304,
        }
    }

    /// Standard configuration for `Qwen4-MoE` (`qwen4_moe_vision`) tower.
    #[must_use]
    pub const fn qwen4_moe_vision() -> Self {
        Self {
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: None,
            act_fn: VisionActFn::GeluTanh,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 2048,
        }
    }

    /// Standard configuration for `Gemma-4-Unified` (`gemma4_unified_vision`) tower.
    #[must_use]
    pub const fn gemma4_unified_vision() -> Self {
        Self {
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: None,
            act_fn: VisionActFn::GeluTanh,
            merger_reduce: PixelUnshuffleReduce::Mean,
            out_hidden_size: 2560,
        }
    }

    /// Standard configuration for `Granite-Docling` (`granite_docling_vision`) tower.
    #[must_use]
    pub const fn granite_docling_vision() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: None,
            act_fn: VisionActFn::GeluTanh,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 2048,
        }
    }

    /// Standard configuration for `LFM3-VL` (`lfm3_vl_vision`) hybrid conv+attention tower.
    #[must_use]
    pub const fn lfm3_vl_vision() -> Self {
        Self {
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            head_dim: 72,
            window_size: None,
            act_fn: VisionActFn::Silu,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: 2048,
        }
    }
}
