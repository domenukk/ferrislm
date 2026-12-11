//! Diagnostics, quantization scheme tags, and extent descriptors for graph weights.

use std::fmt;

use flm_common::LayerIdx;

use crate::{
    constants::NIBBLES_PER_U32,
    modules::linear::{QuantLinear, RepackedTiles},
};

const LABEL_LAYER_PREFIX: &str = "layer";
const LABEL_TENSOR_WORD: &str = "tensor ";
const ERR_EMPTY_DATA: &str = "required by the GPU decode graph but holds no data";
const ERR_EXPECTED_WORD: &str = "expected";
const ERR_ELEMENTS_GOT: &str = "elements, got";
const ERR_UPLOADING_WORD: &str = "uploading";
const ERR_BYTES_FAILED: &str = "bytes to the device failed";
const ERR_AFFINE4_GROUP_MISMATCH: &str = "quantisation group size";
const ERR_AFFINE4_COMPILED_FOR: &str = "but the 4-bit kernels are compiled for";
const ERR_AFFINE8_GROUP_UNSUPPORTED: &str =
    "Affine8 group size must be one of {4, 8, 16, 32, 64}, got";
const ERR_AFFINE_BITS_GROUP_UNSUPPORTED: &str =
    "AffineBits group_size fails bitstream alignment (group_size * bits) % 32 == 0, got";
const ERR_IN_FEATURES_MULTIPLE: &str = "in_features";
const ERR_NOT_MULTIPLE_OF_BOTH: &str = "is not a multiple of both";
const SUPPORTED_AFFINE8_GROUPS: [usize; 5] = [4, 8, 16, 32, 64];

/// On-device quantization encoding carried by a [`super::DeviceQuantWeights`] buffer (`L172.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantSchemeTag {
    /// 4-bit affine nibbles (`8` codes per `u32`, `group_size = 64`).
    Affine4,
    /// Lossless 8-bit affine bytes (`4` codes per `u32`, `group_size` in `{4, 8, 16, 32, 64}`).
    Affine8 {
        /// Number of elements sharing one `(scale, bias)` pair.
        group_size: usize,
    },
    /// Native MLX `2`/`3`/`5`/`6`-bit continuous bitstream with exact `BF16` or `F16` packed scales/biases.
    AffineBits {
        /// Sub-byte quantization bit width (`2`, `3`, `5`, or `6`).
        bits: flm_quant::AffineSubByteBits,
        /// Number of elements sharing one `(scale, bias)` pair.
        group_size: usize,
        /// `true` when packed `u16` scales/biases carry `BF16` bits; `false` for IEEE-754 `F16`.
        scales_bf16: bool,
    },
    /// Native 256-weight GGUF K-quant / `IQ4_XS` super-block layout (`Q6K`..`Q2K`, `Iq4Xs`).
    Kquant {
        /// Active 256-weight super-block scheme.
        scheme: flm_common::WeightScheme,
    },
    /// Native compact `4.25 bpw` OCP `MXFP4` (`E2M1` 4-bit weights + 4-byte-aligned `E8M0` scales).
    Mxfp4,
}

/// Identifies which tensor of the architecture a diagnostic is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TensorRole {
    /// Pre-attention `RMSNorm` scale.
    InputLayernorm,
    /// Post-self-attention `RMSNorm` scale (before attention residual add, `GigaChat4` sandwich norm).
    PostSelfAttnLayernorm,
    /// Post-attention `RMSNorm` scale.
    PostAttentionLayernorm,
    /// Post-feedforward `RMSNorm` scale (before MLP residual add, `GigaChat4` sandwich norm).
    PostFeedforwardLayernorm,
    /// Final `RMSNorm` scale before the LM head.
    FinalNorm,
    /// Language-model head projection.
    LmHead,
    /// Token embedding matrix (`model.word_embeddings`).
    WordEmbeddings,
    /// MLA query down-projection.
    MlaQaProj,
    /// MLA query `LoRA` `RMSNorm` scale.
    MlaQaLayernorm,
    /// MLA query up-projection.
    MlaQbProj,
    /// MLA key/value down-projection with MQA rope tail.
    MlaKvAProj,
    /// MLA key/value latent `RMSNorm` scale.
    MlaKvALayernorm,
    /// MLA key/value up-projection, dequantised for `mla.wgsl`.
    MlaKvBProj,
    /// MLA head gate projection.
    MlaGProj,
    /// MLA output dense projection.
    MlaDense,
    /// GQA query projection.
    GqaQProj,
    /// GQA gate projection.
    GqaGProj,
    /// GQA key projection.
    GqaKProj,
    /// GQA value projection.
    GqaVProj,
    /// GQA output projection.
    GqaOProj,
    /// GQA output projection additive bias.
    GqaOBias,
    /// GQA per-head learned attention sink logits.
    GqaAttnSinks,
    /// GQA query norm scale.
    GqaQNorm,
    /// GQA key norm scale.
    GqaKNorm,
    /// KDA query projection.
    KdaQProj,
    /// KDA key projection.
    KdaKProj,
    /// KDA value projection.
    KdaVProj,
    /// KDA forget-gate projection.
    KdaFProj,
    /// KDA write-strength projection.
    KdaBProj,
    /// KDA output-gate projection.
    KdaGProj,
    /// KDA output projection.
    KdaOProj,
    /// KDA depthwise short convolution weights for Q.
    KdaQConvWeight,
    /// KDA depthwise short convolution weights for K.
    KdaKConvWeight,
    /// KDA depthwise short convolution weights for V.
    KdaVConvWeight,
    /// KDA per-head log decay rates.
    KdaALog,
    /// KDA per-channel delta-t bias.
    KdaDtBias,
    /// KDA per-head output `RMSNorm` scale.
    KdaONorm,
    /// Dense MLP gate projection.
    DenseGateProj,
    /// Dense MLP up projection.
    DenseUpProj,
    /// Dense MLP down projection.
    DenseDownProj,
    /// `MoE` router gate matrix.
    MoeRouterGate,
    /// `MoE` router additive linear bias (`gpt-oss` `ffn_gate_inp.bias`), added before top-k & softmax.
    MoeRouterBias,
    /// `MoE` router per-expert selection bias.
    MoeExpertBias,
    /// `MoE` shared-expert sigmoid gate vector.
    MoeSharedExpertGate,
    /// `MoE` shared-expert gate projection.
    MoeSharedGateProj,
    /// `MoE` shared-expert up projection.
    MoeSharedUpProj,
    /// `MoE` shared-expert down projection.
    MoeSharedDownProj,
    /// Stacked routed-expert gate projections.
    MoeExpertsGateProj,
    /// Stacked routed-expert up projections.
    MoeExpertsUpProj,
    /// Stacked routed-expert down projections.
    MoeExpertsDownProj,
    /// Stacked per-expert additive gate biases (`[num_experts, moe_intermediate_size]`).
    MoeExpertsGateBias,
    /// Stacked per-expert additive up biases (`[num_experts, moe_intermediate_size]`).
    MoeExpertsUpBias,
    /// Stacked per-expert additive down biases (`[num_experts, hidden_size]`).
    MoeExpertsDownBias,
}

impl TensorRole {
    /// Canonical name of this tensor role, as used by the weight map.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputLayernorm => "input_layernorm.weight",
            Self::PostSelfAttnLayernorm => "post_self_attn_layernorm.weight",
            Self::PostAttentionLayernorm => "post_attention_layernorm.weight",
            Self::PostFeedforwardLayernorm => "post_feedforward_layernorm.weight",
            Self::FinalNorm => "model.norm.weight",
            Self::LmHead => "lm_head",
            Self::WordEmbeddings => "model.word_embeddings",
            Self::MlaQaProj => "self_attn.q_a_proj",
            Self::MlaQaLayernorm => "self_attn.q_a_layernorm.weight",
            Self::MlaQbProj => "self_attn.q_b_proj",
            Self::MlaKvAProj => "self_attn.kv_a_proj_with_mqa",
            Self::MlaKvALayernorm => "self_attn.kv_a_layernorm.weight",
            Self::MlaKvBProj => "self_attn.kv_b_proj",
            Self::MlaGProj | Self::GqaGProj => "self_attn.g_proj",
            Self::MlaDense => "self_attn.dense",
            Self::GqaQProj => "self_attn.q_proj",
            Self::GqaKProj => "self_attn.k_proj",
            Self::GqaVProj => "self_attn.v_proj",
            Self::GqaOProj => "self_attn.o_proj",
            Self::GqaOBias => "self_attn.o_proj.bias",
            Self::GqaAttnSinks => "self_attn.sinks",
            Self::GqaQNorm => "self_attn.q_norm.weight",
            Self::GqaKNorm => "self_attn.k_norm.weight",
            Self::KdaQProj => "linear_attn.q_proj",
            Self::KdaKProj => "linear_attn.k_proj",
            Self::KdaVProj => "linear_attn.v_proj",
            Self::KdaFProj => "linear_attn.f_proj",
            Self::KdaBProj => "linear_attn.b_proj",
            Self::KdaGProj => "linear_attn.g_proj",
            Self::KdaOProj => "linear_attn.o_proj",
            Self::KdaQConvWeight => "linear_attn.q_conv1d.weight",
            Self::KdaKConvWeight => "linear_attn.k_conv1d.weight",
            Self::KdaVConvWeight => "linear_attn.v_conv1d.weight",
            Self::KdaALog => "linear_attn.A_log",
            Self::KdaDtBias => "linear_attn.dt_bias",
            Self::KdaONorm => "linear_attn.o_norm.weight",
            Self::DenseGateProj => "mlp.gate_proj",
            Self::DenseUpProj => "mlp.up_proj",
            Self::DenseDownProj => "mlp.down_proj",
            Self::MoeRouterGate => "mlp.gate.weight",
            Self::MoeRouterBias => "mlp.gate.bias",
            Self::MoeExpertBias => "mlp.gate.expert_bias",
            Self::MoeSharedExpertGate => "mlp.shared_expert_gate.weight",
            Self::MoeSharedGateProj => "mlp.shared_experts.gate_proj",
            Self::MoeSharedUpProj => "mlp.shared_experts.up_proj",
            Self::MoeSharedDownProj => "mlp.shared_experts.down_proj",
            Self::MoeExpertsGateProj => "mlp.experts.gate_proj",
            Self::MoeExpertsUpProj => "mlp.experts.up_proj",
            Self::MoeExpertsDownProj => "mlp.experts.down_proj",
            Self::MoeExpertsGateBias => "mlp.experts.gate_proj.bias",
            Self::MoeExpertsUpBias => "mlp.experts.up_proj.bias",
            Self::MoeExpertsDownBias => "mlp.experts.down_proj.bias",
        }
    }
}

/// A tensor role together with the layer it belongs to, for error context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightRef {
    /// Owning layer, or `None` for model-level tensors (`model.norm`, `lm_head`).
    pub layer: Option<LayerIdx>,
    /// Which tensor of that layer.
    pub role: TensorRole,
}

impl WeightRef {
    /// Reference to a tensor owned by a specific decoder layer.
    #[must_use]
    pub const fn layer(layer: LayerIdx, role: TensorRole) -> Self {
        Self {
            layer: Some(layer),
            role,
        }
    }

    /// Reference to a model-level tensor that belongs to no single layer.
    #[must_use]
    pub const fn model(role: TensorRole) -> Self {
        Self { layer: None, role }
    }
}

impl fmt::Display for WeightRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(idx) = self.layer {
            write!(
                f,
                "{LABEL_LAYER_PREFIX} {} {LABEL_TENSOR_WORD}{}",
                idx.get(),
                self.role.as_str()
            )
        } else {
            f.write_str(LABEL_TENSOR_WORD)?;
            f.write_str(self.role.as_str())
        }
    }
}

pub(super) fn empty_weight(what: WeightRef) -> flm_common::Error {
    flm_common::Error::Tensor(format!("{what}: {ERR_EMPTY_DATA}"))
}

pub(super) fn length_mismatch(what: WeightRef, expected: usize, got: usize) -> flm_common::Error {
    flm_common::Error::Tensor(format!(
        "{what}: {ERR_EXPECTED_WORD} {expected} {ERR_ELEMENTS_GOT} {got}"
    ))
}

pub(super) fn upload_failed(
    what: WeightRef,
    bytes: usize,
    err: &gpu_compute::DeviceError,
) -> flm_common::Error {
    flm_common::Error::Compute(format!(
        "{what}: {ERR_UPLOADING_WORD} {bytes} {ERR_BYTES_FAILED}: {err}"
    ))
}

pub(super) fn unsupported(what: WeightRef, detail: &str) -> flm_common::Error {
    flm_common::Error::Config(format!("{what}: {detail}"))
}

/// Shape of one affine-quantised matrix (`Affine4` or lossless `Affine8`).
#[derive(Debug, Clone, Copy)]
pub(super) struct QuantExtent {
    /// Packed weight `u32` words.
    pub(super) words: usize,
    /// Scale/bias entries (`out_features * in_features / group_size`).
    pub(super) groups: usize,
    /// Active quantization scheme tag.
    pub(super) scheme: QuantSchemeTag,
}

impl QuantExtent {
    /// Derive the expected buffer extents of `linear`, rejecting shapes the kernels cannot read.
    pub(super) fn of(linear: &QuantLinear, what: WeightRef) -> flm_common::Result<Self> {
        if let Some(RepackedTiles::Mxfp4(_)) = linear.repacked_tile_4x8() {
            let group_size = flm_quant::MXFP4_GROUP_SIZE;
            if !linear.in_features.is_multiple_of(group_size) {
                return Err(unsupported(
                    what,
                    &format!(
                        "{ERR_IN_FEATURES_MULTIPLE} {} must be a multiple of {group_size} for MXFP4",
                        linear.in_features
                    ),
                ));
            }
            let words = linear
                .out_features
                .saturating_mul(linear.in_features.div_euclid(NIBBLES_PER_U32));
            let groups = flm_ops::kernels::moe_mxfp4::mxfp4_expert_scale_stride_words(
                linear.out_features,
                linear.in_features,
            );
            return Ok(Self {
                words,
                groups,
                scheme: QuantSchemeTag::Mxfp4,
            });
        }
        if let Some(RepackedTiles::Kquant(mat)) = linear.repacked_tile_4x8() {
            let words = flm_ops::kernels::qmv_kquant::kquant_weight_words(
                mat.scheme,
                linear.out_features,
                linear.in_features,
            )?;
            return Ok(Self {
                words,
                groups: 1,
                scheme: QuantSchemeTag::Kquant { scheme: mat.scheme },
            });
        }
        if let Some(RepackedTiles::AffineBits(mat)) = linear.repacked_tile_4x8() {
            let gs = mat.group_size;
            if flm_quant::affine_bits_words_per_group(gs, mat.bits).is_none() {
                return Err(unsupported(
                    what,
                    &format!("{ERR_AFFINE_BITS_GROUP_UNSUPPORTED} {gs}"),
                ));
            }
            let Some(row_words) =
                flm_quant::packed_affine_bits_row_words(linear.in_features, mat.bits)
            else {
                return Err(unsupported(
                    what,
                    &format!(
                        "{ERR_IN_FEATURES_MULTIPLE} {} invalid for {}-bit affine bitstream",
                        linear.in_features,
                        mat.bits.bits()
                    ),
                ));
            };
            let row_groups = flm_quant::num_groups(linear.in_features, gs)
                .map_err(|err| unsupported(what, &err.to_string()))?;
            let words = linear.out_features.saturating_mul(row_words);
            let groups = linear.out_features.saturating_mul(row_groups);
            return Ok(Self {
                words,
                groups,
                scheme: QuantSchemeTag::AffineBits {
                    bits: mat.bits,
                    group_size: gs,
                    scales_bf16: mat.scales_are_bf16,
                },
            });
        }
        if matches!(
            linear.repacked_tile_4x8(),
            Some(RepackedTiles::BonsaiTernary(_))
        ) {
            return Err(unsupported(
                what,
                "BonsaiTernary weights use compact runtime dispatch instead of GraphWeights upload",
            ));
        }
        if let Some(RepackedTiles::Affine8(mat)) = linear.repacked_tile_4x8() {
            let gs = mat.group_size;
            if !SUPPORTED_AFFINE8_GROUPS.contains(&gs) {
                return Err(unsupported(
                    what,
                    &format!("{ERR_AFFINE8_GROUP_UNSUPPORTED} {gs}"),
                ));
            }
            let bytes_per_word = flm_quant::BYTES_PER_U32;
            if !linear.in_features.is_multiple_of(bytes_per_word)
                || !linear.in_features.is_multiple_of(gs)
            {
                return Err(unsupported(
                    what,
                    &format!(
                        "{ERR_IN_FEATURES_MULTIPLE} {} {ERR_NOT_MULTIPLE_OF_BOTH} {bytes_per_word} and {gs}",
                        linear.in_features
                    ),
                ));
            }
            let words = linear
                .out_features
                .saturating_mul(linear.in_features.div_euclid(bytes_per_word));
            let groups = linear
                .out_features
                .saturating_mul(linear.in_features.div_euclid(gs));
            return Ok(Self {
                words,
                groups,
                scheme: QuantSchemeTag::Affine8 { group_size: gs },
            });
        }

        let group_size = linear.group_size;
        let compiled_gs = flm_ops::kernels::qgemm::QUANT_GROUP_SIZE;
        if group_size != compiled_gs {
            return Err(unsupported(
                what,
                &format!(
                    "{ERR_AFFINE4_GROUP_MISMATCH} {group_size} {ERR_AFFINE4_COMPILED_FOR} {compiled_gs}"
                ),
            ));
        }
        if !linear.in_features.is_multiple_of(NIBBLES_PER_U32)
            || !linear.in_features.is_multiple_of(group_size)
        {
            return Err(unsupported(
                what,
                &format!(
                    "{ERR_IN_FEATURES_MULTIPLE} {} {ERR_NOT_MULTIPLE_OF_BOTH} {NIBBLES_PER_U32} and {group_size}",
                    linear.in_features
                ),
            ));
        }
        let words = linear
            .out_features
            .saturating_mul(linear.in_features.div_euclid(NIBBLES_PER_U32));
        let groups = linear
            .out_features
            .saturating_mul(linear.in_features.div_euclid(group_size));
        Ok(Self {
            words,
            groups,
            scheme: QuantSchemeTag::Affine4,
        })
    }
}
