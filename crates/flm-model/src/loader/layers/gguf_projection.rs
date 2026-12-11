//! Lossless GGUF quantized projection import for the K-quant / I-quant family (`L137.B.1`, `L148.A.1`).
//!
//! Maps `GGML_TYPE_Q4_K`, `IQ4_NL`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K` and `IQ4_XS` tensors from a
//! [`flm_safetensors::GgufMappedStore`] into their native [`flm_quant`] block structs without any
//! float round trip, so a stock `Q4_K_M` file (`Q4_K` body, `Q6_K` `output.weight` / half of
//! `attn_v` / `ffn_down`) loads bit-exactly (`docs/design/llama_cpp_parity.md` §3.2, §3.3).

use flm_common::Result;
use flm_quant::{BlockIQ4_NL, BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K};

/// Lossless GGUF K-quant / I-quant layer projection preserving native block layout (`L137.B.1`, `L148.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufQuantProjection {
    /// Hierarchical 256-weight `Q4_K` super-blocks (`GGML_TYPE_Q4_K`, `4.50 bpw`).
    Q4K {
        /// Lossless `BlockQ4_K` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockQ4_K>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Non-linear 4-bit Gaussian-quantile codebook blocks (`GGML_TYPE_IQ4_NL`, `4.50 bpw`).
    Iq4Nl {
        /// Lossless `BlockIQ4_NL` blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockIQ4_NL>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Hierarchical 256-weight `Q6_K` super-blocks (`GGML_TYPE_Q6_K`, `6.5625 bpw`).
    Q6K {
        /// Lossless `BlockQ6_K` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockQ6_K>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Hierarchical 256-weight `Q5_K` super-blocks (`GGML_TYPE_Q5_K`, `5.50 bpw`).
    Q5K {
        /// Lossless `BlockQ5_K` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockQ5_K>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Hierarchical 256-weight `Q3_K` super-blocks (`GGML_TYPE_Q3_K`, `3.4375 bpw`).
    Q3K {
        /// Lossless `BlockQ3_K` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockQ3_K>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Hierarchical 256-weight `Q2_K` super-blocks (`GGML_TYPE_Q2_K`, `2.625 bpw`).
    Q2K {
        /// Lossless `BlockQ2_K` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockQ2_K>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Non-linear 4-bit codebook 256-weight super-blocks with 6-bit sub-scales (`GGML_TYPE_IQ4_XS`, `4.25 bpw`).
    Iq4Xs {
        /// Lossless `BlockIQ4_XS` super-blocks mapped from the GGUF tensor payload.
        blocks: Vec<BlockIQ4_XS>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
}

impl GgufQuantProjection {
    /// Return the corresponding [`flm_common::WeightScheme`].
    #[must_use]
    pub const fn weight_scheme(&self) -> flm_common::WeightScheme {
        match self {
            Self::Q4K { .. } => flm_common::WeightScheme::Q4K,
            Self::Iq4Nl { .. } => flm_common::WeightScheme::Iq4Nl,
            Self::Q6K { .. } => flm_common::WeightScheme::Q6K,
            Self::Q5K { .. } => flm_common::WeightScheme::Q5K,
            Self::Q3K { .. } => flm_common::WeightScheme::Q3K,
            Self::Q2K { .. } => flm_common::WeightScheme::Q2K,
            Self::Iq4Xs { .. } => flm_common::WeightScheme::Iq4Xs,
        }
    }

    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Q4K { out_features, .. }
            | Self::Iq4Nl { out_features, .. }
            | Self::Q6K { out_features, .. }
            | Self::Q5K { out_features, .. }
            | Self::Q3K { out_features, .. }
            | Self::Q2K { out_features, .. }
            | Self::Iq4Xs { out_features, .. } => *out_features,
        }
    }

    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Q4K { in_features, .. }
            | Self::Iq4Nl { in_features, .. }
            | Self::Q6K { in_features, .. }
            | Self::Q5K { in_features, .. }
            | Self::Q3K { in_features, .. }
            | Self::Q2K { in_features, .. }
            | Self::Iq4Xs { in_features, .. } => *in_features,
        }
    }

    /// Number of native blocks held (`out_features * in_features / block_elems`).
    #[must_use]
    pub const fn block_count(&self) -> usize {
        match self {
            Self::Q4K { blocks, .. } => blocks.len(),
            Self::Iq4Nl { blocks, .. } => blocks.len(),
            Self::Q6K { blocks, .. } => blocks.len(),
            Self::Q5K { blocks, .. } => blocks.len(),
            Self::Q3K { blocks, .. } => blocks.len(),
            Self::Q2K { blocks, .. } => blocks.len(),
            Self::Iq4Xs { blocks, .. } => blocks.len(),
        }
    }

    /// Evaluate `y = x @ W^T` on CPU through the native [`flm_quant`] block matvec of the scheme,
    /// without dequantizing to `f32` (`L137.B.1`, `L148.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `x` or `y` dimensions are invalid.
    pub fn forward_cpu(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        match self {
            Self::Q4K {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_cpu(
                &flm_quant::CpuQuantWeights::Q4K {
                    blocks,
                    out_features: *out_features,
                    in_features: *in_features,
                },
                x,
                y,
            ),
            Self::Iq4Nl {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_cpu(
                &flm_quant::CpuQuantWeights::Iq4Nl {
                    blocks,
                    out_features: *out_features,
                    in_features: *in_features,
                },
                x,
                y,
            ),
            Self::Q6K {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_q6_k(blocks, *out_features, *in_features, x, y),
            Self::Q5K {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_q5_k(blocks, *out_features, *in_features, x, y),
            Self::Q3K {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_q3_k(blocks, *out_features, *in_features, x, y),
            Self::Q2K {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_q2_k(blocks, *out_features, *in_features, x, y),
            Self::Iq4Xs {
                blocks,
                out_features,
                in_features,
            } => flm_quant::qmv_iq4_xs(blocks, *out_features, *in_features, x, y),
        }
    }
}

/// Map a GGUF `ggml_type` ([`flm_safetensors::GgufTensorType`]) to [`flm_common::WeightScheme`] (`L137.B.1`, `L148.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if `ggml_type` does not map to a quantized [`flm_common::WeightScheme`].
pub fn map_gguf_tensor_scheme(
    ggml_type: flm_safetensors::GgufTensorType,
) -> Result<flm_common::WeightScheme> {
    use flm_safetensors::GgufTensorType;
    match ggml_type {
        GgufTensorType::Q4K => Ok(flm_common::WeightScheme::Q4K),
        GgufTensorType::Iq4Nl => Ok(flm_common::WeightScheme::Iq4Nl),
        GgufTensorType::Q6K => Ok(flm_common::WeightScheme::Q6K),
        GgufTensorType::Q5K => Ok(flm_common::WeightScheme::Q5K),
        GgufTensorType::Q3K => Ok(flm_common::WeightScheme::Q3K),
        GgufTensorType::Q2K => Ok(flm_common::WeightScheme::Q2K),
        GgufTensorType::Iq4Xs => Ok(flm_common::WeightScheme::Iq4Xs),
        GgufTensorType::Q8_0 => Ok(flm_common::WeightScheme::Affine8 { group: 32 }),
        other => Err(flm_common::Error::Tensor(format!(
            "GGUF tensor type {other:?} is not a quantized WeightScheme"
        ))),
    }
}

/// Map a quantized GGUF tensor into a [`GgufQuantProjection`] without lossy float conversion.
///
/// Supports `GGML_TYPE_{Q4_K, IQ4_NL, Q6_K, Q5_K, Q3_K, Q2_K, IQ4_XS}` tensors from
/// [`flm_safetensors::GgufMappedStore`] (`L137.B.1`, `L148.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the tensor is missing, has mismatched dimensions, or is not a
/// natively supported block type.
pub fn load_gguf_quant_projection(
    store: &flm_safetensors::GgufMappedStore,
    tensor_name: &str,
    in_features: usize,
    out_features: usize,
) -> Result<GgufQuantProjection> {
    let desc = store.tensors().get(tensor_name).ok_or_else(|| {
        flm_common::Error::Tensor(format!("GGUF tensor not found: {tensor_name}"))
    })?;
    let scheme = map_gguf_tensor_scheme(desc.ggml_type)?;
    let raw = store.tensor_bytes(tensor_name)?;
    let expected_bytes =
        (out_features * in_features).div_euclid(scheme.block_elems()) * scheme.bytes_per_block();
    if raw.len() != expected_bytes {
        return Err(flm_common::Error::Tensor(format!(
            "GGUF tensor '{tensor_name}' byte length {} != expected {expected_bytes} for ({out_features}, {in_features})",
            raw.len()
        )));
    }
    let proj = match scheme {
        flm_common::WeightScheme::Q4K => GgufQuantProjection::Q4K {
            blocks: flm_quant::decode_q4_k_blocks_from_bytes(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Iq4Nl => GgufQuantProjection::Iq4Nl {
            blocks: flm_quant::decode_iq4_nl_blocks_from_bytes(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Q6K => GgufQuantProjection::Q6K {
            blocks: flm_ops::kernels::decode_q6_k_blocks(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Q5K => GgufQuantProjection::Q5K {
            blocks: flm_ops::kernels::decode_q5_k_blocks(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Q3K => GgufQuantProjection::Q3K {
            blocks: flm_ops::kernels::decode_q3_k_blocks(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Q2K => GgufQuantProjection::Q2K {
            blocks: flm_ops::kernels::decode_q2_k_blocks(raw)?,
            out_features,
            in_features,
        },
        flm_common::WeightScheme::Iq4Xs => GgufQuantProjection::Iq4Xs {
            blocks: flm_ops::kernels::decode_iq4_xs_blocks(raw)?,
            out_features,
            in_features,
        },
        other => {
            return Err(flm_common::Error::Tensor(format!(
                "Unsupported GGUF projection scheme {other:?} for '{tensor_name}'"
            )));
        }
    };
    tracing::debug!(
        tensor = tensor_name,
        scheme = ?proj.weight_scheme(),
        out_features = proj.out_features(),
        in_features = proj.in_features(),
        "Mapped GGUF quantized projection"
    );
    Ok(proj)
}
