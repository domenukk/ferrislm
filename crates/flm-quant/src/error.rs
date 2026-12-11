//! Quantization and dequantization error types.

use thiserror::Error;

/// Error type for quantization, dequantization, and quantized linear operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantError {
    /// Quantization group size is zero or invalid.
    #[error("Invalid group size: {0} (must be > 0)")]
    InvalidGroupSize(usize),

    /// Dimension mismatch between weights and activations.
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// Invalid quantization input or plane-split geometry.
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Slice or row bounds check failed.
    #[error("Slice bounds error: {0}")]
    SliceBounds(String),

    /// Missing weight, scale, bias, or permutation part in bundle.
    #[error("Missing bundle part: {0}")]
    MissingPart(String),

    /// Cast or alignment error.
    #[error("Cast error: {0}")]
    CastError(String),

    /// Unsupported data type or scheme.
    #[error("Unsupported data type: {0}")]
    UnsupportedDType(String),

    /// Tied input embedding and `lm_head` were assigned different schemes by the policy table.
    #[error(
        "Tied lm_head ('{lm_head_tensor}') and input embedding ('{embed_tensor}') must use the same scheme (embedding={embed_scheme}, lm_head={lm_head_scheme})"
    )]
    TiedEmbeddingSchemeMismatch {
        /// Name of the input embedding tensor in the tie (e.g. `model.embed_tokens.weight`).
        embed_tensor: String,
        /// Name of the output head tensor in the tie (e.g. `lm_head.weight`).
        lm_head_tensor: String,
        /// Scheme resolved for the token embedding tensor.
        embed_scheme: String,
        /// Scheme resolved for the tied `lm_head` tensor.
        lm_head_scheme: String,
    },

    /// Quantization job refused at pre-flight plan time due to insufficient host, device, or destination disk capacity (`L74.I.2`).
    #[error(
        "Quantize job refused by pre-flight resource planner ({reason:?}): required_disk={required_disk_bytes}, available_disk={available_disk_bytes}, disk_shortfall={scratch_disk_shortfall_bytes}"
    )]
    AdmissionRefused {
        /// Primary refusal reason.
        reason: flm_common::resource_plan::RefusalReason,
        /// Exact byte shortfall across host, device, and destination disk.
        shortfall: flm_common::resource_plan::ByteShortfall,
        /// Required output/scratch disk bytes (`fourth plan term`).
        required_disk_bytes: u64,
        /// Available free bytes on the destination filesystem.
        available_disk_bytes: u64,
        /// Exact disk byte shortfall (`required_disk_bytes - available_disk_bytes`).
        scratch_disk_shortfall_bytes: u64,
    },

    /// Invalid or unsupported `--policy` JSON payload.
    #[error("Quantization policy error: {0}")]
    PolicyParse(String),

    /// Pre-rename artifact verification failed.
    #[error("Quantized checkpoint verification failed: {0}")]
    VerifyFailed(String),

    /// Underlying I/O or safetensors error during streaming quantization.
    #[error("Quantize pipeline I/O error: {0}")]
    Io(String),
}

impl From<QuantError> for flm_common::Error {
    fn from(err: QuantError) -> Self {
        Self::Quant(err.to_string())
    }
}

impl From<flm_common::Error> for QuantError {
    fn from(err: flm_common::Error) -> Self {
        Self::Io(err.to_string())
    }
}
