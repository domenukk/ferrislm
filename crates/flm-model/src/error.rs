//! Error types for model operations, architecture resolution, and GPU graph recording.

use flm_common::ArchId;
use thiserror::Error;

use crate::weights::WeightError;

/// High-level errors originating from model operations, architecture dispatch, and GPU recording.
#[derive(Debug, Error)]
pub enum ModelError {
    /// An unrecognized or unsupported architecture was encountered.
    #[error("Unsupported architecture: '{0}'")]
    UnsupportedArchitecture(ArchId),

    /// Active `LoRA` deltas are unsupported on the requested execution path.
    #[error("Active LoRA is unsupported on GPU graph execution for '{target}'")]
    UnsupportedLora {
        /// Target component or module with active `LoRA`.
        target: String,
    },

    /// Weight error occurred during validation or loading.
    #[error("Weight error: {0}")]
    Weight(#[from] WeightError),

    /// Prerouter `feature_topk` mismatch between spec and environment variable.
    #[error("Prerouter feature_topk mismatch: spec={spec}, env={env}")]
    PrerouterTopkMismatch {
        /// The `feature_topk` defined in the PrerouterSpec/metadata.
        spec: String,
        /// The `feature_topk` configured via environment variable.
        env: String,
    },

    /// Device or kernel registry lacks a required compute kernel for the requested weight scheme (`docs/design/training_and_quant.md` §3.2).
    #[error("Device cannot execute weight scheme {scheme:?}: missing kernel '{missing_kernel}'")]
    UnsupportedWeightSchemeKernel {
        /// Weight quantization scheme (`Mxfp4`, `Fp8E4m3`, `Affine8`, `Affine4`).
        scheme: flm_common::WeightScheme,
        /// Identifier of the missing compute kernel.
        missing_kernel: &'static str,
    },

    /// Underlying core error.
    #[error("Core error: {0}")]
    Core(#[from] flm_common::Error),
}

impl From<ModelError> for flm_common::Error {
    fn from(err: ModelError) -> Self {
        match err {
            ModelError::Core(e) => e,
            ModelError::Weight(w) => match w {
                WeightError::UnsupportedArchitecture(arch) => {
                    Self::Config(format!("Unsupported architecture: '{arch}'"))
                }
                other => Self::Tensor(other.to_string()),
            },
            ModelError::UnsupportedArchitecture(arch) => {
                Self::Config(format!("Unsupported architecture: '{arch}'"))
            }
            ModelError::PrerouterTopkMismatch { spec, env } => Self::Config(format!(
                "Prerouter feature_topk mismatch: spec={spec}, env={env}"
            )),
            ModelError::UnsupportedLora { target } => Self::Compute(format!(
                "Active LoRA is unsupported on GPU graph execution for '{target}'"
            )),
            ModelError::UnsupportedWeightSchemeKernel {
                scheme,
                missing_kernel,
            } => Self::Compute(format!(
                "Device cannot execute weight scheme {scheme:?}: missing kernel '{missing_kernel}'"
            )),
        }
    }
}
