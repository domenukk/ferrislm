//! Error types for the Flm inference engine.

use thiserror::Error;

/// Core error enum for Flm operations and configuration.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// An I/O error occurred.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A JSON serialization or deserialization error occurred.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// An invalid tensor shape was encountered or requested.
    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    /// An invalid argument was supplied to an operation.
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    /// An invalid or unsupported data type was encountered.
    #[error("Invalid dtype: {0}")]
    InvalidDType(String),

    /// A safetensors header error occurred.
    #[error("Safetensors header error: {0}")]
    Header(String),

    /// A tensor error occurred (e.g. not found or bounds check failed).
    #[error("Tensor error: {0}")]
    Tensor(String),

    /// A quantization or dequantization error occurred.
    #[error("Quantization error: {0}")]
    Quant(String),

    /// A configuration error occurred.
    #[error("Config error: {0}")]
    Config(String),

    /// A memory budget or policy configuration error occurred.
    #[error("Configuration error: {0}")]
    ConfigError(#[from] crate::policy::ConfigError),

    /// A GPU compute or kernel execution error occurred.
    #[error("Compute error: {0}")]
    Compute(String),

    /// The compute device was disconnected or lost context.
    #[error("device lost: {0}")]
    DeviceLost(String),

    /// A compute device or backend error occurred.
    #[error("Device error: {0}")]
    Device(#[source] gpu_compute::DeviceError),

    /// NaN poisoning detected in hidden state, KV cache, or logits.
    #[error("NaN poisoning detected: {0}")]
    NanPoisoning(String),

    /// Sustained numerical overflow: the Trap T1 clip / NaN guard fired at least `threshold`
    /// times within one decode step (`L83.G.2`, `L164.D.1`). The session state was reset to
    /// contain the corruption, so the caller must re-prefill before decoding again.
    #[error(
        "sustained numerical overflow: Trap T1 clip guard fired {fired} times in one decode step (threshold {threshold}); session state was reset"
    )]
    NumericOverflow {
        /// Clip / NaN guard triggers observed during the failing decode step.
        fired: usize,
        /// Per-step trigger count at or above which the overflow counts as sustained.
        threshold: usize,
    },

    /// Missing prerouter weights when prerouter was requested.
    #[error("Missing prerouter weights: {0}")]
    MissingPrerouterWeights(String),

    /// A required tensor was missing from a weights archive or store.
    #[error("Missing tensor: {0}")]
    MissingTensor(String),

    /// An in-flight streaming I/O ticket was evicted from the completion slab before completion (`L83.F.1`).
    #[error("Ticket evicted from completion slab: {0}")]
    TicketEvicted(String),

    /// Feasibility floor exceeded: device does not have enough memory to run the model.
    #[error(
        "Feasibility floor exceeded: requires {required_bytes} bytes, but only {available_bytes} bytes available (shortfall: {shortfall_bytes} bytes)"
    )]
    FeasibilityFloorExceeded {
        /// Minimum bytes required for the model to function.
        required_bytes: u64,
        /// Total or available bytes on the device.
        available_bytes: u64,
        /// Shortfall in bytes (`required_bytes` - `available_bytes`).
        shortfall_bytes: u64,
    },

    /// Hardware capabilities cannot satisfy the minimum requirements for the execution plan (`DESIGN.md` §1.6.4).
    #[error(
        "Execution plan shortfall ({kind}): requires {required_bytes} bytes, but only {available_bytes} bytes available (shortfall: {shortfall_bytes} bytes)"
    )]
    PlanShortfall {
        /// Specific hardware capability limit that was exceeded.
        kind: ShortfallKind,
        /// Minimum bytes required by the model and session shape.
        required_bytes: u64,
        /// Bytes available on the host/device for this capability.
        available_bytes: u64,
        /// Shortfall in bytes (`required_bytes` - `available_bytes`).
        shortfall_bytes: u64,
    },

    /// Out of memory during model loading or arena allocation (`L106.G.1`).
    #[error(
        "Out of memory ({context}): requested {requested} bytes, but only {available} bytes available"
    )]
    OutOfMemory {
        /// Bytes requested by the allocation or load attempt.
        requested: u64,
        /// Bytes currently available.
        available: u64,
        /// Context string describing the failed allocation stage.
        context: String,
    },

    /// The tokenizer vocabulary has no token for an input byte and declares no `unk_token`
    /// (`L149.B.3`).
    #[error("tokenizer vocabulary has no token for byte 0x{byte:02X} and declares no unk_token")]
    UnencodableByte {
        /// The input byte without a vocabulary token.
        byte: u8,
    },
}

/// Display string for device memory shortfall.
pub const STR_SHORTFALL_DEVICE_MEMORY: &str = "DeviceMemory";
/// Display string for max storage buffer binding size shortfall.
pub const STR_SHORTFALL_MAX_STORAGE_BUFFER_BINDING: &str = "MaxStorageBufferBinding";
/// Display string for max buffer size shortfall.
pub const STR_SHORTFALL_MAX_BUFFER_SIZE: &str = "MaxBufferSize";

/// Specific hardware capability limit that caused an execution plan shortfall (`DESIGN.md` §1.6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ShortfallKind {
    /// Device memory budget (`device_memory_bytes`) is below the model's arithmetic feasibility floor.
    DeviceMemory,
    /// `max_storage_buffer_binding_size` is smaller than the largest single storage buffer binding required.
    MaxStorageBufferBinding,
    /// `max_buffer_size` is smaller than the largest single buffer allocation required.
    MaxBufferSize,
}

impl ShortfallKind {
    /// Returns the static string slice representing this shortfall kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceMemory => STR_SHORTFALL_DEVICE_MEMORY,
            Self::MaxStorageBufferBinding => STR_SHORTFALL_MAX_STORAGE_BUFFER_BINDING,
            Self::MaxBufferSize => STR_SHORTFALL_MAX_BUFFER_SIZE,
        }
    }
}

impl std::fmt::Display for ShortfallKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed error describing why a host cannot satisfy the minimum requirements for an `ExecutionPlan` (`DESIGN.md` §1.6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PlanShortfallError {
    /// Which hardware capability limit was exceeded.
    pub kind: ShortfallKind,
    /// Minimum bytes required by the model and session shape.
    pub required_bytes: u64,
    /// Bytes available on the host/device for this capability.
    pub available_bytes: u64,
    /// Shortfall in bytes (`required_bytes - available_bytes`).
    pub shortfall_bytes: u64,
}

impl PlanShortfallError {
    /// Construct a new `PlanShortfallError`.
    #[must_use]
    pub const fn new(kind: ShortfallKind, required_bytes: u64, available_bytes: u64) -> Self {
        Self {
            kind,
            required_bytes,
            available_bytes,
            shortfall_bytes: required_bytes.saturating_sub(available_bytes),
        }
    }
}

impl std::fmt::Display for PlanShortfallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "plan shortfall ({}): required {} bytes, available {} bytes (shortfall: {} bytes)",
            self.kind, self.required_bytes, self.available_bytes, self.shortfall_bytes
        )
    }
}

impl std::error::Error for PlanShortfallError {}

impl From<PlanShortfallError> for Error {
    fn from(err: PlanShortfallError) -> Self {
        Self::PlanShortfall {
            kind: err.kind,
            required_bytes: err.required_bytes,
            available_bytes: err.available_bytes,
            shortfall_bytes: err.shortfall_bytes,
        }
    }
}

impl Error {
    /// Extract a [`PlanShortfallError`] if this error is an [`Error::PlanShortfall`].
    #[must_use]
    pub const fn plan_shortfall(&self) -> Option<PlanShortfallError> {
        match *self {
            Self::PlanShortfall {
                kind,
                required_bytes,
                available_bytes,
                shortfall_bytes,
            } => Some(PlanShortfallError {
                kind,
                required_bytes,
                available_bytes,
                shortfall_bytes,
            }),
            _ => None,
        }
    }

    /// Extract a [`crate::policy::ConfigError`] if this error is an [`Error::ConfigError`].
    #[must_use]
    pub const fn as_config_error(&self) -> Option<&crate::policy::ConfigError> {
        match self {
            Self::ConfigError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<gpu_compute::DeviceError> for Error {
    /// Promotes [`gpu_compute::DeviceError::DeviceLost`] to [`Error::DeviceLost`].
    ///
    /// Device loss is the one backend failure the engine has to act on differently: a
    /// generation loop must abandon the session instead of retrying. Deriving `#[from]`
    /// would flatten it into [`Error::Device`] alongside every recoverable backend
    /// failure, so the distinction is made here, at the one seam every `?` crosses.
    fn from(err: gpu_compute::DeviceError) -> Self {
        match err {
            gpu_compute::DeviceError::DeviceLost { reason } => Self::DeviceLost(reason),
            other => Self::Device(other),
        }
    }
}

impl From<crate::shape::ShapeError> for Error {
    fn from(err: crate::shape::ShapeError) -> Self {
        Self::InvalidShape(err.to_string())
    }
}

/// Convenience result alias for Flm operations.
pub type Result<T, E = Error> = std::result::Result<T, E>;
