//! Strongly-typed runtime errors for `flm-runtime`.

use thiserror::Error;

/// Specialized `Result` type alias for runtime operations.
pub type Result<T, E = RuntimeError> = std::result::Result<T, E>;

/// Unified runtime error type for scheduling, worker communication, and backend execution.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// Prefix Cache key mismatch or validation error.
    #[error("prefix key error: {0}")]
    PrefixKey(flm_common::cache::PrefixKeyError),
    /// Prefix cache configuration or entry invariant violation (`L164.E.4`).
    #[error("prefix cache error: {0}")]
    PrefixCache(#[from] crate::prefix_cache::PrefixCacheError),
    /// Corrupted prefix file.
    #[error("corrupted prefix: {0}")]
    CorruptedPrefix(String),
    /// The worker command channel was closed or disconnected.
    #[error("runtime worker command channel closed")]
    WorkerChannelClosed,

    /// Worker thread panicked or terminated unexpectedly.
    #[error("runtime worker thread panicked: {0}")]
    WorkerPanic(String),

    /// A single turn or command panicked inside the runtime worker thread (`L149.B.1`).
    #[error("runtime worker panicked: {message}")]
    WorkerPanicked {
        /// Extracted panic payload message.
        message: String,
    },

    /// The request admission queue has reached its maximum configured depth.
    #[error("runtime request queue is full (max depth: {0})")]
    QueueFull(usize),

    /// Generation was cancelled by client request.
    #[error("generation cancelled")]
    Cancelled,

    /// GPU compute device was lost (e.g. `VK_ERROR_DEVICE_LOST`).
    #[error("runtime device lost: {0}")]
    DeviceLost(String),

    /// Engine or core model execution error.
    #[error("engine error: {0}")]
    Engine(String),

    /// Session state or cache error.
    #[error("session error: {0}")]
    Session(String),

    /// Invalid request parameters.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Internal mutex lock poisoned.
    #[error("runtime lock poisoned: {0}")]
    LockPoisoned(String),

    /// Internal runtime error.
    #[error("internal error: {0}")]
    Internal(String),
}

impl RuntimeError {
    /// Return the panic payload message if this error is [`Self::WorkerPanicked`] or [`Self::WorkerPanic`] (`L149.B.1`).
    #[must_use]
    pub const fn worker_panic_message(&self) -> Option<&str> {
        match self {
            Self::WorkerPanicked { message } | Self::WorkerPanic(message) => Some(message.as_str()),
            _ => None,
        }
    }
}

impl From<flm_common::Error> for RuntimeError {
    fn from(err: flm_common::Error) -> Self {
        match err {
            flm_common::Error::DeviceLost(msg) => {
                if msg.contains("Device lost") {
                    Self::DeviceLost(msg)
                } else {
                    Self::DeviceLost(format!("Device lost: {msg}"))
                }
            }
            flm_common::Error::Compute(ref msg)
                if msg.contains("device lost")
                    || msg.contains("Device lost")
                    || msg.contains("context reset") =>
            {
                Self::DeviceLost(format!("Device lost: {msg}"))
            }
            other => {
                let text = other.to_string();
                let lower = text.to_ascii_lowercase();
                if lower.contains("device lost") || lower.contains("context reset") {
                    Self::DeviceLost(format!("Device lost: {text}"))
                } else {
                    Self::Engine(text)
                }
            }
        }
    }
}
