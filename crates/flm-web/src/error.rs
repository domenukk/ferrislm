//! Typed errors for flm-web.

use thiserror::Error;

/// Component of the in-browser inference stack named by [`WebError::EngineNotInitialised`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineComponent {
    /// The `flm_engine::Engine` built from a verified OPFS model directory.
    Engine,
    /// The `flm_tokenizer::BpeTokenizer` parsed from `tokenizer.json` in OPFS.
    Tokenizer,
    /// The WebGPU compute device.
    Device,
}

impl core::fmt::Display for EngineComponent {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let name = match *self {
            Self::Engine => "inference engine",
            Self::Tokenizer => "tokenizer",
            Self::Device => "WebGPU device",
        };
        f.write_str(name)
    }
}

/// Error type for WebGPU, OPFS, and in-browser worker operations.
#[derive(Debug, Error)]
pub enum WebError {
    /// IO or filesystem failure.
    #[error("IO error: {0}")]
    Io(String),

    /// OPFS synchronous access handle failure.
    #[error("OPFS access handle error: {0}")]
    Opfs(String),

    /// Model download failure.
    #[error("Download error: {0}")]
    Download(String),

    /// Integrity validation digest mismatch.
    #[error("SHA-256 integrity mismatch: expected {expected}, actual {actual}")]
    DigestMismatch {
        /// Expected SHA-256 hex string.
        expected: String,
        /// Computed SHA-256 hex string.
        actual: String,
    },

    /// Storage quota exceeded.
    #[error(
        "{}",
        flm_get::format_insufficient_storage_message(*required_bytes, *available_bytes)
    )]
    QuotaExceeded {
        /// Required storage in bytes.
        required_bytes: u64,
        /// Available storage in bytes.
        available_bytes: u64,
    },

    /// Persistent storage was refused by user/browser.
    #[error("Persistent storage permission was refused by browser")]
    PersistenceRefused,

    /// Missing or unsupported hardware capabilities.
    #[error("Capability error: {0}")]
    Capability(String),

    /// Web Worker communication or lifecycle error.
    #[error("Worker error: {0}")]
    Worker(String),

    /// Engine runtime failure.
    #[error("Engine error: {0}")]
    Engine(String),

    /// A required part of the in-browser inference stack was never initialised (`L67.5.2`).
    #[error(
        "Engine not initialised: {missing} is missing; load a verified OPFS model directory before generating"
    )]
    EngineNotInitialised {
        /// The component that has to be loaded first.
        missing: EngineComponent,
    },

    /// A generation request carried no text to run inference on.
    #[error("Generation request carries no text content")]
    EmptyPrompt,

    /// The tokenizer produced no token ids for a non-empty prompt.
    #[error("Tokenizer produced no token ids for a {prompt_chars}-character prompt")]
    EmptyTokenization {
        /// Length of the prompt that tokenized to nothing.
        prompt_chars: usize,
    },

    /// The requested token budget cannot be represented on this target.
    #[error("Requested token budget {requested} is not representable as a usize on this target")]
    TokenBudgetUnrepresentable {
        /// Token budget carried by the request.
        requested: u32,
    },

    /// Safetensors extraction error.
    #[error("Safetensors error: {0}")]
    Safetensors(String),

    /// Model manifest validation or resolution error.
    #[error("Manifest error: {0}")]
    Manifest(String),

    /// Server does not support HTTP Range requests.
    #[error("HTTP Range not supported: {0}")]
    RangeNotSupported(String),

    /// A repository artefact lacked both LFS SHA-256 and Git blob SHA-1 digests (`L67.4.2`).
    #[error("Artefact '{path}' lacks both LFS SHA-256 and Git blob SHA-1 digests")]
    UndigestedArtefact {
        /// Relative path of the undigested artefact.
        path: String,
    },

    /// Authentication is required (`HTTP 401`) for a gated or private repository (`L67.4.4`).
    #[error("Authentication required for gated or private repository '{repo}'")]
    AuthRequired {
        /// Repository identifier (`owner/name` or URL).
        repo: String,
    },

    /// Upstream HTTP status error with optional `Retry-After` delay in milliseconds.
    #[error("HTTP {status} for '{url}': {message}")]
    HttpStatus {
        /// Target request URL.
        url: String,
        /// Numeric HTTP status code (`429`, `502`, `503`, `504`, etc.).
        status: u16,
        /// Parsed `Retry-After` backoff hint in milliseconds, if supplied by the server.
        retry_after_ms: Option<u64>,
        /// Diagnostic status details.
        message: String,
    },

    /// In-flight download was paused, preserving `persisted_bytes` in OPFS `.part`.
    #[error("Download paused for '{repo_id}' at {persisted_bytes} bytes")]
    DownloadPaused {
        /// Repository identifier (`owner/name`).
        repo_id: String,
        /// Bytes durably flushed to OPFS `.part`.
        persisted_bytes: u64,
    },

    /// In-flight download was cancelled/aborted, preserving `persisted_bytes` in OPFS `.part`.
    #[error("Download cancelled for '{repo_id}' at {persisted_bytes} bytes")]
    DownloadCancelled {
        /// Repository identifier (`owner/name`).
        repo_id: String,
        /// Bytes durably flushed to OPFS `.part`.
        persisted_bytes: u64,
    },
}

impl WebError {
    /// Returns `true` if this error represents a storage quota exhaustion or insufficient disk condition (`L67.4.7`).
    #[must_use]
    pub fn is_quota_exceeded(&self) -> bool {
        match self {
            Self::QuotaExceeded { .. } => true,
            Self::Opfs(msg) | Self::Download(msg) | Self::Io(msg) => {
                msg.contains("QuotaExceeded")
                    || msg.contains("quota exceeded")
                    || msg.contains("Quota exceeded")
                    || msg.contains("disk full")
                    || msg.contains("short write")
            }
            _ => false,
        }
    }

    /// Returns the parsed `Retry-After` delay in milliseconds if this error came from an HTTP response.
    #[must_use]
    pub const fn retry_after_ms(&self) -> Option<u64> {
        match self {
            Self::HttpStatus { retry_after_ms, .. } => *retry_after_ms,
            _ => None,
        }
    }

    /// Returns `true` if this error is a transient network, stall, or retryable HTTP status failure
    /// that can be resumed from the last flushed OPFS `.part` byte offset.
    #[must_use]
    pub fn is_retryable_download_error(&self) -> bool {
        if self.is_quota_exceeded() {
            return false;
        }
        match self {
            Self::HttpStatus { status, .. } => {
                crate::hf_hub::transport::is_retryable_http_status(*status)
            }
            Self::Download(_) | Self::Io(_) => true,
            Self::Opfs(_)
            | Self::DigestMismatch { .. }
            | Self::QuotaExceeded { .. }
            | Self::PersistenceRefused
            | Self::Capability(_)
            | Self::Worker(_)
            | Self::Engine(_)
            | Self::EngineNotInitialised { .. }
            | Self::EmptyPrompt
            | Self::EmptyTokenization { .. }
            | Self::TokenBudgetUnrepresentable { .. }
            | Self::Safetensors(_)
            | Self::Manifest(_)
            | Self::RangeNotSupported(_)
            | Self::UndigestedArtefact { .. }
            | Self::AuthRequired { .. }
            | Self::DownloadPaused { .. }
            | Self::DownloadCancelled { .. } => false,
        }
    }
}

impl From<flm_common::Error> for WebError {
    fn from(err: flm_common::Error) -> Self {
        Self::Safetensors(err.to_string())
    }
}

impl From<flm_get::HubError> for WebError {
    fn from(err: flm_get::HubError) -> Self {
        match err {
            flm_get::HubError::UndigestedArtefact { path } => Self::UndigestedArtefact { path },
            flm_get::HubError::AuthRequired { repo } => Self::AuthRequired { repo },
            flm_get::HubError::InsufficientDiskSpace {
                required_bytes,
                available_bytes,
            } => Self::QuotaExceeded {
                required_bytes,
                available_bytes,
            },
            flm_get::HubError::PersistenceRefused => Self::PersistenceRefused,
            flm_get::HubError::QuotaExceeded { path } => {
                Self::Download(format!("QuotaExceededError: {path}"))
            }
            flm_get::HubError::Http {
                url,
                status,
                message,
            } => Self::HttpStatus {
                url,
                status,
                retry_after_ms: None,
                message,
            },
            other => Self::Manifest(other.to_string()),
        }
    }
}

impl From<std::io::Error> for WebError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Convenience result type for flm-web operations.
pub type Result<T> = std::result::Result<T, WebError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_exceeded_formats_human_readable_gb_and_shortfall() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let err = WebError::QuotaExceeded {
            required_bytes: 5 * GIB + 256 * MIB,
            available_bytes: 2 * GIB,
        };
        let msg = err.to_string();
        assert_eq!(
            msg,
            "Not enough storage: needs 5.25 GB, 2.00 GB free (free 3.25 GB more)"
        );
        assert!(!msg.contains("5637144576"));
        assert!(!msg.contains("2147483648"));
    }
}
