//! Strongly typed error definitions for `flm-get`.

use std::path::PathBuf;

/// Result alias for `flm-get` operations.
pub type Result<T> = std::result::Result<T, HubError>;

/// Typed alias for [`HubError`].
pub type GetError = HubError;

/// Typed alias representing an LFS SHA-256 digest mismatch error.
pub type DigestMismatchError = HubError;

/// Typed alias representing a corrupt shard error.
pub type CorruptShardError = HubError;

/// Typed alias representing an offline airplane-mode error.
pub type OfflineError = HubError;

/// Typed alias representing a network unreachable error.
pub type NetworkUnreachableError = HubError;

/// Errors arising during model repository parsing, manifest querying, downloading, or integrity verification.
#[derive(Debug, thiserror::Error)]
pub enum HubError {
    /// Repository identifier (`owner/name`) failed validation.
    #[error("invalid repository identifier '{input}': {reason}")]
    InvalidRepoId {
        /// Original input string.
        input: String,
        /// Validation failure reason.
        reason: &'static str,
    },

    /// Hub search filter (`--sort`, `--size`, or `--modality`) failed validation.
    #[error("invalid hub search {filter} '{input}': {reason}")]
    InvalidSearchFilter {
        /// Filter kind (`"sort order"`, `"size bucket"`, or `"modality filter"`).
        filter: &'static str,
        /// Original input string.
        input: String,
        /// Validation failure reason.
        reason: &'static str,
    },

    /// URL string failed parsing or validation.
    #[error("invalid hub URL '{url}': {reason}")]
    InvalidUrl {
        /// Original URL string.
        url: String,
        /// Validation failure reason.
        reason: &'static str,
    },

    /// Repository file path attempted directory traversal or contained forbidden characters.
    #[error("security violation: path traversal or forbidden characters in '{path}'")]
    PathTraversal {
        /// Malformed relative file path.
        path: String,
    },

    /// HTTP request returned non-success status code.
    #[error("HTTP {status} error for {url}: {message}")]
    Http {
        /// HTTP status code.
        status: u16,
        /// Requested URL.
        url: String,
        /// Server response message or status reason.
        message: String,
    },

    /// Authentication is required (`HTTP 401`) for a gated or private repository (`L67.4.4`).
    #[error(
        "authentication required for gated or private repository '{repo}' (paste a Hugging Face token)"
    )]
    AuthRequired {
        /// Repository identifier (`owner/name`).
        repo: String,
    },

    /// Repository entry carries neither an LFS SHA-256 (`lfs.oid` / `lfs.sha256`) nor a git blob SHA-1 (`oid`) (`L67.4.2`).
    #[error("artefact '{path}' has neither LFS SHA-256 nor git blob SHA-1 digest")]
    UndigestedArtefact {
        /// Relative file path inside the repository.
        path: String,
    },

    /// `.flm_verified.json` sidecar manifest had an incompatible `schema_version` (`L67.4.6`).
    #[error(
        "verified manifest schema mismatch: found version {found}, expected version {expected}"
    )]
    VerifiedManifestSchema {
        /// Schema version found in `.flm_verified.json` (`0` if missing).
        found: u32,
        /// Expected schema version (`1`).
        expected: u32,
    },

    /// Persistent storage protection (`navigator.storage.persist`) was refused without explicit user acknowledgement (`L67.4.7`).
    #[error(
        "persistent storage protection was refused by the browser without explicit user acknowledgement"
    )]
    PersistenceRefused,

    /// Storage quota was exhausted mid-transfer; `.downloading` and `.part` are preserved for resumption (`L67.4.7`).
    #[error(
        "storage quota exceeded while writing '{path}'; partial transfer (.downloading + .part) preserved for resumption"
    )]
    QuotaExceeded {
        /// Relative path of the file being written when quota was exhausted.
        path: String,
    },

    /// Network transport error during HTTP request or stream read.
    #[error("network error accessing {url}: {details}")]
    Network {
        /// Requested URL.
        url: String,
        /// Diagnostic network failure description.
        details: String,
    },

    /// Network is unreachable or offline airplane mode is active.
    #[error("offline or network unreachable accessing {url}: {reason}")]
    Offline {
        /// Requested URL or endpoint.
        url: String,
        /// Diagnostic failure reason.
        reason: String,
    },

    /// Filesystem I/O error.
    #[error("filesystem error at {}: {source}", path.display())]
    Io {
        /// Target filesystem path.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization or deserialization error.
    #[error("JSON parse error for {context}: {source}")]
    Json {
        /// Context URL or file path.
        context: String,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// Downloaded file digest did not match the expected LFS SHA-256 or git blob SHA-1 hash.
    #[error("checksum mismatch for '{path}': expected {expected}, computed {actual}")]
    ChecksumMismatch {
        /// Relative file path.
        path: String,
        /// Expected hex digest.
        expected: String,
        /// Computed hex digest.
        actual: String,
    },

    /// Stream terminated before receiving all expected bytes.
    #[error("incomplete download for '{path}': received {received} of {expected} bytes")]
    IncompleteDownload {
        /// Relative file path.
        path: String,
        /// Bytes received.
        received: u64,
        /// Expected total bytes.
        expected: u64,
    },

    /// Repository tree contained no downloadable files.
    #[error("repository '{repo}' contains no files at revision '{revision}'")]
    EmptyRepository {
        /// Repository identifier.
        repo: String,
        /// Revision string.
        revision: String,
    },

    /// Operation is unsupported on the active target architecture or browser capability tier.
    #[error("unsupported platform operation: {0}")]
    UnsupportedPlatform(String),

    /// Insufficient disk space for the download.
    #[error("{}", format_insufficient_storage_message(*required_bytes, *available_bytes))]
    InsufficientDiskSpace {
        /// Bytes required (including `1.05x` headroom).
        required_bytes: u64,
        /// Bytes available on disk.
        available_bytes: u64,
    },

    /// The filesystem holding the download target could not be queried for free space.
    #[error("cannot determine free disk space for '{path}': {source}")]
    DiskSpaceQueryFailed {
        /// Filesystem path that was queried.
        path: String,
        /// Underlying filesystem error.
        source: std::io::Error,
    },

    /// The transfer was stopped cooperatively through a [`crate::cancel::DownloadCancel`] token (`L84.D.1`).
    #[error("download of '{repo}' cancelled by the caller")]
    Cancelled {
        /// Repository identifier (`owner/name`).
        repo: String,
    },

    /// The transfer was paused cooperatively through a [`crate::cancel::DownloadCancel`] token.
    #[error("download of '{repo}' paused by the caller")]
    Paused {
        /// Repository identifier (`owner/name`).
        repo: String,
    },

    /// The `[hub]` section of the loaded configuration is invalid or its secret reference failed to resolve (`L84.D.2`).
    #[error("invalid [hub] configuration: {source}")]
    HubConfig {
        /// Underlying configuration error.
        #[source]
        source: Box<flm_config::ConfigError>,
    },

    /// `[hub].token_ref` points at an environment variable or keychain entry that has no value (`L84.D.2`).
    #[error(
        "hub token reference '{reference}' does not resolve to a value; set it or remove `[hub].token_ref`"
    )]
    UnresolvedTokenRef {
        /// Secret reference as written in the configuration (`env:VAR` or `keychain:KEY`).
        reference: String,
    },

    /// `max_parallel_files` must be at least `1` for the transfer scheduler to make progress (`L84.D.1`).
    #[error(
        "invalid hub client configuration: max_parallel_files must be at least 1, got {requested}"
    )]
    InvalidParallelism {
        /// Requested (rejected) parallelism bound.
        requested: usize,
    },

    /// Ambiguous or unresolved quantization tag for GGUF model repository (`L144.B.1`).
    #[error(
        "quantization tag '{tag}' is ambiguous or not found for repository '{repo}'; available candidates: [{}]",
        candidates.join(", ")
    )]
    AmbiguousQuantTag {
        /// Requested tag (or empty if none specified).
        tag: String,
        /// Repository identifier.
        repo: String,
        /// Available GGUF candidates.
        candidates: Vec<String>,
    },

    /// Unknown Ollama image layer media type encountered in manifest (`L144.B.2`).
    #[error("unknown Ollama layer media type '{media_type}'")]
    UnknownOllamaMediaType {
        /// The unrecognized media type string.
        media_type: String,
    },

    /// Manifest contained an invalid or unsafe layer descriptor or digest.
    #[error("invalid manifest: {reason}")]
    InvalidManifest {
        /// Validation failure reason.
        reason: String,
    },

    /// Another download of the same repository directory is already in progress in this process.
    #[error("download of '{repo}' is already in progress at {}", path.display())]
    DownloadInProgress {
        /// Repository identifier (`owner/name`).
        repo: String,
        /// Target directory path currently locked by an active download.
        path: PathBuf,
    },
}

impl HubError {
    /// Returns `true` if another download for the same target directory is already in progress.
    #[must_use]
    pub const fn is_download_in_progress(&self) -> bool {
        matches!(self, Self::DownloadInProgress { .. })
    }
    /// Returns `true` if the error indicates an invalid manifest descriptor or digest.
    #[must_use]
    pub const fn is_invalid_manifest(&self) -> bool {
        matches!(self, Self::InvalidManifest { .. })
    }

    /// Returns `true` if the error indicates an unknown Ollama layer media type.
    #[must_use]
    pub const fn is_unknown_ollama_media_type(&self) -> bool {
        matches!(self, Self::UnknownOllamaMediaType { .. })
    }

    /// Returns `true` if the error indicates an ambiguous or missing quantization tag.
    #[must_use]
    pub const fn is_ambiguous_quant(&self) -> bool {
        matches!(self, Self::AmbiguousQuantTag { .. })
    }

    /// Returns `true` if the error indicates offline mode is active.
    #[must_use]
    pub const fn is_offline(&self) -> bool {
        matches!(self, Self::Offline { .. })
    }

    /// Returns `true` if the error indicates network or DNS unreachability or offline mode.
    #[must_use]
    pub const fn is_network_unreachable(&self) -> bool {
        matches!(self, Self::Offline { .. } | Self::Network { .. })
    }

    /// Returns `true` if the error indicates an LFS SHA-256 or git blob SHA-1 digest mismatch.
    #[must_use]
    pub const fn is_digest_mismatch(&self) -> bool {
        matches!(self, Self::ChecksumMismatch { .. })
    }

    /// Returns `true` if the transfer was stopped through a [`crate::cancel::DownloadCancel`] token (`L84.D.1`).
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }

    /// Returns `true` if the transfer was paused through a [`crate::cancel::DownloadCancel`] token.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        matches!(self, Self::Paused { .. })
    }

    /// Returns `true` if the error indicates a corrupted shard (digest mismatch or incomplete download).
    #[must_use]
    pub const fn is_corrupt_shard(&self) -> bool {
        matches!(
            self,
            Self::ChecksumMismatch { .. } | Self::IncompleteDownload { .. }
        )
    }
}

const BYTES_PER_KB: u64 = 1024;
const BYTES_PER_MB: u64 = 1024 * 1024;
const BYTES_PER_GB: u64 = 1024 * 1024 * 1024;
const BYTES_PER_TB: u64 = 1024 * 1024 * 1024 * 1024;
const SCALE_ONE_DECIMAL: u128 = 10;
const WIDTH_ONE_DECIMAL: usize = 1;
const SCALE_TWO_DECIMALS: u128 = 100;
const WIDTH_TWO_DECIMALS: usize = 2;

fn format_scaled_binary_unit(
    bytes: u64,
    unit: u64,
    scale: u128,
    frac_width: usize,
    suffix: &str,
) -> String {
    let unit_128 = u128::from(unit);
    let rounded = u128::from(bytes)
        .saturating_mul(scale)
        .saturating_add(unit_128.div_euclid(2))
        .div_euclid(unit_128);
    let whole = rounded.div_euclid(scale);
    let frac = rounded.rem_euclid(scale);
    format!("{whole}.{frac:0frac_width$} {suffix}")
}

/// Formats a byte count into a human-readable string (`B`, `KB`, `MB`, `GB`, `TB`), matching
/// Flutter's `FormattingUtils.formatBytes` binary thresholds (`1024^n`).
#[must_use]
pub fn format_human_bytes(bytes: u64) -> String {
    if bytes < BYTES_PER_KB {
        return format!("{bytes} B");
    }
    if bytes < BYTES_PER_MB {
        return format_scaled_binary_unit(
            bytes,
            BYTES_PER_KB,
            SCALE_ONE_DECIMAL,
            WIDTH_ONE_DECIMAL,
            "KB",
        );
    }
    if bytes < BYTES_PER_GB {
        return format_scaled_binary_unit(
            bytes,
            BYTES_PER_MB,
            SCALE_ONE_DECIMAL,
            WIDTH_ONE_DECIMAL,
            "MB",
        );
    }
    if bytes < BYTES_PER_TB {
        return format_scaled_binary_unit(
            bytes,
            BYTES_PER_GB,
            SCALE_TWO_DECIMALS,
            WIDTH_TWO_DECIMALS,
            "GB",
        );
    }
    format_scaled_binary_unit(
        bytes,
        BYTES_PER_TB,
        SCALE_TWO_DECIMALS,
        WIDTH_TWO_DECIMALS,
        "TB",
    )
}

/// Formats a concise, human-readable insufficient-storage error shared by `flm-get` and `flm-web`.
#[must_use]
pub fn format_insufficient_storage_message(required_bytes: u64, available_bytes: u64) -> String {
    let required = format_human_bytes(required_bytes);
    let available = format_human_bytes(available_bytes);
    let shortfall = required_bytes.saturating_sub(available_bytes);
    if shortfall > 0 {
        format!(
            "Not enough storage: needs {required}, {available} free (free {} more)",
            format_human_bytes(shortfall),
        )
    } else {
        format!("Not enough storage: needs {required}, {available} free")
    }
}

#[cfg(test)]
mod format_tests {
    use super::*;

    #[test]
    fn formats_binary_units_and_insufficient_storage_without_raw_byte_dumps() {
        assert_eq!(format_human_bytes(0), "0 B");
        assert_eq!(format_human_bytes(512), "512 B");
        assert_eq!(format_human_bytes(1536), "1.5 KB");
        assert_eq!(format_human_bytes(512 * BYTES_PER_MB), "512.0 MB");
        assert_eq!(format_human_bytes(4 * BYTES_PER_GB), "4.00 GB");
        assert_eq!(
            format_human_bytes(2 * BYTES_PER_GB + 512 * BYTES_PER_MB),
            "2.50 GB"
        );
        assert_eq!(format_human_bytes(2 * BYTES_PER_TB), "2.00 TB");

        let err = HubError::InsufficientDiskSpace {
            required_bytes: 6 * BYTES_PER_GB + 512 * BYTES_PER_MB,
            available_bytes: 4 * BYTES_PER_GB,
        };
        let rendered = err.to_string();
        assert_eq!(
            rendered,
            "Not enough storage: needs 6.50 GB, 4.00 GB free (free 2.50 GB more)"
        );
        assert!(!rendered.contains("6979321856"));
        assert!(!rendered.contains("4294967296"));

        let equal_msg = format_insufficient_storage_message(BYTES_PER_GB, BYTES_PER_GB);
        assert_eq!(equal_msg, "Not enough storage: needs 1.00 GB, 1.00 GB free");
    }
}
