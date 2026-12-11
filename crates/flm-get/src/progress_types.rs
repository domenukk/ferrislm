//! Granular progress frames and Rust-layer status/CLI formatting for `flm-get` (`L67.4.1`, `L84.D.1`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Bytes per mebibyte (`1024^2`) for human-readable speed and offset formatting.
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Bytes per gibibyte (`1024^3`) for human-readable size formatting.
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Granular progress frames emitted during model repository acquisition.
///
/// All human-readable status lines, badges, and CLI warning/progress lines are formatted
/// directly in this Rust type so `flm-cli` and Flutter UI render a single source of truth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HubDownloadProgress {
    /// Querying repository file tree manifest from hub API.
    FetchingManifest {
        /// Repository identifier.
        repo: String,
    },
    /// Continuing an interrupted download from an existing `.part` file on disk via HTTP `Range`.
    Resuming {
        /// Relative path of the file being resumed.
        current_file: String,
        /// 1-based index of the file in the repository manifest.
        file_index: usize,
        /// Total number of files in the repository manifest.
        total_files: usize,
        /// Bytes already present in the `.part` file on disk (`Range: bytes=<resumed_file_bytes>-`).
        resumed_file_bytes: u64,
        /// Expected total size of this file in bytes.
        file_total_bytes: u64,
        /// Cumulative bytes already accounted for across the entire repository.
        done_bytes: u64,
        /// Total expected bytes across all repository files.
        total_bytes: u64,
    },
    /// Active network transfer in progress.
    Downloading {
        /// Relative path of the file currently being transferred.
        current_file: String,
        /// 1-based index of the current file.
        file_index: usize,
        /// Total number of files to download in the repository.
        total_files: usize,
        /// Cumulative bytes downloaded across all repository files.
        done_bytes: u64,
        /// Total expected bytes across all repository files.
        total_bytes: u64,
        /// Measured download throughput in bytes per second.
        bytes_per_s: f64,
        /// Estimated seconds remaining based on measured throughput.
        eta_secs: Option<u64>,
    },
    /// Transient network/HTTP failure or stall encountered during download; backing off before HTTP `Range` resume.
    Retrying {
        /// Relative path of the file (or repository manifest) being retried.
        current_file: String,
        /// 1-based retry attempt number (`1..=max_retries`).
        attempt: u32,
        /// Maximum configured retry attempts.
        max_retries: u32,
        /// Backoff delay in milliseconds before the next `Range` request is issued.
        next_retry_in_ms: u64,
        /// Byte offset from which the file transfer will resume (`Range: bytes=<resume_offset>-`).
        resume_offset: u64,
        /// Cumulative bytes downloaded across the repository so far.
        done_bytes: u64,
        /// Total expected bytes across all repository files.
        total_bytes: u64,
        /// Concrete diagnostic reason for the retry (`HTTP 503 Service Unavailable`, stream stall, connection reset, etc.).
        reason: String,
    },
    /// Cryptographic integrity verification pass on an existing or downloaded file.
    Verifying {
        /// Relative path of the file being hashed.
        current_file: String,
        /// Bytes hashed so far.
        bytes_done: u64,
        /// Total bytes to hash.
        bytes_total: u64,
    },
    /// All repository files are downloaded, verified, and ready on disk.
    Ready {
        /// Local filesystem directory containing the model.
        path: PathBuf,
        /// Total disk footprint in bytes.
        bytes_on_disk: u64,
        /// Number of files verified in the repository.
        files_count: usize,
    },
    /// Acquisition or verification failed.
    Failed {
        /// Diagnostic failure description.
        error: String,
    },
}

impl HubDownloadProgress {
    /// Returns `true` when the download is in an active backoff/retry loop or terminal error state.
    #[must_use]
    pub const fn is_degraded_or_retrying(&self) -> bool {
        matches!(self, Self::Retrying { .. } | Self::Failed { .. })
    }

    /// Returns `true` when the event is a state-transition notice (`FetchingManifest`, `Resuming`, `Retrying`, `Ready`, `Failed`)
    /// that must never be dropped or throttled by terminal or UI progress rate limiters.
    #[must_use]
    pub const fn is_unthrottled_milestone(&self) -> bool {
        matches!(
            self,
            Self::FetchingManifest { .. }
                | Self::Resuming { .. }
                | Self::Retrying { .. }
                | Self::Ready { .. }
                | Self::Failed { .. }
        )
    }

    /// Canonical `snake_case` phase discriminator.
    #[must_use]
    pub const fn phase_kind_str(&self) -> &'static str {
        match self {
            Self::FetchingManifest { .. } => "fetching_manifest",
            Self::Resuming { .. } => "resuming",
            Self::Downloading { .. } => "downloading",
            Self::Retrying { .. } => "retrying",
            Self::Verifying { .. } => "verifying",
            Self::Ready { .. } => "ready",
            Self::Failed { .. } => "failed",
        }
    }

    /// Short pill/badge label for CLI and UI status indicators.
    #[must_use]
    pub fn badge_label(&self) -> String {
        match self {
            Self::FetchingManifest { .. } => "Manifest".to_owned(),
            Self::Resuming {
                file_index,
                total_files,
                ..
            } => format!("Resume {file_index}/{total_files}"),
            Self::Downloading {
                file_index,
                total_files,
                ..
            } => format!("File {file_index}/{total_files}"),
            Self::Retrying {
                attempt,
                max_retries,
                ..
            } => format!("Retry {attempt}/{max_retries}"),
            Self::Verifying { .. } => "Verifying SHA-256".to_owned(),
            Self::Ready { .. } => "Ready".to_owned(),
            Self::Failed { .. } => "Failed".to_owned(),
        }
    }

    /// Formats the primary human-readable status line in Rust for both CLI and UI consumers.
    #[must_use]
    pub fn format_status_line(&self) -> String {
        match self {
            Self::FetchingManifest { repo } => {
                format!("Fetching repository manifest for {repo}...")
            }
            Self::Resuming {
                current_file,
                file_index,
                total_files,
                resumed_file_bytes,
                file_total_bytes,
                ..
            } => {
                let resumed_mib = u64_to_f64(*resumed_file_bytes) / BYTES_PER_MIB;
                let total_mib = u64_to_f64(*file_total_bytes) / BYTES_PER_MIB;
                let pct = if *file_total_bytes > 0 {
                    (u64_to_f64(*resumed_file_bytes) / u64_to_f64(*file_total_bytes)) * 100.0
                } else {
                    0.0
                };
                format!(
                    "Continuing [{file_index}/{total_files}] {current_file} from {resumed_mib:.2} / {total_mib:.2} MiB ({pct:.1}% on disk)..."
                )
            }
            Self::Downloading {
                current_file,
                file_index,
                total_files,
                done_bytes,
                total_bytes,
                bytes_per_s,
                eta_secs,
            } => {
                let done_gib = u64_to_f64(*done_bytes) / BYTES_PER_GIB;
                let total_gib = u64_to_f64(*total_bytes) / BYTES_PER_GIB;
                let pct = if *total_bytes > 0 {
                    (u64_to_f64(*done_bytes) / u64_to_f64(*total_bytes)) * 100.0
                } else {
                    0.0
                };
                let speed_mib = bytes_per_s / BYTES_PER_MIB;
                let eta_str = match eta_secs {
                    Some(s) => format!("{s}s"),
                    None => "--".to_owned(),
                };
                format!(
                    "[{file_index}/{total_files}] {current_file:<40} {done_gib:>6.2} / {total_gib:<6.2} GiB ({pct:>5.1}%) | {speed_mib:>6.1} MiB/s | ETA {eta_str}"
                )
            }
            Self::Retrying {
                current_file,
                attempt,
                max_retries,
                next_retry_in_ms,
                resume_offset,
                reason,
                ..
            } => {
                let resume_mib = u64_to_f64(*resume_offset) / BYTES_PER_MIB;
                format!(
                    "Server unavailable / stream interrupted on {current_file} ({reason}) — retry {attempt}/{max_retries} in {next_retry_in_ms}ms (HTTP Range resume at {resume_mib:.2} MiB)..."
                )
            }
            Self::Verifying {
                current_file,
                bytes_done,
                bytes_total,
            } => {
                let pct = if *bytes_total > 0 {
                    (u64_to_f64(*bytes_done) / u64_to_f64(*bytes_total)) * 100.0
                } else {
                    100.0
                };
                format!("Verifying SHA-256 for {current_file}: {pct:.1}%")
            }
            Self::Ready {
                path,
                bytes_on_disk,
                files_count,
            } => {
                let total_gib = u64_to_f64(*bytes_on_disk) / BYTES_PER_GIB;
                format!(
                    "Download complete: {files_count} files ({total_gib:.2} GiB) saved to {}",
                    path.display()
                )
            }
            Self::Failed { error } => {
                format!("Download failed: {error}")
            }
        }
    }

    /// Formats the canonical CLI status/warning line in Rust.
    #[must_use]
    pub fn format_cli_line(&self) -> String {
        match self {
            Self::Retrying { .. } => {
                format!(
                    "⚠ [flm-get · {}] {}",
                    self.badge_label(),
                    self.format_status_line()
                )
            }
            Self::Resuming { .. } => {
                format!(
                    "↻ [flm-get · {}] {}",
                    self.badge_label(),
                    self.format_status_line()
                )
            }
            _ => self.format_status_line(),
        }
    }
}

const U32_RADIX_F64: f64 = 4_294_967_296.0;

#[inline]
fn u64_to_f64(val: u64) -> f64 {
    let hi = (val >> 32) as u32;
    let lo = (val & 0xFFFF_FFFF) as u32;
    f64::from(hi) * U32_RADIX_F64 + f64::from(lo)
}
