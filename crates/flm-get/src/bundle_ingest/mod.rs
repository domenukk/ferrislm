//! Mode 1 (`L103.A.1`, `L104.E.1`): `StreamingBundleIngestor` download-time transpose engine.
//!
//! Performs `[9, E, slice_k] -> [E, BUNDLE_BYTES]` streaming transpose with 16 KiB-aligned
//! single-file pre-allocation (`1.00x` disk space, `0` intermediate files) and atomic
//! 64-byte `.repack.cursor` strip-aligned resumption.

mod blocking_io;

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use blocking_io::{
    BundleIngestCheckpointState, BundleIngestStreamState, compute_file_sha256,
    finalize_ingest_blocking, ingest_chunk_blocking, load_initial_cursor_blocking,
    open_resume_dest_file_blocking, persist_partial_progress_blocking,
    scatter_network_payload_slice, u64_to_f64, write_at_all,
};
use flm_safetensors::{ExpertBundleRepackPlan, Header, build_expert_bundle_packed_plan};
use futures::StreamExt;

use crate::{
    bridge::RangeRequestHeaders,
    cancel::DownloadCancel,
    client::HubClient,
    constants::HTTP_STATUS_UNAUTHORIZED,
    error::{HubError, Result},
    sparse::mark_sparse,
    transport::{SlidingStallWatchdog, read_error_body},
    verify::ResumableSha256,
};

/// 8-byte magic identifier at offset `0..8` of every 64-byte `.repack.cursor` file (`L104.E.1`, `L103.A.1`).
pub const REPACK_CURSOR_MAGIC: [u8; 8] = *b"FLMRPK01";

/// Exact byte size of the atomic `.repack.cursor` resume state file (`64` bytes).
pub const REPACK_CURSOR_BYTES: usize = 64;

/// File suffix for the atomic 64-byte strip resume cursor (`<dest>.repack.cursor`).
pub const REPACK_CURSOR_SUFFIX: &str = ".repack.cursor";

/// Default strip window byte interval (`16 MiB`) between `.repack.cursor` checkpoints (`L104.E.1`).
pub const DEFAULT_STRIP_WINDOW_BYTES: u64 = 16 * 1024 * 1024;

/// Initial header range probe size (`256 KiB`, `Range: bytes=0-262143`) when reconstructing plan state (`L103.A.1`).
pub const INITIAL_HEADER_PROBE_BYTES: u64 = 262_144;

/// SHA-256 compression block alignment in bytes (`64` bytes).
const SHA256_BLOCK_ALIGNMENT: u64 = 64;

/// SHA-256 compression block alignment as `usize` (`64` bytes).
const SHA256_BLOCK_ALIGNMENT_USIZE: usize = 64;

/// Highest retry exponent for backoff doubling.
const MAX_BACKOFF_EXPONENT: usize = 4;

/// Fixed 64-byte atomic resume cursor persisted after every strip window (`L104.E.1`, `L103.A.1`).
///
/// Binary layout (`64` bytes little-endian):
/// - `0..8`:   `magic` (`*b"FLMRPK01"`)
/// - `8..16`:  `committed_network_offset: u64` (64-byte block-aligned network byte offset)
/// - `16..24`: `etag_hash: u64` (FNV-1a 64-bit hash of upstream `ETag`)
/// - `24..56`: `sha256_state: [u32; 8]` (32-byte FIPS 180-4 state words at `committed_network_offset`)
/// - `56..64`: `checksum: u64` (FNV-1a 64-bit integrity checksum over bytes `0..56`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepackCursor {
    /// 8-byte magic header (`REPACK_CURSOR_MAGIC`).
    pub magic: [u8; 8],
    /// Network byte offset committed to the destination `EXPERT_BUNDLE_PACKED` file.
    pub committed_network_offset: u64,
    /// 64-bit hash of the upstream HTTP `ETag`.
    pub etag_hash: u64,
    /// 32-byte (`[u32; 8]`) SHA-256 state words at `committed_network_offset`.
    pub sha256_state: [u32; 8],
    /// 64-bit integrity checksum over bytes `0..56`.
    pub checksum: u64,
}

/// Strongly-typed 56-byte checksummed prefix of [`RepackWalCursorWire`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RepackWalCursorPrefixWire {
    magic: [u8; 8],
    committed_network_offset_le: [u8; 8],
    etag_hash_le: [u8; 8],
    sha256_state_le: [[u8; 4]; 8],
}

/// Strongly-typed 64-byte on-disk wire representation for [`RepackCursor`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RepackWalCursorWire {
    prefix: RepackWalCursorPrefixWire,
    checksum_le: [u8; 8],
}

/// Type alias for [`RepackCursor`].
pub type RepackWalCursor = RepackCursor;

impl RepackCursor {
    /// Construct a new validated [`RepackCursor`].
    #[must_use]
    pub fn new(committed_network_offset: u64, etag_hash: u64, sha256_state: [u32; 8]) -> Self {
        let mut cursor = Self {
            magic: REPACK_CURSOR_MAGIC,
            committed_network_offset,
            etag_hash,
            sha256_state,
            checksum: 0,
        };
        let prefix = cursor.to_prefix_wire();
        cursor.checksum = compute_fnv1a_64(bytemuck::bytes_of(&prefix));
        cursor
    }

    /// Compute the 64-bit FNV-1a hash of an optional HTTP `ETag` string.
    #[must_use]
    pub fn compute_etag_hash(etag: Option<&str>) -> u64 {
        match etag.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => compute_fnv1a_64(s.as_bytes()),
            None => 0,
        }
    }

    fn to_prefix_wire(self) -> RepackWalCursorPrefixWire {
        let mut sha256_state_le = [[0u8; 4]; 8];
        for (dst, &word) in sha256_state_le.iter_mut().zip(self.sha256_state.iter()) {
            *dst = word.to_le_bytes();
        }
        RepackWalCursorPrefixWire {
            magic: self.magic,
            committed_network_offset_le: self.committed_network_offset.to_le_bytes(),
            etag_hash_le: self.etag_hash.to_le_bytes(),
            sha256_state_le,
        }
    }

    /// Encode this cursor into its exact 64-byte on-disk representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; REPACK_CURSOR_BYTES] {
        let prefix = self.to_prefix_wire();
        let cksum = compute_fnv1a_64(bytemuck::bytes_of(&prefix));
        let wire = RepackWalCursorWire {
            prefix,
            checksum_le: cksum.to_le_bytes(),
        };
        let mut out = [0u8; REPACK_CURSOR_BYTES];
        out.copy_from_slice(bytemuck::bytes_of(&wire));
        out
    }

    /// Decode and verify a 64-byte `.repack.cursor` buffer.
    ///
    /// # Errors
    /// Returns [`HubError::Io`] if the magic header or checksum is invalid.
    pub fn from_bytes(bytes: &[u8; REPACK_CURSOR_BYTES]) -> Result<Self> {
        let wire = bytemuck::try_from_bytes::<RepackWalCursorWire>(bytes)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string()))
            .map_err(|source| HubError::Io {
                path: PathBuf::from(REPACK_CURSOR_SUFFIX),
                source,
            })?;
        if wire.prefix.magic != REPACK_CURSOR_MAGIC {
            return Err(HubError::Io {
                path: PathBuf::from(REPACK_CURSOR_SUFFIX),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid .repack.cursor magic",
                ),
            });
        }
        let committed_network_offset = u64::from_le_bytes(wire.prefix.committed_network_offset_le);
        let etag_hash = u64::from_le_bytes(wire.prefix.etag_hash_le);
        let mut sha256_state = [0u32; 8];
        for (slot, word_le) in sha256_state
            .iter_mut()
            .zip(wire.prefix.sha256_state_le.iter())
        {
            *slot = u32::from_le_bytes(*word_le);
        }
        let stored_cksum = u64::from_le_bytes(wire.checksum_le);
        let expected_cksum = compute_fnv1a_64(bytemuck::bytes_of(&wire.prefix));
        if stored_cksum != expected_cksum {
            return Err(HubError::Io {
                path: PathBuf::from(REPACK_CURSOR_SUFFIX),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "corrupted .repack.cursor checksum",
                ),
            });
        }
        Ok(Self {
            magic: REPACK_CURSOR_MAGIC,
            committed_network_offset,
            etag_hash,
            sha256_state,
            checksum: stored_cksum,
        })
    }
}

const fn compute_fnv1a_64(mut bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    while let Some((&b, rest)) = bytes.split_first() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        bytes = rest;
    }
    hash
}

/// Receipt returned when [`StreamingBundleIngestor`] finishes transposing and verifying a stream.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleIngestReceipt {
    /// Total upstream network bytes ingested and verified.
    pub network_bytes_ingested: u64,
    /// Final on-disk size of the 16 KiB-aligned `EXPERT_BUNDLE_PACKED` file.
    pub packed_file_bytes: u64,
    /// Peak directory disk usage (`packed_file_bytes + 64 B cursor`).
    pub peak_disk_bytes: u64,
    /// Peak disk usage divided by `packed_file_bytes` (`<= 1.003`).
    pub peak_disk_overhead_ratio: f64,
    /// Verified lowercase hex SHA-256 of the upstream `SEPARATE` stream.
    pub upstream_sha256_hex: String,
    /// Lowercase hex SHA-256 of the written `EXPERT_BUNDLE_PACKED` file on disk.
    pub packed_file_sha256_hex: String,
    /// Number of strip resume checkpoints persisted to `.repack.cursor`.
    pub cursor_checkpoints_written: usize,
    /// Number of times the ingestor resumed from an existing `.repack.cursor`.
    pub resumes_from_cursor: usize,
}

pub(super) fn io_err(path: &Path, source: std::io::Error) -> HubError {
    HubError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn cancel_to_hub_error(cancel: &DownloadCancel, url: &str) -> HubError {
    if cancel.is_paused() {
        HubError::Paused {
            repo: url.to_owned(),
        }
    } else {
        HubError::Cancelled {
            repo: url.to_owned(),
        }
    }
}

async fn sleep_cancellable(delay: Duration, cancel: &mut DownloadCancel, url: &str) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(cancel_to_hub_error(cancel, url));
    }
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(cancel_to_hub_error(cancel, url)),
        () = tokio::time::sleep(delay) => Ok(()),
    }
}

/// Mode 1 (`L103.A.1`, `L104.E.1`): Streaming `[9, E, slice_k] -> [E, BUNDLE_BYTES]` transpose engine.
///
/// Pre-allocates a single 16 KiB-aligned `EXPERT_BUNDLE_PACKED` file once (`1.00x` disk space,
/// `0` intermediate `.safetensors` files) and persists a 64-byte `.repack.cursor` after every strip window.
#[derive(Debug)]
pub struct StreamingBundleIngestor {
    pub(super) dest_path: PathBuf,
    expected_total_bytes: u64,
    expected_sha256: String,
    strip_window_bytes: u64,
    plan: Option<ExpertBundleRepackPlan>,
    cached_etag: Option<String>,
    cursor_checkpoints_written: usize,
    resumes_from_cursor: usize,
    peak_disk_bytes: u64,
    cancel: Option<DownloadCancel>,
}

impl StreamingBundleIngestor {
    /// Create a new [`StreamingBundleIngestor`] targeting `dest_path`.
    #[must_use]
    pub fn new(
        dest_path: impl Into<PathBuf>,
        expected_total_bytes: u64,
        expected_sha256: impl Into<String>,
    ) -> Self {
        Self {
            dest_path: dest_path.into(),
            expected_total_bytes,
            expected_sha256: expected_sha256.into(),
            strip_window_bytes: DEFAULT_STRIP_WINDOW_BYTES,
            plan: None,
            cached_etag: None,
            cursor_checkpoints_written: 0,
            resumes_from_cursor: 0,
            peak_disk_bytes: 0,
            cancel: None,
        }
    }

    pub(super) fn aborted_stub(dest_path: PathBuf) -> Self {
        Self::new(dest_path, 0, String::new())
    }

    /// Attach a cooperative [`DownloadCancel`] token respected during `Retry-After` waits,
    /// exponential backoff sleeps, and chunk streaming.
    #[must_use]
    pub fn with_cancel(mut self, cancel: DownloadCancel) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Override the strip window byte interval between atomic 64-byte `.repack.cursor` commits.
    /// Rounded down to a multiple of `64` bytes (`SHA256_BLOCK_ALIGNMENT`).
    #[must_use]
    pub const fn with_strip_window_bytes(mut self, strip_window_bytes: u64) -> Self {
        let aligned = if strip_window_bytes < SHA256_BLOCK_ALIGNMENT {
            SHA256_BLOCK_ALIGNMENT
        } else {
            strip_window_bytes & !(SHA256_BLOCK_ALIGNMENT - 1)
        };
        self.strip_window_bytes = aligned;
        self
    }

    /// Path to the 64-byte `.repack.cursor` sidecar file (`<dest_path>.repack.cursor`).
    #[must_use]
    pub fn cursor_path(&self) -> PathBuf {
        PathBuf::from(format!(
            "{}{REPACK_CURSOR_SUFFIX}",
            self.dest_path.display()
        ))
    }

    pub(super) fn verify_ingest_paths_not_symlinks(&self) -> Result<()> {
        crate::ollama_pull_io::reject_if_symlink(
            &self.dest_path,
            "refusing to read or write symlink StreamingBundleIngestor dest_path",
        )?;
        let mut ancestor = self.dest_path.parent();
        while let Some(dir) = ancestor {
            if dir.as_os_str().is_empty() {
                break;
            }
            crate::ollama_pull_io::reject_if_symlink(
                dir,
                "refusing to traverse symlink parent directory in StreamingBundleIngestor",
            )?;
            ancestor = dir.parent();
        }
        let cpath = self.cursor_path();
        crate::ollama_pull_io::reject_if_symlink(
            &cpath,
            "refusing to read or overwrite symlink .repack.cursor",
        )?;
        let tmp_cpath = PathBuf::from(format!("{}.tmp", cpath.display()));
        crate::ollama_pull_io::reject_if_symlink(
            &tmp_cpath,
            "refusing to write symlink .repack.cursor.tmp",
        )?;
        Ok(())
    }

    /// Load and verify the 64-byte `.repack.cursor` sidecar if present on disk.
    ///
    /// # Errors
    /// Returns [`HubError::Io`] if the cursor file exists and is corrupted or is a symlink.
    pub fn load_cursor(&self) -> Result<Option<RepackCursor>> {
        self.verify_ingest_paths_not_symlinks()?;
        let cpath = self.cursor_path();
        if !cpath.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&cpath).map_err(|e| io_err(&cpath, e))?;
        if bytes.len() != REPACK_CURSOR_BYTES {
            return Err(io_err(
                &cpath,
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        ".repack.cursor must be {REPACK_CURSOR_BYTES} B, found {} B",
                        bytes.len()
                    ),
                ),
            ));
        }
        let arr: [u8; REPACK_CURSOR_BYTES] = bytes
            .try_into()
            .map_err(|_v| io_err(&cpath, std::io::Error::other("cursor array length")))?;
        RepackCursor::from_bytes(&arr).map(Some)
    }

    /// Persist a 64-byte [`RepackCursor`] atomically to `<dest_path>.repack.cursor`.
    ///
    /// # Errors
    /// Returns [`HubError::Io`] on disk write, symlink detection, or rename failure.
    pub fn save_cursor(&mut self, cursor: &RepackCursor) -> Result<()> {
        self.verify_ingest_paths_not_symlinks()?;
        let cpath = self.cursor_path();
        let tmp_path = PathBuf::from(format!("{}.tmp", cpath.display()));
        let raw = cursor.to_bytes();
        {
            let mut f = File::create(&tmp_path).map_err(|e| io_err(&tmp_path, e))?;
            f.write_all(&raw).map_err(|e| io_err(&tmp_path, e))?;
            f.sync_data().map_err(|e| io_err(&tmp_path, e))?;
        }
        crate::ollama_pull_io::reject_if_symlink(
            &cpath,
            "refusing to rename .repack.cursor over symlink",
        )?;
        fs::rename(&tmp_path, &cpath).map_err(|e| io_err(&cpath, e))?;
        self.cursor_checkpoints_written = self.cursor_checkpoints_written.saturating_add(1);
        let dest_len = fs::metadata(&self.dest_path).map_or(0, |m| m.len());
        self.peak_disk_bytes = self
            .peak_disk_bytes
            .max(dest_len.saturating_add(REPACK_CURSOR_BYTES as u64));
        Ok(())
    }

    /// Remove `<dest_path>.repack.cursor` upon completion or reset.
    pub fn remove_cursor(&self) {
        let cpath = self.cursor_path();
        if let Err(sym_err) =
            crate::ollama_pull_io::reject_if_symlink(&cpath, "refusing to unlink symlink cursor")
        {
            tracing::warn!(path = %cpath.display(), error = %sym_err, "Refusing to remove symlink .repack.cursor");
            return;
        }
        if cpath.exists()
            && let Err(err) = fs::remove_file(&cpath)
        {
            tracing::debug!(path = %cpath.display(), error = %err, "Failed removing .repack.cursor");
        }
    }

    /// Prepare `Range` and `If-Range` request headers from the on-disk `.repack.cursor` (`L104.E.1`).
    ///
    /// # Errors
    /// Returns [`HubError`] if `.repack.cursor` is corrupted.
    pub fn prepare_resume_headers(&self, etag: Option<&str>) -> Result<RangeRequestHeaders> {
        let effective_etag = etag.or(self.cached_etag.as_deref());
        if let Some(cursor) = self.load_cursor()?
            && cursor.committed_network_offset > 0
            && cursor.committed_network_offset < self.expected_total_bytes
        {
            return Ok(RangeRequestHeaders::for_resume(
                cursor.committed_network_offset,
                effective_etag,
            ));
        }
        Ok(RangeRequestHeaders::for_resume(0, None))
    }

    fn ensure_plan_from_header_bytes(
        &mut self,
        header_bytes: &[u8],
    ) -> Result<ExpertBundleRepackPlan> {
        if let Some(existing) = &self.plan {
            return Ok(existing.clone());
        }
        let header =
            Header::parse_with_u64_len(header_bytes, self.expected_total_bytes).map_err(|err| {
                HubError::Io {
                    path: self.dest_path.clone(),
                    source: std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string()),
                }
            })?;
        let plan = build_expert_bundle_packed_plan(&header).map_err(|err| HubError::Io {
            path: self.dest_path.clone(),
            source: std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string()),
        })?;
        self.plan = Some(plan.clone());
        Ok(plan)
    }

    /// Download and stream-transpose a `SEPARATE` `.safetensors` URL directly into `self.dest_path`
    /// (`EXPERT_BUNDLE_PACKED`), automatically retrying across TCP drops, `10s` stalls, `429 Retry-After`,
    /// and `If-Range` `ETag` rotations using the 64-byte `.repack.cursor` (`L104.E.1`, `L103.A.1`).
    ///
    /// # Errors
    /// Returns [`HubError`] if retries are exhausted, cancelled, or the final SHA-256 checksum mismatches.
    pub async fn download_and_transpose_url(
        &mut self,
        client: &HubClient,
        url: &str,
    ) -> Result<BundleIngestReceipt> {
        let cancel = self.cancel.clone().unwrap_or_else(DownloadCancel::never);
        self.download_and_transpose_url_with_cancel(client, url, &cancel)
            .await
    }

    /// Download and stream-transpose `url` into `self.dest_path` with an explicit cooperative
    /// [`DownloadCancel`] token interrupting `Retry-After`, retry backoff, and chunk streaming.
    ///
    /// # Errors
    /// Returns [`HubError`] if cancelled/paused, retries are exhausted, or SHA-256 verification fails.
    pub async fn download_and_transpose_url_with_cancel(
        &mut self,
        client: &HubClient,
        url: &str,
        cancel: &DownloadCancel,
    ) -> Result<BundleIngestReceipt> {
        let mut cancel_tok = cancel.clone();
        let mut attempt = 0usize;
        loop {
            if cancel_tok.is_cancelled() {
                return Err(cancel_to_hub_error(&cancel_tok, url));
            }
            attempt = attempt.saturating_add(1);
            match self
                .execute_single_http_ingest_attempt(client, url, &mut cancel_tok)
                .await
            {
                Ok(receipt) => return Ok(receipt),
                Err(err) => {
                    if matches!(
                        err,
                        HubError::ChecksumMismatch { .. }
                            | HubError::AuthRequired { .. }
                            | HubError::Cancelled { .. }
                            | HubError::Paused { .. }
                    ) || attempt >= client.config().max_retries
                    {
                        return Err(err);
                    }
                    let exp = 1u64 << attempt.min(MAX_BACKOFF_EXPONENT);
                    let backoff_ms = client.config().retry_backoff_ms.saturating_mul(exp);
                    sleep_cancellable(Duration::from_millis(backoff_ms), &mut cancel_tok, url)
                        .await?;
                }
            }
        }
    }

    async fn fetch_header_plan_if_missing(
        &mut self,
        client: &HubClient,
        url: &str,
    ) -> Result<ExpertBundleRepackPlan> {
        if let Some(plan) = &self.plan {
            return Ok(plan.clone());
        }
        let probe_end = INITIAL_HEADER_PROBE_BYTES
            .min(self.expected_total_bytes)
            .saturating_sub(1);
        let idle_ms = client
            .config()
            .request_timeout_ms
            .unwrap_or_else(|| client.config().chunk_idle_timeout_ms)
            .max(1);
        let idle_dur = Duration::from_millis(idle_ms);

        let mut req = client
            .http_client()
            .get(url)
            .header(http::header::RANGE, format!("bytes=0-{probe_end}"));
        if let Some(token) = client.config().hub_token_for_url(url) {
            req = req.bearer_auth(token.as_str());
        }
        let resp = tokio::time::timeout(idle_dur, req.send())
            .await
            .map_err(|_e| HubError::Network {
                url: url.to_owned(),
                details: "header probe timeout".to_owned(),
            })?
            .map_err(|e| HubError::Network {
                url: url.to_owned(),
                details: e.to_string(),
            })?;
        if resp.status().as_u16() == HTTP_STATUS_UNAUTHORIZED {
            return Err(HubError::AuthRequired {
                repo: url.to_owned(),
            });
        }
        if !resp.status().is_success() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            let status = resp.status().as_u16();
            let body = read_error_body(resp).await;
            return Err(HubError::Http {
                status,
                url: url.to_owned(),
                message: body,
            });
        }
        let probe_bytes = tokio::time::timeout(idle_dur, resp.bytes())
            .await
            .map_err(|_e| HubError::Network {
                url: url.to_owned(),
                details: "header probe body timeout".to_owned(),
            })?
            .map_err(|e| HubError::Network {
                url: url.to_owned(),
                details: e.to_string(),
            })?;
        self.ensure_plan_from_header_bytes(&probe_bytes)
    }

    async fn open_ingest_http_response(
        &mut self,
        client: &HubClient,
        url: &str,
        mut cursor_opt: Option<RepackCursor>,
        mut start_offset: u64,
        cancel: &mut DownloadCancel,
    ) -> Result<(reqwest::Response, Option<RepackCursor>, u64, u64)> {
        let idle_ms = client
            .config()
            .request_timeout_ms
            .unwrap_or_else(|| client.config().chunk_idle_timeout_ms)
            .max(1);
        let idle_dur = Duration::from_millis(idle_ms);

        let mut req = client.http_client().get(url);
        if let Some(token) = client.config().hub_token_for_url(url) {
            req = req.bearer_auth(token.as_str());
        }
        if start_offset > 0 {
            req = req.header(http::header::RANGE, format!("bytes={start_offset}-"));
            if let Some(etag) = self.cached_etag.as_deref().filter(|s| !s.trim().is_empty()) {
                req = req.header(http::header::IF_RANGE, etag);
            }
        }

        let resp = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(cancel_to_hub_error(cancel, url)),
            timed = tokio::time::timeout(idle_dur, req.send()) => timed
                .map_err(|_e| HubError::Network {
                    url: url.to_owned(),
                    details: format!("ingest header stall timeout after {idle_ms} ms"),
                })?
                .map_err(|e| HubError::Network {
                    url: url.to_owned(),
                    details: e.to_string(),
                })?,
        };

        let status = resp.status();
        if status.as_u16() == HTTP_STATUS_UNAUTHORIZED {
            return Err(HubError::AuthRequired {
                repo: url.to_owned(),
            });
        }
        if status == http::StatusCode::TOO_MANY_REQUESTS
            || status == http::StatusCode::SERVICE_UNAVAILABLE
        {
            if let Some(val) = resp.headers().get(http::header::RETRY_AFTER)
                && let Ok(text) = val.to_str()
                && let Ok(secs) = text.trim().parse::<u64>()
            {
                let delay_ms = secs
                    .saturating_mul(1000)
                    .min(client.config().max_retry_duration_ms);
                sleep_cancellable(Duration::from_millis(delay_ms), cancel, url).await?;
            }
            let body = read_error_body(resp).await;
            return Err(HubError::Http {
                status: status.as_u16(),
                url: url.to_owned(),
                message: body,
            });
        }

        let response_etag = resp
            .headers()
            .get(http::header::ETAG)
            .and_then(|v| match v.to_str() {
                Ok(s) => Some(s.to_owned()),
                Err(err) => {
                    tracing::debug!(error = %err, "non-UTF-8 ETag header in bundle_ingest; ignoring");
                    None
                }
            })
            .or_else(|| self.cached_etag.clone());
        let response_etag_hash = RepackCursor::compute_etag_hash(response_etag.as_deref());

        if start_offset > 0
            && (status == http::StatusCode::OK
                || cursor_opt.is_some_and(|c| {
                    c.etag_hash != 0 && response_etag_hash != 0 && c.etag_hash != response_etag_hash
                }))
        {
            let tmp_ingestor = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
            let fallback_path = tmp_ingestor.dest_path.clone();
            *self = tokio::task::spawn_blocking(move || {
                tmp_ingestor.remove_cursor();
                tmp_ingestor
            })
            .await
            .unwrap_or_else(|_join_err| Self::aborted_stub(fallback_path));
            self.plan = None;
            cursor_opt = None;
            start_offset = 0;
        } else if !status.is_success() && status != http::StatusCode::PARTIAL_CONTENT {
            let body = read_error_body(resp).await;
            return Err(HubError::Http {
                status: status.as_u16(),
                url: url.to_owned(),
                message: body,
            });
        }

        if let Some(etag_str) = &response_etag {
            self.cached_etag = Some(etag_str.clone());
        }
        Ok((resp, cursor_opt, start_offset, response_etag_hash))
    }

    pub(super) fn try_initialize_dest_file_from_header_buf(
        &mut self,
        header_buf: &[u8],
        url: &str,
    ) -> Result<Option<File>> {
        if header_buf.len() < flm_safetensors::SAFETENSORS_HEADER_LEN_PREFIX_BYTES {
            return Ok(None);
        }
        let prefix =
            flm_safetensors::SafetensorsHeaderPrefix::parse_prefix(header_buf).map_err(|err| {
                HubError::Network {
                    url: url.to_owned(),
                    details: err.to_string(),
                }
            })?;
        let target_hdr_end =
            usize::try_from(prefix.data_section_offset()).map_err(|err| HubError::Network {
                url: url.to_owned(),
                details: format!("invalid safetensors header length: {err}"),
            })?;
        let Some(hdr_prefix) = header_buf.get(..target_hdr_end) else {
            return Ok(None);
        };

        let plan = self.ensure_plan_from_header_bytes(hdr_prefix)?;
        self.verify_ingest_paths_not_symlinks()?;
        if (plan.packed_header_bytes.len() as u64) > plan.packed_total_bytes {
            return Err(HubError::InvalidManifest {
                reason: "packed_header_bytes length exceeds packed_total_bytes".to_owned(),
            });
        }
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&self.dest_path)
            .map_err(|e| io_err(&self.dest_path, e))?;
        let sparse_mark = mark_sparse(&f, &self.dest_path)?;
        tracing::debug!(path = %self.dest_path.display(), ?sparse_mark, "bundle blob sparse preallocation");
        f.set_len(plan.packed_total_bytes)
            .map_err(|e| io_err(&self.dest_path, e))?;
        write_at_all(&f, 0, &plan.packed_header_bytes, &self.dest_path)?;
        self.peak_disk_bytes = self.peak_disk_bytes.max(plan.packed_total_bytes);
        Ok(Some(f))
    }

    async fn execute_single_http_ingest_attempt(
        &mut self,
        client: &HubClient,
        url: &str,
        cancel: &mut DownloadCancel,
    ) -> Result<BundleIngestReceipt> {
        let taken = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
        let initial_cursor = match load_initial_cursor_blocking(taken).await {
            Ok((returned, cursor)) => {
                *self = returned;
                cursor
            }
            Err(boxed) => {
                let (returned, err) = *boxed;
                *self = returned;
                return Err(err);
            }
        };
        let initial_offset = initial_cursor.map_or(0, |c| c.committed_network_offset);

        if initial_offset > 0 && self.plan.is_none() {
            let _plan = self.fetch_header_plan_if_missing(client, url).await?;
        }

        let (resp, cursor_opt, start_offset, response_etag_hash) = self
            .open_ingest_http_response(client, url, initial_cursor, initial_offset, cancel)
            .await?;

        let hasher = if let Some(cursor) = cursor_opt
            && start_offset > 0
        {
            self.resumes_from_cursor = self.resumes_from_cursor.saturating_add(1);
            ResumableSha256::from_checkpoint(cursor.sha256_state, start_offset)
        } else {
            ResumableSha256::new()
        };

        let taken_for_open = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
        let dest_file_opt = match open_resume_dest_file_blocking(taken_for_open, start_offset).await
        {
            Ok((returned, f_opt)) => {
                *self = returned;
                f_opt
            }
            Err(boxed) => {
                let (returned, err) = *boxed;
                *self = returned;
                return Err(err);
            }
        };

        let checkpoint_state = hasher.state_words();
        let mut st = BundleIngestStreamState {
            dest_file_opt,
            header_buf: Vec::new(),
            pending_block_buf: Vec::with_capacity(128),
            hasher,
            last_checkpoint_offset: start_offset,
            cp: BundleIngestCheckpointState {
                current_offset: start_offset,
                start_offset,
                checkpoint_offset: start_offset,
                response_etag_hash,
                checkpoint_state,
            },
        };

        let mut watchdog = SlidingStallWatchdog::from_config(client.config());
        let mut stream = resp.bytes_stream();
        let owned_url = url.to_owned();

        loop {
            let next_res = tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    let cancel_err = cancel_to_hub_error(cancel, url);
                    let taken_p = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
                    match persist_partial_progress_blocking(taken_p, st).await {
                        Ok(returned) => *self = returned,
                        Err(boxed) => {
                            let (returned, io_e) = *boxed;
                            *self = returned;
                            tracing::debug!(error = %io_e, "failed persisting partial bundle progress on cancel");
                        }
                    }
                    return Err(cancel_err);
                }
                timed = tokio::time::timeout(watchdog.chunk_idle_timeout(), stream.next()) => timed,
            };
            let Some(chunk_res) = (match next_res {
                Ok(opt) => opt,
                Err(elapsed) => {
                    tracing::debug!(error = %elapsed, "chunk idle timeout elapsed during bundle ingest");
                    let stall_offset = st.cp.current_offset;
                    let taken_p =
                        std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
                    match persist_partial_progress_blocking(taken_p, st).await {
                        Ok(returned) => *self = returned,
                        Err(boxed) => {
                            let (returned, err) = *boxed;
                            *self = returned;
                            return Err(err);
                        }
                    }
                    return Err(HubError::Network {
                        url: url.to_owned(),
                        details: format!(
                            "StreamingBundleIngestor chunk stall timeout after {} ms at offset {stall_offset}",
                            watchdog.chunk_idle_timeout().as_millis(),
                        ),
                    });
                }
            }) else {
                break;
            };

            let chunk = match chunk_res {
                Ok(c) => c,
                Err(err) => {
                    let taken_p =
                        std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
                    match persist_partial_progress_blocking(taken_p, st).await {
                        Ok(returned) => *self = returned,
                        Err(boxed) => {
                            let (returned, persist_err) = *boxed;
                            *self = returned;
                            return Err(persist_err);
                        }
                    }
                    return Err(HubError::Network {
                        url: url.to_owned(),
                        details: format!("StreamingBundleIngestor stream error: {err}"),
                    });
                }
            };
            watchdog.record_chunk(chunk.len(), url)?;
            let taken_chunk = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
            match ingest_chunk_blocking(taken_chunk, st, chunk, owned_url.clone()).await {
                Ok((returned, next_st)) => {
                    *self = returned;
                    st = next_st;
                }
                Err(boxed) => {
                    let (returned, err) = *boxed;
                    *self = returned;
                    return Err(err);
                }
            }
        }

        let taken_fin = std::mem::replace(self, Self::aborted_stub(self.dest_path.clone()));
        match finalize_ingest_blocking(taken_fin, st).await {
            Ok((returned, receipt)) => {
                *self = returned;
                Ok(receipt)
            }
            Err(boxed) => {
                let (returned, err) = *boxed;
                *self = returned;
                Err(err)
            }
        }
    }

    pub(super) fn persist_partial_progress(&mut self, st: &BundleIngestStreamState) -> Result<()> {
        if let Some(f) = &st.dest_file_opt {
            f.sync_data().map_err(|e| io_err(&self.dest_path, e))?;
        }
        if st.cp.checkpoint_offset > st.cp.start_offset {
            let cursor = RepackCursor::new(
                st.cp.checkpoint_offset,
                st.cp.response_etag_hash,
                st.cp.checkpoint_state,
            );
            self.save_cursor(&cursor)?;
        }
        Ok(())
    }

    pub(super) fn ingest_stream_chunk(
        &mut self,
        st: &mut BundleIngestStreamState,
        chunk: &[u8],
        url: &str,
    ) -> Result<()> {
        let (slice_to_process, slice_net_offset): (&[u8], u64) = if st.dest_file_opt.is_none() {
            st.header_buf.extend_from_slice(chunk);
            st.cp.current_offset += chunk.len() as u64;
            let Some(f) = self.try_initialize_dest_file_from_header_buf(&st.header_buf, url)?
            else {
                return Ok(());
            };
            st.dest_file_opt = Some(f);
            (&st.header_buf, 0)
        } else {
            let prev_offset = st.cp.current_offset;
            st.cp.current_offset += chunk.len() as u64;
            (chunk, prev_offset)
        };

        if let (Some(plan), Some(dest_file)) = (&self.plan, &st.dest_file_opt) {
            scatter_network_payload_slice(
                plan,
                dest_file,
                &self.dest_path,
                slice_net_offset,
                slice_to_process,
            )?;

            st.pending_block_buf.extend_from_slice(slice_to_process);
            let full_blocks_len = st.pending_block_buf.len() & !(SHA256_BLOCK_ALIGNMENT_USIZE - 1);
            if full_blocks_len > 0 {
                if let Some(block_slice) = st.pending_block_buf.get(..full_blocks_len) {
                    st.hasher.update(block_slice);
                }
                st.pending_block_buf.drain(..full_blocks_len);
                if st.hasher.total_bytes() >= plan.separate_payload_base {
                    st.cp.checkpoint_offset = st.hasher.total_bytes();
                    st.cp.checkpoint_state = st.hasher.state_words();
                }
            }

            if st.cp.checkpoint_offset
                >= st
                    .last_checkpoint_offset
                    .saturating_add(self.strip_window_bytes)
            {
                dest_file
                    .sync_data()
                    .map_err(|e| io_err(&self.dest_path, e))?;
                let cursor = RepackCursor::new(
                    st.cp.checkpoint_offset,
                    st.cp.response_etag_hash,
                    st.cp.checkpoint_state,
                );
                self.save_cursor(&cursor)?;
                st.last_checkpoint_offset = st.cp.checkpoint_offset;
            }
        }
        Ok(())
    }

    pub(super) fn finalize_bundle_ingest(
        &mut self,
        dest_file_opt: Option<&File>,
        hasher: ResumableSha256,
        state: BundleIngestCheckpointState,
    ) -> Result<BundleIngestReceipt> {
        let BundleIngestCheckpointState {
            current_offset,
            start_offset,
            checkpoint_offset,
            response_etag_hash,
            checkpoint_state,
        } = state;
        if current_offset != self.expected_total_bytes {
            if let Some(f) = dest_file_opt {
                f.sync_data().map_err(|e| io_err(&self.dest_path, e))?;
            }
            if checkpoint_offset > start_offset {
                let cursor =
                    RepackCursor::new(checkpoint_offset, response_etag_hash, checkpoint_state);
                self.save_cursor(&cursor)?;
            }
            return Err(HubError::IncompleteDownload {
                path: self.dest_path.display().to_string(),
                received: current_offset,
                expected: self.expected_total_bytes,
            });
        }

        let actual_sha256 = hasher.finalize_hex();
        if !actual_sha256.eq_ignore_ascii_case(&self.expected_sha256) {
            self.remove_cursor();
            return Err(HubError::ChecksumMismatch {
                path: self.dest_path.display().to_string(),
                expected: self.expected_sha256.clone(),
                actual: actual_sha256,
            });
        }

        let packed_file_bytes = if let Some(f) = dest_file_opt {
            f.sync_all().map_err(|e| io_err(&self.dest_path, e))?;
            f.metadata().map_err(|e| io_err(&self.dest_path, e))?.len()
        } else {
            0
        };
        self.remove_cursor();
        self.verify_ingest_paths_not_symlinks()?;

        let packed_file_sha256_hex = compute_file_sha256(&self.dest_path)?;
        let peak_disk_overhead_ratio = if packed_file_bytes > 0 {
            u64_to_f64(self.peak_disk_bytes.max(packed_file_bytes)) / u64_to_f64(packed_file_bytes)
        } else {
            1.0
        };

        Ok(BundleIngestReceipt {
            network_bytes_ingested: current_offset,
            packed_file_bytes,
            peak_disk_bytes: self.peak_disk_bytes.max(packed_file_bytes),
            peak_disk_overhead_ratio,
            upstream_sha256_hex: actual_sha256,
            packed_file_sha256_hex,
            cursor_checkpoints_written: self.cursor_checkpoints_written,
            resumes_from_cursor: self.resumes_from_cursor,
        })
    }
}
