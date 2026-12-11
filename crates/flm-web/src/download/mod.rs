//! Resumable HTTP Range download manager streaming to OPFS (L21.13, L21.25, `docs/design/gpu_and_streaming.md` §21.4).
//!
//! # Cross-Origin Resource Sharing (CORS) & Range Requirements
//!
//! Browsers executing in-browser WebAssembly run under strict CORS security policies.
//! Checkpoint hosts serving model artefacts MUST provide the following response headers:
//!
//! - `Access-Control-Allow-Origin: *` (or specific application origin)
//! - `Accept-Ranges: bytes` (required for resumption and partial chunk streaming)
//! - `Access-Control-Expose-Headers: Content-Length, Content-Range, Accept-Ranges, ETag`
//!
//! When `Accept-Ranges` is omitted or ranged requests return `200 OK` instead of `206 Partial Content`,
//! [`DownloadManager`] raises [`WebError::RangeNotSupported`]. In self-hosted or restricted origin
//! deployments where upstream CORS cannot be configured, a same-origin reverse-proxy proxying
//! the upstream host must be deployed next to the web application.

use std::sync::Arc;

use sha2::{Digest, Sha256};

pub use crate::download_config::{
    DEFAULT_CHUNK_SIZE_BYTES, DEFAULT_HF_HUB_BASE_URL, DEFAULT_MAX_RETRIES, DownloadConfig,
    DownloadOptions,
};
use crate::{
    error::{Result, WebError},
    manifest::{ModelManifest, VerifiedManifestExt},
    opfs_handle::OpfsSyncHandle,
    quota::{StorageQuotaInfo, StorageQuotaManager},
    storage::{OpfsHandleMultiplexer, shared_worker_opfs_multiplexer},
};

mod download_timer;
pub use download_timer::{DownloadTimer, MILLISECONDS_PER_SECOND, MIN_ELAPSED_SECS_FOR_METRICS};

/// Granular download and installation progress reporting.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum DownloadProgress {
    /// Active network transfer in progress.
    Downloading {
        /// Bytes downloaded so far.
        done_bytes: u64,
        /// Total file size in bytes.
        total_bytes: u64,
        /// Measured download speed in bytes per second.
        bytes_per_s: f64,
        /// Estimated seconds remaining based on measured throughput.
        eta_secs: Option<u64>,
    },
    /// SHA-256 integrity verification pass.
    Verifying {
        /// Bytes hashed so far.
        bytes_done: u64,
        /// Total bytes to hash.
        bytes_total: u64,
    },
    /// Model file is validated and ready in OPFS.
    Ready {
        /// Local OPFS file name / path.
        path: String,
        /// Total bytes written to storage.
        bytes_on_disk: u64,
    },
    /// Download or verification failed.
    Failed {
        /// Diagnostic error description.
        error: String,
    },
}

/// Resumable HTTP Range download manager streaming directly to OPFS sync handles
/// orchestrated through [`OpfsHandleMultiplexer`] (`L181.C`).
#[derive(Debug, Clone)]
pub struct DownloadManager {
    config: DownloadConfig,
    opfs_multiplexer: Arc<OpfsHandleMultiplexer>,
}

impl DownloadManager {
    /// Create a new download manager with default settings (auto-enabling the `8 MiB` streaming
    /// Range window on non-desktop mobile browsers).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(DownloadConfig::for_active_browser_policy())
    }

    /// Create a download manager with custom configuration.
    #[must_use]
    pub fn with_config(config: DownloadConfig) -> Self {
        Self {
            config,
            opfs_multiplexer: shared_worker_opfs_multiplexer(),
        }
    }

    /// Attach an explicit [`OpfsHandleMultiplexer`] managing OPFS staging handles (`L181.C`).
    #[must_use]
    pub fn with_opfs_multiplexer(mut self, multiplexer: Arc<OpfsHandleMultiplexer>) -> Self {
        self.opfs_multiplexer = multiplexer;
        self
    }

    /// Return the [`OpfsHandleMultiplexer`] used by this download manager (`L181.C`).
    #[must_use]
    pub const fn opfs_multiplexer(&self) -> &Arc<OpfsHandleMultiplexer> {
        &self.opfs_multiplexer
    }

    /// Create a download manager configured from [`DownloadOptions`].
    #[must_use]
    pub fn from_options(options: &DownloadOptions) -> Self {
        Self::with_config(options.to_config())
    }

    /// Builder method to configure an authentication token on the download manager (`L67.4.4`).
    #[must_use]
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.config.auth_token = Some(flm_get::HubToken::new(token));
        self
    }

    /// Builder method to configure explicit acknowledgement when `persist` is refused (`L67.4.7`).
    #[must_use]
    pub const fn with_allow_unpersisted(mut self, allow_unpersisted: bool) -> Self {
        self.config.allow_unpersisted = allow_unpersisted;
        self
    }

    /// Builder method to configure an optional storage quota manager override.
    #[must_use]
    pub const fn with_quota_manager(mut self, quota_manager: StorageQuotaManager) -> Self {
        self.config.quota_manager = Some(quota_manager);
        self
    }

    /// Perform storage quota preflight check requiring headroom >= `total * 1.05` (`L67.4.7`).
    ///
    /// # Errors
    /// Returns [`WebError::PersistenceRefused`] if persistent storage is refused and unacknowledged.
    /// Returns [`WebError::QuotaExceeded`] if available quota is below `ceil(required_bytes * 1.05)`.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web_sys DOM APIs are inherently !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn preflight_quota(&self, required_bytes: u64) -> Result<StorageQuotaInfo> {
        let quota_mgr = match &self.config.quota_manager {
            Some(mgr) => mgr.clone(),
            None => StorageQuotaManager::new(),
        };
        quota_mgr
            .verify_preconditions_with_ack(required_bytes, self.config.allow_unpersisted)
            .await
    }

    /// Verify the SHA-256 checksum of an existing file in OPFS.
    ///
    /// # Errors
    /// Returns [`WebError::DigestMismatch`] if the computed hash does not match `expected_sha256`.
    pub fn verify_handle_integrity(
        &self,
        handle: &OpfsSyncHandle,
        expected_sha256: &str,
        total_len: u64,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<()> {
        let mut sha256_hasher = Sha256::new();
        let mut git_blob_hasher = flm_get::verify::GitBlobSha1Hasher::new(total_len);
        let is_git_blob = expected_sha256.len() == 40;
        let mut buf = vec![0u8; self.config.chunk_size_bytes];
        let mut offset: u64 = 0;

        while offset < total_len {
            let buf_len = u64::try_from(buf.len())
                .map_err(|err| WebError::Download(format!("Buffer len conversion error: {err}")))?;
            let to_read = buf_len.min(total_len.saturating_sub(offset));
            let to_read_usize = usize::try_from(to_read)
                .map_err(|err| WebError::Download(format!("Chunk size overflow: {err}")))?;
            let slice = buf
                .get_mut(..to_read_usize)
                .ok_or_else(|| WebError::Download("Buffer slicing error".to_owned()))?;

            let bytes_read = handle.read_at(offset, slice)?;
            if bytes_read == 0 {
                return Err(WebError::Download(format!(
                    "Unexpected EOF at offset {offset} during integrity verification"
                )));
            }
            let valid_chunk = slice
                .get(..bytes_read)
                .ok_or_else(|| WebError::Download("Read slice error".to_owned()))?;
            if is_git_blob {
                git_blob_hasher.update(valid_chunk);
            } else {
                sha256_hasher.update(valid_chunk);
            }

            offset = offset
                .checked_add(
                    u64::try_from(bytes_read)
                        .map_err(|err| WebError::Download(format!("Bytes read overflow: {err}")))?,
                )
                .ok_or_else(|| WebError::Download("Offset overflow".to_owned()))?;

            on_progress(DownloadProgress::Verifying {
                bytes_done: offset,
                bytes_total: total_len,
            });
        }

        let actual = if is_git_blob {
            git_blob_hasher.finalize_hex()
        } else {
            hex::encode(sha256_hasher.finalize())
        };
        if actual.eq_ignore_ascii_case(expected_sha256) {
            Ok(())
        } else {
            Err(WebError::DigestMismatch {
                expected: expected_sha256.to_owned(),
                actual,
            })
        }
    }

    /// Stream chunks from memory into an OPFS handle with resumable range support and SHA-256 verification.
    ///
    /// # Errors
    /// Returns [`WebError::Download`] or [`WebError::DigestMismatch`] if streaming/verification fails.
    pub fn stream_chunks(
        &self,
        file_name: &str,
        expected_total_bytes: u64,
        expected_sha256: &str,
        handle: &OpfsSyncHandle,
        chunks: &[&[u8]],
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        let mut attempt = 0;
        loop {
            attempt += 1;
            match self.execute_chunk_stream(
                file_name,
                expected_total_bytes,
                expected_sha256,
                handle,
                chunks,
                &mut on_progress,
            ) {
                Ok(progress) => return Ok(progress),
                Err(err) => {
                    if err.is_quota_exceeded() || attempt >= self.config.max_retries {
                        let failed = DownloadProgress::Failed {
                            error: err.to_string(),
                        };
                        on_progress(failed);
                        return Err(err);
                    }
                    tracing::warn!(
                        attempt = attempt,
                        error = %err,
                        "Chunk stream failed; resetting and retrying"
                    );
                    handle.truncate(0)?;
                }
            }
        }
    }

    fn execute_chunk_stream(
        &self,
        file_name: &str,
        expected_total: u64,
        expected_sha256: &str,
        handle: &OpfsSyncHandle,
        chunks: &[&[u8]],
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        let existing_size = handle.get_size()?;
        let mut offset = if existing_size > expected_total {
            handle.truncate(0)?;
            0
        } else {
            existing_size
        };

        let timer = DownloadTimer::new(offset);
        let use_multiplexer = self.opfs_multiplexer.has_cached_handle(file_name);
        let _chunk_pin = use_multiplexer.then(|| self.opfs_multiplexer.pin_file_scoped(file_name));

        for chunk in chunks {
            if offset >= expected_total {
                break;
            }
            if use_multiplexer && !chunk.is_empty() {
                let written = self
                    .opfs_multiplexer
                    .write_download_quanta(file_name, offset, chunk)?;
                if written == 0 {
                    return Err(WebError::QuotaExceeded {
                        required_bytes: expected_total,
                        available_bytes: offset,
                    });
                }
                let written_u64 = u64::try_from(written).map_err(|err| {
                    WebError::Download(format!("Offset calculation error: {err}"))
                })?;
                offset = offset
                    .checked_add(written_u64)
                    .ok_or_else(|| WebError::Download("Offset overflow".to_owned()))?;
            } else {
                let mut remaining_slice = *chunk;
                while !remaining_slice.is_empty() {
                    let written = handle.write_at(offset, remaining_slice)?;
                    if written == 0 {
                        return Err(WebError::QuotaExceeded {
                            required_bytes: expected_total,
                            available_bytes: offset,
                        });
                    }
                    let written_u64 = u64::try_from(written).map_err(|err| {
                        WebError::Download(format!("Offset calculation error: {err}"))
                    })?;
                    offset = offset
                        .checked_add(written_u64)
                        .ok_or_else(|| WebError::Download("Offset overflow".to_owned()))?;
                    remaining_slice = remaining_slice.get(written..).ok_or_else(|| {
                        WebError::Download("Chunk slicing error in write loop".to_owned())
                    })?;
                }
            }

            let (bytes_per_s, eta_secs) = timer.compute_metrics(offset, expected_total);
            on_progress(DownloadProgress::Downloading {
                done_bytes: offset,
                total_bytes: expected_total,
                bytes_per_s,
                eta_secs,
            });
        }

        handle.flush()?;

        if offset < expected_total {
            return Err(WebError::Download(format!(
                "Incomplete stream: received {offset} of {expected_total} bytes"
            )));
        }

        self.verify_handle_integrity(handle, expected_sha256, expected_total, |p| {
            on_progress(p);
        })?;

        let ready = DownloadProgress::Ready {
            path: file_name.to_owned(),
            bytes_on_disk: offset,
        };
        on_progress(ready.clone());
        Ok(ready)
    }

    /// Download a remote file using HTTP Range headers streaming directly to OPFS.
    ///
    /// # Errors
    /// Returns [`WebError::Download`], [`WebError::RangeNotSupported`], or [`WebError::DigestMismatch`].
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_file(
        &self,
        url: &str,
        expected_total_bytes: u64,
        expected_sha256: &str,
        handle: &OpfsSyncHandle,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        static BORROWED_DOWNLOAD_SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        let seq = BORROWED_DOWNLOAD_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let borrowed_key = format!("__borrowed_download_{seq}.part");
        let borrowed_guard = self
            .opfs_multiplexer
            .register_borrowed_handle_scoped(borrowed_key, handle);
        self.download_file_multiplexed(
            url,
            borrowed_guard.file_name(),
            expected_total_bytes,
            expected_sha256,
            handle,
            &mut on_progress,
        )
        .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn download_file_multiplexed(
        &self,
        url: &str,
        target_opfs_key: &str,
        expected_total_bytes: u64,
        expected_sha256: &str,
        handle: &OpfsSyncHandle,
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        let _part_pin = self.opfs_multiplexer.pin_file_scoped(target_opfs_key);
        let mut attempt = 0;
        loop {
            attempt += 1;
            match self
                .execute_download_attempt(
                    url,
                    target_opfs_key,
                    expected_total_bytes,
                    expected_sha256,
                    handle,
                    on_progress,
                )
                .await
            {
                Ok(progress) => return Ok(progress),
                Err(err) => {
                    if err.is_quota_exceeded() {
                        let failed = DownloadProgress::Failed {
                            error: err.to_string(),
                        };
                        on_progress(failed);
                        // L67.4.7: On mid-transfer exhaustion keep .downloading + .part and offer resume.
                        return Err(err);
                    }
                    if matches!(
                        err,
                        WebError::RangeNotSupported(_) | WebError::AuthRequired { .. }
                    ) || attempt >= self.config.max_retries
                    {
                        let failed = DownloadProgress::Failed {
                            error: err.to_string(),
                        };
                        on_progress(failed);
                        return Err(err);
                    }
                    if matches!(err, WebError::DigestMismatch { .. }) {
                        handle.truncate(0)?;
                    } else if let Err(flush_err) = handle.flush() {
                        tracing::debug!(%flush_err, "Failed flushing partial handle before retry");
                    }
                    let delay_ms = crate::hf_hub::compute_retry_backoff_ms(
                        attempt,
                        self.config.retry_backoff_ms,
                        self.config.max_retry_duration_ms,
                        err.retry_after_ms(),
                        attempt as u64,
                    );
                    tracing::warn!(attempt, delay_ms, error = %err, "Download attempt failed; retrying from persisted offset");
                    crate::hf_hub::transport::sleep_raw_ms(delay_ms).await;
                }
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn execute_download_attempt<'a>(
        &'a self,
        url: &'a str,
        target_opfs_key: &'a str,
        expected_total: u64,
        expected_sha256: &'a str,
        handle: &'a OpfsSyncHandle,
        on_progress: &'a mut impl FnMut(DownloadProgress),
    ) -> core::pin::Pin<Box<dyn Future<Output = Result<DownloadProgress>> + 'a>> {
        Box::pin(async move {
            let existing_size = handle.get_size()?;
            let start_offset = match existing_size.cmp(&expected_total) {
                core::cmp::Ordering::Greater => {
                    handle.truncate(0)?;
                    0
                }
                core::cmp::Ordering::Equal => {
                    match self.verify_handle_integrity(
                        handle,
                        expected_sha256,
                        expected_total,
                        |p| {
                            on_progress(p);
                        },
                    ) {
                        Ok(()) => {
                            let ready = DownloadProgress::Ready {
                                path: url.to_owned(),
                                bytes_on_disk: existing_size,
                            };
                            on_progress(ready.clone());
                            return Ok(ready);
                        }
                        Err(err) => {
                            tracing::warn!(%err, "Existing file integrity mismatch; re-downloading from byte 0");
                            handle.truncate(0)?;
                            0
                        }
                    }
                }
                core::cmp::Ordering::Less => existing_size,
            };

            let etag_key = etag_marker_path(url);
            let fallback_etag_key = format!("{url}.downloading");
            let cached_etag = match self
                .opfs_multiplexer
                .read_all_bytes_ephemeral(&etag_key)
                .await
            {
                Ok(bytes) => parse_cached_etag_bytes(&bytes),
                Err(err) => {
                    tracing::trace!(%err, marker = %etag_key, "No primary etag marker found");
                    match self
                        .opfs_multiplexer
                        .read_all_bytes_ephemeral(&fallback_etag_key)
                        .await
                    {
                        Ok(bytes) => parse_cached_etag_bytes(&bytes),
                        Err(fallback_err) => {
                            tracing::trace!(%fallback_err, marker = %fallback_etag_key, "No fallback etag marker found");
                            None
                        }
                    }
                }
            };

            let timer = DownloadTimer::new(start_offset);
            let stream_opts = StreamToHandleOptions {
                url,
                target_opfs_key,
                start_offset,
                cached_etag: cached_etag.as_deref(),
                expected_total,
                expected_sha256,
                manager: self,
                timer: &timer,
                handle,
                auth_token: self.config.auth_token.as_ref(),
            };
            let final_offset = fetch_and_stream_to_handle(&stream_opts, on_progress).await?;

            {
                let flush_guard = self.opfs_multiplexer.acquire_handle(
                    target_opfs_key,
                    crate::storage::OpfsIoPriority::BackgroundDownloadWrite,
                )?;
                flush_guard.flush()?;
            }

            if final_offset < expected_total {
                return Err(WebError::Download(format!(
                    "Incomplete transfer: received {final_offset} of {expected_total} bytes"
                )));
            }

            self.verify_handle_integrity(handle, expected_sha256, expected_total, |p| {
                on_progress(p);
            })?;

            let ready = DownloadProgress::Ready {
                path: url.to_owned(),
                bytes_on_disk: final_offset,
            };
            on_progress(ready.clone());
            Ok(ready)
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn execute_download_attempt(
        &self,
        _url: &str,
        _target_opfs_key: &str,
        _expected_total: u64,
        _expected_sha256: &str,
        _handle: &OpfsSyncHandle,
        _on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        core::future::ready(()).await;
        Err(WebError::Download(
            "In-browser direct HTTP fetch is supported on wasm32 targets".to_owned(),
        ))
    }

    /// Downloads a single file adopting the crash-safe commit protocol (`L67.4.5`).
    ///
    /// Writes into `<relative_path>.part` with a `.downloading` marker, verifies integrity,
    /// and commits by atomically renaming `<relative_path>.part` to `relative_path`.
    ///
    /// If interrupted mid-transfer, `relative_path` is never exposed with partial bytes;
    /// subsequent attempts automatically resume from `<relative_path>.part`.
    ///
    /// # Errors
    /// Returns [`WebError`] on download failure, checksum mismatch, or commit failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_file_to_opfs(
        &self,
        url: &str,
        relative_path: &str,
        expected_total_bytes: u64,
        expected_sha256: &str,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<DownloadProgress> {
        let part_path = flm_get::part_file_path(relative_path);
        let marker_name = flm_get::constants::FILE_DOWNLOADING_MARKER;

        match crate::opfs_handle::query_opfs_file_size(relative_path).await {
            Ok(Some(existing_size)) if existing_size == expected_total_bytes => {
                let handle = self
                    .opfs_multiplexer
                    .open_shared_handle(relative_path, false)
                    .await?;
                let integrity = self.verify_handle_integrity(
                    &handle,
                    expected_sha256,
                    expected_total_bytes,
                    &mut on_progress,
                );
                drop(handle);
                self.opfs_multiplexer.close_file(relative_path)?;
                match integrity {
                    Ok(()) => {
                        let ready = DownloadProgress::Ready {
                            path: url.to_owned(),
                            bytes_on_disk: expected_total_bytes,
                        };
                        on_progress(ready.clone());
                        return Ok(ready);
                    }
                    Err(err) => {
                        tracing::warn!(file = relative_path, error = %err, "Existing file failed integrity check, re-downloading");
                    }
                }
            }
            Ok(Some(_mismatch)) => {
                tracing::info!(
                    file = relative_path,
                    "Existing file size mismatch, re-downloading"
                );
            }
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(file = relative_path, error = %err, "No existing file in OPFS");
            }
        }

        self.preflight_quota(expected_total_bytes).await?;

        self.opfs_multiplexer.close_file(relative_path)?;
        self.opfs_multiplexer.close_file(&part_path)?;
        self.opfs_multiplexer
            .write_all_bytes_ephemeral(marker_name, relative_path.as_bytes())
            .await?;

        let part_handle = self
            .opfs_multiplexer
            .open_shared_handle(&part_path, true)
            .await?;
        let part_pin = self.opfs_multiplexer.pin_file_scoped(&part_path);
        let download_res = self
            .download_file_multiplexed(
                url,
                &part_path,
                expected_total_bytes,
                expected_sha256,
                &part_handle,
                &mut on_progress,
            )
            .await;
        let flush_res = self
            .opfs_multiplexer
            .acquire_handle(
                &part_path,
                crate::storage::OpfsIoPriority::BackgroundDownloadWrite,
            )
            .and_then(|guard| guard.flush());
        drop(part_handle);
        drop(part_pin);
        let close_part_res = self.opfs_multiplexer.close_file(&part_path);
        let result = match download_res {
            Ok(res) => res,
            Err(err) => {
                if let Err(flush_err) = flush_res {
                    tracing::debug!(
                        file = %part_path,
                        error = %flush_err,
                        "Failed flushing .part handle after download error"
                    );
                }
                if let Err(close_err) = close_part_res {
                    tracing::warn!(
                        file = %part_path,
                        error = %close_err,
                        "Failed closing multiplexed .part handle after download error"
                    );
                }
                return Err(err);
            }
        };
        if let Err(flush_err) = flush_res {
            if let Err(close_err) = close_part_res {
                tracing::warn!(
                    file = %part_path,
                    error = %close_err,
                    "Failed closing multiplexed .part handle after flush error"
                );
            }
            return Err(flush_err);
        }
        close_part_res?;
        self.opfs_multiplexer.close_file(relative_path)?;

        crate::opfs_handle::rename_opfs_file(&part_path, relative_path).await?;
        self.opfs_multiplexer.close_file(marker_name)?;
        crate::opfs_handle::remove_opfs_file(marker_name).await?;

        Ok(result)
    }

    fn compute_manifest_missing_bytes(
        manifest: &ModelManifest,
        handle_provider: &impl Fn(&str) -> Result<OpfsSyncHandle>,
    ) -> u64 {
        manifest.missing_bytes(|path| match handle_provider(path) {
            Ok(h) => {
                let sz = match h.get_size() {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::trace!(%err, %path, "Manifest missing_bytes: get_size error");
                        0
                    }
                };
                h.close();
                Some(sz)
            }
            Err(err) => {
                tracing::trace!(%err, %path, "Manifest missing_bytes: handle provider error");
                None
            }
        })
    }

    fn read_or_init_verified_manifest(
        verified_handle: &OpfsSyncHandle,
    ) -> Result<crate::manifest::VerifiedManifest> {
        let size = verified_handle.get_size()?;
        if size > 0 {
            let bytes = usize::try_from(size)
                .map_err(|e| WebError::Manifest(format!("truncation: {e}")))?;
            let mut buf = vec![0u8; bytes];
            verified_handle.read_at(0, &mut buf)?;
            let s = String::from_utf8_lossy(&buf);
            Ok(crate::manifest::VerifiedManifest::from_json_str(&s)?)
        } else {
            Ok(crate::manifest::VerifiedManifest::new())
        }
    }

    /// Download all artefacts registered in a [`ModelManifest`] to OPFS adopting the crash-safe protocol.
    ///
    /// # Errors
    /// Returns [`WebError`] if resolving URLs or downloading any artefact fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_manifest(
        &self,
        base_url: &str,
        manifest: &ModelManifest,
        handle_provider: impl Fn(&str) -> Result<OpfsSyncHandle>,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<()> {
        manifest.validate()?;

        let total_missing_bytes = Self::compute_manifest_missing_bytes(manifest, &handle_provider);
        if total_missing_bytes > 0 {
            self.preflight_quota(total_missing_bytes).await?;
        }

        let verified_handle = handle_provider(crate::manifest::VerifiedManifest::FILE_NAME)?;
        let mut verified_manifest = Self::read_or_init_verified_manifest(&verified_handle)?;

        for artefact in &manifest.artefacts {
            let url = artefact.resolve_url(base_url)?;
            let part_path = flm_get::part_file_path(&artefact.relative_path);
            let marker_name = flm_get::constants::FILE_DOWNLOADING_MARKER;

            let handle = handle_provider(&artefact.relative_path)?;
            let is_verified = verified_manifest.is_artefact_verified(artefact);
            let size_matches = handle.get_size().unwrap_or_else(|err| {
                tracing::warn!(%err, "get_size failed during manifest download loop");
                0
            }) == artefact.size_bytes;
            if is_verified && size_matches {
                let ready = DownloadProgress::Ready {
                    path: url.clone(),
                    bytes_on_disk: artefact.size_bytes,
                };
                on_progress(ready);
                handle.close();
                continue;
            }
            handle.close();

            let marker_handle = handle_provider(marker_name)?;
            marker_handle.truncate(0)?;
            marker_handle.write_all_at(0, artefact.relative_path.as_bytes())?;
            marker_handle.flush()?;
            marker_handle.close();

            let part_handle = handle_provider(&part_path)?;
            self.opfs_multiplexer.close_file(&part_path)?;
            self.opfs_multiplexer
                .register_sync_handle(&part_path, part_handle.clone());
            let part_pin = self.opfs_multiplexer.pin_file_scoped(&part_path);
            let dl_res = self
                .download_file_multiplexed(
                    &url,
                    &part_path,
                    artefact.size_bytes,
                    &artefact.sha256,
                    &part_handle,
                    &mut on_progress,
                )
                .await;
            let flush_res = part_handle.flush();
            drop(part_pin);
            let close_part_res = self.opfs_multiplexer.close_file(&part_path);
            part_handle.close();
            if let Err(err) = dl_res {
                if let Err(flush_err) = flush_res {
                    tracing::debug!(file = %part_path, error = %flush_err, "Failed flushing manifest .part handle after error");
                }
                if let Err(close_err) = close_part_res {
                    tracing::warn!(file = %part_path, error = %close_err, "Failed closing manifest .part handle after error");
                }
                verified_handle.close();
                return Err(err);
            }
            if let Err(flush_err) = flush_res {
                if let Err(close_err) = close_part_res {
                    tracing::warn!(file = %part_path, error = %close_err, "Failed closing manifest .part handle after flush error");
                }
                verified_handle.close();
                return Err(flush_err);
            }
            if let Err(close_err) = close_part_res {
                verified_handle.close();
                return Err(close_err);
            }
            crate::opfs_handle::rename_opfs_file(&part_path, &artefact.relative_path).await?;

            match handle_provider(marker_name) {
                Ok(marker) => {
                    marker
                        .truncate(0)
                        .map_err(|e| WebError::Opfs(format!("marker truncate failed: {e}")))?;
                    marker.close();
                }
                Err(err) => {
                    tracing::debug!(marker = marker_name, error = %err, "Marker handle unavailable for truncation");
                }
            }
            crate::opfs_handle::remove_opfs_file(marker_name).await?;

            verified_manifest.add_verified(artefact.clone());
            let new_json = verified_manifest.to_json_string()?;
            verified_handle.truncate(0)?;
            verified_handle.write_all_at(0, new_json.as_bytes())?;
            verified_handle.flush()?;
        }
        verified_handle.close();
        Ok(())
    }

    /// Download all artefacts registered in a [`ModelManifest`] using configured [`DownloadOptions`].
    ///
    /// # Errors
    /// Returns [`WebError`] if resolving URLs or downloading any artefact fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_manifest_with_options(
        &self,
        options: &DownloadOptions,
        manifest: &ModelManifest,
        handle_provider: impl Fn(&str) -> Result<OpfsSyncHandle>,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<()> {
        self.download_manifest(&options.base_url, manifest, handle_provider, on_progress)
            .await
    }

    /// Resolves and downloads a multi-shard Hugging Face repository using `HubSource`.
    ///
    /// # Errors
    /// Returns `WebError::Download` if fetching fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_hub_repo(
        &self,
        source: &flm_get::types::HubSource,
        handle_provider: impl Fn(&str) -> Result<OpfsSyncHandle>,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<()> {
        #[cfg(target_arch = "wasm32")]
        let client = flm_get::HubClient::with_transport(
            flm_get::HubClientConfig::default(),
            Arc::new(crate::hf_hub::FetchHubTransport::new()),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let client = flm_get::HubClient::new();

        self.download_hub_repo_with_client(source, &client, handle_provider, on_progress)
            .await
    }

    /// Resolves and downloads a multi-shard Hugging Face repository using `HubSource` and a custom [`flm_get::HubClient`].
    ///
    /// # Errors
    /// Returns [`WebError::Download`] if fetching fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_hub_repo_with_client(
        &self,
        source: &flm_get::types::HubSource,
        client: &flm_get::HubClient,
        handle_provider: impl Fn(&str) -> Result<OpfsSyncHandle>,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<()> {
        let base_url = source
            .provider
            .resolve_file_url(&source.repo_id, &source.revision, "")
            .trim_end_matches('/')
            .to_owned();

        let entries = client
            .list_repo_files(source)
            .await
            .map_err(|e| WebError::Download(format!("Failed to list repo files: {e}")))?;

        let manifest = ModelManifest::from_hub_entries(source.repo_id.to_string(), &entries)?;

        self.download_manifest(&base_url, &manifest, handle_provider, on_progress)
            .await
    }
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self::new()
    }
}

mod stream_wasm;
pub use flm_get::{
    BrowserDownloadBridge, ROLLING_SHA256_CHUNK_BYTES, RangeRequestHeaders, RollingSha256Verifier,
    StorageBackend, StorageQuotaReport,
};
pub use stream_wasm::etag_marker_path;
#[cfg(target_arch = "wasm32")]
pub(crate) use stream_wasm::global_fetch;
#[cfg(target_arch = "wasm32")]
use stream_wasm::{StreamToHandleOptions, fetch_and_stream_to_handle, parse_cached_etag_bytes};
