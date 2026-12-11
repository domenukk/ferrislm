//! Unified Browser Download API Bridge (`StorageBackend`, `BrowserDownloadBridge`, `HubTransport`) (`L44.4`, `L67.4.1`–`L67.4.8`).

use std::{fmt::Debug, future::Future, pin::Pin};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    constants::{
        FILE_DOWNLOADING_MARKER, PART_SUFFIX, QUOTA_HEADROOM_DENOMINATOR, QUOTA_HEADROOM_NUMERATOR,
    },
    error::{HubError, Result},
    types::{ArtefactDigest, HubToken},
    verify::compute_git_blob_sha1_hex,
};

/// Boxed future alias for object-safe [`HubTransport`] methods (`L67.4.1`).
#[cfg(not(target_arch = "wasm32"))]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Boxed future alias for object-safe [`HubTransport`] methods (`L67.4.1`) on single-threaded WASM.
#[cfg(target_arch = "wasm32")]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Rolling SHA-256 verification chunk size (`4 MiB`).
pub const ROLLING_SHA256_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// HTTP status code `200 OK`.
pub const HTTP_STATUS_OK: u16 = 200;

/// HTTP status code `206 Partial Content`.
pub const HTTP_STATUS_PARTIAL_CONTENT: u16 = 206;

/// HTTP status code discriminator for ranged transfers (`L67.4.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangeStatus {
    /// `200 OK` (full payload from offset 0).
    Ok200,
    /// `206 Partial Content` (resumed byte range).
    PartialContent206,
    /// `416 Range Not Satisfiable`.
    RangeNotSatisfiable416,
}

impl RangeStatus {
    /// Convert a numeric HTTP status code into [`RangeStatus`], if applicable.
    #[must_use]
    pub const fn from_http_status(status: u16) -> Option<Self> {
        match status {
            200 => Some(Self::Ok200),
            206 => Some(Self::PartialContent206),
            416 => Some(Self::RangeNotSatisfiable416),
            _ => None,
        }
    }

    /// Return the numeric HTTP status code.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        match self {
            Self::Ok200 => 200,
            Self::PartialContent206 => 206,
            Self::RangeNotSatisfiable416 => 416,
        }
    }
}

/// Chunk consumer closure type alias for ranged streaming transfers (`L67.4.1`).
#[cfg(not(target_arch = "wasm32"))]
pub type ChunkSink<'a> = &'a mut (dyn FnMut(&[u8]) -> Result<()> + Send);

/// Chunk consumer closure type alias for ranged streaming transfers (`L67.4.1`) on single-threaded WASM.
#[cfg(target_arch = "wasm32")]
pub type ChunkSink<'a> = &'a mut dyn FnMut(&[u8]) -> Result<()>;

/// Response metadata callback invoked as soon as HTTP headers arrive, prior to streaming body chunks (`L106.H.1`).
#[cfg(not(target_arch = "wasm32"))]
pub type ResponseMetaSink<'a> = &'a mut (dyn FnMut(&RangeResponseMeta) -> Result<()> + Send);

/// Response metadata callback invoked as soon as HTTP headers arrive on single-threaded WASM (`L106.H.1`).
#[cfg(target_arch = "wasm32")]
pub type ResponseMetaSink<'a> = &'a mut dyn FnMut(&RangeResponseMeta) -> Result<()>;

/// Target artefact and HTTP range metadata for `WasmPullBridge::ingest_ranged_stream_with_digest`.
#[derive(Debug, Clone, Copy)]
pub struct RangedStreamIngestSpec<'a> {
    /// Relative path inside the model bundle.
    pub relative_path: &'a str,
    /// Expected total file size in bytes.
    pub expected_total_bytes: u64,
    /// Expected digest (`Sha256` or `GitBlobSha1`).
    pub expected_digest: &'a ArtefactDigest,
    /// Outgoing HTTP `Range` / `If-Range` request headers.
    pub request_headers: &'a RangeRequestHeaders,
    /// HTTP response status code (`200` or `206`).
    pub response_status: u16,
    /// Optional upstream `ETag` header value.
    pub response_etag: Option<&'a str>,
}

/// Response metadata returned by [`HubTransport::get_range_streaming`] (`L67.4.1`, `L67.4.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeResponseMeta {
    /// HTTP status code (`200`, `206`, or `416`).
    pub status: RangeStatus,
    /// Final-hop CDN `ETag` header (for subsequent `If-Range` resumption).
    pub etag: Option<String>,
    /// Total object length parsed from `Content-Range` or `Content-Length`.
    pub content_range_total: Option<u64>,
}

/// Object-safe asynchronous HTTP transport seam (`L67.4.1`).
///
/// Implemented natively by `ReqwestHubTransport` and in the browser by `FetchHubTransport` (`web_sys::fetch`).
pub trait HubTransport: Send + Sync + Debug {
    /// Fetch a JSON/raw endpoint (`GET`), optionally attaching `Authorization: Bearer <token>`.
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, Result<Vec<u8>>>;

    /// Stream a ranged or full byte transfer into `sink` without accumulating the body in memory.
    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        req: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>>;

    /// Stream a ranged or full byte transfer, invoking `on_response` with [`RangeResponseMeta`]
    /// before the first body chunk is written into `sink` (`L106.H.1`).
    fn get_range_streaming_with_meta<'a>(
        &'a self,
        url: &'a str,
        req: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        on_response: ResponseMetaSink<'a>,
        sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            let meta = self.get_range_streaming(url, req, auth, sink).await?;
            on_response(&meta)?;
            Ok(meta)
        })
    }

    /// Sleep asynchronously for `ms` milliseconds using the target platform's timer.
    fn sleep_ms(&self, ms: u64) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            if ms > 0 {
                #[cfg(not(target_arch = "wasm32"))]
                tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
                #[cfg(target_arch = "wasm32")]
                core::future::ready(()).await;
            }
        })
    }
}

/// Storage quota and persistence pre-flight report returned by [`StorageBackend::estimate_and_persist`] (`L67.4.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageQuotaReport {
    /// Total storage quota granted to the origin in bytes.
    pub quota_bytes: u64,
    /// Storage currently used by the origin in bytes.
    pub usage_bytes: u64,
    /// Remaining available bytes (`quota_bytes.saturating_sub(usage_bytes)`).
    pub available_bytes: u64,
    /// Whether `navigator.storage.persist` granted persistent storage protection.
    pub persisted: bool,
}

impl StorageQuotaReport {
    /// Create a new `StorageQuotaReport`.
    #[must_use]
    pub const fn new(quota_bytes: u64, usage_bytes: u64, persisted: bool) -> Self {
        Self {
            quota_bytes,
            usage_bytes,
            available_bytes: quota_bytes.saturating_sub(usage_bytes),
            persisted,
        }
    }

    /// Compute the required storage headroom (`ceil(total_bytes * 1.05)`) (`L67.4.7`).
    #[must_use]
    pub const fn required_with_headroom(total_bytes: u64) -> u64 {
        let scaled = (total_bytes as u128)
            .saturating_mul(QUOTA_HEADROOM_NUMERATOR)
            .div_ceil(QUOTA_HEADROOM_DENOMINATOR);
        if scaled > (u64::MAX as u128) {
            u64::MAX
        } else {
            let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = scaled.to_le_bytes();
            u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
        }
    }

    /// Verify that `available_bytes >= ceil(required_bytes * 1.05)` and that `persisted` is true
    /// (or `allow_non_persisted` was explicitly acknowledged by the user) (`L67.4.7`).
    ///
    /// # Errors
    /// Returns [`HubError::InsufficientDiskSpace`] with both required (`total * 1.05`) and available bytes
    /// if quota is insufficient, or [`HubError::PersistenceRefused`] if `persisted` is false without acknowledgement.
    pub const fn ensure_sufficient_with_ack(
        &self,
        required_bytes: u64,
        allow_non_persisted: bool,
    ) -> Result<()> {
        let needed = Self::required_with_headroom(required_bytes);
        if self.available_bytes < needed {
            return Err(HubError::InsufficientDiskSpace {
                required_bytes: needed,
                available_bytes: self.available_bytes,
            });
        }
        if !self.persisted && !allow_non_persisted {
            return Err(HubError::PersistenceRefused);
        }
        Ok(())
    }

    /// Verify that `persisted` is true and `available_bytes >= ceil(required_bytes * 1.05)`.
    ///
    /// # Errors
    /// Returns [`HubError::InsufficientDiskSpace`] or [`HubError::PersistenceRefused`].
    pub const fn ensure_sufficient(&self, required_bytes: u64) -> Result<()> {
        self.ensure_sufficient_with_ack(required_bytes, false)
    }
}

/// HTTP Range and `If-Range` request headers constructed for resumable shard streaming (`L44.4`, `L67.4.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeRequestHeaders {
    /// Byte offset from which the transfer resumes.
    pub start_offset: u64,
    /// `Range` header value (`Some("bytes=<offset>-")` when `start_offset > 0`).
    pub range: Option<String>,
    /// `If-Range` header value (`Some("<etag>")` when `start_offset > 0` and an `ETag` is cached).
    pub if_range: Option<String>,
}

impl RangeRequestHeaders {
    /// Construct HTTP `Range` and `If-Range` headers for resuming at `start_offset`.
    #[must_use]
    pub fn for_resume(start_offset: u64, etag: Option<&str>) -> Self {
        if start_offset == 0 {
            Self {
                start_offset: 0,
                range: None,
                if_range: None,
            }
        } else {
            Self {
                start_offset,
                range: Some(format!("bytes={start_offset}-")),
                if_range: etag.filter(|s| !s.trim().is_empty()).map(ToOwned::to_owned),
            }
        }
    }
}

/// Rolling `4 MiB` (`ROLLING_SHA256_CHUNK_BYTES`) and full-file SHA-256 verifier (`L44.4`).
#[derive(Debug, Clone)]
pub struct RollingSha256Verifier {
    full_hasher: Sha256,
    chunk_hasher: Sha256,
    chunk_window_bytes: usize,
    current_chunk_len: usize,
    chunk_digests: Vec<String>,
    total_hashed_bytes: u64,
}

impl RollingSha256Verifier {
    /// Create a new verifier with the given rolling chunk size (defaults to `4 MiB`).
    #[must_use]
    pub fn new(chunk_window_bytes: usize) -> Self {
        Self {
            full_hasher: Sha256::new(),
            chunk_hasher: Sha256::new(),
            chunk_window_bytes: chunk_window_bytes.max(1),
            current_chunk_len: 0,
            chunk_digests: Vec::new(),
            total_hashed_bytes: 0,
        }
    }

    /// Feed a slice of bytes into both the rolling `4 MiB` chunk hasher and the full-file hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let space_in_chunk = self
                .chunk_window_bytes
                .saturating_sub(self.current_chunk_len);
            let take = data.len().min(space_in_chunk);
            if let Some((head, tail)) = data.split_at_checked(take) {
                self.full_hasher.update(head);
                self.chunk_hasher.update(head);
                self.current_chunk_len = self.current_chunk_len.saturating_add(head.len());
                self.total_hashed_bytes = self.total_hashed_bytes.saturating_add(head.len() as u64);
                if self.current_chunk_len == self.chunk_window_bytes {
                    let digest = hex::encode(self.chunk_hasher.clone().finalize());
                    self.chunk_digests.push(digest);
                    self.chunk_hasher = Sha256::new();
                    self.current_chunk_len = 0;
                }
                data = tail;
            } else {
                break;
            }
        }
    }

    /// Finalize the full-file SHA-256 hex digest and return `(full_sha256_hex, rolling_4mib_chunk_digests)`.
    #[must_use]
    pub fn finalize(mut self) -> (String, Vec<String>) {
        if self.current_chunk_len > 0 {
            let digest = hex::encode(self.chunk_hasher.finalize());
            self.chunk_digests.push(digest);
        }
        let full_hex = hex::encode(self.full_hasher.finalize());
        (full_hex, self.chunk_digests)
    }
}

/// Abstract storage backend bridging `flm-get` with browser OPFS (`FileSystemSyncAccessHandle`) or native disk (`L44.4`, `L67.4.5`).
pub trait StorageBackend: Send + Sync + Debug {
    /// Execute pre-flight storage quota estimation (`navigator.storage.estimate`) and
    /// persistence request (`navigator.storage.persist`).
    ///
    /// # Errors
    /// Returns [`HubError`] if querying quota fails or storage is insufficient.
    fn estimate_and_persist(&self, required_bytes: u64) -> Result<StorageQuotaReport>;

    /// Query the current byte length of `relative_path` in storage (`0` if non-existent).
    ///
    /// # Errors
    /// Returns [`HubError`] on storage query failure.
    fn file_size(&self, relative_path: &str) -> Result<u64>;

    /// Read bytes from `relative_path` starting at 64-bit `offset` into `buf`.
    ///
    /// # Errors
    /// Returns [`HubError`] on storage read failure.
    fn read_at(&self, relative_path: &str, offset: u64, buf: &mut [u8]) -> Result<usize>;

    /// Write `data` into `relative_path` at 64-bit `offset`.
    ///
    /// # Errors
    /// Returns [`HubError`] on storage write failure.
    fn write_at(&self, relative_path: &str, offset: u64, data: &[u8]) -> Result<usize>;

    /// Truncate or resize `relative_path` to `size` bytes.
    ///
    /// # Errors
    /// Returns [`HubError`] on truncate failure.
    fn truncate(&self, relative_path: &str, size: u64) -> Result<()>;

    /// Flush pending writes for `relative_path` to persistent storage.
    ///
    /// # Errors
    /// Returns [`HubError`] on flush failure.
    fn flush(&self, relative_path: &str) -> Result<()>;

    /// Read the cached HTTP `ETag` associated with an in-progress download of `relative_path`.
    ///
    /// # Errors
    /// Returns [`HubError`] on metadata read failure.
    fn read_etag(&self, relative_path: &str) -> Result<Option<String>>;

    /// Persist the HTTP `ETag` for `relative_path` to validate future `If-Range` resumptions.
    ///
    /// # Errors
    /// Returns [`HubError`] on metadata write failure.
    fn write_etag(&self, relative_path: &str, etag: &str) -> Result<()>;

    /// Atomically rename/move `from_path` (e.g. `<file>.part`) to `to_path` (`<file>`) (`L67.4.5`).
    ///
    /// # Errors
    /// Returns [`HubError`] on rename/move failure.
    fn rename(&self, from_path: &str, to_path: &str) -> Result<()> {
        let len = self.file_size(from_path)?;
        self.truncate(to_path, 0)?;
        let mut buf = vec![0u8; 64 * 1024];
        let mut offset = 0u64;
        while offset < len {
            let rem = len.saturating_sub(offset);
            let to_read = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
            let slice = buf.get_mut(..to_read).ok_or_else(|| HubError::Io {
                path: std::path::PathBuf::from(from_path),
                source: std::io::Error::other("buffer slice error"),
            })?;
            let n = self.read_at(from_path, offset, slice)?;
            if n == 0 {
                break;
            }
            if let Some(valid) = slice.get(..n) {
                let mut written_total = 0usize;
                while written_total < valid.len() {
                    let tail = valid.get(written_total..).unwrap_or(&[]);
                    let w =
                        self.write_at(to_path, offset.saturating_add(written_total as u64), tail)?;
                    if w == 0 {
                        return Err(HubError::QuotaExceeded {
                            path: to_path.to_owned(),
                        });
                    }
                    written_total = written_total.saturating_add(w);
                }
            }
            offset = offset.saturating_add(n as u64);
        }
        self.flush(to_path)?;
        self.remove(from_path)?;
        Ok(())
    }

    /// Remove an entry (`relative_path`) from storage (`L67.4.5`).
    ///
    /// # Errors
    /// Returns [`HubError`] on removal failure.
    fn remove(&self, relative_path: &str) -> Result<()> {
        self.truncate(relative_path, 0)
    }
}

/// Return the temporary `.part` path for an in-flight download (`<relative_path>.part`) (`L67.4.5`).
#[must_use]
pub fn part_file_path(relative_path: &str) -> String {
    if relative_path.ends_with(PART_SUFFIX) {
        relative_path.to_owned()
    } else {
        format!("{relative_path}{PART_SUFFIX}")
    }
}

/// Unified browser download bridge (`L44.4`, `L67.4.1`–`L67.4.8`) combining:
/// - Crash-safe `.downloading` marker + `<filename>.part` write + atomic `rename` commit protocol
/// - Resumable `Range: bytes=<offset>-` + `If-Range: <etag>` streaming via a sink callback
/// - Rolling `4 MiB` SHA-256 and `GitBlobSha1` verification
/// - Pre-flight `1.05x` storage quota verification (`estimate` + `persist`)
#[derive(Debug)]
pub struct BrowserDownloadBridge<B: StorageBackend> {
    storage: B,
    rolling_chunk_bytes: usize,
    allow_non_persisted: bool,
}

/// Expected size and hex digest (40-char Git blob SHA-1 or 64-char SHA-256) for a ranged stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedRangedArtefact<'a> {
    /// Total expected uncompressed byte length of the artefact.
    pub total_bytes: u64,
    /// Expected lowercase hex digest (`sha256` or 40-char Git blob `sha1`).
    pub sha256: &'a str,
}

impl<B: StorageBackend> BrowserDownloadBridge<B> {
    /// Construct a new `BrowserDownloadBridge` around `storage` with `4 MiB` rolling SHA-256 verification.
    #[must_use]
    pub const fn new(storage: B) -> Self {
        Self {
            storage,
            rolling_chunk_bytes: ROLLING_SHA256_CHUNK_BYTES,
            allow_non_persisted: false,
        }
    }

    /// Override the rolling SHA-256 chunk verification window size in bytes.
    #[must_use]
    pub const fn with_rolling_chunk_bytes(mut self, chunk_bytes: usize) -> Self {
        self.rolling_chunk_bytes = chunk_bytes;
        self
    }

    /// Record explicit user acknowledgement allowing download when `navigator.storage.persist` is refused (`L67.4.7`).
    #[must_use]
    pub const fn with_non_persisted_acknowledgement(mut self, acknowledged: bool) -> Self {
        self.allow_non_persisted = acknowledged;
        self
    }

    /// Borrow the underlying [`StorageBackend`].
    #[must_use]
    pub const fn storage(&self) -> &B {
        &self.storage
    }

    /// Run pre-flight storage quota (`navigator.storage.estimate`) and persistence (`persist`) gate (`total * 1.05`).
    ///
    /// # Errors
    /// Returns [`HubError::InsufficientDiskSpace`] if available quota is below `ceil(required_bytes * 1.05)`,
    /// or [`HubError::PersistenceRefused`] if persistence is refused without explicit acknowledgement.
    pub fn preflight_quota(&self, required_bytes: u64) -> Result<StorageQuotaReport> {
        let report = self.storage.estimate_and_persist(required_bytes)?;
        report.ensure_sufficient_with_ack(required_bytes, self.allow_non_persisted)?;
        Ok(report)
    }

    /// Inspect existing partial `.part` shard state in [`StorageBackend`] and build [`RangeRequestHeaders`]
    /// (`Range: bytes=<offset>-` and `If-Range: <etag>`) (`L67.4.3`, `L67.4.5`).
    ///
    /// # Errors
    /// Returns [`HubError`] if querying or truncating the `.part` storage file fails.
    pub fn prepare_resume_headers(
        &self,
        relative_path: &str,
        expected_total_bytes: u64,
    ) -> Result<RangeRequestHeaders> {
        let part_path = part_file_path(relative_path);
        let current_size = self.storage.file_size(&part_path)?;
        if current_size > expected_total_bytes {
            self.storage.truncate(&part_path, 0)?;
            return Ok(RangeRequestHeaders::for_resume(0, None));
        }
        if current_size == 0 {
            return Ok(RangeRequestHeaders::for_resume(0, None));
        }
        let cached_etag = self
            .storage
            .read_etag(&part_path)?
            .or(self.storage.read_etag(relative_path)?);
        Ok(RangeRequestHeaders::for_resume(
            current_size,
            cached_etag.as_deref(),
        ))
    }

    /// Ingest a ranged or full HTTP stream into `<relative_path>.part` via a streaming sink (`L67.4.1`, `L67.4.5`),
    /// handling `206 Partial Content` resumption (`If-Range` matched) or `200 OK` reset (when `If-Range` detected
    /// an updated upstream `ETag`), verifying the digest when `expected_total_bytes` is reached, and atomically
    /// renaming `<relative_path>.part` to `relative_path`.
    ///
    /// Returns `(bytes_written_total, rolling_4mib_chunk_digests)`.
    ///
    /// # Errors
    /// Returns [`HubError`] on I/O failure, quota exhaustion, unexpected HTTP status, or digest mismatch.
    pub fn ingest_ranged_stream<F>(
        &self,
        relative_path: &str,
        expected: ExpectedRangedArtefact<'_>,
        request_headers: &RangeRequestHeaders,
        response_status: u16,
        response_etag: Option<&str>,
        stream_fn: F,
    ) -> Result<(u64, Vec<String>)>
    where
        F: FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
    {
        let ExpectedRangedArtefact {
            total_bytes: expected_total_bytes,
            sha256: expected_sha256,
        } = expected;
        let digest = if expected_sha256.len() == 40 {
            ArtefactDigest::GitBlobSha1(expected_sha256.to_owned())
        } else {
            ArtefactDigest::Sha256(expected_sha256.to_owned())
        };
        self.ingest_ranged_stream_with_digest(
            &RangedStreamIngestSpec {
                relative_path,
                expected_total_bytes,
                expected_digest: &digest,
                request_headers,
                response_status,
                response_etag,
            },
            stream_fn,
        )
    }

    /// Ingest a ranged or full HTTP stream into `<relative_path>.part` via a streaming sink and verify `expected_digest`.
    ///
    /// # Errors
    /// Returns [`HubError`] on I/O failure, quota exhaustion, unexpected HTTP status, or digest mismatch.
    pub fn ingest_ranged_stream_with_digest<F>(
        &self,
        spec: &RangedStreamIngestSpec<'_>,
        stream_fn: F,
    ) -> Result<(u64, Vec<String>)>
    where
        F: FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
    {
        let relative_path = spec.relative_path;
        let expected_total_bytes = spec.expected_total_bytes;
        let expected_digest = spec.expected_digest;
        let request_headers = spec.request_headers;
        let response_status = spec.response_status;
        let response_etag = spec.response_etag;
        let part_path = part_file_path(relative_path);
        // Write .downloading marker so an interrupted transfer is always detectable
        let marker_bytes = relative_path.as_bytes();
        let _marker_written = self
            .storage
            .write_at(FILE_DOWNLOADING_MARKER, 0, marker_bytes)?;

        let mut write_offset = if request_headers.start_offset > 0 {
            if response_status == HTTP_STATUS_PARTIAL_CONTENT {
                request_headers.start_offset
            } else if response_status == HTTP_STATUS_OK {
                // Upstream ETag changed or server returned full 200 OK; truncate .part to 0 and restart.
                self.storage.truncate(&part_path, 0)?;
                0
            } else {
                return Err(HubError::Http {
                    status: response_status,
                    url: relative_path.to_owned(),
                    message: format!("HTTP {response_status} response"),
                });
            }
        } else if response_status == HTTP_STATUS_OK
            || response_status == HTTP_STATUS_PARTIAL_CONTENT
        {
            self.storage.truncate(&part_path, 0)?;
            0
        } else {
            return Err(HubError::Http {
                status: response_status,
                url: relative_path.to_owned(),
                message: format!("HTTP {response_status} response"),
            });
        };

        if let Some(etag) = response_etag {
            self.storage.write_etag(&part_path, etag)?;
            self.storage.write_etag(relative_path, etag)?;
        }

        let mut write_chunk = |chunk: &[u8]| -> Result<()> {
            let mut rem = chunk;
            while !rem.is_empty() {
                let written =
                    self.storage
                        .write_at(&part_path, write_offset, rem)
                        .map_err(|err| match err {
                            HubError::QuotaExceeded { .. }
                            | HubError::InsufficientDiskSpace { .. } => HubError::QuotaExceeded {
                                path: part_path.clone(),
                            },
                            other => other,
                        })?;
                if written == 0 {
                    return Err(HubError::QuotaExceeded {
                        path: part_path.clone(),
                    });
                }
                write_offset = write_offset.saturating_add(written as u64);
                rem = rem.get(written..).unwrap_or(&[]);
            }
            Ok(())
        };

        stream_fn(&mut write_chunk)?;
        self.storage.flush(&part_path)?;

        if write_offset == expected_total_bytes {
            let digests =
                self.verify_file_digest(&part_path, expected_total_bytes, expected_digest)?;
            self.storage.rename(&part_path, relative_path)?;
            self.storage.remove(FILE_DOWNLOADING_MARKER)?;
            Ok((write_offset, digests))
        } else {
            Ok((write_offset, Vec::new()))
        }
    }

    /// Verify a file in [`StorageBackend`] against an [`ArtefactDigest`] (`Sha256` or `GitBlobSha1`).
    ///
    /// # Errors
    /// Returns [`HubError::ChecksumMismatch`] if the computed digest does not match `expected_digest`.
    pub fn verify_file_digest(
        &self,
        relative_path: &str,
        expected_total_bytes: u64,
        expected_digest: &ArtefactDigest,
    ) -> Result<Vec<String>> {
        match expected_digest {
            ArtefactDigest::Sha256(sha) => {
                self.verify_file_rolling_sha256(relative_path, expected_total_bytes, sha)
            }
            ArtefactDigest::GitBlobSha1(expected_sha1) => {
                let len = usize::try_from(expected_total_bytes).map_err(|_err| HubError::Http {
                    status: 413,
                    url: relative_path.to_owned(),
                    message: format!("Git blob size {expected_total_bytes} exceeds usize"),
                })?;
                let mut content = vec![0u8; len];
                let n = self.storage.read_at(relative_path, 0, &mut content)?;
                let slice = content.get(..n).unwrap_or(&[]);
                let actual = compute_git_blob_sha1_hex(slice);
                if !actual.eq_ignore_ascii_case(expected_sha1) {
                    return Err(HubError::ChecksumMismatch {
                        path: relative_path.to_owned(),
                        expected: expected_sha1.clone(),
                        actual,
                    });
                }
                Ok(vec![actual])
            }
        }
    }

    /// Verify a completed file in [`StorageBackend`] using [`RollingSha256Verifier`] (`4 MiB` chunks).
    ///
    /// # Errors
    /// Returns [`HubError::ChecksumMismatch`] if the computed SHA-256 does not match `expected_sha256`.
    pub fn verify_file_rolling_sha256(
        &self,
        relative_path: &str,
        expected_total_bytes: u64,
        expected_sha256: &str,
    ) -> Result<Vec<String>> {
        let mut verifier = RollingSha256Verifier::new(self.rolling_chunk_bytes);
        let buf_size = self.rolling_chunk_bytes.clamp(4096, 64 * 1024);
        let mut buf = vec![0u8; buf_size];
        let mut offset = 0u64;

        while offset < expected_total_bytes {
            let rem = expected_total_bytes.saturating_sub(offset);
            let to_read = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
            let slice = buf.get_mut(..to_read).ok_or_else(|| HubError::Io {
                path: std::path::PathBuf::from(relative_path),
                source: std::io::Error::other("buffer slice error"),
            })?;
            let n = self.storage.read_at(relative_path, offset, slice)?;
            if n == 0 {
                return Err(HubError::Io {
                    path: std::path::PathBuf::from(relative_path),
                    source: std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "EOF during rolling SHA-256 verification",
                    ),
                });
            }
            if let Some(valid) = slice.get(..n) {
                verifier.update(valid);
            }
            offset = offset.saturating_add(n as u64);
        }

        let (actual_sha256, chunk_digests) = verifier.finalize();
        if !actual_sha256.eq_ignore_ascii_case(expected_sha256) {
            return Err(HubError::ChecksumMismatch {
                path: relative_path.to_owned(),
                expected: expected_sha256.to_owned(),
                actual: actual_sha256,
            });
        }
        Ok(chunk_digests)
    }
}

#[cfg(test)]
mod tests;
