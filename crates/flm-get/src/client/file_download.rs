//! Single-file resumable transfer: HTTP `Range` resume, streaming digest verification,
//! safetensors header alignment padding and cooperative cancellation
//! (`L67.4.1`–`L67.4.5`, `L84.D.1`).

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use futures::StreamExt;
use tokio::io::AsyncWriteExt;

use super::{HubClient, OFFLINE_REASON, progress::FileProgressSink};
use crate::{
    cancel::DownloadCancel,
    constants::{HTTP_STATUS_UNAUTHORIZED, MAX_SAFETENSORS_HEADER_BYTES, PART_SUFFIX},
    error::{HubError, Result},
    transport::{SlidingStallWatchdog, read_error_body},
    types::{ArtefactDigest, HubDownloadProgress, RepoTreeEntry},
    verify::{
        PartTransferMeta, StreamDigestVerifier, detect_part_extra_padding, hash_existing_prefix,
        hash_existing_prefix_into, read_part_meta_sidecar, remove_pad_sidecar,
        remove_part_meta_sidecar, verify_artefact_digest_on_disk, write_pad_sidecar,
        write_part_meta_sidecar,
    },
};

mod multipart_range;

/// File extension of safetensors shards whose JSON header is padded to
/// [`SAFETENSORS_HEADER_ALIGNMENT`] while streaming.
const SAFETENSORS_SUFFIX: &str = ".safetensors";

/// Width of the little-endian header-length prefix of a safetensors file.
const SAFETENSORS_HEADER_LEN_BYTES: usize = 8;

pub(super) fn clamp_usize_to_u32(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "retry count overflowed u32");
            u32::MAX
        }
    }
}

/// Alignment the JSON header is padded to so tensor data starts on a page boundary.
const SAFETENSORS_HEADER_ALIGNMENT: usize = 4096;

/// ASCII space: JSON-neutral padding byte appended to the safetensors header.
const SAFETENSORS_PAD_BYTE: u8 = 0x20;

/// Highest retry attempt that still doubles the back-off (`2^4 × base`).
pub(super) const MAX_BACKOFF_EXPONENT: usize = 4;

/// Computes exponential backoff in milliseconds with deterministic bounded jitter (`0..25%`),
/// capped by `max_retry_duration_ms`.
pub(super) fn compute_retry_backoff_ms(
    base_backoff_ms: u64,
    attempt: usize,
    seed_salt: u64,
    max_retry_duration_ms: u64,
) -> u64 {
    let exp = 1u64 << attempt.min(MAX_BACKOFF_EXPONENT);
    let base = base_backoff_ms.saturating_mul(exp);
    let jitter_span = (base >> 2).max(1);
    let mut x = seed_salt.wrapping_add(
        u64::try_from(attempt)
            .unwrap_or(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let jitter = if jitter_span <= 1 {
        0
    } else {
        (x ^ (x >> 31)) % jitter_span
    };
    let total = base.saturating_add(jitter);
    if max_retry_duration_ms > 0 {
        total.min(max_retry_duration_ms)
    } else {
        total
    }
}

/// Static description of one file transfer inside a repository download.
pub(super) struct FileDownloadContext<'a> {
    /// Fully resolved download URL.
    pub(super) url: &'a str,
    /// Manifest entry (relative path, size, digest).
    pub(super) entry: &'a RepoTreeEntry,
    /// Final destination path of the file.
    pub(super) dest_path: &'a Path,
    /// Repository identifier used in error messages.
    pub(super) repo_id: &'a str,
}

struct PartStreamState<'a> {
    part_path: &'a Path,
    start_offset: u64,
    response_etag: Option<&'a str>,
    verifier: &'a mut StreamDigestVerifier,
    header_buf: Vec<u8>,
    header_handled: bool,
}

struct SingleFileResumeState {
    part_path: PathBuf,
    expected_digest: ArtefactDigest,
    cached_etag: Option<String>,
    extra_padding: u64,
    logical_part_len: u64,
    start_offset: u64,
}

/// Outcome of buffering the leading bytes of a safetensors file.
#[derive(Debug)]
enum HeaderWrite {
    /// The full JSON header has not arrived yet; keep buffering.
    Incomplete,
    /// The padded header (plus any trailing payload bytes) was written; `u64` is the number of
    /// *network* bytes consumed from the buffer.
    Written(u64),
}

fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> HubError {
    move |source| HubError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn cancelled(ctx: &FileDownloadContext<'_>) -> HubError {
    HubError::Cancelled {
        repo: ctx.repo_id.to_owned(),
    }
}

/// HTTP status code `529 Site is Overloaded` (Anthropic / CDN overload).
pub(super) const HTTP_STATUS_OVERLOADED: u16 = 529;
const HEADER_RETRY_AFTER_MS: &str = "retry-after-ms";
const JITTER_PERMILLE_SPAN: u64 = 151;
const PERMILLE_DENOM: u64 = 1000;

#[derive(Debug)]
struct SingleFileAttemptFailure {
    err: HubError,
    retry_after_ms: Option<u64>,
}

impl From<HubError> for SingleFileAttemptFailure {
    fn from(err: HubError) -> Self {
        Self {
            err,
            retry_after_ms: None,
        }
    }
}

pub(crate) const fn is_retryable_http_status(status: u16) -> bool {
    matches!(
        status,
        0 | 408 | 429 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | HTTP_STATUS_OVERLOADED
    )
}

pub(crate) const fn is_retryable(err: &HubError) -> bool {
    match err {
        HubError::Http { status, .. } => is_retryable_http_status(*status),
        HubError::ChecksumMismatch { .. }
        | HubError::Offline { .. }
        | HubError::AuthRequired { .. }
        | HubError::Cancelled { .. }
        | HubError::InvalidRepoId { .. }
        | HubError::InvalidUrl { .. }
        | HubError::PathTraversal { .. }
        | HubError::UndigestedArtefact { .. }
        | HubError::InsufficientDiskSpace { .. }
        | HubError::QuotaExceeded { .. }
        | HubError::PersistenceRefused => false,
        _ => true,
    }
}

fn apply_retry_after_jitter(base_ms: u64, seed: u64, max_retry_duration_ms: u64) -> u64 {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let permille = (x ^ (x >> 31)) % JITTER_PERMILLE_SPAN;
    let jitter_ms = base_ms.saturating_mul(permille).div_euclid(PERMILLE_DENOM);
    let total = base_ms.saturating_add(jitter_ms);
    if max_retry_duration_ms > 0 {
        total.min(max_retry_duration_ms)
    } else {
        total
    }
}

pub(super) fn parse_retry_after_ms(
    headers: &http::HeaderMap,
    max_retry_duration_ms: u64,
    jitter_seed: u64,
) -> Option<u64> {
    if let Some(ms_hdr) = headers.get(HEADER_RETRY_AFTER_MS)
        && let Ok(s) = ms_hdr.to_str()
        && let Ok(ms_val) = s.trim().parse::<u64>()
    {
        return Some(apply_retry_after_jitter(
            ms_val,
            jitter_seed,
            max_retry_duration_ms,
        ));
    }
    let val = headers.get(http::header::RETRY_AFTER)?;
    let text = match val.to_str() {
        Ok(s) => s.trim(),
        Err(err) => {
            tracing::debug!(error = %err, "non-UTF-8 Retry-After header; ignoring");
            return None;
        }
    };
    let now_epoch_ms = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d
            .as_secs()
            .saturating_mul(1000)
            .saturating_add(u64::from(d.subsec_millis())),
        Err(err) => {
            tracing::trace!(error = %err, "system clock before UNIX_EPOCH");
            0
        }
    };
    let cap = (max_retry_duration_ms > 0).then_some(max_retry_duration_ms);
    let base_delay_ms = crate::http_date::compute_retry_after_delay_ms(text, now_epoch_ms, cap)?;
    Some(apply_retry_after_jitter(
        base_delay_ms,
        jitter_seed,
        max_retry_duration_ms,
    ))
}

/// Removes a `.part` file together with its `.pad` and `.part.meta` sidecars.
async fn discard_part_file(part_path: &Path) {
    remove_pad_sidecar(part_path).await;
    remove_part_meta_sidecar(part_path).await;
    if let Err(err) = tokio::fs::remove_file(part_path).await {
        tracing::warn!(
            path = %part_path.display(),
            error = %err,
            "Failed removing discarded .part file"
        );
    }
}

/// Atomically renames a complete, verified `.part` file onto its destination and cleans up sidecars.
async fn promote_part_to_destination(part_path: &Path, dest_path: &Path) -> Result<()> {
    remove_pad_sidecar(part_path).await;
    remove_part_meta_sidecar(part_path).await;
    tokio::fs::rename(part_path, dest_path)
        .await
        .map_err(io_error(dest_path))
}

/// If a truncated destination file (an interrupted legacy download) is longer than the current
/// `.part`, adopts it as the `.part` file. Returns the resulting `.part` length on disk.
async fn adopt_partial_destination(ctx: &FileDownloadContext<'_>, part_path: &Path) -> u64 {
    let existing_part_len = match tokio::fs::metadata(part_path).await {
        Ok(meta) if meta.is_file() => meta.len(),
        Ok(_not_a_file) => 0,
        Err(err) => {
            tracing::trace!(error = %err, path = %part_path.display(), "No .part file present");
            0
        }
    };
    match tokio::fs::metadata(ctx.dest_path).await {
        Ok(dest_meta)
            if dest_meta.is_file()
                && dest_meta.len() > existing_part_len
                && dest_meta.len() < ctx.entry.size =>
        {
            match tokio::fs::rename(ctx.dest_path, part_path).await {
                Ok(()) => dest_meta.len(),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Could not adopt partial destination file as .part file"
                    );
                    existing_part_len
                }
            }
        }
        Ok(_complete_or_shorter) => existing_part_len,
        Err(err) => {
            tracing::trace!(
                error = %err,
                path = %ctx.dest_path.display(),
                "Destination file does not exist or metadata unavailable"
            );
            existing_part_len
        }
    }
}

async fn open_part_file(part_path: &Path, start_offset: u64) -> Result<tokio::fs::File> {
    if start_offset > 0 {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(part_path)
            .await
            .map_err(io_error(part_path))
    } else {
        tokio::fs::File::create(part_path)
            .await
            .map_err(io_error(part_path))
    }
}

impl HubClient {
    /// Borrow the underlying `reqwest::Client` for streaming bundle ingestion (`L103.A.1`).
    #[must_use]
    pub(crate) const fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    /// Transfers one file with HTTP `Range` resume, retrying transient failures with exponential
    /// back-off. Cancellation is observed while waiting for headers, between chunks and during
    /// back-off; a cancelled attempt is never retried.
    pub(super) async fn download_file_with_retries<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
    ) -> Result<()> {
        let mut attempt = 0usize;
        loop {
            attempt = attempt.saturating_add(1);
            let failure = match self.execute_single_file_attempt(ctx, sink, cancel).await {
                Ok(()) => return Ok(()),
                Err(failure) => failure,
            };
            let err = failure.err;
            if !is_retryable(&err) || attempt >= self.config.max_retries.max(1) {
                return Err(err);
            }
            let resume_offset = sink.current_slot_done();
            let backoff_ms = failure.retry_after_ms.unwrap_or_else(|| {
                compute_retry_backoff_ms(
                    self.config.retry_backoff_ms,
                    attempt,
                    ctx.entry.size ^ resume_offset.wrapping_mul(31),
                    self.config.max_retry_duration_ms,
                )
            });
            let attempt_u32 = clamp_usize_to_u32(attempt);
            let max_retries_u32 = clamp_usize_to_u32(self.config.max_retries);
            sink.report_retrying(
                &ctx.entry.path,
                attempt_u32,
                max_retries_u32,
                backoff_ms,
                resume_offset,
                err.to_string(),
            );
            tracing::warn!(
                file = %ctx.entry.path,
                attempt = attempt,
                max_retries = self.config.max_retries,
                backoff_ms = backoff_ms,
                resume_offset = resume_offset,
                error = %err,
                "Download stream interrupted; retrying with HTTP Range resume"
            );
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    if !cancel.is_paused() {
                        let part_path = PathBuf::from(format!("{}{PART_SUFFIX}", ctx.dest_path.display()));
                        discard_part_file(&part_path).await;
                    }
                    return Err(cancelled(ctx));
                }
                () = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
            }
        }
    }

    async fn execute_single_file_attempt<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
    ) -> std::result::Result<(), SingleFileAttemptFailure> {
        let part_path = PathBuf::from(format!("{}{PART_SUFFIX}", ctx.dest_path.display()));
        let expected_digest = ctx.entry.artefact_digest()?;

        if self.config.multipart_threshold_bytes > 0
            && ctx.entry.size >= self.config.multipart_threshold_bytes
        {
            return self
                .execute_multipart_file_attempt(ctx, &part_path, &expected_digest, sink, cancel)
                .await
                .map_err(SingleFileAttemptFailure::from);
        }

        let Ok(range_slot_guard) = self.transfer_coordinator.acquire_range_slot(cancel).await
        else {
            return Err(SingleFileAttemptFailure::from(cancelled(ctx)));
        };

        let Some(mut resume) = self
            .inspect_existing_part_state(ctx, part_path, expected_digest, sink)
            .await?
        else {
            return Ok(());
        };

        let mut verifier = StreamDigestVerifier::new(&resume.expected_digest, ctx.entry.size);
        let Some((resp, response_etag)) = self
            .open_and_validate_single_file_response(ctx, &mut resume, &mut verifier, sink, cancel)
            .await?
        else {
            return Ok(());
        };

        write_part_meta_sidecar(
            &resume.part_path,
            &PartTransferMeta {
                etag: response_etag.clone(),
                expected_size: ctx.entry.size,
                committed_bytes: resume.start_offset,
            },
        )
        .await;

        if resume.start_offset > 0 {
            sink.report_resuming(&ctx.entry.path, resume.start_offset, ctx.entry.size);
            if self.config.verify_lfs_sha256 {
                self.seed_verifier_with_prefix(
                    &mut verifier,
                    &resume.part_path,
                    resume.start_offset,
                    resume.extra_padding,
                )
                .await?;
            }
        }

        let is_safetensors = ctx.entry.path.ends_with(SAFETENSORS_SUFFIX);
        let mut state = PartStreamState {
            part_path: &resume.part_path,
            start_offset: resume.start_offset,
            response_etag: response_etag.as_deref(),
            verifier: &mut verifier,
            header_buf: Vec::new(),
            header_handled: !is_safetensors || resume.start_offset > 0,
        };
        let current_offset = self
            .stream_response_to_part_file(resp, &mut state, ctx, sink, cancel)
            .await?;
        drop(range_slot_guard);
        if current_offset != ctx.entry.size {
            return Err(SingleFileAttemptFailure::from(
                HubError::IncompleteDownload {
                    path: ctx.entry.path.clone(),
                    received: current_offset,
                    expected: ctx.entry.size,
                },
            ));
        }
        if self.config.verify_lfs_sha256
            && let Err(err) = verifier.finalize(&ctx.entry.path)
        {
            discard_part_file(&resume.part_path).await;
            return Err(SingleFileAttemptFailure::from(err));
        }
        promote_part_to_destination(&resume.part_path, ctx.dest_path)
            .await
            .map_err(SingleFileAttemptFailure::from)
    }

    async fn inspect_existing_part_state<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        part_path: PathBuf,
        expected_digest: ArtefactDigest,
        sink: &FileProgressSink<'_, '_, F>,
    ) -> Result<Option<SingleFileResumeState>> {
        let mut existing_meta = read_part_meta_sidecar(&part_path).await;
        if let Some(meta) = &existing_meta
            && meta.expected_size != ctx.entry.size
        {
            discard_part_file(&part_path).await;
            existing_meta = None;
        }
        let cached_etag = existing_meta.as_ref().and_then(|m| m.etag.clone());

        let existing_part_len = adopt_partial_destination(ctx, &part_path).await;
        let mut extra_padding = detect_part_extra_padding(&part_path).await;
        let logical_part_len = existing_part_len.saturating_sub(extra_padding);

        // When `.part` is already at `ctx.entry.size` and there is no cached ETag to validate
        // (or offline mode is active), promote immediately. If a cached ETag exists, we send
        // `Range: bytes=<entry.size>-` + `If-Range: <etag>` so `416` promotes immediately while
        // `200 OK` (rotated ETag) truncates and downloads the new version (`L104.E.1`).
        if logical_part_len == ctx.entry.size
            && ctx.entry.size > 0
            && (self.config.offline || cached_etag.is_none())
        {
            self.promote_complete_part(ctx, &part_path, &expected_digest, extra_padding, sink)
                .await?;
            return Ok(None);
        }
        if self.config.offline {
            return Err(HubError::Offline {
                url: ctx.url.to_owned(),
                reason: OFFLINE_REASON.to_owned(),
            });
        }
        let start_offset = if logical_part_len > ctx.entry.size {
            discard_part_file(&part_path).await;
            extra_padding = 0;
            0
        } else {
            logical_part_len
        };
        Ok(Some(SingleFileResumeState {
            part_path,
            expected_digest,
            cached_etag,
            extra_padding,
            logical_part_len,
            start_offset,
        }))
    }

    async fn open_and_validate_single_file_response<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        resume: &mut SingleFileResumeState,
        verifier: &mut StreamDigestVerifier,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
    ) -> std::result::Result<Option<(reqwest::Response, Option<String>)>, SingleFileAttemptFailure>
    {
        let resp = self
            .open_file_response(
                ctx,
                resume.start_offset,
                resume.cached_etag.as_deref(),
                cancel,
            )
            .await?;
        let status = resp.status();
        if status.as_u16() == HTTP_STATUS_UNAUTHORIZED {
            return Err(SingleFileAttemptFailure::from(HubError::AuthRequired {
                repo: ctx.repo_id.to_owned(),
            }));
        }
        if status == http::StatusCode::RANGE_NOT_SATISFIABLE {
            if resume.logical_part_len == ctx.entry.size && ctx.entry.size > 0 {
                self.promote_complete_part(
                    ctx,
                    &resume.part_path,
                    &resume.expected_digest,
                    resume.extra_padding,
                    sink,
                )
                .await?;
                return Ok(None);
            }
            discard_part_file(&resume.part_path).await;
            return Err(SingleFileAttemptFailure::from(HubError::Http {
                status: status.as_u16(),
                url: ctx.url.to_owned(),
                message: "416 Range Not Satisfiable on incomplete .part; discarded for clean retry"
                    .to_owned(),
            }));
        }
        let resp = self
            .validate_single_file_http_status(resp, ctx, resume, verifier)
            .await?;
        let response_etag = resp
            .headers()
            .get(http::header::ETAG)
            .and_then(|v| match v.to_str() {
                Ok(s) => Some(s.to_owned()),
                Err(err) => {
                    tracing::debug!(url = %ctx.url, error = %err, "non-UTF-8 ETag header in file download; ignoring");
                    None
                }
            })
            .or_else(|| resume.cached_etag.clone());
        Ok(Some((resp, response_etag)))
    }

    async fn validate_single_file_http_status(
        &self,
        resp: reqwest::Response,
        ctx: &FileDownloadContext<'_>,
        resume: &mut SingleFileResumeState,
        verifier: &mut StreamDigestVerifier,
    ) -> std::result::Result<reqwest::Response, SingleFileAttemptFailure> {
        let status = resp.status();
        let code = status.as_u16();
        if is_retryable_http_status(code) {
            let retry_after_ms = parse_retry_after_ms(
                resp.headers(),
                self.config.max_retry_duration_ms,
                ctx.entry.size ^ u64::from(code),
            );
            let body = read_error_body(resp).await;
            return Err(SingleFileAttemptFailure {
                err: HubError::Http {
                    status: code,
                    url: ctx.url.to_owned(),
                    message: body,
                },
                retry_after_ms,
            });
        }

        if resume.start_offset > 0 && status == http::StatusCode::OK {
            let truncated_file = tokio::fs::File::create(&resume.part_path)
                .await
                .map_err(io_error(&resume.part_path))?;
            truncated_file
                .set_len(0)
                .await
                .map_err(io_error(&resume.part_path))?;
            remove_pad_sidecar(&resume.part_path).await;
            remove_part_meta_sidecar(&resume.part_path).await;
            resume.extra_padding = 0;
            resume.start_offset = 0;
            verifier.reset(ctx.entry.size);
        } else if !status.is_success() && status != http::StatusCode::PARTIAL_CONTENT {
            let body = read_error_body(resp).await;
            return Err(SingleFileAttemptFailure::from(HubError::Http {
                status: code,
                url: ctx.url.to_owned(),
                message: body,
            }));
        }
        Ok(resp)
    }

    /// A `.part` file already holds every byte: verify it (if enabled) and promote it.
    async fn promote_complete_part<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        part_path: &Path,
        expected_digest: &ArtefactDigest,
        extra_padding: u64,
        sink: &FileProgressSink<'_, '_, F>,
    ) -> Result<()> {
        if self.config.verify_lfs_sha256
            && let Err(err) = verify_artefact_digest_on_disk(
                part_path,
                &ctx.entry.path,
                expected_digest,
                ctx.entry.size,
                extra_padding,
                self.config.chunk_size_bytes,
                &mut |event| sink.forward(event),
            )
            .await
        {
            discard_part_file(part_path).await;
            return Err(err);
        }
        sink.add_baseline(ctx.entry.size);
        promote_part_to_destination(part_path, ctx.dest_path).await
    }

    /// Sends the (optionally ranged, optionally `If-Range`-validated, optionally authenticated)
    /// request, aborting if cancellation or the header idle timeout fires (`L104.E.1`).
    async fn open_file_response(
        &self,
        ctx: &FileDownloadContext<'_>,
        start_offset: u64,
        cached_etag: Option<&str>,
        cancel: &mut DownloadCancel,
    ) -> Result<reqwest::Response> {
        let mut req = self.http.get(ctx.url);
        if let Some(token) = self.config.hub_token_for_url(ctx.url) {
            req = req.bearer_auth(token.as_str());
        }
        if start_offset > 0 {
            req = req.header(http::header::RANGE, format!("bytes={start_offset}-"));
            if let Some(etag) = cached_etag.filter(|s| !s.trim().is_empty()) {
                req = req.header(http::header::IF_RANGE, etag);
            }
        }
        let idle_ms = self
            .config
            .request_timeout_ms
            .unwrap_or(self.config.chunk_idle_timeout_ms)
            .max(1);
        let idle_dur = Duration::from_millis(idle_ms);
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(cancelled(ctx)),
            sent = tokio::time::timeout(idle_dur, req.send()) => match sent {
                Ok(Ok(resp)) => Ok(resp),
                Ok(Err(err)) => Err(HubError::Network {
                    url: ctx.url.to_owned(),
                    details: err.to_string(),
                }),
                Err(elapsed) => {
                    tracing::debug!(url = %ctx.url, error = %elapsed, "header stall watchdog fired in file download");
                    Err(HubError::Network {
                        url: ctx.url.to_owned(),
                        details: format!("header stall watchdog fired after {idle_ms} ms"),
                    })
                }
            },
        }
    }

    /// Feeds the already-present `.part` prefix into the streaming verifier before resuming.
    async fn seed_verifier_with_prefix(
        &self,
        verifier: &mut StreamDigestVerifier,
        part_path: &Path,
        start_offset: u64,
        extra_padding: u64,
    ) -> Result<()> {
        match verifier {
            StreamDigestVerifier::Sha256 { hasher, .. } => {
                hash_existing_prefix(
                    part_path,
                    start_offset,
                    extra_padding,
                    self.config.chunk_size_bytes,
                    hasher,
                )
                .await
            }
            StreamDigestVerifier::GitBlobSha1 { hasher, .. } => {
                hash_existing_prefix_into(
                    part_path,
                    start_offset,
                    extra_padding,
                    self.config.chunk_size_bytes,
                    &mut |chunk| {
                        hasher.update(chunk);
                    },
                )
                .await
            }
        }
    }

    async fn stream_response_to_part_file<F: FnMut(HubDownloadProgress)>(
        &self,
        resp: reqwest::Response,
        state: &mut PartStreamState<'_>,
        ctx: &FileDownloadContext<'_>,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
    ) -> Result<u64> {
        let mut file = open_part_file(state.part_path, state.start_offset).await?;
        let mut current_offset = state.start_offset;
        let mut stream = resp.bytes_stream();
        let mut watchdog = SlidingStallWatchdog::with_coordinator(
            &self.config,
            std::sync::Arc::clone(&self.transfer_coordinator),
        );

        loop {
            let idle_dur = watchdog.chunk_idle_timeout();
            let next = tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    if cancel.is_paused() {
                        Self::flush_and_persist_part_meta(
                            &mut file,
                            state,
                            ctx.entry.size,
                            current_offset,
                        )
                        .await?;
                        file.sync_all().await.map_err(io_error(state.part_path))?;
                    } else {
                        drop(file);
                        discard_part_file(state.part_path).await;
                    }
                    return Err(cancelled(ctx));
                }
                timed = tokio::time::timeout(idle_dur, stream.next()) => match timed {
                    Ok(item) => item,
                    Err(elapsed) => {
                        tracing::debug!(url = %ctx.url, error = %elapsed, "chunk idle timeout elapsed during file stream");
                        Self::flush_and_persist_part_meta(&mut file, state, ctx.entry.size, current_offset).await?;
                        return Err(HubError::Network {
                            url: ctx.url.to_owned(),
                            details: format!(
                                "per-chunk sliding stall watchdog fired after {} ms at offset {current_offset}",
                                idle_dur.as_millis()
                            ),
                        });
                    }
                },
            };
            let Some(chunk_res) = next else {
                break;
            };
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(err) => {
                    Self::flush_and_persist_part_meta(
                        &mut file,
                        state,
                        ctx.entry.size,
                        current_offset,
                    )
                    .await?;
                    return Err(HubError::Network {
                        url: ctx.url.to_owned(),
                        details: format!("stream read error: {err}"),
                    });
                }
            };
            if let Err(low_speed_err) = watchdog.record_chunk(chunk.len(), ctx.url) {
                Self::flush_and_persist_part_meta(&mut file, state, ctx.entry.size, current_offset)
                    .await?;
                return Err(low_speed_err);
            }

            let Some(consumed) = self
                .consume_part_stream_chunk(&mut file, &chunk, state, ctx.url)
                .await?
            else {
                continue;
            };
            current_offset = current_offset.saturating_add(consumed);
            sink.report_offset(&ctx.entry.path, current_offset);
        }

        if !state.header_handled && !state.header_buf.is_empty() {
            file.write_all(&state.header_buf)
                .await
                .map_err(io_error(state.part_path))?;
            if self.config.verify_lfs_sha256 {
                state.verifier.update(&state.header_buf);
            }
            current_offset = current_offset.saturating_add(state.header_buf.len() as u64);
        }

        file.flush().await.map_err(io_error(state.part_path))?;
        file.sync_all().await.map_err(io_error(state.part_path))?;
        Self::flush_and_persist_part_meta(&mut file, state, ctx.entry.size, current_offset).await?;
        Ok(current_offset)
    }

    async fn flush_and_persist_part_meta(
        file: &mut tokio::fs::File,
        state: &PartStreamState<'_>,
        expected_size: u64,
        committed_bytes: u64,
    ) -> Result<()> {
        file.flush().await.map_err(io_error(state.part_path))?;
        write_part_meta_sidecar(
            state.part_path,
            &PartTransferMeta {
                etag: state.response_etag.map(ToOwned::to_owned),
                expected_size,
                committed_bytes,
            },
        )
        .await;
        Ok(())
    }

    async fn consume_part_stream_chunk(
        &self,
        file: &mut tokio::fs::File,
        chunk: &[u8],
        state: &mut PartStreamState<'_>,
        url: &str,
    ) -> Result<Option<u64>> {
        if state.header_handled {
            file.write_all(chunk)
                .await
                .map_err(io_error(state.part_path))?;
            if self.config.verify_lfs_sha256 {
                state.verifier.update(chunk);
            }
            Ok(Some(chunk.len() as u64))
        } else {
            state.header_buf.extend_from_slice(chunk);
            match self.try_write_padded_header(file, state, url).await? {
                HeaderWrite::Incomplete => Ok(None),
                HeaderWrite::Written(consumed) => {
                    state.header_handled = true;
                    Ok(Some(consumed))
                }
            }
        }
    }

    /// Once the complete JSON header of a safetensors file is buffered, writes it padded to
    /// [`SAFETENSORS_HEADER_ALIGNMENT`] (recording the padding in the sidecar) followed by any
    /// payload bytes that arrived in the same chunks.
    async fn try_write_padded_header(
        &self,
        file: &mut tokio::fs::File,
        state: &mut PartStreamState<'_>,
        url: &str,
    ) -> Result<HeaderWrite> {
        let header_buf = state.header_buf.as_slice();
        let Some(len_prefix) = header_buf.get(..SAFETENSORS_HEADER_LEN_BYTES) else {
            return Ok(HeaderWrite::Incomplete);
        };
        let mut len_bytes = [0u8; SAFETENSORS_HEADER_LEN_BYTES];
        len_bytes.copy_from_slice(len_prefix);
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(HubError::Network {
                url: url.to_owned(),
                details: format!(
                    "safetensors header length {header_len} exceeds maximum allowed {MAX_SAFETENSORS_HEADER_BYTES} bytes"
                ),
            });
        }
        let Ok(header_len_usize) = usize::try_from(header_len) else {
            return Err(HubError::Network {
                url: url.to_owned(),
                details: "header length overflow".into(),
            });
        };
        let target_len = SAFETENSORS_HEADER_LEN_BYTES.saturating_add(header_len_usize);
        let Some(header) = header_buf.get(..target_len) else {
            return Ok(HeaderWrite::Incomplete);
        };

        let mut padded_header = header.to_vec();
        let rem = target_len % SAFETENSORS_HEADER_ALIGNMENT;
        if rem != 0 {
            let extra_needed = SAFETENSORS_HEADER_ALIGNMENT - rem;
            padded_header.extend(std::iter::repeat_n(SAFETENSORS_PAD_BYTE, extra_needed));
            let new_len = header_len.saturating_add(extra_needed as u64);
            if let Some(dest) = padded_header.get_mut(..SAFETENSORS_HEADER_LEN_BYTES) {
                dest.copy_from_slice(&new_len.to_le_bytes());
            }
            write_pad_sidecar(state.part_path, extra_needed).await;
        }
        file.write_all(&padded_header)
            .await
            .map_err(io_error(state.part_path))?;
        if let Some(remainder) = header_buf.get(target_len..)
            && !remainder.is_empty()
        {
            file.write_all(remainder)
                .await
                .map_err(io_error(state.part_path))?;
        }
        if self.config.verify_lfs_sha256 {
            state.verifier.update(header_buf);
        }
        Ok(HeaderWrite::Written(header_buf.len() as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_try_write_padded_header_rejects_oversized_safetensors_header() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let part_path = temp_dir.path().join("corrupt.safetensors.part");
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .expect("create part file");
        let digest = ArtefactDigest::Sha256(
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(), // FIXTURE-DIGEST: SHA-256 test digest of empty payload
        );
        let mut verifier = StreamDigestVerifier::new(&digest, 1024);
        let oversized_len = MAX_SAFETENSORS_HEADER_BYTES + 1;
        let mut state = PartStreamState {
            part_path: &part_path,
            start_offset: 0,
            response_etag: None,
            verifier: &mut verifier,
            header_buf: oversized_len.to_le_bytes().to_vec(),
            header_handled: false,
        };
        let client = HubClient::new();
        let res = client
            .try_write_padded_header(
                &mut file,
                &mut state,
                "https://huggingface.co/org/model/resolve/main/corrupt.safetensors",
            )
            .await;
        assert!(
            matches!(res, Err(HubError::Network { ref details, .. }) if details.contains("exceeds maximum allowed")),
            "expected oversized safetensors header error, got {res:?}"
        );
    }
}
