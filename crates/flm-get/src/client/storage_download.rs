//! Resumable `StorageBackend` (OPFS / custom storage) repository download with bounded
//! `Range`-resume retries and jitter (`L67.4.1`–`L67.4.7`).

use std::path::PathBuf;

use super::{HubClient, TransferTimer, map_http_401};
use crate::{
    bridge::{BrowserDownloadBridge, StorageBackend},
    constants::{FILE_DOWNLOADING_MARKER, FILE_VERIFIED_MANIFEST},
    error::{HubError, Result},
    types::{HubDownloadProgress, HubSource, RepoTreeEntry, VerifiedManifest},
};

const MAX_STORAGE_PROGRESS_RECONNECTS: usize = 32;
const MAX_STORAGE_BACKOFF_EXPONENT: usize = 4;

/// Cumulative repository download byte counters used while retrying one file entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RepoByteProgress {
    cumulative_done_before_file: u64,
    total_repo_bytes: u64,
}

const fn is_storage_error_retryable(err: &HubError) -> bool {
    match err {
        HubError::Http { status, .. } => matches!(
            *status,
            0 | 408 | 429 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529
        ),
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

const fn compute_storage_retry_backoff_ms(
    base_backoff_ms: u64,
    attempt: usize,
    seed_salt: u64,
    max_retry_duration_ms: u64,
) -> u64 {
    let shift = if attempt > MAX_STORAGE_BACKOFF_EXPONENT {
        MAX_STORAGE_BACKOFF_EXPONENT
    } else {
        attempt
    };
    let base = base_backoff_ms.saturating_mul(1u64 << shift);
    let quarter = base >> 2;
    let span = if quarter > 1 { quarter } else { 1 };
    let mut x = seed_salt.wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let jitter = if span <= 1 { 0 } else { (x ^ (x >> 31)) % span };
    let total = base.saturating_add(jitter);
    if max_retry_duration_ms > 0 && total > max_retry_duration_ms {
        max_retry_duration_ms
    } else {
        total
    }
}

fn clamp_attempt_u32(val: usize) -> u32 {
    const MAX_TRACKED_ATTEMPTS: u32 = 1_000_000;
    match u32::try_from(val) {
        Ok(v) => v.min(MAX_TRACKED_ATTEMPTS),
        Err(err) => {
            tracing::warn!(error = %err, val, "retry attempt counter exceeded u32; clamping");
            MAX_TRACKED_ATTEMPTS
        }
    }
}

impl HubClient {
    /// Downloads all files in `source` into a [`StorageBackend`] (OPFS or custom storage) using
    /// [`crate::bridge::HubTransport::get_range_streaming`], crash-safe `.part` + `.downloading` markers,
    /// `1.05x` quota preflight, bounded Range-resume retries with jitter, streaming `Sha256` / `GitBlobSha1`
    /// verification, and `.flm_verified.json` (`schema_version: 1`) (`L67.4.1`–`L67.4.7`).
    ///
    /// # Errors
    /// Returns [`HubError`] on quota insufficiency, HTTP 401 (`AuthRequired`), network failure, or digest mismatch.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn download_repo_to_storage<B: StorageBackend>(
        &self,
        source: &HubSource,
        bridge: &BrowserDownloadBridge<B>,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<VerifiedManifest> {
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());

        on_progress(HubDownloadProgress::FetchingManifest {
            repo: effective_source.repo_id.to_string(),
        });

        let files = self
            .list_repo_files_for_storage_with_retries(&effective_source, &mut on_progress)
            .await?;
        let total_repo_bytes: u64 = files.iter().map(RepoTreeEntry::effective_size).sum();
        let quota = bridge.preflight_quota(total_repo_bytes)?;
        tracing::debug!(
            available_bytes = quota.available_bytes,
            persisted = quota.persisted,
            total_repo_bytes,
            "Storage quota preflight passed"
        );
        let mut verified_manifest = load_storage_verified_manifest(bridge.storage())?;

        let total_files = files.len();
        let mut cumulative_done = 0u64;
        let mut timer = TransferTimer::new(0);

        for (idx, entry) in files.iter().enumerate() {
            let file_index = idx + 1;
            let file_size = entry.effective_size();
            let digest = entry.artefact_digest()?;

            let current_len = bridge.storage().file_size(&entry.path)?;
            if verified_manifest.is_verified(entry, current_len) {
                cumulative_done = cumulative_done.saturating_add(file_size);
                timer.add_baseline_bytes(file_size);
                continue;
            }

            self.download_entry_to_storage_with_retries(
                &effective_source,
                bridge,
                entry,
                &digest,
                RepoByteProgress {
                    cumulative_done_before_file: cumulative_done,
                    total_repo_bytes,
                },
                &mut on_progress,
            )
            .await?;

            cumulative_done = cumulative_done.saturating_add(file_size);
            let (bytes_per_s, eta_secs) = timer.compute_metrics(cumulative_done, total_repo_bytes);
            on_progress(HubDownloadProgress::Downloading {
                current_file: entry.path.clone(),
                file_index,
                total_files,
                done_bytes: cumulative_done,
                total_bytes: total_repo_bytes,
                bytes_per_s,
                eta_secs,
            });

            verified_manifest.insert_digest(entry.path.clone(), file_size, digest);
            let manifest_bytes = verified_manifest.to_json_bytes()?;
            bridge.storage().truncate(FILE_VERIFIED_MANIFEST, 0)?;
            write_all_at(bridge.storage(), FILE_VERIFIED_MANIFEST, 0, &manifest_bytes)?;
            bridge.storage().flush(FILE_VERIFIED_MANIFEST)?;
        }

        on_progress(HubDownloadProgress::Ready {
            path: PathBuf::from(effective_source.repo_id.folder_name()),
            bytes_on_disk: cumulative_done,
            files_count: total_files,
        });
        Ok(verified_manifest)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    async fn list_repo_files_for_storage_with_retries(
        &self,
        effective_source: &HubSource,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<Vec<RepoTreeEntry>> {
        let max_attempts = self.config.max_retries.max(1);
        let mut attempt = 0usize;
        loop {
            attempt = attempt.saturating_add(1);
            match self.list_repo_files(effective_source).await {
                Ok(files) => return Ok(files),
                Err(err) => {
                    if !is_storage_error_retryable(&err) || attempt >= max_attempts {
                        return Err(err);
                    }
                    let backoff_ms = compute_storage_retry_backoff_ms(
                        self.config.retry_backoff_ms,
                        attempt,
                        effective_source.repo_id.to_string().len() as u64,
                        self.config.max_retry_duration_ms,
                    );
                    on_progress(HubDownloadProgress::Retrying {
                        current_file: "manifest".to_owned(),
                        attempt: clamp_attempt_u32(attempt),
                        max_retries: clamp_attempt_u32(max_attempts),
                        next_retry_in_ms: backoff_ms,
                        resume_offset: 0,
                        done_bytes: 0,
                        total_bytes: 0,
                        reason: err.to_string(),
                    });
                    self.transport.sleep_ms(backoff_ms).await;
                }
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    async fn download_entry_to_storage_with_retries<B: StorageBackend>(
        &self,
        effective_source: &HubSource,
        bridge: &BrowserDownloadBridge<B>,
        entry: &RepoTreeEntry,
        digest: &crate::types::ArtefactDigest,
        repo_progress: RepoByteProgress,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<()> {
        let RepoByteProgress {
            cumulative_done_before_file,
            total_repo_bytes,
        } = repo_progress;
        let part_path = crate::bridge::part_file_path(&entry.path);
        let max_hard_attempts = self.config.max_retries.max(1);
        let mut hard_attempts = 0usize;
        let mut progress_reconnects = 0usize;

        loop {
            let offset_before = bridge.storage().file_size(&part_path)?;
            match self
                .download_entry_to_storage(effective_source, bridge, entry, digest)
                .await
            {
                Ok(()) => return Ok(()),
                Err(err) => {
                    if !is_storage_error_retryable(&err) {
                        return Err(err);
                    }
                    if let Err(flush_err) = bridge.storage().flush(&part_path) {
                        tracing::debug!(error = %flush_err, path = %part_path, "Failed flushing OPFS .part before retry");
                    }
                    let offset_after = bridge
                        .storage()
                        .file_size(&part_path)
                        .unwrap_or(offset_before);
                    if offset_after > offset_before
                        && progress_reconnects < MAX_STORAGE_PROGRESS_RECONNECTS
                    {
                        progress_reconnects = progress_reconnects.saturating_add(1);
                        hard_attempts = 0;
                    } else {
                        hard_attempts = hard_attempts.saturating_add(1);
                        if hard_attempts >= max_hard_attempts {
                            return Err(err);
                        }
                    }
                    let attempt_num = hard_attempts.max(1);
                    let backoff_ms = compute_storage_retry_backoff_ms(
                        self.config.retry_backoff_ms,
                        attempt_num,
                        entry.effective_size() ^ offset_after.wrapping_mul(31),
                        self.config.max_retry_duration_ms,
                    );
                    on_progress(HubDownloadProgress::Retrying {
                        current_file: entry.path.clone(),
                        attempt: clamp_attempt_u32(attempt_num),
                        max_retries: clamp_attempt_u32(max_hard_attempts),
                        next_retry_in_ms: backoff_ms,
                        resume_offset: offset_after,
                        done_bytes: cumulative_done_before_file.saturating_add(offset_after),
                        total_bytes: total_repo_bytes,
                        reason: err.to_string(),
                    });
                    self.transport.sleep_ms(backoff_ms).await;
                }
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    async fn download_entry_to_storage<B: StorageBackend>(
        &self,
        effective_source: &HubSource,
        bridge: &BrowserDownloadBridge<B>,
        entry: &RepoTreeEntry,
        digest: &crate::types::ArtefactDigest,
    ) -> Result<()> {
        let file_size = entry.effective_size();
        let req_headers = bridge.prepare_resume_headers(&entry.path, file_size)?;
        let file_url = effective_source.provider.resolve_file_url(
            &effective_source.repo_id,
            &effective_source.revision,
            &entry.path,
        );

        let part_path = crate::bridge::part_file_path(&entry.path);
        write_all_at(
            bridge.storage(),
            FILE_DOWNLOADING_MARKER,
            0,
            entry.path.as_bytes(),
        )?;
        if req_headers.start_offset == 0 {
            bridge.storage().truncate(&part_path, 0)?;
        }
        let write_base_offset = std::sync::atomic::AtomicU64::new(req_headers.start_offset);
        let streamed_bytes = std::sync::atomic::AtomicU64::new(0);
        let storage_ref = bridge.storage();
        let token = self.config.hub_token_for_url(&file_url);
        let meta = self
            .transport
            .get_range_streaming_with_meta(
                &file_url,
                &req_headers,
                token.as_ref(),
                &mut |resp_meta| {
                    if req_headers.start_offset > 0
                        && resp_meta.status == crate::bridge::RangeStatus::Ok200
                    {
                        if streamed_bytes.load(std::sync::atomic::Ordering::Acquire) == 0 {
                            storage_ref.truncate(&part_path, 0)?;
                            write_base_offset.store(0, std::sync::atomic::Ordering::Release);
                        }
                        if let Some(etag) = resp_meta.etag.as_deref() {
                            storage_ref.write_etag(&part_path, etag)?;
                            storage_ref.write_etag(&entry.path, etag)?;
                        }
                    } else if let Some(etag) = resp_meta.etag.as_deref() {
                        storage_ref.write_etag(&part_path, etag)?;
                    }
                    Ok(())
                },
                &mut |chunk| {
                    let prev_streamed = streamed_bytes.load(std::sync::atomic::Ordering::Acquire);
                    let write_pos = write_base_offset
                        .load(std::sync::atomic::Ordering::Acquire)
                        .saturating_add(prev_streamed);
                    write_all_at(storage_ref, &part_path, write_pos, chunk)?;
                    streamed_bytes.store(
                        prev_streamed.saturating_add(chunk.len() as u64),
                        std::sync::atomic::Ordering::Release,
                    );
                    Ok(())
                },
            )
            .await
            .map_err(|err| map_http_401(err, &effective_source.repo_id.to_string()))?;

        let status_code = meta.status.as_u16();
        if status_code != crate::bridge::HTTP_STATUS_OK
            && status_code != crate::bridge::HTTP_STATUS_PARTIAL_CONTENT
        {
            return Err(HubError::Http {
                status: status_code,
                url: entry.path.clone(),
                message: format!("HTTP {status_code} response"),
            });
        }
        let effective_base = write_base_offset.load(std::sync::atomic::Ordering::Acquire);
        let total_streamed = streamed_bytes.load(std::sync::atomic::Ordering::Acquire);
        let written = if effective_base > 0 && status_code == crate::bridge::HTTP_STATUS_OK {
            shift_part_file_to_zero(storage_ref, &part_path, effective_base, total_streamed)?
        } else {
            effective_base.saturating_add(total_streamed)
        };

        if let Some(etag) = meta.etag.as_deref() {
            storage_ref.write_etag(&part_path, etag)?;
            storage_ref.write_etag(&entry.path, etag)?;
        }
        storage_ref.flush(&part_path)?;
        let chunk_digests = bridge.verify_file_digest(&part_path, written, digest)?;
        tracing::trace!(
            path = %entry.path,
            verified_chunks = chunk_digests.len(),
            "Verified downloaded storage artefact digest"
        );
        storage_ref.rename(&part_path, &entry.path)?;
        storage_ref.remove(FILE_DOWNLOADING_MARKER)?;

        if written != file_size {
            return Err(HubError::IncompleteDownload {
                path: entry.path.clone(),
                received: written,
                expected: file_size,
            });
        }
        Ok(())
    }
}

fn load_storage_verified_manifest<B: StorageBackend>(storage: &B) -> Result<VerifiedManifest> {
    let existing_manifest_len = storage.file_size(FILE_VERIFIED_MANIFEST)?;
    match usize::try_from(existing_manifest_len) {
        Ok(manifest_len) if manifest_len > 0 => {
            let mut buf = vec![0u8; manifest_len];
            let n = storage.read_at(FILE_VERIFIED_MANIFEST, 0, &mut buf)?;
            let slice = buf.get(..n).unwrap_or(&[]);
            VerifiedManifest::from_json_bytes(slice)
        }
        Ok(_) => Ok(VerifiedManifest::new()),
        Err(err) => {
            tracing::warn!(error = %err, "manifest file length exceeds usize; resetting manifest");
            Ok(VerifiedManifest::new())
        }
    }
}

fn write_all_at<B: StorageBackend>(
    storage: &B,
    path: &str,
    mut offset: u64,
    mut rem: &[u8],
) -> Result<()> {
    while !rem.is_empty() {
        let written = storage
            .write_at(path, offset, rem)
            .map_err(|err| match err {
                HubError::QuotaExceeded { .. } | HubError::InsufficientDiskSpace { .. } => {
                    HubError::QuotaExceeded {
                        path: path.to_owned(),
                    }
                }
                other => other,
            })?;
        if written == 0 {
            return Err(HubError::QuotaExceeded {
                path: path.to_owned(),
            });
        }
        offset = offset.saturating_add(written as u64);
        rem = rem.get(written..).unwrap_or(&[]);
    }
    Ok(())
}

fn shift_part_file_to_zero<B: StorageBackend>(
    storage: &B,
    part_path: &str,
    start_offset: u64,
    streamed_bytes: u64,
) -> Result<u64> {
    let mut shift_buf = vec![0u8; 64 * 1024];
    let mut moved = 0u64;
    while moved < streamed_bytes {
        let to_read = usize::try_from((streamed_bytes - moved).min(64 * 1024)).unwrap_or(64 * 1024);
        let slice = shift_buf.get_mut(..to_read).unwrap_or(&mut []);
        let got = storage.read_at(part_path, start_offset.saturating_add(moved), slice)?;
        if got == 0 {
            break;
        }
        write_all_at(storage, part_path, moved, slice.get(..got).unwrap_or(&[]))?;
        moved = moved.saturating_add(got as u64);
    }
    storage.truncate(part_path, streamed_bytes)?;
    Ok(streamed_bytes)
}
