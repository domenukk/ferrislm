//! Repository-level download driver: manifest fetch, disk budget, bounded parallel file
//! transfers with monotonic progress, verified-manifest bookkeeping and cooperative
//! cancellation (`L67.4.1`–`L67.4.7`, `L84.D.1`).

use std::path::{Path, PathBuf};

use futures::StreamExt;
use tokio::sync::Mutex;

use super::{
    ActiveRepoDownloadGuard, HubClient, acquire_active_repo_download_guard,
    file_download::FileDownloadContext,
    progress::{FileProgressSink, SharedProgress},
};
use crate::{
    cancel::DownloadCancel,
    constants::{
        FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER, FILE_VERIFIED_MANIFEST,
        LFS_DEDUP_MANIFEST_TRUST_MIN_BYTES, LFS_SHA256_HEX_LEN, PART_SUFFIX,
    },
    error::{HubError, Result},
    hub::RepoDownloadTarget,
    types::{
        ArtefactDigest, HubDownloadProgress, HubSource, RepoTreeEntry, VerifiedManifest,
        validate_relative_path,
    },
    verify::{
        detect_completed_extra_padding, hash_existing_prefix, load_verified_manifest,
        remove_pad_sidecar, remove_part_meta_sidecar, save_verified_manifest,
        verify_artefact_digest_on_disk,
    },
};

/// `.flm_verified.json` bookkeeping shared by concurrently finishing files.
const SAFETENSORS_EXT: &str = ".safetensors";
const OFFLINE_STREAM_TRANSPOSE_REASON: &str =
    "offline airplane mode is active during stream-transpose download";
const DEDUP_HASH_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const DEDUP_PROGRESS_INTERVAL_BYTES: u64 = 64 * 1024 * 1024;
static DEDUP_STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn is_excluded_sibling_filename(name: &str) -> bool {
    name.starts_with('.')
        || name.ends_with(PART_SUFFIX)
        || Path::new(name).extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("tmp")
                || ext.eq_ignore_ascii_case("meta")
                || ext.eq_ignore_ascii_case("pad")
        })
}

#[cfg(unix)]
fn same_filesystem_dev(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    a.dev() == b.dev()
}

#[cfg(not(unix))]
const fn same_filesystem_dev(_a: &std::fs::Metadata, _b: &std::fs::Metadata) -> bool {
    false
}

struct ManifestStore {
    path: PathBuf,
    manifest: Mutex<VerifiedManifest>,
}

impl ManifestStore {
    async fn load(target_dir: &Path) -> Result<Self> {
        let path = target_dir.join(FILE_VERIFIED_MANIFEST);
        let manifest = load_verified_manifest(&path).await?;
        Ok(Self {
            path,
            manifest: Mutex::new(manifest),
        })
    }

    async fn is_verified(&self, entry: &RepoTreeEntry, logical_len: u64) -> bool {
        self.manifest.lock().await.is_verified(entry, logical_len)
    }

    async fn is_verified_stream_transposed(
        &self,
        entry: &RepoTreeEntry,
        actual_disk_len: u64,
    ) -> bool {
        self.manifest
            .lock()
            .await
            .is_verified_stream_transposed(entry, actual_disk_len)
    }

    /// Records `entry` as verified with an explicit `recorded_size` on disk (used when stream-transposing
    /// changes physical file size from `SEPARATE` to 16 KiB-aligned `EXPERT_BUNDLE_PACKED`).
    async fn record_with_size(&self, path: String, recorded_size: u64, digest: ArtefactDigest) {
        let mut manifest = self.manifest.lock().await;
        manifest.insert_digest(path, recorded_size, digest);
        save_verified_manifest(&self.path, &manifest).await;
        drop(manifest);
    }

    /// Records `entry` as verified and persists the sidecar before the lock is released, so two
    /// files finishing together cannot interleave their writes.
    async fn record(&self, entry: &RepoTreeEntry, digest: ArtefactDigest) {
        let mut manifest = self.manifest.lock().await;
        manifest.insert_digest(entry.path.clone(), entry.size, digest);
        save_verified_manifest(&self.path, &manifest).await;
        drop(manifest);
    }
}

/// Shared inputs of every per-file job of one repository download.
struct RepoJobContext<'s, 'a, F: FnMut(HubDownloadProgress)> {
    /// Source with the client's endpoint override already applied.
    source: &'s HubSource,
    repo_id: &'s str,
    target_dir: &'s Path,
    progress: &'s SharedProgress<'a, F>,
    manifest: &'s ManifestStore,
}

fn ensure_not_cancelled(cancel: &DownloadCancel, repo_id: &str) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(HubError::Cancelled {
            repo: repo_id.to_owned(),
        });
    }
    Ok(())
}

struct PreparedRepoDownload {
    target_dir: PathBuf,
    downloading_marker: PathBuf,
    failed_marker: PathBuf,
    single_flight_guard: ActiveRepoDownloadGuard,
}

async fn remove_marker_logged(path: &Path, label: &str) {
    if let Err(err) = tokio::fs::remove_file(path).await
        && err.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(path = %path.display(), error = %err, "Failed removing {label}");
    }
}

async fn prepare_repo_download_target(
    source: &HubSource,
    target: &RepoDownloadTarget<'_>,
) -> Result<PreparedRepoDownload> {
    let folder_name = target
        .folder_override
        .unwrap_or_else(|| source.repo_id.folder_name());
    validate_relative_path(folder_name)?;
    let target_dir = target.models_dir.join(folder_name);

    tokio::fs::create_dir_all(&target_dir)
        .await
        .map_err(|source_err| HubError::Io {
            path: target_dir.clone(),
            source: source_err,
        })?;

    let single_flight_guard =
        acquire_active_repo_download_guard(&target_dir, &source.repo_id.to_string())?;
    let downloading_marker = target_dir.join(FILE_DOWNLOADING_MARKER);
    let failed_marker = target_dir.join(FILE_FAILED_MARKER);

    if matches!(tokio::fs::try_exists(&failed_marker).await, Ok(true)) {
        remove_marker_logged(&failed_marker, "stale .failed marker").await;
    }
    tokio::fs::write(&downloading_marker, source.repo_id.to_string())
        .await
        .map_err(|source_err| HubError::Io {
            path: downloading_marker.clone(),
            source: source_err,
        })?;

    Ok(PreparedRepoDownload {
        target_dir,
        downloading_marker,
        failed_marker,
        single_flight_guard,
    })
}

async fn finalize_repo_download_target<T>(
    prepared: PreparedRepoDownload,
    repo_id: &str,
    outcome: Result<(u64, T)>,
    on_progress: &mut impl FnMut(HubDownloadProgress),
) -> Result<(PathBuf, T)> {
    let result = match outcome {
        Ok((bytes_on_disk, meta)) => {
            tracing::info!(
                repo = %repo_id,
                path = %prepared.target_dir.display(),
                bytes_on_disk = bytes_on_disk,
                "Model repository download and verification complete"
            );
            remove_marker_logged(&prepared.downloading_marker, ".downloading marker").await;
            Ok((prepared.target_dir, meta))
        }
        Err(err) => {
            if let Err(write_err) = tokio::fs::write(&prepared.failed_marker, err.to_string()).await
            {
                tracing::warn!(
                    path = %prepared.failed_marker.display(),
                    error = %write_err,
                    "Failed writing .failed marker"
                );
            }
            remove_marker_logged(&prepared.downloading_marker, ".downloading marker").await;
            on_progress(HubDownloadProgress::Failed {
                error: err.to_string(),
            });
            Err(err)
        }
    };
    drop(prepared.single_flight_guard);
    result
}

impl HubClient {
    /// Lists the repository, checks the disk budget and transfers up to
    /// `max_parallel_files` files concurrently. Returns the verified bytes on disk.
    ///
    /// The first non-cancellation error stops the scheduler immediately (peers keep their
    /// resumable `.part` files); a cancellation drains the in-flight peers so that each removes
    /// its own partial file before [`HubError::Cancelled`] is returned.
    pub(super) async fn execute_repo_download(
        &self,
        source: &HubSource,
        target_dir: &Path,
        cancel: &DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<u64> {
        let max_parallel_files = self.config.max_parallel_files;
        if max_parallel_files == 0 {
            return Err(HubError::InvalidParallelism {
                requested: max_parallel_files,
            });
        }
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let repo_id = effective_source.repo_id.to_string();

        on_progress(HubDownloadProgress::FetchingManifest {
            repo: repo_id.clone(),
        });
        ensure_not_cancelled(cancel, &repo_id)?;

        let raw_files = self
            .fetch_manifest_with_retries(&effective_source, &repo_id, cancel, on_progress)
            .await?;
        let files =
            crate::strata_pack::filter_strata_repo_files(raw_files, self.config.strata_profile);
        self.execute_repo_download_entries(
            &effective_source,
            &files,
            target_dir,
            cancel,
            on_progress,
        )
        .await
    }

    /// Transfers an already-fetched slice of [`RepoTreeEntry`] items through the resumable,
    /// bounded-parallel `file_download` pipeline with HTTP `Range` resume, mid-file progress
    /// callbacks, transient retries, SHA-256 verification, and atomic rename (`L190.A`).
    pub(crate) async fn execute_repo_download_entries(
        &self,
        effective_source: &HubSource,
        raw_entries: &[RepoTreeEntry],
        target_dir: &Path,
        cancel: &DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<u64> {
        let max_parallel_files = self.config.max_parallel_files;
        if max_parallel_files == 0 {
            return Err(HubError::InvalidParallelism {
                requested: max_parallel_files,
            });
        }
        let repo_id = effective_source.repo_id.to_string();
        ensure_not_cancelled(cancel, &repo_id)?;

        let files: Vec<RepoTreeEntry> = raw_entries
            .iter()
            .cloned()
            .map(|mut entry| {
                if entry.size == 0 {
                    entry.size = entry.effective_size();
                }
                entry
            })
            .collect();
        let total_repo_bytes: u64 = files.iter().map(RepoTreeEntry::effective_size).sum();
        let reusable_bytes = estimate_reusable_disk_bytes(target_dir, &files).await;
        self.check_disk_budget(target_dir, total_repo_bytes.saturating_sub(reusable_bytes))?;
        let total_files = files.len();

        let manifest = ManifestStore::load(target_dir).await?;
        let progress = SharedProgress::new(total_files, total_repo_bytes, on_progress);
        let job_ctx = RepoJobContext {
            source: effective_source,
            repo_id: &repo_id,
            target_dir,
            progress: &progress,
            manifest: &manifest,
        };

        let mut in_flight = futures::stream::FuturesUnordered::new();
        let mut file_idx = 0;
        let mut first_error: Option<HubError> = None;

        while file_idx < files.len() || !in_flight.is_empty() {
            while in_flight.len() < max_parallel_files
                && let Some(entry) = files.get(file_idx)
            {
                in_flight.push(self.transfer_repo_file(&job_ctx, file_idx, entry, cancel.clone()));
                file_idx += 1;
            }
            if let Some(Err(err)) = in_flight.next().await {
                let stop_scheduler = !err.is_cancelled();
                if first_error.is_none() {
                    first_error = Some(err);
                }
                if stop_scheduler {
                    break;
                }
            }
        }
        if let Some(err) = first_error {
            return Err(err);
        }

        let bytes_on_disk = progress.total_done();
        progress.emit(HubDownloadProgress::Ready {
            path: target_dir.to_path_buf(),
            bytes_on_disk,
            files_count: total_files,
        });
        Ok(bytes_on_disk)
    }

    /// Acquires the exclusive single-flight directory guard, manages `.downloading` / `.failed`
    /// markers, and downloads an explicit slice of repository entries through
    /// [`Self::execute_repo_download_entries`] (`L190.A`).
    pub(crate) async fn download_entries_guarded(
        &self,
        source: &HubSource,
        entries: &[RepoTreeEntry],
        target: &RepoDownloadTarget<'_>,
        cancel: DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<PathBuf> {
        let prepared = prepare_repo_download_target(source, target).await?;
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let outcome = self
            .execute_repo_download_entries(
                &effective_source,
                entries,
                &prepared.target_dir,
                &cancel,
                on_progress,
            )
            .await
            .map(|bytes| (bytes, ()));
        finalize_repo_download_target(prepared, &source.repo_id.to_string(), outcome, on_progress)
            .await
            .map(|(dir, ())| dir)
    }

    /// Fetches the repository tree manifest exactly once under the exclusive directory guard,
    /// applies `select_entries` (for GGUF quant scoping or Strata profile filtering), and executes
    /// the resumable transfer pipeline (`L190.A`).
    pub(crate) async fn download_filtered_repo_guarded<S, F>(
        &self,
        source: &HubSource,
        target: &RepoDownloadTarget<'_>,
        cancel: DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
        select_entries: F,
    ) -> Result<(PathBuf, S)>
    where
        F: FnOnce(&HubSource, Vec<RepoTreeEntry>) -> Result<(Vec<RepoTreeEntry>, S)>,
    {
        let prepared = prepare_repo_download_target(source, target).await?;
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let repo_id = effective_source.repo_id.to_string();

        let outcome: Result<(u64, S)> = async {
            let max_parallel_files = self.config.max_parallel_files;
            if max_parallel_files == 0 {
                return Err(HubError::InvalidParallelism {
                    requested: max_parallel_files,
                });
            }
            on_progress(HubDownloadProgress::FetchingManifest {
                repo: repo_id.clone(),
            });
            ensure_not_cancelled(&cancel, &repo_id)?;
            let raw_files = self
                .fetch_manifest_with_retries(&effective_source, &repo_id, &cancel, on_progress)
                .await?;
            let (selected_files, meta) = select_entries(&effective_source, raw_files)?;
            let bytes_on_disk = self
                .execute_repo_download_entries(
                    &effective_source,
                    &selected_files,
                    &prepared.target_dir,
                    &cancel,
                    on_progress,
                )
                .await?;
            Ok((bytes_on_disk, meta))
        }
        .await;

        finalize_repo_download_target(prepared, &repo_id, outcome, on_progress).await
    }

    async fn fetch_manifest_with_retries(
        &self,
        effective_source: &HubSource,
        repo_id: &str,
        cancel: &DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<Vec<RepoTreeEntry>> {
        let mut manifest_attempt = 0usize;
        loop {
            manifest_attempt = manifest_attempt.saturating_add(1);
            match self.list_repo_files(effective_source).await {
                Ok(files) => return Ok(files),
                Err(err) => {
                    if !super::file_download::is_retryable(&err)
                        || manifest_attempt >= self.config.max_retries.max(1)
                    {
                        return Err(err);
                    }
                    let repo_len_seed = match u64::try_from(repo_id.len()) {
                        Ok(len) => len,
                        Err(conv_err) => {
                            tracing::trace!(error = %conv_err, "repo_id byte length overflowed u64");
                            u64::MAX
                        }
                    };
                    let backoff_ms = super::file_download::compute_retry_backoff_ms(
                        self.config.retry_backoff_ms,
                        manifest_attempt,
                        repo_len_seed,
                        self.config.max_retry_duration_ms,
                    );
                    let attempt_u32 = super::file_download::clamp_usize_to_u32(manifest_attempt);
                    let max_retries_u32 =
                        super::file_download::clamp_usize_to_u32(self.config.max_retries);
                    on_progress(HubDownloadProgress::Retrying {
                        current_file: "manifest".to_owned(),
                        attempt: attempt_u32,
                        max_retries: max_retries_u32,
                        next_retry_in_ms: backoff_ms,
                        resume_offset: 0,
                        done_bytes: 0,
                        total_bytes: 0,
                        reason: err.to_string(),
                    });
                    let mut cancel_wait = cancel.clone();
                    tokio::select! {
                        biased;
                        () = cancel_wait.cancelled() => {
                            return Err(HubError::Cancelled {
                                repo: repo_id.to_owned(),
                            });
                        }
                        () = tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)) => {}
                    }
                }
            }
        }
    }

    /// Brings one manifest entry to its verified final state: reuses a verified file on disk,
    /// otherwise transfers it (with resume) and records it in the verified manifest.
    async fn transfer_repo_file<F: FnMut(HubDownloadProgress)>(
        &self,
        job: &RepoJobContext<'_, '_, F>,
        slot: usize,
        entry: &RepoTreeEntry,
        mut cancel: DownloadCancel,
    ) -> Result<()> {
        ensure_not_cancelled(&cancel, job.repo_id)?;
        validate_relative_path(&entry.path)?;
        let dest_path = job.target_dir.join(&entry.path);
        if let Some(parent) = dest_path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|source| HubError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
        }

        let sink = job.progress.file_sink(slot);
        if self
            .check_existing_file_ready(entry, &dest_path, job.manifest, &sink)
            .await?
        {
            sink.add_baseline(entry.size);
            sink.report_offset(&entry.path, entry.size);
            return Ok(());
        }
        ensure_not_cancelled(&cancel, job.repo_id)?;

        let file_url = job.source.provider.resolve_file_url(
            &job.source.repo_id,
            &job.source.revision,
            &entry.path,
        );
        let expected_digest = entry.artefact_digest()?;
        if self.config.stream_transpose_enabled()
            && entry.path.ends_with(SAFETENSORS_EXT)
            && let ArtefactDigest::Sha256(ref expected_sha256) = expected_digest
        {
            if self.config.offline {
                return Err(HubError::Offline {
                    url: file_url,
                    reason: OFFLINE_STREAM_TRANSPOSE_REASON.to_owned(),
                });
            }
            let mut ingestor = crate::bundle_ingest::StreamingBundleIngestor::new(
                &dest_path,
                entry.size,
                expected_sha256.clone(),
            );
            let receipt = ingestor.download_and_transpose_url(self, &file_url).await?;
            self.stream_transposed_files
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            sink.mark_complete(entry.size);
            if self.config.verify_lfs_sha256 {
                job.manifest
                    .record_with_size(
                        entry.path.clone(),
                        receipt.packed_file_bytes,
                        expected_digest,
                    )
                    .await;
            }
            return Ok(());
        }

        if !self.config.offline
            && entry.size > 0
            && let ArtefactDigest::Sha256(ref expected_sha256) = expected_digest
            && expected_sha256.len() == LFS_SHA256_HEX_LEN
            && expected_sha256.chars().all(|c| c.is_ascii_hexdigit())
            && self
                .try_deduplicate_lfs_blob_from_siblings(
                    job,
                    entry,
                    expected_sha256,
                    &dest_path,
                    &sink,
                    &cancel,
                )
                .await?
        {
            sink.add_baseline(entry.size);
            sink.report_offset(&entry.path, entry.size);
            sink.mark_complete(entry.size);
            if self.config.verify_lfs_sha256 {
                job.manifest.record(entry, expected_digest).await;
            }
            return Ok(());
        }

        let ctx = FileDownloadContext {
            url: &file_url,
            entry,
            dest_path: &dest_path,
            repo_id: job.repo_id,
        };
        self.download_file_with_retries(&ctx, &sink, &mut cancel)
            .await?;
        sink.mark_complete(entry.size);
        if self.config.verify_lfs_sha256 {
            job.manifest.record(entry, expected_digest).await;
        }
        Ok(())
    }

    /// Returns `true` if `dest_path` already holds the complete, digest-verified file.
    async fn check_existing_file_ready<F: FnMut(HubDownloadProgress)>(
        &self,
        entry: &RepoTreeEntry,
        dest_path: &Path,
        manifest: &ManifestStore,
        sink: &FileProgressSink<'_, '_, F>,
    ) -> Result<bool> {
        let Ok(meta) = tokio::fs::metadata(dest_path).await else {
            return Ok(false);
        };
        if !meta.is_file() {
            return Ok(false);
        }

        if self.config.stream_transpose_enabled()
            && entry.path.ends_with(SAFETENSORS_EXT)
            && manifest
                .is_verified_stream_transposed(entry, meta.len())
                .await
        {
            return Ok(true);
        }

        let extra_padding = detect_completed_extra_padding(dest_path, meta.len(), entry.size);
        let logical_len = meta.len().saturating_sub(extra_padding);
        if logical_len != entry.size {
            return Ok(false);
        }
        if manifest.is_verified(entry, logical_len).await {
            return Ok(true);
        }

        let expected_digest = entry.artefact_digest()?;
        if self.config.verify_lfs_sha256
            && let Err(err) = verify_artefact_digest_on_disk(
                dest_path,
                &entry.path,
                &expected_digest,
                entry.size,
                extra_padding,
                self.config.chunk_size_bytes,
                &mut |event| sink.forward(event),
            )
            .await
        {
            tracing::warn!(
                file = %entry.path,
                error = %err,
                "Existing file failed digest verification; re-downloading"
            );
            if let Err(rem_err) = tokio::fs::remove_file(dest_path).await {
                tracing::warn!(
                    path = %dest_path.display(),
                    error = %rem_err,
                    "Failed removing corrupted existing file"
                );
            }
            return Ok(false);
        }

        if self.config.verify_lfs_sha256 {
            manifest.record(entry, expected_digest).await;
        }
        Ok(true)
    }

    /// Scans sibling directories under `target_dir.parent()` (`<models_root>`) for a regular file
    /// (never `.part`) with matching byte size and verified LFS SHA-256 `oid`, materializing
    /// `dest_path` via `std::fs::hard_link` with cross-filesystem copy fallback (`L191.A`).
    async fn try_deduplicate_lfs_blob_from_siblings<F: FnMut(HubDownloadProgress)>(
        &self,
        job: &RepoJobContext<'_, '_, F>,
        entry: &RepoTreeEntry,
        expected_sha256: &str,
        dest_path: &Path,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &DownloadCancel,
    ) -> Result<bool> {
        let Some(models_root) = job.target_dir.parent() else {
            return Ok(false);
        };
        let candidates = collect_sibling_lfs_candidates(models_root, job.target_dir, entry).await;
        if candidates.is_empty() {
            return Ok(false);
        }

        for (maybe_sib_dir, cand_path) in candidates {
            ensure_not_cancelled(cancel, job.repo_id)?;
            let Ok(cand_meta) = tokio::fs::symlink_metadata(&cand_path).await else {
                continue;
            };
            if cand_meta.file_type().is_symlink() || !cand_meta.is_file() {
                continue;
            }
            let extra_padding =
                detect_completed_extra_padding(&cand_path, cand_meta.len(), entry.size);
            if cand_meta.len().saturating_sub(extra_padding) != entry.size {
                continue;
            }

            let verified = if entry.size >= LFS_DEDUP_MANIFEST_TRUST_MIN_BYTES
                && let Some(ref sib_dir) = maybe_sib_dir
                && is_trusted_by_sibling_manifest(
                    sib_dir,
                    &cand_path,
                    &cand_meta,
                    entry.size,
                    expected_sha256,
                )
                .await
            {
                true
            } else {
                let req = SiblingVerifyRequest {
                    cand_path: &cand_path,
                    rel_path: &entry.path,
                    expected_sha256,
                    expected_size: entry.size,
                    extra_padding,
                    repo_id: job.repo_id,
                };
                verify_sibling_candidate_sha256(&req, sink, cancel).await?
            };

            if !verified {
                tracing::debug!(
                    candidate = %cand_path.display(),
                    target = %entry.path,
                    "Sibling candidate file did not match expected LFS SHA-256; skipping"
                );
                continue;
            }

            materialize_dedup_blob(
                &cand_path,
                dest_path,
                self.config.chunk_size_bytes,
                cancel,
                job.repo_id,
            )
            .await?;
            let stale_part = PathBuf::from(format!("{}{PART_SUFFIX}", dest_path.display()));
            if matches!(tokio::fs::try_exists(&stale_part).await, Ok(true)) {
                remove_marker_logged(&stale_part, "stale .part after LFS dedup").await;
                remove_part_meta_sidecar(&stale_part).await;
                remove_pad_sidecar(&stale_part).await;
            }
            tracing::info!(
                repo = %job.repo_id,
                file = %entry.path,
                bytes = entry.size,
                source = %cand_path.display(),
                "Deduplicated verified LFS blob from sibling model directory"
            );
            return Ok(true);
        }
        Ok(false)
    }
}

async fn regular_file_meta_opt(path: &Path) -> Option<std::fs::Metadata> {
    match tokio::fs::symlink_metadata(path).await {
        Ok(m) if !m.file_type().is_symlink() && m.is_file() => Some(m),
        Ok(_) => None,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "metadata probe absent");
            None
        }
    }
}

async fn estimate_reusable_disk_bytes(target_dir: &Path, files: &[RepoTreeEntry]) -> u64 {
    let Ok(target_meta) = tokio::fs::metadata(target_dir).await else {
        return 0;
    };
    let mut reusable = 0u64;
    let maybe_root = target_dir.parent();
    for entry in files {
        if entry.size == 0 {
            continue;
        }
        let existing = target_dir.join(&entry.path);
        if let Some(m) = regular_file_meta_opt(&existing).await
            && m.len() >= entry.size
        {
            reusable = reusable.saturating_add(entry.size);
            continue;
        }
        let Some(root) = maybe_root else {
            continue;
        };
        let Ok(mut rd) = tokio::fs::read_dir(root).await else {
            continue;
        };
        while let Ok(Some(sib)) = rd.next_entry().await {
            let sib_path = sib.path();
            if sib_path == target_dir {
                continue;
            }
            let cand = sib_path.join(&entry.path);
            if let Some(m) = regular_file_meta_opt(&cand).await
                && m.len() == entry.size
                && same_filesystem_dev(&m, &target_meta)
            {
                reusable = reusable.saturating_add(entry.size);
                break;
            }
        }
    }
    reusable
}

async fn collect_sibling_lfs_candidates(
    models_root: &Path,
    target_dir: &Path,
    entry: &RepoTreeEntry,
) -> Vec<(Option<PathBuf>, PathBuf)> {
    let Ok(mut root_rd) = tokio::fs::read_dir(models_root).await else {
        return Vec::new();
    };
    let target_canon = tokio::fs::canonicalize(target_dir)
        .await
        .unwrap_or_else(|_e| target_dir.to_path_buf());
    let mut visited_dirs = std::collections::HashSet::new();
    visited_dirs.insert(target_canon);

    let mut exact_matches = Vec::new();
    let mut size_matches = Vec::new();

    while let Ok(Some(root_entry)) = root_rd.next_entry().await {
        let Some(name_str) = root_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_excluded_sibling_filename(&name_str) {
            continue;
        }
        let item_path = root_entry.path();
        if item_path == target_dir {
            continue;
        }
        let Ok(meta) = tokio::fs::metadata(&item_path).await else {
            continue;
        };
        if meta.is_dir() {
            let canon = tokio::fs::canonicalize(&item_path)
                .await
                .unwrap_or_else(|_e| item_path.clone());
            if !visited_dirs.insert(canon) {
                continue;
            }
            let exact_cand = item_path.join(&entry.path);
            if let Some(fname) = exact_cand.file_name().and_then(|s| s.to_str())
                && !is_excluded_sibling_filename(fname)
                && let Some(cm) = regular_file_meta_opt(&exact_cand).await
            {
                let pad = detect_completed_extra_padding(&exact_cand, cm.len(), entry.size);
                if cm.len().saturating_sub(pad) == entry.size {
                    exact_matches.push((Some(item_path.clone()), exact_cand.clone()));
                }
            }
            let Ok(mut sub_rd) = tokio::fs::read_dir(&item_path).await else {
                continue;
            };
            while let Ok(Some(sub_item)) = sub_rd.next_entry().await {
                let sub_path = sub_item.path();
                if sub_path == exact_cand {
                    continue;
                }
                let Some(sub_name) = sub_item.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if is_excluded_sibling_filename(&sub_name) {
                    continue;
                }
                if let Some(sm) = regular_file_meta_opt(&sub_path).await {
                    let pad = detect_completed_extra_padding(&sub_path, sm.len(), entry.size);
                    if sm.len().saturating_sub(pad) == entry.size {
                        size_matches.push((Some(item_path.clone()), sub_path));
                    }
                }
            }
        } else if let Some(sm) = regular_file_meta_opt(&item_path).await
            && sm.len() == entry.size
        {
            size_matches.push((None, item_path));
        }
    }

    exact_matches.extend(size_matches);
    exact_matches
}

async fn is_trusted_by_sibling_manifest(
    sib_dir: &Path,
    cand_path: &Path,
    cand_meta: &std::fs::Metadata,
    expected_size: u64,
    expected_sha256: &str,
) -> bool {
    let Ok(rel_path) = cand_path.strip_prefix(sib_dir) else {
        return false;
    };
    let rel_str = rel_path.to_string_lossy().replace('\\', "/");
    let manifest_path = sib_dir.join(FILE_VERIFIED_MANIFEST);
    let Ok(manifest_meta) = tokio::fs::metadata(&manifest_path).await else {
        return false;
    };
    let (Ok(cand_mtime), Ok(manifest_mtime)) = (cand_meta.modified(), manifest_meta.modified())
    else {
        return false;
    };
    if cand_mtime > manifest_mtime {
        return false;
    }
    match load_verified_manifest(&manifest_path).await {
        Ok(manifest) => manifest.is_file_verified(&rel_str, expected_size, expected_sha256),
        Err(_err) => false,
    }
}

struct SiblingVerifyRequest<'a> {
    cand_path: &'a Path,
    rel_path: &'a str,
    expected_sha256: &'a str,
    expected_size: u64,
    extra_padding: u64,
    repo_id: &'a str,
}

async fn verify_sibling_candidate_sha256<F: FnMut(HubDownloadProgress)>(
    req: &SiblingVerifyRequest<'_>,
    sink: &FileProgressSink<'_, '_, F>,
    cancel: &DownloadCancel,
) -> Result<bool> {
    use sha2::{Digest as _, Sha256};
    use tokio::io::AsyncReadExt as _;

    if req.extra_padding > 0 {
        let mut hasher = Sha256::new();
        if let Err(err) = hash_existing_prefix(
            req.cand_path,
            req.expected_size,
            req.extra_padding,
            DEDUP_HASH_CHUNK_BYTES,
            &mut hasher,
        )
        .await
        {
            tracing::debug!(path = %req.cand_path.display(), error = %err, "failed hashing padded sibling candidate");
            return Ok(false);
        }
        let actual = hex::encode(hasher.finalize());
        return Ok(actual.eq_ignore_ascii_case(req.expected_sha256));
    }

    let Ok(mut file) = tokio::fs::File::open(req.cand_path).await else {
        return Ok(false);
    };
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; DEDUP_HASH_CHUNK_BYTES];
    let mut done = 0u64;
    let mut next_progress = DEDUP_PROGRESS_INTERVAL_BYTES;
    while done < req.expected_size {
        ensure_not_cancelled(cancel, req.repo_id)?;
        let n = match file.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => n,
            Err(_err) => return Ok(false),
        };
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
        done = done.saturating_add(n as u64);
        if done >= next_progress || done == req.expected_size {
            sink.forward(HubDownloadProgress::Verifying {
                current_file: req.rel_path.to_owned(),
                bytes_done: done.min(req.expected_size),
                bytes_total: req.expected_size,
            });
            next_progress = done.saturating_add(DEDUP_PROGRESS_INTERVAL_BYTES);
        }
    }
    if done != req.expected_size {
        return Ok(false);
    }
    let actual = hex::encode(hasher.finalize());
    Ok(actual.eq_ignore_ascii_case(req.expected_sha256))
}

async fn materialize_dedup_blob(
    src_path: &Path,
    dest_path: &Path,
    chunk_size_bytes: usize,
    cancel: &DownloadCancel,
    repo_id: &str,
) -> Result<()> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let seq = DEDUP_STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stage_path = PathBuf::from(format!("{}.dedup.{seq}.tmp", dest_path.display()));
    if matches!(tokio::fs::try_exists(&stage_path).await, Ok(true)) {
        remove_marker_logged(&stage_path, "stale dedup stage file").await;
    }

    if let Err(link_err) = tokio::fs::hard_link(src_path, &stage_path).await {
        tracing::debug!(
            src = %src_path.display(),
            dst = %stage_path.display(),
            error = %link_err,
            "hard_link unavailable across target; falling back to verified stream copy"
        );
        let mut reader = tokio::fs::File::open(src_path)
            .await
            .map_err(|source| HubError::Io {
                path: src_path.to_path_buf(),
                source,
            })?;
        let mut writer = tokio::fs::File::create(&stage_path)
            .await
            .map_err(|source| HubError::Io {
                path: stage_path.clone(),
                source,
            })?;
        let mut buf = vec![0u8; chunk_size_bytes.max(64 * 1024)];
        loop {
            if let Err(cancel_err) = ensure_not_cancelled(cancel, repo_id) {
                drop(writer);
                remove_marker_logged(&stage_path, "cancelled dedup copy stage").await;
                return Err(cancel_err);
            }
            let n = match reader.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => n,
                Err(source) => {
                    drop(writer);
                    remove_marker_logged(&stage_path, "failed dedup copy stage").await;
                    return Err(HubError::Io {
                        path: src_path.to_path_buf(),
                        source,
                    });
                }
            };
            if let Some(chunk) = buf.get(..n)
                && let Err(source) = writer.write_all(chunk).await
            {
                drop(writer);
                remove_marker_logged(&stage_path, "failed dedup write stage").await;
                return Err(HubError::Io {
                    path: stage_path,
                    source,
                });
            }
        }
        if let Err(source) = writer.sync_all().await {
            drop(writer);
            remove_marker_logged(&stage_path, "failed dedup sync stage").await;
            return Err(HubError::Io {
                path: stage_path,
                source,
            });
        }
    }

    if let Err(source) = tokio::fs::rename(&stage_path, dest_path).await {
        remove_marker_logged(&stage_path, "failed dedup rename stage").await;
        return Err(HubError::Io {
            path: dest_path.to_path_buf(),
            source,
        });
    }
    Ok(())
}
