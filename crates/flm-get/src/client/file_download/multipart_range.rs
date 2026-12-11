//! Multi-stream `Range` partitioned download (`N = 8..16` parts for blobs `>= 200 MiB`)
//! with `FileExt::write_all_at` into a pre-truncated sparse `.part` file, `<file>.part.meta`
//! crash-safe per-part resumption, cross-file concurrency governance, `If-Range` `ETag` rotation
//! reset, and aggregate [`SlidingStallWatchdog`] with free stall retries (`L106.H.1`).

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use futures::StreamExt;

use super::{
    super::progress::FileProgressSink, FileDownloadContext, HubClient, OFFLINE_REASON, cancelled,
    clamp_usize_to_u32, compute_retry_backoff_ms, discard_part_file, io_error, is_retryable,
    is_retryable_http_status, parse_retry_after_ms,
};
use crate::{
    cancel::DownloadCancel,
    constants::{
        DEFAULT_PART_HARD_RETRY_BUDGET, HTTP_STATUS_UNAUTHORIZED, MAX_PART_STALL_RECONNECTS,
    },
    error::{HubError, Result},
    sparse::mark_sparse,
    transport::{SlidingStallWatchdog, read_error_body},
    types::{ArtefactDigest, HubDownloadProgress},
    verify::{
        MultipartPartMeta, MultipartTransferMeta, plan_multipart_ranges,
        read_multipart_meta_sidecar, write_multipart_meta_sidecar,
    },
};

const MAX_ETAG_ROTATION_RESETS: usize = 2;
/// Per-part write coalescing buffer capacity (`256 KiB`) reducing `spawn_blocking` pwrite syscalls.
const PART_WRITE_COALESCE_BYTES: usize = 256 * 1024;

/// Per-part retry and stall-reconnect counters carried across attempts.
struct PartRetryBudget {
    stall_reconnects: usize,
    hard_attempts_used: usize,
    max_hard_retries: usize,
}

/// Snapshot of a single multipart stall event for reconnect accounting and telemetry.
struct PartStallContext<'a> {
    completed_before: u64,
    part_index: usize,
    resume_offset: u64,
    details: &'a str,
}

/// Retryable or fatal hard error raised while streaming a multipart range.
struct PartHardError {
    err: HubError,
    retry_after_ms: Option<u64>,
}

/// Writes `buf` at exact `offset` inside `file` without modifying the shared file cursor (`L106.H.1`).
fn write_all_at_offset(file: &std::fs::File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining = buf;
        let mut cur_offset = offset;
        while !remaining.is_empty() {
            let written = file.seek_write(remaining, cur_offset)?;
            if written == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "seek_write wrote 0 bytes into .part file",
                ));
            }
            remaining = remaining.get(written..).unwrap_or(&[]);
            cur_offset = cur_offset.saturating_add(written as u64);
        }
        Ok(())
    }
}

/// Opens and sparse-preallocates `part_path` to `expected_size` on Tokio's blocking pool (`L180.F`).
async fn open_preallocated_part_file_blocking(
    part_path: &Path,
    expected_size: u64,
    truncate: bool,
) -> Result<std::fs::File> {
    let owned_path = part_path.to_path_buf();
    let report_path = part_path.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<std::fs::File> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(truncate)
            .read(true)
            .write(true)
            .open(&owned_path)
            .map_err(io_error(&owned_path))?;
        let sparse_mark = mark_sparse(&file, &owned_path)?;
        tracing::debug!(
            path = %owned_path.display(),
            truncate,
            ?sparse_mark,
            "multipart sparse preallocation"
        );
        file.set_len(expected_size).map_err(io_error(&owned_path))?;
        Ok(file)
    })
    .await
    .map_err(|join_err| {
        io_error(&report_path)(std::io::Error::other(format!(
            "multipart preallocation blocking task failed: {join_err}"
        )))
    })?
}

/// Flushes `file` durability via `sync_all` on Tokio's blocking pool without stalling worker threads (`L180.F`).
async fn sync_part_file_blocking(
    file: &std::sync::Arc<std::fs::File>,
    part_path: &Path,
) -> Result<()> {
    let file_clone = std::sync::Arc::clone(file);
    let report_path = part_path.to_path_buf();
    let sync_res = tokio::task::spawn_blocking(move || file_clone.sync_all())
        .await
        .map_err(|join_err| {
            io_error(&report_path)(std::io::Error::other(format!(
                "multipart sync_all blocking task failed: {join_err}"
            )))
        })?;
    sync_res.map_err(io_error(&report_path))
}

/// Writes `chunk` at `offset` inside `file` on Tokio's blocking pool using zero-copy refcounted buffers (`L180.F`).
async fn write_chunk_at_offset_blocking<B: AsRef<[u8]> + Send + 'static>(
    file: &std::sync::Arc<std::fs::File>,
    part_path: &Path,
    chunk: B,
    offset: u64,
) -> Result<()> {
    let file_clone = std::sync::Arc::clone(file);
    let report_path = part_path.to_path_buf();
    let io_res = tokio::task::spawn_blocking(move || {
        write_all_at_offset(&file_clone, chunk.as_ref(), offset)
    })
    .await
    .map_err(|join_err| {
        io_error(&report_path)(std::io::Error::other(format!(
            "multipart write_all_at blocking task failed: {join_err}"
        )))
    })?;
    io_res.map_err(io_error(&report_path))
}

/// Error classification for a single multipart byte-range attempt (`L106.H.1`).
#[derive(Debug)]
pub(crate) enum PartAttemptError {
    /// The range stream stalled (`SlidingStallWatchdog` idle timeout or low-speed floor);
    /// partial bytes were flushed to `<file>.part` and persisted in `<file>.part.meta`.
    PartStalled {
        part_index: usize,
        resume_offset: u64,
        details: String,
    },
    /// Upstream `ETag` rotated (`HTTP 200 OK` returned for a request carrying `If-Range: <old_etag>`).
    /// All parts must cleanly reset `.part` + `.part.meta` and restart from byte `0`.
    EtagRotated { new_etag: Option<String> },
    /// A hard HTTP/network/cancellation error that consumes from the hard-error retry budget if retryable.
    HardError {
        err: HubError,
        retry_after_ms: Option<u64>,
    },
}

impl PartAttemptError {
    const fn hard(err: HubError) -> Self {
        Self::HardError {
            err,
            retry_after_ms: None,
        }
    }
}

#[derive(Debug)]
enum PartWorkerExit {
    Completed,
    EtagRotated(Option<String>),
    Failed(HubError),
}

struct MultipartPartTarget {
    part_path: PathBuf,
    part_idx: usize,
    shared_file: std::sync::Arc<std::fs::File>,
    shared_meta: std::sync::Arc<tokio::sync::Mutex<MultipartTransferMeta>>,
    blocking_writes_counter: std::sync::Arc<std::sync::atomic::AtomicU64>,
    sidecar_guard: std::sync::Arc<tokio::sync::Mutex<u64>>,
    etag_abort_tx: std::sync::Arc<tokio::sync::watch::Sender<bool>>,
    etag_abort_rx: tokio::sync::watch::Receiver<bool>,
}

impl MultipartPartTarget {
    fn is_etag_aborted(&self) -> bool {
        *self.etag_abort_rx.borrow()
    }

    fn signal_etag_abort(&self) {
        if !self.etag_abort_tx.send_replace(true) {
            tracing::debug!(
                part_idx = self.part_idx,
                "Signalled multipart ETag rotation abort to sibling part workers"
            );
        }
    }
}

async fn wait_for_etag_abort(rx: &mut tokio::sync::watch::Receiver<bool>) {
    if *rx.borrow_and_update() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow_and_update() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

impl HubClient {
    /// Multi-stream `Range` partitioned download (`N = 8..16` parts for blobs `>= 200 MiB`)
    /// writing concurrently via `FileExt::write_all_at` into a pre-truncated sparse `.part` file,
    /// persisting `<file>.part.meta` with per-part `completed_bytes`, and running an aggregate
    /// [`SlidingStallWatchdog`] with free stall retries (`L106.H.1`).
    pub(super) async fn execute_multipart_file_attempt<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        part_path: &Path,
        expected_digest: &ArtefactDigest,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &DownloadCancel,
    ) -> Result<()> {
        let mut etag_resets = 0usize;
        let mut forced_fresh_etag: Option<Option<String>> = None;

        loop {
            let initial_meta = if let Some(rotated_etag) = forced_fresh_etag.take() {
                self.reset_multipart_state_from_zero(part_path, ctx.entry.size, rotated_etag)
                    .await?
            } else {
                self.load_or_init_multipart_meta(part_path, ctx.entry.size)
                    .await?
            };

            if initial_meta
                .parts
                .iter()
                .all(MultipartPartMeta::is_complete)
                && initial_meta.committed_bytes == ctx.entry.size
            {
                return self
                    .promote_complete_part(ctx, part_path, expected_digest, 0, sink)
                    .await;
            }

            if self.config.offline {
                return Err(HubError::Offline {
                    url: ctx.url.to_owned(),
                    reason: OFFLINE_REASON.to_owned(),
                });
            }

            if initial_meta.committed_bytes > 0 {
                sink.report_resuming(
                    &ctx.entry.path,
                    initial_meta.committed_bytes,
                    ctx.entry.size,
                );
            }

            let std_file =
                open_preallocated_part_file_blocking(part_path, ctx.entry.size, false).await?;
            let shared_file = std::sync::Arc::new(std_file);
            let num_parts = initial_meta.parts.len();
            let initial_committed = initial_meta.committed_bytes;
            let shared_meta = std::sync::Arc::new(tokio::sync::Mutex::new(initial_meta));
            let sidecar_guard = std::sync::Arc::new(tokio::sync::Mutex::new(initial_committed));
            let (etag_abort_tx, etag_abort_rx) = tokio::sync::watch::channel(false);
            let etag_abort_tx = std::sync::Arc::new(etag_abort_tx);

            let mut part_futures = Vec::with_capacity(num_parts);
            for part_idx in 0..num_parts {
                let target = MultipartPartTarget {
                    part_path: part_path.to_path_buf(),
                    part_idx,
                    shared_file: std::sync::Arc::clone(&shared_file),
                    shared_meta: std::sync::Arc::clone(&shared_meta),
                    blocking_writes_counter: std::sync::Arc::clone(&self.blocking_range_writes),
                    sidecar_guard: std::sync::Arc::clone(&sidecar_guard),
                    etag_abort_tx: std::sync::Arc::clone(&etag_abort_tx),
                    etag_abort_rx: etag_abort_rx.clone(),
                };
                part_futures.push(self.run_part_worker_with_stall_retry(
                    ctx,
                    target,
                    sink,
                    cancel.clone(),
                ));
            }

            let outcomes = futures::future::join_all(part_futures).await;
            let mut rotated_new_etag: Option<Option<String>> = None;
            let mut first_err: Option<HubError> = None;
            for outcome in outcomes {
                match outcome {
                    PartWorkerExit::Completed => {}
                    PartWorkerExit::EtagRotated(new_etag) => {
                        if rotated_new_etag.is_none() {
                            rotated_new_etag = Some(new_etag);
                        }
                    }
                    PartWorkerExit::Failed(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }

            if let Some(new_etag) = rotated_new_etag {
                drop(shared_file);
                if etag_resets >= MAX_ETAG_ROTATION_RESETS {
                    return Err(HubError::Http {
                        status: 200,
                        url: ctx.url.to_owned(),
                        message: "multipart ETag rotated repeatedly across retries".to_owned(),
                    });
                }
                etag_resets = etag_resets.saturating_add(1);
                sink.report_offset(&ctx.entry.path, 0);
                forced_fresh_etag = Some(new_etag);
                continue;
            }

            if let Some(err) = first_err {
                if matches!(err, HubError::Cancelled { .. }) && !cancel.is_paused() {
                    drop(shared_file);
                    discard_part_file(part_path).await;
                } else {
                    {
                        let guard = shared_meta.lock().await;
                        write_multipart_meta_sidecar(part_path, &guard).await;
                    }
                    if let Err(sync_err) = sync_part_file_blocking(&shared_file, part_path).await {
                        tracing::debug!(error = %sync_err, "Failed syncing resumable multipart .part file");
                    }
                }
                return Err(err);
            }

            sync_part_file_blocking(&shared_file, part_path).await?;
            return self
                .promote_complete_part(ctx, part_path, expected_digest, 0, sink)
                .await;
        }
    }

    async fn reset_multipart_state_from_zero(
        &self,
        part_path: &Path,
        expected_size: u64,
        initial_etag: Option<String>,
    ) -> Result<MultipartTransferMeta> {
        let planned_parts = plan_multipart_ranges(
            expected_size,
            self.config.min_multipart_part_bytes,
            self.config.max_multipart_parts,
        );
        let file = open_preallocated_part_file_blocking(part_path, expected_size, true).await?;
        drop(file);
        let fresh = MultipartTransferMeta {
            etag: initial_etag,
            expected_size,
            committed_bytes: 0,
            parts: planned_parts,
        };
        write_multipart_meta_sidecar(part_path, &fresh).await;
        Ok(fresh)
    }

    async fn load_or_init_multipart_meta(
        &self,
        part_path: &Path,
        expected_size: u64,
    ) -> Result<MultipartTransferMeta> {
        let planned_parts = plan_multipart_ranges(
            expected_size,
            self.config.min_multipart_part_bytes,
            self.config.max_multipart_parts,
        );

        let existing_meta = read_multipart_meta_sidecar(part_path).await;
        let part_exists = match tokio::fs::try_exists(part_path).await {
            Ok(exists) => exists,
            Err(err) => {
                tracing::debug!(path = %part_path.display(), error = %err, "Failed checking multipart .part existence");
                false
            }
        };
        let can_resume_existing = part_exists
            && existing_meta.as_ref().is_some_and(|m| {
                m.expected_size == expected_size
                    && m.parts.len() == planned_parts.len()
                    && m.parts
                        .iter()
                        .zip(planned_parts.iter())
                        .all(|(saved, plan)| {
                            let offset_matches = saved.offset == plan.offset;
                            let size_matches = saved.size == plan.size;
                            let bytes_valid = saved.completed_bytes <= saved.size;
                            offset_matches && size_matches && bytes_valid
                        })
            });

        if can_resume_existing && let Some(mut saved) = existing_meta {
            saved.committed_bytes = saved.parts.iter().map(|p| p.completed_bytes).sum();
            Ok(saved)
        } else {
            self.reset_multipart_state_from_zero(part_path, expected_size, None)
                .await
        }
    }

    async fn run_part_worker_with_stall_retry<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        target: MultipartPartTarget,
        sink: &FileProgressSink<'_, '_, F>,
        mut cancel: DownloadCancel,
    ) -> PartWorkerExit {
        let part_idx = target.part_idx;
        let mut budget = PartRetryBudget {
            stall_reconnects: 0,
            hard_attempts_used: 0,
            max_hard_retries: self.config.max_retries.max(DEFAULT_PART_HARD_RETRY_BUDGET),
        };

        loop {
            if target.is_etag_aborted() {
                return PartWorkerExit::Completed;
            }
            let Some(part_snapshot) = target.shared_meta.lock().await.parts.get(part_idx).cloned()
            else {
                return PartWorkerExit::Completed;
            };
            if part_snapshot.is_complete() {
                return PartWorkerExit::Completed;
            }
            let completed_before = part_snapshot.completed_bytes;

            match self
                .stream_single_multipart_range(ctx, &target, sink, &mut cancel)
                .await
            {
                Ok(()) => return PartWorkerExit::Completed,
                Err(PartAttemptError::EtagRotated { new_etag }) => {
                    target.signal_etag_abort();
                    return PartWorkerExit::EtagRotated(new_etag);
                }
                Err(PartAttemptError::PartStalled {
                    part_index,
                    resume_offset,
                    details,
                }) => {
                    self.transfer_coordinator.note_stall_stepdown();
                    if let Err(err) = self
                        .handle_part_stall_reconnect(
                            ctx,
                            &target,
                            sink,
                            PartStallContext {
                                completed_before,
                                part_index,
                                resume_offset,
                                details: &details,
                            },
                            &mut budget,
                        )
                        .await
                    {
                        return PartWorkerExit::Failed(err);
                    }
                }
                Err(PartAttemptError::HardError {
                    err,
                    retry_after_ms,
                }) => {
                    if let Err(fatal) = self
                        .handle_part_hard_retry(
                            ctx,
                            &target,
                            sink,
                            &mut cancel,
                            PartHardError {
                                err,
                                retry_after_ms,
                            },
                            &mut budget,
                        )
                        .await
                    {
                        return PartWorkerExit::Failed(fatal);
                    }
                }
            }
        }
    }

    async fn handle_part_stall_reconnect<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        target: &MultipartPartTarget,
        sink: &FileProgressSink<'_, '_, F>,
        stall: PartStallContext<'_>,
        budget: &mut PartRetryBudget,
    ) -> Result<()> {
        let completed_after = target
            .shared_meta
            .lock()
            .await
            .parts
            .get(target.part_idx)
            .map_or(stall.completed_before, |part| part.completed_bytes);
        let made_progress = completed_after > stall.completed_before;
        budget.stall_reconnects = budget.stall_reconnects.saturating_add(1);
        if !made_progress || budget.stall_reconnects > MAX_PART_STALL_RECONNECTS {
            budget.hard_attempts_used = budget.hard_attempts_used.saturating_add(1);
            if budget.hard_attempts_used >= budget.max_hard_retries {
                return Err(HubError::Network {
                    url: ctx.url.to_owned(),
                    details: format!(
                        "part #{} stalled without progress after {} reconnects ({}/{} hard retries): {}",
                        stall.part_index,
                        budget.stall_reconnects,
                        budget.hard_attempts_used,
                        budget.max_hard_retries,
                        stall.details
                    ),
                });
            }
        }
        sink.report_retrying(
            &ctx.entry.path,
            clamp_usize_to_u32(budget.stall_reconnects),
            clamp_usize_to_u32(budget.max_hard_retries),
            0,
            stall.resume_offset,
            format!("part #{} stalled: {}", stall.part_index, stall.details),
        );
        tracing::info!(
            file = %ctx.entry.path,
            part_index = stall.part_index,
            resume_offset = stall.resume_offset,
            stall_reconnects = budget.stall_reconnects,
            hard_attempts_used = budget.hard_attempts_used,
            max_hard_retries = budget.max_hard_retries,
            details = %stall.details,
            "Multipart stream stalled; reconnecting from partial byte offset"
        );
        Ok(())
    }

    async fn handle_part_hard_retry<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        target: &MultipartPartTarget,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
        failure: PartHardError,
        budget: &mut PartRetryBudget,
    ) -> Result<()> {
        let PartHardError {
            err,
            retry_after_ms,
        } = failure;
        let part_idx = target.part_idx;
        if target.is_etag_aborted() {
            return Ok(());
        }
        if !is_retryable(&err) {
            return Err(err);
        }
        budget.hard_attempts_used = budget.hard_attempts_used.saturating_add(1);
        if budget.hard_attempts_used >= budget.max_hard_retries {
            return Err(err);
        }
        let backoff_ms = retry_after_ms.unwrap_or_else(|| {
            compute_retry_backoff_ms(
                self.config.retry_backoff_ms,
                budget.hard_attempts_used,
                (part_idx as u64).wrapping_mul(37) ^ ctx.entry.size,
                self.config.max_retry_duration_ms,
            )
        });
        sink.report_retrying(
            &ctx.entry.path,
            clamp_usize_to_u32(budget.hard_attempts_used),
            clamp_usize_to_u32(budget.max_hard_retries),
            backoff_ms,
            sink.current_slot_done(),
            err.to_string(),
        );
        tracing::warn!(
            file = %ctx.entry.path,
            part_idx,
            hard_attempts_used = budget.hard_attempts_used,
            max_hard_retries = budget.max_hard_retries,
            backoff_ms,
            error = %err,
            "Multipart range failed with hard error; backing off before retry"
        );
        let mut abort_rx = target.etag_abort_rx.clone();
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(cancelled(ctx)),
            () = wait_for_etag_abort(&mut abort_rx) => Ok(()),
            () = tokio::time::sleep(Duration::from_millis(backoff_ms)) => Ok(()),
        }
    }

    async fn stream_single_multipart_range<F: FnMut(HubDownloadProgress)>(
        &self,
        ctx: &FileDownloadContext<'_>,
        target: &MultipartPartTarget,
        sink: &FileProgressSink<'_, '_, F>,
        cancel: &mut DownloadCancel,
    ) -> std::result::Result<(), PartAttemptError> {
        let mut slot_abort_rx = target.etag_abort_rx.clone();
        let range_slot_guard = tokio::select! {
            biased;
            () = wait_for_etag_abort(&mut slot_abort_rx) => return Ok(()),
            slot_res = self.transfer_coordinator.acquire_range_slot(cancel) => match slot_res {
                Ok(guard) => guard,
                Err(crate::transport::RangeSlotCancelled) => return Err(PartAttemptError::hard(cancelled(ctx))),
            },
        };
        if target.is_etag_aborted() {
            return Ok(());
        }

        let part_idx = target.part_idx;
        let mut watchdog = SlidingStallWatchdog::with_coordinator(
            &self.config,
            std::sync::Arc::clone(&self.transfer_coordinator),
        );
        let Some((resp, part_offset, part_size, completed_so_far)) = self
            .open_multipart_range_response(ctx, target, &watchdog, cancel)
            .await?
        else {
            return Ok(());
        };

        let mut stream = resp.bytes_stream();
        let mut current_completed = completed_so_far;
        let mut stream_abort_rx = target.etag_abort_rx.clone();
        let mut coalesce_buf = Vec::with_capacity(PART_WRITE_COALESCE_BYTES);

        while current_completed.saturating_add(coalesce_buf.len() as u64) < part_size {
            if target.is_etag_aborted() {
                return Ok(());
            }
            let chunk_idle = watchdog.chunk_idle_timeout();
            let next_item = tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    Self::flush_coalesced_and_persist_snapshot(
                        target,
                        part_offset,
                        part_size,
                        &mut current_completed,
                        &mut coalesce_buf,
                        sink,
                        &ctx.entry.path,
                    )
                    .await?;
                    return Err(PartAttemptError::hard(cancelled(ctx)));
                }
                () = wait_for_etag_abort(&mut stream_abort_rx) => {
                    return Ok(());
                }
                timed = tokio::time::timeout(chunk_idle, stream.next()) => match timed {
                    Ok(item) => item,
                    Err(elapsed) => {
                        tracing::debug!(url = %ctx.url, part_idx, error = %elapsed, "per-part sliding stall watchdog fired");
                        Self::flush_coalesced_and_persist_snapshot(
                            target,
                            part_offset,
                            part_size,
                            &mut current_completed,
                            &mut coalesce_buf,
                            sink,
                            &ctx.entry.path,
                        )
                        .await?;
                        return Err(PartAttemptError::PartStalled {
                            part_index: part_idx,
                            resume_offset: part_offset.saturating_add(current_completed),
                            details: format!(
                                "per-part sliding stall watchdog fired after {} ms at offset {}",
                                chunk_idle.as_millis(),
                                part_offset.saturating_add(current_completed)
                            ),
                        });
                    }
                }
            };

            let Some(chunk_res) = next_item else {
                break;
            };
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(err) => {
                    Self::flush_coalesced_and_persist_snapshot(
                        target,
                        part_offset,
                        part_size,
                        &mut current_completed,
                        &mut coalesce_buf,
                        sink,
                        &ctx.entry.path,
                    )
                    .await?;
                    return Err(PartAttemptError::hard(HubError::Network {
                        url: ctx.url.to_owned(),
                        details: format!("multipart stream read error: {err}"),
                    }));
                }
            };

            if let Err(low_speed_err) = watchdog.record_chunk(chunk.len(), ctx.url) {
                Self::flush_coalesced_and_persist_snapshot(
                    target,
                    part_offset,
                    part_size,
                    &mut current_completed,
                    &mut coalesce_buf,
                    sink,
                    &ctx.entry.path,
                )
                .await?;
                return Err(PartAttemptError::PartStalled {
                    part_index: part_idx,
                    resume_offset: part_offset.saturating_add(current_completed),
                    details: low_speed_err.to_string(),
                });
            }

            let rem_in_part = part_size
                .saturating_sub(current_completed)
                .saturating_sub(coalesce_buf.len() as u64);
            let write_len = chunk
                .len()
                .min(usize::try_from(rem_in_part).unwrap_or(chunk.len()));
            if let Some(slice) = chunk.get(..write_len)
                && !slice.is_empty()
            {
                coalesce_buf.extend_from_slice(slice);
            }
            let reaches_part_end =
                current_completed.saturating_add(coalesce_buf.len() as u64) >= part_size;
            if coalesce_buf.len() >= PART_WRITE_COALESCE_BYTES || reaches_part_end {
                let to_write = std::mem::replace(
                    &mut coalesce_buf,
                    Vec::with_capacity(if reaches_part_end {
                        0
                    } else {
                        PART_WRITE_COALESCE_BYTES
                    }),
                );
                if let Some(total_committed) = Self::commit_multipart_chunk(
                    target,
                    part_offset,
                    part_size,
                    &mut current_completed,
                    to_write,
                )
                .await?
                {
                    sink.report_offset(&ctx.entry.path, total_committed);
                }
            }
        }
        if !coalesce_buf.is_empty() && !target.is_etag_aborted() {
            let tail = std::mem::take(&mut coalesce_buf);
            if let Some(total_committed) = Self::commit_multipart_chunk(
                target,
                part_offset,
                part_size,
                &mut current_completed,
                tail,
            )
            .await?
            {
                sink.report_offset(&ctx.entry.path, total_committed);
            }
        }
        drop(range_slot_guard);

        if current_completed < part_size && !target.is_etag_aborted() {
            Self::persist_multipart_meta_snapshot(target).await;
            return Err(PartAttemptError::hard(HubError::IncompleteDownload {
                path: ctx.entry.path.clone(),
                received: current_completed,
                expected: part_size,
            }));
        }

        Ok(())
    }

    async fn open_multipart_range_response(
        &self,
        ctx: &FileDownloadContext<'_>,
        target: &MultipartPartTarget,
        watchdog: &SlidingStallWatchdog,
        cancel: &mut DownloadCancel,
    ) -> std::result::Result<Option<(reqwest::Response, u64, u64, u64)>, PartAttemptError> {
        let part_idx = target.part_idx;
        let shared_meta = &target.shared_meta;
        let (part_offset, part_size, completed_so_far, cached_etag) = {
            let guard = shared_meta.lock().await;
            let Some(part) = guard.parts.get(part_idx) else {
                return Ok(None);
            };
            if part.is_complete() {
                return Ok(None);
            }
            (
                part.offset,
                part.size,
                part.completed_bytes,
                guard.etag.clone(),
            )
        };

        let resume_offset = part_offset.saturating_add(completed_so_far);
        let end_inclusive = part_offset.saturating_add(part_size).saturating_sub(1);

        let mut req = self.http.get(ctx.url);
        if let Some(token) = self.config.hub_token_for_url(ctx.url) {
            req = req.bearer_auth(token.as_str());
        }
        req = req.header(
            http::header::RANGE,
            format!("bytes={resume_offset}-{end_inclusive}"),
        );
        let sent_if_range =
            if let Some(etag) = cached_etag.as_deref().filter(|s| !s.trim().is_empty()) {
                req = req.header(http::header::IF_RANGE, etag);
                true
            } else {
                false
            };

        let idle_dur = watchdog.chunk_idle_timeout();
        let mut send_abort_rx = target.etag_abort_rx.clone();
        let resp = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(PartAttemptError::hard(cancelled(ctx))),
            () = wait_for_etag_abort(&mut send_abort_rx) => return Ok(None),
            sent = tokio::time::timeout(idle_dur, req.send()) => match sent {
                Ok(Ok(r)) => r,
                Ok(Err(err)) => {
                    return Err(PartAttemptError::hard(HubError::Network {
                        url: ctx.url.to_owned(),
                        details: err.to_string(),
                    }));
                }
                Err(elapsed) => {
                    tracing::debug!(url = %ctx.url, part_idx, error = %elapsed, "header stall watchdog fired in multipart range");
                    return Err(PartAttemptError::PartStalled {
                        part_index: part_idx,
                        resume_offset,
                        details: format!("header stall watchdog fired after {} ms at offset {resume_offset}", idle_dur.as_millis()),
                    });
                }
            }
        };

        let resp = self
            .validate_multipart_range_status(resp, ctx, part_idx, sent_if_range)
            .await?;

        if let Some(hdr_etag) = resp
            .headers()
            .get(http::header::ETAG)
            .and_then(|v| match v.to_str() {
                Ok(s) => Some(s.trim().to_owned()),
                Err(err) => {
                    tracing::debug!(url = %ctx.url, error = %err, "non-UTF-8 ETag header in multipart range; ignoring");
                    None
                }
            })
            .filter(|s| !s.is_empty())
        {
            let mut guard = shared_meta.lock().await;
            if let Some(ref existing_etag) = guard.etag {
                if existing_etag != &hdr_etag {
                    drop(guard);
                    drop(resp);
                    return Err(PartAttemptError::EtagRotated {
                        new_etag: Some(hdr_etag),
                    });
                }
            } else {
                guard.etag = Some(hdr_etag);
            }
        }
        Ok(Some((resp, part_offset, part_size, completed_so_far)))
    }

    async fn validate_multipart_range_status(
        &self,
        resp: reqwest::Response,
        ctx: &FileDownloadContext<'_>,
        part_idx: usize,
        sent_if_range: bool,
    ) -> std::result::Result<reqwest::Response, PartAttemptError> {
        let status = resp.status();
        let code = status.as_u16();
        if code == HTTP_STATUS_UNAUTHORIZED {
            return Err(PartAttemptError::hard(HubError::AuthRequired {
                repo: ctx.repo_id.to_owned(),
            }));
        }
        if is_retryable_http_status(code) {
            let retry_after_ms = parse_retry_after_ms(
                resp.headers(),
                self.config.max_retry_duration_ms,
                (part_idx as u64).wrapping_mul(41) ^ u64::from(code),
            );
            let body = read_error_body(resp).await;
            return Err(PartAttemptError::HardError {
                err: HubError::Http {
                    status: code,
                    url: ctx.url.to_owned(),
                    message: body,
                },
                retry_after_ms,
            });
        }
        if status == http::StatusCode::OK && sent_if_range {
            let new_etag = resp
                .headers()
                .get(http::header::ETAG)
                .and_then(|v| match v.to_str() {
                    Ok(s) => Some(s.to_owned()),
                    Err(err) => {
                        tracing::debug!(url = %ctx.url, error = %err, "non-UTF-8 ETag on 200 rotation");
                        None
                    }
                });
            drop(resp);
            return Err(PartAttemptError::EtagRotated { new_etag });
        }
        if status != http::StatusCode::PARTIAL_CONTENT {
            let message = if status.is_success() {
                drop(resp);
                format!(
                    "multipart range request required 206 Partial Content, but server returned {status} (Range header ignored)"
                )
            } else {
                read_error_body(resp).await
            };
            return Err(PartAttemptError::hard(HubError::Http {
                status: code,
                url: ctx.url.to_owned(),
                message,
            }));
        }
        Ok(resp)
    }

    async fn flush_coalesced_and_persist_snapshot<F: FnMut(HubDownloadProgress)>(
        target: &MultipartPartTarget,
        part_offset: u64,
        part_size: u64,
        current_completed: &mut u64,
        coalesce_buf: &mut Vec<u8>,
        sink: &FileProgressSink<'_, '_, F>,
        entry_path: &str,
    ) -> std::result::Result<(), PartAttemptError> {
        if !coalesce_buf.is_empty() && !target.is_etag_aborted() {
            let pending = std::mem::take(coalesce_buf);
            if let Some(total_committed) = Self::commit_multipart_chunk(
                target,
                part_offset,
                part_size,
                current_completed,
                pending,
            )
            .await?
            {
                sink.report_offset(entry_path, total_committed);
            }
        }
        Self::persist_multipart_meta_snapshot(target).await;
        Ok(())
    }

    async fn write_sidecar_monotonic(
        target: &MultipartPartTarget,
        candidate: &MultipartTransferMeta,
    ) {
        let mut last_written = target.sidecar_guard.lock().await;
        if candidate.committed_bytes >= *last_written {
            write_multipart_meta_sidecar(&target.part_path, candidate).await;
            *last_written = candidate.committed_bytes;
        }
    }

    async fn persist_multipart_meta_snapshot(target: &MultipartPartTarget) {
        let snapshot = target.shared_meta.lock().await.clone();
        Self::write_sidecar_monotonic(target, &snapshot).await;
    }

    async fn commit_multipart_chunk<B: AsRef<[u8]> + Send + 'static>(
        target: &MultipartPartTarget,
        part_offset: u64,
        part_size: u64,
        current_completed: &mut u64,
        chunk: B,
    ) -> std::result::Result<Option<u64>, PartAttemptError> {
        const META_FLUSH_STRIDE_BYTES: u64 = 4 * 1024 * 1024;
        let part_path = target.part_path.as_path();
        let take_len = chunk.as_ref().len();
        if take_len == 0 {
            return Ok(None);
        }
        let prev_completed = *current_completed;
        let write_offset = part_offset.saturating_add(prev_completed);
        write_chunk_at_offset_blocking(&target.shared_file, part_path, chunk, write_offset)
            .await
            .map_err(PartAttemptError::hard)?;
        target
            .blocking_writes_counter
            .fetch_add(1, std::sync::atomic::Ordering::Release);

        let take_len_u64 = match u64::try_from(take_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *current_completed = prev_completed.saturating_add(take_len_u64);
        let should_flush_meta = prev_completed == 0
            || *current_completed >= part_size
            || (prev_completed.div_euclid(META_FLUSH_STRIDE_BYTES)
                != current_completed.div_euclid(META_FLUSH_STRIDE_BYTES));

        let (total_committed, meta_to_flush) = {
            let mut guard = target.shared_meta.lock().await;
            if let Some(p) = guard.parts.get_mut(target.part_idx) {
                p.completed_bytes = p.completed_bytes.max(*current_completed);
            }
            guard.committed_bytes = guard.parts.iter().map(|p| p.completed_bytes).sum();
            let committed = guard.committed_bytes;
            let meta_copy = if should_flush_meta {
                Some(guard.clone())
            } else {
                None
            };
            (committed, meta_copy)
        };
        if let Some(meta) = meta_to_flush {
            Self::write_sidecar_monotonic(target, &meta).await;
        }
        Ok(Some(total_committed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn test_l180_f_multipart_blocking_writes_preserve_concurrent_offsets_and_yield() {
        const PART_SIZE: u64 = 1024;
        const NUM_PARTS: usize = 4;
        const TOTAL_SIZE: u64 = PART_SIZE * (NUM_PARTS as u64);
        let dir = tempfile::tempdir().expect("tempdir");
        let part_path = dir.path().join("shard.safetensors.part");

        let file = open_preallocated_part_file_blocking(&part_path, TOTAL_SIZE, true)
            .await
            .expect("preallocate sparse .part file");
        let shared = std::sync::Arc::new(file);

        let ticks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ticks_bg = std::sync::Arc::clone(&ticks);
        let ticker = tokio::spawn(async move {
            for _ in 0..4 {
                ticks_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        });

        let mut writes = Vec::with_capacity(NUM_PARTS);
        for idx in 0..NUM_PARTS {
            let pattern_byte = u8::try_from(idx + 1).expect("part byte");
            let payload = vec![pattern_byte; usize::try_from(PART_SIZE).expect("len")];
            let offset = (idx as u64) * PART_SIZE;
            writes.push(write_chunk_at_offset_blocking(
                &shared, &part_path, payload, offset,
            ));
        }
        for res in futures::future::join_all(writes).await {
            res.expect("non-blocking offset write succeeds");
        }
        ticker.await.expect("concurrent current_thread task runs");
        assert_eq!(ticks.load(std::sync::atomic::Ordering::Relaxed), 4);

        sync_part_file_blocking(&shared, &part_path)
            .await
            .expect("non-blocking sync_all succeeds");

        let disk_bytes = tokio::fs::read(&part_path).await.expect("read .part file");
        assert_eq!(disk_bytes.len(), usize::try_from(TOTAL_SIZE).expect("len"));
        for idx in 0..NUM_PARTS {
            let expected = u8::try_from(idx + 1).expect("part byte");
            let start = idx * usize::try_from(PART_SIZE).expect("len");
            let end = start + usize::try_from(PART_SIZE).expect("len");
            assert!(disk_bytes[start..end].iter().all(|&b| b == expected));
        }
    }
}
