//! Monotonic progress aggregation across concurrently transferred repository files (`L84.D.1`).
//!
//! Every file reports the byte offset it has reached inside its own `.part` file. The
//! aggregator keeps the per-file maximum, so retries that restart a file from a lower offset
//! (an HTTP `200` answer to a `Range` request, a discarded corrupt `.part`) can never make the
//! repository-wide `done_bytes` go backwards.

use std::sync::{Mutex, MutexGuard};

use crate::{types::HubDownloadProgress, verify::TransferTimer};

/// Repository-wide byte counters shared by all in-flight file transfers of one download.
pub(super) struct SharedProgress<'a, F: FnMut(HubDownloadProgress)> {
    total_files: usize,
    total_repo_bytes: u64,
    inner: Mutex<ProgressInner<'a, F>>,
}

struct ProgressInner<'a, F: FnMut(HubDownloadProgress)> {
    /// Highest byte offset reported so far per manifest file (index = manifest position).
    per_file_done: Vec<u64>,
    /// Sum of `per_file_done`; non-decreasing by construction.
    total_done: u64,
    timer: TransferTimer,
    on_progress: &'a mut F,
}

impl<'a, F: FnMut(HubDownloadProgress)> SharedProgress<'a, F> {
    pub(super) fn new(total_files: usize, total_repo_bytes: u64, on_progress: &'a mut F) -> Self {
        Self {
            total_files,
            total_repo_bytes,
            inner: Mutex::new(ProgressInner {
                per_file_done: vec![0; total_files],
                total_done: 0,
                timer: TransferTimer::new(0),
                on_progress,
            }),
        }
    }

    /// Progress handle bound to the manifest file at 0-based position `slot`.
    pub(super) const fn file_sink(&self, slot: usize) -> FileProgressSink<'_, 'a, F> {
        FileProgressSink { shared: self, slot }
    }

    /// Total bytes accounted for so far across all files.
    pub(super) fn total_done(&self) -> u64 {
        self.lock().total_done
    }

    /// Emits `event` through the caller's progress callback unchanged.
    pub(super) fn emit(&self, event: HubDownloadProgress) {
        (self.lock().on_progress)(event);
    }

    fn lock(&self) -> MutexGuard<'_, ProgressInner<'a, F>> {
        // A poisoned lock only means an earlier progress callback panicked; the counters
        // themselves are plain integers and remain consistent.
        self.inner.lock().unwrap_or_else(|poison| {
            tracing::warn!(error = %poison, "progress tracker mutex poisoned; recovering inner state");
            poison.into_inner()
        })
    }
}

impl<F: FnMut(HubDownloadProgress)> ProgressInner<'_, F> {
    /// Raises the recorded offset of `slot` to `offset` if higher; returns the bytes added.
    fn raise(&mut self, slot: usize, offset: u64) -> u64 {
        let Some(current) = self.per_file_done.get_mut(slot) else {
            return 0;
        };
        let added = offset.saturating_sub(*current);
        if added > 0 {
            *current = offset;
            self.total_done = self.total_done.saturating_add(added);
        }
        added
    }
}

/// Per-file view of a [`SharedProgress`]: reports offsets of one manifest file.
pub(super) struct FileProgressSink<'s, 'a, F: FnMut(HubDownloadProgress)> {
    shared: &'s SharedProgress<'a, F>,
    slot: usize,
}

impl<F: FnMut(HubDownloadProgress)> FileProgressSink<'_, '_, F> {
    /// Accounts `bytes` of this file that were already on disk (resumed prefix or a previously
    /// verified file) without counting them as transferred in this session.
    pub(super) fn add_baseline(&self, bytes: u64) {
        let mut inner = self.shared.lock();
        let added = inner.raise(self.slot, bytes);
        inner.timer.add_baseline_bytes(added);
    }

    /// Accounts `resumed_file_bytes` of an interrupted `.part` file on disk and immediately emits
    /// a [`HubDownloadProgress::Resuming`] status event so CLI and UI consumers see that the
    /// transfer is continuing from the saved byte offset (`Range: bytes=<resumed_file_bytes>-`).
    pub(super) fn report_resuming(
        &self,
        current_file: &str,
        resumed_file_bytes: u64,
        file_total_bytes: u64,
    ) {
        let total_files = self.shared.total_files;
        let total_bytes = self.shared.total_repo_bytes;
        let mut inner = self.shared.lock();
        let added = inner.raise(self.slot, resumed_file_bytes);
        inner.timer.add_baseline_bytes(added);
        let done_bytes = inner.total_done;
        (inner.on_progress)(HubDownloadProgress::Resuming {
            current_file: current_file.to_owned(),
            file_index: self.slot.saturating_add(1),
            total_files,
            resumed_file_bytes,
            file_total_bytes,
            done_bytes,
            total_bytes,
        });
    }

    /// Returns the highest byte offset recorded so far for this file slot.
    pub(super) fn current_slot_done(&self) -> u64 {
        let inner = self.shared.lock();
        match inner.per_file_done.get(self.slot) {
            Some(&done) => done,
            None => 0,
        }
    }

    /// Emits a [`HubDownloadProgress::Retrying`] event when a transient HTTP/network error or
    /// stream stall triggers an exponential backoff and HTTP `Range` resume.
    pub(super) fn report_retrying(
        &self,
        current_file: &str,
        attempt: u32,
        max_retries: u32,
        next_retry_in_ms: u64,
        resume_offset: u64,
        reason: String,
    ) {
        let total_bytes = self.shared.total_repo_bytes;
        let mut inner = self.shared.lock();
        let done_bytes = inner.total_done;
        (inner.on_progress)(HubDownloadProgress::Retrying {
            current_file: current_file.to_owned(),
            attempt,
            max_retries,
            next_retry_in_ms,
            resume_offset,
            done_bytes,
            total_bytes,
            reason,
        });
    }

    /// Records that this file has reached `offset` bytes and emits a
    /// [`HubDownloadProgress::Downloading`] event carrying the aggregated repository totals.
    pub(super) fn report_offset(&self, current_file: &str, offset: u64) {
        let total_files = self.shared.total_files;
        let total_bytes = self.shared.total_repo_bytes;
        let mut inner = self.shared.lock();
        inner.raise(self.slot, offset);
        let done_bytes = inner.total_done;
        let (bytes_per_s, eta_secs) = inner.timer.compute_metrics(done_bytes, total_bytes);
        (inner.on_progress)(HubDownloadProgress::Downloading {
            current_file: current_file.to_owned(),
            file_index: self.slot.saturating_add(1),
            total_files,
            done_bytes,
            total_bytes,
            bytes_per_s,
            eta_secs,
        });
    }

    /// Marks this file as fully accounted for (`size` bytes) without emitting an event.
    pub(super) fn mark_complete(&self, size: u64) {
        let mut inner = self.shared.lock();
        inner.raise(self.slot, size);
    }

    /// Forwards an event produced by a helper (for example a `Verifying` pass) unchanged.
    pub(super) fn forward(&self, event: HubDownloadProgress) {
        (self.shared.lock().on_progress)(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done_bytes_of(event: &HubDownloadProgress) -> Option<u64> {
        match event {
            HubDownloadProgress::Downloading { done_bytes, .. } => Some(*done_bytes),
            _ => None,
        }
    }

    #[test]
    fn test_aggregated_done_bytes_never_decrease_across_interleaved_files() {
        let mut events = Vec::new();
        {
            let mut on_progress = |event: HubDownloadProgress| events.push(event);
            let shared = SharedProgress::new(2, 100, &mut on_progress);
            let first = shared.file_sink(0);
            let second = shared.file_sink(1);
            first.report_offset("a.bin", 10);
            second.report_offset("b.bin", 5);
            // A retry restarting `a.bin` from zero must not lower the total.
            first.report_offset("a.bin", 3);
            first.report_offset("a.bin", 20);
            second.report_offset("b.bin", 50);
            assert_eq!(shared.total_done(), 70);
        }
        let observed: Vec<u64> = events.iter().filter_map(done_bytes_of).collect();
        assert_eq!(observed, vec![10, 15, 15, 25, 70]);
        assert!(observed.is_sorted());
    }

    #[test]
    fn test_baseline_bytes_count_towards_total_only_once() {
        let mut on_progress = |_event: HubDownloadProgress| {};
        let shared = SharedProgress::new(1, 40, &mut on_progress);
        let sink = shared.file_sink(0);
        sink.add_baseline(30);
        sink.add_baseline(30);
        sink.report_offset("a.bin", 35);
        sink.mark_complete(40);
        assert_eq!(shared.total_done(), 40);
    }

    #[test]
    fn test_out_of_range_slot_is_ignored() {
        let mut on_progress = |_event: HubDownloadProgress| {};
        let shared = SharedProgress::new(1, 10, &mut on_progress);
        let sink = shared.file_sink(7);
        sink.report_offset("ghost.bin", 10);
        assert_eq!(shared.total_done(), 0);
    }
}
