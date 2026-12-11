//! Priority-scheduled `8 KiB` chunked expert reads, `256 KiB` download write quanta,
//! truncation, and telemetry snapshots for [`super::OpfsHandleMultiplexer`] (`L103.H.4`, `L181.C`).

use std::sync::atomic::Ordering;

use super::{
    OPFS_READ_CHUNK_ALIGNMENT_BYTES, OPFS_WRITE_QUANTUM_BYTES, OpfsHandleMultiplexer,
    OpfsIoPriority, OpfsMultiplexerStats, OpfsScopedHandleGuard,
};
use crate::error::{Result, WebError};

impl OpfsHandleMultiplexer {
    /// Announce a pending `P0` (`CriticalRepair`) read so in-flight `P1` / `P2` streams yield at the next boundary.
    pub fn signal_critical_repair_waiter(&self) {
        self.pending_p0_waiters.fetch_add(1, Ordering::AcqRel);
    }

    /// Clear a previously announced `P0` (`CriticalRepair`) waiter.
    pub fn clear_critical_repair_waiter(&self) {
        if let Err(prev) =
            self.pending_p0_waiters
                .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    Some(v.saturating_sub(1))
                })
        {
            tracing::trace!(prev, "pending_p0_waiters fetch_update unexpectedly failed");
        }
    }

    /// Number of currently queued `P0` (`CriticalRepair`) waiters.
    #[must_use]
    pub fn pending_critical_repairs(&self) -> usize {
        self.pending_p0_waiters.load(Ordering::Acquire)
    }

    /// Read `out.len()` bytes from `file_name` at `offset` in `8192`-byte (`OPFS_READ_CHUNK_ALIGNMENT_BYTES`) chunks.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any chunk read fails.
    pub fn read_expert_chunked(
        &self,
        file_name: &str,
        priority: OpfsIoPriority,
        offset: u64,
        out: &mut [u8],
    ) -> Result<usize> {
        self.read_expert_chunked_with_hook(file_name, priority, offset, out, &mut |bytes_done| {
            tracing::trace!(bytes_done, "read_expert_chunked chunk boundary");
            Ok(())
        })
    }

    /// Read `out.len()` bytes in `8192`-byte chunks, invoking `on_chunk_boundary(bytes_completed)` after each chunk.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any chunk read or boundary hook fails.
    pub fn read_expert_chunked_with_hook(
        &self,
        file_name: &str,
        priority: OpfsIoPriority,
        offset: u64,
        out: &mut [u8],
        on_chunk_boundary: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        if priority == OpfsIoPriority::CriticalRepair {
            self.signal_critical_repair_waiter();
        }
        let result =
            self.read_expert_chunked_inner(file_name, priority, offset, out, on_chunk_boundary);
        if priority == OpfsIoPriority::CriticalRepair {
            self.clear_critical_repair_waiter();
            match &result {
                Ok(bytes_read) => {
                    tracing::trace!(bytes_read, "P0 critical repair read completed");
                    self.p0_critical_reads.fetch_add(1, Ordering::Release);
                }
                Err(err) => tracing::trace!(error = %err, "P0 critical repair read failed"),
            }
        } else if priority == OpfsIoPriority::BackgroundPrefetch {
            match &result {
                Ok(bytes_read) => {
                    tracing::trace!(bytes_read, "P1 background prefetch read completed");
                    self.p1_prefetch_reads.fetch_add(1, Ordering::Release);
                }
                Err(err) => tracing::trace!(error = %err, "P1 background prefetch read failed"),
            }
        }
        result
    }

    fn read_expert_chunked_inner(
        &self,
        file_name: &str,
        priority: OpfsIoPriority,
        offset: u64,
        out: &mut [u8],
        on_chunk_boundary: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        let total_len = out.len();
        let mut completed = 0usize;
        let mut guard_opt: Option<OpfsScopedHandleGuard<'_>> =
            Some(self.acquire_handle(file_name, priority)?);

        while completed < total_len {
            let chunk_len = (total_len - completed).min(OPFS_READ_CHUNK_ALIGNMENT_BYTES);
            let chunk_offset = offset.saturating_add(completed as u64);
            let dest = out
                .get_mut(completed..completed + chunk_len)
                .ok_or_else(|| {
                    WebError::Opfs("Chunk destination slice out of bounds".to_owned())
                })?;

            let guard = if let Some(g) = guard_opt.as_ref() {
                g
            } else {
                guard_opt = Some(self.acquire_handle(file_name, priority)?);
                guard_opt.as_ref().ok_or_else(|| {
                    WebError::Opfs("Failed to re-acquire OPFS handle after yield".to_owned())
                })?
            };
            let n = guard.read_at(chunk_offset, dest)?;
            completed = completed.saturating_add(n);
            if n < chunk_len {
                break;
            }

            if completed < total_len && priority != OpfsIoPriority::CriticalRepair {
                self.p1_yield_boundaries.fetch_add(1, Ordering::Release);
                let p0_reads_before = self.p0_critical_reads.load(Ordering::Acquire);
                let had_pending_before = self.pending_critical_repairs() > 0;
                if had_pending_before {
                    self.p0_preemptions_triggered
                        .fetch_add(1, Ordering::Release);
                }
                guard_opt = None;
                let drained = self.drain_p0_repair_queue()?;
                on_chunk_boundary(completed)?;
                if !had_pending_before
                    && (self.pending_critical_repairs() > 0
                        || self.p0_critical_reads.load(Ordering::Acquire) > p0_reads_before)
                {
                    self.p0_preemptions_triggered
                        .fetch_add(1, Ordering::Release);
                }
                let drained_after = self.drain_p0_repair_queue()?;
                if drained > 0 || drained_after > 0 {
                    tracing::trace!(
                        drained,
                        drained_after,
                        "Drained P0 repair tasks at read chunk boundary"
                    );
                }
            }
        }

        Ok(completed)
    }

    /// Write background bytes in `256 KiB` (`OPFS_WRITE_QUANTUM_BYTES`) quanta (`L103.H.4`),
    /// releasing the file lock between quanta and draining any queued `P0` decode repair reads.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if writing fails.
    pub fn write_download_quanta(
        &self,
        file_name: &str,
        offset: u64,
        data: &[u8],
    ) -> Result<usize> {
        self.write_download_quanta_with_hook(file_name, offset, data, &mut |written| {
            tracing::trace!(written, "write_download_quanta boundary");
            Ok(())
        })
    }

    /// Write background bytes (`StreamingBundleIngestor` strip or download chunk) in `256 KiB` quanta
    /// with a boundary callback invoked between quanta (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if writing or the boundary callback fails.
    pub fn write_download_quanta_with_hook(
        &self,
        file_name: &str,
        offset: u64,
        data: &[u8],
        on_quantum_boundary: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        let rc_handle = self.single_worker_rc_handle(file_name)?;
        let total_len = data.len();
        let mut written = 0usize;
        let mut p1_quanta_since_p0_queued = 0usize;

        while written < total_len {
            if self.pending_critical_repairs() > 0 {
                p1_quanta_since_p0_queued = p1_quanta_since_p0_queued.saturating_add(1);
            }

            let quantum_len = (total_len - written).min(OPFS_WRITE_QUANTUM_BYTES);
            let quantum_offset = offset.saturating_add(written as u64);
            let slice = data
                .get(written..written + quantum_len)
                .ok_or_else(|| WebError::Opfs("Write quantum slice out of bounds".to_owned()))?;

            {
                let guard =
                    self.acquire_handle(file_name, OpfsIoPriority::BackgroundDownloadWrite)?;
                let n = rc_handle
                    .try_borrow_mut()
                    .map_err(|e| {
                        WebError::Opfs(format!(
                            "Single-worker OpfsSyncHandle RefCell borrow_mut conflict: {e}"
                        ))
                    })?
                    .write_at(quantum_offset, slice)?;
                if n == 0 && !slice.is_empty() {
                    return Err(WebError::Opfs("OPFS write_at returned 0 bytes".to_owned()));
                }
                debug_assert_eq!(guard.priority(), OpfsIoPriority::BackgroundDownloadWrite);
                written = written.saturating_add(n);
                self.p2_write_quanta_committed
                    .fetch_add(1, Ordering::Release);
            }

            if written < total_len {
                self.p1_yield_boundaries.fetch_add(1, Ordering::Release);
                if self.pending_critical_repairs() > 0 {
                    self.p0_preemptions_triggered
                        .fetch_add(1, Ordering::Release);
                    let prev_max = self
                        .max_p1_quanta_before_p0
                        .fetch_max(p1_quanta_since_p0_queued.max(1), Ordering::AcqRel);
                    let drained = self.drain_p0_repair_queue()?;
                    tracing::trace!(
                        prev_max,
                        drained,
                        "Drained P0 repair queue before quantum hook"
                    );
                    p1_quanta_since_p0_queued = 0;
                }
                on_quantum_boundary(written)?;
                if self.pending_critical_repairs() > 0 {
                    self.p0_preemptions_triggered
                        .fetch_add(1, Ordering::Release);
                    let prev_max = self
                        .max_p1_quanta_before_p0
                        .fetch_max(p1_quanta_since_p0_queued.max(1), Ordering::AcqRel);
                    let drained = self.drain_p0_repair_queue()?;
                    tracing::trace!(
                        prev_max,
                        drained,
                        "Drained P0 repair queue after quantum hook"
                    );
                    p1_quanta_since_p0_queued = 0;
                }
            }
        }

        self.p2_download_writes.fetch_add(1, Ordering::Release);
        Ok(written)
    }

    /// Snapshot current multiplexer statistics (`L103.H.4`, `L181.C`).
    #[must_use]
    pub fn stats(&self) -> OpfsMultiplexerStats {
        let (active_locks_count, cached_handles_count) = match self.inner.lock() {
            Ok(guard) => (
                guard.active_file_locks.len(),
                guard
                    .cached_handles
                    .values()
                    .filter(|h| !h.is_closed())
                    .count(),
            ),
            Err(err) => {
                tracing::warn!(%err, "Failed to lock OpfsHandleMultiplexer in stats()");
                (0, 0)
            }
        };
        OpfsMultiplexerStats {
            p0_critical_reads: self.p0_critical_reads.load(Ordering::Acquire),
            p1_prefetch_reads: self.p1_prefetch_reads.load(Ordering::Acquire),
            p2_download_writes: self.p2_download_writes.load(Ordering::Acquire),
            p0_preemptions_triggered: self.p0_preemptions_triggered.load(Ordering::Acquire),
            p1_yield_boundaries: self.p1_yield_boundaries.load(Ordering::Acquire),
            p2_write_quanta_committed: self.p2_write_quanta_committed.load(Ordering::Acquire),
            active_locks_count,
            cached_handles_count,
            handle_budget: self.handle_budget,
            lru_evictions: self.lru_evictions.load(Ordering::Acquire),
            create_sync_access_handle_count: self.create_sync_access_handle_count(),
            max_p1_quanta_before_p0_execution: self.max_p1_quanta_before_p0.load(Ordering::Acquire),
        }
    }

    /// Truncate `file_name` to `new_size_bytes` under an exclusive `P2` handle guard and return bytes reclaimed (`L152.E.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if acquiring the handle, querying size, truncating, or flushing fails.
    pub fn truncate_file_to_boundary(&self, file_name: &str, new_size_bytes: u64) -> Result<u64> {
        let guard = self.acquire_handle(file_name, OpfsIoPriority::BackgroundDownloadWrite)?;
        let current_size = guard.get_size()?;
        if current_size <= new_size_bytes {
            return Ok(0);
        }
        guard.truncate(new_size_bytes)?;
        guard.flush()?;
        Ok(current_size.saturating_sub(new_size_bytes))
    }
}
