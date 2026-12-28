//! Async worker OPFS handle lifecycle, model-scoped teardown, and `StreamingBundleIngestor` (`L103.H.4`, `L181.C`).

use std::sync::{Arc, OnceLock};

use super::{OpfsHandleMultiplexer, OpfsIoPriority, WORKER_RC_HANDLES, format_scoped_model_prefix};
use crate::{
    error::{Result, WebError},
    opfs_handle::{OpfsSyncHandle, open_opfs_file, query_opfs_file_size},
};

static SHARED_WORKER_MULTIPLEXER: OnceLock<Arc<OpfsHandleMultiplexer>> = OnceLock::new();

/// Return the Dedicated Worker's shared [`OpfsHandleMultiplexer`] initialized with the detected
/// platform handle budget (`L181.C`).
#[must_use]
pub fn shared_worker_opfs_multiplexer() -> Arc<OpfsHandleMultiplexer> {
    Arc::clone(
        SHARED_WORKER_MULTIPLEXER
            .get_or_init(|| Arc::new(OpfsHandleMultiplexer::for_current_platform())),
    )
}

impl OpfsHandleMultiplexer {
    /// Open or reuse a cached [`OpfsSyncHandle`] for `file_name` through this multiplexer (`L181.C`).
    ///
    /// Reuses an existing unclosed handle without calling `createSyncAccessHandle()` a second time,
    /// updates its LRU access timestamp, and deterministically evicts least-recently-used unlocked
    /// handles before opening a new descriptor whenever the multiplexer's budget is reached.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if opening the OPFS handle or locking the multiplexer fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open_shared_handle(
        &self,
        file_name: &str,
        create: bool,
    ) -> Result<Arc<OpfsSyncHandle>> {
        if let Some(existing) = self.lookup_and_touch_cached(file_name)? {
            return Ok(existing);
        }
        let target_slots = self.handle_budget().saturating_sub(1);
        let evicted = self.evict_lru_down_to(target_slots, Some(file_name))?;
        if evicted > 0 {
            tracing::debug!(
                file = %file_name,
                evicted,
                budget = self.handle_budget(),
                "Evicted LRU OPFS sync handle(s) before opening new file"
            );
        }
        let opened = open_opfs_file(file_name, create).await?;
        Ok(self.register_sync_handle_returning_arc(file_name, opened))
    }

    /// Return the byte size of an already-cached open handle without calling `fileHandle.getFile()`.
    #[must_use]
    pub fn cached_handle_size(&self, file_name: &str) -> Option<u64> {
        let handle = match self.lookup_and_touch_cached(file_name) {
            Ok(Some(h)) => h,
            Ok(None) => return None,
            Err(err) => {
                tracing::debug!(file = %file_name, error = %err, "Failed looking up cached OPFS handle size");
                return None;
            }
        };
        match handle.get_size() {
            Ok(size) => Some(size),
            Err(err) => {
                tracing::debug!(file = %file_name, error = %err, "Failed querying cached OPFS handle size");
                None
            }
        }
    }

    /// Return `file_name`'s byte size from a cached sync handle when open, avoiding Chromium's
    /// `NoModificationAllowedError` on `fileHandle.getFile()`, otherwise querying OPFS metadata.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if querying OPFS metadata fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn file_size_or_query(&self, file_name: &str) -> Result<Option<u64>> {
        if let Some(size) = self.cached_handle_size(file_name) {
            return Ok(Some(size));
        }
        query_opfs_file_size(file_name).await
    }

    /// Read the complete contents of a metadata or manifest file through this multiplexer and release
    /// the handle immediately if it was newly opened (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if opening, sizing, reading, or closing the file fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn read_all_bytes_ephemeral(&self, file_name: &str) -> Result<Vec<u8>> {
        let was_cached = self.has_cached_handle(file_name);
        let handle = self.open_shared_handle(file_name, false).await?;
        let read_res = (|| -> Result<Vec<u8>> {
            let size = handle.get_size()?;
            if size == 0 {
                return Ok(Vec::new());
            }
            let len = usize::try_from(size)
                .map_err(|err| WebError::Opfs(format!("OPFS file size overflow: {err}")))?;
            let mut buf = vec![0u8; len];
            let read_len =
                self.read_expert_chunked(file_name, OpfsIoPriority::CriticalRepair, 0, &mut buf)?;
            buf.truncate(read_len);
            Ok(buf)
        })();
        drop(handle);
        if !was_cached && !self.is_file_pinned(file_name) {
            self.close_file(file_name)?;
        }
        read_res
    }

    /// Atomically truncate, write `data` in `256 KiB` `P2` quanta, flush, and release `file_name`
    /// through this multiplexer (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if opening, truncating, writing, flushing, or closing fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn write_all_bytes_ephemeral(&self, file_name: &str, data: &[u8]) -> Result<()> {
        let handle = self.open_shared_handle(file_name, true).await?;
        let pin_guard = self.pin_file_scoped(file_name);
        let write_res = (|| -> Result<()> {
            {
                let guard =
                    self.acquire_handle(file_name, OpfsIoPriority::BackgroundDownloadWrite)?;
                guard.truncate(0)?;
            }
            if !data.is_empty() {
                let written = self.write_download_quanta(file_name, 0, data)?;
                if written != data.len() {
                    return Err(WebError::Opfs(format!(
                        "Short OPFS write on '{file_name}': wrote {written} of {} bytes",
                        data.len()
                    )));
                }
            }
            let guard = self.acquire_handle(file_name, OpfsIoPriority::BackgroundDownloadWrite)?;
            guard.flush()
        })();
        drop(pin_guard);
        let close_res = self.close_file(file_name);
        if let Err(ref close_err) = close_res {
            tracing::warn!(
                file = %file_name,
                error = %close_err,
                "Closing raw OPFS handle directly after multiplexer close error"
            );
            handle.close();
        }
        drop(handle);
        write_res?;
        close_res
    }

    /// Deterministically close and remove all unlocked cached handles belonging to `model_name`,
    /// including `.safetensors` shards, `.part` staging files, and sidecars (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the multiplexer mutex is poisoned or a handle borrow conflicts.
    pub fn close_model_files(&self, model_name: &str) -> Result<usize> {
        let scoped_prefix = format_scoped_model_prefix(model_name);
        let candidate_keys: Vec<String> = {
            let mut guard = self.inner.lock().map_err(|err| {
                WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {err}"))
            })?;
            let keys: Vec<String> = guard
                .cached_handles
                .keys()
                .filter(|key| {
                    !guard.active_file_locks.contains(*key)
                        && (key.as_str() == model_name
                            || scoped_prefix
                                .as_deref()
                                .is_some_and(|prefix| key.starts_with(prefix)))
                })
                .cloned()
                .collect();
            for key in &keys {
                guard.pinned_files.remove(key);
            }
            keys
        };
        let mut closed_count = 0usize;
        for key in candidate_keys {
            self.close_file(&key)?;
            closed_count = closed_count.saturating_add(1);
        }
        close_raw_worker_rc_handles_for_model(model_name, scoped_prefix.as_deref());
        Ok(closed_count)
    }
}

fn close_raw_worker_rc_handles_for_model(model_name: &str, scoped_prefix: Option<&str>) {
    match WORKER_RC_HANDLES.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut map) => {
            let matching_keys: Vec<String> = map
                .keys()
                .filter(|key| {
                    key.as_str() == model_name
                        || scoped_prefix.is_some_and(|prefix| key.starts_with(prefix))
                })
                .cloned()
                .collect();
            for key in matching_keys {
                if let Some(rc) = map.remove(&key) {
                    match rc.try_borrow_mut() {
                        Ok(handle) => handle.close(),
                        Err(err) => tracing::debug!(
                            file = %key,
                            error = %err,
                            "Skipped borrowed worker OPFS handle during model teardown"
                        ),
                    }
                }
            }
        }
        Err(err) => tracing::debug!(
            model = %model_name,
            error = %err,
            "WORKER_RC_HANDLES map borrowed during close_worker_handles_for_model"
        ),
    }) {
        Ok(()) => {}
        Err(err) => tracing::debug!(
            model = %model_name,
            error = %err,
            "WORKER_RC_HANDLES unavailable during close_worker_handles_for_model"
        ),
    }
}

/// Close and remove any unborrowed worker-local and shared-multiplexer OPFS handles matching `model_name`.
pub(crate) fn close_worker_handles_for_model(model_name: &str) {
    if let Some(shared) = SHARED_WORKER_MULTIPLEXER.get()
        && let Err(err) = shared.close_model_files(model_name)
    {
        tracing::debug!(model = %model_name, error = %err, "Failed closing shared multiplexer model files");
    }
    let scoped_prefix = format_scoped_model_prefix(model_name);
    close_raw_worker_rc_handles_for_model(model_name, scoped_prefix.as_deref());
}

/// Close and remove all unlocked worker-local and shared-multiplexer OPFS handles during backend release.
pub(crate) fn close_unlocked_worker_handles() {
    if let Some(shared) = SHARED_WORKER_MULTIPLEXER.get()
        && let Err(err) = shared.close_unlocked_files()
    {
        tracing::debug!(error = %err, "Failed closing unlocked shared multiplexer files");
    }
    match WORKER_RC_HANDLES.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut map) => {
            let keys: Vec<String> = map
                .keys()
                .filter(|key| {
                    !super::is_persistent_worker_store_key(key)
                        && !SHARED_WORKER_MULTIPLEXER
                            .get()
                            .is_some_and(|shared| shared.has_cached_handle(key))
                })
                .cloned()
                .collect();
            for key in keys {
                let can_close = match map.get(&key) {
                    Some(rc) => match rc.try_borrow_mut() {
                        Ok(handle) => {
                            handle.close();
                            true
                        }
                        Err(err) => {
                            tracing::debug!(
                                file = %key,
                                error = %err,
                                "Skipping borrowed worker OPFS handle in close_unlocked_worker_handles"
                            );
                            false
                        }
                    },
                    None => false,
                };
                if can_close {
                    map.remove(&key);
                }
            }
        }
        Err(err) => tracing::debug!(
            error = %err,
            "WORKER_RC_HANDLES map borrowed during close_unlocked_worker_handles"
        ),
    }) {
        Ok(()) => {}
        Err(err) => tracing::debug!(
            error = %err,
            "WORKER_RC_HANDLES unavailable during close_unlocked_worker_handles"
        ),
    }
}

/// Progressive Tier-Up `StreamingBundleIngestor` (`docs/design/web_engine.md` §8.2, `L103.H.4`).
///
/// Subdivides `16 MiB` (`OPFS_INGEST_STRIP_BYTES`) layer strip flushes into `256 KiB`
/// (`OPFS_WRITE_QUANTUM_BYTES`) non-blocking `P1` write quanta routed through
/// [`OpfsHandleMultiplexer`] so `P0` decode repair reads preempt `P1` writes after at most
/// `1` `256 KiB` write quantum while sharing a single `FileSystemSyncAccessHandle`.
#[derive(Debug, Clone)]
pub struct StreamingBundleIngestor {
    file_name: String,
    multiplexer: Arc<OpfsHandleMultiplexer>,
}

impl StreamingBundleIngestor {
    /// Create a new [`StreamingBundleIngestor`] writing to `file_name` through the shared `multiplexer`.
    #[must_use]
    pub fn new(file_name: impl Into<String>, multiplexer: Arc<OpfsHandleMultiplexer>) -> Self {
        Self {
            file_name: file_name.into(),
            multiplexer,
        }
    }

    /// Return the OPFS target file name (e.g. `model.safetensors` or `<key>.part`).
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Return a reference to the underlying [`OpfsHandleMultiplexer`].
    #[must_use]
    pub const fn multiplexer(&self) -> &Arc<OpfsHandleMultiplexer> {
        &self.multiplexer
    }

    /// Flush a layer strip or download buffer at `offset` in `256 KiB` `P1`/`P2` write quanta,
    /// yielding after every `256 KiB` chunk to execute any queued `P0` decode repair reads.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any `256 KiB` write quantum or interleaved `P0` read fails.
    pub fn flush_strip(&self, offset: u64, strip_bytes: &[u8]) -> Result<usize> {
        self.flush_strip_with_hook(offset, strip_bytes, &mut |bytes_written| {
            tracing::trace!(bytes_written, "flush_strip quantum boundary");
            Ok(())
        })
    }

    /// Flush a layer strip at `offset` in `256 KiB` write quanta with a boundary callback
    /// invoked after each `256 KiB` write quantum (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any `256 KiB` write quantum, boundary hook, or interleaved `P0` read fails.
    pub fn flush_strip_with_hook(
        &self,
        offset: u64,
        strip_bytes: &[u8],
        on_quantum_boundary: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        self.multiplexer.write_download_quanta_with_hook(
            &self.file_name,
            offset,
            strip_bytes,
            on_quantum_boundary,
        )
    }
}
