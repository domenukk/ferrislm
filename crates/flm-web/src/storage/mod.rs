//! Dedicated Inference/Storage Web Worker `OpfsHandleMultiplexer` and `StreamingBundleIngestor` (`L103.H.4`, `L181.C`).
//!
//! In Chromium and `WebKit`, `FileSystemSyncAccessHandle` (`createSyncAccessHandle()`) enforces an
//! **exclusive lock per Web Worker** (throwing `InvalidStateError` if a second handle opens the
//! same OPFS file) and caps the total number of concurrently open descriptors per worker.
//!
//! [`OpfsHandleMultiplexer`] owns the Dedicated Worker's bounded LRU pool of
//! `FileSystemSyncAccessHandle`s, opens each active file at most once while resident, enforces
//! platform handle budgets via deterministic least-recently-used eviction, closes staging handles
//! cleanly before atomic rename/delete commits, and interleaves `256 KiB` background download/ingest
//! write quanta with high-priority (`P0`) `8 KiB` decode/source reads.

mod budget;
mod lifecycle;
mod quanta_io;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

pub use budget::{
    CHROMIUM_OPFS_HANDLE_BUDGET, DEFAULT_OPFS_HANDLE_BUDGET, MIN_OPFS_HANDLE_BUDGET,
    MOBILE_OPFS_HANDLE_BUDGET, SAFARI_OPFS_HANDLE_BUDGET, classify_opfs_handle_budget,
    detect_platform_opfs_handle_budget,
};
pub use lifecycle::{StreamingBundleIngestor, shared_worker_opfs_multiplexer};
pub(crate) use lifecycle::{close_unlocked_worker_handles, close_worker_handles_for_model};

use crate::{
    error::{Result, WebError},
    opfs_handle::{OpfsSyncHandle, open_opfs_file_sync},
};

/// Chunk alignment boundary (`8192` bytes = `8 KiB`) at which `P0` (`CriticalRepair`) reads preempt `P1` streams (`L103.H.4`).
pub const OPFS_READ_CHUNK_ALIGNMENT_BYTES: usize = 8192;

/// Write quantum (`256 KiB` = `262,144` bytes) for `StreamingBundleIngestor` (`P1`) and background download writers (`L103.H.4`).
pub const OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES: usize = 256 * 1024;

/// Canonical alias for the `256 KiB` (`262,144` bytes) `P1` write quantum (`L103.H.4`).
pub const OPFS_WRITE_QUANTUM_BYTES: usize = OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES;

/// Layer strip size (`16 MiB` = `16,777,216` bytes) flushed by [`StreamingBundleIngestor`] (`L103.H.4`).
pub const OPFS_INGEST_STRIP_BYTES: usize = 16 * 1024 * 1024;

/// Canonical OPFS filename for packed expert bundles (`L103.H.4`).
pub const EXPERT_BUNDLE_PACKED_FILENAME: &str = "model.safetensors";

pub(super) fn format_scoped_model_prefix(model_name: &str) -> Option<String> {
    let prefix = crate::verified_dir::sanitize_directory_prefix(model_name);
    if prefix.is_empty() {
        None
    } else {
        Some(format!("{prefix}{}", crate::hf_hub::OPFS_PATH_SEPARATOR))
    }
}

/// Priority class for multiplexed `FileSystemSyncAccessHandle` I/O inside the Storage Web Worker (`L103.H.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpfsIoPriority {
    /// `P0` synchronous decode miss / critical expert or shard read (highest priority).
    CriticalRepair = 0,
    /// `P1` speculative lookahead expert prefetch read or `StreamingBundleIngestor` `256 KiB` write quantum.
    BackgroundPrefetch = 1,
    /// `P2` background HF Hub shard download write (`256 KiB` write quanta).
    BackgroundDownloadWrite = 2,
}

/// Telemetry counters for [`OpfsHandleMultiplexer`] (`L103.H.4`, `L181.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct OpfsMultiplexerStats {
    /// Total `P0` (`CriticalRepair`) read operations completed.
    pub p0_critical_reads: u64,
    /// Total `P1` (`BackgroundPrefetch`) read/ingest operations completed.
    pub p1_prefetch_reads: u64,
    /// Total `P2` (`BackgroundDownloadWrite`) write operations completed.
    pub p2_download_writes: u64,
    /// Number of times a `P0` (`CriticalRepair`) read preempted an in-flight `P1`/`P2` stream.
    pub p0_preemptions_triggered: u64,
    /// Number of chunk/quantum boundaries where a `P1` stream yielded the handle.
    pub p1_yield_boundaries: u64,
    /// Number of `256 KiB` write quanta committed by `StreamingBundleIngestor` / download writers.
    pub p2_write_quanta_committed: u64,
    /// Number of currently held exclusive file locks across the multiplexer.
    pub active_locks_count: usize,
    /// Number of currently open cached handles retained in the multiplexer.
    pub cached_handles_count: usize,
    /// Configured concurrent open-handle budget for this multiplexer.
    pub handle_budget: usize,
    /// Total deterministic LRU handle evictions performed to stay within `handle_budget`.
    pub lru_evictions: u64,
    /// Total number of `FileSystemSyncAccessHandle` (`createSyncAccessHandle()`) instances opened across the multiplexer.
    pub create_sync_access_handle_count: usize,
    /// Maximum number of `256 KiB` `P1` write quanta that executed after a `P0` repair read was queued before `P0` ran (`<= 1`).
    pub max_p1_quanta_before_p0_execution: usize,
}

type P0RepairTask = Box<dyn FnOnce() -> Result<()> + Send>;

#[derive(Default)]
pub(super) struct MultiplexerInner {
    pub(super) cached_handles: BTreeMap<String, Arc<OpfsSyncHandle>>,
    pub(super) last_used_tick: BTreeMap<String, u64>,
    pub(super) access_clock: u64,
    pub(super) active_file_locks: BTreeSet<String>,
    pub(super) pinned_files: BTreeSet<String>,
    pub(super) handle_open_counts: BTreeMap<String, usize>,
    pub(super) p0_repair_queue: VecDeque<P0RepairTask>,
}

impl MultiplexerInner {
    fn touch(&mut self, file_name: &str) {
        self.access_clock = self.access_clock.saturating_add(1);
        let tick = self.access_clock;
        if let Some(slot) = self.last_used_tick.get_mut(file_name) {
            *slot = tick;
        } else {
            self.last_used_tick.insert(file_name.to_owned(), tick);
        }
    }

    fn select_lru_eviction_victim(&self, exclude: Option<&str>) -> Option<String> {
        self.cached_handles
            .keys()
            .filter(|key| {
                exclude != Some(key.as_str())
                    && !self.active_file_locks.contains(*key)
                    && !self.pinned_files.contains(*key)
                    && !is_worker_rc_handle_borrowed(key)
            })
            .min_by(|a, b| {
                let tick_a = match self.last_used_tick.get(*a) {
                    Some(&val) => val,
                    None => 0,
                };
                let tick_b = match self.last_used_tick.get(*b) {
                    Some(&val) => val,
                    None => 0,
                };
                tick_a.cmp(&tick_b).then_with(|| a.cmp(b))
            })
            .cloned()
    }
}

impl core::fmt::Debug for MultiplexerInner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MultiplexerInner")
            .field("cached_handles_len", &self.cached_handles.len())
            .field("active_file_locks", &self.active_file_locks)
            .field("pinned_files_len", &self.pinned_files.len())
            .field("handle_open_counts", &self.handle_open_counts)
            .field("p0_repair_queue_len", &self.p0_repair_queue.len())
            .finish_non_exhaustive()
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    pub(super) static WORKER_RC_HANDLES: RefCell<BTreeMap<String, Rc<RefCell<OpfsSyncHandle>>>> =
        const { RefCell::new(BTreeMap::new()) };
}

fn is_worker_rc_handle_borrowed(file_name: &str) -> bool {
    WORKER_RC_HANDLES.with(|cell| match cell.try_borrow() {
        Ok(map) => map
            .get(file_name)
            .is_some_and(|rc| match rc.try_borrow_mut() {
                Ok(_unused_guard) => false,
                Err(_already_borrowed) => true,
            }),
        Err(_borrowed) => true,
    })
}

fn close_removed_worker_rc_and_arc(file_name: &str, cached: &OpfsSyncHandle) {
    WORKER_RC_HANDLES.with(|cell| match cell.try_borrow_mut() {
        Ok(mut map) => {
            if let Some(rc) = map.remove(file_name) {
                match rc.try_borrow_mut() {
                    Ok(handle) => handle.close(),
                    Err(err) => tracing::debug!(
                        file = %file_name,
                        error = %err,
                        "Skipped closing borrowed worker OPFS handle during LRU eviction"
                    ),
                }
            }
        }
        Err(err) => tracing::debug!(
            file = %file_name,
            error = %err,
            "Skipped removing worker OPFS handle map entry while map borrowed"
        ),
    });
    cached.close();
}

/// RAII lease guard for an exclusive `OpfsSyncHandle` acquired through [`OpfsHandleMultiplexer`] (`L103.H.4`).
///
/// Releases the exclusive file lock in `Drop` so `FileSystemSyncAccessHandle` is never leaked.
#[derive(Debug)]
pub struct OpfsScopedHandleGuard<'a> {
    multiplexer: &'a OpfsHandleMultiplexer,
    file_name: String,
    priority: OpfsIoPriority,
    handle: Arc<OpfsSyncHandle>,
}

impl OpfsScopedHandleGuard<'_> {
    /// File name protected by this exclusive handle guard.
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Priority class under which this handle guard was acquired.
    #[must_use]
    pub const fn priority(&self) -> OpfsIoPriority {
        self.priority
    }

    /// Read bytes at `offset` into `out` using the underlying `OpfsSyncHandle`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if reading fails.
    pub fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<usize> {
        self.handle.read_at(offset, out)
    }

    /// Write bytes at `offset` from `data` using the underlying `OpfsSyncHandle`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if writing fails.
    pub fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize> {
        self.handle.write_at(offset, data)
    }

    /// Query the current byte length of the underlying `OpfsSyncHandle` (`L152.E.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if size retrieval fails.
    pub fn get_size(&self) -> Result<u64> {
        self.handle.get_size()
    }

    /// Truncate or resize the underlying `OpfsSyncHandle` to `size` bytes (`L152.E.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if truncation fails.
    pub fn truncate(&self, size: u64) -> Result<()> {
        self.handle.truncate(size)
    }

    /// Flush pending writes on the underlying `OpfsSyncHandle` (`L152.E.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if flushing fails.
    pub fn flush(&self) -> Result<()> {
        self.handle.flush()
    }
}

impl Drop for OpfsScopedHandleGuard<'_> {
    fn drop(&mut self) {
        self.multiplexer.release_file_lock(&self.file_name);
    }
}

/// RAII guard that removes a newly placed LRU pin from [`OpfsHandleMultiplexer`] on drop (`L181.C`).
///
/// If `file_name` was already pinned before this guard was created, dropping the nested guard
/// leaves the outer pin intact so nested sidecar helpers never prematurely unpin an active `.part`
/// or shard file.
#[derive(Debug)]
pub(crate) struct OpfsPinGuard<'a> {
    multiplexer: &'a OpfsHandleMultiplexer,
    file_name: String,
    newly_pinned: bool,
}

impl Drop for OpfsPinGuard<'_> {
    fn drop(&mut self) {
        if self.newly_pinned {
            self.multiplexer.unpin_file(&self.file_name);
        }
    }
}

/// RAII guard registering a caller-owned [`OpfsSyncHandle`] in [`OpfsHandleMultiplexer`] under a
/// synthetic pinned key for the duration of a streaming download, detaching it on drop without
/// closing the caller's handle (`L181.C`).
#[derive(Debug)]
pub(crate) struct OpfsBorrowedHandleGuard<'a> {
    multiplexer: &'a OpfsHandleMultiplexer,
    file_name: String,
}

impl OpfsBorrowedHandleGuard<'_> {
    #[must_use]
    pub(crate) fn file_name(&self) -> &str {
        &self.file_name
    }
}

impl Drop for OpfsBorrowedHandleGuard<'_> {
    fn drop(&mut self) {
        self.multiplexer.detach_borrowed_handle(&self.file_name);
    }
}

/// Single-Worker Exclusive `FileSystemSyncAccessHandle` Priority & LRU Multiplexer (`L103.H.4`, `L181.C`).
#[derive(Debug)]
pub struct OpfsHandleMultiplexer {
    pub(super) inner: Mutex<MultiplexerInner>,
    handle_budget: usize,
    pending_p0_waiters: AtomicUsize,
    p0_critical_reads: AtomicU64,
    p1_prefetch_reads: AtomicU64,
    p2_download_writes: AtomicU64,
    p0_preemptions_triggered: AtomicU64,
    p1_yield_boundaries: AtomicU64,
    p2_write_quanta_committed: AtomicU64,
    lru_evictions: AtomicU64,
    create_sync_access_handle_total: AtomicUsize,
    max_p1_quanta_before_p0: AtomicUsize,
}

impl Default for OpfsHandleMultiplexer {
    fn default() -> Self {
        Self::with_handle_budget(DEFAULT_OPFS_HANDLE_BUDGET)
    }
}

impl OpfsHandleMultiplexer {
    /// Construct a new `OpfsHandleMultiplexer` with [`DEFAULT_OPFS_HANDLE_BUDGET`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a new `OpfsHandleMultiplexer` with an explicit concurrent open-handle budget
    /// (clamped to at least [`MIN_OPFS_HANDLE_BUDGET`]; `L181.C`).
    #[must_use]
    pub fn with_handle_budget(handle_budget: usize) -> Self {
        let clamped_budget = handle_budget.max(MIN_OPFS_HANDLE_BUDGET);
        Self {
            inner: Mutex::new(MultiplexerInner::default()),
            handle_budget: clamped_budget,
            pending_p0_waiters: AtomicUsize::new(0),
            p0_critical_reads: AtomicU64::new(0),
            p1_prefetch_reads: AtomicU64::new(0),
            p2_download_writes: AtomicU64::new(0),
            p0_preemptions_triggered: AtomicU64::new(0),
            p1_yield_boundaries: AtomicU64::new(0),
            p2_write_quanta_committed: AtomicU64::new(0),
            lru_evictions: AtomicU64::new(0),
            create_sync_access_handle_total: AtomicUsize::new(0),
            max_p1_quanta_before_p0: AtomicUsize::new(0),
        }
    }

    /// Construct a new `OpfsHandleMultiplexer` sized to [`detect_platform_opfs_handle_budget`].
    #[must_use]
    pub fn for_current_platform() -> Self {
        Self::with_handle_budget(detect_platform_opfs_handle_budget())
    }

    /// Maximum number of concurrently cached unlocked OPFS handles permitted before LRU eviction.
    #[must_use]
    pub const fn handle_budget(&self) -> usize {
        self.handle_budget
    }

    fn insert_pin_entry(&self, file_name: &str) -> bool {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let inserted = guard.pinned_files.insert(file_name.to_owned());
        if guard.cached_handles.contains_key(file_name) {
            guard.touch(file_name);
        }
        inserted
    }

    /// Pin `file_name` against LRU eviction during a bounded multi-shard or `.part` download window.
    pub fn pin_file(&self, file_name: &str) {
        let inserted = self.insert_pin_entry(file_name);
        tracing::trace!(file = %file_name, inserted, "Pinned OPFS file against LRU eviction");
    }

    /// Pin `file_name` against LRU eviction with an RAII guard that unpins on drop (`L181.C`).
    #[must_use]
    pub(crate) fn pin_file_scoped(&self, file_name: &str) -> OpfsPinGuard<'_> {
        let newly_pinned = self.insert_pin_entry(file_name);
        OpfsPinGuard {
            multiplexer: self,
            file_name: file_name.to_owned(),
            newly_pinned,
        }
    }

    /// Temporarily attach and pin a caller-owned `handle` so `write_download_quanta` can stream to it
    /// without evicting the active descriptor during sidecar I/O or closing it on return (`L181.C`).
    #[must_use]
    pub(crate) fn register_borrowed_handle_scoped(
        &self,
        file_name: String,
        handle: &OpfsSyncHandle,
    ) -> OpfsBorrowedHandleGuard<'_> {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .cached_handles
                .insert(file_name.clone(), Arc::new(handle.clone()));
            guard.pinned_files.insert(file_name.clone());
            guard.touch(&file_name);
        }
        WORKER_RC_HANDLES.with(|cell| {
            cell.borrow_mut()
                .insert(file_name.clone(), Rc::new(RefCell::new(handle.clone())));
        });
        OpfsBorrowedHandleGuard {
            multiplexer: self,
            file_name,
        }
    }

    fn detach_borrowed_handle(&self, file_name: &str) {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.active_file_locks.remove(file_name);
            guard.pinned_files.remove(file_name);
            guard.last_used_tick.remove(file_name);
            guard.cached_handles.remove(file_name);
        }
        let removed_rc = WORKER_RC_HANDLES.with(|cell| match cell.try_borrow_mut() {
            Ok(mut map) => map.remove(file_name),
            Err(err) => {
                tracing::debug!(
                    file = %file_name,
                    error = %err,
                    "Skipped detaching borrowed worker OPFS handle while map borrowed"
                );
                None
            }
        });
        drop(removed_rc);
    }

    /// Remove an LRU pin previously placed on `file_name`.
    pub fn unpin_file(&self, file_name: &str) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.pinned_files.remove(file_name);
    }

    pub(super) fn is_file_pinned(&self, file_name: &str) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.pinned_files.contains(file_name),
            Err(poisoned) => poisoned.into_inner().pinned_files.contains(file_name),
        }
    }

    pub(super) fn lookup_and_touch_cached(
        &self,
        file_name: &str,
    ) -> Result<Option<Arc<OpfsSyncHandle>>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|err| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {err}")))?;
        if let Some(existing) = guard.cached_handles.get(file_name)
            && !existing.is_closed()
        {
            let arc = Arc::clone(existing);
            guard.touch(file_name);
            return Ok(Some(arc));
        }
        guard.cached_handles.remove(file_name);
        guard.last_used_tick.remove(file_name);
        drop(guard);
        Ok(None)
    }

    /// Deterministically evict and close least-recently-used unlocked, unpinned handles until the
    /// cached handle count is at most `self.handle_budget()`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the multiplexer mutex is poisoned.
    pub fn evict_lru_to_budget(&self) -> Result<usize> {
        self.evict_lru_down_to(self.handle_budget, None)
    }

    pub(super) fn evict_lru_down_to(
        &self,
        max_remaining: usize,
        exclude: Option<&str>,
    ) -> Result<usize> {
        let mut victims: Vec<(String, Arc<OpfsSyncHandle>)> = Vec::new();
        {
            let mut guard = self.inner.lock().map_err(|err| {
                WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {err}"))
            })?;
            let closed_keys: Vec<String> = guard
                .cached_handles
                .iter()
                .filter(|(_, h)| h.is_closed())
                .map(|(k, _)| k.clone())
                .collect();
            for closed_key in closed_keys {
                guard.cached_handles.remove(&closed_key);
                guard.last_used_tick.remove(&closed_key);
            }
            while guard.cached_handles.len() > max_remaining {
                let Some(victim_key) = guard.select_lru_eviction_victim(exclude) else {
                    break;
                };
                if let Some(victim_arc) = guard.cached_handles.remove(&victim_key) {
                    guard.last_used_tick.remove(&victim_key);
                    victims.push((victim_key, victim_arc));
                }
            }
            drop(guard);
        }
        let count = victims.len();
        for (file_name, victim_arc) in victims {
            close_removed_worker_rc_and_arc(&file_name, &victim_arc);
            self.lru_evictions.fetch_add(1, Ordering::AcqRel);
        }
        Ok(count)
    }

    /// Pre-register an already-opened [`OpfsSyncHandle`] for `file_name` in both this multiplexer's
    /// LRU cache and the worker-local `Rc<RefCell<OpfsSyncHandle>>` table (`L177.B.2`, `L181.C`).
    pub fn register_sync_handle(&self, file_name: &str, handle: OpfsSyncHandle) {
        let arc = self.register_sync_handle_returning_arc(file_name, handle);
        debug_assert!(!arc.is_closed(), "registered handle remains open");
    }

    pub(super) fn register_sync_handle_returning_arc(
        &self,
        file_name: &str,
        handle: OpfsSyncHandle,
    ) -> Arc<OpfsSyncHandle> {
        if let Err(err) =
            self.evict_lru_down_to(self.handle_budget.saturating_sub(1), Some(file_name))
        {
            tracing::warn!(file = %file_name, error = %err, "Failed evicting LRU handles before register_sync_handle");
        }
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(file = %file_name, "OpfsHandleMultiplexer lock poisoned in register_sync_handle; recovering");
                poisoned.into_inner()
            }
        };
        let new_arc = Arc::new(handle.clone());
        let prev_cached = guard
            .cached_handles
            .insert(file_name.to_owned(), Arc::clone(&new_arc));
        guard.touch(file_name);
        let count = guard
            .handle_open_counts
            .entry(file_name.to_owned())
            .or_insert(0);
        *count = count.saturating_add(1);
        self.create_sync_access_handle_total
            .fetch_add(1, Ordering::AcqRel);
        drop(guard);

        let prev_rc = WORKER_RC_HANDLES.with(|cell| {
            cell.borrow_mut()
                .insert(file_name.to_owned(), Rc::new(RefCell::new(handle)))
        });
        if let Some(old_rc) = prev_rc {
            match old_rc.try_borrow_mut() {
                Ok(old_h) => old_h.close(),
                Err(err) => {
                    tracing::debug!(file = %file_name, error = %err, "Displaced worker OPFS handle was borrowed during register_sync_handle");
                }
            }
        }
        if let Some(old_arc) = prev_cached
            && !old_arc.is_closed()
        {
            old_arc.close();
        }
        new_arc
    }

    /// Deterministically close and evict the cached [`OpfsSyncHandle`] for `file_name` (`L177.B.2`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if `file_name` currently holds an active exclusive guard or borrow.
    pub fn close_file(&self, file_name: &str) -> Result<()> {
        let cached_opt = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
            if guard.active_file_locks.contains(file_name) {
                return Err(WebError::Opfs(format!(
                    "InvalidStateError: cannot close OPFS handle for '{file_name}' while locked"
                )));
            }
            guard.pinned_files.remove(file_name);
            guard.last_used_tick.remove(file_name);
            guard.cached_handles.remove(file_name)
        };
        let worker_rc_opt = WORKER_RC_HANDLES.with(|cell| cell.borrow_mut().remove(file_name));
        if let Some(rc) = worker_rc_opt {
            let borrowed = rc.try_borrow_mut().map_err(|e| {
                WebError::Opfs(format!(
                    "Cannot close borrowed worker OpfsSyncHandle for '{file_name}': {e}"
                ))
            })?;
            borrowed.close();
        }
        if let Some(cached) = cached_opt {
            cached.close();
        }
        Ok(())
    }

    /// Deterministically close all currently unlocked, unborrowed handles in this multiplexer.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the multiplexer mutex is poisoned.
    pub fn close_unlocked_files(&self) -> Result<usize> {
        let unlocked: Vec<(String, Arc<OpfsSyncHandle>)> = {
            let mut guard = self.inner.lock().map_err(|err| {
                WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {err}"))
            })?;
            let keys: Vec<String> = guard
                .cached_handles
                .keys()
                .filter(|key| {
                    !is_persistent_worker_store_key(key)
                        && !guard.active_file_locks.contains(*key)
                        && !is_worker_rc_handle_borrowed(key)
                })
                .cloned()
                .collect();
            let mut removed = Vec::with_capacity(keys.len());
            for key in keys {
                guard.pinned_files.remove(&key);
                guard.last_used_tick.remove(&key);
                if let Some(arc) = guard.cached_handles.remove(&key) {
                    removed.push((key, arc));
                }
            }
            removed
        };
        let count = unlocked.len();
        for (file_name, arc) in unlocked {
            close_removed_worker_rc_and_arc(&file_name, &arc);
        }
        Ok(count)
    }

    /// Deterministically close and evict all cached [`OpfsSyncHandle`] entries in this multiplexer (`L177.B.2`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any file has an active exclusive guard or borrow conflict.
    pub fn close_all(&self) -> Result<()> {
        let drained: Vec<(String, Arc<OpfsSyncHandle>)> = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
            if let Some(locked_name) = guard.active_file_locks.iter().next() {
                return Err(WebError::Opfs(format!(
                    "InvalidStateError: cannot close_all while OPFS handle '{locked_name}' is locked"
                )));
            }
            guard.pinned_files.clear();
            guard.last_used_tick.clear();
            std::mem::take(&mut guard.cached_handles)
                .into_iter()
                .collect()
        };
        let mut first_err: Option<WebError> = None;
        for (file_name, cached) in drained {
            let worker_rc_opt = WORKER_RC_HANDLES.with(|cell| cell.borrow_mut().remove(&file_name));
            if let Some(rc) = worker_rc_opt {
                match rc.try_borrow_mut() {
                    Ok(borrowed) => borrowed.close(),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(WebError::Opfs(format!(
                                "Cannot close borrowed worker OpfsSyncHandle for '{file_name}': {err}"
                            )));
                        }
                    }
                }
            }
            cached.close();
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Deterministically close and evict cached [`OpfsSyncHandle`] entries matching `predicate`,
    /// keeping non-matching long-lived handles (such as `chat/conversations_state.json` and
    /// `config/agent.toml`) open and undisturbed.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any matching file currently holds an active guard or borrow.
    pub fn close_files_matching<F>(&self, mut predicate: F) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        let (drained, locked_err): (Vec<(String, Arc<OpfsSyncHandle>)>, Option<WebError>) = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
            let mut first_locked: Option<String> = None;
            let mut unlockable_keys: Vec<String> = Vec::new();
            for key in guard.cached_handles.keys() {
                if predicate(key) {
                    if guard.active_file_locks.contains(key) {
                        if first_locked.is_none() {
                            first_locked = Some(key.clone());
                        }
                    } else {
                        unlockable_keys.push(key.clone());
                    }
                }
            }
            if first_locked.is_none() {
                first_locked = guard
                    .active_file_locks
                    .iter()
                    .find(|k| predicate(k))
                    .cloned();
            }
            let mut removed = Vec::with_capacity(unlockable_keys.len());
            for key in unlockable_keys {
                guard.pinned_files.remove(&key);
                guard.last_used_tick.remove(&key);
                if let Some(handle) = guard.cached_handles.remove(&key) {
                    removed.push((key, handle));
                }
            }
            let err_opt = first_locked.map(|locked_name| {
                WebError::Opfs(format!(
                    "InvalidStateError: cannot close matching OPFS handle '{locked_name}' while locked"
                ))
            });
            (removed, err_opt)
        };
        let mut closed_count = 0usize;
        let mut first_err: Option<WebError> = locked_err;
        for (file_name, cached) in drained {
            let worker_rc_opt = WORKER_RC_HANDLES.with(|cell| cell.borrow_mut().remove(&file_name));
            if let Some(rc) = worker_rc_opt {
                match rc.try_borrow_mut() {
                    Ok(borrowed) => borrowed.close(),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(WebError::Opfs(format!(
                                "Cannot close borrowed worker OpfsSyncHandle for '{file_name}': {err}"
                            )));
                        }
                    }
                }
            }
            cached.close();
            closed_count = closed_count.saturating_add(1);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(closed_count)
    }

    /// Returns `true` if `file_name` currently has an open cached handle in this multiplexer (`L177.B.2`).
    #[must_use]
    pub fn has_cached_handle(&self, file_name: &str) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard
                .cached_handles
                .get(file_name)
                .is_some_and(|h| !h.is_closed()),
            Err(err) => {
                tracing::warn!(%err, "Failed to lock OpfsHandleMultiplexer in has_cached_handle");
                false
            }
        }
    }

    fn open_or_reuse_worker_handle(file_name: &str) -> Result<(Rc<RefCell<OpfsSyncHandle>>, bool)> {
        WORKER_RC_HANDLES.with(|cell| {
            let mut map = cell.borrow_mut();
            if let Some(existing) = map.get(file_name)
                && existing.try_borrow().is_ok_and(|h| !h.is_closed())
            {
                return Ok((Rc::clone(existing), false));
            }
            let opened = open_opfs_file_sync(file_name, true)?;
            let rc = Rc::new(RefCell::new(opened));
            map.insert(file_name.to_owned(), Rc::clone(&rc));
            Ok((rc, true))
        })
    }

    /// Return the single worker-local `Rc<RefCell<OpfsSyncHandle>>` for `file_name`, opening it at most once (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if opening the underlying `OpfsSyncHandle` fails.
    pub fn single_worker_rc_handle(&self, file_name: &str) -> Result<Rc<RefCell<OpfsSyncHandle>>> {
        if let Some(existing_arc) = self.lookup_and_touch_cached(file_name)? {
            let shared_clone = (*existing_arc).clone();
            return WORKER_RC_HANDLES.with(|cell| {
                let mut map = cell.borrow_mut();
                if let Some(existing_rc) = map.get(file_name)
                    && existing_rc.try_borrow().is_ok_and(|h| !h.is_closed())
                {
                    return Ok(Rc::clone(existing_rc));
                }
                let rc = Rc::new(RefCell::new(shared_clone));
                map.insert(file_name.to_owned(), Rc::clone(&rc));
                Ok(rc)
            });
        }
        let evicted =
            self.evict_lru_down_to(self.handle_budget.saturating_sub(1), Some(file_name))?;
        if evicted > 0 {
            tracing::trace!(file = %file_name, evicted, "Evicted LRU handle before single_worker_rc_handle");
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
        let (rc, newly_created) = Self::open_or_reuse_worker_handle(file_name)?;
        let shared_arc = Arc::new(rc.borrow().clone());
        guard
            .cached_handles
            .insert(file_name.to_owned(), shared_arc);
        guard.touch(file_name);
        if newly_created || !guard.handle_open_counts.contains_key(file_name) {
            let count = guard
                .handle_open_counts
                .entry(file_name.to_owned())
                .or_insert(0);
            *count = count.saturating_add(1);
            self.create_sync_access_handle_total
                .fetch_add(1, Ordering::AcqRel);
        }
        drop(guard);
        Ok(rc)
    }

    /// Total number of `FileSystemSyncAccessHandle` instances opened by this multiplexer (`L103.H.4`).
    #[must_use]
    pub fn create_sync_access_handle_count(&self) -> usize {
        self.create_sync_access_handle_total.load(Ordering::Acquire)
    }

    /// Number of `FileSystemSyncAccessHandle` instances opened for `file_name` (`L103.H.4`).
    #[must_use]
    pub fn create_sync_access_handle_count_for_path(&self, file_name: &str) -> usize {
        match self.inner.lock() {
            Ok(guard) => match guard.handle_open_counts.get(file_name) {
                Some(&val) => val,
                None => 0,
            },
            Err(err) => {
                tracing::warn!(%err, "Failed to lock OpfsHandleMultiplexer in create_sync_access_handle_count_for_path");
                0
            }
        }
    }

    /// Enqueue a high-priority (`P0`) decode repair read closure to preempt any in-flight `P1`
    /// strip flush after at most `1` `256 KiB` write quantum (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the multiplexer mutex is poisoned or immediate `P0` execution fails.
    pub fn enqueue_p0_repair_read<F>(&self, task: F) -> Result<()>
    where
        F: FnOnce() -> Result<()> + Send + 'static,
    {
        self.signal_critical_repair_waiter();
        let can_drain_immediately = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
            guard.p0_repair_queue.push_back(Box::new(task));
            guard.active_file_locks.is_empty()
        };
        if can_drain_immediately {
            self.p0_preemptions_triggered
                .fetch_add(1, Ordering::Release);
            let prev_max = self.max_p1_quanta_before_p0.fetch_max(1, Ordering::AcqRel);
            let drained = self.drain_p0_repair_queue()?;
            tracing::trace!(prev_max, drained, "Immediately drained P0 repair queue");
        }
        Ok(())
    }

    /// Drain and execute all queued `P0` (`CriticalRepair`) decode repair reads immediately (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any `P0` repair read fails.
    pub fn drain_p0_repair_queue(&self) -> Result<usize> {
        let mut executed = 0usize;
        loop {
            let next_task = {
                let mut guard = self.inner.lock().map_err(|e| {
                    WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}"))
                })?;
                guard.p0_repair_queue.pop_front()
            };
            let Some(task) = next_task else {
                break;
            };
            let res = task();
            self.clear_critical_repair_waiter();
            res?;
            executed = executed.saturating_add(1);
        }
        Ok(executed)
    }

    /// Perform a `P0` (`CriticalRepair`) read at `offset` into `out` reusing the single shared `OpfsSyncHandle` (`L103.H.4`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if reading fails.
    pub fn read_p0_repair_shared(
        &self,
        file_name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<usize> {
        let rc_handle = self.single_worker_rc_handle(file_name)?;
        let n = rc_handle
            .try_borrow()
            .map_err(|e| {
                WebError::Opfs(format!(
                    "Single-worker OpfsSyncHandle RefCell borrow conflict on '{file_name}': {e}"
                ))
            })?
            .read_at(offset, out)?;
        self.p0_critical_reads.fetch_add(1, Ordering::Release);
        Ok(n)
    }

    /// Acquire an exclusive [`OpfsScopedHandleGuard`] for `file_name` under `priority`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the file is already exclusively locked (`InvalidStateError` prevention)
    /// or if opening the underlying `OpfsSyncHandle` fails.
    pub fn acquire_handle(
        &self,
        file_name: &str,
        priority: OpfsIoPriority,
    ) -> Result<OpfsScopedHandleGuard<'_>> {
        let needs_eviction = {
            let guard = self
                .inner
                .lock()
                .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
            if guard.active_file_locks.contains(file_name) {
                return Err(WebError::Opfs(format!(
                    "InvalidStateError: FileSystemSyncAccessHandle for '{file_name}' is already locked"
                )));
            }
            guard
                .cached_handles
                .get(file_name)
                .is_none_or(|h| h.is_closed())
                && guard.cached_handles.len() >= self.handle_budget
        };
        if needs_eviction {
            let evicted =
                self.evict_lru_down_to(self.handle_budget.saturating_sub(1), Some(file_name))?;
            tracing::trace!(file = %file_name, evicted, "Evicted LRU handle before acquire_handle");
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|e| WebError::Opfs(format!("OpfsHandleMultiplexer lock poisoned: {e}")))?;
        if guard.active_file_locks.contains(file_name) {
            return Err(WebError::Opfs(format!(
                "InvalidStateError: FileSystemSyncAccessHandle for '{file_name}' is already locked"
            )));
        }
        let handle = if let Some(existing) = guard.cached_handles.get(file_name)
            && !existing.is_closed()
        {
            let arc = Arc::clone(existing);
            guard.touch(file_name);
            arc
        } else {
            let (rc, newly_created) = Self::open_or_reuse_worker_handle(file_name)?;
            let opened = Arc::new(rc.borrow().clone());
            guard
                .cached_handles
                .insert(file_name.to_owned(), Arc::clone(&opened));
            guard.touch(file_name);
            if newly_created || !guard.handle_open_counts.contains_key(file_name) {
                let count = guard
                    .handle_open_counts
                    .entry(file_name.to_owned())
                    .or_insert(0);
                *count = count.saturating_add(1);
                self.create_sync_access_handle_total
                    .fetch_add(1, Ordering::AcqRel);
            }
            opened
        };
        guard.active_file_locks.insert(file_name.to_owned());
        drop(guard);

        Ok(OpfsScopedHandleGuard {
            multiplexer: self,
            file_name: file_name.to_owned(),
            priority,
            handle,
        })
    }

    fn release_file_lock(&self, file_name: &str) {
        match self.inner.lock() {
            Ok(mut guard) => {
                let removed = guard.active_file_locks.remove(file_name);
                if !removed {
                    tracing::debug!(file = %file_name, "Attempted to release unlocked OPFS handle");
                }
            }
            Err(err) => {
                tracing::warn!(%err, file = %file_name, "Failed to lock OpfsHandleMultiplexer during Drop release");
            }
        }
    }

    /// Whether `file_name` currently has an active [`OpfsScopedHandleGuard`] lease.
    #[must_use]
    pub fn is_file_locked(&self, file_name: &str) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.active_file_locks.contains(file_name),
            Err(err) => {
                tracing::warn!(%err, "Failed to lock OpfsHandleMultiplexer in is_file_locked");
                false
            }
        }
    }
}

impl Drop for OpfsHandleMultiplexer {
    fn drop(&mut self) {
        let owned_handles: Vec<(String, Arc<OpfsSyncHandle>)> = match self.inner.get_mut() {
            Ok(inner) => std::mem::take(&mut inner.cached_handles)
                .into_iter()
                .collect(),
            Err(poisoned) => {
                tracing::debug!("OpfsHandleMultiplexer mutex poisoned in Drop; recovering handles");
                std::mem::take(&mut poisoned.into_inner().cached_handles)
                    .into_iter()
                    .collect()
            }
        };
        for (file_name, cached) in owned_handles {
            match WORKER_RC_HANDLES.try_with(|cell| match cell.try_borrow_mut() {
                Ok(mut map) => {
                    if let Some(rc) = map.remove(&file_name) {
                        match rc.try_borrow_mut() {
                            Ok(h) => h.close(),
                            Err(err) => tracing::debug!(
                                file = %file_name,
                                error = %err,
                                "Worker OPFS handle was borrowed during OpfsHandleMultiplexer Drop"
                            ),
                        }
                    }
                }
                Err(err) => tracing::debug!(
                    file = %file_name,
                    error = %err,
                    "WORKER_RC_HANDLES map was borrowed during OpfsHandleMultiplexer Drop"
                ),
            }) {
                Ok(()) => {}
                Err(err) => tracing::debug!(
                    file = %file_name,
                    error = %err,
                    "WORKER_RC_HANDLES thread-local unavailable during OpfsHandleMultiplexer Drop"
                ),
            }
            cached.close();
        }
    }
}

/// Returns `true` when `key` is a long-lived worker store (`chat/` or `config/`) that must remain
/// open across model load/unload cycles.
#[must_use]
pub(crate) fn is_persistent_worker_store_key(key: &str) -> bool {
    key.starts_with("chat/") || key.starts_with("config/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clear_critical_repair_waiter_saturates_at_zero() {
        let mux = OpfsHandleMultiplexer::new();
        assert_eq!(mux.pending_critical_repairs(), 0);
        mux.clear_critical_repair_waiter();
        assert_eq!(mux.pending_critical_repairs(), 0);
        mux.signal_critical_repair_waiter();
        assert_eq!(mux.pending_critical_repairs(), 1);
        mux.clear_critical_repair_waiter();
        assert_eq!(mux.pending_critical_repairs(), 0);
        mux.clear_critical_repair_waiter();
        assert_eq!(mux.pending_critical_repairs(), 0);
    }

    #[test]
    fn test_platform_handle_budget_classification() {
        assert_eq!(
            classify_opfs_handle_budget(None, None),
            DEFAULT_OPFS_HANDLE_BUDGET
        );
        assert_eq!(
            classify_opfs_handle_budget(
                Some(
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 Version/17.4 Safari/605.1.15"
                ),
                None,
            ),
            SAFARI_OPFS_HANDLE_BUDGET
        );
        assert_eq!(
            classify_opfs_handle_budget(
                Some(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
                ),
                None,
            ),
            CHROMIUM_OPFS_HANDLE_BUDGET
        );
        assert_eq!(
            classify_opfs_handle_budget(
                Some("Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131.0 Mobile Safari/537.36"),
                None,
            ),
            MOBILE_OPFS_HANDLE_BUDGET
        );
        assert_eq!(
            classify_opfs_handle_budget(
                Some("Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0"),
                Some(2 * 1024 * 1024 * 1024),
            ),
            MOBILE_OPFS_HANDLE_BUDGET
        );
    }

    #[test]
    fn test_format_scoped_model_prefix_normalizes_quant_suffix() {
        assert_eq!(
            format_scoped_model_prefix("org/repo:Q4_K_M").as_deref(),
            Some("org__repo__Q4_K_M__")
        );
        assert_eq!(
            format_scoped_model_prefix("org/repo").as_deref(),
            Some("org__repo__")
        );
        assert_eq!(format_scoped_model_prefix("  /  "), None);
    }
}
