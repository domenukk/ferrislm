#![forbid(unsafe_code)]
//! Per-thread C-ABI return buffer anchors and isolated VAD state stores (`L178.D.1`, `[S-04]`).
//!
//! Each C-ABI return buffer is stored as an immutable `Arc<[u8]>` in **both** the calling thread's
//! `thread_local!` anchor (`THREAD_LOCAL_BUFFERS`) and the bounded global tracking table.
//! `last_ptr()` reads directly from the calling thread's `thread_local!` anchor so cross-thread
//! `evict_lru_if_full` or `clear_all_thread_stores()` only decrements the `Arc` strong count
//! (`2 -> 1`), guaranteeing `ptr[0..len]` is immune to cross-thread heap UAF and 0-byte `.rodata`
//! out-of-bounds reads.

#[cfg(not(target_os = "android"))]
use std::cell::RefCell;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    thread::ThreadId,
};

const EMPTY_C_TEXT: &str = "";
const EMPTY_C_BYTES: &[u8] = &[];
const MAX_TRACKED_THREADS: usize = 64;
#[cfg(target_os = "android")]
const MAX_ANCHORED_CALLER_THREADS: usize = 128;
const DEFAULT_MAX_RETAINED_THREAD_BUFFER_BYTES: usize = 256 * 1024;
const BUFFER_SLOT_COUNT: usize = 8;
const STATE_BUNDLE_SLOT_INDEX: usize = 7;

const EMPTY_BUFFER_SLOTS: [Option<Arc<[u8]>>; BUFFER_SLOT_COUNT] =
    [None, None, None, None, None, None, None, None];

static NEXT_THREAD_STORE_ACCESS_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(not(target_os = "android"))]
struct ThreadStoreCleanupGuard {
    tid: ThreadId,
}

#[cfg(not(target_os = "android"))]
impl Drop for ThreadStoreCleanupGuard {
    fn drop(&mut self) {
        evict_thread_stores(self.tid);
    }
}

#[cfg(not(target_os = "android"))]
thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_LOCAL_BUFFERS: RefCell<[Option<Arc<[u8]>>; BUFFER_SLOT_COUNT]> =
        const { RefCell::new(EMPTY_BUFFER_SLOTS) };
    static THREAD_STORE_CLEANUP_GUARD: RefCell<Option<ThreadStoreCleanupGuard>> =
        const { RefCell::new(None) };
}

#[cfg(target_os = "android")]
static ANDROID_CALLER_ANCHORS: ThreadEntryMap<[Option<Arc<[u8]>>; BUFFER_SLOT_COUNT]> =
    OnceLock::new();

#[cfg(not(target_os = "android"))]
fn ensure_current_thread_cleanup_registered() -> ThreadId {
    let current = std::thread::current().id();
    if let Err(access_err) = THREAD_STORE_CLEANUP_GUARD.try_with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(ThreadStoreCleanupGuard { tid: current });
        }
    }) {
        tracing::trace!(
            target: crate::names::TARGET_FLM_FFI,
            error = %access_err,
            "TLS cleanup guard already tearing down on current thread"
        );
    }
    current
}

#[cfg(target_os = "android")]
fn ensure_current_thread_cleanup_registered() -> ThreadId {
    std::thread::current().id()
}

#[derive(Debug)]
struct TrackedThreadEntry<T> {
    value: T,
    access_seq: u64,
}

fn evict_lru_if_full_with_cap<T>(
    map: &mut HashMap<ThreadId, TrackedThreadEntry<T>>,
    keep_tid: ThreadId,
    max_entries: usize,
) {
    if map.len() < max_entries || map.contains_key(&keep_tid) {
        return;
    }
    let oldest_tid = map
        .iter()
        .filter(|(tid, _entry)| **tid != keep_tid)
        .min_by_key(|(_tid, entry)| entry.access_seq)
        .map(|(tid, _entry)| *tid);
    if let Some(victim) = oldest_tid {
        map.remove(&victim);
    }
}

fn evict_lru_if_full<T>(map: &mut HashMap<ThreadId, TrackedThreadEntry<T>>, keep_tid: ThreadId) {
    evict_lru_if_full_with_cap(map, keep_tid, MAX_TRACKED_THREADS);
}

/// Identifies a per-thread UTF-8 text buffer slot backing C-ABI `flm_ffi_last_*_ptr` entrypoints (`L178.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum FfiThreadTextSlot {
    DomainRpcJson,
    HardwareProbeJson,
    SshVaultJson,
    KeyActionJson,
    VadMetricsJson,
    CleanedSpeech,
    DeeplinkJson,
}

impl FfiThreadTextSlot {
    const fn slot_index(self) -> usize {
        match self {
            Self::DomainRpcJson => 0,
            Self::HardwareProbeJson => 1,
            Self::SshVaultJson => 2,
            Self::KeyActionJson => 3,
            Self::VadMetricsJson => 4,
            Self::CleanedSpeech => 5,
            Self::DeeplinkJson => 6,
        }
    }

    const fn store(self) -> &'static PerThreadBufferStore {
        match self {
            Self::DomainRpcJson => &LAST_DOMAIN_RPC_JSON_STORE,
            Self::HardwareProbeJson => &LAST_HARDWARE_PROBE_JSON_STORE,
            Self::SshVaultJson => &LAST_SSH_VAULT_JSON_STORE,
            Self::KeyActionJson => &LAST_KEY_ACTION_JSON_STORE,
            Self::VadMetricsJson => &LAST_VAD_METRICS_JSON_STORE,
            Self::CleanedSpeech => &LAST_CLEANED_SPEECH_STORE,
            Self::DeeplinkJson => &LAST_DEEPLINK_JSON_STORE,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum EmptyPtrKind {
    Text,
    Bytes,
}

impl EmptyPtrKind {
    const fn as_ptr(self) -> *const u8 {
        match self {
            Self::Text => EMPTY_C_TEXT.as_ptr(),
            Self::Bytes => EMPTY_C_BYTES.as_ptr(),
        }
    }
}

type ThreadEntryMap<T> = OnceLock<Mutex<HashMap<ThreadId, TrackedThreadEntry<T>>>>;

#[derive(Debug)]
struct PerThreadBufferStore {
    slot_index: usize,
    empty_kind: EmptyPtrKind,
    by_thread: ThreadEntryMap<Arc<[u8]>>,
}

impl PerThreadBufferStore {
    const fn new_text(slot: FfiThreadTextSlot) -> Self {
        Self {
            slot_index: slot.slot_index(),
            empty_kind: EmptyPtrKind::Text,
            by_thread: OnceLock::new(),
        }
    }

    const fn new_bytes(slot_index: usize) -> Self {
        Self {
            slot_index,
            empty_kind: EmptyPtrKind::Bytes,
            by_thread: OnceLock::new(),
        }
    }

    fn store_bytes(&self, mut bytes: Vec<u8>, max_retained_capacity: Option<usize>) -> usize {
        let cap_limit = max_retained_capacity.unwrap_or(DEFAULT_MAX_RETAINED_THREAD_BUFFER_BYTES);
        if bytes.capacity() > cap_limit {
            bytes.shrink_to(cap_limit);
        }
        let len = bytes.len();
        let arc: Arc<[u8]> = Arc::from(bytes);

        let tid = ensure_current_thread_cleanup_registered();
        let seq = NEXT_THREAD_STORE_ACCESS_SEQ.fetch_add(1, Ordering::Relaxed);
        Self::anchor_caller_slot(
            self.slot_index,
            tid,
            seq,
            &arc,
            DEFAULT_MAX_RETAINED_THREAD_BUFFER_BYTES,
        );
        prune_oversized_inactive_global_slots(
            tid,
            self.slot_index,
            DEFAULT_MAX_RETAINED_THREAD_BUFFER_BYTES,
        );

        let mutex = self.by_thread.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let mut map = mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            evict_lru_if_full(&mut map, tid);
            map.insert(
                tid,
                TrackedThreadEntry {
                    value: arc,
                    access_seq: seq,
                },
            );
        }
        len
    }

    #[cfg(not(target_os = "android"))]
    fn anchor_caller_slot(
        slot_index: usize,
        _tid: ThreadId,
        _seq: u64,
        arc: &Arc<[u8]>,
        max_inactive_bytes: usize,
    ) {
        if let Err(access_err) = THREAD_LOCAL_BUFFERS.try_with(|cell| {
            let mut slots = cell.borrow_mut();
            for (idx, entry_opt) in slots.iter_mut().enumerate() {
                if idx == slot_index {
                    *entry_opt = Some(Arc::clone(arc));
                } else if entry_opt
                    .as_ref()
                    .is_some_and(|existing| existing.len() > max_inactive_bytes)
                {
                    *entry_opt = None;
                }
            }
        }) {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                error = %access_err,
                "TLS buffer slot already tearing down on current thread"
            );
        }
    }

    #[cfg(target_os = "android")]
    fn anchor_caller_slot(
        slot_index: usize,
        tid: ThreadId,
        seq: u64,
        arc: &Arc<[u8]>,
        max_inactive_bytes: usize,
    ) {
        let cloned = Arc::clone(arc);
        let mutex = ANDROID_CALLER_ANCHORS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        evict_lru_if_full_with_cap(&mut map, tid, MAX_ANCHORED_CALLER_THREADS);
        let entry = map.entry(tid).or_insert_with(|| TrackedThreadEntry {
            value: EMPTY_BUFFER_SLOTS,
            access_seq: seq,
        });
        entry.access_seq = seq;
        for (idx, slot_ref) in entry.value.iter_mut().enumerate() {
            if idx == slot_index {
                *slot_ref = Some(Arc::clone(&cloned));
            } else if slot_ref
                .as_ref()
                .is_some_and(|existing| existing.len() > max_inactive_bytes)
            {
                *slot_ref = None;
            }
        }
        drop(map);
    }

    fn fallback_global_ptr(&self, empty_ptr: *const u8) -> *const u8 {
        let Some(mutex) = self.by_thread.get() else {
            return empty_ptr;
        };
        let tid = std::thread::current().id();
        let map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match map.get(&tid) {
            Some(entry) if !entry.value.is_empty() => entry.value.as_ptr(),
            Some(_) | None => empty_ptr,
        }
    }

    #[cfg(not(target_os = "android"))]
    fn last_ptr(&self) -> *const u8 {
        let empty_ptr = self.empty_kind.as_ptr();
        match THREAD_LOCAL_BUFFERS.try_with(|cell| {
            let slots = cell.borrow();
            slots
                .get(self.slot_index)
                .and_then(Option::as_ref)
                .map(|arc| {
                    if arc.is_empty() {
                        empty_ptr
                    } else {
                        arc.as_ptr()
                    }
                })
        }) {
            Ok(Some(ptr)) => ptr,
            Ok(None) => self.fallback_global_ptr(empty_ptr),
            Err(access_err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %access_err,
                    "TLS buffer anchor unavailable during teardown; reading global map"
                );
                self.fallback_global_ptr(empty_ptr)
            }
        }
    }

    #[cfg(target_os = "android")]
    fn last_ptr(&self) -> *const u8 {
        let empty_ptr = self.empty_kind.as_ptr();
        if let Some(mutex) = ANDROID_CALLER_ANCHORS.get() {
            let tid = std::thread::current().id();
            let anchored_ptr = {
                let map = mutex
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                map.get(&tid)
                    .and_then(|entry| entry.value.get(self.slot_index))
                    .and_then(Option::as_ref)
                    .map(|arc| {
                        if arc.is_empty() {
                            empty_ptr
                        } else {
                            arc.as_ptr()
                        }
                    })
            };
            if let Some(ptr) = anchored_ptr {
                return ptr;
            }
        }
        self.fallback_global_ptr(empty_ptr)
    }

    fn evict_thread(&self, tid: ThreadId) {
        let Some(mutex) = self.by_thread.get() else {
            return;
        };
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.remove(&tid);
        if map.is_empty() {
            map.shrink_to_fit();
        }
    }

    fn prune_if_oversized(&self, tid: ThreadId, max_bytes: usize) {
        let Some(mutex) = self.by_thread.get() else {
            return;
        };
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map
            .get(&tid)
            .is_some_and(|entry| entry.value.len() > max_bytes)
        {
            map.remove(&tid);
            if map.is_empty() {
                map.shrink_to_fit();
            }
        }
    }

    fn clear_all(&self) {
        let Some(mutex) = self.by_thread.get() else {
            return;
        };
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.clear();
        map.shrink_to_fit();
    }

    fn tracked_len(&self) -> usize {
        let Some(mutex) = self.by_thread.get() else {
            return 0;
        };
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

type ThreadVadHandle = Arc<Mutex<flm_chat::vad::AcousticVadState>>;

#[derive(Debug)]
struct PerThreadVadStore {
    by_thread: ThreadEntryMap<ThreadVadHandle>,
}

impl PerThreadVadStore {
    const fn new() -> Self {
        Self {
            by_thread: OnceLock::new(),
        }
    }

    fn current_handle(&self) -> ThreadVadHandle {
        let tid = ensure_current_thread_cleanup_registered();
        let seq = NEXT_THREAD_STORE_ACCESS_SEQ.fetch_add(1, Ordering::Relaxed);
        let mutex = self.by_thread.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        evict_lru_if_full(&mut map, tid);
        let entry = map.entry(tid).or_insert_with(|| TrackedThreadEntry {
            value: Arc::new(Mutex::new(flm_chat::vad::AcousticVadState::default())),
            access_seq: seq,
        });
        entry.access_seq = seq;
        let handle = Arc::clone(&entry.value);
        drop(map);
        handle
    }

    fn evict_thread(&self, tid: ThreadId) {
        let Some(mutex) = self.by_thread.get() else {
            return;
        };
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.remove(&tid);
        if map.is_empty() {
            map.shrink_to_fit();
        }
    }

    fn clear_all(&self) {
        let Some(mutex) = self.by_thread.get() else {
            return;
        };
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.clear();
        map.shrink_to_fit();
    }

    fn tracked_len(&self) -> usize {
        let Some(mutex) = self.by_thread.get() else {
            return 0;
        };
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

static LAST_DOMAIN_RPC_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::DomainRpcJson);
static LAST_HARDWARE_PROBE_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::HardwareProbeJson);
static LAST_SSH_VAULT_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::SshVaultJson);
static LAST_KEY_ACTION_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::KeyActionJson);
static LAST_VAD_METRICS_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::VadMetricsJson);
static LAST_CLEANED_SPEECH_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::CleanedSpeech);
static LAST_DEEPLINK_JSON_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_text(FfiThreadTextSlot::DeeplinkJson);
static LAST_STATE_BUNDLE_BYTES_STORE: PerThreadBufferStore =
    PerThreadBufferStore::new_bytes(STATE_BUNDLE_SLOT_INDEX);
static THREAD_VAD_STORE: PerThreadVadStore = PerThreadVadStore::new();

const ALL_TEXT_STORES: [&PerThreadBufferStore; 7] = [
    &LAST_DOMAIN_RPC_JSON_STORE,
    &LAST_HARDWARE_PROBE_JSON_STORE,
    &LAST_SSH_VAULT_JSON_STORE,
    &LAST_KEY_ACTION_JSON_STORE,
    &LAST_VAD_METRICS_JSON_STORE,
    &LAST_CLEANED_SPEECH_STORE,
    &LAST_DEEPLINK_JSON_STORE,
];

#[cfg(not(target_os = "android"))]
fn evict_thread_stores(tid: ThreadId) {
    for store in ALL_TEXT_STORES {
        store.evict_thread(tid);
    }
    LAST_STATE_BUNDLE_BYTES_STORE.evict_thread(tid);
    THREAD_VAD_STORE.evict_thread(tid);
}

fn prune_oversized_inactive_global_slots(
    tid: ThreadId,
    active_slot_index: usize,
    max_inactive_bytes: usize,
) {
    for store in ALL_TEXT_STORES {
        if store.slot_index != active_slot_index {
            store.prune_if_oversized(tid, max_inactive_bytes);
        }
    }
    if LAST_STATE_BUNDLE_BYTES_STORE.slot_index != active_slot_index {
        LAST_STATE_BUNDLE_BYTES_STORE.prune_if_oversized(tid, max_inactive_bytes);
    }
}

#[cfg(target_os = "android")]
fn clear_android_caller_anchors() {
    let Some(mutex) = ANDROID_CALLER_ANCHORS.get() else {
        return;
    };
    let mut map = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.clear();
    map.shrink_to_fit();
}

/// Clears all global per-thread C-ABI tracking maps and per-thread VAD state entries (`[S-04]`).
///
/// On non-Android targets, calling threads retain their local `THREAD_LOCAL_BUFFERS` `Arc<[u8]>`
/// anchors until they overwrite the slot or exit, preventing cross-thread UAF or OOB reads on
/// in-flight C-ABI calls; on Android, `ANDROID_CALLER_ANCHORS` is also reclaimed and shrunk.
pub(crate) fn clear_all_thread_stores() {
    for store in ALL_TEXT_STORES {
        store.clear_all();
    }
    LAST_STATE_BUNDLE_BYTES_STORE.clear_all();
    THREAD_VAD_STORE.clear_all();
    #[cfg(target_os = "android")]
    clear_android_caller_anchors();
}

/// Evicts the calling thread's [`flm_chat::vad::AcousticVadState`] entry and VAD metrics buffer (`[S-04]`).
pub(crate) fn evict_current_thread_vad_state() {
    let tid = std::thread::current().id();
    THREAD_VAD_STORE.evict_thread(tid);
    LAST_VAD_METRICS_JSON_STORE.evict_thread(tid);
    #[cfg(target_os = "android")]
    if let Some(mutex) = ANDROID_CALLER_ANCHORS.get() {
        let mut map = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(&tid) {
            if let Some(slot_ref) = entry
                .value
                .get_mut(FfiThreadTextSlot::VadMetricsJson.slot_index())
            {
                *slot_ref = None;
            }
            if entry.value.iter().all(Option::is_none) {
                map.remove(&tid);
                if map.is_empty() {
                    map.shrink_to_fit();
                }
            }
        }
    }
}

/// Returns `(buffer_store_entries, vad_store_entries)` across all global per-thread FFI stores (`[S-04]`).
#[must_use]
pub fn tracked_thread_store_entry_counts() -> (usize, usize) {
    let text_entries: usize = ALL_TEXT_STORES
        .into_iter()
        .map(PerThreadBufferStore::tracked_len)
        .sum();
    let total_buf_entries =
        text_entries.saturating_add(LAST_STATE_BUNDLE_BYTES_STORE.tracked_len());
    (total_buf_entries, THREAD_VAD_STORE.tracked_len())
}

/// Stores `value` into the calling thread's `slot` buffer and returns its UTF-8 byte length (`L178.D.1`).
pub(crate) fn store_thread_text(
    slot: FfiThreadTextSlot,
    value: String,
    max_retained_capacity: Option<usize>,
) -> usize {
    slot.store()
        .store_bytes(value.into_bytes(), max_retained_capacity)
}

/// Returns a non-null UTF-8 byte pointer to the calling thread's `slot` buffer (`L178.D.1`).
pub(crate) fn last_thread_text_ptr(slot: FfiThreadTextSlot) -> *const u8 {
    slot.store().last_ptr()
}

/// Stores `bytes` into the calling thread's state-bundle export buffer and returns its byte length (`L178.D.1`).
pub(crate) fn store_thread_state_bundle_bytes(
    bytes: Vec<u8>,
    max_retained_capacity: Option<usize>,
) -> usize {
    LAST_STATE_BUNDLE_BYTES_STORE.store_bytes(bytes, max_retained_capacity)
}

/// Returns a non-null byte pointer to the calling thread's last exported state-bundle buffer (`L178.D.1`).
pub(crate) fn last_thread_state_bundle_bytes_ptr() -> *const u8 {
    LAST_STATE_BUNDLE_BYTES_STORE.last_ptr()
}

/// Executes `f` against the calling thread's isolated [`flm_chat::vad::AcousticVadState`] (`L178.D.1`).
pub(crate) fn with_thread_vad_state<R, F>(f: F) -> R
where
    F: FnOnce(&mut flm_chat::vad::AcousticVadState) -> R,
{
    let handle = THREAD_VAD_STORE.current_handle();
    let mut vad = handle
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut vad)
}
