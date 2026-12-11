#![forbid(unsafe_code)]
//! Bounded, integrity-checked storage of full tool observations.
//!
//! Entries are keyed by `(ConversationId, ToolCallId)` and carry the [`Provenance`] the bytes were
//! produced under. The store is bounded three ways — per-entry cap, total-bytes cap with LRU
//! eviction, and a time-to-live — and records a SHA-256 of every body so a mutated spill file is
//! refused rather than served.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use sha2::{Digest, Sha256};

use crate::{
    config::SessionExecutionMode,
    names::{
        DEFAULT_OBSERVATION_SCOPE_ID, DIR_OBSERVATIONS, EXT_OBSERVATION,
        OBSERVATION_MAX_ENTRY_BYTES, OBSERVATION_MAX_TOTAL_BYTES, OBSERVATION_TTL_MS,
    },
    observation::{ObservationError, ObservationRef},
    provenance::Provenance,
    types::{ConversationId, ToolCallId, UnixTimestampMs},
};

/// Configuration bounding an [`ObservationStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationStoreConfig {
    /// Session execution mode. [`SessionExecutionMode::Anonymous`] forces RAM-only operation.
    pub mode: SessionExecutionMode,
    /// Root directory for spilled observation bodies. Ignored entirely in anonymous mode.
    pub spill_root: Option<PathBuf>,
    /// Maximum number of bytes retained for a single observation.
    pub max_entry_bytes: usize,
    /// Maximum number of bytes retained across every stored observation.
    pub max_total_bytes: usize,
    /// Time-to-live of a stored observation, in milliseconds.
    pub ttl_ms: u64,
}

impl Default for ObservationStoreConfig {
    fn default() -> Self {
        Self {
            mode: SessionExecutionMode::Standard,
            spill_root: None,
            max_entry_bytes: OBSERVATION_MAX_ENTRY_BYTES,
            max_total_bytes: OBSERVATION_MAX_TOTAL_BYTES,
            ttl_ms: OBSERVATION_TTL_MS,
        }
    }
}

impl ObservationStoreConfig {
    /// Returns the directory observation bodies may be spilled to, or `None` when the store must
    /// stay in RAM.
    ///
    /// [`SessionExecutionMode::Anonymous`] means zero persistence, so it never yields a path even
    /// when a `spill_root` is configured: an anonymous session must not leave a single byte on
    /// disk.
    #[must_use]
    pub fn persistence_root(&self) -> Option<&Path> {
        if self.mode == SessionExecutionMode::Anonymous {
            None
        } else {
            self.spill_root.as_deref()
        }
    }
}

/// Body of a stored observation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ObservationBody {
    /// Retained in RAM; the only representation an anonymous session ever uses.
    Memory(Arc<str>),
    /// Spilled to this path; re-read and integrity-checked on every recall.
    Spilled(PathBuf),
}

/// One stored observation and its bookkeeping.
#[derive(Debug)]
struct ObservationEntry {
    provenance: Provenance,
    len_bytes: usize,
    sha256_hex: String,
    stored_at_ms: u64,
    last_access_tick: AtomicU64,
    body: ObservationBody,
}

/// Lock-protected interior of an [`ObservationStore`].
#[derive(Debug, Default)]
struct StoreInner {
    entries: HashMap<(ConversationId, ToolCallId), ObservationEntry>,
    total_bytes: usize,
    tick: AtomicU64,
}

/// A full observation read back out of the store, with the provenance it was recorded under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredObservation {
    /// Handle the observation was recalled by.
    pub reference: ObservationRef,
    /// Provenance recorded alongside the bytes, replayed verbatim.
    pub provenance: Provenance,
    /// Lowercase hex SHA-256 of `text`, verified before this value was produced.
    pub sha256_hex: String,
    /// Full recorded text.
    pub text: String,
}

/// Bounded store of full tool observations, shared by cheap clones.
///
/// Cloning a store shares one set of entries, which is what lets the per-call registry clones made
/// by [`crate::hardening::execute_batch_hardened`] record into the same store the recall tool
/// reads from. A clone also carries a *scope*: the conversation a session's tools operate in. The
/// scope is only a default binding — every read and write still names its conversation explicitly,
/// and cross-conversation reads are refused.
#[derive(Debug, Clone)]
pub struct ObservationStore {
    inner: Arc<RwLock<StoreInner>>,
    config: Arc<ObservationStoreConfig>,
    scope: ConversationId,
}

impl Default for ObservationStore {
    fn default() -> Self {
        Self::new(ObservationStoreConfig::default())
    }
}

impl ObservationStore {
    /// Creates a store bounded by `config`.
    #[must_use]
    pub fn new(config: ObservationStoreConfig) -> Self {
        Self {
            inner: Arc::new(RwLock::new(StoreInner::default())),
            config: Arc::new(config),
            scope: ConversationId::new(DEFAULT_OBSERVATION_SCOPE_ID),
        }
    }

    /// Creates a RAM-only store with the default bounds.
    #[must_use]
    pub fn in_memory() -> Self {
        Self::new(ObservationStoreConfig::default())
    }

    /// Returns a handle onto the same entries, bound to `conversation`.
    #[must_use]
    pub fn with_scope(&self, conversation: ConversationId) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            config: Arc::clone(&self.config),
            scope: conversation,
        }
    }

    /// Returns the conversation this handle is bound to.
    #[must_use]
    pub const fn scope(&self) -> &ConversationId {
        &self.scope
    }

    /// Returns the bounds this store enforces.
    #[must_use]
    pub fn config(&self) -> &ObservationStoreConfig {
        &self.config
    }

    /// Returns the number of live entries.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.read_inner().entries.len()
    }

    /// Returns the total number of bytes currently retained.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.read_inner().total_bytes
    }

    /// Records the full bytes of a tool output together with the provenance they were produced
    /// under, evicting least-recently-used entries as needed to stay inside the total cap.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::MalformedRef`] when `call` is not a usable handle,
    /// [`ObservationError::EntryTooLarge`] when the output does not fit the configured caps, and
    /// [`ObservationError::Spill`] when a persistent body cannot be written.
    pub fn record(
        &self,
        conversation: &ConversationId,
        call: &ToolCallId,
        text: &str,
        provenance: Provenance,
    ) -> Result<ObservationRef, ObservationError> {
        let reference = ObservationRef::for_call(call)?;
        let len = text.len();
        let cap = self.config.max_entry_bytes.min(self.config.max_total_bytes);
        if len > cap {
            return Err(ObservationError::EntryTooLarge {
                reference: reference.to_string(),
                len,
                cap,
            });
        }

        let sha256_hex = content_sha256_hex(text);
        let spill_target = self.spill_path(conversation, &reference);
        let body = match &spill_target {
            Some(path) => {
                write_spill(path, text, &reference)?;
                ObservationBody::Spilled(path.clone())
            }
            None => ObservationBody::Memory(Arc::from(text)),
        };
        let now_ms = UnixTimestampMs::now().as_u64();
        let mut inner = self.write_inner();

        let key = (conversation.clone(), call.clone());
        if let Some(previous) = inner.entries.remove(&key) {
            inner.total_bytes = inner.total_bytes.saturating_sub(previous.len_bytes);
            let reused_same_spill = matches!(
                (&previous.body, &spill_target),
                (ObservationBody::Spilled(prev_path), Some(new_path)) if prev_path == new_path
            );
            if !reused_same_spill {
                discard_body(&previous.body, &reference);
            }
        }
        self.drop_expired(&mut inner, now_ms);
        self.evict_until_fits(&mut inner, len);

        let last_access_tick = inner.tick.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        inner.entries.insert(
            key,
            ObservationEntry {
                provenance,
                len_bytes: len,
                sha256_hex,
                stored_at_ms: now_ms,
                last_access_tick: AtomicU64::new(last_access_tick),
                body,
            },
        );
        inner.total_bytes = inner.total_bytes.saturating_add(len);
        drop(inner);
        Ok(reference)
    }

    /// Records an observation in this handle's [`ObservationStore::scope`].
    ///
    /// # Errors
    ///
    /// Propagates every error of [`ObservationStore::record`].
    pub fn record_in_scope(
        &self,
        call: &ToolCallId,
        text: &str,
        provenance: Provenance,
    ) -> Result<ObservationRef, ObservationError> {
        let scope = self.scope.clone();
        self.record(&scope, call, text, provenance)
    }

    /// Loads the full observation `reference` recorded for `conversation`.
    ///
    /// The bytes are re-hashed and compared against the digest recorded at write time, so a spill
    /// file that was mutated underneath the process is refused instead of served.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::NotFound`] when nothing is stored under the handle,
    /// [`ObservationError::CrossConversation`] when the handle belongs to a different
    /// conversation, [`ObservationError::Expired`] once the entry outlived its time-to-live,
    /// [`ObservationError::Spill`] when a spilled body cannot be read, and
    /// [`ObservationError::IntegrityMismatch`] when the digest does not match.
    pub fn load(
        &self,
        conversation: &ConversationId,
        reference: &ObservationRef,
    ) -> Result<StoredObservation, ObservationError> {
        let now_ms = UnixTimestampMs::now().as_u64();
        let key = (conversation.clone(), reference.call_id().clone());
        let (provenance, expected_sha, body) = {
            let inner = self.read_inner();
            let Some(entry) = inner.entries.get(&key) else {
                let elsewhere = inner
                    .entries
                    .keys()
                    .any(|(_, call)| call == reference.call_id());
                drop(inner);
                return Err(if elsewhere {
                    ObservationError::CrossConversation {
                        reference: reference.to_string(),
                        conversation: conversation.as_str().to_owned(),
                    }
                } else {
                    ObservationError::NotFound {
                        reference: reference.to_string(),
                        conversation: conversation.as_str().to_owned(),
                    }
                });
            };

            let age_ms = now_ms.saturating_sub(entry.stored_at_ms);
            if age_ms > self.config.ttl_ms {
                drop(inner);
                self.evict_expired_entry(&key, now_ms, reference);
                return Err(ObservationError::Expired {
                    reference: reference.to_string(),
                    age_ms,
                    ttl_ms: self.config.ttl_ms,
                });
            }

            let tick = inner.tick.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            entry.last_access_tick.store(tick, Ordering::Relaxed);
            let snapshot = (
                entry.provenance.clone(),
                entry.sha256_hex.clone(),
                entry.body.clone(),
            );
            drop(inner);
            snapshot
        };

        let text = match body {
            ObservationBody::Memory(retained) => {
                let actual_sha = content_sha256_hex(&retained);
                if actual_sha != expected_sha {
                    return Err(ObservationError::IntegrityMismatch {
                        reference: reference.to_string(),
                        expected: expected_sha,
                        actual: actual_sha,
                    });
                }
                retained.as_ref().to_owned()
            }
            ObservationBody::Spilled(path) => {
                let spilled_text = read_spill(&path, reference)?;
                let actual_sha = content_sha256_hex(&spilled_text);
                if actual_sha != expected_sha {
                    return Err(ObservationError::IntegrityMismatch {
                        reference: reference.to_string(),
                        expected: expected_sha,
                        actual: actual_sha,
                    });
                }
                spilled_text
            }
        };

        Ok(StoredObservation {
            reference: reference.clone(),
            provenance,
            sha256_hex: expected_sha,
            text,
        })
    }

    /// Loads an observation from this handle's [`ObservationStore::scope`].
    ///
    /// # Errors
    ///
    /// Propagates every error of [`ObservationStore::load`].
    pub fn load_in_scope(
        &self,
        reference: &ObservationRef,
    ) -> Result<StoredObservation, ObservationError> {
        let scope = self.scope.clone();
        self.load(&scope, reference)
    }

    /// Drops every entry whose time-to-live has elapsed, returning how many were dropped.
    #[must_use]
    pub fn purge_expired(&self) -> usize {
        let now_ms = UnixTimestampMs::now().as_u64();
        let mut inner = self.write_inner();
        self.drop_expired(&mut inner, now_ms)
    }

    fn evict_expired_entry(
        &self,
        key: &(ConversationId, ToolCallId),
        now_ms: u64,
        reference: &ObservationRef,
    ) {
        let evicted_body = {
            let mut write_guard = self.write_inner();
            let still_expired = write_guard
                .entries
                .get(key)
                .is_some_and(|e| now_ms.saturating_sub(e.stored_at_ms) > self.config.ttl_ms);
            let removed = if still_expired {
                write_guard.entries.remove(key).map(|expired| {
                    write_guard.total_bytes =
                        write_guard.total_bytes.saturating_sub(expired.len_bytes);
                    expired.body
                })
            } else {
                None
            };
            drop(write_guard);
            removed
        };
        if let Some(expired_body) = evicted_body {
            discard_body(&expired_body, reference);
        }
    }

    fn drop_expired(&self, inner: &mut StoreInner, now_ms: u64) -> usize {
        let ttl_ms = self.config.ttl_ms;
        let stale: Vec<(ConversationId, ToolCallId)> = inner
            .entries
            .iter()
            .filter(|(_, entry)| now_ms.saturating_sub(entry.stored_at_ms) > ttl_ms)
            .map(|(key, _)| key.clone())
            .collect();
        let dropped = stale.len();
        for key in stale {
            if let Some(entry) = inner.entries.remove(&key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(entry.len_bytes);
                match ObservationRef::for_call(&key.1) {
                    Ok(reference) => discard_body(&entry.body, &reference),
                    Err(err) => tracing::error!(
                        error = %err,
                        "expired observation key is not a valid handle; body left on disk"
                    ),
                }
            }
        }
        dropped
    }

    fn evict_until_fits(&self, inner: &mut StoreInner, incoming_bytes: usize) {
        while inner.total_bytes.saturating_add(incoming_bytes) > self.config.max_total_bytes {
            let victim = inner
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access_tick.load(Ordering::Relaxed))
                .map(|(key, _)| key.clone());
            let Some(key) = victim else {
                return;
            };
            if let Some(entry) = inner.entries.remove(&key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(entry.len_bytes);
                match ObservationRef::for_call(&key.1) {
                    Ok(reference) => discard_body(&entry.body, &reference),
                    Err(err) => tracing::error!(
                        error = %err,
                        "evicted observation key is not a valid handle; body left on disk"
                    ),
                }
            }
        }
    }

    fn spill_path(
        &self,
        conversation: &ConversationId,
        reference: &ObservationRef,
    ) -> Option<PathBuf> {
        self.config.persistence_root().map(|root| {
            root.join(DIR_OBSERVATIONS)
                .join(content_sha256_hex(conversation.as_str()))
                .join(format!("{reference}.{EXT_OBSERVATION}"))
        })
    }

    fn read_inner(&self) -> RwLockReadGuard<'_, StoreInner> {
        match self.inner.read() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    "ObservationStore read lock was poisoned; recovering inner state"
                );
                poisoned.into_inner()
            }
        }
    }

    fn write_inner(&self) -> RwLockWriteGuard<'_, StoreInner> {
        match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    "ObservationStore write lock was poisoned; recovering inner state"
                );
                poisoned.into_inner()
            }
        }
    }
}

/// Computes the lowercase hex SHA-256 digest recorded with an observation body.
fn content_sha256_hex(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

/// Deletes the spilled backing file of an observation body, if it has one.
fn discard_body(body: &ObservationBody, reference: &ObservationRef) {
    match body {
        ObservationBody::Memory(_) => {}
        ObservationBody::Spilled(path) => {
            if let Err(err) = fs::remove_file(path) {
                tracing::warn!(
                    error = %err,
                    path = %path.display(),
                    reference = %reference,
                    "failed to remove spilled observation body"
                );
            }
        }
    }
}

fn write_spill(
    path: &Path,
    text: &str,
    reference: &ObservationRef,
) -> Result<(), ObservationError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| ObservationError::Spill {
            reference: reference.to_string(),
            path: parent.display().to_string(),
            message: format!("{err}"),
        })?;
    }
    fs::write(path, text).map_err(|err| ObservationError::Spill {
        reference: reference.to_string(),
        path: path.display().to_string(),
        message: format!("{err}"),
    })
}

fn read_spill(path: &Path, reference: &ObservationRef) -> Result<String, ObservationError> {
    fs::read_to_string(path).map_err(|err| ObservationError::Spill {
        reference: reference.to_string(),
        path: path.display().to_string(),
        message: format!("{err}"),
    })
}
