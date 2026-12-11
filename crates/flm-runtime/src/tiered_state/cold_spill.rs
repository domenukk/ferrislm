use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_engine::SessionState;

use super::cold_spill_codec::MmapColdSpillView;
use crate::{
    RuntimeError, SessionId,
    config::{
        ANCHOR_SPILL_FILE_PREFIX, COLD_SPILL_FILE_PREFIX, DEFAULT_TEMP_SPILL_DIR_NAME,
        SPILL_FILE_EXT,
    },
    prefix_cache::{
        PrefixCompatibilityKey, PrefixHash,
        io::{MmapPrefixEntry, save_prefix_safetensors_bytes},
    },
    tiered_state::{ForkCowMetrics, TieredSessionState, WarmStatePayload},
};

/// Content-addressed disk spill storage for Cold session states backed by 16 KiB-aligned,
/// 64-byte section-aligned, checksum-verified `.flmprefix` containers (`L83.B.1`, `L180.F`).
#[derive(Debug, Clone)]
pub struct ColdSpillStore {
    spill_dir: PathBuf,
    compat_key: PrefixCompatibilityKey,
}

impl ColdSpillStore {
    /// Create a new `ColdSpillStore` rooted at `spill_dir` or default system temp directory.
    ///
    /// Directory creation is deferred until the first spill write so constructing a default
    /// `ColdSpillStore` before `.with_tiering(...)` does not pollute `/tmp`.
    #[must_use]
    pub fn new(spill_dir: Option<PathBuf>) -> Self {
        let dir =
            spill_dir.unwrap_or_else(|| std::env::temp_dir().join(DEFAULT_TEMP_SPILL_DIR_NAME));
        Self {
            spill_dir: dir,
            compat_key: crate::prefix_cache::default_prefix_compatibility_key(),
        }
    }

    /// Override the [`PrefixCompatibilityKey`] enforced on spilled `.flmprefix` files.
    #[must_use]
    pub fn with_compat_key(mut self, compat_key: PrefixCompatibilityKey) -> Self {
        self.compat_key = compat_key;
        self
    }

    /// Borrow the active [`PrefixCompatibilityKey`].
    #[must_use]
    pub const fn compat_key(&self) -> &PrefixCompatibilityKey {
        &self.compat_key
    }

    /// Access the underlying spill directory path.
    #[must_use]
    pub fn spill_dir(&self) -> &Path {
        &self.spill_dir
    }

    /// Return the standard anchor file path for a session (`L153.H.3`).
    #[must_use]
    pub fn anchor_path_for_session(&self, session_id: &SessionId) -> PathBuf {
        let safe_id: String = session_id
            .as_str()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.spill_dir.join(format!(
            "{ANCHOR_SPILL_FILE_PREFIX}{safe_id}{SPILL_FILE_EXT}"
        ))
    }

    /// Spill a pre-generation anchor for `session_id` (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if serialization or write fails.
    pub fn spill_anchor(
        &self,
        session_id: &SessionId,
        prefix_hash: u64,
        payload: &WarmStatePayload,
    ) -> Result<PathBuf, RuntimeError> {
        let anchor_path = self.anchor_path_for_session(session_id);
        let bytes_written = self.spill_to_path(&anchor_path, payload)?;
        tracing::trace!(
            session_id = %session_id,
            prefix_hash,
            bytes_written,
            "Persisted pre-generation anchor"
        );
        self.prune_excess_anchor_files(&anchor_path);
        Ok(anchor_path)
    }

    fn prune_excess_anchor_files(&self, keep_path: &Path) {
        const MAX_PERSISTED_ANCHOR_FILES_PER_PREFIX: usize = 16;
        let entries = match std::fs::read_dir(&self.spill_dir) {
            Ok(entries) => entries,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading spill_dir during anchor pruning");
                return;
            }
        };
        let mut anchor_files = Vec::new();
        let mut pregen_files = Vec::new();
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed reading spill_dir entry");
                    continue;
                }
            };
            let path = entry.path();
            if path == keep_path || !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(SPILL_FILE_EXT) {
                continue;
            }
            let modified = match entry.metadata() {
                Ok(m) => match m.modified() {
                    Ok(ts) => ts,
                    Err(err) => {
                        tracing::trace!(error = %err, "spill file mtime unavailable");
                        std::time::SystemTime::UNIX_EPOCH
                    }
                },
                Err(err) => {
                    tracing::trace!(error = %err, "spill file metadata unavailable");
                    std::time::SystemTime::UNIX_EPOCH
                }
            };
            if name.starts_with(ANCHOR_SPILL_FILE_PREFIX) {
                anchor_files.push((modified, path));
            } else if name.starts_with(crate::prefix_cache::PREGEN_ANCHOR_FILE_PREFIX) {
                pregen_files.push((modified, path));
            }
        }
        for mut list in [anchor_files, pregen_files] {
            if list.len() > MAX_PERSISTED_ANCHOR_FILES_PER_PREFIX {
                list.sort_by_key(|entry| entry.0);
                let remove_count = list.len() - MAX_PERSISTED_ANCHOR_FILES_PER_PREFIX;
                for item in list.into_iter().take(remove_count) {
                    let old_path = item.1;
                    if let Err(err) = std::fs::remove_file(&old_path) {
                        tracing::debug!(
                            error = %err,
                            path = ?old_path,
                            "Failed removing excess anchor file"
                        );
                    }
                }
            }
        }
    }

    /// Load a persisted anchor for `session_id` from disk prefix cache (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if reading or validating an existing anchor file fails.
    pub fn load_anchor(
        &self,
        session_id: &SessionId,
    ) -> Result<Option<WarmStatePayload>, RuntimeError> {
        crate::checkpoint::flush_pending_pregen_anchor_persist();
        let path = self.anchor_path_for_session(session_id);
        if !path.exists() {
            return Ok(None);
        }
        let entry = MmapPrefixEntry::open(&path, &self.compat_key)?;
        WarmStatePayload::unpack_binary(entry.payload_bytes()?).map(Some)
    }

    /// Spill a warm payload to a 16 KiB-aligned, atomically published `.flmprefix` safetensors container (`L83.B.1`, `L180.F`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if binary encoding or `.flmprefix` write fails.
    pub fn spill(
        &self,
        session_id: &SessionId,
        prefix_hash: u64,
        payload: &WarmStatePayload,
    ) -> Result<(PathBuf, usize), RuntimeError> {
        let safe_id: String = session_id
            .as_str()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = self.spill_dir.join(format!(
            "{COLD_SPILL_FILE_PREFIX}{safe_id}_{prefix_hash:016x}{SPILL_FILE_EXT}"
        ));
        let bytes_written = self.spill_to_path(&path, payload)?;
        Ok((path, bytes_written))
    }

    fn spill_to_path(
        &self,
        path: &Path,
        payload: &WarmStatePayload,
    ) -> Result<usize, RuntimeError> {
        std::fs::create_dir_all(&self.spill_dir)
            .map_err(|e| RuntimeError::Internal(format!("Failed to create spill dir: {e}")))?;
        let binary_bytes = payload.pack_binary()?;
        save_prefix_safetensors_bytes(path, &self.compat_key, &binary_bytes)
    }

    /// Open a spilled `.flmprefix` file as a validated zero-copy [`MmapColdSpillView`] (`L180.F`).
    ///
    /// Validates the outer `.flmprefix` `compatibility_key` + `payload_xxh3`, inner `COLD_SPILL_BINARY_MAGIC`,
    /// format version, 64-byte section alignment, and `body_xxh3` checksum.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if mmap open, key check, magic, alignment, or checksum validation fails.
    pub fn open_zero_copy(&self, path: &Path) -> Result<MmapColdSpillView, RuntimeError> {
        let entry = MmapPrefixEntry::open(path, &self.compat_key)?;
        let view = MmapColdSpillView::open(entry, path)?;
        let addr_range = view.payload_addr_range()?;
        tracing::trace!(
            path = %path.display(),
            bytes = addr_range.len(),
            "Opened zero-copy MmapColdSpillView"
        );
        Ok(view)
    }

    /// Load a spilled [`WarmStatePayload`] from a 64-byte aligned `.flmprefix` container via [`Self::open_zero_copy`] (`L180.F`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `.flmprefix` mmap read, magic/checksum validation, or decoding fails.
    pub fn load(&self, path: &Path) -> Result<WarmStatePayload, RuntimeError> {
        let view = self.open_zero_copy(path)?;
        view.to_warm_payload()
    }

    /// Remove a spilled file from disk.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if file deletion fails.
    pub fn remove(&self, path: &Path) -> Result<(), RuntimeError> {
        if path.exists() {
            std::fs::remove_file(path).map_err(|e| {
                RuntimeError::Internal(format!(
                    "Failed to delete spill file {}: {e}",
                    path.display()
                ))
            })?;
        }
        Ok(())
    }

    /// Clear all spilled session files managed by this store.
    pub fn clear(&self) {
        match std::fs::read_dir(&self.spill_dir) {
            Ok(entries) => {
                for entry_res in entries {
                    match entry_res {
                        Ok(entry) => {
                            let path = entry.path();
                            if path.is_file()
                                && let Err(err) = std::fs::remove_file(&path)
                            {
                                tracing::debug!(error = %err, path = ?path, "Spill file removal skipped");
                            }
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, dir = ?self.spill_dir, "Spill directory entry read failed");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, dir = ?self.spill_dir, "Spill directory read skipped");
            }
        }
    }
}

impl TieredSessionState {
    /// Fork a snapshot `(SessionState, Vec<f32>, ForkCowMetrics)` measuring MLA/GQA page copies and KDA state clones (`L83.B.2`, `L158.B.1`, `L180.F`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] or [`RuntimeError::DeviceLost`] if reading from disk or synchronizing GPU state fails.
    pub fn fork_snapshot_with_metrics(
        &self,
        spill_store: &ColdSpillStore,
    ) -> Result<Option<(SessionState, Vec<f32>, ForkCowMetrics)>, RuntimeError> {
        match self {
            Self::Hot {
                state, last_logits, ..
            } => {
                let forked = state.try_fork_cow()?;
                let metrics = ForkCowMetrics::from_session_state_fork(state, &forked);
                Ok(Some((forked, last_logits.clone(), metrics)))
            }
            Self::Warm { payload } => {
                let (forked_payload, metrics) = payload.fork_branch_cow();
                let (state, logits) = forked_payload.into_session_state();
                Ok(Some((state, logits, metrics)))
            }
            Self::Cold { spill_path, .. } => {
                let payload = spill_store.load(spill_path)?;
                let (forked_payload, metrics) = payload.fork_branch_cow();
                let (state, logits) = forked_payload.into_session_state();
                Ok(Some((state, logits, metrics)))
            }
            Self::Evicted { .. } => Ok(None),
        }
    }

    /// Take ownership of `(SessionState, Vec<f32>, ForkCowMetrics)` measuring actual layer pointer preservation (`L83.B.2`, `L158.B.1`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if reading from disk fails.
    pub fn take_hot_state_with_metrics(
        &mut self,
        spill_store: &ColdSpillStore,
    ) -> Result<Option<(SessionState, Vec<f32>, ForkCowMetrics)>, RuntimeError> {
        let Some((state, last_logits)) = self.take_hot_state(spill_store)? else {
            return Ok(None);
        };
        let metrics = ForkCowMetrics::from_session_state_fork(&state, &state);
        Ok(Some((state, last_logits, metrics)))
    }

    /// Fork a snapshot `(SessionState, Vec<f32>)` without mutating the resident tier (`L75.I.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if reading from disk fails.
    pub fn fork_snapshot(
        &self,
        spill_store: &ColdSpillStore,
    ) -> Result<Option<(SessionState, Vec<f32>)>, RuntimeError> {
        Ok(self
            .fork_snapshot_with_metrics(spill_store)?
            .map(|snapshot| (snapshot.0, snapshot.1)))
    }

    /// Test-only helper to extract a `(SessionState, Vec<f32>)` copy (`L75.I.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if loading a spilled Cold payload fails.
    #[cfg(test)]
    pub fn extract_hot_copy(
        &self,
        spill_store: &ColdSpillStore,
    ) -> Result<Option<(SessionState, Vec<f32>)>, RuntimeError> {
        self.fork_snapshot(spill_store)
    }

    /// Take ownership of `(SessionState, Vec<f32>)` from this tiered state without cloning
    /// or detaching GPU buffers when in `Hot` tier.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if reading from disk fails.
    pub fn take_hot_state(
        &mut self,
        spill_store: &ColdSpillStore,
    ) -> Result<Option<(SessionState, Vec<f32>)>, RuntimeError> {
        if matches!(self, Self::Evicted { .. }) {
            return Ok(None);
        }
        let history_len = self.history_len();
        let prefix_hash = PrefixHash::from_tokens(self.token_history());
        let taken = std::mem::replace(
            self,
            Self::Evicted {
                prefix_hash,
                history_len,
            },
        );
        match taken {
            Self::Hot {
                state, last_logits, ..
            } => Ok(Some((*state, last_logits))),
            Self::Warm { payload } => Ok(Some((*payload).into_session_state())),
            Self::Cold { spill_path, .. } => {
                let payload = spill_store.load(&spill_path)?;
                if let Err(err) = spill_store.remove(&spill_path) {
                    tracing::debug!(error = %err, "Failed to remove spill file after take_hot_state");
                }
                Ok(Some(payload.into_session_state()))
            }
            Self::Evicted { .. } => Ok(None),
        }
    }
}

/// Zero-copy observer snapshot for append-only MLA latent KV buffers (`L106.D.1`).
#[derive(Debug, Clone)]
pub struct LazyMlaSnapshot {
    source_buffer: Arc<[f32]>,
    to_offset: usize,
    floats_per_token: usize,
    copied_out: Option<Vec<f32>>,
    allocated_bytes: usize,
}

impl LazyMlaSnapshot {
    /// Create a zero-copy observer over `source_buffer` covering `[0..to_offset]` tokens (`0` bytes allocated).
    #[must_use]
    pub const fn observe(
        source_buffer: Arc<[f32]>,
        to_offset: usize,
        floats_per_token: usize,
    ) -> Self {
        Self {
            source_buffer,
            to_offset,
            floats_per_token,
            copied_out: None,
            allocated_bytes: 0,
        }
    }

    /// Bytes allocated by `copy_out` (`0` until a destructive `rewind(target < to_offset)` occurs).
    #[must_use]
    pub const fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Token offset covered by this snapshot.
    #[must_use]
    pub const fn to_offset(&self) -> usize {
        self.to_offset
    }

    /// Returns `true` if `copy_out` has been triggered.
    #[must_use]
    pub const fn is_materialized(&self) -> bool {
        self.copied_out.is_some()
    }

    fn ensure_copied_out(&mut self) {
        if self.copied_out.is_none() {
            let elem_len = self
                .to_offset
                .saturating_mul(self.floats_per_token)
                .min(self.source_buffer.len());
            let owned = self.source_buffer.get(..elem_len).unwrap_or(&[]).to_vec();
            self.allocated_bytes = owned.len().saturating_mul(size_of::<f32>());
            self.copied_out = Some(owned);
        }
    }

    /// Materialize the `[0..to_offset]` slice into a dedicated owned buffer (`copy_out`).
    pub fn copy_out(&mut self) -> &[f32] {
        self.ensure_copied_out();
        self.copied_out.as_deref().unwrap_or(&[])
    }

    /// Notify this observer of a live buffer rewind to `target_offset`.
    pub fn rewind(&mut self, target_offset: usize) -> bool {
        if target_offset < self.to_offset {
            self.ensure_copied_out();
            return true;
        }
        false
    }

    /// Borrow the `[0..to_offset]` float slice (either zero-copy from `source_buffer` or from `copied_out`).
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        if let Some(owned) = &self.copied_out {
            owned.as_slice()
        } else {
            let elem_len = self
                .to_offset
                .saturating_mul(self.floats_per_token)
                .min(self.source_buffer.len());
            self.source_buffer.get(..elem_len).unwrap_or(&[])
        }
    }
}
