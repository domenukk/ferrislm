//! Submodule `store_tail` extracted from `store.rs` (`L113.B`).

pub(super) use super::*;

#[cfg(not(target_arch = "wasm32"))]
impl FileConversationStore {
    /// Creates a new plaintext `FileConversationStore` rooted at `base_dir`.
    #[must_use]
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            cipher: None,
        }
    }

    /// Creates a new encrypted `FileConversationStore` rooted at `base_dir` using `cipher`.
    #[must_use]
    pub fn new_encrypted(base_dir: impl Into<PathBuf>, cipher: Arc<EncryptionCipher>) -> Self {
        Self {
            base_dir: base_dir.into(),
            cipher: Some(cipher),
        }
    }

    /// Configures the store with an encryption cipher.
    #[must_use]
    pub fn with_cipher(mut self, cipher: Arc<EncryptionCipher>) -> Self {
        self.cipher = Some(cipher);
        self
    }

    /// Configures the store with an encryption key.
    #[must_use]
    pub fn with_key(self, key: StorageKey) -> Self {
        self.with_cipher(Arc::new(EncryptionCipher::new(key)))
    }

    /// Configures the store with a key obtained from a [`KeyProvider`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if the key provider fails.
    pub fn with_key_provider(self, provider: &dyn KeyProvider) -> Result<Self, ChatError> {
        let key = provider.get_key()?;
        Ok(self.with_key(key))
    }

    /// Accesses the active encryption cipher if configured.
    #[must_use]
    pub const fn cipher(&self) -> Option<&Arc<EncryptionCipher>> {
        self.cipher.as_ref()
    }

    /// Accesses the base storage root directory.
    #[must_use]
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub(super) fn index_path(&self) -> PathBuf {
        self.base_dir.join(FILE_INDEX)
    }

    pub(crate) fn conversation_dir(&self, id: &ConversationId) -> PathBuf {
        self.base_dir.join(DIR_CONVERSATIONS).join(id.as_str())
    }

    pub(crate) fn events_path(&self, id: &ConversationId) -> PathBuf {
        self.conversation_dir(id).join(FILE_EVENTS)
    }

    pub(crate) fn snapshot_path(&self, id: &ConversationId) -> PathBuf {
        self.conversation_dir(id).join(FILE_SNAPSHOT)
    }

    /// Checks whether a path exists on disk, logging any error encountered.
    pub(crate) async fn path_exists(path: &Path) -> bool {
        match tokio::fs::try_exists(path).await {
            Ok(exists) => exists,
            Err(err) => {
                tracing::warn!(
                    "failed checking existence of path {}: {err}",
                    path.display()
                );
                false
            }
        }
    }

    pub(super) fn parse_event_line(
        cipher: Option<&EncryptionCipher>,
        trimmed: &str,
    ) -> Result<ChatEventRecord, ChatError> {
        if trimmed.starts_with(ENCRYPTED_LINE_PREFIX) {
            if let Some(c) = cipher {
                let decrypted_json = c.decrypt_line(trimmed)?;
                serde_json::from_str::<ChatEventRecord>(&decrypted_json).map_err(Into::into)
            } else {
                Err(ChatError::DecryptionFailed {
                    details: "encrypted event record found without decryption key configured"
                        .to_owned(),
                })
            }
        } else if cipher.is_some() {
            Err(ChatError::DecryptionFailed {
                details: "unencrypted event record in encrypted store".to_owned(),
            })
        } else {
            serde_json::from_str::<ChatEventRecord>(trimmed).map_err(Into::into)
        }
    }

    /// Loads the snapshot tree from disk if present, or creates a default tree.
    pub(super) async fn load_snapshot_tree(
        cipher: Option<&Arc<EncryptionCipher>>,
        id: &ConversationId,
        snap_path: &Path,
        snap_exists: bool,
    ) -> Result<ConversationTree, ChatError> {
        if !snap_exists {
            return Ok(ConversationTree::new(id.clone(), PresetId::default()));
        }

        let bytes = tokio::fs::read(snap_path).await?;
        let is_enc = EncryptionCipher::is_encrypted_envelope(&bytes);

        let decrypted_bytes = match (cipher, is_enc) {
            (Some(c), true) => c.decrypt(&bytes)?,
            (Some(_), false) => {
                return Err(ChatError::DecryptionFailed {
                    details: format!("snapshot for '{id}' is not an encrypted envelope"),
                });
            }
            (None, true) => {
                return Err(ChatError::DecryptionFailed {
                    details: format!("encrypted snapshot for '{id}' found without encryption key"),
                });
            }
            (None, false) => bytes,
        };
        let payload_bytes = crate::maintenance::decompress_flmz_if_present(&decrypted_bytes)?;

        match serde_json::from_slice::<ConversationTree>(&payload_bytes) {
            Ok(t) => Ok(t),
            Err(err) => {
                if cipher.is_some() {
                    Err(ChatError::DecryptionFailed {
                        details: format!("decrypted snapshot for '{id}' is invalid JSON: {err}"),
                    })
                } else {
                    tracing::warn!(
                        "corrupted snapshot.json for {}: {err}, creating fresh tree",
                        id
                    );
                    Ok(ConversationTree::new(id.clone(), PresetId::default()))
                }
            }
        }
    }

    /// Replays events from `events.jsonl` on top of an existing conversation tree.
    pub(super) async fn replay_events_file(
        cipher: Option<&Arc<EncryptionCipher>>,
        id: &ConversationId,
        events_path: &Path,
        tree: &mut ConversationTree,
    ) -> Result<(), ChatError> {
        let file = tokio::fs::File::open(events_path).await?;
        let mut reader = tokio::io::BufReader::new(file);
        let mut line = String::new();
        let mut byte_offset: usize = 0;
        let mut skipping = tree.last_applied_event_id.is_some();
        let orig_updated_at = tree.updated_at;
        let mut latest_event_ts = orig_updated_at;

        loop {
            line.clear();
            let read_bytes = match reader.read_line(&mut line).await {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(
                        "IO error or non-UTF8 bytes at offset {byte_offset} in events.jsonl for '{id}': {err}. Halting replay at consistent state."
                    );
                    break;
                }
            };

            if read_bytes == 0 {
                break;
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                byte_offset = byte_offset.saturating_add(read_bytes);
                continue;
            }

            let record_res = Self::parse_event_line(cipher.map(Arc::as_ref), trimmed);
            let record = match record_res {
                Ok(r) => r,
                Err(err) => {
                    if cipher.is_some() {
                        return Err(err);
                    }
                    tracing::warn!(
                        "truncated or corrupted JSON at offset {byte_offset} in events.jsonl for '{id}': {err}. Halting replay at last consistent state."
                    );
                    break;
                }
            };

            if skipping {
                if let Some(last_id) = &tree.last_applied_event_id
                    && record.id == *last_id
                {
                    skipping = false;
                }
                byte_offset = byte_offset.saturating_add(read_bytes);
                continue;
            }

            if let Err(apply_err) = tree.apply_event_to_active_message(&record.event) {
                tracing::warn!(
                    "failed to apply event {:?} to tree at offset {byte_offset}: {apply_err}",
                    record.event
                );
            }
            if record.timestamp > 0 {
                latest_event_ts = latest_event_ts.max(record.timestamp);
            }
            tree.last_applied_event_id = Some(record.id);
            byte_offset = byte_offset.saturating_add(read_bytes);
        }

        tree.updated_at = latest_event_ts;
        Ok(())
    }

    /// Atomically writes content to `target` via a temporary file, fsync, and atomic rename.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if writing, syncing, or renaming the temporary file fails.
    pub async fn atomic_write_file(target: &Path, content: &[u8]) -> Result<(), ChatError> {
        atomic_write_file(target, content).await
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ConversationStore for FileConversationStore {
    fn load_index(&self) -> StoreFuture<'_, Vec<ConversationSummary>> {
        Box::pin(async move {
            let path = self.index_path();
            let mut summaries = if Self::path_exists(&path).await {
                match tokio::fs::read(&path).await {
                    Ok(bytes) if !bytes.is_empty() => {
                        let is_enc = EncryptionCipher::is_encrypted_envelope(&bytes);
                        let payload_bytes = match (self.cipher.as_deref(), is_enc) {
                            (Some(c), true) => c.decrypt(&bytes)?,
                            (Some(_), false) => {
                                return Err(ChatError::DecryptionFailed {
                                    details: format!(
                                        "index.json at '{}' is not an encrypted envelope",
                                        path.display()
                                    ),
                                });
                            }
                            (None, true) => {
                                return Err(ChatError::DecryptionFailed {
                                    details: format!(
                                        "encrypted index.json at '{}' found without encryption key",
                                        path.display()
                                    ),
                                });
                            }
                            (None, false) => bytes,
                        };
                        match serde_json::from_slice::<Vec<ConversationSummary>>(&payload_bytes) {
                            Ok(s) => s,
                            Err(err) if self.cipher.is_some() => {
                                return Err(ChatError::DecryptionFailed {
                                    details: format!("decrypted index.json is invalid JSON: {err}"),
                                });
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "corrupted index.json at {}: {err}, rebuilding from conversations directory",
                                    path.display()
                                );
                                Vec::new()
                            }
                        }
                    }
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };

            let convs_root = self.base_dir.join(DIR_CONVERSATIONS);
            if Self::path_exists(&convs_root).await
                && let Ok(mut dir) = tokio::fs::read_dir(&convs_root).await
            {
                while let Ok(Some(entry)) = dir.next_entry().await {
                    let is_dir = match entry.file_type().await {
                        Ok(ft) => ft.is_dir(),
                        Err(err) => {
                            let entry_path = entry.path();
                            tracing::debug!(path = %entry_path.display(), error = %err, "failed checking file_type while scanning legacy conversations/");
                            false
                        }
                    };
                    if is_dir && let Some(name) = entry.file_name().to_str() {
                        let cid = ConversationId::new(name);
                        if !summaries.iter().any(|s| s.id == cid)
                            && let Ok(tree) = self.load_conversation(&cid).await
                        {
                            summaries.push(tree.summary());
                        }
                    }
                }
            }
            Ok(summaries)
        })
    }

    fn save_index<'a>(&'a self, summaries: &'a [ConversationSummary]) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let path = self.index_path();
            let json_bytes = serde_json::to_vec_pretty(summaries)?;
            let to_write = if let Some(c) = &self.cipher {
                c.encrypt(&json_bytes)?
            } else {
                json_bytes
            };
            Self::atomic_write_file(&path, &to_write).await
        })
    }

    fn load_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        Box::pin(async move {
            let snap_path = self.snapshot_path(id);
            let events_path = self.events_path(id);

            let snap_exists = Self::path_exists(&snap_path).await;
            let events_exists = Self::path_exists(&events_path).await;

            if !snap_exists && !events_exists {
                return Err(ChatError::ConversationNotFound { id: id.clone() });
            }

            let mut tree =
                Self::load_snapshot_tree(self.cipher.as_ref(), id, &snap_path, snap_exists).await?;

            if events_exists {
                Self::replay_events_file(self.cipher.as_ref(), id, &events_path, &mut tree).await?;
            }

            if let Err(inv_err) = tree.validate_invariants() {
                tracing::warn!(
                    "reconstructed tree for '{id}' violated invariant ({inv_err}), continuing with best effort"
                );
            }

            Ok(tree)
        })
    }

    fn save_snapshot<'a>(
        &'a self,
        id: &'a ConversationId,
        tree: &'a ConversationTree,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let path = self.snapshot_path(id);
            let json_bytes = serde_json::to_vec_pretty(tree)?;
            let to_write = if let Some(c) = &self.cipher {
                c.encrypt(&json_bytes)?
            } else {
                json_bytes
            };
            Self::atomic_write_file(&path, &to_write).await
        })
    }

    fn append_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            if events.is_empty() {
                return Ok(());
            }

            let conv_dir = self.conversation_dir(id);
            tokio::fs::create_dir_all(&conv_dir).await?;

            let path = self.events_path(id);
            let mut file = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .await?;

            for record in events {
                let mut line = if let Some(c) = &self.cipher {
                    let json_record = serde_json::to_string(record)?;
                    c.encrypt_line(&json_record)?
                } else {
                    serde_json::to_string(record)?
                };
                line.push('\n');
                file.write_all(line.as_bytes()).await?;
            }

            file.sync_all().await?;
            Ok(())
        })
    }

    fn load_events<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, Vec<ChatEventRecord>> {
        Box::pin(async move {
            let path = self.events_path(id);
            if !Self::path_exists(&path).await {
                return Ok(Vec::new());
            }

            let file = tokio::fs::File::open(&path).await?;
            let mut reader = tokio::io::BufReader::new(file);
            let mut line = String::new();
            let mut records = Vec::new();
            let mut byte_offset: usize = 0;

            loop {
                line.clear();
                let read_bytes = match reader.read_line(&mut line).await {
                    Ok(n) => n,
                    Err(err) => {
                        tracing::warn!(
                            "non-UTF8 or truncated bytes at offset {byte_offset} in events.jsonl for '{id}': {err}"
                        );
                        break;
                    }
                };

                if read_bytes == 0 {
                    break;
                }

                let trimmed = line.trim();
                if trimmed.is_empty() {
                    byte_offset = byte_offset.saturating_add(read_bytes);
                    continue;
                }

                match Self::parse_event_line(self.cipher.as_deref(), trimmed) {
                    Ok(record) => records.push(record),
                    Err(err) => {
                        if self.cipher.is_some() {
                            return Err(err);
                        }
                        tracing::warn!(
                            "truncated JSON at offset {byte_offset} in events.jsonl for '{id}': {err}"
                        );
                        break;
                    }
                }

                byte_offset = byte_offset.saturating_add(read_bytes);
            }

            Ok(records)
        })
    }

    fn replace_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        let (path, events, cipher) = (self.events_path(id), events.to_vec(), self.cipher.clone());
        Box::pin(async move {
            let mut buf = Vec::new();
            for rec in &events {
                let line = match &cipher {
                    Some(c) => c.encrypt_line(&serde_json::to_string(rec)?)?,
                    None => serde_json::to_string(rec)?,
                };
                buf.extend_from_slice(line.as_bytes());
                buf.push(b'\n');
            }
            Self::atomic_write_file(&path, &buf).await
        })
    }

    fn delete_conversation<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let dir = self.conversation_dir(id);
            if Self::path_exists(&dir).await {
                tokio::fs::remove_dir_all(&dir).await?;
            }

            let summaries = self.load_index().await?;
            let filtered: Vec<ConversationSummary> =
                summaries.into_iter().filter(|s| s.id != *id).collect();
            self.save_index(&filtered).await?;

            Ok(())
        })
    }

    fn run_maintenance<'a>(
        &'a self,
        config: &'a flm_config::SessionConfig,
        now_secs: u64,
    ) -> StoreFuture<'a, crate::maintenance::MaintenanceReport> {
        Box::pin(Self::run_maintenance(self, config, now_secs))
    }

    fn enforce_retention(&self, retention_days: u32, now_secs: u64) -> StoreFuture<'_, usize> {
        Box::pin(Self::enforce_retention(self, retention_days, now_secs))
    }
}
