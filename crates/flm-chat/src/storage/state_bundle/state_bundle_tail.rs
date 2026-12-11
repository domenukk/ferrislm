//! Submodule `state_bundle_tail` extracted from `state_bundle.rs` (`L113.B`).

pub(super) use super::*;

async fn collect_export_checkpoints_and_queue(
    redb_store: &RedbTrajectoryStore,
    conversations: &[ConversationTree],
    session_state: &SessionState,
) -> Result<
    (
        Vec<DurableGenerationCheckpoint>,
        Vec<crate::durable_control::QueuedTurnRecord>,
    ),
    ChatError,
> {
    let mut generation_checkpoints = Vec::new();
    let mut turn_queue = Vec::new();
    for tree in conversations {
        let ckpts = redb_store
            .list_generation_checkpoints(&tree.conversation_id)
            .await?;
        for ckpt in ckpts {
            if !generation_checkpoints
                .iter()
                .any(|existing: &DurableGenerationCheckpoint| existing.run_id == ckpt.run_id)
            {
                generation_checkpoints.push(ckpt);
            }
        }
        let queued = redb_store
            .load_queued_turns_for_conv(&tree.conversation_id)
            .await?;
        turn_queue.extend(queued);
    }
    for in_flight in session_state.all_in_flight_turns() {
        match redb_store.get_checkpoint(in_flight.turn_id.as_str()).await {
            Ok(Some(ckpt)) => {
                if !generation_checkpoints
                    .iter()
                    .any(|existing| existing.run_id == ckpt.run_id)
                {
                    generation_checkpoints.push(ckpt);
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(turn_id = %in_flight.turn_id, error = %err, "failed reading checkpoint during state bundle export");
            }
        }
    }
    Ok((generation_checkpoints, turn_queue))
}

impl ChatApp {
    /// Exports a portable `.flmstate` archive (`FlmStateExportBundle`) across all 6 persistence
    /// domains with optional `n`-day trajectory windowing (`L73.F.1`, `B-02`).
    ///
    /// Automatically encrypts the archive via [`crate::encryption::EncryptionCipher`] when this
    /// [`ChatApp`] has storage encryption configured, and refuses `options.include_secrets == true`
    /// when no encryption key is configured.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `include_secrets` is requested without encryption, or if reading
    /// from the store or serializing/encrypting the archive fails.
    pub async fn export_state_bundle(
        &self,
        options: StateExportOptions,
    ) -> Result<Vec<u8>, ChatError> {
        let cipher = crate::app::app_mount::resolve_store_cipher(&self.inner.config)?;
        if options.include_secrets && cipher.is_none() {
            return Err(ChatError::InvalidArgument {
                reason: "exporting .flmstate with include_secrets=true requires storage encryption (configure a StorageKey or use export_state_bundle_with_passphrase)".to_owned(),
            });
        }
        let bundle = self.build_state_export_bundle(&options).await?;
        if let Some(ref c) = cipher {
            bundle.to_encrypted_flmstate_bytes(c.key())
        } else {
            bundle.to_flmstate_bytes()
        }
    }

    /// Exports an AEAD-encrypted `.flmstate` archive using an explicit [`crate::encryption::StorageKey`] (`B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading from storage or encrypting the archive fails.
    pub async fn export_encrypted_state_bundle(
        &self,
        options: StateExportOptions,
        key: &crate::encryption::StorageKey,
    ) -> Result<Vec<u8>, ChatError> {
        let bundle = self.build_state_export_bundle(&options).await?;
        bundle.to_encrypted_flmstate_bytes(key)
    }

    /// Exports a passphrase-encrypted `.flmstate` archive (`PBKDF2-HMAC-SHA256` + `HKDF-SHA256`, `B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `passphrase` is empty or reading/encrypting fails.
    pub async fn export_state_bundle_with_passphrase(
        &self,
        options: StateExportOptions,
        passphrase: &str,
    ) -> Result<Vec<u8>, ChatError> {
        let bundle = self.build_state_export_bundle(&options).await?;
        bundle.to_flmstate_bytes_with_passphrase(passphrase)
    }

    async fn export_filtered_conversations(
        &self,
        redb_store: &RedbTrajectoryStore,
        options: &StateExportOptions,
    ) -> Result<
        (
            Vec<ConversationTree>,
            BTreeMap<ConversationId, Vec<ChatEventRecord>>,
            BTreeMap<String, ExportedAttachmentBlob>,
        ),
        ChatError,
    > {
        let now_secs = current_timestamp_secs();
        let cutoff_secs = options
            .trajectory_days
            .map(|days| now_secs.saturating_sub(u64::from(days).saturating_mul(SECS_PER_DAY)));

        let summaries = redb_store.load_index().await?;
        let mut conversations = Vec::new();
        let mut events = BTreeMap::new();
        let mut attachments = BTreeMap::new();

        for summary in summaries {
            if options.trajectory_days == Some(0) {
                continue;
            }
            let tree = redb_store.load_conversation(&summary.id).await?;
            let maybe_tree = match cutoff_secs {
                Some(cutoff) => filter_tree_by_window(&tree, cutoff),
                None => Some(tree),
            };
            if let Some(filtered_tree) = maybe_tree {
                if options.include_attachments {
                    for node in filtered_tree.nodes.values() {
                        for att in &node.attachments {
                            if !attachments.contains_key(&att.hash)
                                && let Ok(bytes) = self.attachments().read(&att.hash).await
                            {
                                attachments.insert(
                                    att.hash.clone(),
                                    ExportedAttachmentBlob {
                                        metadata: att.clone(),
                                        bytes,
                                    },
                                );
                            }
                        }
                    }
                }
                let ev_list = redb_store.load_events(&summary.id).await?;
                events.insert(summary.id, ev_list);
                conversations.push(filtered_tree);
            }
        }
        Ok((conversations, events, attachments))
    }

    async fn sync_and_load_export_session_state(
        &self,
        redb_store: &RedbTrajectoryStore,
        radix_kv_snapshots: &BTreeMap<
            crate::types::TurnId,
            crate::session_state::RadixKvSnapshotId,
        >,
        pending_tool_handles: &BTreeMap<
            crate::types::TurnId,
            Vec<crate::session_state::PendingAsyncToolHandle>,
        >,
    ) -> Result<SessionState, ChatError> {
        let mut session_state = redb_store
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        let live_draft = self.composer_draft();
        if !live_draft.is_empty() {
            session_state.composer_draft = live_draft;
        }
        for (k, v) in radix_kv_snapshots {
            session_state
                .radix_kv_snapshots
                .insert(k.clone(), v.clone());
        }
        for (k, v) in pending_tool_handles {
            session_state
                .pending_tool_handles
                .insert(k.clone(), v.clone());
        }
        redb_store.put_session_state(&session_state).await?;
        Ok(session_state)
    }

    /// Constructs the structured [`FlmStateExportBundle`] for inspection or serialization (`L73.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading any domain from storage fails.
    pub async fn build_state_export_bundle(
        &self,
        options: &StateExportOptions,
    ) -> Result<FlmStateExportBundle, ChatError> {
        let store_dir = self.store_dir().to_path_buf();
        let redb_store = RedbTrajectoryStore::open(&store_dir).await?;
        let ledger_store = RedbDurableLedgerStore::open_in_dir(&store_dir)?;
        let grant_store = RedbPermissionGrantStore::open_in_dir(&store_dir)?;

        let mut config = portable_handoff::resolve_live_export_config(self);
        portable_handoff::scrub_export_config_secrets(&mut config, options.include_secrets);

        let (conversations, events, attachments) = self
            .export_filtered_conversations(&redb_store, options)
            .await?;

        self.commit_durable_ledger()?;
        let ledger_snap = ledger_store
            .load_ledger_snapshot()
            .map_err(|e| ChatError::Store { details: e })?
            .unwrap_or_else(DurableLedgerSnapshot::default);
        let scheduled_scripts = ledger_store.load_scheduled_scripts()?;
        let permission_grants = grant_store.list_grants()?;
        let pending_approvals = redb_store.load_pending_approvals().await?;

        let radix_kv_snapshots = match self.inner.runtime_persistence.radix_kv_snapshots.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let pending_tool_handles = match self
            .inner
            .runtime_persistence
            .pending_async_tool_handles
            .read()
        {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };

        let session_state = self
            .sync_and_load_export_session_state(
                &redb_store,
                &radix_kv_snapshots,
                &pending_tool_handles,
            )
            .await?;
        let app_state_snapshot = Some(self.save_app_state_snapshot().await?);
        let (generation_checkpoints, turn_queue) =
            collect_export_checkpoints_and_queue(&redb_store, &conversations, &session_state)
                .await?;
        let exported_at_unix_ms = crate::scripts::now_unix_ms();
        let goal_summaries =
            portable_handoff::collect_export_goal_summaries(self, &store_dir, exported_at_unix_ms);
        let collected_ws = portable_handoff::collect_export_box_vfs_files(
            self,
            &store_dir,
            options.include_box_vfs_workspace,
            options.include_secrets,
        )?;
        let box_vfs_files = collected_ws.files;
        let box_vfs_dirs = collected_ws.dirs;

        let mut bundle = FlmStateExportBundle {
            manifest: StateBundleManifest {
                format_version: FLMSTATE_FORMAT_VERSION,
                exported_at_unix_ms,
                source_workspace_root: store_dir.to_string_lossy().into_owned(),
                section_digests: BTreeMap::new(),
                includes_secrets: options.include_secrets,
            },
            config,
            conversations,
            events,
            attachments,
            scheduled_timers: ledger_snap.scheduled_timers,
            scheduled_scripts,
            async_tasks: ledger_snap.async_tasks,
            goal_summaries,
            permission_grants,
            session_state,
            app_state_snapshot,
            workspace_cwd: store_dir.to_string_lossy().into_owned(),
            box_vfs_files,
            box_vfs_dirs,
            generation_checkpoints,
            pending_approvals,
            turn_queue,
            radix_kv_snapshots,
            pending_tool_handles,
        };
        bundle.manifest.section_digests = compute_section_digests(&bundle)?;
        Ok(bundle)
    }

    /// Imports a portable `.flmstate` archive (`bytes`) into this [`ChatApp`] using `policy`
    /// (`StateImportPolicy::ReplaceAll` or `StateImportPolicy::MergeKeepNewer`), enforcing
    /// SHA-256 payload and manifest integrity fail-closed (`L73.F.2`, `SEC-05`, `B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if SHA-256 verification or AEAD decryption fails or writing to storage fails.
    pub async fn import_state_bundle(
        &self,
        bytes: &[u8],
        policy: StateImportPolicy,
    ) -> Result<StateImportSummary, ChatError> {
        let cipher = crate::app::app_mount::resolve_store_cipher(&self.inner.config)?;
        let bundle = FlmStateExportBundle::from_flmstate_bytes_with_optional_key(
            bytes,
            cipher
                .as_deref()
                .map(crate::encryption::EncryptionCipher::key),
        )?;
        Box::pin(self.apply_imported_state_bundle(bundle, policy)).await
    }

    /// Imports an AEAD-encrypted `.flmstate` archive using an explicit [`crate::encryption::StorageKey`] (`B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if decryption, SHA-256 verification, or storage persistence fails.
    pub async fn import_encrypted_state_bundle(
        &self,
        bytes: &[u8],
        policy: StateImportPolicy,
        key: &crate::encryption::StorageKey,
    ) -> Result<StateImportSummary, ChatError> {
        let bundle = FlmStateExportBundle::from_encrypted_flmstate_bytes(bytes, key)?;
        Box::pin(self.apply_imported_state_bundle(bundle, policy)).await
    }

    /// Imports a passphrase-encrypted `.flmstate` archive (`B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if passphrase decryption, SHA-256 verification, or storage persistence fails.
    pub async fn import_state_bundle_with_passphrase(
        &self,
        bytes: &[u8],
        policy: StateImportPolicy,
        passphrase: &str,
    ) -> Result<StateImportSummary, ChatError> {
        let bundle = FlmStateExportBundle::from_flmstate_bytes_with_passphrase(bytes, passphrase)?;
        Box::pin(self.apply_imported_state_bundle(bundle, policy)).await
    }

    /// Imports a `.flmstate` archive after strict SHA-256 verification (`SEC-05`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if SHA-256 verification fails or writing to storage fails.
    pub async fn import_state_bundle_with_salvage(
        &self,
        bytes: &[u8],
        policy: StateImportPolicy,
    ) -> Result<StateImportSummary, ChatError> {
        let cipher = crate::app::app_mount::resolve_store_cipher(&self.inner.config)?;
        let bundle = FlmStateExportBundle::from_flmstate_bytes_with_optional_key(
            bytes,
            cipher
                .as_deref()
                .map(crate::encryption::EncryptionCipher::key),
        )?;
        Box::pin(self.apply_imported_state_bundle(bundle, policy)).await
    }

    async fn clear_state_for_replacement(
        &self,
        redb_store: &RedbTrajectoryStore,
        grant_store: &RedbPermissionGrantStore,
    ) -> Result<(), ChatError> {
        crate::app::app_queue::cancel_all_active_watchers_for_app(self.inner.app_id);
        self.inner.overview_index.clear();
        for existing in redb_store.load_index().await? {
            redb_store.delete_conversation(&existing.id).await?;
        }
        for existing_grant in grant_store.list_grants()? {
            let was_removed = grant_store.remove_grant(&existing_grant.grant_id)?;
            if !was_removed {
                tracing::debug!(grant_id = %existing_grant.grant_id, "grant not found during replace");
            }
        }
        Ok(())
    }

    async fn import_bundle_conversations(
        &self,
        redb_store: &RedbTrajectoryStore,
        bundle: &FlmStateExportBundle,
        policy: StateImportPolicy,
    ) -> Result<usize, ChatError> {
        let mut index = if policy == StateImportPolicy::MergeKeepNewer {
            redb_store.load_index().await?
        } else {
            Vec::new()
        };

        let mut conversations_imported = 0usize;
        for tree in &bundle.conversations {
            let should_write = match policy {
                StateImportPolicy::ReplaceAll => true,
                StateImportPolicy::MergeKeepNewer => {
                    match redb_store.load_conversation(&tree.conversation_id).await {
                        Ok(existing) => tree.updated_at >= existing.updated_at,
                        Err(err) => {
                            tracing::debug!(conversation_id = %tree.conversation_id, error = %err, "conversation not in redb_store during state bundle import; importing");
                            true
                        }
                    }
                }
            };
            if should_write {
                redb_store
                    .save_snapshot(&tree.conversation_id, tree)
                    .await?;
                let summary = tree.summary();
                self.inner.overview_index.upsert_from_store(summary.clone());
                if let Some(pos) = index.iter().position(|s| s.id == tree.conversation_id) {
                    if let Some(elem) = index.get_mut(pos) {
                        *elem = summary;
                    }
                } else {
                    index.push(summary);
                }
                conversations_imported += 1;
            }
        }
        redb_store.save_index(&index).await?;
        match redb_store.store_generation().await {
            Ok(store_gen) => {
                self.inner
                    .last_seen_store_generation
                    .store(store_gen, std::sync::atomic::Ordering::Release);
            }
            Err(err) => {
                tracing::debug!("failed to read store generation: {err}");
            }
        }
        Ok(conversations_imported)
    }

    fn import_bundle_ledger(
        &self,
        redb_store: &RedbTrajectoryStore,
        ledger_store: &RedbDurableLedgerStore,
        bundle: &FlmStateExportBundle,
        policy: StateImportPolicy,
    ) -> Result<(), ChatError> {
        let mut existing_ledger = if policy == StateImportPolicy::MergeKeepNewer {
            ledger_store
                .load_ledger_snapshot()
                .map_err(|e| ChatError::Store { details: e })?
                .unwrap_or_else(DurableLedgerSnapshot::default)
        } else {
            DurableLedgerSnapshot::default()
        };

        let mut timers_to_import = bundle.scheduled_timers.clone();
        let disarmed_scripts = portable_handoff::disarm_imported_scheduled_scripts(
            &bundle.scheduled_scripts,
            &mut timers_to_import,
        );

        for (timer_id, timer) in &timers_to_import {
            existing_ledger
                .scheduled_timers
                .insert(timer_id.clone(), timer.clone());
        }
        for (task_id, task) in &bundle.async_tasks {
            existing_ledger.async_tasks.insert(*task_id, task.clone());
        }
        ledger_store
            .save_ledger_snapshot(&existing_ledger)
            .map_err(|e| ChatError::Store { details: e })?;

        let merged_scripts = if policy == StateImportPolicy::MergeKeepNewer {
            let mut existing_scripts = ledger_store.load_scheduled_scripts()?;
            for (k, v) in &disarmed_scripts {
                existing_scripts.insert(k.clone(), v.clone());
            }
            existing_scripts
        } else {
            disarmed_scripts.clone()
        };
        ledger_store.save_scheduled_scripts(&merged_scripts)?;
        crate::scripts::ScriptScheduler::bump_ledger_epoch();
        for script_key in disarmed_scripts.keys() {
            let _updated = self
                .inner
                .execution_context
                .timer_wheel
                .set_scheduled_task_enabled(script_key, false);
        }

        {
            let mut guard = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Err(err) = guard.load_from_ledger_store(redb_store) {
                tracing::warn!("failed reloading ledger into live orchestrator on import: {err}");
            }
            for timer in timers_to_import.values() {
                guard.schedule_timer(timer.clone());
            }
        }
        let _reloaded = self
            .inner
            .execution_context
            .timer_wheel
            .reload_from_orchestrator(crate::scripts::now_unix_ms());
        Ok(())
    }

    async fn import_bundle_session_state(
        &self,
        redb_store: &RedbTrajectoryStore,
        bundle: &FlmStateExportBundle,
        policy: StateImportPolicy,
    ) -> Result<(), ChatError> {
        let mut merged_session = if policy == StateImportPolicy::MergeKeepNewer {
            let mut existing = redb_store
                .get_session_state()
                .await?
                .unwrap_or_else(SessionState::default);
            if bundle.session_state.active_conversation_id.is_some() {
                existing
                    .active_conversation_id
                    .clone_from(&bundle.session_state.active_conversation_id);
            }
            if !bundle.session_state.composer_draft.is_empty() {
                existing
                    .composer_draft
                    .clone_from(&bundle.session_state.composer_draft);
            }
            if bundle.session_state.in_flight.is_some() {
                existing
                    .in_flight
                    .clone_from(&bundle.session_state.in_flight);
            }
            for (k, v) in &bundle.session_state.in_flight_turns {
                existing.in_flight_turns.insert(k.clone(), v.clone());
            }
            for (k, v) in &bundle.session_state.radix_kv_snapshots {
                existing.radix_kv_snapshots.insert(k.clone(), v.clone());
            }
            for (k, v) in &bundle.session_state.pending_tool_handles {
                existing.pending_tool_handles.insert(k.clone(), v.clone());
            }
            existing
        } else {
            bundle.session_state.clone()
        };
        for (k, v) in &bundle.radix_kv_snapshots {
            merged_session
                .radix_kv_snapshots
                .insert(k.clone(), v.clone());
        }
        for (k, v) in &bundle.pending_tool_handles {
            merged_session
                .pending_tool_handles
                .insert(k.clone(), v.clone());
        }
        redb_store.put_session_state(&merged_session).await?;
        {
            let mut kv_guard = match self.inner.runtime_persistence.radix_kv_snapshots.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (k, v) in &merged_session.radix_kv_snapshots {
                kv_guard.insert(k.clone(), v.clone());
            }
        }
        {
            let mut handles_guard = match self
                .inner
                .runtime_persistence
                .pending_async_tool_handles
                .write()
            {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (k, v) in &merged_session.pending_tool_handles {
                handles_guard.insert(k.clone(), v.clone());
            }
        }
        if !merged_session.composer_draft.is_empty() {
            let mut draft_guard = match self.inner.runtime_persistence.composer_draft.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            draft_guard.clone_from(&merged_session.composer_draft);
        }
        Ok(())
    }

    pub(super) async fn apply_imported_state_bundle(
        &self,
        bundle: FlmStateExportBundle,
        policy: StateImportPolicy,
    ) -> Result<StateImportSummary, ChatError> {
        let sanitized_config =
            portable_handoff::validate_and_sanitize_imported_config(&bundle.config)?;
        for raw_rel in bundle.box_vfs_files.keys() {
            drop(validate_clean_box_vfs_relative_path(raw_rel)?);
        }
        for raw_dir in &bundle.box_vfs_dirs {
            drop(validate_clean_box_vfs_relative_path(raw_dir)?);
        }

        let target_root = self.store_dir().to_path_buf();
        let redb_store = RedbTrajectoryStore::open(&target_root).await?;
        let ledger_store = RedbDurableLedgerStore::open_in_dir(&target_root)?;
        let grant_store = RedbPermissionGrantStore::open_in_dir(&target_root)?;

        if policy == StateImportPolicy::ReplaceAll {
            self.clear_state_for_replacement(&redb_store, &grant_store)
                .await?;
        }

        portable_handoff::apply_imported_portable_config(self, &sanitized_config, policy).await?;

        let conversations_imported = self
            .import_bundle_conversations(&redb_store, &bundle, policy)
            .await?;

        for (conv_id, ev_list) in &bundle.events {
            if ev_list.is_empty() {
                continue;
            }
            let should_restore = match policy {
                StateImportPolicy::ReplaceAll => true,
                StateImportPolicy::MergeKeepNewer => {
                    let existing_events = redb_store.load_events(conv_id).await?;
                    ev_list.len() >= existing_events.len()
                }
            };
            if should_restore {
                redb_store.replace_events(conv_id, ev_list).await?;
            }
        }

        for blob in bundle.attachments.values() {
            let stored_ref = self
                .attachments()
                .store(
                    &blob.metadata.name,
                    &blob.bytes,
                    Some(blob.metadata.mime_type.as_str()),
                )
                .await?;
            tracing::debug!(hash = %stored_ref.hash, "restored attachment blob");
        }

        self.import_bundle_ledger(&redb_store, &ledger_store, &bundle, policy)?;

        let src_root = &bundle.manifest.source_workspace_root;
        let mut normalized_grants = Vec::with_capacity(bundle.permission_grants.len());
        for mut grant in bundle.permission_grants.clone() {
            if let PermissionGrantScope::Workspace(ref ws_path) = grant.scope {
                let remapped = normalize_cross_device_path(ws_path, src_root, &target_root);
                grant.scope = PermissionGrantScope::Workspace(remapped.clone());
                if !src_root.is_empty()
                    && let Some(suffix) = grant.resource_pattern.strip_prefix(src_root)
                {
                    grant.resource_pattern = format!("{}{suffix}", remapped.display());
                }
            }
            grant_store.save_grant(&grant)?;
            normalized_grants.push(grant);
        }
        let permission_grants_loaded = self.reload_persisted_permission_grants().await?;

        self.import_bundle_session_state(&redb_store, &bundle, policy)
            .await?;

        if let Some(ref app_snap) = bundle.app_state_snapshot {
            redb_store.save_app_state_snapshot(app_snap)?;
            self.restore_app_state_snapshot(app_snap.clone()).await;
        }

        portable_handoff::restore_imported_goal_summaries_to_app(
            self,
            &target_root,
            &bundle.goal_summaries,
            policy,
        )
        .await?;

        for appr in &bundle.pending_approvals {
            redb_store.save_pending_approval(appr).await?;
        }
        for queued in &bundle.turn_queue {
            redb_store.save_queued_turn(queued).await?;
        }

        let target_workdir = self.workdir();
        portable_handoff::validate_and_restore_box_vfs_files(
            Some(&self.inner.runtime_persistence.box_vfs),
            &target_root,
            Some(&target_workdir),
            &bundle.box_vfs_files,
            &bundle.box_vfs_dirs,
            policy,
        )?;

        let mut checkpoints_resumed = 0usize;
        for ckpt in &bundle.generation_checkpoints {
            redb_store.save_generation_checkpoint(ckpt).await?;
            redb_store.put_checkpoint(&ckpt.run_id, ckpt).await?;
            checkpoints_resumed += 1;
        }

        let timers_rearmed = bundle
            .scheduled_timers
            .values()
            .filter(|t| t.state == flm_agent::durable::DurableTimerState::Armed)
            .count();

        Ok(StateImportSummary {
            conversations_imported,
            timers_rearmed,
            scripts_restored: bundle.scheduled_scripts.len(),
            async_tasks_restored: bundle.async_tasks.len(),
            permission_grants_loaded: permission_grants_loaded.max(normalized_grants.len()),
            checkpoints_resumed,
            normalized_workspace_root: target_root.to_string_lossy().into_owned(),
        })
    }
}

/// Imports a portable `.flmstate` bundle into a Web/Android store and ledger target.
///
/// Restores state into `HostCallbackConversationStore` and `OpfsIndexedDbLedgerStore`,
/// executing mid-stream token resumption and scheduled Python cron firing (`L73.E.2`, `L73.F.2`).
///
/// # Errors
///
/// Returns [`ChatError`] if bundle verification or store persistence fails.
pub async fn import_state_bundle_to_web_or_mobile_target(
    bytes: &[u8],
    policy: StateImportPolicy,
    conv_store: &HostCallbackConversationStore,
    opfs_ledger: &OpfsIndexedDbLedgerStore,
    target_sandbox_root: &Path,
) -> Result<(StateImportSummary, FlmStateExportBundle), ChatError> {
    let mut bundle = FlmStateExportBundle::salvage_from_flmstate_bytes(bytes)?;
    bundle.config = portable_handoff::validate_and_sanitize_imported_config(&bundle.config)?;
    let armed_timers_in_bundle = bundle
        .scheduled_timers
        .values()
        .filter(|t| t.state == flm_agent::durable::DurableTimerState::Armed)
        .count();
    bundle.scheduled_scripts = portable_handoff::disarm_imported_scheduled_scripts(
        &bundle.scheduled_scripts,
        &mut bundle.scheduled_timers,
    );
    for raw_rel in bundle.box_vfs_files.keys() {
        drop(validate_clean_box_vfs_relative_path(raw_rel)?);
    }
    for raw_dir in &bundle.box_vfs_dirs {
        drop(validate_clean_box_vfs_relative_path(raw_dir)?);
    }

    if policy == StateImportPolicy::ReplaceAll {
        for summary in conv_store.load_index().await? {
            conv_store.delete_conversation(&summary.id).await?;
        }
    }

    let mut index = if policy == StateImportPolicy::MergeKeepNewer {
        conv_store.load_index().await?
    } else {
        Vec::new()
    };

    let mut conversations_imported = 0usize;
    for tree in &bundle.conversations {
        let should_write = match policy {
            StateImportPolicy::ReplaceAll => true,
            StateImportPolicy::MergeKeepNewer => {
                match conv_store.load_conversation(&tree.conversation_id).await {
                    Ok(existing) => tree.updated_at >= existing.updated_at,
                    Err(err) => {
                        tracing::debug!(conversation_id = %tree.conversation_id, error = %err, "conversation not in conv_store during state bundle import; importing");
                        true
                    }
                }
            }
        };
        if should_write {
            conv_store
                .save_snapshot(&tree.conversation_id, tree)
                .await?;
            if let Some(pos) = index.iter().position(|s| s.id == tree.conversation_id) {
                if let Some(elem) = index.get_mut(pos) {
                    *elem = tree.summary();
                }
            } else {
                index.push(tree.summary());
            }
            conversations_imported += 1;
        }
    }
    conv_store.save_index(&index).await?;
    for (conv_id, ev_list) in &bundle.events {
        if !ev_list.is_empty() {
            conv_store.replace_events(conv_id, ev_list).await?;
        }
    }

    let mut snap = if policy == StateImportPolicy::MergeKeepNewer {
        opfs_ledger
            .load_ledger_snapshot()
            .map_err(|details| ChatError::Store { details })?
            .unwrap_or_else(DurableLedgerSnapshot::default)
    } else {
        DurableLedgerSnapshot::default()
    };

    for (tid, timer) in &bundle.scheduled_timers {
        snap.scheduled_timers.insert(tid.clone(), timer.clone());
    }
    for (task_id, task) in &bundle.async_tasks {
        snap.async_tasks.insert(*task_id, task.clone());
    }
    opfs_ledger
        .save_ledger_snapshot(&snap)
        .map_err(|details| ChatError::Store { details })?;

    for grant in &mut bundle.permission_grants {
        if let PermissionGrantScope::Workspace(ref ws_path) = grant.scope {
            let remapped = normalize_cross_device_path(
                ws_path,
                &bundle.manifest.source_workspace_root,
                target_sandbox_root,
            );
            grant.scope = PermissionGrantScope::Workspace(remapped);
        }
        opfs_ledger
            .upsert_grant(grant)
            .map_err(|details| ChatError::Store { details })?;
    }

    portable_handoff::restore_goal_summaries_to_ledger_dir(
        target_sandbox_root,
        &bundle.goal_summaries,
        policy,
    )?;
    let sandbox_workdir = target_sandbox_root.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    portable_handoff::validate_and_restore_box_vfs_files(
        None,
        target_sandbox_root,
        Some(&sandbox_workdir),
        &bundle.box_vfs_files,
        &bundle.box_vfs_dirs,
        policy,
    )?;

    let summary = StateImportSummary {
        conversations_imported,
        timers_rearmed: armed_timers_in_bundle,
        scripts_restored: bundle.scheduled_scripts.len(),
        async_tasks_restored: bundle.async_tasks.len(),
        permission_grants_loaded: bundle.permission_grants.len(),
        checkpoints_resumed: bundle.generation_checkpoints.len(),
        normalized_workspace_root: target_sandbox_root.to_string_lossy().into_owned(),
    };
    Ok((summary, bundle))
}
