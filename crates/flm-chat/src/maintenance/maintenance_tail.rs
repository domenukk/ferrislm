//! Submodule `maintenance_tail` extracted from `maintenance.rs` (`L113.B`).

pub(super) use super::*;

#[cfg(not(target_arch = "wasm32"))]
impl RedbTrajectoryStore {
    /// Saves `tree` into [`TABLE_SNAPSHOTS`] sealed inside an `FLMZ` zlib-compressed envelope.
    ///
    /// # Errors
    /// Returns [`ChatError`] if encoding or writing fails.
    pub async fn save_compressed_snapshot(
        &self,
        id: &ConversationId,
        tree: &ConversationTree,
    ) -> Result<(), ChatError> {
        let id = id.as_str().to_owned();
        let tree = tree.clone();
        self.write("save compressed snapshot", move |txn, codec| {
            let bytes = codec.encode_compressed(&tree)?;
            txn.open_table(TABLE_SNAPSHOTS)
                .map_err(|err| store_error("open snapshots", err))?
                .insert(id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("put compressed snapshot", err))?;
            Ok(())
        })
        .await
    }

    /// Returns `true` in $O(1)$ if the persisted snapshot for `id` is stored in an `FLMZ` compressed envelope.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading [`TABLE_SNAPSHOTS`] fails.
    pub async fn is_snapshot_compressed(&self, id: &ConversationId) -> Result<bool, ChatError> {
        let id = id.as_str().to_owned();
        self.read("check snapshot compression", move |txn, codec| {
            let table = txn
                .open_table(TABLE_SNAPSHOTS)
                .map_err(|err| store_error("open snapshots", err))?;
            let Some(val) = table
                .get(id.as_str())
                .map_err(|err| store_error("get snapshot", err))?
            else {
                return Ok(false);
            };
            Ok(codec.is_raw_flmz_compressed(val.value()))
        })
        .await
    }

    /// Runs scalable batched trajectory maintenance (`compress`, `retention`, `artifact cleanup`, `attachment GC`)
    /// relative to current system time.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn run_maintenance_now(
        &self,
        config: &SessionConfig,
    ) -> Result<MaintenanceReport, ChatError> {
        self.run_maintenance(config, crate::types::current_timestamp_secs())
            .await
    }

    /// Runs scalable batched trajectory maintenance (`compress`, `retention`, `artifact cleanup`, `attachment GC`).
    ///
    /// Scales to 100,000+ conversations by:
    /// 1. Planning removals and compactions in $O(N \log N)$ over [`ConversationSummary`] headers without loading trees,
    /// 2. Executing bounded B-tree range deletions (`(id, 0)..=(id, u64::MAX)`) in chunks of `maintenance_batch_size`,
    /// 3. Skipping already-compressed conversations in $O(1)$ via raw `FLMZ` header inspection,
    /// 4. Streaming at most 1 [`ConversationTree`] in memory at a time during compression and attachment GC.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn run_maintenance(
        &self,
        config: &SessionConfig,
        now_secs: u64,
    ) -> Result<MaintenanceReport, ChatError> {
        let cfg_clone = config.clone();
        let (plan, scanned_count) = self
            .read("build maintenance plan", move |txn, codec| {
                let meta = txn
                    .open_table(TABLE_META)
                    .map_err(|err| store_error("open meta", err))?;
                let summaries: Vec<ConversationSummary> = match meta
                    .get(META_INDEX_KEY)
                    .map_err(|err| store_error("get index", err))?
                {
                    Some(b) => codec.decode("meta", b.value())?,
                    None => Vec::new(),
                };
                let scanned = summaries.len();
                if summaries.is_empty() {
                    return Ok((MaintenancePlan::default(), 0));
                }

                let mut protected_ids = HashSet::new();
                let session_tbl = txn
                    .open_table(TABLE_SESSION_STATE)
                    .map_err(|err| store_error("open session_state", err))?;
                if let Some(raw) = session_tbl
                    .get(KEY_SESSION_STATE_CURRENT)
                    .map_err(|err| store_error("get session_state", err))?
                {
                    let state: SessionState = codec.decode("session_state", raw.value())?;
                    if let Some(in_flight) = state.in_flight {
                        protected_ids.insert(in_flight.conv_id);
                    }
                }

                let mut bookmarked_convs = HashSet::new();
                if cfg_clone.preserve_bookmarked_conversations {
                    let bm_table = txn
                        .open_table(TABLE_BOOKMARKS)
                        .map_err(|err| store_error("open bookmarks", err))?;
                    for entry in bm_table
                        .iter()
                        .map_err(|err| store_error("iter bookmarks", err))?
                    {
                        let (k, _) = entry.map_err(|err| store_error("iter bookmarks", err))?;
                        bookmarked_convs.insert(ConversationId::new(k.value().0.to_owned()));
                    }
                }

                let plan = build_maintenance_plan(
                    summaries,
                    &cfg_clone,
                    now_secs,
                    &protected_ids,
                    &bookmarked_convs,
                );
                Ok((plan, scanned))
            })
            .await?;

        let mut report = MaintenanceReport {
            scanned_conversations: scanned_count,
            preserved_bookmarked_conversations: plan.preserved_bookmarked,
            ..MaintenanceReport::default()
        };
        if scanned_count == 0 {
            return Ok(report);
        }

        let batch_size = config.maintenance_batch_size.max(1);
        let removed_set: HashSet<ConversationId> = plan.to_remove.iter().cloned().collect();

        self.batch_remove_expired_conversations(&plan, batch_size, &mut report)
            .await?;
        self.batch_compact_conversations(&plan, config, batch_size, &mut report)
            .await?;

        if config.prune_unreferenced_attachments {
            self.gc_unreferenced_attachments_phase(&plan, &removed_set, &mut report)
                .await?;
        }

        Ok(report)
    }

    pub(super) async fn batch_remove_expired_conversations(
        &self,
        plan: &MaintenancePlan,
        batch_size: usize,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        for (chunk_idx, chunk) in plan.to_remove.chunks(batch_size).enumerate() {
            let chunk_ids: Vec<ConversationId> = chunk.to_vec();
            let is_last_chunk = (chunk_idx + 1) * batch_size >= plan.to_remove.len();
            let surviving_for_index = if is_last_chunk {
                Some(plan.surviving_summaries.clone())
            } else {
                None
            };

            let (removed_n, pruned_events, freed_bytes) = self
                .write("batch remove expired conversations", move |txn, codec| {
                    remove_expired_chunk_in_txn(txn, codec, &chunk_ids, surviving_for_index)
                })
                .await?;

            report.removed_conversations = report.removed_conversations.saturating_add(removed_n);
            report.pruned_event_records = report.pruned_event_records.saturating_add(pruned_events);
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(freed_bytes);
            report.batch_commits = report.batch_commits.saturating_add(1);
        }
        Ok(())
    }

    pub(super) async fn batch_compact_conversations(
        &self,
        plan: &MaintenancePlan,
        config: &SessionConfig,
        batch_size: usize,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        for chunk in plan.to_compact.chunks(batch_size) {
            let chunk_items = chunk.to_vec();
            let cfg_batch = config.clone();
            let chunk_report = self
                .write("batch compress older conversations", move |txn, codec| {
                    compact_chunk_in_txn(txn, codec, &chunk_items, &cfg_batch)
                })
                .await?;

            merge_chunk_compaction_report(report, &chunk_report);
        }
        Ok(())
    }

    pub(super) async fn gc_unreferenced_attachments_phase(
        &self,
        plan: &MaintenancePlan,
        removed_set: &HashSet<ConversationId>,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        let blobs = self.attachment_store().list_blobs().await?;
        if blobs.is_empty() {
            return Ok(());
        }
        let surviving_ids: Vec<ConversationId> = plan
            .surviving_summaries
            .iter()
            .filter(|s| !removed_set.contains(&s.id))
            .map(|s| s.id.clone())
            .collect();
        let mut active_hashes = HashSet::new();
        for cid in &surviving_ids {
            let tree = self.materialize_conversation(cid).await?;
            for node in tree.nodes.values() {
                for att in &node.attachments {
                    active_hashes.insert(att.hash.clone());
                }
            }
        }

        let gc = self
            .attachment_store()
            .gc_unreferenced_attachments(&active_hashes)
            .await?;
        report.deleted_attachment_blobs = gc.deleted_blobs;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(gc.freed_bytes);
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn remove_expired_chunk_in_txn(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    chunk_ids: &[ConversationId],
    surviving_for_index: Option<Vec<ConversationSummary>>,
) -> Result<(usize, usize, u64), ChatError> {
    let mut snapshots = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let mut events = txn
        .open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;
    let mut bookmarks = txn
        .open_table(TABLE_BOOKMARKS)
        .map_err(|err| store_error("open bookmarks", err))?;
    let mut checkpoints = txn
        .open_table(TABLE_CHECKPOINTS)
        .map_err(|err| store_error("open checkpoints", err))?;

    let mut freed = 0u64;
    let mut events_deleted = 0usize;

    for conv_id in chunk_ids {
        let id = conv_id.as_str();
        if let Some(prev_snap) = snapshots
            .remove(id)
            .map_err(|err| store_error("remove snapshot", err))?
        {
            let snap_len = match u64::try_from(prev_snap.value().len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            freed = freed.saturating_add(snap_len);
        }
        for (_, val) in events
            .range((id, 0u64)..=(id, u64::MAX))
            .map_err(|err| store_error("range events", err))?
            .flatten()
        {
            events_deleted = events_deleted.saturating_add(1);
            let ev_len = match u64::try_from(val.value().len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            freed = freed.saturating_add(ev_len);
        }
        remove_events_of(&mut events, id)?;
        remove_bookmarks_of(&mut bookmarks, id)?;
        remove_checkpoints_of(&mut checkpoints, id)?;
    }

    clear_removed_active_conversation_in_txn(txn, codec, chunk_ids)?;
    update_index_after_chunk_removal_in_txn(txn, codec, chunk_ids, surviving_for_index)?;
    Ok((chunk_ids.len(), events_deleted, freed))
}

#[cfg(not(target_arch = "wasm32"))]
fn clear_removed_active_conversation_in_txn(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    chunk_ids: &[ConversationId],
) -> Result<(), ChatError> {
    let mut session_tbl = txn
        .open_table(TABLE_SESSION_STATE)
        .map_err(|err| store_error("open session_state", err))?;
    let maybe_session_bytes = session_tbl
        .get(KEY_SESSION_STATE_CURRENT)
        .map_err(|err| store_error("get session_state", err))?
        .map(|b| b.value().to_vec());
    if let Some(raw) = maybe_session_bytes {
        let mut state: SessionState = codec.decode("session_state", &raw)?;
        if let Some(active_id) = &state.active_conversation_id
            && chunk_ids.iter().any(|id| id == active_id)
        {
            state.active_conversation_id = None;
            let enc = codec.encode(&state)?;
            session_tbl
                .insert(KEY_SESSION_STATE_CURRENT, enc.as_slice())
                .map_err(|err| store_error("put session_state", err))?;
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn update_index_after_chunk_removal_in_txn(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    chunk_ids: &[ConversationId],
    surviving_for_index: Option<Vec<ConversationSummary>>,
) -> Result<(), ChatError> {
    let mut meta = txn
        .open_table(TABLE_META)
        .map_err(|err| store_error("open meta", err))?;
    if let Some(surviving) = surviving_for_index {
        let encoded = codec.encode(&surviving)?;
        meta.insert(META_INDEX_KEY, encoded.as_slice())
            .map_err(|err| store_error("put index", err))?;
    } else {
        let maybe_raw_idx = meta
            .get(META_INDEX_KEY)
            .map_err(|err| store_error("get index", err))?
            .map(|b| b.value().to_vec());
        if let Some(raw_idx) = maybe_raw_idx {
            let mut current: Vec<ConversationSummary> = codec.decode("meta", &raw_idx)?;
            current.retain(|s| !chunk_ids.contains(&s.id));
            let encoded = codec.encode(&current)?;
            meta.insert(META_INDEX_KEY, encoded.as_slice())
                .map_err(|err| store_error("put index", err))?;
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn compact_chunk_in_txn(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    chunk_items: &[(ConversationId, bool, bool)],
    cfg_batch: &SessionConfig,
) -> Result<MaintenanceReport, ChatError> {
    let mut sub = MaintenanceReport::default();
    for item in chunk_items {
        compact_single_redb_conversation(txn, codec, item, cfg_batch, &mut sub)?;
    }
    Ok(sub)
}

#[cfg(not(target_arch = "wasm32"))]
fn compact_single_redb_conversation(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    item: &(ConversationId, bool, bool),
    cfg_batch: &SessionConfig,
    sub: &mut MaintenanceReport,
) -> Result<(), ChatError> {
    let (conv_id, should_compress, should_remove_artifacts) = item;
    let id_str = conv_id.as_str();
    let Some((mut tree, before_snap_bytes, event_count, event_bytes_total)) =
        load_tree_and_events_for_compaction(
            txn,
            codec,
            conv_id,
            *should_remove_artifacts,
            cfg_batch,
            sub,
        )?
    else {
        return Ok(());
    };

    let bookmarks_tbl = txn
        .open_table(TABLE_BOOKMARKS)
        .map_err(|err| store_error("open bookmarks", err))?;
    let bm_msg_ids = collect_bookmarked_message_ids(&bookmarks_tbl, codec, id_str)?;
    let mode = if *should_compress {
        cfg_batch.compression_mode
    } else {
        TrajectoryCompressionMode::Off
    };
    let stats = compact_conversation_tree(
        &mut tree,
        mode,
        cfg_batch.artifact_cleanup_policy,
        *should_remove_artifacts,
        cfg_batch.max_artifact_versions as usize,
        &bm_msg_ids,
    );

    let encoded_snap = if *should_compress {
        codec.encode_compressed(&tree)?
    } else {
        codec.encode(&tree)?
    };
    let after_snap_bytes = encoded_snap.len();
    let mut snapshots = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    snapshots
        .insert(id_str, encoded_snap.as_slice())
        .map_err(|err| store_error("put snapshot", err))?;

    if *should_compress && event_count > 0 {
        let mut events_tbl = txn
            .open_table(TABLE_EVENTS)
            .map_err(|err| store_error("open events", err))?;
        remove_events_of(&mut events_tbl, id_str)?;
        sub.pruned_event_records = sub.pruned_event_records.saturating_add(event_count);
    }

    let snap_delta =
        match u64::try_from(before_snap_bytes.saturating_sub(after_snap_bytes)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
    let total_saved = snap_delta
        .saturating_add(event_bytes_total)
        .max(stats.reclaimed_bytes);

    if *should_compress {
        sub.compressed_conversations = sub.compressed_conversations.saturating_add(1);
    }
    sub.pruned_branch_nodes = sub
        .pruned_branch_nodes
        .saturating_add(stats.pruned_branch_nodes);
    sub.truncated_payloads = sub
        .truncated_payloads
        .saturating_add(stats.truncated_payloads);
    sub.removed_artifacts = sub
        .removed_artifacts
        .saturating_add(stats.removed_artifacts);
    sub.pruned_artifact_versions = sub
        .pruned_artifact_versions
        .saturating_add(stats.pruned_artifact_versions);
    sub.reclaimed_bytes = sub.reclaimed_bytes.saturating_add(total_saved);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn load_tree_and_events_for_compaction(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
    conv_id: &ConversationId,
    should_remove_artifacts: bool,
    cfg_batch: &SessionConfig,
    sub: &mut MaintenanceReport,
) -> Result<Option<(ConversationTree, usize, usize, u64)>, ChatError> {
    let id_str = conv_id.as_str();
    let snapshots = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let events_tbl = txn
        .open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;

    let maybe_snap_bytes = snapshots
        .get(id_str)
        .map_err(|err| store_error("get snapshot", err))?
        .map(|v| v.value().to_vec());

    let mut raw_events = Vec::new();
    let mut event_bytes_total = 0u64;
    for entry in events_tbl
        .range((id_str, 0u64)..=(id_str, u64::MAX))
        .map_err(|err| store_error("scan events", err))?
    {
        let (_, val) = entry.map_err(|err| store_error("scan events", err))?;
        let ev_len = match u64::try_from(val.value().len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        event_bytes_total = event_bytes_total.saturating_add(ev_len);
        raw_events.push(codec.decode("events", val.value())?);
    }

    let already_flmz = maybe_snap_bytes
        .as_ref()
        .is_some_and(|b| codec.is_raw_flmz_compressed(b));
    if already_flmz
        && raw_events.is_empty()
        && !should_remove_artifacts
        && !cfg_batch.compression_mode.is_aggressive()
    {
        sub.already_compressed_conversations =
            sub.already_compressed_conversations.saturating_add(1);
        return Ok(None);
    }

    let before_snap_bytes = maybe_snap_bytes.as_ref().map_or(0, Vec::len);
    let mut tree: ConversationTree = if let Some(bytes) = &maybe_snap_bytes {
        codec.decode("snapshots", bytes)?
    } else if raw_events.is_empty() {
        return Ok(None);
    } else {
        ConversationTree::new(conv_id.clone(), crate::PresetId::default())
    };

    if !raw_events.is_empty() {
        crate::durable_deltas::materialize_tree_from_events(&mut tree, &raw_events)?;
    }

    Ok(Some((
        tree,
        before_snap_bytes,
        raw_events.len(),
        event_bytes_total,
    )))
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_bookmarked_message_ids(
    bookmarks_tbl: &redb::Table<'_, (&'static str, &'static str), &'static [u8]>,
    codec: &crate::redb_store::ValueCodec,
    id_str: &str,
) -> Result<HashSet<String>, ChatError> {
    let mut bm_msg_ids = HashSet::new();
    for entry in bookmarks_tbl
        .range((id_str, "")..=(id_str, MAX_STR_KEY_SUFFIX))
        .map_err(|err| store_error("range bookmarks", err))?
    {
        match entry {
            Ok((_, val)) => match codec.decode::<BookmarkEntry>("bookmarks", val.value()) {
                Ok(bm) => {
                    bm_msg_ids.insert(bm.message_id.as_str().to_owned());
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed decoding bookmark entry during compaction");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "failed reading bookmark entry during compaction");
            }
        }
    }
    Ok(bm_msg_ids)
}

#[cfg(not(target_arch = "wasm32"))]
const fn merge_chunk_compaction_report(
    report: &mut MaintenanceReport,
    chunk_report: &MaintenanceReport,
) {
    report.compressed_conversations = report
        .compressed_conversations
        .saturating_add(chunk_report.compressed_conversations);
    report.already_compressed_conversations = report
        .already_compressed_conversations
        .saturating_add(chunk_report.already_compressed_conversations);
    report.pruned_event_records = report
        .pruned_event_records
        .saturating_add(chunk_report.pruned_event_records);
    report.pruned_branch_nodes = report
        .pruned_branch_nodes
        .saturating_add(chunk_report.pruned_branch_nodes);
    report.truncated_payloads = report
        .truncated_payloads
        .saturating_add(chunk_report.truncated_payloads);
    report.removed_artifacts = report
        .removed_artifacts
        .saturating_add(chunk_report.removed_artifacts);
    report.pruned_artifact_versions = report
        .pruned_artifact_versions
        .saturating_add(chunk_report.pruned_artifact_versions);
    report.reclaimed_bytes = report
        .reclaimed_bytes
        .saturating_add(chunk_report.reclaimed_bytes);
    report.batch_commits = report.batch_commits.saturating_add(1);
}
