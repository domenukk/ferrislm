//! Table-specific `ConversationStore`, `AttachmentStoreBackend`, and `TrajectoryRepository` implementations (`L113.B.2`).

pub(super) use super::*;

pub(super) fn next_event_seq(table: &EventsTable<'_>, id: &str) -> Result<u64, ChatError> {
    let last = table
        .range((id, FIRST_EVENT_SEQ)..=(id, u64::MAX))
        .map_err(|err| store_error("scan events", err))?
        .next_back()
        .transpose()
        .map_err(|err| store_error("scan events", err))?;
    Ok(match last {
        Some((key, _)) => key.value().1.saturating_add(1),
        None => FIRST_EVENT_SEQ,
    })
}

pub(super) fn append_encoded_events(
    table: &mut EventsTable<'_>,
    codec: &ValueCodec,
    id: &str,
    events: &[ChatEventRecord],
) -> Result<(), ChatError> {
    let mut seq = next_event_seq(table, id)?;
    for event in events {
        let bytes = codec.encode(event)?;
        table
            .insert((id, seq), bytes.as_slice())
            .map_err(|err| store_error("append event", err))?;
        seq = seq.saturating_add(1);
    }
    Ok(())
}

/// Decodes every `(key, value)` of a string-keyed table in key order, skipping corrupted entries.
pub(super) fn read_all<T: DeserializeOwned>(
    table: &impl ReadableTable<&'static str, &'static [u8]>,
    table_name: &str,
    codec: &ValueCodec,
) -> Result<Vec<(String, T)>, ChatError> {
    let len = table.len().map_err(|err| store_error("table len", err))?;
    let mut out =
        Vec::with_capacity(usize::try_from(len).map_err(|err| store_error("table len", err))?);
    for entry in table.iter().map_err(|err| store_error("iterate", err))? {
        let (key, value) = entry.map_err(|err| store_error("iterate", err))?;
        match codec.decode(table_name, value.value()) {
            Ok(val) => out.push((key.value().to_owned(), val)),
            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
            Err(err) => {
                tracing::warn!(table = table_name, key = %key.value(), error = %err, "skipping corrupted record in read_all");
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Serialize)]
struct RecoveryJournalTaggedEvent<'a> {
    conversation_id: &'a str,
    id: &'a crate::events::EventId,
    timestamp: u64,
    event: &'a crate::events::ChatEvent,
}

impl ConversationStore for RedbTrajectoryStore {
    fn load_index(&self) -> StoreFuture<'_, Vec<ConversationSummary>> {
        Box::pin(self.read("load index", |txn, codec| {
            let table = txn
                .open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?;
            let meta_summaries = match table
                .get(META_INDEX_KEY)
                .map_err(|err| store_error("get index", err))?
            {
                Some(bytes) => match codec.decode::<Vec<ConversationSummary>>("meta", bytes.value())
                {
                    Ok(s) => s,
                    Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(error = %err, "corrupted index in meta table; rebuilding from snapshots and events");
                        Vec::new()
                    }
                },
                None => Vec::new(),
            };
            Ok(crate::db_recovery::rebuild_index_from_tables(
                txn,
                codec,
                meta_summaries,
            ))
        }))
    }

    fn save_index<'a>(&'a self, summaries: &'a [ConversationSummary]) -> StoreFuture<'a, ()> {
        let mut deduped: Vec<ConversationSummary> = Vec::with_capacity(summaries.len());
        for s in summaries {
            if let Some(slot) = deduped.iter_mut().find(|existing| existing.id == s.id) {
                *slot = s.clone();
            } else {
                deduped.push(s.clone());
            }
        }
        Box::pin(self.write("save index", move |txn, codec| {
            let bytes = codec.encode(&deduped)?;
            txn.open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?
                .insert(META_INDEX_KEY, bytes.as_slice())
                .map_err(|err| store_error("put index", err))?;
            let store_gen = crate::redb_decisions::bump_store_generation_in_txn(txn, codec)?;
            tracing::trace!(store_gen, "bumped redb store generation on index save");
            Ok(())
        }))
    }

    fn load_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        let owned_id = id.clone();
        Box::pin(self.read("load conversation", move |txn, codec| {
            crate::db_recovery::load_conversation_from_txn(txn, codec, &owned_id)
        }))
    }

    fn save_snapshot<'a>(
        &'a self,
        id: &'a ConversationId,
        tree: &'a ConversationTree,
    ) -> StoreFuture<'a, ()> {
        let base_dir = self.base_dir.clone();
        let id = id.as_str().to_owned();
        let tree = tree.clone();
        Box::pin(self.write("save snapshot", move |txn, codec| {
            crate::db_recovery::append_recovery_journal_entry(&base_dir, codec, &tree);
            let bytes = codec.encode(&tree)?;
            txn.open_table(TABLE_SNAPSHOTS)
                .map_err(|err| store_error("open snapshots", err))?
                .insert(id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("put snapshot", err))?;

            let mut meta = txn
                .open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?;
            let mut summaries: Vec<ConversationSummary> = match meta
                .get(META_INDEX_KEY)
                .map_err(|err| store_error("get index", err))?
            {
                Some(existing_bytes) => match codec.decode("meta", existing_bytes.value()) {
                    Ok(list) => list,
                    Err(err) => {
                        tracing::warn!(error = %err, "corrupted META_INDEX_KEY during save_snapshot; starting fresh summary list");
                        Vec::new()
                    }
                },
                None => Vec::new(),
            };
            let summary = tree.summary();
            if let Some(slot) = summaries.iter_mut().find(|s| s.id == summary.id) {
                *slot = summary;
            } else {
                summaries.push(summary);
            }
            let index_bytes = codec.encode(&summaries)?;
            meta.insert(META_INDEX_KEY, index_bytes.as_slice())
                .map_err(|err| store_error("put index", err))?;
            Ok(())
        }))
    }

    fn append_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        let id = id.as_str().to_owned();
        let events = events.to_vec();
        let base_dir = self.base_dir.clone();
        Box::pin(async move {
            if events.is_empty() {
                return Ok(());
            }
            self.write("append events", move |txn, codec| {
                let tagged: Vec<RecoveryJournalTaggedEvent<'_>> = events
                    .iter()
                    .map(|ev| RecoveryJournalTaggedEvent {
                        conversation_id: &id,
                        id: &ev.id,
                        timestamp: ev.timestamp,
                        event: &ev.event,
                    })
                    .collect();
                crate::db_recovery::append_recovery_journal_entries(&base_dir, codec, &tagged);
                let mut table = txn
                    .open_table(TABLE_EVENTS)
                    .map_err(|err| store_error("open events", err))?;
                append_encoded_events(&mut table, codec, &id, &events)
            })
            .await
        })
    }

    fn load_events<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, Vec<ChatEventRecord>> {
        let id = id.as_str().to_owned();
        Box::pin(self.read("load events", move |txn, codec| {
            let table = txn
                .open_table(TABLE_EVENTS)
                .map_err(|err| store_error("open events", err))?;
            let mut events = Vec::new();
            for entry in table
                .range((id.as_str(), FIRST_EVENT_SEQ)..=(id.as_str(), u64::MAX))
                .map_err(|err| store_error("scan events", err))?
            {
                let (_, value) = entry.map_err(|err| store_error("scan events", err))?;
                match codec.decode("events", value.value()) {
                    Ok(ev) => events.push(ev),
                    Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(id = %id, error = %err, "skipping corrupted event record in load_events");
                    }
                }
            }
            Ok(events)
        }))
    }

    fn replace_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        let id = id.as_str().to_owned();
        let events = events.to_vec();
        Box::pin(self.write("replace events", move |txn, codec| {
            let mut table = txn
                .open_table(TABLE_EVENTS)
                .map_err(|err| store_error("open events", err))?;
            remove_events_of(&mut table, &id)?;
            append_encoded_events(&mut table, codec, &id, &events)
        }))
    }

    fn materialize_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        let owned_id = id.clone();
        Box::pin(self.read("materialize conversation", move |txn, codec| {
            crate::db_recovery::materialize_conversation_from_txn(txn, codec, &owned_id)
        }))
    }

    fn delete_conversation<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, ()> {
        let id = id.as_str().to_owned();
        Box::pin(self.write("delete conversation", move |txn, codec| {
            txn.open_table(TABLE_SNAPSHOTS)
                .map_err(|err| store_error("open snapshots", err))?
                .remove(id.as_str())
                .map_err(|err| store_error("remove snapshot", err))?;
            let mut events = txn
                .open_table(TABLE_EVENTS)
                .map_err(|err| store_error("open events", err))?;
            remove_events_of(&mut events, &id)?;
            let mut bookmarks = txn
                .open_table(TABLE_BOOKMARKS)
                .map_err(|err| store_error("open bookmarks", err))?;
            remove_bookmarks_of(&mut bookmarks, &id)?;
            let mut checkpoints = txn
                .open_table(TABLE_CHECKPOINTS)
                .map_err(|err| store_error("open checkpoints", err))?;
            remove_checkpoints_of(&mut checkpoints, &id)?;
            let mut meta = txn
                .open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?;
            let maybe_summaries: Option<Vec<ConversationSummary>> = {
                let maybe_index = meta
                    .get(META_INDEX_KEY)
                    .map_err(|err| store_error("get index", err))?;
                match maybe_index {
                    Some(index_val) => Some(codec.decode("index", index_val.value())?),
                    None => None,
                }
            };
            if let Some(mut summaries) = maybe_summaries {
                let orig_len = summaries.len();
                summaries.retain(|s| s.id.as_str() != id);
                if summaries.len() != orig_len {
                    let encoded = codec.encode(&summaries)?;
                    let prev = meta
                        .insert(META_INDEX_KEY, encoded.as_slice())
                        .map_err(|err| store_error("put index", err))?;
                    drop(prev);
                }
            }
            Ok(())
        }))
    }

    fn get_session_state(&self) -> StoreFuture<'_, Option<SessionState>> {
        Box::pin(self.get_session_state())
    }

    fn put_session_state<'a>(&'a self, state: &'a SessionState) -> StoreFuture<'a, ()> {
        Box::pin(self.put_session_state(state))
    }

    fn get_checkpoint(
        &self,
        turn_id: &str,
    ) -> StoreFuture<'_, Option<DurableGenerationCheckpoint>> {
        let turn_id = turn_id.to_owned();
        Box::pin(async move {
            self.read("get checkpoint", move |txn, codec| {
                let table = txn
                    .open_table(TABLE_CHECKPOINTS)
                    .map_err(|err| store_error("open checkpoints", err))?;
                for entry in table
                    .iter()
                    .map_err(|err| store_error("scan checkpoints", err))?
                {
                    let (key, value) = entry.map_err(|err| store_error("scan checkpoints", err))?;
                    if key.value().1 == turn_id.as_str() {
                        match codec.decode("checkpoints", value.value()) {
                            Ok(ckpt) => return Ok(Some(ckpt)),
                            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                            Err(err) => {
                                tracing::warn!(error = %err, "skipping corrupted checkpoint in get_checkpoint");
                            }
                        }
                    }
                }
                Ok(None)
            })
            .await
        })
    }

    fn put_checkpoint<'a>(
        &'a self,
        turn_id: &'a str,
        checkpoint: &'a DurableGenerationCheckpoint,
    ) -> StoreFuture<'a, ()> {
        let base_dir = self.base_dir.clone();
        let conv_id = checkpoint.trajectory_id.clone();
        let turn_key = turn_id.to_owned();
        let run_key = checkpoint.run_id.clone();
        let ckpt = checkpoint.clone();
        Box::pin(async move {
            self.write("put checkpoint", move |txn, codec| {
                crate::db_recovery::append_recovery_journal_entry(&base_dir, codec, &ckpt);
                let bytes = codec.encode(&ckpt)?;
                let mut table = txn
                    .open_table(TABLE_CHECKPOINTS)
                    .map_err(|err| store_error("open checkpoints", err))?;
                table
                    .insert((conv_id.as_str(), turn_key.as_str()), bytes.as_slice())
                    .map_err(|err| store_error("put checkpoint", err))?;
                if run_key != turn_key && !run_key.is_empty() {
                    table
                        .insert((conv_id.as_str(), run_key.as_str()), bytes.as_slice())
                        .map_err(|err| store_error("put checkpoint", err))?;
                }
                Ok(())
            })
            .await
        })
    }

    fn append_events_and_checkpoint<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
        checkpoint: Option<(&'a str, &'a DurableGenerationCheckpoint)>,
    ) -> StoreFuture<'a, ()> {
        let id = id.as_str().to_owned();
        let events = events.to_vec();
        let ckpt_owned = checkpoint.map(|(turn_id, cp)| (turn_id.to_owned(), cp.clone()));
        let base_dir = self.base_dir.clone();
        Box::pin(async move {
            if events.is_empty() && ckpt_owned.is_none() {
                return Ok(());
            }
            self.write("append events and checkpoint", move |txn, codec| {
                if !events.is_empty() {
                    let tagged: Vec<RecoveryJournalTaggedEvent<'_>> = events
                        .iter()
                        .map(|ev| RecoveryJournalTaggedEvent {
                            conversation_id: &id,
                            id: &ev.id,
                            timestamp: ev.timestamp,
                            event: &ev.event,
                        })
                        .collect();
                    crate::db_recovery::append_recovery_journal_entries(&base_dir, codec, &tagged);
                    let mut table = txn
                        .open_table(TABLE_EVENTS)
                        .map_err(|err| store_error("open events", err))?;
                    append_encoded_events(&mut table, codec, &id, &events)?;
                }
                if let Some((turn_key, ckpt)) = ckpt_owned {
                    crate::db_recovery::append_recovery_journal_entry(&base_dir, codec, &ckpt);
                    let bytes = codec.encode(&ckpt)?;
                    let mut table = txn
                        .open_table(TABLE_CHECKPOINTS)
                        .map_err(|err| store_error("open checkpoints", err))?;
                    table
                        .insert(
                            (ckpt.trajectory_id.as_str(), turn_key.as_str()),
                            bytes.as_slice(),
                        )
                        .map_err(|err| store_error("put checkpoint", err))?;
                    if ckpt.run_id != turn_key && !ckpt.run_id.is_empty() {
                        table
                            .insert(
                                (ckpt.trajectory_id.as_str(), ckpt.run_id.as_str()),
                                bytes.as_slice(),
                            )
                            .map_err(|err| store_error("put checkpoint", err))?;
                    }
                }
                Ok(())
            })
            .await
        })
    }

    fn delete_checkpoint<'a>(&'a self, turn_id: &'a str) -> StoreFuture<'a, ()> {
        let turn_id = turn_id.to_owned();
        Box::pin(async move {
            self.write("delete checkpoint", move |txn, codec| {
                let mut table = txn
                    .open_table(TABLE_CHECKPOINTS)
                    .map_err(|err| store_error("open checkpoints", err))?;
                let mut target_keys = Vec::new();
                let mut matched_run_id = None;
                for entry in table
                    .iter()
                    .map_err(|err| store_error("scan checkpoints", err))?
                {
                    let (key, val) = entry.map_err(|err| store_error("scan checkpoints", err))?;
                    if key.value().1 == turn_id.as_str() {
                        target_keys.push((key.value().0.to_owned(), key.value().1.to_owned()));
                        match codec
                            .decode::<DurableGenerationCheckpoint>("checkpoints", val.value())
                        {
                            Ok(ckpt) => {
                                matched_run_id = Some((key.value().0.to_owned(), ckpt.run_id));
                            }
                            Err(err) => {
                                tracing::warn!(turn_id = %turn_id, error = %err, "corrupted checkpoint payload encountered during delete_checkpoint");
                            }
                        }
                    }
                }
                if let Some((conv, run_id)) = matched_run_id {
                    target_keys.push((conv, run_id));
                }
                for (conv, cp) in target_keys {
                    table
                        .remove((conv.as_str(), cp.as_str()))
                        .map_err(|err| store_error("remove checkpoint", err))?;
                }
                Ok(())
            })
            .await
        })
    }

    fn run_maintenance<'a>(
        &'a self,
        config: &'a flm_config::SessionConfig,
        now_secs: u64,
    ) -> StoreFuture<'a, crate::maintenance::MaintenanceReport> {
        Box::pin(self.run_maintenance(config, now_secs))
    }

    fn enforce_retention(&self, retention_days: u32, now_secs: u64) -> StoreFuture<'_, usize> {
        Box::pin(self.enforce_retention(retention_days, now_secs))
    }
}
