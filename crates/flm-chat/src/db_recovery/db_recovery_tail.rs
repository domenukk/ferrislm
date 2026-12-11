//! Submodule `db_recovery_tail` extracted from `db_recovery.rs` (`L113.B`).

pub(super) use super::*;

/// Writes all salvaged items in `carved` into `db` using `MergeKeepNewer` / DAG union semantics.
pub(crate) fn ingest_carved_payload_into_redb(
    db: &Database,
    codec: &ValueCodec,
    carved: &CarvedDatabasePayload,
) -> Result<(), ChatError> {
    let mut txn = db
        .begin_write()
        .map_err(|err| store_error("begin write recovery ingest", err))?;
    txn.set_durability(Durability::Immediate)
        .map_err(|err| store_error("set durability recovery ingest", err))?;
    ingest_carved_trajectories_and_events(&txn, codec, carved)?;
    ingest_carved_ledger_and_auxiliary_tables(&txn, codec, carved)?;
    ingest_carved_control_and_studio_tables(&txn, codec, carved)?;
    txn.commit()
        .map_err(|err| store_error("commit recovery ingest", err))
}

fn ingest_carved_trajectories_and_events(
    txn: &redb::WriteTransaction,
    codec: &ValueCodec,
    carved: &CarvedDatabasePayload,
) -> Result<(), ChatError> {
    let mut snap_tbl = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let mut events_tbl = txn
        .open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;
    let mut meta_tbl = txn
        .open_table(TABLE_META)
        .map_err(|err| store_error("open meta", err))?;
    let mut ckpt_tbl = txn
        .open_table(TABLE_CHECKPOINTS)
        .map_err(|err| store_error("open checkpoints", err))?;

    let existing_summaries: Vec<ConversationSummary> = match meta_tbl.get(META_INDEX_KEY) {
        Ok(Some(g)) => match codec.decode::<Vec<ConversationSummary>>("meta", g.value()) {
            Ok(list) => list,
            Err(err) => {
                tracing::warn!(error = %err, "corrupted META_INDEX_KEY during recovery ingest; rebuilding");
                Vec::new()
            }
        },
        Ok(None) => Vec::new(),
        Err(err) => {
            tracing::warn!(error = %err, "failed reading META_INDEX_KEY during recovery ingest");
            Vec::new()
        }
    };
    let mut summaries_map: BTreeMap<ConversationId, ConversationSummary> = existing_summaries
        .into_iter()
        .map(|s| (s.id.clone(), s))
        .collect();

    for (cid, carved_tree) in &carved.trees {
        let existing_tree = match snap_tbl.get(cid.as_str()) {
            Ok(Some(g)) => match codec.decode::<ConversationTree>("snapshots", g.value()) {
                Ok(tree) => Some(tree),
                Err(err) => {
                    tracing::warn!(conversation_id = %cid, error = %err, "existing snapshot row corrupted during ingest; replacing with carved tree");
                    None
                }
            },
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(conversation_id = %cid, error = %err, "failed reading existing snapshot row during ingest");
                None
            }
        };
        let merged_tree = match existing_tree {
            Some(prev) => merge_conversation_trees(&prev, carved_tree),
            None => carved_tree.clone(),
        };
        let encoded = codec.encode(&merged_tree)?;
        snap_tbl
            .insert(cid.as_str(), encoded.as_slice())
            .map_err(|err| store_error("insert recovered snapshot", err))?;
        summaries_map.insert(cid.clone(), merged_tree.summary());
    }

    for (cid, sum) in &carved.summaries {
        summaries_map
            .entry(cid.clone())
            .or_insert_with(|| sum.clone());
    }

    append_carved_events_without_overwriting(&mut events_tbl, codec, &carved.events)?;

    let all_summaries: Vec<ConversationSummary> = summaries_map.into_values().collect();
    if !all_summaries.is_empty() {
        let idx_bytes = codec.encode(&all_summaries)?;
        meta_tbl
            .insert(META_INDEX_KEY, idx_bytes.as_slice())
            .map_err(|err| store_error("insert recovered index", err))?;
    }

    for ckpt in &carved.checkpoints {
        let bytes = codec.encode(ckpt)?;
        ckpt_tbl
            .insert(
                (ckpt.trajectory_id.as_str(), ckpt.run_id.as_str()),
                bytes.as_slice(),
            )
            .map_err(|err| store_error("insert recovered checkpoint", err))?;
    }
    Ok(())
}

fn append_carved_events_without_overwriting(
    events_tbl: &mut redb::Table<'_, (&'static str, u64), &'static [u8]>,
    codec: &ValueCodec,
    carved_events: &BTreeMap<ConversationId, Vec<ChatEventRecord>>,
) -> Result<(), ChatError> {
    for (cid, ev_list) in carved_events {
        let mut next_seq = 0u64;
        match events_tbl.range((cid.as_str(), 0u64)..=(cid.as_str(), u64::MAX)) {
            Ok(iter) => {
                for entry_res in iter {
                    match entry_res {
                        Ok((k, _)) => {
                            next_seq = next_seq.max(k.value().1.saturating_add(1));
                        }
                        Err(err) => {
                            tracing::warn!(
                                conversation_id = %cid,
                                error = %err,
                                "skipping unreadable event key while scanning max_seq"
                            );
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    conversation_id = %cid,
                    error = %err,
                    "failed scanning TABLE_EVENTS range for next_seq"
                );
            }
        }
        for (offset, ev) in ev_list.iter().enumerate() {
            let seq = next_seq.saturating_add(offset as u64);
            let encoded = codec.encode(ev)?;
            events_tbl
                .insert((cid.as_str(), seq), encoded.as_slice())
                .map_err(|err| store_error("insert recovered event", err))?;
        }
    }
    Ok(())
}

fn ingest_carved_ledger_and_auxiliary_tables(
    txn: &redb::WriteTransaction,
    codec: &ValueCodec,
    carved: &CarvedDatabasePayload,
) -> Result<(), ChatError> {
    if let Some(ss) = &carved.session_state {
        let mut ss_tbl = txn
            .open_table(TABLE_SESSION_STATE)
            .map_err(|err| store_error("open session_state", err))?;
        let bytes = codec.encode(ss)?;
        ss_tbl
            .insert(KEY_SESSION_STATE_CURRENT, bytes.as_slice())
            .map_err(|err| store_error("insert recovered session_state", err))?;
    }

    if let Some(app_snap) = &carved.app_state_snapshot {
        let mut app_tbl = txn
            .open_table(TABLE_APP_STATE_SNAPSHOT)
            .map_err(|err| store_error("open app_state_snapshot", err))?;
        let bytes = codec.encode(app_snap)?;
        app_tbl
            .insert(KEY_APP_STATE_SNAPSHOT_CURRENT, bytes.as_slice())
            .map_err(|err| store_error("insert recovered app_state_snapshot", err))?;
    }

    if let Some(ledger) = &carved.durable_ledger {
        let mut l_tbl = txn
            .open_table(TABLE_DURABLE_LEDGER)
            .map_err(|err| store_error("open durable_ledger", err))?;
        let bytes = codec.encode(ledger)?;
        l_tbl
            .insert(KEY_DURABLE_LEDGER_CURRENT, bytes.as_slice())
            .map_err(|err| store_error("insert recovered durable_ledger", err))?;
    }

    if !carved.async_tasks.is_empty() {
        let mut t_tbl = txn
            .open_table(TABLE_ASYNC_TASKS)
            .map_err(|err| store_error("open async_tasks", err))?;
        for (tid, rec) in &carved.async_tasks {
            let bytes = codec.encode(rec)?;
            t_tbl
                .insert(tid.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered async_task", err))?;
        }
    }

    if !carved.scheduled_timers.is_empty() {
        let mut tm_tbl = txn
            .open_table(TABLE_SCHEDULED_TIMERS)
            .map_err(|err| store_error("open scheduled_timers", err))?;
        for (tid, rec) in &carved.scheduled_timers {
            let bytes = codec.encode(rec)?;
            tm_tbl
                .insert(tid.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered timer", err))?;
        }
    }

    if !carved.scheduled_scripts.is_empty() {
        let mut sc_tbl = txn
            .open_table(TABLE_SCHEDULED_SCRIPTS)
            .map_err(|err| store_error("open scheduled_scripts", err))?;
        for (sid, rec) in &carved.scheduled_scripts {
            let bytes = codec.encode(rec)?;
            sc_tbl
                .insert(sid.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered script", err))?;
        }
    }

    Ok(())
}

fn ingest_carved_control_and_studio_tables(
    txn: &redb::WriteTransaction,
    codec: &ValueCodec,
    carved: &CarvedDatabasePayload,
) -> Result<(), ChatError> {
    if !carved.permission_grants.is_empty() {
        let mut g_tbl = txn
            .open_table(TABLE_PERMISSION_GRANTS)
            .map_err(|err| store_error("open permission_grants", err))?;
        for grant in &carved.permission_grants {
            let bytes = codec.encode(grant)?;
            g_tbl
                .insert(grant.grant_id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered grant", err))?;
        }
    }

    if !carved.pending_approvals.is_empty() {
        let mut pa_tbl = txn
            .open_table(TABLE_PENDING_APPROVALS)
            .map_err(|err| store_error("open pending_approvals", err))?;
        for appr in &carved.pending_approvals {
            let bytes = codec.encode(appr)?;
            pa_tbl
                .insert(appr.approval_id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered approval", err))?;
        }
    }

    if !carved.queued_turns.is_empty() {
        let mut tq_tbl = txn
            .open_table(TABLE_TURN_QUEUE)
            .map_err(|err| store_error("open turn_queue", err))?;
        for qt in &carved.queued_turns {
            let bytes = codec.encode(qt)?;
            tq_tbl
                .insert((qt.conversation_id.as_str(), qt.seq), bytes.as_slice())
                .map_err(|err| store_error("insert recovered turn_queue", err))?;
        }
    }

    if !carved.bookmarks.is_empty() {
        let mut bm_tbl = txn
            .open_table(TABLE_BOOKMARKS)
            .map_err(|err| store_error("open bookmarks", err))?;
        for bm in &carved.bookmarks {
            let bytes = codec.encode(bm)?;
            bm_tbl
                .insert(
                    (bm.conversation_id.as_str(), bm.id.as_str()),
                    bytes.as_slice(),
                )
                .map_err(|err| store_error("insert recovered bookmark", err))?;
        }
    }

    if !carved.subagent_states.is_empty() {
        let mut sb_tbl = txn
            .open_table(TABLE_SUBAGENT_STATES)
            .map_err(|err| store_error("open subagent_states", err))?;
        for sub in &carved.subagent_states {
            let bytes = codec.encode(sub)?;
            sb_tbl
                .insert(sub.subagent_id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("insert recovered subagent_state", err))?;
        }
    }
    Ok(())
}
