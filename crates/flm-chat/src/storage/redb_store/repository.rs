//! `AttachmentStoreBackend` and `TrajectoryRepository` implementations for `RedbTrajectoryStore` (`L113.B.2`).

pub(super) use super::*;

impl AttachmentStoreBackend for RedbTrajectoryStore {
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        self.attachment_store.store_blob(name, data, explicit_mime)
    }

    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        self.attachment_store.load_blob(id)
    }

    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        self.attachment_store.blob_exists(id)
    }

    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        self.attachment_store.delete_blob(id)
    }
}

impl TrajectoryRepository for RedbTrajectoryStore {
    fn update_subagent_state<'a>(
        &'a self,
        subagent_id: RunId,
        state: &'a SubagentStateSnapshot,
    ) -> StoreFuture<'a, ()> {
        let state = state.clone();
        Box::pin(self.write("update subagent state", move |txn, codec| {
            let bytes = codec.encode(&state)?;
            txn.open_table(TABLE_SUBAGENT_STATES)
                .map_err(|err| store_error("open subagent_states", err))?
                .insert(subagent_id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("put subagent state", err))?;
            Ok(())
        }))
    }

    fn load_subagent_state<'a>(
        &'a self,
        subagent_id: &'a RunId,
    ) -> StoreFuture<'a, Option<SubagentStateSnapshot>> {
        let id = subagent_id.clone();
        Box::pin(self.read("load subagent state", move |txn, codec| {
            txn.open_table(TABLE_SUBAGENT_STATES)
                .map_err(|err| store_error("open subagent_states", err))?
                .get(id.as_str())
                .map_err(|err| store_error("get subagent state", err))?
                .map(|bytes| codec.decode("subagent_states", bytes.value()))
                .transpose()
        }))
    }

    fn list_subagent_states<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<SubagentStateSnapshot>> {
        let conv_id = conv_id.clone();
        Box::pin(self.read("list subagent states", move |txn, codec| {
            let table = txn
                .open_table(TABLE_SUBAGENT_STATES)
                .map_err(|err| store_error("open subagent_states", err))?;
            let mut list: Vec<SubagentStateSnapshot> =
                read_all::<SubagentStateSnapshot>(&table, "subagent_states", codec)?
                    .into_iter()
                    .map(|(_, state)| state)
                    .filter(|state| state.conversation_id == conv_id)
                    .collect();
            list.sort_by(|a, b| a.subagent_id.cmp(&b.subagent_id));
            Ok(list)
        }))
    }

    fn update_run_lifecycle_state<'a>(
        &'a self,
        run_id: RunId,
        state: &'a RunLifecycleState,
    ) -> StoreFuture<'a, ()> {
        let state = state.clone();
        Box::pin(self.write("update run lifecycle", move |txn, codec| {
            let bytes = codec.encode(&state)?;
            txn.open_table(TABLE_RUN_LIFECYCLE)
                .map_err(|err| store_error("open run_lifecycle", err))?
                .insert(run_id.as_str(), bytes.as_slice())
                .map_err(|err| store_error("put run lifecycle", err))?;
            Ok(())
        }))
    }

    fn load_run_lifecycle_state<'a>(
        &'a self,
        run_id: &'a RunId,
    ) -> StoreFuture<'a, Option<RunLifecycleState>> {
        let run_id = run_id.clone();
        Box::pin(self.read("load run lifecycle", move |txn, codec| {
            txn.open_table(TABLE_RUN_LIFECYCLE)
                .map_err(|err| store_error("open run_lifecycle", err))?
                .get(run_id.as_str())
                .map_err(|err| store_error("get run lifecycle", err))?
                .map(|bytes| codec.decode("run_lifecycle", bytes.value()))
                .transpose()
        }))
    }

    fn list_all_run_lifecycle_states(&self) -> StoreFuture<'_, Vec<(RunId, RunLifecycleState)>> {
        Box::pin(self.read("list run lifecycles", |txn, codec| {
            let table = txn
                .open_table(TABLE_RUN_LIFECYCLE)
                .map_err(|err| store_error("open run_lifecycle", err))?;
            Ok(
                read_all::<RunLifecycleState>(&table, "run_lifecycle", codec)?
                    .into_iter()
                    .map(|(key, state)| (RunId::new(key), state))
                    .collect(),
            )
        }))
    }

    fn save_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark: &'a BookmarkEntry,
    ) -> StoreFuture<'a, ()> {
        let (conv_id, bookmark) = (conv_id.as_str().to_owned(), bookmark.clone());
        Box::pin(self.write("save bookmark", move |txn, codec| {
            let bytes = codec.encode(&bookmark)?;
            txn.open_table(TABLE_BOOKMARKS)
                .map_err(|err| store_error("open bookmarks", err))?
                .insert((conv_id.as_str(), bookmark.id.as_str()), bytes.as_slice())
                .map_err(|err| store_error("put bookmark", err))?;
            Ok(())
        }))
    }

    fn list_bookmarks<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<BookmarkEntry>> {
        let conv_id = conv_id.as_str().to_owned();
        Box::pin(self.read("list bookmarks", move |txn, codec| {
            let table = txn
                .open_table(TABLE_BOOKMARKS)
                .map_err(|err| store_error("open bookmarks", err))?;
            let mut bookmarks = Vec::new();
            for entry in table
                .range((conv_id.as_str(), "")..)
                .map_err(|err| store_error("scan bookmarks", err))?
            {
                let (key, value) = entry.map_err(|err| store_error("scan bookmarks", err))?;
                if key.value().0 != conv_id {
                    break;
                }
                match codec.decode("bookmarks", value.value()) {
                    Ok(bm) => bookmarks.push(bm),
                    Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                    Err(err) => tracing::warn!(error = %err, "skipping corrupted bookmark entry"),
                }
            }
            Ok(bookmarks)
        }))
    }

    fn delete_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark_id: &'a str,
    ) -> StoreFuture<'a, bool> {
        let (conv_id, bookmark_id) = (conv_id.as_str().to_owned(), bookmark_id.to_owned());
        Box::pin(self.write("delete bookmark", move |txn, _codec| {
            let mut table = txn
                .open_table(TABLE_BOOKMARKS)
                .map_err(|err| store_error("open bookmarks", err))?;
            Ok(table
                .remove((conv_id.as_str(), bookmark_id.as_str()))
                .map_err(|err| store_error("remove bookmark", err))?
                .is_some())
        }))
    }

    fn store_attachment_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        self.attachment_store.store_blob(name, data, explicit_mime)
    }

    fn load_attachment_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        self.attachment_store.load_blob(id)
    }
}
