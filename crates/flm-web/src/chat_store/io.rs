//! Low-level OPFS index and per-conversation shard I/O primitives for [`super::OpfsChatStore`].

use std::sync::Arc;

use serde::Serialize;

use super::{
    MSG_CHAT_STORE_LOCK_POISONED, OpfsChatStore,
    layout::{self, ChatStorePaths, ParsedIndexDocument},
    types::{
        ValidatedConversationId, WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION, WebChatStoreIndex,
        WebChatStoreSnapshot, WebPersistedConversation,
    },
};
use crate::{
    error::{Result, WebError},
    opfs_handle::OpfsSyncHandle,
    storage::OpfsHandleMultiplexer,
};

/// Zero-clone serialization view matching [`super::types::WebChatConversationShard`] on disk.
#[derive(Serialize)]
struct WebChatConversationShardRef<'a> {
    schema_version: u32,
    conversation: &'a WebPersistedConversation,
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn open_opfs_chat_handle(path: &str, create: bool) -> Result<OpfsSyncHandle> {
    crate::opfs_handle::open_opfs_file(path, create).await
}

pub(super) fn read_bytes_from_handle(handle: &OpfsSyncHandle) -> Result<Vec<u8>> {
    let size = handle.get_size()?;
    if size == 0 {
        return Ok(Vec::new());
    }
    let len = usize::try_from(size)
        .map_err(|err| WebError::Opfs(format!("OPFS chat store size overflow: {err}")))?;
    let mut buf = vec![0u8; len];
    let read_len = handle.read_at(0, &mut buf)?;
    buf.truncate(read_len);
    Ok(buf)
}

pub(super) fn serialize_index(index: &WebChatStoreIndex) -> Result<Vec<u8>> {
    serde_json::to_vec(index)
        .map_err(|err| WebError::Opfs(format!("Failed to serialize WebChatStoreIndex: {err}")))
}

pub(super) fn serialize_shard(conversation: &WebPersistedConversation) -> Result<Vec<u8>> {
    let shard_ref = WebChatConversationShardRef {
        schema_version: WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION,
        conversation,
    };
    serde_json::to_vec(&shard_ref).map_err(|err| {
        WebError::Opfs(format!(
            "Failed to serialize conversation shard '{}': {err}",
            conversation.id
        ))
    })
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn read_file_ephemeral(
    write_mux: &OpfsHandleMultiplexer,
    path: &str,
) -> Result<Vec<u8>> {
    write_mux.read_all_bytes_ephemeral(path).await
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn remove_file_if_present(
    write_mux: &OpfsHandleMultiplexer,
    path: &str,
) -> Result<()> {
    if write_mux.has_cached_handle(path) {
        write_mux.close_file(path)?;
    }
    if crate::opfs_handle::exists_opfs_file(path).await? {
        crate::opfs_handle::remove_opfs_file(path).await?;
    }
    Ok(())
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn cleanup_temp_file_after_error(write_mux: &OpfsHandleMultiplexer, temp_path: &str) {
    if let Err(err) = remove_file_if_present(write_mux, temp_path).await {
        tracing::warn!(
            path = %temp_path,
            error = %err,
            "Failed cleaning up staged OPFS chat store .tmp file after write/rename error"
        );
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn write_bytes_ephemeral_atomic(
    write_mux: &OpfsHandleMultiplexer,
    target_path: &str,
    json_bytes: &[u8],
) -> Result<()> {
    let temp_path = ChatStorePaths::temp_path(target_path);
    if let Err(write_err) = write_mux
        .write_all_bytes_ephemeral(&temp_path, json_bytes)
        .await
    {
        cleanup_temp_file_after_error(write_mux, &temp_path).await;
        return Err(write_err);
    }
    if write_mux.has_cached_handle(target_path) {
        write_mux.close_file(target_path)?;
    }
    if let Err(rename_err) = crate::opfs_handle::rename_opfs_file(&temp_path, target_path).await {
        cleanup_temp_file_after_error(write_mux, &temp_path).await;
        return Err(rename_err);
    }
    Ok(())
}

/// Performs transparent one-time migration from a parsed legacy v1 [`WebChatStoreSnapshot`] into
/// per-conversation shards (`chat/convs/<id>.json`) plus the compact sharded index
/// (`chat/index.json`), removing `legacy_file_to_remove` strictly AFTER every shard and the index
/// have succeeded.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn write_sharded_migration(
    paths: &ChatStorePaths,
    write_mux: &OpfsHandleMultiplexer,
    legacy_snap: &WebChatStoreSnapshot,
    legacy_file_to_remove: Option<&str>,
) -> Result<()> {
    let index = WebChatStoreIndex::from_snapshot(legacy_snap)?;
    for (conv_id, conv) in &legacy_snap.conversations {
        let shard_id = ValidatedConversationId::parse(conv_id)?;
        let shard_path = paths.shard_path(&shard_id);
        let shard_bytes = serialize_shard(conv)?;
        write_bytes_ephemeral_atomic(write_mux, &shard_path, &shard_bytes).await?;
    }
    let index_bytes = serialize_index(&index)?;
    write_bytes_ephemeral_atomic(write_mux, &paths.index_path, &index_bytes).await?;
    if let Some(legacy_file) = legacy_file_to_remove {
        remove_file_if_present(write_mux, legacy_file).await?;
    }
    Ok(())
}

impl OpfsChatStore {
    pub(super) fn write_mux(&self) -> Arc<OpfsHandleMultiplexer> {
        self.multiplexer
            .clone()
            .unwrap_or_else(crate::storage::shared_worker_opfs_multiplexer)
    }

    pub(super) fn has_open_index_handle(&self) -> Result<bool> {
        let guard = self
            .handle
            .read()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        let is_open = guard.as_ref().is_some_and(|handle| !handle.is_closed());
        drop(guard);
        Ok(is_open)
    }

    pub(super) fn close_index_handle_for_mutation(&self) -> Result<()> {
        if let Some(ref mux) = self.multiplexer
            && let Err(err) = mux.close_file(&self.paths.index_path)
        {
            tracing::debug!(
                error = %err,
                path = %self.paths.index_path,
                "OpfsChatStore close_file before index mutation"
            );
        }
        let prev = {
            let mut guard = self
                .handle
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            guard.take()
        };
        if let Some(handle) = prev {
            handle.close();
        }
        Ok(())
    }

    pub(super) fn read_index_bytes_sync(&self) -> Result<Vec<u8>> {
        let existing_bytes = {
            let guard = self
                .handle
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            match guard.as_ref() {
                Some(handle) if !handle.is_closed() => Some(read_bytes_from_handle(handle)?),
                Some(_closed) => None,
                None => {
                    drop(guard);
                    return Ok(Vec::new());
                }
            }
        };
        if let Some(bytes) = existing_bytes {
            return Ok(bytes);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if crate::opfs_handle::mock_registry::lookup(&self.paths.index_path)?.is_none() {
                return Ok(Vec::new());
            }
            let reopened = crate::opfs_handle::open_opfs_file_sync(&self.paths.index_path, false)?;
            let raw_bytes = match read_bytes_from_handle(&reopened) {
                Ok(bytes) => bytes,
                Err(err) => {
                    reopened.close();
                    return Err(err);
                }
            };
            if let Some(ref mux) = self.multiplexer {
                mux.register_sync_handle(&self.paths.index_path, reopened.clone());
            }
            let mut guard = self.handle.write().map_err(|err| {
                reopened.close();
                WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}"))
            })?;
            *guard = Some(reopened);
            drop(guard);
            Ok(raw_bytes)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(WebError::Opfs(format!(
                "OPFS chat store index handle '{}' is closed; use async API to reopen on wasm32",
                self.paths.index_path
            )))
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn read_index_bytes_async(&self) -> Result<Vec<u8>> {
        let existing_bytes = {
            let guard = self
                .handle
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            match guard.as_ref() {
                Some(handle) if !handle.is_closed() => Some(read_bytes_from_handle(handle)?),
                Some(_) | None => None,
            }
        };
        if let Some(bytes) = existing_bytes {
            return Ok(bytes);
        }
        if crate::opfs_handle::query_opfs_file_size(&self.paths.index_path)
            .await?
            .is_none()
        {
            return Ok(Vec::new());
        }
        let reopened = open_opfs_chat_handle(&self.paths.index_path, false).await?;
        let raw_bytes = match read_bytes_from_handle(&reopened) {
            Ok(bytes) => bytes,
            Err(err) => {
                reopened.close();
                return Err(err);
            }
        };
        if let Some(ref mux) = self.multiplexer {
            mux.register_sync_handle(&self.paths.index_path, reopened.clone());
        }
        let mut guard = self.handle.write().map_err(|err| {
            reopened.close();
            WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}"))
        })?;
        *guard = Some(reopened);
        drop(guard);
        Ok(raw_bytes)
    }

    pub(super) fn read_index_sync(&self) -> Result<WebChatStoreIndex> {
        let raw_bytes = self.read_index_bytes_sync()?;
        match layout::parse_index_document(&self.paths.index_path, &raw_bytes)? {
            ParsedIndexDocument::Empty => Ok(WebChatStoreIndex::default()),
            ParsedIndexDocument::Sharded(index) => Ok(index),
            ParsedIndexDocument::LegacySnapshot(_) => Err(WebError::Opfs(format!(
                "Unexpected unmigrated legacy v1 snapshot at '{}' in open sharded OpfsChatStore",
                self.paths.index_path
            ))),
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn read_index_async(&self) -> Result<WebChatStoreIndex> {
        let raw_bytes = self.read_index_bytes_async().await?;
        match layout::parse_index_document(&self.paths.index_path, &raw_bytes)? {
            ParsedIndexDocument::Empty => Ok(WebChatStoreIndex::default()),
            ParsedIndexDocument::Sharded(index) => Ok(index),
            ParsedIndexDocument::LegacySnapshot(_) => Err(WebError::Opfs(format!(
                "Unexpected unmigrated legacy v1 snapshot at '{}' in open sharded OpfsChatStore",
                self.paths.index_path
            ))),
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn recover_index_handle_after_swap_failure(&self) {
        match open_opfs_chat_handle(&self.paths.index_path, true).await {
            Ok(recovered) => {
                if let Some(ref mux) = self.multiplexer {
                    mux.register_sync_handle(&self.paths.index_path, recovered.clone());
                }
                match self.handle.write() {
                    Ok(mut guard) => {
                        *guard = Some(recovered);
                    }
                    Err(poison_err) => {
                        recovered.close();
                        tracing::warn!(
                            error = %poison_err,
                            path = %self.paths.index_path,
                            "OpfsChatStore handle lock poisoned during index recovery"
                        );
                    }
                }
            }
            Err(reopen_err) => {
                tracing::warn!(
                    error = %reopen_err,
                    path = %self.paths.index_path,
                    "Failed to reopen OpfsChatStore index handle after swap failure"
                );
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn write_index_atomic_async(&self, index: &WebChatStoreIndex) -> Result<()> {
        let json_bytes = serialize_index(index)?;
        let temp_path = ChatStorePaths::temp_path(&self.paths.index_path);
        let write_mux = self.write_mux();
        if let Err(write_err) = write_mux
            .write_all_bytes_ephemeral(&temp_path, &json_bytes)
            .await
        {
            cleanup_temp_file_after_error(&write_mux, &temp_path).await;
            return Err(write_err);
        }

        self.close_index_handle_for_mutation()?;

        let swap_res: Result<OpfsSyncHandle> = async {
            crate::opfs_handle::rename_opfs_file(&temp_path, &self.paths.index_path).await?;
            open_opfs_chat_handle(&self.paths.index_path, false).await
        }
        .await;
        let new_handle = match swap_res {
            Ok(handle) => handle,
            Err(swap_err) => {
                cleanup_temp_file_after_error(&write_mux, &temp_path).await;
                self.recover_index_handle_after_swap_failure().await;
                return Err(swap_err);
            }
        };
        if let Some(ref mux) = self.multiplexer {
            mux.register_sync_handle(&self.paths.index_path, new_handle.clone());
        }
        let mut guard = self.handle.write().map_err(|err| {
            new_handle.close();
            WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}"))
        })?;
        *guard = Some(new_handle);
        drop(guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn write_shard_atomic_async(
        &self,
        id: &ValidatedConversationId,
        conversation: &WebPersistedConversation,
    ) -> Result<()> {
        if conversation.id != id.as_str() {
            return Err(WebError::Opfs(format!(
                "Conversation ID '{}' does not match target shard '{id}'",
                conversation.id
            )));
        }
        let shard_path = self.paths.shard_path(id);
        let json_bytes = serialize_shard(conversation)?;
        let write_mux = self.write_mux();
        let index_pin = self
            .multiplexer
            .as_ref()
            .map(|mux| mux.pin_file_scoped(&self.paths.index_path));
        let res = write_bytes_ephemeral_atomic(&write_mux, &shard_path, &json_bytes).await;
        drop(index_pin);
        res
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn read_shard_async(
        &self,
        id: &ValidatedConversationId,
    ) -> Result<WebPersistedConversation> {
        let shard_path = self.paths.shard_path(id);
        let write_mux = self.write_mux();
        let index_pin = self
            .multiplexer
            .as_ref()
            .map(|mux| mux.pin_file_scoped(&self.paths.index_path));
        let raw_bytes_res = read_file_ephemeral(&write_mux, &shard_path).await;
        drop(index_pin);
        let raw_bytes = raw_bytes_res?;
        layout::parse_shard_bytes(&shard_path, id, &raw_bytes)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read_shard_sync(
        &self,
        id: &ValidatedConversationId,
    ) -> Result<WebPersistedConversation> {
        let shard_path = self.paths.shard_path(id);
        let handle = crate::opfs_handle::open_opfs_file_sync(&shard_path, false)?;
        let raw_res = read_bytes_from_handle(&handle);
        handle.close();
        let raw_bytes = raw_res?;
        layout::parse_shard_bytes(&shard_path, id, &raw_bytes)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn remove_shard_and_tmp_async(
        &self,
        id: &ValidatedConversationId,
    ) -> Result<()> {
        let write_mux = self.write_mux();
        let shard_path = self.paths.shard_path(id);
        let shard_tmp = ChatStorePaths::temp_path(&shard_path);
        remove_file_if_present(&write_mux, &shard_path).await?;
        remove_file_if_present(&write_mux, &shard_tmp).await?;
        Ok(())
    }
}
