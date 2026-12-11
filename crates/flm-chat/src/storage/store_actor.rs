//! Background store actor managing serial access to disk snapshots, event logs, and metadata index.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::durable::DurableGenerationCheckpoint;
use tokio::sync::{RwLock, mpsc, oneshot};

use crate::{
    attachments::{AttachmentStore, DEFAULT_MAX_ATTACHMENT_BYTES, GcReport},
    error::ChatError,
    events::ChatEventRecord,
    search::ConversationSearchIndex,
    session_state::SessionState,
    store::ConversationStore,
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, Page, PresetId},
};

/// Storage actor commands dispatched across mpsc channels.
#[derive(Debug)]
pub enum ActorCommand {
    /// Lists paginated conversation summaries from index.
    ListConversations {
        /// Requested pagination page and limit.
        page: Page,
        /// Response channel for list results.
        reply: oneshot::Sender<Result<Vec<ConversationSummary>, ChatError>>,
    },
    /// Initializes and persists a new conversation tree.
    CreateConversation {
        /// Execution preset identifier.
        preset: PresetId,
        /// Response channel with new conversation identifier.
        reply: oneshot::Sender<Result<ConversationId, ChatError>>,
    },
    /// Loads a conversation tree snapshot and uncommitted events.
    GetConversation {
        /// Conversation identifier to load.
        id: ConversationId,
        /// Response channel with loaded tree.
        reply: oneshot::Sender<Result<ConversationTree, ChatError>>,
    },
    /// Persists an updated tree snapshot and appended event records.
    SaveConversation {
        /// Target conversation identifier.
        id: ConversationId,
        /// Updated tree state.
        tree: Box<ConversationTree>,
        /// Appended event records to append to log.
        events: Vec<ChatEventRecord>,
        /// Response channel confirming write completion.
        reply: oneshot::Sender<Result<(), ChatError>>,
    },
    /// Updates the conversation title in snapshot and global index.
    UpdateConversationTitle {
        /// Target conversation identifier.
        id: ConversationId,
        /// Synthesized or user-specified title.
        title: String,
        /// Optional confirmation channel.
        reply: Option<oneshot::Sender<Result<(), ChatError>>>,
    },
    /// Deletes a conversation tree, events, and triggers orphaned attachment cleanup.
    DeleteConversation {
        /// Conversation identifier to delete.
        id: ConversationId,
        /// Response channel confirming deletion.
        reply: oneshot::Sender<Result<(), ChatError>>,
    },
    /// Scans for and removes unreferenced attachment blobs across all conversations.
    GcAttachments {
        /// Response channel yielding the GC summary report.
        reply: oneshot::Sender<Result<GcReport, ChatError>>,
    },
    /// Retrieves current session state.
    GetSessionState {
        /// Response channel with retrieved session state.
        reply: oneshot::Sender<Result<Option<SessionState>, ChatError>>,
    },
    /// Persists session state.
    PutSessionState {
        /// State to persist.
        state: Box<SessionState>,
        /// Response channel confirming write completion.
        reply: oneshot::Sender<Result<(), ChatError>>,
    },
    /// Prunes conversations older than `retention_days`.
    EnforceRetention {
        /// Retention threshold in days.
        retention_days: u32,
        /// Current timestamp in UTC seconds.
        now_secs: u64,
        /// Response channel with number of deleted conversations.
        reply: oneshot::Sender<Result<usize, ChatError>>,
    },
    /// Retrieves a generation checkpoint by turn ID.
    GetCheckpoint {
        /// Turn identifier.
        turn_id: String,
        /// Response channel with retrieved checkpoint.
        reply: oneshot::Sender<Result<Option<DurableGenerationCheckpoint>, ChatError>>,
    },
    /// Persists a generation checkpoint.
    PutCheckpoint {
        /// Turn identifier.
        turn_id: String,
        /// Checkpoint to persist.
        checkpoint: Box<DurableGenerationCheckpoint>,
        /// Response channel confirming write.
        reply: oneshot::Sender<Result<(), ChatError>>,
    },
    /// Deletes a generation checkpoint by turn ID.
    DeleteCheckpoint {
        /// Turn identifier.
        turn_id: String,
        /// Response channel confirming deletion.
        reply: oneshot::Sender<Result<(), ChatError>>,
    },
    /// Runs scalable trajectory compression, artifact cleanup, and retention pruning.
    RunMaintenance {
        /// Session maintenance and compression configuration.
        config: Box<flm_config::SessionConfig>,
        /// Current timestamp in UTC seconds.
        now_secs: u64,
        /// Response channel yielding the maintenance report.
        reply: oneshot::Sender<Result<crate::maintenance::MaintenanceReport, ChatError>>,
    },
}

async fn handle_list_conversations(
    store: &Arc<dyn ConversationStore>,
    page: Page,
) -> Result<Vec<ConversationSummary>, ChatError> {
    let mut list = store.load_index().await?;
    list.sort_by(ConversationSummary::cmp_overview_order);
    let total = list.len();
    if page.offset >= total {
        Ok(Vec::new())
    } else {
        let end = (page.offset.saturating_add(page.limit)).min(total);
        Ok(list.get(page.offset..end).unwrap_or(&[]).to_vec())
    }
}

async fn handle_create_conversation(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    preset: PresetId,
) -> Result<ConversationId, ChatError> {
    let id = ConversationId::new(uuid::Uuid::new_v4().to_string());
    let tree = ConversationTree::new(id.clone(), preset);
    store.save_snapshot(&id, &tree).await?;

    if let Some(idx) = search_index {
        idx.write().await.index_tree(&tree);
    }

    let mut index = match store.load_index().await {
        Ok(idx) => idx,
        Err(err) => {
            tracing::warn!("failed loading index during create for '{id}': {err}");
            Vec::new()
        }
    };
    index.retain(|s| s.id != id);
    index.insert(0, tree.summary());
    index.sort_by(ConversationSummary::cmp_overview_order);
    store.save_index(&index).await?;
    Ok(id)
}

async fn update_index_for_saved_tree(
    store: &Arc<dyn ConversationStore>,
    id: &ConversationId,
    tree: &ConversationTree,
) {
    match store.load_index().await {
        Ok(mut index) => {
            let mut summary = tree.summary();
            if let Some(pos) = index.iter().position(|s| s.id == *id) {
                if let Some(item) = index.get_mut(pos) {
                    summary.is_pinned = item.is_pinned;
                    summary.is_archived = item.is_archived;
                    summary.live_state = item.live_state.clone();
                    summary.unread_badge = item.unread_badge;
                    summary.unread_turn_count = item.unread_turn_count;
                    summary.last_read_at_ms = item.last_read_at_ms;
                    if summary.last_read_message_id.is_none() {
                        summary.last_read_message_id = item.last_read_message_id.clone();
                    }
                    summary.last_activity_at_ms =
                        summary.last_activity_at_ms.max(item.last_activity_at_ms);
                    if summary.last_message_preview.is_none() {
                        summary.last_message_preview = item.last_message_preview.clone();
                    }
                    *item = summary;
                }
            } else {
                index.insert(0, summary);
            }
            index.sort_by(ConversationSummary::cmp_overview_order);
            if let Err(e) = store.save_index(&index).await {
                tracing::warn!("failed updating store index for '{id}': {e}");
            }
        }
        Err(err) => {
            tracing::warn!("failed loading index during save for '{id}': {err}");
        }
    }
}

async fn handle_save_conversation(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    id: &ConversationId,
    tree: ConversationTree,
    events: Vec<ChatEventRecord>,
    turn_counters: &mut HashMap<ConversationId, usize>,
    snapshot_interval: usize,
) -> Result<(), ChatError> {
    let mut failure = if events.is_empty() {
        None
    } else {
        store.append_events(id, &events).await.err()
    };

    let counter = turn_counters.entry(id.clone()).or_insert(0);
    *counter = counter.saturating_add(1);

    if let Err(err) = store.save_snapshot(id, &tree).await {
        failure = Some(err);
    }
    if *counter >= snapshot_interval {
        *counter = 0;
    }

    if let Some(idx) = search_index {
        idx.write().await.index_tree(&tree);
    }

    update_index_for_saved_tree(store, id, &tree).await;

    match failure {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

async fn handle_update_title(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    id: &ConversationId,
    title: &str,
) -> Result<(), ChatError> {
    let mut tree = store.materialize_conversation(id).await?;
    tree.title = title.to_owned();
    store.save_snapshot(id, &tree).await?;

    if let Some(idx) = search_index {
        idx.write().await.update_title(id, title);
    }

    match store.load_index().await {
        Ok(mut index) => {
            if let Some(pos) = index.iter().position(|s| s.id == *id) {
                if let Some(item) = index.get_mut(pos) {
                    title.clone_into(&mut item.title);
                }
            } else {
                let mut summary = tree.summary();
                title.clone_into(&mut summary.title);
                index.push(summary);
            }
            store.save_index(&index).await?;
        }
        Err(err) => {
            tracing::warn!("failed loading index during update title for '{id}': {err}");
        }
    }
    Ok(())
}

async fn handle_gc_attachments(
    store: &Arc<dyn ConversationStore>,
    store_dir: &Path,
) -> Result<GcReport, ChatError> {
    let att_store = AttachmentStore::new(store_dir, DEFAULT_MAX_ATTACHMENT_BYTES);
    let blobs = att_store.list_blobs().await?;
    if blobs.is_empty() {
        return Ok(GcReport::default());
    }

    let index = match store.load_index().await {
        Ok(idx) => idx,
        Err(err) => {
            tracing::error!("failed loading index for attachment GC: {err}");
            return Err(err);
        }
    };

    let mut active_hashes: std::collections::HashSet<String> = std::collections::HashSet::new();
    for summary in index {
        match store.load_conversation(&summary.id).await {
            Ok(tree) => {
                for node in tree.nodes.values() {
                    for att in &node.attachments {
                        active_hashes.insert(att.hash.clone());
                    }
                }
            }
            Err(err) => {
                tracing::error!(
                    "failed loading conversation '{}' during attachment GC, aborting GC: {err}",
                    summary.id
                );
                return Err(err);
            }
        }
    }

    att_store.gc_unreferenced_attachments(&active_hashes).await
}

async fn handle_delete_conversation(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    store_dir: &Path,
    id: &ConversationId,
    turn_counters: &mut HashMap<ConversationId, usize>,
) -> Result<(), ChatError> {
    let res = store.delete_conversation(id).await;
    let removed = turn_counters.remove(id);
    if removed.is_none() {
        tracing::trace!("conversation turn counter was not cached");
    }

    if let Some(idx) = search_index {
        idx.write().await.remove_conversation(id);
    }

    if let Err(err) = handle_gc_attachments(store, store_dir).await {
        tracing::warn!("attachment GC failed after deleting conversation '{id}': {err}");
    }

    res
}

pub(crate) async fn run_store_actor(
    mut rx: mpsc::Receiver<ActorCommand>,
    store: Arc<dyn ConversationStore>,
    search_index: Option<Arc<RwLock<ConversationSearchIndex>>>,
    store_dir: PathBuf,
    snapshot_interval: usize,
) {
    let mut turn_counters: HashMap<ConversationId, usize> = HashMap::new();

    while let Some(cmd) = rx.recv().await {
        dispatch_actor_command(
            cmd,
            &store,
            search_index.as_ref(),
            &store_dir,
            &mut turn_counters,
            snapshot_interval,
        )
        .await;
    }
}

fn send_reply<T: std::fmt::Debug>(reply: oneshot::Sender<T>, val: T, op: &str) {
    if let Err(e) = reply.send(val) {
        tracing::trace!("{op} requester dropped channel: {e:?}");
    }
}

async fn handle_enforce_retention(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    retention_days: u32,
    now_secs: u64,
) -> Result<usize, ChatError> {
    let res = store.enforce_retention(retention_days, now_secs).await;
    match &res {
        Ok(count) if *count > 0 => {
            if let Some(idx) = search_index {
                let fresh_index = crate::search::build_initial_search_index(store).await;
                *idx.write().await = fresh_index;
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::warn!("retention enforcement failed: {err}");
        }
    }
    res
}

async fn handle_run_maintenance(
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    config: &flm_config::SessionConfig,
    now_secs: u64,
) -> Result<crate::maintenance::MaintenanceReport, ChatError> {
    let res = store.run_maintenance(config, now_secs).await;
    match &res {
        Ok(rep) => {
            if rep.removed_conversations > 0
                && let Some(idx) = search_index
            {
                let fresh_index = crate::search::build_initial_search_index(store).await;
                *idx.write().await = fresh_index;
            }
        }
        Err(err) => {
            tracing::debug!("maintenance run failed before search index rebuild: {err}");
        }
    }
    res
}

async fn dispatch_actor_command(
    cmd: ActorCommand,
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    store_dir: &Path,
    turn_counters: &mut HashMap<ConversationId, usize>,
    snapshot_interval: usize,
) {
    match cmd {
        ActorCommand::ListConversations { page, reply } => {
            send_reply(reply, handle_list_conversations(store, page).await, "list");
        }
        ActorCommand::CreateConversation { preset, reply } => {
            send_reply(
                reply,
                handle_create_conversation(store, search_index, preset).await,
                "create",
            );
        }
        ActorCommand::GetConversation { id, reply } => {
            send_reply(reply, store.materialize_conversation(&id).await, "get");
        }
        ActorCommand::SaveConversation {
            id,
            tree,
            events,
            reply,
        } => {
            let res = handle_save_conversation(
                store,
                search_index,
                &id,
                *tree,
                events,
                turn_counters,
                snapshot_interval,
            )
            .await;
            send_reply(reply, res, "save");
        }
        ActorCommand::UpdateConversationTitle { id, title, reply } => {
            let res = handle_update_title(store, search_index, &id, &title).await;
            if let Some(r) = reply {
                send_reply(r, res, "update title");
            }
        }
        ActorCommand::DeleteConversation { id, reply } => {
            let res =
                handle_delete_conversation(store, search_index, store_dir, &id, turn_counters)
                    .await;
            send_reply(reply, res, "delete");
        }
        other => {
            dispatch_aux_actor_command(other, store, search_index, store_dir).await;
        }
    }
}

async fn dispatch_aux_actor_command(
    cmd: ActorCommand,
    store: &Arc<dyn ConversationStore>,
    search_index: Option<&Arc<RwLock<ConversationSearchIndex>>>,
    store_dir: &Path,
) {
    match cmd {
        ActorCommand::GcAttachments { reply } => {
            send_reply(
                reply,
                handle_gc_attachments(store, store_dir).await,
                "gc attachments",
            );
        }
        ActorCommand::GetSessionState { reply } => {
            send_reply(reply, store.get_session_state().await, "get session state");
        }
        ActorCommand::PutSessionState { state, reply } => {
            send_reply(
                reply,
                store.put_session_state(&state).await,
                "put session state",
            );
        }
        ActorCommand::EnforceRetention {
            retention_days,
            now_secs,
            reply,
        } => {
            let res = handle_enforce_retention(store, search_index, retention_days, now_secs).await;
            send_reply(reply, res, "enforce retention");
        }
        ActorCommand::GetCheckpoint { turn_id, reply } => {
            send_reply(
                reply,
                store.get_checkpoint(&turn_id).await,
                "get checkpoint",
            );
        }
        ActorCommand::PutCheckpoint {
            turn_id,
            checkpoint,
            reply,
        } => {
            send_reply(
                reply,
                store.put_checkpoint(&turn_id, &checkpoint).await,
                "put checkpoint",
            );
        }
        ActorCommand::DeleteCheckpoint { turn_id, reply } => {
            send_reply(
                reply,
                store.delete_checkpoint(&turn_id).await,
                "delete checkpoint",
            );
        }
        ActorCommand::RunMaintenance {
            config,
            now_secs,
            reply,
        } => {
            let res = handle_run_maintenance(store, search_index, &config, now_secs).await;
            send_reply(reply, res, "run maintenance");
        }
        _ => {}
    }
}
