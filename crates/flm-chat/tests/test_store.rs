// verification-level: V5
//! Integration tests for `FileConversationStore`, atomic writes, snapshots, and index operations.
#![cfg(test)]

use std::{error::Error, path::PathBuf};

use flm_chat::{
    ConversationId, ConversationStore, ConversationTree, DurableGenerationCheckpoint,
    FileConversationStore, FinishReason, HostCallbackConversationStore, InFlightTurnRef, MessageId,
    PresetId, SessionState, SharedHostDatabase, TurnStats, Usage,
    events::{ChatEvent, ChatEventRecord},
    types::TurnId,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {e}"
            );
        }
    }
}

#[tokio::test]
async fn test_store_index_and_snapshot_lifecycle() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-store-test")?;
    let store = FileConversationStore::new(temp_dir.path());

    // Initially index is empty
    let initial_index = store.load_index().await?;
    assert_eq!(initial_index.len(), 0);

    let conv_id = ConversationId::new("conv_store_lifecycle_1");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());

    let u1 = tree.append_user_message("Hello persistent world".to_owned(), Vec::new())?;
    let a1 = tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "Response text".to_owned(),
    })?;

    // Save snapshot
    store.save_snapshot(&conv_id, &tree).await?;

    // Update index
    let summary = tree.summary();
    store.save_index(std::slice::from_ref(&summary)).await?;

    // Reload index
    let loaded_index = store.load_index().await?;
    assert_eq!(loaded_index.len(), 1);
    assert_eq!(loaded_index.first(), Some(&summary));

    // Reload conversation tree from snapshot
    let loaded_tree = store.load_conversation(&conv_id).await?;
    assert_eq!(loaded_tree.conversation_id, conv_id);
    assert_eq!(loaded_tree.total_message_count(), 2);
    assert_eq!(loaded_tree.root, Some(u1));
    assert_eq!(loaded_tree.cursor, Some(a1));

    // Delete conversation
    store.delete_conversation(&conv_id).await?;
    let index_after_del = store.load_index().await?;
    assert_eq!(index_after_del.len(), 0);
    Ok(())
}

#[tokio::test]
async fn test_store_events_append_and_replay() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-events-test")?;
    let store = FileConversationStore::new(temp_dir.path());

    let conv_id = ConversationId::new("conv_events_replay_1");
    let turn_id = TurnId::new("turn_001");
    let msg_id = MessageId::new("msg_001");

    let events = vec![
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::TurnStarted {
                turn: turn_id.clone(),
                message: msg_id,
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::Delta {
                text: "Streaming piece 1 ".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id.clone()),
            ChatEvent::Delta {
                text: "Streaming piece 2.".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn_id),
            ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 4,
                    completion_tokens: 6,
                    total_tokens: 10,
                },
                stats: TurnStats::default(),
            },
        ),
    ];

    store.append_events(&conv_id, &events).await?;

    let loaded_events = store.load_events(&conv_id).await?;
    assert_eq!(loaded_events.len(), 4);
    assert_eq!(
        loaded_events.get(1).map(|e| &e.event),
        events.get(1).map(|e| &e.event)
    );
    assert_eq!(
        loaded_events.get(2).map(|e| &e.event),
        events.get(2).map(|e| &e.event)
    );
    Ok(())
}

#[tokio::test]
async fn test_host_callback_store_session_state_and_checkpoints_roundtrip()
-> Result<(), Box<dyn Error>> {
    let shared_db = SharedHostDatabase::new();
    let conv_id = ConversationId::new("conv_web_session_cp_1");
    let turn_id = TurnId::new("turn_checkpoint_1");

    // Phase 1: Verify empty initial state
    let store_1 = HostCallbackConversationStore::from_shared_host_db(&shared_db);
    assert_eq!(store_1.get_session_state().await?, None);
    assert_eq!(store_1.get_checkpoint(turn_id.as_str()).await?, None);

    let session_state = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: Some("anchor_div_99".to_owned()),
        composer_draft: "Draft text awaiting submit".to_owned(),
        backlog: vec!["follow up prompt 1".to_owned()],
        model_override: Some("edge0-8b".to_owned()),
        session_mode_override: None,
        workbench_layout: Some("split_view_horizontal".to_owned()),
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            1_700_000_123,
        )),
        workspace_context: None,
        ..Default::default()
    };

    let checkpoint = DurableGenerationCheckpoint {
        run_id: "run_agent_web_001".to_owned(),
        trajectory_id: conv_id.to_string(),
        turn_index: 2,
        model_id: "edge0-8b".to_owned(),
        committed_token_count: 32,
        partial_assistant_text: "Let me check the web database.".to_owned(),
        partial_thinking_text: "Checking indexeddb records".to_owned(),
        radix_kv_snapshot_id: "snap_web_turn_1".to_owned(),
        rng_seed_state: 998_877,
        partial_token_ids: vec![101, 102, 103],
        checkpointed_at_ms: 1_700_000_123_456,
    };

    // Phase 2: Put session_state and checkpoint
    store_1.put_session_state(&session_state).await?;
    store_1
        .put_checkpoint(turn_id.as_str(), &checkpoint)
        .await?;

    // Immediate read-after-write
    assert_eq!(
        store_1.get_session_state().await?,
        Some(session_state.clone())
    );
    assert_eq!(
        store_1.get_checkpoint(turn_id.as_str()).await?,
        Some(checkpoint.clone())
    );

    // Phase 3: Simulate browser tab unload & reload by dropping store_1 and creating store_2 from shared_db
    drop(store_1);
    let store_2 = HostCallbackConversationStore::from_shared_host_db(&shared_db);

    // Gate R red assertion: committed_token_count expected 999999 vs 32
    let reloaded_cp = store_2
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint must exist after reload");
    assert_eq!(reloaded_cp.committed_token_count, 32);

    assert_eq!(
        store_2.get_session_state().await?,
        Some(session_state.clone())
    );
    assert_eq!(
        store_2.get_checkpoint(turn_id.as_str()).await?,
        Some(checkpoint.clone())
    );

    // Phase 4: Delete checkpoint and verify removal survives another reload
    store_2.delete_checkpoint(turn_id.as_str()).await?;
    assert_eq!(store_2.get_checkpoint(turn_id.as_str()).await?, None);

    drop(store_2);
    let store_3 = HostCallbackConversationStore::from_shared_host_db(&shared_db);
    assert_eq!(store_3.get_checkpoint(turn_id.as_str()).await?, None);
    assert_eq!(store_3.get_session_state().await?, Some(session_state));

    Ok(())
}
