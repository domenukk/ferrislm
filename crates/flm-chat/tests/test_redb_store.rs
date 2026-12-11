// verification-level: V5
//! Integration tests for `RedbTrajectoryStore`: per-table persistence, reopen durability,
//! encryption at rest, deletion cascade and migration from the legacy JSON layout.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_chat::{
    BookmarkEntry, ConversationId, ConversationStore, ConversationTree, EncryptionCipher,
    FileConversationStore, PresetId, RunLifecycleState, StorageKey, SubagentStateSnapshot,
    TrajectoryRepository,
    events::{ChatEvent, ChatEventRecord, EventId},
    redb_store::{FILE_TRAJECTORIES_REDB, RedbTrajectoryStore},
    run::RunId,
    types::{BranchId, TurnId},
};

const CONVERSATION_ID: &str = "conv_redb_1";
const OTHER_CONVERSATION_ID: &str = "conv_redb_2";
const SECRET_PROMPT: &str = "the-secret-prompt-that-must-not-leak";
const EVENT_TIMESTAMP: u64 = 1_700_000_000;

fn build_tree(conv_id: &ConversationId, prompt: &str) -> Result<ConversationTree, Box<dyn Error>> {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    tree.append_user_message(prompt.to_owned(), Vec::new())?;
    tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "answer".to_owned(),
    })?;
    Ok(tree)
}

fn delta_events(conv_id: &ConversationId, count: u64) -> Vec<ChatEventRecord> {
    (0..count)
        .map(|n| ChatEventRecord {
            id: EventId::new(format!("evt_{n}")),
            conversation_id: conv_id.clone(),
            turn_id: Some(TurnId::new("turn_1")),
            timestamp: EVENT_TIMESTAMP + n,
            event: ChatEvent::Delta {
                text: format!("chunk {n}"),
            },
        })
        .collect()
}

fn bookmark(conv_id: &ConversationId, id: &str) -> BookmarkEntry {
    BookmarkEntry {
        id: id.to_owned(),
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        message_id: flm_chat::MessageId::new("msg_1"),
        label: format!("label {id}"),
        note: None,
        created_at_ms: EVENT_TIMESTAMP,
    }
}

fn subagent_state(conv_id: &ConversationId, run: &str) -> SubagentStateSnapshot {
    SubagentStateSnapshot {
        subagent_id: RunId::new(run),
        parent_run_id: None,
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        role: "researcher".to_owned(),
        model_id: "edge0-8b".to_owned(),
        backend_id: "local".to_owned(),
        lifecycle_state: RunLifecycleState::Queued,
        completed_steps: 0,
        key_findings: Vec::new(),
        modified_files: Vec::new(),
        updated_at_ms: EVENT_TIMESTAMP,
    }
}

#[tokio::test]
async fn events_append_in_order_and_survive_reopen() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let conv_id = ConversationId::new(CONVERSATION_ID);
    let tree = build_tree(&conv_id, "hello")?;
    {
        let store = RedbTrajectoryStore::open(dir.path()).await?;
        store.save_snapshot(&conv_id, &tree).await?;
        store.save_index(&[tree.summary()]).await?;
        store
            .append_events(&conv_id, &delta_events(&conv_id, 3))
            .await?;
        // A second append must continue the sequence, not overwrite it.
        store
            .append_events(&conv_id, &delta_events(&conv_id, 2))
            .await?;
        store.append_events(&conv_id, &[]).await?;
    }
    let reopened = RedbTrajectoryStore::open(dir.path()).await?;
    assert!(reopened.db_path().ends_with(FILE_TRAJECTORIES_REDB));
    assert_eq!(reopened.load_index().await?, vec![tree.summary()]);
    assert_eq!(reopened.load_conversation(&conv_id).await?, tree);
    let events = reopened.load_events(&conv_id).await?;
    let texts: Vec<String> = events
        .iter()
        .map(|record| match &record.event {
            ChatEvent::Delta { text } => text.clone(),
            other => format!("unexpected {other:?}"),
        })
        .collect();
    assert_eq!(
        texts,
        ["chunk 0", "chunk 1", "chunk 2", "chunk 0", "chunk 1"]
    );
    Ok(())
}

#[tokio::test]
async fn missing_conversation_is_reported_not_defaulted() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store = RedbTrajectoryStore::open(dir.path()).await?;
    let missing = ConversationId::new("conv_missing");
    let outcome = store.load_conversation(&missing).await;
    assert!(matches!(
        outcome,
        Err(flm_chat::ChatError::ConversationNotFound { id }) if id == missing
    ));
    assert_eq!(store.load_events(&missing).await?.len(), 0);
    Ok(())
}

#[tokio::test]
async fn delete_cascades_to_events_and_bookmarks_but_not_neighbours() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let store = RedbTrajectoryStore::open(dir.path()).await?;
    let a = ConversationId::new(CONVERSATION_ID);
    let b = ConversationId::new(OTHER_CONVERSATION_ID);
    for id in [&a, &b] {
        store.save_snapshot(id, &build_tree(id, "prompt")?).await?;
        store.append_events(id, &delta_events(id, 2)).await?;
        store.save_bookmark(id, &bookmark(id, "bm_1")).await?;
        store.save_bookmark(id, &bookmark(id, "bm_2")).await?;
    }
    assert_eq!(store.list_bookmarks(&a).await?.len(), 2);
    assert!(store.delete_bookmark(&a, "bm_2").await?);
    assert!(!store.delete_bookmark(&a, "bm_2").await?);
    assert_eq!(store.list_bookmarks(&a).await?.len(), 1);

    store.delete_conversation(&a).await?;
    assert!(
        store
            .load_conversation(&a)
            .await
            .is_err_and(|err| matches!(err, flm_chat::ChatError::ConversationNotFound { .. }))
    );
    assert_eq!(store.load_events(&a).await?.len(), 0);
    assert_eq!(store.list_bookmarks(&a).await?.len(), 0);
    // Neighbour untouched.
    assert_eq!(store.load_events(&b).await?.len(), 2);
    assert_eq!(store.list_bookmarks(&b).await?.len(), 2);
    Ok(())
}

#[tokio::test]
async fn run_and_subagent_state_round_trip() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store = RedbTrajectoryStore::open(dir.path()).await?;
    let conv_id = ConversationId::new(CONVERSATION_ID);
    let other = ConversationId::new(OTHER_CONVERSATION_ID);
    store
        .update_subagent_state(RunId::new("run_b"), &subagent_state(&conv_id, "run_b"))
        .await?;
    store
        .update_subagent_state(RunId::new("run_a"), &subagent_state(&conv_id, "run_a"))
        .await?;
    store
        .update_subagent_state(
            RunId::new("run_other"),
            &subagent_state(&other, "run_other"),
        )
        .await?;
    let listed = store.list_subagent_states(&conv_id).await?;
    let ids: Vec<&str> = listed.iter().map(|s| s.subagent_id.as_str()).collect();
    assert_eq!(ids, ["run_a", "run_b"]);
    assert_eq!(
        store.load_subagent_state(&RunId::new("run_a")).await?,
        Some(subagent_state(&conv_id, "run_a"))
    );
    assert_eq!(store.load_subagent_state(&RunId::new("nope")).await?, None);

    let running = RunLifecycleState::Running {
        step_index: 4,
        active_tool: Some("shell".to_owned()),
    };
    store
        .update_run_lifecycle_state(RunId::new("run_z"), &RunLifecycleState::Queued)
        .await?;
    store
        .update_run_lifecycle_state(RunId::new("run_a"), &running)
        .await?;
    assert_eq!(
        store.load_run_lifecycle_state(&RunId::new("run_a")).await?,
        Some(running.clone())
    );
    let all = store.list_all_run_lifecycle_states().await?;
    assert_eq!(
        all,
        vec![
            (RunId::new("run_a"), running),
            (RunId::new("run_z"), RunLifecycleState::Queued)
        ]
    );
    Ok(())
}

#[tokio::test]
async fn encrypted_store_leaks_no_plaintext_and_rejects_wrong_key() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let conv_id = ConversationId::new(CONVERSATION_ID);
    let tree = build_tree(&conv_id, SECRET_PROMPT)?;
    let key = StorageKey::generate()?;
    {
        let store = RedbTrajectoryStore::open_encrypted(
            dir.path(),
            Arc::new(EncryptionCipher::new(key.clone())),
        )
        .await?;
        assert!(store.is_encrypted());
        store.save_snapshot(&conv_id, &tree).await?;
        store.save_index(&[tree.summary()]).await?;
        store
            .append_events(&conv_id, &delta_events(&conv_id, 1))
            .await?;
        assert_eq!(store.load_conversation(&conv_id).await?, tree);
    }
    let raw = std::fs::read(dir.path().join(FILE_TRAJECTORIES_REDB))?;
    let leaked = raw
        .windows(SECRET_PROMPT.len())
        .any(|window| window == SECRET_PROMPT.as_bytes());
    assert!(!leaked, "plaintext prompt found in encrypted database file");

    let wrong_key = RedbTrajectoryStore::open_encrypted(
        dir.path(),
        Arc::new(EncryptionCipher::new(StorageKey::generate()?)),
    )
    .await?;
    assert!(matches!(
        wrong_key.load_conversation(&conv_id).await,
        Err(flm_chat::ChatError::DecryptionFailed { .. })
    ));
    drop(wrong_key);

    let no_key = RedbTrajectoryStore::open(dir.path()).await?;
    assert!(
        no_key
            .load_conversation(&conv_id)
            .await
            .is_err_and(|err| matches!(err, flm_chat::ChatError::Store { .. }))
    );
    Ok(())
}

#[tokio::test]
async fn import_from_legacy_file_store_copies_everything() -> Result<(), Box<dyn Error>> {
    let legacy_dir = tempfile::tempdir()?;
    let new_dir = tempfile::tempdir()?;
    let legacy = FileConversationStore::new(legacy_dir.path());
    let a = ConversationId::new(CONVERSATION_ID);
    let b = ConversationId::new(OTHER_CONVERSATION_ID);
    let tree_a = build_tree(&a, "first")?;
    let tree_b = build_tree(&b, "second")?;
    legacy.save_snapshot(&a, &tree_a).await?;
    legacy.save_snapshot(&b, &tree_b).await?;
    legacy.append_events(&a, &delta_events(&a, 3)).await?;
    legacy
        .save_index(&[tree_a.summary(), tree_b.summary()])
        .await?;

    let store = RedbTrajectoryStore::open(new_dir.path()).await?;
    assert_eq!(store.import_from(&legacy).await?, 2);
    // Importing twice must not duplicate the event log.
    assert_eq!(store.import_from(&legacy).await?, 2);

    assert_eq!(store.load_index().await?, legacy.load_index().await?);
    assert_eq!(
        store.load_conversation(&a).await?,
        legacy.load_conversation(&a).await?
    );
    assert_eq!(store.load_conversation(&b).await?, tree_b);
    assert_eq!(store.load_events(&a).await?.len(), 3);
    assert_eq!(store.load_events(&b).await?.len(), 0);
    Ok(())
}
