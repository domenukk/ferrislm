// verification-level: V5
//! Integration tests for retention enforcement and at-rest database encryption in `RedbTrajectoryStore`.
//! Verifies Track L69.D.5 requirements:
//! - Plaintext keys and AES-GCM encrypted values for meta, snapshots, events, `session_state`, bookmarks, checkpoints, subagents.
//! - Raw bytes inspection ensuring no plaintext prompt or secret bytes leak to disk.
//! - Loud failures on wrong key or unencrypted open of encrypted database.
//! - Configuration validation when `storage.encrypted == true` without key.
//! - Multi-table retention pruning for expired conversations and artifacts.
//! - Startup and runtime wiring in `ChatApp`.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_agent::{
    BackendCaps, DurableGenerationCheckpoint, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount,
};
use flm_chat::{
    BookmarkEntry, ChatApp, ChatConfig, ChatError, ConversationId, ConversationStore,
    ConversationTree, EncryptionCipher, Page, PresetId, RunLifecycleState, SessionState,
    StorageKey, SubagentStateSnapshot, TrajectoryRepository,
    config_service::ConfigService,
    events::{ChatEvent, ChatEventRecord, EventId},
    redb_store::{FILE_TRAJECTORIES_REDB, RedbTrajectoryStore, SECS_PER_DAY},
    run::RunId,
    types::{BranchId, TurnId},
};
use flm_config::{ConfigLoader, ConfigStore as _, MemoryConfigStore};

const SECRET_PROMPT: &str = "SUPER_SECRET_USER_PROMPT_12345";
const SECRET_EVENT_TEXT: &str = "SUPER_SECRET_EVENT_CHUNK_67890";
const SECRET_BOOKMARK_NOTE: &str = "SUPER_SECRET_BOOKMARK_NOTE_ABCDE";
const SECRET_SESSION_DRAFT: &str = "SUPER_SECRET_SESSION_DRAFT_FGHIJ";
const SECRET_CHECKPOINT_PARTIAL: &str = "SUPER_SECRET_CHECKPOINT_PARTIAL_KLMNO";
const SECRET_KEY_FINDING: &str = "SUPER_SECRET_KEY_FINDING_PQRST";

const CONV_EXPIRED_ID: &str = "conv_expired_10d";
const CONV_RECENT_ID: &str = "conv_recent_2d";
const CONV_CURRENT_ID: &str = "conv_current_now";

const TURN_EXPIRED_ID: &str = "turn_expired_10d";
const TURN_RECENT_ID: &str = "turn_recent_2d";
const TURN_CURRENT_ID: &str = "turn_current_now";

const REFERENCE_NOW_SECS: u64 = 1_700_000_000;
const TEN_DAYS_AGO_SECS: u64 = REFERENCE_NOW_SECS - 10 * SECS_PER_DAY;
const TWO_DAYS_AGO_SECS: u64 = REFERENCE_NOW_SECS - 2 * SECS_PER_DAY;

const RETENTION_SEVEN_DAYS: u32 = 7;
const RETENTION_DISABLED_DAYS: u32 = 0;

fn build_tree_with_prompt(
    conv_id: &ConversationId,
    prompt: &str,
) -> Result<ConversationTree, Box<dyn Error>> {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    tree.append_user_message(prompt.to_owned(), Vec::new())?;
    tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "assistant reply".to_owned(),
    })?;
    Ok(tree)
}

fn build_events(conv_id: &ConversationId, text: &str) -> Vec<ChatEventRecord> {
    vec![ChatEventRecord {
        id: EventId::new("evt_1"),
        conversation_id: conv_id.clone(),
        turn_id: Some(TurnId::new("turn_1")),
        timestamp: REFERENCE_NOW_SECS,
        event: ChatEvent::Delta {
            text: text.to_owned(),
        },
    }]
}

fn build_checkpoint(
    conv_id: &str,
    run_id: &str,
    turn_index: usize,
    partial_text: &str,
) -> DurableGenerationCheckpoint {
    DurableGenerationCheckpoint {
        run_id: run_id.to_owned(),
        trajectory_id: conv_id.to_owned(),
        turn_index,
        model_id: "edge0-8b".to_owned(),
        committed_token_count: 16,
        partial_assistant_text: partial_text.to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: "snap_1".to_owned(),
        rng_seed_state: 42,
        partial_token_ids: vec![1, 2, 3],
        checkpointed_at_ms: REFERENCE_NOW_SECS * 1000,
    }
}

fn build_bookmark(conv_id: &ConversationId, id: &str, note: &str) -> BookmarkEntry {
    BookmarkEntry {
        id: id.to_owned(),
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        message_id: flm_chat::MessageId::new("msg_1"),
        label: "Bookmark Label".to_owned(),
        note: Some(note.to_owned()),
        created_at_ms: REFERENCE_NOW_SECS * 1000,
    }
}

fn build_subagent_state(
    conv_id: &ConversationId,
    run: &str,
    finding: &str,
) -> SubagentStateSnapshot {
    SubagentStateSnapshot {
        subagent_id: RunId::new(run),
        parent_run_id: None,
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        role: "worker".to_owned(),
        model_id: "edge0-8b".to_owned(),
        backend_id: "local".to_owned(),
        lifecycle_state: RunLifecycleState::Completed {
            summary: "done".to_owned(),
        },
        completed_steps: 1,
        key_findings: vec![finding.to_owned()],
        modified_files: Vec::new(),
        updated_at_ms: REFERENCE_NOW_SECS * 1000,
    }
}

#[derive(Debug)]
struct MockInferenceBackend {
    caps: BackendCaps,
}

impl MockInferenceBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(4096),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct MockGenerationHandle;

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(std::future::ready(None))
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle);
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_encrypted_redb_no_plaintext_bytes() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let key = StorageKey::generate()?;
    let cipher = Arc::new(EncryptionCipher::new(key.clone()));
    let conv_id = ConversationId::new("conv_secret");

    {
        let store = RedbTrajectoryStore::open_encrypted(dir.path(), cipher.clone()).await?;
        assert!(store.is_encrypted());

        // 1. Snapshot with secret prompt
        let tree = build_tree_with_prompt(&conv_id, SECRET_PROMPT)?;
        store.save_snapshot(&conv_id, &tree).await?;
        store.save_index(&[tree.summary()]).await?;

        // 2. Events with secret text
        let events = build_events(&conv_id, SECRET_EVENT_TEXT);
        store.append_events(&conv_id, &events).await?;

        // 3. Bookmark with secret note
        let bm = build_bookmark(&conv_id, "bm_secret", SECRET_BOOKMARK_NOTE);
        store.save_bookmark(&conv_id, &bm).await?;

        // 4. Checkpoint with secret partial text
        let ckpt = build_checkpoint(conv_id.as_str(), "run_secret", 0, SECRET_CHECKPOINT_PARTIAL);
        store.put_checkpoint("turn_secret", &ckpt).await?;

        // 5. Session state with secret draft
        let session = SessionState {
            composer_draft: SECRET_SESSION_DRAFT.to_owned(),
            active_conversation_id: Some(conv_id.clone()),
            ..Default::default()
        };
        store.put_session_state(&session).await?;

        // 6. Subagent state with secret finding
        let subagent = build_subagent_state(&conv_id, "sub_secret", SECRET_KEY_FINDING);
        store
            .update_subagent_state(RunId::new("sub_secret"), &subagent)
            .await?;
    }

    // Inspect raw database bytes directly on disk.
    let db_path = dir.path().join(FILE_TRAJECTORIES_REDB);
    let raw = std::fs::read(&db_path)?;

    let secrets = [
        SECRET_PROMPT,
        SECRET_EVENT_TEXT,
        SECRET_BOOKMARK_NOTE,
        SECRET_SESSION_DRAFT,
        SECRET_CHECKPOINT_PARTIAL,
        SECRET_KEY_FINDING,
    ];

    for secret in secrets {
        let leaked = raw
            .windows(secret.len())
            .any(|window| window == secret.as_bytes());
        assert!(
            !leaked,
            "plaintext secret '{secret}' leaked into raw encrypted redb file"
        );

        let grep_output = std::process::Command::new("grep")
            .arg("-a")
            .arg("-c")
            .arg(secret)
            .arg(&db_path)
            .output()?;
        let stdout = String::from_utf8_lossy(&grep_output.stdout);
        let count: usize = stdout
            .trim()
            .parse()
            .expect("grep -c stdout should be integer");
        assert_eq!(
            count, 0,
            "grep -c on raw encrypted DB must be 0 for secret '{secret}'"
        );
    }

    // Reopen with valid cipher and verify every secret value decodes correctly.
    let reopened = RedbTrajectoryStore::open_encrypted(dir.path(), cipher).await?;
    assert!(reopened.is_encrypted());

    let loaded_tree = reopened.load_conversation(&conv_id).await?;
    let found_secret_prompt = loaded_tree.active_messages().iter().any(|m| {
        m.content.iter().any(|part| match part {
            flm_agent::ContentPart::Text(t) => t.contains(SECRET_PROMPT),
            _ => false,
        })
    });
    assert!(
        found_secret_prompt,
        "secret prompt must be restored from encrypted store"
    );

    let loaded_events = reopened.load_events(&conv_id).await?;
    assert_eq!(loaded_events.len(), 1);
    match &loaded_events[0].event {
        ChatEvent::Delta { text } => assert_eq!(text, SECRET_EVENT_TEXT),
        other => panic!("unexpected event: {other:?}"),
    }

    let loaded_bms = reopened.list_bookmarks(&conv_id).await?;
    assert_eq!(loaded_bms.len(), 1);
    assert_eq!(loaded_bms[0].note.as_deref(), Some(SECRET_BOOKMARK_NOTE));

    let loaded_ckpt = reopened.get_checkpoint("turn_secret").await?.unwrap();
    assert_eq!(
        loaded_ckpt.partial_assistant_text,
        SECRET_CHECKPOINT_PARTIAL
    );

    let loaded_session = reopened.get_session_state().await?.unwrap();
    assert_eq!(loaded_session.composer_draft, SECRET_SESSION_DRAFT);

    let loaded_sub = reopened
        .load_subagent_state(&RunId::new("sub_secret"))
        .await?
        .unwrap();
    assert_eq!(loaded_sub.key_findings, vec![SECRET_KEY_FINDING]);

    Ok(())
}

#[tokio::test]
async fn test_encrypted_redb_wrong_key_or_unencrypted_fails_loudly() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let key = StorageKey::generate()?;
    let cipher = Arc::new(EncryptionCipher::new(key));
    let conv_id = ConversationId::new("conv_fail_loudly");

    {
        let store = RedbTrajectoryStore::open_encrypted(dir.path(), cipher).await?;
        let tree = build_tree_with_prompt(&conv_id, "hello sensitive world")?;
        store.save_snapshot(&conv_id, &tree).await?;
    }

    // 1. Opening with wrong encryption key must fail loudly with DecryptionFailed.
    let wrong_key = StorageKey::generate()?;
    let wrong_cipher = Arc::new(EncryptionCipher::new(wrong_key));
    let wrong_store = RedbTrajectoryStore::open_encrypted(dir.path(), wrong_cipher).await?;
    let wrong_result = wrong_store.load_conversation(&conv_id).await;
    assert!(
        matches!(wrong_result, Err(ChatError::DecryptionFailed { .. })),
        "expected DecryptionFailed error when opening with wrong key"
    );
    drop(wrong_store);

    // 2. Opening without cipher on encrypted database must fail loudly with Store error (invalid JSON).
    let unencrypted_store = RedbTrajectoryStore::open(dir.path()).await?;
    let unenc_result = unencrypted_store.load_conversation(&conv_id).await;
    assert!(
        matches!(unenc_result, Err(ChatError::Store { .. })),
        "expected Store error when opening encrypted database unencrypted"
    );

    Ok(())
}

#[tokio::test]
async fn test_config_encrypted_without_key_fails_loudly() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let toml = r"
[storage]
encrypted = true
";
    let memory_store = Arc::new(MemoryConfigStore::new());
    memory_store.write_atomic(flm_config::ConfigLayer::User, toml)?;
    let loader = ConfigLoader::with_store(memory_store);
    let config_service = Arc::new(ConfigService::new(loader)?);

    let mut cfg = ChatConfig::new(dir.path());
    cfg.config_service = Some(config_service);

    let backend = Arc::new(MockInferenceBackend::new());
    let outcome = ChatApp::open(cfg, backend).await;
    assert!(
        matches!(outcome, Err(ChatError::InvalidKey { .. })),
        "ChatApp::open must fail loudly when storage.encrypted == true without key"
    );

    Ok(())
}

#[tokio::test]
async fn test_redb_retention_pruning() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store = RedbTrajectoryStore::open(dir.path()).await?;

    let expired = ConversationId::new(CONV_EXPIRED_ID);
    let recent = ConversationId::new(CONV_RECENT_ID);
    let current = ConversationId::new(CONV_CURRENT_ID);

    // Populate data for all three conversations.
    let convs = [
        (&expired, TURN_EXPIRED_ID, TEN_DAYS_AGO_SECS),
        (&recent, TURN_RECENT_ID, TWO_DAYS_AGO_SECS),
        (&current, TURN_CURRENT_ID, REFERENCE_NOW_SECS),
    ];

    let mut summaries = Vec::new();
    for (conv_id, turn_id, updated_at) in convs {
        let tree = build_tree_with_prompt(conv_id, "prompt")?;
        store.save_snapshot(conv_id, &tree).await?;
        store
            .append_events(conv_id, &build_events(conv_id, "event"))
            .await?;
        store
            .save_bookmark(conv_id, &build_bookmark(conv_id, "bm_1", "note"))
            .await?;
        let ckpt = build_checkpoint(conv_id.as_str(), "run_1", 0, "checkpoint partial");
        store.put_checkpoint(turn_id, &ckpt).await?;

        let mut sum = tree.summary();
        sum.updated_at = updated_at;
        summaries.push(sum);
    }

    store.save_index(&summaries).await?;

    // Set active session pointing to the expired conversation.
    let session = SessionState {
        active_conversation_id: Some(expired.clone()),
        ..Default::default()
    };
    store.put_session_state(&session).await?;

    // Enforce retention of 7 days against REFERENCE_NOW_SECS.
    // 10-day-old conversation is expired (< 7 days cutoff).
    // 2-day-old and current conversations are retained.
    let pruned = store
        .enforce_retention(RETENTION_SEVEN_DAYS, REFERENCE_NOW_SECS)
        .await?;
    assert_eq!(pruned, 1, "expected exactly 1 pruned conversation");

    // Verify expired conversation and its artifacts are cleaned up.
    assert!(matches!(
        store.load_conversation(&expired).await,
        Err(ChatError::ConversationNotFound { .. })
    ));
    assert_eq!(store.load_events(&expired).await?.len(), 0);
    assert_eq!(store.list_bookmarks(&expired).await?.len(), 0);
    assert_eq!(store.get_checkpoint(TURN_EXPIRED_ID).await?, None);

    // Verify recent and current conversations and their artifacts are preserved.
    assert!(store.load_conversation(&recent).await.is_ok());
    assert_eq!(store.load_events(&recent).await?.len(), 1);
    assert_eq!(store.list_bookmarks(&recent).await?.len(), 1);
    assert!(store.get_checkpoint(TURN_RECENT_ID).await?.is_some());

    assert!(store.load_conversation(&current).await.is_ok());
    assert_eq!(store.load_events(&current).await?.len(), 1);
    assert_eq!(store.list_bookmarks(&current).await?.len(), 1);
    assert!(store.get_checkpoint(TURN_CURRENT_ID).await?.is_some());

    // Verify session state reset active conversation because expired was pruned.
    let active_session = store.get_session_state().await?.unwrap();
    assert_eq!(
        active_session.active_conversation_id, None,
        "session state active conversation must be cleared when pruned"
    );

    // Verify index updated to only 2 conversations.
    let remaining_index = store.load_index().await?;
    assert_eq!(remaining_index.len(), 2);
    let mut ids: Vec<&str> = remaining_index.iter().map(|s| s.id.as_str()).collect();
    ids.sort_unstable();
    let mut expected_ids = [recent.as_str(), current.as_str()];
    expected_ids.sort_unstable();
    assert_eq!(ids, expected_ids);

    // Idempotence: running retention again returns 0.
    let pruned_again = store
        .enforce_retention(RETENTION_SEVEN_DAYS, REFERENCE_NOW_SECS)
        .await?;
    assert_eq!(pruned_again, 0, "subsequent retention check must prune 0");

    // Retention disabled (0 days) does not prune anything.
    let pruned_disabled = store
        .enforce_retention(
            RETENTION_DISABLED_DAYS,
            REFERENCE_NOW_SECS + 100 * SECS_PER_DAY,
        )
        .await?;
    assert_eq!(
        pruned_disabled, 0,
        "retention_days = 0 must disable pruning"
    );

    Ok(())
}

#[tokio::test]
async fn test_chat_app_retention_wiring() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let now = flm_chat::types::current_timestamp_secs();

    // 1. Prepare database directly with one old conversation (10 days old) and one fresh one.
    {
        let store = RedbTrajectoryStore::open(dir.path()).await?;
        let exp_id = ConversationId::new("conv_app_expired");
        let cur_id = ConversationId::new("conv_app_current");

        let tree_exp = build_tree_with_prompt(&exp_id, "old prompt")?;
        let tree_cur = build_tree_with_prompt(&cur_id, "new prompt")?;

        store.save_snapshot(&exp_id, &tree_exp).await?;
        store.save_snapshot(&cur_id, &tree_cur).await?;

        let mut sum_exp = tree_exp.summary();
        sum_exp.updated_at = now.saturating_sub(10 * SECS_PER_DAY);

        let mut sum_cur = tree_cur.summary();
        sum_cur.updated_at = now;

        store.save_index(&[sum_exp, sum_cur]).await?;
    }

    // 2. Open ChatApp configured with 7 days retention.
    // Startup must automatically prune the 10-day-old conversation.
    let cfg = ChatConfig::new(dir.path()).with_retention_days(RETENTION_SEVEN_DAYS);
    let backend = Arc::new(MockInferenceBackend::new());
    let app = ChatApp::open(cfg, backend).await?;

    let summaries = app.conversations(Page::default()).await?;
    assert_eq!(
        summaries.len(),
        1,
        "startup retention must have pruned expired conversation"
    );
    assert_eq!(summaries[0].id.as_str(), "conv_app_current");

    // 3. Runtime enforce_retention(None) uses configured retention_days (7) and prunes 0 now.
    let pruned_none = app.enforce_retention(None).await?;
    assert_eq!(pruned_none, 0);

    // 4. Runtime enforce_retention(Some(7)) returns 0 since only fresh conversation remains.
    let pruned_some = app.enforce_retention(Some(RETENTION_SEVEN_DAYS)).await?;
    assert_eq!(pruned_some, 0);

    Ok(())
}
