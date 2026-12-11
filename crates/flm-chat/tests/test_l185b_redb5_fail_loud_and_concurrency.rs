// verification-level: V5
#![forbid(unsafe_code)]
//! `L185.B` V5 integration tests for `redb 5.0.0` fail-loud forward-schema / format-upgrade /
//! lock-conflict / cipher-mismatch rejection, mid-turn crash-journal recovery, uncommitted
//! `WriteTransaction` MVCC rollback, corrupted/truncated header handling, row-level corruption
//! isolation across `TABLE_PENDING_DECISIONS`, and multi-threaded concurrent read/write safety.
#![cfg(test)]

use std::{
    fs,
    path::Path,
    sync::{Arc, Barrier},
    thread,
};

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableGenerationCheckpoint, DurableLedgerStore, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, ToolIdempotencyClass,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, ChatEventRecord, ConversationId, ConversationStore,
    ConversationTree, EventId, InFlightTurnRef, PendingDecisionKind, PendingDecisionRecord,
    PresetId, RedbPermissionGrantStore, RedbTrajectoryStore, SessionState, TurnId,
    backend::MockBackend,
    encryption::{EncryptionCipher, STORAGE_KEY_BYTES, StorageKey},
    ledger_store::{
        KEY_APP_STATE_SNAPSHOT_CURRENT, KEY_DURABLE_LEDGER_CURRENT, RedbDurableLedgerStore,
        TABLE_APP_STATE_SNAPSHOT, TABLE_DURABLE_LEDGER, TABLE_TURN_QUEUE,
    },
    recent_db_recovery_reports,
    redb_decisions::{META_STORE_GENERATION_KEY, TABLE_PENDING_DECISIONS},
    redb_store::{
        CURRENT_STORE_SCHEMA_VERSION, FILE_TRAJECTORIES_REDB, KEY_SESSION_STATE_CURRENT,
        META_INDEX_KEY, META_SCHEMA_VERSION_KEY, TABLE_EVENTS, TABLE_META, TABLE_SESSION_STATE,
        TABLE_SNAPSHOTS,
    },
};
use redb::{
    Database, DatabaseError, Durability, ReadOnlyDatabase, ReadableDatabase as _, TableHandle as _,
};
use sha2::{Digest as _, Sha256};

const REDB_SLOT0_VERSION_OFFSET: usize = 64;
const REDB_SLOT1_VERSION_OFFSET: usize = 192;
const REDB_LEGACY_FILE_FORMAT_VERSION_2: u8 = 2;
const QUARANTINE_FILE_MARKER: &str = ".corrupt";
const SHADOW_BACKUP_FILE: &str = "trajectories.redb.bak";
const EXPECTED_FLM_CHAT_TABLE_COUNT: usize = 17;
const ALL_FLM_CHAT_TABLE_NAMES: [&str; EXPECTED_FLM_CHAT_TABLE_COUNT] = [
    "app_state_snapshot",
    "async_tasks",
    "bookmarks",
    "checkpoints",
    "durable_ledger",
    "events",
    "meta",
    "pending_approvals",
    "pending_decisions",
    "permission_grants",
    "run_lifecycle",
    "scheduled_scripts",
    "scheduled_timers",
    "session_state",
    "snapshots",
    "subagent_states",
    "turn_queue",
];

const BASE_TS_SECS: u64 = 1_760_000_000;
const BASE_TS_MS: u64 = 1_760_000_000_000;
const MOCK_CONTEXT_TOKENS: usize = 4096;
const CONCURRENT_WORKERS: usize = 4;
const CONCURRENT_OPS_PER_WORKER: usize = 12;
const CORRUPT_HEADER_OVERWRITE_BYTES: usize = 512;
const TRUNCATED_HEADER_BYTES: usize = 32;
const CIPHER_KEY_A: [u8; STORAGE_KEY_BYTES] = [0x3A; STORAGE_KEY_BYTES];
const CIPHER_KEY_B: [u8; STORAGE_KEY_BYTES] = [0xC5; STORAGE_KEY_BYTES];

fn has_quarantined_file(dir: &Path) -> bool {
    fs::read_dir(dir)
        .expect("read_dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .any(|name| name.contains(QUARANTINE_FILE_MARKER))
}

fn list_sorted_table_names(db_path: &Path) -> Vec<String> {
    let ro_db = ReadOnlyDatabase::open(db_path).expect("open ReadOnlyDatabase");
    let rtxn = ro_db.begin_read().expect("begin_read");
    assert_eq!(rtxn.list_multimap_tables().expect("multimaps").count(), 0);
    let mut names: Vec<String> = rtxn
        .list_tables()
        .expect("list_tables")
        .map(|handle| handle.name().to_owned())
        .collect();
    names.sort();
    names
}

#[tokio::test]
async fn test_forward_schema_format_upgrade_lock_conflict_and_cipher_mismatch_fail_loud() {
    for forward_version in [CURRENT_STORE_SCHEMA_VERSION + 1, u32::MAX] {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join(FILE_TRAJECTORIES_REDB);
        {
            let store = RedbTrajectoryStore::open(dir.path()).await.expect("seed");
            let conv = ConversationId::new("conv_future_safe");
            store
                .save_snapshot(
                    &conv,
                    &ConversationTree::new(conv.clone(), PresetId::assistant()),
                )
                .await
                .expect("save snapshot");
        }
        {
            let db = Database::open(&db_path).expect("open raw");
            let mut txn = db.begin_write().expect("begin write");
            txn.set_durability(Durability::Immediate)
                .expect("durability");
            {
                let encoded = serde_json::to_vec(&forward_version).expect("json");
                txn.open_table(TABLE_META)
                    .expect("meta")
                    .insert(META_SCHEMA_VERSION_KEY, encoded.as_slice())
                    .expect("insert forward schema_version");
            }
            txn.commit().expect("commit");
        }
        let sha_before = Sha256::digest(fs::read(&db_path).expect("read before"));

        let err = RedbTrajectoryStore::open(dir.path())
            .await
            .expect_err("forward schema_version must fail loud");
        assert!(err.to_string().contains(&format!(
            "unsupported store schema_version {forward_version}"
        )));
        assert!(!has_quarantined_file(dir.path()));
        assert_eq!(
            Sha256::digest(fs::read(&db_path).expect("read after")),
            sha_before,
            "forward-schema DB must stay byte-for-byte untouched on disk"
        );
    }

    // AES-GCM encrypted store: missing key, wrong key, and forward schema all fail loud.
    let enc_dir = tempfile::tempdir().expect("tempdir");
    let cipher_a = Arc::new(EncryptionCipher::new(StorageKey::from_bytes(CIPHER_KEY_A)));
    let cipher_b = Arc::new(EncryptionCipher::new(StorageKey::from_bytes(CIPHER_KEY_B)));
    {
        let enc = RedbTrajectoryStore::open_encrypted(enc_dir.path(), Arc::clone(&cipher_a))
            .await
            .expect("open encrypted");
        let conv = ConversationId::new("conv_enc");
        enc.save_snapshot(
            &conv,
            &ConversationTree::new(conv.clone(), PresetId::assistant()),
        )
        .await
        .expect("save encrypted snapshot");
    }
    let missing_key_err = RedbTrajectoryStore::open(enc_dir.path())
        .await
        .expect("open without key")
        .load_index()
        .await
        .expect_err("missing key must fail loud");
    assert!(missing_key_err.to_string().contains("encrypted record"));
    let wrong_key_err = RedbTrajectoryStore::open_encrypted(enc_dir.path(), cipher_b)
        .await
        .expect("open wrong key")
        .load_index()
        .await
        .expect_err("wrong key must fail loud");
    assert_ne!(wrong_key_err.to_string(), "");
    {
        let enc_path = enc_dir.path().join(FILE_TRAJECTORIES_REDB);
        let db = Database::open(&enc_path).expect("open raw encrypted");
        let mut txn = db.begin_write().expect("begin write");
        txn.set_durability(Durability::Immediate)
            .expect("durability");
        {
            let sealed = cipher_a
                .encrypt(&serde_json::to_vec(&(CURRENT_STORE_SCHEMA_VERSION + 5)).expect("json"))
                .expect("encrypt forward schema");
            txn.open_table(TABLE_META)
                .expect("meta")
                .insert(META_SCHEMA_VERSION_KEY, sealed.as_slice())
                .expect("insert sealed forward schema");
        }
        txn.commit().expect("commit");
        drop(db);
        let enc_sha_before = Sha256::digest(fs::read(&enc_path).expect("read enc before"));
        let enc_err = RedbTrajectoryStore::open_encrypted(enc_dir.path(), cipher_a)
            .await
            .expect_err("encrypted forward schema must fail loud");
        assert!(
            enc_err
                .to_string()
                .contains("unsupported store schema_version")
        );
        assert!(!has_quarantined_file(enc_dir.path()));
        assert_eq!(
            Sha256::digest(fs::read(&enc_path).expect("read enc after")),
            enc_sha_before
        );
    }

    // On-disk format version 2 -> DatabaseError::UpgradeRequired(2) fails loud without quarantine.
    let fmt_dir = tempfile::tempdir().expect("tempdir");
    let fmt_path = fmt_dir.path().join(FILE_TRAJECTORIES_REDB);
    {
        let db = Database::create(&fmt_path).expect("create baseline v3 db");
        let txn = db.begin_write().expect("begin write");
        drop(txn.open_table(TABLE_META).expect("init meta"));
        txn.commit().expect("commit");
    }
    let mut fmt_bytes = fs::read(&fmt_path).expect("read");
    fmt_bytes[REDB_SLOT0_VERSION_OFFSET] = REDB_LEGACY_FILE_FORMAT_VERSION_2;
    fmt_bytes[REDB_SLOT1_VERSION_OFFSET] = REDB_LEGACY_FILE_FORMAT_VERSION_2;
    fs::write(&fmt_path, &fmt_bytes).expect("write v2 version slots");
    let fmt_sha_before = Sha256::digest(&fmt_bytes);
    assert!(matches!(
        Database::open(&fmt_path).expect_err("raw UpgradeRequired"),
        DatabaseError::UpgradeRequired(REDB_LEGACY_FILE_FORMAT_VERSION_2)
    ));
    let store_fmt_err = RedbTrajectoryStore::open(fmt_dir.path())
        .await
        .expect_err("store must fail loud on UpgradeRequired");
    assert!(
        store_fmt_err
            .to_string()
            .contains("format upgrade required")
    );
    assert!(!has_quarantined_file(fmt_dir.path()));
    assert_eq!(
        Sha256::digest(fs::read(&fmt_path).expect("read after")),
        fmt_sha_before
    );

    // Live external lock -> DatabaseAlreadyOpen fails loud without quarantine.
    let lock_dir = tempfile::tempdir().expect("tempdir");
    let held_db = Database::create(lock_dir.path().join(FILE_TRAJECTORIES_REDB)).expect("lock");
    let lock_err = RedbTrajectoryStore::open(lock_dir.path())
        .await
        .expect_err("locked db must fail loud");
    assert!(
        lock_err.to_string().contains("already open") && !has_quarantined_file(lock_dir.path())
    );
    drop(held_db);
}

async fn seed_mid_turn_crash_store(crash_dir: &Path, conv_id: &ConversationId, turn_id: &TurnId) {
    let store = RedbTrajectoryStore::open(crash_dir).await.expect("open");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let u = tree
        .append_user_message("Explain redb copy-on-write recovery".to_owned(), Vec::new())
        .expect("user");
    let a = tree
        .append_assistant_message("redb maintains dual commit slots".to_owned())
        .expect("assistant");
    assert!(!u.as_str().is_empty() && !a.as_str().is_empty());
    store
        .save_snapshot(conv_id, &tree)
        .await
        .expect("save snap");
    store
        .append_events(
            conv_id,
            &[ChatEventRecord {
                id: EventId::new("ev_committed_delta"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: BASE_TS_SECS,
                event: ChatEvent::Delta {
                    text: " with xxh3 checksums.".to_owned(),
                },
            }],
        )
        .await
        .expect("append delta");
    store
        .save_generation_checkpoint(&DurableGenerationCheckpoint {
            run_id: turn_id.as_str().to_owned(),
            trajectory_id: conv_id.as_str().to_owned(),
            turn_index: 1,
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 19,
            partial_token_ids: vec![7, 8, 9],
            partial_assistant_text: "redb maintains dual commit slots with xxh3 checksums."
                .to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "kv_midturn".to_owned(),
            rng_seed_state: 99,
            checkpointed_at_ms: BASE_TS_MS,
        })
        .await
        .expect("save checkpoint");
    let mut sess = SessionState::new();
    sess.active_conversation_id = Some(conv_id.clone());
    sess.in_flight = Some(InFlightTurnRef::new(
        conv_id.clone(),
        turn_id.clone(),
        BASE_TS_SECS,
    ));
    store.put_session_state(&sess).await.expect("put session");
    let seeded_gen = store
        .save_pending_decision(&PendingDecisionRecord::new(
            conv_id.clone(),
            PendingDecisionKind::UserQuestion {
                question_id: "dec_valid_survives".to_owned(),
                prompt: "Resume interrupted stream?".to_owned(),
                options: vec!["resume".to_owned()],
                allow_freeform: false,
            },
            BASE_TS_MS,
            None,
        ))
        .await
        .expect("save decision");
    assert!(seeded_gen >= 1);
}

fn inject_uncommitted_write_rollback_and_corrupt_decision_row(
    db_path: &Path,
    conv_id: &ConversationId,
) {
    let db = Database::open(db_path).expect("open raw");
    let uncommitted = db.begin_write().expect("begin uncommitted");
    {
        uncommitted
            .open_table(TABLE_SNAPSHOTS)
            .expect("snapshots")
            .insert("conv_rolled_back", b"{}".as_slice())
            .expect("insert");
        uncommitted
            .open_table(TABLE_EVENTS)
            .expect("events")
            .insert((conv_id.as_str(), 99_u64), b"{}".as_slice())
            .expect("insert");
        uncommitted
            .open_table(TABLE_TURN_QUEUE)
            .expect("turn_queue")
            .insert((conv_id.as_str(), 99_u64), b"{}".as_slice())
            .expect("insert");
        uncommitted
            .open_table(TABLE_META)
            .expect("meta")
            .insert(META_INDEX_KEY, b"[]".as_slice())
            .expect("insert");
        uncommitted
            .open_table(TABLE_SESSION_STATE)
            .expect("session")
            .remove(KEY_SESSION_STATE_CURRENT)
            .expect("remove");
        uncommitted
            .open_table(TABLE_APP_STATE_SNAPSHOT)
            .expect("app_state")
            .insert(KEY_APP_STATE_SNAPSHOT_CURRENT, b"{}".as_slice())
            .expect("insert");
        uncommitted
            .open_table(TABLE_DURABLE_LEDGER)
            .expect("ledger")
            .insert(KEY_DURABLE_LEDGER_CURRENT, b"{}".as_slice())
            .expect("insert");
    }
    drop(uncommitted);

    let row_txn = db.begin_write().expect("begin row_txn");
    {
        row_txn
            .open_table(TABLE_PENDING_DECISIONS)
            .expect("pending_decisions")
            .insert("dec_bad", b"{bad\xff".as_slice())
            .expect("insert bad decision");
        row_txn
            .open_table(TABLE_META)
            .expect("meta")
            .insert(META_STORE_GENERATION_KEY, b"{bad".as_slice())
            .expect("insert bad generation");
    }
    row_txn.commit().expect("commit");
}

#[tokio::test]
async fn test_mid_turn_crash_journal_drop_rollback_row_isolation_and_corrupt_header_salvage() {
    let crash_dir = tempfile::tempdir().expect("tempdir");
    let db_path = crash_dir.path().join(FILE_TRAJECTORIES_REDB);
    let conv_id = ConversationId::new("conv_midturn_crash");
    let turn_id = TurnId::new("turn_midturn_crash");
    seed_mid_turn_crash_store(crash_dir.path(), &conv_id, &turn_id).await;
    inject_uncommitted_write_rollback_and_corrupt_decision_row(&db_path, &conv_id);

    {
        let reopened = RedbTrajectoryStore::open(crash_dir.path())
            .await
            .expect("reopen after rollback");
        let rollback_err = reopened
            .load_conversation(&ConversationId::new("conv_rolled_back"))
            .await
            .expect_err("rolled-back conversation must not exist");
        assert_ne!(rollback_err.to_string(), "");
        assert_eq!(
            reopened.load_events(&conv_id).await.expect("events").len(),
            1
        );
        assert_eq!(
            reopened
                .load_queued_turns_for_conv(&conv_id)
                .await
                .expect("queue")
                .len(),
            0
        );
        let decs = reopened.list_pending_decisions().await.expect("decisions");
        assert_eq!(decs.len(), 1);
        assert_eq!(decs[0].decision_id, "dec_valid_survives");
        assert_eq!(reopened.store_generation().await.expect("gen"), 0);
        assert!(
            reopened
                .remove_pending_decision("dec_bad")
                .await
                .expect("remove bad")
                .is_none()
        );
        assert_eq!(reopened.store_generation().await.expect("gen bumped"), 1);
    }

    // Corrupt 512-byte header without shadow backup: raw Database::open fails loud; ChatApp salvages.
    let bak = crash_dir.path().join(SHADOW_BACKUP_FILE);
    if bak.exists() {
        fs::remove_file(&bak).expect("remove bak");
    }
    let mut damaged = fs::read(&db_path).expect("read db");
    damaged[..CORRUPT_HEADER_OVERWRITE_BYTES].fill(0xA5);
    fs::write(&db_path, &damaged).expect("write damaged header");
    let raw_hdr_err = Database::open(&db_path).expect_err("corrupted header must fail loud");
    assert_ne!(raw_hdr_err.to_string(), "");

    let app = ChatApp::open(
        ChatConfig::new(crash_dir.path()),
        Arc::new(MockBackend::new(
            vec!["resumed".to_owned()],
            MOCK_CONTEXT_TOKENS,
        )),
    )
    .await
    .expect("salvage corrupted mid-turn store");
    assert!(has_quarantined_file(crash_dir.path()) && !recent_db_recovery_reports().is_empty());
    let text: String = app
        .redb_store()
        .load_conversation(&conv_id)
        .await
        .expect("conversation")
        .nodes
        .values()
        .map(flm_chat::tree::MessageNode::content_text)
        .collect::<Vec<_>>()
        .join(" ");
    assert!(text.contains("dual commit slots") && text.contains("with xxh3 checksums."));
    assert_eq!(
        app.redb_store()
            .get_checkpoint(turn_id.as_str())
            .await
            .expect("get_checkpoint")
            .expect("salvaged checkpoint")
            .committed_token_count,
        19
    );
}

#[tokio::test]
async fn test_truncated_and_malformed_header_probes_recover_cleanly() {
    for (payload, expect_quarantine) in [
        (b"".as_slice(), false),
        (b"redb\x1a".as_slice(), true),
        ([0_u8; TRUNCATED_HEADER_BYTES].as_slice(), true),
        (b"NOT_A_REDB_FILE_0123456789".as_slice(), true),
    ] {
        let case_dir = tempfile::tempdir().expect("tempdir");
        let case_db = case_dir.path().join(FILE_TRAJECTORIES_REDB);
        fs::write(&case_db, payload).expect("write malformed");
        let writable_err = Database::open(&case_db).expect_err("Database::open must fail loud");
        let Err(readonly_err) = ReadOnlyDatabase::open(&case_db) else {
            panic!("ReadOnlyDatabase::open must fail loud");
        };
        assert!(!writable_err.to_string().is_empty() && !readonly_err.to_string().is_empty());
        let recovered = RedbTrajectoryStore::open(case_dir.path())
            .await
            .expect("recover malformed file without panicking");
        assert_eq!(has_quarantined_file(case_dir.path()), expect_quarantine);
        assert_eq!(
            recovered.schema_version().await.expect("version"),
            CURRENT_STORE_SCHEMA_VERSION
        );
        drop(recovered);
        assert_eq!(list_sorted_table_names(&case_db), ALL_FLM_CHAT_TABLE_NAMES);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_multithreaded_concurrent_read_write_safety_across_store_handles_redb_5_0_0() {
    let temp = tempfile::tempdir().expect("tempdir");
    let primary = RedbTrajectoryStore::open(temp.path())
        .await
        .expect("primary");
    let secondary = RedbTrajectoryStore::open(temp.path())
        .await
        .expect("secondary");
    let sync_ledger = RedbDurableLedgerStore::open_in_dir(temp.path()).expect("ledger");
    let sync_grants = RedbPermissionGrantStore::open_in_dir(temp.path()).expect("grants");

    let barrier = Arc::new(Barrier::new(CONCURRENT_WORKERS));
    let mut os_handles = Vec::with_capacity(CONCURRENT_WORKERS);
    for worker_idx in 0..CONCURRENT_WORKERS {
        let (b, ledger_h, grants_h) = (
            Arc::clone(&barrier),
            sync_ledger.clone(),
            sync_grants.clone(),
        );
        os_handles.push(thread::spawn(move || {
            b.wait();
            for step in 0..CONCURRENT_OPS_PER_WORKER {
                let task_id =
                    AsyncTaskId::parse(&format!("task_{:04}", worker_idx * 100 + step + 1))
                        .expect("task_id");
                ledger_h
                    .upsert_async_task(&DurableAsyncTaskRecord {
                        task_id,
                        owner_run_id: format!("worker_{worker_idx}"),
                        tool_name: "clock".to_owned(),
                        kind: AsyncTaskKind::ToolCall {
                            tool_name: "clock".to_owned(),
                        },
                        args_json: "{}".to_owned(),
                        idempotency: ToolIdempotencyClass::IdempotentRetryable,
                        pre_edit_vfs_snapshot_id: None,
                        child_subagent_run_id: None,
                        live_output_tail: String::new(),
                        state: DurableAsyncTaskState::Running,
                        started_at_ms: BASE_TS_MS,
                        workspace_context: None,
                    })
                    .expect("upsert_async_task");
                grants_h
                    .save_grant(&PermissionGrantRecord {
                        grant_id: format!("g_{worker_idx}_{step}"),
                        scope: PermissionGrantScope::Global,
                        tool_name: "file_read".to_owned(),
                        resource_pattern: format!("dir_{worker_idx}/**"),
                        decision: PermissionGrantDecision::Allow,
                        created_at_unix_ms: BASE_TS_MS,
                    })
                    .expect("save_grant");
                assert!(
                    !ledger_h
                        .load_ledger_snapshot()
                        .expect("load_ledger")
                        .expect("present")
                        .async_tasks
                        .is_empty()
                );
                assert_ne!(grants_h.list_grants().expect("list_grants").len(), 0);
            }
        }));
    }

    let mut async_handles = Vec::with_capacity(CONCURRENT_WORKERS);
    for worker_idx in 0..CONCURRENT_WORKERS {
        let writer = if worker_idx % 2 == 0 {
            primary.clone()
        } else {
            secondary.clone()
        };
        let reader = secondary.clone();
        async_handles.push(tokio::spawn(async move {
            let conv = ConversationId::new(format!("conv_mt_{worker_idx}"));
            let mut tree = ConversationTree::new(conv.clone(), PresetId::assistant());
            let msg = tree
                .append_user_message(format!("worker {worker_idx} root"), Vec::new())
                .expect("user");
            assert_ne!(msg.as_str(), "");
            writer.save_snapshot(&conv, &tree).await.expect("save snap");

            let mut prev_gen = 0_u64;
            for step in 0..CONCURRENT_OPS_PER_WORKER {
                writer
                    .append_events(
                        &conv,
                        &[ChatEventRecord {
                            id: EventId::new(format!("ev_{worker_idx}_{step}")),
                            conversation_id: conv.clone(),
                            turn_id: None,
                            timestamp: BASE_TS_SECS + step as u64,
                            event: ChatEvent::Delta {
                                text: format!(" [{worker_idx}:{step}]"),
                            },
                        }],
                    )
                    .await
                    .expect("append_events");
                let new_gen = writer
                    .save_pending_decision(&PendingDecisionRecord::new(
                        conv.clone(),
                        PendingDecisionKind::UserQuestion {
                            question_id: format!("dec_{worker_idx}_{step}"),
                            prompt: format!("step {step}?"),
                            options: Vec::new(),
                            allow_freeform: true,
                        },
                        BASE_TS_MS + step as u64,
                        None,
                    ))
                    .await
                    .expect("save_pending_decision");
                assert!(new_gen > prev_gen);
                prev_gen = new_gen;

                assert_eq!(
                    reader
                        .load_conversation(&conv)
                        .await
                        .expect("conv")
                        .conversation_id,
                    conv
                );
                assert_eq!(
                    reader.load_events(&conv).await.expect("events").len(),
                    step + 1
                );
                assert!(
                    reader
                        .load_index()
                        .await
                        .expect("index")
                        .iter()
                        .any(|s| s.id == conv)
                );
            }
        }));
    }

    for task in async_handles {
        task.await.expect("join async");
    }
    for handle in os_handles {
        handle.join().expect("join thread");
    }
    drop((primary, secondary, sync_ledger, sync_grants));

    let expected_total = CONCURRENT_WORKERS * CONCURRENT_OPS_PER_WORKER;
    let cold = RedbTrajectoryStore::open(temp.path())
        .await
        .expect("cold reopen");
    assert!(!has_quarantined_file(temp.path()));
    assert_eq!(
        cold.load_index().await.expect("index").len(),
        CONCURRENT_WORKERS
    );
    for worker_idx in 0..CONCURRENT_WORKERS {
        let conv = ConversationId::new(format!("conv_mt_{worker_idx}"));
        assert_eq!(
            cold.load_events(&conv).await.expect("events").len(),
            CONCURRENT_OPS_PER_WORKER
        );
    }
    assert_eq!(
        cold.list_pending_decisions()
            .await
            .expect("decisions")
            .len(),
        expected_total
    );
    assert_eq!(
        cold.store_generation().await.expect("generation"),
        expected_total as u64
    );
    assert_eq!(
        cold.list_permission_grants().expect("grants").len(),
        expected_total
    );
    assert_eq!(
        cold.load_ledger_snapshot()
            .expect("ledger")
            .expect("present")
            .async_tasks
            .len(),
        expected_total
    );
}
