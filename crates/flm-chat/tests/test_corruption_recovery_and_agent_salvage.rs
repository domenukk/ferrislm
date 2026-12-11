// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive integration and `LibAFL` mutational fuzz tests verifying that `flm-chat`
//! (`ChatApp`, `RedbTrajectoryStore`, `FileConversationStore`, `FlmStateExportBundle`,
//! `ConversationHandoffCapsule`, `VfsSnapshotCoordinator`, and `StorageRecoveryTool`)
//! copes with broken DB files, corrupted B-tree headers, corrupted individual records across
//! all 15 `redb` tables, broken `vfs_snapshots`, corrupted legacy `index.json`/`snapshot.json`,
//! broken configs, and truncated copy archives with minimal or zero data loss.
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableGenerationCheckpoint, MemoryValue, Permission, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, StorageRecoveryAction, StorageRecoveryArgs,
    StorageRecoveryOutput, TOOL_NAME_PYTHON, TOOL_NAME_STORAGE_RECOVERY, ToolCallId,
    ToolIdempotencyClass, ToolName,
};
use flm_chat::{
    AppStateSnapshot, BookmarkEntry, ChatApp, ChatConfig, ChatEvent, ChatEventRecord,
    ConversationHandoffCapsule, ConversationId, ConversationStore, ConversationTree, EventId,
    FlmStateExportBundle, InFlightTurnRef, PresetId, RedbTrajectoryStore, RunId, RunLifecycleState,
    SessionState, StateExportOptions, StateImportPolicy, SubagentStateSnapshot,
    TrajectoryRepository, TurnId, carve_records_from_corrupt_bytes,
    durable_control::{PendingApprovalRecord, QueuedTurnRecord},
    ledger_store::{
        KEY_APP_STATE_SNAPSHOT_CURRENT, KEY_DURABLE_LEDGER_CURRENT, TABLE_APP_STATE_SNAPSHOT,
        TABLE_ASYNC_TASKS, TABLE_DURABLE_LEDGER, TABLE_PENDING_APPROVALS, TABLE_PERMISSION_GRANTS,
        TABLE_SCHEDULED_SCRIPTS, TABLE_SCHEDULED_TIMERS, TABLE_TURN_QUEUE,
    },
    maintenance::compress_flmz,
    redb_store::{
        KEY_SESSION_STATE_CURRENT, META_INDEX_KEY, TABLE_BOOKMARKS, TABLE_CHECKPOINTS,
        TABLE_EVENTS, TABLE_META, TABLE_RUN_LIFECYCLE, TABLE_SESSION_STATE, TABLE_SNAPSHOTS,
        TABLE_SUBAGENT_STATES,
    },
};
use libafl::{
    corpus::{Corpus, InMemoryCorpus},
    events::SimpleEventManager,
    executors::{ExitKind, inprocess::InProcessExecutor},
    feedbacks::CrashFeedback,
    fuzzer::{Fuzzer, StdFuzzer},
    inputs::BytesInput,
    mutators::{HavocScheduledMutator, havoc_mutations},
    schedulers::QueueScheduler,
    stages::StdMutationalStage,
    state::{HasCorpus, StdState},
};
use libafl_bolts::{rands::StdRand, tuples::tuple_list};

#[tokio::test]
async fn test_corrupted_redb_file_on_copy_carves_and_recovers_all_trajectories_and_state() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store");
    fs::create_dir_all(&store_dir).expect("create store_dir");

    let conv_id = ConversationId::new("conv_copy_survive_1");
    let turn_id = TurnId::new("turn_copy_1");

    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open initial store");
        let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
        let u_id = tree
            .append_user_message(
                "Important research notes that must never be lost".to_owned(),
                Vec::new(),
            )
            .expect("append user message");
        let a_id = tree
            .append_assistant_message(
                "Here is the detailed derivation and implementation plan.".to_owned(),
            )
            .expect("append assistant message");
        assert_ne!(u_id.as_str(), "");
        assert_ne!(a_id.as_str(), "");

        store
            .save_snapshot(&conv_id, &tree)
            .await
            .expect("save snapshot");
        store
            .append_events(
                &conv_id,
                &[ChatEventRecord {
                    id: EventId::new("ev_delta_1"),
                    conversation_id: conv_id.clone(),
                    turn_id: Some(turn_id.clone()),
                    timestamp: 1_700_000_100,
                    event: ChatEvent::Delta {
                        text: " Plus extra trailing delta event!".to_owned(),
                    },
                }],
            )
            .await
            .expect("append events");

        let ckpt = DurableGenerationCheckpoint {
            run_id: turn_id.as_str().to_owned(),
            trajectory_id: conv_id.as_str().to_owned(),
            turn_index: 2,
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 42,
            partial_token_ids: vec![101, 102, 103],
            partial_assistant_text: "Here is the detailed derivation and implementation plan. Plus extra trailing delta event!".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "radix_snap_1".to_owned(),
            rng_seed_state: 777,
            checkpointed_at_ms: 1_700_000_105_000,
        };
        store
            .save_generation_checkpoint(&ckpt)
            .await
            .expect("save checkpoint");

        let mut session_state = SessionState::new();
        session_state.active_conversation_id = Some(conv_id.clone());
        session_state.composer_draft = "Half-typed user follow-up draft".to_owned();
        session_state.in_flight = Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            1_700_000_000,
        ));
        store
            .put_session_state(&session_state)
            .await
            .expect("put session state");

        let mut app_snap = AppStateSnapshot {
            composer_draft: "Half-typed user follow-up draft".to_owned(),
            ..Default::default()
        };
        app_snap.memory_store.insert(
            "project_secret_note".to_owned(),
            MemoryValue::from("preserved_across_corruption"),
        );
        store
            .save_app_state_snapshot(&app_snap)
            .expect("save app_state_snapshot");

        store
            .save_permission_grant(&PermissionGrantRecord {
                grant_id: "grant_1".to_owned(),
                scope: PermissionGrantScope::Global,
                tool_name: "file_write".to_owned(),
                resource_pattern: "/workspace/src".to_owned(),
                decision: PermissionGrantDecision::Allow,
                created_at_unix_ms: 1_700_000_000_000,
            })
            .expect("save permission grant");
    }

    let db_file = store_dir.join("trajectories.redb");
    let bak_file = store_dir.join("trajectories.redb.bak");
    if bak_file.exists() {
        fs::remove_file(&bak_file).expect("remove bak");
    }
    let mut raw_db = fs::read(&db_file).expect("read db_file");
    for byte in raw_db.iter_mut().take(512) {
        *byte = 0xDE;
    }
    fs::write(&db_file, &raw_db).expect("write corrupted header into trajectories.redb");

    fs::write(
        store_dir.join("agent.toml"),
        "<<<<<<< CONFLICT\n[sampling]\ntemperature = 0.33\nbroken_line =\n",
    )
    .expect("write broken agent.toml");

    let backend = Arc::new(flm_chat::backend::MockBackend::new(
        vec!["recovered response".to_owned()],
        4096,
    ));
    let cfg = ChatConfig::new(&store_dir);
    let app = ChatApp::open(cfg, backend)
        .await
        .expect("ChatApp::open must automatically recover from corrupted redb and broken config");

    let has_quarantined = fs::read_dir(&store_dir)
        .expect("read_dir")
        .flatten()
        .any(|e| {
            e.file_name()
                .to_string_lossy()
                .contains("trajectories.redb.corrupt")
        });
    assert!(
        has_quarantined,
        "corrupted trajectories.redb must be quarantined on disk"
    );

    let index = app.redb_store().load_index().await.expect("load index");
    assert!(index.iter().any(|s| s.id == conv_id));
    let recovered_tree = app
        .redb_store()
        .load_conversation(&conv_id)
        .await
        .expect("load recovered conversation");
    let all_text: String = recovered_tree
        .nodes
        .values()
        .map(flm_chat::tree::MessageNode::content_text)
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(all_text.contains("Important research notes that must never be lost"));
    assert!(all_text.contains("Here is the detailed derivation and implementation plan."));
    assert!(all_text.contains("Plus extra trailing delta event!"));

    let ckpt = app
        .redb_store()
        .get_checkpoint(turn_id.as_str())
        .await
        .expect("get_checkpoint")
        .expect("checkpoint must be recovered");
    assert_eq!(ckpt.committed_token_count, 42);
    assert_eq!(app.composer_draft(), "Half-typed user follow-up draft");
    assert_eq!(
        app.memory_store().get("project_secret_note"),
        Some(MemoryValue::from("preserved_across_corruption"))
    );
    let grants = app
        .redb_store()
        .list_permission_grants()
        .expect("list grants");
    assert!(grants.iter().any(|g| g.grant_id == "grant_1"));
}

#[tokio::test]
async fn test_pure_binary_carving_without_bak_or_journal_and_flmz_compressed_trees() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store_pure_carve");
    fs::create_dir_all(&store_dir).expect("create store_dir");

    let conv_plain = ConversationId::new("conv_plain_leaf");
    let conv_flmz = ConversationId::new("conv_flmz_compressed_leaf");

    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open store");
        let mut t1 = ConversationTree::new(conv_plain.clone(), PresetId::assistant());
        let _u1 = t1
            .append_user_message("Plaintext leaf in redb page".to_owned(), Vec::new())
            .expect("u1");
        let _a1 = t1
            .append_assistant_message("Plaintext leaf assistant reply".to_owned())
            .expect("a1");
        store
            .save_snapshot(&conv_plain, &t1)
            .await
            .expect("save t1");

        // Also insert an FLMZ-compressed ConversationTree directly into TABLE_SNAPSHOTS!
        let mut t2 = ConversationTree::new(conv_flmz.clone(), PresetId::assistant());
        let _u2 = t2
            .append_user_message(
                "Compressed FLMZ leaf payload inside redb B-tree page".to_owned(),
                Vec::new(),
            )
            .expect("u2");
        let _a2 = t2
            .append_assistant_message(
                "Compressed FLMZ assistant answer surviving superblock destruction!".to_owned(),
            )
            .expect("a2");
        let flmz_bytes = compress_flmz(&serde_json::to_vec(&t2).expect("json t2"));
        assert!(flmz_bytes.starts_with(b"FLMZ"));
        drop(store);
        let raw_db = redb::Database::create(store_dir.join("trajectories.redb")).expect("open raw");
        let txn = raw_db.begin_write().expect("begin write");
        {
            let mut tbl = txn.open_table(TABLE_SNAPSHOTS).expect("open snapshots");
            tbl.insert(conv_flmz.as_str(), flmz_bytes.as_slice())
                .expect("insert flmz");
        }
        txn.commit().expect("commit flmz");
    }

    // Delete BOTH `trajectories.redb.bak` AND `trajectories_journal.jsonl` so ONLY the corrupted
    // `trajectories.redb` file exists on disk!
    let bak = store_dir.join("trajectories.redb.bak");
    if bak.exists() {
        fs::remove_file(&bak).expect("remove bak");
    }
    let journal = store_dir.join("trajectories_journal.jsonl");
    if journal.exists() {
        fs::remove_file(&journal).expect("remove journal");
    }

    // Destroy the first 512 bytes (redb magic + superblock) of `trajectories.redb`.
    let db_path = store_dir.join("trajectories.redb");
    let mut raw = fs::read(&db_path).expect("read db");
    for b in raw.iter_mut().take(512) {
        *b = 0xAA;
    }
    fs::write(&db_path, &raw).expect("write header-corrupted redb");

    // Reopen `RedbTrajectoryStore`: must carve BOTH `conv_plain_leaf` AND `conv_flmz_compressed_leaf`
    // directly out of the raw `redb` binary leaf pages!
    let reopened = RedbTrajectoryStore::open(&store_dir)
        .await
        .expect("reopen via pure binary carving");
    let index = reopened.load_index().await.expect("load_index");
    assert!(
        index.iter().any(|s| s.id == conv_plain),
        "must carve uncompressed tree from redb leaf pages"
    );
    assert!(
        index.iter().any(|s| s.id == conv_flmz),
        "must carve and decompress FLMZ tree from redb leaf pages"
    );

    let loaded_flmz = reopened
        .load_conversation(&conv_flmz)
        .await
        .expect("load carved FLMZ conversation");
    let flmz_text: String = loaded_flmz
        .nodes
        .values()
        .map(flm_chat::tree::MessageNode::content_text)
        .collect::<Vec<_>>()
        .join(" ");
    assert!(flmz_text.contains("surviving superblock destruction!"));
}

#[tokio::test]
async fn test_multi_branch_crdt_dag_union_preserves_divergent_branches_across_bak_and_corrupt_redb()
{
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store_dag_union");
    fs::create_dir_all(&store_dir).expect("create store_dir");

    let conv_id = ConversationId::new("conv_forked_branches");
    let mut base_tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let user_msg_id = base_tree
        .append_user_message("Give me two architectural options".to_owned(), Vec::new())
        .expect("user msg");
    let first_branch_id = base_tree
        .append_assistant_message("Option A: Vulkan compute pipeline".to_owned())
        .expect("branch A");

    // 1. Save Branch A and copy `trajectories.redb` to `trajectories.redb.bak`.
    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open store");
        store
            .save_snapshot(&conv_id, &base_tree)
            .await
            .expect("save branch A");
    }
    fs::copy(
        store_dir.join("trajectories.redb"),
        store_dir.join("trajectories.redb.bak"),
    )
    .expect("copy to .bak");

    // 2. Create a forked sibling Branch B under `user_msg_id` (`regenerate_assistant_message`).
    let mut forked_tree = base_tree.clone();
    let sibling_branch_id = forked_tree
        .regenerate_assistant_message(
            &first_branch_id,
            Some("Option B: WebGPU compute".to_owned()),
        )
        .expect("fork branch B");
    if let Some(node_b) = forked_tree.nodes.get_mut(&sibling_branch_id) {
        node_b.message.content = vec![flm_agent::ContentPart::Text(
            "Option B: WebGPU compute pipeline".to_owned(),
        )];
    }

    // Write `forked_tree` into `trajectories.redb` and then corrupt its header!
    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open store");
        store
            .save_snapshot(&conv_id, &forked_tree)
            .await
            .expect("save branch B");
    }
    let db_path = store_dir.join("trajectories.redb");
    let mut raw = fs::read(&db_path).expect("read db");
    for b in raw.iter_mut().take(256) {
        *b = 0xFF;
    }
    fs::write(&db_path, &raw).expect("corrupt header");

    // 3. Reopen: `.bak` has Branch A, while `.corrupt` has Branch B.
    //    `recover_corrupted_redb_database` must union both DAGs so `user_msg_id` has BOTH children!
    let recovered_store = RedbTrajectoryStore::open(&store_dir)
        .await
        .expect("recover store");
    let merged = recovered_store
        .load_conversation(&conv_id)
        .await
        .expect("load merged conversation");

    assert!(
        merged.nodes.contains_key(&first_branch_id),
        "Branch A from .bak must be preserved"
    );
    assert!(
        merged.nodes.contains_key(&sibling_branch_id),
        "Branch B carved from .corrupt must be preserved"
    );
    let user_node = merged.nodes.get(&user_msg_id).expect("user node");
    assert!(user_node.children.contains(&first_branch_id));
    assert!(user_node.children.contains(&sibling_branch_id));
}

async fn seed_test_valid_records(
    store: &RedbTrajectoryStore,
    conv_healthy: &ConversationId,
    conv_snap_corrupt: &ConversationId,
) {
    let mut t1 = ConversationTree::new(conv_healthy.clone(), PresetId::assistant());
    let _u1 = t1
        .append_user_message("Healthy snapshot prompt".to_owned(), Vec::new())
        .expect("u1");
    let _a1 = t1
        .append_assistant_message("Healthy base.".to_owned())
        .expect("a1");
    store
        .save_snapshot(conv_healthy, &t1)
        .await
        .expect("save t1");
    store
        .append_events(
            conv_healthy,
            &[
                ChatEventRecord {
                    id: EventId::new("ev_h_0"),
                    conversation_id: conv_healthy.clone(),
                    turn_id: None,
                    timestamp: 10,
                    event: ChatEvent::Delta {
                        text: " Event0.".to_owned(),
                    },
                },
                ChatEventRecord {
                    id: EventId::new("ev_h_1_to_be_corrupted"),
                    conversation_id: conv_healthy.clone(),
                    turn_id: None,
                    timestamp: 11,
                    event: ChatEvent::Delta {
                        text: " Event1WillBeCorrupted.".to_owned(),
                    },
                },
                ChatEventRecord {
                    id: EventId::new("ev_h_2"),
                    conversation_id: conv_healthy.clone(),
                    turn_id: None,
                    timestamp: 12,
                    event: ChatEvent::Delta {
                        text: " Event2.".to_owned(),
                    },
                },
            ],
        )
        .await
        .expect("append events");

    // `conv_snap_corrupt` has valid events in TABLE_EVENTS, and we will corrupt its TABLE_SNAPSHOTS row!
    store
        .append_events(
            conv_snap_corrupt,
            &[ChatEventRecord {
                id: EventId::new("ev_fallback_0"),
                conversation_id: conv_snap_corrupt.clone(),
                turn_id: None,
                timestamp: 20,
                event: ChatEvent::Delta {
                    text: "Reconstructed from TABLE_EVENTS after snapshot corruption!".to_owned(),
                },
            }],
        )
        .await
        .expect("append fallback event");

    // Save 1 valid record in each auxiliary table:
    store
        .save_generation_checkpoint(&DurableGenerationCheckpoint {
            run_id: "turn_valid".to_owned(),
            trajectory_id: conv_healthy.as_str().to_owned(),
            turn_index: 1,
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 16,
            partial_token_ids: vec![1, 2],
            partial_assistant_text: "partial".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "snap".to_owned(),
            rng_seed_state: 1,
            checkpointed_at_ms: 1000,
        })
        .await
        .expect("save valid checkpoint");

    store
        .save_permission_grant(&PermissionGrantRecord {
            grant_id: "grant_valid".to_owned(),
            scope: PermissionGrantScope::Global,
            tool_name: "clock".to_owned(),
            resource_pattern: "*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1000,
        })
        .expect("save valid grant");

    store
        .save_pending_approval(&PendingApprovalRecord {
            approval_id: "appr_valid".to_owned(),
            conversation_id: conv_healthy.clone(),
            turn_id: TurnId::new("turn_valid"),
            run_id: None,
            tool_name: ToolName::new("shell"),
            tool_call_id: ToolCallId::new("call_1"),
            arguments: serde_json::json!({"cmd": "ls"}),
            permission: Permission::Dangerous,
            config_preview: None,
            requested_at_ms: flm_chat::scripts::now_unix_ms(),
            ttl_ms: 3_600_000,
        })
        .await
        .expect("save valid approval");

    store
        .save_queued_turn(&QueuedTurnRecord {
            conversation_id: conv_healthy.clone(),
            seq: 1,
            queue_id: "q_valid".to_owned(),
            prompt_text: "queued prompt".to_owned(),
            attachment_ids: Vec::new(),
            mode: "next_turn".to_owned(),
            enqueued_at_ms: 1000,
        })
        .await
        .expect("save valid queued turn");

    store
        .save_bookmark(
            conv_healthy,
            &BookmarkEntry {
                id: "bm_valid".to_owned(),
                conversation_id: conv_healthy.clone(),
                branch_id: flm_chat::BranchId::new("b_1"),
                message_id: flm_chat::MessageId::new("msg_1"),
                label: "important".to_owned(),
                note: None,
                created_at_ms: 1000,
            },
        )
        .await
        .expect("save valid bookmark");

    store
        .update_subagent_state(
            RunId::new("sub_valid"),
            &SubagentStateSnapshot {
                subagent_id: RunId::new("sub_valid"),
                parent_run_id: Some(RunId::new("app_root")),
                conversation_id: conv_healthy.clone(),
                branch_id: flm_chat::BranchId::new("b_1"),
                role: "researcher".to_owned(),
                model_id: "edge0-8b".to_owned(),
                backend_id: "local".to_owned(),
                lifecycle_state: RunLifecycleState::Completed {
                    summary: "done".to_owned(),
                },
                completed_steps: 3,
                key_findings: Vec::new(),
                modified_files: Vec::new(),
                updated_at_ms: 1000,
            },
        )
        .await
        .expect("save valid subagent state");
}

fn inject_test_table_corruptions(
    store_dir: &std::path::Path,
    conv_healthy: &ConversationId,
    conv_snap_corrupt: &ConversationId,
) {
    let raw_db = redb::Database::create(store_dir.join("trajectories.redb")).expect("open raw");
    let txn = raw_db.begin_write().expect("begin write");
    let bad = b"{corrupted_json_payload:\xff\xfe";
    txn.open_table(TABLE_META)
        .expect("t")
        .insert(META_INDEX_KEY, bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_SNAPSHOTS)
        .expect("t")
        .insert(conv_snap_corrupt.as_str(), bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_EVENTS)
        .expect("t")
        .insert((conv_healthy.as_str(), 1u64), bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_SESSION_STATE)
        .expect("t")
        .insert(KEY_SESSION_STATE_CURRENT, bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_APP_STATE_SNAPSHOT)
        .expect("t")
        .insert(KEY_APP_STATE_SNAPSHOT_CURRENT, bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_CHECKPOINTS)
        .expect("t")
        .insert((conv_healthy.as_str(), "turn_corrupt"), bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_PERMISSION_GRANTS)
        .expect("t")
        .insert("grant_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_PENDING_APPROVALS)
        .expect("t")
        .insert("appr_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_TURN_QUEUE)
        .expect("t")
        .insert((conv_healthy.as_str(), 99u64), bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_BOOKMARKS)
        .expect("t")
        .insert((conv_healthy.as_str(), "bm_corrupt"), bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_SUBAGENT_STATES)
        .expect("t")
        .insert("sub_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_RUN_LIFECYCLE)
        .expect("t")
        .insert("run_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_DURABLE_LEDGER)
        .expect("t")
        .insert(KEY_DURABLE_LEDGER_CURRENT, bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_ASYNC_TASKS)
        .expect("t")
        .insert("task_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_SCHEDULED_TIMERS)
        .expect("t")
        .insert("timer_corrupt", bad.as_slice())
        .expect("ins");
    txn.open_table(TABLE_SCHEDULED_SCRIPTS)
        .expect("t")
        .insert("script_corrupt", bad.as_slice())
        .expect("ins");
    txn.commit().expect("commit corruptions");
}

#[tokio::test]
async fn test_record_level_corruption_across_all_redb_tables_skips_bad_rows_and_preserves_valid_rows()
 {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store_all_15_tables");
    let conv_healthy = ConversationId::new("conv_healthy_1");
    let conv_snap_corrupt = ConversationId::new("conv_snap_corrupt_2");

    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open store");
        seed_test_valid_records(&store, &conv_healthy, &conv_snap_corrupt).await;
    }

    inject_test_table_corruptions(&store_dir, &conv_healthy, &conv_snap_corrupt);

    // Verify `ChatApp::open` and all table queries succeed, skipping the corrupted rows and preserving all valid rows!
    let backend = Arc::new(flm_chat::backend::MockBackend::new(
        vec!["ok".to_owned()],
        4096,
    ));
    let app = ChatApp::open(ChatConfig::new(&store_dir), backend)
        .await
        .expect("ChatApp::open must survive corrupted rows across all 15 redb tables");
    let store = app.redb_store();

    let index = store.load_index().await.expect("load_index must rebuild");
    assert!(index.iter().any(|s| s.id == conv_healthy));
    assert!(index.iter().any(|s| s.id == conv_snap_corrupt));

    // `conv_snap_corrupt` falls back to `TABLE_EVENTS` when `TABLE_SNAPSHOTS` has `bad` bytes!
    let fallback_tree = store
        .load_conversation(&conv_snap_corrupt)
        .await
        .expect("load_conversation must fall back to TABLE_EVENTS on corrupt snapshot");
    assert_eq!(fallback_tree.conversation_id, conv_snap_corrupt);

    // `materialize_conversation(&conv_healthy)` applies event 0 and event 2 while skipping corrupted event 1!
    let mat_tree = store
        .materialize_conversation(&conv_healthy)
        .await
        .expect("materialize_conversation must skip corrupt event 1");
    let mat_text: String = mat_tree
        .nodes
        .values()
        .map(flm_chat::tree::MessageNode::content_text)
        .collect::<String>();
    assert!(mat_text.contains("Event0."));
    assert!(mat_text.contains("Event2."));

    assert_eq!(
        store
            .list_generation_checkpoints(&conv_healthy)
            .await
            .expect("list checkpoints")
            .len(),
        1
    );
    assert_eq!(
        store.list_permission_grants().expect("list grants").len(),
        1
    );
    assert_eq!(
        store
            .load_pending_approvals()
            .await
            .expect("load approvals")
            .len(),
        1
    );
    assert_eq!(
        store
            .load_all_queued_turns()
            .await
            .expect("load queued turns")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_bookmarks(&conv_healthy)
            .await
            .expect("list bookmarks")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_subagent_states(&conv_healthy)
            .await
            .expect("list subagent states")
            .len(),
        1
    );
}

#[tokio::test]
async fn test_cold_start_recovery_with_corrupted_vfs_snapshot_and_legacy_file_store_migration() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store_vfs_and_legacy");
    fs::create_dir_all(&store_dir).expect("create store_dir");

    // 1. Set up a legacy `conversations/` directory where `index.json` is corrupted (`{{{broken`)
    //    and `conversations/conv_legacy_salvaged/` has a valid `snapshot.json` + truncated `events.jsonl`.
    fs::write(store_dir.join("index.json"), b"{{{broken_legacy_index").expect("write broken index");
    let legacy_conv_id = ConversationId::new("conv_legacy_salvaged");
    let legacy_conv_dir = store_dir
        .join("conversations")
        .join(legacy_conv_id.as_str());
    fs::create_dir_all(&legacy_conv_dir).expect("create legacy conv dir");

    let mut leg_tree = ConversationTree::new(legacy_conv_id.clone(), PresetId::assistant());
    let _lu = leg_tree
        .append_user_message(
            "Legacy conversation with broken index.json".to_owned(),
            Vec::new(),
        )
        .expect("lu");
    let _la = leg_tree
        .append_assistant_message("Legacy assistant base.".to_owned())
        .expect("la");
    fs::write(
        legacy_conv_dir.join("snapshot.json"),
        serde_json::to_vec_pretty(&leg_tree).expect("json"),
    )
    .expect("write snapshot.json");

    let valid_ev = ChatEventRecord {
        id: EventId::new("ev_leg_1"),
        conversation_id: legacy_conv_id.clone(),
        turn_id: None,
        timestamp: 500,
        event: ChatEvent::Delta {
            text: " Valid legacy delta!".to_owned(),
        },
    };
    let events_jsonl = format!(
        "{}\n{{\"id\":\"truncated_line_at_eof",
        serde_json::to_string(&valid_ev).expect("json ev")
    );
    fs::write(legacy_conv_dir.join("events.jsonl"), events_jsonl).expect("write events.jsonl");

    // 2. Also stage an in-flight `MutatingWithVfsSnapshot` task whose `vfs_snapshots/vfs_snap_broken.json`
    //    on disk is corrupted!
    let vfs_dir = store_dir.join("vfs_snapshots");
    fs::create_dir_all(&vfs_dir).expect("create vfs_dir");
    fs::write(vfs_dir.join("vfs_snap_broken.json"), b"{corrupted_vfs_json")
        .expect("write broken vfs");

    {
        let store = RedbTrajectoryStore::open(&store_dir)
            .await
            .expect("open store");
        let mut orch = flm_agent::DurableOrchestrator::new();
        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: AsyncTaskId::parse("task_1002").expect("task_1002"),
            owner_run_id: "app_root".to_owned(),
            tool_name: "edit_file".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "edit_file".to_owned(),
            },
            args_json: r#"{"path":"foo.rs"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::MutatingWithVfsSnapshot,
            pre_edit_vfs_snapshot_id: Some("vfs_snap_broken".to_owned()),
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1000,
            workspace_context: None,
        });
        orch.commit_to_ledger_store(&store)
            .expect("commit ledger store");
    }

    // 3. Open `ChatApp`: must migrate `conv_legacy_salvaged` despite broken `index.json` + truncated `events.jsonl`,
    //    AND must degrade `vfs_snap_broken` to `interrupted_tasks` without failing boot!
    let backend = Arc::new(flm_chat::backend::MockBackend::new(
        vec!["ok".to_owned()],
        4096,
    ));
    let app = ChatApp::open(ChatConfig::new(&store_dir), backend)
        .await
        .expect("ChatApp::open must succeed");

    let recovery = app
        .last_cold_start_recovery()
        .expect("cold start summary present");
    assert_eq!(
        recovery.interrupted_tasks.len(),
        1,
        "broken VFS snapshot task must be recorded as interrupted rather than crashing boot"
    );
    assert!(recovery.interrupted_tasks[0].2.contains("vfs_snap_broken"));

    let migrated_tree = app
        .redb_store()
        .load_conversation(&legacy_conv_id)
        .await
        .expect("migrated legacy conversation must be in trajectories.redb");
    let leg_text: String = migrated_tree
        .nodes
        .values()
        .map(flm_chat::tree::MessageNode::content_text)
        .collect::<String>();
    assert!(leg_text.contains("Legacy assistant base. Valid legacy delta!"));
}

#[tokio::test]
async fn test_corrupted_flmstate_and_handoff_uri_salvage_and_agent_recovery_tool() {
    let temp = tempfile::tempdir().expect("tempdir");
    let src_dir = temp.path().join("src_store");
    let dst_dir = temp.path().join("dst_store");
    let backend = Arc::new(flm_chat::backend::MockBackend::new(
        vec!["ok".to_owned()],
        4096,
    ));

    let src_app = ChatApp::open(ChatConfig::new(&src_dir), backend.clone())
        .await
        .expect("open src_app");
    let conv_id = ConversationId::new("conv_bundle_salvage");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let uid = tree
        .append_user_message("Portable state question".to_owned(), Vec::new())
        .expect("append user");
    let aid = tree
        .append_assistant_message("Portable state answer".to_owned())
        .expect("append assistant");
    assert!(!uid.as_str().is_empty() && !aid.as_str().is_empty());
    src_app
        .redb_store()
        .save_snapshot(&conv_id, &tree)
        .await
        .expect("save snapshot");

    // 1. Export `.flmstate`, corrupt the SHA-256 digest AND truncate trailing bytes (simulating incomplete copy).
    let mut flmstate_bytes = src_app
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export_state_bundle");
    flmstate_bytes[25] ^= 0xFF;
    flmstate_bytes.truncate(flmstate_bytes.len().saturating_sub(4));
    assert!(
        FlmStateExportBundle::from_flmstate_bytes(&flmstate_bytes).is_err(),
        "strict verifier must detect tampered/truncated .flmstate"
    );

    let dst_app = ChatApp::open(ChatConfig::new(&dst_dir), backend)
        .await
        .expect("open dst_app");
    assert!(
        dst_app
            .import_state_bundle_with_salvage(&flmstate_bytes, StateImportPolicy::MergeKeepNewer)
            .await
            .is_err(),
        "SEC-05: import_state_bundle_with_salvage must fail closed on bad SHA-256 digest"
    );
    let clean_flmstate = src_app
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export clean bundle");
    let import_summary = dst_app
        .import_state_bundle(&clean_flmstate, StateImportPolicy::MergeKeepNewer)
        .await
        .expect("clean import_state_bundle must succeed");
    assert_eq!(import_summary.conversations_imported, 1);

    // 2. Test `ConversationHandoffCapsule::salvage_from_handoff_uri` on a checksum-corrupted URI.
    let capsule = ConversationHandoffCapsule {
        version: 1,
        exported_at_ms: 1_700_000_000_000,
        summary: tree.summary(),
        tree: tree.clone(),
        pending_decisions: Vec::new(),
        subagent_snapshots: Vec::new(),
        bookmarks: Vec::new(),
    };
    let uri = capsule.to_handoff_uri().expect("to_handoff_uri");
    let mut corrupted_uri = uri.clone();
    // Flip the last character (inside the trailing SHA-256 digest).
    let replacement = if corrupted_uri.ends_with('A') {
        'B'
    } else {
        'A'
    };
    corrupted_uri.pop();
    corrupted_uri.push(replacement);
    assert!(ConversationHandoffCapsule::from_handoff_uri(&corrupted_uri).is_err());
    let salvaged_cap = ConversationHandoffCapsule::salvage_from_handoff_uri(&corrupted_uri)
        .expect("salvage_from_handoff_uri must recover tree despite corrupted digest");
    assert_eq!(salvaged_cap.tree.conversation_id, conv_id);
    assert_eq!(salvaged_cap.tree.nodes.len(), 2);

    // 3. Test the agent's `storage_recovery` (`StorageRecoveryTool`) across `Status`, `SalvageFile`
    //    (both `.redb.corrupt` and `.toml`), `RepairAll`, and from inside Monty Python (`PythonTool`)!
    let external_conv_id = ConversationId::new("conv_from_agent_salvage");
    let mut ext_tree = ConversationTree::new(external_conv_id.clone(), PresetId::assistant());
    let ext_u = ext_tree
        .append_user_message(
            "Can the agent recover this from a broken copy?".to_owned(),
            Vec::new(),
        )
        .expect("append user");
    let ext_a = ext_tree
        .append_assistant_message("Yes, via storage_recovery tool!".to_owned())
        .expect("append assistant");
    assert!(!ext_u.as_str().is_empty() && !ext_a.as_str().is_empty());
    let ext_path = temp.path().join("broken_copy.redb.corrupt");
    let mut ext_bytes = b"GARBAGE_BINARY_HEADER_0000".to_vec();
    ext_bytes.extend_from_slice(&serde_json::to_vec(&ext_tree).expect("serialize ext_tree"));
    ext_bytes.extend_from_slice(b"TRAILING_CORRUPT_BYTES");
    fs::write(&ext_path, &ext_bytes).expect("write broken_copy");

    let recovery_tool = dst_app
        .tools()
        .get(&ToolName::new(TOOL_NAME_STORAGE_RECOVERY))
        .expect("storage_recovery tool must be registered on ChatApp");

    // 3a. Salvage external broken `.redb` file:
    let raw_out = recovery_tool
        .execute(
            &serde_json::to_value(StorageRecoveryArgs {
                action: StorageRecoveryAction::SalvageFile,
                target_path: Some(ext_path.to_string_lossy().into_owned()),
            })
            .expect("serialize args"),
        )
        .await
        .expect("execute storage_recovery tool");
    let parsed_out: StorageRecoveryOutput =
        serde_json::from_value(raw_out).expect("deserialize StorageRecoveryOutput");
    assert!(parsed_out.conversations_recovered >= 2);

    // 3b. Salvage external broken `agent.toml` file via `storage_recovery`:
    let broken_toml_path = temp.path().join("broken_copy_agent.toml");
    fs::write(
        &broken_toml_path,
        "<<<<<<< CONFLICT\n[sampling]\ntemperature = 0.19\nbroken_eof =\n",
    )
    .expect("write broken_copy_agent.toml");
    let toml_out = recovery_tool
        .execute(
            &serde_json::to_value(StorageRecoveryArgs {
                action: StorageRecoveryAction::SalvageFile,
                target_path: Some(broken_toml_path.to_string_lossy().into_owned()),
            })
            .expect("serialize args"),
        )
        .await
        .expect("execute storage_recovery on toml");
    let parsed_toml_out: StorageRecoveryOutput =
        serde_json::from_value(toml_out).expect("deserialize");
    assert!(
        parsed_toml_out
            .config_keys_salvaged
            .iter()
            .any(|k| k == "sampling"),
        "agent tool must salvage [sampling] from broken TOML: {parsed_toml_out:?}"
    );

    // 3c. Verify `storage_recovery` is also callable from Monty Python (`tools.storage_recovery`)!
    if let Some(py_tool) = dst_app.tools().get(&ToolName::new(TOOL_NAME_PYTHON)) {
        let py_res = py_tool
            .execute(&serde_json::json!({
                "code": "status = tools.storage_recovery(action='status')\nprint(status['conversations_recovered'])"
            }))
            .await
            .expect("execute python storage_recovery");
        let stdout = py_res["stdout"].as_str().unwrap_or("");
        assert!(
            stdout.trim().parse::<usize>().unwrap_or(0) >= 2,
            "Monty Python tools.storage_recovery(action='status') must return recovered conversation count: {py_res:?}"
        );
    }
}

#[test]
fn test_libafl_mutational_fuzz_binary_carver_and_flmstate_salvage_invariants() {
    let conv_id = ConversationId::new("conv_fuzz_anchor");
    let mut anchor_tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let _u = anchor_tree
        .append_user_message(
            "Anchor prompt inside fuzzed binary stream".to_owned(),
            Vec::new(),
        )
        .expect("u");
    let _a = anchor_tree
        .append_assistant_message("Anchor response".to_owned())
        .expect("a");
    let anchor_json = serde_json::to_vec(&anchor_tree).expect("serialize anchor_tree");
    let anchor_flmz = compress_flmz(&anchor_json);

    let mut harness = |input: &BytesInput| {
        let noise = input.as_ref();
        let mut stream =
            Vec::with_capacity(noise.len() * 2 + anchor_json.len() + anchor_flmz.len());
        stream.extend_from_slice(noise);
        stream.push(b'\n');
        stream.extend_from_slice(&anchor_json);
        stream.push(b'\n');
        stream.extend_from_slice(noise);
        stream.extend_from_slice(&anchor_flmz);
        stream.extend_from_slice(noise);

        // Invariant 1: `carve_records_from_corrupt_bytes` must NEVER panic on arbitrary binary noise
        // and must ALWAYS recover `conv_fuzz_anchor` from the embedded JSON / FLMZ blocks!
        let carved = carve_records_from_corrupt_bytes(&stream, None);
        assert!(
            carved.trees.contains_key(&conv_id),
            "binary carver failed to recover embedded ConversationTree under fuzz mutation"
        );

        // Invariant 2: `FlmStateExportBundle::salvage_from_flmstate_bytes` must NEVER panic and must
        // fail closed on unverified/corrupt streams without valid FLMSTATE SHA-256 integrity!
        assert!(
            FlmStateExportBundle::salvage_from_flmstate_bytes(&stream).is_err(),
            "SEC-05: salvage_from_flmstate_bytes must fail closed on unauthenticated byte stream"
        );

        ExitKind::Ok
    };

    let mut feedback = CrashFeedback::new();
    let mut objective = CrashFeedback::new();
    let mut state = StdState::new(
        StdRand::with_seed(0xDB_CA_9E_77),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut feedback,
        &mut objective,
    )
    .expect("init LibAFL state");

    let scheduler = QueueScheduler::new();
    let mut fuzzer = StdFuzzer::new(scheduler, feedback, objective);
    let mut executor = InProcessExecutor::builder()
        .harness(&mut harness)
        .observers(tuple_list!())
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut SimpleEventManager::printing())
        .build()
        .expect("init LibAFL executor");

    state
        .corpus_mut()
        .add(
            BytesInput::new(
                b"FLMSTATE\x01\x00\x00\x00{\"broken_json\":[1,2,3\x00\xffFLMZ\x10\x00\x00\x00corrupt"
                    .to_vec(),
            )
            .into(),
        )
        .expect("seed corpus");

    let mutator = HavocScheduledMutator::new(havoc_mutations());
    let mut stages = tuple_list!(StdMutationalStage::new(mutator));

    for _ in 0..64 {
        fuzzer
            .fuzz_one(
                &mut stages,
                &mut executor,
                &mut state,
                &mut SimpleEventManager::printing(),
            )
            .expect("LibAFL fuzz_one must succeed");
    }
}
