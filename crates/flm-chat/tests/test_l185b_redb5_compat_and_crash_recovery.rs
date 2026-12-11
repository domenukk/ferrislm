// verification-level: V5
#![forbid(unsafe_code)]
//! `L185.B` V5 integration tests for `redb 5.0.0` backward on-disk compatibility,
//! schema-version migration idempotency and forward-schema fail-loud rejection,
//! crash-journal & uncommitted-transaction recovery, corrupted/truncated header handling,
//! and multi-threaded concurrent read/write safety across all 17 `flm-chat`
//! `TableDefinition`s in `trajectories.redb`.
//!
//! Pre-`5.0` fixture provenance (strictly zero fabricated bytes):
//! - Workspace `Cargo.toml` upgraded from `redb = "4.4.0"` to `redb = "5.0.0"` in commit
//!   `b6da3b317c8757841dc2ea3a0de095bf19940987` (2026-11-20; previously `4.3.0 -> 4.4.0`
//!   in commit `70cf8729d3e5db573edb0d42458edb4d9726ad31`).
//! - The embedded fixtures below are zlib-compressed + standard-Base64 encodings of genuine
//!   `trajectories.redb` files produced by an isolated binary linked against `redb = "=4.4.0"`
//!   (`crates.io` checksum `39178e0a867f9e3eaa6292a4ab1dd3613f2519c5b564341e1e7b29b270736cc4`).
//! - Before opening with `redb 5.0.0`, every test verifies exact uncompressed length, SHA-256
//!   digest, 9-byte `redb` magic header, god-byte flags, and dual-slot `FILE_FORMAT_VERSION == 3`.
#![cfg(test)]

use std::{fs, path::Path, sync::Arc};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableGenerationCheckpoint, DurableLedgerStore, DurableTimerRecord, DurableTimerState,
    MemoryValue, Permission, PermissionGrantDecision, PermissionGrantRecord, PermissionGrantScope,
    TimerCancelCondition, ToolCallId, ToolIdempotencyClass, ToolName,
};
use flm_chat::{
    BookmarkEntry, ChatApp, ChatConfig, ChatEvent, ChatEventRecord, ConversationId,
    ConversationStore, ConversationTree, EventId, PendingDecisionKind, PendingDecisionRecord,
    PresetId, RedbTrajectoryStore, RunId, RunLifecycleState, SubagentStateSnapshot,
    TrajectoryRepository, TurnId,
    backend::MockBackend,
    durable_control::{PendingApprovalRecord, QueuedTurnRecord},
    ledger_store::{
        TABLE_APP_STATE_SNAPSHOT, TABLE_ASYNC_TASKS, TABLE_DURABLE_LEDGER, TABLE_PENDING_APPROVALS,
        TABLE_PERMISSION_GRANTS, TABLE_SCHEDULED_SCRIPTS, TABLE_SCHEDULED_TIMERS, TABLE_TURN_QUEUE,
    },
    redb_decisions::TABLE_PENDING_DECISIONS,
    redb_store::{
        CURRENT_STORE_SCHEMA_VERSION, FILE_TRAJECTORIES_REDB, META_SCHEMA_VERSION_KEY,
        TABLE_BOOKMARKS, TABLE_CHECKPOINTS, TABLE_EVENTS, TABLE_META, TABLE_RUN_LIFECYCLE,
        TABLE_SESSION_STATE, TABLE_SNAPSHOTS, TABLE_SUBAGENT_STATES,
    },
    scripts::{
        RunScriptRequest, ScheduleSpec, ScheduledScriptRecord, ScheduledScriptTask,
        ScheduledTaskState, ScriptRunner,
    },
};
use miniz_oxide::inflate::decompress_to_vec_zlib;
use redb::{
    CompactionMode, Database, ReadOnlyDatabase, ReadableDatabase as _, ReadableTable as _,
    ReadableTableMetadata as _, TableHandle as _,
};
use serde::Serialize;
use sha2::{Digest as _, Sha256};

const REDB_V3_MAGIC: [u8; 9] = [b'r', b'e', b'd', b'b', 0x1A, 0x0A, 0xA9, 0x0D, 0x0A];
const REDB_GOD_BYTE_OFFSET: usize = 9;
const REDB_GOD_RECOVERY_REQUIRED_BIT: u8 = 2;
const REDB_SLOT0_VERSION_OFFSET: usize = 64;
const REDB_SLOT1_VERSION_OFFSET: usize = 192;
const REDB_FILE_FORMAT_VERSION_3: u8 = 3;
const QUARANTINE_FILE_MARKER: &str = ".corrupt";
const SHADOW_BACKUP_FILE: &str = "trajectories.redb.bak";
const EXPECTED_FLM_CHAT_TABLE_COUNT: usize = 17;
const EXPECTED_V0_TABLE_COUNT: usize = 8;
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

const CONV_V1_PLAIN: &str = "conv_redb44_plain";
const CONV_V1_FLMZ: &str = "conv_redb44_flmz";
const CONV_V1_NEW_500: &str = "conv_redb50_appended";
const CONV_ABORTED_CRASH: &str = "conv_aborted_crash";
const TURN_V1_ID: &str = "turn_redb44_1";
const TURN_V1_NEW_500: &str = "turn_redb50_2";
const SUBAGENT_V1_ID: &str = "run_redb44_sub_1";
const SUBAGENT_NEW_500: &str = "run_redb50_sub_2";
const LIFECYCLE_STANDALONE_ID: &str = "run_redb44_life_only";
const BOOKMARK_V1_ID: &str = "bm_redb44_1";
const BOOKMARK_NEW_500: &str = "bm_redb50_2";
const TASK_V1_ID: &str = "task_4401";
const TASK_NEW_500: &str = "task_5002";
const TIMER_V1_ID: &str = "tmr_redb44_1";
const TIMER_NEW_500: &str = "tmr_redb50_2";
const SCRIPT_V1_ID: &str = "sst_redb44_1";
const SCRIPT_NEW_500: &str = "sst_redb50_2";
const GRANT_V1_ID: &str = "grant_redb44_1";
const GRANT_NEW_500: &str = "grant_redb50_2";
const APPROVAL_V1_ID: &str = "appr_redb44_1";
const APPROVAL_NEW_500: &str = "appr_redb50_2";
const QUEUE_V1_ID: &str = "queue_redb44_1";
const QUEUE_NEW_500: &str = "queue_redb50_2";
const QUESTION_V1_ID: &str = "qst_redb44_1";
const DECISION_V1_ID: &str = "dec_q_redb44_1";
const DECISION_NEW_500: &str = "dec_q_redb50_2";
const FAR_FUTURE_TS_MS: u64 = 4_102_444_800_000;
const APPROVAL_TTL_MS: u64 = 86_400_000;
const BASE_TS_SECS: u64 = 1_760_000_000;
const BASE_TS_MS: u64 = 1_760_000_000_000;
const POST_UPGRADE_MSG_SEQ: u64 = 42;
const MOCK_CONTEXT_TOKENS: usize = 4096;

const EXPECTED_V0_LEGACY_RAW_LEN: usize = 53_248;
const EXPECTED_V0_LEGACY_SHA256: &str =
    "ce44ac24227be410460a6798b57ba32070e460aed095043389e1620d3416201e";
const REDB_4_4_0_V0_LEGACY_ZLIB_B64: &str = concat!(
    "eNrt3X9MlHUcB/DvcweKoBySWTjL85kibUSnHcYol/0Y6sJi0EQjPJ+7+yIPHM/dnue5Szwo14Rh",
    "bf3Eza1VzP4wW87MMV3Rsh821pLaqtnaquXEtWVlrjmdTfp8j+fgALGDpCDfr+3N8+W5u+c+xxT2",
    "ue/3nkfnfu+89L2z0lMZY1nM0j+Yyf6eXZJi22nW946ntu9yXPr1wP4czfezo7U7zdqfam2XZi5a",
    "7Mqp6Hyl7t3Zdx49lmdnyYmXtu2h5ZE/c1e//uSL3+9uTz/Ek33+6dZ2xe85y/ZveGlRy+kPtoQe",
    "16MpST5/trV99emL7517a9XBIl7cvae6vY0BAAAAAAAATAFSn8Rm07aUomp+vqUqKqt+uVj2BbWI",
    "R+d+r9vtibjkfNlUzQCnG8p0fmthgcu5zuW8j+7DdUMx1aAmN1f3AQAAAAAAAMCkJPr/66j3X0vx",
    "hXWda2aUev+GUNDgusevKzUm9fxhzaAbnLFvnY/pqmlyzeltdIr3B5zuAneByxlxyc34cQIAAAAA",
    "AABM2v5/HvX+m0T/P2TKPxpbAhCf3veMc1EAfsIAAAAAAAAAk6P/v4l6//spelgbbO49RtgblfVg",
    "rL2nhl6tUblOHb9YGxDgJvd7DJOHDLm4ED0+AAAAAAAAwBTo/5dQ77+Gkjl0et/bkLgYIKB4eUAu",
    "lssHl/yvcznvDQbrGxS9HhP9AAAAAAAAAJO6/7czF/X+JZSNlM8pKyXGDlD8iql4QspmbniUQCDo",
    "U0zuT9gX1nSu+GoVb4AbjYbJG0butyd/HsKBaw9IVmSxFW9AFBc/rCuaofjEJwrW+CtVs7ZM2axq",
    "sU8YWPegHbxUNcz//xPinywAAAAAAACMq/9Pi537b73V/3spQUoTpYXSTjlFKaKGdQflK8oCG2N1",
    "lE6buAAgPcZaBGD4armvPhRUNdPgEU5fG7ipiE8VBNQa7mv0BbjBDUOcTcAwFZMbmhIyaoOmYYS9",
    "1N1qprXbLsUb5fjV+Vo6e5p6M97eV/5stOOP1pweaWR3bUVcszAlL9cw9Xzx5RYptypcVG0fz5UR",
    "JuyIGYNHDC93xw8oJdwr5siRGRfP/MgvlC1b0mKr+vrw6C9aXFxREsf757UNP9RAVfHB6d6644cW",
    "f5Z26psT+0rUNx+Vxn4omzXY1F6597lP5j7va37j6Mbz7Ow4DhV/qXNva93x4XeFvcYT8jO9x8or",
    "kz4UfgMAAAAAAMC10/+nsNupJVpFqaaEKV+K8wFQr9RJyaVmzZr8D+r9/flVWBYQb9ukdGuw0Lm0",
    "6dNflAUfl1TctSs/0jBwh9Th/duNg5Pm98TrqhBlPcAbx9r+TtlFBwP9b4Y1WOuYJe/cekf3D7+9",
    "3LLQfk6XsOgAAAAAAAAAhvb/Ettpi03jMzZHnASA0kE5KXptahhLKbWU7ZQOShflC8pJynnKTHqw",
    "k+KmrKSUUtZT/JQQpYnSRhFT+U5KvlhMYJ1wUPSjA4WMMs5MGI92jEsJj7vceDqN37fG4oXOp+RR",
    "3FeowT5snMxjhj9+jvV+xfxhbwNMxG1iUj3Luv3f3BdfInE1x/hvCQAAAAAAMAH9v41962DshKO/",
    "RY+tj2bXU7omIMMb+K4rNPBZCeOf7IPj/wpqn1y1X+5Nl6yEsai9D7WjdtSO2lE7akftqB21o3bU",
    "jtqvgdqzk5pMtdFrENvGMz3hDatv3tp3t/u1beaDbTesuHCQ7dmd80Lv2XcOH//InmYdbUbCVDTm",
    "aQEAAAAAAACmBrH+/5FpjGWPOF1aKgMAABg7/G0FAAAAmIz+AhCnLf0=",
);

const EXPECTED_V1_ALL17_RAW_LEN: usize = 102_400;
const EXPECTED_V1_ALL17_SHA256: &str =
    "c8bd0f09c15aa74486d041a547e40abf8ea7990381ffa94a251857e25072ddfa";
const REDB_4_4_0_V1_ALL17_ZLIB_B64: &str = concat!(
    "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",
    "B/B+5Q==",
);

/// Lossless XOR patch reconstructing the exact 200,704-byte `redb 4.4.0` crashed database
/// (after an unfsynced `Durability::None` commit + aborted uncommitted `WriteTransaction`
/// exited via `process::exit`, verified by `EXPECTED_V1_CRASHED_SHA256`).
const EXPECTED_V1_CRASHED_RAW_LEN: usize = 200_704;
const EXPECTED_V1_CRASHED_SHA256: &str =
    "864871059d5be944bb27d0a6eeaadc7d5dfc5fca7ee63a6c878a33b0ce3e65c6";
const REDB_4_4_0_V1_CRASHED_XOR_ZLIB_B64: &str = concat!(
    "eNrtwTERAAAIAKE/+4d2sYVAnQkAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAcWMHUAAw==",
);

#[derive(Debug, Serialize)]
struct TypedToolArgs {
    command: String,
    cwd: String,
}

fn verify_and_write_redb440_bytes(
    raw: &[u8],
    expected_len: usize,
    expected_sha256: &str,
    dst: &Path,
) -> u8 {
    assert_eq!(raw.len(), expected_len, "fixture uncompressed byte length");
    assert_eq!(
        hex::encode(Sha256::digest(raw)),
        expected_sha256,
        "fixture SHA-256 provenance mismatch"
    );
    assert_eq!(&raw[..REDB_V3_MAGIC.len()], &REDB_V3_MAGIC);
    assert_eq!(raw[REDB_SLOT0_VERSION_OFFSET], REDB_FILE_FORMAT_VERSION_3);
    assert_eq!(raw[REDB_SLOT1_VERSION_OFFSET], REDB_FILE_FORMAT_VERSION_3);
    fs::write(dst, raw).expect("write materialized redb 4.4.0 database");
    raw[REDB_GOD_BYTE_OFFSET]
}

fn inflate_b64_zlib(b64_zlib: &str) -> Vec<u8> {
    let compressed = BASE64_STD.decode(b64_zlib).expect("decode Base64 fixture");
    decompress_to_vec_zlib(&compressed).expect("inflate zlib fixture")
}

fn materialize_redb440_fixture(
    b64_zlib: &str,
    expected_len: usize,
    expected_sha256: &str,
    dst: &Path,
) -> u8 {
    let raw = inflate_b64_zlib(b64_zlib);
    verify_and_write_redb440_bytes(&raw, expected_len, expected_sha256, dst)
}

fn materialize_redb440_crashed_fixture(dst: &Path) -> u8 {
    let mut base = inflate_b64_zlib(REDB_4_4_0_V1_ALL17_ZLIB_B64);
    let xor_patch = inflate_b64_zlib(REDB_4_4_0_V1_CRASHED_XOR_ZLIB_B64);
    base.resize(xor_patch.len(), 0_u8);
    for (slot, delta) in base.iter_mut().zip(xor_patch.iter()) {
        *slot ^= *delta;
    }
    verify_and_write_redb440_bytes(
        &base,
        EXPECTED_V1_CRASHED_RAW_LEN,
        EXPECTED_V1_CRASHED_SHA256,
        dst,
    )
}

fn list_sorted_table_names(db_path: &Path) -> Vec<String> {
    let ro_db = ReadOnlyDatabase::open(db_path).expect("open ReadOnlyDatabase in redb 5.0.0");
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

fn verify_all_17_tables_nonempty_raw(db_path: &Path) {
    let ro_db = ReadOnlyDatabase::open(db_path).expect("open ReadOnlyDatabase");
    let rtxn = ro_db.begin_read().expect("begin_read");
    let mut opened_count = 0_usize;
    for str_def in [
        TABLE_META,
        TABLE_SESSION_STATE,
        TABLE_SNAPSHOTS,
        TABLE_SUBAGENT_STATES,
        TABLE_RUN_LIFECYCLE,
        TABLE_ASYNC_TASKS,
        TABLE_SCHEDULED_TIMERS,
        TABLE_SCHEDULED_SCRIPTS,
        TABLE_DURABLE_LEDGER,
        TABLE_APP_STATE_SNAPSHOT,
        TABLE_PERMISSION_GRANTS,
        TABLE_PENDING_APPROVALS,
        TABLE_PENDING_DECISIONS,
    ] {
        assert!(rtxn.open_table(str_def).expect("open").len().expect("len") >= 1);
        opened_count += 1;
    }
    for u64_def in [TABLE_EVENTS, TABLE_TURN_QUEUE] {
        assert!(rtxn.open_table(u64_def).expect("open").len().expect("len") >= 1);
        opened_count += 1;
    }
    for pair_def in [TABLE_BOOKMARKS, TABLE_CHECKPOINTS] {
        assert!(rtxn.open_table(pair_def).expect("open").len().expect("len") >= 1);
        opened_count += 1;
    }
    assert_eq!(opened_count, EXPECTED_FLM_CHAT_TABLE_COUNT);
}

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

async fn assert_all_17_pre50_rows_intact(store: &RedbTrajectoryStore) {
    let conv_plain = ConversationId::new(CONV_V1_PLAIN);
    let conv_flmz = ConversationId::new(CONV_V1_FLMZ);

    assert_eq!(
        store.schema_version().await.expect("schema_version"),
        CURRENT_STORE_SCHEMA_VERSION
    );
    assert!(store.store_generation().await.expect("store_generation") >= 2);
    let index = store.load_index().await.expect("load_index");
    assert!(index.iter().any(|s| s.id == conv_plain) && index.iter().any(|s| s.id == conv_flmz));

    let session = store
        .get_session_state()
        .await
        .expect("get_session_state")
        .expect("session_state present");
    assert_eq!(session.active_conversation_id.as_ref(), Some(&conv_plain));

    let plain_tree = store.load_conversation(&conv_plain).await.expect("plain");
    assert!(plain_tree.nodes.values().any(|n| {
        n.content_text()
            .contains("All seventeen redb tables preserve exact keys")
    }));
    let flmz_tree = store.load_conversation(&conv_flmz).await.expect("flmz");
    assert!(flmz_tree.nodes.values().any(|n| {
        n.content_text()
            .contains("Compressed FLMZ trajectory note stored by redb 4.4.0")
    }));

    let events = store.load_events(&conv_plain).await.expect("load_events");
    assert!(events.len() >= 2 && events[0].id.as_str() == "ev_redb44_0");

    let sub = store
        .load_subagent_state(&RunId::new(SUBAGENT_V1_ID))
        .await
        .expect("subagent")
        .expect("present");
    assert_eq!(
        (sub.role.as_str(), sub.completed_steps),
        ("storage_auditor", 4)
    );
    assert_eq!(
        store
            .load_run_lifecycle_state(&RunId::new(LIFECYCLE_STANDALONE_ID))
            .await
            .expect("lifecycle")
            .expect("present"),
        RunLifecycleState::Running {
            step_index: 2,
            active_tool: Some("file_read".to_owned()),
        }
    );

    let bookmarks = store.list_bookmarks(&conv_plain).await.expect("bookmarks");
    assert!(bookmarks.iter().any(|b| b.id == BOOKMARK_V1_ID));

    let ckpt = store
        .load_generation_checkpoint(&conv_plain, TURN_V1_ID)
        .await
        .expect("checkpoint")
        .expect("present");
    assert_eq!((ckpt.committed_token_count, ckpt.rng_seed_state), (64, 440));

    let ledger = store.load_ledger_snapshot().expect("ledger").expect("some");
    assert!(
        ledger
            .async_tasks
            .contains_key(&AsyncTaskId::parse(TASK_V1_ID).expect("id"))
    );
    assert!(ledger.open_questions.contains_key(QUESTION_V1_ID));
    assert!(
        store
            .load_scheduled_timers()
            .expect("timers")
            .contains_key(TIMER_V1_ID)
    );
    assert_eq!(
        store
            .ledger_store()
            .load_scheduled_scripts()
            .expect("scripts")[SCRIPT_V1_ID]
            .task
            .label,
        "Nightly Audit"
    );
    assert_eq!(
        store
            .load_app_state_snapshot()
            .expect("app_snap")
            .expect("present")
            .memory_store
            .get("redb_compat_marker"),
        Some(&MemoryValue::from("written_by_redb_4_4_0"))
    );
    assert!(
        store
            .list_permission_grants()
            .expect("grants")
            .iter()
            .any(|g| g.grant_id == GRANT_V1_ID)
    );
    assert!(
        store
            .load_pending_approvals()
            .await
            .expect("appr")
            .iter()
            .any(|a| a.approval_id == APPROVAL_V1_ID)
    );
    assert!(
        store
            .load_queued_turns_for_conv(&conv_plain)
            .await
            .expect("q")
            .iter()
            .any(|q| q.queue_id == QUEUE_V1_ID)
    );
    assert!(
        store
            .list_pending_decisions()
            .await
            .expect("dec")
            .iter()
            .any(|d| d.decision_id == DECISION_V1_ID)
    );
}

async fn append_redb_5_0_0_mutations_across_all_17_tables(store: &RedbTrajectoryStore) {
    let conv_plain = ConversationId::new(CONV_V1_PLAIN);
    let conv_new = ConversationId::new(CONV_V1_NEW_500);
    let turn_new = TurnId::new(TURN_V1_NEW_500);

    let mut new_tree = ConversationTree::new(conv_new.clone(), PresetId::assistant());
    let new_msg = new_tree
        .append_user_message("Written by redb 5.0.0 on pre-5.0 DB".to_owned(), Vec::new())
        .expect("append user");
    let branch_id = new_tree.active_branch().clone();
    store
        .save_snapshot(&conv_new, &new_tree)
        .await
        .expect("save snap");
    let updated_idx = store.load_index().await.expect("load_index");
    store.save_index(&updated_idx).await.expect("save_index");

    let mut sess = store
        .get_session_state()
        .await
        .expect("sess")
        .expect("some");
    sess.composer_draft = "Updated draft after redb 4.4.0 -> 5.0.0 upgrade".to_owned();
    store.put_session_state(&sess).await.expect("put session");

    store
        .append_events(
            &conv_plain,
            &[ChatEventRecord {
                id: EventId::new("ev_redb50_2"),
                conversation_id: conv_plain.clone(),
                turn_id: Some(turn_new.clone()),
                timestamp: BASE_TS_SECS + 10,
                event: ChatEvent::Delta {
                    text: " Third delta appended by redb 5.0.0.".to_owned(),
                },
            }],
        )
        .await
        .expect("append event");

    store
        .update_subagent_state(
            RunId::new(SUBAGENT_NEW_500),
            &SubagentStateSnapshot {
                subagent_id: RunId::new(SUBAGENT_NEW_500),
                parent_run_id: None,
                conversation_id: conv_new.clone(),
                branch_id: branch_id.clone(),
                role: "redb5_writer".to_owned(),
                model_id: "edge0-8b".to_owned(),
                backend_id: "local".to_owned(),
                lifecycle_state: RunLifecycleState::Completed {
                    summary: "redb 5.0 write succeeded".to_owned(),
                },
                completed_steps: 2,
                key_findings: Vec::new(),
                modified_files: Vec::new(),
                updated_at_ms: BASE_TS_MS + 1000,
            },
        )
        .await
        .expect("save subagent");

    store
        .save_bookmark(
            &conv_new,
            &BookmarkEntry {
                id: BOOKMARK_NEW_500.to_owned(),
                conversation_id: conv_new.clone(),
                branch_id,
                message_id: new_msg,
                label: "Redb 5.0.0 Append".to_owned(),
                note: None,
                created_at_ms: BASE_TS_MS + 1000,
            },
        )
        .await
        .expect("save bookmark");

    store
        .save_generation_checkpoint(&DurableGenerationCheckpoint {
            run_id: TURN_V1_NEW_500.to_owned(),
            trajectory_id: CONV_V1_NEW_500.to_owned(),
            turn_index: 1,
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 128,
            partial_token_ids: vec![55, 66],
            partial_assistant_text: "redb 5.0.0 checkpoint".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "radix_kv_redb50".to_owned(),
            rng_seed_state: 500,
            checkpointed_at_ms: BASE_TS_MS + 1000,
        })
        .await
        .expect("save checkpoint");

    let new_task_id = AsyncTaskId::parse(TASK_NEW_500).expect("task id");
    let mut ledger = store.load_ledger_snapshot().expect("ledger").expect("some");
    ledger.next_msg_seq = POST_UPGRADE_MSG_SEQ;
    ledger.async_tasks.insert(
        new_task_id,
        DurableAsyncTaskRecord {
            task_id: new_task_id,
            owner_run_id: "run_redb50_root".to_owned(),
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
            started_at_ms: BASE_TS_MS + 1000,
            workspace_context: None,
        },
    );
    ledger.scheduled_timers.insert(
        TIMER_NEW_500.to_owned(),
        DurableTimerRecord {
            timer_id: TIMER_NEW_500.to_owned(),
            owner_run_id: "run_redb50_root".to_owned(),
            fire_at_unix_ms: FAR_FUTURE_TS_MS,
            repeat_interval_ms: None,
            prompt: "Added by redb 5.0.0".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        },
    );
    store.save_ledger_snapshot(&ledger).expect("save ledger");

    let mut scripts = store
        .ledger_store()
        .load_scheduled_scripts()
        .expect("scripts");
    scripts.insert(
        SCRIPT_NEW_500.to_owned(),
        ScheduledScriptRecord {
            task: ScheduledScriptTask {
                task_id: SCRIPT_NEW_500.to_owned(),
                label: "Post-Upgrade Check".to_owned(),
                script: RunScriptRequest {
                    root_id: "ws_main".to_owned(),
                    rel_path: "scripts/verify.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 120 },
                fire_at_unix_ms: FAR_FUTURE_TS_MS,
                state: ScheduledTaskState::Armed,
                created_at_ms: BASE_TS_MS + 1000,
                fired_count: 0,
                last_run: None,
            },
            timer: DurableTimerRecord {
                timer_id: SCRIPT_NEW_500.to_owned(),
                owner_run_id: "script_scheduler".to_owned(),
                fire_at_unix_ms: FAR_FUTURE_TS_MS,
                repeat_interval_ms: None,
                prompt: "verify".to_owned(),
                cancel_condition: TimerCancelCondition::Never,
                notify_user_os: false,
                state: DurableTimerState::Armed,
            },
        },
    );
    store
        .ledger_store()
        .save_scheduled_scripts(&scripts)
        .expect("save scripts");

    let mut app_snap = store.load_app_state_snapshot().expect("app").expect("some");
    app_snap.memory_store.insert(
        "redb_5_0_marker".to_owned(),
        MemoryValue::from("appended_by_redb_5_0_0"),
    );
    store
        .save_app_state_snapshot(&app_snap)
        .expect("save app_snap");

    store
        .save_permission_grant(&PermissionGrantRecord {
            grant_id: GRANT_NEW_500.to_owned(),
            scope: PermissionGrantScope::Global,
            tool_name: "list_dir".to_owned(),
            resource_pattern: "docs/**".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: BASE_TS_MS + 1000,
        })
        .expect("save grant");

    let args = serde_json::to_value(TypedToolArgs {
        command: "cargo check".to_owned(),
        cwd: "workspace".to_owned(),
    })
    .expect("typed args");
    store
        .save_pending_approval(&PendingApprovalRecord {
            approval_id: APPROVAL_NEW_500.to_owned(),
            conversation_id: conv_new.clone(),
            turn_id: turn_new,
            run_id: None,
            tool_name: ToolName::new("shell"),
            tool_call_id: ToolCallId::new("call_redb50_2"),
            arguments: args,
            permission: Permission::Dangerous,
            config_preview: None,
            requested_at_ms: FAR_FUTURE_TS_MS,
            ttl_ms: APPROVAL_TTL_MS,
        })
        .await
        .expect("save approval");

    store
        .save_queued_turn(&QueuedTurnRecord {
            conversation_id: conv_plain,
            seq: 2,
            queue_id: QUEUE_NEW_500.to_owned(),
            prompt_text: "Second prompt queued by redb 5.0.0".to_owned(),
            attachment_ids: Vec::new(),
            mode: "next_turn".to_owned(),
            enqueued_at_ms: BASE_TS_MS + 1000,
        })
        .await
        .expect("save queue");

    let updated_gen = store
        .save_pending_decision(&PendingDecisionRecord::new(
            conv_new,
            PendingDecisionKind::UserQuestion {
                question_id: DECISION_NEW_500.to_owned(),
                prompt: "Run post-upgrade compaction?".to_owned(),
                options: vec!["balanced".to_owned(), "maximum".to_owned()],
                allow_freeform: false,
            },
            BASE_TS_MS + 1000,
            None,
        ))
        .await
        .expect("save decision");
    assert!(updated_gen >= 4);
}

#[tokio::test]
async fn test_redb_4_4_0_v1_all_17_tables_open_read_write_compact_and_reopen_in_redb_5_0_0() {
    let temp = tempfile::tempdir().expect("tempdir");
    let db_path = temp.path().join(FILE_TRAJECTORIES_REDB);
    let god_byte = materialize_redb440_fixture(
        REDB_4_4_0_V1_ALL17_ZLIB_B64,
        EXPECTED_V1_ALL17_RAW_LEN,
        EXPECTED_V1_ALL17_SHA256,
        &db_path,
    );
    assert_eq!(god_byte & REDB_GOD_RECOVERY_REQUIRED_BIT, 0);
    assert_eq!(list_sorted_table_names(&db_path), ALL_FLM_CHAT_TABLE_NAMES);
    verify_all_17_tables_nonempty_raw(&db_path);

    {
        let store = RedbTrajectoryStore::open(temp.path())
            .await
            .expect("open redb 4.4.0 v1 db in redb 5.0.0");
        assert!(!has_quarantined_file(temp.path()));
        assert!(temp.path().join(SHADOW_BACKUP_FILE).is_file());
        assert_all_17_pre50_rows_intact(&store).await;
        append_redb_5_0_0_mutations_across_all_17_tables(&store).await;
        let maint = store
            .run_maintenance(&flm_config::SessionConfig::default(), BASE_TS_SECS + 60)
            .await
            .expect("run_maintenance");
        assert_eq!(maint.removed_conversations, 0);
    }

    // Exercise redb 5.0.0 CompactionMode::{Balanced, Maximum}, then verify pre-app ledger seq == 42.
    {
        let mut raw_db = Database::open(&db_path).expect("reopen for compaction");
        let balanced_freed: bool = raw_db.compact(CompactionMode::Balanced).expect("Balanced");
        let max_freed: bool = raw_db.compact(CompactionMode::Maximum).expect("Maximum");
        let idempotent_max_freed: bool = raw_db
            .compact(CompactionMode::Maximum)
            .expect("idempotent Maximum");
        assert!(
            !idempotent_max_freed,
            "post-Maximum compaction must converge idempotently (balanced_freed={balanced_freed}, max_freed={max_freed})"
        );
    }
    {
        let cold_store = RedbTrajectoryStore::open(temp.path())
            .await
            .expect("reopen store");
        let pre_app_ledger = cold_store
            .load_ledger_snapshot()
            .expect("ledger")
            .expect("some");
        assert_eq!(pre_app_ledger.next_msg_seq, POST_UPGRADE_MSG_SEQ);
    }

    // Cold ChatApp::open reconciles running task into inbox (seq 42 -> 43) and preserves all 17 tables.
    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], MOCK_CONTEXT_TOKENS));
    let app = ChatApp::open(ChatConfig::new(temp.path()), backend)
        .await
        .expect("ChatApp::open on compacted 4.4.0->5.0.0 database");
    let store = app.redb_store();
    assert!(!has_quarantined_file(temp.path()));
    assert_all_17_pre50_rows_intact(store).await;

    let conv_plain = ConversationId::new(CONV_V1_PLAIN);
    let conv_new = ConversationId::new(CONV_V1_NEW_500);
    assert_eq!(
        store.load_events(&conv_plain).await.expect("events").len(),
        3
    );
    assert!(
        store
            .load_subagent_state(&RunId::new(SUBAGENT_NEW_500))
            .await
            .expect("sub")
            .is_some()
    );
    assert_eq!(store.list_bookmarks(&conv_new).await.expect("bm").len(), 1);
    assert!(
        store
            .load_generation_checkpoint(&conv_new, TURN_V1_NEW_500)
            .await
            .expect("ck")
            .is_some()
    );
    let post_app_ledger = store.load_ledger_snapshot().expect("ledger").expect("some");
    assert_eq!(post_app_ledger.next_msg_seq, POST_UPGRADE_MSG_SEQ + 1);
    assert_eq!(post_app_ledger.async_tasks.len(), 2);
    assert_eq!(
        store
            .ledger_store()
            .load_scheduled_scripts()
            .expect("scripts")
            .len(),
        2
    );
    assert_eq!(
        store
            .load_app_state_snapshot()
            .expect("app")
            .expect("some")
            .memory_store
            .get("redb_5_0_marker"),
        Some(&MemoryValue::from("appended_by_redb_5_0_0"))
    );
    assert_eq!(store.list_permission_grants().expect("grants").len(), 2);
    assert_eq!(
        store
            .load_pending_approvals()
            .await
            .expect("approvals")
            .len(),
        2
    );
    assert_eq!(
        store
            .load_queued_turns_for_conv(&conv_plain)
            .await
            .expect("q")
            .len(),
        2
    );
    assert_eq!(
        store
            .list_pending_decisions()
            .await
            .expect("decisions")
            .len(),
        2
    );
}

#[tokio::test]
async fn test_redb_4_4_0_v0_legacy_schema_auto_migrates_idempotently_to_v1_all_17_tables() {
    let temp = tempfile::tempdir().expect("tempdir");
    let db_path = temp.path().join(FILE_TRAJECTORIES_REDB);
    materialize_redb440_fixture(
        REDB_4_4_0_V0_LEGACY_ZLIB_B64,
        EXPECTED_V0_LEGACY_RAW_LEN,
        EXPECTED_V0_LEGACY_SHA256,
        &db_path,
    );
    assert_eq!(
        list_sorted_table_names(&db_path).len(),
        EXPECTED_V0_TABLE_COUNT
    );
    {
        let ro_db = ReadOnlyDatabase::open(&db_path).expect("open v0 readonly");
        let rtxn = ro_db.begin_read().expect("begin_read");
        assert!(
            rtxn.open_table(TABLE_META)
                .expect("meta")
                .get(META_SCHEMA_VERSION_KEY)
                .expect("get")
                .is_none()
        );
    }

    let conv_v0 = ConversationId::new("conv_redb44_v0");
    let gen_after_write = {
        let store = RedbTrajectoryStore::open(temp.path())
            .await
            .expect("migrate v0");
        assert_eq!(
            store.schema_version().await.expect("ver"),
            CURRENT_STORE_SCHEMA_VERSION
        );
        assert!(!has_quarantined_file(temp.path()));
        assert_eq!(
            store.load_index().await.expect("idx")[0].title,
            "Pre-5.0 V0 Conversation"
        );
        assert_eq!(
            store
                .get_session_state()
                .await
                .expect("sess")
                .expect("some")
                .composer_draft,
            "unsent draft written by redb 4.4.0 v0"
        );
        let sub = store
            .load_subagent_state(&RunId::new("run_redb44_v0_sub"))
            .await
            .expect("s")
            .expect("some");
        assert_eq!((sub.role.as_str(), sub.completed_steps), ("verifier", 5));
        assert_eq!(
            store.list_bookmarks(&conv_v0).await.expect("bm")[0].label,
            "Redb 4.4.0 V0 Bookmark"
        );
        store
            .save_pending_decision(&PendingDecisionRecord::new(
                conv_v0.clone(),
                PendingDecisionKind::UserQuestion {
                    question_id: "q_v0_migrated".to_owned(),
                    prompt: "Keep migrated store?".to_owned(),
                    options: vec!["yes".to_owned()],
                    allow_freeform: false,
                },
                BASE_TS_MS,
                None,
            ))
            .await
            .expect("write decision")
    };
    assert_eq!(list_sorted_table_names(&db_path), ALL_FLM_CHAT_TABLE_NAMES);

    for _round in 0..3_u8 {
        let reopened = RedbTrajectoryStore::open(temp.path())
            .await
            .expect("idempotent reopen");
        assert_eq!(
            reopened.schema_version().await.expect("ver"),
            CURRENT_STORE_SCHEMA_VERSION
        );
        assert_eq!(
            reopened.store_generation().await.expect("gen"),
            gen_after_write
        );
        assert_eq!(
            reopened.load_conversation(&conv_v0).await.expect("t").title,
            "Pre-5.0 V0 Conversation"
        );
        assert_eq!(reopened.list_pending_decisions().await.expect("d").len(), 1);
        assert!(!has_quarantined_file(temp.path()));
    }
}

#[tokio::test]
async fn test_redb_4_4_0_crashed_recovery_required_repairs_cleanly_in_redb_5_0_0() {
    let temp = tempfile::tempdir().expect("tempdir");
    let db_path = temp.path().join(FILE_TRAJECTORIES_REDB);
    let god_byte = materialize_redb440_crashed_fixture(&db_path);
    assert_ne!(god_byte & REDB_GOD_RECOVERY_REQUIRED_BIT, 0);

    let store = RedbTrajectoryStore::open(temp.path())
        .await
        .expect("redb 5.0.0 repairs crashed redb 4.4.0 database in-place");
    assert!(!has_quarantined_file(temp.path()));
    assert_all_17_pre50_rows_intact(&store).await;
    assert_eq!(
        store
            .load_events(&ConversationId::new(CONV_ABORTED_CRASH))
            .await
            .expect("ev")
            .len(),
        0
    );

    let post_gen = store
        .save_pending_decision(&PendingDecisionRecord::new(
            ConversationId::new(CONV_V1_PLAIN),
            PendingDecisionKind::UserQuestion {
                question_id: "dec_after_crash_repair".to_owned(),
                prompt: "Continue repaired turn?".to_owned(),
                options: vec!["yes".to_owned()],
                allow_freeform: false,
            },
            BASE_TS_MS + 500,
            None,
        ))
        .await
        .expect("post-repair write");
    assert!(post_gen >= 3);
    drop(store);
    assert_eq!(
        fs::read(&db_path).expect("read")[REDB_GOD_BYTE_OFFSET] & REDB_GOD_RECOVERY_REQUIRED_BIT,
        0
    );
}
