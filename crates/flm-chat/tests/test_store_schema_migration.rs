// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L75.J.2`: `schema_version` in `RedbTrajectoryStore` and
//! `PersistedDefaultSchema` (`#[serde(default)]`) on every persisted struct.
#![cfg(test)]

use flm_chat::{
    redb_store::{
        CURRENT_STORE_SCHEMA_VERSION, FILE_TRAJECTORIES_REDB, KEY_SESSION_STATE_CURRENT,
        META_INDEX_KEY, META_SCHEMA_VERSION_KEY, RedbTrajectoryStore, TABLE_BOOKMARKS,
        TABLE_CHECKPOINTS, TABLE_EVENTS, TABLE_META, TABLE_RUN_LIFECYCLE, TABLE_SESSION_STATE,
        TABLE_SNAPSHOTS, TABLE_SUBAGENT_STATES,
    },
    run::RunId,
    session_state::{
        InFlightTurnRef, PersistedDefaultSchema, SessionState, assert_persisted_default_schema,
    },
    store::{ConversationStore, TrajectoryRepository},
    studio_features::{BookmarkEntry, RunLifecycleState, SubagentStateSnapshot},
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary},
};
use redb::{Database, ReadableDatabase as _, ReadableTable as _};

#[test]
fn test_persisted_default_schema_compile_time_and_empty_json_deserialization() {
    // Compile-time trait witness verification for every persisted struct
    assert_persisted_default_schema::<SessionState>();
    assert_persisted_default_schema::<InFlightTurnRef>();
    assert_persisted_default_schema::<ConversationSummary>();
    assert_persisted_default_schema::<ConversationTree>();
    assert_persisted_default_schema::<RunLifecycleState>();
    assert_persisted_default_schema::<SubagentStateSnapshot>();
    assert_persisted_default_schema::<BookmarkEntry>();

    // Direct serde #[serde(default)] verification from empty `{}` JSON object
    let empty_session: SessionState =
        serde_json::from_str("{}").expect("SessionState must deserialize from {}");
    assert_eq!(empty_session, SessionState::default());

    let empty_in_flight: InFlightTurnRef =
        serde_json::from_str("{}").expect("InFlightTurnRef must deserialize from {}");
    assert_eq!(empty_in_flight, InFlightTurnRef::default());

    // PersistedDefaultSchema::from_json_with_defaults verification from `{}` across all persisted types
    let summary = ConversationSummary::from_json_with_defaults(b"{}")
        .expect("ConversationSummary from_json_with_defaults");
    assert_eq!(summary, ConversationSummary::default());

    let tree = ConversationTree::from_json_with_defaults(b"{}")
        .expect("ConversationTree from_json_with_defaults");
    assert_eq!(tree, ConversationTree::default());

    let subagent = SubagentStateSnapshot::from_json_with_defaults(b"{}")
        .expect("SubagentStateSnapshot from_json_with_defaults");
    assert_eq!(subagent, SubagentStateSnapshot::default());

    let bookmark = BookmarkEntry::from_json_with_defaults(b"{}")
        .expect("BookmarkEntry from_json_with_defaults");
    assert_eq!(bookmark, BookmarkEntry::default());
}

#[tokio::test]
async fn test_v0_store_auto_migrates_to_current_schema_version_and_reads_all_tables() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let db_path = temp_dir.path().join(FILE_TRAJECTORIES_REDB);

    // 1. Construct a legacy v0 fixture database on disk (no `schema_version` key in `TABLE_META`,
    // and partial/v0 JSON payloads missing newly added fields).
    {
        let db = Database::create(&db_path).expect("create v0 redb");
        let txn = db.begin_write().expect("begin write on v0 redb");
        {
            let mut meta = txn.open_table(TABLE_META).expect("open meta");
            meta.insert(
                META_INDEX_KEY,
                br#"[{"id":"conv_v0","title":"Legacy V0 Conversation"}]"#.as_slice(),
            )
            .expect("insert v0 index");
            // Deliberately omit META_SCHEMA_VERSION_KEY to simulate a v0 store.

            let mut session = txn
                .open_table(TABLE_SESSION_STATE)
                .expect("open session_state");
            session
                .insert(
                    KEY_SESSION_STATE_CURRENT,
                    br#"{"composer_draft":"draft from v0"}"#.as_slice(),
                )
                .expect("insert v0 session_state");

            let mut snapshots = txn.open_table(TABLE_SNAPSHOTS).expect("open snapshots");
            snapshots
                .insert(
                    "conv_v0",
                    br#"{"conversation_id":"conv_v0","title":"Legacy V0 Conversation"}"#.as_slice(),
                )
                .expect("insert v0 snapshot");

            let _events = txn.open_table(TABLE_EVENTS).expect("open events");

            let mut subagents = txn
                .open_table(TABLE_SUBAGENT_STATES)
                .expect("open subagent_states");
            subagents
                .insert(
                    "run_v0_sub",
                    br#"{"role":"worker","completed_steps":3}"#.as_slice(),
                )
                .expect("insert v0 subagent");

            let _lifecycle = txn
                .open_table(TABLE_RUN_LIFECYCLE)
                .expect("open run_lifecycle");

            let mut bookmarks = txn.open_table(TABLE_BOOKMARKS).expect("open bookmarks");
            bookmarks
                .insert(
                    ("conv_v0", "bm_v0"),
                    br#"{"label":"Pinned V0 Step"}"#.as_slice(),
                )
                .expect("insert v0 bookmark");

            let _checkpoints = txn.open_table(TABLE_CHECKPOINTS).expect("open checkpoints");
        }
        txn.commit().expect("commit v0 fixture");
    }

    // Verify fixture truly has no `schema_version` before opening `RedbTrajectoryStore`
    {
        let db = Database::open(&db_path).expect("reopen v0 redb");
        let rtxn = db.begin_read().expect("begin read");
        let meta = rtxn.open_table(TABLE_META).expect("open meta");
        assert!(
            meta.get(META_SCHEMA_VERSION_KEY)
                .expect("get schema_version")
                .is_none(),
            "v0 fixture must not have schema_version prior to migration"
        );
    }

    // 2. Open with RedbTrajectoryStore -> triggers automatic v0 -> CURRENT_STORE_SCHEMA_VERSION migration
    let store = RedbTrajectoryStore::open(temp_dir.path())
        .await
        .expect("open and migrate v0 store");

    let version = store
        .schema_version()
        .await
        .expect("read migrated schema_version");
    assert_eq!(version, CURRENT_STORE_SCHEMA_VERSION);

    // 3. Read every table cleanly via store methods
    let index = store.load_index().await.expect("load migrated index");
    assert_eq!(index.len(), 1);
    assert_eq!(index[0].id.as_str(), "conv_v0");
    assert_eq!(index[0].title, "Legacy V0 Conversation");

    let session = store
        .get_session_state()
        .await
        .expect("load migrated session_state")
        .expect("session_state present");
    assert_eq!(session.composer_draft, "draft from v0");
    assert_eq!(session.backlog.len(), 0);

    let conv_id = ConversationId::new("conv_v0");
    let tree = store
        .load_conversation(&conv_id)
        .await
        .expect("load migrated conversation snapshot");
    assert_eq!(tree.conversation_id, conv_id);
    assert_eq!(tree.title, "Legacy V0 Conversation");

    let subagent = store
        .load_subagent_state(&RunId::new("run_v0_sub"))
        .await
        .expect("load migrated subagent state")
        .expect("subagent state present");
    assert_eq!(subagent.subagent_id.as_str(), "run_v0_sub");
    assert_eq!(subagent.role, "worker");
    assert_eq!(subagent.completed_steps, 3);

    let bookmarks = store
        .list_bookmarks(&conv_id)
        .await
        .expect("load migrated bookmarks");
    assert_eq!(bookmarks.len(), 1);
    assert_eq!(bookmarks[0].id, "bm_v0");
    assert_eq!(bookmarks[0].label, "Pinned V0 Step");
}
