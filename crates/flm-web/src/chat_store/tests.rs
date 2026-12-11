//! Unit tests for sharded [`OpfsChatStore`], single-conversation write isolation, delete,
//! clear/reset, strict path-traversal rejection, and transparent one-time legacy migration.

use super::{
    DEFAULT_WEB_CHAT_CONVS_DIR, DEFAULT_WEB_CHAT_STORE_LOCATION, DEFAULT_WEB_CHAT_STORE_PATH,
    LEGACY_WEB_CHAT_STORE_PATH, MAX_CONVERSATION_ID_LEN, ValidatedConversationId,
    WebChatConversationShard, WebChatStoreIndex, WebChatStoreSnapshot, WebPersistedConversation,
    WebPersistedNodeStatus, WebPersistedTrajectoryNode,
    layout::{self, ChatStorePaths, ParsedIndexDocument},
};

const ERR_INVALID_CONVERSATION_ID: &str = "Invalid conversation ID";
const ERR_DOES_NOT_MATCH: &str = "does not match";
const ERR_UNSUPPORTED_SCHEMA: &str = "Unsupported";

fn sample_conversation(
    id: &str,
    title: &str,
    updated_at_ms: u64,
    assistant_content: &str,
    status: WebPersistedNodeStatus,
) -> WebPersistedConversation {
    WebPersistedConversation {
        id: id.to_owned(),
        title: title.to_owned(),
        created_at_ms: 1_710_000_000_000,
        updated_at_ms,
        active_branch: Some("main".to_owned()),
        preset: Some("assistant".to_owned()),
        is_pinned: false,
        is_archived: false,
        unread_count: 0,
        active_leaf_id: Some(format!("{id}-a1")),
        active_turn_id: if status == WebPersistedNodeStatus::InProgress {
            Some(format!("turn-{id}"))
        } else {
            None
        },
        is_turn_paused: status == WebPersistedNodeStatus::Paused,
        nodes: vec![
            WebPersistedTrajectoryNode {
                id: format!("{id}-u1"),
                role: "user".to_owned(),
                content: format!("Prompt for {id}"),
                status: WebPersistedNodeStatus::Completed,
                created_at_ms: 1_710_000_001_000,
                ..WebPersistedTrajectoryNode::default()
            },
            WebPersistedTrajectoryNode {
                id: format!("{id}-a1"),
                parent_id: Some(format!("{id}-u1")),
                role: "assistant".to_owned(),
                content: assistant_content.to_owned(),
                reasoning_trace: Some("Internal thought".to_owned()),
                status,
                created_at_ms: 1_710_000_002_000,
                ..WebPersistedTrajectoryNode::default()
            },
        ],
        queued_turns: Vec::new(),
    }
}

#[test]
fn test_validated_conversation_id_accepts_safe_ids_and_rejects_traversal() {
    for valid in [
        "c1",
        "conv-alpha",
        "conv_webgpu_1710000000_1",
        "550e8400-e29b-41d4-a716-446655440000",
        "conv.v1.2",
        "A_Z-0.9",
    ] {
        let parsed = ValidatedConversationId::parse(valid)
            .unwrap_or_else(|err| panic!("expected valid ID '{valid}', got {err}"));
        assert_eq!(parsed.as_str(), valid);
        assert_eq!(parsed.shard_filename(), format!("{valid}.json"));
    }

    let overlong = "a".repeat(MAX_CONVERSATION_ID_LEN + 1);
    let invalid_ids = [
        "",
        ".",
        "..",
        "../secret",
        "..\\secret",
        "a/b",
        "a\\b",
        "chat/index",
        "foo..bar",
        "conv\0evil",
        ".hidden",
        "trailing.",
        "has space",
        "bad:colon",
        "bad*glob",
        "conv\nnewline",
        overlong.as_str(),
    ];
    for invalid in invalid_ids {
        let err = ValidatedConversationId::parse(invalid)
            .expect_err("path-traversal or invalid conversation ID must be rejected");
        assert!(
            err.to_string().contains(ERR_INVALID_CONVERSATION_ID),
            "unexpected error for '{invalid:?}': {err}"
        );
    }
}

#[test]
fn test_chat_store_paths_derivation_default_and_isolated() {
    let default_paths = ChatStorePaths::for_index_path(DEFAULT_WEB_CHAT_STORE_PATH);
    assert_eq!(default_paths.index_path, "chat/index.json");
    assert_eq!(default_paths.convs_dir, DEFAULT_WEB_CHAT_CONVS_DIR);
    assert_eq!(default_paths.convs_prefix, "chat/convs/");
    assert_eq!(
        default_paths.legacy_path.as_deref(),
        Some(LEGACY_WEB_CHAT_STORE_PATH)
    );
    assert_eq!(default_paths.location, DEFAULT_WEB_CHAT_STORE_LOCATION);

    let shard_id = ValidatedConversationId::parse("conv-42").expect("valid id");
    assert_eq!(
        default_paths.shard_path(&shard_id),
        "chat/convs/conv-42.json"
    );

    let isolated_paths = ChatStorePaths::for_index_path("chat/isolated_test.json");
    assert_eq!(isolated_paths.index_path, "chat/isolated_test.json");
    assert_eq!(isolated_paths.convs_dir, "chat/isolated_test_convs");
    assert_eq!(isolated_paths.legacy_path, None);
    assert_eq!(
        isolated_paths.shard_path(&shard_id),
        "chat/isolated_test_convs/conv-42.json"
    );
}

#[test]
fn test_index_and_shard_validation_rejects_mismatched_keys_and_versions() {
    let mut bad_snap = WebChatStoreSnapshot::default();
    let conv = sample_conversation(
        "conv-actual",
        "Mismatch",
        100,
        "body",
        WebPersistedNodeStatus::Completed,
    );
    bad_snap
        .conversations
        .insert("conv-other-key".to_owned(), conv.clone());
    let err = WebChatStoreIndex::from_snapshot(&bad_snap)
        .expect_err("mismatched map key vs conversation.id must fail");
    assert!(err.to_string().contains(ERR_DOES_NOT_MATCH));

    let bad_ver_index = WebChatStoreIndex {
        schema_version: 99,
        ..WebChatStoreIndex::default()
    };
    let bad_ver_bytes = serde_json::to_vec(&bad_ver_index).expect("serialize bad version");
    let parse_err = layout::parse_index_document(DEFAULT_WEB_CHAT_STORE_PATH, &bad_ver_bytes)
        .expect_err("unsupported schema version must fail loudly");
    assert!(parse_err.to_string().contains(ERR_UNSUPPORTED_SCHEMA));

    let empty_doc = layout::parse_index_document(DEFAULT_WEB_CHAT_STORE_PATH, b"   \n\t")
        .expect("whitespace parses as empty");
    assert!(matches!(empty_doc, ParsedIndexDocument::Empty));

    let shard = WebChatConversationShard::new(conv);
    let wrong_id = ValidatedConversationId::parse("conv-wrong").expect("valid id");
    let shard_err = shard
        .validate_for(&wrong_id, "chat/convs/conv-wrong.json")
        .expect_err("mismatched shard conversation.id must fail");
    assert!(shard_err.to_string().contains(ERR_DOES_NOT_MATCH));
}

#[cfg(not(target_arch = "wasm32"))]
mod native_opfs_sharding_tests {
    use std::{collections::BTreeMap, sync::Arc};

    use super::*;
    use crate::{
        OpfsChatStore, WEB_CHAT_STORE_SCHEMA_VERSION, WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION,
        WebControlRequest, WebControlResponse, WebPersistedInFlightTurn, WebPersistedQueuedTurn,
        WebPersistedSessionState, active_opfs_sync_handle_count, clear_mock_files,
        dispatch_shared_chat_store_request, list_opfs_files_with_prefix, lock_mock_test,
        opfs_handle::mock_registry, query_opfs_file_size, register_mock_file,
        shared_worker_opfs_multiplexer,
    };

    const ERR_MALFORMED_JSON: &str = "Malformed JSON";
    const ALPHA_BODY_SENTINEL: &str = "Secret alpha message body";
    const BETA_BODY_SENTINEL: &str = "Beta message body";
    const MISSING_SHARD_FILENAME: &str = "conv-v2-newer.json";

    fn read_mock_bytes(path: &str) -> Vec<u8> {
        let storage = mock_registry::lookup(path)
            .expect("lookup mock file")
            .unwrap_or_else(|| panic!("expected mock OPFS file '{path}' to exist"));
        let guard = storage.read().expect("read mock file");
        let bytes = guard.clone();
        drop(guard);
        bytes
    }

    #[tokio::test]
    async fn test_sharded_layout_writes_index_and_per_conversation_shards() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let store = OpfsChatStore::open().await.expect("open default store");
        assert_eq!(store.index_path(), DEFAULT_WEB_CHAT_STORE_PATH);
        assert_eq!(store.convs_dir(), DEFAULT_WEB_CHAT_CONVS_DIR);

        let alpha = sample_conversation(
            "conv-shard-alpha",
            "Alpha Conversation",
            1_710_000_100_000,
            "Secret alpha message body that must not bloat chat/index.json",
            WebPersistedNodeStatus::Completed,
        );
        let mut beta = sample_conversation(
            "conv-shard-beta",
            "Beta Conversation",
            1_710_000_200_000,
            "Beta message body stored only inside beta shard",
            WebPersistedNodeStatus::Completed,
        );
        beta.is_pinned = true;
        beta.unread_count = 3;

        let session = WebPersistedSessionState {
            active_conversation_id: Some(beta.id.clone()),
            composer_draft: "Draft in index".to_owned(),
            ..WebPersistedSessionState::default()
        };

        store
            .upsert_conversation(alpha.clone(), None)
            .await
            .expect("upsert alpha");
        store
            .upsert_conversation(beta.clone(), Some(session.clone()))
            .await
            .expect("upsert beta");

        // Index file exists at chat/index.json with v2 metadata and NO full message bodies.
        let index_bytes = read_mock_bytes(DEFAULT_WEB_CHAT_STORE_PATH);
        let index_text = std::str::from_utf8(&index_bytes).expect("utf-8 index");
        assert!(
            !index_text.contains(ALPHA_BODY_SENTINEL),
            "chat/index.json must not contain conversation message bodies"
        );
        assert!(
            !index_text.contains(BETA_BODY_SENTINEL),
            "chat/index.json must not contain conversation message bodies"
        );
        let index: WebChatStoreIndex =
            serde_json::from_slice(&index_bytes).expect("parse WebChatStoreIndex");
        assert_eq!(index.schema_version, WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION);
        assert_eq!(index.entries.len(), 2);
        assert_eq!(index.session, session);
        assert!(index.entries["conv-shard-beta"].is_pinned);
        assert_eq!(index.entries["conv-shard-beta"].unread_count, 3);
        assert_eq!(index.entries["conv-shard-alpha"].message_count, 2);

        // Per-conversation shards exist under chat/convs/<id>.json.
        let alpha_shard: WebChatConversationShard =
            serde_json::from_slice(&read_mock_bytes("chat/convs/conv-shard-alpha.json"))
                .expect("parse alpha shard");
        assert_eq!(
            alpha_shard.schema_version,
            WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION
        );
        assert_eq!(alpha_shard.conversation, alpha);

        let beta_shard: WebChatConversationShard =
            serde_json::from_slice(&read_mock_bytes("chat/convs/conv-shard-beta.json"))
                .expect("parse beta shard");
        assert_eq!(beta_shard.conversation, beta);

        // Legacy file was never created.
        assert_eq!(
            query_opfs_file_size(LEGACY_WEB_CHAT_STORE_PATH)
                .await
                .expect("query legacy"),
            None
        );

        // list_conversations reads ONLY chat/index.json without touching any shard.
        let mux = shared_worker_opfs_multiplexer();
        let reads_before_list = mux.stats().p0_critical_reads;
        let (summaries, listed_session) = store.list_conversations().expect("list conversations");
        assert_eq!(mux.stats().p0_critical_reads, reads_before_list);
        assert_eq!(listed_session, session);
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].id, "conv-shard-beta");
        assert_eq!(summaries[1].id, "conv-shard-alpha");

        // get_conversation_async loads the exact single conversation.
        assert_eq!(
            store
                .get_conversation_async("conv-shard-alpha")
                .await
                .expect("get alpha"),
            Some(alpha)
        );
        assert_eq!(
            store
                .get_conversation_async("conv-missing")
                .await
                .expect("get missing"),
            None
        );
    }

    #[tokio::test]
    async fn test_single_conversation_write_isolation_during_streaming_checkpoint() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let store = OpfsChatStore::open().await.expect("open store");
        let mut alpha = sample_conversation(
            "conv-iso-alpha",
            "Streaming Alpha",
            1_710_000_100_000,
            "Token 1",
            WebPersistedNodeStatus::InProgress,
        );
        let beta = sample_conversation(
            "conv-iso-beta",
            "Idle Beta",
            1_710_000_050_000,
            "Untouched beta answer",
            WebPersistedNodeStatus::Completed,
        );
        store
            .upsert_conversation(alpha.clone(), None)
            .await
            .expect("seed alpha");
        store
            .upsert_conversation(beta.clone(), None)
            .await
            .expect("seed beta");

        let mux = shared_worker_opfs_multiplexer();

        // 1. Streaming checkpoint changing only assistant content (same summary metadata, no session):
        //    ONLY chat/convs/conv-iso-alpha.json is written; chat/index.json and conv-iso-beta.json
        //    remain untouched.
        let alpha_arc_before = mock_registry::lookup("chat/convs/conv-iso-alpha.json")
            .expect("lookup alpha")
            .expect("alpha exists");
        let beta_arc_before = mock_registry::lookup("chat/convs/conv-iso-beta.json")
            .expect("lookup beta")
            .expect("beta exists");
        let index_arc_before = mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
            .expect("lookup index")
            .expect("index exists");
        let quanta_before = mux.stats().p2_write_quanta_committed;

        alpha.nodes[1].content = "Token 1 Token 2 Token 3 streamed checkpoint".to_owned();
        store
            .upsert_conversation(alpha.clone(), None)
            .await
            .expect("streaming checkpoint alpha");

        let alpha_arc_after = mock_registry::lookup("chat/convs/conv-iso-alpha.json")
            .expect("lookup alpha")
            .expect("alpha exists");
        let beta_arc_after = mock_registry::lookup("chat/convs/conv-iso-beta.json")
            .expect("lookup beta")
            .expect("beta exists");
        let index_arc_after = mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
            .expect("lookup index")
            .expect("index exists");
        assert!(
            !Arc::ptr_eq(&alpha_arc_before, &alpha_arc_after),
            "target shard must be atomically rewritten"
        );
        assert!(
            Arc::ptr_eq(&beta_arc_before, &beta_arc_after),
            "unrelated conversation shard must NOT be rewritten"
        );
        assert!(
            Arc::ptr_eq(&index_arc_before, &index_arc_after),
            "chat/index.json must NOT be rewritten when index metadata is unchanged"
        );
        assert_eq!(
            mux.stats().p2_write_quanta_committed - quanta_before,
            1,
            "streaming checkpoint must commit exactly 1 shard write"
        );

        // 2. Updating title / updated_at_ms on alpha writes alpha shard + compact index, NEVER beta.
        let quanta_before_meta = mux.stats().p2_write_quanta_committed;
        alpha.title = "Renamed Alpha".to_owned();
        alpha.updated_at_ms = 1_710_000_300_000;
        store
            .upsert_conversation(alpha, None)
            .await
            .expect("metadata update alpha");

        let beta_arc_after_meta = mock_registry::lookup("chat/convs/conv-iso-beta.json")
            .expect("lookup beta")
            .expect("beta exists");
        let index_arc_after_meta = mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
            .expect("lookup index")
            .expect("index exists");
        assert!(
            Arc::ptr_eq(&beta_arc_before, &beta_arc_after_meta),
            "unrelated beta shard must remain untouched on alpha metadata update"
        );
        assert!(
            !Arc::ptr_eq(&index_arc_after, &index_arc_after_meta),
            "chat/index.json must be updated when title/updated_at_ms changes"
        );
        assert_eq!(
            mux.stats().p2_write_quanta_committed - quanta_before_meta,
            2,
            "metadata-changing upsert writes exactly target shard + index"
        );
    }

    #[tokio::test]
    async fn test_queue_session_and_recovery_write_isolation() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let store = OpfsChatStore::open().await.expect("open store");
        let alpha = sample_conversation(
            "conv-iso-alpha",
            "Streaming Alpha",
            1_710_000_100_000,
            "Partial stream",
            WebPersistedNodeStatus::InProgress,
        );
        let beta = sample_conversation(
            "conv-iso-beta",
            "Idle Beta",
            1_710_000_050_000,
            "Untouched beta answer",
            WebPersistedNodeStatus::Completed,
        );
        store
            .upsert_conversation(alpha.clone(), None)
            .await
            .expect("seed alpha");
        store
            .upsert_conversation(beta, None)
            .await
            .expect("seed beta");

        let mux = shared_worker_opfs_multiplexer();
        let beta_arc_before = mock_registry::lookup("chat/convs/conv-iso-beta.json")
            .expect("lookup beta")
            .expect("beta exists");
        let index_arc_before_q = mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
            .expect("lookup index")
            .expect("index exists");
        let alpha_arc_before_q = mock_registry::lookup("chat/convs/conv-iso-alpha.json")
            .expect("lookup alpha")
            .expect("alpha exists");

        // 1. Enqueue & dequeue turn write ONLY the target conversation shard (neither index nor beta).
        let queued = WebPersistedQueuedTurn {
            id: "q-iso-1".to_owned(),
            conversation_id: alpha.id.clone(),
            text: "Follow-up".to_owned(),
            image_paths: Vec::new(),
            queued_at_ms: 1_710_000_310_000,
            is_steering: false,
        };
        store
            .enqueue_turn(queued.clone())
            .await
            .expect("enqueue turn");
        assert!(!Arc::ptr_eq(
            &alpha_arc_before_q,
            &mock_registry::lookup("chat/convs/conv-iso-alpha.json")
                .expect("lookup alpha")
                .expect("alpha exists"),
        ));
        assert!(Arc::ptr_eq(
            &index_arc_before_q,
            &mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
                .expect("lookup index")
                .expect("index exists"),
        ));
        assert!(Arc::ptr_eq(
            &beta_arc_before,
            &mock_registry::lookup("chat/convs/conv-iso-beta.json")
                .expect("lookup beta")
                .expect("beta exists"),
        ));
        let popped = store
            .dequeue_next_turn(&alpha.id)
            .await
            .expect("dequeue turn");
        assert_eq!(popped, Some(queued));
        assert!(Arc::ptr_eq(
            &index_arc_before_q,
            &mock_registry::lookup(DEFAULT_WEB_CHAT_STORE_PATH)
                .expect("lookup index")
                .expect("index exists"),
        ));

        // 2. put_session_state writes ONLY chat/index.json (0 shard writes).
        let alpha_arc_before_sess = mock_registry::lookup("chat/convs/conv-iso-alpha.json")
            .expect("lookup alpha")
            .expect("alpha exists");
        let quanta_before_sess = mux.stats().p2_write_quanta_committed;
        store
            .put_session_state(WebPersistedSessionState {
                active_conversation_id: Some(alpha.id.clone()),
                composer_draft: "Session-only update".to_owned(),
                in_flight: Some(WebPersistedInFlightTurn {
                    conv_id: alpha.id,
                    turn_id: "conv-iso-alpha-a1".to_owned(),
                    started_at_secs: 1_710_000_300,
                }),
                ..WebPersistedSessionState::default()
            })
            .await
            .expect("put_session_state");
        assert_eq!(
            mux.stats().p2_write_quanta_committed - quanta_before_sess,
            1
        );
        assert!(Arc::ptr_eq(
            &alpha_arc_before_sess,
            &mock_registry::lookup("chat/convs/conv-iso-alpha.json")
                .expect("lookup alpha")
                .expect("alpha exists"),
        ));
        assert!(Arc::ptr_eq(
            &beta_arc_before,
            &mock_registry::lookup("chat/convs/conv-iso-beta.json")
                .expect("lookup beta")
                .expect("beta exists"),
        ));

        // 3. recover_interrupted_in_flight_turns rewrites ONLY dirty alpha shard + index, NEVER clean beta.
        let recovered = store
            .recover_interrupted_in_flight_turns()
            .await
            .expect("recover interrupted turns");
        assert!(recovered.session.in_flight.is_none());
        assert_eq!(
            recovered.conversations["conv-iso-alpha"].nodes[1].status,
            WebPersistedNodeStatus::Interrupted
        );
        assert!(Arc::ptr_eq(
            &beta_arc_before,
            &mock_registry::lookup("chat/convs/conv-iso-beta.json")
                .expect("lookup beta")
                .expect("beta exists"),
        ));
    }

    #[tokio::test]
    async fn test_delete_and_clear_remove_shards_index_and_legacy_file() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let store = OpfsChatStore::open().await.expect("open store");
        let alpha = sample_conversation(
            "conv-del-alpha",
            "Alpha",
            1_710_000_100_000,
            "Alpha content",
            WebPersistedNodeStatus::Completed,
        );
        let beta = sample_conversation(
            "conv-del-beta",
            "Beta",
            1_710_000_200_000,
            "Beta content",
            WebPersistedNodeStatus::Completed,
        );
        store
            .upsert_conversation(
                alpha.clone(),
                Some(WebPersistedSessionState {
                    active_conversation_id: Some(alpha.id.clone()),
                    ..WebPersistedSessionState::default()
                }),
            )
            .await
            .expect("upsert alpha");
        store
            .upsert_conversation(beta.clone(), None)
            .await
            .expect("upsert beta");

        let beta_arc_before = mock_registry::lookup("chat/convs/conv-del-beta.json")
            .expect("lookup beta")
            .expect("beta exists");

        // Delete alpha: removes only alpha shard, leaves beta untouched, updates active_conversation_id.
        let after_del = store
            .delete_conversation("conv-del-alpha")
            .await
            .expect("delete alpha");
        assert_eq!(after_del.conversations.len(), 1);
        assert_eq!(
            after_del.session.active_conversation_id.as_deref(),
            Some("conv-del-beta")
        );
        assert_eq!(
            query_opfs_file_size("chat/convs/conv-del-alpha.json")
                .await
                .expect("query deleted shard"),
            None
        );
        assert!(Arc::ptr_eq(
            &beta_arc_before,
            &mock_registry::lookup("chat/convs/conv-del-beta.json")
                .expect("lookup beta")
                .expect("beta exists"),
        ));

        // Seed an orphan shard + a stale legacy file, then call clear().
        register_mock_file("chat/convs/conv-orphan.json", b"{}".to_vec());
        register_mock_file(LEGACY_WEB_CHAT_STORE_PATH, b"{}".to_vec());

        store.clear().await.expect("clear store");
        assert!(
            store
                .snapshot()
                .expect("snapshot after clear")
                .conversations
                .is_empty()
        );
        let (empty_list, empty_session) = store.list_conversations().expect("list after clear");
        assert_eq!(empty_list.len(), 0);
        assert_eq!(empty_session, WebPersistedSessionState::default());

        let remaining_chat_files = list_opfs_files_with_prefix("chat/")
            .await
            .expect("list chat/ after clear");
        assert!(
            remaining_chat_files.is_empty(),
            "clear() must remove all shards, index, and legacy file; remaining: {remaining_chat_files:?}"
        );

        // Store remains usable after clear() and persists cleanly across reopen.
        let gamma = sample_conversation(
            "conv-after-clear",
            "Fresh After Clear",
            1_710_000_500_000,
            "Brand new turn",
            WebPersistedNodeStatus::Completed,
        );
        store
            .upsert_conversation(gamma.clone(), None)
            .await
            .expect("upsert after clear");
        drop(store);

        let reopened = OpfsChatStore::open().await.expect("reopen after clear");
        assert_eq!(
            reopened
                .get_conversation_async("conv-after-clear")
                .await
                .expect("get gamma"),
            Some(gamma)
        );
    }

    #[tokio::test]
    async fn test_store_methods_reject_path_traversal_conversation_ids() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let store = OpfsChatStore::open().await.expect("open store");
        for bad_id in ["", "..", "../escape", "nested/id", "win\\id", "nul\0id"] {
            let mut bad_conv = sample_conversation(
                "placeholder",
                "Evil",
                1_710_000_100_000,
                "body",
                WebPersistedNodeStatus::Completed,
            );
            bad_conv.id = bad_id.to_owned();

            let upsert_err = store
                .upsert_conversation(bad_conv.clone(), None)
                .await
                .expect_err("upsert must reject traversal ID");
            assert!(upsert_err.to_string().contains(ERR_INVALID_CONVERSATION_ID));

            let get_err = store
                .get_conversation(bad_id)
                .expect_err("get_conversation must reject traversal ID");
            assert!(get_err.to_string().contains(ERR_INVALID_CONVERSATION_ID));

            let get_async_err = store
                .get_conversation_async(bad_id)
                .await
                .expect_err("get_conversation_async must reject traversal ID");
            assert!(
                get_async_err
                    .to_string()
                    .contains(ERR_INVALID_CONVERSATION_ID)
            );

            let del_err = store
                .delete_conversation(bad_id)
                .await
                .expect_err("delete_conversation must reject traversal ID");
            assert!(del_err.to_string().contains(ERR_INVALID_CONVERSATION_ID));

            let enq_err = store
                .enqueue_turn(WebPersistedQueuedTurn {
                    id: "q-bad".to_owned(),
                    conversation_id: bad_id.to_owned(),
                    text: "evil".to_owned(),
                    image_paths: Vec::new(),
                    queued_at_ms: 1,
                    is_steering: false,
                })
                .await
                .expect_err("enqueue_turn must reject traversal ID");
            assert!(enq_err.to_string().contains(ERR_INVALID_CONVERSATION_ID));

            let dequeue_turn_err = store
                .dequeue_next_turn(bad_id)
                .await
                .expect_err("dequeue_next_turn must reject traversal ID");
            assert!(
                dequeue_turn_err
                    .to_string()
                    .contains(ERR_INVALID_CONVERSATION_ID)
            );

            let mut bad_snap = WebChatStoreSnapshot::default();
            bad_snap.conversations.insert(bad_id.to_owned(), bad_conv);
            let save_err = store
                .save_snapshot(&bad_snap)
                .await
                .expect_err("save_snapshot must reject traversal ID");
            assert!(save_err.to_string().contains(ERR_INVALID_CONVERSATION_ID));
        }

        let shard_files = list_opfs_files_with_prefix("chat/convs/")
            .await
            .expect("list shards");
        assert!(
            shard_files.is_empty(),
            "rejected traversal IDs must never create shard files"
        );
    }

    #[tokio::test]
    async fn test_legacy_conversations_state_transparent_one_time_migration() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let legacy_one = sample_conversation(
            "conv-legacy-1",
            "Legacy One",
            1_700_000_100_000,
            "Migrated reply one",
            WebPersistedNodeStatus::Completed,
        );
        let legacy_two = sample_conversation(
            "conv-legacy-2",
            "Legacy Two",
            1_700_000_200_000,
            "Migrated reply two",
            WebPersistedNodeStatus::Completed,
        );
        let mut conversations = BTreeMap::new();
        conversations.insert(legacy_one.id.clone(), legacy_one.clone());
        conversations.insert(legacy_two.id.clone(), legacy_two.clone());
        let legacy_snapshot = WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: WebPersistedSessionState {
                active_conversation_id: Some(legacy_two.id.clone()),
                selected_model_id: Some("Qwen/Qwen3-0.6B".to_owned()),
                composer_draft: "Preserved legacy draft".to_owned(),
                backlog: vec!["Queued prompt".to_owned()],
                ..WebPersistedSessionState::default()
            },
            conversations,
        };
        let legacy_bytes = serde_json::to_vec(&legacy_snapshot).expect("serialize legacy v1");
        register_mock_file(LEGACY_WEB_CHAT_STORE_PATH, legacy_bytes);
        assert_eq!(
            query_opfs_file_size(DEFAULT_WEB_CHAT_STORE_PATH)
                .await
                .expect("query index before migration"),
            None
        );

        // Open via dispatch_shared_chat_store_request (real Worker RPC path) triggers migration.
        let resp =
            dispatch_shared_chat_store_request(WebControlRequest::ChatStoreList { request_id: 77 })
                .await
                .expect("list triggers transparent legacy migration");
        match resp {
            WebControlResponse::ChatStoreConversationsList {
                request_id: 77,
                conversations: listed,
                session,
            } => {
                assert_eq!(listed.len(), 2);
                assert_eq!(listed[0].id, "conv-legacy-2");
                assert_eq!(listed[1].id, "conv-legacy-1");
                assert_eq!(session, legacy_snapshot.session);
            }
            other => panic!("expected ChatStoreConversationsList, got {other:?}"),
        }

        // Legacy file was removed ONLY after new index & shards succeeded.
        assert_eq!(
            query_opfs_file_size(LEGACY_WEB_CHAT_STORE_PATH)
                .await
                .expect("legacy removed after migration"),
            None
        );
        assert!(
            query_opfs_file_size(DEFAULT_WEB_CHAT_STORE_PATH)
                .await
                .expect("index created")
                .is_some()
        );
        assert!(
            query_opfs_file_size("chat/convs/conv-legacy-1.json")
                .await
                .expect("shard 1 created")
                .is_some()
        );
        assert!(
            query_opfs_file_size("chat/convs/conv-legacy-2.json")
                .await
                .expect("shard 2 created")
                .is_some()
        );

        // Reopening directly verifies second load uses v2 shards without rewriting them.
        let shard1_arc = mock_registry::lookup("chat/convs/conv-legacy-1.json")
            .expect("lookup shard 1")
            .expect("shard 1 exists");
        let reopened = OpfsChatStore::open()
            .await
            .expect("reopen post-migration store");
        assert_eq!(reopened.snapshot().expect("snapshot"), legacy_snapshot);
        assert!(Arc::ptr_eq(
            &shard1_arc,
            &mock_registry::lookup("chat/convs/conv-legacy-1.json")
                .expect("lookup shard 1")
                .expect("shard 1 exists"),
        ));
    }

    #[tokio::test]
    async fn test_legacy_migration_failure_preserves_legacy_file_and_releases_handles() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let isolated_index = "chat_mig_fail_test/index.json";
        let isolated_legacy = "chat_mig_fail_test/conversations_state.json";
        let isolated_shard = "chat_mig_fail_test/convs/conv-v2-newer.json";
        let handles_before = active_opfs_sync_handle_count();

        // 1. Corrupt legacy JSON must fail loudly without creating index or deleting legacy file.
        register_mock_file(isolated_legacy, b"{corrupt_legacy".to_vec());
        let err = OpfsChatStore::open_at_path(isolated_index)
            .await
            .expect_err("corrupt legacy file must fail open");
        assert!(err.to_string().contains(ERR_MALFORMED_JSON));
        assert!(
            query_opfs_file_size(isolated_legacy)
                .await
                .expect("legacy preserved")
                .is_some()
        );
        assert_eq!(
            query_opfs_file_size(isolated_index)
                .await
                .expect("index not created"),
            None
        );
        assert_eq!(active_opfs_sync_handle_count(), handles_before);

        // 2. Legacy file with path-traversal conversation ID must fail BEFORE creating any shard
        //    or deleting the legacy file.
        clear_mock_files();
        let mut bad_legacy = WebChatStoreSnapshot::default();
        let evil = sample_conversation(
            "../evil",
            "Evil",
            100,
            "payload",
            WebPersistedNodeStatus::Completed,
        );
        bad_legacy.conversations.insert("../evil".to_owned(), evil);
        register_mock_file(
            isolated_legacy,
            serde_json::to_vec(&bad_legacy).expect("serialize bad legacy"),
        );
        let traversal_err = OpfsChatStore::open_at_path(isolated_index)
            .await
            .expect_err("legacy snapshot with traversal ID must fail migration");
        assert!(
            traversal_err
                .to_string()
                .contains(ERR_INVALID_CONVERSATION_ID)
        );
        assert!(
            query_opfs_file_size(isolated_legacy)
                .await
                .expect("legacy preserved on traversal error")
                .is_some()
        );
        assert_eq!(
            query_opfs_file_size(isolated_index)
                .await
                .expect("index not created on traversal error"),
            None
        );
        assert_eq!(active_opfs_sync_handle_count(), handles_before);

        // 3. Interrupted migration recovery: both valid v2 index+shard AND stale legacy file exist.
        //    open() must prefer v2 sharded state and remove the stale legacy file.
        clear_mock_files();
        {
            let store = OpfsChatStore::open_at_path(isolated_index)
                .await
                .expect("create sharded store");
            let v2_conv = sample_conversation(
                "conv-v2-newer",
                "Newer V2",
                1_720_000_000_000,
                "Sharded v2 state wins",
                WebPersistedNodeStatus::Completed,
            );
            store
                .upsert_conversation(v2_conv, None)
                .await
                .expect("write v2 shard");
        }
        let stale_legacy = WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: WebPersistedSessionState {
                composer_draft: "Stale legacy draft".to_owned(),
                ..WebPersistedSessionState::default()
            },
            conversations: BTreeMap::new(),
        };
        register_mock_file(
            isolated_legacy,
            serde_json::to_vec(&stale_legacy).expect("serialize stale legacy"),
        );
        let recovered = OpfsChatStore::open_at_path(isolated_index)
            .await
            .expect("open prefers v2 index over stale legacy");
        assert!(
            recovered
                .snapshot()
                .expect("snapshot")
                .conversations
                .contains_key("conv-v2-newer")
        );
        assert_eq!(
            query_opfs_file_size(isolated_legacy)
                .await
                .expect("stale legacy removed"),
            None
        );
        drop(recovered);
        assert_eq!(active_opfs_sync_handle_count(), handles_before);

        // 4. Missing shard referenced by valid v2 index must fail loudly and release handles.
        mock_registry::remove(isolated_shard).expect("remove shard");
        let missing_err = OpfsChatStore::open_at_path(isolated_index)
            .await
            .expect_err("missing shard must fail loudly");
        assert!(
            missing_err.to_string().contains(MISSING_SHARD_FILENAME),
            "unexpected missing shard error: {missing_err}"
        );
        assert_eq!(active_opfs_sync_handle_count(), handles_before);
    }
}
