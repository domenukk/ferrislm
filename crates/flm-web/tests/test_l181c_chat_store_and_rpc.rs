// verification-level: V5
//! End-to-end host & real headless Chrome Dedicated Worker tests for `L181.C`:
//! 1. [`OpfsChatStore`] persist/list/get/reload/in-flight-recover/session/queue/delete and
//!    multiplexed atomic `.tmp` staging handle release via real Worker JSON RPC
//!    (`flm_chat_store_dispatch_json` and `BrowserWorkerRuntime`).
//! 2. Single-pass typed [`WorkerRpcRequest`] deserialization (`worker_rpc_deserialize_pass_count`),
//!    multi-discriminator (`"type"`, `"control_op"`, `"op"`) routing, token redaction, and error
//!    envelopes.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_web::{
    BrowserWorkerRuntime, CHAT_STORE_TEMP_SUFFIX, OpfsChatStore, WEB_CHAT_STORE_SCHEMA_VERSION,
    WebChatStoreSnapshot, WebControlResponse, WebPersistedAttachmentRef, WebPersistedConversation,
    WebPersistedInFlightTurn, WebPersistedNodeStatus, WebPersistedQueuedTurn,
    WebPersistedSessionState, WebPersistedToolCall, WebPersistedToolResult, WebPersistedToolTiming,
    WebPersistedTrajectoryNode, WebPersistedTurnStats, WorkerResponse, WorkerRpcDispatch,
    WorkerRpcRequest, active_opfs_sync_handle_count, flm_chat_store_dispatch_json, opfs_handle,
    parse_worker_rpc_request, query_opfs_file_size, shared_worker_opfs_multiplexer,
    worker_rpc_deserialize_pass_count,
};
use futures::future::LocalBoxFuture;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

#[cfg(not(target_arch = "wasm32"))]
fn block_on_local(fut: LocalBoxFuture<'static, ()>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut);
}

fn sample_conversation_alpha() -> WebPersistedConversation {
    WebPersistedConversation {
        id: "conv-l181c-alpha".to_owned(),
        title: "OPFS Worker RPC Roundtrip".to_owned(),
        created_at_ms: 1_710_000_000_000,
        updated_at_ms: 1_710_000_050_000,
        active_branch: Some("feat-opfs".to_owned()),
        preset: Some("coder".to_owned()),
        active_leaf_id: Some("msg-a1".to_owned()),
        nodes: vec![
            WebPersistedTrajectoryNode {
                id: "msg-u1".to_owned(),
                role: "user".to_owned(),
                content: "Compute 6 * 7 with spec attached".to_owned(),
                status: WebPersistedNodeStatus::Completed,
                created_at_ms: 1_710_000_010_000,
                attachments: vec![WebPersistedAttachmentRef {
                    hash: "cd".repeat(32),
                    name: "spec.md".to_owned(),
                    mime_type: "text/markdown".to_owned(),
                    size_bytes: 1024,
                }],
                ..WebPersistedTrajectoryNode::default()
            },
            WebPersistedTrajectoryNode {
                id: "msg-a1".to_owned(),
                parent_id: Some("msg-u1".to_owned()),
                role: "assistant".to_owned(),
                content: "The product is 42.".to_owned(),
                reasoning_trace: Some("Invoking calculator.".to_owned()),
                tool_calls: vec![WebPersistedToolCall {
                    id: "call-1".to_owned(),
                    name: "calculator".to_owned(),
                    arguments_json: r#"{"expression":"6*7"}"#.to_owned(),
                }],
                tool_results: vec![WebPersistedToolResult {
                    call_id: "call-1".to_owned(),
                    output: r#"{"result":42}"#.to_owned(),
                    is_error: false,
                }],
                status: WebPersistedNodeStatus::Completed,
                created_at_ms: 1_710_000_020_000,
                model_id: Some("Qwen/Qwen3-0.6B".to_owned()),
                completion_token_count: Some(9),
                effective_tokens: 33,
                stats: Some(WebPersistedTurnStats {
                    ttft_ms: 11.5,
                    decode_tok_s: 58.2,
                    total_duration_ms: 165.0,
                    tool_call_count: 1,
                    tokens_generated: 9,
                    prompt_tokens: 24,
                }),
                tool_timings: vec![WebPersistedToolTiming {
                    id: "call-1".to_owned(),
                    duration_ms: 7,
                }],
                ..WebPersistedTrajectoryNode::default()
            },
        ],
        ..WebPersistedConversation::default()
    }
}

fn run_opfs_chat_store_worker_rpc_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        let reset_snap = WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: WebPersistedSessionState::default(),
            conversations: BTreeMap::new(),
        };
        let reset_req = format!(
            r#"{{"type":"chat_store_save","request_id":1,"snapshot":{}}}"#,
            serde_json::to_string(&reset_snap).expect("serialize reset snapshot"),
        );
        let reset_raw = flm_chat_store_dispatch_json(reset_req).await;
        assert!(reset_raw.contains(r#""type":"chat_store_ack""#));
        assert!(!reset_raw.contains(r#""conversations""#));
        let reset_resp: WebControlResponse =
            serde_json::from_str(&reset_raw).expect("decode reset response");
        assert_eq!(
            reset_resp,
            WebControlResponse::ChatStoreAck { request_id: 1 }
        );

        let alpha = sample_conversation_alpha();
        let beta = WebPersistedConversation {
            id: "conv-l181c-beta".to_owned(),
            title: "Interrupted Stream Before Reload".to_owned(),
            created_at_ms: 1_710_000_060_000,
            updated_at_ms: 1_710_000_090_000,
            active_turn_id: Some("turn-beta-1".to_owned()),
            nodes: vec![WebPersistedTrajectoryNode {
                id: "msg-beta-partial".to_owned(),
                role: "assistant".to_owned(),
                content: "Partial output persisted in OPFS".to_owned(),
                reasoning_trace: Some("Halfway thought".to_owned()),
                status: WebPersistedNodeStatus::InProgress,
                created_at_ms: 1_710_000_080_000,
                ..WebPersistedTrajectoryNode::default()
            }],
            ..WebPersistedConversation::default()
        };
        let initial_session = WebPersistedSessionState {
            active_conversation_id: Some(alpha.id.clone()),
            selected_model_id: Some("Qwen/Qwen3-0.6B".to_owned()),
            composer_draft: "Unsent OPFS composer draft".to_owned(),
            backlog: vec!["backlog prompt 1".to_owned()],
            session_mode_override: Some("standard".to_owned()),
            in_flight: Some(WebPersistedInFlightTurn {
                conv_id: beta.id.clone(),
                turn_id: "msg-beta-partial".to_owned(),
                started_at_secs: 1_710_000_080,
            }),
            ..WebPersistedSessionState::default()
        };

        let upsert_alpha = format!(
            r#"{{"type":"chat_store_upsert","request_id":2,"conversation":{}}}"#,
            serde_json::to_string(&alpha).expect("serialize alpha"),
        );
        let alpha_raw = flm_chat_store_dispatch_json(upsert_alpha).await;
        assert!(alpha_raw.contains(r#""type":"chat_store_ack""#));
        assert!(!alpha_raw.contains("OPFS Worker RPC Roundtrip"));
        let alpha_ack: WebControlResponse =
            serde_json::from_str(&alpha_raw).expect("upsert alpha response");
        assert_eq!(
            alpha_ack,
            WebControlResponse::ChatStoreAck { request_id: 2 }
        );

        let upsert_beta = format!(
            r#"{{"type":"chat_store_upsert","request_id":3,"conversation":{},"session":{}}}"#,
            serde_json::to_string(&beta).expect("serialize beta"),
            serde_json::to_string(&initial_session).expect("serialize session"),
        );
        let beta_raw = flm_chat_store_dispatch_json(upsert_beta).await;
        assert!(beta_raw.contains(r#""type":"chat_store_ack""#));
        assert!(!beta_raw.contains("Partial output persisted in OPFS"));
        let beta_ack: WebControlResponse =
            serde_json::from_str(&beta_raw).expect("upsert beta response");
        assert_eq!(beta_ack, WebControlResponse::ChatStoreAck { request_id: 3 });

        verify_chat_store_list_get_and_recover(&alpha).await;
        verify_chat_store_queue_session_delete_and_reopen(&alpha).await;
    })
}

fn verify_chat_store_list_get_and_recover(
    alpha: &WebPersistedConversation,
) -> LocalBoxFuture<'_, ()> {
    Box::pin(async move {
        let list_raw =
            flm_chat_store_dispatch_json(r#"{"type":"chat_store_list","request_id":4}"#.to_owned())
                .await;
        match serde_json::from_str::<WebControlResponse>(&list_raw).expect("decode list") {
            WebControlResponse::ChatStoreConversationsList {
                request_id,
                conversations,
                session,
            } => {
                assert_eq!(request_id, 4);
                assert_eq!(conversations.len(), 2);
                assert_eq!(conversations[0].id, "conv-l181c-beta");
                assert_eq!(conversations[0].message_count, 1);
                assert_eq!(conversations[1].id, "conv-l181c-alpha");
                assert_eq!(conversations[1].message_count, 2);
                assert_eq!(conversations[1].active_branch.as_deref(), Some("feat-opfs"));
                assert_eq!(conversations[1].preset.as_deref(), Some("coder"));
                assert_eq!(session.composer_draft, "Unsent OPFS composer draft");
            }
            other => panic!("expected ChatStoreConversationsList, got {other:?}"),
        }

        let get_alpha_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_get","request_id":5,"conversation_id":"conv-l181c-alpha"}"#
                .to_owned(),
        )
        .await;
        match serde_json::from_str::<WebControlResponse>(&get_alpha_raw).expect("decode get alpha")
        {
            WebControlResponse::ChatStoreConversationReady {
                request_id: 5,
                conversation: Some(loaded),
            } => assert_eq!(&loaded, alpha),
            other => panic!("expected ChatStoreConversationReady(Some), got {other:?}"),
        }
        let get_missing_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_get","request_id":6,"conversation_id":"conv-nonexistent"}"#
                .to_owned(),
        )
        .await;
        assert!(matches!(
            serde_json::from_str::<WebControlResponse>(&get_missing_raw)
                .expect("decode get missing"),
            WebControlResponse::ChatStoreConversationReady {
                request_id: 6,
                conversation: None,
            }
        ));

        let recover_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_load","request_id":7,"recover_in_flight":true}"#.to_owned(),
        )
        .await;
        match serde_json::from_str::<WebControlResponse>(&recover_raw).expect("decode recover") {
            WebControlResponse::ChatStoreSnapshotReady {
                request_id: 7,
                snapshot,
            } => {
                assert_eq!(snapshot.conversations.len(), 2);
                assert!(snapshot.session.in_flight.is_none());
                assert_eq!(
                    snapshot.session.composer_draft,
                    "Unsent OPFS composer draft"
                );
                assert_eq!(
                    snapshot.session.backlog,
                    vec!["backlog prompt 1".to_owned()]
                );
                let rec_beta = snapshot
                    .conversations
                    .get("conv-l181c-beta")
                    .expect("beta survives reload");
                assert!(rec_beta.active_turn_id.is_none());
                assert_eq!(
                    rec_beta.nodes[0].status,
                    WebPersistedNodeStatus::Interrupted
                );
                assert_eq!(
                    rec_beta.nodes[0].content,
                    "Partial output persisted in OPFS"
                );
            }
            other => panic!("expected recovered ChatStoreSnapshotReady, got {other:?}"),
        }
    })
}

fn verify_chat_store_queue_session_delete_and_reopen(
    alpha: &WebPersistedConversation,
) -> LocalBoxFuture<'_, ()> {
    Box::pin(async move {
        let queued = WebPersistedQueuedTurn {
            id: "q-l181c-1".to_owned(),
            conversation_id: alpha.id.clone(),
            text: "Queued follow-up".to_owned(),
            image_paths: Vec::new(),
            queued_at_ms: 1_710_000_100_000,
            is_steering: false,
        };
        let enqueue_req = format!(
            r#"{{"type":"chat_store_enqueue_turn","request_id":8,"item":{}}}"#,
            serde_json::to_string(&queued).expect("serialize queued turn"),
        );
        let enqueue_raw = flm_chat_store_dispatch_json(enqueue_req).await;
        assert!(enqueue_raw.contains(r#""type":"chat_store_ack""#));
        let enqueue_ack: WebControlResponse =
            serde_json::from_str(&enqueue_raw).expect("enqueue response");
        assert_eq!(
            enqueue_ack,
            WebControlResponse::ChatStoreAck { request_id: 8 }
        );
        let dequeue_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_dequeue_turn","request_id":9,"conversation_id":"conv-l181c-alpha"}"#
                .to_owned(),
        )
        .await;
        match serde_json::from_str::<WebControlResponse>(&dequeue_raw).expect("decode dequeue") {
            WebControlResponse::ChatStoreQueuedTurnReady {
                request_id: 9,
                queued_turn: Some(popped),
                ..
            } => assert_eq!(popped, queued),
            other => panic!("expected ChatStoreQueuedTurnReady(Some), got {other:?}"),
        }

        let put_sess_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_put_session","request_id":10,"session":{"active_conversation_id":"conv-l181c-alpha","composer_draft":"Updated draft"}}"#.to_owned(),
        )
        .await;
        assert!(put_sess_raw.contains(r#""type":"chat_store_ack""#));
        let put_sess_ack: WebControlResponse =
            serde_json::from_str(&put_sess_raw).expect("decode put_session response");
        assert_eq!(
            put_sess_ack,
            WebControlResponse::ChatStoreAck { request_id: 10 }
        );

        for (req_id, cid) in [(11u64, "conv-l181c-alpha"), (12u64, "conv-l181c-beta")] {
            let del_raw = flm_chat_store_dispatch_json(format!(
                r#"{{"type":"chat_store_delete","request_id":{req_id},"conversation_id":"{cid}"}}"#
            ))
            .await;
            assert!(del_raw.contains(r#""type":"chat_store_ack""#));
            let parsed: WebControlResponse =
                serde_json::from_str(&del_raw).expect("decode delete response");
            assert_eq!(
                parsed,
                WebControlResponse::ChatStoreAck { request_id: req_id }
            );
        }

        let after_delete_load_raw = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_load","request_id":14,"recover_in_flight":false}"#.to_owned(),
        )
        .await;
        match serde_json::from_str::<WebControlResponse>(&after_delete_load_raw)
            .expect("decode post-delete load")
        {
            WebControlResponse::ChatStoreSnapshotReady {
                request_id: 14,
                snapshot,
            } => {
                assert!(snapshot.conversations.is_empty());
                assert!(snapshot.session.active_conversation_id.is_none());
                assert_eq!(snapshot.session.composer_draft, "Updated draft");
            }
            other => panic!("expected empty snapshot on load after delete, got {other:?}"),
        }

        let mut runtime = BrowserWorkerRuntime::new();
        let mut rt_replies = Vec::new();
        runtime
            .handle_message_str(
                r#"{"type":"chat_store_list","request_id":13}"#,
                |resp_json| rt_replies.push(resp_json),
            )
            .await
            .expect("runtime chat_store_list");
        assert_eq!(rt_replies.len(), 1);
        match serde_json::from_str::<WebControlResponse>(&rt_replies[0]).expect("decode rt list") {
            WebControlResponse::ChatStoreConversationsList {
                request_id: 13,
                conversations,
                session,
            } => {
                assert_eq!(conversations.len(), 0);
                assert_eq!(session.composer_draft, "Updated draft");
            }
            other => panic!("expected empty ChatStoreConversationsList, got {other:?}"),
        }

        verify_isolated_chat_store_atomic_tmp_and_handle_release(alpha).await;
    })
}

fn verify_isolated_chat_store_atomic_tmp_and_handle_release(
    alpha: &WebPersistedConversation,
) -> LocalBoxFuture<'_, ()> {
    Box::pin(async move {
        let isolated_path = "chat/l181c_isolated_reload.json";
        let isolated_tmp = format!("{isolated_path}{CHAT_STORE_TEMP_SUFFIX}");
        let shared_mux = shared_worker_opfs_multiplexer();
        let quanta_before = shared_mux.stats().p2_write_quanta_committed;
        let handles_before = active_opfs_sync_handle_count();
        {
            let store1 = OpfsChatStore::open_at_path(isolated_path)
                .await
                .expect("open isolated OpfsChatStore #1");
            assert_eq!(store1.location(), "opfs://chat/l181c_isolated_reload.json");
            let saved = store1
                .upsert_conversation(alpha.clone(), None)
                .await
                .expect("persist alpha to isolated store");
            assert_eq!(saved.conversations.len(), 1);
            assert!(
                shared_mux.stats().p2_write_quanta_committed > quanta_before,
                "OpfsChatStore atomic .tmp write must route through shared_worker_opfs_multiplexer",
            );
            assert!(!shared_mux.has_cached_handle(&isolated_tmp));
            assert!(!shared_mux.is_file_locked(&isolated_tmp));
            assert_eq!(
                query_opfs_file_size(&isolated_tmp)
                    .await
                    .expect("query .tmp"),
                None,
            );
        }
        assert_eq!(active_opfs_sync_handle_count(), handles_before);
        {
            let store2 = OpfsChatStore::open_at_path(isolated_path)
                .await
                .expect("reopen isolated OpfsChatStore #2 after handle drop");
            let snap2 = store2.snapshot().expect("snapshot after reopen");
            assert_eq!(snap2.conversations.get("conv-l181c-alpha"), Some(alpha));
            let after_del = store2
                .delete_conversation("conv-l181c-alpha")
                .await
                .expect("delete alpha from reopened store");
            assert!(after_del.conversations.is_empty());
        }
        assert_eq!(active_opfs_sync_handle_count(), handles_before);
        opfs_handle::remove_opfs_file(isolated_path)
            .await
            .expect("cleanup isolated chat store file");

        // Corrupt JSON during open_at_path must release the newly opened sync handle immediately.
        let corrupt_path = "chat/l181c_corrupt_release.json";
        shared_mux
            .write_all_bytes_ephemeral(corrupt_path, b"{truncated_json")
            .await
            .expect("seed corrupt json");
        let open_err = OpfsChatStore::open_at_path(corrupt_path)
            .await
            .expect_err("corrupt JSON must fail open_at_path");
        assert!(open_err.to_string().contains("Malformed JSON"));
        assert_eq!(active_opfs_sync_handle_count(), handles_before);
        opfs_handle::remove_opfs_file(corrupt_path)
            .await
            .expect("cleanup corrupt chat store file without locked-handle failure");
    })
}

fn run_single_pass_rpc_and_error_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        struct InvalidPayloadCase {
            payload: &'static str,
            expected_request_id: u64,
        }

        let valid_wire_messages: &[&str] = &[
            r#"{"type":"probe"}"#,
            r#"{"type":"initialize","model_name":"Qwen/Qwen3-0.6B","max_context_length":4096}"#,
            r#"{"type":"abort","request_id":7}"#,
            r#"{"type":"download_hf_model","request_id":8,"repo_id":"Qwen/Qwen3-0.6B","hf_token":"hf_secret_12345"}"#,
            r#"{"type":"list_cached_opfs_models","request_id":9}"#,
            r###"{"type":"render_markdown","request_id":10,"text":"## Single-pass"}"###,
            r#"{"type":"render_markdown_ast","text":"**bold**"}"#,
            r#"{"type":"config_snapshot","request_id":11}"#,
            r#"{"type":"config_apply_key_values","request_id":12,"entries":[["sampling.temperature",0.4]]}"#,
            r#"{"control_op":"pause_turn","request_id":13,"turn_id":"turn_13"}"#,
            r#"{"control_op":"resume_turn","request_id":13,"turn_id":"turn_13"}"#,
            r#"{"type":"query_turn_paused","request_id":14,"turn_id":"turn_13"}"#,
            r#"{"type":"chat_store_load","request_id":15,"recover_in_flight":true}"#,
            r#"{"control_op":"chat_store_list","request_id":16}"#,
            r#"{"type":"chat_store_get","request_id":17,"conversation_id":"c1"}"#,
            r#"{"type":"chat_store_delete","request_id":18,"conversation_id":"c1"}"#,
            r#"{"control_op":"search_hub_models","request_id":19,"query":"qwen","limit":5}"#,
            r#"{"op":"parse_deeplink","uri":"flm://chat"}"#,
            r#"{"type":"slash_command","conv_id":"c1","command":"/help"}"#,
            r#"{"type":"tool_call","request_id":20,"tool_name":"calculator","params":{"expression":"2+2"}}"#,
            r#"{"type":"workspace_roots","request_id":21}"#,
        ];

        let before_passes = worker_rpc_deserialize_pass_count();
        for msg in valid_wire_messages {
            let parsed = parse_worker_rpc_request(msg).expect("single-pass parse succeeds");
            if matches!(parsed, WorkerRpcRequest::DownloadHfModel { .. }) {
                let dbg = format!("{parsed:?}");
                assert!(
                    !dbg.contains("hf_secret_12345"),
                    "Debug must redact hf_token: {dbg}"
                );
                assert!(
                    dbg.contains("HubToken(***)"),
                    "Debug must emit redacted marker: {dbg}"
                );
            }
            let dispatch = parsed.into_dispatch();
            assert!(matches!(
                dispatch,
                WorkerRpcDispatch::Worker(_)
                    | WorkerRpcDispatch::Control(_)
                    | WorkerRpcDispatch::AppSsot(_)
                    | WorkerRpcDispatch::SandboxedTerminal
            ));
        }
        let delta_passes = worker_rpc_deserialize_pass_count() - before_passes;
        assert_eq!(
            delta_passes,
            valid_wire_messages.len() as u64,
            "each Worker RPC request must execute strictly 1 serde_json pass",
        );

        let mut runtime = BrowserWorkerRuntime::new();
        let mut md_out = Vec::new();
        runtime
            .handle_message_str(
                r#"{"type":"render_markdown","request_id":42,"text":"`ferrisLM`"}"#,
                |r| md_out.push(r),
            )
            .await
            .expect("render_markdown round-trip");
        assert_eq!(md_out.len(), 1);
        assert!(matches!(
            serde_json::from_str::<WorkerResponse>(&md_out[0]).expect("valid WorkerResponse"),
            WorkerResponse::MarkdownDocument { request_id: 42, .. }
        ));

        let mut tool_out = Vec::new();
        runtime
            .handle_message_str(
                r#"{"type":"tool_call","request_id":43,"tool_name":"calculator","params":{"expression":"3*14"}}"#,
                |r| tool_out.push(r),
            )
            .await
            .expect("tool_call round-trip");
        assert_eq!(tool_out.len(), 1);
        assert!(tool_out[0].contains("42"));

        for case in [
            InvalidPayloadCase {
                payload: r#"{"not_valid_json"#,
                expected_request_id: 0,
            },
            InvalidPayloadCase {
                payload: r#"{"type":"unknown_command_xyz","request_id":99}"#,
                expected_request_id: 99,
            },
            InvalidPayloadCase {
                payload: r#"{"type":"probe"}{"trailing":true}"#,
                expected_request_id: 0,
            },
        ] {
            match parse_worker_rpc_request(case.payload) {
                Ok(unexpected) => {
                    panic!("expected error for {}, got {unexpected:?}", case.payload)
                }
                Err(err) => assert_ne!(err.to_string(), ""),
            }
            let err_json = flm_chat_store_dispatch_json(case.payload.to_owned()).await;
            match serde_json::from_str::<WorkerResponse>(&err_json).expect("typed error envelope") {
                WorkerResponse::Error { request_id, error } => {
                    assert_eq!(request_id, case.expected_request_id);
                    assert_ne!(error, "");
                }
                other => {
                    panic!(
                        "expected WorkerResponse::Error for {}, got {other:?}",
                        case.payload
                    )
                }
            }
        }

        let non_chat_err = flm_chat_store_dispatch_json(r#"{"type":"probe"}"#.to_owned()).await;
        assert!(matches!(
            serde_json::from_str::<WorkerResponse>(&non_chat_err).expect("typed non-chat error"),
            WorkerResponse::Error { request_id: 0, error } if error.contains("chat_store_*")
        ));
    })
}

fn run_sharded_migration_and_traversal_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        let shared_mux = shared_worker_opfs_multiplexer();
        let sharded_index = "chat_shard_e2e/index.json";
        let sharded_legacy = "chat_shard_e2e/conversations_state.json";
        let alpha = sample_conversation_alpha();
        let alpha_shard = "chat_shard_e2e/convs/conv-l181c-alpha.json";
        let handles_before = active_opfs_sync_handle_count();

        // 1. Seed legacy monolithic snapshot without index.json and verify transparent one-time migration.
        let mut legacy_convs = BTreeMap::new();
        legacy_convs.insert(alpha.id.clone(), alpha.clone());
        let legacy_snap = WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: WebPersistedSessionState {
                active_conversation_id: Some(alpha.id.clone()),
                composer_draft: "Legacy browser draft".to_owned(),
                ..WebPersistedSessionState::default()
            },
            conversations: legacy_convs,
        };
        let legacy_bytes = serde_json::to_vec(&legacy_snap).expect("serialize legacy snapshot");
        shared_mux
            .write_all_bytes_ephemeral(sharded_legacy, &legacy_bytes)
            .await
            .expect("seed legacy conversations_state.json");

        {
            let migrated = OpfsChatStore::open_at_path(sharded_index)
                .await
                .expect("open_at_path must migrate legacy store");
            assert_eq!(migrated.snapshot().expect("migrated snapshot"), legacy_snap);
            assert!(
                query_opfs_file_size(sharded_index)
                    .await
                    .expect("query migrated index")
                    .is_some()
            );
            assert!(
                query_opfs_file_size(alpha_shard)
                    .await
                    .expect("query migrated shard")
                    .is_some()
            );
            assert_eq!(
                query_opfs_file_size(sharded_legacy)
                    .await
                    .expect("legacy file must be removed after migration"),
                None
            );

            // 2. Clear removes index, all shards, and any legacy file cleanly.
            migrated
                .clear()
                .await
                .expect("clear migrated sharded store");
            assert_eq!(
                query_opfs_file_size(sharded_index)
                    .await
                    .expect("query cleared index"),
                None
            );
            assert_eq!(
                query_opfs_file_size(alpha_shard)
                    .await
                    .expect("query cleared shard"),
                None
            );
        }
        assert_eq!(active_opfs_sync_handle_count(), handles_before);

        // 3. Worker JSON RPC strictly rejects path-traversal conversation IDs.
        let bad_get = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_get","request_id":91,"conversation_id":"../escape"}"#.to_owned(),
        )
        .await;
        assert!(matches!(
            serde_json::from_str::<WorkerResponse>(&bad_get).expect("decode bad_get error"),
            WorkerResponse::Error {
                request_id: 91,
                ref error,
            } if error.contains("Invalid conversation ID")
        ));

        let bad_del = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_delete","request_id":92,"conversation_id":"a/b"}"#.to_owned(),
        )
        .await;
        assert!(matches!(
            serde_json::from_str::<WorkerResponse>(&bad_del).expect("decode bad_del error"),
            WorkerResponse::Error {
                request_id: 92,
                ref error,
            } if error.contains("Invalid conversation ID")
        ));
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn l181c_opfs_chat_store_worker_rpc_persist_list_reload_recover_and_delete() {
    block_on_local(run_opfs_chat_store_worker_rpc_test());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l181c_opfs_chat_store_worker_rpc_persist_list_reload_recover_and_delete()
-> LocalBoxFuture<'static, ()> {
    run_opfs_chat_store_worker_rpc_test()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn l181c_single_pass_worker_rpc_roundtrips_and_error_envelopes() {
    block_on_local(run_single_pass_rpc_and_error_test());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l181c_single_pass_worker_rpc_roundtrips_and_error_envelopes() -> LocalBoxFuture<'static, ()> {
    run_single_pass_rpc_and_error_test()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn l181c_opfs_chat_store_sharded_migration_clear_and_traversal_rejection() {
    block_on_local(run_sharded_migration_and_traversal_test());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l181c_opfs_chat_store_sharded_migration_clear_and_traversal_rejection()
-> LocalBoxFuture<'static, ()> {
    run_sharded_migration_and_traversal_test()
}
