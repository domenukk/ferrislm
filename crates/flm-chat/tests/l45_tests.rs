// verification-level: V5
//! Comprehensive unit, integration, and E2E tests for Track L45 (`L45.1`, `L45.2`, `L45.3`).
#![cfg(test)]

use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    http::{StatusCode, header},
    response::Response,
    routing::post,
};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    backend::{GenerationHandle, NextEventFuture, TokenEvent},
    types::TokenCount,
};
use flm_chat::{
    AttachmentId, BookmarkEntry, BrowserFetchTransport, ChatEvent, ChatEventRecord, ConversationId,
    ConversationStore, ConversationSummary, ConversationTree, EventId,
    HostCallbackConversationStore, HybridDelegationSpec, InMemoryConversationStore, MediaMimeKind,
    PresetId, RedbTrajectoryStore, RemoteHttpBackend, ReqwestTransport, RunId, RunLifecycleState,
    SharedHostDatabase, SubagentStateSnapshot, TrajectoryRepository, TurnId,
    execute_hybrid_delegated_turn, types::BranchId,
};

fn sample_wav_bytes() -> Vec<u8> {
    let mut wav = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
    wav.extend_from_slice(&[0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00]);
    wav.extend_from_slice(&[0x44, 0xAC, 0x00, 0x00, 0x88, 0x58, 0x01, 0x00]);
    wav.extend_from_slice(&[0x02, 0x00, 0x10, 0x00]);
    wav.extend_from_slice(b"data\x04\x00\x00\x00\x01\x02\x03\x04");
    wav
}

fn sample_png_bytes() -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(
        b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde",
    );
    png
}

#[tokio::test]
async fn test_l45_1_media_mime_kind_and_trajectory_repository_in_memory() {
    let all_mimes = [
        (MediaMimeKind::AudioWav, "audio/wav", true, false, "wav"),
        (MediaMimeKind::AudioWebm, "audio/webm", true, false, "webm"),
        (MediaMimeKind::AudioOgg, "audio/ogg", true, false, "ogg"),
        (MediaMimeKind::AudioMpeg, "audio/mpeg", true, false, "mp3"),
        (MediaMimeKind::ImagePng, "image/png", false, true, "png"),
        (MediaMimeKind::ImageJpeg, "image/jpeg", false, true, "jpg"),
        (MediaMimeKind::ImageWebp, "image/webp", false, true, "webp"),
    ];

    for (kind, mime_str, is_audio, is_image, ext) in all_mimes {
        assert_eq!(kind.as_mime_str(), mime_str);
        assert_eq!(MediaMimeKind::from_mime_str(mime_str), Some(kind));
        assert_eq!(kind.is_audio(), is_audio);
        assert_eq!(kind.is_image(), is_image);
        assert_eq!(kind.default_extension(), ext);
    }

    let store = InMemoryConversationStore::new();
    let wav_ref = store
        .store_attachment_blob("clip.wav", &sample_wav_bytes(), Some("audio/wav"))
        .await
        .unwrap_or_else(|e| panic!("store wav failed: {e}"));
    let wav_id =
        AttachmentId::new(wav_ref.hash.clone()).unwrap_or_else(|e| panic!("valid id: {e}"));
    let loaded = store
        .load_attachment_blob(&wav_id)
        .await
        .unwrap_or_else(|e| panic!("load wav failed: {e}"));
    assert_eq!(loaded, sample_wav_bytes());
}

#[tokio::test]
async fn test_paginated_trajectory_and_full_payload_on_demand() {
    let store = InMemoryConversationStore::new();
    let conv_id = ConversationId::new("conv_paginated_test");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::new("default"));

    let large_output = "X".repeat(flm_chat::MAX_INLINE_UI_PAYLOAD_BYTES + 2048);
    let mut target_asst_id = String::new();
    for i in 0..60 {
        let u_res = tree.append_user_message(format!("User prompt #{i}"), Vec::new());
        assert!(u_res.is_ok());
        let asst_id = tree
            .append_assistant_message(format!("Assistant reply #{i}"))
            .unwrap_or_else(|e| panic!("append_assistant_message failed: {e}"));
        if i == 10 {
            target_asst_id = asst_id.as_str().to_owned();
            if let Some(node) = tree.nodes.get_mut(&asst_id) {
                node.message
                    .content
                    .push(flm_agent::ContentPart::ToolResult {
                        id: flm_agent::types::ToolCallId::new("tc_10"),
                        output: large_output.clone(),
                        is_error: false,
                    });
            }
        }
    }

    let save_res = store.save_snapshot(&conv_id, &tree).await;
    assert!(save_res.is_ok());

    let page1 = store
        .load_messages_page(&conv_id, None, flm_chat::DEFAULT_TRAJECTORY_PAGE_SIZE)
        .await
        .unwrap_or_else(|e| panic!("page1 should load: {e}"));
    assert_eq!(page1.total_messages, 120);
    assert_eq!(page1.start_index, 70);
    assert_eq!(page1.end_index, 120);
    assert_eq!(page1.messages.len(), 50);
    assert!(page1.has_older);
    assert_eq!(page1.human_prompt_anchors.len(), 60);

    let full_msg = store
        .load_message_full_payload(&conv_id, &target_asst_id)
        .await
        .unwrap_or_else(|e| panic!("recall should succeed: {e}"))
        .unwrap_or_else(|| panic!("target_asst_id should exist"));
    let has_full_tool_output = full_msg.content.iter().any(|p| match p {
        flm_agent::ContentPart::ToolResult { output, .. } => output.len() == large_output.len(),
        _ => false,
    });
    assert!(has_full_tool_output);
}

async fn populate_store_state<R: TrajectoryRepository>(
    store: &R,
    conv_id: &ConversationId,
) -> (
    ConversationTree,
    Vec<ConversationSummary>,
    Vec<ChatEventRecord>,
    AttachmentId,
    Vec<u8>,
    AttachmentId,
    Vec<u8>,
    BookmarkEntry,
    SubagentStateSnapshot,
    RunId,
    RunLifecycleState,
) {
    let wav_bytes = sample_wav_bytes();
    let png_bytes = sample_png_bytes();

    let wav_ref = store
        .store_attachment_blob("speech.wav", &wav_bytes, Some("audio/wav"))
        .await
        .unwrap_or_else(|e| panic!("store_attachment_blob wav failed: {e}"));
    assert_eq!(wav_ref.mime_type, "audio/wav");
    let wav_id =
        AttachmentId::new(wav_ref.hash.clone()).unwrap_or_else(|e| panic!("valid wav id: {e}"));

    let png_ref = store
        .store_attachment_blob("screenshot.png", &png_bytes, Some("image/png"))
        .await
        .unwrap_or_else(|e| panic!("store_attachment_blob png failed: {e}"));
    assert_eq!(png_ref.mime_type, "image/png");
    let png_id =
        AttachmentId::new(png_ref.hash.clone()).unwrap_or_else(|e| panic!("valid png id: {e}"));

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::new("preset_l45"));
    tree.title = "L45 Multi-Turn Media & Subagent Trajectory".to_owned();
    tree.created_at = 1_700_000_000;
    tree.updated_at = 1_700_000_100;

    let _user_msg_1 = tree
        .append_user_message(
            "Analyze this voice recording and screenshot.".to_owned(),
            vec![wav_ref.clone(), png_ref.clone()],
        )
        .unwrap_or_else(|e| panic!("append_user_message 1 failed: {e}"));
    let asst_msg_1 = tree
        .append_assistant_message("Analyzed voice recording and screenshot.".to_owned())
        .unwrap_or_else(|e| panic!("append_assistant_message 1 failed: {e}"));
    let _user_msg_2 = tree
        .append_user_message("Now spawn subagent to verify.".to_owned(), Vec::new())
        .unwrap_or_else(|e| panic!("append_user_message 2 failed: {e}"));
    let _asst_msg_2 = tree
        .append_assistant_message("Subagent verification complete.".to_owned())
        .unwrap_or_else(|e| panic!("append_assistant_message 2 failed: {e}"));
    tree.updated_at = 1_700_000_100;

    let summary = ConversationSummary {
        id: conv_id.clone(),
        title: tree.title.clone(),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_100,
        message_count: tree.nodes.len(),
        active_branch: tree.active_branch(),
        preset: tree.preset.clone(),
        ..ConversationSummary::default()
    };
    let summaries = vec![summary];
    store
        .save_index(&summaries)
        .await
        .unwrap_or_else(|e| panic!("save_index failed: {e}"));

    store
        .save_snapshot(conv_id, &tree)
        .await
        .unwrap_or_else(|e| panic!("save_snapshot failed: {e}"));

    let event_records = vec![ChatEventRecord {
        id: EventId::new("evt_1"),
        conversation_id: conv_id.clone(),
        turn_id: Some(TurnId::new("turn_1")),
        timestamp: 1_700_000_050,
        event: ChatEvent::Delta {
            text: " [verified]".to_owned(),
        },
    }];
    store
        .append_events(conv_id, &event_records)
        .await
        .unwrap_or_else(|e| panic!("append_events failed: {e}"));

    let expected_tree = store
        .load_conversation(conv_id)
        .await
        .unwrap_or_else(|e| panic!("load_conversation before reload failed: {e}"));

    let bookmark = BookmarkEntry {
        id: "bm_01".to_owned(),
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        message_id: asst_msg_1,
        label: "Important audio/vision synthesis".to_owned(),
        note: Some("Contains both audio/wav and image/png attachments".to_owned()),
        created_at_ms: 1_700_000_080_000,
    };
    store
        .save_bookmark(conv_id, &bookmark)
        .await
        .unwrap_or_else(|e| panic!("save_bookmark failed: {e}"));

    let parent_run_id = RunId::new("run_parent_01");
    let subagent_id = RunId::new("run_subagent_01");
    let subagent_snapshot = SubagentStateSnapshot {
        subagent_id: subagent_id.clone(),
        parent_run_id: Some(parent_run_id.clone()),
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        role: "media_inspector".to_owned(),
        model_id: "edge0-35b".to_owned(),
        backend_id: "remote_http".to_owned(),
        lifecycle_state: RunLifecycleState::Completed {
            summary: "Verified WAV and PNG integrity".to_owned(),
        },
        completed_steps: 3,
        key_findings: vec![
            "WAV header is valid PCM".to_owned(),
            "PNG dimensions 1x1".to_owned(),
        ],
        modified_files: vec!["crates/flm-chat/src/store.rs".to_owned()],
        updated_at_ms: 1_700_000_090_000,
    };
    store
        .update_subagent_state(subagent_id, &subagent_snapshot)
        .await
        .unwrap_or_else(|e| panic!("update_subagent_state failed: {e}"));

    let parent_lifecycle = RunLifecycleState::Completed {
        summary: "Parent turn finished with subagent synthesis".to_owned(),
    };
    store
        .update_run_lifecycle_state(parent_run_id.clone(), &parent_lifecycle)
        .await
        .unwrap_or_else(|e| panic!("update_run_lifecycle_state failed: {e}"));

    let expected_summaries = store
        .load_index()
        .await
        .unwrap_or_else(|e| panic!("load_index before reload failed: {e}"));

    (
        expected_tree,
        expected_summaries,
        event_records,
        wav_id,
        wav_bytes,
        png_id,
        png_bytes,
        bookmark,
        subagent_snapshot,
        parent_run_id,
        parent_lifecycle,
    )
}

#[tokio::test]
async fn test_l45_2_redb_trajectory_store_reload_byte_identical() {
    let temp_dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir creation failed: {e}"));
    let conv_id = ConversationId::new("conv_redb_l45");

    let (
        expected_tree,
        expected_summaries,
        expected_events,
        wav_id,
        wav_bytes,
        png_id,
        png_bytes,
        expected_bookmark,
        expected_subagent,
        parent_run_id,
        expected_parent_lifecycle,
    ) = {
        let store_1 = RedbTrajectoryStore::open(temp_dir.path())
            .await
            .unwrap_or_else(|e| panic!("open store_1 failed: {e}"));

        let state = populate_store_state(&store_1, &conv_id).await;
        assert!(store_1.db_path().exists());
        assert!(
            store_1
                .attachment_store()
                .blob_path(state.3.as_str())
                .exists()
        );
        assert!(
            store_1
                .attachment_store()
                .blob_path(state.5.as_str())
                .exists()
        );
        state
    };

    let store_reloaded = RedbTrajectoryStore::open(temp_dir.path())
        .await
        .unwrap_or_else(|e| panic!("open store_reloaded failed: {e}"));

    assert_eq!(
        store_reloaded
            .load_index()
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        expected_summaries
    );

    let reloaded_tree = store_reloaded
        .load_conversation(&conv_id)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        reloaded_tree.active_messages(),
        expected_tree.active_messages()
    );
    assert_eq!(
        serde_json::to_vec(&serde_json::to_value(&reloaded_tree).expect("serialize reloaded_tree"))
            .expect("to_vec reloaded_tree"),
        serde_json::to_vec(&serde_json::to_value(&expected_tree).expect("serialize expected_tree"))
            .expect("to_vec expected_tree")
    );

    assert_eq!(
        store_reloaded
            .load_events(&conv_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        expected_events
    );
    assert_eq!(
        store_reloaded
            .load_attachment_blob(&wav_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        wav_bytes
    );
    assert_eq!(
        store_reloaded
            .load_attachment_blob(&png_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        png_bytes
    );
    assert_eq!(
        store_reloaded
            .list_bookmarks(&conv_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        vec![expected_bookmark]
    );
    assert_eq!(
        store_reloaded
            .load_subagent_state(&expected_subagent.subagent_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        Some(expected_subagent)
    );
    assert_eq!(
        store_reloaded
            .load_run_lifecycle_state(&parent_run_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        Some(expected_parent_lifecycle)
    );
}

#[tokio::test]
async fn test_l45_2_host_callback_store_reload_byte_identical() {
    let host_db = SharedHostDatabase::new();
    let conv_id = ConversationId::new("conv_host_callback_l45");

    let (
        expected_tree,
        expected_summaries,
        expected_events,
        wav_id,
        wav_bytes,
        png_id,
        png_bytes,
        expected_bookmark,
        expected_subagent,
        parent_run_id,
        expected_parent_lifecycle,
    ) = {
        let store_1 = HostCallbackConversationStore::from_shared_host_db(&host_db);
        let state = populate_store_state(&store_1, &conv_id).await;
        let stored_wav = host_db
            .attachment_backend()
            .inspect_blob(state.3.as_str())
            .await
            .unwrap_or_else(|| panic!("wav blob must exist in OPFS store"));
        assert_eq!(
            stored_wav.opfs_uri,
            format!("opfs://ferrislm_media_db/{}", state.3.as_str())
        );
        state
    };

    let store_reloaded = HostCallbackConversationStore::from_shared_host_db(&host_db);

    assert_eq!(
        store_reloaded
            .load_index()
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        expected_summaries
    );

    let reloaded_tree = store_reloaded
        .load_conversation(&conv_id)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        reloaded_tree.active_messages(),
        expected_tree.active_messages()
    );
    assert_eq!(
        serde_json::to_vec(&serde_json::to_value(&reloaded_tree).expect("serialize reloaded_tree"))
            .expect("to_vec reloaded_tree"),
        serde_json::to_vec(&serde_json::to_value(&expected_tree).expect("serialize expected_tree"))
            .expect("to_vec expected_tree")
    );

    assert_eq!(
        store_reloaded
            .load_events(&conv_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        expected_events
    );
    assert_eq!(
        store_reloaded
            .load_attachment_blob(&wav_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        wav_bytes
    );
    assert_eq!(
        store_reloaded
            .load_attachment_blob(&png_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        png_bytes
    );
    assert_eq!(
        store_reloaded
            .list_bookmarks(&conv_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        vec![expected_bookmark]
    );
    assert_eq!(
        store_reloaded
            .load_subagent_state(&expected_subagent.subagent_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        Some(expected_subagent)
    );
    assert_eq!(
        store_reloaded
            .load_run_lifecycle_state(&parent_run_id)
            .await
            .unwrap_or_else(|e| panic!("{e}")),
        Some(expected_parent_lifecycle)
    );
}

#[derive(Debug)]
struct LocalParentBackend {
    caps: BackendCaps,
}

impl LocalParentBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
        }
    }
}

#[derive(Debug)]
struct StaticLocalHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for StaticLocalHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for LocalParentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let prompt_preview = match req.messages.last().and_then(|m| m.content.first()) {
            Some(flm_agent::ContentPart::Text(t)) => t.clone(),
            Some(_) | None => String::new(),
        };

        Box::pin(async move {
            let mut events = std::collections::VecDeque::new();
            events.push_back(TokenEvent::Content(format!(
                "LocalParent[edge0-8b] synthesized result from subagent -> {prompt_preview}"
            )));
            events.push_back(TokenEvent::Finish);
            let handle: Box<dyn GenerationHandle> = Box::new(StaticLocalHandle { events });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_l45_3_browser_fetch_transport_and_e2e_remote_http_backend_sse() {
    // 1. Test BrowserFetchTransport over fragmented SSE chunks
    let sse_chunks = vec![
        b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking \"}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"content\":\"BrowserFetch \"}}]}\n\ndata: {\"cho"
            .to_vec(),
        b"ices\":[{\"delta\":{\"content\":\"SSE OK\"}}]}\n\ndata: [DONE]\n\n".to_vec(),
    ];
    let browser_transport = Arc::new(BrowserFetchTransport::from_sse_chunks(sse_chunks));
    let browser_remote_backend = RemoteHttpBackend::new(
        "https://flm.local/v1/chat/completions",
        "edge0-35b-web",
        browser_transport,
    );

    let mut browser_handle = browser_remote_backend
        .generate(GenerateRequest::default())
        .await
        .unwrap_or_else(|e| panic!("browser remote generate failed: {e}"));
    let mut browser_text = String::new();
    while let Some(ev) = browser_handle.next_event().await {
        if let TokenEvent::Content(c) = ev {
            browser_text.push_str(&c);
        }
    }
    assert_eq!(browser_text, "BrowserFetch SSE OK");

    // 2. E2E test: Local parent backend delegates child subagent turn over live axum SSE HTTP server (`ReqwestTransport` + `RemoteHttpBackend`)
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let sse_payload = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Auditing WAL store and OPFS attachments...\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"RemoteSubagent[edge0-35b]: Verified WAL checksums and SHA-256 blobs\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from(sse_payload))
                .expect("valid test SSE HTTP response")
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("failed binding local test server: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("failed getting local_addr: {e}"));
    let server_task = flm_chat::ownership::spawn_managed(
        flm_chat::ownership::AsyncTaskKind::Daemon,
        async move {
            let _serve_res = axum::serve(listener, app).await;
        },
    );

    let endpoint_url = format!("http://{addr}/v1/chat/completions");
    let reqwest_transport = Arc::new(ReqwestTransport::new());
    let remote_backend =
        RemoteHttpBackend::new(endpoint_url, "remote:edge0-35b", reqwest_transport)
            .with_api_key("test-key-l45");

    let local_parent = LocalParentBackend::new();
    let temp_dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
    let repo = RedbTrajectoryStore::open(temp_dir.path())
        .await
        .unwrap_or_else(|e| panic!("open RedbTrajectoryStore failed: {e}"));

    let conv_id = ConversationId::new("conv_hybrid_e2e");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::new("coder"));
    let spec = HybridDelegationSpec {
        conversation_id: conv_id.clone(),
        branch_id: BranchId::new("main"),
        parent_run_id: RunId::new("run_local_parent"),
        subagent_run_id: RunId::new("run_remote_subagent"),
        subagent_role: "storage_auditor".to_owned(),
        user_prompt: "Audit trajectory storage and report findings".to_owned(),
        subagent_task_prompt: "Verify WAL and OPFS attachment integrity".to_owned(),
    };

    let outcome =
        execute_hybrid_delegated_turn(&local_parent, &remote_backend, &repo, &mut tree, &spec)
            .await
            .unwrap_or_else(|e| panic!("execute_hybrid_delegated_turn failed: {e}"));

    server_task.abort();

    assert_eq!(
        outcome.subagent_reasoning,
        "Auditing WAL store and OPFS attachments..."
    );
    assert_eq!(
        outcome.subagent_transcript,
        "RemoteSubagent[edge0-35b]: Verified WAL checksums and SHA-256 blobs"
    );
    assert!(
        outcome
            .parent_aggregated_response
            .contains("LocalParent[edge0-8b] synthesized result from subagent")
    );
    assert!(
        outcome
            .parent_aggregated_response
            .contains("RemoteSubagent[edge0-35b]: Verified WAL checksums and SHA-256 blobs")
    );

    let persisted_sub = repo
        .load_subagent_state(&spec.subagent_run_id)
        .await
        .unwrap_or_else(|e| panic!("load_subagent_state failed: {e}"))
        .unwrap_or_else(|| panic!("subagent snapshot must be persisted"));
    assert_eq!(persisted_sub.backend_id, "remote_http");
    assert_eq!(
        persisted_sub.lifecycle_state,
        RunLifecycleState::Completed {
            summary: "RemoteSubagent[edge0-35b]: Verified WAL checksums and SHA-256 blobs"
                .to_owned(),
        }
    );
}
