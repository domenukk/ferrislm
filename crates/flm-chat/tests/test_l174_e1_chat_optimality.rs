// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `Track L174.E.1` (`crates/flm-chat` transport, overview, export, and search optimality).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    BookmarkEntry, BookmarkKind, ContentPart, GenerateRequest, InferenceBackend, Message,
    MessageMeta, Role, ToolCallId,
    backend::TokenEvent,
    tools::todo_tool::{TodoItem, TodoPriority, TodoStatus},
};
use flm_chat::{
    ConversationLiveState, ConversationOverviewIndex, ConversationSearchIndex, ConversationSummary,
    ConversationTree, UnreadBadgeKind, create_bounded_snippet,
    error::ChatError,
    export::{TrajectorySidecar, export_to_jsonl, import_from_jsonl},
    overview::{JSON_KEY_LAST_MESSAGE_AGO, JSON_KEY_LIVE_STATUS_LABEL},
    remote_transport::{
        HttpClientTransport, RemoteConnectionState, RemoteHttpBackend, RemoteHttpRequest,
        RemoteHttpResponse, ReqwestTransport, RetryPolicy, SseFrame, SseLineParser,
        live_stream::subscribe_remote_transport_status,
    },
    store::StoreFuture,
    tree::MessageNode,
    types::{BranchId, ConversationId, MessageId, PresetId},
};

const ENDPOINT_50_CHUNKS: &str = "http://127.0.0.1:19871/v1/chat/completions";
const ENDPOINT_RETRY_TRANSITIONS: &str = "http://127.0.0.1:19872/v1/chat/completions";
const TEST_MODEL_ID: &str = "flm-opt-test";
const CONSECUTIVE_SSE_CHUNK_COUNT: usize = 50;
const SYNTHETIC_DOC_COUNT: usize = 220;
const TARGET_MATCH_DOC_COUNT: usize = 5;
const HTTP_OK: u16 = 200;

fn make_generate_request() -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message::user("Stream 50 chunks")],
        ..GenerateRequest::default()
    }
}

#[tokio::test]
async fn remote_telemetry_suppresses_50_chunk_connected_broadcast_storm() {
    let mut status_rx = subscribe_remote_transport_status();
    let mut chunks: Vec<Vec<u8>> = (0..CONSECUTIVE_SSE_CHUNK_COUNT)
        .map(|idx| {
            format!("id: cmpl_50:{idx}\ndata: {{\"id\":\"cmpl_50\",\"choices\":[{{\"delta\":{{\"content\":\"t{idx} \"}},\"finish_reason\":null}}]}}\n\n").into_bytes()
        })
        .collect();
    chunks.push(b"id: cmpl_50:50\ndata: {\"id\":\"cmpl_50\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":50}}\n\n".to_vec());
    chunks.push(b"data: [DONE]\n\n".to_vec());

    let listener_states: Arc<Mutex<Vec<RemoteConnectionState>>> = Arc::new(Mutex::new(Vec::new()));
    let listener_clone = Arc::clone(&listener_states);
    let transport = Arc::new(ReqwestTransport::with_mock_sse_chunks(chunks));
    let backend = RemoteHttpBackend::new(ENDPOINT_50_CHUNKS, TEST_MODEL_ID, transport)
        .with_connection_state_listener(move |st| {
            listener_clone.lock().expect("listener mutex").push(st);
        });

    let mut handle = backend.generate(make_generate_request()).await.expect("ok");
    let mut assembled = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(delta) = ev {
            assembled.push_str(&delta);
        }
    }
    assert!(assembled.contains("t0 ") && assembled.contains("t49 "));

    let mut broadcast_states = Vec::new();
    while let Ok(evt) = status_rx.try_recv() {
        if evt.endpoint_url == ENDPOINT_50_CHUNKS {
            broadcast_states.push(evt.state);
        }
    }
    let expected = [
        RemoteConnectionState::Connecting,
        RemoteConnectionState::Connected,
    ];
    assert_eq!(broadcast_states.as_slice(), expected.as_slice());
    assert_eq!(
        listener_states.lock().expect("lock").as_slice(),
        expected.as_slice()
    );
}

#[derive(Debug)]
struct TransientOnceTransport {
    attempts: AtomicUsize,
}

impl HttpClientTransport for TransientOnceTransport {
    fn stream_sse<'a>(
        &'a self,
        request: RemoteHttpRequest,
        mut on_frame: Box<dyn FnMut(SseFrame) -> Result<(), ChatError> + Send + 'a>,
    ) -> StoreFuture<'a, RemoteHttpResponse> {
        Box::pin(async move {
            if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(ChatError::BackendError {
                    details: format!("HTTP 503 from '{}': upstream warming", request.url),
                });
            }
            for idx in 0..8_usize {
                on_frame(SseFrame {
                    event: None,
                    data: format!(
                        "{{\"id\":\"cmpl_retry\",\"choices\":[{{\"delta\":{{\"content\":\"r{idx}\"}},\"finish_reason\":null}}]}}"
                    ),
                    is_done: false,
                })?;
            }
            on_frame(SseFrame {
                event: None,
                data: "{\"id\":\"cmpl_retry\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}"
                    .to_owned(),
                is_done: false,
            })?;
            on_frame(SseFrame {
                event: None,
                data: "[DONE]".to_owned(),
                is_done: true,
            })?;
            Ok(RemoteHttpResponse {
                status_code: HTTP_OK,
                frames_received: 10,
            })
        })
    }
}

#[tokio::test]
async fn remote_telemetry_emits_connecting_reconnecting_connected_transitions() {
    let mut status_rx = subscribe_remote_transport_status();
    let transport = Arc::new(TransientOnceTransport {
        attempts: AtomicUsize::new(0),
    });
    let policy = RetryPolicy {
        max_attempts: 3,
        base_delay_ms: 1,
        max_single_delay_ms: 5,
        max_retry_duration_ms: 5_000,
        stream_chunk_idle_timeout_ms: 5_000,
    };
    let backend = RemoteHttpBackend::new(ENDPOINT_RETRY_TRANSITIONS, TEST_MODEL_ID, transport)
        .with_retry_policy(policy);

    let mut handle = backend.generate(make_generate_request()).await.expect("ok");
    let mut content = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(c) = ev {
            content.push_str(&c);
        }
    }
    assert_eq!(content, "r0r1r2r3r4r5r6r7");

    let mut states = Vec::new();
    while let Ok(evt) = status_rx.try_recv() {
        if evt.endpoint_url == ENDPOINT_RETRY_TRANSITIONS {
            states.push(evt.state);
        }
    }
    assert_eq!(states.len(), 3, "unexpected transitions: {states:?}");
    assert_eq!(states.first(), Some(&RemoteConnectionState::Connecting));
    assert!(matches!(
        states.get(1),
        Some(RemoteConnectionState::Reconnecting { .. })
    ));
    assert_eq!(states.get(2), Some(&RemoteConnectionState::Connected));
}

#[test]
fn cursor_sse_line_parser_matches_across_single_batch_and_arbitrary_byte_splits() {
    use std::fmt::Write as _;

    let mut wire = String::new();
    for i in 0..30_usize {
        write!(
            wire,
            ": keepalive\r\nid: stream_tr:{i}\r\nevent: message\r\ndata: {{\"idx\":{i},\"city\":\"İstanbul 🦀\"}}\r\n\r\n"
        )
        .expect("write SSE fixture");
    }
    wire.push_str("data: [DONE]\n\n");

    let mut batch_parser = SseLineParser::new();
    let mut batch_frames = batch_parser.push_bytes(wire.as_bytes());
    batch_frames.extend(batch_parser.finish());

    for step in [1_usize, 3, 7, 29] {
        let mut split_parser = SseLineParser::new();
        let mut split_frames = Vec::new();
        for chunk in wire.as_bytes().chunks(step) {
            split_frames.extend(split_parser.push_bytes(chunk));
        }
        split_frames.extend(split_parser.finish());
        assert_eq!(split_frames, batch_frames, "mismatch for chunk size {step}");
        assert_eq!(split_parser.last_event_id(), Some("stream_tr:29"));
    }
    assert_eq!(batch_frames.len(), 31);
}

#[test]
fn overview_typed_enrichment_and_prefiltered_active_archived_lists() {
    let now_ms = 1_700_000_180_000_u64;
    let index = ConversationOverviewIndex::new();
    let mk = |id: &str, activity_ms: u64, pinned: bool, archived: bool| ConversationSummary {
        id: ConversationId::new(id),
        title: format!("Title {id}"),
        created_at: 1,
        updated_at: activity_ms.div_euclid(1_000),
        message_count: 3,
        active_branch: BranchId::new("main"),
        preset: PresetId::new("default"),
        last_activity_at_ms: activity_ms,
        is_pinned: pinned,
        is_archived: archived,
        live_state: ConversationLiveState::Idle,
        unread_badge: UnreadBadgeKind::None,
        unread_turn_count: 0,
        last_read_at_ms: 0,
        last_message_preview: Some("Preview line".to_owned()),
        last_read_message_id: None,
        total_prompt_tokens: 10,
        total_completion_tokens: 20,
        tokens_per_second: 50,
        ttft_ms: 15,
    };

    let mut running = mk("active_running", now_ms - 60_000, false, false);
    running.live_state = ConversationLiveState::Inferring {
        phase: "Decoding".to_owned(),
        tokens_generated: 42,
    };
    let idle = mk("active_idle", now_ms - 30_000, false, false);
    let pinned = mk("active_pinned", now_ms - 120_000, true, false);
    let arch_old = mk("arch_old", now_ms - 300_000, false, true);
    let arch_new = mk("arch_new", now_ms - 15_000, false, true);

    let running_json = running.to_overview_json_value(now_ms);
    let ago = running_json
        .get(JSON_KEY_LAST_MESSAGE_AGO)
        .and_then(serde_json::Value::as_str);
    let status = running_json
        .get(JSON_KEY_LIVE_STATUS_LABEL)
        .and_then(serde_json::Value::as_str);
    assert_eq!((ago, status), (Some("1m ago"), Some("Decoding (42 tok)")));
    assert!(
        idle.to_overview_json_value(now_ms)
            .get(JSON_KEY_LIVE_STATUS_LABEL)
            .is_none()
    );

    for s in [idle, arch_old, running, arch_new, pinned] {
        index.replace_summary(s);
    }
    let active_ids: Vec<_> = index
        .list_active_sorted()
        .into_iter()
        .map(|s| s.id.as_str().to_owned())
        .collect();
    let arch_ids: Vec<_> = index
        .list_archived_sorted()
        .into_iter()
        .map(|s| s.id.as_str().to_owned())
        .collect();
    assert_eq!(
        active_ids,
        vec!["active_pinned", "active_running", "active_idle"]
    );
    assert_eq!(arch_ids, vec!["arch_new", "arch_old"]);
}

#[test]
fn export_to_jsonl_zero_dom_borrowed_roundtrip_preserves_multi_branch_tree_and_sidecar() {
    let mut tree = ConversationTree::new(
        ConversationId::new("conv_jsonl_opt"),
        PresetId::new("coding"),
    );
    tree.title = "Zero-DOM Multi-Branch Export".to_owned();
    let root_id = tree
        .append_user_message("Inspect slab allocator".to_owned(), Vec::new())
        .expect("root user");
    let asst_id = tree
        .append_assistant_message("Primary branch conclusion".to_owned())
        .expect("append assistant");
    tree.nodes
        .get_mut(&asst_id)
        .expect("assistant node")
        .message
        .content = vec![
        ContentPart::Reasoning("Checking kmem_cache paths".to_owned()),
        ContentPart::ToolCall {
            id: ToolCallId::new("call_slab_1"),
            name: "grep_symbol".to_owned(),
            arguments: r#"{"symbol":"kfree_rcu"}"#.to_owned(),
        },
        ContentPart::Text("Primary branch conclusion".to_owned()),
    ];
    let tool_id = tree
        .append_tool_result_message("mm/slab_common.c:412".to_owned())
        .expect("append tool result");
    tree.nodes
        .get_mut(&tool_id)
        .expect("tool node")
        .message
        .content = vec![ContentPart::ToolResult {
        id: ToolCallId::new("call_slab_1"),
        output: "mm/slab_common.c:412".to_owned(),
        is_error: false,
    }];
    tree.named_branches.insert(
        "main-audit".to_owned(),
        (BranchId::new("b_audit"), tree.cursor.clone()),
    );
    tree.set_cursor(root_id).expect("rewind cursor");
    let alt_id = tree
        .append_assistant_message("Alternative branch hypothesis".to_owned())
        .expect("append second branch");
    assert_eq!(tree.cursor.as_ref(), Some(&alt_id));

    let sidecar = TrajectorySidecar {
        todos: vec![TodoItem {
            id: "todo_1".to_owned(),
            content: "Verify round-trip".to_owned(),
            status: TodoStatus::Completed,
            priority: TodoPriority::High,
        }],
        plan_markdown: Some("# Plan\n- Zero DOM export".to_owned()),
        bookmarks: vec![BookmarkEntry {
            id: "bm_slab".to_owned(),
            kind: BookmarkKind::ToolOutput {
                tool_call_id: "call_slab_1".to_owned(),
                tool_name: "grep_symbol".to_owned(),
            },
            title: "Slab hit".to_owned(),
            content: "mm/slab_common.c:412".to_owned(),
            created_at_turn: 1,
        }],
    };

    let exported = export_to_jsonl(&tree, &sidecar).expect("export_to_jsonl");
    let imported = import_from_jsonl(&exported).expect("import_from_jsonl");
    assert!(imported.report.is_lossless());
    assert_eq!(imported.sidecar, sidecar);
    assert_eq!(imported.tree, tree);
}

#[test]
fn search_index_trigram_intersection_matches_bruteforce_and_istanbul_highlights() {
    let mut unified = ConversationSearchIndex::new();
    let mut single_doc_indices: Vec<ConversationSearchIndex> =
        Vec::with_capacity(SYNTHETIC_DOC_COUNT);

    for idx in 0..SYNTHETIC_DOC_COUNT {
        let mut tree = ConversationTree::new(
            ConversationId::new(format!("conv_{idx:03}")),
            PresetId::new("default"),
        );
        tree.title = format!("Session {idx:03} telemetry");
        let body = if idx < TARGET_MATCH_DOC_COUNT {
            format!("rcu_quiescent_grace_period detected in shard {idx} with use-after-free guard")
        } else if idx % 2 == 0 {
            format!("routine grace check on worker node {idx} without quiescent stall")
        } else {
            format!("periodic network period metrics for cluster {idx}")
        };
        let msg_id = MessageId::new(format!("m_{idx:03}"));
        let role = if idx % 3 == 0 {
            Role::Assistant
        } else {
            Role::User
        };
        let ts = 1_700_000_000 + u64::try_from(idx).expect("idx fits u64");
        tree.nodes.insert(
            msg_id.clone(),
            MessageNode {
                id: msg_id.clone(),
                parent: None,
                children: Vec::new(),
                message: Message {
                    id: msg_id,
                    role,
                    content: vec![ContentPart::Text(body)],
                    meta: MessageMeta::default(),
                },
                branch_id: BranchId::new("main"),
                created_at: ts,
                attachments: Vec::new(),
                checkpoint_id: None,
                execution_status: None,
                model_binding: None,
                resolved_content_parts: Vec::new(),
                tool_timings: Vec::new(),
            },
        );
        unified.index_tree(&tree);
        let mut solo = ConversationSearchIndex::new();
        solo.index_tree(&tree);
        single_doc_indices.push(solo);
    }

    assert_eq!(
        unified.candidate_count_for_query("rcu_quiescent_grace_period"),
        TARGET_MATCH_DOC_COUNT
    );
    assert_eq!(
        unified.candidate_count_for_query("nonexistent_trigram_probe_xyz"),
        0
    );

    for query in [
        "rcu_quiescent_grace_period",
        "quiescent stall",
        "use-after-free",
        "nonexistent_trigram_probe_xyz",
    ] {
        let actual = unified.search(query, SYNTHETIC_DOC_COUNT);
        let mut expected = Vec::new();
        for solo in &single_doc_indices {
            expected.extend(solo.search(query, 10));
        }
        expected.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.timestamp.cmp(&a.timestamp))
                .then_with(|| a.conversation_id.cmp(&b.conversation_id))
                .then_with(|| a.message_id.cmp(&b.message_id))
        });
        assert_eq!(actual, expected, "parity mismatch on query '{query}'");
    }

    let (snippet, highlights) = create_bounded_snippet(
        "İstanbul API Latency — debug latency",
        "İstanbul Trace",
        &["latency".to_owned()],
    );
    let [h0, h1] = highlights.as_slice() else {
        panic!("expected 2 highlights in '{snippet}', got {highlights:?}");
    };
    assert_eq!(snippet.get(h0.start..h0.end), Some("Latency"));
    assert_eq!(snippet.get(h1.start..h1.end), Some("latency"));
}
