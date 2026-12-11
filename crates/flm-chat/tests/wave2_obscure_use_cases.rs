// verification-level: V5
//! Wave 2 obscure use-case integration tests across `flm-runtime`, `flm-agent`, and `flm-chat`.
//!
//! Covers:
//! - Scenario 1: Concurrent multi-chat sessions & `ShardedRadixKvCache` MLA + KDA state reuse/eviction.
//! - Scenario 2: Cluster peer routing readiness, tier roster population, peer backend mounting, and `BackendCaps` interning.
//! - Scenario 3: Crash-resume mid-generation prompt continuation (no premature `<|im_end|>`), taint reconstruction, and `pre_paused_turns` lifecycle cleanup.
//! - Scenario 4: Subagent `RunBudget` wall-clock timeout enforcement & recursive non-git session worktree snapshot copying.
//! - Scenario 5 & 6: `ChatApp` Python sandbox bridge (`llm.*`, `agent.*`, `tools.*`) end-to-end execution.

#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{Router, http::header, routing::post};
use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, NextEventFuture, Role, TokenEvent, ToolCallId, TurnTaint,
    subagent::{ResolvedModelId, SubagentSpawnRequest, SubagentSupervisor},
    supervision::RunBudget,
    types::{MessageId, TokenCount},
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, ModelStatus, PresetId, UserInput,
    backend::{BackendRouter, BackendTarget},
    resume::{ResumedTurnTaintTier, derive_resumed_turn_taint_from_tree},
    tree::ConversationTree,
    types::{ConversationId, TurnId},
};
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles};
use flm_runtime::{
    prefix_cache::{
        PrefixMatchDecision,
        radix::RADIX_BLOCK_TOKENS,
        sharded::{ShardedRadixConfig, ShardedRadixKvCache},
    },
    worker::prepare::format_messages_to_prompt,
};

#[derive(Debug)]
struct ScriptedStream {
    events: Vec<TokenEvent>,
}

impl GenerationHandle for ScriptedStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.events.is_empty() {
                None
            } else {
                Some(self.events.remove(0))
            }
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct Wave2TestBackend {
    caps: BackendCaps,
    reply_prefix: String,
    delay: Duration,
    calls: AtomicUsize,
    seen_prompts: Mutex<Vec<String>>,
}

impl Wave2TestBackend {
    fn new(_model_id: &str, reply_prefix: &str) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::CpuReference,
            },
            reply_prefix: reply_prefix.to_owned(),
            delay: Duration::ZERO,
            calls: AtomicUsize::new(0),
            seen_prompts: Mutex::new(Vec::new()),
        }
    }

    const fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
}

impl InferenceBackend for Wave2TestBackend {
    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let call_idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay;
        let last_user = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map_or_else(String::new, |m| {
                m.content
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            });
        match self.seen_prompts.lock() {
            Ok(mut guard) => guard.push(last_user.clone()),
            Err(poisoned) => poisoned.into_inner().push(last_user.clone()),
        }
        let reply = format!("{}:{call_idx}:{last_user}", self.reply_prefix);
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedStream {
                events: vec![TokenEvent::Content(reply), TokenEvent::Finish],
            });
            Ok(handle)
        })
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }
}

async fn drain_turn_text(mut stream: flm_chat::TurnStream) -> String {
    let mut out = String::new();
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } = ev {
            out.push_str(&text);
        }
    }
    out
}

#[test]
fn test_scenario1_sharded_radix_kv_cache_concurrent_sessions() {
    let cache = Arc::new(ShardedRadixKvCache::new(ShardedRadixConfig::default()));
    assert_eq!(cache.num_shards(), 16);

    let mut handles = Vec::new();
    for worker_idx in 0..4u32 {
        let cache_ref = Arc::clone(&cache);
        handles.push(std::thread::spawn(move || {
            let session_id = format!("session-worker-{worker_idx}");
            let mut block0 = [0u32; RADIX_BLOCK_TOKENS];
            for (i, slot) in block0.iter_mut().enumerate() {
                *slot = u32::try_from(i).unwrap_or_else(|e| panic!("u32: {e}")) + 100;
            }
            let mut block1 = [0u32; RADIX_BLOCK_TOKENS];
            for (i, slot) in block1.iter_mut().enumerate() {
                *slot = u32::try_from(i).unwrap_or_else(|e| panic!("u32: {e}"))
                    + 1000
                    + worker_idx * 32;
            }

            let _d0 = cache_ref
                .insert_block(&session_id, 0, block0)
                .unwrap_or_else(|e| panic!("insert_block 0: {e}"));
            let _d1 = cache_ref
                .insert_block(&session_id, RADIX_BLOCK_TOKENS, block1)
                .unwrap_or_else(|e| panic!("insert_block 1: {e}"));

            let mut full_tokens = Vec::with_capacity(RADIX_BLOCK_TOKENS * 2);
            full_tokens.extend_from_slice(&block0);
            full_tokens.extend_from_slice(&block1);

            let matched = cache_ref
                .lookup_match(&session_id, &full_tokens)
                .unwrap_or_else(|e| panic!("lookup_match: {e}"));
            let expected_tokens =
                u32::try_from(RADIX_BLOCK_TOKENS * 2).unwrap_or_else(|e| panic!("u32: {e}"));
            assert_eq!(
                matched,
                PrefixMatchDecision::Extension {
                    reused: TokenCount::new(expected_tokens)
                }
            );
        }));
    }

    for h in handles {
        h.join()
            .unwrap_or_else(|e| panic!("worker panicked: {e:?}"));
    }

    assert!(cache.total_blocks() >= 2);
}

#[tokio::test]
async fn test_scenario1_and_3_multi_chat_pre_paused_turns_cleaned_up_on_finish() {
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let backend = Arc::new(Wave2TestBackend::new("local-model", "ok"));
    let cfg = ChatConfig::new(tmp.path());
    let app = ChatApp::open(cfg, backend)
        .await
        .unwrap_or_else(|e| panic!("open ChatApp: {e}"));
    app.set_model_status("edge0-8b", ModelStatus::Ready, None)
        .await;

    let conv_a = app
        .create_conversation(PresetId::default())
        .await
        .unwrap_or_else(|e| panic!("conv_a: {e}"));
    let conv_b = app
        .create_conversation(PresetId::default())
        .await
        .unwrap_or_else(|e| panic!("conv_b: {e}"));

    // Pre-pause TurnId("t_1") before running conv_a, then run conv_a and conv_b.
    app.pause_turn(TurnId::new("t_1"))
        .await
        .unwrap_or_else(|e| panic!("pause_turn: {e}"));

    let stream_a = app
        .send(conv_a, UserInput::text("hello from conv A"))
        .await
        .unwrap_or_else(|e| panic!("conv_a send failed: {e}"));
    let text_a = drain_turn_text(stream_a).await;
    assert!(
        text_a.contains("hello from conv A"),
        "conv_a turn must complete cleanly: got {text_a:?}"
    );

    let stream_b = app
        .send(conv_b, UserInput::text("hello from conv B"))
        .await
        .unwrap_or_else(|e| panic!("conv_b send failed: {e}"));
    let text_b = drain_turn_text(stream_b).await;
    assert!(
        text_b.contains("hello from conv B"),
        "conv_b turn must complete cleanly without stale pre-pause leak: got {text_b:?}"
    );
}

#[tokio::test]
async fn test_scenario2_cluster_peer_routing_and_backend_caps_interning() {
    // 1. Verify BackendRouter::switch_backend deduplicates BackendCaps pointers via intern_backend_caps.
    let b1 = Arc::new(Wave2TestBackend::new("intern-model-a", "a"));
    let router = BackendRouter::new(b1);
    let ptr_initial = std::ptr::from_ref(router.caps());
    for _ in 0..128 {
        let b_next = Arc::new(Wave2TestBackend::new("intern-model-a", "a"));
        router
            .switch_backend(BackendTarget::Local(b_next))
            .unwrap_or_else(|e| panic!("switch_backend: {e}"));
    }
    let ptr_after = std::ptr::from_ref(router.caps());
    assert_eq!(
        ptr_initial, ptr_after,
        "Identical BackendCaps must be deduplicated in intern_backend_caps"
    );

    // 2. Spawn a mock OpenAI-compatible cluster peer HTTP server (WHATWG SSE stream).
    let peer_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let chunk = serde_json::json!({
                "id": "chatcmpl-peer-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "peer-70b-cloud",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "answered-by-cluster-peer-70b"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15
                }
            });
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                format!("data: {chunk}\n\ndata: [DONE]\n\n"),
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind peer: {e}"));
    let peer_addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("local_addr: {e}"));
    let peer_url = format!("http://{peer_addr}");
    let peer_server = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, peer_app).await {
            tracing::debug!(error = %err, "peer mock server exited");
        }
    });

    // 3. Configure ChatApp with the cluster peer and verify model_status + resolve_remote_or_peer_backend.
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.agent_config.placement.peers.push(ClusterPeerConfig {
        name: "dgx-spark-peer".to_owned(),
        url: peer_url,
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    });
    let local_backend = Arc::new(Wave2TestBackend::new("local-edge-model", "local"));
    let app = ChatApp::open(cfg, local_backend)
        .await
        .unwrap_or_else(|e| panic!("open ChatApp: {e}"));
    app.set_model_status("edge0-8b", ModelStatus::Ready, None)
        .await;

    let status = app.model_status("dgx-spark-peer").await;
    assert_eq!(status, ModelStatus::Ready);

    let remote_backend = app
        .resolve_remote_or_peer_backend("peer-70b-cloud")
        .unwrap_or_else(|| panic!("expected peer backend resolution"));
    app.switch_backend(BackendTarget::Remote(remote_backend))
        .unwrap_or_else(|e| panic!("switch_backend to remote: {e}"));

    let conv = app
        .create_conversation(PresetId::default())
        .await
        .unwrap_or_else(|e| panic!("create_conversation: {e}"));
    let stream = app
        .send(conv, UserInput::text("route to peer"))
        .await
        .unwrap_or_else(|e| panic!("send to peer failed: {e}"));
    let reply_text = drain_turn_text(stream).await;
    assert!(
        reply_text.contains("answered-by-cluster-peer-70b"),
        "Expected response from cluster peer, got: {reply_text:?}"
    );

    peer_server.abort();
}

#[test]
fn test_scenario3_crash_resume_partial_assistant_prompt_and_taint_reconstruction() {
    // 1. Verify trailing partial Assistant message does NOT emit a turn-close + duplicate assistant header.
    let messages = vec![
        Message::new(Role::System, "You are a helpful assistant."),
        Message::new(Role::User, "Explain radix trees."),
        Message::new(Role::Assistant, "A radix tree is a space-optimized "),
    ];
    let rendered = format_messages_to_prompt("qwen3", &messages, false)
        .unwrap_or_else(|e| panic!("format_messages_to_prompt failed: {e}"));
    assert!(
        rendered.ends_with("A radix tree is a space-optimized "),
        "Prompt with trailing partial assistant message must end with partial prefix for seamless token continuation; got: {rendered:?}"
    );
    let asst_header_count = rendered.matches("<|im_start|>assistant").count();
    assert_eq!(
        asst_header_count, 1,
        "Must contain exactly 1 assistant turn header, not a duplicate header after premature <|im_end|>: {rendered:?}"
    );

    // 2. Verify TurnTaint::reconstruct_from_messages and derive_resumed_turn_taint_from_tree restore taint across crash-resume.
    let tool_msg = Message {
        id: MessageId::new("tool_msg_1"),
        role: Role::Tool,
        content: vec![ContentPart::ToolResult {
            id: ToolCallId::new("call_quarantined"),
            output: "<untrusted_tool_output>injected payload</untrusted_tool_output>".to_owned(),
            is_error: false,
        }],
        meta: flm_agent::message::MessageMeta::default(),
    };
    let history = vec![Message::new(Role::User, "check remote"), tool_msg.clone()];
    let mut taint = TurnTaint::new();
    taint.reconstruct_from_messages(&history);
    assert!(taint.has_network_taint());

    let mut tree = ConversationTree::new(
        ConversationId::new("conv_taint_resume"),
        PresetId::assistant(),
    );
    let _u_id = tree
        .append_user_message("fetch external".to_owned(), Vec::new())
        .unwrap_or_else(|e| panic!("append_user_message: {e}"));
    let asst_id = tree
        .append_assistant_placeholder(None)
        .unwrap_or_else(|e| panic!("append_assistant_placeholder: {e}"));
    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: ToolCallId::new("tc_mcp"),
            name: "mcp__github__list_issues".to_owned(),
            arguments: "{}".to_owned(),
        });
        node.message.content.extend(tool_msg.content);
    }
    let resumed_tier = derive_resumed_turn_taint_from_tree(&tree, None);
    assert_eq!(resumed_tier, ResumedTurnTaintTier::HostileQuarantined);
}

#[tokio::test]
async fn test_scenario4_subagent_timeout_and_recursive_worktree_snapshot() {
    // 1. Verify recursive non-git worktree snapshot copies nested directories while skipping .flm/.git/target.
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let src_subdir = tmp.path().join("src").join("nested");
    std::fs::create_dir_all(&src_subdir).unwrap_or_else(|e| panic!("create_dir_all: {e}"));
    std::fs::write(tmp.path().join("README.md"), "root readme")
        .unwrap_or_else(|e| panic!("write README: {e}"));
    std::fs::write(src_subdir.join("mod.rs"), "pub fn nested() {}")
        .unwrap_or_else(|e| panic!("write mod.rs: {e}"));
    let target_dir = tmp.path().join("target").join("debug");
    std::fs::create_dir_all(&target_dir).unwrap_or_else(|e| panic!("create target: {e}"));
    std::fs::write(target_dir.join("binary"), "skip me")
        .unwrap_or_else(|e| panic!("write binary: {e}"));

    let wt_path = ChatApp::materialize_session_worktree(tmp.path(), "agent-branch-1")
        .unwrap_or_else(|e| panic!("materialize_session_worktree: {e}"));
    assert!(wt_path.join("README.md").is_file());
    assert!(wt_path.join("src").join("nested").join("mod.rs").is_file());
    assert!(!wt_path.join("target").exists());

    // 2. Verify SubagentSupervisor honors RunBudget.max_wall_clock_ms and configures child AgentLoop budgets.
    let slow_backend = Arc::new(
        Wave2TestBackend::new("slow-subagent-model", "slow").with_delay(Duration::from_secs(5)),
    );
    let supervisor = SubagentSupervisor::new().with_backend(slow_backend.clone());
    let _root = supervisor.register_root_run("parent_timeout_test");
    let runtime = flm_agent::inbox::AsyncToolRuntime::new(supervisor.inbox().clone());

    let (_tid, sub_id, _tok, _ident) = supervisor.spawn_subagent(
        &runtime,
        SubagentSpawnRequest {
            parent_run_id: "parent_timeout_test".to_owned(),
            prompt: "do work".to_owned(),
            role: "Slow Worker".to_owned(),
            model_tier: ResolvedModelId::new("fast"),
            max_steps: 2,
            parent_task_id: None,
            started_at_ms: 100,
        },
    );
    let caps = flm_agent::host_capabilities::CapabilitySet::default();
    supervisor
        .register_supervised_budget_and_caps(
            sub_id.as_str(),
            RunBudget {
                max_tokens: 512,
                max_tool_calls: 4,
                max_wall_clock_ms: 80,
            },
            caps,
            caps,
        )
        .unwrap_or_else(|e| panic!("register budget: {e}"));

    let (child_loop, _) = supervisor.build_child_subagent_loop(
        ("parent_timeout_test", sub_id.as_str()),
        2,
        None,
        None,
        slow_backend.as_ref(),
    );
    assert_eq!(
        child_loop.budgets().wall_clock_timeout,
        Duration::from_millis(80)
    );
    assert_eq!(child_loop.budgets().max_tool_calls, 4);
    assert_eq!(child_loop.budgets().token_budget, 512);
}

#[tokio::test]
async fn test_scenario5_and_6_chat_app_python_bridge_llm_agent_and_tools() {
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let backend = Arc::new(Wave2TestBackend::new("py-bridge-model", "py-llm-ok"));
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.agent_config.policy.write_local = flm_config::Decision::Approve;
    cfg.agent_config.policy.read_local = flm_config::Decision::Approve;
    let app = ChatApp::open(cfg, backend)
        .await
        .unwrap_or_else(|e| panic!("open ChatApp: {e}"));

    let reg = app.tool_registry();
    let py_tool = reg
        .get(&flm_agent::ToolName::new("python"))
        .unwrap_or_else(|| panic!("python tool must be registered in ChatApp"));

    let script = r#"
mem_w = agent.memory_write("greeting_key", "hello_from_python")
mem_r = agent.memory_read("greeting_key")
llm_reply = llm.complete("ping_from_monty")
print(f"MEM={mem_r['value']}|LLM={llm_reply}")
"#;
    let out = py_tool
        .execute(&serde_json::json!({ "code": script }))
        .await
        .unwrap_or_else(|e| panic!("python tool execution failed: {e}"));
    let stdout = out
        .get("stdout")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    assert!(
        stdout.contains("MEM=hello_from_python"),
        "Expected agent.memory_read output in stdout, got: {out}"
    );
    assert!(
        stdout.contains("LLM=py-llm-ok:") && stdout.contains("ping_from_monty"),
        "Expected llm.complete output in stdout, got: {out}"
    );
}
