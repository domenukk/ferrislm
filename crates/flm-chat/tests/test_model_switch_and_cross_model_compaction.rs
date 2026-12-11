// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! Integration tests for mid-conversation model switching (`/model`), context-window downsizing
//! (`64k -> 2k`), cross-model compaction summarization (`BackendRouter::best_compaction_backend`),
//! `/compact --model <id> --focus "..."`, and per-model `SessionId` / `TurnPromptCacheKey` isolation.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    BackendTarget, ChatApp, ChatConfig, ChatEvent, PresetId, SlashCommandOutcome,
    turn_prompt::prepare_turn_request,
};

#[derive(Debug)]
struct MockModelBackend {
    model_id: String,
    caps: BackendCaps,
    generate_calls: AtomicUsize,
}

impl MockModelBackend {
    fn new(model_id: &str, max_context_tokens: u32, supports_reasoning: bool) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                max_context_length: TokenCount::new(max_context_tokens),
                supports_reasoning,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            generate_calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.generate_calls.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct MockReplyHandle(Option<String>);

impl GenerationHandle for MockReplyHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .0
            .take()
            .map(|s| TokenEvent::content_with_token_id(s, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MockModelBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        self.generate_calls.fetch_add(1, Ordering::SeqCst);
        let reply = format!(
            "COMPACTED_BY_{}: Retained architecture and schema.",
            self.model_id
        );
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockReplyHandle(Some(reply)));
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_mid_conversation_model_switch_downsizes_context_with_previous_larger_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let large_64k = Arc::new(MockModelBackend::new("large-64k", 65_536, true));
    let small_1k = Arc::new(MockModelBackend::new("small-1k", 1_024, false));
    let large_dyn: Arc<dyn InferenceBackend> = large_64k.clone();
    let small_dyn: Arc<dyn InferenceBackend> = small_1k.clone();

    let app = ChatApp::open(
        ChatConfig::new(dir.path().join("store")),
        Arc::clone(&large_dyn),
    )
    .await
    .expect("open ChatApp");

    // Register both models in BackendRouter
    app.inner()
        .backend_router
        .register_local_model_backend("large-64k", Arc::clone(&large_dyn));
    app.inner()
        .backend_router
        .register_local_model_backend("small-1k", Arc::clone(&small_dyn));

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    // Build a multi-turn conversation on `large-64k` (~2,400 tokens, which fits easily in 64k
    // but exceeds `small-1k`'s 1,024-token context window).
    {
        let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
        for turn in 1..=5 {
            let _u = tree
                .append_user_message(
                    format!(
                        "Turn {turn} user prompt:IMPORTANT constraint on schema_v{turn} {}",
                        "detail ".repeat(140)
                    ),
                    Vec::new(),
                )
                .expect("append user");
            let asst_id = tree
                .append_assistant_placeholder(Some("large-64k".to_owned()))
                .expect("append assistant");
            if let Some(node) = tree.nodes.get_mut(&asst_id) {
                node.message.content = vec![
                    ContentPart::Reasoning("deep reasoning trace ".repeat(60)),
                    ContentPart::Text(format!(
                        "Turn {turn} assistant answer {}",
                        "response ".repeat(140)
                    )),
                ];
            }
        }
        let _u_last = tree
            .append_user_message(
                "Final question after switching to small-1k?".to_owned(),
                Vec::new(),
            )
            .expect("append final user");
        app.save_tree(&conv_id, tree, Vec::new())
            .await
            .expect("save tree");
    }

    // 1. Enable thinking while on `large-64k` (`supports_reasoning = true`) and prepare request
    app.execute_slash_command(&conv_id, "/think on")
        .await
        .expect("/think on succeeds");
    let tree_before = app.get_conversation(&conv_id).await.expect("tree before");
    let req_large =
        prepare_turn_request(app.inner(), &tree_before.preset, &tree_before, None).await;
    let session_id_large = req_large.session_id.clone().expect("session_id on large");
    assert_eq!(
        req_large.enable_thinking,
        Some(true),
        "large-64k supports reasoning so /think on produces enable_thinking = Some(true)"
    );

    // 2. Switch mid-conversation to `small-1k` (`1,024` tokens, `supports_reasoning = false`) via `/model small-1k`
    let outcome = app
        .execute_slash_command(&conv_id, "/model small-1k")
        .await
        .expect("/model small-1k succeeds");
    assert_eq!(
        outcome,
        SlashCommandOutcome::ModelSwitched {
            model_id: "small-1k".to_owned()
        }
    );
    assert_eq!(app.capabilities().max_context_length.get(), 1_024);
    assert!(!app.capabilities().supports_reasoning);

    // 3. Verify `large-64k` (not `small-1k`) was automatically selected to summarize the evicted turns
    // during the model switch because `large-64k` has the 65,536-token context window!
    assert_eq!(
        large_64k.calls(),
        1,
        "previous larger-context model (large-64k) must run the compaction summarization pass on model switch"
    );
    assert_eq!(
        small_1k.calls(),
        0,
        "small-1k must not be used for the compaction summarization pass when large-64k is available"
    );

    // 4. Verify the persisted conversation tree was compacted to fit `small-1k` and includes `large-64k`'s summary!
    let tree_after = app.get_conversation(&conv_id).await.expect("tree after");
    let active_after = tree_after.active_messages();
    assert!(
        active_after.len() < tree_before.active_messages().len(),
        "conversation tree must have evicted older turns on downsizing switch"
    );
    let all_text = format!("{active_after:?}");
    assert!(
        all_text.contains("COMPACTED_BY_large-64k"),
        "compacted tree must contain the LLM summary generated by large-64k"
    );
    assert!(
        all_text.contains("Final question after switching to small-1k?"),
        "final user prompt must remain intact at the end of the compacted tree"
    );

    // 5. Prepare turn request on `small-1k` and verify:
    //    - `SessionId` is isolated from `large-64k`
    //    - `enable_thinking` is forced to `Some(false)` because `small-1k` has `supports_reasoning = false`
    let req_small = prepare_turn_request(app.inner(), &tree_after.preset, &tree_after, None).await;
    let session_id_small = req_small.session_id.clone().expect("session_id on small");
    assert_ne!(
        session_id_large, session_id_small,
        "switching models mid-conversation must produce a distinct SessionId"
    );
    assert_eq!(
        req_small.enable_thinking,
        Some(false),
        "model with supports_reasoning=false must clamp enable_thinking to Some(false)"
    );

    // 6. Verify explicit `/compact --model large-64k --focus "schema_v1"` routes to `large-64k`
    let calls_before = large_64k.calls();
    let compact_outcome = app
        .execute_slash_command(&conv_id, "/compact --model large-64k --focus \"schema_v1\"")
        .await
        .expect("/compact --model large-64k succeeds");
    assert!(matches!(compact_outcome, SlashCommandOutcome::Message(_)));
    assert_eq!(
        large_64k.calls(),
        calls_before + 1,
        "/compact --model large-64k must invoke large-64k"
    );
    let last_ev = app
        .last_compaction_event(&conv_id)
        .expect("recorded ContextCompacted event");
    if let ChatEvent::ContextCompacted {
        summary_preview, ..
    } = last_ev
    {
        assert!(summary_preview.contains("[Focus: schema_v1]"));
    } else {
        panic!("expected ChatEvent::ContextCompacted");
    }

    // 7. Verify `switch_backend` directly also retains the larger-context backend as `best_compaction_backend`
    app.switch_backend(BackendTarget::Local(Arc::clone(&large_dyn)))
        .expect("switch to large-64k");
    app.switch_backend(BackendTarget::Local(Arc::clone(&small_dyn)))
        .expect("switch back to small-1k");
    assert_eq!(
        app.inner()
            .backend_router
            .best_compaction_backend()
            .model_id(),
        "large-64k"
    );
}

#[tokio::test]
async fn test_optional_memory_slash_commands_condensation_and_turn_prompt_injection() {
    let dir = tempfile::tempdir().expect("tempdir");
    let remote_large = Arc::new(MockModelBackend {
        model_id: "remote-64k".to_owned(),
        caps: BackendCaps {
            max_context_length: TokenCount::new(65_536),
            supports_reasoning: true,
            supports_tools: true,
            execution_path: ExecutionPath::Remote,
        },
        generate_calls: AtomicUsize::new(0),
    });
    let remote_dyn: Arc<dyn InferenceBackend> = remote_large.clone();

    let app = ChatApp::open(
        ChatConfig::new(dir.path().join("store")),
        Arc::clone(&remote_dyn),
    )
    .await
    .expect("open ChatApp");
    app.inner()
        .backend_router
        .register_local_model_backend("remote-64k", Arc::clone(&remote_dyn));

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    {
        let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
        let _u = tree
            .append_user_message("Check coding conventions.".to_owned(), Vec::new())
            .expect("append user");
        app.save_tree(&conv_id, tree, Vec::new())
            .await
            .expect("save tree");
    }

    // 1. Add two fragmented memory topics via `/memory add`
    let add1 = app
        .execute_slash_command(
            &conv_id,
            "/memory add topics/rust-1 Always use named constants and strong enums.",
        )
        .await
        .expect("/memory add 1");
    assert!(matches!(add1, SlashCommandOutcome::Message(ref m) if m.contains("topics/rust-1")));

    let add2 = app
        .execute_slash_command(
            &conv_id,
            "/memory add topics/rust-2 Keep all source files strictly below 1200 lines.",
        )
        .await
        .expect("/memory add 2");
    assert!(matches!(add2, SlashCommandOutcome::Message(ref m) if m.contains("topics/rust-2")));

    // 2. Search via `/memory search`
    let search_out = app
        .execute_slash_command(&conv_id, "/memory search constants")
        .await
        .expect("/memory search");
    if let SlashCommandOutcome::Message(msg) = search_out {
        assert!(msg.contains("topics/rust-1"), "expected search hit: {msg}");
    } else {
        panic!("expected SlashCommandOutcome::Message");
    }

    // 3. Verify `<memory_catalog>` is injected into the system prompt when memory is enabled
    let tree = app.get_conversation(&conv_id).await.expect("tree");
    let req_enabled = prepare_turn_request(app.inner(), &tree.preset, &tree, None).await;
    let sys_enabled = format!("{:?}", req_enabled.messages.first());
    assert!(
        sys_enabled.contains("<memory_catalog>") && sys_enabled.contains("topics/rust-1"),
        "enabled memory must inject <memory_catalog> into system prompt: {sys_enabled}"
    );

    // 4. Disable memory via `/memory off` and verify 0 memory catalog tokens are injected
    let off_out = app
        .execute_slash_command(&conv_id, "/memory off")
        .await
        .expect("/memory off");
    assert!(matches!(off_out, SlashCommandOutcome::Message(ref m) if m.contains("disabled")));

    // Bump updated_at so TURN_REQUEST_CACHE re-evaluates with disabled memory
    let mut tree_off = app.get_conversation(&conv_id).await.expect("tree_off");
    tree_off.updated_at = tree_off.updated_at.saturating_add(1);
    let req_disabled = prepare_turn_request(app.inner(), &tree_off.preset, &tree_off, None).await;
    let sys_disabled = format!("{:?}", req_disabled.messages.first());
    assert!(
        !sys_disabled.contains("<memory_catalog>"),
        "disabled memory must not inject <memory_catalog>: {sys_disabled}"
    );

    // 5. Re-enable via `/memory on` and run `/memory condense --model remote-64k`
    let _on_out = app
        .execute_slash_command(&conv_id, "/memory on")
        .await
        .expect("/memory on");
    let calls_before = remote_large.calls();
    let condense_out = app
        .execute_slash_command(&conv_id, "/memory condense --model remote-64k")
        .await
        .expect("/memory condense");
    if let SlashCommandOutcome::Message(msg) = condense_out {
        assert!(
            msg.contains("2 -> 1 topics") && msg.contains("1 clusters merged"),
            "unexpected condense message: {msg}"
        );
    } else {
        panic!("expected SlashCommandOutcome::Message");
    }
    assert_eq!(
        remote_large.calls(),
        calls_before + 1,
        "/memory condense --model remote-64k must invoke remote-64k to distill the merged cluster"
    );
}

#[derive(Debug)]
struct ScriptedLoopModelBackend {
    model_id: String,
    caps: BackendCaps,
    steps: std::sync::Mutex<std::collections::VecDeque<String>>,
    calls: AtomicUsize,
}

impl ScriptedLoopModelBackend {
    fn new(model_id: &str, max_context_tokens: u32, scripted_steps: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                max_context_length: TokenCount::new(max_context_tokens),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            steps: std::sync::Mutex::new(
                scripted_steps.into_iter().map(ToOwned::to_owned).collect(),
            ),
            calls: AtomicUsize::new(0),
        })
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for ScriptedLoopModelBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let next_text = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| format!("Final response from {}", self.model_id));
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockReplyHandle(Some(next_text)));
            Ok(handle)
        })
    }
}

async fn register_remote_mesh_peripheral(
    app: &ChatApp,
) -> Result<(std::net::SocketAddr, tokio::task::JoinHandle<()>), Box<dyn std::error::Error>> {
    let hub_node = flm_chat::universal_mesh::UniversalPeerNode::new("primary_host", app.clone())?;
    hub_node
        .reverse_tunnel_hub()
        .set_expected_auth_token(Some("cluster-mesh-secret".to_owned()));
    let (mesh_addr, mesh_server_handle) = hub_node.spawn_http_server().await?;

    let mut peripheral_registry = flm_agent::ToolRegistry::new(flm_agent::Policy::permissive());
    let probe_spec = flm_agent::ToolSpec::new(
        flm_agent::ToolName::new("cluster_probe"),
        "Probe remote rack telemetry over reverse mesh tunnel",
        serde_json::json!({
            "type": "object",
            "properties": { "node": { "type": "string" } },
            "required": ["node"]
        }),
    );
    peripheral_registry.register(flm_agent::FunctionTool::new(
        probe_spec,
        flm_agent::Permission::ReadLocal,
        |args| {
            let node = args
                .get("node")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            Ok(serde_json::json!({
                "node": node,
                "status": "healthy",
                "vram_free_gib": 64
            }))
        },
    ))?;
    let adapter = Arc::new(flm_agent::mcp::McpServerAdapter::new(peripheral_registry));
    let tunnel_client = flm_agent::mcp::ReverseMcpTunnelClient::new(
        "edge_node",
        format!("http://{mesh_addr}"),
        Arc::clone(&adapter),
    )?
    .with_auth_token("cluster-mesh-secret");
    let reg_resp =
        hub_node
            .reverse_tunnel_hub()
            .register_node(flm_agent::mcp::MeshTunnelRegisterRequest {
                node_slug: "edge_node".to_owned(),
                auth_token: Some("cluster-mesh-secret".to_owned()),
                tools: tunnel_client.sanitized_tool_specs(),
            })?;
    if !reg_resp
        .registered_tools
        .contains(&"mcp__edge_node__cluster_probe".to_owned())
    {
        return Err("mcp__edge_node__cluster_probe missing from registered_tools".into());
    }
    let bridged_spec = flm_agent::ToolSpec::new(
        flm_agent::ToolName::new("mcp__edge_node__cluster_probe"),
        "Bridged remote peripheral probe tool",
        serde_json::json!({
            "type": "object",
            "properties": { "node": { "type": "string" } },
            "required": ["node"]
        }),
    );
    let adapter_for_bridge = Arc::clone(&adapter);
    app.register_tool(Arc::new(flm_agent::FunctionTool::new(
        bridged_spec,
        flm_agent::Permission::ReadLocal,
        move |args| {
            let periph_tool = adapter_for_bridge
                .registry
                .get(&flm_agent::ToolName::new("cluster_probe"))
                .ok_or_else(|| flm_agent::ToolError::NotFound {
                    name: flm_agent::ToolName::new("mcp__edge_node__cluster_probe"),
                    detail: "cluster_probe not found on peripheral adapter".to_owned(),
                })?;
            periph_tool.execute_sync(args)
        },
    )))?;
    Ok((mesh_addr, mesh_server_handle))
}

#[tokio::test]
async fn test_multi_machine_mesh_agent_loop_with_multi_model_switching() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Set up 3 distinct models to switch between:
    //    - Model A (`qwen3.5-0.8b`): executes a 2-step agent tool loop calling a remote mesh node tool
    //    - Model B (`edge0-8b`): executes a 2-step agent tool loop calling `calculator`
    //    - Model C (`edge0-35b`): synthesizes final cross-machine & cross-model verification
    let qwen_model = ScriptedLoopModelBackend::new(
        "qwen3.5-0.8b",
        8_192,
        vec![
            r#"<tool_call>{"name": "mcp__edge_node__cluster_probe", "arguments": {"node": "rack-2"}}</tool_call>"#,
            "Remote rack-2 telemetry verified by qwen3.5-0.8b.",
        ],
    );
    let medium_model = ScriptedLoopModelBackend::new(
        "edge0-8b",
        32_768,
        vec![
            r#"<tool_call>{"name": "calculator", "arguments": {"expression": "21 * 2"}}</tool_call>"#,
            "Computed 42 on edge0-8b after model switch.",
        ],
    );
    let heavy_model = ScriptedLoopModelBackend::new(
        "edge0-35b",
        131_072,
        vec!["Synthesized final report on edge0-35b across all 3 models and remote mesh node."],
    );

    let qwen_dyn: Arc<dyn InferenceBackend> = qwen_model.clone();
    let medium_dyn: Arc<dyn InferenceBackend> = medium_model.clone();
    let heavy_dyn: Arc<dyn InferenceBackend> = heavy_model.clone();

    let mut cfg = ChatConfig::new(dir.path().join("store")).with_workdir(dir.path().join("ws"));
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_agent::SessionExecutionMode::Yolo;
    let app = ChatApp::open(cfg, Arc::clone(&qwen_dyn))
        .await
        .expect("open ChatApp");

    app.inner()
        .backend_router
        .register_local_model_backend("qwen3.5-0.8b", Arc::clone(&qwen_dyn));
    app.inner()
        .backend_router
        .register_local_model_backend("edge0-8b", Arc::clone(&medium_dyn));
    app.inner()
        .backend_router
        .register_local_model_backend("edge0-35b", Arc::clone(&heavy_dyn));

    // Register all 3 models as Ready in the catalogue so `ChatApp::send` model readiness validation succeeds
    for model_name in ["qwen3.5-0.8b", "edge0-8b", "edge0-35b"] {
        let model_dir = dir.path().join("store").join("models").join(model_name);
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"bailing_moe_v3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":256,"max_position_embeddings":4096}"#,
        )
        .expect("write config.json");
        std::fs::write(model_dir.join("model.safetensors"), b"dummy_weights")
            .expect("write model.safetensors");
    }
    app.catalogue()
        .write()
        .await
        .scan()
        .await
        .expect("catalogue scan");

    // 2. Spin up a multi-machine UniversalPeerNode HTTP server + ReverseMcpTunnelClient peripheral node
    let (mesh_addr, mesh_server_handle) = register_remote_mesh_peripheral(&app)
        .await
        .expect("register remote mesh peripheral");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    app.execute_slash_command(&conv_id, "/permissions auto")
        .await
        .expect("/permissions auto");
    app.execute_slash_command(&conv_id, "/model qwen3.5-0.8b")
        .await
        .expect("/model qwen3.5-0.8b");

    // 3. Turn 1 on Model A (`qwen3.5-0.8b`): multi-step agent loop calling remote machine tool
    let mut stream1 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Probe rack-2 on edge_node."),
        )
        .await
        .expect("send turn 1 on model A");
    let mut saw_tool_result_1 = false;
    while let Some(ev) = stream1.next().await {
        if let ChatEvent::ToolResult { ok, preview, .. } = ev
            && ok
            && preview.contains("rack-2")
        {
            saw_tool_result_1 = true;
        }
    }
    assert!(
        saw_tool_result_1,
        "Turn 1 agent loop must execute remote mesh tool `mcp__edge_node__cluster_probe` and receive rack-2 telemetry"
    );
    assert_eq!(
        qwen_model.call_count(),
        2,
        "Model A must execute 2 loop steps (tool call + final synthesis)"
    );

    // 4. Switch to Model B (`edge0-8b`) via `/model edge0-8b` and run a 2-step agent tool loop
    let switch_b = app
        .execute_slash_command(&conv_id, "/model edge0-8b")
        .await
        .expect("/model edge0-8b");
    assert_eq!(
        switch_b,
        SlashCommandOutcome::ModelSwitched {
            model_id: "edge0-8b".to_owned()
        }
    );
    let mut stream2 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Compute 21 * 2 with calculator."),
        )
        .await
        .expect("send turn 2 on model B");
    let mut saw_calc_result = false;
    while let Some(ev) = stream2.next().await {
        if let ChatEvent::ToolResult { ok, preview, .. } = ev
            && ok
            && preview.contains("42")
        {
            saw_calc_result = true;
        }
    }
    assert!(
        saw_calc_result,
        "Turn 2 agent loop on switched model B (`edge0-8b`) must execute calculator tool"
    );
    assert_eq!(medium_model.call_count(), 2);

    // 5. Switch to Model C (`edge0-35b`) via `/model edge0-35b` and run Turn 3
    let switch_c = app
        .execute_slash_command(&conv_id, "/model edge0-35b")
        .await
        .expect("/model edge0-35b");
    assert_eq!(
        switch_c,
        SlashCommandOutcome::ModelSwitched {
            model_id: "edge0-35b".to_owned()
        }
    );
    let mut stream3 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Summarize findings across all nodes and models."),
        )
        .await
        .expect("send turn 3 on model C");
    while stream3.next().await.is_some() {}
    assert_eq!(heavy_model.call_count(), 1);

    let final_tree = app
        .get_conversation(&conv_id)
        .await
        .expect("get final tree");
    let last_text = final_tree
        .active_messages()
        .last()
        .expect("last message")
        .content
        .first()
        .cloned();
    assert!(
        matches!(last_text, Some(ContentPart::Text(ref s)) if s.contains("edge0-35b")),
        "Turn 3 must be generated by edge0-35b, got: {last_text:?}"
    );
    assert!(mesh_addr.port() > 0);
    mesh_server_handle.abort();
}

#[tokio::test]
async fn test_auto_pick_model_routing_and_automatic_downsizing_compaction() {
    let dir = tempfile::tempdir().expect("tempdir");

    let qwen_model = ScriptedLoopModelBackend::new(
        "qwen3.5-0.8b",
        1_024,
        vec![
            "Quick status check handled by qwen3.5-0.8b.",
            "Post-compaction turn handled by qwen3.5-0.8b.",
        ],
    );
    let medium_model = ScriptedLoopModelBackend::new(
        "edge0-8b",
        32_768,
        vec![
            r#"<tool_call>{"name": "calculator", "arguments": {"expression": "21 * 2"}}</tool_call>"#,
            "Computed 42 on edge0-8b via auto-pick.",
        ],
    );
    let heavy_model = ScriptedLoopModelBackend::new(
        "edge0-35b",
        131_072,
        vec![
            format!(
                "Synthesized comprehensive architecture report on edge0-35b {}",
                "detail ".repeat(260)
            )
            .leak(),
            "COMPACTED_BY_edge0-35b: Retained 42 calculation and architecture decisions.",
        ],
    );

    let qwen_dyn: Arc<dyn InferenceBackend> = qwen_model.clone();
    let medium_dyn: Arc<dyn InferenceBackend> = medium_model.clone();
    let heavy_dyn: Arc<dyn InferenceBackend> = heavy_model.clone();

    let mut cfg = ChatConfig::new(dir.path().join("store")).with_workdir(dir.path().join("ws"));
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_agent::SessionExecutionMode::Yolo;
    let app = ChatApp::open(cfg, Arc::clone(&qwen_dyn))
        .await
        .expect("open ChatApp");

    app.inner()
        .backend_router
        .register_local_model_backend("qwen3.5-0.8b", Arc::clone(&qwen_dyn));
    app.inner()
        .backend_router
        .register_local_model_backend("edge0-8b", Arc::clone(&medium_dyn));
    app.inner()
        .backend_router
        .register_local_model_backend("edge0-35b", Arc::clone(&heavy_dyn));

    for model_name in ["qwen3.5-0.8b", "edge0-8b", "edge0-35b"] {
        let model_dir = dir.path().join("store").join("models").join(model_name);
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"bailing_moe_v3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":256,"max_position_embeddings":4096}"#,
        )
        .expect("write config.json");
        std::fs::write(model_dir.join("model.safetensors"), b"dummy_weights")
            .expect("write model.safetensors");
    }
    app.catalogue()
        .write()
        .await
        .scan()
        .await
        .expect("catalogue scan");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    app.execute_slash_command(&conv_id, "/permissions auto")
        .await
        .expect("/permissions auto");

    // Enable `/model auto` so turns automatically pick among `qwen3.5-0.8b`, `edge0-8b`, and `edge0-35b`
    let switch_auto = app
        .execute_slash_command(&conv_id, "/model auto")
        .await
        .expect("/model auto");
    assert_eq!(
        switch_auto,
        SlashCommandOutcome::ModelSwitched {
            model_id: "auto".to_owned()
        }
    );

    // 1. Lightweight prompt -> auto-picks `qwen3.5-0.8b`
    let mut s1 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Hello, quick ping."),
        )
        .await
        .expect("send turn 1");
    while s1.next().await.is_some() {}
    assert_eq!(
        qwen_model.call_count(),
        1,
        "Turn 1 lightweight prompt must auto-pick qwen3.5-0.8b"
    );
    assert_eq!(medium_model.call_count(), 0);
    assert_eq!(heavy_model.call_count(), 0);

    // 2. Calculation / tool prompt -> auto-picks `edge0-8b`
    let mut s2 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Compute 21 * 2 with calculator."),
        )
        .await
        .expect("send turn 2");
    while s2.next().await.is_some() {}
    assert_eq!(
        medium_model.call_count(),
        2,
        "Turn 2 calculation/tool prompt must auto-pick edge0-8b and run 2 steps"
    );

    // 3. Cross-node synthesis / architecture prompt -> auto-picks `edge0-35b`
    let mut s3 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Summarize findings across all nodes and models."),
        )
        .await
        .expect("send turn 3");
    while s3.next().await.is_some() {}
    assert_eq!(
        heavy_model.call_count(),
        1,
        "Turn 3 synthesis prompt must auto-pick edge0-35b"
    );

    // 4. Verify `best_compaction_backend()` always selects `edge0-35b` (131k > 32k > 1k)
    assert_eq!(
        app.inner()
            .backend_router
            .best_compaction_backend()
            .model_id(),
        "edge0-35b"
    );

    // 5. Append additional history so the conversation exceeds `qwen3.5-0.8b`'s 1,024-token window,
    //    then send a lightweight follow-up turn in `/model auto` mode (with NO manual model override!) ->
    //    `/model auto` must automatically pick `qwen3.5-0.8b` (`AutoPickComplexityTier::Lightweight`),
    //    automatically compact the conversation using `edge0-35b` (`best_compaction_backend`), and run on `qwen3.5-0.8b`!
    {
        let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
        for i in 1..=3 {
            let _u = tree
                .append_user_message(
                    format!("Extra context block {i}: {}", "architecture ".repeat(120)),
                    Vec::new(),
                )
                .expect("append user");
            let a_id = tree
                .append_assistant_placeholder(Some("edge0-35b".to_owned()))
                .expect("append assistant");
            if let Some(node) = tree.nodes.get_mut(&a_id) {
                node.message.content = vec![ContentPart::Text(format!(
                    "Extra assistant block {i}: {}",
                    "analysis ".repeat(120)
                ))];
            }
        }
        app.save_tree(&conv_id, tree, Vec::new())
            .await
            .expect("save tree");
    }

    let mut s4 = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Quick follow-up on small model."),
        )
        .await
        .expect("send turn 4 in /model auto mode");
    while s4.next().await.is_some() {}

    assert!(
        heavy_model.call_count() >= 2,
        "edge0-35b (best_compaction_backend) must be invoked to summarize evicted turns when auto-picking downsizes to qwen3.5-0.8b"
    );
    assert_eq!(
        qwen_model.call_count(),
        2,
        "qwen3.5-0.8b must be auto-picked and execute Turn 4 after automatic cross-model compaction"
    );
}
