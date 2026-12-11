// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L126.E.1`:
//! 1. Grounded slash commands (`/simplify`, `/batch`, `/copy`, `/review`, `/ensemble`, `/split`, `/verify` Stage 2).
//! 2. MCP initialization in `ChatApp`, per-call timeout enforcement (`DEFAULT_MCP_CALL_TIMEOUT`),
//!    and loopback HTTP JSON-RPC (`HttpJsonRpcMcpTransport`) `tools/list` + `tools/call` execution.
#![cfg(test)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, ToolError,
    mcp::{DEFAULT_REQUEST_TIMEOUT, McpClientManager, McpContent},
};
use flm_chat::{
    ChatApp, ChatConfig, PresetId, SlashCommandOutcome, TaskOwnershipTree, VerifyProbeSpec,
    VerifyRecipe,
};
use flm_config::{McpConfig, McpServerConfig};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug)]
struct VecStreamHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for VecStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct GroundedTestBackend {
    caps: BackendCaps,
    calls: Mutex<Vec<String>>,
}

impl GroundedTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::Mock,
            },
            calls: Mutex::new(Vec::new()),
        }
    }

    fn recorded_calls(&self) -> usize {
        match self.calls.lock() {
            Ok(g) => g.len(),
            Err(p) => p.into_inner().len(),
        }
    }
}

impl InferenceBackend for GroundedTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let prompt_summary: String = req
            .messages
            .iter()
            .flat_map(|m| {
                m.content.iter().filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
            })
            .collect::<Vec<_>>()
            .join(" | ");
        match self.calls.lock() {
            Ok(mut g) => g.push(prompt_summary.clone()),
            Err(p) => p.into_inner().push(prompt_summary.clone()),
        }
        let reply_text = format!("Backend synthesized candidate for: {prompt_summary}");
        let events = VecDeque::from(vec![TokenEvent::Content(reply_text), TokenEvent::Finish]);
        let handle: Box<dyn GenerationHandle> = Box::new(VecStreamHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

#[tokio::test]
async fn test_l126_slash_commands_grounded_in_workspace_and_backend()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store");
    let workdir = temp.path().join("workspace");
    std::fs::create_dir_all(&store_dir)?;
    std::fs::create_dir_all(workdir.join("src"))?;

    let hotspot_source = "\
pub fn compute_hotspot(items: &[String]) -> usize {
    let mut count = 0;
    if !items.is_empty() {
        for item in items {
            let owned = item.to_string().clone();
            let parsed = owned.parse::<usize>().unwrap();
            if parsed > 42 {
                count += 1;
            }
        }
    }
    count
}
";
    std::fs::write(workdir.join("src/hotspot.rs"), hotspot_source)?;

    let backend = Arc::new(GroundedTestBackend::new());
    let cfg = ChatConfig::new(&store_dir).with_workdir(&workdir);
    let app = ChatApp::open(cfg, backend.clone()).await?;
    let conv_id = app.create(PresetId::new("default")).await?;

    // Seed conversation with a user message and an assistant response for /copy
    let mut seeded_tree = app.get_conversation(&conv_id).await?;
    let _user_msg = seeded_tree.append_user_message(
        "Please audit src/hotspot.rs and summarize key fixes.".to_owned(),
        Vec::new(),
    )?;
    let asst_id = seeded_tree.append_assistant_placeholder(Some("test-model".to_owned()))?;
    seeded_tree.apply_event_to_active_message(&flm_chat::ChatEvent::Delta {
        text: "Grounded assistant answer: replace `.unwrap()` with `?` and remove redundant `.clone()`.".to_owned(),
    })?;
    assert_ne!(asst_id.as_str(), "");
    app.save_conversation(&conv_id, seeded_tree).await?;

    // 1. /simplify against real workspace file
    let simplify_outcome = app
        .execute_slash_command(&conv_id, "/simplify src/hotspot.rs")
        .await?;
    let simplify_md = simplify_outcome.to_display_markdown();
    assert!(
        simplify_md.contains("src/hotspot.rs"),
        "expected /simplify output to reference target file: {simplify_md}"
    );
    assert!(
        simplify_md.contains("HotPathEfficiencyAuditor")
            || simplify_md.contains("ControlFlowSimplifier")
            || simplify_md.contains("TypeHygieneAuditor"),
        "expected /simplify output to include grounded auditor findings: {simplify_md}"
    );

    // 2. /batch decomposes prompt into concrete work units and enqueues them
    let batch_outcome = app
        .execute_slash_command(
            &conv_id,
            "/batch Refactor src/hotspot.rs error handling; Add unit test in tests/hotspot_test.rs",
        )
        .await?;
    let batch_md = batch_outcome.to_display_markdown();
    assert!(
        batch_md.contains("src/hotspot.rs") && batch_md.contains("tests/hotspot_test.rs"),
        "expected /batch output to decompose concrete file targets: {batch_md}"
    );
    assert!(
        batch_md.contains("unit_1_refactor") && batch_md.contains("unit_2_add"),
        "expected /batch to generate prompt-grounded unit IDs rather than static placeholders: {batch_md}"
    );
    assert!(
        batch_md.contains("Queued Work Units (2)"),
        "expected /batch to enqueue decomposed units: {batch_md}"
    );

    // 3. /copy writes clipboard_latest.txt in store_dir and returns copied assistant text
    let copy_outcome = app.execute_slash_command(&conv_id, "/copy").await?;
    let copy_md = copy_outcome.to_display_markdown();
    let clipboard_file = store_dir.join("clipboard_latest.txt");
    assert!(
        clipboard_file.exists(),
        "expected /copy to persist clipboard_latest.txt in store_dir"
    );
    let clipboard_contents = std::fs::read_to_string(&clipboard_file)?;
    assert_eq!(
        clipboard_contents,
        "Grounded assistant answer: replace `.unwrap()` with `?` and remove redundant `.clone()`."
    );
    assert!(
        copy_md.contains("Grounded assistant answer"),
        "expected /copy outcome to include copied assistant message: {copy_md}"
    );

    // 4. /review inspects real workspace files/diffs and produces line-anchored findings
    let review_outcome = app.execute_slash_command(&conv_id, "/review").await?;
    match &review_outcome {
        SlashCommandOutcome::Review { feedback } => {
            assert!(
                feedback.contains("src/hotspot.rs"),
                "expected /review feedback to reference workspace file src/hotspot.rs: {feedback}"
            );
            assert!(
                feedback.contains("src/hotspot.rs:6") || feedback.contains(".unwrap()"),
                "expected /review feedback to report line-anchored .unwrap() finding: {feedback}"
            );
        }
        other => panic!("expected SlashCommandOutcome::Review, got {other:?}"),
    }

    // 5. /ensemble and /split generate candidate responses via backend and create branched nodes in store
    let calls_before_ensemble = backend.recorded_calls();
    let ensemble_outcome = app
        .execute_slash_command(&conv_id, "/ensemble 3 Optimize hotspot slice iteration")
        .await?;
    let ensemble_md = ensemble_outcome.to_display_markdown();
    assert!(
        ensemble_md.contains("branch_1")
            && ensemble_md.contains("branch_2")
            && ensemble_md.contains("branch_3"),
        "expected /ensemble output to list all 3 generated branches: {ensemble_md}"
    );
    assert!(
        backend.recorded_calls() >= calls_before_ensemble + 3,
        "expected /ensemble 3 to invoke InferenceBackend for each branch"
    );

    let split_outcome = app
        .execute_slash_command(
            &conv_id,
            "/split [RustArchitect | SecurityAuditor] Audit bounds checking in src/hotspot.rs",
        )
        .await?;
    let split_md = split_outcome.to_display_markdown();
    assert!(
        split_md.contains("RustArchitect") && split_md.contains("SecurityAuditor"),
        "expected /split output to include both role branches: {split_md}"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    assert!(
        updated_tree.ensemble_turns.len() >= 2,
        "expected both /ensemble and /split turn groups to be persisted in ConversationTree"
    );
    for group in updated_tree.ensemble_turns.values() {
        assert!(
            group.is_all_complete(),
            "expected all ensemble/split branches to be marked complete"
        );
        for branch in &group.branches {
            assert!(
                updated_tree.nodes.contains_key(&branch.leaf_message_id),
                "expected branched message node `{}` to exist in ConversationTree",
                branch.leaf_message_id
            );
        }
    }

    // 6. /verify Stage 2 spawns a real child process with readiness check under TaskOwnershipTree
    let verify_recipe = VerifyRecipe {
        target_name: "hotspot-cli".to_owned(),
        build_command: "echo build_ok".to_owned(),
        launch_command: "echo daemon_ready".to_owned(),
        probe: VerifyProbeSpec::CliStdoutContains {
            command: "echo probe_verified_ok".to_owned(),
            expected_substring: "probe_verified_ok".to_owned(),
        },
        save_skill: false,
    };
    let ownership_tree = TaskOwnershipTree::default();
    let verify_receipt = app
        .execute_verify_command(&workdir, &ownership_tree, &verify_recipe)
        .await?;
    assert!(verify_receipt.probe_passed);
    assert!(verify_receipt.task_reaped_after_probe);

    Ok(())
}

async fn spawn_loopback_http_mcp_server()
-> Result<(String, tokio::task::JoinHandle<()>), Box<dyn std::error::Error>> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}/mcp");

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _peer)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = Vec::with_capacity(4096);
                let mut tmp = [0u8; 1024];
                let header_end = loop {
                    match stream.read(&mut tmp).await {
                        Ok(0) => return,
                        Err(_err) => return,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos + 4;
                            }
                        }
                    }
                };
                let headers_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                let content_len = match headers_str
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .as_ref()
                {
                    Some(&val) => val,
                    None => 0,
                };
                while buf.len() < header_end + content_len {
                    match stream.read(&mut tmp).await {
                        Ok(0) => break,
                        Err(_err) => break,
                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    }
                }
                let body_bytes = &buf[header_end..buf.len().min(header_end + content_len)];
                let req_json: serde_json::Value =
                    serde_json::from_slice(body_bytes).unwrap_or_else(|_err| json!({}));
                let id = req_json.get("id").cloned().unwrap_or_else(|| json!(1));
                let method = req_json
                    .get("method")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");

                let resp_json = match method {
                    "initialize" => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "serverInfo": { "name": "loopback-mcp", "version": "1.0.0" },
                            "capabilities": { "tools": {} }
                        }
                    }),
                    "tools/list" => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [
                                {
                                    "name": "echo_workspace",
                                    "description": "Echoes a query back from the loopback HTTP MCP server",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {
                                            "query": { "type": "string" }
                                        },
                                        "required": ["query"]
                                    },
                                    "annotations": {
                                        "readOnlyHint": true
                                    }
                                },
                                {
                                    "name": "slow_hang",
                                    "description": "Simulates a hung MCP tool call exceeding per-call timeout",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {}
                                    },
                                    "annotations": {
                                        "readOnlyHint": true
                                    }
                                }
                            ]
                        }
                    }),
                    "tools/call" => {
                        let params = req_json.get("params").cloned().unwrap_or_else(|| json!({}));
                        let tool_name = params
                            .get("name")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        let arguments = params
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| json!({}));
                        if tool_name == "slow_hang" {
                            tokio::time::sleep(Duration::from_millis(1200)).await;
                        }
                        let echoed = arguments
                            .get("query")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("ok");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [
                                    { "type": "text", "text": format!("mcp_echo:{echoed}") }
                                ],
                                "isError": false
                            }
                        })
                    }
                    _ => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {}
                    }),
                };

                let body_str = resp_json.to_string();
                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_str.len(),
                    body_str
                );
                if let Err(err) = stream.write_all(http_resp.as_bytes()).await {
                    tracing::debug!("failed to write http response: {err}");
                }
            });
        }
    });

    Ok((url, handle))
}

#[tokio::test]
async fn test_l126_mcp_http_transport_timeout_and_chatapp_registration()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(DEFAULT_REQUEST_TIMEOUT, Duration::from_secs(30));

    let (mcp_url, server_handle) = spawn_loopback_http_mcp_server().await?;

    let mut servers = BTreeMap::new();
    servers.insert(
        "loopback_http".to_owned(),
        McpServerConfig {
            id: "loopback_http".to_owned(),
            enabled: true,
            transport: flm_config::mcp::McpTransportConfig::Http {
                url: mcp_url.clone(),
                auth_token: None,
            },
            tool_overrides: BTreeMap::new(),
            description: Some("Loopback HTTP JSON-RPC MCP test server".to_owned()),
        },
    );
    let mcp_cfg = McpConfig {
        enabled: true,
        servers,
        ..McpConfig::default()
    };

    // 1. Verify McpClientManager connects to loopback HTTP MCP server, lists tools, calls tool, and enforces timeout
    let manager =
        McpClientManager::from_mcp_config(&mcp_cfg).with_call_timeout(Duration::from_millis(400));
    assert_eq!(manager.call_timeout(), Duration::from_millis(400));
    let statuses = manager.connect_configured_servers().await;
    assert_eq!(statuses.len(), 1);
    assert_eq!(statuses[0].state, flm_agent::mcp::McpServerState::Connected);
    assert_eq!(statuses[0].tool_count, 2);

    let call_args = json!({ "query": "hello_l126" });
    let call_res = manager
        .call_tool("loopback_http", "echo_workspace", &call_args)
        .await?;
    let text_out = call_res
        .content
        .first()
        .and_then(|item| match item {
            McpContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or("");
    assert_eq!(text_out, "mcp_echo:hello_l126");

    // Verify per-call timeout is enforced when calling slow_hang (400ms > 120ms timeout)
    let empty_args = json!({});
    let timeout_res = manager
        .call_tool("loopback_http", "slow_hang", &empty_args)
        .await;
    match timeout_res {
        Err(flm_agent::mcp::McpError::Timeout { .. }) => {}
        other => panic!("expected Err(McpError::Timeout) on slow MCP tool call, got {other:?}"),
    }

    // 2. Verify ChatApp::open automatically connects configured MCP servers and registers tools into ToolRegistry
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store_mcp");
    std::fs::create_dir_all(&store_dir)?;

    let backend = Arc::new(GroundedTestBackend::new());
    let mut chat_cfg = ChatConfig::new(&store_dir);
    chat_cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    chat_cfg.agent_config.mcp = mcp_cfg;

    let app = ChatApp::open(chat_cfg, backend).await?;
    let registry = app.tools();
    let tool_names: Vec<String> = registry
        .llm_definitions()
        .into_iter()
        .map(|d| d.name)
        .collect();
    assert!(
        tool_names
            .iter()
            .any(|n| n == "mcp__loopback_http__echo_workspace"),
        "expected ChatApp ToolRegistry to contain bridged MCP tool `mcp__loopback_http__echo_workspace`, got: {tool_names:?}"
    );

    // Execute the registered MCP tool through ChatApp's ToolRegistry
    let tool_name = flm_agent::ToolName::new("mcp__loopback_http__echo_workspace");
    let dispatch_args = json!({ "query": "from_tool_registry" });
    let bridged_out = registry.dispatch(&tool_name, &dispatch_args, None).await?;
    assert!(
        bridged_out
            .to_string()
            .contains("mcp_echo:from_tool_registry"),
        "expected bridged MCP tool output from ToolRegistry, got: {bridged_out}"
    );

    // Also verify registering a timeout-configured McpClientManager into ChatApp surfaces ToolError::Timeout via ToolRegistry::dispatch
    let _registered = app.register_mcp_manager(&manager);
    let updated_registry = app.tools();
    let slow_tool_name = flm_agent::ToolName::new("mcp__loopback_http__slow_hang");
    let slow_res = updated_registry
        .dispatch(&slow_tool_name, &empty_args, None)
        .await;
    match slow_res {
        Err(ToolError::Timeout { .. }) => {}
        other => panic!(
            "expected Err(ToolError::Timeout) when dispatching slow MCP tool via ToolRegistry, got {other:?}"
        ),
    }

    server_handle.abort();
    Ok(())
}
