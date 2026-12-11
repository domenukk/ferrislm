// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R1-B Adversarial Remediation Gate R Suite (`flm-agent`: `[P0-2]`, `[P1-2]`, `[P1-3]`,
//! `[P1-4]`, `[P1-5]`, `[P1-6]`, `[P1-7]`, `[P2-1]`, `[P2-3]`).

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    AgentBudgets, AgentLoop, BackendCaps, ContentPart, ExecutionPath, FinishReason, GenerateFuture,
    GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, Permission, Policy, Role,
    TokenCount, ToolCallId, ToolName, ToolRegistry, ToolSpec,
    agent_loop::{ProviderSchemaTarget, sanitize_schema_for_provider},
    backend::{GenerationHandle, NextEventFuture, TokenEvent},
    mcp::{McpServerAdapter, ReverseMcpTunnelClient, ReverseMcpTunnelHub},
    sandbox::SharedWorkspaceContext,
    sdk::{
        Agent, CapabilitiesConfig, Content, ContentPrimitive, Image, ModelSpec, RemoteModelSpec,
        RemoteProtocol, SdkRemoteBackend, ThinkingLevel,
        remote_backend::compute_upload_and_ttft_timeout_ms,
        remote_wire::{
            build_remote_request_payload, is_gemini_thinking_capable_slug,
            is_openai_reasoning_model_slug, parse_text_media_segments_with_resolver,
            strip_xml_tool_call_blocks,
        },
    },
    task::{MemTaskStore, TaskCheckpoint, TaskKind, TaskRecord, TaskStore},
    tool::FunctionTool,
    types::{
        AnthropicReasoningBlock, GeminiCallThoughtSignature, ProviderReasoningMeta, TaskId, TurnId,
        extract_explicit_tool_call_ids, resolve_message_provider_meta,
    },
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
};

fn build_echo_registry(workspace_dir: &std::path::Path) -> Result<ToolRegistry, String> {
    let mut registry = ToolRegistry::new(Policy::permissive());
    let ws_ctx = flm_agent::WorkspaceContext::new(workspace_dir).map_err(|e| e.to_string())?;
    registry.set_workspace_context(SharedWorkspaceContext::new(ws_ctx));
    let spec = ToolSpec::new(
        ToolName::new("echo_probe"),
        "Echoes back a string tag for verification.",
        json!({
            "type": "object",
            "properties": {
                "tag": { "type": "string" }
            },
            "required": ["tag"]
        }),
    );
    registry
        .register(FunctionTool::new(spec, Permission::Pure, |args| {
            let tag = args.get("tag").and_then(Value::as_str).unwrap_or("missing");
            Ok(json!(format!("echoed:{tag}")))
        }))
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

#[test]
fn gate_r_p0_2_sanitize_schema_preserves_boolean_keywords_stops_cycles_and_handles_gemini_maps() {
    let raw = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "$defs": {
            "CyclicNode": {
                "type": "object",
                "properties": {
                    "label": { "type": "string", "nullable": true },
                    "left": { "$ref": "#/$defs/CyclicNode" },
                    "right": { "$ref": "#/$defs/CyclicNode" },
                    "mid_a": { "$ref": "#/$defs/CyclicNode" },
                    "mid_b": { "$ref": "#/$defs/CyclicNode" }
                }
            }
        },
        "properties": {
            "tags": {
                "type": "array",
                "uniqueItems": true,
                "items": { "type": "string" }
            },
            "threshold": {
                "type": "number",
                "exclusiveMinimum": true,
                "minimum": 0
            },
            "bool_schema_prop": true,
            "headers": {
                "type": "object",
                "description": "Arbitrary HTTP request headers",
                "additionalProperties": { "type": "string" }
            },
            "id_or_name": {
                "anyOf": [
                    { "type": "string" },
                    { "type": "integer" },
                    { "type": "null" }
                ]
            },
            "tree": { "$ref": "#/$defs/CyclicNode" }
        },
        "required": ["tags"]
    });

    // 1. OpenAI & Anthropic preserve boolean keyword attributes (`uniqueItems`, `additionalProperties`, `exclusiveMinimum`)
    let oai = sanitize_schema_for_provider(&raw, ProviderSchemaTarget::OpenAi);
    assert_eq!(oai["additionalProperties"], json!(false));
    assert_eq!(oai["properties"]["tags"]["uniqueItems"], json!(true));
    assert_eq!(
        oai["properties"]["threshold"]["exclusiveMinimum"],
        json!(true)
    );
    // While converting Draft 2020-12 boolean schema positions (`"bool_schema_prop": true`) to empty_parameters()
    assert_eq!(
        oai["properties"]["bool_schema_prop"],
        ToolSpec::empty_parameters()
    );
    assert_eq!(
        sanitize_schema_for_provider(&json!(true), ProviderSchemaTarget::OpenAi),
        ToolSpec::empty_parameters()
    );

    // 2. Self-referential 4-way branching `$ref` cycle terminates in O(1) at depth 1
    assert_eq!(
        oai["properties"]["tree"]["properties"]["left"],
        ToolSpec::empty_parameters()
    );
    assert_eq!(
        oai["properties"]["tree"]["properties"]["label"]["nullable"],
        json!(true)
    );

    // 3. Gemini strips `additionalProperties`, omits invalid empty `properties: {}` on nested map objects,
    //    preserves `"nullable": true`, and preserves multi-variant non-null `anyOf`
    let gem = sanitize_schema_for_provider(&raw, ProviderSchemaTarget::Gemini);
    assert!(gem.get("additionalProperties").is_none());
    let gem_headers = &gem["properties"]["headers"];
    assert_eq!(gem_headers["type"], json!("object"));
    assert!(
        gem_headers.get("properties").is_none(),
        "Gemini nested map object must omit empty 'properties: {{}}': {gem_headers}"
    );
    assert!(gem_headers.get("additionalProperties").is_none());
    let gem_union = &gem["properties"]["id_or_name"];
    assert_eq!(gem_union["nullable"], json!(true));
    let union_variants = gem_union["anyOf"].as_array().expect("Gemini anyOf array");
    assert_eq!(union_variants.len(), 2);
    assert_eq!(
        union_variants.first().and_then(|v| v.get("type")),
        Some(&json!("string"))
    );
    assert_eq!(
        union_variants.get(1).and_then(|v| v.get("type")),
        Some(&json!("integer"))
    );

    // 4. Deep non-cyclic leaf at depth 12 preserves its primitive type instead of truncating to object
    let mut deep = json!({ "type": "boolean", "nullable": true });
    for idx in 0..12 {
        deep = json!({
            "type": "object",
            "properties": {
                format!("lvl_{idx}"): deep
            }
        });
    }
    let clean_deep = sanitize_schema_for_provider(&deep, ProviderSchemaTarget::Gemini);
    let mut cursor = &clean_deep;
    for idx in (0..12).rev() {
        cursor = &cursor["properties"][format!("lvl_{idx}")];
    }
    assert_eq!(cursor["type"], json!("boolean"));
    assert_eq!(cursor["nullable"], json!(true));
}

#[derive(Debug)]
struct SignatureCheckingMockBackend {
    worker_tag: String,
    seen_step2_sig: Arc<Mutex<Option<String>>>,
    caps: BackendCaps,
}

struct StaticVecHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl std::fmt::Debug for StaticVecHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticVecHandle").finish_non_exhaustive()
    }
}

impl GenerationHandle for StaticVecHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }
    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for SignatureCheckingMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }
    fn model_id(&self) -> &'static str {
        "gemini-2.5-pro"
    }
    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let tag = self.worker_tag.clone();
        let seen_slot = Arc::clone(&self.seen_step2_sig);
        Box::pin(async move {
            let has_tool_result = req.messages.iter().any(|m| m.role == Role::Tool);
            if has_tool_result {
                let asst_msg = req
                    .messages
                    .iter()
                    .find(|m| m.role == Role::Assistant)
                    .ok_or_else(|| "step 2 must include step 1 assistant message".to_owned())?;
                let resolved = resolve_message_provider_meta(asst_msg)
                    .and_then(|m| m.gemini_thought_signature);
                *seen_slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = resolved;
                let mut evs = std::collections::VecDeque::new();
                evs.push_back(TokenEvent::Content(format!("done:{tag}")));
                evs.push_back(TokenEvent::Finish);
                let h: Box<dyn GenerationHandle> = Box::new(StaticVecHandle { events: evs });
                Ok(h)
            } else {
                let handoff = flm_agent::types::active_or_new_step_handoff_key();
                assert!(
                    !handoff.contains("anon|msg-inbox-wakeup"),
                    "handoff key must never use colliding 'anon|msg-inbox-wakeup|N': {handoff}"
                );
                let expected_sig = format!("sig_unique_{tag}");
                tokio::time::sleep(Duration::from_millis(5)).await;
                flm_agent::types::record_step_provider_meta(
                    &handoff,
                    ProviderReasoningMeta {
                        gemini_thought_signature: Some(expected_sig.clone()),
                        gemini_call_thought_signatures: vec![GeminiCallThoughtSignature {
                            call_id: None,
                            tool_name: "echo_probe".to_owned(),
                            call_index: 0,
                            thought_signature: format!("call_{expected_sig}"),
                        }],
                        ..ProviderReasoningMeta::default()
                    },
                );
                let mut evs = std::collections::VecDeque::new();
                evs.push_back(TokenEvent::Reasoning(format!("thinking-{tag}")));
                evs.push_back(TokenEvent::Content(format!(
                    "<tool_call>{{\"name\":\"echo_probe\",\"arguments\":{{\"tag\":\"{tag}\"}}}}</tool_call>"
                )));
                evs.push_back(TokenEvent::Finish);
                let h: Box<dyn GenerationHandle> = Box::new(StaticVecHandle { events: evs });
                Ok(h)
            }
        })
    }
}

#[tokio::test]
async fn gate_r_p1_2_concurrent_anonymous_wakeup_turns_zero_collision_and_durable_survival() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut join_set = tokio::task::JoinSet::new();

    for idx in 0..8usize {
        let ws = tmp.path().to_path_buf();
        join_set.spawn(async move {
            let tag = format!("worker_{idx}");
            let seen_sig = Arc::new(Mutex::new(None));
            let backend = SignatureCheckingMockBackend {
                worker_tag: tag.clone(),
                seen_step2_sig: Arc::clone(&seen_sig),
                caps: BackendCaps {
                    supports_reasoning: true,
                    supports_tools: true,
                    max_context_length: TokenCount::new(32_768),
                    execution_path: ExecutionPath::Remote,
                },
            };

            let store = MemTaskStore::new();
            let initial_user = Message::user("Wakeup check");
            let task_id = TaskId::new(format!("task_sig_{idx}"));
            let checkpoint = TaskCheckpoint::new_initial(
                initial_user.id.clone(),
                vec![initial_user.clone()],
                AgentBudgets::default(),
            );
            let mut task = TaskRecord::new(
                task_id.clone(),
                TaskKind::Generation {
                    turn: TurnId::new(format!("turn_sig_{idx}")),
                },
                checkpoint,
            );
            store.save_task(&task).await.expect("save initial task");

            // Exercise `run_durable` on even workers and `Anonymous` `run` on odd workers concurrently
            let outcome = if idx % 2 == 0 {
                let std_loop = AgentLoop::new(build_echo_registry(&ws).expect("echo registry"))
                    .with_thinking(true);
                std_loop
                    .run_durable(&backend, &mut task, &store, |_ev| {})
                    .await
                    .expect("run_durable ok")
            } else {
                let anon_loop = AgentLoop::new(build_echo_registry(&ws).expect("echo registry"))
                    .with_mode(flm_agent::SessionExecutionMode::Anonymous);
                anon_loop.run(&backend, vec![initial_user]).await
            };
            assert_eq!(outcome.finish_reason, FinishReason::Stop);
            let captured = seen_sig
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            assert_eq!(
                captured.as_deref(),
                Some(format!("sig_unique_{tag}").as_str()),
                "worker {tag} saw cross-contaminated or missing signature"
            );
            let step1_asst = outcome
                .messages
                .iter()
                .find(|m| m.role == Role::Assistant)
                .expect("assistant message");
            assert_eq!(
                step1_asst
                    .meta
                    .provider_reasoning_meta
                    .as_ref()
                    .and_then(|m| m.gemini_thought_signature.as_deref()),
                Some(format!("sig_unique_{tag}").as_str()),
                "MessageMeta.provider_reasoning_meta must persist directly on Message"
            );
            if idx % 2 == 0 {
                let loaded = store
                    .load_task(&task_id)
                    .await
                    .expect("load task")
                    .expect("task exists");
                let persisted_asst = loaded
                    .checkpoint
                    .messages
                    .iter()
                    .find(|m| m.role == Role::Assistant)
                    .expect("persisted assistant msg");
                assert_eq!(
                    persisted_asst
                        .meta
                        .provider_reasoning_meta
                        .as_ref()
                        .and_then(|m| m.gemini_thought_signature.as_deref()),
                    Some(format!("sig_unique_{tag}").as_str()),
                    "run_durable checkpoint must persist Message.meta.provider_reasoning_meta"
                );
            }
        });
    }

    while let Some(res) = join_set.join_next().await {
        res.expect("concurrent worker must not panic");
    }
}

async fn read_raw_http_json(stream: &mut tokio::net::TcpStream) -> Result<Value, String> {
    let mut reader = BufReader::new(stream);
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse::<usize>().map_err(|e| e.to_string())?;
        }
    }
    let mut body = vec![0u8; content_len];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&body).map_err(|e| e.to_string())
}

#[tokio::test]
async fn gate_r_p1_3_sdk_anthropic_exact_interleaving_order_and_thinking_payload() {
    let spec = RemoteModelSpec::anthropic("claude-sonnet-4-6")
        .with_api_key("sk-ant-test")
        .with_temperature(0.4)
        .with_thinking_level(ThinkingLevel::Medium);
    let mut req = GenerateRequest {
        messages: vec![Message::user("Solve puzzle")],
        enable_thinking: Some(true),
        temperature: 0.4,
        max_tokens: Some(TokenCount::new(2048)),
        ..GenerateRequest::default()
    };
    let (_url, _hdrs, body_str) =
        build_remote_request_payload(&spec, RemoteProtocol::AnthropicMessages, Some("k"), &req)
            .expect("build anthropic payload");
    let body_val: Value = serde_json::from_str(&body_str).expect("parse anthropic json");
    assert_eq!(body_val["thinking"]["type"], json!("enabled"));
    let budget = body_val["thinking"]["budget_tokens"]
        .as_u64()
        .expect("budget_tokens");
    assert!(budget >= 1024);
    assert!(
        body_val["max_tokens"].as_u64().expect("max_tokens") > budget,
        "max_tokens must exceed budget_tokens: {body_val}"
    );
    assert!(
        body_val.get("temperature").is_none(),
        "Anthropic extended thinking must omit non-1.0 temperature: {body_val}"
    );

    req.enable_thinking = Some(false);
    let (_, _, disabled_str) =
        build_remote_request_payload(&spec, RemoteProtocol::AnthropicMessages, Some("k"), &req)
            .expect("build disabled anthropic payload");
    let disabled_val: Value = serde_json::from_str(&disabled_str).expect("parse disabled json");
    assert!(disabled_val.get("thinking").is_none());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured_step2 = Arc::new(Mutex::new(None::<Value>));
    let cap_clone = Arc::clone(&captured_step2);

    tokio::spawn(async move {
        for turn_step in 0..2usize {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let parsed = read_raw_http_json(&mut sock).await.expect("http json");
            if turn_step == 1 {
                *cap_clone
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(parsed);
            }
            let sse = if turn_step == 0 {
                concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"redacted_first_0\"}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Mid thought 1.\"}}\n\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig_mid_1\"}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"redacted_third_2\"}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_interleaved\",\"name\":\"echo_probe\"}}\n\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":3,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"tag\\\":\\\"interleaved\\\"}\"}}\n\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
            } else {
                concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Interleaved replay verified!\"}}\n\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
            };
            sock.write_all(sse.as_bytes()).await.expect("write sse");
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let sdk_backend = SdkRemoteBackend::new(
        RemoteModelSpec::new(format!("http://{addr}/v1/messages"), "claude-sonnet-4-6")
            .with_protocol(RemoteProtocol::AnthropicMessages)
            .with_api_key("sk-ant-test"),
    );
    let agent_loop =
        AgentLoop::new(build_echo_registry(tmp.path()).expect("echo registry")).with_thinking(true);

    let outcome = agent_loop
        .run(&sdk_backend, vec![Message::user("Test interleaved order")])
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    let step2_json = captured_step2
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .expect("step 2 body captured");
    let asst_content = step2_json
        .pointer("/messages/1/content")
        .and_then(Value::as_array)
        .expect("assistant content blocks");
    let block_types: Vec<&str> = asst_content
        .iter()
        .filter_map(|b| b.get("type").and_then(Value::as_str))
        .collect();
    assert_eq!(
        block_types,
        vec![
            "redacted_thinking",
            "thinking",
            "redacted_thinking",
            "tool_use"
        ],
        "Anthropic blocks MUST replay in exact original content_block index order: {asst_content:?}"
    );
    assert_eq!(
        asst_content.first().and_then(|b| b.get("data")),
        Some(&json!("redacted_first_0"))
    );
    assert_eq!(
        asst_content.get(1).and_then(|b| b.get("signature")),
        Some(&json!("sig_mid_1"))
    );
    assert_eq!(
        asst_content.get(2).and_then(|b| b.get("data")),
        Some(&json!("redacted_third_2"))
    );
}

#[tokio::test]
async fn gate_r_p1_4_sdk_mid_stream_truncation_and_malformed_tool_args_never_execute_empty_object()
{
    let delete_executions = Arc::new(AtomicUsize::new(0));
    let exec_counter = Arc::clone(&delete_executions);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        for call_idx in 0..4usize {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let _req_json = read_raw_http_json(&mut sock).await.expect("http json");
            let sse = match call_idx {
                0 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_trunc\",\"function\":{\"name\":\"delete_item\",\"arguments\":\"\"}}]}}]}\n\n"
                ),
                1 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_bad_json\",\"function\":{\"name\":\"delete_item\",\"arguments\":\"{\\\"item_id\\\":\\\"prod\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                ),
                2 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_good\",\"function\":{\"name\":\"delete_item\",\"arguments\":\"{\\\"item_id\\\":\\\"safe-temp-item\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                ),
                _ => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Deleted safe-temp-item cleanly.\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                ),
            };
            if let Err(err) = sock.write_all(sse.as_bytes()).await {
                tracing::trace!(error = %err, "mock write closed");
            }
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let mut reg = ToolRegistry::new(Policy::permissive());
    let ws_ctx = flm_agent::WorkspaceContext::new(tmp.path()).expect("ws");
    reg.set_workspace_context(SharedWorkspaceContext::new(ws_ctx));
    let seen_args = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_args_clone = Arc::clone(&seen_args);
    reg.register(FunctionTool::new(
        ToolSpec::new(
            ToolName::new("delete_item"),
            "Deletes an item; empty object is catastrophic.",
            json!({
                "type": "object",
                "properties": {
                    "item_id": { "type": "string" }
                }
            }),
        ),
        Permission::Pure,
        move |args| {
            exec_counter.fetch_add(1, Ordering::SeqCst);
            seen_args_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(args.clone());
            Ok(json!("deleted"))
        },
    ))
    .expect("register delete_item");

    let backend = SdkRemoteBackend::new(
        RemoteModelSpec::openai_compatible(format!("http://{addr}/v1"), "gpt-4o")
            .with_protocol(RemoteProtocol::OpenAiCompatible),
    );
    let agent_loop = AgentLoop::new(reg);

    let eof_outcome = agent_loop
        .run(&backend, vec![Message::user("Clean up temp")])
        .await;
    assert!(
        matches!(eof_outcome.finish_reason, FinishReason::Error(ref msg) if msg.contains("prematurely")),
        "mid-stream EOF without [DONE] must error instead of flushing tool call: {:?}",
        eof_outcome.finish_reason
    );
    assert_eq!(
        delete_executions.load(Ordering::SeqCst),
        0,
        "delete_item MUST NEVER execute on mid-stream EOF truncation!"
    );

    let retry_outcome = agent_loop
        .run(&backend, vec![Message::user("Clean up temp retry")])
        .await;
    assert_eq!(retry_outcome.finish_reason, FinishReason::Stop);
    let recorded_invocations = seen_args
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded_invocations,
        vec![json!({ "item_id": "safe-temp-item" })],
        "truncated JSON arguments must NEVER be coerced to {{}} or half-repaired: {recorded_invocations:?}"
    );
}

#[test]
fn gate_r_p1_4_and_p1_5_slug_classifiers_and_p1_6_markdown_safe_tool_call_stripping() {
    assert!(is_gemini_thinking_capable_slug("gemini-2.5-pro"));
    assert!(is_gemini_thinking_capable_slug("models/gemini-2.5-flash"));
    assert!(is_gemini_thinking_capable_slug("gemini-3-pro-preview"));
    assert!(is_gemini_thinking_capable_slug(
        "gemini-2.0-flash-thinking-exp"
    ));
    assert!(!is_gemini_thinking_capable_slug("gemini-2.0-flash"));
    assert!(!is_gemini_thinking_capable_slug("gemini-1.5-pro"));
    assert!(!is_gemini_thinking_capable_slug("gemma-3-27b-it"));
    assert!(!is_gemini_thinking_capable_slug("custom-unknown-model"));

    assert!(is_openai_reasoning_model_slug("o3-mini"));
    assert!(is_openai_reasoning_model_slug("openai/o3:high"));
    assert!(is_openai_reasoning_model_slug("OpenAI/gpt-5:online"));
    assert!(is_openai_reasoning_model_slug("openai/o4-mini:medium"));
    assert!(!is_openai_reasoning_model_slug("openbmb/o1-coder"));
    assert!(!is_openai_reasoning_model_slug("qwen/o1-preview-clone"));
    assert!(!is_openai_reasoning_model_slug("gpt-4o"));
    assert!(!is_openai_reasoning_model_slug("openai/gpt-4o:online"));

    let assistant_prose = concat!(
        "Inline example: `<tool_call>{\"id\":\"fake_inline\",\"name\":\"rm\",\"arguments\":{}}</tool_call>`.\n",
        "```xml\n<tool_call>{\"id\":\"fake_fenced\",\"name\":\"rm\",\"arguments\":{}}</tool_call>\n```\n",
        "~~~json\n<tool_call>{\"id\":\"fake_tilde\",\"name\":\"rm\",\"arguments\":{}}</tool_call>\n~~~\n",
        "Prose mention of <tool_call> tag without JSON brace keeps all following text.\n",
        "<tool_call>{\"id\":\"call_real_99\",\"name\":\"echo_probe\",\"arguments\":{\"tag\":\"ok\"}}</tool_call>\n",
        "Trailing unclosed <tool_call>{\"id\":\"unclosed\" keeps the rest of this sentence!"
    );

    let extracted_ids = extract_explicit_tool_call_ids(assistant_prose);
    assert_eq!(
        extracted_ids,
        vec![Some(ToolCallId::new("call_real_99"))],
        "must ignore inline backticks, fenced code blocks, and unclosed tags"
    );

    let stripped = strip_xml_tool_call_blocks(assistant_prose);
    assert!(
        stripped.contains("fake_inline")
            && stripped.contains("fake_fenced")
            && stripped.contains("fake_tilde"),
        "code spans must remain intact: {stripped}"
    );
    assert!(
        !stripped.contains("call_real_99"),
        "real <tool_call> block must be stripped: {stripped}"
    );
    assert!(
        stripped.contains("Prose mention of <tool_call> tag without JSON brace")
            && stripped.contains("keeps the rest of this sentence!"),
        "prose after non-JSON or unclosed <tool_call> must never be truncated: {stripped}"
    );

    let img = Image::from_bytes(b"\x89PNG\r\n\x1a\ntest", "image/png");
    let sha_hex = flm_tokenizer::MediaRef::from_bytes(b"\x89PNG\r\n\x1a\ntest").to_hex();
    let bracket_prompt =
        format!("Inspect [Image: diagram [final].png (image/png, sha256={sha_hex})] carefully");
    let (segments, has_media) = parse_text_media_segments_with_resolver(&bracket_prompt, None);
    assert!(has_media, "bracketed filename marker must resolve media");
    assert_eq!(segments.len(), 3);
    match segments.get(1) {
        Some(flm_agent::sdk::remote_wire::ParsedMediaSegment::Media {
            filename,
            mime_type,
            base64_data,
            ..
        }) => {
            assert_eq!(filename.as_deref(), Some("diagram [final].png"));
            assert_eq!(mime_type, "image/png");
            assert_eq!(base64_data.as_ref(), img.to_base64());
        }
        other => panic!("expected Media segment, got {other:?}"),
    }

    let base_ms = compute_upload_and_ttft_timeout_ms(1024);
    let large_24mb_ms = compute_upload_and_ttft_timeout_ms(24 * 1024 * 1024);
    assert_eq!(base_ms, 180_000);
    assert!(
        large_24mb_ms > 3_000_000,
        "24 MiB upload timeout must scale with payload bytes, got {large_24mb_ms} ms"
    );
    let _keep = Content::from(vec![ContentPrimitive::Image(img)]);
}

#[tokio::test]
async fn gate_r_p2_1_reverse_tunnel_fast_shutdown_when_hub_stalls_and_immediate_reader_drop() {
    let hub = ReverseMcpTunnelHub::new();
    hub.set_expected_auth_token(Some("secret-r1b-tok".to_owned()));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let active_sse_sockets = Arc::new(AtomicUsize::new(0));
    let active_sse_clone = Arc::clone(&active_sse_sockets);
    let hub_clone = Arc::clone(&hub);

    let srv = tokio::spawn(async move {
        let mut conn_num = 0usize;
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            conn_num += 1;
            let hub_ref = Arc::clone(&hub_clone);
            let sse_cnt = Arc::clone(&active_sse_clone);
            tokio::spawn(async move {
                if conn_num >= 3 {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    return;
                }
                let mut reader = BufReader::new(&mut sock);
                let mut req_line = String::new();
                reader.read_line(&mut req_line).await.expect("req line");
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    let n = reader.read_line(&mut h).await.expect("hdr");
                    if n == 0 || h == "\r\n" || h == "\n" {
                        break;
                    }
                    if let Some((k, v)) = h.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().expect("valid content-length");
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut body).await.expect("body");
                }
                if req_line.contains("/v1/flm/mesh/register") {
                    let reg_req: flm_agent::mcp::MeshTunnelRegisterRequest =
                        serde_json::from_slice(&body).expect("reg req");
                    let reg_resp = hub_ref.register_node(reg_req).expect("reg ok");
                    let resp_json = serde_json::to_string(&reg_resp).expect("json");
                    let wire = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{resp_json}",
                        resp_json.len(),
                    );
                    sock.write_all(wire.as_bytes()).await.expect("write reg");
                } else {
                    sse_cnt.fetch_add(1, Ordering::SeqCst);
                    sock.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n: keepalive\n\n",
                    )
                    .await
                    .expect("write tunnel head");
                    drop(sock);
                    sse_cnt.fetch_sub(1, Ordering::SeqCst);
                }
            });
        }
    });

    let adapter = Arc::new(McpServerAdapter::new(ToolRegistry::new(
        Policy::permissive(),
    )));
    let client = ReverseMcpTunnelClient::new("pixel_r1b", format!("http://{addr}"), adapter)
        .expect("client")
        .with_auth_token("secret-r1b-tok")
        .with_idle_read_timeout(Duration::from_secs(2));

    let session = client.connect().await.expect("initial connect");
    tokio::time::sleep(Duration::from_millis(320)).await;

    let shutdown_start = Instant::now();
    session.shutdown().await;
    let shutdown_elapsed = shutdown_start.elapsed();
    assert!(
        shutdown_elapsed < Duration::from_millis(500),
        "ReverseMcpTunnelSession::shutdown() must abort stalled reconnect in < 500ms, took {shutdown_elapsed:?}"
    );
    let _unused_agent = BTreeMap::<String, String>::new();
    let _unused_sdk = Agent::builder();
    let _unused_caps = CapabilitiesConfig::custom_tools_only();
    let _unused_spec = ModelSpec::openai("gpt-4o");
    let _unused_block = AnthropicReasoningBlock::RedactedThinking {
        data: "ok".to_owned(),
    };
    let _unused_id = MessageId::new("m1");
    let _unused_meta = MessageMeta::default();
    let _unused_part = ContentPart::Text(String::new());
    srv.abort();
}

#[test]
fn gate_r_r1c_f2_f3_f5_utf8_xml_scan_schema_fallbacks_nullable_anyof_and_gemini_thinking() {
    // R1B-F2: Multi-byte UTF-8 (`🔍`, curly `’`, `—`, CJK) before `<tool_call>` must never abort scan
    let utf8_prose = concat!(
        "🔍 Let\u{2019}s inspect \u{2014} \u{4e2d}\u{6587} ",
        "<tool_call>{\"id\":\"call_utf8_ok\",\"name\":\"echo_probe\",\"arguments\":{\"tag\":\"u\"}}</tool_call>",
        " \u{2705} done!"
    );
    assert_eq!(
        extract_explicit_tool_call_ids(utf8_prose),
        vec![Some(ToolCallId::new("call_utf8_ok"))],
        "multi-byte UTF-8 chars before <tool_call> must not abort ID scan"
    );
    let stripped_utf8 = strip_xml_tool_call_blocks(utf8_prose);
    assert!(
        !stripped_utf8.contains("<tool_call>") && stripped_utf8.contains("\u{4e2d}\u{6587}"),
        "multi-byte UTF-8 prose must strip <tool_call> while preserving text: {stripped_utf8}"
    );

    // R1B-F3(a): Gemini nested fallback subschemas (cyclic $ref, unresolved $ref, bool schema, max depth)
    // must NEVER emit nested empty `"properties": {}`
    let mut over_max_depth = json!({ "type": "string" });
    for idx in 0..35usize {
        over_max_depth = json!({
            "type": "object",
            "properties": { format!("d{idx}"): over_max_depth }
        });
    }
    let fallback_schema = json!({
        "type": "object",
        "$defs": {
            "Loop": {
                "type": "object",
                "properties": { "self_ref": { "$ref": "#/$defs/Loop" } }
            }
        },
        "properties": {
            "cyc": { "$ref": "#/$defs/Loop" },
            "dangling": { "$ref": "#/$defs/DoesNotExist" },
            "flag_schema": true,
            "deep": over_max_depth,
            "nullable_str": {
                "anyOf": [{ "type": "string" }, { "type": "null" }]
            },
            "single_allof": {
                "allOf": [{ "type": "integer" }]
            }
        }
    });
    let gem_fb = sanitize_schema_for_provider(&fallback_schema, ProviderSchemaTarget::Gemini);
    assert!(
        gem_fb["properties"]["cyc"]["properties"]["self_ref"]
            .get("properties")
            .is_none(),
        "cyclic $ref fallback on Gemini must omit empty properties: {}",
        gem_fb["properties"]["cyc"]["properties"]["self_ref"]
    );
    assert!(
        gem_fb["properties"]["dangling"].get("properties").is_none(),
        "unresolved $ref fallback on Gemini must omit empty properties: {}",
        gem_fb["properties"]["dangling"]
    );
    assert!(
        gem_fb["properties"]["flag_schema"]
            .get("properties")
            .is_none(),
        "boolean subschema fallback on Gemini must omit empty properties: {}",
        gem_fb["properties"]["flag_schema"]
    );
    let gem_fb_str = gem_fb.to_string();
    assert!(
        !gem_fb_str.contains("\"properties\":{}"),
        "Gemini schema with non-empty root must contain zero nested empty properties:{{}}: {gem_fb_str}"
    );

    // R1B-F3(b): OpenAi & Anthropic preserve nullable `anyOf: [T, {"type": "null"}]`, Gemini flattens, allOf flattens
    for target in [
        ProviderSchemaTarget::OpenAi,
        ProviderSchemaTarget::Anthropic,
    ] {
        let san = sanitize_schema_for_provider(&fallback_schema, target);
        let variants = san["properties"]["nullable_str"]["anyOf"]
            .as_array()
            .expect("OpenAi/Anthropic must preserve nullable anyOf array");
        assert_eq!(variants.len(), 2);
        assert_eq!(san["properties"]["single_allof"]["type"], json!("integer"));
    }
    assert_eq!(
        gem_fb["properties"]["nullable_str"]["type"],
        json!("string")
    );
    assert_eq!(
        gem_fb["properties"]["nullable_str"]["nullable"],
        json!(true)
    );
    assert_eq!(
        gem_fb["properties"]["single_allof"]["type"],
        json!("integer")
    );

    // R1B-F5: Gemini `thinkingConfig` gated on `is_gemini_thinking_capable_slug` AND honors `req.enable_thinking`
    for non_capable in ["gemini-2.0-flash", "gemini-1.5-pro", "gemma-3-27b-it"] {
        let spec = RemoteModelSpec::new(
            "https://generativelanguage.googleapis.com/v1beta",
            non_capable,
        )
        .with_protocol(RemoteProtocol::GeminiNative)
        .with_thinking_level(ThinkingLevel::High);
        for flag in [None, Some(true), Some(false)] {
            let req = GenerateRequest {
                messages: vec![Message::user("hi")],
                enable_thinking: flag,
                ..GenerateRequest::default()
            };
            let (_, _, body) =
                build_remote_request_payload(&spec, RemoteProtocol::GeminiNative, Some("k"), &req)
                    .expect("payload");
            let v: Value = serde_json::from_str(&body).expect("json");
            assert!(
                v["generationConfig"].get("thinkingConfig").is_none(),
                "{non_capable} (enable_thinking={flag:?}) must never emit thinkingConfig: {v}"
            );
        }
    }

    let flash_no_level = RemoteModelSpec::new(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash",
    )
    .with_protocol(RemoteProtocol::GeminiNative);
    let (_, _, flash_on_str) = build_remote_request_payload(
        &flash_no_level,
        RemoteProtocol::GeminiNative,
        Some("k"),
        &GenerateRequest {
            messages: vec![Message::user("think")],
            enable_thinking: Some(true),
            ..GenerateRequest::default()
        },
    )
    .expect("flash Some(true)");
    let flash_on: Value = serde_json::from_str(&flash_on_str).expect("json");
    assert_eq!(
        flash_on["generationConfig"]["thinkingConfig"]["includeThoughts"],
        json!(true)
    );
    assert!(
        flash_on["generationConfig"]["thinkingConfig"]["thinkingBudget"]
            .as_i64()
            .expect("budget")
            > 0
    );

    let flash_with_level = flash_no_level.with_thinking_level(ThinkingLevel::Medium);
    let (_, _, flash_off_str) = build_remote_request_payload(
        &flash_with_level,
        RemoteProtocol::GeminiNative,
        Some("k"),
        &GenerateRequest {
            messages: vec![Message::user("fast")],
            enable_thinking: Some(false),
            ..GenerateRequest::default()
        },
    )
    .expect("flash Some(false)");
    let flash_off: Value = serde_json::from_str(&flash_off_str).expect("json");
    assert_eq!(
        flash_off["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        json!(0)
    );

    for mandatory_slug in ["gemini-2.5-pro", "gemini-3-pro-preview"] {
        let pro_spec = RemoteModelSpec::new(
            "https://generativelanguage.googleapis.com/v1beta",
            mandatory_slug,
        )
        .with_protocol(RemoteProtocol::GeminiNative)
        .with_thinking_level(ThinkingLevel::High);
        let (_, _, pro_off_str) = build_remote_request_payload(
            &pro_spec,
            RemoteProtocol::GeminiNative,
            Some("k"),
            &GenerateRequest {
                messages: vec![Message::user("fast")],
                enable_thinking: Some(false),
                ..GenerateRequest::default()
            },
        )
        .expect("mandatory Some(false)");
        let pro_off: Value = serde_json::from_str(&pro_off_str).expect("json");
        assert!(
            pro_off["generationConfig"].get("thinkingConfig").is_none(),
            "{mandatory_slug} with enable_thinking=Some(false) must omit thinkingBudget:0: {pro_off}"
        );
    }
}

#[tokio::test]
async fn gate_r_r1c_f4_sdk_max_tokens_cutoff_never_executes_empty_tool_call() {
    use flm_agent::sdk::remote_wire::{
        AccumulatedToolCall, SdkStreamMetadataTracker, emit_events_from_data_line_tracked,
        flush_accumulated_tool_calls,
    };

    for (proto, frames) in [
        (
            RemoteProtocol::OpenAiCompatible,
            vec![
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_oai","function":{"name":"delete_item","arguments":""}}]},"finish_reason":"length"}]}"#,
                "[DONE]",
            ],
        ),
        (
            RemoteProtocol::AnthropicMessages,
            vec![
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_cut","name":"delete_item","input":{}}}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        ),
        (
            RemoteProtocol::GeminiNative,
            vec![
                r#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"delete_item"}}]},"finishReason":"MAX_TOKENS"}]}"#,
            ],
        ),
    ] {
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut pending: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();
        let mut tracker = SdkStreamMetadataTracker::default();
        for frame in frames {
            emit_events_from_data_line_tracked(proto, frame, &mut pending, &mut tracker, &tx)
                .await
                .expect("valid frame");
        }
        assert!(tracker.truncated_by_max_tokens());
        flush_accumulated_tool_calls(&mut pending, &tx).await;
        tracker.reset_for_new_stream();
        assert!(!tracker.truncated_by_max_tokens());
        drop(tx);
        let mut combined = String::new();
        while let Some(ev) = rx.recv().await {
            if let TokenEvent::Content(c) = ev {
                combined.push_str(&c);
            }
        }
        assert!(
            combined.contains("<<<UNPARSEABLE_SSE_ARGS>>>"),
            "{proto:?} max_tokens cutoff must flag buffered tool call malformed instead of {{}}: {combined}"
        );
    }
}
