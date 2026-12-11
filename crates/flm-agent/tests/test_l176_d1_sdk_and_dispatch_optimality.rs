// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L176.D.1`:
//! 1. `flm-agent` SDK `<module>/mod.rs` modularization (`models`, `config`, `agent`), `AgentBuilder`
//!    in-place `ModelSpec` mutation without rebuilding, and `turn_runner` single-pass vs `Stop`-hook execution.
//! 2. Stack-only `BoundedByteCountWriter` exact `limit` vs `limit + 1` short-circuiting in
//!    `ToolRegistry::check_serialized_byte_limit`, `validate_and_check_size`, and `check_result_size`.
//! 3. Borrowed `ToolsCallParamsRef` / `JsonRpcRequestRef` serialization and `JsonRpcClient` reusable
//!    reader line buffer over `tokio::io::duplex`.

use std::{
    error::Error as StdError,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, Policy, TokenCount, TokenEvent, Tool, ToolError,
    ToolFuture, ToolName, ToolRegistry, ToolSpec,
    mcp::{
        McpTrafficLog,
        transport::{
            framing::JsonRpcClient,
            jsonrpc::{
                InitializeResult, JSONRPC_VERSION, JsonRpcId, JsonRpcRequestRef, JsonRpcResponse,
                MCP_PROTOCOL_VERSION, METHOD_INITIALIZE, METHOD_INITIALIZED, METHOD_TOOLS_CALL,
                McpContent, ServerCapabilities, ToolsCallParamsRef, ToolsCallResult,
            },
        },
    },
    sdk::{
        Agent, AgyBridge, BuiltinTools, Hooks, ModelSpec, RemoteModelSpec, StopDecision,
        StopHookResult, ThinkingLevel,
        config::{CapabilitiesConfig, CapabilityPreset, RunCommandConfig, SandboxMode},
        handle::DEFAULT_SDK_STREAM_CHANNEL_BUFFER,
        models::ModelTransport,
    },
    tool::{TOOL_ARGS_MAX_BYTES, TOOL_RESULT_MAX_BYTES},
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const TEST_ENDPOINT_INITIAL: &str = "http://127.0.0.1:18080/v1";
const TEST_ENDPOINT_UPDATED: &str = "http://127.0.0.1:19090/v1";
const TEST_MODEL_ID: &str = "qwen3.5-4b-sdk-opt";
const TEST_HEADER_KEY: &str = "x-request-scope";
const TEST_HEADER_VAL: &str = "l176-d1-in-place";
const TEST_API_KEY: &str = "sk-l176-d1-test";
const TEST_ECHO_TOOL_NAME: &str = "echo_sized_payload";

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
struct EchoSizedArgs {
    payload: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    emit_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delay_ms: Option<u64>,
}

#[derive(Debug)]
struct EchoSizedTool {
    spec: ToolSpec,
}

impl EchoSizedTool {
    fn new() -> Self {
        let name = ToolName::new(TEST_ECHO_TOOL_NAME);
        Self {
            spec: ToolSpec::from_schema::<EchoSizedArgs>(name, "Echo bounded payload."),
        }
    }
}

impl Tool for EchoSizedTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let tool_name = self.name().clone();
        Box::pin(async move {
            let parsed: EchoSizedArgs =
                serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                    name: tool_name,
                    reason: err.to_string(),
                })?;
            if let Some(delay) = parsed.delay_ms.filter(|&ms| ms > 0) {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            if let Some(target_len) = parsed.emit_bytes {
                // JSON string serialization adds 2 quote bytes around ASCII characters.
                let inner_len = target_len.saturating_sub(2);
                return Ok(serde_json::Value::String("r".repeat(inner_len)));
            }
            Ok(serde_json::Value::String(format!(
                "ok:{}",
                parsed.payload.len()
            )))
        })
    }
}

#[derive(Debug)]
struct StaticReplyHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for StaticReplyHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct CountingMockBackend {
    caps: BackendCaps,
    calls: Arc<AtomicUsize>,
    replies: Mutex<Vec<String>>,
}

impl CountingMockBackend {
    fn new(replies: Vec<&str>) -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let backend = Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
            calls: Arc::clone(&calls),
            replies: Mutex::new(replies.into_iter().map(str::to_owned).collect()),
        };
        (backend, calls)
    }
}

impl InferenceBackend for CountingMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        TEST_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let text = {
            let guard = self
                .replies
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(idx)
                .cloned()
                .unwrap_or_else(|| "fallback".to_owned())
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StaticReplyHandle {
                events: vec![TokenEvent::Content(text), TokenEvent::Finish].into_iter(),
            });
            Ok(handle)
        })
    }
}

#[test]
fn agent_builder_mutates_model_spec_in_place_and_exposes_modular_presets() {
    let remote = RemoteModelSpec::new(TEST_ENDPOINT_INITIAL, TEST_MODEL_ID)
        .with_header(TEST_HEADER_KEY, TEST_HEADER_VAL);
    let builder = Agent::builder().remote_model_spec(remote);

    let (orig_model_ptr, orig_header_ptr) = match builder.configured_model_spec() {
        Some(spec) => {
            assert_eq!(spec.transport(), ModelTransport::RemoteHttp);
            match spec {
                ModelSpec::Remote(r) => (
                    r.model_id.as_ptr(),
                    r.headers
                        .get(TEST_HEADER_KEY)
                        .map(String::as_str)
                        .map(str::as_ptr),
                ),
                other => panic!("expected Remote variant, got {other:?}"),
            }
        }
        None => panic!("expected configured_model_spec to be Some"),
    };

    let updated_builder = builder
        .endpoint(TEST_ENDPOINT_UPDATED)
        .api_key(TEST_API_KEY)
        .thinking_level(ThinkingLevel::High)
        .temperature(0.2)
        .max_output_tokens(2_048)
        .timeout(Duration::from_secs(45))
        .capabilities(
            CapabilitiesConfig::from_preset(CapabilityPreset::CustomToolsOnly)
                .with_sandbox_check_helper(),
        );

    match updated_builder.configured_model_spec() {
        Some(ModelSpec::Remote(r)) => {
            assert!(
                std::ptr::eq(r.model_id.as_ptr(), orig_model_ptr),
                "in-place mutation must preserve model_id allocation without cloning ModelSpec"
            );
            assert_eq!(
                r.headers
                    .get(TEST_HEADER_KEY)
                    .map(String::as_str)
                    .map(str::as_ptr),
                orig_header_ptr,
                "in-place mutation must preserve headers BTreeMap entries without cloning ModelSpec"
            );
            assert_eq!(r.endpoint_url, TEST_ENDPOINT_UPDATED);
            assert_eq!(r.api_key.as_deref(), Some(TEST_API_KEY));
            assert_eq!(r.generation.thinking_level, Some(ThinkingLevel::High));
            assert_eq!(r.generation.temperature, Some(0.2));
            assert_eq!(r.generation.max_output_tokens, Some(2_048));
            assert_eq!(r.connect_timeout_ms, 45_000);
            assert_eq!(r.idle_timeout_ms, 45_000);
        }
        other => panic!("expected Remote variant after in-place mutation, got {other:?}"),
    }
}

trait SandboxCheckHelperExt {
    fn with_sandbox_check_helper(self) -> Self;
}

impl SandboxCheckHelperExt for CapabilitiesConfig {
    fn with_sandbox_check_helper(mut self) -> Self {
        let run_cfg = RunCommandConfig::default().with_sandbox_mode(SandboxMode::Enabled);
        assert_eq!(run_cfg.sandbox_mode(), SandboxMode::Enabled);
        self.run_command_config = Some(run_cfg);
        self
    }
}

#[tokio::test]
async fn turn_runner_single_pass_and_stop_hook_continuation() -> Result<(), Box<dyn StdError>> {
    let (single_backend, single_calls) = CountingMockBackend::new(vec!["single-pass-reply"]);
    let single_agent = Agent::builder()
        .backend(Arc::new(single_backend))
        .capabilities(CapabilitiesConfig::from_preset(
            CapabilityPreset::CustomToolsOnly,
        ))
        .await?;
    let single_reply = single_agent.chat_text("hello single pass").await?;
    assert_eq!(single_reply, "single-pass-reply");
    assert_eq!(single_calls.load(Ordering::SeqCst), 1);
    single_agent.shutdown().await?;

    let (cont_backend, cont_calls) =
        CountingMockBackend::new(vec!["draft-pass-one", "refined-pass-two"]);
    let post_turn_hits = Arc::new(AtomicUsize::new(0));
    let post_turn_hits_cb = Arc::clone(&post_turn_hits);
    let hooks = Hooks::new()
        .with_post_turn("count_post_turn", move |_ctx| {
            post_turn_hits_cb.fetch_add(1, Ordering::SeqCst);
        })
        .with_stop("continue_once", |args| {
            if args.response_text.contains("draft-pass-one") {
                StopHookResult {
                    decision: StopDecision::Continue,
                    reason: "Provide refined pass.".to_owned(),
                }
            } else {
                StopHookResult {
                    decision: StopDecision::AllowStop,
                    reason: String::new(),
                }
            }
        });

    let cont_agent = Agent::builder()
        .backend(Arc::new(cont_backend))
        .capabilities(CapabilitiesConfig::from_preset(
            CapabilityPreset::CustomToolsOnly,
        ))
        .hooks(hooks)
        .await?;
    let cont_reply = cont_agent.chat_text("run two-pass turn").await?;
    assert_eq!(cont_reply, "refined-pass-two");
    assert_eq!(cont_calls.load(Ordering::SeqCst), 2);
    assert_eq!(post_turn_hits.load(Ordering::SeqCst), 2);
    cont_agent.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn bounded_byte_count_writer_enforces_exact_limit_and_limit_plus_one()
-> Result<(), Box<dyn StdError>> {
    // 1. Direct exact limit check on arbitrary limits (`limit` passes, `limit + 1` fails immediately).
    let exact_limit = 128usize;
    let exact_str = serde_json::Value::String("x".repeat(exact_limit - 2));
    assert_eq!(
        ToolRegistry::check_serialized_byte_limit(&exact_str, exact_limit),
        Ok(exact_limit)
    );
    let over_by_one = serde_json::Value::String("x".repeat(exact_limit - 1));
    assert_eq!(
        ToolRegistry::check_serialized_byte_limit(&over_by_one, exact_limit),
        Err(exact_limit + 1)
    );

    // 2. End-to-end `ToolRegistry::dispatch_authorized` args boundary (`TOOL_ARGS_MAX_BYTES` vs `+ 1`).
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry.register(EchoSizedTool::new())?;
    let tool_name = ToolName::new(TEST_ECHO_TOOL_NAME);

    // `{"payload":"..."}` overhead is `{"payload":""}` = 14 bytes.
    let prefix_overhead = r#"{"payload":""}"#.len();
    let max_payload_chars = TOOL_ARGS_MAX_BYTES - prefix_overhead;
    let exact_args = serde_json::to_value(EchoSizedArgs {
        payload: "a".repeat(max_payload_chars),
        emit_bytes: None,
        delay_ms: None,
    })?;
    assert_eq!(
        ToolRegistry::check_serialized_byte_limit(&exact_args, TOOL_ARGS_MAX_BYTES),
        Ok(TOOL_ARGS_MAX_BYTES)
    );
    let ok_out = registry
        .dispatch_authorized(&tool_name, &exact_args)
        .await?;
    assert_eq!(
        ok_out,
        serde_json::Value::String(format!("ok:{max_payload_chars}"))
    );

    let over_args = serde_json::to_value(EchoSizedArgs {
        payload: "a".repeat(max_payload_chars + 1),
        emit_bytes: None,
        delay_ms: None,
    })?;
    let args_err = registry
        .dispatch_authorized(&tool_name, &over_args)
        .await
        .expect_err("TOOL_ARGS_MAX_BYTES + 1 must fail with ToolError::TooLarge");
    assert!(
        matches!(args_err, ToolError::TooLarge { ref name, .. } if name == &tool_name),
        "expected ToolError::TooLarge on args limit + 1, got {args_err:?}"
    );

    // 3. End-to-end `ToolRegistry::dispatch_authorized` result boundary (`TOOL_RESULT_MAX_BYTES` vs `+ 1`).
    let exact_res_args = serde_json::to_value(EchoSizedArgs {
        payload: String::new(),
        emit_bytes: Some(TOOL_RESULT_MAX_BYTES),
        delay_ms: None,
    })?;
    let exact_res = registry
        .dispatch_authorized(&tool_name, &exact_res_args)
        .await?;
    assert_eq!(
        ToolRegistry::check_serialized_byte_limit(&exact_res, TOOL_RESULT_MAX_BYTES),
        Ok(TOOL_RESULT_MAX_BYTES)
    );

    let over_res_args = serde_json::to_value(EchoSizedArgs {
        payload: String::new(),
        emit_bytes: Some(TOOL_RESULT_MAX_BYTES + 1),
        delay_ms: None,
    })?;
    let res_err = registry
        .dispatch_authorized(&tool_name, &over_res_args)
        .await
        .expect_err("TOOL_RESULT_MAX_BYTES + 1 must fail with ToolError::TooLarge");
    assert!(
        matches!(res_err, ToolError::TooLarge { ref name, .. } if name == &tool_name),
        "expected ToolError::TooLarge on result limit + 1, got {res_err:?}"
    );
    Ok(())
}

#[tokio::test]
async fn borrowed_tools_call_params_ref_and_reusable_reader_line_buffer()
-> Result<(), Box<dyn StdError>> {
    let raw_args = serde_json::json!({
        "symbol": "parse_elf_headers",
        "max_results": 8
    });
    let id = JsonRpcId::Number(7);
    let params_ref = ToolsCallParamsRef::new("lookup_symbol", &raw_args);
    let req_ref = JsonRpcRequestRef::new(&id, METHOD_TOOLS_CALL, Some(&params_ref));
    let encoded = serde_json::to_string(&req_ref)?;
    let decoded: serde_json::Value = serde_json::from_str(&encoded)?;
    assert_eq!(
        decoded.get("jsonrpc").and_then(serde_json::Value::as_str),
        Some(JSONRPC_VERSION)
    );
    assert_eq!(
        decoded.get("method").and_then(serde_json::Value::as_str),
        Some(METHOD_TOOLS_CALL)
    );
    assert_eq!(
        decoded
            .get("params")
            .and_then(|p| p.get("name"))
            .and_then(serde_json::Value::as_str),
        Some("lookup_symbol")
    );
    assert_eq!(
        decoded.get("params").and_then(|p| p.get("arguments")),
        Some(&raw_args)
    );

    let (client_io, server_io) = tokio::io::duplex(16 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (server_read, mut server_write) = tokio::io::split(server_io);

    let server_task = tokio::spawn(async move {
        let mut reader = BufReader::new(server_read);
        let mut line = String::new();
        loop {
            let n = reader
                .read_line(&mut line)
                .await
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            let frame: serde_json::Value =
                serde_json::from_str(trimmed).map_err(|e| e.to_string())?;
            let method = frame
                .get("method")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if method == METHOD_INITIALIZED {
                line.clear();
                continue;
            }
            let id_val = frame
                .get("id")
                .cloned()
                .ok_or_else(|| "missing request id".to_owned())?;
            let req_id: JsonRpcId = serde_json::from_value(id_val).map_err(|e| e.to_string())?;
            let resp = match method {
                METHOD_INITIALIZE => {
                    let init = InitializeResult {
                        protocol_version: MCP_PROTOCOL_VERSION.to_owned(),
                        capabilities: ServerCapabilities::default(),
                        server_info: flm_agent::mcp::transport::jsonrpc::Implementation {
                            name: "mock-mcp".to_owned(),
                            version: "1.0.0".to_owned(),
                        },
                        instructions: None,
                    };
                    JsonRpcResponse::success(
                        Some(req_id),
                        serde_json::to_value(init).map_err(|e| e.to_string())?,
                    )
                }
                METHOD_TOOLS_CALL => {
                    let called_name = frame
                        .get("params")
                        .and_then(|p| p.get("name"))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("unknown");
                    let res = ToolsCallResult {
                        content: vec![McpContent::text(format!("ack:{called_name}"))],
                        is_error: false,
                        structured_content: frame
                            .get("params")
                            .and_then(|p| p.get("arguments"))
                            .cloned(),
                    };
                    JsonRpcResponse::success(
                        Some(req_id),
                        serde_json::to_value(res).map_err(|e| e.to_string())?,
                    )
                }
                other => return Err(format!("unexpected MCP method: {other}")),
            };
            let mut wire = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
            wire.push('\n');
            server_write
                .write_all(b"\n")
                .await
                .map_err(|e| e.to_string())?;
            server_write
                .write_all(wire.as_bytes())
                .await
                .map_err(|e| e.to_string())?;
            server_write.flush().await.map_err(|e| e.to_string())?;
            line.clear();
        }
        Ok::<(), String>(())
    });

    let rpc_client = JsonRpcClient::connect(
        "duplex-mcp",
        client_read,
        client_write,
        McpTrafficLog::default(),
        Duration::from_secs(5),
    );

    let first = rpc_client.call_tool("lookup_symbol", &raw_args).await?;
    assert_eq!(first.rendered_text(), "ack:lookup_symbol");
    assert_eq!(first.structured_content.as_ref(), Some(&raw_args));

    let second = rpc_client.call_tool("audit_callgraph", &raw_args).await?;
    assert_eq!(second.rendered_text(), "ack:audit_callgraph");

    rpc_client.close().await;
    let srv_res = server_task.await?;
    assert!(srv_res.is_ok(), "duplex server failed: {srv_res:?}");
    Ok(())
}

#[tokio::test]
async fn same_step_repeated_tool_calls_preserve_fifo_args_and_outputs()
-> Result<(), Box<dyn StdError>> {
    let (backend, _calls) = CountingMockBackend::new(vec![
        concat!(
            "<tool_call>{\"name\": \"echo_sized_payload\", \"arguments\": {\"payload\": \"alpha\", \"delay_ms\": 35}}</tool_call>\n",
            "<tool_call>{\"name\": \"echo_sized_payload\", \"arguments\": {\"payload\": \"bravo_charlie\"}}</tool_call>"
        ),
        "both tool calls completed",
    ]);
    let mut reg = ToolRegistry::new(Policy::default_desktop());
    reg.register(EchoSizedTool::new())?;

    let agent = Agent::builder()
        .backend(Arc::new(backend))
        .capabilities(CapabilitiesConfig::from_preset(
            CapabilityPreset::CustomToolsOnly,
        ))
        .tools(reg)
        .await?;

    let mut stream = agent.chat("run two calls in one step").await?;
    let mut tool_calls = Vec::new();
    let mut tool_results = Vec::new();
    while let Some(chunk_res) = stream.next_chunk().await {
        match chunk_res? {
            flm_agent::StreamChunk::ToolCall {
                id,
                name,
                arguments,
            } => {
                tool_calls.push((id, name, arguments));
            }
            flm_agent::StreamChunk::ToolResult {
                id,
                name,
                output,
                is_error,
            } => {
                tool_results.push((id, name, output, is_error));
            }
            _ => {}
        }
    }

    assert_eq!(tool_calls.len(), 2);
    let (id_0, name_0, args_0) = tool_calls.first().ok_or("expected first ToolCall chunk")?;
    let (id_1, name_1, args_1) = tool_calls.get(1).ok_or("expected second ToolCall chunk")?;
    assert!(
        id_0.ends_with("_0_0"),
        "expected first call_id to end with _0_0, got {id_0}"
    );
    assert_eq!(name_0, TEST_ECHO_TOOL_NAME);
    let parsed_args_0: serde_json::Value = serde_json::from_str(args_0)?;
    assert_eq!(
        parsed_args_0,
        serde_json::json!({"payload": "alpha", "delay_ms": 35}),
        "first ToolCall chunk must retain call_0's arguments even when call_1 completes first"
    );
    assert!(
        id_1.ends_with("_0_1"),
        "expected second call_id to end with _0_1, got {id_1}"
    );
    assert_eq!(name_1, TEST_ECHO_TOOL_NAME);
    let parsed_args_1: serde_json::Value = serde_json::from_str(args_1)?;
    assert_eq!(
        parsed_args_1,
        serde_json::json!({"payload": "bravo_charlie"})
    );
    assert_eq!(
        tool_results,
        vec![
            (
                id_0.clone(),
                TEST_ECHO_TOOL_NAME.to_owned(),
                "ok:5".to_owned(),
                false
            ),
            (
                id_1.clone(),
                TEST_ECHO_TOOL_NAME.to_owned(),
                "ok:13".to_owned(),
                false
            ),
        ],
        "ToolResult chunks must correlate each invocation's output with its call_id even under out-of-order parallel completion"
    );
    assert_eq!(
        agent.stream_channel_buffer_size(),
        DEFAULT_SDK_STREAM_CHANNEL_BUFFER
    );
    agent.shutdown().await?;

    // Verify custom `streaming_channel_buffer` propagates from `AgyBridge` onto `AgentHandle`,
    // and verify `BuiltinTools` SSOT alias resolution and `Hooks` fast-path predicates.
    let (buf_backend, _) = CountingMockBackend::new(vec!["ok"]);
    let custom_bridge = AgyBridge::builder().streaming_channel_buffer(64).build()?;
    let custom_agent = custom_bridge
        .agent(flm_agent::SdkAgentConfig::builder().build())
        .backend(Arc::new(buf_backend))
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;
    assert_eq!(custom_agent.stream_channel_buffer_size(), 64);
    custom_agent.shutdown().await?;

    assert_eq!(
        BuiltinTools::from_sdk_name("create_file"),
        Some(BuiltinTools::CreateFile)
    );
    assert_eq!(
        BuiltinTools::from_flm_tool_name("write_file"),
        Some(BuiltinTools::CreateFile)
    );
    let mut aliases = Vec::new();
    BuiltinTools::for_each_alias("create_file", |name| aliases.push(name.to_owned()));
    assert!(aliases.contains(&"create_file".to_owned()));
    assert!(aliases.contains(&"write_file".to_owned()));
    assert!(aliases.contains(&"file_write".to_owned()));

    let read_only_caps = CapabilitiesConfig::read_only();
    assert!(CapabilitiesConfig::is_active_builtin_tool_name(
        Some(&read_only_caps),
        "view_file"
    ));
    assert!(CapabilitiesConfig::is_active_builtin_tool_name(
        Some(&read_only_caps),
        "read_file"
    ));
    assert!(!CapabilitiesConfig::is_active_builtin_tool_name(
        Some(&read_only_caps),
        "create_file"
    ));
    assert!(!CapabilitiesConfig::is_active_builtin_tool_name(
        Some(&CapabilitiesConfig::custom_tools_only()),
        "view_file"
    ));

    let turn_only_hooks = Hooks::new().with_post_turn("turn_obs", |_ctx| {});
    assert!(!turn_only_hooks.has_tool_callbacks());
    assert!(!turn_only_hooks.has_transform_tool_input());
    assert!(!turn_only_hooks.has_pre_tool_call_decide());
    assert!(!turn_only_hooks.has_post_tool_call());
    assert!(!turn_only_hooks.has_on_tool_error());

    let tool_hooks = Hooks::new().with_post_tool_call("tool_obs", |_ctx| {});
    assert!(tool_hooks.has_tool_callbacks());
    assert!(tool_hooks.has_post_tool_call());
    assert!(!tool_hooks.has_transform_tool_input());

    // Verify `ToolExecutionTraceLog` exact `call_id` lookups never pop or corrupt the fallback FIFO queue,
    // while `latest_args` and `latest_output` observe both `call_id`-bearing and fallback calls.
    let trace = flm_agent::sdk::tools::ToolExecutionTraceLog::new();
    trace.record_start_for_call(None, "custom_tool", r#"{"fallback":1}"#.to_owned());
    assert_eq!(trace.latest_args("custom_tool"), r#"{"fallback":1}"#);
    trace.record_start_for_call(Some("call_fast"), "custom_tool", r#"{"fast":2}"#.to_owned());
    assert_eq!(trace.latest_args("custom_tool"), r#"{"fast":2}"#);
    trace.record_finish_for_call(Some("call_fast"), "custom_tool", "fast_out".to_owned());
    assert_eq!(trace.latest_output("custom_tool"), "fast_out");
    trace.record_finish_for_call(None, "custom_tool", "fallback_out".to_owned());
    assert_eq!(trace.latest_output("custom_tool"), "fallback_out");

    assert_eq!(
        trace.take_args_for_call("call_fast", "custom_tool"),
        r#"{"fast":2}"#
    );
    assert_eq!(
        trace.take_output_for_call("call_fast", "custom_tool"),
        "fast_out"
    );
    assert_eq!(
        trace.take_args_for_call("untracked_call", "custom_tool"),
        r#"{"fallback":1}"#
    );
    assert_eq!(
        trace.take_output_for_call("untracked_call", "custom_tool"),
        "fallback_out"
    );
    assert_eq!(trace.latest_args("custom_tool"), r#"{"fast":2}"#);
    assert_eq!(trace.latest_output("custom_tool"), "fallback_out");
    Ok(())
}
