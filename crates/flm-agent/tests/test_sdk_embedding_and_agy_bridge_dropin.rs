// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration tests for `flm_agent::sdk`:
//! 1. 100% `agy-bridge` drop-in replacement (`use flm_agent::sdk as agy_bridge;`, `#[llm_tool]`,
//!    `ToolRegistry`, `AgentConfig`, `CapabilitiesConfig::custom_tools_only()`, `AgyBridge`).
//! 2. Standalone `Agent::builder()` with `.tool(...)`, `.tool_fn(...)`, `Hooks` middleware
//!    (`PreToolCallDecide`, `PostToolCall`, `OnToolError`), and `AskUserHandler`.
//! 3. Programmatic remote models in code (`ModelSpec::openai_compatible`, `ModelSpec::gemini`,
//!    `ModelSpec::anthropic`, `ModelSpec::remote`) over real local TCP SSE servers +
//!    multi-model `fallback_models` failover + runtime `agent.switch_model(...)`.
//! 4. Programmatic local/Hub models in code (`ModelSpec::local_path`, `ModelSpec::hub`),
//!    structured output (`response_schema_for::<T>()`), and `save_dir` persistence/resume.
#![cfg(test)]

use std::{
    error::Error,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use agy_bridge::prelude::*;
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, sdk as agy_bridge,
};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
};

/// Strongly-typed response for `lookup_symbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LookupSymbolResponse {
    /// Resolved symbol address and size summary.
    output: String,
}

/// Look up a symbol's address in the target binary symbol table.
#[llm_tool(effect = "read_only", sanitize)]
async fn lookup_symbol(
    /// Symbol name to resolve (e.g. "parse_header").
    symbol: String,
) -> Result<LookupSymbolResponse, ToolError> {
    Ok(LookupSymbolResponse {
        output: format!("symbol '{symbol}' -> 0x004011a0 (size=128)"),
    })
}

/// Strongly-typed response for `record_finding`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct RecordFindingResponse {
    /// Recorded vulnerability finding confirmation.
    output: String,
}

/// Record a verified security finding.
#[llm_tool(effect = "mutating", sanitize)]
async fn record_finding(
    /// Function name where the bug was found.
    function: String,
    /// Brief description of the vulnerability.
    summary: String,
) -> Result<RecordFindingResponse, ToolError> {
    if function.trim().is_empty() {
        return Err(ToolError::new("function name must not be empty"));
    }
    Ok(RecordFindingResponse {
        output: format!("recorded finding in {function}: {summary}"),
    })
}

type ScriptedTurnStep = Result<Vec<TokenEvent>, String>;
type ScriptedTurnQueue = Arc<Mutex<Vec<ScriptedTurnStep>>>;

#[derive(Debug, Clone)]
struct ScriptedSdkBackend {
    model_id: String,
    caps: BackendCaps,
    turns: ScriptedTurnQueue,
}

impl ScriptedSdkBackend {
    fn new(model_id: impl Into<String>, max_context: u32, turns: Vec<ScriptedTurnStep>) -> Self {
        Self {
            model_id: model_id.into(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(max_context),
                execution_path: ExecutionPath::Mock,
            },
            turns: Arc::new(Mutex::new(turns)),
        }
    }
}

#[derive(Debug)]
struct ScriptedSdkHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for ScriptedSdkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ScriptedSdkBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let next_turn = {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                Ok(vec![
                    TokenEvent::Content("Default scripted reply.".to_owned()),
                    TokenEvent::Finish,
                ])
            } else {
                guard.remove(0)
            }
        };
        Box::pin(async move {
            let events = next_turn?;
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedSdkHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_agy_bridge_dropin_api_with_llm_tool_registry_and_lifecycle()
-> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedSdkBackend::new(
        "mock-gemini-2.5-pro",
        131_072,
        vec![
            Ok(vec![
                TokenEvent::Reasoning("Need to resolve parse_header first.".to_owned()),
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"lookup_symbol\", \"arguments\": {\"symbol\": \"parse_header\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"record_finding\", \"arguments\": {\"function\": \"parse_header\", \"summary\": \"stack buffer overflow\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "Audit complete: `parse_header` at 0x004011a0 has a stack buffer overflow."
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let bridge = AgyBridge::builder().with_backend(backend).build()?;

    let mut registry = ToolRegistry::new();
    registry.register(LookupSymbol);
    registry.register(RecordFinding);

    let config = AgentConfig::builder()
        .system_instructions("You are an autonomous binary auditor.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(registry).await?;
    assert_eq!(bridge.active_agent_count().await?, 1);

    let tool_names = agent.available_tool_names();
    assert_eq!(tool_names, vec!["lookup_symbol", "record_finding"]);
    for avail in agent.available_tools() {
        assert_eq!(avail.source, ToolSource::Custom);
    }

    let reply = agent.chat_text("Audit parse_header").await?;
    assert!(
        reply.contains("0x004011a0") && reply.contains("stack buffer overflow"),
        "unexpected reply: {reply}"
    );

    assert_eq!(agent.turn_count().await?, 1);
    assert_eq!(
        agent.last_response().await?.as_deref(),
        Some("Audit complete: `parse_header` at 0x004011a0 has a stack buffer overflow.")
    );
    let usage = agent.total_usage().await?;
    assert!(usage.total_token_count > 0);

    let history = agent.history().await?;
    assert!(
        history.len() >= 2,
        "expected user + assistant messages in history, got {}",
        history.len()
    );

    agent.shutdown().await?;
    assert_eq!(bridge.active_agent_count().await?, 0);
    Ok(())
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct AddNumbersArgs {
    a: i64,
    b: i64,
}

#[tokio::test]
async fn test_standalone_agent_builder_with_closure_tools_hooks_and_policy_handler()
-> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedSdkBackend::new(
        "mock-local-model",
        32_768,
        vec![
            // Turn 1: calls closure tool `add_numbers` and `record_finding` with empty function (triggers OnToolError hook)
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"add_numbers\", \"arguments\": {\"a\": 19, \"b\": 23}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"record_finding\", \"arguments\": {\"function\": \"\", \"summary\": \"test error hook\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Sum is 42 and error hook recovered.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 2: calls `lookup_symbol` which is blocked by PreToolCallDecide hook
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"lookup_symbol\", \"arguments\": {\"symbol\": \"secret_fn\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Lookup was denied by rate limit hook.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let post_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let post_log_clone = Arc::clone(&post_log);
    let err_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let err_log_clone = Arc::clone(&err_log);

    let hooks = Hooks::new()
        .with_pre_tool_call_decide("block_secret", |ctx| {
            if ctx.tool_name == "lookup_symbol" {
                HookResult::deny("Rate limit exceeded for lookup_symbol")
            } else {
                HookResult::allow()
            }
        })
        .with_post_tool_call("audit_post", move |ctx| {
            post_log_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("{}:{}", ctx.tool_name, ctx.result));
        })
        .with_tool_error("recover_err", move |ctx| {
            err_log_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("{}:{}", ctx.tool_name, ctx.error));
            Some("recovered_from_empty_function".to_owned())
        });

    let ask_count = Arc::new(AtomicUsize::new(0));
    let ask_count_clone = Arc::clone(&ask_count);

    let agent = Agent::builder()
        .backend(backend)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(LookupSymbol)
        .tool(RecordFinding)
        .tool_fn(
            "add_numbers",
            "Add two integers together",
            |args: AddNumbersArgs| async move { Ok(format!("{}", args.a + args.b)) },
        )
        .policies([
            PolicyRule::ask_user_for_tool("add_numbers"),
            PolicyRule::AllowAll,
        ])
        .policy_handler(move |tool_name: &str, _args: &serde_json::Value| {
            let counter = Arc::clone(&ask_count_clone);
            let is_add = tool_name == "add_numbers";
            async move {
                if is_add {
                    counter.fetch_add(1, Ordering::SeqCst);
                }
                true
            }
        })
        .hooks(hooks)
        .await?;

    let r1 = agent.chat_text("Compute 19 + 23").await?;
    assert_eq!(r1, "Sum is 42 and error hook recovered.");
    assert_eq!(ask_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        post_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        &["add_numbers:42"]
    );
    assert_eq!(
        err_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1
    );

    let r2 = agent.chat_text("Look up secret_fn").await?;
    assert_eq!(r2, "Lookup was denied by rate limit hook.");

    agent.shutdown().await?;
    Ok(())
}

async fn spawn_mock_sse_server(
    responses: Vec<(u16, Vec<String>)>,
) -> Result<(String, Arc<Mutex<Vec<String>>>), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let recorded_bodies = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded_bodies);
    let queue = Arc::new(Mutex::new(responses));

    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let q = Arc::clone(&queue);
            let rec = Arc::clone(&recorded_clone);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_length = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
                let mut body_buf = vec![0u8; content_length];
                if content_length > 0
                    && let Err(err) = reader.read_exact(&mut body_buf).await
                {
                    tracing::trace!(error = %err, "mock SSE server body read failed");
                }
                rec.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(String::from_utf8_lossy(&body_buf).into_owned());

                let (status, sse_events) = {
                    let mut guard = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.is_empty() {
                        (
                            200,
                            vec![
                                "data: {\"choices\":[{\"delta\":{\"content\":\"Fallback SSE\"}}]}\n\n"
                                    .to_owned(),
                                "data: [DONE]\n\n".to_owned(),
                            ],
                        )
                    } else {
                        guard.remove(0)
                    }
                };

                let mut stream = reader.into_inner();
                if status != 200 {
                    let err_body = sse_events.join("");
                    let resp = format!(
                        "HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_body}",
                        err_body.len()
                    );
                    if let Err(err) = stream.write_all(resp.as_bytes()).await {
                        tracing::trace!(error = %err, "mock SSE server error write failed");
                    }
                    if let Err(err) = stream.flush().await {
                        tracing::trace!(error = %err, "mock SSE server error flush failed");
                    }
                    return;
                }

                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if let Err(err) = stream.write_all(header.as_bytes()).await {
                    tracing::trace!(error = %err, "mock SSE server header write failed");
                }
                for ev in sse_events {
                    if let Err(err) = stream.write_all(ev.as_bytes()).await {
                        tracing::trace!(error = %err, "mock SSE server event write failed");
                    }
                    if let Err(err) = stream.flush().await {
                        tracing::trace!(error = %err, "mock SSE server event flush failed");
                    }
                }
            });
        }
    });

    Ok((format!("http://{addr}"), recorded_bodies))
}

#[tokio::test]
async fn test_programmatic_remote_models_openai_gemini_anthropic_and_failover()
-> Result<(), Box<dyn Error>> {
    // 1. OpenAI-compatible SSE server with streaming tool_calls -> final answer
    let (openai_url, openai_reqs) = spawn_mock_sse_server(vec![
        (
            200,
            vec![
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking symbol.\"}}]}\n\n".to_owned(),
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"lookup_symbol\",\"arguments\":\"{\\\"symbol\\\":\\\"main\\\"}\"}}]}}]}\n\n".to_owned(),
                "data: [DONE]\n\n".to_owned(),
            ],
        ),
        (
            200,
            vec![
                "data: {\"choices\":[{\"delta\":{\"content\":\"Resolved main at 0x004011a0.\"}}]}\n\n".to_owned(),
                "data: [DONE]\n\n".to_owned(),
            ],
        ),
    ])
    .await?;

    let openai_agent = Agent::builder()
        .openai_compatible_model(&openai_url, "qwen3-coder-30b")
        .api_key("sk-test-openai")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(LookupSymbol)
        .await?;

    let mut stream = openai_agent.chat("Where is main?").await?;
    let mut saw_thought = false;
    let mut saw_tool = false;
    let mut text_out = String::new();
    while let Some(chunk_res) = stream.next_chunk().await {
        match chunk_res? {
            StreamChunk::Thought(t) if t.contains("Checking symbol") => saw_thought = true,
            StreamChunk::ToolCall { name, .. } if name == "lookup_symbol" => saw_tool = true,
            StreamChunk::Text(t) => text_out.push_str(&t),
            _ => {}
        }
    }
    assert!(saw_thought, "expected reasoning chunk from OpenAI SSE");
    assert!(saw_tool, "expected tool call chunk from OpenAI SSE");
    assert!(
        text_out.contains("Resolved main at 0x004011a0."),
        "got: {text_out}"
    );
    assert_eq!(
        openai_reqs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        2
    );

    // 2. Failing primary model (HTTP 403 PERMISSION_DENIED) automatically fails over to Gemini Native SSE backup model
    let (failing_primary_url, _) = spawn_mock_sse_server(vec![(
        403,
        vec![
            "{\"error\":{\"code\":403,\"message\":\"PERMISSION_DENIED: quota blocked\"}}"
                .to_owned(),
        ],
    )])
    .await?;

    let (gemini_backup_url, gemini_reqs) = spawn_mock_sse_server(vec![(
        200,
        vec![
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true,\"text\":\"Thinking on backup.\"},{\"text\":\"Backup Gemini model succeeded!\"}]}}]}\n\n".to_owned(),
        ],
    )])
    .await?;

    let failover_agent = Agent::builder()
        .model_spec(
            ModelSpec::local_proxy(&failing_primary_url, "locked-model")
                .with_thinking_level(ThinkingLevel::High),
        )
        .fallback_models([ModelSpec::gemini("gemini-2.5-flash")
            .with_base_url(&gemini_backup_url)
            .with_api_key("AIzaSyTestKey")])
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;

    let failover_reply = failover_agent.chat_text("Test failover").await?;
    assert_eq!(failover_reply, "Backup Gemini model succeeded!");
    assert_eq!(
        gemini_reqs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1
    );

    // 3. Switch model at runtime to an Anthropic `/v1/messages` SSE endpoint
    let (anthropic_url, anthropic_reqs) = spawn_mock_sse_server(vec![(
        200,
        vec![
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Switched to Claude Sonnet!\"}}\n\n".to_owned(),
            "data: [DONE]\n\n".to_owned(),
        ],
    )])
    .await?;

    failover_agent
        .switch_model(
            ModelSpec::anthropic("claude-sonnet-4-5")
                .with_base_url(&anthropic_url)
                .with_api_key("sk-ant-test-key"),
        )
        .await?;
    assert_eq!(failover_agent.active_model_id(), "claude-sonnet-4-5");

    let claude_reply = failover_agent.chat_text("Hello Claude").await?;
    assert_eq!(claude_reply, "Switched to Claude Sonnet!");
    assert_eq!(
        anthropic_reqs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1
    );

    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
struct AuditVerdict {
    vulnerable: bool,
    cwe: String,
}

struct MockLocalAndHubLoader;

impl agy_bridge::ModelBackendLoader for MockLocalAndHubLoader {
    fn load_backend<'a>(
        &'a self,
        spec: &'a ModelSpec,
    ) -> Pin<Box<dyn Future<Output = Result<Arc<dyn InferenceBackend>, String>> + Send + 'a>> {
        Box::pin(async move {
            match spec {
                ModelSpec::LocalPath(local) => {
                    let b: Arc<dyn InferenceBackend> = Arc::new(ScriptedSdkBackend::new(
                        local.resolved_model_id(),
                        local.context_length.unwrap_or(16_384),
                        vec![Ok(vec![
                            TokenEvent::Content(
                                "{\"vulnerable\":true,\"cwe\":\"CWE-787\"}".to_owned(),
                            ),
                            TokenEvent::Finish,
                        ])],
                    ));
                    Ok(b)
                }
                ModelSpec::Hub(hub) => {
                    let b: Arc<dyn InferenceBackend> = Arc::new(ScriptedSdkBackend::new(
                        hub.repo_or_alias.clone(),
                        hub.context_length.unwrap_or(32_768),
                        vec![Ok(vec![
                            TokenEvent::Content(format!("Loaded hub model {}", hub.repo_or_alias)),
                            TokenEvent::Finish,
                        ])],
                    ));
                    Ok(b)
                }
                ModelSpec::Remote(_) | ModelSpec::Backend(_) => {
                    Err("use default remote/backend loader".to_owned())
                }
            }
        })
    }
}

#[tokio::test]
async fn test_programmatic_local_and_hub_model_specs_structured_output_and_persistence()
-> Result<(), Box<dyn Error>> {
    agy_bridge::register_model_backend_loader(Arc::new(MockLocalAndHubLoader));

    let tmp_dir = tempfile::tempdir()?;
    let save_dir = tmp_dir.path().join("sessions");

    let local_spec = ModelSpec::local_path("/opt/models/edge0-8b.gguf")
        .with_device(ComputeDevicePreference::Vulkan)
        .with_context_length(65_536);

    let agent = Agent::builder()
        .model_spec(local_spec)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .response_schema_for::<AuditVerdict>()
        .save_dir(&save_dir)
        .conversation_id("saved_session_1")
        .await?;

    assert_eq!(agent.active_model_id(), "edge0-8b");
    let raw_reply = agent.chat_text("Return structured verdict").await?;
    assert!(raw_reply.contains("CWE-787"));

    let parsed: AuditVerdict = agent
        .get_last_structured_output_as::<AuditVerdict>()
        .ok_or("missing structured output")??;
    assert_eq!(
        parsed,
        AuditVerdict {
            vulnerable: true,
            cwe: "CWE-787".to_owned(),
        }
    );

    // Switch to a Hugging Face Hub model defined in code
    agent
        .switch_model(ModelSpec::hub("qwen3.5-4b").with_cache_dir(tmp_dir.path()))
        .await?;
    assert_eq!(agent.active_model_id(), "qwen3.5-4b");
    let hub_reply = agent.chat_text("Ping hub model").await?;
    assert_eq!(hub_reply, "Loaded hub model qwen3.5-4b");
    agent.shutdown().await?;

    // Re-open agent with same `save_dir` and `conversation_id` and verify history was restored!
    let resumed_agent = Agent::builder()
        .hub_model("qwen3.5-4b")
        .save_dir(&save_dir)
        .conversation_id("saved_session_1")
        .await?;
    let restored_hist = resumed_agent.history().await?;
    assert_eq!(restored_hist.len(), 4);
    assert_eq!(
        restored_hist.get(3).map(|m| m.content.as_str()),
        Some("Loaded hub model qwen3.5-4b")
    );

    resumed_agent.delete().await?;
    assert!(!save_dir.join("saved_session_1.json").exists());
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CustomSessionExt {
    project_tag: String,
}

/// Stateful tool that reads/mutates `ToolContext` (`SharedState` + `get_ext` + `conversation_id`)
/// and returns structured metadata via `ToolOutput::with_metadata` or `ToolError::not_found`.
#[llm_tool(effect = "mutating")]
async fn stateful_counter_tool(
    ctx: &ToolContext,
    /// Action: "inc" or "missing"
    action: String,
    /// Delta to add when action == "inc"
    delta: i64,
) -> Result<ToolOutput, ToolError> {
    if action == "missing" {
        let sym = format!("symbol_{delta}");
        return Err(ToolError::not_found(llm_tool::RegistryItem::Tool, &sym)
            .with_meta("missing_symbol", serde_json::json!(sym)));
    }
    let ext = ctx
        .get_ext::<CustomSessionExt>()
        .ok_or_else(|| ToolError::new("missing CustomSessionExt in ToolContext"))?;
    let conv_id = ctx
        .conversation_id()
        .ok_or_else(|| ToolError::new("missing conversation_id in ToolContext"))?
        .to_owned();
    let prev: i64 = ctx
        .get_state("counter", serde_json::json!(0))
        .as_i64()
        .ok_or_else(|| ToolError::new("counter state is not i64"))?;
    let next = prev + delta;
    ctx.set_state("counter", serde_json::json!(next))?;
    ToolOutput::from(format!("{}:{conv_id}:count={next}", ext.project_tag)).with_metadata(
        &serde_json::json!({
            "prev": prev,
            "next": next,
            "conv_id": conv_id,
        }),
    )
}

#[derive(Default)]
struct LifecycleHookCounters {
    session_started: Arc<AtomicUsize>,
    session_ended: Arc<AtomicUsize>,
    pre_turn_count: Arc<AtomicUsize>,
    post_turn_count: Arc<AtomicUsize>,
    post_metadata_next: Arc<Mutex<Vec<i64>>>,
    not_found_candidates: Arc<Mutex<Vec<String>>>,
}

impl LifecycleHookCounters {
    fn build_hooks(&self) -> Hooks {
        let mut hooks = Hooks::new();
        let started_clone = Arc::clone(&self.session_started);
        hooks.register(
            "on_start",
            HookCallback::OnSessionStart(Box::new(move |_ctx| {
                started_clone.fetch_add(1, Ordering::SeqCst);
            })),
        );
        let ended_clone = Arc::clone(&self.session_ended);
        hooks.register(
            "on_end",
            HookCallback::OnSessionEnd(Box::new(move |_ctx| {
                ended_clone.fetch_add(1, Ordering::SeqCst);
            })),
        );
        let pre_turn_clone = Arc::clone(&self.pre_turn_count);
        hooks.register(
            "pre_turn",
            HookCallback::PreTurn(Box::new(move |_ctx| {
                pre_turn_clone.fetch_add(1, Ordering::SeqCst);
                HookResult::allow()
            })),
        );
        let post_turn_clone = Arc::clone(&self.post_turn_count);
        hooks.register(
            "post_turn",
            HookCallback::PostTurn(Box::new(move |_ctx| {
                post_turn_clone.fetch_add(1, Ordering::SeqCst);
            })),
        );
        hooks.register(
            "rewrite_delta_10_to_15",
            HookCallback::TransformToolInput(Box::new(|ctx| {
                if ctx.tool_name == "stateful_counter_tool"
                    && ctx
                        .tool_args
                        .get("delta")
                        .and_then(serde_json::Value::as_i64)
                        == Some(10)
                {
                    let mut updated = ctx.tool_args.clone();
                    if let Some(obj) = updated.as_object_mut() {
                        obj.insert("delta".to_owned(), serde_json::json!(15));
                    }
                    return Some(updated);
                }
                None
            })),
        );
        hooks.register(
            "ghidra_style_pre_tool",
            HookCallback::PreToolCallDecide(Box::new(|ctx| {
                assert_ne!(ctx.tool_name, "");
                HookResult::allow()
            })),
        );
        let meta_clone = Arc::clone(&self.post_metadata_next);
        hooks.register(
            "capture_metadata",
            HookCallback::PostToolCall(Box::new(move |ctx| {
                if let Some(next_val) = ctx.metadata.get("next").and_then(serde_json::Value::as_i64)
                {
                    meta_clone
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(next_val);
                }
            })),
        );
        let nf_clone = Arc::clone(&self.not_found_candidates);
        hooks.register(
            "capture_not_found",
            HookCallback::OnToolError(Box::new(move |ctx| {
                assert!(ctx.is_not_found(), "expected ToolError::not_found metadata");
                if let Some(name) = ctx
                    .metadata
                    .get("missing_symbol")
                    .and_then(serde_json::Value::as_str)
                {
                    nf_clone
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(name.to_owned());
                }
                Some("recovered_missing_symbol".to_owned())
            })),
        );
        hooks.register(
            "continue_once_on_stop",
            HookCallback::Stop(Box::new(|args| {
                if args.last_assistant_message.contains("awaiting Stop hook") {
                    StopHookResult::continue_with("Now emit the final summary.")
                } else {
                    StopHookResult::allow()
                }
            })),
        );
        hooks
    }
}

#[tokio::test]
async fn test_persistent_tool_context_metadata_hooks_stop_continuation_and_mcp_triggers()
-> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedSdkBackend::new(
        "mock-ghidra-re-agent",
        131_072,
        vec![
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"stateful_counter_tool\", \"arguments\": {\"action\": \"inc\", \"delta\": 10}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"stateful_counter_tool\", \"arguments\": {\"action\": \"inc\", \"delta\": 5}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"stateful_counter_tool\", \"arguments\": {\"action\": \"missing\", \"delta\": 99}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("First pass done, awaiting Stop hook check.".to_owned()),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Final pass complete with counter=20!".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let counters = LifecycleHookCounters::default();
    let hooks = counters.build_hooks();

    let config = AgentConfig::builder()
        .conversation_id("ghidra_re_conv_42")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .mcp_servers([
            McpServer::stdio("ghidra", "ghidra-mcp", vec!["--headless"])
                .with_allowed_tools(vec!["decompile_function"]),
            McpServer::sse("remote-kb", "http://127.0.0.1:9999/sse"),
        ])
        .triggers(
            TriggerSet::new()
                .on_subagent_complete("sub_done", true)
                .every_secs("heartbeat", 60, "check status", Some(3))
                .into_entries(),
        )
        .policies(
            PolicySet::new()
                .with_rule(PolicyRule::allow("stateful_counter_tool"))
                .with_rule(confirm_run_command())
                .with_rule(PolicyRule::AllowAll)
                .into_rules(),
        )
        .build();
    assert_eq!(safe_defaults().rules().len(), 8);
    assert_eq!(config.mcp_servers.len(), 2);
    assert_eq!(config.triggers.len(), 2);

    let bridge = AgyBridge::builder().with_backend(backend).build()?;
    let agent = bridge
        .agent(config)
        .tool(StatefulCounterTool)
        .with_state("counter", 0_i64)
        .with_ext(CustomSessionExt {
            project_tag: "firmware_v2".to_owned(),
        })
        .hooks(hooks)
        .await?;

    assert_eq!(counters.session_started.load(Ordering::SeqCst), 1);

    let mut stream = agent.chat("Run stateful counter sequence").await?;
    let mut tool_call_args = Vec::new();
    let mut tool_results = Vec::new();
    let mut final_text = String::new();
    while let Some(chunk_res) = stream.next_chunk().await {
        match chunk_res? {
            StreamChunk::ToolCall { arguments, .. } => tool_call_args.push(arguments),
            StreamChunk::ToolResult { output, .. } => tool_results.push(output),
            StreamChunk::Text(t) => final_text.push_str(&t),
            _ => {}
        }
    }

    assert!(
        final_text.contains("Final pass complete with counter=20!"),
        "expected Stop hook continuation output, got: {final_text}"
    );
    assert_eq!(agent.get_state("counter", 0_i64), 20);
    assert_eq!(
        agent.get_ext::<CustomSessionExt>(),
        Some(CustomSessionExt {
            project_tag: "firmware_v2".to_owned()
        })
    );
    assert_eq!(
        *counters
            .post_metadata_next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![15, 20]
    );
    assert_eq!(
        *counters
            .not_found_candidates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec!["symbol_99".to_owned()]
    );
    assert_eq!(tool_call_args.len(), 3);
    assert!(
        tool_call_args.first().is_some_and(|a| a.contains("15")),
        "expected TransformToolInput-rewritten arguments in StreamChunk::ToolCall, got: {tool_call_args:?}"
    );
    assert!(
        tool_results
            .first()
            .is_some_and(|r| r.contains("firmware_v2:ghidra_re_conv_42:count=15")),
        "expected real tool output in StreamChunk::ToolResult, got: {tool_results:?}"
    );
    assert_eq!(counters.pre_turn_count.load(Ordering::SeqCst), 1);
    assert_eq!(counters.post_turn_count.load(Ordering::SeqCst), 2);

    agent.shutdown().await?;
    assert_eq!(counters.session_ended.load(Ordering::SeqCst), 1);
    Ok(())
}
