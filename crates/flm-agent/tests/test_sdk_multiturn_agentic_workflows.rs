// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! Comprehensive multi-turn and agentic workflow integration tests for `flm_agent::sdk`:
//! 1. Multi-turn agentic loop combining built-in workspace filesystem tools (`file_write`,
//!    `edit_file`, `read_file`, `search_files`) with custom `#[llm_tool]` tools, mid-session
//!    dynamic tool registration (`agent.register_tool`), and workspace-inheriting subagents
//!    (`agent.spawn_subagent`).
//! 2. Multi-turn Anthropic `/v1/messages` SSE tool-use streaming (`content_block_start` +
//!    `input_json_delta` -> `tool_use` + `tool_result` blocks) and lossless `save_dir` session
//!    persistence + resume across turns.
//! 3. Multi-turn context compaction with a dedicated `.compaction_model(...)`, `OnCompaction`
//!    hook firing, and `compaction_indices()` tracking across 4 turns.

use std::{
    error::Error,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, prelude::*,
};
use serde_json::Value;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
};

/// Strongly-typed response for `verify_checksum`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct VerifyChecksumResponse {
    /// Computed checksum and invocation count.
    output: String,
}

/// Compute a simple deterministic checksum tag for a string payload.
#[llm_tool(effect = "read_only", sanitize)]
async fn verify_checksum(
    ctx: &ToolContext,
    /// Content to checksum.
    content: String,
) -> Result<VerifyChecksumResponse, ToolError> {
    let sum: u32 = content.bytes().map(u32::from).sum();
    let prev_calls = ctx
        .get_state("checksum_calls", serde_json::json!(0))
        .as_u64()
        .ok_or_else(|| ToolError::new("checksum_calls is not u64"))?;
    ctx.set_state("checksum_calls", serde_json::json!(prev_calls + 1))?;
    Ok(VerifyChecksumResponse {
        output: format!("crc={sum:#06x} (calls={})", prev_calls + 1),
    })
}

/// Strongly-typed response for `count_nonempty_lines`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct CountNonemptyLinesResponse {
    /// Count of non-empty lines.
    output: String,
}

/// Count non-empty lines in a text snippet (dynamically registered before Turn 2).
#[llm_tool(effect = "read_only", sanitize)]
async fn count_nonempty_lines(
    /// Text content to inspect.
    text: String,
) -> Result<CountNonemptyLinesResponse, ToolError> {
    let count = text.lines().filter(|l| !l.trim().is_empty()).count();
    Ok(CountNonemptyLinesResponse {
        output: format!("nonempty_lines={count}"),
    })
}

#[derive(Debug, Clone)]
struct RecordingScriptedBackend {
    model_id: String,
    caps: BackendCaps,
    turns: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl RecordingScriptedBackend {
    fn new(model_id: impl Into<String>, max_context: u32, turns: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            model_id: model_id.into(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(max_context),
                execution_path: ExecutionPath::Mock,
            },
            turns: Arc::new(Mutex::new(turns)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[derive(Debug)]
struct VecEventHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for VecEventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for RecordingScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let events = {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                vec![
                    TokenEvent::Content("Fallback scripted response.".to_owned()),
                    TokenEvent::Finish,
                ]
            } else {
                guard.remove(0)
            }
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(VecEventHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_multiturn_agentic_workspace_builtins_and_custom_tools_with_subagents()
-> Result<(), Box<dyn Error>> {
    let ws_tmp = tempfile::tempdir()?;
    let ws_path = ws_tmp.path().to_path_buf();

    let backend = Arc::new(RecordingScriptedBackend::new(
        "mock-agentic-coder",
        131_072,
        vec![
            // Turn 1, Step 1: write `src/parser.rs` using built-in `file_write`
            vec![
                TokenEvent::Reasoning("Creating src/parser.rs in workspace.".to_owned()),
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"src/parser.rs\", \"content\": \"pub fn parse() -> u32 {\\n    1\\n}\\n\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 1, Step 2: edit `src/parser.rs` using built-in `edit_file`
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"edit_file\", \"arguments\": {\"path\": \"src/parser.rs\", \"old_string\": \"    1\", \"new_string\": \"    42\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 1, Step 3: run custom `verify_checksum` tool
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"verify_checksum\", \"arguments\": {\"content\": \"pub fn parse() -> u32 {\\n    42\\n}\\n\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 1, Step 4: final answer for Turn 1
            vec![
                TokenEvent::Content(
                    "Turn 1 complete: wrote and patched src/parser.rs to return 42.".to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 2, Step 1: read `src/parser.rs` using built-in `read_file`
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/parser.rs\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 2, Step 2: invoke dynamically registered `count_nonempty_lines`
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"count_nonempty_lines\", \"arguments\": {\"text\": \"pub fn parse() -> u32 {\\n    42\\n}\\n\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Turn 2, Step 3: final answer for Turn 2
            vec![
                TokenEvent::Content(
                    "Turn 2 complete: src/parser.rs has nonempty_lines=3.".to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Subagent Turn, Step 1: search workspace using built-in `search_files`
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"search_files\", \"arguments\": {\"pattern\": \"pub fn parse\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Subagent Turn, Step 2: subagent final answer
            vec![
                TokenEvent::Content("Subagent located `pub fn parse` in src/parser.rs.".to_owned()),
                TokenEvent::Finish,
            ],
        ],
    ));

    let caps = CapabilitiesConfig::with_tools(vec![
        BuiltinTools::CreateFile,
        BuiltinTools::ViewFile,
        BuiltinTools::EditFile,
        BuiltinTools::ListDir,
        BuiltinTools::SearchDir,
    ]);

    let backend_dyn: Arc<dyn InferenceBackend> = Arc::new((*backend).clone());
    let agent = Agent::builder()
        .backend(backend_dyn)
        .workspace(&ws_path)
        .capabilities(caps.clone())
        .tool(VerifyChecksum)
        .await?;

    // Turn 1: 3 tool steps (`file_write` -> `edit_file` -> `verify_checksum`)
    let turn1_stream = agent
        .chat("Create src/parser.rs, update return value to 42, and checksum it")
        .await?;
    let turn1_steps = turn1_stream.steps().await?;
    assert_eq!(turn1_steps.len(), 4);
    let on_disk = std::fs::read_to_string(ws_path.join("src/parser.rs"))?;
    assert_eq!(on_disk, "pub fn parse() -> u32 {\n    42\n}\n");
    assert_eq!(agent.get_state("checksum_calls", 0_u64), 1);

    // Dynamically register a new tool before Turn 2
    agent.register_tool(CountNonemptyLines)?;
    assert!(
        agent
            .available_tool_names()
            .iter()
            .any(|n| n == "count_nonempty_lines")
    );

    // Turn 2: uses both built-in `read_file` and newly registered `count_nonempty_lines`
    let turn2_reply = agent
        .chat_text("Read src/parser.rs and count its non-empty lines")
        .await?;
    assert_eq!(
        turn2_reply,
        "Turn 2 complete: src/parser.rs has nonempty_lines=3."
    );
    assert_eq!(agent.turn_count().await?, 2);

    // Verify Turn 2 request included Turn 1 history AND dynamically registered `count_nonempty_lines` in native `req.tools`
    let recorded = backend.requests();
    let turn1_first_req = recorded.first().ok_or("missing Turn 1 request")?;
    assert!(
        !turn1_first_req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "count_nonempty_lines"),
        "Turn 1 request must not include tool registered before Turn 2"
    );
    let turn2_first_req = recorded.get(4).ok_or("missing Turn 2 request")?;
    assert!(
        turn2_first_req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "count_nonempty_lines"),
        "expected dynamically registered tool in Turn 2 GenerateRequest.tools"
    );
    let sys_msg = turn2_first_req
        .messages
        .first()
        .ok_or("missing system message on Turn 2")?;
    assert_eq!(sys_msg.role, flm_agent::Role::System);

    // Spawn a subagent that inherits the parent's workspace and searches for `pub fn parse`
    let sub_cfg = AgentConfig::builder()
        .system_instructions("You are a workspace search subagent.")
        .capabilities(CapabilitiesConfig::with_tools(vec![
            BuiltinTools::SearchDir,
            BuiltinTools::ViewFile,
        ]))
        .build();
    let subagent = Box::pin(agent.spawn_subagent(sub_cfg, None)).await?;
    let sub_reply = subagent.chat_text("Find pub fn parse").await?;
    assert_eq!(
        sub_reply,
        "Subagent located `pub fn parse` in src/parser.rs."
    );

    subagent.shutdown().await?;
    agent.shutdown().await?;
    Ok(())
}

async fn spawn_anthropic_sse_mock(
    responses: Vec<Vec<String>>,
) -> Result<(String, Arc<Mutex<Vec<Value>>>), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let recorded_json = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded_json);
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
                    match reader.read_line(&mut line).await {
                        Ok(0) => return,
                        Ok(_) => {}
                        Err(err) => {
                            tracing::trace!(error = %err, "mock Anthropic header line read failed");
                            return;
                        }
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        match v.trim().parse::<usize>() {
                            Ok(parsed_len) => content_length = parsed_len,
                            Err(err) => {
                                tracing::trace!(error = %err, "invalid Content-Length header");
                            }
                        }
                    }
                }
                let mut body_buf = vec![0u8; content_length];
                if content_length > 0
                    && let Err(err) = reader.read_exact(&mut body_buf).await
                {
                    tracing::trace!(error = %err, "mock Anthropic body read failed");
                }
                match serde_json::from_slice::<Value>(&body_buf) {
                    Ok(parsed) => {
                        rec.lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push(parsed);
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "mock Anthropic request body was not JSON");
                    }
                }

                let sse_events = {
                    let mut guard = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.is_empty() {
                        vec![
                            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Default Claude reply\"}}\n\n".to_owned(),
                            "data: [DONE]\n\n".to_owned(),
                        ]
                    } else {
                        guard.remove(0)
                    }
                };

                let mut stream = reader.into_inner();
                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if let Err(err) = stream.write_all(header.as_bytes()).await {
                    tracing::trace!(error = %err, "mock Anthropic header write failed");
                }
                for ev in sse_events {
                    if let Err(err) = stream.write_all(ev.as_bytes()).await {
                        tracing::trace!(error = %err, "mock Anthropic event write failed");
                    }
                    if let Err(err) = stream.flush().await {
                        tracing::trace!(error = %err, "mock Anthropic flush failed");
                    }
                }
            });
        }
    });

    Ok((format!("http://{addr}"), recorded_json))
}

#[tokio::test]
async fn test_multiturn_anthropic_tool_use_wire_roundtrip_and_save_dir_resume()
-> Result<(), Box<dyn Error>> {
    let (anthropic_url, recorded_bodies) = spawn_anthropic_sse_mock(vec![
        // Turn 1, Step 1: Claude emits thinking_delta + content_block_start(tool_use) + input_json_delta
        vec![
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Need checksum of alpha.\"}}\n\n".to_owned(),
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"verify_checksum\"}}\n\n".to_owned(),
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"content\\\":\\\"alpha\\\"}\"}}\n\n".to_owned(),
            "data: [DONE]\n\n".to_owned(),
        ],
        // Turn 1, Step 2: Claude receives tool_use + tool_result and replies
        vec![
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Turn 1 checksum is crc=0x020c.\"}}\n\n".to_owned(),
            "data: [DONE]\n\n".to_owned(),
        ],
        // Turn 2 (after save_dir resume): Claude receives full Turn 1 tool history + Turn 2 prompt
        vec![
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Turn 2 confirmed previous crc=0x020c.\"}}\n\n".to_owned(),
            "data: [DONE]\n\n".to_owned(),
        ],
    ])
    .await?;

    let tmp_dir = tempfile::tempdir()?;
    let save_dir = tmp_dir.path().join("anthropic_sessions");

    let agent1 = Agent::builder()
        .model_spec(
            ModelSpec::anthropic("claude-sonnet-4-5")
                .with_base_url(&anthropic_url)
                .with_api_key("sk-ant-test"),
        )
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(VerifyChecksum)
        .save_dir(&save_dir)
        .conversation_id("claude_multiturn_1")
        .await?;

    let r1 = agent1.chat_text("Checksum alpha").await?;
    assert_eq!(r1, "Turn 1 checksum is crc=0x020c.");
    agent1.shutdown().await?;

    // Resume from save_dir in a fresh Agent instance and run Turn 2
    let agent2 = Agent::builder()
        .model_spec(
            ModelSpec::anthropic("claude-sonnet-4-5")
                .with_base_url(&anthropic_url)
                .with_api_key("sk-ant-test"),
        )
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(VerifyChecksum)
        .save_dir(&save_dir)
        .conversation_id("claude_multiturn_1")
        .await?;

    assert_eq!(agent2.turn_count().await?, 1);
    let r2 = agent2.chat_text("What was the previous checksum?").await?;
    assert_eq!(r2, "Turn 2 confirmed previous crc=0x020c.");
    assert_eq!(agent2.turn_count().await?, 2);

    // Inspect the 3rd HTTP request body sent to Anthropic (Turn 2) to verify that
    // the resumed Turn 1 `tool_use` and `tool_result` blocks were preserved losslessly!
    let bodies = recorded_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(bodies.len(), 3);
    let turn2_body_str = bodies
        .get(2)
        .map(ToString::to_string)
        .ok_or("missing Turn 2 request body")?;
    assert!(
        turn2_body_str.contains("\"type\":\"tool_use\"")
            && turn2_body_str.contains("\"type\":\"tool_result\""),
        "expected resumed Turn 2 Anthropic request to contain structured tool_use and tool_result blocks, got: {turn2_body_str}"
    );

    agent2.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn test_multiturn_context_compaction_with_dedicated_compactor_and_hook()
-> Result<(), Box<dyn Error>> {
    let primary_backend = Arc::new(RecordingScriptedBackend::new(
        "primary-small-ctx",
        512,
        vec![
            vec![
                TokenEvent::Content(
                    "Turn 1 response with detailed architectural notes about subsystem alpha."
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            vec![
                TokenEvent::Content(
                    "Turn 2 response with detailed architectural notes about subsystem beta."
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ],
            vec![
                TokenEvent::Content(
                    "Turn 3 response after context compaction completed.".to_owned(),
                ),
                TokenEvent::Finish,
            ],
        ],
    ));
    let compactor_backend = Arc::new(RecordingScriptedBackend::new(
        "compactor-large-ctx",
        131_072,
        vec![vec![
            TokenEvent::Content(
                "<summary>Compacted summary of subsystem alpha and beta.</summary>".to_owned(),
            ),
            TokenEvent::Finish,
        ]],
    ));

    let compaction_hook_fires = Arc::new(AtomicUsize::new(0));
    let comp_fires_clone = Arc::clone(&compaction_hook_fires);
    let hooks = Hooks::new().with_compaction("on_compact", move |_ctx| {
        comp_fires_clone.fetch_add(1, Ordering::SeqCst);
    });

    let primary_dyn: Arc<dyn InferenceBackend> = Arc::new((*primary_backend).clone());
    let compactor_dyn: Arc<dyn InferenceBackend> = Arc::new((*compactor_backend).clone());
    let config = AgentConfig::builder()
        .model_spec(ModelSpec::backend(primary_dyn))
        .compaction_model(ModelSpec::backend(compactor_dyn))
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .compaction_config(CompactionConfig {
            token_threshold: 40,
            max_context_tokens: 512,
            summary_prompt_override: None,
            use_model_reported_token_count: true,
        })
        .build();

    let bridge = AgyBridge::builder().build()?;
    let agent = bridge.agent(config).hooks(hooks).await?;

    let _t1 = agent
        .chat_text("Explain subsystem alpha in detail with examples and edge cases.")
        .await?;
    let _t2 = agent
        .chat_text("Explain subsystem beta in detail with examples and edge cases.")
        .await?;
    let t3 = agent
        .chat_text("Now summarize how alpha and beta interact.")
        .await?;
    assert_eq!(t3, "Turn 3 response after context compaction completed.");

    let comp_indices = agent.compaction_indices().await?;
    assert!(
        !comp_indices.is_empty(),
        "expected context compaction to trigger across multi-turn chat"
    );
    assert!(
        compaction_hook_fires.load(Ordering::SeqCst) >= 1,
        "expected OnCompaction hook to fire when compaction occurred"
    );
    assert!(
        !compactor_backend.requests().is_empty(),
        "expected dedicated compaction_model backend to be invoked during compaction"
    );

    agent.shutdown().await?;
    Ok(())
}
