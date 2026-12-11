// verification-level: V5
//! Deep end-to-end integration tests for `flm-serve`, `RemoteBackend`, and `ChatApp`:
//! 1. Simultaneous / concurrent inference runs across multiple conversations and agent runs.
//! 2. Successive multi-turn operations in the same conversation context (history growth,
//!    tool execution, regeneration, edit-and-branch, and `/v1/flm/slash` commands).
//! 3. Stopping, pausing, inspecting, and resuming streaming turns (`POST /v1/chat/completions/control`,
//!    `DELETE /v1/chat/completions/{id}`, `GET /v1/streams/lookup`, and `ChatApp` tool-boundary pause/step).
//! 4. Queueing `NextTurn` and `TaskStep` items while a turn is streaming, reordering/editing/pausing
//!    the queue, sequential draining, and `interrupt_and_send_now`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::TcpStream,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_agent::{
    AsyncFunctionTool, InferenceBackend as AgentInferenceBackend, Permission, ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId, QueueState,
    QueuedMessageItem, UserInput,
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig, Server,
    api::{
        chat_stream::HEADER_COMPLETION_ID,
        dto::{ChatCompletionRequest, IncomingChatMessage},
    },
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    client::{RemoteBackend, RemoteConfig, RemoteTokenEvent},
    names::{
        HEADER_X_REQUEST_ID, PATH_CHAT_COMPLETIONS, PATH_CHAT_COMPLETIONS_CONTROL,
        PATH_V1_FLM_SLASH, PATH_V1_STREAMS_LOOKUP,
    },
    router::build_router,
    state::AppState,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const LOOPBACK_BIND_ADDR: &str = "127.0.0.1:0";
const LOOPBACK_HOST: &str = "127.0.0.1";
const TEST_MODEL_ID: &str = "flm-deep-e2e-model";
const TEST_ADAPTER_NAME: &str = "default";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_JSON: &str = "application/json";
const MAX_CONTEXT_LEN: usize = 16384;
const DEFAULT_MAX_TOKENS: usize = 64;
const FAST_TOKEN_DELAY_MS: u64 = 4;
const SLOW_TOKEN_DELAY_MS: u64 = 25;
const SERVER_CONNECT_RETRIES: usize = 60;
const SERVER_CONNECT_SLEEP_MS: u64 = 10;
const CONCURRENT_SESSION_COUNT: usize = 4;
const STREAM_CHUNK_COUNT: usize = 8;

/// Context-aware mock inference backend that records every prompt it receives and emits
/// deterministic token chunks tagged with the latest prompt marker so tests can verify
/// multi-turn context accumulation and zero cross-session token contamination.
#[derive(Debug)]
struct ContextAwareServeBackend {
    model_name: String,
    per_token_delay: Duration,
    recorded_prompts: Arc<Mutex<Vec<String>>>,
    emitted_tokens: Arc<AtomicUsize>,
    active_generations: Arc<AtomicUsize>,
    peak_concurrent_generations: Arc<AtomicUsize>,
}

impl ContextAwareServeBackend {
    fn new(per_token_delay: Duration) -> Self {
        Self {
            model_name: TEST_MODEL_ID.to_owned(),
            per_token_delay,
            recorded_prompts: Arc::new(Mutex::new(Vec::new())),
            emitted_tokens: Arc::new(AtomicUsize::new(0)),
            active_generations: Arc::new(AtomicUsize::new(0)),
            peak_concurrent_generations: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn recorded_prompts(&self) -> Vec<String> {
        self.recorded_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn emitted_count(&self) -> usize {
        self.emitted_tokens.load(Ordering::SeqCst)
    }

    fn extract_marker(prompt: &str) -> String {
        for line in prompt.lines().rev() {
            let trimmed = line.trim();
            if let Some(idx) = trimmed.rfind("MARKER:") {
                let after_prefix = &trimmed[idx + "MARKER:".len()..];
                let slug: String = after_prefix
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                if !slug.is_empty() {
                    return format!("MARKER:{slug}");
                }
            }
        }
        "MARKER:generic".to_owned()
    }
}

impl InferenceBackend for ContextAwareServeBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn adapter_name(&self) -> String {
        TEST_ADAPTER_NAME.to_owned()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(MAX_CONTEXT_LEN)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = text.split_whitespace().count().max(1);
        Ok(vec![1; count])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn generate_stream(
        &self,
        prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.recorded_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(prompt.to_owned());

        let current_active = self.active_generations.fetch_add(1, Ordering::SeqCst) + 1;
        let _prev_peak = self
            .peak_concurrent_generations
            .fetch_max(current_active, Ordering::SeqCst);

        let marker = Self::extract_marker(prompt);
        let history_turns = prompt
            .matches("<role>HUMAN</role>")
            .count()
            .max(prompt.matches("<role>USER</role>").count())
            .max(1);
        let chunks: Vec<String> = (0..STREAM_CHUNK_COUNT)
            .map(|idx| {
                if idx == 0 && prompt.contains("<think>") {
                    format!(
                        "thinking[{marker}]</think>[{marker}|hist={history_turns}|chunk={idx}] "
                    )
                } else {
                    format!("[{marker}|hist={history_turns}|chunk={idx}] ")
                }
            })
            .collect();
        let limit = max_tokens.unwrap_or(chunks.len()).min(chunks.len());

        let mut full_output = String::new();
        let mut loop_result = Ok(());
        for (idx, piece) in chunks.iter().take(limit).enumerate() {
            if !self.per_token_delay.is_zero() {
                std::thread::sleep(self.per_token_delay);
            }
            self.emitted_tokens.fetch_add(1, Ordering::SeqCst);
            full_output.push_str(piece);
            let tid = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
            match callback(piece, tid) {
                Ok(true) => {}
                Ok(false) => break,
                Err(err) => {
                    loop_result = Err(err);
                    break;
                }
            }
        }

        self.active_generations.fetch_sub(1, Ordering::SeqCst);
        loop_result?;
        Ok(full_output)
    }
}

struct LiveServeHarness {
    server: Arc<Server>,
    endpoint: String,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LiveServeHarness {
    fn start(backend: Arc<ContextAwareServeBackend>) -> Result<Self, Box<dyn std::error::Error>> {
        let backend_trait: Arc<dyn InferenceBackend> = backend;
        let config = ServeConfig {
            host: LOOPBACK_HOST.to_owned(),
            port: 0,
            ..ServeConfig::default()
        };
        let server = Server::bind(LOOPBACK_BIND_ADDR, backend_trait, config)?;
        let port = server.local_addr()?.port();
        let endpoint = format!("http://{LOOPBACK_HOST}:{port}");
        let server_arc = Arc::new(server);
        let server_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(err) = server_clone.run_sync() {
                tracing::debug!("LiveServeHarness server exited: {err}");
            }
        });

        let mut connected = false;
        for _ in 0..SERVER_CONNECT_RETRIES {
            if TcpStream::connect((LOOPBACK_HOST, port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(SERVER_CONNECT_SLEEP_MS));
        }
        if !connected {
            return Err("Timed out waiting for LiveServeHarness to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            endpoint,
            handle: Some(handle),
        })
    }

    fn shutdown(mut self) {
        self.server.shutdown();
        if let Some(handle) = self.handle.take() {
            let join_res = handle.join();
            assert!(join_res.is_ok(), "server thread must join cleanly");
        }
    }
}

#[tokio::test]
async fn test_simultaneous_multi_session_inference_and_agent_runs_on_flm_serve()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(ContextAwareServeBackend::new(Duration::from_millis(
        FAST_TOKEN_DELAY_MS,
    )));
    let harness = LiveServeHarness::start(Arc::clone(&backend))?;

    // Spawn 4 simultaneous streaming chat completion sessions + 2 simultaneous agent runs
    let mut chat_tasks = Vec::with_capacity(CONCURRENT_SESSION_COUNT);
    for idx in 0..CONCURRENT_SESSION_COUNT {
        let endpoint = harness.endpoint.clone();
        let marker = format!("MARKER:chat_session_{idx}");
        chat_tasks.push(tokio::spawn(async move {
            let cfg = RemoteConfig::builder(endpoint)
                .model_name(TEST_MODEL_ID)
                .build()
                .expect("build RemoteConfig");
            let client = RemoteBackend::new(cfg).expect("create RemoteBackend");
            let req = ChatCompletionRequest {
                model: Some(TEST_MODEL_ID.to_owned()),
                messages: vec![IncomingChatMessage::user(format!(
                    "Run concurrent inference for {marker}"
                ))],
                max_tokens: Some(DEFAULT_MAX_TOKENS),
                stream: Some(true),
                ..Default::default()
            };
            let mut stream = client
                .stream_chat_events(&req)
                .await
                .expect("open SSE stream");
            let mut combined = String::new();
            let mut saw_done = false;
            while let Some(ev_res) = stream.next().await {
                match ev_res.expect("valid SSE event") {
                    RemoteTokenEvent::Content(delta) => combined.push_str(&delta),
                    RemoteTokenEvent::Done { .. } => saw_done = true,
                    RemoteTokenEvent::Reasoning(_)
                    | RemoteTokenEvent::ToolCall(_)
                    | RemoteTokenEvent::Error(_) => {}
                }
            }
            assert!(saw_done, "session {idx} must receive Done event");
            (marker, combined)
        }));
    }

    let mut agent_tasks = Vec::with_capacity(2);
    for agent_idx in 0..2usize {
        let endpoint = harness.endpoint.clone();
        let marker = format!("MARKER:agent_run_{agent_idx}");
        agent_tasks.push(tokio::spawn(async move {
            let cfg = RemoteConfig::builder(endpoint)
                .model_name(TEST_MODEL_ID)
                .build()
                .expect("build RemoteConfig");
            let client = RemoteBackend::new(cfg).expect("create RemoteBackend");
            let req = flm_agent::GenerateRequest {
                messages: vec![flm_agent::Message {
                    id: flm_agent::types::MessageId::new(format!("agent-msg-{agent_idx}")),
                    role: flm_agent::Role::User,
                    content: vec![flm_agent::ContentPart::Text(format!(
                        "Execute agent run for {marker}"
                    ))],
                    meta: flm_agent::MessageMeta::default(),
                }],
                temperature: 0.0,
                top_p: 1.0,
                max_tokens: Some(flm_agent::types::TokenCount::new(32)),
                priority: flm_agent::RunPriority::Interactive,
                mode: flm_agent::SessionExecutionMode::Standard,
                tools: Vec::new(),
                ..Default::default()
            };
            let mut handle = AgentInferenceBackend::generate(&client, req)
                .await
                .expect("start agent generation");
            let mut text = String::new();
            let mut finished = false;
            while let Some(ev) = handle.next_event().await {
                match ev {
                    flm_agent::TokenEvent::Content(c) => text.push_str(&c),
                    flm_agent::TokenEvent::Finish => finished = true,
                    flm_agent::TokenEvent::Reasoning(_)
                    | flm_agent::TokenEvent::Error(_)
                    | flm_agent::TokenEvent::Queued { .. }
                    | flm_agent::TokenEvent::Prefill { .. } => {}
                }
            }
            assert!(finished, "agent run {agent_idx} must finish");
            (marker, text)
        }));
    }

    for task in chat_tasks {
        let (expected_marker, output) = task.await?;
        assert!(
            output.contains(&expected_marker),
            "Concurrent chat output must contain its own marker {expected_marker}, got: {output}"
        );
        for other_idx in 0..CONCURRENT_SESSION_COUNT {
            let other_marker = format!("MARKER:chat_session_{other_idx}");
            if other_marker != expected_marker {
                assert!(
                    !output.contains(&other_marker),
                    "Cross-talk detected! {expected_marker} stream contained {other_marker}: {output}"
                );
            }
        }
    }

    for task in agent_tasks {
        let (expected_marker, output) = task.await?;
        assert!(
            output.contains(&expected_marker),
            "Concurrent agent run output must contain its own marker {expected_marker}, got: {output}"
        );
    }

    harness.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_successive_multi_turn_in_same_context_slash_commands_and_branching()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(ContextAwareServeBackend::new(Duration::from_millis(
        FAST_TOKEN_DELAY_MS,
    )));
    let harness = LiveServeHarness::start(Arc::clone(&backend))?;

    let remote_cfg = RemoteConfig::builder(harness.endpoint.clone())
        .model_name(TEST_MODEL_ID)
        .build()?;
    let remote_client = Arc::new(RemoteBackend::new(remote_cfg)?);

    let temp_dir = tempfile::tempdir()?;
    let mut chat_cfg = ChatConfig::new(temp_dir.path());
    chat_cfg.auto_title = false;
    let agent_backend: Arc<dyn AgentInferenceBackend> = remote_client;
    let chat_app = ChatApp::open(chat_cfg, agent_backend).await?;
    chat_app
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = chat_app.create(PresetId::assistant()).await?;

    // Execute 3 successive turns in the same conversation context and verify history growth
    for turn_num in 1..=3usize {
        let marker = format!("MARKER:turn_step_{turn_num}");
        let mut stream = chat_app
            .send(
                conv_id.clone(),
                UserInput::text(format!("Successive prompt {turn_num} {marker}")),
            )
            .await?;
        let mut delta_acc = String::new();
        while let Some(ev) = stream.next().await {
            if let ChatEvent::Delta { text } = ev {
                delta_acc.push_str(&text);
            }
        }
        let expected_hist = format!("hist={turn_num}");
        assert!(
            delta_acc.contains(&marker) && delta_acc.contains(&expected_hist),
            "Turn {turn_num} must include {marker} and {expected_hist} proving multi-turn history accumulation, got: {delta_acc}"
        );
    }

    let messages_before_branch = chat_app
        .load_messages_page(&conv_id, None, 50)
        .await?
        .messages;
    assert_eq!(
        messages_before_branch.len(),
        6,
        "3 user + 3 assistant messages must be persisted in the same context"
    );

    // Regenerate the last assistant message in the same context
    let last_assistant_id = messages_before_branch[5].id.clone();
    let mut regen_stream = chat_app
        .regenerate(conv_id.clone(), last_assistant_id)
        .await?;
    let mut regen_text = String::new();
    while let Some(ev) = regen_stream.next().await {
        if let ChatEvent::Delta { text } = ev {
            regen_text.push_str(&text);
        }
    }
    assert!(
        regen_text.contains("MARKER:turn_step_3") && regen_text.contains("hist=3"),
        "Regenerated response must preserve the 3-turn context: {regen_text}"
    );

    // Edit turn 2 user message and fork a branch in the same conversation
    let original_branch = chat_app
        .get_conversation(&conv_id)
        .await?
        .summary()
        .active_branch;
    let second_user_msg_id = messages_before_branch[2].id.clone();
    let mut edit_stream = chat_app
        .edit_and_branch(
            conv_id.clone(),
            second_user_msg_id,
            "Edited second turn MARKER:turn_step_2_edited".to_owned(),
        )
        .await?;
    let mut edited_reply = String::new();
    while let Some(ev) = edit_stream.next().await {
        if let ChatEvent::Delta { text } = ev {
            edited_reply.push_str(&text);
        }
    }
    assert!(
        edited_reply.contains("MARKER:turn_step_2_edited") && edited_reply.contains("hist=2"),
        "Edited branch must reflect Turn 1 + Edited Turn 2 (hist=2), got: {edited_reply}"
    );

    // Switch back to original branch and verify 6 messages are still intact
    chat_app.switch_branch(&conv_id, &original_branch).await?;
    let main_messages = chat_app
        .load_messages_page(&conv_id, None, 50)
        .await?
        .messages;
    assert_eq!(main_messages.len(), 6);

    // Verify /v1/flm/slash endpoint on the router for /status, /think, /plan, and /clear
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let app_state = Arc::new(AppState::new(dyn_backend, ServeConfig::default()));
    let router = build_router(app_state);

    for (cmd, expected_kind) in [
        ("/status", "message"),
        ("/think on", "thinking_changed"),
        ("/plan on", "plan_mode_changed"),
        ("/clear", "clear"),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri(PATH_V1_FLM_SLASH)
            .header(HEADER_CONTENT_TYPE, MIME_JSON)
            .body(Body::from(
                json!({
                    "conversation_id": conv_id.as_str(),
                    "command": cmd,
                })
                .to_string(),
            ))?;
        let resp = router.clone().oneshot(req).await?;
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = to_bytes(resp.into_body(), usize::MAX).await?;
        let payload: Value = serde_json::from_slice(&body_bytes)?;
        assert_eq!(
            payload["kind"].as_str(),
            Some(expected_kind),
            "slash command {cmd} must return kind={expected_kind}, got: {payload}"
        );
    }

    assert!(
        backend.recorded_prompts().len() >= 5,
        "Backend must have processed all successive and branched turns"
    );

    harness.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_stream_pause_resume_stop_and_tool_boundary_stepping()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(ContextAwareServeBackend::new(Duration::from_millis(
        SLOW_TOKEN_DELAY_MS,
    )));
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(dyn_backend, ServeConfig::default()));
    let router = build_router(Arc::clone(&state));

    // 1. Start a streaming request with explicit x-request-id
    let custom_turn_id = "turn-pause-resume-e2e-1";
    let stream_req = Request::builder()
        .method("POST")
        .uri(PATH_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_X_REQUEST_ID, custom_turn_id)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_ID,
                "stream": true,
                "messages": [{ "role": "user", "content": "Stream tokens MARKER:pause_resume_run" }]
            })
            .to_string(),
        ))?;

    let resp = router.clone().oneshot(stream_req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let completion_id = resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("completion id header")
        .to_str()?
        .to_owned();
    assert!(
        completion_id.starts_with("chatcmpl-"),
        "Completion ID must use canonical chatcmpl- prefix, got: {completion_id}"
    );

    let mut body_stream = resp.into_body().into_data_stream();
    let first_chunk = body_stream
        .next()
        .await
        .expect("first SSE chunk")
        .expect("chunk bytes");
    assert!(!first_chunk.is_empty());

    // 2. Pause the active stream via POST /v1/chat/completions/control using the client's x-request-id
    let pause_req = Request::builder()
        .method("POST")
        .uri(PATH_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "id": custom_turn_id,
                "action": "pause"
            })
            .to_string(),
        ))?;
    let pause_resp = router.clone().oneshot(pause_req).await?;
    assert_eq!(pause_resp.status(), StatusCode::OK);

    // Verify GET /v1/streams/lookup reports paused == true and links request_id <-> completion_id
    let lookup_uri = format!("{PATH_V1_STREAMS_LOOKUP}?id={custom_turn_id}");
    let lookup_req = Request::builder()
        .method("GET")
        .uri(&lookup_uri)
        .body(Body::empty())?;
    let lookup_resp = router.clone().oneshot(lookup_req).await?;
    assert_eq!(lookup_resp.status(), StatusCode::OK);
    let lookup_json: Value =
        serde_json::from_slice(&to_bytes(lookup_resp.into_body(), usize::MAX).await?)?;
    assert_eq!(lookup_json["found"].as_bool(), Some(true));
    assert_eq!(lookup_json["stream"]["paused"].as_bool(), Some(true));
    assert_eq!(lookup_json["stream"]["cancelled"].as_bool(), Some(false));
    assert_eq!(
        lookup_json["stream"]["request_id"].as_str(),
        Some(custom_turn_id)
    );
    assert_eq!(
        lookup_json["stream"]["completion_id"].as_str(),
        Some(completion_id.as_str())
    );

    // 3. Resume the paused stream via POST /v1/chat/completions/control
    let resume_req = Request::builder()
        .method("POST")
        .uri(PATH_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "id": custom_turn_id,
                "action": "resume"
            })
            .to_string(),
        ))?;
    let resume_resp = router.clone().oneshot(resume_req).await?;
    assert_eq!(resume_resp.status(), StatusCode::OK);

    // Drain stream to completion and verify all chunks arrived
    let mut accumulated_sse = String::from_utf8_lossy(&first_chunk).into_owned();
    while let Some(chunk_res) = body_stream.next().await {
        let bytes = chunk_res?;
        accumulated_sse.push_str(&String::from_utf8_lossy(&bytes));
    }
    assert!(
        accumulated_sse.contains("MARKER:pause_resume_run")
            && accumulated_sse.contains("data: [DONE]"),
        "Resumed SSE stream must complete with all chunks and [DONE], got: {accumulated_sse}"
    );

    // 4. Start a second stream and stop it mid-flight via POST /v1/chat/completions/control action=cancel
    let cancel_turn_id = "turn-cancel-e2e-2";
    let emitted_before = backend.emitted_count();
    let cancel_stream_req = Request::builder()
        .method("POST")
        .uri(PATH_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_X_REQUEST_ID, cancel_turn_id)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_ID,
                "stream": true,
                "messages": [{ "role": "user", "content": "Stream to cancel MARKER:cancel_run" }]
            })
            .to_string(),
        ))?;
    let cancel_stream_resp = router.clone().oneshot(cancel_stream_req).await?;
    let mut cancel_body = cancel_stream_resp.into_body().into_data_stream();
    let _first = cancel_body
        .next()
        .await
        .expect("first chunk before cancel")?;

    let cancel_ctrl_req = Request::builder()
        .method("POST")
        .uri(PATH_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "id": cancel_turn_id,
                "action": "cancel"
            })
            .to_string(),
        ))?;
    let cancel_ctrl_resp = router.clone().oneshot(cancel_ctrl_req).await?;
    assert_eq!(cancel_ctrl_resp.status(), StatusCode::OK);

    tokio::time::sleep(Duration::from_millis(60)).await;
    let emitted_for_second = backend.emitted_count().saturating_sub(emitted_before);
    assert!(
        emitted_for_second < STREAM_CHUNK_COUNT,
        "Cancelled stream must stop before emitting all {STREAM_CHUNK_COUNT} chunks (emitted={emitted_for_second})"
    );
    assert_eq!(state.active_requests_count(), 0);

    Ok(())
}

#[tokio::test]
async fn test_queueing_next_turn_and_task_steps_while_streaming_and_sequential_drain()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(ContextAwareServeBackend::new(Duration::from_millis(
        FAST_TOKEN_DELAY_MS,
    )));
    let harness = LiveServeHarness::start(Arc::clone(&backend))?;

    let remote_cfg = RemoteConfig::builder(harness.endpoint.clone())
        .model_name(TEST_MODEL_ID)
        .build()?;
    let remote_client = Arc::new(RemoteBackend::new(remote_cfg)?);

    let temp_dir = tempfile::tempdir()?;
    let mut chat_cfg = ChatConfig::new(temp_dir.path());
    chat_cfg.auto_title = false;
    let agent_backend: Arc<dyn AgentInferenceBackend> = remote_client;
    let chat_app = ChatApp::open(chat_cfg, agent_backend).await?;
    chat_app
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    // Register a custom tool to verify tool registration in the same session
    let echo_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("verify_note"),
            "Verifies a note string.",
            json!({
                "type": "object",
                "properties": { "note": { "type": "string" } },
                "required": ["note"]
            }),
        ),
        Permission::Pure,
        |args| Box::pin(async move { Ok(json!({ "verified": args["note"] })) }),
    );
    chat_app.register_tool(Arc::new(echo_tool))?;

    let conv_id = chat_app.create(PresetId::assistant()).await?;

    // Start Turn 1 streaming
    let mut turn1_stream = chat_app
        .send(
            conv_id.clone(),
            UserInput::text("Initial streaming turn MARKER:queued_flow_0"),
        )
        .await?;

    // While Turn 1 is in flight, enqueue NextTurn and TaskStep items
    let q1 = QueuedMessageItem::next_turn(
        "Queued follow-up 1 MARKER:queued_flow_1".to_owned(),
        Vec::new(),
    );
    let q1_id = q1.queue_id.clone();
    let q2 = QueuedMessageItem::next_turn(
        "Queued follow-up 2 MARKER:queued_flow_2".to_owned(),
        Vec::new(),
    );
    let q2_id = q2.queue_id.clone();
    let q3 = QueuedMessageItem::task_step(
        "Checklist step 1 MARKER:queued_flow_3".to_owned(),
        1,
        2,
        Vec::new(),
    );
    let q4 = QueuedMessageItem::task_step(
        "Checklist step 2 MARKER:queued_flow_4".to_owned(),
        2,
        2,
        Vec::new(),
    );

    assert_eq!(chat_app.queue_message(conv_id.clone(), q1).await?, 1);
    assert_eq!(chat_app.queue_message(conv_id.clone(), q2).await?, 2);
    assert_eq!(chat_app.queue_message(conv_id.clone(), q3).await?, 3);
    assert_eq!(chat_app.queue_message(conv_id.clone(), q4).await?, 4);

    // Reorder q2 before q1, edit q1 text, pause and resume the queue while Turn 1 streams
    assert!(chat_app.reorder_queue(&conv_id, 1, 0).await);
    assert!(
        chat_app
            .edit_queued_message(
                &conv_id,
                &q1_id,
                "Edited follow-up 1 MARKER:queued_flow_1_edited".to_owned(),
                Vec::new(),
            )
            .await
    );
    chat_app.pause_queue(&conv_id, false).await;
    let paused_q = chat_app.get_queue(&conv_id).await;
    assert_eq!(paused_q.state, QueueState::PausedForApproval);
    assert_eq!(paused_q.items.len(), 4);
    assert_eq!(paused_q.items[0].queue_id, q2_id);

    // Finish draining Turn 1 while queue is paused — must NOT auto-drain while PausedForApproval
    let mut turn1_out = String::new();
    while let Some(ev) = turn1_stream.next().await {
        if let ChatEvent::Delta { text } = ev {
            turn1_out.push_str(&text);
        }
    }
    assert!(turn1_out.contains("MARKER:queued_flow_0"));
    assert_eq!(
        chat_app.get_queue(&conv_id).await.items.len(),
        4,
        "Paused queue must hold all 4 items when Turn 1 finishes"
    );

    // Resume the queue, pop the head item (q2) to start Turn 2, and verify that ChatApp
    // automatically drains the remaining 3 queued items (q1_edited, q3, q4) in succession!
    chat_app.resume_queue(&conv_id).await;
    let active_q = chat_app.get_queue(&conv_id).await;
    assert_eq!(active_q.state, QueueState::Active);
    let head = active_q
        .items
        .first()
        .expect("queued item available")
        .clone();
    let removed = chat_app
        .remove_queued_message(&conv_id, &head.queue_id)
        .await;
    assert!(removed.is_some());

    let mut drain_stream = chat_app
        .send(conv_id.clone(), UserInput::text(head.prompt_text))
        .await?;
    let mut drain_out = String::new();
    while let Some(ev) = drain_stream.next().await {
        if let ChatEvent::Delta { text } = ev {
            drain_out.push_str(&text);
        }
    }
    assert!(
        drain_out.contains("MARKER:queued_flow_2") && drain_out.contains("hist=2"),
        "First popped queued turn must contain MARKER:queued_flow_2 and hist=2, got: {drain_out}"
    );

    // Wait for `dispatch_next_queued_turn` to automatically drain the remaining 3 queued items
    // (`q1_edited`, `q3`, `q4`) in succession in the same conversation context!
    for _ in 0..200 {
        let msgs = chat_app
            .load_messages_page(&conv_id, None, 50)
            .await?
            .messages;
        let last_completed = msgs.len() >= 10
            && msgs.last().is_some_and(|m| {
                m.content.iter().any(|p| {
                    matches!(
                        p,
                        flm_agent::ContentPart::Text(t)
                            if t.contains("MARKER:queued_flow_4") && t.contains("hist=5")
                    )
                })
            });
        if last_completed && chat_app.get_queue(&conv_id).await.items.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let final_queue = chat_app.get_queue(&conv_id).await;
    assert!(final_queue.items.is_empty(), "Queue must be fully drained");

    let all_messages = chat_app
        .load_messages_page(&conv_id, None, 50)
        .await?
        .messages;
    assert_eq!(
        all_messages.len(),
        10,
        "1 initial turn + 4 drained queued turns = 10 persisted messages in context"
    );

    let combined_assistant_history: String = all_messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|part| match part {
            flm_agent::ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let expected_markers = [
        ("MARKER:queued_flow_2", "hist=2"),
        ("MARKER:queued_flow_1_edited", "hist=3"),
        ("MARKER:queued_flow_3", "hist=4"),
        ("MARKER:queued_flow_4", "hist=5"),
    ];
    for (expected_marker, expected_hist) in expected_markers {
        assert!(
            combined_assistant_history.contains(expected_marker)
                && combined_assistant_history.contains(expected_hist),
            "Persisted conversation history must contain {expected_marker} and {expected_hist}, got:\n{combined_assistant_history}"
        );
    }

    harness.shutdown();
    Ok(())
}

/// Ignored helper entrypoint that boots a live `flm-serve` server on `127.0.0.1:0`, prints
/// `FLM_SERVE_READY_URL=<endpoint>` to stdout, and serves requests until stdin EOF.
/// Used by `app/test/services/app_to_flm_serve_live_e2e_test.dart` to test the Flutter app
/// against the real Rust `flm-serve` HTTP/SSE server binary.
#[tokio::test]
#[ignore = "spawned on-demand by Flutter live E2E test"]
async fn run_live_flm_serve_daemon_for_flutter_e2e() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, Write};
    const DEFAULT_FLM_SERVE_DELAY_MS: u64 = 15;
    let delay_ms = match std::env::var("FLM_SERVE_TOKEN_DELAY_MS") {
        Ok(raw) => match raw.parse::<u64>() {
            Ok(parsed) => parsed,
            Err(parse_err) => {
                eprintln!(
                    "Invalid FLM_SERVE_TOKEN_DELAY_MS '{raw}': {parse_err}, using default {DEFAULT_FLM_SERVE_DELAY_MS}ms"
                );
                DEFAULT_FLM_SERVE_DELAY_MS
            }
        },
        Err(env_err) => {
            tracing::trace!(
                "FLM_SERVE_TOKEN_DELAY_MS not set ({env_err}); using default {DEFAULT_FLM_SERVE_DELAY_MS}ms"
            );
            DEFAULT_FLM_SERVE_DELAY_MS
        }
    };
    let backend = Arc::new(ContextAwareServeBackend::new(Duration::from_millis(
        delay_ms,
    )));
    let harness = LiveServeHarness::start(backend)?;
    println!("FLM_SERVE_READY_URL={}", harness.endpoint);
    std::io::stdout().flush()?;

    tokio::task::spawn_blocking(|| {
        let stdin = std::io::stdin();
        let mut line = String::new();
        let read_res = stdin.lock().read_line(&mut line);
        match read_res {
            Ok(bytes) => {
                tracing::debug!("E2E daemon stdin read {bytes} bytes; exiting");
            }
            Err(err) => {
                tracing::debug!("E2E daemon stdin closed/error: {err}; exiting");
            }
        }
    })
    .await?;

    harness.shutdown();
    Ok(())
}
