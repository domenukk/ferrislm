// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! V5 integration tests for `L182.D` `flm-serve` remediations:
//! - `P0-4`: `/ws/v1/chat` concurrent mid-stream `Stop` cancellation (`FinishReason::Cancelled`)
//!   and non-stubbed `Approval` resolution (explicit error when unattached / no pending approval).
//! - `P0-6`: `RemoteBackend::model_id()` & `available_models()`.
//! - `P0-8`: `enforce_authenticated_key_policy` fail-closed on invalid `key_ring()` +
//!   `/v1/flm/slash` attached `ChatApp` error propagation.
//! - `P0-10`: `ServeAgentBackendAdapter` non-blocking streaming via `spawn_blocking` + template
//!   rendering + parameter forwarding, and typed `format_flm_lifecycle_event_payload`.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_agent::{
    GenerateRequest, InferenceBackend as AgentInferenceBackend, Message, Role, SessionId,
    TokenCount, TokenEvent, ToolChoice, ToolName, ToolSpec,
};
use flm_chat::{ChatEvent, FinishReason};
use flm_common::GenerationConfig;
use flm_serve::{
    AppState, InferenceBackend, RemoteBackend, RemoteConfig, ServeConfig, Server,
    api::{
        chat::handle_chat_completions,
        flm_slash::ServeAgentBackendAdapter,
        sse_buffer_pool::{SseChunkMetadata, format_flm_lifecycle_event_payload},
    },
    auth_keys::AuthenticatedClient,
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor, StreamGenerationOptions,
    },
};
use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message as TungsteniteMessage;
use tower::ServiceExt;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const SLOW_WS_TOTAL_TOKENS: usize = 80;
const SLOW_WS_TOKEN_DELAY_MS: u64 = 25;

#[derive(Debug)]
struct SlowCancellableWsBackend {
    model_name: String,
    tokens_emitted: AtomicUsize,
    saw_cancel: AtomicBool,
    captured_prompt: Mutex<Option<String>>,
    captured_session_id: Mutex<Option<String>>,
    captured_tool_choice: Mutex<Option<String>>,
    captured_tool_names: Mutex<Vec<String>>,
    captured_temperature: Mutex<Option<f64>>,
    captured_top_p: Mutex<Option<f64>>,
}

impl SlowCancellableWsBackend {
    fn new() -> Self {
        Self {
            model_name: "ws-cancel-test-model".to_owned(),
            tokens_emitted: AtomicUsize::new(0),
            saw_cancel: AtomicBool::new(false),
            captured_prompt: Mutex::new(None),
            captured_session_id: Mutex::new(None),
            captured_tool_choice: Mutex::new(None),
            captured_tool_names: Mutex::new(Vec::new()),
            captured_temperature: Mutex::new(None),
            captured_top_p: Mutex::new(None),
        }
    }
}

impl InferenceBackend for SlowCancellableWsBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let len = u32::try_from(prompt.split_whitespace().count().max(1)).unwrap_or(1);
        Ok((1..=len).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut full = String::new();
        for idx in 0..SLOW_WS_TOTAL_TOKENS {
            let tok = format!("tok{idx} ");
            full.push_str(&tok);
            self.tokens_emitted.fetch_add(1, Ordering::AcqRel);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            if callback(&tok, tok_id)? {
                std::thread::sleep(Duration::from_millis(SLOW_WS_TOKEN_DELAY_MS));
            } else {
                self.saw_cancel.store(true, Ordering::Release);
                return Ok(full);
            }
        }
        Ok(full)
    }

    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        *self
            .captured_prompt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(prompt.to_owned());
        *self
            .captured_session_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            opts.session_id.map(str::to_owned);
        *self
            .captured_tool_choice
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            opts.tool_choice.map(str::to_owned);
        *self
            .captured_tool_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            opts.tools.iter().map(|t| t.name.clone()).collect();
        if let Some(cfg) = opts.config {
            *self
                .captured_temperature
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cfg.temperature);
            *self
                .captured_top_p
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cfg.top_p);
        }
        let mut out = String::new();
        for (idx, piece) in ["hello", " ", "world"].iter().enumerate() {
            out.push_str(piece);
            let tid = u32::try_from(idx + 1).unwrap_or(1);
            if !callback(piece, tid)? {
                break;
            }
        }
        Ok(out)
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn adapter_name(&self) -> String {
        "test-adapter".to_owned()
    }
}

#[tokio::test]
async fn test_l182d_p0_4_ws_mid_stream_stop_cancels_and_approval_never_fabricates() -> TestResult {
    let backend = Arc::new(SlowCancellableWsBackend::new());
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let cfg = ServeConfig {
        port: 0,
        ..ServeConfig::default()
    };
    let server = Server::bind("127.0.0.1:0", dyn_backend, cfg)?;
    let addr = server.local_addr()?;
    let server_handle = tokio::spawn(async move { server.run().await });

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (ws_stream, _resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    let (mut write, mut read) = ws_stream.split();

    // 1. Start a slow turn over /ws/v1/chat, wait for 2 deltas, then send mid-stream `Stop`
    let send_frame = serde_json::json!({
        "type": "send",
        "conversation": "conv_cancel_test",
        "input": { "text": "Stream many tokens", "attachments": [] }
    });
    write
        .send(TungsteniteMessage::Text(send_frame.to_string().into()))
        .await?;

    let mut deltas_received = 0usize;
    let mut saw_cancelled_done = false;
    while let Some(msg_res) = read.next().await {
        let msg = msg_res?;
        let text = msg.to_text()?;
        let event: ChatEvent = serde_json::from_str(text)?;
        match event {
            ChatEvent::Delta { .. } => {
                deltas_received += 1;
                if deltas_received == 2 {
                    let stop_frame = serde_json::json!({ "type": "stop", "turn": "active" });
                    write
                        .send(TungsteniteMessage::Text(stop_frame.to_string().into()))
                        .await?;
                }
            }
            ChatEvent::Done { reason, .. } => {
                assert_eq!(
                    reason,
                    FinishReason::Cancelled,
                    "mid-stream Stop must terminate turn with FinishReason::Cancelled"
                );
                saw_cancelled_done = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_cancelled_done, "must receive Done {{ Cancelled }}");
    assert!(
        backend.saw_cancel.load(Ordering::Acquire),
        "backend cancellation token must fire promptly on mid-stream Stop"
    );
    assert!(
        backend.tokens_emitted.load(Ordering::Acquire) < SLOW_WS_TOTAL_TOKENS.div_euclid(2),
        "mid-stream Stop must abort generation well before full stream completion"
    );

    // 2. Sending `approval` with no attached ChatApp / pending approval must return explicit Error
    //    and NEVER fabricate a ToolResult
    let approval_frame = serde_json::json!({
        "type": "approval",
        "id": "call_nonexistent_99",
        "decision": "allow_once"
    });
    write
        .send(TungsteniteMessage::Text(approval_frame.to_string().into()))
        .await?;
    let next_msg = read
        .next()
        .await
        .ok_or("expected error event for unattached approval")??;
    let approval_ev: ChatEvent = serde_json::from_str(next_msg.to_text()?)?;
    assert!(
        matches!(approval_ev, ChatEvent::Error(_)),
        "unattached approval must return ChatEvent::Error, got: {approval_ev:?}"
    );

    server_handle.abort();
    Ok(())
}

#[tokio::test]
async fn test_l182d_p0_6_p0_8_p0_10_remote_models_key_ring_fail_closed_adapter_and_sse_struct()
-> TestResult {
    // 1. P0-6: RemoteBackend::model_id() and available_models()
    let remote_cfg = RemoteConfig::builder("http://127.0.0.1:11434")
        .model_name("remote-llama-70b")
        .build()?;
    let remote = RemoteBackend::new(remote_cfg)?;
    assert_eq!(remote.model_id(), "remote-llama-70b");
    let remote_models = remote.available_models();
    assert_eq!(remote_models.len(), 1);
    assert_eq!(
        remote_models
            .first()
            .and_then(|v| v.get("id"))
            .and_then(serde_json::Value::as_str),
        Some("remote-llama-70b")
    );

    // 2. P0-8: POST /v1/chat/completions fails CLOSED (500) when AuthenticatedClient is present
    //    and state.key_ring() is invalid/corrupt instead of silently skipping per-key quotas!
    let backend = Arc::new(SlowCancellableWsBackend::new());
    let bad_key_cfg = ServeConfig {
        api_key: Some("tenant-a:".to_owned()),
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend.clone(), bad_key_cfg));
    match state.key_ring() {
        Ok(ring) => {
            return Err(format!(
                "test setup requires state.key_ring() to be Err, got {} keys",
                ring.len()
            )
            .into());
        }
        Err(err) => {
            assert_ne!(err.to_string(), "");
        }
    }
    let router = axum::Router::new()
        .route(
            "/v1/chat/completions",
            axum::routing::post(handle_chat_completions),
        )
        .with_state(state);
    let mut req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "ws-cancel-test-model",
                "messages": [{ "role": "user", "content": "hi" }]
            })
            .to_string(),
        ))?;
    req.extensions_mut()
        .insert(AuthenticatedClient("tenant-a".to_owned()));
    let resp = router.oneshot(req).await?;
    assert_eq!(
        resp.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "broken key_ring() must fail CLOSED (500) for authenticated clients instead of bypassing quotas"
    );

    // 3. P0-10: ServeAgentBackendAdapter renders via chat template and forwards tools/sampling/session
    let adapter = ServeAgentBackendAdapter::new(backend.clone());
    assert_eq!(adapter.model_id(), "ws-cancel-test-model");
    let mut handle = adapter
        .generate(GenerateRequest {
            messages: vec![Message::new(Role::User, "Check weather")],
            temperature: 0.25,
            top_p: 0.88,
            max_tokens: Some(TokenCount::new(32)),
            session_id: Some(SessionId::new("sess-adapter-42")),
            tools: vec![ToolSpec::new(
                ToolName::new("get_weather"),
                "Fetch weather".to_owned(),
                serde_json::json!({ "type": "object", "properties": {} }),
            )],
            tool_choice: Some(ToolChoice::Required),
            enable_thinking: Some(true),
            ..GenerateRequest::default()
        })
        .await
        .map_err(|e| format!("adapter generate failed: {e}"))?;

    let mut streamed = String::new();
    let mut saw_finish = false;
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(chunk) => streamed.push_str(&chunk),
            TokenEvent::Finish => {
                saw_finish = true;
                break;
            }
            TokenEvent::Error(err) => return Err(format!("unexpected stream error: {err}").into()),
            _ => {}
        }
    }
    assert!(saw_finish);
    assert_eq!(streamed, "hello world");
    let prompt_seen = backend
        .captured_prompt
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .ok_or("expected captured prompt")?;
    assert!(
        prompt_seen.contains("<|im_start|>"),
        "ServeAgentBackendAdapter must render messages via backend chat template, got: {prompt_seen}"
    );
    assert_eq!(
        backend
            .captured_session_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref(),
        Some("sess-adapter-42")
    );
    assert_eq!(
        backend
            .captured_tool_choice
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref(),
        Some("required")
    );
    assert_eq!(
        backend
            .captured_tool_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        &["get_weather".to_owned()]
    );
    let captured_temp = backend
        .captured_temperature
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ok_or("expected captured temperature")?;
    assert!((captured_temp - 0.25).abs() < 1e-5);
    let captured_top_p = backend
        .captured_top_p
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ok_or("expected captured top_p")?;
    assert!((captured_top_p - 0.88).abs() < 1e-5);

    // 4. P0-10: Typed format_flm_lifecycle_event_payload prevents reserved key collision
    let mut fields = serde_json::Map::new();
    fields.insert(
        "id".to_owned(),
        serde_json::Value::String("spoofed-id".to_owned()),
    );
    fields.insert(
        "phase".to_owned(),
        serde_json::Value::String("prefill".to_owned()),
    );
    let meta = SseChunkMetadata {
        id: "chatcmpl-real",
        created: 1_700_000_000,
        model: "ws-cancel-test-model",
    };
    let json_str = format_flm_lifecycle_event_payload(&meta, "flm.prefill", fields);
    let parsed: serde_json::Value = serde_json::from_str(&json_str)?;
    assert_eq!(parsed["id"], "chatcmpl-real");
    assert_eq!(parsed["type"], "flm.prefill");
    assert_eq!(parsed["phase"], "prefill");
    assert_eq!(parsed["choices"][0]["index"], 0);
    Ok(())
}
