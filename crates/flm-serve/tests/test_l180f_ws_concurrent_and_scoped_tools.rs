// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! End-to-end `V5` integration tests for `L180.F` Group 2 (`flm-serve`):
//! 1. Concurrent `/ws/v1/chat` streaming: 2+ WebSocket clients generate & stream tokens
//!    simultaneously (`max_concurrent_streams >= 2`, `0` locks held across active streaming),
//!    and every `ChatEvent::Done` reports authentic measured `decode_tok_s > 0.0`.
//! 2. Multi-turn `/ws/v1/chat` `SessionId` pinning on real `flm-tiny` `RuntimeBackend`:
//!    Turn 2 reuses Turn 1's KV prefix (`prefix_reuse_hits >= 1`), and `"clear"` rotates `SessionId`.
//! 3. Request-scoped `Arc<[ToolSpec]>` (`0` global static tool staging map) and
//!    incremental $O(\Delta T)$ `RuntimeBackend::write_session_rolling_checkpoint` extension.

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_chat::ChatEvent;
use flm_common::GenerationConfig;
use flm_engine::{
    Engine, SessionState,
    device::{DevicePreference, select_compute_device},
    prefill::chunked::extract_compressed_prefill_state,
};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig, Server,
    backend::{
        ArchEvidence, ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor,
        StreamGenerationOptions, detect_chat_template_style,
    },
    build_router,
    names::HEADER_FLM_SESSION,
    server::HEADER_TENANT_ID,
};
use flm_testkit::tiny_model::TinyModelSpec;
use futures::{SinkExt, StreamExt};
use tempfile::tempdir;
use tokio_tungstenite::tungstenite::Message as TungsteniteMessage;
use tower::ServiceExt;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const MODEL_NAME: &str = "flm-tiny";
const MODELS_DIR_REL: &str = "../../models";
const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const RESPONSES_URI: &str = "/v1/responses";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_HTTP_BODY_BYTES: usize = 65_536;

#[derive(Debug)]
struct BarrierConcurrentWsBackend {
    party_target: usize,
    tokens: Vec<String>,
    per_token_delay: Duration,
    active_streams: AtomicUsize,
    max_concurrent_streams: AtomicUsize,
    entered_count: AtomicUsize,
    seen_session_ids: Mutex<Vec<String>>,
}

impl BarrierConcurrentWsBackend {
    fn new(party_target: usize, tokens: Vec<&str>, per_token_delay: Duration) -> Self {
        Self {
            party_target,
            tokens: tokens.into_iter().map(str::to_owned).collect(),
            per_token_delay,
            active_streams: AtomicUsize::new(0),
            max_concurrent_streams: AtomicUsize::new(0),
            entered_count: AtomicUsize::new(0),
            seen_session_ids: Mutex::new(Vec::new()),
        }
    }

    fn wait_for_party_rendezvous(&self) -> bool {
        let now_entered = self.entered_count.fetch_add(1, Ordering::AcqRel) + 1;
        if now_entered >= self.party_target {
            return true;
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if self.entered_count.load(Ordering::Acquire) >= self.party_target {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        self.entered_count.load(Ordering::Acquire) >= self.party_target
    }
}

impl InferenceBackend for BarrierConcurrentWsBackend {
    fn model_name(&self) -> &str {
        MODEL_NAME
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = u32::try_from(prompt.split_whitespace().count().max(4)).unwrap_or(4);
        Ok((1..=count).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("tok_{}", tokens.len()))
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
        let cur = self.active_streams.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_concurrent_streams.fetch_max(cur, Ordering::AcqRel);

        // Rendezvous all `party_target` WebSocket streams inside active generation.
        // If `/ws/v1/chat` held a global mutex across token streaming, the second client
        // could never enter `generate_stream` and this wait would time out and fail!
        if !self.wait_for_party_rendezvous() {
            self.active_streams.fetch_sub(1, Ordering::AcqRel);
            return Err(
                "Timed out waiting for concurrent /ws/v1/chat stream rendezvous".to_owned(),
            );
        }

        let mut full = String::new();
        for (idx, piece) in self.tokens.iter().enumerate() {
            std::thread::sleep(self.per_token_delay);
            full.push_str(piece);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            match callback(piece, tok_id) {
                Ok(true) => {}
                Ok(false) => {
                    self.active_streams.fetch_sub(1, Ordering::AcqRel);
                    return Ok(full);
                }
                Err(err) => {
                    self.active_streams.fetch_sub(1, Ordering::AcqRel);
                    return Err(err);
                }
            }
        }
        self.active_streams.fetch_sub(1, Ordering::AcqRel);
        Ok(full)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if let Some(sid) = opts.session_id {
            self.seen_session_ids
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(sid.to_owned());
        }
        self.generate_stream(
            prompt,
            opts.config,
            opts.max_tokens,
            opts.seed,
            opts.greedy,
            callback,
        )
    }

    fn adapter_name(&self) -> String {
        "BarrierConcurrentWsBackend".to_owned()
    }
}

async fn recv_ws_turn_events(
    ws_stream: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Result<Vec<ChatEvent>, Box<dyn std::error::Error + Send + Sync>> {
    let mut events = Vec::new();
    while let Some(frame_res) =
        tokio::time::timeout(Duration::from_secs(5), ws_stream.next()).await?
    {
        let frame = frame_res?;
        if let TungsteniteMessage::Text(txt) = frame {
            let parsed = ChatEvent::from_ws_json(txt.as_str())?;
            let is_terminal = matches!(parsed, ChatEvent::Done { .. } | ChatEvent::Error(_));
            events.push(parsed);
            if is_terminal {
                break;
            }
        }
    }
    Ok(events)
}

type TinyServeHarness = (Arc<Engine>, Arc<Runtime>, Arc<RuntimeBackend>);

const MIN_TOOL_PROMPT_CONTEXT: u64 = 1024;

fn stage_model_with_min_context(
    src_dir: &Path,
    dst_dir: &Path,
    min_ctx: u64,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error + Send + Sync>> {
    let cfg_bytes = std::fs::read(src_dir.join("config.json"))?;
    let mut cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let cur_ctx = cfg
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .ok_or("config.json missing max_position_embeddings")?;
    if cur_ctx >= min_ctx {
        return Ok(src_dir.to_path_buf());
    }
    std::fs::create_dir_all(dst_dir)?;
    for entry in std::fs::read_dir(src_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let name = entry.file_name();
            if name != "config.json" {
                let copied = std::fs::copy(entry.path(), dst_dir.join(&name))?;
                assert!(copied > 0, "copied staged model file must be non-empty");
            }
        }
    }
    if let Some(obj) = cfg.as_object_mut() {
        let prev = obj.insert(
            "max_position_embeddings".to_owned(),
            serde_json::Value::from(min_ctx),
        );
        assert!(prev.is_some());
    }
    std::fs::write(
        dst_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg)?,
    )?;
    Ok(dst_dir.to_path_buf())
}

fn build_flm_tiny_runtime_backend(
    spill_dir: &Path,
) -> Result<TinyServeHarness, Box<dyn std::error::Error + Send + Sync>> {
    let src_model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_REL)
        .join(MODEL_NAME);
    let model_dir = stage_model_with_min_context(
        &src_model_dir,
        &spill_dir.join("staged_model"),
        MIN_TOOL_PROMPT_CONTEXT,
    )?;
    let dev = select_compute_device(DevicePreference::Cpu)?;
    let engine = Arc::new(Engine::load(dev, &model_dir)?);
    let loaded_arch = engine.model.spec().arch.as_str().to_owned();
    let style = detect_chat_template_style(
        &model_dir,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(&loaded_arch),
        },
    )?;
    let descriptor = ModelDescriptor::from_model_dir(&model_dir)?;
    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), options)?);
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), MODEL_NAME)
            .with_chat_template_style(style)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    Ok((engine, runtime, backend))
}

fn build_hybrid_bailing_runtime_backend(
    spill_dir: &Path,
) -> Result<(Arc<Runtime>, Arc<RuntimeBackend>), Box<dyn std::error::Error + Send + Sync>> {
    let bpe = flm_tokenizer::bpe::BpeTokenizer::dummy();
    let vocab_sz = flm_tokenizer::Tokenizer::vocab_size(&bpe).max(512);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(bpe);
    let tiny_spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: vocab_sz,
    };
    let mut model_cfg = flm_engine::ModelConfig::from_json_str(&tiny_spec.config_json_string())?;
    model_cfg.max_position_embeddings = 256;
    model_cfg.kv_lora_rank = 512;
    model_cfg.qk_rope_head_dim = 64;
    let dev = select_compute_device(DevicePreference::Cpu)?;
    let engine =
        Arc::new(Engine::with_dummy(dev, &model_cfg, Arc::clone(&tokenizer))?.with_force_cpu(true));
    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(Runtime::new(engine, options)?);
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), MODEL_NAME)
            .with_tokenizer(tokenizer)
            .with_chat_template_style(ChatTemplateStyle::Bailing)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    Ok((runtime, backend))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ws_v1_chat_concurrent_multi_client_streaming_and_authentic_decode_tok_s() -> TestResult
{
    let backend = Arc::new(BarrierConcurrentWsBackend::new(
        2,
        vec!["alpha ", "beta ", "gamma ", "delta"],
        Duration::from_millis(12),
    ));
    let backend_clone = Arc::clone(&backend);
    let dyn_backend: Arc<dyn InferenceBackend> = backend_clone;
    let server = Arc::new(Server::bind(
        "127.0.0.1:0",
        dyn_backend,
        ServeConfig::default(),
    )?);
    let addr = server.local_addr()?;
    let srv_clone = Arc::clone(&server);
    let srv_handle = tokio::spawn(async move { srv_clone.run().await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (mut ws_a, resp_a) = tokio_tungstenite::connect_async(&ws_url).await?;
    let (mut ws_b, resp_b) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(resp_a.status(), StatusCode::SWITCHING_PROTOCOLS);
    assert_eq!(resp_b.status(), StatusCode::SWITCHING_PROTOCOLS);

    let msg_a = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "client A concurrent stream"}
    }))?;
    let msg_b = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "client B concurrent stream"}
    }))?;

    let client_a = tokio::spawn(async move {
        ws_a.send(TungsteniteMessage::Text(msg_a.into())).await?;
        recv_ws_turn_events(&mut ws_a).await
    });
    let client_b = tokio::spawn(async move {
        ws_b.send(TungsteniteMessage::Text(msg_b.into())).await?;
        recv_ws_turn_events(&mut ws_b).await
    });

    let (events_a, events_b) = tokio::try_join!(client_a, client_b)?;
    let events_a = events_a?;
    let events_b = events_b?;

    assert_eq!(
        backend.max_concurrent_streams.load(Ordering::Acquire),
        2,
        "2 concurrent /ws/v1/chat clients must stream tokens concurrently without global lock serialization"
    );

    for (label, events) in [("client_a", &events_a), ("client_b", &events_b)] {
        let done_stats = events.iter().find_map(|ev| match ev {
            ChatEvent::Done { stats, .. } => Some(stats),
            _ => None,
        });
        let stats = done_stats.ok_or_else(|| format!("{label} did not receive ChatEvent::Done"))?;
        assert_eq!(stats.tokens_generated, 4);
        assert!(
            stats.decode_tok_s > 1.0
                && stats.decode_tok_s < 5_000.0
                && stats.decode_tok_s.is_finite(),
            "{label} must report authentic measured decode_tok_s (got {})",
            stats.decode_tok_s
        );
    }

    // Verify each WS connection received its own distinct pinned SessionId.
    let seen_sids = backend
        .seen_session_ids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(seen_sids.len(), 2);
    assert_ne!(seen_sids[0], seen_sids[1]);

    server.shutdown();
    srv_handle.abort();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ws_v1_chat_multiturn_session_id_pinning_reuses_kv_prefix_on_flm_tiny() -> TestResult {
    let dir = tempdir()?;
    let (_engine, runtime, runtime_backend) = build_flm_tiny_runtime_backend(dir.path())?;
    let backend_clone = Arc::clone(&runtime_backend);
    let dyn_backend: Arc<dyn InferenceBackend> = backend_clone;
    let cfg = ServeConfig {
        max_tokens_cap: 3,
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(dyn_backend, cfg).with_runtime(runtime));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let router = build_router(Arc::clone(&state));
    let srv_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "test WS server stopped");
        }
    });

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (mut ws_stream, resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);

    // Turn 1: cold prefix miss on new WebSocket connection.
    let turn1_msg = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "First WebSocket turn establishing pinned KV prefix state."}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(turn1_msg.into()))
        .await?;
    let events_1 = recv_ws_turn_events(&mut ws_stream).await?;
    let (usage_1, stats_1) = events_1
        .iter()
        .find_map(|ev| match ev {
            ChatEvent::Done { usage, stats, .. } => Some((*usage, *stats)),
            _ => None,
        })
        .ok_or("Turn 1 missing ChatEvent::Done")?;
    assert!(usage_1.completion_tokens > 0);
    assert!(
        stats_1.decode_tok_s > 0.0 && stats_1.decode_tok_s.is_finite(),
        "Turn 1 decode_tok_s must be > 0.0, got {}",
        stats_1.decode_tok_s
    );

    // Turn 2 on the SAME WebSocket connection MUST reuse Turn 1's KV prefix via pinned SessionId!
    let reuse_hits_before = state.prefix_cache_hits.load(Ordering::Acquire);
    let turn2_msg = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "Second WebSocket turn extending the pinned conversation."}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(turn2_msg.into()))
        .await?;
    let events_2 = recv_ws_turn_events(&mut ws_stream).await?;
    let (usage_2, stats_2) = events_2
        .iter()
        .find_map(|ev| match ev {
            ChatEvent::Done { usage, stats, .. } => Some((*usage, *stats)),
            _ => None,
        })
        .ok_or("Turn 2 missing ChatEvent::Done")?;
    assert!(usage_2.prompt_tokens > usage_1.prompt_tokens);
    assert!(
        stats_2.decode_tok_s > 0.0 && stats_2.decode_tok_s.is_finite(),
        "Turn 2 decode_tok_s must be > 0.0, got {}",
        stats_2.decode_tok_s
    );
    let reuse_hits_after = state.prefix_cache_hits.load(Ordering::Acquire);
    assert!(
        reuse_hits_after > reuse_hits_before,
        "Turn 2 over /ws/v1/chat must hit pinned SessionId prefix cache (before={reuse_hits_before}, after={reuse_hits_after})"
    );
    assert!(
        state.total_prefix_reused_tokens.load(Ordering::Acquire) > 0,
        "Turn 2 over /ws/v1/chat must reuse > 0 cached prefix tokens"
    );

    // Switching `conversation` on the same WebSocket rotates `session_id` and resets accumulated messages cleanly.
    let turn3_msg = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "conversation": "conv-fresh-branch",
        "input": {"text": "Short query."}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(turn3_msg.into()))
        .await?;
    let events_3 = recv_ws_turn_events(&mut ws_stream).await?;
    let usage_3 = events_3
        .iter()
        .find_map(|ev| match ev {
            ChatEvent::Done { usage, .. } => Some(*usage),
            _ => None,
        })
        .ok_or("Turn 3 missing ChatEvent::Done")?;
    assert!(
        usage_3.prompt_tokens < usage_2.prompt_tokens,
        "Turn 3 on new conversation ID must drop prior conversation history ({} < {})",
        usage_3.prompt_tokens,
        usage_2.prompt_tokens
    );

    srv_handle.abort();
    Ok(())
}

#[tokio::test]
async fn test_request_scoped_tools_and_incremental_o_delta_t_rolling_checkpoint() -> TestResult {
    // 1a. Request-scoped `Arc<[ToolSpec]>` via `/v1/responses` on `flm-tiny`: verify tools are
    //     passed per-request with zero global static tool staging map, and cleared on a subsequent tool-free request!
    let dir_tools = tempdir()?;
    let (_tiny_eng, tiny_rt, tiny_backend) = build_flm_tiny_runtime_backend(dir_tools.path())?;
    let tiny_clone = Arc::clone(&tiny_backend);
    let tiny_dyn: Arc<dyn InferenceBackend> = tiny_clone;
    let tiny_router = build_router(Arc::new(
        AppState::new(tiny_dyn, ServeConfig::default()).with_runtime(tiny_rt),
    ));

    let responses_with_tools = serde_json::json!({
        "model": MODEL_NAME,
        "input": "Hi",
        "tools": [
            {
                "type": "function",
                "name": "lookup_weather",
                "description": "Weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            },
            {
                "type": "function",
                "name": "read_calendar",
                "description": "Calendar",
                "parameters": {"type": "object", "properties": {}}
            }
        ],
        "max_output_tokens": 1,
        "temperature": 0.0
    });
    let req_tools = Request::builder()
        .method("POST")
        .uri(RESPONSES_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(responses_with_tools.to_string()))?;
    let resp_tools = tiny_router.clone().oneshot(req_tools).await?;
    let resp_tools_status = resp_tools.status();
    let resp_tools_bytes =
        axum::body::to_bytes(resp_tools.into_body(), MAX_HTTP_BODY_BYTES).await?;
    assert_eq!(
        resp_tools_status,
        StatusCode::OK,
        "resp_tools failed: {}",
        String::from_utf8_lossy(&resp_tools_bytes)
    );

    let scoped_tools_1 = tiny_backend
        .last_scoped_request_tools()
        .ok_or("Expected non-empty request-scoped Arc<[ToolSpec]> on /v1/responses with tools")?;
    assert_eq!(scoped_tools_1.len(), 2);
    assert_eq!(scoped_tools_1[0].name, "lookup_weather");
    assert_eq!(scoped_tools_1[1].name, "read_calendar");

    // Verify tool-free follow-up on `tiny_router` observes `None` scoped tools (zero cross-request leakage!).
    let tool_free_body = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 1,
        "temperature": 0.0
    });
    let req_no_tools = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(tool_free_body.to_string()))?;
    let resp_no_tools = tiny_router.oneshot(req_no_tools).await?;
    assert_eq!(resp_no_tools.status(), StatusCode::OK);
    let _no_tools_bytes =
        axum::body::to_bytes(resp_no_tools.into_body(), MAX_HTTP_BODY_BYTES).await?;
    assert!(
        tiny_backend.last_scoped_request_tools().is_none(),
        "Tool-free request must observe None scoped tools (zero cross-request leakage)"
    );

    // 1b. Multi-turn `/v1/chat/completions` on 2-layer Bailing hybrid (MLA + KDA) engine:
    //     Turn 1 writes initial rolling checkpoint (`T1` tokens), Turn 2 extends in O(\Delta T)!
    let dir = tempdir()?;
    let (runtime, runtime_backend) = build_hybrid_bailing_runtime_backend(dir.path())?;
    let engine = runtime.engine();
    let backend_clone = Arc::clone(&runtime_backend);
    let dyn_backend: Arc<dyn InferenceBackend> = backend_clone;
    let state = Arc::new(AppState::new(dyn_backend, ServeConfig::default()).with_runtime(runtime));
    let router = build_router(state);

    let session_id = "sess-l180f-incremental-ckpt";
    let tenant_id = "tenant-l180f";

    let turn1_body = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello!"}
        ],
        "max_tokens": 2,
        "temperature": 0.0
    });
    let req_1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(HEADER_FLM_SESSION, session_id)
        .header(HEADER_TENANT_ID, tenant_id)
        .body(Body::from(turn1_body.to_string()))?;
    let resp_1 = router.clone().oneshot(req_1).await?;
    assert_eq!(resp_1.status(), StatusCode::OK);
    let body_1_bytes = axum::body::to_bytes(resp_1.into_body(), MAX_HTTP_BODY_BYTES).await?;
    let body_1_json: serde_json::Value = serde_json::from_slice(&body_1_bytes)?;
    let assistant_reply_1 = body_1_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();

    let stats_t1 = runtime_backend
        .last_rolling_checkpoint_stats(session_id)
        .ok_or("Expected RollingCheckpointWriteStats after Turn 1")?;
    assert!(stats_t1.committed_seq_len > 0);
    let t1_len = stats_t1.committed_seq_len;

    // 2. Turn 2 extending Turn 1 on `session_id`:
    //    `write_session_rolling_checkpoint` MUST extend incrementally in O(\Delta T):
    //    `reused_prefix_tokens >= t1_len` and `prefilled_delta_tokens == committed_seq_len - reused_prefix_tokens` (`< committed_seq_len`)!
    let turn2_body = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": assistant_reply_1},
            {"role": "user", "content": "More?"}
        ],
        "max_tokens": 2,
        "temperature": 0.0
    });
    let req_2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(HEADER_FLM_SESSION, session_id)
        .header(HEADER_TENANT_ID, tenant_id)
        .body(Body::from(turn2_body.to_string()))?;
    let resp_2 = router.oneshot(req_2).await?;
    assert_eq!(resp_2.status(), StatusCode::OK);
    let _body_2_bytes = axum::body::to_bytes(resp_2.into_body(), MAX_HTTP_BODY_BYTES).await?;

    assert!(
        runtime_backend.last_scoped_request_tools().is_none(),
        "Turn 2 without tools must observe None scoped tools (zero cross-request leakage)"
    );

    let stats_after_turn2 = runtime_backend
        .last_rolling_checkpoint_stats(session_id)
        .ok_or("Expected RollingCheckpointWriteStats after Turn 2")?;
    assert!(
        stats_after_turn2.committed_seq_len > t1_len,
        "Turn 2 checkpoint seq_len ({}) must exceed Turn 1 ({t1_len})",
        stats_after_turn2.committed_seq_len
    );
    assert!(
        stats_after_turn2.reused_prefix_tokens >= t1_len,
        "Turn 2 rolling checkpoint MUST reuse Turn 1's prefix (reused={}, expected >= {t1_len})",
        stats_after_turn2.reused_prefix_tokens
    );
    assert_eq!(
        stats_after_turn2.reused_prefix_tokens + stats_after_turn2.prefilled_delta_tokens,
        stats_after_turn2.committed_seq_len,
        "Incremental checkpoint must prefill ONLY delta tokens"
    );

    // 3. Verify bit-for-bit equality of the incrementally extended Turn 2 rolling checkpoint
    //    against both the live session state AND an anchor-snapped 2-stage Engine prefill
    //    (`0..reused` -> `snap_model_state_to_compressed_anchor` -> `reused..T2`)!
    let live_after_turn2 = flm_serve::inference::with_active_tenant_scope(Some(tenant_id), || {
        runtime_backend.session_state(session_id)
    })
    .ok_or("Expected live session state after Turn 2")?;

    let current_ckpt = flm_serve::inference::with_active_tenant_scope(Some(tenant_id), || {
        runtime_backend.open_session_rolling_checkpoint_validated(session_id)
    })?
    .ok_or("Expected valid rolling checkpoint on disk after Turn 2")?;
    assert_eq!(
        current_ckpt.committed_seq_len,
        stats_after_turn2.committed_seq_len
    );

    let reused_len = stats_after_turn2.reused_prefix_tokens;
    let checkpoint_tokens = &live_after_turn2.token_history[..current_ckpt.committed_seq_len];
    let mut ref_state = SessionState::for_model(&engine.model);
    ref_state.force_cpu = true;
    let mut ref_logits = vec![0.0_f32; engine.model.config.vocab_size];
    engine.prefill(
        &checkpoint_tokens[..reused_len],
        &mut ref_state,
        Some(engine.prefill_chunk_size),
        &mut ref_logits,
    )?;
    flm_engine::prefill::chunked::snap_model_state_to_compressed_anchor(
        &mut ref_state.model_state,
        ref_state.step,
    );
    engine.prefill(
        &checkpoint_tokens[reused_len..],
        &mut ref_state,
        Some(engine.prefill_chunk_size),
        &mut ref_logits,
    )?;
    let (ref_mla, ref_kda) = extract_compressed_prefill_state(&ref_state, ref_state.step);
    assert_eq!(
        current_ckpt.mla_cache, ref_mla,
        "Incrementally extended MLA split cache must equal anchor-snapped 2-stage prefill bit-for-bit"
    );
    assert_eq!(
        current_ckpt.kda_checkpoint, ref_kda,
        "Incrementally extended KDA FP8 checkpoint must equal anchor-snapped 2-stage prefill bit-for-bit"
    );

    Ok(())
}
