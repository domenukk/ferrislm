// verification-level: V5
//! Regression tests for `L180.F` in `flm-serve`:
//! 1. CORS allows `Method::PUT`, mirrors `x-flm-completion-id` / `last-event-id` / `authorization`
//!    on preflight, and exposes `x-flm-completion-id`, `x-flm-stream-id`, and `last-event-id`.
//! 2. `/ws/v1/chat` does not hold `AppState::inference_lock` across token generation (allowing
//!    concurrent WebSocket turns to overlap), keeps `session_id` pinned across turns on the same
//!    socket/conversation while rotating cleanly on conversation switch, and computes `decode_tok_s`
//!    from real measured token arrival elapsed time rather than total turn time including TTFT.
//! 3. `RuntimeBackend::write_session_rolling_checkpoint` performs incremental `O(\Delta T)` prefix
//!    extension on turn `k >= 2` (avoiding `O(T^2)` full re-prefill) and matches a cold single-pass
//!    prefill over the full history.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{HeaderName, Method, Request, StatusCode, header},
};
use flm_chat::{ChatEvent, UserInput};
use flm_common::GenerationConfig;
use flm_engine::{
    Engine,
    device::{DevicePreference, select_compute_device},
};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    api::replay_hub::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, HEADER_STREAM_ID},
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor, StreamGenerationOptions,
    },
    build_router,
    names::{HEADER_FLM_SESSION, ORIGIN_LOCALHOST},
    server::HEADER_TENANT_ID,
};
use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message as TungsteniteMsg;
use tower::ServiceExt;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const TINY_MODEL_REL_PATH: &str = "../../models/flm-tiny";
const HEADER_EXPOSE: &str = "access-control-expose-headers";
const PREFILL_DELAY_MS: u64 = 120;
const INTER_TOKEN_DELAY_MS: u64 = 12;
const STREAM_TOKENS: [&str; 5] = ["alpha ", "beta ", "gamma ", "delta ", "omega"];
const MIN_EXPECTED_DECODE_TOK_S: f32 = 40.0;

#[derive(Debug)]
struct SessionRecordingPacedBackend {
    recorded_sessions: Mutex<Vec<Option<String>>>,
    prefill_delay: Duration,
    inter_token_delay: Duration,
    tokenizer: flm_tokenizer::BpeTokenizer,
}

impl SessionRecordingPacedBackend {
    fn new(prefill_delay: Duration, inter_token_delay: Duration) -> Self {
        Self {
            recorded_sessions: Mutex::new(Vec::new()),
            prefill_delay,
            inter_token_delay,
            tokenizer: flm_tokenizer::BpeTokenizer::mock(),
        }
    }

    fn take_sessions(&self) -> Vec<Option<String>> {
        self.recorded_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for SessionRecordingPacedBackend {
    fn model_name(&self) -> &'static str {
        "ws-paced-test"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        "ws-paced-test".to_owned()
    }

    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        flm_tokenizer::Tokenizer::encode(&self.tokenizer, text, add_special)
            .map_err(|e| e.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        flm_tokenizer::Tokenizer::decode(&self.tokenizer, tokens, true).map_err(|e| e.to_string())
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
        self.recorded_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(None);
        self.emit_paced_tokens(callback)
    }

    fn generate_stream_with_plan(
        &self,
        _prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.recorded_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(opts.session_id.map(str::to_owned));
        self.emit_paced_tokens(callback)
    }
}

impl SessionRecordingPacedBackend {
    fn emit_paced_tokens(
        &self,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if !self.prefill_delay.is_zero() {
            std::thread::sleep(self.prefill_delay);
        }
        let mut out = String::new();
        for (idx, piece) in STREAM_TOKENS.iter().enumerate() {
            if idx > 0 && !self.inter_token_delay.is_zero() {
                std::thread::sleep(self.inter_token_delay);
            }
            out.push_str(piece);
            let tok_id = u32::try_from(idx + 1).map_err(|e| e.to_string())?;
            if !callback(piece, tok_id)? {
                break;
            }
        }
        Ok(out)
    }
}

#[derive(serde::Serialize)]
struct TestWsSendFrame<'a> {
    r#type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    conversation: Option<&'a str>,
    input: UserInput,
}

async fn run_ws_send_and_await_done(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    conversation: Option<&str>,
    text: &str,
) -> Result<flm_chat::TurnStats, Box<dyn std::error::Error>> {
    let frame = TestWsSendFrame {
        r#type: "send",
        conversation,
        input: UserInput::text(text.to_owned()),
    };
    ws.send(TungsteniteMsg::Text(serde_json::to_string(&frame)?.into()))
        .await?;
    while let Some(msg) = ws.next().await {
        let TungsteniteMsg::Text(raw) = msg? else {
            continue;
        };
        let event: ChatEvent = serde_json::from_str(&raw)?;
        if let ChatEvent::Done { stats, .. } = event {
            return Ok(stats);
        }
        if let ChatEvent::Error(err) = event {
            return Err(format!("unexpected WS error event: {err:?}").into());
        }
    }
    Err("WebSocket closed before Done event".into())
}

#[tokio::test]
async fn test_l180_f_cors_allows_put_and_exposes_completion_and_last_event_id() -> TestResult {
    let backend: Arc<dyn InferenceBackend> = Arc::new(SessionRecordingPacedBackend::new(
        Duration::ZERO,
        Duration::ZERO,
    ));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let preflight = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/flm/session")
        .header(header::ORIGIN, ORIGIN_LOCALHOST)
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "PUT")
        .header(
            header::ACCESS_CONTROL_REQUEST_HEADERS,
            format!("authorization, content-type, {HEADER_COMPLETION_ID}, {HEADER_LAST_EVENT_ID}"),
        )
        .body(Body::empty())?;
    let resp = app.clone().oneshot(preflight).await?;
    assert!(resp.status().is_success());

    let allow_methods = resp
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_METHODS)
        .ok_or("missing access-control-allow-methods")?
        .to_str()?
        .to_ascii_uppercase();
    assert!(
        allow_methods.contains("PUT"),
        "CORS must allow PUT: {allow_methods}"
    );
    let allow_headers = resp
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
        .ok_or("missing access-control-allow-headers")?
        .to_str()?
        .to_ascii_lowercase();
    assert!(allow_headers.contains(HEADER_COMPLETION_ID));
    assert!(allow_headers.contains(HEADER_LAST_EVENT_ID));
    assert!(allow_headers.contains("authorization"));

    let actual = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::ORIGIN, ORIGIN_LOCALHOST)
        .body(Body::empty())?;
    let actual_resp = app.oneshot(actual).await?;
    let expose = actual_resp
        .headers()
        .get(HeaderName::from_static(HEADER_EXPOSE))
        .ok_or("missing access-control-expose-headers")?
        .to_str()?
        .to_ascii_lowercase();
    assert!(
        expose.contains(HEADER_COMPLETION_ID),
        "must expose {HEADER_COMPLETION_ID}, got: {expose}"
    );
    assert!(
        expose.contains(HEADER_STREAM_ID),
        "must expose {HEADER_STREAM_ID}, got: {expose}"
    );
    assert!(
        expose.contains(HEADER_LAST_EVENT_ID),
        "must expose {HEADER_LAST_EVENT_ID}, got: {expose}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l180_f_ws_chat_concurrent_without_global_lock_pins_session_and_measures_decode_tok_s()
-> TestResult {
    let backend = Arc::new(SessionRecordingPacedBackend::new(
        Duration::from_millis(PREFILL_DELAY_MS),
        Duration::from_millis(INTER_TOKEN_DELAY_MS),
    ));
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let router = build_router(Arc::clone(&state));
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "test server stopped");
        }
    });

    let ws_url = format!("ws://{addr}/ws/v1/chat");

    // 1. Hold `state.inference_lock` across two concurrent WS clients to prove `/ws/v1/chat`
    //    never blocks on the global inference mutex AND runs two sockets concurrently.
    let (mut ws_a, _) = tokio_tungstenite::connect_async(&ws_url).await?;
    let (mut ws_b, _) = tokio_tungstenite::connect_async(&ws_url).await?;
    let t_concurrent = Instant::now();
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let state_locker = Arc::clone(&state);
    let locker_thread = std::thread::spawn(move || {
        let held_guard = state_locker.acquire_inference_lock();
        if locked_tx.send(()).is_err() {
            tracing::debug!("locked_tx receiver dropped");
        }
        if let Err(err) = release_rx.recv() {
            tracing::debug!(error = %err, "release_rx closed");
        }
        drop(held_guard);
    });
    locked_rx.await?;
    let (stats_a, stats_b) = tokio::time::timeout(
        Duration::from_secs(3),
        futures::future::try_join(
            run_ws_send_and_await_done(&mut ws_a, None, "hello socket A turn 1"),
            run_ws_send_and_await_done(&mut ws_b, None, "hello socket B turn 1"),
        ),
    )
    .await??;
    let concurrent_ms = t_concurrent.elapsed().as_millis();
    release_tx.send(())?;
    if locker_thread.join().is_err() {
        return Err("locker thread panicked".into());
    }
    // Serial execution of two (120ms prefill + 4*12ms decode = 168ms) turns would take >= 336ms.
    assert!(
        concurrent_ms < 320,
        "two concurrent WS turns should overlap instead of serializing (took {concurrent_ms} ms)"
    );

    // 2. Verify `decode_tok_s` reflects the fast ~12ms inter-token decode rate (~83 tok/s),
    //    NOT total duration diluted by the 120ms prefill (`5 / 0.17s = 29 tok/s`).
    assert!(
        stats_a.decode_tok_s > MIN_EXPECTED_DECODE_TOK_S,
        "decode_tok_s must exclude prefill TTFT: got {} (ttft={}ms, total={}ms)",
        stats_a.decode_tok_s,
        stats_a.ttft_ms,
        stats_a.total_duration_ms
    );
    assert!(stats_b.decode_tok_s > MIN_EXPECTED_DECODE_TOK_S);

    // 3. Second turn on socket A (anonymous) keeps the exact same pinned `session_id`;
    //    switching to named conversation "conv-alpha" pins to "ws_conv_conv-alpha" across turns,
    //    and switching to "conv-beta" rotates cleanly.
    let _turn2 = run_ws_send_and_await_done(&mut ws_a, None, "socket A turn 2").await?;
    let _conv1_t1 =
        run_ws_send_and_await_done(&mut ws_a, Some("conv-alpha"), "alpha turn 1").await?;
    let _conv1_t2 =
        run_ws_send_and_await_done(&mut ws_a, Some("conv-alpha"), "alpha turn 2").await?;
    let _conv1_t3 = run_ws_send_and_await_done(&mut ws_a, None, "alpha turn 3 implicit").await?;
    let _conv2_t1 = run_ws_send_and_await_done(&mut ws_a, Some("conv-beta"), "beta turn 1").await?;

    let recorded = backend.take_sessions();
    assert_eq!(recorded.len(), 7);
    let sock_a_sid = recorded[2].as_deref().ok_or("missing turn 2 session_id")?;
    assert!(
        recorded[0..2]
            .iter()
            .any(|s| s.as_deref() == Some(sock_a_sid)),
        "socket A turn 1 and turn 2 must share pinned session_id: {recorded:?}"
    );
    assert_ne!(
        recorded[0], recorded[1],
        "distinct WS sockets must receive distinct pinned session IDs"
    );
    assert_eq!(recorded[3].as_deref(), Some("ws_conv_conv-alpha"));
    assert_eq!(recorded[4].as_deref(), Some("ws_conv_conv-alpha"));
    assert_eq!(recorded[5].as_deref(), Some("ws_conv_conv-alpha"));
    assert_eq!(recorded[6].as_deref(), Some("ws_conv_conv-beta"));

    server_task.abort();
    Ok(())
}

#[tokio::test]
async fn test_l180_f_write_session_rolling_checkpoint_incremental_avoids_quadratic_reprefill()
-> TestResult {
    let spill_dir = tempfile::tempdir()?;
    let cold_dir = tempfile::tempdir()?;
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(TINY_MODEL_REL_PATH);
    let device = select_compute_device(DevicePreference::Cpu)?;

    let mut opts = RuntimeOptions::default();
    opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let engine = Arc::new(Engine::load(Arc::clone(&device), &model_dir)?);
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), opts)?);
    let backend = Arc::new(RuntimeBackend::new_with_model(runtime, "flm-tiny"));
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let app = build_router(Arc::new(AppState::new(backend_dyn, ServeConfig::default())));

    let sid = "sess_incremental_ckpt";
    let tenant = "tenant-inc";
    let seg1 = "System: You are a concise Rust engineer.\nUser: Explain ownership.\nAssistant: ";
    let seg2 = format!("{seg1}Each value has one owner.\nUser: What about borrowing?\nAssistant: ");
    let seg3 =
        format!("{seg2}References borrow without moving.\nUser: And lifetimes?\nAssistant: ");

    let len1 = backend.encode(seg1, false)?.len();
    let len2 = backend.encode(&seg2, false)?.len();
    let len3 = backend.encode(&seg3, false)?.len();
    assert!(len1 > 0 && len2 > len1 && len3 > len2);

    // Seed session turn 1 via `prepare_session_turn` (triggers turn 1 rolling checkpoint: 0 reused, len1 prefilled).
    let send_turn = |prompt: String| {
        let app_clone = app.clone();
        async move {
            let body = format!(
                "{{\"model\":\"flm-tiny\",\"prompt\":{},\"max_tokens\":1,\"temperature\":0.0}}",
                serde_json::to_string(&prompt)?
            );
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(HEADER_FLM_SESSION, sid)
                .header(HEADER_TENANT_ID, tenant)
                .body(Body::from(body))?;
            let resp = app_clone.oneshot(req).await?;
            assert_eq!(resp.status(), StatusCode::OK);
            Ok::<(), Box<dyn std::error::Error>>(())
        }
    };

    send_turn(seg1.to_owned()).await?;
    assert_eq!(backend.rolling_checkpoint_reused_tokens(), 0);
    assert_eq!(backend.rolling_checkpoint_prefilled_tokens(), len1 as u64);

    // Turn 2 (`k == 2`): MUST reuse `len1` tokens and prefill ONLY `len2 - len1` delta tokens!
    send_turn(seg2.clone()).await?;
    assert_eq!(backend.rolling_checkpoint_reused_tokens(), len1 as u64);
    assert_eq!(
        backend.rolling_checkpoint_prefilled_tokens(),
        len2 as u64,
        "turn 2 must prefill only delta (len2 - len1), keeping cumulative prefilled == len2"
    );

    // Turn 3 (`k == 3`): MUST reuse `len2` tokens and prefill ONLY `len3 - len2` delta tokens!
    send_turn(seg3.clone()).await?;
    assert_eq!(
        backend.rolling_checkpoint_reused_tokens(),
        (len1 + len2) as u64
    );
    assert_eq!(
        backend.rolling_checkpoint_prefilled_tokens(),
        len3 as u64,
        "turn 3 cumulative checkpoint prefill ({}) must equal O(T)={len3}, not O(T^2)={}",
        backend.rolling_checkpoint_prefilled_tokens(),
        len1 + len2 + len3
    );

    // Direct call at unchanged length `len3` reuses 100% (`prefilled_tokens == 0`).
    let report = backend.write_session_rolling_checkpoint_with_report(sid, 3, len3)?;
    assert_eq!(report.committed_seq_len, len3);
    assert_eq!(report.reused_tokens, len3);
    assert_eq!(report.prefilled_tokens, 0);

    // Verify incremental checkpoint state matches a cold single-shot checkpoint over `seg3`.
    let mut cold_opts = RuntimeOptions::default();
    cold_opts.state_tiering.spill_dir = Some(cold_dir.path().to_path_buf());
    let cold_engine = Arc::new(Engine::load(device, &model_dir)?);
    let cold_rt = Arc::new(Runtime::new(cold_engine, cold_opts)?);
    let cold_backend = Arc::new(RuntimeBackend::new_with_model(cold_rt, "flm-tiny"));
    let cold_dyn: Arc<dyn InferenceBackend> = cold_backend.clone();
    let cold_app = build_router(Arc::new(AppState::new(cold_dyn, ServeConfig::default())));
    let cold_body = format!(
        "{{\"model\":\"flm-tiny\",\"prompt\":{},\"max_tokens\":1,\"temperature\":0.0}}",
        serde_json::to_string(&seg3)?
    );
    let cold_resp = cold_app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(HEADER_FLM_SESSION, sid)
                .header(HEADER_TENANT_ID, tenant)
                .body(Body::from(cold_body))?,
        )
        .await?;
    assert_eq!(cold_resp.status(), StatusCode::OK);

    let inc_ckpt = backend
        .open_session_rolling_checkpoint(sid)?
        .ok_or("missing incremental checkpoint")?;
    let cold_ckpt = cold_backend
        .open_session_rolling_checkpoint(sid)?
        .ok_or("missing cold checkpoint")?;
    assert_eq!(inc_ckpt.committed_seq_len, cold_ckpt.committed_seq_len);
    assert_eq!(
        inc_ckpt.kda_checkpoint.fp8_data, cold_ckpt.kda_checkpoint.fp8_data,
        "incremental multi-turn KDA FP8 state must match cold single-pass prefill"
    );
    assert_eq!(
        inc_ckpt.kda_checkpoint.head_scales, cold_ckpt.kda_checkpoint.head_scales,
        "incremental multi-turn KDA scales must match cold single-pass prefill"
    );
    assert_eq!(
        flm_runtime::prefix_cache::rolling::encode_mla_split_kv_bytes(
            &inc_ckpt.mla_cache,
            inc_ckpt.committed_seq_len
        ),
        flm_runtime::prefix_cache::rolling::encode_mla_split_kv_bytes(
            &cold_ckpt.mla_cache,
            cold_ckpt.committed_seq_len
        ),
        "incremental multi-turn MLA split-KV cache must match cold single-pass prefill"
    );
    Ok(())
}
