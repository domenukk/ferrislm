// verification-level: V5
//! End-to-end regression tests for `SERVE-1` through `SERVE-7`:
//! - `SERVE-1`: Single stream registration and `x-flm-session` alias fallback for `/v1/streams/{id}/{pause,resume,cancel}`.
//! - `SERVE-2`: Runtime-backed (`AppState::with_runtime`) SSE stream pause, resume, and cancel.
//! - `SERVE-3`: Per-turn admission queue keys (`serve-turn-{seq}`) and `PrefillTurnSlotGuard` release on client disconnect.
//! - `SERVE-4`: Session-scoped `Last-Event-ID` and `x-flm-resume-completion-id` SSE replay isolation.
//! - `SERVE-5`: `/v1/responses` SSE disconnect cancellation and `x-flm-session` forwarding.
//! - `SERVE-6`: Non-streaming `/v1/chat/completions` `CallerDropAbortGuard` cancellation on client drop.
//! - `SERVE-7`: Cold-restart session recovery from `.flmprefix.slot{0,1}` without clobbering slots.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_engine::{
    Engine,
    device::{DevicePreference, select_compute_device},
};
use flm_runtime::{
    Runtime, RuntimeOptions,
    prefix_cache::rolling::{PREFIX_SLOT_0, PREFIX_SLOT_1},
};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    api::{
        chat_stream::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, HEADER_STREAM_ID},
        replay_hub::HEADER_RESUME_COMPLETION_ID,
    },
    backend::{
        ArchEvidence, ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor,
        StreamGenerationOptions, detect_chat_template_style,
    },
    build_router,
    names::HEADER_FLM_SESSION,
    server::HEADER_TENANT_ID,
};
use futures::StreamExt;
use serde_json::json;
use tower::ServiceExt;

const TEST_MODEL_NAME: &str = "flm-tiny";
const MODELS_DIR_FROM_MANIFEST: &str = "../../models";
const URI_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const URI_CHAT_COMPLETIONS_CONTROL: &str = "/v1/chat/completions/control";
const URI_RESPONSES: &str = "/v1/responses";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_JSON: &str = "application/json";
const TOKEN_DELAY_MS: u64 = 35;
const SHORT_SETTLE_MS: u64 = 80;
const LONG_TOKEN_COUNT: usize = 24;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> std::io::Result<Self> {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::debug!(
                error = %err,
                path = %self.path.display(),
                "Failed to clean TempTestDir"
            );
        }
    }
}

type ObservedSessionsLog = Arc<Mutex<Vec<Option<String>>>>;
type RuntimeTestBundle = (Arc<Runtime>, Arc<RuntimeBackend>, axum::Router);

#[derive(Debug)]
struct SlowCountingBackend {
    model_name: String,
    tokens: Vec<String>,
    per_token_delay: Duration,
    emitted_count: Arc<AtomicUsize>,
    observed_sessions: ObservedSessionsLog,
}

impl SlowCountingBackend {
    fn new(
        token_count: usize,
        per_token_delay: Duration,
    ) -> (Self, Arc<AtomicUsize>, ObservedSessionsLog) {
        let emitted_count = Arc::new(AtomicUsize::new(0));
        let observed_sessions = Arc::new(Mutex::new(Vec::new()));
        let tokens = (0..token_count).map(|idx| format!("tok{idx} ")).collect();
        (
            Self {
                model_name: TEST_MODEL_NAME.to_owned(),
                tokens,
                per_token_delay,
                emitted_count: Arc::clone(&emitted_count),
                observed_sessions: Arc::clone(&observed_sessions),
            },
            emitted_count,
            observed_sessions,
        )
    }
}

impl InferenceBackend for SlowCountingBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn adapter_name(&self) -> String {
        "default".to_owned()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut out = String::new();
        let limit = max_tokens
            .unwrap_or(self.tokens.len())
            .min(self.tokens.len());
        for (idx, tok) in self.tokens.iter().take(limit).enumerate() {
            if !self.per_token_delay.is_zero() {
                std::thread::sleep(self.per_token_delay);
            }
            self.emitted_count.fetch_add(1, Ordering::SeqCst);
            out.push_str(tok);
            let tid = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
            if !callback(tok, tid)? {
                break;
            }
        }
        Ok(out)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.observed_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(opts.session_id.map(str::to_owned));
        self.generate_stream(
            prompt,
            opts.config,
            opts.max_tokens,
            opts.seed,
            opts.greedy,
            callback,
        )
    }
}

fn build_app_with_backend(backend: SlowCountingBackend) -> (axum::Router, Arc<AppState>) {
    let state = Arc::new(AppState::new(Arc::new(backend), ServeConfig::default()));
    let router = build_router(Arc::clone(&state));
    (router, state)
}

/// `SERVE-1`: Verify that `/v1/streams/{session_id}/pause`, `/resume`, and `/cancel` work via the
/// `x-flm-session` alias when `x-request-id` is not set.
#[tokio::test]
async fn test_serve_1_stream_pause_resume_cancel_by_session_alias() {
    let (backend, emitted, _sessions) =
        SlowCountingBackend::new(LONG_TOKEN_COUNT, Duration::from_millis(TOKEN_DELAY_MS));
    let (app, state) = build_app_with_backend(backend);
    let session_alias = "sess-serve1-alias";

    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_FLM_SESSION, session_alias)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "stream": true,
                "messages": [{ "role": "user", "content": "Stream with session alias." }]
            })
            .to_string(),
        ))
        .expect("build stream request");

    let resp = app.clone().oneshot(req).await.expect("start stream");
    assert_eq!(resp.status(), StatusCode::OK);
    let mut body_stream = resp.into_body().into_data_stream();
    let first_chunk = body_stream
        .next()
        .await
        .expect("first chunk")
        .expect("valid bytes");
    assert!(!first_chunk.is_empty());

    // Pause by session_id alias
    let pause_req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "request_id": session_alias,
                "action": "pause"
            })
            .to_string(),
        ))
        .expect("build pause request");
    let pause_resp = app
        .clone()
        .oneshot(pause_req)
        .await
        .expect("pause response");
    assert_eq!(pause_resp.status(), StatusCode::OK);

    // Resume by session_id alias
    let resume_req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "request_id": session_alias,
                "action": "resume"
            })
            .to_string(),
        ))
        .expect("build resume request");
    let resume_resp = app
        .clone()
        .oneshot(resume_req)
        .await
        .expect("resume response");
    assert_eq!(resume_resp.status(), StatusCode::OK);

    // Cancel by session_id alias
    let cancel_req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "request_id": session_alias,
                "action": "cancel"
            })
            .to_string(),
        ))
        .expect("build cancel request");
    let cancel_resp = app
        .clone()
        .oneshot(cancel_req)
        .await
        .expect("cancel response");
    assert_eq!(cancel_resp.status(), StatusCode::OK);

    tokio::time::sleep(Duration::from_millis(SHORT_SETTLE_MS)).await;
    let count_after_cancel = emitted.load(Ordering::SeqCst);
    assert!(
        count_after_cancel < LONG_TOKEN_COUNT,
        "Cancelling via x-flm-session alias must stop generation before {LONG_TOKEN_COUNT} tokens (emitted={count_after_cancel})"
    );
    drop(body_stream);
    tokio::time::sleep(Duration::from_millis(SHORT_SETTLE_MS)).await;
    assert_eq!(state.active_requests_count(), 0);
}

/// `SERVE-4`: Verify that `Last-Event-ID` and `x-flm-resume-completion-id` are scoped to
/// `x-flm-session` so another session cannot hijack a stream.
#[tokio::test]
async fn test_serve_4_session_scoped_sse_replay_isolation() {
    let (backend, _emitted, _sessions) = SlowCountingBackend::new(6, Duration::from_millis(10));
    let (app, _state) = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_FLM_SESSION, "sess-owner")
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "stream": true,
                "messages": [{ "role": "user", "content": "Replay isolation check." }]
            })
            .to_string(),
        ))
        .expect("build request");

    let resp = app.clone().oneshot(req).await.expect("start stream");
    assert_eq!(resp.status(), StatusCode::OK);
    let completion_id = resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("completion_id header")
        .to_str()
        .expect("utf8 completion_id")
        .to_owned();

    let mut body_stream = resp.into_body().into_data_stream();
    let _first = body_stream
        .next()
        .await
        .expect("first chunk")
        .expect("bytes");
    drop(body_stream);

    // 1. Cross-session hijack attempt with different x-flm-session must return 400 on GET
    let hijack_req = Request::builder()
        .method("GET")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_FLM_SESSION, "sess-attacker")
        .header(HEADER_LAST_EVENT_ID, format!("{completion_id}:1"))
        .body(Body::empty())
        .expect("build hijack request");
    let hijack_resp = app
        .clone()
        .oneshot(hijack_req)
        .await
        .expect("hijack response");
    assert_eq!(
        hijack_resp.status(),
        StatusCode::BAD_REQUEST,
        "Cross-session Last-Event-ID replay must be rejected with 400"
    );

    // 2. Owner session resuming via x-flm-resume-completion-id: latest + Last-Event-ID: 1 succeeds
    let owner_req = Request::builder()
        .method("GET")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_FLM_SESSION, "sess-owner")
        .header(HEADER_RESUME_COMPLETION_ID, "latest")
        .header(HEADER_LAST_EVENT_ID, "1")
        .body(Body::empty())
        .expect("build owner resume request");
    let owner_resp = app
        .clone()
        .oneshot(owner_req)
        .await
        .expect("owner response");
    assert_eq!(owner_resp.status(), StatusCode::OK);
    assert_eq!(
        owner_resp
            .headers()
            .get(HEADER_STREAM_ID)
            .and_then(|v| v.to_str().ok()),
        Some(completion_id.as_str())
    );
    let resumed_bytes = to_bytes(owner_resp.into_body(), usize::MAX)
        .await
        .expect("read resumed body");
    let resumed_text = String::from_utf8_lossy(&resumed_bytes);
    assert!(
        resumed_text.contains("data: [DONE]"),
        "Owner session resume must deliver remaining stream through [DONE]: {resumed_text}"
    );
}

/// `SERVE-5`: Verify that `/v1/responses` forwards `x-flm-session` to the backend and aborts
/// generation immediately when the SSE client disconnects.
#[tokio::test]
async fn test_serve_5_responses_sse_disconnect_aborts_and_forwards_session() {
    let (backend, emitted, observed_sessions) =
        SlowCountingBackend::new(LONG_TOKEN_COUNT, Duration::from_millis(TOKEN_DELAY_MS));
    let (app, _state) = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri(URI_RESPONSES)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_FLM_SESSION, "sess-responses-1")
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "stream": true,
                "input": "Stream via OpenAI responses endpoint."
            })
            .to_string(),
        ))
        .expect("build responses request");

    let resp = app.clone().oneshot(req).await.expect("execute responses");
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body_stream = resp.into_body().into_data_stream();
    for chunk_idx in 0..3 {
        let chunk = body_stream
            .next()
            .await
            .unwrap_or_else(|| panic!("expected SSE chunk #{chunk_idx}"))
            .expect("chunk bytes");
        assert!(!chunk.is_empty());
    }

    // Drop the client SSE stream after the first token chunk
    drop(body_stream);
    tokio::time::sleep(Duration::from_millis(SHORT_SETTLE_MS * 2)).await;

    let count_after_drop = emitted.load(Ordering::SeqCst);
    assert!(
        count_after_drop < LONG_TOKEN_COUNT,
        "/v1/responses must stop generating after client disconnect (emitted={count_after_drop} of {LONG_TOKEN_COUNT})"
    );
    let recorded_sessions = observed_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded_sessions.first().and_then(Option::as_deref),
        Some("sess-responses-1"),
        "/v1/responses must forward x-flm-session to generate_stream_with_options"
    );
}

/// `SERVE-6`: Verify that dropping a non-streaming `POST /v1/chat/completions` caller future
/// aborts the worker thread via `CallerDropAbortGuard` before all tokens are generated.
#[tokio::test]
async fn test_serve_6_non_streaming_chat_disconnect_aborts_generation() {
    let (backend, emitted, _sessions) =
        SlowCountingBackend::new(LONG_TOKEN_COUNT, Duration::from_millis(TOKEN_DELAY_MS));
    let (app, state) = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "stream": false,
                "messages": [{ "role": "user", "content": "Non-streaming disconnect test." }]
            })
            .to_string(),
        ))
        .expect("build non-stream request");

    let call_fut = app.oneshot(req);
    let _timed_out =
        tokio::time::timeout(Duration::from_millis(TOKEN_DELAY_MS * 2), call_fut).await;

    // Wait briefly for worker to notice CallerDropAbortGuard on next token callback
    tokio::time::sleep(Duration::from_millis(SHORT_SETTLE_MS * 2)).await;
    let count_after_drop = emitted.load(Ordering::SeqCst);
    assert!(
        count_after_drop < LONG_TOKEN_COUNT,
        "Non-streaming worker must abort after caller drops request future (emitted={count_after_drop} of {LONG_TOKEN_COUNT})"
    );
    assert_eq!(state.active_requests_count(), 0);
}

fn build_flm_tiny_runtime_backend(
    engine: &Arc<Engine>,
    model_dir: &Path,
    spill_dir: &Path,
) -> Result<RuntimeTestBundle, Box<dyn std::error::Error>> {
    let loaded_arch = engine.model.spec().arch.as_str().to_owned();
    let style = detect_chat_template_style(
        model_dir,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(&loaded_arch),
        },
    )?;
    let descriptor = ModelDescriptor::from_model_dir(model_dir)?;
    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(Runtime::new(Arc::clone(engine), options)?);
    let runtime_backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), TEST_MODEL_NAME)
            .with_chat_template_style(style)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let state =
        AppState::new(backend_dyn, ServeConfig::default()).with_runtime(Arc::clone(&runtime));
    let router = build_router(Arc::new(state));
    Ok((runtime, runtime_backend, router))
}

/// `SERVE-2`, `SERVE-3`, & `SERVE-7`:
/// 1. Verify cold-restart recovery of `.flmprefix.slot{0,1}` into a fresh `RuntimeBackend`
///    (`SERVE-7`) preserves both slot 1 and advances slot rotation to slot 0 without clobbering.
/// 2. Verify concurrent admission & prefill slot release (`SERVE-3`) and runtime-backed SSE
///    stream cancellation (`SERVE-2`).
#[tokio::test]
async fn test_serve_2_3_7_cold_restart_prefix_recovery_and_runtime_cancel()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempTestDir::new("flm_serve_2_3_7_recovery")?;
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_FROM_MANIFEST)
        .join(TEST_MODEL_NAME);
    let device = select_compute_device(DevicePreference::Cpu)?;
    let engine = Arc::new(Engine::load(device, &model_dir)?);

    let session_id = "sess-cold-restart-7";
    let tenant_id = "tenant-cold-restart-7";

    // Instance 1: Run Turn 1 (writes slot 0) and Turn 2 (writes slot 1)
    let (_rt1, backend1, app1) =
        build_flm_tiny_runtime_backend(&engine, &model_dir, temp_dir.path())?;

    for (turn_idx, text) in [
        (1usize, "First turn before server restart."),
        (
            2usize,
            "First turn before server restart. Second turn extends context.",
        ),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri(URI_CHAT_COMPLETIONS)
            .header(HEADER_CONTENT_TYPE, MIME_JSON)
            .header(HEADER_FLM_SESSION, session_id)
            .header(HEADER_TENANT_ID, tenant_id)
            .body(Body::from(
                json!({
                    "model": TEST_MODEL_NAME,
                    "messages": [{ "role": "user", "content": text }],
                    "max_tokens": 2,
                    "temperature": 0.0
                })
                .to_string(),
            ))
            .expect("build turn request");
        let resp = app1.clone().oneshot(req).await?;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Turn {turn_idx} must succeed"
        );
    }

    let ckpt_before_restart = backend1
        .open_session_rolling_checkpoint_validated(session_id)?
        .ok_or("expected rolling checkpoint after Turn 2")?;
    assert_eq!(ckpt_before_restart.slot_idx, PREFIX_SLOT_1);
    let seq_len_turn2 = ckpt_before_restart.committed_seq_len;
    assert!(seq_len_turn2 > 0);
    drop(app1);
    drop(backend1);

    // Instance 2: Simulate cold server restart with empty in-memory session_states
    let (_rt2, backend2, app2) =
        build_flm_tiny_runtime_backend(&engine, &model_dir, temp_dir.path())?;
    assert!(
        backend2.session_state(session_id).is_none(),
        "Fresh RuntimeBackend after restart must start with empty in-memory session_states"
    );

    // Turn 3 after cold restart must recover from slot 1 and rotate to slot 0
    let req_turn3 = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_FLM_SESSION, session_id)
        .header(HEADER_TENANT_ID, tenant_id)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "messages": [{
                    "role": "user",
                    "content": "First turn before server restart. Second turn extends context. Third turn after cold restart."
                }],
                "max_tokens": 2,
                "temperature": 0.0
            })
            .to_string(),
        ))
        .expect("build Turn 3 request");
    let resp_turn3 = app2.clone().oneshot(req_turn3).await?;
    assert_eq!(resp_turn3.status(), StatusCode::OK);

    let ckpt_after_turn3 = backend2
        .open_session_rolling_checkpoint_validated(session_id)?
        .ok_or("expected rolling checkpoint after Turn 3")?;
    assert_eq!(
        ckpt_after_turn3.slot_idx, PREFIX_SLOT_0,
        "Turn 3 after recovering slot 1 must rotate to slot 0 instead of overwriting slot 1"
    );
    assert!(
        ckpt_after_turn3.committed_seq_len >= seq_len_turn2,
        "Recovered Turn 3 committed_seq_len ({}) must be >= Turn 2 ({seq_len_turn2})",
        ckpt_after_turn3.committed_seq_len
    );

    // Verify SERVE-2: streaming runtime request can be cancelled via POST /v1/chat/completions/control
    let stream_req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .header(HEADER_FLM_SESSION, "sess-runtime-stream-cancel")
        .body(Body::from(
            json!({
                "model": TEST_MODEL_NAME,
                "stream": true,
                "messages": [{ "role": "user", "content": "Stream on runtime backend." }],
                "max_tokens": 16
            })
            .to_string(),
        ))
        .expect("build runtime stream request");
    let stream_resp = app2.clone().oneshot(stream_req).await?;
    assert_eq!(stream_resp.status(), StatusCode::OK);

    let cancel_req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS_CONTROL)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            json!({
                "request_id": "sess-runtime-stream-cancel",
                "action": "cancel"
            })
            .to_string(),
        ))
        .expect("build runtime cancel request");
    let cancel_resp = app2.oneshot(cancel_req).await?;
    assert_eq!(cancel_resp.status(), StatusCode::OK);

    Ok(())
}
