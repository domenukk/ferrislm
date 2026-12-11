// verification-level: V5
//! Integration tests for `Track L174.D.1` Part B: honest logprobs, `AppState` metrics & KV guard,
//! `AppState`-owned `StateRouterLifecycleHub`, and per-stream `ReplayStreamSlot` SSE replay/cancel.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use flm_common::{
    GenerationConfig, TokenId,
    sampling::{SamplingParams, compute_logprobs},
};
use flm_serve::{
    api::{
        chat::build_chat_and_ollama_logprobs,
        chat_stream::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, StreamReplayHub},
        llamacpp::loaded_router_models_for_state,
    },
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    config::ServeConfig,
    router::build_router,
    state::{AppState, KV_BYTES_PER_ACTIVE_TOKEN},
};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use tower::ServiceExt;

const MAX_TEST_BODY_BYTES: usize = 256 * 1024;
const CONCURRENT_STREAMS: usize = 8;
const EVENTS_PER_STREAM: usize = 32;

fn post_json_req(uri: &str, payload: &Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .expect("build POST JSON request")
}

async fn send_post_json(app: &axum::Router, uri: &str, payload: &Value) -> Value {
    let resp = app
        .clone()
        .oneshot(post_json_req(uri, payload))
        .await
        .expect("oneshot POST JSON");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), MAX_TEST_BODY_BYTES)
        .await
        .expect("read body bytes");
    serde_json::from_slice(&bytes).expect("parse response JSON")
}

#[derive(Debug)]
struct HonestTestBackend {
    tokens: Vec<String>,
    pause_after_first: Option<Arc<Notify>>,
    emitted_counter: Arc<AtomicUsize>,
}

impl HonestTestBackend {
    fn deterministic(pieces: &[&str]) -> Self {
        Self {
            tokens: pieces.iter().map(|s| (*s).to_owned()).collect(),
            pause_after_first: None,
            emitted_counter: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn slow_cancellable(notify: Arc<Notify>, counter: Arc<AtomicUsize>) -> Self {
        Self {
            tokens: (0..64).map(|i| format!("tok{i} ")).collect(),
            pause_after_first: Some(notify),
            emitted_counter: counter,
        }
    }
}

impl InferenceBackend for HonestTestBackend {
    fn model_name(&self) -> &'static str {
        "honest-test-model"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = prompt.split_whitespace().count().max(1);
        let max_id = u32::try_from(count).expect("count fits in u32");
        Ok((1..=max_id).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let mut out = String::new();
        for &tok in tokens {
            out.push_str("tok_");
            out.push_str(&tok.to_string());
        }
        Ok(out)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        "cpu-test".to_owned()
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
        let cap = max_tokens.unwrap_or(self.tokens.len());
        let mut out = String::new();
        for (idx, piece) in self.tokens.iter().take(cap).enumerate() {
            let tid = u32::try_from(idx)
                .expect("idx fits in u32")
                .saturating_add(1);
            self.emitted_counter.fetch_add(1, Ordering::AcqRel);
            out.push_str(piece);
            if !callback(piece, tid)? {
                break;
            }
            if self.pause_after_first.is_some() {
                if idx == 0
                    && let Some(ref n) = self.pause_after_first
                {
                    n.notify_waiters();
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        Ok(out)
    }
}

#[tokio::test]
async fn test_build_chat_and_ollama_logprobs_honest_none_and_exact_real_logits() {
    let emitted = vec![
        (TokenId::new(1), "Hello".to_owned()),
        (TokenId::new(2), " world".to_owned()),
    ];
    let params = SamplingParams {
        logprobs: true,
        top_logprobs: Some(2),
        ..SamplingParams::default()
    };
    let decode = |tid: TokenId| format!("vocab_{}", tid.get());

    // Empty or partial step logits MUST return None instead of fabricating `2.0_f32` logits.
    assert!(
        build_chat_and_ollama_logprobs(&emitted, &[], &params, &decode).is_none(),
        "empty logits_per_step must return None without synthetic 2.0_f32 fabrication"
    );
    let partial_logits = vec![vec![0.1_f32, 1.2, -0.4, 0.0]];
    assert!(
        build_chat_and_ollama_logprobs(&emitted, &partial_logits, &params, &decode).is_none(),
        "incomplete logits_per_step must return None"
    );

    // Real per-step logits MUST produce exact log-softmax probabilities.
    let step0 = vec![-1.0_f32, 3.0, 0.5, -2.0];
    let step1 = vec![2.5_f32, -0.5, 1.0, 0.0];
    let real_logits = vec![step0.clone(), step1.clone()];
    let (choice_lp, ollama_lp) =
        build_chat_and_ollama_logprobs(&emitted, &real_logits, &params, &decode)
            .expect("real step logits must produce Some logprobs");
    assert_eq!(choice_lp.content.len(), 2);
    assert_eq!(ollama_lp.len(), 2);

    let (expected_lp0, expected_top0) = compute_logprobs(&step0, TokenId::new(1), 2);
    let (expected_lp1, expected_top1) = compute_logprobs(&step1, TokenId::new(2), 2);
    let entry0 = choice_lp.content.first().expect("entry 0");
    let entry1 = choice_lp.content.get(1).expect("entry 1");
    assert!((entry0.logprob - expected_lp0).abs() < 1e-6_f32);
    assert!((entry1.logprob - expected_lp1).abs() < 1e-6_f32);
    assert_eq!(entry0.top_logprobs.len(), expected_top0.len());
    assert_eq!(entry1.top_logprobs.len(), expected_top1.len());
    assert_eq!(entry0.bytes, b"Hello".to_vec());

    // HTTP POST /v1/chat/completions with logprobs=true on a backend without step logits
    // MUST return choices[0].logprobs == null rather than fabricated 2.0_f32 entries.
    let backend = Arc::new(HonestTestBackend::deterministic(&["Hi", " there"]));
    let app = build_router(Arc::new(AppState::new(backend, ServeConfig::default())));
    let parsed = send_post_json(
        &app,
        "/v1/chat/completions",
        &json!({
            "model": "honest-test-model",
            "messages": [{"role": "user", "content": "ping"}],
            "logprobs": true,
            "top_logprobs": 3
        }),
    )
    .await;
    let wire_logprobs_field = parsed
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("logprobs"))
        .expect("choices[0].logprobs field present");
    assert!(wire_logprobs_field.is_null(), "got: {parsed}");
    assert!(parsed.get("ollama_logprobs").is_none(), "got: {parsed}");
}

#[tokio::test]
async fn test_app_state_unmeasured_latencies_zero_and_ephemeral_kv_non_leaking() {
    let backend = Arc::new(HonestTestBackend::deterministic(&[
        "Привет ",
        "мир",
        "<STOP>",
        "extra",
    ]));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));

    // Simulate token/request counters advancing without any measured generation latency.
    state.track_request_start();
    state.track_prompt_tokens(128);
    state.track_completion_tokens(64);
    state.track_request_end();

    assert!(state.live_ttft_ms().abs() <= f64::EPSILON);
    assert!(state.live_inter_token_latency_ms().abs() <= f64::EPSILON);
    assert!(state.live_tokens_per_second().abs() <= f64::EPSILON);

    let baseline_bytes = state.live_memory_pool_used_bytes();
    {
        let mut kv_guard = state.reserve_active_kv_tokens(64);
        kv_guard.add_tokens(32);
        let expected_in_flight = baseline_bytes + 96 * KV_BYTES_PER_ACTIVE_TOKEN;
        assert_eq!(state.live_memory_pool_used_bytes(), expected_in_flight);
    }
    assert_eq!(
        state.live_memory_pool_used_bytes(),
        baseline_bytes,
        "dropping ActiveKvReservationGuard must restore baseline memory pool bytes"
    );

    // Run 8 sequential ephemeral chat completions with multi-byte UTF-8 + stop sequence.
    let app = build_router(Arc::clone(&state));
    let chat_body = json!({
        "model": "honest-test-model",
        "messages": [{"role": "user", "content": "Say hello in Russian"}],
        "stop": ["<STOP>"]
    });
    for _ in 0..8 {
        let body_json = send_post_json(&app, "/v1/chat/completions", &chat_body).await;
        let assistant_text = body_json
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c0| c0.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str);
        assert_eq!(assistant_text, Some("Привет мир"));
    }

    assert_eq!(state.live_memory_pool_used_bytes(), baseline_bytes);
}

#[tokio::test]
async fn test_router_lifecycle_hub_owned_by_app_state_frees_on_drop() {
    let weak_hub = {
        let backend = Arc::new(HonestTestBackend::deterministic(&["ok"]));
        let state_a = Arc::new(AppState::new(backend, ServeConfig::default()));
        let weak = state_a.router_lifecycle_hub_weak();
        let app_a = build_router(Arc::clone(&state_a));
        let load_json =
            send_post_json(&app_a, "/models/load", &json!({"model": "router-alpha"})).await;
        assert_eq!(
            load_json.get("status").and_then(Value::as_str),
            Some("loaded")
        );
        assert_eq!(loaded_router_models_for_state(&state_a).len(), 1);
        weak
    };

    assert!(weak_hub.upgrade().is_none());
    let backend_b = Arc::new(HonestTestBackend::deterministic(&["ok"]));
    let state_b = Arc::new(AppState::new(backend_b, ServeConfig::default()));
    assert_eq!(loaded_router_models_for_state(&state_b).len(), 0);
}

#[tokio::test]
async fn test_replay_stream_slot_concurrent_append_and_resume() {
    let hub = StreamReplayHub::new(Duration::from_secs(15));
    let mut join_handles = Vec::with_capacity(CONCURRENT_STREAMS);

    for stream_idx in 0..CONCURRENT_STREAMS {
        let hub_clone = hub.clone();
        join_handles.push(tokio::spawn(async move {
            let comp_id = format!("chatcmpl-slot-{stream_idx}");
            let cancel_token = Arc::new(AtomicBool::new(false));
            let (tx, mut rx) = mpsc::channel(64);
            let slot = hub_clone.register_stream_slot(&comp_id, cancel_token, tx);
            for seq in 1..=EVENTS_PER_STREAM {
                assert!(!slot.is_cancelled());
                slot.record_token_generated(seq);
                assert!(slot.append_event(None, format!(r#"{{"seq":{seq}}}"#)));
            }
            slot.mark_completed();
            let mut live_count = 0usize;
            while rx.recv().await.is_some() {
                live_count += 1;
            }
            assert_eq!(live_count, EVENTS_PER_STREAM);
            comp_id
        }));
    }

    let mut ids = Vec::with_capacity(CONCURRENT_STREAMS);
    for jh in join_handles {
        ids.push(jh.await.expect("stream task join"));
    }

    let backend = Arc::new(HonestTestBackend::deterministic(&["ok"]));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let first_id = ids.first().expect("stream 0 id");
    let resumed_resp = hub
        .resume_stream(first_id, 10, Arc::clone(&state))
        .expect("resume completed stream within grace window");
    assert_eq!(resumed_resp.status(), StatusCode::OK);
    let resumed_bytes = to_bytes(resumed_resp.into_body(), MAX_TEST_BODY_BYTES)
        .await
        .expect("read resumed SSE body");
    let resumed_text = std::str::from_utf8(&resumed_bytes).expect("utf8 SSE");
    assert!(!resumed_text.contains(r#"{"seq":10}"#));
    assert!(resumed_text.contains(r#"{"seq":11}"#));
    assert!(resumed_text.contains(r#"{"seq":32}"#));
}

#[tokio::test]
async fn test_replay_stream_slot_http_sse_resume_and_delete_cancel() {
    let first_tok_ready = Arc::new(Notify::new());
    let emitted_counter = Arc::new(AtomicUsize::new(0));
    let slow_backend = Arc::new(HonestTestBackend::slow_cancellable(
        Arc::clone(&first_tok_ready),
        Arc::clone(&emitted_counter),
    ));
    let slow_state = Arc::new(AppState::new(slow_backend, ServeConfig::default()));
    let app = build_router(Arc::clone(&slow_state));

    let notified = first_tok_ready.notified();
    let stream_req = post_json_req(
        "/v1/chat/completions",
        &json!({
            "model": "honest-test-model",
            "messages": [{"role": "user", "content": "stream many tokens"}],
            "stream": true,
            "max_tokens": 64
        }),
    );
    let stream_resp = app
        .clone()
        .oneshot(stream_req)
        .await
        .expect("stream oneshot");
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let comp_id = stream_resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("x-flm-completion-id header")
        .to_str()
        .expect("valid UTF-8 x-flm-completion-id")
        .to_owned();

    tokio::time::timeout(Duration::from_secs(5), notified)
        .await
        .expect("first token emitted");

    let slot = StreamReplayHub::global()
        .slot(&comp_id)
        .expect("slot registered in global replay hub");
    assert!(!slot.is_cancelled());

    let mut resume_req = post_json_req(
        "/v1/chat/completions",
        &json!({
            "model": "honest-test-model",
            "messages": [{"role": "user", "content": "resume"}],
            "stream": true
        }),
    );
    resume_req.headers_mut().insert(
        HEADER_LAST_EVENT_ID,
        format!("{comp_id}:1").parse().expect("header value"),
    );
    let resume_http = app
        .clone()
        .oneshot(resume_req)
        .await
        .expect("resume oneshot");
    assert_eq!(resume_http.status(), StatusCode::OK);

    let del_req = Request::builder()
        .method(Method::DELETE)
        .uri(format!("/v1/chat/completions/{comp_id}"))
        .body(Body::empty())
        .expect("build delete req");
    let del_resp = app.oneshot(del_req).await.expect("delete oneshot");
    assert_eq!(del_resp.status(), StatusCode::OK);
    assert!(
        slot.is_cancelled(),
        "DELETE must immediately mark ReplayStreamSlot cancelled via lock-free AtomicBool"
    );

    drop(resume_http);
    drop(stream_resp);
    tokio::time::sleep(Duration::from_millis(60)).await;
    let total_emitted = emitted_counter.load(Ordering::Acquire);
    assert!(
        total_emitted < 64,
        "cancelled stream must halt before max_tokens=64, emitted={total_emitted}"
    );
}
