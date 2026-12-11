// verification-level: V5
//! In-Depth Multi-Protocol Model Serving (`flm-serve`) Audit & Integration Suite:
//! 1. Native Ollama Protocol Compatibility (`/api/version`, `/api/tags`, `/api/show`, `/api/ps`,
//!    `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/create`, flat error shape).
//! 2. `llama.cpp` Server Compatibility (`/props`, `/slots`, `/tokenize` + `/detokenize` round-trip,
//!    `/completion`).
//! 3. `flm` Studio, Tier Orchestration (`/v1/flm/*`, `/v1/lora/list`), and Named Quota / Bearer
//!    & `x-api-key` Rate-Limit Header enforcement (`x-ratelimit-*`, `x-flm-quota-*`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

#[derive(Debug)]
struct MultiProtocolTestBackend;

impl InferenceBackend for MultiProtocolTestBackend {
    fn model_name(&self) -> &'static str {
        "flm-tiny"
    }
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }
    fn max_context_length(&self) -> Option<usize> {
        Some(2048)
    }
    fn adapter_name(&self) -> String {
        "mock-cpu_reference".to_owned()
    }

    fn is_mock_backend(&self) -> bool {
        true
    }
    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }
    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            bytes.push(u8::try_from(id).map_err(|e| format!("invalid byte token {id}: {e}"))?);
        }
        String::from_utf8(bytes).map_err(|e| format!("utf8 decode failed: {e}"))
    }
    fn generate_stream(
        &self,
        _prompt: &str,
        _cfg: Option<&GenerationConfig>,
        max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let chunks = ["Paris", " is", " the", " capital."];
        let limit = max_new_tokens.unwrap_or(chunks.len()).min(chunks.len());
        let mut out = String::new();
        for (idx, &chunk) in chunks.iter().take(limit).enumerate() {
            out.push_str(chunk);
            let tok_id = u32::try_from(idx).map_err(|e| format!("tok idx overflow: {e}"))?;
            if !callback(chunk, tok_id)? {
                break;
            }
        }
        Ok(out)
    }
}

async fn send_req(
    router: &axum::Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body_opt: Option<Value>,
) -> Result<(StatusCode, HeaderMap, Vec<u8>), String> {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let body = match body_opt {
        Some(val) => {
            builder = builder.header("content-type", "application/json");
            Body::from(serde_json::to_vec(&val).map_err(|e| format!("json serialize: {e}"))?)
        }
        None => Body::empty(),
    };
    let req = builder.body(body).map_err(|e| format!("build req: {e}"))?;
    let resp = router
        .clone()
        .oneshot(req)
        .await
        .map_err(|e| format!("oneshot: {e}"))?;
    let (status, hdrs) = (resp.status(), resp.headers().clone());
    let raw = to_bytes(resp.into_body(), 1_048_576)
        .await
        .map_err(|e| format!("read body: {e}"))?;
    Ok((status, hdrs, raw.to_vec()))
}

fn parse_json(bytes: &[u8]) -> Result<Value, String> {
    serde_json::from_slice(bytes)
        .map_err(|e| format!("json parse ({e}): {}", String::from_utf8_lossy(bytes)))
}

#[tokio::test]
async fn test_ollama_native_protocol_in_depth() -> Result<(), String> {
    let state = Arc::new(AppState::new(
        Arc::new(MultiProtocolTestBackend),
        ServeConfig::default(),
    ));
    let router = build_router(state);

    // 1. GET & HEAD /api/version + /api/tags
    let (st, _, b) = send_req(&router, Method::GET, "/api/version", &[], None).await?;
    assert_eq!(st, StatusCode::OK);
    assert!(parse_json(&b)?.get("version").is_some());
    let (st_h, _, b_h) = send_req(&router, Method::HEAD, "/api/version", &[], None).await?;
    assert_eq!(st_h, StatusCode::OK);
    assert_eq!(b_h.len(), 0);

    let (st, _, b) = send_req(&router, Method::GET, "/api/tags", &[], None).await?;
    assert_eq!(st, StatusCode::OK);
    assert!(
        parse_json(&b)?["models"]
            .as_array()
            .is_some_and(|m| !m.is_empty())
    );
    let (st_h, _, b_h) = send_req(&router, Method::HEAD, "/api/tags", &[], None).await?;
    assert_eq!(st_h, StatusCode::OK);
    assert_eq!(b_h.len(), 0);

    // 2. POST /api/show & GET /api/ps
    let (st, _, b) = send_req(
        &router,
        Method::POST,
        "/api/show",
        &[],
        Some(json!({"model": "flm-tiny"})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let show = parse_json(&b)?;
    assert!(show.get("details").is_some() && show.get("model_info").is_some());
    assert!(
        show["capabilities"]
            .as_array()
            .is_some_and(|c| !c.is_empty())
    );

    let (st, _, b) = send_req(&router, Method::GET, "/api/ps", &[], None).await?;
    assert_eq!(st, StatusCode::OK);
    let ps = parse_json(&b)?;
    let ps_models = ps["models"].as_array().ok_or("missing /api/ps models")?;
    assert_ne!(ps_models.as_slice().len(), 0);
    assert!(ps_models[0].get("size_vram").is_some() && ps_models[0].get("streaming_moe").is_some());

    // 3. POST /api/chat (stream: false, stream: true NDJSON, keep_alive: 0 unload)
    let (st, _, b) = send_req(
        &router,
        Method::POST,
        "/api/chat",
        &[],
        Some(
            json!({"model":"flm-tiny","messages":[{"role":"user","content":"Hi"}],"stream":false}),
        ),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let chat = parse_json(&b)?;
    assert_eq!(chat["done"], Value::Bool(true));
    assert!(
        chat["message"]["content"]
            .as_str()
            .is_some_and(|s| s.contains("Paris"))
    );

    let (st, _, b) = send_req(
        &router,
        Method::POST,
        "/api/chat",
        &[],
        Some(json!({"model":"flm-tiny","messages":[{"role":"user","content":"Hi"}],"stream":true})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let lines: Vec<&[u8]> = b.split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
    assert!(lines.len() >= 2);
    assert_eq!(
        parse_json(lines[lines.len() - 1])?["done"],
        Value::Bool(true)
    );

    let (st, _, b) = send_req(
        &router,
        Method::POST,
        "/api/chat",
        &[],
        Some(json!({"model":"flm-tiny","messages":[],"keep_alive":0})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        parse_json(&b)?["done_reason"],
        Value::String("unload".to_owned())
    );

    // 4. POST /api/generate (stream: false & stream: true) + /api/embed & /api/embeddings
    for stream_flag in [false, true] {
        let (st, _, b) = send_req(
            &router,
            Method::POST,
            "/api/generate",
            &[],
            Some(json!({"model":"flm-tiny","prompt":"Hello","stream":stream_flag})),
        )
        .await?;
        assert_eq!(st, StatusCode::OK);
        assert_ne!(b.len(), 0);
    }
    for path in ["/api/embed", "/api/embeddings"] {
        let (st, _, b) = send_req(
            &router,
            Method::POST,
            path,
            &[],
            Some(json!({"model":"flm-tiny","input":"Hello world"})),
        )
        .await?;
        assert_eq!(st, StatusCode::OK);
        assert!(
            parse_json(&b)?["embeddings"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty())
        );
    }

    // 5. POST /api/create & flat /api/* error shape
    let (st, _, b) = send_req(
        &router,
        Method::POST,
        "/api/create",
        &[],
        Some(json!({"name":"custom-edge","modelfile":"FROM edge0-8b\nSYSTEM You are helpful."})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let created = parse_json(&b)?;
    assert_eq!(created["status"], Value::String("success".to_owned()));
    assert_eq!(created["from"], Value::String("edge0-8b".to_owned()));

    let (st_err, _, b_err) = send_req(
        &router,
        Method::POST,
        "/api/show",
        &[],
        Some(json!({"model":"nonexistent-model-xyz"})),
    )
    .await?;
    assert_eq!(st_err, StatusCode::NOT_FOUND);
    assert!(parse_json(&b_err)?["error"].is_string());

    Ok(())
}

#[tokio::test]
async fn test_llamacpp_and_flm_studio_and_quota_headers_in_depth() -> Result<(), String> {
    let cfg = ServeConfig {
        api_key: Some("team_a:secret_token_123:rpm=30;budget=100000".to_owned()),
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(Arc::new(MultiProtocolTestBackend), cfg));
    let router = build_router(state);
    let auth = [("authorization", "Bearer secret_token_123")];

    // 1. Unauthenticated GET /health -> 200 OK, while GET /v1/models & /api/tags -> 401
    let (st_health, _, _) = send_req(&router, Method::GET, "/health", &[], None).await?;
    assert_eq!(st_health, StatusCode::OK);
    let (st_unauth, _, _) = send_req(&router, Method::GET, "/v1/models", &[], None).await?;
    assert_eq!(st_unauth, StatusCode::UNAUTHORIZED);
    let (st_unauth_ollama, _, b_unauth_ollama) =
        send_req(&router, Method::GET, "/api/tags", &[], None).await?;
    assert_eq!(st_unauth_ollama, StatusCode::UNAUTHORIZED);
    assert!(parse_json(&b_unauth_ollama)?["error"].is_string());

    // 2. llama.cpp endpoints: /props, /slots, /tokenize + /detokenize round-trip, /completion
    let (st, _, b) = send_req(&router, Method::GET, "/props", &auth, None).await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        parse_json(&b)?["model"],
        Value::String("flm-tiny".to_owned())
    );
    let (st, _, b) = send_req(&router, Method::GET, "/slots", &auth, None).await?;
    assert_eq!(st, StatusCode::OK);
    assert!(parse_json(&b)?.as_array().is_some_and(|s| !s.is_empty()));

    let (st, _, b_tok) = send_req(
        &router,
        Method::POST,
        "/tokenize",
        &auth,
        Some(json!({"content": "Hello world"})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let tok_val = parse_json(&b_tok)?;
    let (st, _, b_detok) =
        send_req(&router, Method::POST, "/detokenize", &auth, Some(tok_val)).await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        parse_json(&b_detok)?["content"],
        Value::String("Hello world".to_owned())
    );

    let (st, _, b_comp) = send_req(
        &router,
        Method::POST,
        "/completion",
        &auth,
        Some(json!({"prompt": "What is the capital of France?", "n_predict": 8})),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(
        parse_json(&b_comp)?["content"]
            .as_str()
            .is_some_and(|s| s.contains("Paris"))
    );

    // 3. flm Studio & Tier Orchestration endpoints
    for get_path in [
        "/v1/flm/capabilities",
        "/v1/flm/quotas",
        "/v1/flm/stats?stream=false",
        "/v1/flm/telemetry/flight_recorder",
        "/v1/lora/list",
    ] {
        let (st, _, _) = send_req(&router, Method::GET, get_path, &auth, None).await?;
        assert_eq!(st, StatusCode::OK, "GET {get_path} failed");
    }

    for (post_path, payload) in [
        (
            "/v1/flm/models/add-remote",
            json!({"preset":"openai","model":"gpt-test","tier":"fast","api_key":"sk-test-literal"}),
        ),
        (
            "/v1/flm/models/set-tier",
            json!({"tier":"fast","model":"flm-tiny"}),
        ),
        (
            "/v1/flm/tiers/schedule-turn",
            json!({"prompt":"Fix the rust compiler error in main.rs","available_vram_mb":16384}),
        ),
    ] {
        let (st, _, _) = send_req(&router, Method::POST, post_path, &auth, Some(payload)).await?;
        assert_eq!(st, StatusCode::OK, "POST {post_path} failed");
    }

    // 4. Authenticated POST /v1/chat/completions (Bearer) & POST /v1/messages (x-api-key) + Quota headers
    let (st_chat, hdrs_chat, _) = send_req(
        &router, Method::POST, "/v1/chat/completions", &auth,
        Some(json!({"model":"flm-tiny","messages":[{"role":"user","content":"Hello"}],"max_tokens":4})),
    ).await?;
    assert_eq!(st_chat, StatusCode::OK);
    let (st_msg, hdrs_msg, _) = send_req(
        &router, Method::POST, "/v1/messages", &[("x-api-key", "secret_token_123")],
        Some(json!({"model":"flm-tiny","max_tokens":4,"messages":[{"role":"user","content":"Hello"}]})),
    ).await?;
    assert_eq!(st_msg, StatusCode::OK);

    for hdrs in [&hdrs_chat, &hdrs_msg] {
        assert_eq!(
            hdrs.get("x-ratelimit-limit-requests")
                .map(HeaderValue::as_bytes),
            Some(b"30".as_slice())
        );
        assert!(hdrs.get("x-ratelimit-remaining-requests").is_some());
        assert_eq!(
            hdrs.get("x-flm-quota-limit-tokens")
                .map(HeaderValue::as_bytes),
            Some(b"100000".as_slice())
        );
        assert!(hdrs.get("x-flm-quota-remaining-tokens").is_some());
    }
    Ok(())
}
