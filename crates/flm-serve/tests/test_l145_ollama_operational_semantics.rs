// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L145.B.2` (`docs/design/llama_cpp_parity_ecosystem.md` §7.3):
//! - Queue-full / rate-limit saturation returns `503 Service Unavailable` with Ollama flat JSON error
//!   on `/api/*` and `429 Too Many Requests` with `OpenAI` error envelope + `Retry-After` on `/v1/*`;
//! - Per-request `keep_alive` (`0`, negative, positive Go duration strings / seconds) and `[serve] keep_alive`
//!   default across `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, and `/api/ps`.
#![cfg(test)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{
    body::{Body, Bytes},
    http::{HeaderMap, Method, Request, StatusCode, header},
};
use flm_serve::{
    AppState, ServeConfig,
    api::ollama::{
        OllamaChatResponse, OllamaEmbedResponse, OllamaGenerateResponse, OllamaPsResponse,
        is_ollama_indefinite_keep_alive_for_state, is_ollama_model_loaded_for_state,
        ollama_keep_alive_secs_for_state, set_ollama_model_loaded,
    },
    build_router, names,
    state::RequestGuard,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

fn build_state_and_router(model_name: &str, config: ServeConfig) -> (Arc<AppState>, axum::Router) {
    let backend = Arc::new(MockBackend::new(model_name));
    let state = Arc::new(AppState::new(backend, config));
    let router = build_router(Arc::clone(&state));
    (state, router)
}

async fn send_request(
    router: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<serde_json::Value>,
) -> Result<(StatusCode, HeaderMap, Bytes), Box<dyn std::error::Error>> {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_body = match body {
        Some(val) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(serde_json::to_vec(&val)?)
        }
        None => Body::empty(),
    };
    let peer_addr = std::net::SocketAddr::from(([127, 0, 0, 1], 12345));
    let req = builder
        .extension(axum::extract::ConnectInfo(peer_addr))
        .body(req_body)?;
    let resp = router.clone().oneshot(req).await?;
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await?;
    Ok((status, headers, bytes))
}

#[tokio::test]
async fn test_saturation_returns_503_on_ollama_api_and_429_on_openai_v1()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = ServeConfig {
        max_queue_depth: 1,
        ..ServeConfig::default()
    };
    let (state, router) = build_state_and_router("flm-busy-test", cfg);

    // Hold one active request slot so active_requests_count() == max_queue_depth (1)
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let active_guard = RequestGuard::new(Arc::clone(&state), cancel_flag);
    assert_eq!(state.active_requests_count(), 1);

    // 1. Ollama /api/chat under saturation -> 503 Service Unavailable + flat {"error": "..."}
    let (ollama_status, ollama_headers, ollama_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_CHAT,
        Some(serde_json::json!({
            "model": "flm-busy-test",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false
        })),
    )
    .await?;
    assert_eq!(ollama_status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        ollama_headers.get(header::RETRY_AFTER).is_none(),
        "Ollama 503 busy response should not emit Retry-After"
    );
    let ollama_json: serde_json::Value = serde_json::from_slice(&ollama_bytes)?;
    let ollama_err_str = ollama_json
        .get("error")
        .and_then(serde_json::Value::as_str)
        .expect("Ollama error body must have flat string 'error' field");
    assert_eq!(ollama_err_str, names::MSG_QUEUE_FULL);

    // 2. OpenAI /v1/chat/completions under the exact same saturation -> 429 Too Many Requests + Retry-After
    let (openai_status, openai_headers, openai_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_CHAT_COMPLETIONS,
        Some(serde_json::json!({
            "model": "flm-busy-test",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false
        })),
    )
    .await?;
    assert_eq!(openai_status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        openai_headers
            .get(header::RETRY_AFTER)
            .expect("OpenAI 429 must include Retry-After header")
            .to_str()?,
        "1"
    );
    let openai_json: serde_json::Value = serde_json::from_slice(&openai_bytes)?;
    let openai_err_obj = openai_json
        .get("error")
        .and_then(serde_json::Value::as_object)
        .expect("OpenAI error body must have nested 'error' object");
    assert_eq!(
        openai_err_obj
            .get("message")
            .and_then(serde_json::Value::as_str),
        Some(names::MSG_QUEUE_FULL)
    );
    assert_eq!(
        openai_err_obj
            .get("code")
            .and_then(serde_json::Value::as_str),
        Some(names::ERROR_CODE_QUEUE_FULL)
    );

    drop(active_guard);
    Ok(())
}

#[tokio::test]
async fn test_rate_limiter_burst_saturation_503_on_ollama_and_429_on_v1()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = ServeConfig {
        rate_limit_rpm: Some(1),
        rate_limit_burst: Some(1),
        ..ServeConfig::default()
    };
    let (_state, router) = build_state_and_router("flm-ratelimit-test", cfg);

    // First request consumes the single burst token
    let (first_status, _, _) = send_request(
        &router,
        Method::POST,
        names::PATH_API_CHAT,
        Some(serde_json::json!({
            "model": "flm-ratelimit-test",
            "messages": [{"role": "user", "content": "ping"}],
            "stream": false
        })),
    )
    .await?;
    assert_eq!(first_status, StatusCode::OK);

    // Second request to /api/chat hits rate limit -> 503 Service Unavailable
    let (second_status, _, second_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_CHAT,
        Some(serde_json::json!({
            "model": "flm-ratelimit-test",
            "messages": [{"role": "user", "content": "ping 2"}],
            "stream": false
        })),
    )
    .await?;
    assert_eq!(second_status, StatusCode::SERVICE_UNAVAILABLE);
    let second_json: serde_json::Value = serde_json::from_slice(&second_bytes)?;
    assert_eq!(
        second_json.get("error").and_then(serde_json::Value::as_str),
        Some(names::MSG_RATE_LIMIT_EXCEEDED)
    );

    // Request to /v1/chat/completions under same exhausted bucket -> 429 Too Many Requests
    let (v1_status, v1_headers, _) = send_request(
        &router,
        Method::POST,
        names::PATH_CHAT_COMPLETIONS,
        Some(serde_json::json!({
            "model": "flm-ratelimit-test",
            "messages": [{"role": "user", "content": "ping 3"}],
            "stream": false
        })),
    )
    .await?;
    assert_eq!(v1_status, StatusCode::TOO_MANY_REQUESTS);
    assert!(v1_headers.get(header::RETRY_AFTER).is_some());

    Ok(())
}

#[tokio::test]
async fn test_keep_alive_positive_negative_and_zero_unload_across_endpoints()
-> Result<(), Box<dyn std::error::Error>> {
    set_ollama_model_loaded(true);
    let (state, router) = build_state_and_router("flm-keepalive", ServeConfig::default());

    // 1. Positive Go duration ("10m") on /api/chat keeps model loaded and sets 600s window
    let (chat_status, _, chat_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_CHAT,
        Some(serde_json::json!({
            "model": "flm-keepalive",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false,
            "keep_alive": "10m"
        })),
    )
    .await?;
    assert_eq!(chat_status, StatusCode::OK);
    let chat_resp: OllamaChatResponse = serde_json::from_slice(&chat_bytes)?;
    assert!(chat_resp.done);
    assert!(is_ollama_model_loaded_for_state(&state));
    assert!(!is_ollama_indefinite_keep_alive_for_state(&state));
    assert_eq!(ollama_keep_alive_secs_for_state(&state), 600);

    let (ps_status, _, ps_bytes) =
        send_request(&router, Method::GET, names::PATH_API_PS, None).await?;
    assert_eq!(ps_status, StatusCode::OK);
    let ps_loaded: OllamaPsResponse = serde_json::from_slice(&ps_bytes)?;
    assert_eq!(ps_loaded.models.len(), 1);
    assert_eq!(ps_loaded.models[0].name, "flm-keepalive:latest");

    // 2. Negative keep_alive (-1) on /api/generate marks indefinite residency
    let (gen_status, _, gen_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_GENERATE,
        Some(serde_json::json!({
            "model": "flm-keepalive",
            "prompt": "stay resident",
            "stream": false,
            "keep_alive": -1
        })),
    )
    .await?;
    assert_eq!(gen_status, StatusCode::OK);
    let gen_resp: OllamaGenerateResponse = serde_json::from_slice(&gen_bytes)?;
    assert!(gen_resp.done);
    assert!(is_ollama_model_loaded_for_state(&state));
    assert!(is_ollama_indefinite_keep_alive_for_state(&state));

    // 3. keep_alive: 0 on non-empty /api/chat completes generation and unloads immediately after
    let (unload_chat_status, _, unload_chat_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_CHAT,
        Some(serde_json::json!({
            "model": "flm-keepalive",
            "messages": [{"role": "user", "content": "one shot then unload"}],
            "stream": false,
            "keep_alive": 0
        })),
    )
    .await?;
    assert_eq!(unload_chat_status, StatusCode::OK);
    let unload_chat_resp: OllamaChatResponse = serde_json::from_slice(&unload_chat_bytes)?;
    assert!(unload_chat_resp.done);
    assert!(
        !unload_chat_resp.message.content.is_empty(),
        "Response must complete before keep_alive: 0 unloads the model"
    );
    assert!(
        !is_ollama_model_loaded_for_state(&state),
        "Model must be unloaded immediately after keep_alive: 0 response completes"
    );

    let (_, _, ps_after_chat_unload_bytes) =
        send_request(&router, Method::GET, names::PATH_API_PS, None).await?;
    let ps_after_chat_unload: OllamaPsResponse =
        serde_json::from_slice(&ps_after_chat_unload_bytes)?;
    assert!(
        ps_after_chat_unload.models.is_empty(),
        "/api/ps must report no loaded models after keep_alive: 0"
    );

    // 4. Reload with /api/embed (keep_alive: "5m"), then unload with /api/embeddings (keep_alive: "0s")
    let (embed_status, _, embed_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_EMBED,
        Some(serde_json::json!({
            "model": "flm-keepalive",
            "input": "embed and keep loaded",
            "keep_alive": "5m"
        })),
    )
    .await?;
    assert_eq!(embed_status, StatusCode::OK);
    let embed_resp: OllamaEmbedResponse = serde_json::from_slice(&embed_bytes)?;
    assert_eq!(embed_resp.embeddings.len(), 1);
    assert!(is_ollama_model_loaded_for_state(&state));
    assert_eq!(ollama_keep_alive_secs_for_state(&state), 300);

    let (embeddings_status, _, embeddings_bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_EMBEDDINGS,
        Some(serde_json::json!({
            "model": "flm-keepalive",
            "prompt": "embed then unload",
            "keep_alive": "0s"
        })),
    )
    .await?;
    assert_eq!(embeddings_status, StatusCode::OK);
    let embeddings_resp: OllamaEmbedResponse = serde_json::from_slice(&embeddings_bytes)?;
    assert!(embeddings_resp.embedding.is_some());
    assert!(
        !is_ollama_model_loaded_for_state(&state),
        "/api/embeddings with keep_alive: '0s' must unload model after returning embedding"
    );

    Ok(())
}

#[tokio::test]
async fn test_serve_config_keep_alive_default_from_toml() -> Result<(), Box<dyn std::error::Error>>
{
    set_ollama_model_loaded(true);
    let cfg = ServeConfig::from_toml_str(
        r"
[serve]
keep_alive = 0
",
    )?;
    let (state, router) = build_state_and_router("flm-default-ka", cfg);

    // Omitting keep_alive on the request uses [serve] keep_alive = 0 default and unloads after response
    let (status, _, bytes) = send_request(
        &router,
        Method::POST,
        names::PATH_API_GENERATE,
        Some(serde_json::json!({
            "model": "flm-default-ka",
            "prompt": "hello default keep_alive",
            "stream": false
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    let resp: OllamaGenerateResponse = serde_json::from_slice(&bytes)?;
    assert!(resp.done);
    assert_ne!(resp.response, "");
    assert!(
        !is_ollama_model_loaded_for_state(&state),
        "[serve] keep_alive = 0 default must unload model after request omitting keep_alive"
    );

    Ok(())
}
