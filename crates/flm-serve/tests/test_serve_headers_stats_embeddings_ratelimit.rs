// verification-level: V5
//! Integration tests for Track L85.B.3 & L85.B.4:
//! - Streaming SSE `x-flm-session` and `x-flm-cached-tokens` headers (`chat_stream.rs`).
//! - Multimodal `MediaRef` decoded byte length, perceptual digest, and non-empty payload validation (`prep.rs` & `media.rs`).
//! - Live `tokens_per_second`, `ttft_ms`, `inter_token_latency_ms`, and `memory_pool_used_bytes` on `/v1/flm/stats` and `/v1/status`.
//! - Working `200 OK` deterministic L2-normalized `/v1/embeddings` endpoint (`embeddings.rs`).
//! - Distinct client IP rate-limit buckets via `ConnectInfo<SocketAddr>` and `trusted_proxies` `x-forwarded-for` (`ratelimit.rs`).
#![cfg(test)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    backend::InferenceBackend, config::ServeConfig, router::build_router, state::AppState,
};
use tower::ServiceExt;

#[derive(Debug)]
struct CachedMockBackend {
    model: String,
    cached_tokens: usize,
}

impl InferenceBackend for CachedMockBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        Ok(flm_serve::backend::ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        flm_serve::backend::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let mut tokens = Vec::new();
        for (idx, word) in prompt.split_whitespace().enumerate() {
            let mut acc = u32::try_from(idx)
                .expect("idx fits in u32")
                .wrapping_add(100);
            for b in word.bytes() {
                acc = acc.wrapping_mul(31).wrapping_add(u32::from(b));
            }
            tokens.push(acc);
        }
        if tokens.is_empty() {
            tokens.push(1);
        }
        Ok(tokens)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded-{}", tokens.len()))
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
        let _cont1 = callback(r#"{"status":"#, 10)?;
        let _cont2 = callback(r#""ok"}"#, 11)?;
        Ok(r#"{"status":"ok"}"#.to_owned())
    }

    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        if session_id.is_some() {
            Some(self.cached_tokens)
        } else {
            None
        }
    }

    fn adapter_name(&self) -> String {
        flm_serve::names::MOCK_ADAPTER_NAME.to_owned()
    }

    fn is_mock_backend(&self) -> bool {
        true
    }
}

#[tokio::test]
async fn test_stream_chat_completion_attaches_session_and_cached_tokens_headers() {
    let backend = Arc::new(CachedMockBackend {
        model: "flm-test".to_owned(),
        cached_tokens: 42,
    });
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Stream hello"}],
        "stream": true,
        "response_format": {"type": "json_object"}
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-flm-session", "sess-sse-header-check")
        .body(Body::from(payload.to_string()))
        .expect("build request");

    let resp = app.oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), StatusCode::OK);

    let session_hdr = resp
        .headers()
        .get("x-flm-session")
        .map(|v| v.to_str().expect("valid ascii session header"));
    assert_eq!(
        session_hdr,
        Some("sess-sse-header-check"),
        "Streaming SSE response must attach x-flm-session header"
    );

    let cached_hdr = resp
        .headers()
        .get("x-flm-cached-tokens")
        .map(|v| v.to_str().expect("valid ascii header"));
    assert_eq!(
        cached_hdr,
        Some("42"),
        "Streaming SSE response must attach x-flm-cached-tokens header"
    );
}

#[tokio::test]
async fn test_media_ref_validation_and_perceptual_digest() {
    use base64::Engine as _;

    let raw_image_a = b"\x89PNG\r\n\x1a\nMOCK_IMAGE_PAYLOAD_ALPHA_1234567890";
    let raw_image_b = b"\x89PNG\r\n\x1a\nMOCK_IMAGE_PAYLOAD_BETA_9876543210!";
    let b64_a = base64::engine::general_purpose::STANDARD.encode(raw_image_a);
    let data_url_a = format!("data:image/png;base64,{b64_a}");

    let media_a = flm_serve::api::prep::try_parse_media_url(&data_url_a).expect("valid media a");
    let media_b =
        flm_tokenizer::MediaRef::from_validated_bytes(raw_image_b).expect("valid media b");

    assert_eq!(media_a.decoded_byte_len(), raw_image_a.len());
    assert_eq!(media_b.decoded_byte_len(), raw_image_b.len());
    assert_ne!(
        media_a.perceptual_digest(),
        media_b.perceptual_digest(),
        "Distinct media payloads must yield distinct perceptual digests"
    );

    assert!(
        flm_tokenizer::MediaRef::from_validated_bytes(&[]).is_err(),
        "Empty media bytes must be rejected"
    );
    assert!(
        flm_serve::api::prep::try_parse_media_url("data:image/png;base64,").is_err(),
        "Empty data URI payload must be rejected"
    );
    assert!(
        flm_serve::api::prep::try_parse_media_url("data:image/png;base64,!!!not-base64!!!")
            .is_err(),
        "Malformed base64 data URI must be rejected"
    );
}

#[tokio::test]
async fn test_stats_and_status_populate_live_counters() {
    let backend = Arc::new(CachedMockBackend {
        model: "flm-test".to_owned(),
        cached_tokens: 16,
    });
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(Arc::clone(&state));

    let chat_payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Generate live stats"}],
        "max_tokens": 8
    });
    let chat_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_payload.to_string()))
        .expect("build chat req");
    let chat_resp = app.clone().oneshot(chat_req).await.expect("chat oneshot");
    assert_eq!(chat_resp.status(), StatusCode::OK);

    let status_req = Request::builder()
        .method("GET")
        .uri("/v1/status")
        .body(Body::empty())
        .expect("build status req");
    let status_resp = app
        .clone()
        .oneshot(status_req)
        .await
        .expect("status oneshot");
    assert_eq!(status_resp.status(), StatusCode::OK);
    let status_bytes = axum::body::to_bytes(status_resp.into_body(), 65536)
        .await
        .expect("status bytes");
    let status_json: serde_json::Value =
        serde_json::from_slice(&status_bytes).expect("parse status json");
    let used_bytes = status_json["memory_pool_used_bytes"]
        .as_u64()
        .expect("memory_pool_used_bytes u64");
    assert!(
        used_bytes > 0,
        "/v1/status memory_pool_used_bytes must be non-zero after activity: {status_json}"
    );

    assert!(state.live_tokens_per_second() > 0.0);
    assert!(state.live_ttft_ms() > 0.0);
    assert!(state.live_inter_token_latency_ms() > 0.0);
}

#[tokio::test]
async fn test_embeddings_endpoint_returns_200_deterministic_l2_normalized_vectors() {
    let backend = Arc::new(CachedMockBackend {
        model: "flm-embed-test".to_owned(),
        cached_tokens: 0,
    });
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let emb_payload = serde_json::json!({
        "model": "flm-embed-test",
        "input": ["first semantic sentence", "second distinct sentence", "first semantic sentence"],
        "dimensions": 32
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(emb_payload.to_string()))
        .expect("build embeddings req");

    let resp = app.oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 65536)
        .await
        .expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("parse json");

    assert_eq!(json["object"], "list");
    let data = json["data"].as_array().expect("data array");
    assert_eq!(data.len(), 3);

    let vec0: Vec<f32> = data[0]["embedding"]
        .as_array()
        .expect("vec0")
        .iter()
        .map(|v| v.to_string().parse::<f32>().expect("f32"))
        .collect();
    let vec1: Vec<f32> = data[1]["embedding"]
        .as_array()
        .expect("vec1")
        .iter()
        .map(|v| v.to_string().parse::<f32>().expect("f32"))
        .collect();
    let vec2: Vec<f32> = data[2]["embedding"]
        .as_array()
        .expect("vec2")
        .iter()
        .map(|v| v.to_string().parse::<f32>().expect("f32"))
        .collect();

    assert_eq!(vec0.len(), 32);
    let norm0: f32 = vec0.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm1: f32 = vec1.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm0 - 1.0).abs() < 1e-4,
        "vec0 must be L2-normalized (norm={norm0})"
    );
    assert!(
        (norm1 - 1.0).abs() < 1e-4,
        "vec1 must be L2-normalized (norm={norm1})"
    );
    assert_eq!(
        vec0, vec2,
        "Identical inputs must produce deterministic embeddings"
    );
    assert_ne!(
        vec0, vec1,
        "Distinct inputs must produce distinct embeddings"
    );
    assert!(
        json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "usage.prompt_tokens must be populated"
    );
}

#[tokio::test]
async fn test_ratelimit_distinct_client_ips_via_headers_and_connect_info() {
    use std::net::SocketAddr;

    use axum::extract::ConnectInfo;

    let backend = Arc::new(CachedMockBackend {
        model: "flm-test".to_owned(),
        cached_tokens: 0,
    });
    let trusted_proxy_cidr: flm_serve::config::TrustedCidr =
        "10.0.0.0/8".parse().expect("valid trusted proxy cidr");
    let cfg = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(1),
        trusted_proxies: vec![trusted_proxy_cidr],
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend, cfg));
    let app = build_router(state);

    let trusted_proxy_peer = SocketAddr::from(([10, 0, 0, 1], 8080));
    let direct_untrusted_peer = SocketAddr::from(([198, 51, 100, 44], 54321));

    // Client IP 192.0.2.10 behind trusted proxy 10.0.0.1 consumes its burst of 1
    let req1 = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-forwarded-for", "192.0.2.10")
        .extension(ConnectInfo(trusted_proxy_peer))
        .body(Body::empty())
        .expect("req1");
    let resp1 = app.clone().oneshot(req1).await.expect("resp1");
    assert_eq!(resp1.status(), StatusCode::OK);

    // Second immediate request from 192.0.2.10 behind trusted proxy is rate-limited (429)
    let req2 = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-forwarded-for", "192.0.2.10")
        .extension(ConnectInfo(trusted_proxy_peer))
        .body(Body::empty())
        .expect("req2");
    let resp2 = app.clone().oneshot(req2).await.expect("resp2");
    assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);

    // Distinct client IP 192.0.2.20 behind trusted proxy gets its own bucket (200 OK)
    let req3 = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-forwarded-for", "192.0.2.20")
        .extension(ConnectInfo(trusted_proxy_peer))
        .body(Body::empty())
        .expect("req3");
    let resp3 = app.clone().oneshot(req3).await.expect("resp3");
    assert_eq!(
        resp3.status(),
        StatusCode::OK,
        "Distinct x-forwarded-for IP behind trusted proxy must receive an isolated bucket"
    );

    // Direct untrusted peer 198.51.100.44 ignores spoofed x-forwarded-for (192.0.2.10) and uses peer IP
    let req4 = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-forwarded-for", "192.0.2.10")
        .extension(ConnectInfo(direct_untrusted_peer))
        .body(Body::empty())
        .expect("req4");
    let resp4 = app.oneshot(req4).await.expect("resp4");
    assert_eq!(
        resp4.status(),
        StatusCode::OK,
        "Untrusted direct peer must ignore spoofed x-forwarded-for and get its own peer IP bucket"
    );
}
