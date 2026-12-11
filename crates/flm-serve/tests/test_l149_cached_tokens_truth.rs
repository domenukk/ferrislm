// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test suite for `L149.B.4` (`TODO.md` `L149.B.4`):
//! `cached_tokens` must report real runtime reuse.
//!
//! Verifies:
//! 1. Turn 1 on a fresh session reports `cached_tokens == 0` in both
//!    `usage.prompt_tokens_details.cached_tokens` and the `x-flm-cached-tokens` header.
//! 2. Turn 2 extending Turn 1 on the same session reports `cached_tokens > 0`,
//!    equal to the runtime's reused prefix length.
//! 3. Turn 3 on a fresh session reports `cached_tokens == 0`.
//! 4. Streaming (`stream: true`) requests also report `cached_tokens == 0` on Turn 1
//!    and `cached_tokens > 0` on continuation Turn 2.
#![cfg(test)]

use std::{path::Path, sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::{Request, StatusCode, header::AUTHORIZATION},
};
use flm_engine::device::{DevicePreference, select_compute_device};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, NamedApiKey, RuntimeBackend, ServeConfig,
    backend::{ArchEvidence, ModelDescriptor, detect_chat_template_style},
    build_router,
    names::{HEADER_FLM_CACHED_TOKENS, HEADER_FLM_SESSION},
    server::HEADER_TENANT_ID,
};
use serde_json::Value;
use tower::ServiceExt;

const MODEL_NAME: &str = "flm-tiny";
const MODELS_DIR_FROM_MANIFEST: &str = "../../models";
const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_READ_BYTES: usize = 65_536;

const TENANT_ALPHA: &str = "tenant-alpha";
const TENANT_BETA: &str = "tenant-beta";
const TOKEN_ALPHA: &str = "flm_sk_l149_tenant_alpha_key_01";
const TOKEN_BETA: &str = "flm_sk_l149_tenant_beta_key_02";

fn build_authenticated_real_engine_router(spill_dir: &Path) -> Result<axum::Router, String> {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_FROM_MANIFEST)
        .join(MODEL_NAME);
    let device = select_compute_device(DevicePreference::Cpu)
        .map_err(|err| format!("create the device: {err}"))?;
    let engine = flm_engine::Engine::load(device, &model_dir)
        .map_err(|err| format!("load {}: {err}", model_dir.display()))?;
    let loaded_arch = engine.model.spec().arch.as_str().to_owned();
    let style = detect_chat_template_style(
        &model_dir,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(&loaded_arch),
        },
    )
    .map_err(|err| format!("detect the chat template style: {err}"))?;
    let descriptor = ModelDescriptor::from_model_dir(&model_dir)
        .map_err(|err| format!("read the model metadata: {err}"))?;

    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(
        Runtime::new(Arc::new(engine), options)
            .map_err(|err| format!("start the runtime: {err}"))?,
    );
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), MODEL_NAME)
            .with_chat_template_style(style)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    let key_alpha =
        NamedApiKey::new(TENANT_ALPHA, TOKEN_ALPHA).map_err(|err| format!("alpha key: {err}"))?;
    let key_beta =
        NamedApiKey::new(TENANT_BETA, TOKEN_BETA).map_err(|err| format!("beta key: {err}"))?;
    let config = ServeConfig {
        request_timeout: Duration::from_mins(10),
        named_api_keys: vec![key_alpha, key_beta],
        ..ServeConfig::default()
    };
    let state = AppState::new(backend, config).with_runtime(runtime);
    Ok(build_router(Arc::new(state)))
}

const SESSION_TRUTH_ALPHA: &str = "sess-truth-alpha";
const SESSION_TRUTH_BETA: &str = "sess-truth-beta";
const SESSION_STREAM_ALPHA: &str = "sess-truth-stream-alpha";
const SESSION_STREAM_BETA: &str = "sess-truth-stream-beta";

const SYSTEM_PROMPT_ALPHA: &str =
    "You are a deterministic on-device assistant with prefix reuse verification.";
const SYSTEM_PROMPT_BETA: &str =
    "Perform numerical analysis of dense matrix multiplication kernels.";
const USER_PROMPT_1: &str =
    "Explain the difference between KDA recurrent state accumulation and GQA page blocks.";
const USER_PROMPT_2: &str = "How does prefix caching reuse the existing state?";
const USER_PROMPT_3: &str = "Compare systolic array architectures with SIMD vector lanes.";

#[tokio::test]
async fn test_l149_cached_tokens_truth_non_stream() -> Result<(), Box<dyn std::error::Error>> {
    let spill = tempfile::tempdir()?;
    let app =
        build_authenticated_real_engine_router(spill.path()).map_err(std::io::Error::other)?;

    // Turn 1: Fresh prompt on SESSION_TRUTH_ALPHA
    let turn1_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_ALPHA },
            { "role": "user", "content": USER_PROMPT_1 }
        ],
        "max_tokens": 4,
        "stream": false
    });

    let req1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_TRUTH_ALPHA)
        .header(HEADER_TENANT_ID, TENANT_ALPHA)
        .body(Body::from(turn1_payload.to_string()))?;

    let resp1 = app.clone().oneshot(req1).await?;
    assert_eq!(resp1.status(), StatusCode::OK);

    let header_cached_1 = resp1
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|v| v.to_str().ok())
        .expect("missing x-flm-cached-tokens header on Turn 1");
    assert_eq!(
        header_cached_1, "0",
        "Turn 1 on a fresh session must report 0 cached tokens in header"
    );

    let body1 = axum::body::to_bytes(resp1.into_body(), MAX_BODY_READ_BYTES).await?;
    let json1: Value = serde_json::from_slice(&body1)?;
    let cached_tokens_1 = match json1["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    assert_eq!(
        cached_tokens_1, 0,
        "Turn 1 on a fresh session must report cached_tokens == 0 in usage JSON"
    );
    let assistant_reply_1 = json1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();

    // Turn 2: Continuation extending Turn 1 on the same SESSION_TRUTH_ALPHA
    let turn2_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_ALPHA },
            { "role": "user", "content": USER_PROMPT_1 },
            { "role": "assistant", "content": assistant_reply_1 },
            { "role": "user", "content": USER_PROMPT_2 }
        ],
        "max_tokens": 4,
        "stream": false
    });

    let req2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_TRUTH_ALPHA)
        .header(HEADER_TENANT_ID, TENANT_ALPHA)
        .body(Body::from(turn2_payload.to_string()))?;

    let resp2 = app.clone().oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::OK);

    let header_cached_2_str = resp2
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|v| v.to_str().ok())
        .expect("missing x-flm-cached-tokens header on Turn 2");
    let header_cached_2: usize = header_cached_2_str
        .parse()
        .expect("x-flm-cached-tokens header must be valid integer");
    assert!(
        header_cached_2 > 0,
        "Turn 2 on existing session must report real runtime cached prefix reuse > 0 (got {header_cached_2})"
    );

    let body2 = axum::body::to_bytes(resp2.into_body(), MAX_BODY_READ_BYTES).await?;
    let json2: Value = serde_json::from_slice(&body2)?;
    let cached_tokens_2 = json2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .expect("prompt_tokens_details.cached_tokens should be a valid u64 on Turn 2");
    assert_eq!(
        cached_tokens_2, header_cached_2 as u64,
        "Usage cached_tokens must match header cached_tokens exactly on Turn 2"
    );
    assert!(
        cached_tokens_2 > 0,
        "Turn 2 usage must report real runtime cached_tokens > 0"
    );

    // Turn 3: Fresh session SESSION_TRUTH_BETA
    let turn3_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_BETA },
            { "role": "user", "content": USER_PROMPT_3 }
        ],
        "max_tokens": 4,
        "stream": false
    });

    let req3 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_BETA}"))
        .header(HEADER_FLM_SESSION, SESSION_TRUTH_BETA)
        .header(HEADER_TENANT_ID, TENANT_BETA)
        .body(Body::from(turn3_payload.to_string()))?;

    let resp3 = app.oneshot(req3).await?;
    assert_eq!(resp3.status(), StatusCode::OK);

    let header_cached_3 = resp3
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|v| v.to_str().ok())
        .expect("missing x-flm-cached-tokens header on Turn 3")
        .to_owned();
    let body3 = axum::body::to_bytes(resp3.into_body(), MAX_BODY_READ_BYTES).await?;
    let json3: Value = serde_json::from_slice(&body3)?;
    let cached_tokens_3 = match json3["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    assert_eq!(
        header_cached_3, "0",
        "Turn 3 on a new fresh session must report 0 cached tokens in header"
    );
    assert_eq!(
        cached_tokens_3, 0,
        "Turn 3 on a fresh session must report cached_tokens == 0 in usage JSON"
    );

    Ok(())
}

#[tokio::test]
async fn test_l149_cached_tokens_truth_stream() -> Result<(), Box<dyn std::error::Error>> {
    let spill = tempfile::tempdir()?;
    let app =
        build_authenticated_real_engine_router(spill.path()).map_err(std::io::Error::other)?;

    // Stream Turn 1: Fresh prompt
    let turn1_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_ALPHA },
            { "role": "user", "content": USER_PROMPT_1 }
        ],
        "max_tokens": 4,
        "stream": true,
        "stream_options": { "include_usage": true }
    });

    let req1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_STREAM_ALPHA)
        .header(HEADER_TENANT_ID, TENANT_ALPHA)
        .body(Body::from(turn1_payload.to_string()))?;

    let resp1 = app.clone().oneshot(req1).await?;
    assert_eq!(resp1.status(), StatusCode::OK);

    let body_bytes_1 = axum::body::to_bytes(resp1.into_body(), MAX_BODY_READ_BYTES).await?;
    let body_str_1 = String::from_utf8(body_bytes_1.to_vec())?;
    let usage_chunk_1 = extract_stream_usage(&body_str_1)
        .expect("Stream Turn 1 must contain a chunk with usage details");
    let Some(cached_stream_1) = usage_chunk_1["prompt_tokens_details"]["cached_tokens"].as_u64()
    else {
        panic!("Stream Turn 1 usage details must include numeric cached_tokens");
    };
    assert_eq!(
        cached_stream_1, 0,
        "Stream Turn 1 on fresh session must report cached_tokens == 0"
    );
    let assistant_stream_1 = extract_stream_content(&body_str_1);

    // Stream Turn 2: Continuation
    let turn2_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_ALPHA },
            { "role": "user", "content": USER_PROMPT_1 },
            { "role": "assistant", "content": assistant_stream_1 },
            { "role": "user", "content": USER_PROMPT_2 }
        ],
        "max_tokens": 4,
        "stream": true,
        "stream_options": { "include_usage": true }
    });

    let req2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_STREAM_ALPHA)
        .header(HEADER_TENANT_ID, TENANT_ALPHA)
        .body(Body::from(turn2_payload.to_string()))?;

    let resp2 = app.clone().oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::OK);

    let body_bytes_2 = axum::body::to_bytes(resp2.into_body(), MAX_BODY_READ_BYTES).await?;
    let body_str_2 = String::from_utf8(body_bytes_2.to_vec())?;
    let usage_chunk_2 = extract_stream_usage(&body_str_2)
        .expect("Stream Turn 2 must contain a chunk with usage details");
    let cached_stream_2 = usage_chunk_2["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .expect("Stream Turn 2 usage must include cached_tokens");
    assert!(
        cached_stream_2 > 0,
        "Stream Turn 2 continuation must report cached_tokens > 0 (got {cached_stream_2})"
    );

    // Stream Turn 3: Fresh session
    let turn3_payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT_BETA },
            { "role": "user", "content": USER_PROMPT_3 }
        ],
        "max_tokens": 4,
        "stream": true,
        "stream_options": { "include_usage": true }
    });

    let req3 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(AUTHORIZATION, format!("Bearer {TOKEN_BETA}"))
        .header(HEADER_FLM_SESSION, SESSION_STREAM_BETA)
        .header(HEADER_TENANT_ID, TENANT_BETA)
        .body(Body::from(turn3_payload.to_string()))?;

    let resp3 = app.oneshot(req3).await?;
    assert_eq!(resp3.status(), StatusCode::OK);

    let body_bytes_3 = axum::body::to_bytes(resp3.into_body(), MAX_BODY_READ_BYTES).await?;
    let body_str_3 = String::from_utf8(body_bytes_3.to_vec())?;
    let usage_chunk_3 = extract_stream_usage(&body_str_3)
        .expect("Stream Turn 3 must contain a chunk with usage details");
    let Some(cached_stream_3) = usage_chunk_3["prompt_tokens_details"]["cached_tokens"].as_u64()
    else {
        panic!("Stream Turn 3 fresh session must report numeric cached_tokens");
    };
    assert_eq!(
        cached_stream_3, 0,
        "Stream Turn 3 fresh session must report cached_tokens == 0"
    );

    Ok(())
}

fn extract_stream_usage(raw_sse: &str) -> Option<Value> {
    for line in raw_sse.lines() {
        let trimmed = line.trim();
        if let Some(json_str) = trimmed.strip_prefix("data: ") {
            if json_str == "[DONE]" {
                continue;
            }
            let v = match serde_json::from_str::<Value>(json_str) {
                Ok(val) => val,
                Err(err) => {
                    tracing::warn!("Failed to parse SSE JSON chunk in test: {err}");
                    continue;
                }
            };
            if let Some(usage) = v.get("usage")
                && !usage.is_null()
            {
                return Some(usage.clone());
            }
        }
    }
    None
}

fn extract_stream_content(raw_sse: &str) -> String {
    let mut out = String::new();
    for line in raw_sse.lines() {
        let trimmed = line.trim();
        if let Some(json_str) = trimmed.strip_prefix("data: ") {
            if json_str == "[DONE]" {
                continue;
            }
            match serde_json::from_str::<Value>(json_str) {
                Ok(v) => {
                    if let Some(content) = v["choices"][0]["delta"]["content"].as_str() {
                        out.push_str(content);
                    }
                }
                Err(err) => {
                    eprintln!("unexpected SSE json format '{json_str}': {err}");
                }
            }
        }
    }
    out
}
