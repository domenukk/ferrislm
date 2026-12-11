// verification-level: V5
//! Integration tests for `L137.F.2`: Ollama lifecycle parity (`/api/ps`, `/api/create`, `/api/copy`,
//! `/api/delete`, policy-gated `/api/experimental/web_search` & `/api/experimental/web_fetch`),
//! `llama-server` router-mode & stream control (`/models/load`, `/models/unload`, `/models/sse`,
//! `/v1/streams/lookup`, `/v1/chat/completions/control`), `GET /v1/flm/recommendations` with
//! `FitPlan::solve` ranking and SWR cache, and opt-in `[serve.logging] inference_requests` JSONL
//! logging with header secret redaction.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::{Body, Bytes},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode},
};
use flm_common::memory_budget::FitStatus;
use flm_serve::{
    AppState, ServeConfig,
    api::{
        flm::{
            RecommendationsResponse, clear_recommendations_cache_for_state,
            mark_recommendations_cache_stale_for_state,
        },
        llamacpp::{
            ModelLifecycleSseEvent, RouterModelLoadResponse, RouterModelUnloadResponse,
            StreamControlResponse, StreamLookupResponse,
        },
        ollama::{
            MockSearchProvider, OllamaCopyResponse, OllamaCreateResponse, OllamaDeleteResponse,
            OllamaPsResponse, OllamaShowResponse, OllamaTagsResponse, OllamaWebFetchResponse,
            OllamaWebSearchResponse, SearchResult, blob_ref_count_for_state,
            is_expose_web_enabled_for_state, set_expose_web_for_state,
            set_web_fetch_fixture_for_state, set_web_search_provider_for_state,
        },
    },
    build_router,
    middleware::logging::{
        InferenceRequestLogger, REDACTED_HEADER_VALUE, inference_request_logger_for_state,
        inference_requests_log_path_for_state, redact_headers,
        set_inference_requests_log_path_for_state,
    },
    names,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

fn test_state_and_router(model_name: &str) -> (Arc<AppState>, axum::Router) {
    let backend = Arc::new(MockBackend::new(model_name));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let router = build_router(Arc::clone(&state));
    (state, router)
}

async fn send_json_request(
    router: &axum::Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<serde_json::Value>,
) -> Result<(StatusCode, Bytes), Box<dyn std::error::Error>> {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req_body = match body {
        Some(val) => {
            builder = builder.header("content-type", "application/json");
            Body::from(serde_json::to_vec(&val)?)
        }
        None => Body::empty(),
    };
    let req = builder.body(req_body)?;
    let resp = router.clone().oneshot(req).await?;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await?;
    Ok((status, bytes))
}

#[tokio::test]
async fn test_router_models_load_unload_evict_and_sse_lifecycle()
-> Result<(), Box<dyn std::error::Error>> {
    let (_state, router) = test_state_and_router("edge0-8b");

    // 1. Load model A with max_loaded_models = 1
    let (status_a, bytes_a) = send_json_request(
        &router,
        Method::POST,
        names::PATH_MODELS_LOAD,
        &[],
        Some(serde_json::json!({
            "model": "qwen2.5-7b-instruct",
            "context_length": 16384,
            "size_vram": 4_294_967_296_u64,
            "keep_alive_secs": 600,
            "max_loaded_models": 1
        })),
    )
    .await?;
    assert_eq!(status_a, StatusCode::OK);
    let load_a: RouterModelLoadResponse = serde_json::from_slice(&bytes_a)?;
    assert_eq!(load_a.status, "loaded");
    assert!(load_a.success);
    assert_eq!(load_a.model, "qwen2.5-7b-instruct");
    assert_eq!(load_a.context_length, 16384);
    assert_eq!(load_a.size_vram, 4_294_967_296);
    assert_eq!(load_a.evicted_models.len(), 0);

    // 2. Load model B with max_loaded_models = 1 -> evicts model A
    let (status_b, bytes_b) = send_json_request(
        &router,
        Method::POST,
        names::PATH_V1_MODELS_LOAD,
        &[],
        Some(serde_json::json!({
            "model": "llama-3.2-3b-instruct",
            "context_length": 8192,
            "size_vram": 2_147_483_648_u64,
            "keep_alive_secs": 300,
            "max_loaded_models": 1
        })),
    )
    .await?;
    assert_eq!(status_b, StatusCode::OK);
    let load_b: RouterModelLoadResponse = serde_json::from_slice(&bytes_b)?;
    assert_eq!(load_b.status, "loaded");
    assert_eq!(load_b.model, "llama-3.2-3b-instruct");
    assert_eq!(
        load_b.evicted_models,
        vec!["qwen2.5-7b-instruct".to_owned()]
    );

    // 3. Unload model B explicitly
    let (status_u, bytes_u) = send_json_request(
        &router,
        Method::POST,
        names::PATH_MODELS_UNLOAD,
        &[],
        Some(serde_json::json!({
            "model": "llama-3.2-3b-instruct"
        })),
    )
    .await?;
    assert_eq!(status_u, StatusCode::OK);
    let unload_b: RouterModelUnloadResponse = serde_json::from_slice(&bytes_u)?;
    assert_eq!(unload_b.status, "unloaded");
    assert!(unload_b.success);
    assert!(unload_b.unloaded);
    assert_eq!(unload_b.model, "llama-3.2-3b-instruct");

    // 4. Inspect GET /models/sse (SSE stream) and verify `loaded`, `evicted`, `unloaded` events
    let (sse_status, sse_bytes) =
        send_json_request(&router, Method::GET, "/models/sse?follow=false", &[], None).await?;
    assert_eq!(sse_status, StatusCode::OK);
    let sse_text = std::str::from_utf8(&sse_bytes)?;
    assert!(
        sse_text.contains("event: loaded"),
        "SSE stream must contain 'event: loaded': {sse_text}"
    );
    assert!(
        sse_text.contains("event: evicted"),
        "SSE stream must contain 'event: evicted': {sse_text}"
    );
    assert!(
        sse_text.contains("event: unloaded"),
        "SSE stream must contain 'event: unloaded': {sse_text}"
    );

    // Also verify JSON snapshot mode (?stream=false) parses cleanly into Vec<ModelLifecycleSseEvent>
    let (json_status, json_bytes) = send_json_request(
        &router,
        Method::GET,
        "/v1/models/sse?stream=false",
        &[],
        None,
    )
    .await?;
    assert_eq!(json_status, StatusCode::OK);
    let events: Vec<ModelLifecycleSseEvent> = serde_json::from_slice(&json_bytes)?;
    assert!(events.len() >= 4);
    assert_eq!(events[0].event, "loaded");
    assert_eq!(events[0].model, "qwen2.5-7b-instruct");
    assert_eq!(events[1].event, "evicted");
    assert_eq!(events[1].model, "qwen2.5-7b-instruct");
    assert_eq!(
        events[1].evicted_by.as_deref(),
        Some("llama-3.2-3b-instruct")
    );
    assert_eq!(events[2].event, "loaded");
    assert_eq!(events[2].model, "llama-3.2-3b-instruct");
    assert_eq!(events[3].event, "unloaded");
    assert_eq!(events[3].model, "llama-3.2-3b-instruct");

    Ok(())
}

#[tokio::test]
async fn test_streams_lookup_and_chat_completions_control() -> Result<(), Box<dyn std::error::Error>>
{
    let (_state, router) = test_state_and_router("edge0-8b");

    // Start a streaming chat completion with an explicit x-request-id
    let stream_req = Request::builder()
        .method(Method::POST)
        .uri(names::PATH_V1_CHAT_COMPLETIONS)
        .header("content-type", "application/json")
        .header("x-request-id", "req-l137-stream-42")
        .body(Body::from(serde_json::to_vec(&serde_json::json!({
            "model": "edge0-8b",
            "stream": true,
            "messages": [{"role": "user", "content": "Stream control test"}]
        }))?))?;

    let stream_resp = router.clone().oneshot(stream_req).await?;
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let completion_id = match stream_resp.headers().get("x-flm-completion-id") {
        Some(val) => match val.to_str() {
            Ok(s) => s.to_owned(),
            Err(err) => {
                tracing::debug!(error = %err, "non-utf8 completion id header");
                "req-l137-stream-42".to_owned()
            }
        },
        None => "req-l137-stream-42".to_owned(),
    };

    // 1. Lookup active stream by x-request-id alias
    let (lookup_status, lookup_bytes) = send_json_request(
        &router,
        Method::GET,
        "/v1/streams/lookup?request_id=req-l137-stream-42",
        &[],
        None,
    )
    .await?;
    assert_eq!(lookup_status, StatusCode::OK);
    let lookup_resp: StreamLookupResponse = serde_json::from_slice(&lookup_bytes)?;
    assert!(lookup_resp.found);
    let entry = lookup_resp
        .stream
        .ok_or("Expected stream entry in lookup response")?;
    assert_eq!(entry.request_id, "req-l137-stream-42");
    assert_eq!(entry.completion_id, completion_id);
    assert_eq!(entry.status, "streaming");
    assert!(!entry.paused);
    assert!(!entry.cancelled);

    // 2. Pause stream via POST /v1/chat/completions/control
    let (pause_status, pause_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_V1_CHAT_COMPLETIONS_CONTROL,
        &[],
        Some(serde_json::json!({
            "request_id": "req-l137-stream-42",
            "action": "pause"
        })),
    )
    .await?;
    assert_eq!(pause_status, StatusCode::OK);
    let pause_resp: StreamControlResponse = serde_json::from_slice(&pause_bytes)?;
    assert!(pause_resp.applied);
    assert!(pause_resp.paused);
    assert!(!pause_resp.cancelled);
    assert_eq!(pause_resp.status, "paused");

    // Verify lookup reflects paused state
    let (_, paused_lookup_bytes) = send_json_request(
        &router,
        Method::GET,
        &format!("/v1/streams/lookup?request_id={completion_id}"),
        &[],
        None,
    )
    .await?;
    let paused_lookup: StreamLookupResponse = serde_json::from_slice(&paused_lookup_bytes)?;
    assert_eq!(
        paused_lookup.stream.as_ref().map(|s| s.status.as_str()),
        Some("paused")
    );

    // 3. Resume stream via POST /v1/chat/completions/control
    let (resume_status, resume_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_V1_CHAT_COMPLETIONS_CONTROL,
        &[],
        Some(serde_json::json!({
            "request_id": "req-l137-stream-42",
            "action": "resume"
        })),
    )
    .await?;
    assert_eq!(resume_status, StatusCode::OK);
    let resume_resp: StreamControlResponse = serde_json::from_slice(&resume_bytes)?;
    assert!(resume_resp.applied);
    assert!(!resume_resp.paused);
    assert!(!resume_resp.cancelled);
    assert_eq!(resume_resp.status, "streaming");

    // 4. Cancel stream via POST /v1/chat/completions/control
    let (cancel_status, cancel_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_V1_CHAT_COMPLETIONS_CONTROL,
        &[],
        Some(serde_json::json!({
            "request_id": "req-l137-stream-42",
            "action": "cancel"
        })),
    )
    .await?;
    assert_eq!(cancel_status, StatusCode::OK);
    let cancel_resp: StreamControlResponse = serde_json::from_slice(&cancel_bytes)?;
    assert!(cancel_resp.applied);
    assert!(cancel_resp.cancelled);
    assert!(!cancel_resp.paused);
    assert_eq!(cancel_resp.status, "cancelled");

    // Consuming the cancelled stream body terminates immediately
    let body_bytes = axum::body::to_bytes(stream_resp.into_body(), 1024 * 1024).await?;
    assert!(
        body_bytes.is_empty(),
        "Cancelled stream must halt chunk emission immediately"
    );

    Ok(())
}

#[tokio::test]
async fn test_ollama_lifecycle_create_copy_ps_and_shared_blob_delete_guard()
-> Result<(), Box<dyn std::error::Error>> {
    let (state, router) = test_state_and_router("edge0-8b");

    // Create a temporary weight blob file inside managed ollama_blobs_dir to verify the shared-blob reference guard on DELETE /api/delete
    let tmp_dir = flm_serve::api::ollama::lifecycle::ollama_blobs_dir()
        .join(format!("flm_l137_blob_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;
    let shared_blob_path = tmp_dir.join("shared_weights.gguf");
    std::fs::write(&shared_blob_path, b"GGUF_SHARED_WEIGHT_BLOB_PAYLOAD")?;
    let blob_path_str = shared_blob_path.to_string_lossy().into_owned();

    let modelfile = format!(
        "FROM {blob_path_str}\n\
         SYSTEM \"You are a pirate assistant.\"\n\
         TEMPLATE \"{{{{ .System }}}}\\n{{{{ .Prompt }}}}\"\n\
         PARAMETER temperature 0.35\n\
         PARAMETER num_ctx 16384\n\
         ADAPTER /tmp/pirate-lora.safetensors\n\
         LICENSE \"Apache-2.0\"\n\
         MESSAGE user \"Ahoy\"\n\
         MESSAGE assistant \"Arrr!\""
    );

    // 1. POST /api/create compiles ModelfileSpec into registered alias `pirate-model:v1`
    let (create_status, create_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_CREATE,
        &[],
        Some(serde_json::json!({
            "name": "pirate-model:v1",
            "modelfile": modelfile
        })),
    )
    .await?;
    assert_eq!(create_status, StatusCode::OK);
    let create_resp: OllamaCreateResponse = serde_json::from_slice(&create_bytes)?;
    assert_eq!(create_resp.status, "success");
    assert_eq!(create_resp.model, "pirate-model:v1");
    assert_eq!(create_resp.from, blob_path_str);
    assert_eq!(
        create_resp.system.as_deref(),
        Some("You are a pirate assistant.")
    );
    assert_eq!(
        create_resp.adapter.as_deref(),
        Some("/tmp/pirate-lora.safetensors")
    );
    assert_eq!(create_resp.license.as_deref(), Some("Apache-2.0"));
    assert_eq!(create_resp.messages.len(), 2);
    assert!(create_resp.digest.starts_with("sha256:"));
    assert_eq!(blob_ref_count_for_state(&state, &shared_blob_path), 1);

    // 2. POST /api/copy duplicates `pirate-model:v1` -> `pirate-model:backup` sharing the same blob
    let (copy_status, copy_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_COPY,
        &[],
        Some(serde_json::json!({
            "source": "pirate-model:v1",
            "destination": "pirate-model:backup"
        })),
    )
    .await?;
    assert_eq!(copy_status, StatusCode::OK);
    let copy_resp: OllamaCopyResponse = serde_json::from_slice(&copy_bytes)?;
    assert_eq!(copy_resp.status, "success");
    assert_eq!(copy_resp.source, "pirate-model:v1");
    assert_eq!(copy_resp.destination, "pirate-model:backup");
    assert_eq!(blob_ref_count_for_state(&state, &shared_blob_path), 2);

    // Verify GET /api/tags lists both aliases and POST /api/show returns compiled Modelfile details
    let (tags_status, tags_bytes) =
        send_json_request(&router, Method::GET, names::PATH_API_TAGS, &[], None).await?;
    assert_eq!(tags_status, StatusCode::OK);
    let tags_resp: OllamaTagsResponse = serde_json::from_slice(&tags_bytes)?;
    assert!(tags_resp.models.iter().any(|m| m.name == "pirate-model:v1"));
    assert!(
        tags_resp
            .models
            .iter()
            .any(|m| m.name == "pirate-model:backup")
    );

    let (show_status, show_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_SHOW,
        &[],
        Some(serde_json::json!({ "name": "pirate-model:backup" })),
    )
    .await?;
    assert_eq!(show_status, StatusCode::OK);
    let show_resp: OllamaShowResponse = serde_json::from_slice(&show_bytes)?;
    assert_eq!(show_resp.system, "You are a pirate assistant.");
    assert!(show_resp.parameters.contains("num_ctx 16384"));

    // 3. Verify GET /api/ps reports loaded models, size_vram, context_length, and expires_at per keep_alive
    let (_, chat_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_GENERATE,
        &[],
        Some(serde_json::json!({
            "model": "pirate-model:v1",
            "prompt": "Hello",
            "stream": false,
            "keep_alive": "15m"
        })),
    )
    .await?;
    assert!(!chat_bytes.is_empty());

    let (ps_status, ps_bytes) =
        send_json_request(&router, Method::GET, names::PATH_API_PS, &[], None).await?;
    assert_eq!(ps_status, StatusCode::OK);
    let ps_resp: OllamaPsResponse = serde_json::from_slice(&ps_bytes)?;
    assert_ne!(ps_resp.models.len(), 0);
    assert!(ps_resp.models[0].size_vram > 0);
    assert!(ps_resp.models[0].context_length > 0);
    assert_ne!(ps_resp.models[0].expires_at, "");

    // 4. DELETE /api/delete on `pirate-model:v1` must NOT unlink `shared_blob_path` because `pirate-model:backup` still references it!
    let (del1_status, del1_bytes) = send_json_request(
        &router,
        Method::DELETE,
        names::PATH_API_DELETE,
        &[],
        Some(serde_json::json!({ "name": "pirate-model:v1" })),
    )
    .await?;
    assert_eq!(del1_status, StatusCode::OK);
    let del1_resp: OllamaDeleteResponse = serde_json::from_slice(&del1_bytes)?;
    assert_eq!(del1_resp.status, "deleted");
    assert_eq!(del1_resp.remaining_blob_refs, 1);
    assert!(!del1_resp.blob_unlinked);
    assert!(
        shared_blob_path.exists(),
        "Shared blob must NOT be unlinked while pirate-model:backup still references it"
    );

    // 5. DELETE /api/delete on `pirate-model:backup` decrements refcount to 0 and unlinks the blob
    let (del2_status, del2_bytes) = send_json_request(
        &router,
        Method::DELETE,
        names::PATH_API_DELETE,
        &[],
        Some(serde_json::json!({ "name": "pirate-model:backup" })),
    )
    .await?;
    assert_eq!(del2_status, StatusCode::OK);
    let del2_resp: OllamaDeleteResponse = serde_json::from_slice(&del2_bytes)?;
    assert_eq!(del2_resp.remaining_blob_refs, 0);
    assert!(del2_resp.blob_unlinked);
    assert!(
        !shared_blob_path.exists(),
        "Blob should be unlinked once zero tags reference it"
    );

    if let Err(err) = std::fs::remove_dir_all(&tmp_dir) {
        tracing::debug!(error = %err, "cleanup temp dir");
    }
    Ok(())
}

#[tokio::test]
async fn test_ollama_experimental_web_search_and_fetch_policy_gate()
-> Result<(), Box<dyn std::error::Error>> {
    let (state, router) = test_state_and_router("edge0-8b");

    // Default policy: expose_web is false -> both endpoints MUST return 403 Forbidden
    assert!(!is_expose_web_enabled_for_state(&state));

    let (search_403_status, _) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
        &[],
        Some(serde_json::json!({ "query": "rust llama.cpp parity" })),
    )
    .await?;
    assert_eq!(search_403_status, StatusCode::FORBIDDEN);

    let (fetch_403_status, _) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_EXPERIMENTAL_WEB_FETCH,
        &[],
        Some(serde_json::json!({ "url": "https://example.invalid/docs" })),
    )
    .await?;
    assert_eq!(fetch_403_status, StatusCode::FORBIDDEN);

    // Explicitly enable expose_web = true and configure deterministic offline provider/fixture
    set_expose_web_for_state(&state, true);
    assert!(is_expose_web_enabled_for_state(&state));

    set_web_search_provider_for_state(
        &state,
        Arc::new(MockSearchProvider::with_default_results(vec![
            SearchResult {
                title: "Result for ferrislm router".to_owned(),
                url: "https://example.invalid/result".to_owned(),
                snippet: "Top match for ferrislm router".to_owned(),
            },
        ])),
    );
    set_web_fetch_fixture_for_state(
        &state,
        "https://example.invalid/docs",
        OllamaWebFetchResponse {
            url: "https://example.invalid/docs".to_owned(),
            title: "FerrisLM Docs".to_owned(),
            content: "Hello Web Fetch".to_owned(),
            links: vec!["https://example.invalid/home".to_owned()],
        },
    );

    let (search_ok_status, search_ok_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
        &[],
        Some(serde_json::json!({ "query": "ferrislm router", "max_results": 3 })),
    )
    .await?;
    assert_eq!(search_ok_status, StatusCode::OK);
    let search_resp: OllamaWebSearchResponse = serde_json::from_slice(&search_ok_bytes)?;
    assert_eq!(search_resp.results.len(), 1);
    assert_eq!(search_resp.results[0].title, "Result for ferrislm router");

    let (fetch_ok_status, fetch_ok_bytes) = send_json_request(
        &router,
        Method::POST,
        names::PATH_API_EXPERIMENTAL_WEB_FETCH,
        &[],
        Some(serde_json::json!({ "url": "https://example.invalid/docs" })),
    )
    .await?;
    assert_eq!(fetch_ok_status, StatusCode::OK);
    let fetch_resp: OllamaWebFetchResponse = serde_json::from_slice(&fetch_ok_bytes)?;
    assert_eq!(fetch_resp.title, "FerrisLM Docs");
    assert!(fetch_resp.content.contains("Hello Web Fetch"));

    Ok(())
}

fn seed_synth_recommendation_models() {
    let make_synth = |repo: &str, name: &str, params: u64, bytes: u64| flm_get::HubModelSummary {
        repo_id: repo.to_owned(),
        author: "synth-org".to_owned(),
        model_name: name.to_owned(),
        downloads: 1_000,
        likes: 50,
        trending_score: 10.0,
        parameter_count: Some(params),
        formatted_params: flm_get::format_parameter_count(Some(params)),
        estimated_disk_bytes: Some(bytes),
        quantization_hint: Some("4bit".to_owned()),
        pipeline_tag: Some("text-generation".to_owned()),
        tags: vec!["safetensors".to_owned(), "4bit".to_owned()],
        last_modified: None,
        created_at: None,
        modalities: flm_get::ModelModalityCapabilities::default(),
        device_fit: None,
        is_pinned_official: true,
        compatibility: flm_get::FlmCompatibilityVerdict::SupportedQuantized {
            arch: "llama".to_owned(),
            bits: 4,
        },
        optimal_rank: None,
        repo_access: flm_get::HubRepoAccessMetadata::default(),
    };
    flm_get::PinnedModelCatalog::record_discovered_models(&[
        make_synth(
            "synth-org/tiny-1b-4bit",
            "tiny-1b-4bit",
            1_000_000_000,
            600_000_000,
        ),
        make_synth(
            "synth-org/medium-8b-4bit",
            "medium-8b-4bit",
            8_000_000_000,
            5_368_709_120,
        ),
        make_synth(
            "synth-org/large-70b-4bit",
            "large-70b-4bit",
            70_000_000_000,
            40_000_000_000,
        ),
    ]);
}

async fn assert_opt_in_redacted_inference_logging(
    state: &Arc<AppState>,
    router: &axum::Router,
) -> Result<(), Box<dyn std::error::Error>> {
    // 4. Opt-in `[serve.logging] inference_requests` JSONL logger verification:
    //    By default, no path is configured (`None`)
    assert!(inference_requests_log_path_for_state(state).is_none());
    assert!(!inference_request_logger_for_state(state).is_enabled());

    let temp_dir = tempfile::tempdir()?;
    let log_file = temp_dir.path().join("inference_requests.jsonl");

    // Send a request BEFORE enabling logging -> file must not exist
    let (unlogged_status, _) = send_json_request(
        router,
        Method::POST,
        names::PATH_V1_CHAT_COMPLETIONS,
        &[("authorization", "Bearer sk-secret-unlogged")],
        Some(serde_json::json!({
            "model": "edge0-8b",
            "messages": [{"role": "user", "content": "Hello unlogged"}]
        })),
    )
    .await?;
    assert_eq!(unlogged_status, StatusCode::OK);
    assert!(
        !log_file.exists(),
        "Inference request log file must NOT be created when disabled by default"
    );

    // Enable opt-in JSONL logging on `state`
    set_inference_requests_log_path_for_state(state, Some(log_file.clone()));
    assert_eq!(
        inference_requests_log_path_for_state(state),
        Some(log_file.clone())
    );
    assert!(inference_request_logger_for_state(state).is_enabled());

    // Send an inference request with sensitive `Authorization` and `x-api-key` headers
    let (chat_status, _) = send_json_request(
        router,
        Method::POST,
        names::PATH_V1_CHAT_COMPLETIONS,
        &[
            ("authorization", "Bearer sk-super-secret-token-999"),
            ("x-api-key", "ak-private-key-12345"),
            ("x-custom-client", "ferrislm-test-suite"),
        ],
        Some(serde_json::json!({
            "model": "edge0-8b",
            "messages": [{"role": "user", "content": "Hello logged"}]
        })),
    )
    .await?;
    assert_eq!(chat_status, StatusCode::OK);

    // Read JSONL entries and verify secrets are redacted and never appear in plaintext
    let raw_jsonl = std::fs::read_to_string(&log_file)?;
    assert!(!raw_jsonl.contains("sk-super-secret-token-999"));
    assert!(!raw_jsonl.contains("ak-private-key-12345"));

    let logger = InferenceRequestLogger::with_path(&log_file);
    let entries = logger.read_entries()?;
    assert_eq!(entries.len(), 1);
    let first_entry = entries
        .first()
        .ok_or("expected exactly one logged inference entry")?;
    assert_eq!(first_entry.method, "POST");
    assert_eq!(first_entry.route, names::PATH_V1_CHAT_COMPLETIONS);
    assert_eq!(first_entry.status, Some(200));
    assert_eq!(
        first_entry.headers.get("authorization").map(String::as_str),
        Some(REDACTED_HEADER_VALUE)
    );
    assert_eq!(
        first_entry.headers.get("x-api-key").map(String::as_str),
        Some(REDACTED_HEADER_VALUE)
    );
    assert_eq!(
        first_entry
            .headers
            .get("x-custom-client")
            .map(String::as_str),
        Some("ferrislm-test-suite")
    );

    // Also verify `redact_headers` helper directly
    let mut raw_map = HeaderMap::new();
    raw_map.insert(
        "authorization",
        HeaderValue::from_static("Bearer top-secret"),
    );
    let redacted_map = redact_headers(&raw_map);
    assert_eq!(
        redacted_map.get("authorization").map(String::as_str),
        Some(REDACTED_HEADER_VALUE)
    );

    set_inference_requests_log_path_for_state(state, None);
    if let Err(err) = temp_dir.close() {
        tracing::debug!(error = %err, "cleanup log temp dir");
    }
    Ok(())
}

#[tokio::test]
async fn test_recommendations_device_fit_ranking_and_opt_in_redacted_inference_logging()
-> Result<(), Box<dyn std::error::Error>> {
    seed_synth_recommendation_models();
    let (state, router) = test_state_and_router("edge0-8b");
    clear_recommendations_cache_for_state(&state);

    // 1. Query GET /v1/flm/recommendations with a 6.5 GiB budget and 16384 context target:
    //    - Small models (~0.6B - 3B) -> FitStatus::Fits
    //    - Medium models (~7B - 8B) -> FitStatus::FitsReduced (context stepped down from 16384)
    //    - Large models (~70B) -> FitStatus::DoesNotFit
    let budget_bytes: u64 = 6_979_321_856; // 6.5 GiB
    let (rec1_status, rec1_bytes) = send_json_request(
        &router,
        Method::GET,
        &format!(
            "/v1/flm/recommendations?available_budget_bytes={budget_bytes}&target_context_len=16384"
        ),
        &[],
        None,
    )
    .await?;
    assert_eq!(rec1_status, StatusCode::OK);
    let rec1: RecommendationsResponse = serde_json::from_slice(&rec1_bytes)?;
    assert_eq!(rec1.cache_status, "miss");
    assert_ne!(rec1.recommendations.len(), 0);

    let has_fits = rec1
        .recommendations
        .iter()
        .any(|r| matches!(r.fit_status, FitStatus::Fits));
    let has_reduced = rec1
        .recommendations
        .iter()
        .any(|r| matches!(r.fit_status, FitStatus::FitsReduced { .. }));
    let has_dne = rec1
        .recommendations
        .iter()
        .any(|r| matches!(r.fit_status, FitStatus::DoesNotFit { .. }));
    assert!(has_fits, "Expected at least one FitStatus::Fits model");
    assert!(
        has_reduced,
        "Expected at least one FitStatus::FitsReduced model"
    );
    assert!(has_dne, "Expected at least one FitStatus::DoesNotFit model");

    // Verify monotonic ranking: Fits (0) <= FitsReduced (1) <= DoesNotFit (2)
    let rank = |s: &FitStatus| -> u8 {
        match s {
            FitStatus::Fits => 0,
            FitStatus::FitsReduced { .. } => 1,
            FitStatus::DoesNotFit { .. } => 2,
        }
    };
    for pair in rec1.recommendations.windows(2) {
        assert!(
            rank(&pair[0].fit_status) <= rank(&pair[1].fit_status),
            "Recommendations out of order: {:?} before {:?}",
            pair[0].fit_status,
            pair[1].fit_status
        );
    }

    // 2. Second request hits fresh SWR cache
    let (_, rec2_bytes) = send_json_request(
        &router,
        Method::GET,
        &format!(
            "/v1/flm/recommendations?available_budget_bytes={budget_bytes}&target_context_len=16384"
        ),
        &[],
        None,
    )
    .await?;
    let rec2: RecommendationsResponse = serde_json::from_slice(&rec2_bytes)?;
    assert_eq!(rec2.cache_status, "fresh");

    // 3. Mark cache stale (or trigger model load/unload) -> next request returns `stale_revalidated`
    mark_recommendations_cache_stale_for_state(&state);
    let (_, rec3_bytes) = send_json_request(
        &router,
        Method::GET,
        &format!(
            "/v1/flm/recommendations?available_budget_bytes={budget_bytes}&target_context_len=16384"
        ),
        &[],
        None,
    )
    .await?;
    let rec3: RecommendationsResponse = serde_json::from_slice(&rec3_bytes)?;
    assert_eq!(rec3.cache_status, "stale_revalidated");

    assert_opt_in_redacted_inference_logging(&state, &router).await
}
