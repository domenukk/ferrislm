// verification-level: V5
//! Integration tests for `L76.F.6` (`FLM-SERVE-1`):
//! Bridge `flm-serve` to `flm-runtime` Scheduler (`crates/flm-serve/src/inference/backend.rs`,
//! `crates/flm-serve/src/routes/chat/`, `crates/flm-serve/src/server.rs`).
//!
//! Verifies end-to-end through `flm-serve`:
//! 1. `x-flm-session` multi-turn session pinning (`SessionId`) and `RadixKvCache` prefix hit reuse (`cached_tokens > 0`).
//! 2. `TenantScope` binding and cross-tenant session & `RadixKvCache` isolation (`403 Forbidden` on cross-tenant session reuse).
//! 3. `PrefillAdmissionQueue` gating (`max_active_prefill_slots = 1`), `AppState::queue_depth`, and `RunPriority` admission ordering.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::{Runtime, RuntimeOptions, Scheduling, SessionId, TenantId};
use flm_serve::{
    AppState, InferenceBackend, NamedApiKey, RuntimeBackend, ServeConfig, Server, build_router,
    names::{HEADER_FLM_CACHED_TOKENS, HEADER_FLM_PRIORITY, HEADER_FLM_SESSION},
    server::HEADER_TENANT_ID,
};
use tower::ServiceExt;

const TEST_MODEL_NAME: &str = "bailing-runtime-bridge-model";
const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_READ_BYTES: usize = 65_536;

const TENANT_ALPHA: &str = "tenant-alpha";
const TENANT_BETA: &str = "tenant-beta";
const TOKEN_ALPHA: &str = "flm_sk_tenant_alpha_test_key_01";
const TOKEN_BETA: &str = "flm_sk_tenant_beta_test_key_02";
const SESSION_MULTI_TURN: &str = "sess-multi-turn-1";
const SESSION_ISOLATED_ALPHA: &str = "sess-isolated-alpha";
const SESSION_ISOLATED_BETA: &str = "sess-isolated-beta";

const SESSION_PREFILL_HOLDER: &str = "prefill-slot-holder";
const SESSION_PREFILL_BULK: &str = "prefill-queued-bulk";
const SESSION_PREFILL_INTERACTIVE: &str = "prefill-queued-interactive";

const SINGLE_PREFILL_SLOT: usize = 1;
const PREFILL_GATE_HOLD_MS: u64 = 90;

fn build_test_runtime_backend(max_active_prefill_slots: usize) -> Arc<RuntimeBackend> {
    let options = RuntimeOptions {
        max_sessions: None,
        max_active_prefill_slots,
        max_queue_depth: 32,
        scheduling: Scheduling::default(),
        ..RuntimeOptions::default()
    };
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let device =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("cpu device");
    let engine = Arc::new(flm_engine::Engine::load(device, &model_dir).expect("load flm-tiny"));
    let rt = Arc::new(Runtime::new(engine, options).expect("start runtime"));
    Arc::new(
        RuntimeBackend::new_with_model(rt, TEST_MODEL_NAME)
            .with_chat_template_style(flm_serve::inference::template::ChatTemplateStyle::ChatMl),
    )
}

#[tokio::test]
async fn test_x_flm_session_pinning_and_radix_kv_cache_prefix_reuse_across_turns()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_backend = build_test_runtime_backend(2);
    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let cfg = ServeConfig {
        named_api_keys: vec![
            NamedApiKey::new(TENANT_ALPHA, TOKEN_ALPHA)?,
            NamedApiKey::new(TENANT_BETA, TOKEN_BETA)?,
        ],
        ..ServeConfig::default()
    };
    let mut state = AppState::new(backend_dyn, cfg);
    if let Some(rt) = runtime_backend.runtime() {
        state = state.with_runtime(Arc::clone(rt));
    }
    let state = Arc::new(state);
    let app = build_router(Arc::clone(&state));

    // Turn 1: Initial multi-word system + user conversation on `sess-multi-turn-1`
    let turn1_payload = serde_json::json!({
        "model": runtime_backend.model_name(),
        "messages": [
            {
                "role": "system",
                "content": "You are a deterministic on-device assistant with RadixKvCache prefix reuse enabled across turns."
            },
            {
                "role": "user",
                "content": "Explain how hybrid KDA recurrent state and GQA page blocks are indexed in the radix tree."
            }
        ],
        "max_tokens": 4
    });

    let req1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_MULTI_TURN)
        .body(Body::from(turn1_payload.to_string()))?;

    let resp1 = app.clone().oneshot(req1).await?;
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(
        resp1
            .headers()
            .get(HEADER_FLM_SESSION)
            .and_then(|v| v.to_str().ok()),
        Some(SESSION_MULTI_TURN)
    );
    assert_eq!(
        resp1
            .headers()
            .get(HEADER_TENANT_ID)
            .and_then(|v| v.to_str().ok()),
        Some(TENANT_ALPHA)
    );
    assert_eq!(
        resp1
            .headers()
            .get(HEADER_FLM_CACHED_TOKENS)
            .and_then(|v| v.to_str().ok()),
        Some("0"),
        "Turn 1 on a fresh session must report 0 cached prefix tokens"
    );

    assert!(
        runtime_backend.radix_resident_nodes(TENANT_ALPHA) >= 1,
        "Turn 1 must populate 16-token HybridPrefixNodes in Tenant Alpha's RadixKvCache"
    );

    // Turn 2: Continuation on `sess-multi-turn-1` sharing the Turn 1 prefix
    let turn2_payload = serde_json::json!({
        "model": runtime_backend.model_name(),
        "messages": [
            {
                "role": "system",
                "content": "You are a deterministic on-device assistant with RadixKvCache prefix reuse enabled across turns."
            },
            {
                "role": "user",
                "content": "Explain how hybrid KDA recurrent state and GQA page blocks are indexed in the radix tree."
            },
            {
                "role": "assistant",
                "content": "HybridPrefixNodes store 16-token GQA pages and periodic KDA checkpoints."
            },
            {
                "role": "user",
                "content": "Now describe how PrefillAdmissionQueue gates concurrent prefills."
            }
        ],
        "max_tokens": 4
    });

    let req2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_MULTI_TURN)
        .body(Body::from(turn2_payload.to_string()))?;

    let resp2 = app.oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(
        resp2
            .headers()
            .get(HEADER_FLM_SESSION)
            .and_then(|v| v.to_str().ok()),
        Some(SESSION_MULTI_TURN)
    );

    let header_cached: usize = resp2
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .map_or("0", |v| v.to_str().expect("valid ascii header"))
        .parse()?;
    assert!(
        header_cached > 0,
        "Turn 2 with pinned x-flm-session must reuse prefix tokens from RadixKvCache (got {header_cached})"
    );

    let body2 = axum::body::to_bytes(resp2.into_body(), MAX_BODY_READ_BYTES).await?;
    let json2: serde_json::Value = serde_json::from_slice(&body2)?;
    let usage_cached = json2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .expect("cached_tokens u64");
    assert_eq!(
        usize::try_from(usage_cached).expect("fits in usize"),
        header_cached,
        "usage.prompt_tokens_details.cached_tokens must match x-flm-cached-tokens header"
    );
    assert!(
        runtime_backend.radix_reused_page_hits(TENANT_ALPHA) >= 1,
        "RadixKvCache::reused_page_hits must increment on Turn 2 prefix match"
    );
    assert!(
        state.prefix_cache_hits.load(Ordering::Relaxed) >= 1,
        "AppState::prefix_cache_hits must record the RadixKvCache prefix hit"
    );

    Ok(())
}

#[tokio::test]
async fn test_tenant_scope_binding_and_cross_tenant_session_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_backend = build_test_runtime_backend(2);
    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let cfg = ServeConfig {
        named_api_keys: vec![
            NamedApiKey::new(TENANT_ALPHA, TOKEN_ALPHA)?,
            NamedApiKey::new(TENANT_BETA, TOKEN_BETA)?,
        ],
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend_dyn, cfg));
    let app = build_router(Arc::clone(&state));

    let shared_prompt_payload = serde_json::json!({
        "model": runtime_backend.model_name(),
        "messages": [
            {
                "role": "system",
                "content": "Confidential enterprise system prompt for tenant isolation verification across RadixKvCache."
            },
            {
                "role": "user",
                "content": "Summarize quarterly financial projections and internal architectural roadmap."
            }
        ],
        "max_tokens": 4
    });

    // 1. Tenant Alpha creates and pins `SESSION_ISOLATED_ALPHA`
    let req_alpha = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_ALPHA}"))
        .header(HEADER_FLM_SESSION, SESSION_ISOLATED_ALPHA)
        .body(Body::from(shared_prompt_payload.to_string()))?;
    let resp_alpha = app.clone().oneshot(req_alpha).await?;
    assert_eq!(resp_alpha.status(), StatusCode::OK);
    assert_eq!(
        runtime_backend.tenant_label_for_session(&SessionId::new(SESSION_ISOLATED_ALPHA)),
        Some(TENANT_ALPHA.to_owned())
    );
    let bound_scope = runtime_backend
        .tenant_scope_for_session(&SessionId::new(SESSION_ISOLATED_ALPHA))
        .ok_or("expected TenantScope to be bound in TenantRegistry")?;
    assert_eq!(bound_scope.id(), TenantId::from_api_key(TENANT_ALPHA));

    // 2. Tenant Beta attempts to hijack `SESSION_ISOLATED_ALPHA` -> must fail with 403 Forbidden!
    let req_hijack = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_BETA}"))
        .header(HEADER_FLM_SESSION, SESSION_ISOLATED_ALPHA)
        .body(Body::from(shared_prompt_payload.to_string()))?;
    let resp_hijack = app.clone().oneshot(req_hijack).await?;
    assert_eq!(
        resp_hijack.status(),
        StatusCode::FORBIDDEN,
        "Cross-tenant access to a session pinned by Tenant Alpha must be rejected with 403 Forbidden"
    );

    // 3. Tenant Beta starts its own session `SESSION_ISOLATED_BETA` with the identical prompt text.
    // Because RadixKvCache is isolated per TenantScope, Tenant Beta must observe 0 cached tokens on Turn 1.
    let req_beta_turn1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_BETA}"))
        .header(HEADER_FLM_SESSION, SESSION_ISOLATED_BETA)
        .body(Body::from(shared_prompt_payload.to_string()))?;
    let resp_beta_turn1 = app.clone().oneshot(req_beta_turn1).await?;
    assert_eq!(resp_beta_turn1.status(), StatusCode::OK);
    assert_eq!(
        resp_beta_turn1
            .headers()
            .get(HEADER_FLM_CACHED_TOKENS)
            .and_then(|v| v.to_str().ok()),
        Some("0"),
        "Tenant Beta must not reuse Tenant Alpha's RadixKvCache blocks on Turn 1"
    );

    // 4. Tenant Beta sends Turn 2 on `SESSION_ISOLATED_BETA` -> reuses its own Tenant Beta RadixKvCache!
    let req_beta_turn2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header("authorization", format!("Bearer {TOKEN_BETA}"))
        .header(HEADER_FLM_SESSION, SESSION_ISOLATED_BETA)
        .body(Body::from(shared_prompt_payload.to_string()))?;
    let resp_beta_turn2 = app.oneshot(req_beta_turn2).await?;
    assert_eq!(resp_beta_turn2.status(), StatusCode::OK);
    let beta_cached: usize = resp_beta_turn2
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("0")
        .parse()?;
    assert!(
        beta_cached > 0,
        "Tenant Beta must reuse its own RadixKvCache prefix blocks on Turn 2 (got {beta_cached})"
    );

    Ok(())
}

#[tokio::test]
async fn test_prefill_admission_queue_gates_concurrent_requests_and_orders_by_priority()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_backend = build_test_runtime_backend(SINGLE_PREFILL_SLOT);
    runtime_backend.set_prefill_gate_delay(Duration::from_millis(PREFILL_GATE_HOLD_MS));

    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()));
    let app = build_router(Arc::clone(&state));

    if let Some(rt) = runtime_backend.runtime() {
        let bound =
            Server::bind_with_runtime("127.0.0.1:0", Arc::clone(rt), ServeConfig::default())?;
        assert_eq!(bound.state().queue_depth(), 0);
    }

    let model_name = runtime_backend.model_name().to_owned();
    let make_req = |session_id: &str, priority: &str| -> Result<Request<Body>, http::Error> {
        let payload = serde_json::json!({
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": format!("Prefill admission queue test request for session {session_id}")
                }
            ],
            "max_tokens": 3
        });
        Request::builder()
            .method("POST")
            .uri(CHAT_COMPLETIONS_URI)
            .header("content-type", CONTENT_TYPE_JSON)
            .header(HEADER_FLM_SESSION, session_id)
            .header(HEADER_FLM_PRIORITY, priority)
            .body(Body::from(payload.to_string()))
    };

    // Spawn Request 1 (`prefill-slot-holder`), which immediately occupies the single active prefill slot.
    let app1 = app.clone();
    let r1 = make_req(SESSION_PREFILL_HOLDER, "standard")?;
    let h1 = tokio::spawn(async move { app1.oneshot(r1).await });

    tokio::time::sleep(Duration::from_millis(15)).await;

    // While Request 1 holds the prefill slot, enqueue Request 2 (`bulk`) then Request 3 (`interactive`).
    let app2 = app.clone();
    let r2 = make_req(SESSION_PREFILL_BULK, "bulk")?;
    let h2 = tokio::spawn(async move { app2.oneshot(r2).await });

    tokio::time::sleep(Duration::from_millis(10)).await;

    let app3 = app.clone();
    let r3 = make_req(SESSION_PREFILL_INTERACTIVE, "interactive")?;
    let h3 = tokio::spawn(async move { app3.oneshot(r3).await });

    tokio::time::sleep(Duration::from_millis(15)).await;

    // Verify both Request 2 and Request 3 are queued in `PrefillAdmissionQueue` (`queue_depth >= 2`).
    let mid_stats = runtime_backend.prefill_admission_stats();
    assert_eq!(
        mid_stats.active_slots, SINGLE_PREFILL_SLOT,
        "Exactly 1 prefill slot must be active while gated"
    );
    assert!(
        mid_stats.queued_requests >= 2,
        "PrefillAdmissionQueue must hold >= 2 queued requests while slot 1 is occupied (got {})",
        mid_stats.queued_requests
    );
    assert!(
        state.queue_depth() >= 2,
        "AppState::queue_depth() must reflect live PrefillAdmissionQueue depth >= 2 (got {})",
        state.queue_depth()
    );

    let resp1 = h1.await??;
    let resp2 = h2.await??;
    let resp3 = h3.await??;
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(resp3.status(), StatusCode::OK);

    let final_stats = runtime_backend.prefill_admission_stats();
    assert_eq!(final_stats.queued_requests, 0);
    assert!(
        final_stats.peak_queued_requests >= 2,
        "PrefillAdmissionTracker::peak_queued_requests must record at least 2 queued requests"
    );
    assert_eq!(
        final_stats.total_admitted, 3,
        "All 3 requests must be admitted through PrefillAdmissionQueue"
    );

    let admitted_order = runtime_backend.admitted_prefill_sessions();
    assert_eq!(
        admitted_order,
        vec![
            SessionId::new(SESSION_PREFILL_HOLDER),
            SessionId::new(SESSION_PREFILL_INTERACTIVE),
            SessionId::new(SESSION_PREFILL_BULK),
        ],
        "PrefillAdmissionQueue must admit Interactive ahead of Bulk once the active prefill slot is released"
    );

    Ok(())
}
