// verification-level: V5
//! Integration tests for `L139.B.2`:
//! Verifies multi-session concurrent HTTP requests through [`flm_serve::RuntimeBackend`] backed by
//! [`flm_runtime::Runtime`] (`QuantumPolicy`, `BatchCoalescingWindow`, `RadixKvCache`) and rolling
//! `.flmprefix.slot{0,1}` checkpoint creation and recovery via [`flm_runtime::prefix_cache::RollingPrefixRing::write_checkpoint`].
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::{
    Runtime, RuntimeOptions,
    prefix_cache::rolling::{PREFIX_SLOT_0, PREFIX_SLOT_1, RollingPrefixRing},
};
use flm_serve::{
    AppState, InferenceBackend, NamedApiKey, RuntimeBackend, ServeConfig, build_router,
    names::{HEADER_FLM_CACHED_TOKENS, HEADER_FLM_PRIORITY, HEADER_FLM_SESSION},
};
use tower::ServiceExt;

const TEST_MODEL_NAME: &str = "bailing-l139-runtime-model";
const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_READ_BYTES: usize = 65_536;

const TENANT_ALPHA: &str = "tenant-l139-alpha";
const TENANT_BETA: &str = "tenant-l139-beta";
const TOKEN_ALPHA: &str = "flm_sk_l139_alpha_token_01";
const TOKEN_BETA: &str = "flm_sk_l139_beta_token_02";
const SESSION_ALPHA_A: &str = "sess-l139-alpha-a";
const SESSION_ALPHA_B: &str = "sess-l139-alpha-b";
const SESSION_BETA_A: &str = "sess-l139-beta-a";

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
            tracing::debug!(error = %err, path = %self.path.display(), "Failed to remove TempTestDir");
        }
    }
}

fn build_concurrent_runtime_backend(prefix_ring_dir: &Path) -> Arc<RuntimeBackend> {
    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(prefix_ring_dir.to_path_buf());

    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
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
    let backend = RuntimeBackend::new_with_model(rt, TEST_MODEL_NAME)
        .with_chat_template_style(flm_serve::inference::template::ChatTemplateStyle::ChatMl)
        .with_prefix_ring_dir(prefix_ring_dir.to_path_buf());
    Arc::new(backend)
}

#[tokio::test]
async fn test_l139_runtime_backend_multi_session_concurrent_requests_and_rolling_checkpoints()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempTestDir::new("flm_l139_runtime_backend")?;
    let runtime_backend = build_concurrent_runtime_backend(temp_dir.path());

    // 1. Verify QuantumPolicy and BatchCoalescingWindow scheduler configuration on RuntimeBackend.
    let quantum_policy = runtime_backend.quantum_policy();
    assert!(
        quantum_policy.is_time_sliced(),
        "RuntimeOptions::concurrent() must configure a time-sliced QuantumPolicy"
    );
    assert!(
        quantum_policy.quantum_tokens() >= 1,
        "QuantumPolicy quantum_tokens must be positive"
    );
    let coalescing_window = runtime_backend.batch_coalescing_window();
    assert_eq!(
        coalescing_window.min_batch_m, 2,
        "BatchCoalescingWindow default min_batch_m must be 2"
    );
    assert_eq!(
        coalescing_window.max_batch_m, 8,
        "BatchCoalescingWindow default max_batch_m must be 8"
    );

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

    let make_chat_req = |session_id: &str,
                         tenant_id: &str,
                         priority: &str,
                         user_text: &str|
     -> Result<Request<Body>, http::Error> {
        let bearer = if tenant_id == TENANT_BETA {
            TOKEN_BETA
        } else {
            TOKEN_ALPHA
        };
        let payload = serde_json::json!({
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a multi-session continuous batching assistant with RadixKvCache and RollingPrefixRing checkpoints."
                },
                {
                    "role": "user",
                    "content": user_text
                }
            ],
            "max_tokens": 3
        });
        Request::builder()
            .method("POST")
            .uri(CHAT_COMPLETIONS_URI)
            .header("content-type", CONTENT_TYPE_JSON)
            .header("authorization", format!("Bearer {bearer}"))
            .header(HEADER_FLM_SESSION, session_id)
            .header(HEADER_FLM_PRIORITY, priority)
            .body(Body::from(payload.to_string()))
    };

    // 2. Dispatch 3 concurrent Turn-1 requests across 3 sessions (`SESSION_ALPHA_A`, `SESSION_ALPHA_B`, `SESSION_BETA_A`).
    let router_alpha_first = app.clone();
    let request_alpha_first = make_chat_req(
        SESSION_ALPHA_A,
        TENANT_ALPHA,
        "interactive",
        "Explain how QuantumPolicy schedules concurrent sessions without head-of-line blocking.",
    )?;
    let router_alpha_second = app.clone();
    let request_alpha_second = make_chat_req(
        SESSION_ALPHA_B,
        TENANT_ALPHA,
        "standard",
        "Explain how BatchCoalescingWindow coalesces MoE expert weights across active sessions.",
    )?;
    let router_beta_first = app.clone();
    let request_beta_first = make_chat_req(
        SESSION_BETA_A,
        TENANT_BETA,
        "bulk",
        "Explain how RollingPrefixRing writes 16 KiB-aligned double-buffered .flmprefix slots.",
    )?;

    let (join_alpha_first, join_alpha_second, join_beta_first) = tokio::join!(
        tokio::spawn(async move { router_alpha_first.oneshot(request_alpha_first).await }),
        tokio::spawn(async move { router_alpha_second.oneshot(request_alpha_second).await }),
        tokio::spawn(async move { router_beta_first.oneshot(request_beta_first).await }),
    );
    let response_alpha_first = join_alpha_first??;
    let response_alpha_second = join_alpha_second??;
    let response_beta_first = join_beta_first??;

    assert_eq!(response_alpha_first.status(), StatusCode::OK);
    assert_eq!(response_alpha_second.status(), StatusCode::OK);
    assert_eq!(response_beta_first.status(), StatusCode::OK);

    // Verify response bodies contain valid chat completion choices.
    for resp in [
        response_alpha_first,
        response_alpha_second,
        response_beta_first,
    ] {
        let body_bytes = axum::body::to_bytes(resp.into_body(), MAX_BODY_READ_BYTES).await?;
        let body_json: serde_json::Value = serde_json::from_slice(&body_bytes)?;
        let content = body_json["choices"][0]["message"]["content"]
            .as_str()
            .ok_or("missing choices[0].message.content")?;
        assert!(!content.is_empty(), "completion content must be non-empty");
    }

    // 3. Verify that Turn 1 on each session wrote a slot-0 `.flmprefix.slot0` checkpoint via RollingPrefixRing::write_checkpoint.
    for sid in [SESSION_ALPHA_A, SESSION_ALPHA_B, SESSION_BETA_A] {
        let ckpt_path = runtime_backend
            .latest_rolling_checkpoint_path(sid)
            .ok_or_else(|| format!("expected rolling checkpoint path for session {sid}"))?;
        assert!(
            ckpt_path.exists(),
            "rolling checkpoint file must exist on disk at {}",
            ckpt_path.display()
        );
        assert!(
            ckpt_path.to_string_lossy().ends_with(".flmprefix.slot0"),
            "Turn 1 (chunk 0) must write to slot0, got {}",
            ckpt_path.display()
        );
        let opened = runtime_backend
            .open_session_rolling_checkpoint(sid)?
            .ok_or_else(|| format!("expected valid RollingPrefixCheckpoint for {sid}"))?;
        assert_eq!(opened.slot_idx, PREFIX_SLOT_0);
        assert!(opened.committed_seq_len >= 16);
    }

    // 4. Send Turn 2 on `SESSION_ALPHA_A` and verify RadixKvCache prefix reuse (`x-flm-cached-tokens > 0`)
    // and double-buffered rotation to `.flmprefix.slot1`.
    let req_a1_turn2 = make_chat_req(
        SESSION_ALPHA_A,
        TENANT_ALPHA,
        "interactive",
        "Explain how QuantumPolicy schedules concurrent sessions without head-of-line blocking and how slot1 rotates.",
    )?;
    let resp_a1_turn2 = app.oneshot(req_a1_turn2).await?;
    assert_eq!(resp_a1_turn2.status(), StatusCode::OK);
    let cached_header: usize = resp_a1_turn2
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("0")
        .parse()?;
    assert!(
        cached_header > 0,
        "Turn 2 on SESSION_ALPHA_A must reuse RadixKvCache prefix blocks (got {cached_header})"
    );

    let turn2_path = runtime_backend
        .latest_rolling_checkpoint_path(SESSION_ALPHA_A)
        .ok_or("expected Turn 2 rolling checkpoint path")?;
    assert!(
        turn2_path.to_string_lossy().ends_with(".flmprefix.slot1"),
        "Turn 2 (chunk 1) must rotate to .flmprefix.slot1, got {}",
        turn2_path.display()
    );
    let latest_ckpt = runtime_backend
        .open_session_rolling_checkpoint(SESSION_ALPHA_A)?
        .ok_or("expected latest valid RollingPrefixCheckpoint after Turn 2")?;
    assert_eq!(latest_ckpt.slot_idx, PREFIX_SLOT_1);

    // 5. Verify direct RollingPrefixRing::write_anchor_checkpoint & write_checkpoint round-trip.
    let direct_ring = RollingPrefixRing::new(
        temp_dir.path(),
        "direct-ring-session",
        runtime_backend.prefix_compatibility_key(),
    );
    let slot0_file = direct_ring.write_anchor_checkpoint(0, 24)?;
    assert!(slot0_file.exists());
    let slot1_file = direct_ring.write_anchor_checkpoint(1, 48)?;
    assert!(slot1_file.exists());
    let recovered = direct_ring
        .open_latest_valid()?
        .ok_or("expected recovered checkpoint from direct_ring")?;
    assert_eq!(recovered.slot_idx, PREFIX_SLOT_1);
    assert_eq!(recovered.committed_seq_len, 48);

    Ok(())
}
