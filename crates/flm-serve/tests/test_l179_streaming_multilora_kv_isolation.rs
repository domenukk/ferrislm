// verification-level: V5
//! Streaming (`stream: true`) and non-streaming (`stream: false`) `/v1/chat/completions`
//! integration tests for `L179.A`:
//! 1. Real low-rank `(A: [r, in_dim], B: [out_dim, r], alpha / r)` multi-`LoRA` steering across
//!    both the `Runtime` streaming path (`try_submit_runtime_stream` -> `WorkerState.lora_manager`)
//!    and `RuntimeBackend`'s direct sampler path (`sampler_exec.rs`).
//! 2. Zero cross-`LoRA` KV / radix / chunk / session cache reuse between `None`, `adapter_a`,
//!    `adapter_b`, and an in-place hot-reloaded `adapter_a` v2 sharing the exact same prompt
//!    tokens and `x-flm-session` header.
//! 3. Positive prefix-cache hits (`cached_tokens > 0`) on repeated requests sharing the same
//!    `(prompt_prefix, AdapterSetDigest)` with exact cold-model output fidelity.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::{
    PrefixCacheOptions, PrefixLookup, PrefixReuse, RequestLoraAdapter, Runtime, RuntimeOptions,
};
use flm_serve::{
    backend::InferenceBackend,
    config::ServeConfig,
    inference::{ChatTemplateStyle, RuntimeBackend},
    router::build_router,
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 128;
const TINY_VOCAB: usize = 256;
const F32_BYTES: usize = 4;
const MODEL_NAME: &str = "qwen3-l179-lora";

static SERIAL_GUARD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct AdapterFixtureSpec {
    rank: usize,
    lora_alpha: f32,
    layer_gain: f32,
    phase: usize,
    boost_pair: (usize, usize),
    head_magnitude: f32,
}

fn write_tiny_lora_safetensors(path: &Path, spec: &AdapterFixtureSpec) {
    let r = spec.rank;
    let build_a = |in_dim: usize, salt: usize| -> Vec<f32> {
        let mut vals = Vec::with_capacity(r * in_dim);
        for row in 0..r {
            for col in 0..in_dim {
                let sign = if (row + col + spec.phase + salt).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                let step = f32::from(u8::try_from((col + row) % 7).expect("mod 7"));
                vals.push(sign * (0.25_f32 + 0.05_f32 * step));
            }
        }
        vals
    };
    let build_b = |out_dim: usize, salt: usize| -> Vec<f32> {
        let mut vals = Vec::with_capacity(out_dim * r);
        for row in 0..out_dim {
            for col in 0..r {
                let sign = if (row * 3 + col + spec.phase + salt).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                vals.push(sign * spec.layer_gain);
            }
        }
        vals
    };

    let k_a = build_a(TINY_HIDDEN, 1);
    let k_b = build_b(TINY_HIDDEN, 2);
    let v_a = build_a(TINY_HIDDEN, 3);
    let v_b = build_b(TINY_HIDDEN, 4);
    let d_a = build_a(TINY_INTERMEDIATE, 5);
    let d_b = build_b(TINY_HIDDEN, 6);
    let h_a = build_a(TINY_HIDDEN, 7);
    let mut h_b = vec![0.0_f32; TINY_VOCAB * r];
    h_b[spec.boost_pair.0 * r] = spec.head_magnitude;
    h_b[spec.boost_pair.1 * r] = -spec.head_magnitude;

    let tensors: [(&str, [usize; 2], &[f32]); 8] = [
        (
            "model.layers.0.self_attn.k_proj.lora_A.weight",
            [r, TINY_HIDDEN],
            &k_a,
        ),
        (
            "model.layers.0.self_attn.k_proj.lora_B.weight",
            [TINY_HIDDEN, r],
            &k_b,
        ),
        (
            "model.layers.0.self_attn.v_proj.lora_A.weight",
            [r, TINY_HIDDEN],
            &v_a,
        ),
        (
            "model.layers.0.self_attn.v_proj.lora_B.weight",
            [TINY_HIDDEN, r],
            &v_b,
        ),
        (
            "model.layers.0.mlp.down_proj.lora_A.weight",
            [r, TINY_INTERMEDIATE],
            &d_a,
        ),
        (
            "model.layers.0.mlp.down_proj.lora_B.weight",
            [TINY_HIDDEN, r],
            &d_b,
        ),
        ("lm_head.lora_A.weight", [r, TINY_HIDDEN], &h_a),
        ("lm_head.lora_B.weight", [TINY_VOCAB, r], &h_b),
    ];

    let mut header_map = serde_json::Map::new();
    header_map.insert(
        "__metadata__".to_owned(),
        json!({
            "r": r.to_string(),
            "lora_alpha": spec.lora_alpha.to_string(),
        }),
    );
    let mut cursor = 0_usize;
    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let len = data.len() * F32_BYTES;
        header_map.insert(
            name.to_owned(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [cursor, cursor + len],
            }),
        );
        cursor += len;
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header_map)).expect("serialize header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes).expect("write adapter safetensors");
}

fn build_app_with_device(
    pref: flm_engine::device::DevicePreference,
    force_sampler_chain: bool,
    attach_runtime: bool,
) -> (
    axum::Router,
    Arc<AppState>,
    Arc<RuntimeBackend>,
    tempfile::TempDir,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let dev = flm_engine::device::select_compute_device(pref).expect("select compute device");
    let engine = Arc::new(flm_engine::Engine::load(dev, &model_dir).expect("load flm-tiny"));
    if matches!(
        pref,
        flm_engine::device::DevicePreference::Auto | flm_engine::device::DevicePreference::Vulkan
    ) {
        assert!(!engine.force_cpu);
        assert_eq!(
            flm_runtime::backend::resolve_engine_execution_path(&engine),
            flm_agent::ExecutionPath::GpuVulkan,
            "{pref:?} must execute on GpuVulkan"
        );
    }
    let options = RuntimeOptions {
        prefix_cache: PrefixCacheOptions {
            reuse: PrefixReuse::Enabled,
            lookup: PrefixLookup::ExactAndInferred,
            max_anchors_per_session: 4,
            min_reused_tokens: flm_agent::TokenCount::new(1),
            ..PrefixCacheOptions::default()
        },
        state_tiering: flm_runtime::StateTieringConfig {
            spill_dir: Some(dir.path().join("spill")),
            ..flm_runtime::StateTieringConfig::default()
        },
        ..RuntimeOptions::default()
    };
    let rt = Arc::new(Runtime::new(engine, options).expect("start runtime"));
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&rt), MODEL_NAME)
            .with_chat_template_style(ChatTemplateStyle::ChatMl)
            .with_direct_sampler_chain(force_sampler_chain)
            .with_cache_reuse_min_tokens(16),
    );
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let mut raw_state =
        AppState::new(backend_dyn, ServeConfig::default()).with_lora_dir(dir.path().to_path_buf());
    if attach_runtime {
        raw_state = raw_state.with_runtime(rt);
    }
    let state = Arc::new(raw_state);
    let router = build_router(Arc::clone(&state));
    (router, state, backend, dir)
}

fn preferred_vulkan_test_device() -> flm_engine::device::DevicePreference {
    let vk_dev =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Vulkan)
            .expect("Vulkan ICD (hardware or Mesa Lavapipe) required for L179 GPU LoRA tests");
    if flm_engine::device::is_software_rasterizer(vk_dev.as_ref()) {
        flm_engine::device::DevicePreference::Vulkan
    } else {
        flm_engine::device::DevicePreference::Auto
    }
}

fn build_app(
    force_sampler_chain: bool,
    attach_runtime: bool,
) -> (
    axum::Router,
    Arc<AppState>,
    Arc<RuntimeBackend>,
    tempfile::TempDir,
) {
    build_app_with_device(
        preferred_vulkan_test_device(),
        force_sampler_chain,
        attach_runtime,
    )
}

async fn load_adapter_http(app: &axum::Router, name: &str, path: &Path) {
    let body = serde_json::to_vec(&json!({
        "name": name,
        "path": path,
        "target_layers": [0]
    }))
    .expect("serialize load body");
    let req = Request::builder()
        .method("POST")
        .uri("/v1/lora/load")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("build load request");
    let resp = app.clone().oneshot(req).await.expect("oneshot load");
    let status = resp.status();
    let raw = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read load body");
    assert_eq!(
        status,
        StatusCode::OK,
        "POST /v1/lora/load failed: {}",
        String::from_utf8_lossy(&raw)
    );
}

#[derive(Debug)]
struct ChatTurnResult {
    status: StatusCode,
    content: String,
    cached_tokens: u64,
    cache_n: u64,
}

async fn post_chat_non_stream(
    app: &axum::Router,
    session_id: Option<&str>,
    prompt: &str,
    lora: Option<Value>,
) -> ChatTurnResult {
    let mut payload = json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 11,
        "stream": false
    });
    if let Some(lora_val) = lora {
        payload["lora"] = lora_val;
    }
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    if let Some(sid) = session_id {
        builder = builder.header("x-flm-session", sid);
    }
    let resp = app
        .clone()
        .oneshot(
            builder
                .body(Body::from(serde_json::to_vec(&payload).expect("json")))
                .expect("req"),
        )
        .await
        .expect("oneshot");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body");
    if status != StatusCode::OK {
        return ChatTurnResult {
            status,
            content: String::from_utf8_lossy(&bytes).into_owned(),
            cached_tokens: 0,
            cache_n: 0,
        };
    }
    let parsed: Value = serde_json::from_slice(&bytes).expect("parse chat json");
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let cached_tokens = match parsed["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    let cache_n = match parsed["timings"]["cache_n"].as_u64().as_ref() {
        Some(&val) => val,
        None => 0,
    };
    ChatTurnResult {
        status,
        content,
        cached_tokens,
        cache_n,
    }
}

async fn post_chat_stream(
    app: &axum::Router,
    session_id: Option<&str>,
    prompt: &str,
    lora: Option<Value>,
) -> ChatTurnResult {
    let mut payload = json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 11,
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    if let Some(lora_val) = lora {
        payload["lora"] = lora_val;
    }
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    if let Some(sid) = session_id {
        builder = builder.header("x-flm-session", sid);
    }
    let resp = app
        .clone()
        .oneshot(
            builder
                .body(Body::from(serde_json::to_vec(&payload).expect("json")))
                .expect("req"),
        )
        .await
        .expect("oneshot stream");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read sse body");
    let raw = String::from_utf8_lossy(&bytes);
    if status != StatusCode::OK {
        return ChatTurnResult {
            status,
            content: raw.into_owned(),
            cached_tokens: 0,
            cache_n: 0,
        };
    }
    assert!(
        !raw.contains("event: error"),
        "Unexpected SSE error event in stream response: {raw}"
    );
    let mut content = String::new();
    let mut cached_tokens = 0_u64;
    let mut cache_n = 0_u64;
    for line in raw.lines() {
        let Some(after_prefix) = line.strip_prefix("data:") else {
            continue;
        };
        let data = after_prefix.trim();
        if data == "[DONE]" {
            break;
        }
        let frame: Value = serde_json::from_str(data)
            .unwrap_or_else(|err| panic!("Malformed SSE JSON frame '{data}': {err}"));
        if frame.get("type").and_then(Value::as_str) == Some("flm.prefilled")
            && let Some(c) = frame.get("cached_tokens").and_then(Value::as_u64)
        {
            cached_tokens = cached_tokens.max(c);
        }
        if let Some(piece) = frame
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
        {
            content.push_str(piece);
        }
        if let Some(u_cached) = frame
            .get("usage")
            .and_then(|u| u.get("prompt_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
        {
            cached_tokens = cached_tokens.max(u_cached);
        }
        if let Some(t_cache) = frame
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(Value::as_u64)
        {
            cache_n = cache_n.max(t_cache);
        }
    }
    ChatTurnResult {
        status,
        content,
        cached_tokens,
        cache_n,
    }
}

fn fixture_specs() -> (AdapterFixtureSpec, AdapterFixtureSpec, AdapterFixtureSpec) {
    let a_v1 = AdapterFixtureSpec {
        rank: 4,
        lora_alpha: 8.0,
        layer_gain: 0.45,
        phase: 0,
        boost_pair: (65, 66), // 'A' / 'B'
        head_magnitude: 60.0,
    };
    let b_v1 = AdapterFixtureSpec {
        rank: 4,
        lora_alpha: 8.0,
        layer_gain: 0.55,
        phase: 1,
        boost_pair: (88, 89), // 'X' / 'Y'
        head_magnitude: 60.0,
    };
    let a_v2 = AdapterFixtureSpec {
        rank: 4,
        lora_alpha: 12.0,
        layer_gain: 0.65,
        phase: 3,
        boost_pair: (77, 78), // 'M' / 'N'
        head_magnitude: 60.0,
    };
    (a_v1, b_v1, a_v2)
}

struct ColdChatBaselines {
    base: String,
    alpha_v1: String,
    beta_v1: String,
    alpha_v2: String,
}

async fn measure_cold_baselines(
    shared_prompt: &str,
    spec_alpha_v1: &AdapterFixtureSpec,
    spec_beta: &AdapterFixtureSpec,
    spec_alpha_v2: &AdapterFixtureSpec,
) -> ColdChatBaselines {
    let base = {
        let (app, _, _, _) = build_app(false, true);
        post_chat_non_stream(&app, None, shared_prompt, None)
            .await
            .content
    };
    let run_single =
        |name: &'static str, spec_path_name: &'static str, spec: &AdapterFixtureSpec| {
            let prompt_owned = shared_prompt.to_owned();
            let (app, _, _, dir) = build_app(false, true);
            let file_path = dir.path().join(spec_path_name);
            write_tiny_lora_safetensors(&file_path, spec);
            async move {
                let _keep_dir = dir;
                load_adapter_http(&app, name, &file_path).await;
                post_chat_non_stream(
                    &app,
                    None,
                    &prompt_owned,
                    Some(json!([{"id": name, "scale": 1.0}])),
                )
                .await
                .content
            }
        };
    let alpha_v1 = run_single("adapter_a", "a1.safetensors", spec_alpha_v1).await;
    let beta_v1 = run_single("adapter_b", "b1.safetensors", spec_beta).await;
    let alpha_v2 = run_single("adapter_a", "a2.safetensors", spec_alpha_v2).await;
    assert_ne!(alpha_v1, beta_v1, "adapter_a v1 and adapter_b must differ");
    assert_ne!(alpha_v1, base, "adapter_a v1 and base must differ");
    assert_ne!(beta_v1, base, "adapter_b and base must differ");
    assert_ne!(
        alpha_v1, alpha_v2,
        "adapter_a v1 and hot-swapped v2 must differ"
    );
    ColdChatBaselines {
        base,
        alpha_v1,
        beta_v1,
        alpha_v2,
    }
}

#[tokio::test]
async fn test_runtime_stream_and_non_stream_multilora_and_hotswap_kv_isolation() {
    let _guard = SERIAL_GUARD.lock().await;
    let (spec_alpha_v1, spec_beta, spec_alpha_v2) = fixture_specs();
    let shared_prompt = "shared multi tenant prefix alpha beta gamma delta epsilon zeta eta theta";
    let extended_prompt =
        "shared multi tenant prefix alpha beta gamma delta epsilon zeta eta theta followup one";
    let cold =
        measure_cold_baselines(shared_prompt, &spec_alpha_v1, &spec_beta, &spec_alpha_v2).await;

    let (app, _state, _backend, dir) = build_app(false, true);
    let path_alpha = dir.path().join("adapter_a.safetensors");
    let path_beta = dir.path().join("adapter_b.safetensors");
    write_tiny_lora_safetensors(&path_alpha, &spec_alpha_v1);
    write_tiny_lora_safetensors(&path_beta, &spec_beta);
    load_adapter_http(&app, "adapter_a", &path_alpha).await;
    load_adapter_http(&app, "adapter_b", &path_beta).await;

    let bad_stream = post_chat_stream(
        &app,
        Some("sess-err"),
        shared_prompt,
        Some(json!([{"id": "unregistered_lora", "scale": 1.0}])),
    )
    .await;
    assert_eq!(bad_stream.status, StatusCode::BAD_REQUEST);
    let bad_non_stream = post_chat_non_stream(
        &app,
        Some("sess-err"),
        shared_prompt,
        Some(json!([{"id": "unregistered_lora", "scale": 1.0}])),
    )
    .await;
    assert_eq!(bad_non_stream.status, StatusCode::BAD_REQUEST);

    let stream_sid = "sess-stream-shared";
    let stream_alpha_cold = post_chat_stream(
        &app,
        Some(stream_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(stream_alpha_cold.status, StatusCode::OK);
    assert_eq!(stream_alpha_cold.cached_tokens, 0);
    assert_eq!(stream_alpha_cold.content, cold.alpha_v1);

    let stream_beta_cold = post_chat_stream(
        &app,
        Some(stream_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(stream_beta_cold.status, StatusCode::OK);
    assert_eq!(stream_beta_cold.cached_tokens, 0);
    assert_eq!(stream_beta_cold.cache_n, 0);
    assert_eq!(stream_beta_cold.content, cold.beta_v1);

    let stream_beta_warm = post_chat_stream(
        &app,
        Some(stream_sid),
        extended_prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(stream_beta_warm.status, StatusCode::OK);
    assert!(stream_beta_warm.cached_tokens > 0 && stream_beta_warm.cache_n > 0);

    let stream_base =
        post_chat_stream(&app, Some(stream_sid), shared_prompt, Some(json!([]))).await;
    assert_eq!(stream_base.status, StatusCode::OK);
    assert_eq!(stream_base.cached_tokens, 0);
    assert_eq!(stream_base.cache_n, 0);
    assert_eq!(stream_base.content, cold.base);

    let ns_cross_hit = post_chat_non_stream(
        &app,
        Some("sess-cross-hit"),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(ns_cross_hit.status, StatusCode::OK);
    assert!(ns_cross_hit.cached_tokens > 0);
    assert_eq!(ns_cross_hit.content, stream_alpha_cold.content);

    let (ns_app, _ns_state, _ns_backend, ns_dir) = build_app(false, true);
    let ns_path_alpha = ns_dir.path().join("adapter_a.safetensors");
    let ns_path_beta = ns_dir.path().join("adapter_b.safetensors");
    write_tiny_lora_safetensors(&ns_path_alpha, &spec_alpha_v1);
    write_tiny_lora_safetensors(&ns_path_beta, &spec_beta);
    load_adapter_http(&ns_app, "adapter_a", &ns_path_alpha).await;
    load_adapter_http(&ns_app, "adapter_b", &ns_path_beta).await;

    let ns_sid = "sess-nonstream-shared";
    let ns_alpha_cold = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(ns_alpha_cold.status, StatusCode::OK);
    assert_eq!(ns_alpha_cold.cached_tokens, 0);
    assert_eq!(ns_alpha_cold.content, cold.alpha_v1);

    let ns_beta_cold = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(ns_beta_cold.status, StatusCode::OK);
    assert_eq!(ns_beta_cold.cached_tokens, 0);
    assert_eq!(ns_beta_cold.cache_n, 0);
    assert_eq!(ns_beta_cold.content, cold.beta_v1);

    let ns_beta_warm = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        extended_prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(ns_beta_warm.status, StatusCode::OK);
    assert!(ns_beta_warm.cached_tokens > 0 && ns_beta_warm.cache_n > 0);
    assert_eq!(ns_beta_warm.content, stream_beta_warm.content);

    let ns_base = post_chat_non_stream(&ns_app, Some(ns_sid), shared_prompt, Some(json!([]))).await;
    assert_eq!(ns_base.status, StatusCode::OK);
    assert_eq!(ns_base.cached_tokens, 0);
    assert_eq!(ns_base.cache_n, 0);
    assert_eq!(ns_base.content, cold.base);

    let _prime_s = post_chat_stream(
        &app,
        Some(stream_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    let _prime_ns = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;

    write_tiny_lora_safetensors(&path_alpha, &spec_alpha_v2);
    load_adapter_http(&app, "adapter_a", &path_alpha).await;
    write_tiny_lora_safetensors(&ns_path_alpha, &spec_alpha_v2);
    load_adapter_http(&ns_app, "adapter_a", &ns_path_alpha).await;

    let stream_v2_cold = post_chat_stream(
        &app,
        Some(stream_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(stream_v2_cold.status, StatusCode::OK);
    assert_eq!(stream_v2_cold.cached_tokens, 0);
    assert_eq!(stream_v2_cold.content, cold.alpha_v2);

    let ns_v2_cold = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        shared_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(ns_v2_cold.status, StatusCode::OK);
    assert_eq!(ns_v2_cold.cached_tokens, 0);
    assert_eq!(ns_v2_cold.content, cold.alpha_v2);

    let stream_v2_warm = post_chat_stream(
        &app,
        Some(stream_sid),
        extended_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert!(stream_v2_warm.cached_tokens > 0 && stream_v2_warm.cache_n > 0);

    let ns_v2_warm = post_chat_non_stream(
        &ns_app,
        Some(ns_sid),
        extended_prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert!(ns_v2_warm.cached_tokens > 0 && ns_v2_warm.cache_n > 0);
    assert_eq!(stream_v2_warm.content, ns_v2_warm.content);
}

#[tokio::test]
async fn test_sampler_exec_radix_chunk_and_session_caches_scoped_by_adapter_digest() {
    let _guard = SERIAL_GUARD.lock().await;
    let (spec_a1, spec_b, spec_a2) = fixture_specs();
    let (app, state, backend, dir) = build_app(true, false);

    let path_a = dir.path().join("sampler_a.safetensors");
    let path_b = dir.path().join("sampler_b.safetensors");
    write_tiny_lora_safetensors(&path_a, &spec_a1);
    write_tiny_lora_safetensors(&path_b, &spec_b);
    load_adapter_http(&app, "adapter_a", &path_a).await;
    load_adapter_http(&app, "adapter_b", &path_b).await;

    let digest_a1 = state
        .lora_manager
        .compute_adapter_identity(Some(&[RequestLoraAdapter::by_name("adapter_a", 1.0)]), None)
        .expect("digest_a1")
        .digest();
    let digest_b = state
        .lora_manager
        .compute_adapter_identity(Some(&[RequestLoraAdapter::by_name("adapter_b", 1.0)]), None)
        .expect("digest_b")
        .digest();
    assert_ne!(digest_a1, digest_b);

    let prompt = "sampler chain cache isolation alpha beta gamma delta epsilon zeta eta theta";
    let sid = "sess-sampler-exec";

    let alpha_cold = post_chat_stream(
        &app,
        Some(sid),
        prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(alpha_cold.status, StatusCode::OK);
    assert_eq!(alpha_cold.cached_tokens, 0);
    assert_eq!(
        backend.radix_reused_page_hits_for_adapter("public", digest_b),
        0
    );
    assert_eq!(
        backend.chunk_reused_tokens_for_adapter("public", digest_b),
        0
    );
    assert!(backend.session_state_for_digest(sid, digest_a1).is_some());
    assert!(
        backend.session_state_for_digest(sid, digest_b).is_none(),
        "session_states must never expose adapter_a state under adapter_b digest"
    );

    let beta_cold = post_chat_non_stream(
        &app,
        Some(sid),
        prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(beta_cold.status, StatusCode::OK);
    assert_eq!(beta_cold.cached_tokens, 0);
    assert_ne!(alpha_cold.content, beta_cold.content);
    assert_eq!(
        backend.radix_reused_page_hits_for_adapter("public", digest_b),
        0
    );
    assert_eq!(
        backend.chunk_reused_tokens_for_adapter("public", digest_b),
        0
    );

    // Repeat adapter_b -> radix & chunk caches for digest_b MUST hit!
    let beta_warm = post_chat_stream(
        &app,
        Some(sid),
        prompt,
        Some(json!([{"id": "adapter_b", "scale": 1.0}])),
    )
    .await;
    assert_eq!(beta_warm.status, StatusCode::OK);
    assert!(
        beta_warm.cached_tokens >= 32,
        "expected radix/chunk hit, got {beta_warm:?}"
    );
    assert_eq!(beta_warm.content, beta_cold.content);
    assert!(backend.radix_reused_page_hits_for_adapter("public", digest_b) > 0);
    assert!(backend.chunk_reused_tokens_for_adapter("public", digest_b) > 0);

    // Hot-reload adapter_a -> v2: digest changes, v2 starts with 0 radix/chunk hits, no stale state!
    write_tiny_lora_safetensors(&path_a, &spec_a2);
    load_adapter_http(&app, "adapter_a", &path_a).await;
    let digest_a2 = state
        .lora_manager
        .compute_adapter_identity(Some(&[RequestLoraAdapter::by_name("adapter_a", 1.0)]), None)
        .expect("digest_a2")
        .digest();
    assert_ne!(digest_a1, digest_a2);
    assert_eq!(
        backend.radix_reused_page_hits_for_adapter("public", digest_a2),
        0
    );
    assert_eq!(
        backend.chunk_reused_tokens_for_adapter("public", digest_a2),
        0
    );

    let alpha_v2_cold = post_chat_non_stream(
        &app,
        Some(sid),
        prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(alpha_v2_cold.status, StatusCode::OK);
    assert_eq!(alpha_v2_cold.cached_tokens, 0);
    assert_ne!(alpha_v2_cold.content, alpha_cold.content);

    let alpha_v2_warm = post_chat_stream(
        &app,
        Some(sid),
        prompt,
        Some(json!([{"id": "adapter_a", "scale": 1.0}])),
    )
    .await;
    assert_eq!(alpha_v2_warm.status, StatusCode::OK);
    assert!(alpha_v2_warm.cached_tokens >= 32);
    assert_eq!(alpha_v2_warm.content, alpha_v2_cold.content);
    assert!(backend.radix_reused_page_hits_for_adapter("public", digest_a2) > 0);
    assert!(backend.chunk_reused_tokens_for_adapter("public", digest_a2) > 0);
}

#[tokio::test]
async fn test_vulkan_gpu_vs_cpu_stream_alora_and_multilora_parity() {
    let _guard = SERIAL_GUARD.lock().await;
    let (spec_a, spec_b, _spec_a2) = fixture_specs();
    let (gpu_app, gpu_state, gpu_backend, gpu_dir) =
        build_app_with_device(preferred_vulkan_test_device(), false, true);
    let (cpu_app, cpu_state, _cpu_backend, cpu_dir) =
        build_app_with_device(flm_engine::device::DevicePreference::Cpu, false, true);

    let inv_marker = "ALORA_TRIGGER_SEQ";
    let inv_tokens = gpu_backend
        .encode(inv_marker, false)
        .expect("encode invocation marker");
    assert_ne!(inv_tokens.len(), 0);

    for (app, state, dir) in [
        (&gpu_app, &gpu_state, &gpu_dir),
        (&cpu_app, &cpu_state, &cpu_dir),
    ] {
        let p_a = dir.path().join("a.safetensors");
        let p_b = dir.path().join("b.safetensors");
        let p_alora = dir.path().join("alora.safetensors");
        write_tiny_lora_safetensors(&p_a, &spec_a);
        write_tiny_lora_safetensors(&p_b, &spec_b);
        write_tiny_lora_safetensors(&p_alora, &spec_a);
        load_adapter_http(app, "adapter_a", &p_a).await;
        load_adapter_http(app, "adapter_b", &p_b).await;
        load_adapter_http(app, "adapter_alora", &p_alora).await;
        state
            .lora_manager
            .set_adapter_activation(
                "adapter_alora",
                flm_runtime::LoraActivation::AfterInvocation {
                    invocation_tokens: inv_tokens.clone(),
                },
            )
            .expect("configure AfterInvocation");
    }

    let pre_prompt = "system context alpha beta gamma delta epsilon zeta eta theta";
    let post_prompt = format!("{pre_prompt} {inv_marker} answer now");

    // 1. Base SSE stream (`try_submit_runtime_stream`) warms base ConfigFingerprint prefix cache:
    let gpu_base = post_chat_stream(&gpu_app, Some("s-base"), pre_prompt, Some(json!([]))).await;
    let cpu_base = post_chat_stream(&cpu_app, Some("s-base"), pre_prompt, Some(json!([]))).await;
    assert_eq!(gpu_base.status, StatusCode::OK);
    assert_eq!(gpu_base.content, cpu_base.content);

    // 2. Stacked multi-LoRA (`adapter_a` + `adapter_b`) SSE stream on Vulkan GPU matches CPU:
    let combo = json!([
        {"id": "adapter_a", "scale": 0.75},
        {"id": "adapter_b", "scale": 0.5}
    ]);
    let gpu_combo =
        post_chat_stream(&gpu_app, Some("s-combo"), pre_prompt, Some(combo.clone())).await;
    let cpu_combo = post_chat_stream(&cpu_app, Some("s-combo"), pre_prompt, Some(combo)).await;
    assert_eq!(gpu_combo.status, StatusCode::OK);
    assert_eq!(gpu_combo.cached_tokens, 0);
    assert_eq!(gpu_combo.content, cpu_combo.content);
    assert_ne!(gpu_combo.content, gpu_base.content);

    // 3. Pre-invocation conditional aLoRA SSE stream reuses base prefix & matches base + CPU:
    let alora_req = json!([{"id": "adapter_alora", "scale": 1.0}]);
    let gpu_pre = post_chat_stream(
        &gpu_app,
        Some("s-alora-pre"),
        pre_prompt,
        Some(alora_req.clone()),
    )
    .await;
    let cpu_pre = post_chat_stream(
        &cpu_app,
        Some("s-alora-pre"),
        pre_prompt,
        Some(alora_req.clone()),
    )
    .await;
    assert_eq!(gpu_pre.content, gpu_base.content);
    assert_eq!(gpu_pre.content, cpu_pre.content);
    assert!(
        gpu_pre.cached_tokens > 0,
        "pre-invocation aLoRA stream must reuse base prefix cache on Vulkan GPU"
    );

    // 4. Mid-prompt conditional aLoRA SSE stream reuses pre-invocation base prefix, splits chunk,
    //    rebinds session.gpu_state to zero-copy LoRA overlay, and matches CPU post-invocation output:
    let gpu_post = post_chat_stream(
        &gpu_app,
        Some("s-alora-post"),
        &post_prompt,
        Some(alora_req.clone()),
    )
    .await;
    let cpu_post = post_chat_stream(
        &cpu_app,
        Some("s-alora-post"),
        &post_prompt,
        Some(alora_req),
    )
    .await;
    let gpu_post_base =
        post_chat_stream(&gpu_app, Some("s-post-base"), &post_prompt, Some(json!([]))).await;
    assert_eq!(gpu_post.status, StatusCode::OK);
    assert!(
        gpu_post.cached_tokens > 0,
        "post-invocation aLoRA stream must reuse pre-invocation base prefix on Vulkan GPU"
    );
    assert_eq!(gpu_post.content, cpu_post.content);
    assert_ne!(gpu_post.content, gpu_post_base.content);
}
