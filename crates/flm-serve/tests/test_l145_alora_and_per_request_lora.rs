// verification-level: V5
//! Integration tests for `L145.D.2`: aLoRA (`LoraActivation::AfterInvocation`) and per-request `LoRA`
//! (`docs/design/llama_cpp_parity_ecosystem.md` §6.1–§6.4).
//!
//! Verifies:
//! 1. `LoraActivation::{Always, AfterInvocation { invocation_tokens }}` metadata parsing from
//!    `safetensors` `__metadata__`, Hugging Face `adapter_config.json`, and GGUF `adapter.alora.invocation_tokens`.
//! 2. Pre-invocation logits equal the base model and share its prefix-cache entry (`cache_n > 0` /
//!    `flm_prefix_cache_hits_total`).
//! 3. Post-invocation tokens apply the adapter delta while pre-invocation prefix blocks still share
//!    the base model's prefix-cache entry.
//! 4. `scale = 0.0` produces logits/tokens identical to the base model.
//! 5. Per-request `lora: [{ id, scale }]` works across `/completion`, `/v1/completions`, and
//!    `/v1/chat/completions` and overrides the global `/lora-adapters` scale.
//! 6. Concurrent requests with different per-request adapter sets are never coalesced into the same
//!    decode batch.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_serve::{
    api::{
        lora::{LoraActivation, LoraAdapterScaleEntry, can_coalesce_adapter_sets},
        metrics::render_prometheus_metrics,
    },
    backend::InferenceBackend,
    config::ServeConfig,
    inference::{
        ChatTemplateStyle, RuntimeBackend, clear_recorded_decode_batches, recorded_decode_batches,
    },
    router::build_router,
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

/// Write a valid rank-2 low-rank `(lora_A: [2, 64], lora_B: [256, 2])` adapter compatible with
/// `models/flm-tiny` (`hidden_size = 64`, `vocab_size = 256`), plus a matched layer-0 `v_proj`
/// `(lora_A: [2, 64], lora_B: [64, 2])` pair so both layer KV and `lm_head` low-rank projections
/// execute exact `B @ (A @ x) * (alpha / r) * scale` math.
fn write_safetensors_with_metadata(
    path: &Path,
    metadata: Option<BTreeMap<String, String>>,
    weights_seed: &[f32; 4],
) {
    const RANK: usize = 2;
    const HIDDEN_DIM: usize = 64;
    const VOCAB_DIM: usize = 256;
    let vproj_down_bytes = RANK * HIDDEN_DIM * 4;
    let vproj_up_bytes = HIDDEN_DIM * RANK * 4;
    let head_down_bytes = RANK * HIDDEN_DIM * 4;
    let head_up_bytes = VOCAB_DIM * RANK * 4;
    let vproj_down_off = 0_usize;
    let vproj_up_off = vproj_down_off + vproj_down_bytes;
    let head_down_off = vproj_up_off + vproj_up_bytes;
    let head_up_off = head_down_off + head_down_bytes;
    let total_data = head_up_off + head_up_bytes;

    let mut header_obj = serde_json::Map::new();
    let mut meta_map = serde_json::Map::new();
    meta_map.insert("r".to_owned(), Value::String(RANK.to_string()));
    meta_map.insert("lora_alpha".to_owned(), Value::String("4.0".to_owned()));
    if let Some(meta) = metadata {
        for (k, v) in meta {
            meta_map.insert(k, Value::String(v));
        }
    }
    header_obj.insert("__metadata__".to_owned(), Value::Object(meta_map));
    header_obj.insert(
        "model.layers.0.self_attn.v_proj.lora_A.weight".to_owned(),
        json!({ "dtype": "F32", "shape": [RANK, HIDDEN_DIM], "data_offsets": [vproj_down_off, vproj_up_off] }),
    );
    header_obj.insert(
        "model.layers.0.self_attn.v_proj.lora_B.weight".to_owned(),
        json!({ "dtype": "F32", "shape": [HIDDEN_DIM, RANK], "data_offsets": [vproj_up_off, head_down_off] }),
    );
    header_obj.insert(
        "lm_head.lora_A.weight".to_owned(),
        json!({ "dtype": "F32", "shape": [RANK, HIDDEN_DIM], "data_offsets": [head_down_off, head_up_off] }),
    );
    header_obj.insert(
        "lm_head.lora_B.weight".to_owned(),
        json!({ "dtype": "F32", "shape": [VOCAB_DIM, RANK], "data_offsets": [head_up_off, total_data] }),
    );
    let header_bytes = serde_json::to_vec(&Value::Object(header_obj)).expect("serialize header");
    let header_len = header_bytes.len() as u64;

    let mut bytes = Vec::with_capacity(8 + header_bytes.len() + total_data);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    // v_proj A: [2, 64]
    for r in 0..RANK {
        for c in 0..HIDDEN_DIM {
            let val = if (r + c) % 2 == 0 {
                0.25_f32
            } else {
                -0.25_f32
            };
            bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
    // v_proj B: [64, 2]
    for out_idx in 0..HIDDEN_DIM {
        for r in 0..RANK {
            let val = weights_seed[(out_idx + r) % 4] * 1.0e-4_f32;
            bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
    // lm_head A: [2, 64] — two distinct non-degenerate probe directions across all 64 hidden lanes
    for c in 0..HIDDEN_DIM {
        let val = 0.5_f32 + 0.01_f32 * f32::from(u8::try_from(c).expect("c < 64"));
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    for c in 0..HIDDEN_DIM {
        let sign = if c % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let val = sign * (0.5_f32 + 0.01_f32 * f32::from(u8::try_from(c).expect("c < 64")));
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    // lm_head B: [256, 2] — opposite-sign pairs on printable ASCII tokens guarantee non-zero shift
    // regardless of hidden projection sign while leaving EOS (255) unboosted.
    for tok in 0..VOCAB_DIM {
        let (b0, b1) = match tok {
            65 => (weights_seed[0], weights_seed[2]),
            66 => (-weights_seed[0], -weights_seed[2]),
            67 => (weights_seed[1], weights_seed[3]),
            68 => (-weights_seed[1], -weights_seed[3]),
            _ => (0.0_f32, 0.0_f32),
        };
        bytes.extend_from_slice(&b0.to_le_bytes());
        bytes.extend_from_slice(&b1.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write safetensors artifact");
}

fn create_test_app() -> (Arc<AppState>, Arc<RuntimeBackend>, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("create tempdir");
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
    let rt = Arc::new(
        flm_runtime::Runtime::new(engine, flm_runtime::RuntimeOptions::default())
            .expect("start runtime"),
    );
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&rt), "qwen3-alora-test")
            .with_chat_template_style(ChatTemplateStyle::ChatMl)
            .with_direct_sampler_chain(true),
    );
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(
        AppState::new(backend_dyn, ServeConfig::default()).with_lora_dir(dir.path().to_path_buf()),
    );
    (state, backend, dir)
}

fn post_json(
    app: &axum::Router,
    uri: &str,
    payload: &Value,
) -> impl Future<Output = (StatusCode, Value)> + use<> {
    let app = app.clone();
    let uri = uri.to_owned();
    let body_vec = serde_json::to_vec(payload).expect("serialize request json");
    async move {
        let req = Request::builder()
            .method("POST")
            .uri(&uri)
            .header("content-type", "application/json")
            .body(Body::from(body_vec))
            .expect("build request");
        let resp = app.oneshot(req).await.expect("oneshot response");
        let status = resp.status();
        let body_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("collect response body");
        let body_json: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|err| {
            json!({
                "raw": String::from_utf8_lossy(&body_bytes).into_owned(),
                "parse_error": err.to_string()
            })
        });
        (status, body_json)
    }
}

async fn get_json(app: &axum::Router, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("build GET request");
    let resp = app.clone().oneshot(req).await.expect("oneshot response");
    let status = resp.status();
    let body_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("collect response body");
    let body_json: Value =
        serde_json::from_slice(&body_bytes).expect("parse GET response body as json");
    (status, body_json)
}

#[test]
fn test_alora_metadata_parsing_and_split_prompt_tokens() {
    let mut gguf_meta = HashMap::new();
    gguf_meta.insert(
        "adapter.alora.invocation_tokens".to_owned(),
        "[101, 202, 303]".to_owned(),
    );
    let act = flm_runtime::lora::parse_lora_activation_from_metadata(&gguf_meta)
        .expect("parse gguf metadata");
    assert_eq!(
        act,
        LoraActivation::AfterInvocation {
            invocation_tokens: vec![101, 202, 303]
        }
    );

    let hf_cfg = r#"{"peft_type": "ALORA", "alora_invocation_tokens": [42, 43]}"#;
    let act_hf =
        flm_runtime::lora::parse_lora_activation_from_adapter_config_json(hf_cfg.as_bytes())
            .expect("parse hf adapter_config.json");
    assert_eq!(
        act_hf,
        LoraActivation::AfterInvocation {
            invocation_tokens: vec![42, 43]
        }
    );

    let prompt = vec![10, 11, 12, 101, 202, 303, 90, 91];
    assert_eq!(act.activation_start_pos(&prompt), Some(3));
    assert!(!act.is_active_at(&prompt, 2));
    assert!(act.is_active_at(&prompt, 3));
    assert!(act.is_active_at(&prompt, 7));

    let (pre, post) = act.split_prompt_tokens(&prompt);
    assert_eq!(pre, &[10, 11, 12]);
    assert_eq!(post, &[101, 202, 303, 90, 91]);

    let pre_only = vec![10, 11, 12, 13];
    let (pre_all, post_empty) = act.split_prompt_tokens(&pre_only);
    assert_eq!(pre_all, &[10, 11, 12, 13]);
    assert_eq!(post_empty.len(), 0);
}

static TEST_SERIAL_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_alora_pre_and_post_invocation_logits_and_prefix_cache_sharing() {
    let _serial = TEST_SERIAL_LOCK.lock().await;
    let (state, backend, dir) = create_test_app();
    let app = build_router(Arc::clone(&state));

    // Build a 10-word pre-invocation prefix (10 * 4 = 40 tokens >= 2 RADIX_BLOCK_TOKENS blocks of 16).
    let pre_prompt = "system context alpha beta gamma delta epsilon zeta eta theta";
    let pre_tokens = backend
        .encode(pre_prompt, false)
        .expect("encode pre_prompt");
    assert!(
        pre_tokens.len() >= 32,
        "pre_prompt must span at least two 16-token radix blocks, got {}",
        pre_tokens.len()
    );

    // Determine the exact deterministic token sequence for the aLoRA invocation marker.
    let invocation_marker = "ALORA_INVOKE_TRIGGER";
    let invocation_tokens = backend
        .encode(invocation_marker, false)
        .expect("encode invocation_marker");
    assert_ne!(invocation_tokens.len(), 0);

    // 1. Run base model on `pre_prompt` before any adapter is loaded to record base logits & warm prefix cache.
    let base_pre_payload = json!({
        "prompt": pre_prompt,
        "n_predict": 4,
        "temperature": 0.0,
        "seed": 77,
        "n_probs": 5
    });
    let (status, base_pre_resp) = post_json(&app, "/completion", &base_pre_payload).await;
    assert_eq!(status, StatusCode::OK);
    let base_pre_content = base_pre_resp["content"]
        .as_str()
        .expect("base_pre content")
        .to_owned();
    let base_pre_outputs = backend.last_sample_outputs();
    assert_eq!(base_pre_outputs.len(), 4);

    // Also record base model output on the post-invocation prompt without adapters.
    let post_prompt = format!("{pre_prompt} {invocation_marker} summarize_result");
    let base_post_payload = json!({
        "prompt": post_prompt,
        "n_predict": 4,
        "temperature": 0.0,
        "seed": 77,
        "n_probs": 5
    });
    let (status, base_post_resp) = post_json(&app, "/completion", &base_post_payload).await;
    assert_eq!(status, StatusCode::OK);
    let base_post_content = base_post_resp["content"]
        .as_str()
        .expect("base_post content")
        .to_owned();
    let base_post_outputs = backend.last_sample_outputs();

    // 2. Write an aLoRA safetensors artifact with `alora_invocation_tokens` in `__metadata__` and load it.
    let alora_path: PathBuf = dir.path().join("alora_adapter.safetensors");
    let mut meta = BTreeMap::new();
    meta.insert(
        "alora_invocation_tokens".to_owned(),
        serde_json::to_string(&invocation_tokens).expect("serialize invocation_tokens"),
    );
    write_safetensors_with_metadata(&alora_path, Some(meta), &[5000.0, -3000.0, 6500.0, 2000.0]);

    let (load_status, load_resp) = post_json(
        &app,
        "/v1/lora/load",
        &json!({
            "name": "alora-reasoning",
            "path": alora_path,
            "target_layers": [0, 1]
        }),
    )
    .await;
    assert_eq!(load_status, StatusCode::OK);
    let loaded_activation: LoraActivation =
        serde_json::from_value(load_resp["adapter"]["activation"].clone())
            .expect("deserialize adapter.activation");
    assert_eq!(
        loaded_activation,
        LoraActivation::AfterInvocation {
            invocation_tokens: invocation_tokens.clone(),
        }
    );

    let (list_status, list_resp) = get_json(&app, "/lora-adapters").await;
    assert_eq!(list_status, StatusCode::OK);
    let entries: Vec<LoraAdapterScaleEntry> =
        serde_json::from_value(list_resp).expect("deserialize /lora-adapters");
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].invocation_tokens.as_deref(),
        Some(invocation_tokens.as_slice())
    );

    // 3. Pre-invocation request with active aLoRA (`scale = 2.0`):
    //    Because `pre_prompt` does NOT contain `invocation_tokens`, aLoRA must run on base weights
    //    (`scale = 0.0`), producing logits/tokens identical to the base model AND hitting the base
    //    model's prefix cache (`cache_n >= 32` and `flm_prefix_cache_hits_total` increases).
    let hits_before_pre = state.total_prefix_hits_count();
    let radix_hits_before_pre = backend.radix_reused_page_hits("public");
    let alora_pre_payload = json!({
        "prompt": pre_prompt,
        "n_predict": 4,
        "temperature": 0.0,
        "seed": 77,
        "n_probs": 5,
        "lora": [{"id": 0, "scale": 2.0}]
    });
    let (status, alora_pre_resp) = post_json(&app, "/completion", &alora_pre_payload).await;
    assert_eq!(status, StatusCode::OK);
    let alora_pre_content = alora_pre_resp["content"]
        .as_str()
        .expect("alora_pre content");
    let alora_pre_outputs = backend.last_sample_outputs();
    let pre_cache_n = alora_pre_resp["timings"]["cache_n"]
        .as_u64()
        .expect("timings.cache_n");
    let hits_after_pre = state.total_prefix_hits_count();
    let radix_hits_after_pre = backend.radix_reused_page_hits("public");
    let prom_pre = render_prometheus_metrics(&state);

    assert_eq!(
        alora_pre_content, base_pre_content,
        "Pre-invocation tokens must be identical to the base model"
    );
    assert_eq!(
        alora_pre_outputs, base_pre_outputs,
        "Pre-invocation logits/sample outputs must be identical to the base model"
    );
    assert!(
        pre_cache_n >= 32,
        "Pre-invocation aLoRA request must share the base model's prefix-cache entry (cache_n={pre_cache_n})"
    );
    assert!(
        hits_after_pre > hits_before_pre && radix_hits_after_pre > radix_hits_before_pre,
        "flm_prefix_cache_hits_total must increment on pre-invocation prefix cache reuse"
    );
    assert!(
        prom_pre.contains(&format!("flm_prefix_cache_hits_total {hits_after_pre}")),
        "Prometheus exposition must report updated flm_prefix_cache_hits_total"
    );

    // 4. Post-invocation request with active aLoRA (`scale = 2.5`):
    //    `post_prompt` starts with `pre_prompt`, followed by `invocation_marker` and post-invocation tokens.
    //    Pre-invocation prefix blocks must STILL share the base model's prefix cache (`cache_n >= 32`),
    //    while post-invocation generated tokens must apply the adapter delta!
    let hits_before_post = state.total_prefix_hits_count();
    let radix_hits_before_post = backend.radix_reused_page_hits("public");
    let alora_post_payload = json!({
        "prompt": post_prompt,
        "n_predict": 4,
        "temperature": 0.0,
        "seed": 77,
        "n_probs": 5,
        "lora": [{"id": 0, "scale": 2.5}]
    });
    let (status, alora_post_resp) = post_json(&app, "/completion", &alora_post_payload).await;
    assert_eq!(status, StatusCode::OK);
    let alora_post_content = alora_post_resp["content"]
        .as_str()
        .expect("alora_post content");
    let alora_post_outputs = backend.last_sample_outputs();
    let post_cache_n = alora_post_resp["timings"]["cache_n"]
        .as_u64()
        .expect("timings.cache_n");
    let hits_after_post = state.total_prefix_hits_count();
    let radix_hits_after_post = backend.radix_reused_page_hits("public");

    assert!(
        post_cache_n >= 32,
        "Post-invocation aLoRA request must still reuse pre-invocation base prefix cache blocks (cache_n={post_cache_n})"
    );
    assert!(
        hits_after_post > hits_before_post && radix_hits_after_post > radix_hits_before_post,
        "flm_prefix_cache_hits_total must increment when reusing pre-invocation prefix blocks"
    );
    assert_ne!(
        alora_post_outputs, base_post_outputs,
        "Post-invocation logits/sample outputs must apply the aLoRA adapter delta"
    );
    assert_ne!(
        alora_post_content, base_post_content,
        "Post-invocation generated tokens must reflect the active aLoRA adapter delta"
    );
}

#[tokio::test]
async fn test_scale_zero_and_per_request_lora_override_across_completion_and_chat_surfaces() {
    let _serial = TEST_SERIAL_LOCK.lock().await;
    let (state, backend, dir) = create_test_app();
    let app = build_router(Arc::clone(&state));

    let prompt = "evaluate per request lora adapter scaling behavior";

    // 1. Baseline outputs with no adapters loaded across `/completion`, `/v1/completions`, `/v1/chat/completions`.
    let (status, base_llamacpp) = post_json(
        &app,
        "/completion",
        &json!({
            "prompt": prompt,
            "n_predict": 4,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": 5
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let base_llamacpp_text = base_llamacpp["content"].as_str().unwrap().to_owned();
    let base_llamacpp_outputs = backend.last_sample_outputs();

    let (status, base_v1_comp) = post_json(
        &app,
        "/v1/completions",
        &json!({
            "prompt": prompt,
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 5
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let base_v1_comp_text = base_v1_comp["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_owned();
    let base_v1_comp_outputs = backend.last_sample_outputs();

    let (status, base_chat) = post_json(
        &app,
        "/v1/chat/completions",
        &json!({
            "model": "qwen3-alora-test",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": 42
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let base_chat_text = base_chat["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    let base_chat_outputs = backend.last_sample_outputs();

    // 2. Load a classic `LoraActivation::Always` adapter (`id = 0`, `name = "lora-steerer"`).
    let lora_path = dir.path().join("lora_steerer.safetensors");
    write_safetensors_with_metadata(&lora_path, None, &[6500.0, -4500.0, 3500.0, -2500.0]);
    let (load_status, _) = post_json(
        &app,
        "/v1/lora/load",
        &json!({
            "name": "lora-steerer",
            "path": lora_path,
            "target_layers": [0, 1, 2]
        }),
    )
    .await;
    assert_eq!(load_status, StatusCode::OK);

    // 3. Verify `scale = 0.0` (per-request) produces logits and tokens identical to the base model
    //    even while global `/lora-adapters` scale is `1.0`.
    let (status, zero_llamacpp) = post_json(
        &app,
        "/completion",
        &json!({
            "prompt": prompt,
            "n_predict": 4,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": 5,
            "lora": [{"id": 0, "scale": 0.0}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        zero_llamacpp["content"].as_str().unwrap(),
        base_llamacpp_text
    );
    assert_eq!(
        backend.last_sample_outputs(),
        base_llamacpp_outputs,
        "scale = 0.0 must produce logits/sample outputs identical to the base model"
    );

    let expected_base = ExpectedBaseOutputs {
        llamacpp_text: &base_llamacpp_text,
        llamacpp_outputs: &base_llamacpp_outputs,
        v1_comp_text: &base_v1_comp_text,
        v1_comp_outputs: &base_v1_comp_outputs,
        chat_text: &base_chat_text,
        chat_outputs: &base_chat_outputs,
    };
    verify_per_request_lora_scale_overrides(&app, &backend, prompt, &expected_base).await;
}

struct ExpectedBaseOutputs<'a> {
    llamacpp_text: &'a str,
    llamacpp_outputs: &'a [flm_engine::SampleOutput],
    v1_comp_text: &'a str,
    v1_comp_outputs: &'a [flm_engine::SampleOutput],
    chat_text: &'a str,
    chat_outputs: &'a [flm_engine::SampleOutput],
}

async fn verify_per_request_lora_scale_overrides(
    app: &axum::Router,
    backend: &RuntimeBackend,
    prompt: &str,
    expected: &ExpectedBaseOutputs<'_>,
) {
    // 4. Set global `/lora-adapters` scale to `0.0` (disabled globally).
    //    Verify that a request WITHOUT per-request `lora` produces base-model tokens,
    //    while requests WITH per-request `lora: [{"id": 0, "scale": 2.5}]` override the global `0.0`
    //    scale across `/completion`, `/v1/completions`, and `/v1/chat/completions`! (Gate R)
    let (scale_status, scale_resp) =
        post_json(app, "/lora-adapters", &json!([{"id": 0, "scale": 0.0}])).await;
    assert_eq!(scale_status, StatusCode::OK);
    assert_eq!(scale_resp[0]["scale"].as_f64(), Some(0.0));

    // Without per-request `lora`, global scale `0.0` produces base model output:
    let (status, global_zero_resp) = post_json(
        app,
        "/completion",
        &json!({
            "prompt": prompt,
            "n_predict": 4,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": 5
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        global_zero_resp["content"].as_str().unwrap(),
        expected.llamacpp_text
    );

    // With per-request `lora: [{"id": 0, "scale": 2.5}]` on `/completion`:
    let (status, req_llamacpp) = post_json(
        app,
        "/completion",
        &json!({
            "prompt": prompt,
            "n_predict": 4,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": 5,
            "lora": [{"id": 0, "scale": 2.5}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let req_llamacpp_text = req_llamacpp["content"].as_str().unwrap().to_owned();
    let req_llamacpp_outputs = backend.last_sample_outputs();
    assert_ne!(
        req_llamacpp_text, expected.llamacpp_text,
        "Per-request lora scale on /completion must override global 0.0 scale"
    );
    assert_ne!(
        req_llamacpp_outputs, expected.llamacpp_outputs,
        "Per-request lora scale on /completion must shift logits vs global 0.0 scale"
    );

    // With per-request `lora: [{"id": 0, "scale": 2.5}]` on `/v1/completions`:
    let (status, req_v1_comp) = post_json(
        app,
        "/v1/completions",
        &json!({
            "prompt": prompt,
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 5,
            "lora": [{"id": 0, "scale": 2.5}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let req_v1_comp_text = req_v1_comp["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_owned();
    let req_v1_comp_outputs = backend.last_sample_outputs();
    assert_ne!(
        req_v1_comp_text, expected.v1_comp_text,
        "Per-request lora scale on /v1/completions must override global 0.0 scale"
    );
    assert_ne!(
        req_v1_comp_outputs, expected.v1_comp_outputs,
        "Per-request lora scale on /v1/completions must shift logits vs global 0.0 scale"
    );

    // With per-request `lora: [{"id": 0, "scale": 2.5}]` on `/v1/chat/completions`:
    let (status, req_chat) = post_json(
        app,
        "/v1/chat/completions",
        &json!({
            "model": "qwen3-alora-test",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": 42,
            "lora": [{"id": 0, "scale": 2.5}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let req_chat_text = req_chat["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    let req_chat_outputs = backend.last_sample_outputs();
    assert_ne!(
        req_chat_text, expected.chat_text,
        "Per-request lora scale on /v1/chat/completions must override global 0.0 scale"
    );
    assert_ne!(
        req_chat_outputs, expected.chat_outputs,
        "Per-request lora scale on /v1/chat/completions must shift logits vs global 0.0 scale"
    );

    // Verify global `/lora-adapters` scale was NOT mutated by per-request overrides:
    let (get_status, get_resp) = get_json(app, "/lora-adapters").await;
    assert_eq!(get_status, StatusCode::OK);
    assert_eq!(get_resp[0]["scale"].as_f64(), Some(0.0));

    // Verify unknown adapter ID in per-request `lora` is rejected with 400 Bad Request:
    let (bad_status, _) = post_json(
        app,
        "/completion",
        &json!({
            "prompt": prompt,
            "n_predict": 2,
            "lora": [{"id": 99, "scale": 1.0}]
        }),
    )
    .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_concurrent_requests_with_different_adapter_sets_not_coalesced() {
    let _serial = TEST_SERIAL_LOCK.lock().await;
    let (state, _backend, dir) = create_test_app();
    let app = build_router(Arc::clone(&state));

    let lora_a = dir.path().join("adapter_a.safetensors");
    let lora_b = dir.path().join("adapter_b.safetensors");
    write_safetensors_with_metadata(&lora_a, None, &[1.0, 2.0, 3.0, 4.0]);
    write_safetensors_with_metadata(&lora_b, None, &[4.0, 3.0, 2.0, 1.0]);

    let (st_a, _) = post_json(
        &app,
        "/v1/lora/load",
        &json!({"name": "adapter-a", "path": lora_a, "target_layers": [0]}),
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    let (st_b, _) = post_json(
        &app,
        "/v1/lora/load",
        &json!({"name": "adapter-b", "path": lora_b, "target_layers": [1]}),
    )
    .await;
    assert_eq!(st_b, StatusCode::OK);

    // 1. Concurrent requests with DIFFERENT per-request adapter sets must NEVER be coalesced
    //    into the same decode batch.
    clear_recorded_decode_batches();
    let req_adapter_0 = post_json(
        &app,
        "/completion",
        &json!({
            "prompt": "concurrent request alpha",
            "n_predict": 1,
            "temperature": 0.0,
            "lora": [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]
        }),
    );
    let req_adapter_1 = post_json(
        &app,
        "/v1/completions",
        &json!({
            "prompt": "concurrent request beta",
            "max_tokens": 1,
            "temperature": 0.0,
            "lora": [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
        }),
    );
    let req_base = post_json(
        &app,
        "/v1/chat/completions",
        &json!({
            "model": "qwen3-alora-test",
            "messages": [{"role": "user", "content": "concurrent request gamma"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "lora": [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
        }),
    );

    let ((s0, _), (s1, _), (s2, _)) = tokio::join!(req_adapter_0, req_adapter_1, req_base);
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);

    let batches = recorded_decode_batches();
    assert_eq!(
        batches.len(),
        3,
        "3 concurrent requests with distinct active adapter sets must be partitioned into 3 separate decode batches, got {batches:?}"
    );
    for batch in &batches {
        assert_eq!(
            batch.len(),
            1,
            "Requests with distinct active adapter sets must not be coalesced into a multi-request batch: {batch:?}"
        );
        assert!(
            batch
                .windows(2)
                .all(|pair| can_coalesce_adapter_sets(&pair[0], &pair[1], false))
        );
    }

    // 2. Conversely, concurrent requests with the SAME active per-request adapter set CAN be coalesced.
    clear_recorded_decode_batches();
    let id_same_a = flm_runtime::prefix_cache::AdapterIdentity::Active {
        digest_sha256: [42u8; 32],
    };
    let id_same_b = flm_runtime::prefix_cache::AdapterIdentity::Active {
        digest_sha256: [42u8; 32],
    };
    flm_serve::inference::enqueue_request_into_decode_wave(id_same_a);
    flm_serve::inference::enqueue_request_into_decode_wave(id_same_b);
    let coalesced_batches = flm_serve::inference::flush_pending_adapter_decode_wave();
    assert_eq!(
        coalesced_batches.len(),
        1,
        "Concurrent requests with identical active adapter sets should coalesce into 1 wave batch"
    );
    assert_eq!(coalesced_batches[0].len(), 2);
    assert!(can_coalesce_adapter_sets(
        &coalesced_batches[0][0],
        &coalesced_batches[0][1],
        false
    ));
}
