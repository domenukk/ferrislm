// verification-level: V6
#![forbid(unsafe_code)]
//! Vision API (`test_vision_api.py`) conformance replay split from
//! `test_l146_llama_server_conformance_replay.rs` (`L146.D.1`).
#![cfg(test)]

use std::{path::Path, sync::Arc};

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use flm_engine::{ComputeDevice, Engine};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    backend::{ChatTemplateStyle, ModelDescriptor},
    build_router,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tower::ServiceExt;

const TEST_MODEL: &str = "llama-conformance-fixture";

async fn post_ok<T: DeserializeOwned>(router: &Router, uri: &str, payload: Value) -> T {
    let body = Body::from(serde_json::to_vec(&payload).expect("serialize request JSON"));
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(body)
        .expect("build request");
    let resp = router.clone().oneshot(req).await.expect("oneshot response");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("collect body")
        .to_vec();
    assert_eq!(
        status,
        StatusCode::OK,
        "POST {uri} failed: {}",
        String::from_utf8_lossy(&bytes)
    );
    serde_json::from_slice(&bytes).expect("deserialize response JSON")
}

fn write_tiny_mmproj_gguf(path: &Path, projection_dim: usize) {
    let (patch_size, temporal_patch_size, hidden_size, intermediate_size) =
        (4_usize, 2_usize, 16_usize, 32_usize);
    let (num_layers, num_heads, spatial_merge_size) = (2_usize, 4_usize, 2_usize);
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let merged_dim = hidden_size * spatial_merge_size * spatial_merge_size;
    let u32_val = |v: usize| GgufMetadataValue::U32(u32::try_from(v).expect("fits u32"));
    let u64_dim = |v: usize| u64::try_from(v).expect("fits u64");

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("clip".to_owned()),
        ),
        ("clip.has_vision_encoder", GgufMetadataValue::U32(1)),
        (
            "clip.projector_type",
            GgufMetadataValue::String("qwen2.5vl_merger".to_owned()),
        ),
        ("clip.vision.image_size", GgufMetadataValue::U32(28)),
        ("clip.vision.patch_size", u32_val(patch_size)),
        (
            "clip.vision.temporal_patch_size",
            u32_val(temporal_patch_size),
        ),
        ("clip.vision.embedding_length", u32_val(hidden_size)),
        (
            "clip.vision.feed_forward_length",
            u32_val(intermediate_size),
        ),
        ("clip.vision.block_count", u32_val(num_layers)),
        ("clip.vision.attention.head_count", u32_val(num_heads)),
        ("clip.vision.projection_dim", u32_val(projection_dim)),
        (
            "clip.vision.spatial_merge_size",
            u32_val(spatial_merge_size),
        ),
    ];

    let seeded = |len: usize, seed: usize| -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                let rem = match u8::try_from((i * 11 + seed * 19) % 37).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                ((f32::from(rem) - 18.0) * 0.025).to_le_bytes()
            })
            .collect()
    };
    let filled = |len: usize, val: f32| -> Vec<u8> {
        std::iter::repeat_n(val.to_le_bytes(), len)
            .flatten()
            .collect()
    };
    let mut specs = Vec::new();
    let mut add = |name: String, d: Vec<u64>, b: Vec<u8>| {
        specs.push((name, d, GgufTensorType::F32, b));
    };
    let h = u64_dim(hidden_size);
    let m = u64_dim(merged_dim);
    add(
        "v.patch_embd.weight".into(),
        vec![u64_dim(patch_dim), h],
        seeded(hidden_size * patch_dim, 1),
    );
    add("v.patch_embd.bias".into(), vec![h], seeded(hidden_size, 2));
    add("v.post_ln.weight".into(), vec![h], filled(hidden_size, 1.0));
    add("v.post_ln.bias".into(), vec![h], filled(hidden_size, 0.0));
    add("mm.0.norm.weight".into(), vec![m], filled(merged_dim, 1.0));
    add(
        "mm.0.weight".into(),
        vec![m, m],
        seeded(merged_dim * merged_dim, 50),
    );
    add(
        "mm.2.weight".into(),
        vec![m, u64_dim(projection_dim)],
        seeded(projection_dim * merged_dim, 60),
    );
    for l in 0..num_layers {
        for (suffix, val) in [
            ("ln1.weight", 1.0),
            ("ln1.bias", 0.0),
            ("ln2.weight", 1.0),
            ("ln2.bias", 0.0),
        ] {
            add(
                format!("v.blk.{l}.{suffix}"),
                vec![h],
                filled(hidden_size, val),
            );
        }
        add(
            format!("v.blk.{l}.attn_qkv.weight"),
            vec![h, u64_dim(3 * hidden_size)],
            seeded(3 * hidden_size * hidden_size, 10 + l),
        );
        add(
            format!("v.blk.{l}.attn_out.weight"),
            vec![h, h],
            seeded(hidden_size * hidden_size, 20 + l),
        );
        add(
            format!("v.blk.{l}.ffn_up.weight"),
            vec![h, u64_dim(intermediate_size)],
            seeded(intermediate_size * hidden_size, 30 + l),
        );
        add(
            format!("v.blk.{l}.ffn_down.weight"),
            vec![u64_dim(intermediate_size), h],
            seeded(hidden_size * intermediate_size, 40 + l),
        );
    }

    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT)
        .expect("build synthetic mmproj gguf");
    std::fs::write(path, bytes).expect("write synthetic mmproj gguf");
}

/// 16. Replay `test_vision_api.py`: multimodal `image_url` (`data:image/png;base64,...`).
#[tokio::test]
async fn test_replay_unit_test_vision_api() {
    const DATA_URL_PNG_RED: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const TINY_FILES: [&str; 4] = [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
    ];
    let temp_dir = tempfile::tempdir().expect("create vlm tempdir");
    let model_dir = temp_dir.path().join("vlm_fixture");
    let spill_dir = temp_dir.path().join("spill");
    std::fs::create_dir_all(&model_dir).expect("create model_dir");
    std::fs::create_dir_all(&spill_dir).expect("create spill_dir");

    let flm_tiny_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/flm-tiny");
    for file_name in TINY_FILES {
        let copied = std::fs::copy(flm_tiny_dir.join(file_name), model_dir.join(file_name))
            .expect("copy fixture file");
        assert!(copied > 0);
    }

    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = flm_model::loader::load_model_from_dir(Arc::clone(&device), &model_dir)
        .expect("load base model");
    let mmproj_path = model_dir.join("mmproj-qwen25vl-f32.gguf");
    write_tiny_mmproj_gguf(&mmproj_path, model.config.hidden_size);
    model
        .attach_mmproj_gguf(&mmproj_path)
        .expect("attach mmproj");
    let tokenizer = flm_tokenizer::load_tokenizer_from_dir(&model_dir).expect("load tokenizer");
    let engine = Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )
    .expect("construct engine with attached mmproj");

    let engine = Arc::new(engine);
    let mut rt_opts = RuntimeOptions::concurrent();
    rt_opts.state_tiering.spill_dir = Some(spill_dir.clone());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), rt_opts).expect("create runtime"));
    let descriptor = ModelDescriptor::from_model_dir(&model_dir).expect("model descriptor");
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), TEST_MODEL)
            .with_chat_template_style(ChatTemplateStyle::ChatMl)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir),
    );
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let state =
        AppState::new(dyn_backend, ServeConfig::default()).with_runtime(Arc::clone(&runtime));
    let router = build_router(Arc::new(state));

    let body = json!({
        "model": TEST_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "Describe this pixel." },
                { "type": "image_url", "image_url": { "url": DATA_URL_PNG_RED } }
            ]
        }],
        "max_tokens": 2,
        "stream": false
    });
    let resp_val: Value = post_ok(&router, "/v1/chat/completions", body).await;
    assert_eq!(resp_val["object"], "chat.completion");
    let last_plan = backend.last_prompt_plan().expect("VLM prefill PromptPlan");
    assert_eq!(last_plan.media().len(), 1);
}
